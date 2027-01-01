<#
.SYNOPSIS
    Cross-OS NAT-safe container launcher for Offload (Oflo) distributed training on Windows 10/11.

.DESCRIPTION
    Strict Windows PowerShell 5.1+ launcher for Offload's isolated training cluster:
      - Ranks physical NICs strictly as: direct_ethernet > lan_ethernet > wifi
        (stripping vEthernet, WSL, Docker, Hyper-V, Tailscale, ZeroTier, Loopback, VPNs).
      - Audits and optionally configures Windows Firewall inbound rules across BOTH
        Private and Public profiles (--setup-firewall).
      - Passes cluster auth tokens strictly via restricted-ACL --env-file (never raw CLI argv).
      - Passes --host-pid $PID so Oflo.exe monitors the real host process.
      - Runs Workers outbound-only on N=2 and DiLoCo clusters (zero inbound firewall rules).
      - Supports --oflo-bridge pre-run inference drain (Ollama + Oflo LAN server) with
        guaranteed finally-block restore.

.EXAMPLE
    .\scripts\oflo-train.ps1 --setup-firewall
    .\scripts\oflo-train.ps1 up --model Qwen/Qwen2.5-7B-Instruct --workload sft --expected-nodes 2 --oflo-bridge
    .\scripts\oflo-train.ps1 join --coordinator 192.168.137.1:29500 --token-file .\cluster.tok --expected-nodes 2 --oflo-bridge
#>

# Note: Intentionally omit [CmdletBinding()]/param() so PowerShell 5.1 passes leading
# POSIX flags such as `--setup-firewall` or `--list-nics` verbatim into $args.
$ErrorActionPreference = "Stop"

# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ClusterRoot = Split-Path -Parent $ScriptDir
$OffloadRoot = Split-Path -Parent $ClusterRoot

$DefaultControlPort = 29500
$DefaultTensorPort = 29510
$DefaultTelemetryPort = 29520

# Regex matching virtual, container, hypervisor, and overlay/VPN NICs to strip.
$VirtualNicPattern = '(?i)(vEthernet|WSL|Docker|Hyper-V|Tailscale|ZeroTier|Loopback|VirtualBox|VMware|TAP-Windows|Wintun|WireGuard|OpenVPN|NordLynx|Bluetooth|Pseudo|Container|Default Switch|br-|veth|teredo|isatap)'
$WifiPattern = '(?i)(Wi-?Fi|Wireless|802\.11|WLAN|AirPort)'

# ---------------------------------------------------------------------------
# Helper Functions (Strict PowerShell 5.1 — no &&, ||, ?:, ??)
# ---------------------------------------------------------------------------
function Show-Usage {
    Write-Host @"
Offload (Oflo) Containerized Training Launcher (Windows PowerShell 5.1+)

Usage:
  .\scripts\oflo-train.ps1 <subcommand> [launcher options] [oflo-train options]

Subcommands:
  up                Launch Coordinator node (publishes 29500, 29510, 29520)
  join              Launch Worker node (outbound-only on N=2 or weighted_diloco)
  status            Query Coordinator :29520 telemetry status
  stop              Request graceful stop on Coordinator :29520
  export            Export PEFT / merged BF16 / GGUF / Ollama model
  doctor            Inspect hardware backend, ranked physical NICs, and firewall
  verify-cluster    Run preflight verification across nodes

Launcher Options (also accepted with single-dash PowerShell style):
  --setup-firewall          Configure Windows Firewall (Private + Public) for TCP 29500/29510/29520
  --oflo-bridge             Drain Oflo/Ollama inference pre-run, mount Oflo state, restore in finally
  --list-nics               Print ranked physical NICs (direct_ethernet > lan_ethernet > wifi) and exit
  --backend <auto|cuda|rocm|cpu>   Select hardware image variant (default: auto)
  --image <repo:tag>        Override Docker image name
  --native                  Run natively in local Python venv instead of Docker
  --token-file <path>       Load cluster auth token from file (never pass raw tokens on CLI)
  --advertise-ip <ip>       Override auto-selected physical LAN IPv4 address
  --expected-nodes <int>    Expected cluster size (default: 2; Worker is outbound-only when <=2)
  --parallelism <mode>      auto|solo|pipeline_1f1b|weighted_diloco
  --control-port <int>      Control plane port (default: 29500)
  --tensor-port <int>       Binary tensor plane port (default: 29510)
  --telemetry-port <int>    Telemetry HTTP/SSE port (default: 29520)
  --oflo-state-dir <dir>    Host Oflo training state directory (default: %USERPROFILE%\oflo\training\state)
  --oflo-control-url <url>  Oflo LAN server URL for inference drain/resume (default: http://127.0.0.1:11435)
  --oflo-ollama-url <url>   Ollama API URL for VRAM unload/restore (default: http://127.0.0.1:11434)
  --hf-cache <dir>          Host HuggingFace cache directory
  --output-dir <dir>        Host output/checkpoints directory
  --data-dir <dir>          Host dataset directory mounted read-only at /data
  --dry-run                 Print resolved command without executing
  --help                    Show this help text
"@
}

function Test-IsAdministrator {
    try {
        $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
        $principal = New-Object Security.Principal.WindowsPrincipal($identity)
        return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
    }
    catch {
        return $false
    }
}

function Test-IsPrivateOrLinkLocalIPv4 {
    param([string]$IpAddress)
    if ([string]::IsNullOrWhiteSpace($IpAddress)) {
        return $false
    }
    $parsed = $null
    if (-not [System.Net.IPAddress]::TryParse($IpAddress, [ref]$parsed)) {
        return $false
    }
    if ($parsed.AddressFamily -ne [System.Net.Sockets.AddressFamily]::InterNetwork) {
        return $false
    }
    $bytes = $parsed.GetAddressBytes()
    # Reject loopback 127.0.0.0/8 and unspecified 0.0.0.0
    if ($bytes[0] -eq 127 -or $bytes[0] -eq 0) {
        return $false
    }
    # 10.0.0.0/8
    if ($bytes[0] -eq 10) {
        return $true
    }
    # 172.16.0.0/12
    if ($bytes[0] -eq 172 -and $bytes[1] -ge 16 -and $bytes[1] -le 31) {
        return $true
    }
    # 192.168.0.0/16
    if ($bytes[0] -eq 192 -and $bytes[1] -eq 168) {
        return $true
    }
    # 169.254.0.0/16 (Direct Ethernet APIPA link-local)
    if ($bytes[0] -eq 169 -and $bytes[1] -eq 254) {
        return $true
    }
    return $false
}

function Get-LinkSpeedMbps {
    param([object]$Adapter)
    if ($null -eq $Adapter) {
        return 0
    }
    if ($null -ne $Adapter.LinkSpeed) {
        $text = [string]$Adapter.LinkSpeed
        if ($text -match '([\d\.]+)\s*Gbps') {
            return [int]([double]$Matches[1] * 1000)
        }
        if ($text -match '([\d\.]+)\s*Mbps') {
            return [int]([double]$Matches[1])
        }
    }
    if ($null -ne $Adapter.Speed -and [double]$Adapter.Speed -gt 0) {
        return [int]([double]$Adapter.Speed / 1000000.0)
    }
    return 0
}

function Get-RankedPhysicalNics {
    $candidates = @()
    $hasNetCmdlets = $null -ne (Get-Command Get-NetAdapter -ErrorAction SilentlyContinue)

    if ($hasNetCmdlets) {
        $adapters = @(Get-NetAdapter -ErrorAction SilentlyContinue | Where-Object { $_.Status -eq 'Up' })
        foreach ($adapter in $adapters) {
            $name = [string]$adapter.Name
            $desc = [string]$adapter.InterfaceDescription
            $combined = "$name $desc"

            if ($combined -match $VirtualNicPattern) {
                continue
            }
            if ($null -ne $adapter.Virtual -and [bool]$adapter.Virtual) {
                continue
            }

            $ipEntries = @(Get-NetIPAddress -InterfaceIndex $adapter.ifIndex -AddressFamily IPv4 -ErrorAction SilentlyContinue)
            if ($ipEntries.Count -eq 0) {
                continue
            }

            $ipConfig = Get-NetIPConfiguration -InterfaceIndex $adapter.ifIndex -ErrorAction SilentlyContinue
            $hasGateway = $false
            if ($null -ne $ipConfig -and $null -ne $ipConfig.IPv4DefaultGateway) {
                $gwCount = @($ipConfig.IPv4DefaultGateway).Count
                if ($gwCount -gt 0) {
                    $hasGateway = $true
                }
            }

            $mediaType = ""
            if ($null -ne $adapter.PhysicalMediaType) {
                $mediaType = [string]$adapter.PhysicalMediaType
            }
            $isWifi = ($combined -match $WifiPattern) -or ($mediaType -match $WifiPattern)
            $speedMbps = Get-LinkSpeedMbps -Adapter $adapter

            foreach ($ipEntry in $ipEntries) {
                $ip = [string]$ipEntry.IPAddress
                if (-not (Test-IsPrivateOrLinkLocalIPv4 -IpAddress $ip)) {
                    continue
                }

                $linkClass = "lan_ethernet"
                $rank = 2
                if ($isWifi) {
                    $linkClass = "wifi"
                    $rank = 3
                }
                else {
                    $isDirectIp = ($ip -like '169.254.*') -or ($ip -like '192.168.137.*')
                    if ($isDirectIp -or (-not $hasGateway)) {
                        $linkClass = "direct_ethernet"
                        $rank = 1
                    }
                    else {
                        $linkClass = "lan_ethernet"
                        $rank = 2
                    }
                }

                $candidates += [PSCustomObject]@{
                    Rank          = $rank
                    LinkClass     = $linkClass
                    IpAddress     = $ip
                    NicName       = $name
                    Description   = $desc
                    LinkSpeedMbps = $speedMbps
                    HasGateway    = $hasGateway
                }
            }
        }
    }
    else {
        # Fallback for constrained environments without NetAdapter cmdlets.
        $configs = @(Get-CimInstance Win32_NetworkAdapterConfiguration -Filter "IPEnabled = TRUE" -ErrorAction SilentlyContinue)
        foreach ($cfg in $configs) {
            $desc = [string]$cfg.Description
            if ($desc -match $VirtualNicPattern) {
                continue
            }
            $isWifi = ($desc -match $WifiPattern)
            $hasGateway = ($null -ne $cfg.DefaultIPGateway -and @($cfg.DefaultIPGateway).Count -gt 0)
            foreach ($ip in @($cfg.IPAddress)) {
                if (-not (Test-IsPrivateOrLinkLocalIPv4 -IpAddress ([string]$ip))) {
                    continue
                }
                $linkClass = "lan_ethernet"
                $rank = 2
                if ($isWifi) {
                    $linkClass = "wifi"
                    $rank = 3
                }
                elseif (([string]$ip -like '169.254.*') -or ([string]$ip -like '192.168.137.*') -or (-not $hasGateway)) {
                    $linkClass = "direct_ethernet"
                    $rank = 1
                }
                $candidates += [PSCustomObject]@{
                    Rank          = $rank
                    LinkClass     = $linkClass
                    IpAddress     = [string]$ip
                    NicName       = $desc
                    Description   = $desc
                    LinkSpeedMbps = 0
                    HasGateway    = $hasGateway
                }
            }
        }
    }

    # Rank strictly: direct_ethernet (1) > lan_ethernet (2) > wifi (3), then highest link speed.
    $sorted = @($candidates | Sort-Object -Property @{ Expression = "Rank"; Ascending = $true }, @{ Expression = "LinkSpeedMbps"; Descending = $true }, @{ Expression = "IpAddress"; Ascending = $true })
    return $sorted
}

function Detect-HardwareBackend {
    param([string]$RequestedBackend)
    if ($RequestedBackend -and $RequestedBackend -ne "auto") {
        return $RequestedBackend.ToLowerInvariant()
    }
    $nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($null -ne $nvidiaSmi) {
        try {
            $null = & $nvidiaSmi.Source -L 2>$null
            if ($LASTEXITCODE -eq 0) {
                return "cuda"
            }
        }
        catch {
        }
    }
    try {
        $gpus = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue)
        foreach ($gpu in $gpus) {
            $gpuName = [string]$gpu.Name
            if ($gpuName -match '(?i)NVIDIA') {
                return "cuda"
            }
        }
    }
    catch {
    }
    return "cpu"
}

function Test-WindowsFirewallPorts {
    param([int[]]$Ports)

    $results = @()
    $hasFwCmdlets = $null -ne (Get-Command Get-NetFirewallPortFilter -ErrorAction SilentlyContinue)
    if (-not $hasFwCmdlets) {
        return [PSCustomObject]@{
            Available  = $false
            AllCovered = $false
            Details    = @("NetSecurity firewall cmdlets unavailable")
        }
    }

    $portSet = @{}
    foreach ($p in $Ports) {
        $portSet[[string]$p] = $true
    }

    # Single bulk CIM query over explicit TCP port filters (sub-second; ignores unrelated per-app LocalPort=Any rules).
    $matchingFilters = @(Get-NetFirewallPortFilter -Protocol TCP -ErrorAction SilentlyContinue | Where-Object {
        $matched = $false
        foreach ($lp in @($_.LocalPort)) {
            if ($portSet.ContainsKey([string]$lp)) {
                $matched = $true
                break
            }
        }
        $matched
    })

    $coverage = @{}
    foreach ($p in $Ports) {
        $coverage[[string]$p] = @{ Private = $false; Public = $false }
    }

    foreach ($pf in $matchingFilters) {
        $rules = @(Get-NetFirewallRule -AssociatedNetFirewallPortFilter $pf -ErrorAction SilentlyContinue)
        foreach ($rule in $rules) {
            if ([string]$rule.Enabled -ne 'True') {
                continue
            }
            if ([string]$rule.Direction -ne 'Inbound') {
                continue
            }
            if ([string]$rule.Action -ne 'Allow') {
                continue
            }
            $profStr = [string]$rule.Profile
            $hasPriv = ($profStr -match 'Any') -or ($profStr -match 'Private')
            $hasPub = ($profStr -match 'Any') -or ($profStr -match 'Public')

            foreach ($lp in @($pf.LocalPort)) {
                $lpStr = [string]$lp
                if ($coverage.ContainsKey($lpStr)) {
                    if ($hasPriv) { $coverage[$lpStr].Private = $true }
                    if ($hasPub) { $coverage[$lpStr].Public = $true }
                }
            }
        }
    }

    $allCovered = $true
    foreach ($p in $Ports) {
        $entry = $coverage[[string]$p]
        if ((-not $entry.Private) -or (-not $entry.Public)) {
            $allCovered = $false
        }
        $results += [PSCustomObject]@{
            Port    = $p
            Private = $entry.Private
            Public  = $entry.Public
        }
    }

    return [PSCustomObject]@{
        Available  = $true
        AllCovered = $allCovered
        Details    = $results
    }
}

function Install-WindowsFirewallRules {
    param(
        [int]$ControlPort,
        [int]$TensorPort,
        [int]$TelemetryPort
    )

    if (-not (Test-IsAdministrator)) {
        Write-Error "Configuring Windows Firewall (--setup-firewall) requires an elevated Administrator PowerShell prompt."
        exit 1
    }

    $privateSubnets = @("LocalSubnet", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16")
    $ruleSpecs = @(
        @{ Name = "Oflo-Train-Control-$ControlPort"; DisplayName = "Oflo Training Control Plane (TCP $ControlPort)"; Port = $ControlPort },
        @{ Name = "Oflo-Train-Tensor-$TensorPort"; DisplayName = "Oflo Training Tensor Plane (TCP $TensorPort)"; Port = $TensorPort },
        @{ Name = "Oflo-Train-Telemetry-$TelemetryPort"; DisplayName = "Oflo Training Telemetry SSE (TCP $TelemetryPort)"; Port = $TelemetryPort }
    )

    foreach ($spec in $ruleSpecs) {
        $existing = Get-NetFirewallRule -Name $spec.Name -ErrorAction SilentlyContinue
        if ($null -ne $existing) {
            Remove-NetFirewallRule -Name $spec.Name -ErrorAction SilentlyContinue
        }
        # Allow on BOTH Private and Public profiles so direct-Ethernet (169.254/16) links are never silently blocked.
        New-NetFirewallRule `
            -Name $spec.Name `
            -DisplayName $spec.DisplayName `
            -Group "Offload Distributed Training" `
            -Direction Inbound `
            -Action Allow `
            -Enabled True `
            -Profile Private,Public `
            -Protocol TCP `
            -LocalPort ([string]$spec.Port) `
            -RemoteAddress $privateSubnets | Out-Null
        Write-Host ("[oflo-train] Configured firewall rule '{0}' (TCP {1}, Private+Public, Private/Link-Local subnets only)" -f $spec.Name, $spec.Port)
    }
}

function New-RandomClusterToken {
    $bytes = New-Object byte[] 32
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try {
        $rng.GetBytes($bytes)
    }
    finally {
        $rng.Dispose()
    }
    $sb = New-Object System.Text.StringBuilder
    foreach ($b in $bytes) {
        $null = $sb.Append($b.ToString("x2"))
    }
    return $sb.ToString()
}

function Read-ClusterTokenFile {
    param([string]$Path)
    $lines = [System.IO.File]::ReadAllLines($Path)
    foreach ($rawLine in $lines) {
        $line = $rawLine.Trim()
        if ([string]::IsNullOrWhiteSpace($line)) {
            continue
        }
        if ($line.StartsWith('#')) {
            continue
        }
        if ($line -match '^(?:export\s+)?(?:OFLO_CLUSTER_TOKEN|OFLO_TRAIN_TOKEN)\s*=\s*(.+)$') {
            $val = $Matches[1].Trim()
        }
        else {
            $val = $line
        }
        if ($val.Length -ge 2) {
            if (($val.StartsWith('"') -and $val.EndsWith('"')) -or ($val.StartsWith("'") -and $val.EndsWith("'"))) {
                $val = $val.Substring(1, $val.Length - 2).Trim()
            }
        }
        if (-not [string]::IsNullOrWhiteSpace($val)) {
            return $val
        }
    }
    return ""
}

function New-RestrictedTokenEnvFile {
    param([string]$TokenValue)

    $tempDir = [System.IO.Path]::GetTempPath()
    $randName = "oflo-train-" + [System.IO.Path]::GetRandomFileName() + ".env"
    $envFilePath = Join-Path $tempDir $randName

    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($envFilePath, "OFLO_CLUSTER_TOKEN=$TokenValue`n", $utf8NoBom)

    # Lock permissions strictly to the current user (remove inherited ACEs). Fail closed.
    $identity = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
    $icaclsExe = Get-Command icacls.exe -ErrorAction SilentlyContinue
    if ($null -eq $icaclsExe) {
        Remove-Item -LiteralPath $envFilePath -Force -ErrorAction SilentlyContinue
        throw "icacls.exe is required to restrict token env-file permissions"
    }
    & $icaclsExe.Source $envFilePath /inheritance:r /grant:r "${identity}:(R,W)" | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Remove-Item -LiteralPath $envFilePath -Force -ErrorAction SilentlyContinue
        throw "Failed to restrict token env-file permissions on $envFilePath"
    }
    return $envFilePath
}

function Remove-RestrictedTokenEnvFile {
    param([string]$EnvFilePath)
    if ([string]::IsNullOrWhiteSpace($EnvFilePath)) {
        return
    }
    if (Test-Path -LiteralPath $EnvFilePath) {
        try {
            $zeros = New-Object byte[] 128
            [System.IO.File]::WriteAllBytes($EnvFilePath, $zeros)
        }
        catch {
        }
        Remove-Item -LiteralPath $EnvFilePath -Force -ErrorAction SilentlyContinue
    }
}

function Invoke-OfloBridgeDrain {
    param(
        [string]$ControlUrl,
        [string]$OllamaUrl
    )

    $drainState = [PSCustomObject]@{
        OfloDrained      = $false
        UnloadedModels   = @()
        ControlEndpoint  = $ControlUrl.TrimEnd('/')
        OllamaEndpoint   = $OllamaUrl.TrimEnd('/')
    }

    # 1. Request Oflo cluster/LAN control server to pause/drain inference if reachable.
    $ofloWorkerUrl = if ($env:OFLO_WORKER_URL) { $env:OFLO_WORKER_URL.TrimEnd('/') } else { "http://127.0.0.1:11438" }
    $drainRoutes = @(
        "$ofloWorkerUrl/oflo/cluster/worker/drain-inference",
        "$($drainState.ControlEndpoint)/oflo/cluster/worker/drain-inference",
        "$($drainState.ControlEndpoint)/oflo/cluster/inference/drain",
        "$($drainState.ControlEndpoint)/oflo/inference/drain"
    )
    foreach ($route in $drainRoutes) {
        try {
            $null = Invoke-RestMethod -Uri $route -Method Post -ContentType "application/json" -Body '{"reason":"oflo-train-container"}' -TimeoutSec 4 -ErrorAction Stop
            $drainState.OfloDrained = $true
            $drainState | Add-Member -NotePropertyName "DrainedBaseUrl" -NotePropertyValue ($route -replace '/oflo/.*$', '') -Force
            Write-Host "[oflo-train] Drained Oflo inference via $route"
            break
        }
        catch {
        }
    }

    # 2. Unload active Ollama models (keep_alive=0) to guarantee clean VRAM at t=0s.
    try {
        $psResp = Invoke-RestMethod -Uri "$($drainState.OllamaEndpoint)/api/ps" -Method Get -TimeoutSec 3 -ErrorAction Stop
        if ($null -ne $psResp -and $null -ne $psResp.models) {
            foreach ($modelObj in @($psResp.models)) {
                $modelName = [string]$modelObj.name
                if ([string]::IsNullOrWhiteSpace($modelName)) {
                    continue
                }
                Write-Host "[oflo-train] Unloading Ollama model '$modelName' to free VRAM..."
                $payload = @{ model = $modelName; keep_alive = 0 } | ConvertTo-Json -Compress
                try {
                    $null = Invoke-RestMethod -Uri "$($drainState.OllamaEndpoint)/api/generate" -Method Post -ContentType "application/json" -Body $payload -TimeoutSec 10 -ErrorAction Stop
                    $drainState.UnloadedModels += $modelName
                }
                catch {
                    Write-Warning "Failed to unload Ollama model '$modelName': $($_.Exception.Message)"
                }
            }
        }
    }
    catch {
        # Ollama not running locally; nothing to unload.
    }

    if ($drainState.OfloDrained -or $drainState.UnloadedModels.Count -gt 0) {
        Start-Sleep -Milliseconds 750
    }
    return $drainState
}

function Invoke-OfloBridgeRestore {
    param([object]$DrainState)

    if ($null -eq $DrainState) {
        return
    }

    if ($DrainState.OfloDrained) {
        $resumeBase = if ($null -ne $DrainState.DrainedBaseUrl) { [string]$DrainState.DrainedBaseUrl } else { $DrainState.ControlEndpoint }
        $resumeRoutes = @(
            "$resumeBase/oflo/cluster/worker/restore-inference",
            "$($DrainState.ControlEndpoint)/oflo/cluster/worker/restore-inference",
            "$($DrainState.ControlEndpoint)/oflo/cluster/inference/resume",
            "$($DrainState.ControlEndpoint)/oflo/inference/resume"
        )
        foreach ($route in $resumeRoutes) {
            try {
                $null = Invoke-RestMethod -Uri $route -Method Post -ContentType "application/json" -Body '{"reason":"oflo-train-finished"}' -TimeoutSec 4 -ErrorAction Stop
                Write-Host "[oflo-train] Restored Oflo inference via $route"
                break
            }
            catch {
            }
        }
    }

    foreach ($modelName in @($DrainState.UnloadedModels)) {
        try {
            Write-Host "[oflo-train] Restoring Ollama model '$modelName'..."
            $payload = @{ model = $modelName; keep_alive = "5m" } | ConvertTo-Json -Compress
            $null = Invoke-RestMethod -Uri "$($DrainState.OllamaEndpoint)/api/generate" -Method Post -ContentType "application/json" -Body $payload -TimeoutSec 15 -ErrorAction Stop
        }
        catch {
            Write-Warning "Could not restore Ollama model '$modelName': $($_.Exception.Message)"
        }
    }
}

# ---------------------------------------------------------------------------
# Parse CLI Arguments (accepts both --posix-flags and -PowerShellFlags)
# ---------------------------------------------------------------------------
$Subcommand = ""
$SetupFirewall = $false
$OfloBridge = $false
$ListNics = $false
$NativeMode = $false
$DryRun = $false
$Backend = "auto"
$ImageOverride = ""
$TokenFile = ""
$AdvertiseIp = ""
$ExpectedNodes = 2
$Parallelism = "auto"
$ControlPort = $DefaultControlPort
$TensorPort = $DefaultTensorPort
$TelemetryPort = $DefaultTelemetryPort
$OfloStateDir = if ($env:OFLO_TRAINING_DIR) { Join-Path $env:OFLO_TRAINING_DIR "state" } else { Join-Path (Join-Path (Join-Path $env:USERPROFILE "oflo") "training") "state" }
$OfloControlUrl = if ($env:OFLO_CONTROL_URL) { $env:OFLO_CONTROL_URL } else { "http://127.0.0.1:11435" }
$OfloOllamaUrl = if ($env:OFLO_OLLAMA_URL) { $env:OFLO_OLLAMA_URL } else { "http://127.0.0.1:11434" }
$HfCacheDir = if ($env:HF_HOME) { $env:HF_HOME } else { Join-Path (Join-Path $env:USERPROFILE ".cache") "huggingface" }
$OutputDir = Join-Path (Get-Location).Path "oflo-train-output"
$DataDir = ""

$ForwardArgs = New-Object System.Collections.Generic.List[string]
# Always wrap in @(...) so PowerShell 5.1 never unwraps a 1-argument invocation into a scalar string.
$RawArgs = @($args)

$idx = 0
while ($idx -lt $RawArgs.Count) {
    $arg = [string]$RawArgs[$idx]
    $norm = $arg.TrimStart('-').ToLowerInvariant()

    if ($arg -eq "--help" -or $arg -eq "-h" -or $arg -eq "-Help") {
        Show-Usage
        exit 0
    }
    elseif ($norm -eq "token") {
        [Console]::Error.WriteLine("SECURITY ERROR: Never pass raw cluster tokens via --token on the command line. Use --token-file <path> or the OFLO_CLUSTER_TOKEN environment variable.")
        exit 2
    }
    elseif ($norm -eq "setup-firewall" -or $norm -eq "setupfirewall") {
        $SetupFirewall = $true
        $idx += 1
        continue
    }
    elseif ($norm -eq "oflo-bridge" -or $norm -eq "oflobridge") {
        $OfloBridge = $true
        $idx += 1
        continue
    }
    elseif ($norm -eq "list-nics" -or $norm -eq "listnics") {
        $ListNics = $true
        $idx += 1
        continue
    }
    elseif ($norm -eq "native") {
        $NativeMode = $true
        $idx += 1
        continue
    }
    elseif ($norm -eq "dry-run" -or $norm -eq "dryrun") {
        $DryRun = $true
        $idx += 1
        continue
    }
    elseif ($norm -eq "backend" -and ($idx + 1) -lt $RawArgs.Count) {
        $Backend = [string]$RawArgs[$idx + 1]
        $idx += 2
        continue
    }
    elseif ($norm -eq "image" -and ($idx + 1) -lt $RawArgs.Count) {
        $ImageOverride = [string]$RawArgs[$idx + 1]
        $idx += 2
        continue
    }
    elseif (($norm -eq "token-file" -or $norm -eq "tokenfile") -and ($idx + 1) -lt $RawArgs.Count) {
        $TokenFile = [string]$RawArgs[$idx + 1]
        $idx += 2
        continue
    }
    elseif (($norm -eq "advertise-ip" -or $norm -eq "advertiseip") -and ($idx + 1) -lt $RawArgs.Count) {
        $AdvertiseIp = [string]$RawArgs[$idx + 1]
        $idx += 2
        continue
    }
    elseif (($norm -eq "expected-nodes" -or $norm -eq "expectednodes") -and ($idx + 1) -lt $RawArgs.Count) {
        $ExpectedNodes = [int]$RawArgs[$idx + 1]
        $idx += 2
        continue
    }
    elseif ($norm -eq "parallelism" -and ($idx + 1) -lt $RawArgs.Count) {
        $Parallelism = [string]$RawArgs[$idx + 1]
        $idx += 2
        continue
    }
    elseif (($norm -eq "control-port" -or $norm -eq "controlport") -and ($idx + 1) -lt $RawArgs.Count) {
        $ControlPort = [int]$RawArgs[$idx + 1]
        $idx += 2
        continue
    }
    elseif (($norm -eq "tensor-port" -or $norm -eq "tensorport") -and ($idx + 1) -lt $RawArgs.Count) {
        $TensorPort = [int]$RawArgs[$idx + 1]
        $idx += 2
        continue
    }
    elseif (($norm -eq "telemetry-port" -or $norm -eq "telemetryport") -and ($idx + 1) -lt $RawArgs.Count) {
        $TelemetryPort = [int]$RawArgs[$idx + 1]
        $idx += 2
        continue
    }
    elseif (($norm -eq "oflo-state-dir" -or $norm -eq "oflostatedir") -and ($idx + 1) -lt $RawArgs.Count) {
        $OfloStateDir = [string]$RawArgs[$idx + 1]
        $idx += 2
        continue
    }
    elseif (($norm -eq "oflo-control-url" -or $norm -eq "oflocontrolurl") -and ($idx + 1) -lt $RawArgs.Count) {
        $OfloControlUrl = [string]$RawArgs[$idx + 1]
        $idx += 2
        continue
    }
    elseif (($norm -eq "oflo-ollama-url" -or $norm -eq "ofloollamaurl") -and ($idx + 1) -lt $RawArgs.Count) {
        $OfloOllamaUrl = [string]$RawArgs[$idx + 1]
        $idx += 2
        continue
    }
    elseif (($norm -eq "hf-cache" -or $norm -eq "hfcache") -and ($idx + 1) -lt $RawArgs.Count) {
        $HfCacheDir = [string]$RawArgs[$idx + 1]
        $idx += 2
        continue
    }
    elseif (($norm -eq "output-dir" -or $norm -eq "outputdir") -and ($idx + 1) -lt $RawArgs.Count) {
        $OutputDir = [string]$RawArgs[$idx + 1]
        $idx += 2
        continue
    }
    elseif (($norm -eq "data-dir" -or $norm -eq "datadir") -and ($idx + 1) -lt $RawArgs.Count) {
        $DataDir = [string]$RawArgs[$idx + 1]
        $idx += 2
        continue
    }
    elseif ([string]::IsNullOrWhiteSpace($Subcommand) -and (-not $arg.StartsWith('-'))) {
        $Subcommand = $arg.ToLowerInvariant()
        $idx += 1
        continue
    }
    else {
        $ForwardArgs.Add($arg)
        $idx += 1
    }
}

# ---------------------------------------------------------------------------
# Standalone Actions (--setup-firewall, --list-nics)
# ---------------------------------------------------------------------------
if ($SetupFirewall) {
    Install-WindowsFirewallRules -ControlPort $ControlPort -TensorPort $TensorPort -TelemetryPort $TelemetryPort
    if ([string]::IsNullOrWhiteSpace($Subcommand)) {
        exit 0
    }
}

$RankedNics = @(Get-RankedPhysicalNics)

if ($ListNics) {
    if ($RankedNics.Count -eq 0) {
        Write-Warning "No physical private/link-local IPv4 NICs detected."
    }
    else {
        $RankedNics | Format-Table Rank, LinkClass, IpAddress, LinkSpeedMbps, NicName -AutoSize
    }
    exit 0
}

if ([string]::IsNullOrWhiteSpace($Subcommand)) {
    Show-Usage
    exit 0
}

# ---------------------------------------------------------------------------
# Select Physical NIC, Hardware Backend, and Check Firewall
# ---------------------------------------------------------------------------
$SelectedNic = $null
if ([string]::IsNullOrWhiteSpace($AdvertiseIp)) {
    if ($RankedNics.Count -gt 0) {
        $SelectedNic = $RankedNics[0]
        $AdvertiseIp = $SelectedNic.IpAddress
    }
    else {
        $AdvertiseIp = "127.0.0.1"
    }
}

$ResolvedBackend = Detect-HardwareBackend -RequestedBackend $Backend
$ResolvedImage = if (-not [string]::IsNullOrWhiteSpace($ImageOverride)) { $ImageOverride } else { "oflo-train:$ResolvedBackend" }

$NeedsInboundPorts = @()
if ($Subcommand -eq "up") {
    $NeedsInboundPorts = @($ControlPort, $TensorPort, $TelemetryPort)
}
elseif ($Subcommand -eq "join") {
    # Outbound-only Worker on N=2 and weighted_diloco clusters: ZERO inbound firewall rules required!
    if ($ExpectedNodes -ge 3 -and $Parallelism -ne "weighted_diloco") {
        $NeedsInboundPorts = @($TensorPort)
    }
}

if ($Subcommand -eq "doctor") {
    Write-Host "[oflo-train] Host Backend : $ResolvedBackend (image: $ResolvedImage)"
    Write-Host "[oflo-train] Ranked Physical NICs (direct_ethernet > lan_ethernet > wifi):"
    if ($RankedNics.Count -eq 0) {
        Write-Host "  (none detected)"
    }
    else {
        foreach ($nic in $RankedNics) {
            Write-Host ("  [{0}] {1,-16} {2,-16} {3,5} Mbps  {4}" -f $nic.Rank, $nic.LinkClass, $nic.IpAddress, $nic.LinkSpeedMbps, $nic.NicName)
        }
    }
    $fwAudit = Test-WindowsFirewallPorts -Ports @($ControlPort, $TensorPort, $TelemetryPort)
    if ($fwAudit.Available) {
        Write-Host "[oflo-train] Windows Firewall Audit (Private + Public):"
        foreach ($item in $fwAudit.Details) {
            Write-Host ("  TCP {0}: Private={1}, Public={2}" -f $item.Port, $item.Private, $item.Public)
        }
        if (-not $fwAudit.AllCovered) {
            Write-Warning "Some ports are missing Private or Public inbound rules. Run as Administrator: .\scripts\oflo-train.ps1 --setup-firewall"
        }
    }
}
elseif ($NeedsInboundPorts.Count -gt 0) {
    $fwCheck = Test-WindowsFirewallPorts -Ports $NeedsInboundPorts
    if ($fwCheck.Available -and (-not $fwCheck.AllCovered)) {
        Write-Warning ("Windows Firewall is missing Private and/or Public inbound rules for TCP {0}. Direct-Ethernet (169.254/16) links often classify as Public. Fix as Administrator: .\scripts\oflo-train.ps1 --setup-firewall" -f ($NeedsInboundPorts -join ', '))
    }
}

# ---------------------------------------------------------------------------
# Resolve Cluster Auth Token (Strictly via Env-File, Never Raw CLI Argv)
# ---------------------------------------------------------------------------
$ClusterToken = ""
$NeedsToken = ($Subcommand -eq "up" -or $Subcommand -eq "join" -or $Subcommand -eq "stop" -or $Subcommand -eq "verify-cluster")
if ($NeedsToken) {
    if (-not [string]::IsNullOrWhiteSpace($TokenFile)) {
        if (-not (Test-Path -LiteralPath $TokenFile)) {
            [Console]::Error.WriteLine("Token file not found: $TokenFile")
            exit 1
        }
        $ClusterToken = Read-ClusterTokenFile -Path $TokenFile
        if ([string]::IsNullOrWhiteSpace($ClusterToken)) {
            [Console]::Error.WriteLine("Token file is empty or contains no valid token: $TokenFile")
            exit 1
        }
    }
    elseif (-not [string]::IsNullOrWhiteSpace($env:OFLO_CLUSTER_TOKEN)) {
        $ClusterToken = $env:OFLO_CLUSTER_TOKEN.Trim()
    }
    elseif ($Subcommand -eq "up") {
        $ClusterToken = New-RandomClusterToken
        $generatedPath = Join-Path $OutputDir "cluster.token"
        if (-not $DryRun) {
            New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
            $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
            [System.IO.File]::WriteAllText($generatedPath, $ClusterToken + "`n", $utf8NoBom)
            $identity = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
            $icaclsExe = Get-Command icacls.exe -ErrorAction SilentlyContinue
            if ($null -eq $icaclsExe) {
                Remove-Item -LiteralPath $generatedPath -Force -ErrorAction SilentlyContinue
                throw "icacls.exe is required to restrict cluster token file permissions"
            }
            & $icaclsExe.Source $generatedPath /inheritance:r /grant:r "${identity}:(R,W)" | Out-Null
            if ($LASTEXITCODE -ne 0) {
                Remove-Item -LiteralPath $generatedPath -Force -ErrorAction SilentlyContinue
                throw "Failed to restrict cluster token file permissions on $generatedPath"
            }
        }
        Write-Host "[oflo-train] Generated 256-bit cluster token at $generatedPath (pass --token-file to Workers; never pass on argv)"
    }
    else {
        Write-Error "Cluster auth token required for '$Subcommand'. Supply --token-file <path> or set OFLO_CLUSTER_TOKEN."
        exit 1
    }
}

# ---------------------------------------------------------------------------
# Assemble Container / Native Command and Execute with Guaranteed Cleanup
# ---------------------------------------------------------------------------
$TempEnvFile = ""
$DrainState = $null

try {
    if (-not $DryRun) {
        New-Item -ItemType Directory -Path $HfCacheDir -Force | Out-Null
        New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
        if ($OfloBridge) {
            New-Item -ItemType Directory -Path $OfloStateDir -Force | Out-Null
        }
    }

    if ($OfloBridge -and (-not $DryRun) -and ($Subcommand -eq "up" -or $Subcommand -eq "join")) {
        $DrainState = Invoke-OfloBridgeDrain -ControlUrl $OfloControlUrl -OllamaUrl $OfloOllamaUrl
    }

    $InnerArgs = New-Object System.Collections.Generic.List[string]
    $InnerArgs.Add($Subcommand)

    if ($Subcommand -eq "up") {
        $InnerArgs.Add("--bind-host")
        $InnerArgs.Add("0.0.0.0")
        $InnerArgs.Add("--advertise-ip")
        $InnerArgs.Add($AdvertiseIp)
        $InnerArgs.Add("--control-port")
        $InnerArgs.Add([string]$ControlPort)
        $InnerArgs.Add("--tensor-port")
        $InnerArgs.Add([string]$TensorPort)
        $InnerArgs.Add("--telemetry-port")
        $InnerArgs.Add([string]$TelemetryPort)
        $InnerArgs.Add("--expected-nodes")
        $InnerArgs.Add([string]$ExpectedNodes)
        $InnerArgs.Add("--parallelism")
        $InnerArgs.Add($Parallelism)
        $InnerArgs.Add("--host-pid")
        $InnerArgs.Add([string]$PID)
        $InnerArgs.Add("--output-dir")
        $InnerArgs.Add($(if ($NativeMode) { $OutputDir } else { "/output" }))
        if ($OfloBridge) {
            $stateArg = if ($NativeMode) { $OfloStateDir } else { "/state" }
            $InnerArgs.Add("--oflo-state-dir")
            $InnerArgs.Add($stateArg)
            $inboxHostPath = Join-Path $OfloStateDir "training-inbox.jsonl"
            if (Test-Path -LiteralPath $inboxHostPath) {
                $InnerArgs.Add("--oflo-inbox")
                $InnerArgs.Add($(if ($NativeMode) { $inboxHostPath } else { "/state/training-inbox.jsonl" }))
            }
        }
    }
    elseif ($Subcommand -eq "join") {
        $InnerArgs.Add("--advertise-ip")
        $InnerArgs.Add($AdvertiseIp)
        $InnerArgs.Add("--tensor-port")
        $InnerArgs.Add([string]$TensorPort)
        $InnerArgs.Add("--host-pid")
        $InnerArgs.Add([string]$PID)
        $InnerArgs.Add("--output-dir")
        $InnerArgs.Add($(if ($NativeMode) { $OutputDir } else { "/output" }))
    }

    foreach ($fa in $ForwardArgs) {
        $InnerArgs.Add($fa)
    }

    if ($SelectedNic -ne $null) {
        Write-Host ("[oflo-train] Selected NIC: {0} ({1}, {2} Mbps) -> {3}" -f $SelectedNic.NicName, $SelectedNic.LinkClass, $SelectedNic.LinkSpeedMbps, $AdvertiseIp)
    }

    if ($NativeMode) {
        $venvPy = Join-Path (Join-Path (Join-Path (Join-Path (Join-Path $OffloadRoot "local-aide") "training-staging") ".venv") "Scripts") "python.exe"
        $pyExe = if (Test-Path -LiteralPath $venvPy) { $venvPy } else { "python" }
        $prevPythonPath = $env:PYTHONPATH
        $prevToken = $env:OFLO_CLUSTER_TOKEN
        try {
            $srcDir = Join-Path $ClusterRoot "src"
            $env:PYTHONPATH = if ([string]::IsNullOrWhiteSpace($prevPythonPath)) { $srcDir } else { "$srcDir;$prevPythonPath" }
            if (-not [string]::IsNullOrWhiteSpace($ClusterToken)) {
                $env:OFLO_CLUSTER_TOKEN = $ClusterToken
            }
            $cmdPreview = "$pyExe -m oflo_train.cli " + ($InnerArgs -join " ")
            if ($DryRun) {
                Write-Host "[dry-run] $cmdPreview"
                exit 0
            }
            & $pyExe -m oflo_train.cli @InnerArgs
            exit $LASTEXITCODE
        }
        finally {
            $env:PYTHONPATH = $prevPythonPath
            $env:OFLO_CLUSTER_TOKEN = $prevToken
        }
    }

    $dockerExe = Get-Command docker -ErrorAction SilentlyContinue
    if ($null -eq $dockerExe) {
        Write-Error "Docker CLI not found in PATH. Install Docker Desktop or re-run with --native."
        exit 1
    }

    $DockerArgs = New-Object System.Collections.Generic.List[string]
    $DockerArgs.Add("run")
    $DockerArgs.Add("--rm")
    $DockerArgs.Add("--shm-size=4g")
    $DockerArgs.Add("--name")
    $DockerArgs.Add("oflo-train-$Subcommand-$PID")

    if ($ResolvedBackend -eq "cuda") {
        $DockerArgs.Add("--gpus")
        $DockerArgs.Add("all")
    }

    # Fixed NAT-safe port publishing (Worker is outbound-only when N=2 or weighted_diloco).
    foreach ($p in $NeedsInboundPorts) {
        $DockerArgs.Add("-p")
        $DockerArgs.Add("${p}:${p}")
    }

    if (-not [string]::IsNullOrWhiteSpace($ClusterToken)) {
        if ($DryRun) {
            $DockerArgs.Add("--env-file")
            $DockerArgs.Add("<restricted-temp-token-env-file>")
        }
        else {
            $TempEnvFile = New-RestrictedTokenEnvFile -TokenValue $ClusterToken
            $DockerArgs.Add("--env-file")
            $DockerArgs.Add($TempEnvFile)
        }
    }

    $DockerArgs.Add("-v")
    $DockerArgs.Add("${HfCacheDir}:/cache/huggingface")
    $DockerArgs.Add("-v")
    $DockerArgs.Add("${OutputDir}:/output")

    if ($OfloBridge) {
        $DockerArgs.Add("-v")
        $DockerArgs.Add("${OfloStateDir}:/state")
    }
    if (-not [string]::IsNullOrWhiteSpace($DataDir)) {
        $DockerArgs.Add("-v")
        $DockerArgs.Add("${DataDir}:/data:ro")
    }

    $DockerArgs.Add($ResolvedImage)
    foreach ($ia in $InnerArgs) {
        $DockerArgs.Add($ia)
    }

    if ($DryRun) {
        Write-Host ("[dry-run] docker " + ($DockerArgs -join " "))
        exit 0
    }

    & $dockerExe.Source @DockerArgs
    exit $LASTEXITCODE
}
finally {
    Remove-RestrictedTokenEnvFile -EnvFilePath $TempEnvFile
    if ($null -ne $DrainState) {
        Invoke-OfloBridgeRestore -DrainState $DrainState
    }
}
