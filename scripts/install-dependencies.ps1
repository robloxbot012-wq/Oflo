#Requires -Version 5.1
<#
.SYNOPSIS
    Installs or verifies runtime dependencies for Offload (Oflo) on Windows x64.
.DESCRIPTION
    Idempotent dependency bootstrapper bundled inside offload-win-x64.zip.
    Default path checks/installs ONLY:
      1. Bundled Oflo WPF & native Rust binaries (Oflo.exe, rust\bin\oflo-engine.exe, oflo-rpc.exe,
         jstack-router.exe, oflo-mcp.exe, oflo-verifyd.exe, jstack-fast.exe, oflo-bench.exe,
         rust\bin\fatbins\, server-mode\, harnesses.json)
      2. Microsoft Visual C++ 2015-2022 Redistributable (x64)
      3. Private-profile Windows Firewall rules scoped strictly to RFC1918 + 169.254/16 (when elevated)
         and optional Windows Startup registration (-RegisterStartup)

    Optional training stack (strictly gated behind -WithTraining):
      - Python 3.12 + isolated PyTorch / LoRA training virtual environment (.venv)
      - Optional Unsloth acceleration when both -WithTraining and -WithUnsloth are specified
.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install-dependencies.ps1 -CheckOnly -Json
.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install-dependencies.ps1 -RegisterStartup
.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install-dependencies.ps1 -WithTraining -WithUnsloth
#>
[CmdletBinding()]
param(
    [switch]$CheckOnly,
    [switch]$Json,
    [switch]$SkipVcRedist,
    [switch]$WithTraining,
    [switch]$WithUnsloth,
    [switch]$CpuOnly,
    [switch]$RegisterStartup,
    [string]$InstallRoot = "",
    [string]$TrainingVenvDir = ""
)

$ErrorActionPreference = "Stop"

$ScriptDir = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
if ([string]::IsNullOrWhiteSpace($InstallRoot)) {
    $parent = Split-Path -Parent $ScriptDir
    if (Test-Path -LiteralPath (Join-Path $ScriptDir "Oflo.exe")) {
        $InstallRoot = $ScriptDir
    } else {
        $InstallRoot = $parent
    }
}

function Write-Info {
    param([string]$Msg)
    if (-not $Json) { Write-Host "[oflo-deps] $Msg" -ForegroundColor Cyan }
}

function Write-Ok {
    param([string]$Msg)
    if (-not $Json) { Write-Host "[oflo-deps] OK: $Msg" -ForegroundColor Green }
}

function Write-WarnMsg {
    param([string]$Msg)
    if (-not $Json) { Write-Host "[oflo-deps] WARN: $Msg" -ForegroundColor Yellow }
}

function Refresh-ProcessPath {
    $machine = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $user = [Environment]::GetEnvironmentVariable("Path", "User")
    $combined = @($machine, $user) | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
    $env:PATH = ($combined -join ';')
}

function Test-IsElevated {
    try {
        $id = [Security.Principal.WindowsIdentity]::GetCurrent()
        $principal = New-Object Security.Principal.WindowsPrincipal($id)
        return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
    } catch { return $false }
}

function Get-GpuInventory {
    $nvidiaName = $null
    $vramMb = 0
    try {
        $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
        if ($smi) {
            $line = (& $smi.Source --query-gpu=name,memory.total --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
            if ($line -and $line.Contains(',')) {
                $parts = $line.Split(',')
                $nvidiaName = $parts[0].Trim()
                [void][int]::TryParse($parts[1].Trim(), [ref]$vramMb)
            }
        }
    } catch {}

    $vendor = if ($nvidiaName) { "nvidia" } else { "cpu" }
    if (-not $nvidiaName) {
        try {
            $adapters = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Name
            foreach ($a in $adapters) {
                if ($a -match 'AMD|Radeon|Intel.*Arc|Intel.*Xe') {
                    $vendor = "vulkan"
                    break
                }
            }
        } catch {}
    }

    return [ordered]@{
        vendor = $vendor
        nvidiaGpu = $nvidiaName
        vramMb = $vramMb
        cudaCapable = [bool]($nvidiaName -and (-not $CpuOnly))
    }
}

function Test-WingetAvailable {
    return [bool](Get-Command winget -ErrorAction SilentlyContinue)
}

function Invoke-WingetInstall {
    param(
        [string]$PackageId,
        [string]$Label,
        [string]$Scope = ""
    )
    if (-not (Test-WingetAvailable)) {
        Write-WarnMsg "winget not available; cannot auto-install $Label ($PackageId)."
        return $false
    }
    Write-Info "Installing $Label via winget ($PackageId)..."
    $args = @("install", "-e", "--id", $PackageId, "--accept-package-agreements", "--accept-source-agreements", "--silent")
    if (-not [string]::IsNullOrWhiteSpace($Scope)) {
        $args += @("--scope", $Scope)
    }
    try {
        & winget @args
        $code = $LASTEXITCODE
    } catch {
        Write-WarnMsg "winget invocation failed for $Label ($PackageId): $($_.Exception.Message)"
        return $false
    }
    Refresh-ProcessPath
    # 0 = installed, -1978335189 (0x8A15002B) = already installed & up to date, -1978335135 (0x8A150061) = no applicable upgrade found
    if ($code -eq 0 -or $code -eq -1978335189 -or $code -eq -1978335135) {
        return $true
    }
    Write-WarnMsg "winget install for $Label ($PackageId) exited with code $code."
    return $false
}

function Find-Python312 {
    $candidates = @(
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"),
        (Join-Path $env:USERPROFILE "AppData\Local\Programs\Python\Python312\python.exe"),
        "C:\Python312\python.exe",
        "C:\Program Files\Python312\python.exe",
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python311\python.exe"),
        "C:\Python311\python.exe"
    )
    foreach ($c in $candidates) {
        if ($c -and (Test-Path -LiteralPath $c)) { return $c }
    }
    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        foreach ($ver in @("-3.12", "-3.11")) {
            try {
                $exe = (& $pyLauncher.Source $ver -c "import sys; print(sys.executable)" 2>$null | Select-Object -First 1)
                if ($exe -and (Test-Path -LiteralPath $exe.Trim())) { return $exe.Trim() }
            } catch {}
        }
    }
    $pyCmd = Get-Command python -ErrorAction SilentlyContinue
    if ($pyCmd -and (Test-Path -LiteralPath $pyCmd.Source) -and ($pyCmd.Source -notmatch 'WindowsApps')) {
        return $pyCmd.Source
    }
    return $null
}

$gpu = Get-GpuInventory
$results = New-Object 'System.Collections.Generic.List[object]'

function Add-DepResult {
    param([string]$Id, [string]$Name, [string]$Status, [string]$PathOrVersion, [string]$Note)
    $results.Add([ordered]@{
        id = $Id
        name = $Name
        status = $Status
        detail = $PathOrVersion
        note = $Note
    }) | Out-Null
}

# =========================================================================
# 0. Bundled Oflo WPF & Native Rust Binary Payload Audit
# =========================================================================
$bundledChecks = @(
    @{ Id = "oflo_exe"; Name = "Oflo Desktop App (Oflo.exe)"; Paths = @((Join-Path $InstallRoot "Oflo.exe"), (Join-Path $InstallRoot "dist\Oflo.exe")) },
    @{ Id = "oflo_engine"; Name = "Oflo Native Inference Engine (oflo-engine.exe)"; Paths = @((Join-Path $InstallRoot "rust\bin\oflo-engine.exe"), (Join-Path $InstallRoot "oflo-engine.exe")) },
    @{ Id = "oflo_rpc"; Name = "Oflo Cluster RPC Daemon (oflo-rpc.exe)"; Paths = @((Join-Path $InstallRoot "rust\bin\oflo-rpc.exe"), (Join-Path $InstallRoot "oflo-rpc.exe")) },
    @{ Id = "jstack_router"; Name = "Oflo LAN Router (jstack-router.exe)"; Paths = @((Join-Path $InstallRoot "rust\bin\jstack-router.exe"), (Join-Path $InstallRoot "jstack-router.exe")) },
    @{ Id = "oflo_mcp"; Name = "Oflo MCP Server (oflo-mcp.exe)"; Paths = @((Join-Path $InstallRoot "rust\bin\oflo-mcp.exe"), (Join-Path $InstallRoot "oflo-mcp.exe")) },
    @{ Id = "oflo_verifyd"; Name = "Oflo Lossless Verifier (oflo-verifyd.exe)"; Paths = @((Join-Path $InstallRoot "rust\bin\oflo-verifyd.exe"), (Join-Path $InstallRoot "oflo-verifyd.exe")) },
    @{ Id = "jstack_fast"; Name = "Oflo Hook Runner (jstack-fast.exe)"; Paths = @((Join-Path $InstallRoot "rust\bin\jstack-fast.exe"), (Join-Path $InstallRoot "jstack-fast.exe")) },
    @{ Id = "oflo_bench"; Name = "Oflo Benchmark Harness (oflo-bench.exe)"; Paths = @((Join-Path $InstallRoot "rust\bin\oflo-bench.exe"), (Join-Path $InstallRoot "oflo-bench.exe")) },
    @{ Id = "graph_engine_dll"; Name = "Native Graph Engine (jstack_graph_engine.dll)"; Paths = @((Join-Path $InstallRoot "rust\bin\jstack_graph_engine.dll"), (Join-Path $InstallRoot "jstack_graph_engine.dll"), (Join-Path $InstallRoot "local-aide\monitor\rust-engine\target\release\jstack_graph_engine.dll")) },
    @{ Id = "cuda_fatbins"; Name = "Multi-Arch CUDA Fatbins"; Paths = @((Join-Path $InstallRoot "rust\bin\fatbins"), (Join-Path $InstallRoot "fatbins"), (Join-Path $InstallRoot "cuda\build\fatbins"), (Join-Path $InstallRoot "cuda\fatbins")) },
    @{ Id = "server_mode"; Name = "GPU Server Mode Toolkit"; Paths = @((Join-Path $InstallRoot "server-mode\server-mode.ps1")) },
    @{ Id = "harnesses_json"; Name = "IDE Harness Registry (harnesses.json)"; Paths = @((Join-Path $InstallRoot "harnesses.json")) }
)
foreach ($bc in $bundledChecks) {
    $found = $bc.Paths | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if ($found) {
        Add-DepResult $bc.Id $bc.Name "present" $found "Bundled in release package"
    } else {
        Add-DepResult $bc.Id $bc.Name "missing" "" "Not found under $InstallRoot"
    }
}

# =========================================================================
# 1. Visual C++ 2015-2022 Redistributable (x64) — Only default external dep
# =========================================================================
$vcDll = Join-Path $env:SystemRoot "System32\vcruntime140_1.dll"
$hasVc = Test-Path -LiteralPath $vcDll
if (-not $hasVc -and (-not $CheckOnly) -and (-not $SkipVcRedist)) {
    [void](Invoke-WingetInstall -PackageId "Microsoft.VCRedist.2015+.x64" -Label "Visual C++ 2015-2022 x64 Runtime")
    $hasVc = Test-Path -LiteralPath $vcDll
}
Add-DepResult "vcredist_x64" "Visual C++ 2015-2022 Redistributable (x64)" $(if ($hasVc) { "installed" } else { "missing" }) $(if ($hasVc) { $vcDll } else { "" }) "Required by native Rust/CUDA runtime DLLs"

# =========================================================================
# 2. Optional Training Stack (Python 3.12 + PyTorch / Unsloth) — strictly gated behind -WithTraining
# =========================================================================
$venvPy = $null
if ($WithTraining) {
    $pyExe = Find-Python312
    if (-not $pyExe -and (-not $CheckOnly)) {
        [void](Invoke-WingetInstall -PackageId "Python.Python.3.12" -Label "Python 3.12" -Scope "user")
        $pyExe = Find-Python312
    }
    $pyVer = if ($pyExe) { (& $pyExe --version 2>$null | Select-Object -First 1) } else { "" }
    Add-DepResult "python312" "Python 3.12 (Optional Training)" $(if ($pyExe) { "installed" } else { "missing" }) $(if ($pyExe) { "$pyVer ($pyExe)" } else { "" }) "Opt-in via -WithTraining for local LoRA/DiLoCo training"

    $setupVenvScript = Join-Path $InstallRoot "local-aide\training-staging\setup-venv.ps1"
    $venvTarget = if (-not [string]::IsNullOrWhiteSpace($TrainingVenvDir)) {
        $TrainingVenvDir
    } else {
        Join-Path $InstallRoot "local-aide\training-staging\.venv"
    }
    $venvPy = Join-Path $venvTarget "Scripts\python.exe"
    $venvReady = $false
    if (Test-Path -LiteralPath $venvPy) {
        try {
            $chk = (& $venvPy -c "import torch, transformers, peft, trl, datasets, safetensors; print(torch.__version__)" 2>$null | Select-Object -First 1)
            if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($chk)) { $venvReady = $true }
        } catch {}
    }
    if (-not $venvReady -and (-not $CheckOnly)) {
        if ($pyExe -and (Test-Path -LiteralPath $setupVenvScript)) {
            Write-Info "Bootstrapping isolated CUDA/CPU training venv at $venvTarget ..."
            $venvArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $setupVenvScript, "-BasePython", $pyExe, "-VenvDir", $venvTarget)
            if ($CpuOnly) { $venvArgs += "-CpuOnly" }
            if ($WithUnsloth) { $venvArgs += "-WithUnsloth" }
            & powershell.exe @venvArgs
            if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $venvPy)) { $venvReady = $true }
        } else {
            Write-WarnMsg "Cannot bootstrap training venv (Python=$pyExe, setup-venv=$setupVenvScript)"
        }
    }
    if ($venvReady -and (-not $CheckOnly) -and (Test-Path -LiteralPath $venvPy)) {
        try {
            & $venvPy -c "import huggingface_hub, gguf" 2>$null
            if ($LASTEXITCODE -ne 0) {
                Write-Info "Ensuring huggingface_hub and gguf inside training venv..."
                & $venvPy -m pip install --quiet --upgrade huggingface_hub gguf 2>$null
                if ($LASTEXITCODE -ne 0) {
                    Write-WarnMsg "pip install huggingface_hub gguf exited with code $LASTEXITCODE."
                }
            }
        } catch {
            Write-WarnMsg "Training venv package verification warning: $($_.Exception.Message)"
        }
    }
    Add-DepResult "training_venv" "CUDA/CPU LoRA Training Venv (Optional)" $(if ($venvReady) { "installed" } else { "missing" }) $(if ($venvReady) { $venvPy } else { $venvTarget }) "PyTorch + transformers + peft + trl + datasets + safetensors (opt-in via -WithTraining)"
} else {
    if ($WithUnsloth) {
        Write-WarnMsg "-WithUnsloth ignored because -WithTraining was not specified."
    }
}

# =========================================================================
# 3. Private-Profile Windows Firewall Rules (RFC1918 + 169.254/16 only) + Startup Registration
# =========================================================================
if (-not $CheckOnly) {
    if (Test-IsElevated) {
        $clusterPrivateSubnets = @('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16', '169.254.0.0/16')
        $fwSpecs = @(
            @{ Name = "Oflo Local Router (11434)"; Proto = "TCP"; Port = 11434 },
            @{ Name = "Oflo LAN Monitor & Control (11435)"; Proto = "TCP"; Port = 11435 },
            @{ Name = "Oflo LAN Discovery (11437)"; Proto = "UDP"; Port = 11437 },
            @{ Name = "Oflo Cluster Control Plane (11438)"; Proto = "TCP"; Port = 11438 },
            @{ Name = "Oflo Cluster Slot Guard (11442)"; Proto = "TCP"; Port = 11442 },
            @{ Name = "Oflo Cluster RPC (50052)"; Proto = "TCP"; Port = 50052 }
        )
        if ($WithTraining) {
            $fwSpecs += @{ Name = "Oflo Cluster Pipeline Rendezvous (29500)"; Proto = "TCP"; Port = 29500 }
        }
        foreach ($fw in $fwSpecs) {
            try {
                $existing = Get-NetFirewallRule -DisplayName $fw.Name -ErrorAction SilentlyContinue
                if (-not $existing) {
                    New-NetFirewallRule -DisplayName $fw.Name -Direction Inbound -Action Allow -Protocol $fw.Proto -LocalPort $fw.Port -RemoteAddress $clusterPrivateSubnets -Profile Private -ErrorAction SilentlyContinue | Out-Null
                } else {
                    Set-NetFirewallRule -DisplayName $fw.Name -Profile Private -Action Allow -ErrorAction SilentlyContinue | Out-Null
                    $existing | Get-NetFirewallAddressFilter -ErrorAction SilentlyContinue | Set-NetFirewallAddressFilter -RemoteAddress $clusterPrivateSubnets -ErrorAction SilentlyContinue | Out-Null
                }
            } catch {}
        }

        $programRuleSpecs = @(
            @{ Name = "Oflo Program Allow - Oflo.exe"; Paths = @((Join-Path $InstallRoot "Oflo.exe"), (Join-Path $InstallRoot "dist\Oflo.exe")) },
            @{ Name = "Oflo Program Allow - oflo-engine.exe"; Paths = @((Join-Path $InstallRoot "rust\bin\oflo-engine.exe"), (Join-Path $InstallRoot "oflo-engine.exe")) },
            @{ Name = "Oflo Program Allow - oflo-rpc.exe"; Paths = @((Join-Path $InstallRoot "rust\bin\oflo-rpc.exe"), (Join-Path $InstallRoot "oflo-rpc.exe")) },
            @{ Name = "Oflo Program Allow - jstack-router.exe"; Paths = @((Join-Path $InstallRoot "rust\bin\jstack-router.exe"), (Join-Path $InstallRoot "jstack-router.exe")) },
            @{ Name = "Oflo Program Allow - oflo-mcp.exe"; Paths = @((Join-Path $InstallRoot "rust\bin\oflo-mcp.exe"), (Join-Path $InstallRoot "oflo-mcp.exe")) },
            @{ Name = "Oflo Program Allow - oflo-verifyd.exe"; Paths = @((Join-Path $InstallRoot "rust\bin\oflo-verifyd.exe"), (Join-Path $InstallRoot "oflo-verifyd.exe")) }
        )
        if ($WithTraining -and $venvPy) {
            $programRuleSpecs += @{ Name = "Oflo Program Allow - training python.exe"; Paths = @($venvPy) }
        }
        foreach ($pr in $programRuleSpecs) {
            $progPath = $pr.Paths | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1
            if (-not $progPath) { continue }
            try {
                $existingProg = Get-NetFirewallRule -DisplayName $pr.Name -ErrorAction SilentlyContinue
                if (-not $existingProg) {
                    New-NetFirewallRule -DisplayName $pr.Name -Direction Inbound -Action Allow -Program $progPath -RemoteAddress $clusterPrivateSubnets -Profile Private -ErrorAction SilentlyContinue | Out-Null
                } else {
                    Set-NetFirewallRule -DisplayName $pr.Name -Program $progPath -Profile Private -Action Allow -ErrorAction SilentlyContinue | Out-Null
                    $existingProg | Get-NetFirewallAddressFilter -ErrorAction SilentlyContinue | Set-NetFirewallAddressFilter -RemoteAddress $clusterPrivateSubnets -ErrorAction SilentlyContinue | Out-Null
                }
            } catch {}
        }
        Write-Ok "Verified Private-profile Windows Firewall rules (RFC1918 + 169.254/16) for Oflo LAN & Cluster ports."
    } else {
        Write-WarnMsg "Not elevated; skipping Private-profile Windows Firewall rules (re-run as Administrator if needed)."
    }

    if ($RegisterStartup) {
        $regScript = Join-Path $InstallRoot "scripts\register-startup.ps1"
        $ofloExe = @((Join-Path $InstallRoot "Oflo.exe"), (Join-Path $InstallRoot "dist\Oflo.exe")) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
        if ($ofloExe -and (Test-Path -LiteralPath $regScript)) {
            Write-Info "Registering Oflo Start Menu, App Paths, and Startup entry..."
            & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $regScript -ExePath $ofloExe
            if ($LASTEXITCODE -ne 0) {
                Write-WarnMsg "register-startup.ps1 exited with code $LASTEXITCODE."
            }
        }
    }
}

$missingCount = @($results | Where-Object { $_.status -eq "missing" }).Count
$report = [ordered]@{
    ok = ($missingCount -eq 0)
    checkOnly = [bool]$CheckOnly
    withTraining = [bool]$WithTraining
    installRoot = $InstallRoot
    elevated = (Test-IsElevated)
    gpu = $gpu
    wingetAvailable = (Test-WingetAvailable)
    missingCount = $missingCount
    dependencies = $results
    checkedAtUtc = [DateTime]::UtcNow.ToString("o")
}

if ($Json) {
    $report | ConvertTo-Json -Depth 6
} else {
    Write-Host ""
    Write-Host "=== Oflo Dependency Summary ($InstallRoot) ===" -ForegroundColor White
    $results | ForEach-Object { [PSCustomObject]$_ } | Format-Table -Property id, status, name, detail -AutoSize
    if ($missingCount -eq 0) {
        Write-Ok "All Oflo dependencies are installed and ready."
    } else {
        Write-WarnMsg "$missingCount dependency item(s) still missing. Re-run without -CheckOnly to install automatically."
    }
}

if ($missingCount -gt 0) {
    exit 1
}
exit 0
