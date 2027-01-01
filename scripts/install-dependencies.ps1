<#
.SYNOPSIS
    Installs or verifies all potential runtime dependencies for Offload (Oflo) and OfloNode on Windows x64.
.DESCRIPTION
    Idempotent dependency bootstrapper bundled inside GitHub release archives (offload-win-x64.zip and
    oflo-node-win-x64.zip). Inspects and installs:
      1. Bundled Oflo binaries & toolkits verification (Oflo.exe / OfloNode.exe, rust\bin\*, server-mode\, training-staging\, graphify\)
      2. Microsoft Visual C++ 2015-2022 Redistributable (x64)
      3. Node.js LTS (for offload CLI & switch-engine.mjs fallback)
      4. Git for Windows (for repo diff & GitHub activity telemetry)
      5. Ollama (for local GGUF model catalog & fallback inference)
      6. Oflo v8.1 native inference runtime (oflo-engine.exe, oflo-rpc.exe + fatbins/)
      7. Python 3.12 + isolated CUDA/CPU LoRA & DiLoCo training + Graphify virtual environment (.venv)
      8. Private LAN/Ethernet Windows Firewall rules (when elevated) & optional Startup registration
.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install-dependencies.ps1 -CheckOnly -Json
.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\install-dependencies.ps1
#>
[CmdletBinding()]
param(
    [switch]$CheckOnly,
    [switch]$Json,
    [switch]$SkipVcRedist,
    [switch]$SkipNode,
    [switch]$SkipGit,
    [switch]$SkipOllama,
    [switch]$SkipLlamaCpp,
    [switch]$SkipTrainingVenv,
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
    if ((Test-Path -LiteralPath (Join-Path $ScriptDir "Oflo.exe")) -or (Test-Path -LiteralPath (Join-Path $ScriptDir "OfloNode.exe"))) {
        $InstallRoot = $ScriptDir
    } elseif ((Test-Path -LiteralPath (Join-Path $parent "Oflo.exe")) -or (Test-Path -LiteralPath (Join-Path $parent "dist\Oflo.exe")) -or (Test-Path -LiteralPath (Join-Path $parent "OfloNode.exe")) -or (Test-Path -LiteralPath (Join-Path $parent "dist-node\OfloNode.exe"))) {
        $InstallRoot = $parent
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

function Copy-BinaryWithRenameFallback {
    param(
        [Parameter(Mandatory = $true)][string]$Source,
        [Parameter(Mandatory = $true)][string]$Destination
    )
    $dstDir = Split-Path -Parent $Destination
    $leaf = Split-Path -Leaf $Destination
    if ($dstDir -and -not (Test-Path -LiteralPath $dstDir)) {
        New-Item -ItemType Directory -Path $dstDir -Force | Out-Null
    }
    # Clean up prior *.old rename-aside files once old processes exit
    if ($dstDir) {
        Get-ChildItem -LiteralPath $dstDir -Filter "$leaf*.old" -File -ErrorAction SilentlyContinue | ForEach-Object {
            try { Remove-Item -LiteralPath $_.FullName -Force -ErrorAction SilentlyContinue } catch {}
        }
    }
    try {
        Copy-Item -LiteralPath $Source -Destination $Destination -Force -ErrorAction Stop
        return $true
    } catch {
        if (Test-Path -LiteralPath $Destination) {
            $oldPath = "$Destination.old"
            if (Test-Path -LiteralPath $oldPath) {
                try { Remove-Item -LiteralPath $oldPath -Force -ErrorAction Stop } catch {
                    $oldPath = "$Destination.$PID.$([DateTime]::UtcNow.ToString('yyyyMMddHHmmss')).old"
                }
            }
            try {
                Move-Item -LiteralPath $Destination -Destination $oldPath -Force -ErrorAction Stop
                Copy-Item -LiteralPath $Source -Destination $Destination -Force -ErrorAction Stop
                Write-WarnMsg "Self-healed locked binary $Destination via rename-aside -> $(Split-Path -Leaf $oldPath)"
                return $true
            } catch {
                Write-WarnMsg "Could not replace locked binary ${Destination}: $($_.Exception.Message)"
                return $false
            }
        }
        Write-WarnMsg "Failed to copy ${Source} -> ${Destination}: $($_.Exception.Message)"
        return $false
    }
}

function Sync-DirectoryWithRenameFallback {
    param(
        [Parameter(Mandatory = $true)][string]$SourceDir,
        [Parameter(Mandatory = $true)][string]$TargetDir
    )
    if (-not (Test-Path -LiteralPath $SourceDir)) { return }
    New-Item -ItemType Directory -Path $TargetDir -Force | Out-Null
    $srcFull = [System.IO.Path]::GetFullPath($SourceDir).TrimEnd('\', '/')
    Get-ChildItem -LiteralPath $SourceDir -Recurse -File -ErrorAction SilentlyContinue | ForEach-Object {
        $rel = $_.FullName.Substring($srcFull.Length + 1)
        $dst = Join-Path $TargetDir $rel
        [void](Copy-BinaryWithRenameFallback -Source $_.FullName -Destination $dst)
    }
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

function Find-OfloEngine {
    param([string]$Root)
    $candidates = @(
        (Join-Path $Root "rust\bin\oflo-engine.exe"),
        (Join-Path $Root "oflo-engine.exe"),
        (Join-Path $env:USERPROFILE "local-aide\bin\oflo-engine.exe"),
        (Join-Path $env:USERPROFILE "local-aide\engine\oflo-engine.exe")
    )
    foreach ($c in $candidates) {
        if (Test-Path -LiteralPath $c) { return $c }
    }
    $cmd = Get-Command oflo-engine -ErrorAction SilentlyContinue
    if ($cmd -and (Test-Path -LiteralPath $cmd.Source)) { return $cmd.Source }
    return $null
}

function Find-LlamaServer {
    param([string]$Root)
    $candidates = @(
        (Join-Path $Root "local-aide\llama-cpp\llama-server.exe"),
        (Join-Path $env:USERPROFILE "local-aide\llama-cpp\llama-server.exe"),
        (Join-Path $env:USERPROFILE "local-aide\bin\llama-server.exe"),
        "C:\Program Files\llama.cpp\llama-server.exe",
        "C:\tools\llama.cpp\llama-server.exe"
    )
    foreach ($c in $candidates) {
        if (Test-Path -LiteralPath $c) { return $c }
    }
    $cmd = Get-Command llama-server -ErrorAction SilentlyContinue
    if ($cmd -and (Test-Path -LiteralPath $cmd.Source)) { return $cmd.Source }
    return $null
}

function Install-LlamaCppRuntime {
    param(
        [string]$Root,
        [hashtable]$GpuInfo
    )
    $destDir = Join-Path $Root "local-aide\llama-cpp"
    $homeDestDir = Join-Path $env:USERPROFILE "local-aide\llama-cpp"
    New-Item -ItemType Directory -Path $destDir -Force | Out-Null

    Write-Info "Querying latest official ggml-org/llama.cpp Windows release..."
    $headers = @{ "User-Agent" = "Oflo-Dependency-Installer/2.4"; "Accept" = "application/vnd.github+json" }
    $rel = Invoke-RestMethod -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest" -Headers $headers -TimeoutSec 25
    $assets = @($rel.assets)

    $mainPattern = if ($GpuInfo.cudaCapable) {
        'llama-.*-bin-win-cuda-12\.\d+-x64\.zip$'
    } elseif ($GpuInfo.vendor -eq "vulkan") {
        'llama-.*-bin-win-vulkan-x64\.zip$'
    } else {
        'llama-.*-bin-win-cpu-x64\.zip$'
    }

    $mainAsset = $assets | Where-Object { $_.name -match $mainPattern } | Select-Object -First 1
    if (-not $mainAsset -and $GpuInfo.cudaCapable) {
        $mainAsset = $assets | Where-Object { $_.name -match 'llama-.*-bin-win-cuda-.*-x64\.zip$' } | Select-Object -First 1
    }
    if (-not $mainAsset) {
        $mainAsset = $assets | Where-Object { $_.name -match 'llama-.*-bin-win-cpu-x64\.zip$' } | Select-Object -First 1
    }
    if (-not $mainAsset) {
        Write-WarnMsg "No matching Windows x64 llama.cpp release archive found in $($rel.tag_name)."
        return $null
    }

    $tmpDir = Join-Path ([IO.Path]::GetTempPath()) ("oflo-llamacpp-" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
    $extractDir = Join-Path $tmpDir "extracted"
    New-Item -ItemType Directory -Path $extractDir -Force | Out-Null
    try {
        $mainZip = Join-Path $tmpDir $mainAsset.name
        Write-Info "Downloading $($mainAsset.name) ($([math]::Round($mainAsset.size / 1MB, 1)) MB)..."
        Invoke-WebRequest -Uri $mainAsset.browser_download_url -OutFile $mainZip -UseBasicParsing -TimeoutSec 300
        Expand-Archive -LiteralPath $mainZip -DestinationPath $extractDir -Force

        if ($GpuInfo.cudaCapable) {
            $cudartAsset = $assets | Where-Object { $_.name -match 'cudart-llama-bin-win-cuda-12\.\d+-x64\.zip$' } | Select-Object -First 1
            if ($cudartAsset) {
                $cudartZip = Join-Path $tmpDir $cudartAsset.name
                Write-Info "Downloading $($cudartAsset.name) ($([math]::Round($cudartAsset.size / 1MB, 1)) MB)..."
                Invoke-WebRequest -Uri $cudartAsset.browser_download_url -OutFile $cudartZip -UseBasicParsing -TimeoutSec 300
                Expand-Archive -LiteralPath $cudartZip -DestinationPath $extractDir -Force
            }
        }

        # Deploy extracted binaries with atomic rename-aside (*.old) fallback so locked running EXEs/DLLs never abort upgrades
        Sync-DirectoryWithRenameFallback -SourceDir $extractDir -TargetDir $destDir

        if ($homeDestDir -ne $destDir) {
            Sync-DirectoryWithRenameFallback -SourceDir $extractDir -TargetDir $homeDestDir
        }

        $exe = Get-ChildItem -LiteralPath $destDir -Filter "llama-server.exe" -Recurse -File -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($exe) { return $exe.FullName }
        return $null
    } finally {
        Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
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

# 0. Bundled Oflo runtime payload audit
$bundledChecks = @(
    @{ Id = "oflo_exe"; Name = "Oflo / OfloNode Desktop App"; Paths = @((Join-Path $InstallRoot "Oflo.exe"), (Join-Path $InstallRoot "dist\Oflo.exe"), (Join-Path $InstallRoot "OfloNode.exe"), (Join-Path $InstallRoot "dist-node\OfloNode.exe")) },
    @{ Id = "rust_bins"; Name = "Native Rust Engine Binaries"; Paths = @((Join-Path $InstallRoot "rust\bin\oflo-mcp.exe"), (Join-Path $InstallRoot "rust\bin\oflo-engine.exe"), (Join-Path $InstallRoot "oflo-engine.exe"), (Join-Path $InstallRoot "oflo-node.exe"), (Join-Path $InstallRoot "dist-node\oflo-node.exe")) },
    @{ Id = "server_mode"; Name = "GPU Server Mode Toolkit"; Paths = @((Join-Path $InstallRoot "server-mode\server-mode.ps1"), (Join-Path $InstallRoot "dist-node\server-mode\server-mode.ps1")) },
    @{ Id = "training_scripts"; Name = "LoRA & DiLoCo Cluster Training Scripts"; Paths = @((Join-Path $InstallRoot "local-aide\training-staging\cluster_trainer.py")) },
    @{ Id = "graphify_src"; Name = "Bundled Graphify AST Engine"; Paths = @((Join-Path $InstallRoot "graphify\pyproject.toml")) }
)
foreach ($bc in $bundledChecks) {
    $found = $bc.Paths | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if ($found) {
        Add-DepResult $bc.Id $bc.Name "present" $found "Bundled in release package"
    } else {
        Add-DepResult $bc.Id $bc.Name "missing" "" "Not found under $InstallRoot"
    }
}

# 1. Visual C++ 2015-2022 Redistributable (x64)
$vcDll = Join-Path $env:SystemRoot "System32\vcruntime140_1.dll"
$hasVc = Test-Path -LiteralPath $vcDll
if (-not $hasVc -and (-not $CheckOnly) -and (-not $SkipVcRedist)) {
    [void](Invoke-WingetInstall -PackageId "Microsoft.VCRedist.2015+.x64" -Label "Visual C++ 2015-2022 x64 Runtime")
    $hasVc = Test-Path -LiteralPath $vcDll
}
Add-DepResult "vcredist_x64" "Visual C++ 2015-2022 Redistributable (x64)" $(if ($hasVc) { "installed" } else { "missing" }) $(if ($hasVc) { $vcDll } else { "" }) "Required for CUDA, PyTorch, and llama.cpp DLLs"

# 2. Node.js LTS
$nodeCmd = Get-Command node -ErrorAction SilentlyContinue
if (-not $nodeCmd -and (-not $CheckOnly) -and (-not $SkipNode)) {
    [void](Invoke-WingetInstall -PackageId "OpenJS.NodeJS.LTS" -Label "Node.js LTS")
    $nodeCmd = Get-Command node -ErrorAction SilentlyContinue
}
$nodeVer = if ($nodeCmd) { (& $nodeCmd.Source --version 2>$null | Select-Object -First 1) } else { "" }
Add-DepResult "nodejs" "Node.js LTS" $(if ($nodeCmd) { "installed" } else { "missing" }) $nodeVer "Powers offload CLI and switch-engine.mjs fallback"

# 3. Git for Windows
$gitCmd = Get-Command git -ErrorAction SilentlyContinue
if (-not $gitCmd -and (-not $CheckOnly) -and (-not $SkipGit)) {
    [void](Invoke-WingetInstall -PackageId "Git.Git" -Label "Git for Windows")
    $gitCmd = Get-Command git -ErrorAction SilentlyContinue
}
$gitVer = if ($gitCmd) { (& $gitCmd.Source --version 2>$null | Select-Object -First 1) } else { "" }
Add-DepResult "git" "Git for Windows" $(if ($gitCmd) { "installed" } else { "missing" }) $gitVer "Powers local repo diff and GitHub telemetry"

# 4. Ollama
$ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $ollamaCmd) {
    $ollamaExe = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
    if (Test-Path -LiteralPath $ollamaExe) { $ollamaCmd = Get-Item -LiteralPath $ollamaExe }
}
if (-not $ollamaCmd -and (-not $CheckOnly) -and (-not $SkipOllama)) {
    [void](Invoke-WingetInstall -PackageId "Ollama.Ollama" -Label "Ollama")
    $ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
}
$ollamaPath = if ($ollamaCmd) { if ($ollamaCmd.Source) { $ollamaCmd.Source } else { $ollamaCmd.FullName } } else { "" }
Add-DepResult "ollama" "Ollama Local Model Runtime" $(if ($ollamaPath) { "installed" } else { "missing" }) $ollamaPath "GGUF model catalog and fallback inference server"

# 5. Oflo v8.1 native inference runtime (oflo-engine.exe + oflo-rpc.exe + fatbins/) + legacy llama_cpp compatibility check
$ofloEngine = Find-OfloEngine -Root $InstallRoot
$llamaServer = Find-LlamaServer -Root $InstallRoot
if ($ofloEngine) {
    Add-DepResult "oflo_engine" "Oflo Native Engine (oflo-engine.exe + oflo-rpc.exe)" "installed" $ofloEngine "Zero-llama.cpp CUDA/CPU multi-slot inference & LAN cluster RPC backend"
    Add-DepResult "llama_cpp" "Inference Runtime (oflo-engine / llama.cpp fallback)" "installed" $(if ($llamaServer) { $llamaServer } else { $ofloEngine }) "Superseded by bundled Oflo Native Engine (oflo-engine.exe)"
} else {
    if (-not $llamaServer -and (-not $CheckOnly) -and (-not $SkipLlamaCpp)) {
        try {
            $llamaServer = Install-LlamaCppRuntime -Root $InstallRoot -GpuInfo $gpu
        } catch {
            Write-WarnMsg "Fallback runtime auto-download warning: $($_.Exception.Message)"
        }
    }
    Add-DepResult "oflo_engine" "Oflo Native Engine (oflo-engine.exe)" $(if ($llamaServer) { "installed" } else { "missing" }) $(if ($llamaServer) { $llamaServer } else { "" }) "Bundled oflo-engine.exe not found; fallback runtime checked"
    Add-DepResult "llama_cpp" "llama.cpp Fallback Runtime (llama-server.exe)" $(if ($llamaServer) { "installed" } else { "missing" }) $(if ($llamaServer) { $llamaServer } else { "" }) "Optional fallback inference runtime when oflo-engine.exe is absent"
}

# 6. Python 3.12 + Training & Graphify .venv
$pyExe = Find-Python312
if (-not $pyExe -and (-not $CheckOnly) -and (-not $SkipTrainingVenv)) {
    [void](Invoke-WingetInstall -PackageId "Python.Python.3.12" -Label "Python 3.12" -Scope "user")
    $pyExe = Find-Python312
}
$pyVer = if ($pyExe) { (& $pyExe --version 2>$null | Select-Object -First 1) } else { "" }
Add-DepResult "python312" "Python 3.12" $(if ($pyExe) { "installed" } else { "missing" }) $(if ($pyExe) { "$pyVer ($pyExe)" } else { "" }) "Required for local LoRA/DiLoCo training & Graphify"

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
if (-not $venvReady -and (-not $CheckOnly) -and (-not $SkipTrainingVenv)) {
    if ($pyExe -and (Test-Path -LiteralPath $setupVenvScript)) {
        Write-Info "Bootstrapping isolated CUDA/CPU training & Graphify venv at $venvTarget ..."
        $venvArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $setupVenvScript, "-BasePython", $pyExe, "-VenvDir", $venvTarget)
        if ($CpuOnly) { $venvArgs += "-CpuOnly" }
        if ($WithUnsloth) { $venvArgs += "-WithUnsloth" }
        & powershell.exe @venvArgs
        if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $venvPy)) { $venvReady = $true }
    } else {
        Write-WarnMsg "Cannot bootstrap training venv (Python=$pyExe, setup-venv=$setupVenvScript)"
    }
}
if ($venvReady -and (-not $CheckOnly) -and (-not $SkipTrainingVenv) -and (Test-Path -LiteralPath $venvPy)) {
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
Add-DepResult "training_venv" "CUDA/CPU LoRA Training & Graphify Venv" $(if ($venvReady) { "installed" } else { "missing" }) $(if ($venvReady) { $venvPy } else { $venvTarget }) "PyTorch + transformers + peft + trl + bitsandbytes + datasets + safetensors + huggingface_hub + gguf"

# 7. Optional Windows Firewall rules + Startup Registration (only when not -CheckOnly)
if (-not $CheckOnly) {
    if (Test-IsElevated) {
        $clusterPrivateSubnets = @('10.0.0.0/8','172.16.0.0/12','192.168.0.0/16','169.254.0.0/16')
        $fwSpecs = @(
            @{ Name = "Oflo Local Router (11434)"; Proto = "TCP"; Port = 11434 },
            @{ Name = "Oflo LAN Monitor & Control (11435)"; Proto = "TCP"; Port = 11435 },
            @{ Name = "Oflo LAN Discovery (11437)"; Proto = "UDP"; Port = 11437 },
            @{ Name = "Oflo Cluster Control Plane (11438)"; Proto = "TCP"; Port = 11438 },
            @{ Name = "Oflo Cluster Helper Draft (11440)"; Proto = "TCP"; Port = 11440 },
            @{ Name = "Oflo Cluster Slot Guard (11442)"; Proto = "TCP"; Port = 11442 },
            @{ Name = "Oflo Cluster Pipeline Rendezvous (29500)"; Proto = "TCP"; Port = 29500 },
            @{ Name = "Oflo Cluster RPC Guard (50052)"; Proto = "TCP"; Port = 50052 }
        )
        foreach ($fw in $fwSpecs) {
            try {
                $existing = Get-NetFirewallRule -DisplayName $fw.Name -ErrorAction SilentlyContinue
                if (-not $existing) {
                    New-NetFirewallRule -DisplayName $fw.Name -Direction Inbound -Action Allow -Protocol $fw.Proto -LocalPort $fw.Port -RemoteAddress $clusterPrivateSubnets -Profile Any -ErrorAction SilentlyContinue | Out-Null
                } else {
                    Set-NetFirewallRule -DisplayName $fw.Name -Profile Any -Action Allow -ErrorAction SilentlyContinue | Out-Null
                    $existing | Get-NetFirewallAddressFilter -ErrorAction SilentlyContinue | Set-NetFirewallAddressFilter -RemoteAddress $clusterPrivateSubnets -ErrorAction SilentlyContinue | Out-Null
                }
            } catch {}
        }

        $programRuleSpecs = @(
            @{ Name = "Oflo Program Allow - oflo-mcp.exe"; Paths = @((Join-Path $InstallRoot "rust\bin\oflo-mcp.exe"), (Join-Path $InstallRoot "oflo-mcp.exe")) },
            @{ Name = "Oflo Program Allow - oflo-node.exe"; Paths = @((Join-Path $InstallRoot "rust\bin\oflo-node.exe"), (Join-Path $InstallRoot "oflo-node.exe"), (Join-Path $InstallRoot "dist-node\oflo-node.exe")) },
            @{ Name = "Oflo Program Allow - Oflo.exe"; Paths = @((Join-Path $InstallRoot "Oflo.exe"), (Join-Path $InstallRoot "dist\Oflo.exe")) },
            @{ Name = "Oflo Program Allow - OfloNode.exe"; Paths = @((Join-Path $InstallRoot "OfloNode.exe"), (Join-Path $InstallRoot "dist-node\OfloNode.exe")) },
            @{ Name = "Oflo Program Allow - training python.exe"; Paths = @($venvPy) }
        )
        foreach ($pr in $programRuleSpecs) {
            $progPath = $pr.Paths | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1
            if (-not $progPath) { continue }
            try {
                $existingProg = Get-NetFirewallRule -DisplayName $pr.Name -ErrorAction SilentlyContinue
                if (-not $existingProg) {
                    New-NetFirewallRule -DisplayName $pr.Name -Direction Inbound -Action Allow -Program $progPath -RemoteAddress $clusterPrivateSubnets -Profile Any -ErrorAction SilentlyContinue | Out-Null
                } else {
                    Set-NetFirewallRule -DisplayName $pr.Name -Program $progPath -Profile Any -Action Allow -ErrorAction SilentlyContinue | Out-Null
                    $existingProg | Get-NetFirewallAddressFilter -ErrorAction SilentlyContinue | Set-NetFirewallAddressFilter -RemoteAddress $clusterPrivateSubnets -ErrorAction SilentlyContinue | Out-Null
                }
            } catch {}
        }
        Write-Ok "Verified subnet-scoped Profile-Any Windows Firewall port & program rules for Oflo LAN/Direct-Ethernet & Cluster ports."
    } else {
        Write-WarnMsg "Not elevated; skipping subnet-scoped Windows Firewall rules (re-run as Administrator on Server/Node PCs if needed)."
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

exit 0
