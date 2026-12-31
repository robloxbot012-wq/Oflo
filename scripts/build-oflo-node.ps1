#Requires -Version 5.1
<#
.SYNOPSIS
    Independent release build script for OfloNode (Dedicated Cluster PC Appliance).
    Compiles rust/oflo-node (oflo-node.exe) + local-aide/oflo-node-ui (OfloNode.exe),
    stages clean server-mode/ toolkit into dist-node\, runs isolated --self-test validation,
    and supports -StageOnly and -SkipRustBuild.
#>
[CmdletBinding()]
param(
    [switch]$StageOnly,
    [switch]$SkipRustBuild,
    [switch]$SkipStartupRegistration,
    [switch]$NoLaunch,
    [switch]$DebugBuild
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$RepoRoot              = Split-Path -Parent $PSScriptRoot
$RustDir               = Join-Path $RepoRoot 'rust'
$RustWorkspaceManifest = Join-Path $RustDir 'Cargo.toml'
$NodeRustDir           = Join-Path $RustDir 'oflo-node'
$NodeRustManifest      = Join-Path $NodeRustDir 'Cargo.toml'
$RustBinDir            = Join-Path $RustDir 'bin'
$NodeUiDir             = Join-Path $RepoRoot 'local-aide\oflo-node-ui'
$NodeUiCsproj          = Join-Path $NodeUiDir 'OfloNode.csproj'
$NodeAssetIcon         = Join-Path $NodeUiDir 'Assets\app.ico'
$FallbackAssetIcon     = Join-Path $RepoRoot 'local-aide\monitor\Assets\app.ico'
$AssetIcon             = if (Test-Path -LiteralPath $NodeAssetIcon) { $NodeAssetIcon } else { $FallbackAssetIcon }
$ServerModeSrcDir      = Join-Path $RepoRoot 'server-mode'
$TrainingClusterSrcDir = Join-Path $RepoRoot 'training-cluster'
$DistNodeDir           = Join-Path $RepoRoot 'dist-node'
$DistNodeExe           = Join-Path $DistNodeDir 'OfloNode.exe'
$DistDaemonExe         = Join-Path $DistNodeDir 'oflo-node.exe'
$DistServerModeDir     = Join-Path $DistNodeDir 'server-mode'
$DistTrainingCluster   = Join-Path $DistNodeDir 'training-cluster'
$StageDir              = Join-Path $RepoRoot 'dist-node-stage'
$StageUiExe            = Join-Path $StageDir 'OfloNode.exe'
$StageDaemonExe        = Join-Path $StageDir 'oflo-node.exe'
$StageServerModeDir    = Join-Path $StageDir 'server-mode'
$StageTrainingCluster  = Join-Path $StageDir 'training-cluster'
$CargoProfile          = if ($DebugBuild) { 'debug' } else { 'release' }
$DotnetConfig          = if ($DebugBuild) { 'Debug' } else { 'Release' }
$AppUserModelId        = 'Oflo.Node'
$PkgJsonPath           = Join-Path $RepoRoot 'package.json'
$DisplayVersion        = if (Test-Path -LiteralPath $PkgJsonPath) {
    try { [string](Get-Content -LiteralPath $PkgJsonPath -Raw | ConvertFrom-Json).version } catch { '5.1.0-test.3' }
} else { '5.1.0-test.3' }

function Copy-BinarySafe {
    param(
        [Parameter(Mandatory = $true)][string]$Source,
        [Parameter(Mandatory = $true)][string]$Destination
    )
    $dstDir = Split-Path -Parent $Destination
    $leaf = Split-Path -Leaf $Destination
    if ($dstDir -and -not (Test-Path -LiteralPath $dstDir)) {
        New-Item -ItemType Directory -Path $dstDir -Force | Out-Null
    }
    if ($dstDir) {
        Get-ChildItem -LiteralPath $dstDir -Filter "$leaf*.old" -File -ErrorAction SilentlyContinue | ForEach-Object {
            try { Remove-Item -LiteralPath $_.FullName -Force -ErrorAction SilentlyContinue } catch {}
        }
    }
    $srcHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $Source).Hash
    if (Test-Path -LiteralPath $Destination) {
        try {
            $dstHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $Destination).Hash
            if ($dstHash -eq $srcHash) {
                return
            }
        } catch {}
    }
    for ($attempt = 1; $attempt -le 6; $attempt++) {
        try {
            Copy-Item -Force -LiteralPath $Source -Destination $Destination -ErrorAction Stop
            return
        } catch {
            if ($attempt -eq 6) {
                if (Test-Path -LiteralPath $Destination) {
                    $oldPath = "$Destination.old"
                    if (Test-Path -LiteralPath $oldPath) {
                        try { Remove-Item -LiteralPath $oldPath -Force -ErrorAction Stop } catch {
                            $oldPath = "$Destination.$PID.$([DateTime]::UtcNow.ToString('yyyyMMddHHmmss')).old"
                        }
                    }
                    Move-Item -LiteralPath $Destination -Destination $oldPath -Force -ErrorAction Stop
                    Copy-Item -Force -LiteralPath $Source -Destination $Destination -ErrorAction Stop
                    Write-Warning "[build-oflo-node] Self-healed locked binary $Destination via rename-aside -> $(Split-Path -Leaf $oldPath)"
                    return
                }
                throw
            }
            Start-Sleep -Milliseconds 400
        }
    }
}

function Copy-CleanServerModeBundle {
    param(
        [Parameter(Mandatory = $true)][string]$SourceDir,
        [Parameter(Mandatory = $true)][string]$TargetDir
    )
    if (-not (Test-Path -LiteralPath (Join-Path $SourceDir 'server-mode.ps1'))) {
        throw "Server Mode toolkit not found at $SourceDir"
    }
    if (Test-Path -LiteralPath $TargetDir) {
        Remove-Item -LiteralPath $TargetDir -Recurse -Force
    }
    New-Item -ItemType Directory -Path $TargetDir -Force | Out-Null
    New-Item -ItemType Directory -Path (Join-Path $TargetDir 'lib') -Force | Out-Null
    New-Item -ItemType Directory -Path (Join-Path $TargetDir 'scripts') -Force | Out-Null

    $rootFiles = @(
        'server-mode.ps1',
        'restore-server-mode.ps1',
        'setup-server-mode.ps1',
        'server-mode.example.json',
        'README.md',
        'LICENSE'
    )
    foreach ($rf in $rootFiles) {
        $src = Join-Path $SourceDir $rf
        if (Test-Path -LiteralPath $src) {
            Copy-Item -Force -LiteralPath $src -Destination (Join-Path $TargetDir $rf)
        }
    }
    $libSrc = Join-Path $SourceDir 'lib'
    if (Test-Path -LiteralPath $libSrc) {
        Get-ChildItem -LiteralPath $libSrc -File -ErrorAction SilentlyContinue | ForEach-Object {
            Copy-Item -Force -LiteralPath $_.FullName -Destination (Join-Path (Join-Path $TargetDir 'lib') $_.Name)
        }
    }
    $scriptsSrc = Join-Path $SourceDir 'scripts'
    if (Test-Path -LiteralPath $scriptsSrc) {
        Get-ChildItem -LiteralPath $scriptsSrc -File -ErrorAction SilentlyContinue | ForEach-Object {
            Copy-Item -Force -LiteralPath $_.FullName -Destination (Join-Path (Join-Path $TargetDir 'scripts') $_.Name)
        }
    }
}

function Copy-CleanTrainingClusterBundle {
    param(
        [Parameter(Mandatory = $true)][string]$SourceDir,
        [Parameter(Mandatory = $true)][string]$TargetDir
    )
    if (-not (Test-Path -LiteralPath $SourceDir)) {
        Write-Warning "training-cluster directory not found at $SourceDir; skipping container training staging."
        return $false
    }
    if (Test-Path -LiteralPath $TargetDir) {
        Remove-Item -LiteralPath $TargetDir -Recurse -Force
    }
    New-Item -ItemType Directory -Path $TargetDir -Force | Out-Null

    $excludedDirNames = @('__pycache__', '.pytest_cache', '.mypy_cache', '.ruff_cache', '.venv', 'venv', '.git', 'dist', 'build', 'node_modules')
    $srcFull = [System.IO.Path]::GetFullPath($SourceDir).TrimEnd('\', '/')
    Get-ChildItem -LiteralPath $SourceDir -Recurse -Force -ErrorAction SilentlyContinue | ForEach-Object {
        $itemFull = $_.FullName
        if ($itemFull.Length -le $srcFull.Length) { return }
        $rel = $itemFull.Substring($srcFull.Length + 1)
        $segments = $rel -split '[\\/]'
        foreach ($seg in $segments) {
            if ($excludedDirNames -contains $seg) { return }
            if ($seg -like '*.egg-info') { return }
        }
        $dstPath = Join-Path $TargetDir $rel
        if ($_.PSIsContainer) {
            if (-not (Test-Path -LiteralPath $dstPath)) {
                New-Item -ItemType Directory -Path $dstPath -Force | Out-Null
            }
        } else {
            if ($_.Extension -ieq '.pyc' -or $_.Extension -ieq '.pyo') { return }
            $dstParent = Split-Path -Parent $dstPath
            if ($dstParent -and -not (Test-Path -LiteralPath $dstParent)) {
                New-Item -ItemType Directory -Path $dstParent -Force | Out-Null
            }
            Copy-Item -Force -LiteralPath $itemFull -Destination $dstPath
        }
    }
    return $true
}

function Resolve-NodeDaemonBinary {
    param([string]$ProfileName)
    $candidates = @(
        (Join-Path (Join-Path (Join-Path $RustDir 'target') $ProfileName) 'oflo-node.exe'),
        (Join-Path (Join-Path (Join-Path $NodeRustDir 'target') $ProfileName) 'oflo-node.exe'),
        (Join-Path $RustBinDir 'oflo-node.exe')
    )
    foreach ($c in $candidates) {
        if (Test-Path -LiteralPath $c) { return $c }
    }
    return $null
}

function Register-OfloNodeWindowsApp {
    param(
        [Parameter(Mandatory = $true)][string]$ExePath,
        [Parameter(Mandatory = $true)][string]$IconPath
    )
    $installDir = Split-Path -Parent $ExePath
    $runKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run'
    Set-ItemProperty -Path $runKey -Name 'OfloNode' -Value "`"$ExePath`" --minimized"

    $programsDir = Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs'
    if (-not (Test-Path -LiteralPath $programsDir)) {
        New-Item -ItemType Directory -Path $programsDir -Force | Out-Null
    }
    $shortcutPath = Join-Path $programsDir 'OfloNode.lnk'
    $wsh = New-Object -ComObject WScript.Shell
    $lnk = $wsh.CreateShortcut($shortcutPath)
    $lnk.TargetPath = $ExePath
    $lnk.WorkingDirectory = $installDir
    $lnk.Description = 'OfloNode — Dedicated Oflo LAN Cluster Compute Appliance'
    $lnk.IconLocation = "$IconPath,0"
    $lnk.Save()

    $appPathKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\App Paths\OfloNode.exe'
    if (-not (Test-Path -LiteralPath $appPathKey)) {
        New-Item -Path $appPathKey -Force | Out-Null
    }
    Set-ItemProperty -Path $appPathKey -Name '(Default)' -Value $ExePath
    Set-ItemProperty -Path $appPathKey -Name 'Path' -Value $installDir

    $uninstallKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\OfloNode'
    if (-not (Test-Path -LiteralPath $uninstallKey)) {
        New-Item -Path $uninstallKey -Force | Out-Null
    }
    Set-ItemProperty -Path $uninstallKey -Name 'DisplayName' -Value 'OfloNode'
    Set-ItemProperty -Path $uninstallKey -Name 'DisplayIcon' -Value "$ExePath,0"
    Set-ItemProperty -Path $uninstallKey -Name 'Publisher' -Value 'Oflo'
    Set-ItemProperty -Path $uninstallKey -Name 'DisplayVersion' -Value $DisplayVersion
    Set-ItemProperty -Path $uninstallKey -Name 'InstallLocation' -Value $installDir
    New-ItemProperty -Path $uninstallKey -Name 'NoModify' -Value 1 -PropertyType DWord -Force | Out-Null
    New-ItemProperty -Path $uninstallKey -Name 'NoRepair' -Value 1 -PropertyType DWord -Force | Out-Null
    Write-Host "Registered OfloNode startup, Start Menu ($shortcutPath), App Paths & Uninstall entry ($AppUserModelId)." -ForegroundColor Green
}

# --- Step 1: Build or Locate Rust oflo-node.exe ---
$builtDaemonExe = $null
if (-not $SkipRustBuild) {
    Write-Host "[1/4] Building Rust cluster appliance daemon (rust/oflo-node -> oflo-node.exe, $CargoProfile)..." -ForegroundColor Cyan
    if (-not (Test-Path -LiteralPath $NodeRustManifest)) {
        throw "Rust oflo-node manifest not found at $NodeRustManifest"
    }
    $useWorkspace = $false
    if (Test-Path -LiteralPath $RustWorkspaceManifest) {
        $wsContent = [System.IO.File]::ReadAllText($RustWorkspaceManifest, [System.Text.Encoding]::UTF8)
        if ($wsContent -match '["'']oflo-node["'']') {
            $useWorkspace = $true
        }
    }
    $cargoArgs = @('build', '--manifest-path')
    if ($useWorkspace) {
        $cargoArgs += @($RustWorkspaceManifest, '-p', 'oflo-node')
    } else {
        $cargoArgs += @($NodeRustManifest)
    }
    if (-not $DebugBuild) {
        $cargoArgs += '--release'
    }
    & cargo @cargoArgs
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build failed for oflo-node (exit $LASTEXITCODE)"
    }
    $builtDaemonExe = Resolve-NodeDaemonBinary -ProfileName $CargoProfile
    if (-not $builtDaemonExe) {
        throw "Expected Rust binary oflo-node.exe not found after cargo build."
    }
    Copy-BinarySafe -Source $builtDaemonExe -Destination (Join-Path $RustBinDir 'oflo-node.exe')
    $daemonKb = [Math]::Round((Get-Item -LiteralPath $builtDaemonExe).Length / 1KB, 1)
    Write-Host "      Built oflo-node.exe ($daemonKb KB) and staged to rust\bin\oflo-node.exe." -ForegroundColor Green
} else {
    Write-Host '[1/4] Skipping Rust build (-SkipRustBuild).' -ForegroundColor DarkGray
    $builtDaemonExe = Resolve-NodeDaemonBinary -ProfileName $CargoProfile
    if (-not $builtDaemonExe) {
        throw "oflo-node.exe not found in rust\bin or cargo target directories. Run without -SkipRustBuild first."
    }
}

# --- Step 2: Build Standalone WPF OfloNode.exe & Stage Appliance Bundle ---
if (-not (Test-Path -LiteralPath $NodeUiCsproj)) {
    $fallbackProj = @(Get-ChildItem -Path $NodeUiDir -Filter '*.csproj' -File -ErrorAction SilentlyContinue) | Select-Object -First 1
    if ($null -ne $fallbackProj) {
        $NodeUiCsproj = $fallbackProj.FullName
    } else {
        throw "OfloNode WPF project not found at $NodeUiCsproj"
    }
}

if (Test-Path -LiteralPath $StageDir) {
    Remove-Item -LiteralPath $StageDir -Recurse -Force
}
New-Item -ItemType Directory -Path $StageDir -Force | Out-Null

Write-Host "[2/4] Publishing single-file WPF OfloNode.exe ($DotnetConfig, win-x64) and staging server-mode\..." -ForegroundColor Cyan
& dotnet publish $NodeUiCsproj -c $DotnetConfig -r win-x64 --self-contained true -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true -o $StageDir
if ($LASTEXITCODE -ne 0) {
    throw "dotnet publish failed for $NodeUiCsproj (exit $LASTEXITCODE)"
}
if (-not (Test-Path -LiteralPath $StageUiExe)) {
    throw "Expected single-file WPF OfloNode.exe not found at $StageUiExe"
}

Copy-BinarySafe -Source $builtDaemonExe -Destination $StageDaemonExe
if (Test-Path -LiteralPath $AssetIcon) {
    Copy-Item -Force -LiteralPath $AssetIcon -Destination (Join-Path $StageDir 'app.ico')
}
Copy-CleanServerModeBundle -SourceDir $ServerModeSrcDir -TargetDir $StageServerModeDir
$stagedTrainingCluster = Copy-CleanTrainingClusterBundle -SourceDir $TrainingClusterSrcDir -TargetDir $StageTrainingCluster
if ($stagedTrainingCluster) {
    Write-Host "      Staged clean training-cluster\ bundle into $StageTrainingCluster." -ForegroundColor Green
}

# Remove debug symbols/noise from stage directory
foreach ($noise in @('*.pdb', '*.deps.json', '*.runtimeconfig.json')) {
    Get-ChildItem -Path $StageDir -Filter $noise -File -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
}

# --- Step 3: Isolated --self-test Validation ---
Write-Host '[3/4] Running isolated --self-test validation (OfloNode.exe, oflo-node.exe & server-mode DryRun)...' -ForegroundColor Cyan
$isolatedDir = Join-Path $env:TEMP ('oflonode-selftest-' + [Guid]::NewGuid().ToString('N'))
$isolatedStateDir = Join-Path $isolatedDir 'sm-state'
New-Item -ItemType Directory -Path $isolatedDir -Force | Out-Null
try {
    $isoUiExe = Join-Path $isolatedDir 'OfloNode.exe'
    $isoDaemonExe = Join-Path $isolatedDir 'oflo-node.exe'
    $isoSmDir = Join-Path $isolatedDir 'server-mode'
    Copy-Item -Force -LiteralPath $StageUiExe -Destination $isoUiExe
    Copy-Item -Force -LiteralPath $StageDaemonExe -Destination $isoDaemonExe
    Copy-CleanServerModeBundle -SourceDir $StageServerModeDir -TargetDir $isoSmDir

    $daemonProc = Start-Process -FilePath $isoDaemonExe -ArgumentList '--self-test' -WorkingDirectory $isolatedDir -PassThru -NoNewWindow
    $null = $daemonProc.Handle
    if (-not $daemonProc.WaitForExit(45000)) {
        try { Stop-Process -Id $daemonProc.Id -Force -ErrorAction SilentlyContinue } catch {}
        throw "Isolated oflo-node.exe --self-test timed out after 45s"
    }
    $daemonProc.WaitForExit()
    if ($daemonProc.ExitCode -ne 0) {
        throw "Isolated oflo-node.exe --self-test failed (exit $($daemonProc.ExitCode))"
    }

    $uiProc = Start-Process -FilePath $isoUiExe -ArgumentList '--self-test' -WorkingDirectory $isolatedDir -PassThru
    $null = $uiProc.Handle
    if (-not $uiProc.WaitForExit(45000)) {
        try { Stop-Process -Id $uiProc.Id -Force -ErrorAction SilentlyContinue } catch {}
        throw "Isolated OfloNode.exe --self-test timed out after 45s"
    }
    $uiProc.WaitForExit()
    if ($uiProc.ExitCode -ne 0) {
        throw "Isolated OfloNode.exe --self-test failed (exit $($uiProc.ExitCode))"
    }

    $smCtl = Join-Path $isoSmDir 'server-mode.ps1'
    & powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $smCtl -Action Apply -Level Aggressive -ClusterAppliance -DryRun -StateDir $isolatedStateDir | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "Staged server-mode.ps1 -Action Apply -Level Aggressive -ClusterAppliance -DryRun failed (exit $LASTEXITCODE)"
    }
    if (Test-Path -LiteralPath (Join-Path $isolatedStateDir 'server-mode-state.json')) {
        throw 'Staged server-mode.ps1 -DryRun unexpectedly created state files.'
    }
} finally {
    Remove-Item -LiteralPath $isolatedDir -Recurse -Force -ErrorAction SilentlyContinue
}

if ($StageOnly) {
    $uiMb = [Math]::Round((Get-Item -LiteralPath $StageUiExe).Length / 1MB, 2)
    $daemonMb = [Math]::Round((Get-Item -LiteralPath $StageDaemonExe).Length / 1MB, 2)
    $tcNote = if ($stagedTrainingCluster) { ', training-cluster\ staged' } else { '' }
    Write-Host "StageOnly complete: verified $StageDir (OfloNode.exe=$uiMb MB, oflo-node.exe=$daemonMb MB, server-mode\ staged$tcNote; --self-test exit 0). Running processes and dist-node\ untouched." -ForegroundColor Green
    exit 0
}

# --- Step 4: Deploy to dist-node\ ---
Write-Host '[4/4] Stopping running OfloNode / oflo-node, deploying dist-node\ (OfloNode.exe + oflo-node.exe + server-mode\)...' -ForegroundColor Cyan
foreach ($procName in @('OfloNode', 'oflo-node')) {
    Get-Process -Name $procName -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Milliseconds 600

New-Item -ItemType Directory -Force -Path $DistNodeDir | Out-Null
Copy-BinarySafe -Source $StageUiExe -Destination $DistNodeExe
Copy-BinarySafe -Source $StageDaemonExe -Destination $DistDaemonExe
if (Test-Path -LiteralPath (Join-Path $StageDir 'app.ico')) {
    Copy-Item -Force -LiteralPath (Join-Path $StageDir 'app.ico') -Destination (Join-Path $DistNodeDir 'app.ico')
}
Copy-CleanServerModeBundle -SourceDir $StageServerModeDir -TargetDir $DistServerModeDir
if ($stagedTrainingCluster) {
    [void](Copy-CleanTrainingClusterBundle -SourceDir $StageTrainingCluster -TargetDir $DistTrainingCluster)
}

if (-not $SkipStartupRegistration) {
    $deployedIcon = if (Test-Path -LiteralPath (Join-Path $DistNodeDir 'app.ico')) { Join-Path $DistNodeDir 'app.ico' } else { $DistNodeExe }
    Register-OfloNodeWindowsApp -ExePath $DistNodeExe -IconPath $deployedIcon
}

if (-not $NoLaunch) {
    $launchRes = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = "`"$DistNodeExe`"" }
    if ($null -eq $launchRes -or $launchRes.ReturnValue -ne 0) {
        Write-Warning "[build-oflo-node] Win32_Process Create returned $($launchRes.ReturnValue) when launching $DistNodeExe; falling back to Start-Process."
        Start-Process -FilePath $DistNodeExe -WorkingDirectory $DistNodeDir
    }
}
Remove-Item -LiteralPath $StageDir -Recurse -Force -ErrorAction SilentlyContinue

$deployedUiMb = [Math]::Round((Get-Item -LiteralPath $DistNodeExe).Length / 1MB, 2)
$deployedDaemonMb = [Math]::Round((Get-Item -LiteralPath $DistDaemonExe).Length / 1MB, 2)
Write-Host "Done! OfloNode appliance deployed to $DistNodeDir (OfloNode.exe=$deployedUiMb MB, oflo-node.exe=$deployedDaemonMb MB, server-mode\ ready)." -ForegroundColor Green
