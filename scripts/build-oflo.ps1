#Requires -Version 5.1
[CmdletBinding()]
param(
    [switch]$StageOnly,
    [switch]$SkipRustBuild,
    [switch]$SkipStartupRegistration,
    [switch]$SkipServerPush
)

$ErrorActionPreference = 'Stop'
$RepoRoot              = Split-Path -Parent $PSScriptRoot
$MonitorDir            = Join-Path $RepoRoot 'local-aide\monitor'
$MonitorCsproj         = Join-Path $MonitorDir 'Oflo.csproj'
$MonitorDistDir        = Join-Path $MonitorDir 'dist'
$MonitorDistExe        = Join-Path $MonitorDistDir 'Oflo.exe'
$AssetIcon             = Join-Path $MonitorDir 'Assets\app.ico'
$RustEngineDll         = Join-Path $MonitorDir 'rust-engine\target\release\jstack_graph_engine.dll'
$RustBinDir            = Join-Path $RepoRoot 'rust\bin'
$McpExe                = Join-Path $RustBinDir 'oflo-mcp.exe'
$RequiredRustBins      = @(
    'oflo-mcp.exe',
    'jstack-fast.exe',
    'jstack-router.exe',
    'oflo-verifyd.exe',
    'oflo-engine.exe',
    'oflo-rpc.exe',
    'oflo-bench.exe'
)
$DistDir               = Join-Path $RepoRoot 'dist'
$DistExe               = Join-Path $DistDir 'Oflo.exe'
$DistTrainingCluster   = Join-Path $DistDir 'training-cluster'
$StageDir              = Join-Path $RepoRoot 'dist-stage'
$StageExe              = Join-Path $StageDir 'Oflo.exe'
$StageTrainingCluster  = Join-Path $StageDir 'training-cluster'
$TrainingClusterSrcDir = Join-Path $RepoRoot 'training-cluster'
$StateDir              = Join-Path $env:USERPROFILE 'local-aide\state'
$BuildRustScript       = Join-Path $PSScriptRoot 'build-rust.ps1'
$RegisterStartupScript = Join-Path $PSScriptRoot 'register-startup.ps1'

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

if (-not $SkipRustBuild) {
    Write-Host '[1/4] Building Rust native stack (jstack_graph_engine.dll, oflo-mcp.exe, jstack-fast.exe, jstack-router.exe, oflo-verifyd.exe, oflo-engine.exe, oflo-rpc.exe, oflo-bench.exe)...' -ForegroundColor Cyan
    if (-not (Test-Path -LiteralPath $BuildRustScript)) {
        throw "Rust build script not found at $BuildRustScript"
    }
    $buildRustArgs = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $BuildRustScript)
    if (-not $StageOnly) {
        $buildRustArgs += '-InstallToLocalAide'
    }
    & powershell @buildRustArgs
    if ($LASTEXITCODE -ne 0) {
        throw "scripts/build-rust.ps1 failed (exit $LASTEXITCODE)"
    }
} else {
    Write-Host '[1/4] Skipping Rust build (-SkipRustBuild).' -ForegroundColor DarkGray
    if (-not (Test-Path -LiteralPath $RustEngineDll)) {
        Write-Warning "Native graph engine DLL not found at $RustEngineDll. WPF Oflo.exe will publish without embedded jstack_graph_engine.dll unless scripts/build-rust.ps1 is run."
    }
}

if (-not (Test-Path -LiteralPath $MonitorCsproj)) {
    throw "Oflo WPF project not found at $MonitorCsproj"
}

if (Test-Path -LiteralPath $StageDir) {
    Remove-Item -LiteralPath $StageDir -Recurse -Force
}

Write-Host '[2/4] Publishing single-file WPF Oflo.exe (Release, win-x64, embedded Rust jstack_graph_engine.dll)...' -ForegroundColor Cyan
& dotnet publish $MonitorCsproj -c Release -r win-x64 --self-contained true -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true -o $StageDir
if ($LASTEXITCODE -ne 0) {
    throw "dotnet publish failed for $MonitorCsproj (exit $LASTEXITCODE)"
}
if (-not (Test-Path -LiteralPath $StageExe)) {
    throw "Expected single-file WPF Oflo.exe not found at $StageExe"
}
$stagedTrainingCluster = Copy-CleanTrainingClusterBundle -SourceDir $TrainingClusterSrcDir -TargetDir $StageTrainingCluster
if ($stagedTrainingCluster) {
    Write-Host "      Staged clean training-cluster\ bundle into $StageTrainingCluster." -ForegroundColor Green
}

Write-Host '[3/4] Running isolated standalone --self-test (Oflo.exe and rust/bin/oflo-mcp.exe)...' -ForegroundColor Cyan
foreach ($binName in $RequiredRustBins) {
    $binPath = Join-Path $RustBinDir $binName
    if (-not (Test-Path -LiteralPath $binPath)) {
        throw "Expected native Rust binary not found at $binPath. Run scripts/build-rust.ps1 first."
    }
}
$isolatedDir = Join-Path $env:TEMP ('oflo-standalone-selftest-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $isolatedDir -Force | Out-Null
try {
    $isolatedExe = Join-Path $isolatedDir 'Oflo.exe'
    Copy-Item -Force -LiteralPath $StageExe -Destination $isolatedExe
    $stProc = Start-Process -FilePath $isolatedExe -ArgumentList '--self-test' -WorkingDirectory $isolatedDir -Wait -PassThru
    if ($stProc.ExitCode -ne 0) {
        $errLog = Join-Path $StateDir 'self-test-error.log'
        if (Test-Path -LiteralPath $errLog) {
            Write-Warning (Get-Content -LiteralPath $errLog -Raw)
        }
        throw "Isolated standalone Oflo.exe --self-test failed (exit $($stProc.ExitCode))"
    }

    $mcpProc = Start-Process -FilePath $McpExe -ArgumentList '--self-test' -WorkingDirectory $isolatedDir -Wait -PassThru -NoNewWindow
    if ($mcpProc.ExitCode -ne 0) {
        throw "rust/bin/oflo-mcp.exe --self-test failed (exit $($mcpProc.ExitCode))"
    }
} finally {
    Remove-Item -LiteralPath $isolatedDir -Recurse -Force -ErrorAction SilentlyContinue
}

if ($StageOnly) {
    $sizeMb = [Math]::Round((Get-Item -LiteralPath $StageExe).Length / 1MB, 2)
    $tcNote = if ($stagedTrainingCluster) { ', training-cluster\ staged' } else { '' }
    Write-Host "StageOnly complete: verified standalone $StageExe ($sizeMb MB)$tcNote, all 7 rust\bin binaries (oflo-mcp, jstack-fast, jstack-router, oflo-verifyd, oflo-engine, oflo-rpc, oflo-bench), and Oflo.exe / oflo-mcp.exe --self-test exit 0. Running tray process and dist/ untouched." -ForegroundColor Green
    exit 0
}

Write-Host '[4/4] Stopping running Oflo / LocalAideMonitor, deploying dist/Oflo.exe + local-aide/monitor/dist/Oflo.exe, and launching...' -ForegroundColor Cyan
foreach ($procName in @('Oflo', 'LocalAideMonitor')) {
    Get-Process -Name $procName -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Milliseconds 700

New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
New-Item -ItemType Directory -Force -Path $MonitorDistDir | Out-Null

foreach ($pattern in @('LocalAideMonitor.exe', '*.dll', '*.pdb', '*.deps.json', '*.runtimeconfig.json')) {
    Get-ChildItem -Path $MonitorDistDir -Filter $pattern -File -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
}

$deployTargets = [System.Collections.Generic.List[string]]::new()
$seenTargets   = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
foreach ($baseTarget in @($DistExe, $MonitorDistExe)) {
    $full = [System.IO.Path]::GetFullPath($baseTarget)
    if ($seenTargets.Add($full)) { [void]$deployTargets.Add($full) }
}

# Also overwrite every Windows Taskbar / Start Menu pinned Oflo.exe and any existing ~/Offload/dist/Oflo.exe
try {
    $wsh = New-Object -ComObject WScript.Shell
    $tbDir = Join-Path $env:APPDATA 'Microsoft\Internet Explorer\Quick Launch\User Pinned\TaskBar'
    $smDir = Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs'
    foreach ($lnkDir in @($tbDir, $smDir)) {
        if (-not (Test-Path -LiteralPath $lnkDir)) { continue }
        Get-ChildItem -LiteralPath $lnkDir -Filter '*.lnk' -ErrorAction SilentlyContinue | ForEach-Object {
            try {
                $t = $wsh.CreateShortcut($_.FullName).TargetPath
                if ($t -and ([System.IO.Path]::GetFileName($t) -ieq 'Oflo.exe')) {
                    $fullT = [System.IO.Path]::GetFullPath($t)
                    if ($seenTargets.Add($fullT)) { [void]$deployTargets.Add($fullT) }
                }
            } catch { }
        }
    }
} catch { }

$homeOffloadExe = Join-Path $env:USERPROFILE 'Offload\dist\Oflo.exe'
if (Test-Path -LiteralPath $homeOffloadExe) {
    $fullHome = [System.IO.Path]::GetFullPath($homeOffloadExe)
    if ($seenTargets.Add($fullHome)) { [void]$deployTargets.Add($fullHome) }
}

function Copy-BinaryWithRenameFallback {
    param(
        [Parameter(Mandatory = $true)][string]$Source,
        [Parameter(Mandatory = $true)][string]$Destination
    )
    $targetDir = Split-Path -Parent $Destination
    $leaf = Split-Path -Leaf $Destination
    if ($targetDir -and -not (Test-Path -LiteralPath $targetDir)) {
        New-Item -ItemType Directory -Force -Path $targetDir | Out-Null
    }
    if ($targetDir) {
        Get-ChildItem -LiteralPath $targetDir -Filter "$leaf*.old" -File -ErrorAction SilentlyContinue | ForEach-Object {
            try { Remove-Item -LiteralPath $_.FullName -Force -ErrorAction SilentlyContinue } catch {}
        }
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
                    Write-Warning "[build-oflo] Self-healed locked binary $Destination via rename-aside -> $(Split-Path -Leaf $oldPath)"
                    return
                }
                throw
            }
            Start-Sleep -Milliseconds 400
        }
    }
}

foreach ($targetExe in $deployTargets) {
    $targetDir = Split-Path -Parent $targetExe
    New-Item -ItemType Directory -Force -Path $targetDir | Out-Null
    Copy-BinaryWithRenameFallback -Source $StageExe -Destination $targetExe
    if (Test-Path -LiteralPath $AssetIcon) {
        Copy-Item -Force -LiteralPath $AssetIcon -Destination (Join-Path $targetDir 'app.ico') -ErrorAction SilentlyContinue
    }
    # Sync Rust binaries into any secondary install root (e.g. ~/Offload/rust/bin)
    $parentLeaf = Split-Path -Leaf $targetDir
    if ($parentLeaf -ieq 'dist') {
        $candRoot = Split-Path -Parent $targetDir
        if ((Split-Path -Leaf $candRoot) -ine 'monitor' -and ($candRoot -ine $RepoRoot)) {
            $candRustBin = Join-Path $candRoot 'rust\bin'
            New-Item -ItemType Directory -Force -Path $candRustBin | Out-Null
            foreach ($rb in $RequiredRustBins) {
                $srcRb = Join-Path $RustBinDir $rb
                if (Test-Path -LiteralPath $srcRb) {
                    try {
                        Copy-BinaryWithRenameFallback -Source $srcRb -Destination (Join-Path $candRustBin $rb)
                    } catch {
                        Write-Warning "[build-oflo] Could not sync $rb to ${candRustBin}: $($_.Exception.Message)"
                    }
                }
            }
            if ($stagedTrainingCluster) {
                [void](Copy-CleanTrainingClusterBundle -SourceDir $StageTrainingCluster -TargetDir (Join-Path $candRoot 'training-cluster'))
            }
        }
    }
}

if ($stagedTrainingCluster) {
    [void](Copy-CleanTrainingClusterBundle -SourceDir $StageTrainingCluster -TargetDir $DistTrainingCluster)
    $localAideTc = Join-Path $env:USERPROFILE 'local-aide\training-cluster'
    [void](Copy-CleanTrainingClusterBundle -SourceDir $StageTrainingCluster -TargetDir $localAideTc)
}

$firewallScriptSrc = Join-Path $RepoRoot 'scripts\ensure-oflo-firewall.ps1'
if (Test-Path -LiteralPath $firewallScriptSrc) {
    $distScriptsDir = Join-Path $DistDir 'scripts'
    New-Item -ItemType Directory -Force -Path $distScriptsDir | Out-Null
    Copy-Item -Force -LiteralPath $firewallScriptSrc -Destination (Join-Path $distScriptsDir 'ensure-oflo-firewall.ps1')
}

if (-not $SkipStartupRegistration) {
    if (Test-Path -LiteralPath $RegisterStartupScript) {
        & powershell -NoProfile -ExecutionPolicy Bypass -File $RegisterStartupScript
        if ($LASTEXITCODE -ne 0) {
            throw "scripts/register-startup.ps1 failed (exit $LASTEXITCODE)"
        }
    }
}

$launchRes = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = "`"$DistExe`"" }
if ($null -eq $launchRes -or $launchRes.ReturnValue -ne 0) {
    Write-Warning "[build-oflo] Win32_Process Create returned $($launchRes.ReturnValue) when launching $DistExe; falling back to Start-Process."
    Start-Process -FilePath $DistExe -WorkingDirectory $DistDir
}
Remove-Item -LiteralPath $StageDir -Recurse -Force -ErrorAction SilentlyContinue
$deployedMb = [Math]::Round((Get-Item -LiteralPath $DistExe).Length / 1MB, 2)
Write-Host "Done! Hybrid WPF Oflo.exe ($deployedMb MB) deployed to dist\Oflo.exe and local-aide\monitor\dist\Oflo.exe and launched." -ForegroundColor Green

if (-not $SkipServerPush) {
    $cfgPath = Join-Path $StateDir 'oflo-config.json'
    $hasPairedServer = $false
    if (Test-Path -LiteralPath $cfgPath) {
        try {
            $cfgObj = Get-Content -LiteralPath $cfgPath -Raw | ConvertFrom-Json
            if ($cfgObj.lanHost -and $cfgObj.lanHost.ip -and (($cfgObj.role -eq 'Client') -or ($cfgObj.role -eq 'Cluster' -and $cfgObj.cluster.nodeMode -ne 'server'))) {
                $hasPairedServer = $true
            }
        } catch { }
    }
    if ($hasPairedServer) {
        Write-Host '[5/5] Auto-pushing fresh Oflo build to paired Server PC over LAN/Ethernet...' -ForegroundColor Cyan
        $pushStatusPath = Join-Path $StateDir 'last-server-push.json'
        if (Test-Path -LiteralPath $pushStatusPath) {
            Remove-Item -LiteralPath $pushStatusPath -Force -ErrorAction SilentlyContinue
        }
        $pushProc = Start-Process -FilePath $DistExe -ArgumentList @('--push-server-update', '--force') -WorkingDirectory $DistDir -Wait -PassThru
        if (Test-Path -LiteralPath $pushStatusPath) {
            try {
                $pushRes = Get-Content -LiteralPath $pushStatusPath -Raw | ConvertFrom-Json
                if ($pushRes.ok) {
                    Write-Host ("[Server PC Sync] " + $pushRes.message) -ForegroundColor Green
                } else {
                    Write-Warning ("[Server PC Sync] " + $pushRes.message)
                }
            } catch {
                Write-Warning "[Server PC Sync] Finished with exit code $($pushProc.ExitCode)."
            }
        } elseif ($pushProc.ExitCode -ne 0) {
            Write-Warning "[Server PC Sync] Could not push update immediately (exit $($pushProc.ExitCode)); Host Oflo will retry automatically in the background."
        }
    }
}
