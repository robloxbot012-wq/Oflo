#Requires -Version 5.1
[CmdletBinding()]
param(
    [switch]$DebugBuild,
    [switch]$InstallToLocalAide
)

$ErrorActionPreference = 'Stop'
$RepoRoot           = Split-Path -Parent $PSScriptRoot
$RustDir            = Join-Path $RepoRoot 'rust'
$RustManifest       = Join-Path $RustDir 'Cargo.toml'
$BinDir             = Join-Path $RustDir 'bin'
$RustEngineDir      = Join-Path $RepoRoot 'local-aide\monitor\rust-engine'
$RustEngineManifest = Join-Path $RustEngineDir 'Cargo.toml'
$Profile            = if ($DebugBuild) { 'debug' } else { 'release' }
$TargetProfileDir   = Join-Path (Join-Path $RustDir 'target') $Profile
$RustEngineDll      = Join-Path (Join-Path (Join-Path $RustEngineDir 'target') $Profile) 'jstack_graph_engine.dll'

function Remove-StaleOldBinaries {
    param([Parameter(Mandatory = $true)][string]$Destination)
    $dstDir = Split-Path -Parent $Destination
    $leaf = Split-Path -Leaf $Destination
    if (-not $dstDir -or -not (Test-Path -LiteralPath $dstDir)) { return }
    Get-ChildItem -LiteralPath $dstDir -Filter "$leaf*.old" -File -ErrorAction SilentlyContinue | ForEach-Object {
        try { Remove-Item -LiteralPath $_.FullName -Force -ErrorAction SilentlyContinue } catch {}
    }
}

function Copy-BinarySafe {
    param(
        [Parameter(Mandatory = $true)][string]$Source,
        [Parameter(Mandatory = $true)][string]$Destination,
        [Parameter(Mandatory = $true)][string]$Label
    )

    if (-not (Test-Path -LiteralPath $Source)) {
        throw "Source binary not found: $Source"
    }
    $dstDir = Split-Path -Parent $Destination
    if ($dstDir -and -not (Test-Path -LiteralPath $dstDir)) {
        New-Item -ItemType Directory -Force -Path $dstDir | Out-Null
    }

    # Best-effort cleanup of prior rename-aside *.old binaries once previous hosts exit
    Remove-StaleOldBinaries -Destination $Destination

    $srcHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $Source).Hash
    if (Test-Path -LiteralPath $Destination) {
        try {
            $dstHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $Destination).Hash
            if ($dstHash -eq $srcHash) {
                $sizeKb = [Math]::Round((Get-Item -LiteralPath $Destination).Length / 1KB, 1)
                Write-Host "[build-rust] Up-to-date ($Label): $Destination ($sizeKb KB, SHA-256 unchanged)" -ForegroundColor DarkGray
                return
            }
        } catch {
            Write-Warning "[build-rust] Could not hash existing $Destination (may be locked): $($_.Exception.Message)"
        }
    }

    try {
        Copy-Item -Force -LiteralPath $Source -Destination $Destination -ErrorAction Stop
        $sizeKb = [Math]::Round((Get-Item -LiteralPath $Destination).Length / 1KB, 1)
        Write-Host "[build-rust] $Label $Destination ($sizeKb KB)" -ForegroundColor Green
        return
    } catch {
        $copyErr = $_
        # Self-healing atomic rename-aside fallback: Windows NTFS allows renaming a running EXE in place
        if (Test-Path -LiteralPath $Destination) {
            $oldPath = "$Destination.old"
            if (Test-Path -LiteralPath $oldPath) {
                try { Remove-Item -LiteralPath $oldPath -Force -ErrorAction Stop } catch {
                    $oldPath = "$Destination.$PID.$([DateTime]::UtcNow.ToString('yyyyMMddHHmmss')).old"
                }
            }
            try {
                Move-Item -LiteralPath $Destination -Destination $oldPath -Force -ErrorAction Stop
                Copy-Item -Force -LiteralPath $Source -Destination $Destination -ErrorAction Stop
                $newHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $Destination).Hash
                if ($newHash -ne $srcHash) {
                    throw "SHA-256 mismatch after rename-aside copy ($Destination)"
                }
                $sizeKb = [Math]::Round((Get-Item -LiteralPath $Destination).Length / 1KB, 1)
                Write-Host "[build-rust] $Label $Destination ($sizeKb KB) [self-healed locked EXE via rename-aside -> $(Split-Path -Leaf $oldPath)]" -ForegroundColor Yellow
                return
            } catch {
                throw "[build-rust] Failed to stage locked binary ${Destination}: $($_.Exception.Message) (initial copy error: $($copyErr.Exception.Message))"
            }
        }
        throw $copyErr
    }
}

if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    throw "Rust toolchain ('cargo') not found on PATH. Install rustup from https://rustup.rs/ and retry."
}

Write-Host "[build-rust] Building JStack / Oflo Rust workspace ($Profile): oflo-mcp, jstack-fast, jstack-router, oflo-verifyd, oflo-engine, oflo-rpc, oflo-bench..." -ForegroundColor Cyan
$prevRustFlags = $env:RUSTFLAGS
try {
    if (-not $DebugBuild -and [string]::IsNullOrWhiteSpace($env:RUSTFLAGS)) {
        # Portable x86-64-v3 (AVX2 + FMA + BMI2) boosts SIMD scanning, JSON, hashing, and sampling across modern CPUs.
        $env:RUSTFLAGS = "-C target-cpu=x86-64-v3"
    }
    $cargoArgs = @('build', '--manifest-path', $RustManifest, '--workspace')
    if (-not $DebugBuild) {
        $cargoArgs += '--release'
    }
    & cargo @cargoArgs
    $cargoExit = $LASTEXITCODE
    if ($cargoExit -ne 0) {
        throw "cargo build failed for rust/Cargo.toml (exit $cargoExit)"
    }

    if (-not (Test-Path -LiteralPath $RustEngineManifest)) {
        throw "Rust graph engine manifest not found at $RustEngineManifest"
    }

    Write-Host "[build-rust] Building native WPF graph & telemetry engine ($Profile): jstack_graph_engine.dll..." -ForegroundColor Cyan
    $engineArgs = @('build', '--manifest-path', $RustEngineManifest)
    if (-not $DebugBuild) {
        $engineArgs += '--release'
    }
    & cargo @engineArgs
    $engExit = $LASTEXITCODE
    if ($engExit -ne 0) {
        throw "cargo build failed for local-aide/monitor/rust-engine/Cargo.toml (exit $engExit)"
    }
} finally {
    if ($null -eq $prevRustFlags) {
        Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
    } else {
        $env:RUSTFLAGS = $prevRustFlags
    }
}
if (-not (Test-Path -LiteralPath $RustEngineDll)) {
    throw "Expected native engine DLL not found at $RustEngineDll"
}
$dllKb = [Math]::Round((Get-Item -LiteralPath $RustEngineDll).Length / 1KB, 1)
Write-Host "[build-rust] Built $RustEngineDll ($dllKb KB)" -ForegroundColor Green

New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
$localBin = $null
if ($InstallToLocalAide) {
    $localBin = Join-Path $env:USERPROFILE 'local-aide\bin'
    New-Item -ItemType Directory -Force -Path $localBin | Out-Null
}

# Stop running Oflo cluster sidecars / router before staging binaries so locks never skip fresh builds
# (never kills IDE stdio MCP servers that have no cluster-daemon/worker subcommand).
try {
    Get-CimInstance Win32_Process -Filter "Name='oflo-mcp.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match '\b(cluster-daemon|worker)\b' } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    foreach ($pn in @('jstack-router', 'oflo-verifyd', 'oflo-engine', 'oflo-rpc')) {
        Get-Process -Name $pn -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Milliseconds 300
} catch {}

$cliBins = @(
    'oflo-mcp.exe',
    'jstack-fast.exe',
    'jstack-router.exe',
    'oflo-verifyd.exe',
    'oflo-engine.exe',
    'oflo-rpc.exe',
    'oflo-bench.exe'
)
foreach ($b in $cliBins) {
    $src = Join-Path $TargetProfileDir $b
    if (-not (Test-Path -LiteralPath $src)) {
        throw "Expected Rust binary not found at $src"
    }
    Copy-BinarySafe -Source $src -Destination (Join-Path $BinDir $b) -Label 'Staged'
    if ($InstallToLocalAide) {
        Copy-BinarySafe -Source $src -Destination (Join-Path $localBin $b) -Label 'Installed'
    }
}

Copy-BinarySafe -Source $RustEngineDll -Destination (Join-Path $BinDir 'jstack_graph_engine.dll') -Label 'Staged'
if ($InstallToLocalAide -and $localBin) {
    Copy-BinarySafe -Source $RustEngineDll -Destination (Join-Path $localBin 'jstack_graph_engine.dll') -Label 'Installed'
}

$fatbinsSrc = @(
    (Join-Path $RepoRoot 'cuda\build\fatbins'),
    (Join-Path $RepoRoot 'cuda\fatbins')
) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if ($fatbinsSrc) {
    $fbTargets = @((Join-Path $BinDir 'fatbins'))
    if ($InstallToLocalAide -and $localBin) {
        $fbTargets += (Join-Path $localBin 'fatbins')
    }
    foreach ($fbDstRoot in $fbTargets) {
        Get-ChildItem -LiteralPath $fatbinsSrc -Recurse -File -Filter '*.fatbin' | ForEach-Object {
            $rel = $_.FullName.Substring($fatbinsSrc.Length).TrimStart('\', '/')
            $dstFb = Join-Path $fbDstRoot $rel
            Copy-BinarySafe -Source $_.FullName -Destination $dstFb -Label 'Fatbin'
        }
    }
}
