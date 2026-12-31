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

function Copy-BinarySafe {
    param(
        [Parameter(Mandatory = $true)][string]$Source,
        [Parameter(Mandatory = $true)][string]$Destination,
        [Parameter(Mandatory = $true)][string]$Label
    )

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
        Copy-Item -Force -LiteralPath $Source -Destination $Destination
        $sizeKb = [Math]::Round((Get-Item -LiteralPath $Destination).Length / 1KB, 1)
        Write-Host "[build-rust] $Label $Destination ($sizeKb KB)" -ForegroundColor Green
    } catch {
        Write-Warning "[build-rust] Skipping locked running binary $Destination (will refresh after host restart): $($_.Exception.Message)"
    }
}

Write-Host "[build-rust] Building JStack / Oflo Rust workspace ($Profile): oflo-mcp, jstack-fast, jstack-router, oflo-verifyd, oflo-node..." -ForegroundColor Cyan
$prevRustFlags = $env:RUSTFLAGS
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
    $env:RUSTFLAGS = $prevRustFlags
    throw "cargo build failed for rust/Cargo.toml (exit $cargoExit)"
}

if (-not (Test-Path -LiteralPath $RustEngineManifest)) {
    $env:RUSTFLAGS = $prevRustFlags
    throw "Rust graph engine manifest not found at $RustEngineManifest"
}

Write-Host "[build-rust] Building native WPF graph & telemetry engine ($Profile): jstack_graph_engine.dll..." -ForegroundColor Cyan
$engineArgs = @('build', '--manifest-path', $RustEngineManifest)
if (-not $DebugBuild) {
    $engineArgs += '--release'
}
& cargo @engineArgs
$engExit = $LASTEXITCODE
$env:RUSTFLAGS = $prevRustFlags
if ($engExit -ne 0) {
    throw "cargo build failed for local-aide/monitor/rust-engine/Cargo.toml (exit $engExit)"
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
    foreach ($pn in @('jstack-router', 'oflo-node', 'oflo-verifyd', 'oflo-engine', 'oflo-rpc')) {
        Get-Process -Name $pn -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Milliseconds 300
} catch {}

$cliBins = @(
    'oflo-mcp.exe',
    'jstack-fast.exe',
    'jstack-router.exe',
    'oflo-verifyd.exe',
    'oflo-node.exe',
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
