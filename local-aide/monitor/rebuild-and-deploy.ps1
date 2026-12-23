[CmdletBinding()]
param(
    [switch]$StageOnly,
    [switch]$SkipRustBuild,
    [switch]$SkipStartupRegistration,
    [switch]$SkipServerPush
)

$ErrorActionPreference = 'Stop'
$MonitorDir   = $PSScriptRoot
$LocalAideDir = Split-Path -Parent $MonitorDir
$RepoRoot     = Split-Path -Parent $LocalAideDir
$BuildScript  = Join-Path $RepoRoot 'scripts\build-oflo.ps1'

if (-not (Test-Path -LiteralPath $BuildScript)) {
    throw "Unified Oflo build script not found at $BuildScript"
}

Write-Host '[rebuild-and-deploy] Forwarding to scripts\build-oflo.ps1...' -ForegroundColor Cyan
& $BuildScript -StageOnly:$StageOnly -SkipRustBuild:$SkipRustBuild -SkipStartupRegistration:$SkipStartupRegistration -SkipServerPush:$SkipServerPush
if ($null -ne $LASTEXITCODE -and $LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
