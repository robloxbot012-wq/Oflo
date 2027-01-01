#Requires -Version 5.1
<#
.SYNOPSIS
    Backwards-compatible setup entrypoint for JStack/server-mode.
    Resolves all paths via $PSScriptRoot and delegates to server-mode.ps1.
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [ValidateSet('Low', 'Medium', 'Aggressive')][string]$Level,
    [ValidateSet('Safe', 'DedicatedAI')][string]$Profile,
    [switch]$SkipPowerTune,
    [switch]$SkipLanAccess,
    [switch]$SkipRamCleanup,
    [switch]$NoTask,
    [switch]$InstallHelper,
    [switch]$DryRun,
    [int[]]$LanListenPorts = @(11434, 11435, 11437, 11438, 50052),
    [string]$ConfigPath,
    [string]$StateDir
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$controller = Join-Path $PSScriptRoot 'server-mode.ps1'
$simOnly = [bool]($DryRun -or $WhatIfPreference)

if ($InstallHelper) {
    Write-Host '=== Installing Admin-ACL Tray Helper Tasks ===' -ForegroundColor Cyan
    $hArgs = @{ Action = 'InstallHelper' }
    if ($ConfigPath) { $hArgs['ConfigPath'] = $ConfigPath }
    if ($simOnly) { $hArgs['DryRun'] = $true }
    & $controller @hArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$applyArgs = @{
    Action         = 'Apply'
    LanListenPorts = $LanListenPorts
}
if ($Level) { $applyArgs['Level'] = $Level }
if ($Profile) { $applyArgs['Profile'] = $Profile }
if ($SkipPowerTune) { $applyArgs['SkipPowerTune'] = $true }
if ($SkipLanAccess) { $applyArgs['SkipLanAccess'] = $true }
if ($SkipRamCleanup) { $applyArgs['SkipRamCleanup'] = $true }
if ($NoTask) { $applyArgs['NoTask'] = $true }
if ($simOnly) { $applyArgs['DryRun'] = $true }
if ($ConfigPath) { $applyArgs['ConfigPath'] = $ConfigPath }
if ($StateDir) { $applyArgs['StateDir'] = $StateDir }

& $controller @applyArgs
$applyCode = $LASTEXITCODE

Write-Host ''
$healthArgs = @{}
if ($ConfigPath) { $healthArgs['ConfigPath'] = $ConfigPath }
if ($StateDir) { $healthArgs['StateDir'] = $StateDir }
& (Join-Path $PSScriptRoot 'scripts\server-health.ps1') @healthArgs

exit $applyCode
