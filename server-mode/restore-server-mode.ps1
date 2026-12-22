#Requires -Version 5.1
<#
.SYNOPSIS
    One-command rollback entrypoint restoring normal Windows desktop mode from baseline-snapshot.json.
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [switch]$RevertBootTier,
    [ValidateSet('All', 'StartupOnly')][string]$Scope = 'All',
    [switch]$DryRun,
    [switch]$Json,
    [string]$ConfigPath,
    [string]$StateDir
)

$fwd = @{ Action = 'Restore'; Scope = $Scope }
if ($RevertBootTier) { $fwd['RevertBootTier'] = $true }
if ($DryRun -or $WhatIfPreference) { $fwd['DryRun'] = $true }
if ($Json) { $fwd['Json'] = $true }
if ($ConfigPath) { $fwd['ConfigPath'] = $ConfigPath }
if ($StateDir) { $fwd['StateDir'] = $StateDir }

& (Join-Path $PSScriptRoot 'server-mode.ps1') @fwd
exit $LASTEXITCODE
