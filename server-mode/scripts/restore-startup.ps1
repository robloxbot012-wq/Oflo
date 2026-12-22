#Requires -Version 5.1
<#
.SYNOPSIS
    Backwards-compatible startup-only restore wrapper delegating to server-mode.ps1.
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [string]$StateDir,
    [string]$LogDir,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$scriptRoot = Split-Path -Parent $PSScriptRoot
$ramScript = Join-Path $PSScriptRoot 'ram-optimizer.ps1'
$fwd = @{ Restore = $true; StartupOnly = $true }
if ($StateDir) { $fwd['StateDir'] = $StateDir }
if ($LogDir) { $fwd['LogDir'] = $LogDir }
if ($DryRun -or $WhatIfPreference) { $fwd['DryRun'] = $true }

& $ramScript @fwd
