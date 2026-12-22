#Requires -Version 5.1
<#
.SYNOPSIS
    Delta-tracked Windows Defender AI path/process exclusion manager.
    Real-Time Protection ALWAYS stays enabled. Only removes exclusions added by Server Mode.
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [switch]$Apply,
    [switch]$Restore,
    [switch]$DryRun,
    [string]$ConfigPath,
    [string]$StateDir
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$scriptRoot = Split-Path -Parent $PSScriptRoot
Import-Module (Join-Path $scriptRoot 'lib\ServerMode.Core.psm1') -Force -DisableNameChecking

$defaults = Get-ServerModeDefaultPaths -ScriptRoot $scriptRoot
if (-not $StateDir) { $StateDir = $defaults.StateDir }
$cfg = Import-ServerModeConfig -ConfigPath $ConfigPath -ScriptRoot $scriptRoot
$isAdmin = Test-ServerModeAdmin
$simOnly = [bool]($DryRun -or $WhatIfPreference)

if (-not $Apply -and -not $Restore) {
    return [ordered]@{ status = 'NoOp'; changes = 0; warnings = @(); errors = @() }
}
if (-not $isAdmin -and -not $simOnly) {
    return [ordered]@{ status = 'Failed'; changes = 0; warnings = @(); errors = @('Administrator privileges required for defender-exclusions.ps1.') }
}

if (-not (Get-Command Get-MpPreference -ErrorAction SilentlyContinue)) {
    return [ordered]@{ status = 'Unchanged'; changes = 0; warnings = @('Windows Defender cmdlets unavailable.'); errors = @() }
}

$baseline = Read-BaselineSnapshot -StateDir $StateDir
if (-not ($baseline['defenderAdded'] -is [System.Collections.IDictionary])) {
    $baseline['defenderAdded'] = [ordered]@{ paths = @(); processes = @() }
}
$baselineDirty = $false
$changes = 0
$warnings = @()
$errors = @()

$mp = Get-MpPreference -ErrorAction Stop
$existingPaths = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
foreach ($p in @($mp.ExclusionPath)) { if ($p) { [void]$existingPaths.Add([string]$p) } }
$existingProcs = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
foreach ($p in @($mp.ExclusionProcess)) { if ($p) { [void]$existingProcs.Add([string]$p) } }

if ($Apply) {
    $addedPaths = New-Object System.Collections.ArrayList
    foreach ($x in @($baseline['defenderAdded']['paths'])) { [void]$addedPaths.Add([string]$x) }
    $addedProcs = New-Object System.Collections.ArrayList
    foreach ($x in @($baseline['defenderAdded']['processes'])) { [void]$addedProcs.Add([string]$x) }

    foreach ($p in @($cfg['defenderExcludePaths'])) {
        if (-not (Test-ValidDefenderPath $p)) {
            $warnings += "Skipped invalid Defender path: $p"
            continue
        }
        if ($existingPaths.Contains($p)) { continue }
        if ($simOnly) {
            Write-Host "[DryRun] Would add Defender ExclusionPath: $p" -ForegroundColor Cyan
            $changes++
            continue
        }
        try {
            Add-MpPreference -ExclusionPath $p -ErrorAction Stop
            if ($addedPaths -notcontains $p) { [void]$addedPaths.Add($p); $baselineDirty = $true }
            $changes++
        } catch {
            $errors += "Add-MpPreference ExclusionPath '$p' failed: $_"
        }
    }

    foreach ($proc in @($cfg['defenderExcludeProcesses'])) {
        if (-not (Test-ValidDefenderProcess $proc)) {
            $warnings += "Skipped invalid Defender process: $proc"
            continue
        }
        if ($existingProcs.Contains($proc)) { continue }
        if ($simOnly) {
            Write-Host "[DryRun] Would add Defender ExclusionProcess: $proc" -ForegroundColor Cyan
            $changes++
            continue
        }
        try {
            Add-MpPreference -ExclusionProcess $proc -ErrorAction Stop
            if ($addedProcs -notcontains $proc) { [void]$addedProcs.Add($proc); $baselineDirty = $true }
            $changes++
        } catch {
            $errors += "Add-MpPreference ExclusionProcess '$proc' failed: $_"
        }
    }

    $baseline['defenderAdded']['paths'] = @($addedPaths.ToArray())
    $baseline['defenderAdded']['processes'] = @($addedProcs.ToArray())
}

if ($Restore) {
    $remainingPaths = New-Object System.Collections.ArrayList
    foreach ($p in @($baseline['defenderAdded']['paths'])) {
        if (-not $existingPaths.Contains($p)) { continue }
        if ($simOnly) {
            Write-Host "[DryRun] Would remove Defender ExclusionPath: $p" -ForegroundColor Cyan
            $changes++
            continue
        }
        try {
            Remove-MpPreference -ExclusionPath $p -ErrorAction Stop
            $changes++
            $baselineDirty = $true
        } catch {
            $warnings += "Remove-MpPreference ExclusionPath '$p' failed: $_"
            [void]$remainingPaths.Add($p)
        }
    }

    $remainingProcs = New-Object System.Collections.ArrayList
    foreach ($proc in @($baseline['defenderAdded']['processes'])) {
        if (-not $existingProcs.Contains($proc)) { continue }
        if ($simOnly) {
            Write-Host "[DryRun] Would remove Defender ExclusionProcess: $proc" -ForegroundColor Cyan
            $changes++
            continue
        }
        try {
            Remove-MpPreference -ExclusionProcess $proc -ErrorAction Stop
            $changes++
            $baselineDirty = $true
        } catch {
            $warnings += "Remove-MpPreference ExclusionProcess '$proc' failed: $_"
            [void]$remainingProcs.Add($proc)
        }
    }

    if (-not $simOnly) {
        $baseline['defenderAdded']['paths'] = @($remainingPaths.ToArray())
        $baseline['defenderAdded']['processes'] = @($remainingProcs.ToArray())
    }
}

if ($baselineDirty -and -not $simOnly) {
    Write-BaselineSnapshot -StateDir $StateDir -Baseline $baseline
}

$status = if ($errors.Count -gt 0) { 'Failed' } elseif ($changes -gt 0) { 'Applied' } else { 'Unchanged' }
return [ordered]@{
    status   = $status
    changes  = $changes
    warnings = $warnings
    errors   = $errors
}
