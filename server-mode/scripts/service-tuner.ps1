#Requires -Version 5.1
<#
.SYNOPSIS
    Reversible allowlist-guarded Windows & vendor service tuner for Server Mode.
    Captures raw registry Start DWORD + DelayedAutostart + Running state once in baseline.
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [switch]$Apply,
    [switch]$Restore,
    [ValidateSet('Safe', 'DedicatedAI')][string]$Profile = 'Safe',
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
    return [ordered]@{ status = 'Failed'; changes = 0; warnings = @(); errors = @('Administrator privileges required for service-tuner.ps1.') }
}

$baseline = Read-BaselineSnapshot -StateDir $StateDir
$baselineDirty = $false
$changes = 0
$warnings = @()
$errors = @()

function Get-ServiceRegInfo {
    param([string]$SvcName)
    $regPath = "HKLM:\SYSTEM\CurrentControlSet\Services\$SvcName"
    if (-not (Test-Path -LiteralPath $regPath)) { return $null }
    $props = Get-ItemProperty -LiteralPath $regPath -ErrorAction SilentlyContinue
    if ($null -eq $props) { return $null }
    $startVal = if ($props.PSObject.Properties.Name -contains 'Start') { [int]$props.Start } else { 3 }
    $delayed = if ($props.PSObject.Properties.Name -contains 'DelayedAutostart') { [int]$props.DelayedAutostart } else { 0 }
    return [ordered]@{
        regPath          = $regPath
        startDword       = $startVal
        delayedAutoStart = $delayed
    }
}

if ($Apply) {
    $targets = New-Object System.Collections.ArrayList
    foreach ($s in @($cfg['safeDisableServices'])) { [void]$targets.Add([string]$s) }
    if ($Profile -eq 'DedicatedAI') {
        foreach ($s in @($cfg['dedicatedAIDisableServices'])) { [void]$targets.Add([string]$s) }
    }
    foreach ($s in @($cfg['extraDisableServices'])) { [void]$targets.Add([string]$s) }
    $uniqueTargets = Merge-UniqueStringArray @() $targets.ToArray()

    $allServices = @(Get-Service -ErrorAction SilentlyContinue)
    foreach ($pattern in $uniqueTargets) {
        $matched = @($allServices | Where-Object { $_.Name -like $pattern })
        foreach ($svc in $matched) {
            if (Test-ProtectedService -ServiceName $svc.Name -Config $cfg) {
                $warnings += "Skipped protected service: $($svc.Name)"
                continue
            }
            $regInfo = Get-ServiceRegInfo -SvcName $svc.Name
            if ($null -eq $regInfo) { continue }

            $wasRunning = ($svc.Status -eq [System.ServiceProcess.ServiceControllerStatus]::Running)
            $alreadyDisabled = ($regInfo.startDword -eq 4 -and -not $wasRunning)
            if ($alreadyDisabled) { continue }

            $entry = [ordered]@{
                startDword       = $regInfo.startDword
                delayedAutoStart = $regInfo.delayedAutoStart
                wasRunning       = $wasRunning
            }
            if (Save-BaselineKeyOnce -Baseline $baseline -PathSegments @('services', $svc.Name) -Value $entry) {
                $baselineDirty = $true
            }

            if ($simOnly) {
                Write-Host "[DryRun] Would stop & disable service '$($svc.Name)' (orig Start=$($regInfo.startDword), Running=$wasRunning)" -ForegroundColor Cyan
                $changes++
                continue
            }

            try {
                if ($wasRunning) {
                    Stop-Service -Name $svc.Name -Force -ErrorAction SilentlyContinue
                }
                Set-ItemProperty -LiteralPath $regInfo.regPath -Name 'Start' -Value 4 -Type DWord -Force
                $changes++
            } catch {
                $warnings += "Could not disable service '$($svc.Name)': $_"
            }
        }
    }
}

if ($Restore) {
    if ($baseline['services'] -is [System.Collections.IDictionary]) {
        foreach ($svcName in @($baseline['services'].Keys)) {
            $orig = $baseline['services'][$svcName]
            $regPath = "HKLM:\SYSTEM\CurrentControlSet\Services\$svcName"
            if (-not (Test-Path -LiteralPath $regPath)) { continue }

            if ($simOnly) {
                Write-Host "[DryRun] Would restore service '$svcName' (Start=$($orig['startDword']), Delayed=$($orig['delayedAutoStart']), Restart=$($orig['wasRunning']))" -ForegroundColor Cyan
                $changes++
                continue
            }

            try {
                Set-ItemProperty -LiteralPath $regPath -Name 'Start' -Value ([int]$orig['startDword']) -Type DWord -Force
                if ([int]$orig['delayedAutoStart'] -gt 0) {
                    Set-ItemProperty -LiteralPath $regPath -Name 'DelayedAutostart' -Value ([int]$orig['delayedAutoStart']) -Type DWord -Force
                }
                if ([bool]$orig['wasRunning']) {
                    Start-Service -Name $svcName -ErrorAction SilentlyContinue
                }
                $changes++
            } catch {
                $warnings += "Could not restore service '$svcName': $_"
            }
        }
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
