#Requires -Version 5.1
<#
.SYNOPSIS
    Reboot-safe, runtime-only allowlist-guarded Windows & vendor service tuner for Server Mode.
    NEVER modifies service startup types (runtime Stop-Service / Start-Service only).
    Records every stopped service in baseline['stoppedServices'] so Restore restarts all of them.
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [switch]$Apply,
    [switch]$Restore,
    [ValidateSet('Low', 'Medium', 'Aggressive')][string]$Level,
    [ValidateSet('Safe', 'DedicatedAI')][string]$Profile,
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
$resolvedLevel = Resolve-ServerModeLevel -Level $Level -Profile $Profile -Config $cfg
$plan = Get-ServerModeLevelPlan -Level $resolvedLevel -Config $cfg
$isAdmin = Test-ServerModeAdmin
$simOnly = [bool]($DryRun -or $WhatIfPreference)

if (-not $Apply -and -not $Restore) {
    return [ordered]@{
        status              = 'NoOp'
        level               = $resolvedLevel
        changes             = 0
        stoppedServiceCount = 0
        stoppedServices     = @()
        warnings            = @()
        errors              = @()
    }
}
if (-not $isAdmin -and -not $simOnly) {
    return [ordered]@{
        status              = 'Failed'
        level               = $resolvedLevel
        changes             = 0
        stoppedServiceCount = 0
        stoppedServices     = @()
        warnings            = @()
        errors              = @('Administrator privileges required for service-tuner.ps1.')
    }
}

$baseline = Read-BaselineSnapshot -StateDir $StateDir
if (-not $baseline.Contains('stoppedServices') -or $null -eq $baseline['stoppedServices']) {
    $baseline['stoppedServices'] = @()
}
$baselineDirty = $false
$changes = 0
$stoppedList = New-Object System.Collections.ArrayList
foreach ($prevSvc in @($baseline['stoppedServices'])) {
    if ($prevSvc -and ($stoppedList -notcontains [string]$prevSvc)) {
        [void]$stoppedList.Add([string]$prevSvc)
    }
}
$newlyStopped = New-Object System.Collections.ArrayList
$warnings = @()
$errors = @()

if ($Apply) {
    # Low tier stops zero services.
    if ($resolvedLevel -eq 'Low') {
        return [ordered]@{
            status              = 'Unchanged'
            level               = $resolvedLevel
            changes             = 0
            stoppedServiceCount = 0
            stoppedServices     = @()
            warnings            = @()
            errors              = @()
        }
    }

    $uniqueTargets = @($plan['stopServices'])
    $allServices = @(Get-Service -ErrorAction SilentlyContinue)
    foreach ($pattern in $uniqueTargets) {
        $matched = @($allServices | Where-Object { $_.Name -like $pattern })
        foreach ($svc in $matched) {
            if (Test-ProtectedService -ServiceName $svc.Name -Config $cfg) {
                $warnings += "Skipped protected service: $($svc.Name)"
                continue
            }
            $wasRunning = ($svc.Status -eq [System.ServiceProcess.ServiceControllerStatus]::Running)
            if (-not $wasRunning) { continue }

            $entry = [ordered]@{
                wasRunning  = $true
                runtimeOnly = $true
            }
            if (Save-BaselineKeyOnce -Baseline $baseline -PathSegments @('services', $svc.Name) -Value $entry) {
                $baselineDirty = $true
            }

            if ($simOnly) {
                Write-Host "[DryRun] Would runtime-stop service '$($svc.Name)' (startup type untouched)" -ForegroundColor Cyan
                [void]$newlyStopped.Add([string]$svc.Name)
                $changes++
                continue
            }

            try {
                Stop-Service -Name $svc.Name -Force -ErrorAction SilentlyContinue
                if ($stoppedList -notcontains [string]$svc.Name) {
                    [void]$stoppedList.Add([string]$svc.Name)
                    $baselineDirty = $true
                }
                [void]$newlyStopped.Add([string]$svc.Name)
                $changes++
            } catch {
                $warnings += "Could not runtime-stop service '$($svc.Name)': $_"
            }
        }
    }
    if (-not $simOnly) {
        $baseline['stoppedServices'] = @($stoppedList.ToArray())
    }
}

if ($Restore) {
    $toRestore = New-Object System.Collections.ArrayList
    foreach ($sn in @($baseline['stoppedServices'])) {
        if ($sn -and ($toRestore -notcontains [string]$sn)) { [void]$toRestore.Add([string]$sn) }
    }
    if ($baseline['services'] -is [System.Collections.IDictionary]) {
        foreach ($sn in @($baseline['services'].Keys)) {
            $orig = $baseline['services'][$sn]
            if ($orig -is [System.Collections.IDictionary] -and $orig.Contains('wasRunning') -and [bool]$orig['wasRunning']) {
                if ($toRestore -notcontains [string]$sn) { [void]$toRestore.Add([string]$sn) }
            }
        }
    }

    $stillStopped = New-Object System.Collections.ArrayList
    foreach ($svcName in $toRestore) {
        $svcObj = Get-Service -Name $svcName -ErrorAction SilentlyContinue
        if ($null -eq $svcObj) { continue }

        if ($simOnly) {
            Write-Host "[DryRun] Would runtime-start service '$svcName'" -ForegroundColor Cyan
            $changes++
            continue
        }

        try {
            if ($svcObj.Status -ne [System.ServiceProcess.ServiceControllerStatus]::Running) {
                Start-Service -Name $svcName -ErrorAction Stop
            }
            $changes++
            $baselineDirty = $true
        } catch {
            $warnings += "Could not restart service '$svcName': $_"
            [void]$stillStopped.Add([string]$svcName)
        }
    }
    if (-not $simOnly) {
        $baseline['stoppedServices'] = @($stillStopped.ToArray())
        $baselineDirty = $true
    }
}

if ($baselineDirty -and -not $simOnly) {
    Write-BaselineSnapshot -StateDir $StateDir -Baseline $baseline
}

$reportedStopped = @(if ($Restore) { @() } else { @($newlyStopped.ToArray()) })
$status = if (@($errors).Count -gt 0) { 'Failed' } elseif ($changes -gt 0) { 'Applied' } else { 'Unchanged' }
return [ordered]@{
    status              = $status
    level               = $resolvedLevel
    changes             = $changes
    stoppedServiceCount = @($reportedStopped).Count
    stoppedServices     = @($reportedStopped)
    warnings            = @($warnings)
    errors              = @($errors)
}
