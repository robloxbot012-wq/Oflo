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
$stoppedList = New-Object 'System.Collections.Generic.List[string]'
foreach ($prevSvc in @($baseline['stoppedServices'])) {
    if ($prevSvc -and (-not $stoppedList.Contains([string]$prevSvc))) {
        $stoppedList.Add([string]$prevSvc)
    }
}
$newlyStopped = New-Object 'System.Collections.Generic.List[string]'
$warnings = New-Object 'System.Collections.Generic.List[string]'
$errors = New-Object 'System.Collections.Generic.List[string]'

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
    try {
        foreach ($pattern in $uniqueTargets) {
            $matched = @($allServices | Where-Object { $_.Name -like $pattern })
            foreach ($svc in $matched) {
                if (Test-ProtectedService -ServiceName $svc.Name -Config $cfg) {
                    $warnings.Add("Skipped protected service: $($svc.Name)")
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
                    $newlyStopped.Add([string]$svc.Name)
                    $changes++
                    continue
                }

                try {
                    Stop-Service -Name $svc.Name -Force -ErrorAction SilentlyContinue
                    if (-not $stoppedList.Contains([string]$svc.Name)) {
                        $stoppedList.Add([string]$svc.Name)
                        $baselineDirty = $true
                    }
                    $newlyStopped.Add([string]$svc.Name)
                    $changes++
                } catch {
                    $warnings.Add("Could not runtime-stop service '$($svc.Name)': $_")
                }
            }
        }
    } finally {
        foreach ($sObj in $allServices) {
            if ($null -ne $sObj) { $sObj.Dispose() }
        }
    }
    if (-not $simOnly) {
        $baseline['stoppedServices'] = @($stoppedList.ToArray())
    }
}

if ($Restore) {
    $toRestore = New-Object 'System.Collections.Generic.List[string]'
    foreach ($sn in @($baseline['stoppedServices'])) {
        if ($sn -and (-not $toRestore.Contains([string]$sn))) { $toRestore.Add([string]$sn) }
    }
    if ($baseline['services'] -is [System.Collections.IDictionary]) {
        foreach ($sn in @($baseline['services'].Keys)) {
            $orig = $baseline['services'][$sn]
            if ($orig -is [System.Collections.IDictionary] -and $orig.Contains('wasRunning') -and [bool]$orig['wasRunning']) {
                if (-not $toRestore.Contains([string]$sn)) { $toRestore.Add([string]$sn) }
            }
        }
    }

    $stillStopped = New-Object 'System.Collections.Generic.List[string]'
    if ($toRestore.Count -gt 0) {
        $svcByLower = @{}
        $batchedRestore = @(Get-Service -Name @($toRestore.ToArray()) -ErrorAction SilentlyContinue)
        try {
            foreach ($sItem in $batchedRestore) {
                if ($null -ne $sItem) { $svcByLower[$sItem.Name.ToLowerInvariant()] = $sItem }
            }
            foreach ($svcName in $toRestore) {
                $svcKey = $svcName.ToLowerInvariant()
                if (-not $svcByLower.ContainsKey($svcKey)) { continue }
                $svcObj = $svcByLower[$svcKey]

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
                    $warnings.Add("Could not restart service '$svcName': $_")
                    $stillStopped.Add([string]$svcName)
                }
            }
        } finally {
            foreach ($sItem in $batchedRestore) {
                if ($null -ne $sItem) { $sItem.Dispose() }
            }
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
$status = if ($errors.Count -gt 0) { 'Failed' } elseif ($changes -gt 0) { 'Applied' } else { 'Unchanged' }
return [ordered]@{
    status              = $status
    level               = $resolvedLevel
    changes             = $changes
    stoppedServiceCount = @($reportedStopped).Count
    stoppedServices     = @($reportedStopped)
    warnings            = @($warnings.ToArray())
    errors              = @($errors.ToArray())
}
