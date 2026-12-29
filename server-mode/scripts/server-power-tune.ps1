#Requires -Version 5.1
<#
.SYNOPSIS
    Configures or restores Windows power plan, CPU core parking, PCIe ASPM,
    Win32PrioritySeparation, and inference process priority for Server Mode.
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [switch]$Apply,
    [switch]$Restore,
    [switch]$StatusOnly,
    [switch]$BoostInferencePriority,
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
$isAdmin = Test-ServerModeAdmin
$simOnly = [bool]($DryRun -or $WhatIfPreference)

$ultimateTemplateGuid = 'e9a42b02-d5df-448d-aa00-03f14749eb61'
$highPerfTemplateGuid = '8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c'
$managedPlanName = 'JStack Server Mode'
$priorityRegPath = 'HKLM:\SYSTEM\CurrentControlSet\Control\PriorityControl'

function Invoke-PowerCfgChecked {
    param([string[]]$Arguments)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $out = & powercfg @Arguments 2>&1
        $code = $LASTEXITCODE
        return [pscustomobject]@{ ExitCode = $code; Output = (($out | ForEach-Object { [string]$_ }) -join "`n") }
    } finally {
        $ErrorActionPreference = $prev
    }
}

function Find-SchemeByName {
    param([string]$PlanName)
    $res = Invoke-PowerCfgChecked -Arguments @('/list')
    foreach ($line in ($res.Output -split "`r?`n")) {
        if ($line -match [regex]::Escape("($PlanName)") -and $line -match '([0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12})') {
            return $Matches[1].ToLowerInvariant()
        }
    }
    return $null
}

function Get-CurrentActiveScheme {
    try {
        $snap = Get-ActivePowerSchemeSnapshot
        if ($null -ne $snap -and -not [string]::IsNullOrWhiteSpace([string]$snap['activeSchemeGuid'])) {
            return [pscustomobject]@{
                Guid = [string]$snap['activeSchemeGuid']
                Name = [string]$snap['activeSchemeName']
            }
        }
    } catch {}
    $res = Invoke-PowerCfgChecked -Arguments @('/getactivescheme')
    $parsed = Parse-PowerCfgActiveGuid -PowerCfgText $res.Output
    if ($null -eq $parsed) {
        $listRes = Invoke-PowerCfgChecked -Arguments @('/list')
        $parsed = Parse-PowerCfgActiveGuid -PowerCfgText $listRes.Output
    }
    return $parsed
}

if ($StatusOnly) {
    $snap = Get-ActivePowerSchemeSnapshot
    $prioVal = $null
    try { $prioVal = (Get-ItemProperty -Path $priorityRegPath -Name 'Win32PrioritySeparation' -ErrorAction SilentlyContinue).Win32PrioritySeparation } catch {}
    return [ordered]@{
        isAdmin                 = $isAdmin
        activeSchemeGuid        = $snap['activeSchemeGuid']
        activeSchemeName        = $snap['activeSchemeName']
        acSleepSec              = $snap['acSleepSec']
        acHibernateSec          = $snap['acHibernateSec']
        acPcieAspm              = $snap['acPcieAspm']
        win32PrioritySeparation = $prioVal
    }
}

if (-not $Apply -and -not $Restore -and -not $BoostInferencePriority) {
    Write-Host 'No action specified. Use -Apply, -Restore, -StatusOnly, or -BoostInferencePriority.' -ForegroundColor Yellow
    return [ordered]@{ status = 'NoOp'; changes = 0; errors = @() }
}

$changes = 0
$errors = New-Object 'System.Collections.Generic.List[string]'
$warnings = New-Object 'System.Collections.Generic.List[string]'
$baseline = Read-BaselineSnapshot -StateDir $StateDir
$baselineDirty = $false

if ($Apply) {
    if (-not $isAdmin -and -not $simOnly) {
        $errors.Add('Administrator privileges required to apply power and scheduler tuning.')
        return [ordered]@{ status = 'Failed'; changes = 0; errors = @($errors.ToArray()); warnings = @($warnings.ToArray()) }
    }

    $active = Get-CurrentActiveScheme
    if ($active) {
        if (Save-BaselineKeyOnce -Baseline $baseline -PathSegments @('power', 'originalSchemeGuid') -Value $active.Guid) { $baselineDirty = $true }
        if (Save-BaselineKeyOnce -Baseline $baseline -PathSegments @('power', 'originalSchemeName') -Value $active.Name) { $baselineDirty = $true }
    }

    $managedGuid = $null
    if ($baseline['power'] -is [System.Collections.IDictionary] -and $baseline['power'].Contains('managedServerSchemeGuid') -and $baseline['power']['managedServerSchemeGuid']) {
        $candidateGuid = [string]$baseline['power']['managedServerSchemeGuid']
        $listTxt = (Invoke-PowerCfgChecked -Arguments @('/list')).Output
        if ($listTxt -match [regex]::Escape($candidateGuid)) { $managedGuid = $candidateGuid }
    }
    if (-not $managedGuid) {
        $managedGuid = Find-SchemeByName -PlanName $managedPlanName
    }

    if (-not $managedGuid) {
        if ($simOnly) {
            Write-Host "[DryRun] Would clone dedicated power plan '$managedPlanName' from Ultimate/High Performance." -ForegroundColor Cyan
            $managedGuid = '00000000-0000-0000-0000-000000000000'
            $changes++
        } else {
            $templateCandidates = New-Object 'System.Collections.Generic.List[string]'
            $templateCandidates.Add($ultimateTemplateGuid)
            $templateCandidates.Add($highPerfTemplateGuid)
            if ($active) { $templateCandidates.Add($active.Guid) }
            foreach ($tpl in $templateCandidates) {
                $dup = Invoke-PowerCfgChecked -Arguments @('/duplicatescheme', $tpl)
                if ($dup.ExitCode -eq 0 -and $dup.Output -match '([0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12})') {
                    $managedGuid = $Matches[1].ToLowerInvariant()
                    $null = Invoke-PowerCfgChecked -Arguments @('/changename', $managedGuid, $managedPlanName, 'Dedicated high-throughput Server Mode power profile')
                    break
                }
            }
            if (-not $managedGuid) {
                $errors.Add('Failed to create dedicated JStack Server Mode power scheme.')
                return [ordered]@{ status = 'Failed'; changes = $changes; errors = @($errors.ToArray()); warnings = @($warnings.ToArray()) }
            }
            $baseline['power']['managedServerSchemeGuid'] = $managedGuid
            $baselineDirty = $true
            $changes++
        }
    } else {
        if (Save-BaselineKeyOnce -Baseline $baseline -PathSegments @('power', 'managedServerSchemeGuid') -Value $managedGuid) { $baselineDirty = $true }
    }

    $acSettings = New-Object 'System.Collections.Generic.List[object]'
    foreach ($item in @(
        @{ Sub = 'SUB_SLEEP';      Set = 'STANDBYIDLE';   Val = '0';                                Label = 'AC Standby Idle' },
        @{ Sub = 'SUB_SLEEP';      Set = 'HIBERNATEIDLE'; Val = '0';                                Label = 'AC Hibernate Idle' },
        @{ Sub = 'SUB_SLEEP';      Set = 'HYBRIDSLEEP';   Val = '0';                                Label = 'AC Hybrid Sleep' },
        @{ Sub = 'SUB_DISK';       Set = 'DISKIDLE';      Val = '0';                                Label = 'AC Disk Spindown' },
        @{ Sub = 'SUB_VIDEO';      Set = 'VIDEOIDLE';     Val = [string]$cfg['videoIdleSecAc'];     Label = 'AC Monitor Timeout' },
        @{ Sub = 'SUB_PCIEXPRESS'; Set = 'ASPM';          Val = '0';                                Label = 'PCIe ASPM' }
    )) {
        $acSettings.Add($item)
    }
    if ($resolvedLevel -in @('Medium', 'Aggressive')) {
        foreach ($item in @(
            @{ Sub = '2a737441-1930-4402-8d77-b2bebba308a3'; Set = '48e6b7a6-50f5-4782-a5d4-53f8827e2261'; Val = '0'; Label = 'USB Selective Suspend' },
            @{ Sub = 'SUB_PROCESSOR';  Set = 'CPMINCORES';    Val = '100';                              Label = 'CPU Core Parking Min Cores' },
            @{ Sub = 'SUB_PROCESSOR';  Set = 'CPMAXCORES';    Val = '100';                              Label = 'CPU Core Parking Max Cores' },
            @{ Sub = 'SUB_PROCESSOR';  Set = '0cc5b647-c1df-4637-891a-dec35c318584'; Val = '100';       Label = 'CPU P-Core Parking Min Cores' },
            @{ Sub = 'SUB_PROCESSOR';  Set = 'ea062031-0e34-4ff1-9b6d-eb1059334028'; Val = '100';       Label = 'CPU P-Core Parking Max Cores' },
            @{ Sub = 'SUB_PROCESSOR';  Set = '36687f9e-e3a5-4dbf-b1dc-15eb381c50ef'; Val = '0';         Label = 'CPU Energy Performance Preference (0=Max Perf)' },
            @{ Sub = 'SUB_PROCESSOR';  Set = '93b8b6dc-0698-4d1c-9ee4-0644e900c85d'; Val = '2';         Label = 'Heterogeneous Scheduling Policy (Prefer P-Cores)' },
            @{ Sub = 'SUB_PROCESSOR';  Set = 'PERFBOOSTMODE'; Val = '2';                                Label = 'CPU Perf Boost Mode' },
            @{ Sub = 'SUB_PROCESSOR';  Set = 'PROCTHROTTLEMIN'; Val = [string]$cfg['cpuMinStateAcPct']; Label = 'CPU Min Processor State' },
            @{ Sub = 'SUB_PROCESSOR';  Set = 'PROCTHROTTLEMAX'; Val = '100';                            Label = 'CPU Max Processor State' }
        )) {
            $acSettings.Add($item)
        }
    }

    foreach ($s in $acSettings) {
        if ($simOnly) {
            Write-Host "[DryRun] Would set $($s.Label) ($($s.Set)) = $($s.Val) on $managedPlanName" -ForegroundColor Cyan
            $changes++
            continue
        }
        $r = Invoke-PowerCfgChecked -Arguments @('/setacvalueindex', $managedGuid, $s.Sub, $s.Set, $s.Val)
        if ($r.ExitCode -eq 0) {
            $changes++
        } else {
            $warnings.Add("Optional power setting $($s.Label) ($($s.Set)) returned exit $($r.ExitCode)")
        }
    }

    if ($simOnly) {
        Write-Host "[DryRun] Would activate power scheme '$managedPlanName'" -ForegroundColor Cyan
        $changes++
    } else {
        $act = Invoke-PowerCfgChecked -Arguments @('/setactive', $managedGuid)
        if ($act.ExitCode -ne 0) {
            $errors.Add("Failed to activate scheme ${managedGuid}: $($act.Output)")
        } else {
            $changes++
        }
    }

    # Win32PrioritySeparation = 0x18 (Long, Fixed quantum, No foreground boost — Medium/Aggressive only)
    if ($resolvedLevel -in @('Medium', 'Aggressive')) {
        $targetPrioInt = [Convert]::ToInt32([string]$cfg['win32PrioritySeparationHex'], 16)
        $existingProp = Get-ItemProperty -Path $priorityRegPath -Name 'Win32PrioritySeparation' -ErrorAction SilentlyContinue
        $origPrioObj = [ordered]@{
            existed = ($null -ne $existingProp)
            value   = if ($null -ne $existingProp) { [int]$existingProp.Win32PrioritySeparation } else { $null }
        }
        if (Save-BaselineKeyOnce -Baseline $baseline -PathSegments @('win32PrioritySeparation') -Value $origPrioObj) { $baselineDirty = $true }

        if ($simOnly) {
            Write-Host "[DryRun] Would set Win32PrioritySeparation = $($cfg['win32PrioritySeparationHex']) ($targetPrioInt)" -ForegroundColor Cyan
            $changes++
        } else {
            Set-ItemProperty -Path $priorityRegPath -Name 'Win32PrioritySeparation' -Value $targetPrioInt -Type DWord -Force
            $changes++
        }
    }
}

if ($Apply -or $BoostInferencePriority) {
    $prioClass = [string]$cfg['inference']['priorityClass']
    if ($prioClass -eq 'Realtime') { $prioClass = 'High' }
    foreach ($pname in @($cfg['inference']['priorityProcesses'])) {
        $procs = @(Get-Process -Name $pname -ErrorAction SilentlyContinue)
        foreach ($proc in $procs) {
            if ($null -eq $proc) { continue }
            try {
                if ($simOnly) {
                    Write-Host "[DryRun] Would set $($proc.Name) (PID $($proc.Id)) PriorityClass = $prioClass" -ForegroundColor Cyan
                    $changes++
                } else {
                    try {
                        if ($proc.PriorityClass.ToString() -ne $prioClass) {
                            $proc.PriorityClass = $prioClass
                            $changes++
                        }
                    } catch {
                        $warnings.Add("Could not adjust priority for $($proc.Name) (PID $($proc.Id)): $_")
                    }
                }
            } finally {
                $proc.Dispose()
            }
        }
    }
}

if ($Restore) {
    if (-not $isAdmin -and -not $simOnly) {
        $errors.Add('Administrator privileges required to restore power and scheduler settings.')
        return [ordered]@{ status = 'Failed'; changes = 0; errors = @($errors.ToArray()); warnings = @($warnings.ToArray()) }
    }

    $origGuid = $null
    if ($baseline['power'] -is [System.Collections.IDictionary] -and $baseline['power'].Contains('originalSchemeGuid')) {
        $origGuid = [string]$baseline['power']['originalSchemeGuid']
    }
    if ($origGuid) {
        if ($simOnly) {
            Write-Host "[DryRun] Would atomically restore original power scheme GUID $origGuid" -ForegroundColor Cyan
            $changes++
        } else {
            $r = Invoke-PowerCfgChecked -Arguments @('/setactive', $origGuid)
            if ($r.ExitCode -eq 0) { $changes++ } else { $errors.Add("Failed to reactivate original scheme ${origGuid}: $($r.Output)") }
        }
    } else {
        $warnings.Add('No originalSchemeGuid recorded in baseline; skipping power plan restore.')
    }

    if ($null -ne $baseline['win32PrioritySeparation']) {
        $origPrio = $baseline['win32PrioritySeparation']
        if ($simOnly) {
            Write-Host "[DryRun] Would restore Win32PrioritySeparation (existed=$($origPrio['existed']), value=$($origPrio['value']))" -ForegroundColor Cyan
            $changes++
        } else {
            if ([bool]$origPrio['existed']) {
                Set-ItemProperty -Path $priorityRegPath -Name 'Win32PrioritySeparation' -Value ([int]$origPrio['value']) -Type DWord -Force
            } else {
                Remove-ItemProperty -Path $priorityRegPath -Name 'Win32PrioritySeparation' -ErrorAction SilentlyContinue
            }
            $changes++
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
    warnings = @($warnings.ToArray())
    errors   = @($errors.ToArray())
}
