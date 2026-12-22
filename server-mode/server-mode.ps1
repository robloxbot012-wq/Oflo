#Requires -Version 5.1
<#
.SYNOPSIS
    Unified state-machine CLI controller for JStack/server-mode.
    Sole writer of state/baseline-snapshot.json, state/server-mode-state.json, and state/last-operation.json.
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [ValidateSet('Apply', 'Restore', 'Status', 'Reconcile', 'Health', 'InstallHelper', 'UninstallHelper')]
    [string]$Action = 'Status',
    [ValidateSet('Safe', 'DedicatedAI')]
    [string]$Profile,
    [switch]$RevertBootTier,
    [ValidateSet('All', 'StartupOnly')]
    [string]$Scope = 'All',
    [switch]$SkipPowerTune,
    [switch]$SkipFirewall,
    [switch]$SkipRamCleanup,
    [switch]$NoTask,
    [int[]]$FirewallPorts,
    [switch]$DryRun,
    [switch]$ForceHost,
    [switch]$Json,
    [string]$ConfigPath,
    [string]$StateDir,
    [string]$ResultFile,
    [string]$TargetUserSid
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$scriptRoot = $PSScriptRoot
Import-Module (Join-Path $scriptRoot 'lib\ServerMode.Core.psm1') -Force -DisableNameChecking

$defaults = Get-ServerModeDefaultPaths -ScriptRoot $scriptRoot
if (-not $StateDir) {
    $progState = 'C:\ProgramData\LocalAideServerMode\state'
    if ($scriptRoot -ieq 'C:\ProgramData\LocalAideServerMode\bin') {
        $StateDir = $progState
    } else {
        $StateDir = $defaults.StateDir
    }
}
$cfg = Import-ServerModeConfig -ConfigPath $ConfigPath -ScriptRoot $scriptRoot
if (-not $Profile) { $Profile = [string]$cfg['defaultProfile'] }
$simOnly = [bool]($DryRun -or $WhatIfPreference)
$statePath = Join-Path $StateDir 'server-mode-state.json'
$lastOpPath = Join-Path $StateDir 'last-operation.json'
$bootId = Get-CurrentBootIdUtc

function Get-HelperInstalledFlag {
    try {
        $t = Get-ScheduledTask -TaskPath '\LocalAideServerMode\' -TaskName 'Apply-Safe' -ErrorAction SilentlyContinue
        return ($null -ne $t)
    } catch {
        return $false
    }
}

function Emit-OpResult {
    param([System.Collections.IDictionary]$OpObj)
    if (-not $simOnly -and $Action -in @('Apply', 'Restore', 'Reconcile', 'InstallHelper', 'UninstallHelper')) {
        try { Write-AtomicJson -Path $lastOpPath -Object $OpObj } catch {}
    }
    if ($ResultFile) {
        try { Write-AtomicJson -Path $ResultFile -Object $OpObj } catch {}
    }
    if ($Json) {
        Write-Output ($OpObj | ConvertTo-Json -Depth 10)
    } else {
        Write-Host "[$($OpObj['action'])] phase=$($OpObj['phaseAfter']) exit=$($OpObj['exitCode']) :: $($OpObj['summary'])" -ForegroundColor $(if ([int]$OpObj['exitCode'] -eq 0) { 'Green' } else { 'Yellow' })
        foreach ($e in @($OpObj['errors'])) { Write-Host "  ERROR: $e" -ForegroundColor Red }
    }
}

if ($Action -eq 'Health') {
    $hArgs = @{ StateDir = $StateDir }
    if ($ConfigPath) { $hArgs['ConfigPath'] = $ConfigPath }
    if ($Json) { $hArgs['Json'] = $true }
    & (Join-Path $scriptRoot 'scripts\server-health.ps1') @hArgs
    exit $LASTEXITCODE
}

if ($Action -eq 'InstallHelper' -or $Action -eq 'UninstallHelper') {
    $helperScript = Join-Path $scriptRoot 'scripts\install-tray-helper.ps1'
    $hArgs = @{ SourceRoot = $scriptRoot }
    if ($Action -eq 'UninstallHelper') { $hArgs['Uninstall'] = $true }
    if ($ConfigPath) { $hArgs['ConfigPath'] = $ConfigPath }
    if ($TargetUserSid) { $hArgs['TargetUserSid'] = $TargetUserSid }
    if ($simOnly) { $hArgs['DryRun'] = $true }
    $res = & $helperScript @hArgs
    $exitCode = if ($res['status'] -eq 'Failed') { 1 } else { 0 }
    $curSt = Read-JsonHashtable -Path $statePath
    $curPhase = if ($curSt -and $curSt.Contains('phase')) { $curSt['phase'] } else { 'NormalDesktop' }
    Emit-OpResult ([ordered]@{
        operationId = [Guid]::NewGuid().ToString()
        action      = $Action
        profile     = $Profile
        exitCode    = $exitCode
        phaseAfter  = $curPhase
        summary     = $res['summary']
        errors      = @($res['errors'])
        finishedUtc = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    })
    exit $exitCode
}

if ($Action -eq 'Status') {
    $raw = Read-JsonHashtable -Path $statePath
    $st = if ($raw) { $raw } else { New-DefaultServerModeState -CurrentBootIdUtc $bootId }
    $kLive = & (Join-Path $scriptRoot 'scripts\kernel-memory-tune.ps1') -VerifyLive
    $reconciled = Resolve-ReconciledState -State $st -CurrentBootIdUtc $bootId -KernelLiveCheck $kLive
    $reconciled['helperInstalled'] = Get-HelperInstalledFlag
    $reconciled['currentBootIdUtc'] = $bootId
    $liveSnap = Get-SystemMetricsSnapshot
    $reconciled['currentMetrics'] = $liveSnap
    if (-not $reconciled.Contains('metrics') -or $null -eq $reconciled['metrics']) {
        $statusMetrics = New-ServerModeMetricsDelta -Before $liveSnap -After $liveSnap -ProcessesTrimmedCount 0 -ServicesSuspendedCount 0
        $reconciled['metrics'] = $statusMetrics
    } else {
        $reconciled['metrics']['activePowerPlan'] = $liveSnap['activePowerPlan']
    }
    $reconciled['reclaimed'] = $reconciled['metrics']
    foreach ($flatKey in @('beforeRamUsedMb', 'afterRamUsedMb', 'ramReclaimedMb', 'cpuDeltaPct', 'gpuVramFreedMb', 'processesTrimmedCount', 'servicesSuspendedCount', 'activePowerPlan')) {
        if ($reconciled['metrics'].Contains($flatKey)) {
            $reconciled[$flatKey] = $reconciled['metrics'][$flatKey]
        }
    }
    if (-not $reconciled.Contains('summary') -or $null -eq $reconciled['summary']) {
        $reconciled['summary'] = [ordered]@{}
    }
    $reconciled['summary']['activePowerPlan'] = $liveSnap['activePowerPlan']
    if ($Json) {
        Write-Output ($reconciled | ConvertTo-Json -Depth 10)
    } else {
        Write-Host "Server Mode Phase: $($reconciled['phase']) | Enabled: $($reconciled['enabled']) | Profile: $($reconciled['activeProfile']) | RebootPending: $($reconciled['rebootPending']) | PowerPlan: $($liveSnap['activePowerPlan']) | Helper: $($reconciled['helperInstalled'])" -ForegroundColor Cyan
    }
    exit 0
}

# --- Mutating Actions: Reconcile, Apply, Restore (Single-Writer Mutex) ---
$opId = [Guid]::NewGuid().ToString()
$startedUtc = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
$lock = if (-not $simOnly) { Enter-ServerModeLock -StateDir $StateDir } else { $null }

try {
    $rawState = Read-JsonHashtable -Path $statePath
    $state = if ($rawState) { $rawState } else { New-DefaultServerModeState -CurrentBootIdUtc $bootId }
    $kLive = & (Join-Path $scriptRoot 'scripts\kernel-memory-tune.ps1') -VerifyLive
    $state = Resolve-ReconciledState -State $state -CurrentBootIdUtc $bootId -KernelLiveCheck $kLive

    if ($Action -eq 'Reconcile') {
        $state['helperInstalled'] = Get-HelperInstalledFlag
        if (-not $simOnly) {
            Write-AtomicJson -Path $statePath -Object $state
        }
        Emit-OpResult ([ordered]@{
            operationId = $opId
            action      = 'Reconcile'
            profile     = $state['activeProfile']
            exitCode    = if ($state['phase'] -eq 'Degraded') { 2 } else { 0 }
            startedUtc  = $startedUtc
            finishedUtc = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
            phaseAfter  = $state['phase']
            summary     = "Reconciled state -> $($state['phase'])"
            errors      = @($state['failedModules'])
        })
        exit $(if ($state['phase'] -eq 'Degraded') { 2 } else { 0 })
    }

    $failedModules = @()
    $allErrors = @()
    $modResults = [ordered]@{}
    $ramFreed = 0.0
    $procsTrimmed = 0
    $svcsMod = 0
    $tasksDis = 0
    $defAdded = 0

    if ($Action -eq 'Apply') {
        $hostAllowed = Test-ServerModeHostAllowed -ComputerName $env:COMPUTERNAME -Config $cfg -ForceHost:$ForceHost
        if (-not $hostAllowed) {
            $guardMsg = "Safety guard refused Server Mode Apply on host '$($env:COMPUTERNAME)'. Authorize by setting Oflo role to 'Host' (GPU SERVER) in oflo-config.json, setting allowThisHost:true in server-mode.json, or passing -ForceHost."
            if (-not $simOnly) {
                Emit-OpResult ([ordered]@{
                    operationId = $opId
                    action      = 'Apply'
                    profile     = $Profile
                    dryRun      = $false
                    exitCode    = 1
                    startedUtc  = $startedUtc
                    finishedUtc = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
                    phaseAfter  = $state['phase']
                    summary     = $guardMsg
                    errors      = @($guardMsg)
                })
                exit 1
            } else {
                Write-Warning "[DryRun] $guardMsg"
            }
        }

        $metricsBefore = Get-SystemMetricsSnapshot

        if (-not $simOnly) {
            $transitionState = ConvertTo-HashtableDeep $state
            $transitionState['phase'] = 'Applying'
            $transitionState['lastUpdatedUtc'] = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
            Write-AtomicJson -Path $statePath -Object $transitionState
        }

        $commonArgs = @{ StateDir = $StateDir }
        if ($ConfigPath) { $commonArgs['ConfigPath'] = $ConfigPath }
        if ($simOnly) { $commonArgs['DryRun'] = $true }

        # 1. RAM & Startup Bloat Optimizer
        if (-not $SkipRamCleanup) {
            $ramArgs = @{} + $commonArgs + @{ DisableStartupBloat = $true; CloseRunningBloat = $true; Profile = $Profile }
            if ([bool]$cfg['includeWslShutdown']) { $ramArgs['IncludeWslShutdown'] = $true }
            if (-not $NoTask) { $ramArgs['RegisterTask'] = $true }
            $r = & (Join-Path $scriptRoot 'scripts\ram-optimizer.ps1') @ramArgs
            $modResults['ram'] = $r
            $ramFreed = [double]$r['freedRamMb']
            $procsTrimmed = if ($r.Contains('processesTrimmedCount')) { [int]$r['processesTrimmedCount'] } elseif ($r.Contains('processesStopped')) { [int]$r['processesStopped'] } else { 0 }
            $tasksDis = [int]$r['tasksDisabled']
            if ($r['status'] -eq 'Failed') { $failedModules += 'ram'; $allErrors += @($r['errors']) }
        }

        # 2. Power Plan, CPU Unparking, Win32PrioritySeparation & Inference Priority
        if (-not $SkipPowerTune) {
            $pArgs = @{} + $commonArgs + @{ Apply = $true; BoostInferencePriority = $true }
            $r = & (Join-Path $scriptRoot 'scripts\server-power-tune.ps1') @pArgs
            $modResults['power'] = $r
            if ($r['status'] -eq 'Failed') { $failedModules += 'power'; $allErrors += @($r['errors']) }
        }

        # 3. Windows & Vendor Services Tuner
        $sArgs = @{} + $commonArgs + @{ Apply = $true; Profile = $Profile }
        $r = & (Join-Path $scriptRoot 'scripts\service-tuner.ps1') @sArgs
        $modResults['services'] = $r
        $svcsMod = [int]$r['changes']
        if ($r['status'] -eq 'Failed') { $failedModules += 'services'; $allErrors += @($r['errors']) }

        # 4. Windows Defender Targeted AI Exclusions (Real-Time Protection stays ON)
        $dArgs = @{} + $commonArgs + @{ Apply = $true }
        $r = & (Join-Path $scriptRoot 'scripts\defender-exclusions.ps1') @dArgs
        $modResults['defender'] = $r
        $defAdded = [int]$r['changes']
        if ($r['status'] -eq 'Failed') { $failedModules += 'defender'; $allErrors += @($r['errors']) }

        # 5. Firewall Rules
        if (-not $SkipFirewall) {
            $fArgs = @{} + $commonArgs
            if ($FirewallPorts -and $FirewallPorts.Count -gt 0) { $fArgs['Ports'] = $FirewallPorts }
            $r = & (Join-Path $scriptRoot 'scripts\configure-firewall.ps1') @fArgs
            $modResults['firewall'] = $r
            if ($r['status'] -eq 'Failed') { $failedModules += 'firewall'; $allErrors += @($r['errors']) }
        }

        # 6. DedicatedAI Boot-Tier Kernel & Memory Tuning
        $bootTierChanged = $false
        $rebootReasons = @()
        if ($Profile -eq 'DedicatedAI') {
            $kArgs = @{} + $commonArgs + @{ Apply = $true }
            if ($TargetUserSid) { $kArgs['TargetUserSid'] = $TargetUserSid }
            $r = & (Join-Path $scriptRoot 'scripts\kernel-memory-tune.ps1') @kArgs
            $modResults['kernelMemory'] = $r
            if ($r['status'] -eq 'Failed') {
                $failedModules += 'kernelMemory'
                $allErrors += @($r['errors'])
            } else {
                $bootTierChanged = [bool]$r['rebootRequired']
                $rebootReasons = @($r['rebootReasons'])
            }
        }

        $nextPhase = if ($failedModules.Count -gt 0) {
            'Degraded'
        } elseif ($Profile -eq 'Safe') {
            'ServerModeSafe'
        } elseif ($bootTierChanged) {
            'ServerModeDedicatedAI_RebootPending'
        } else {
            'ServerModeDedicatedAI_Active'
        }

        $metricsAfter = Get-SystemMetricsSnapshot
        $opMetrics = New-ServerModeMetricsDelta -Before $metricsBefore -After $metricsAfter -ProcessesTrimmedCount $procsTrimmed -ServicesSuspendedCount $svcsMod
        $reportedRamReclaimed = [double]$opMetrics['ramReclaimedMb']
        if ($ramFreed -eq 0.0 -and $reportedRamReclaimed -ne 0.0) { $ramFreed = $reportedRamReclaimed }

        $newState = [ordered]@{
            schemaVersion          = 2
            phase                  = $nextPhase
            enabled                = $true
            activeProfile          = $Profile
            bootTierApplied        = [bool]($state['bootTierApplied'] -or ($Profile -eq 'DedicatedAI' -and $failedModules -notcontains 'kernelMemory'))
            rebootPending          = ($nextPhase -eq 'ServerModeDedicatedAI_RebootPending')
            rebootReasons          = $rebootReasons
            appliedAtUtc           = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
            appliedAtBootUtc       = $bootId
            restoredAtUtc          = $state['restoredAtUtc']
            restoredAtBootUtc      = $state['restoredAtBootUtc']
            lastUpdatedUtc         = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
            machineName            = $env:COMPUTERNAME
            helperInstalled        = Get-HelperInstalledFlag
            failedModules          = $failedModules
            moduleResults          = $modResults
            reclaimed              = $opMetrics
            metrics                = $opMetrics
            beforeRamUsedMb        = $opMetrics['beforeRamUsedMb']
            afterRamUsedMb         = $opMetrics['afterRamUsedMb']
            ramReclaimedMb         = $opMetrics['ramReclaimedMb']
            cpuDeltaPct            = $opMetrics['cpuDeltaPct']
            gpuVramFreedMb         = $opMetrics['gpuVramFreedMb']
            processesTrimmedCount  = $opMetrics['processesTrimmedCount']
            servicesSuspendedCount = $opMetrics['servicesSuspendedCount']
            activePowerPlan        = $opMetrics['activePowerPlan']
            summary                = [ordered]@{
                ramFreedMb              = $ramFreed
                beforeRamUsedMb         = $opMetrics['beforeRamUsedMb']
                afterRamUsedMb          = $opMetrics['afterRamUsedMb']
                ramReclaimedMb          = $opMetrics['ramReclaimedMb']
                cpuDeltaPct             = $opMetrics['cpuDeltaPct']
                gpuVramFreedMb          = $opMetrics['gpuVramFreedMb']
                processesTrimmedCount   = $opMetrics['processesTrimmedCount']
                servicesSuspendedCount  = $opMetrics['servicesSuspendedCount']
                activePowerPlan         = $opMetrics['activePowerPlan']
                servicesModified        = $svcsMod
                tasksDisabled           = $tasksDis
                defenderExclusionsAdded = $defAdded
            }
        }

        if (-not $simOnly) {
            Write-AtomicJson -Path $statePath -Object $newState
        }

        $exitCode = if ($failedModules.Count -gt 0) { 1 } else { 0 }
        $msg = if ($simOnly) {
            "[DryRun] Previewed Apply ($Profile) -> $nextPhase"
        } elseif ($nextPhase -eq 'ServerModeDedicatedAI_RebootPending') {
            "Applied DedicatedAI (reclaimed $($opMetrics['ramReclaimedMb']) MB RAM, $procsTrimmed procs, $svcsMod services). 1 reboot required for: $($rebootReasons -join ', ')."
        } elseif ($failedModules.Count -gt 0) {
            "Applied $Profile with module errors: $($failedModules -join ', ')."
        } else {
            "Applied $Profile cleanly (reclaimed $($opMetrics['ramReclaimedMb']) MB RAM, $procsTrimmed procs, $svcsMod services, $defAdded Defender exclusions)."
        }

        Emit-OpResult ([ordered]@{
            ok                     = ($exitCode -eq 0)
            operationId            = $opId
            action                 = 'Apply'
            profile                = $Profile
            dryRun                 = $simOnly
            exitCode               = $exitCode
            startedUtc             = $startedUtc
            finishedUtc            = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
            phaseAfter             = $nextPhase
            rebootPending          = [bool]$newState['rebootPending']
            reclaimed              = $opMetrics
            metrics                = $opMetrics
            beforeRamUsedMb        = $opMetrics['beforeRamUsedMb']
            afterRamUsedMb         = $opMetrics['afterRamUsedMb']
            ramReclaimedMb         = $opMetrics['ramReclaimedMb']
            cpuDeltaPct            = $opMetrics['cpuDeltaPct']
            gpuVramFreedMb         = $opMetrics['gpuVramFreedMb']
            processesTrimmedCount  = $opMetrics['processesTrimmedCount']
            servicesSuspendedCount = $opMetrics['servicesSuspendedCount']
            activePowerPlan        = $opMetrics['activePowerPlan']
            summary                = $msg
            errors                 = $allErrors
        })
        exit $exitCode
    }

    if ($Action -eq 'Restore') {
        $metricsBefore = Get-SystemMetricsSnapshot

        if (-not $simOnly) {
            $transitionState = ConvertTo-HashtableDeep $state
            $transitionState['phase'] = 'Restoring'
            $transitionState['lastUpdatedUtc'] = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
            Write-AtomicJson -Path $statePath -Object $transitionState
        }

        $commonArgs = @{ StateDir = $StateDir }
        if ($ConfigPath) { $commonArgs['ConfigPath'] = $ConfigPath }
        if ($simOnly) { $commonArgs['DryRun'] = $true }

        # Pre-reboot short-circuit (Graft C3-1): if reverting from RebootPending in same bootId,
        # automatically revert un-booted kernel registry edits directly back to NormalDesktop!
        $sameBootPending = ($state['phase'] -eq 'ServerModeDedicatedAI_RebootPending') -and ([string]$state['appliedAtBootUtc'] -eq $bootId)
        $shouldRevertBootTier = [bool]($RevertBootTier -or $sameBootPending)

        # 1. Restore startup entries, quarantined stubs, tasks, disable RamGuard
        $ramArgs = @{} + $commonArgs + @{ Restore = $true }
        if ($Scope -eq 'StartupOnly') { $ramArgs['StartupOnly'] = $true }
        $r = & (Join-Path $scriptRoot 'scripts\ram-optimizer.ps1') @ramArgs
        $modResults['ram'] = $r
        if ($r['status'] -eq 'Failed') { $failedModules += 'ram'; $allErrors += @($r['errors']) }

        $bootRevertedChanges = $false
        $rebootReasons = @()
        if ($Scope -eq 'All') {
            # 2. Restore Power Plan & Win32PrioritySeparation
            $r = & (Join-Path $scriptRoot 'scripts\server-power-tune.ps1') @commonArgs -Restore
            $modResults['power'] = $r
            if ($r['status'] -eq 'Failed') { $failedModules += 'power'; $allErrors += @($r['errors']) }

            # 3. Restore Services
            $r = & (Join-Path $scriptRoot 'scripts\service-tuner.ps1') @commonArgs -Restore
            $modResults['services'] = $r
            if ($r['status'] -eq 'Failed') { $failedModules += 'services'; $allErrors += @($r['errors']) }

            # 4. Restore Defender Exclusions (only those added by Server Mode)
            $r = & (Join-Path $scriptRoot 'scripts\defender-exclusions.ps1') @commonArgs -Restore
            $modResults['defender'] = $r
            if ($r['status'] -eq 'Failed') { $failedModules += 'defender'; $allErrors += @($r['errors']) }

            # 5. Restore Firewall Rules (remove rules added by Server Mode)
            if (-not $SkipFirewall) {
                $r = & (Join-Path $scriptRoot 'scripts\configure-firewall.ps1') @commonArgs -Remove
                $modResults['firewall'] = $r
                if ($r['status'] -eq 'Failed') { $failedModules += 'firewall'; $allErrors += @($r['errors']) }
            }

            # 6. Optional Boot-Tier Kernel/Memory Restore
            if ($shouldRevertBootTier) {
                $r = & (Join-Path $scriptRoot 'scripts\kernel-memory-tune.ps1') @commonArgs -Restore
                $modResults['kernelMemory'] = $r
                if ($r['status'] -eq 'Failed') {
                    $failedModules += 'kernelMemory'
                    $allErrors += @($r['errors'])
                } elseif ([int]$r['changes'] -gt 0) {
                    $bootRevertedChanges = $true
                    $rebootReasons = @($r['rebootReasons'])
                }
            }
        }

        $needsRebootAfterRestore = ($bootRevertedChanges -and -not $sameBootPending)
        $nextPhase = if ($failedModules.Count -gt 0) {
            'Degraded'
        } elseif ($needsRebootAfterRestore) {
            'NormalDesktop_RebootPending'
        } else {
            'NormalDesktop'
        }

        $bootTierStillActive = if ($shouldRevertBootTier -and $failedModules -notcontains 'kernelMemory') {
            $needsRebootAfterRestore
        } else {
            [bool]$state['bootTierApplied']
        }

        $metricsAfter = Get-SystemMetricsSnapshot
        $restoreMetrics = New-ServerModeMetricsDelta -Before $metricsBefore -After $metricsAfter -ProcessesTrimmedCount 0 -ServicesSuspendedCount 0

        $newState = [ordered]@{
            schemaVersion          = 2
            phase                  = $nextPhase
            enabled                = $false
            activeProfile          = $null
            bootTierApplied        = $bootTierStillActive
            rebootPending          = $needsRebootAfterRestore
            rebootReasons          = if ($needsRebootAfterRestore) { $rebootReasons } else { @() }
            appliedAtUtc           = $state['appliedAtUtc']
            appliedAtBootUtc       = $state['appliedAtBootUtc']
            restoredAtUtc          = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
            restoredAtBootUtc      = $bootId
            lastUpdatedUtc         = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
            machineName            = $env:COMPUTERNAME
            helperInstalled        = Get-HelperInstalledFlag
            failedModules          = $failedModules
            moduleResults          = $modResults
            reclaimed              = $restoreMetrics
            metrics                = $restoreMetrics
            beforeRamUsedMb        = $restoreMetrics['beforeRamUsedMb']
            afterRamUsedMb         = $restoreMetrics['afterRamUsedMb']
            ramReclaimedMb         = $restoreMetrics['ramReclaimedMb']
            cpuDeltaPct            = $restoreMetrics['cpuDeltaPct']
            gpuVramFreedMb         = $restoreMetrics['gpuVramFreedMb']
            processesTrimmedCount  = 0
            servicesSuspendedCount = 0
            activePowerPlan        = $restoreMetrics['activePowerPlan']
            summary                = [ordered]@{
                ramFreedMb              = 0.0
                beforeRamUsedMb         = $restoreMetrics['beforeRamUsedMb']
                afterRamUsedMb          = $restoreMetrics['afterRamUsedMb']
                ramReclaimedMb          = $restoreMetrics['ramReclaimedMb']
                cpuDeltaPct             = $restoreMetrics['cpuDeltaPct']
                gpuVramFreedMb          = $restoreMetrics['gpuVramFreedMb']
                processesTrimmedCount   = 0
                servicesSuspendedCount  = 0
                activePowerPlan         = $restoreMetrics['activePowerPlan']
                servicesModified        = 0
                tasksDisabled           = 0
                defenderExclusionsAdded = 0
            }
        }

        if (-not $simOnly) {
            Write-AtomicJson -Path $statePath -Object $newState
        }

        $exitCode = if ($failedModules.Count -gt 0) { 1 } else { 0 }
        $msg = if ($simOnly) {
            "[DryRun] Previewed Restore (Scope=$Scope, RevertBootTier=$shouldRevertBootTier) -> $nextPhase"
        } elseif ($needsRebootAfterRestore) {
            "Live settings restored; 1 reboot required to finalize kernel/memory baseline restore ($($rebootReasons -join ', '))."
        } elseif ($failedModules.Count -gt 0) {
            "Restore finished with errors: $($failedModules -join ', ')."
        } else {
            "Normal desktop mode restored cleanly from baseline snapshot (PowerPlan=$($restoreMetrics['activePowerPlan']))."
        }

        Emit-OpResult ([ordered]@{
            ok                     = ($exitCode -eq 0)
            operationId            = $opId
            action                 = 'Restore'
            revertBootTier         = $shouldRevertBootTier
            dryRun                 = $simOnly
            exitCode               = $exitCode
            startedUtc             = $startedUtc
            finishedUtc            = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
            phaseAfter             = $nextPhase
            rebootPending          = [bool]$newState['rebootPending']
            reclaimed              = $restoreMetrics
            metrics                = $restoreMetrics
            beforeRamUsedMb        = $restoreMetrics['beforeRamUsedMb']
            afterRamUsedMb         = $restoreMetrics['afterRamUsedMb']
            ramReclaimedMb         = $restoreMetrics['ramReclaimedMb']
            cpuDeltaPct            = $restoreMetrics['cpuDeltaPct']
            gpuVramFreedMb         = $restoreMetrics['gpuVramFreedMb']
            processesTrimmedCount  = 0
            servicesSuspendedCount = 0
            activePowerPlan        = $restoreMetrics['activePowerPlan']
            summary                = $msg
            errors                 = $allErrors
        })
        exit $exitCode
    }
} finally {
    Exit-ServerModeLock -LockHandle $lock
}
