#Requires -Version 5.1
<#
.SYNOPSIS
    Unified state-machine CLI controller for JStack/server-mode.
    Sole writer of state/baseline-snapshot.json, state/server-mode-state.json, and state/last-operation.json.
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [ValidateSet('Apply', 'Restore', 'Status', 'Reconcile', 'SweepProcesses', 'Health', 'InstallHelper', 'UninstallHelper')]
    [string]$Action = 'Status',
    [ValidateSet('Low', 'Medium', 'Aggressive')]
    [string]$Level,
    [ValidateSet('Safe', 'DedicatedAI')]
    [string]$Profile,
    [switch]$ClusterAppliance,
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
$isClusterAppliance = [bool]($ClusterAppliance -or ($cfg.Contains('clusterApplianceEnabled') -and [bool]$cfg['clusterApplianceEnabled']))
if ($Action -eq 'Apply' -and $isClusterAppliance -and [string]::IsNullOrWhiteSpace($Level) -and [string]::IsNullOrWhiteSpace($Profile)) {
    $Level = 'Aggressive'
    $Profile = 'DedicatedAI'
}
$resolvedLevel = Resolve-ServerModeLevel -Level $Level -Profile $Profile -Config $cfg
$activeLevelName = $resolvedLevel.ToLowerInvariant()
$levelPlan = Get-ServerModeLevelPlan -Level $resolvedLevel -Config $cfg -ClusterAppliance:$isClusterAppliance
if (-not $Profile) {
    $Profile = if ($resolvedLevel -eq 'Aggressive') { 'DedicatedAI' } else { 'Safe' }
}
$simOnly = [bool]($DryRun -or $WhatIfPreference)
$statePath = Join-Path $StateDir 'server-mode-state.json'
$lastOpPath = Join-Path $StateDir 'last-operation.json'
$bootId = Get-CurrentBootIdUtc

function Restore-PowerPlanIfAutoReconciled {
    param([System.Collections.IDictionary]$ReconciledState, [System.Collections.IDictionary]$LiveSnap)
    if ($simOnly) { return }
    if (-not $ReconciledState.Contains('autoReconciledReboot') -or -not [bool]$ReconciledState['autoReconciledReboot']) { return }
    if (-not (Test-ServerModeAdmin)) { return }
    if ($null -eq $LiveSnap -or [string]$LiveSnap['activePowerPlan'] -ne 'JStack Server Mode') { return }
    try {
        $base = Read-BaselineSnapshot -StateDir $StateDir
        if ($base['power'] -is [System.Collections.IDictionary] -and $base['power'].Contains('originalSchemeGuid') -and $base['power']['originalSchemeGuid']) {
            $origGuid = [string]$base['power']['originalSchemeGuid']
            $null = & powercfg /setactive $origGuid 2>&1
        }
    } catch {
        Write-Warning "Failed to restore original power plan after auto-reconcile: $($_.Exception.Message)"
    }
}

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
    if (-not $simOnly -and $Action -in @('Apply', 'Restore', 'Reconcile', 'SweepProcesses', 'InstallHelper', 'UninstallHelper')) {
        try { Write-AtomicJson -Path $lastOpPath -Object $OpObj } catch {
            Write-Warning "Failed to write last-op result '$lastOpPath': $($_.Exception.Message)"
        }
    }
    if ($ResultFile) {
        try { Write-AtomicJson -Path $ResultFile -Object $OpObj } catch {
            Write-Warning "Failed to write ResultFile '$ResultFile': $($_.Exception.Message)"
            throw
        }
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
    $kLive = Get-KernelLiveCheck -Config $cfg
    $lockActive = Test-ServerModeLockActive -StateDir $StateDir
    $reconciled = Resolve-ReconciledState -State $st -CurrentBootIdUtc $bootId -KernelLiveCheck $kLive -HasActiveLock $lockActive
    $reconciled['helperInstalled'] = Get-HelperInstalledFlag
    $reconciled['currentBootIdUtc'] = $bootId
    $reconciled['rebootSafe'] = $true
    $liveSnap = Get-SystemMetricsSnapshot
    Restore-PowerPlanIfAutoReconciled -ReconciledState $reconciled -LiveSnap $liveSnap
    if (-not $simOnly -and $reconciled.Contains('autoReconciledReboot') -and [bool]$reconciled['autoReconciledReboot']) {
        try { Write-AtomicJson -Path $statePath -Object $reconciled } catch {
            Write-Warning "Failed to persist reconciled server-mode state: $($_.Exception.Message)"
        }
    }
    $reconciled['currentMetrics'] = $liveSnap
    $statusActiveLevel = if ([bool]$reconciled['enabled'] -and $reconciled.Contains('activeLevel') -and $reconciled['activeLevel']) { [string]$reconciled['activeLevel'] } else { 'desktop' }
    $reconciled['activeLevel'] = $statusActiveLevel
    if (-not $reconciled.Contains('metrics') -or $null -eq $reconciled['metrics']) {
        $statusMetrics = New-ServerModeMetricsDelta -Before $liveSnap -After $liveSnap -ProcessesTrimmedCount 0 -ServicesSuspendedCount 0 -ActiveLevel $statusActiveLevel
        $reconciled['metrics'] = $statusMetrics
    } else {
        $reconciled['metrics']['activeLevel'] = $statusActiveLevel
        $reconciled['metrics']['rebootSafe'] = $true
        $reconciled['metrics']['ramTotalMb'] = $liveSnap['ramTotalMb']
        $reconciled['metrics']['ramFreeMb'] = $liveSnap['ramFreeMb']
        $reconciled['metrics']['gpuVramTotalMb'] = $liveSnap['gpuVramTotalMb']
        $reconciled['metrics']['gpuVramFreeMb'] = $liveSnap['gpuVramFreeMb']
        $reconciled['metrics']['gpuTempC'] = $liveSnap['gpuTempC']
        $reconciled['metrics']['gpuUtilPct'] = $liveSnap['gpuUtilPct']
        $reconciled['metrics']['activePowerPlan'] = $liveSnap['activePowerPlan']
    }
    $reconciled['reclaimed'] = $reconciled['metrics']
    $flatKeys = @(
        'beforeRamUsedMb', 'afterRamUsedMb', 'ramReclaimedMb', 'ramTotalMb', 'ramFreeMb',
        'cpuDeltaPct', 'gpuVramFreedMb', 'gpuVramTotalMb', 'gpuVramFreeMb', 'gpuTempC', 'gpuUtilPct',
        'trimmedProcessCount', 'stoppedServiceCount', 'processesTrimmedCount', 'servicesSuspendedCount', 'activePowerPlan'
    )
    foreach ($flatKey in $flatKeys) {
        if ($reconciled['metrics'].Contains($flatKey)) {
            $reconciled[$flatKey] = $reconciled['metrics'][$flatKey]
        }
    }
    if (-not $reconciled.Contains('summary') -or $null -eq $reconciled['summary']) {
        $reconciled['summary'] = [ordered]@{}
    }
    $reconciled['summary']['activeLevel'] = $statusActiveLevel
    $reconciled['summary']['rebootSafe'] = $true
    $reconciled['summary']['activePowerPlan'] = $liveSnap['activePowerPlan']
    if ($Json) {
        Write-Output ($reconciled | ConvertTo-Json -Depth 10)
    } else {
        Write-Host "Server Mode Phase: $($reconciled['phase']) | Enabled: $($reconciled['enabled']) | Level: $statusActiveLevel | RebootSafe: True | PowerPlan: $($liveSnap['activePowerPlan']) | Helper: $($reconciled['helperInstalled'])" -ForegroundColor Cyan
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
    $kLive = Get-KernelLiveCheck -Config $cfg
    $state = Resolve-ReconciledState -State $state -CurrentBootIdUtc $bootId -KernelLiveCheck $kLive -HasActiveLock $false

    if ($Action -eq 'SweepProcesses') {
        $hostAllowed = Test-ServerModeHostAllowed -ComputerName $env:COMPUTERNAME -Config $cfg -ForceHost:$ForceHost
        if (-not $hostAllowed) {
            $guardMsg = "Safety guard refused Server Mode SweepProcesses on host '$($env:COMPUTERNAME)'. Authorize via Oflo Host/Cluster/Node role, allowThisHost:true in server-mode.local.json, or -ForceHost."
            if (-not $simOnly) {
                Emit-OpResult ([ordered]@{
                    ok                     = $false
                    operationId            = $opId
                    action                 = 'SweepProcesses'
                    clusterAppliance       = $true
                    dryRun                 = $false
                    exitCode               = 1
                    startedUtc             = $startedUtc
                    finishedUtc            = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
                    phaseAfter             = $state['phase']
                    wouldKillCount         = 0
                    wouldKill              = @()
                    killedCount            = 0
                    killed                 = @()
                    estimatedRamReclaimMb  = 0.0
                    estimatedVramReclaimMb = 0.0
                    estimatedReclaimedMb   = 0.0
                    skippedProtected       = @()
                    summary                = $guardMsg
                    errors                 = @($guardMsg)
                })
                exit 1
            } else {
                Write-Warning "[DryRun] $guardMsg"
            }
        }

        $sweepRes = Invoke-ClusterApplianceProcessSweep -Config $cfg -DryRun:$simOnly
        if (-not $Json) {
            if ($simOnly) {
                Write-Host "[DryRun][ClusterAppliance] Sweep preview: $($sweepRes['wouldKillCount']) process(es) would be stopped, est. reclaim $($sweepRes['estimatedReclaimedMb']) MB (RAM $($sweepRes['estimatedRamReclaimMb']) MB + VRAM $($sweepRes['estimatedVramReclaimMb']) MB), $($sweepRes['skippedProtectedCount']) protected skipped." -ForegroundColor Cyan
                foreach ($wk in @($sweepRes['wouldKill'])) {
                    Write-Host "  [DryRun] Would sweep: $($wk['name']) (PID $($wk['pid']), RAM $($wk['ramMb']) MB, VRAM $($wk['vramMb']) MB)" -ForegroundColor DarkCyan
                }
            } else {
                Write-Host "[ClusterAppliance] Swept $($sweepRes['killedCount']) process(es), est. reclaim $($sweepRes['estimatedReclaimedMb']) MB (actual RAM delta $($sweepRes['actualRamReclaimedMb']) MB), $($sweepRes['skippedProtectedCount']) protected skipped." -ForegroundColor Green
            }
        }
        if (-not $simOnly -and (Test-Path -LiteralPath $statePath)) {
            $state['lastSweepUtc'] = $sweepRes['sweptAtUtc']
            $state['clusterSweep'] = $sweepRes
            $state['lastUpdatedUtc'] = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
            try { Write-AtomicJson -Path $statePath -Object $state } catch {
                Write-Warning "Failed to persist cluster sweep state: $($_.Exception.Message)"
            }
        }
        $sweepExit = if ($sweepRes['status'] -eq 'Failed') { 1 } else { 0 }
        $sweepSummary = if ($simOnly) {
            "[DryRun] ClusterAppliance sweep preview: $($sweepRes['wouldKillCount']) would-kill, est. $($sweepRes['estimatedReclaimedMb']) MB reclaim ($($sweepRes['skippedProtectedCount']) protected skipped)."
        } else {
            "ClusterAppliance swept $($sweepRes['killedCount']) process(es), est. $($sweepRes['estimatedReclaimedMb']) MB reclaim (actual RAM delta $($sweepRes['actualRamReclaimedMb']) MB, $($sweepRes['skippedProtectedCount']) protected skipped)."
        }
        Emit-OpResult ([ordered]@{
            ok                     = ($sweepExit -eq 0)
            operationId            = $opId
            action                 = 'SweepProcesses'
            level                  = $resolvedLevel
            activeLevel            = if ([bool]$state['enabled'] -and $state.Contains('activeLevel') -and $state['activeLevel']) { [string]$state['activeLevel'] } else { 'desktop' }
            clusterAppliance       = $true
            rebootSafe             = $true
            dryRun                 = $simOnly
            exitCode               = $sweepExit
            startedUtc             = $startedUtc
            finishedUtc            = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
            phaseAfter             = $state['phase']
            clusterSweep           = $sweepRes
            wouldKillCount         = [int]$sweepRes['wouldKillCount']
            wouldKill              = @($sweepRes['wouldKill'])
            killedCount            = [int]$sweepRes['killedCount']
            killed                 = @($sweepRes['killed'])
            skippedProtectedCount  = [int]$sweepRes['skippedProtectedCount']
            skippedProtected       = @($sweepRes['skippedProtected'])
            estimatedRamReclaimMb  = [double]$sweepRes['estimatedRamReclaimMb']
            estimatedVramReclaimMb = [double]$sweepRes['estimatedVramReclaimMb']
            estimatedReclaimedMb   = [double]$sweepRes['estimatedReclaimedMb']
            actualRamReclaimedMb   = [double]$sweepRes['actualRamReclaimedMb']
            summary                = $sweepSummary
            errors                 = @($sweepRes['errors'])
        })
        exit $sweepExit
    }

    if ($Action -eq 'Reconcile') {
        $state['helperInstalled'] = Get-HelperInstalledFlag
        $state['rebootSafe'] = $true
        $liveSnap = Get-SystemMetricsSnapshot
        Restore-PowerPlanIfAutoReconciled -ReconciledState $state -LiveSnap $liveSnap
        $stateClusterAppliance = ($state.Contains('clusterAppliance') -and [bool]$state['clusterAppliance'])
        $shouldSweepOnReconcile = [bool]($ClusterAppliance -or ([bool]$state['enabled'] -and $stateClusterAppliance))
        $reconcileSweep = $null
        if ($shouldSweepOnReconcile) {
            $reconcileSweep = Invoke-ClusterApplianceProcessSweep -Config $cfg -DryRun:$simOnly
            $state['lastSweepUtc'] = $reconcileSweep['sweptAtUtc']
            $state['clusterSweep'] = $reconcileSweep
        }
        if (-not $simOnly) {
            Write-AtomicJson -Path $statePath -Object $state
        }
        $recLevel = if ([bool]$state['enabled'] -and $state.Contains('activeLevel') -and $state['activeLevel']) { [string]$state['activeLevel'] } else { 'desktop' }
        $recSummary = "Reconciled state -> $($state['phase']) (activeLevel=$recLevel)"
        if ($null -ne $reconcileSweep) {
            if ($simOnly) {
                $recSummary += " [DryRun ClusterAppliance sweep: $($reconcileSweep['wouldKillCount']) would-kill, est. $($reconcileSweep['estimatedReclaimedMb']) MB]"
            } else {
                $recSummary += " [ClusterAppliance swept $($reconcileSweep['killedCount']) proc(s), est. $($reconcileSweep['estimatedReclaimedMb']) MB]"
            }
        }
        Emit-OpResult ([ordered]@{
            operationId      = $opId
            action           = 'Reconcile'
            level            = $recLevel
            activeLevel      = $recLevel
            clusterAppliance = [bool]$shouldSweepOnReconcile
            clusterSweep     = $reconcileSweep
            rebootSafe       = $true
            profile          = $state['activeProfile']
            dryRun           = $simOnly
            exitCode         = if ($state['phase'] -eq 'Degraded') { 2 } else { 0 }
            startedUtc       = $startedUtc
            finishedUtc      = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
            phaseAfter       = $state['phase']
            summary          = $recSummary
            errors           = @($state['failedModules'])
        })
        exit $(if ($state['phase'] -eq 'Degraded') { 2 } else { 0 })
    }

    $failedModules = New-Object 'System.Collections.Generic.List[string]'
    $allErrors = New-Object 'System.Collections.Generic.List[string]'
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

        $succeededModules = New-Object 'System.Collections.Generic.List[string]'
        $rolledBackModules = New-Object 'System.Collections.Generic.List[string]'
        $rollbackErrors = New-Object 'System.Collections.Generic.List[string]'
        $stoppedSvcs = @()
        $clusterSweep = $null
        $currentModule = 'init'

        try {
            # 1. RAM & Startup Bloat Optimizer (tier-aware; Low keeps startup apps & desktop intact)
            if (-not $SkipRamCleanup) {
                $currentModule = 'ram'
                $ramArgs = @{} + $commonArgs + @{ CloseRunningBloat = $true; Level = $resolvedLevel }
                if ([bool]$levelPlan['disableStartupBloat']) { $ramArgs['DisableStartupBloat'] = $true }
                if ([bool]$levelPlan['allowWslShutdown']) { $ramArgs['IncludeWslShutdown'] = $true }
                if (-not $NoTask -and $resolvedLevel -in @('Medium', 'Aggressive')) { $ramArgs['RegisterTask'] = $true }
                $r = & (Join-Path $scriptRoot 'scripts\ram-optimizer.ps1') @ramArgs
                $modResults['ram'] = $r
                $ramFreed = [double]$r['freedRamMb']
                $procsTrimmed = if ($r.Contains('trimmedProcessCount')) { [int]$r['trimmedProcessCount'] } elseif ($r.Contains('processesTrimmedCount')) { [int]$r['processesTrimmedCount'] } elseif ($r.Contains('processesStopped')) { [int]$r['processesStopped'] } else { 0 }
                $tasksDis = [int]$r['tasksDisabled']
                if ($r['status'] -eq 'Failed') {
                    $failedModules.Add('ram')
                    foreach ($e in @($r['errors'])) { $allErrors.Add([string]$e) }
                } elseif ($r['status'] -eq 'Applied' -or [int]$r['changes'] -gt 0) {
                    $succeededModules.Add('ram')
                }
            }

            # 2. Power Plan, PCIe ASPM, (Medium/Aggressive: CPU Unparking, Win32PrioritySeparation & Inference Priority)
            if (-not $SkipPowerTune -and ($simOnly -or $failedModules.Count -eq 0)) {
                $currentModule = 'power'
                $pArgs = @{} + $commonArgs + @{ Apply = $true; BoostInferencePriority = $true; Level = $resolvedLevel }
                $r = & (Join-Path $scriptRoot 'scripts\server-power-tune.ps1') @pArgs
                $modResults['power'] = $r
                if ($r['status'] -eq 'Failed') {
                    $failedModules.Add('power')
                    foreach ($e in @($r['errors'])) { $allErrors.Add([string]$e) }
                } elseif ($r['status'] -eq 'Applied' -or [int]$r['changes'] -gt 0) {
                    $succeededModules.Add('power')
                }
            }

            # 3. Runtime-only Windows & Vendor Services Tuner (NEVER sets StartupType=Disabled / Start=4)
            if ($simOnly -or $failedModules.Count -eq 0) {
                $currentModule = 'services'
                $sArgs = @{} + $commonArgs + @{ Apply = $true; Level = $resolvedLevel }
                $r = & (Join-Path $scriptRoot 'scripts\service-tuner.ps1') @sArgs
                $modResults['services'] = $r
                $svcsMod = if ($r.Contains('stoppedServiceCount')) { [int]$r['stoppedServiceCount'] } else { [int]$r['changes'] }
                if ($r.Contains('stoppedServices')) { $stoppedSvcs = @($r['stoppedServices']) }
                if ($r['status'] -eq 'Failed') {
                    $failedModules.Add('services')
                    foreach ($e in @($r['errors'])) { $allErrors.Add([string]$e) }
                } elseif ($r['status'] -eq 'Applied' -or [int]$r['changes'] -gt 0) {
                    $succeededModules.Add('services')
                }
            }

            # 4. Windows Defender Targeted AI Exclusions (Real-Time Protection stays ON)
            if ($simOnly -or $failedModules.Count -eq 0) {
                $currentModule = 'defender'
                $dArgs = @{} + $commonArgs + @{ Apply = $true }
                $r = & (Join-Path $scriptRoot 'scripts\defender-exclusions.ps1') @dArgs
                $modResults['defender'] = $r
                $defAdded = [int]$r['changes']
                if ($r['status'] -eq 'Failed') {
                    $failedModules.Add('defender')
                    foreach ($e in @($r['errors'])) { $allErrors.Add([string]$e) }
                } elseif ($r['status'] -eq 'Applied' -or [int]$r['changes'] -gt 0) {
                    $succeededModules.Add('defender')
                }
            }

            # 5. Firewall Rules (11434/TCP, 11435/TCP, 11437/UDP, 11438/TCP, 50052/TCP on Private profile only)
            if (-not $SkipFirewall -and ($simOnly -or $failedModules.Count -eq 0)) {
                $currentModule = 'firewall'
                $fArgs = @{} + $commonArgs
                if ($FirewallPorts -and $FirewallPorts.Count -gt 0) { $fArgs['Ports'] = $FirewallPorts }
                $r = & (Join-Path $scriptRoot 'scripts\configure-firewall.ps1') @fArgs
                $modResults['firewall'] = $r
                if ($r['status'] -eq 'Failed') {
                    $failedModules.Add('firewall')
                    foreach ($e in @($r['errors'])) { $allErrors.Add([string]$e) }
                } elseif ($r['status'] -eq 'Applied' -or [int]$r['changes'] -gt 0) {
                    $succeededModules.Add('firewall')
                }
            }

            # 6. Cluster Appliance Aggressive VRAM/RAM Background Process Sweeper (allowlist-protected)
            if ($isClusterAppliance -and ($simOnly -or $failedModules.Count -eq 0)) {
                $currentModule = 'clusterApplianceSweep'
                $clusterSweep = Invoke-ClusterApplianceProcessSweep -Config $cfg -DryRun:$simOnly
                $modResults['clusterApplianceSweep'] = $clusterSweep
                if ($simOnly) {
                    if (-not $Json) {
                        Write-Host "[DryRun][ClusterAppliance] Sweep preview: $($clusterSweep['wouldKillCount']) process(es) would be stopped, est. reclaim $($clusterSweep['estimatedReclaimedMb']) MB (RAM $($clusterSweep['estimatedRamReclaimMb']) MB + VRAM $($clusterSweep['estimatedVramReclaimMb']) MB), $($clusterSweep['skippedProtectedCount']) protected skipped." -ForegroundColor Cyan
                        foreach ($wk in @($clusterSweep['wouldKill'])) {
                            Write-Host "  [DryRun] Would sweep: $($wk['name']) (PID $($wk['pid']), RAM $($wk['ramMb']) MB, VRAM $($wk['vramMb']) MB)" -ForegroundColor DarkCyan
                        }
                    }
                } else {
                    $procsTrimmed += [int]$clusterSweep['killedCount']
                    if (-not $Json) {
                        Write-Host "[ClusterAppliance] Swept $($clusterSweep['killedCount']) process(es), est. reclaim $($clusterSweep['estimatedReclaimedMb']) MB (actual RAM delta $($clusterSweep['actualRamReclaimedMb']) MB), $($clusterSweep['skippedProtectedCount']) protected skipped." -ForegroundColor Green
                    }
                }
                if ($clusterSweep['status'] -eq 'Failed') {
                    $failedModules.Add('clusterApplianceSweep')
                    foreach ($e in @($clusterSweep['errors'])) { $allErrors.Add([string]$e) }
                }
            }
        } catch {
            if (-not $failedModules.Contains($currentModule)) { $failedModules.Add($currentModule) }
            $allErrors.Add("Unhandled exception during Apply module '$currentModule': $_")
        }

        # Idempotent reverse-order transactional rollback for succeeded mutating modules on mid-apply failure (non-DryRun)
        $rollbackExecuted = $false
        if (-not $simOnly -and $failedModules.Count -gt 0 -and $succeededModules.Count -gt 0) {
            $rollbackExecuted = $true
            for ($rbIdx = $succeededModules.Count - 1; $rbIdx -ge 0; $rbIdx--) {
                $rbMod = $succeededModules[$rbIdx]
                try {
                    $rbRes = $null
                    switch ($rbMod) {
                        'firewall' {
                            $rbRes = & (Join-Path $scriptRoot 'scripts\configure-firewall.ps1') @commonArgs -Remove
                        }
                        'defender' {
                            $rbRes = & (Join-Path $scriptRoot 'scripts\defender-exclusions.ps1') @commonArgs -Restore
                        }
                        'services' {
                            $rbRes = & (Join-Path $scriptRoot 'scripts\service-tuner.ps1') @commonArgs -Restore
                        }
                        'power' {
                            $rbRes = & (Join-Path $scriptRoot 'scripts\server-power-tune.ps1') @commonArgs -Restore
                        }
                        'ram' {
                            $rbRes = & (Join-Path $scriptRoot 'scripts\ram-optimizer.ps1') @commonArgs -Restore
                        }
                    }
                    if ($null -ne $rbRes -and $rbRes['status'] -eq 'Failed') {
                        foreach ($re in @($rbRes['errors'])) { $rollbackErrors.Add("Rollback '$rbMod' failed: $re") }
                    } else {
                        $rolledBackModules.Add($rbMod)
                    }
                } catch {
                    $rollbackErrors.Add("Rollback '$rbMod' threw: $_")
                }
            }
            foreach ($re in $rollbackErrors) { $allErrors.Add($re) }
            if ($rollbackErrors.Count -eq 0) {
                $stoppedSvcs = @()
                $svcsMod = 0
            }
        }

        # Reboot-safety invariant: never alter hypervisor launch type or mutate boot/kernel registry.
        $applySucceeded = ($failedModules.Count -eq 0)
        $nextPhase = if ($applySucceeded) {
            switch ($resolvedLevel) {
                'Low'        { 'ServerModeLow' }
                'Medium'     { 'ServerModeMedium' }
                'Aggressive' { 'ServerModeAggressive' }
            }
        } elseif ($rollbackExecuted -and $rollbackErrors.Count -eq 0) {
            'NormalDesktop'
        } else {
            'Degraded'
        }
        $effectiveEnabled = $applySucceeded
        $effectiveActiveLevel = if ($applySucceeded) { $activeLevelName } else { 'desktop' }

        $metricsAfter = Get-SystemMetricsSnapshot
        $opMetrics = New-ServerModeMetricsDelta -Before $metricsBefore -After $metricsAfter -ProcessesTrimmedCount $procsTrimmed -ServicesSuspendedCount $svcsMod -ActiveLevel $effectiveActiveLevel
        $reportedRamReclaimed = [double]$opMetrics['ramReclaimedMb']
        if ($ramFreed -eq 0.0 -and $reportedRamReclaimed -ne 0.0) { $ramFreed = $reportedRamReclaimed }

        $failedArr = @($failedModules.ToArray())
        $allErrorsArr = @($allErrors.ToArray())
        $rolledBackArr = @($rolledBackModules.ToArray())

        $newState = [ordered]@{
            schemaVersion          = 2
            phase                  = $nextPhase
            enabled                = $effectiveEnabled
            activeLevel            = $effectiveActiveLevel
            clusterAppliance       = ($applySucceeded -and $isClusterAppliance)
            clusterSweep           = $clusterSweep
            rebootSafe             = $true
            activeProfile          = if ($applySucceeded) { $Profile } else { $null }
            bootTierApplied        = $false
            rebootPending          = $false
            rebootReasons          = @()
            appliedAtUtc           = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
            appliedAtBootUtc       = $bootId
            restoredAtUtc          = $state['restoredAtUtc']
            restoredAtBootUtc      = $state['restoredAtBootUtc']
            autoReconciledReboot   = $false
            stoppedServices        = $stoppedSvcs
            lastUpdatedUtc         = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
            machineName            = $env:COMPUTERNAME
            helperInstalled        = Get-HelperInstalledFlag
            failedModules          = $failedArr
            rolledBackModules      = $rolledBackArr
            moduleResults          = $modResults
            reclaimed              = $opMetrics
            metrics                = $opMetrics
            beforeRamUsedMb        = $opMetrics['beforeRamUsedMb']
            afterRamUsedMb         = $opMetrics['afterRamUsedMb']
            ramReclaimedMb         = $opMetrics['ramReclaimedMb']
            ramTotalMb             = $opMetrics['ramTotalMb']
            ramFreeMb              = $opMetrics['ramFreeMb']
            cpuDeltaPct            = $opMetrics['cpuDeltaPct']
            gpuVramFreedMb         = $opMetrics['gpuVramFreedMb']
            gpuVramTotalMb         = $opMetrics['gpuVramTotalMb']
            gpuVramFreeMb          = $opMetrics['gpuVramFreeMb']
            gpuTempC               = $opMetrics['gpuTempC']
            gpuUtilPct             = $opMetrics['gpuUtilPct']
            trimmedProcessCount    = $opMetrics['trimmedProcessCount']
            stoppedServiceCount    = $opMetrics['stoppedServiceCount']
            processesTrimmedCount  = $opMetrics['processesTrimmedCount']
            servicesSuspendedCount = $opMetrics['servicesSuspendedCount']
            activePowerPlan        = $opMetrics['activePowerPlan']
            summary                = [ordered]@{
                activeLevel             = $effectiveActiveLevel
                rebootSafe              = $true
                ramFreedMb              = $ramFreed
                beforeRamUsedMb         = $opMetrics['beforeRamUsedMb']
                afterRamUsedMb          = $opMetrics['afterRamUsedMb']
                ramReclaimedMb          = $opMetrics['ramReclaimedMb']
                ramTotalMb              = $opMetrics['ramTotalMb']
                ramFreeMb               = $opMetrics['ramFreeMb']
                cpuDeltaPct             = $opMetrics['cpuDeltaPct']
                gpuVramFreedMb          = $opMetrics['gpuVramFreedMb']
                gpuVramTotalMb          = $opMetrics['gpuVramTotalMb']
                gpuVramFreeMb           = $opMetrics['gpuVramFreeMb']
                gpuTempC                = $opMetrics['gpuTempC']
                gpuUtilPct              = $opMetrics['gpuUtilPct']
                trimmedProcessCount     = $opMetrics['trimmedProcessCount']
                stoppedServiceCount     = $opMetrics['stoppedServiceCount']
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

        $exitCode = if ($failedArr.Count -gt 0) { 1 } else { 0 }
        $sweepNote = if ($null -ne $clusterSweep) {
            if ($simOnly) {
                " [ClusterAppliance DryRun: $($clusterSweep['wouldKillCount']) would-kill, est. $($clusterSweep['estimatedReclaimedMb']) MB reclaim]"
            } else {
                " [ClusterAppliance swept $($clusterSweep['killedCount']) proc(s), est. $($clusterSweep['estimatedReclaimedMb']) MB reclaim]"
            }
        } else {
            ''
        }
        $msg = if ($simOnly) {
            "[DryRun] Previewed reboot-safe Apply (Level=$resolvedLevel, ClusterAppliance=$isClusterAppliance) -> $nextPhase$sweepNote"
        } elseif ($failedArr.Count -gt 0 -and $rollbackExecuted) {
            "Apply $resolvedLevel failed on ($($failedArr -join ', ')); rolled back ($($rolledBackArr -join ', ')) -> $nextPhase."
        } elseif ($failedArr.Count -gt 0) {
            "Applied $resolvedLevel with module errors: $($failedArr -join ', ')."
        } else {
            "Applied $resolvedLevel cleanly (reboot-safe, reclaimed $($opMetrics['ramReclaimedMb']) MB RAM, $procsTrimmed procs, $svcsMod runtime-stopped services, $defAdded Defender exclusions).$sweepNote"
        }

        Emit-OpResult ([ordered]@{
            ok                     = ($exitCode -eq 0)
            operationId            = $opId
            action                 = 'Apply'
            level                  = $resolvedLevel
            activeLevel            = $effectiveActiveLevel
            clusterAppliance       = $isClusterAppliance
            clusterSweep           = $clusterSweep
            rebootSafe             = $true
            profile                = $Profile
            dryRun                 = $simOnly
            exitCode               = $exitCode
            startedUtc             = $startedUtc
            finishedUtc            = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
            phaseAfter             = $nextPhase
            rebootPending          = $false
            stoppedServices        = $stoppedSvcs
            rolledBackModules      = $rolledBackArr
            reclaimed              = $opMetrics
            metrics                = $opMetrics
            beforeRamUsedMb        = $opMetrics['beforeRamUsedMb']
            afterRamUsedMb         = $opMetrics['afterRamUsedMb']
            ramReclaimedMb         = $opMetrics['ramReclaimedMb']
            ramTotalMb             = $opMetrics['ramTotalMb']
            ramFreeMb              = $opMetrics['ramFreeMb']
            cpuDeltaPct            = $opMetrics['cpuDeltaPct']
            gpuVramFreedMb         = $opMetrics['gpuVramFreedMb']
            gpuVramTotalMb         = $opMetrics['gpuVramTotalMb']
            gpuVramFreeMb          = $opMetrics['gpuVramFreeMb']
            gpuTempC               = $opMetrics['gpuTempC']
            gpuUtilPct             = $opMetrics['gpuUtilPct']
            trimmedProcessCount    = $opMetrics['trimmedProcessCount']
            stoppedServiceCount    = $opMetrics['stoppedServiceCount']
            processesTrimmedCount  = $opMetrics['processesTrimmedCount']
            servicesSuspendedCount = $opMetrics['servicesSuspendedCount']
            activePowerPlan        = $opMetrics['activePowerPlan']
            summary                = $msg
            errors                 = $allErrorsArr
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

        $bootRevertedChanges = $false
        $rebootReasons = @()
        $currentRestoreModule = 'ram'
        try {
            # 1. Restore startup entries, quarantined stubs, tasks, disable RamGuard
            $currentRestoreModule = 'ram'
            $ramArgs = @{} + $commonArgs + @{ Restore = $true }
            if ($Scope -eq 'StartupOnly') { $ramArgs['StartupOnly'] = $true }
            $r = & (Join-Path $scriptRoot 'scripts\ram-optimizer.ps1') @ramArgs
            $modResults['ram'] = $r
            if ($r['status'] -eq 'Failed') {
                $failedModules.Add('ram')
                foreach ($e in @($r['errors'])) { $allErrors.Add([string]$e) }
            }

            if ($Scope -eq 'All') {
                # 2. Restore Power Plan & Win32PrioritySeparation
                $currentRestoreModule = 'power'
                $r = & (Join-Path $scriptRoot 'scripts\server-power-tune.ps1') @commonArgs -Restore
                $modResults['power'] = $r
                if ($r['status'] -eq 'Failed') {
                    $failedModules.Add('power')
                    foreach ($e in @($r['errors'])) { $allErrors.Add([string]$e) }
                }

                # 3. Restore Services
                $currentRestoreModule = 'services'
                $r = & (Join-Path $scriptRoot 'scripts\service-tuner.ps1') @commonArgs -Restore
                $modResults['services'] = $r
                if ($r['status'] -eq 'Failed') {
                    $failedModules.Add('services')
                    foreach ($e in @($r['errors'])) { $allErrors.Add([string]$e) }
                }

                # 4. Restore Defender Exclusions (only those added by Server Mode)
                $currentRestoreModule = 'defender'
                $r = & (Join-Path $scriptRoot 'scripts\defender-exclusions.ps1') @commonArgs -Restore
                $modResults['defender'] = $r
                if ($r['status'] -eq 'Failed') {
                    $failedModules.Add('defender')
                    foreach ($e in @($r['errors'])) { $allErrors.Add([string]$e) }
                }

                # 5. Restore Firewall Rules (remove rules added by Server Mode)
                if (-not $SkipFirewall) {
                    $currentRestoreModule = 'firewall'
                    $r = & (Join-Path $scriptRoot 'scripts\configure-firewall.ps1') @commonArgs -Remove
                    $modResults['firewall'] = $r
                    if ($r['status'] -eq 'Failed') {
                        $failedModules.Add('firewall')
                        foreach ($e in @($r['errors'])) { $allErrors.Add([string]$e) }
                    }
                }

                # 6. Optional Boot-Tier Kernel/Memory Restore
                if ($shouldRevertBootTier) {
                    $currentRestoreModule = 'kernelMemory'
                    $r = & (Join-Path $scriptRoot 'scripts\kernel-memory-tune.ps1') @commonArgs -Restore
                    $modResults['kernelMemory'] = $r
                    if ($r['status'] -eq 'Failed') {
                        $failedModules.Add('kernelMemory')
                        foreach ($e in @($r['errors'])) { $allErrors.Add([string]$e) }
                    } elseif ([int]$r['changes'] -gt 0) {
                        $bootRevertedChanges = $true
                        $rebootReasons = @($r['rebootReasons'])
                    }
                }
            }
        } catch {
            if (-not $failedModules.Contains($currentRestoreModule)) { $failedModules.Add($currentRestoreModule) }
            $allErrors.Add("Unhandled exception during Restore module '$currentRestoreModule': $_")
        }

        $failedArr = @($failedModules.ToArray())
        $allErrorsArr = @($allErrors.ToArray())
        $needsRebootAfterRestore = ($bootRevertedChanges -and -not $sameBootPending)
        $nextPhase = if ($failedArr.Count -gt 0) {
            'Degraded'
        } elseif ($needsRebootAfterRestore) {
            'NormalDesktop_RebootPending'
        } else {
            'NormalDesktop'
        }

        $bootTierStillActive = if ($shouldRevertBootTier -and (-not $failedModules.Contains('kernelMemory'))) {
            $needsRebootAfterRestore
        } else {
            [bool]$state['bootTierApplied']
        }

        $metricsAfter = Get-SystemMetricsSnapshot
        $restoreMetrics = New-ServerModeMetricsDelta -Before $metricsBefore -After $metricsAfter -ProcessesTrimmedCount 0 -ServicesSuspendedCount 0 -ActiveLevel 'desktop'

        $newState = [ordered]@{
            schemaVersion          = 2
            phase                  = $nextPhase
            enabled                = $false
            activeLevel            = 'desktop'
            clusterAppliance       = $false
            rebootSafe             = $true
            activeProfile          = $null
            bootTierApplied        = $bootTierStillActive
            rebootPending          = $needsRebootAfterRestore
            rebootReasons          = if ($needsRebootAfterRestore) { $rebootReasons } else { @() }
            appliedAtUtc           = $state['appliedAtUtc']
            appliedAtBootUtc       = $state['appliedAtBootUtc']
            restoredAtUtc          = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
            restoredAtBootUtc      = $bootId
            autoReconciledReboot   = $false
            stoppedServices        = @()
            lastUpdatedUtc         = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
            machineName            = $env:COMPUTERNAME
            helperInstalled        = Get-HelperInstalledFlag
            failedModules          = $failedArr
            moduleResults          = $modResults
            reclaimed              = $restoreMetrics
            metrics                = $restoreMetrics
            beforeRamUsedMb        = $restoreMetrics['beforeRamUsedMb']
            afterRamUsedMb         = $restoreMetrics['afterRamUsedMb']
            ramReclaimedMb         = $restoreMetrics['ramReclaimedMb']
            ramTotalMb             = $restoreMetrics['ramTotalMb']
            ramFreeMb              = $restoreMetrics['ramFreeMb']
            cpuDeltaPct            = $restoreMetrics['cpuDeltaPct']
            gpuVramFreedMb         = $restoreMetrics['gpuVramFreedMb']
            gpuVramTotalMb         = $restoreMetrics['gpuVramTotalMb']
            gpuVramFreeMb          = $restoreMetrics['gpuVramFreeMb']
            gpuTempC               = $restoreMetrics['gpuTempC']
            gpuUtilPct             = $restoreMetrics['gpuUtilPct']
            trimmedProcessCount    = 0
            stoppedServiceCount    = 0
            processesTrimmedCount  = 0
            servicesSuspendedCount = 0
            activePowerPlan        = $restoreMetrics['activePowerPlan']
            summary                = [ordered]@{
                activeLevel             = 'desktop'
                rebootSafe              = $true
                ramFreedMb              = 0.0
                beforeRamUsedMb         = $restoreMetrics['beforeRamUsedMb']
                afterRamUsedMb          = $restoreMetrics['afterRamUsedMb']
                ramReclaimedMb          = $restoreMetrics['ramReclaimedMb']
                ramTotalMb              = $restoreMetrics['ramTotalMb']
                ramFreeMb               = $restoreMetrics['ramFreeMb']
                cpuDeltaPct             = $restoreMetrics['cpuDeltaPct']
                gpuVramFreedMb          = $restoreMetrics['gpuVramFreedMb']
                gpuVramTotalMb          = $restoreMetrics['gpuVramTotalMb']
                gpuVramFreeMb           = $restoreMetrics['gpuVramFreeMb']
                gpuTempC                = $restoreMetrics['gpuTempC']
                gpuUtilPct              = $restoreMetrics['gpuUtilPct']
                trimmedProcessCount     = 0
                stoppedServiceCount     = 0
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

        $exitCode = if ($failedArr.Count -gt 0) { 1 } else { 0 }
        $msg = if ($simOnly) {
            "[DryRun] Previewed Restore (Scope=$Scope, RevertBootTier=$shouldRevertBootTier) -> $nextPhase"
        } elseif ($needsRebootAfterRestore) {
            "Live settings restored; 1 reboot required to finalize kernel/memory baseline restore ($($rebootReasons -join ', '))."
        } elseif ($failedArr.Count -gt 0) {
            "Restore finished with errors: $($failedArr -join ', ')."
        } else {
            "Normal desktop mode restored cleanly from baseline snapshot (PowerPlan=$($restoreMetrics['activePowerPlan']))."
        }

        Emit-OpResult ([ordered]@{
            ok                     = ($exitCode -eq 0)
            operationId            = $opId
            action                 = 'Restore'
            level                  = 'desktop'
            activeLevel            = 'desktop'
            rebootSafe             = $true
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
            ramTotalMb             = $restoreMetrics['ramTotalMb']
            ramFreeMb              = $restoreMetrics['ramFreeMb']
            cpuDeltaPct            = $restoreMetrics['cpuDeltaPct']
            gpuVramFreedMb         = $restoreMetrics['gpuVramFreedMb']
            gpuVramTotalMb         = $restoreMetrics['gpuVramTotalMb']
            gpuVramFreeMb          = $restoreMetrics['gpuVramFreeMb']
            gpuTempC               = $restoreMetrics['gpuTempC']
            gpuUtilPct             = $restoreMetrics['gpuUtilPct']
            trimmedProcessCount    = 0
            stoppedServiceCount    = 0
            processesTrimmedCount  = 0
            servicesSuspendedCount = 0
            activePowerPlan        = $restoreMetrics['activePowerPlan']
            summary                = $msg
            errors                 = $allErrorsArr
        })
        exit $exitCode
    }
} finally {
    Exit-ServerModeLock -LockHandle $lock
}
