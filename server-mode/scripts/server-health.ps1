#Requires -Version 5.1
<#
.SYNOPSIS
    Read-only diagnostic snapshot for Windows Server Mode health & AI readiness.
    Fixes hex powercfg parsing, supports Blackwell clocks_event_reasons + nvidia-smi -q -x
    Compute+Graphics client reporting, VBS/HVCI, MMAgent, SeLockMemoryPrivilege, Defender, and -Json.
#>
[CmdletBinding()]
param(
    [switch]$Json,
    [string]$ConfigPath,
    [string]$StateDir
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'SilentlyContinue'

$scriptRoot = Split-Path -Parent $PSScriptRoot
Import-Module (Join-Path $scriptRoot 'lib\ServerMode.Core.psm1') -Force -DisableNameChecking

$defaults = Get-ServerModeDefaultPaths -ScriptRoot $scriptRoot
if (-not $StateDir) {
    $progState = 'C:\ProgramData\LocalAideServerMode\state'
    if (Test-Path -LiteralPath (Join-Path $progState 'server-mode-state.json')) {
        $StateDir = $progState
    } else {
        $StateDir = $defaults.StateDir
    }
}
$cfg = Import-ServerModeConfig -ConfigPath $ConfigPath -ScriptRoot $scriptRoot
$bootId = Get-CurrentBootIdUtc

# --- RAM & Single-Pass Process Scan ---
$memSnap = Get-PhysicalMemorySnapshot -Decimals 1
$totalRamMb = [double]$memSnap['totalMb']
$freeRamMb = [double]$memSnap['freeMb']
$usedRamMb = [double]$memSnap['usedMb']
$usedPct = [double]$memSnap['usedPct']
$osBuild = [string][Environment]::OSVersion.Version.Build

$memCompMb = 0
$procSnapshots = New-Object 'System.Collections.Generic.List[object]'
$rawProcs = @(Get-Process -ErrorAction SilentlyContinue)
foreach ($p in $rawProcs) {
    if ($null -eq $p) { continue }
    try {
        $ws = $p.WorkingSet64
        $pm = $p.PrivateMemorySize64
        $pName = $p.Name
        if ($pName -eq 'Memory Compression') {
            $memCompMb = [math]::Round($ws / 1MB, 1)
        }
        $procSnapshots.Add([pscustomobject]@{
            name = $pName
            pid  = $p.Id
            ws   = $ws
            pm   = $pm
        })
    } catch {
    } finally {
        $p.Dispose()
    }
}
$topProcsList = New-Object 'System.Collections.Generic.List[object]'
foreach ($tp in ($procSnapshots | Sort-Object ws -Descending | Select-Object -First 10)) {
    $topProcsList.Add([ordered]@{
        name = $tp.name
        pid  = $tp.pid
        wsMb = [math]::Round($tp.ws / 1MB, 1)
        pmMb = [math]::Round($tp.pm / 1MB, 1)
    })
}
$topProcs = @($topProcsList.ToArray())

# --- Power & Scheduler (in-process powrprof.dll with single-spawn fallback) ---
$powerSnap = Get-ActivePowerSchemeSnapshot
$activeSchemeGuid = $powerSnap['activeSchemeGuid']
$activeSchemeName = $powerSnap['activeSchemeName']
$acSleepSec = $powerSnap['acSleepSec']
$acHibSec = $powerSnap['acHibernateSec']
$acAspm = $powerSnap['acPcieAspm']
$acMinCores = $powerSnap['acCpuMinCoresPct']
$acMinProc = $powerSnap['acCpuMinProcPct']
$win32Prio = $null
try { $win32Prio = (Get-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\PriorityControl' -Name 'Win32PrioritySeparation' -ErrorAction SilentlyContinue).Win32PrioritySeparation } catch {}

# --- Kernel / Memory / VBS (in-process from ServerMode.Core.psm1) ---
$kernelLive = Get-KernelLiveCheck -Config $cfg

# --- Defender (direct CIM query avoids CDXML module load overhead) ---
$defenderInfo = [ordered]@{ available = $false; realtimeEnabled = $null; exclusionPathCount = 0; exclusionProcessCount = 0; serverModeManagedPaths = 0; serverModeManagedProcs = 0 }
$mp = $null
try {
    $mp = Get-CimInstance -Namespace 'root\Microsoft\Windows\Defender' -ClassName MSFT_MpPreference -ErrorAction Stop | Select-Object -First 1
} catch {
    if (Get-Command Get-MpPreference -ErrorAction SilentlyContinue) {
        try { $mp = Get-MpPreference -ErrorAction Stop } catch {}
    }
}
if ($null -ne $mp) {
    $defenderInfo['available'] = $true
    $defenderInfo['realtimeEnabled'] = -not [bool]$mp.DisableRealtimeMonitoring
    $defenderInfo['exclusionPathCount'] = @($mp.ExclusionPath | Where-Object { $_ }).Count
    $defenderInfo['exclusionProcessCount'] = @($mp.ExclusionProcess | Where-Object { $_ }).Count
}
$baseline = Read-BaselineSnapshot -StateDir $StateDir
if ($baseline['defenderAdded'] -is [System.Collections.IDictionary]) {
    $defenderInfo['serverModeManagedPaths'] = @($baseline['defenderAdded']['paths']).Count
    $defenderInfo['serverModeManagedProcs'] = @($baseline['defenderAdded']['processes']).Count
}

# --- GPU via nvidia-smi -q -x (Compute + Graphics clients) with CSV fallback ---
$gpusList = New-Object 'System.Collections.Generic.List[object]'
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $xmlOut = (& nvidia-smi -q -x 2>&1) -join "`n"
    if ($LASTEXITCODE -eq 0 -and $xmlOut) {
        foreach ($gItem in @(Parse-NvidiaSmiXml -XmlText $xmlOut)) {
            $gpusList.Add($gItem)
        }
    }
    if ($gpusList.Count -eq 0) {
        $csvOut = (& nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.free,memory.total,power.draw,power.limit,clocks.current.graphics,clocks.current.memory,temperature.gpu,clocks_event_reasons.active --format=csv,noheader,nounits 2>&1) -join "`n"
        if ($LASTEXITCODE -ne 0) {
            $csvOut = (& nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.free,memory.total,power.draw,power.limit,clocks.current.graphics,clocks.current.memory,temperature.gpu,clocks_throttle_reasons.active --format=csv,noheader,nounits 2>&1) -join "`n"
        }
        if ($LASTEXITCODE -eq 0 -and $csvOut) {
            $i = 0
            foreach ($line in ($csvOut -split "`r?`n" | Where-Object { $_.Trim() })) {
                $f = $line -split ',\s*'
                if ($f.Count -ge 11) {
                    $gpusList.Add([ordered]@{
                        index = $i; name = $f[0]; utilPct = [double]$f[1]; vramUsedMb = [double]$f[2]; vramFreeMb = [double]$f[3]
                        vramTotalMb = [double]$f[4]; powerDrawW = [double]$f[5]; powerLimitW = [double]$f[6]
                        graphicsClockMhz = [double]$f[7]; memClockMhz = [double]$f[8]; tempC = [double]$f[9]
                        eventReasons = $f[10]; clients = @()
                    })
                    $i++
                }
            }
        }
    }
}
$gpus = @($gpusList.ToArray())

# --- Server Mode State (reconciled live) ---
$statePath = Join-Path $StateDir 'server-mode-state.json'
$rawState = Read-JsonHashtable -Path $statePath
$lockActive = Test-ServerModeLockActive -StateDir $StateDir
$serverModeState = if ($rawState) {
    Resolve-ReconciledState -State $rawState -CurrentBootIdUtc $bootId -KernelLiveCheck $kernelLive -HasActiveLock $lockActive
} else {
    New-DefaultServerModeState -CurrentBootIdUtc $bootId
}

# --- Scheduled Tasks (fast Schedule.Service COM avoids ~1.1s ScheduledTasks CDXML load) ---
$ramGuardState = 'NotRegistered'
$helperTasksCount = 0
$usedComScheduler = $false
try {
    $sched = New-Object -ComObject 'Schedule.Service'
    $sched.Connect()
    try {
        $rootFolder = $sched.GetFolder('\')
        try {
            $rgTask = $rootFolder.GetTask('ServerModeRamGuard')
            $ramGuardState = switch ([int]$rgTask.State) {
                1 { 'Disabled' }
                2 { 'Queued' }
                3 { 'Ready' }
                4 { 'Running' }
                default { 'Unknown' }
            }
        } catch {
            $ramGuardState = 'NotRegistered'
        }
        try {
            $helperFolder = $sched.GetFolder('\LocalAideServerMode')
            $helperTasksCount = [int]$helperFolder.GetTasks(1).Count
        } catch {
            $helperTasksCount = 0
        }
        $usedComScheduler = $true
    } finally {
        try { [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($sched) } catch {}
    }
} catch {
    $usedComScheduler = $false
}
if (-not $usedComScheduler) {
    $ramGuard = Get-ScheduledTask -TaskName 'ServerModeRamGuard' -ErrorAction SilentlyContinue
    $ramGuardState = if ($ramGuard) { $ramGuard.State.ToString() } else { 'NotRegistered' }
    $helperTasksCount = @(Get-ScheduledTask -TaskPath '\LocalAideServerMode\' -ErrorAction SilentlyContinue).Count
}

# --- Protected Services Health (single batched Get-Service call) ---
$protectedOrder = @('sshd', 'Tailscale', 'SharedAccess', 'NVDisplay.ContainerLocalSystem')
$svcByLower = @{}
$batchedSvcs = @(Get-Service -Name $protectedOrder -ErrorAction SilentlyContinue)
foreach ($svc in $batchedSvcs) {
    if ($null -eq $svc) { continue }
    try {
        $svcByLower[$svc.Name.ToLowerInvariant()] = [ordered]@{
            name    = $svc.Name
            status  = $svc.Status.ToString()
            healthy = ($svc.Status -eq 'Running')
        }
    } finally {
        $svc.Dispose()
    }
}
$protectedHealthList = New-Object 'System.Collections.Generic.List[object]'
foreach ($svcPat in $protectedOrder) {
    $k = $svcPat.ToLowerInvariant()
    if ($svcByLower.ContainsKey($k)) {
        $protectedHealthList.Add($svcByLower[$k])
    }
}
$protectedHealth = @($protectedHealthList.ToArray())

# --- Core Oflo Port Listeners & Squatter Diagnostics ---
$ofloCorePorts = @(11434, 11435, 11436, 11438, 50052)
$ofloExpectedProcRx = '^(jstack-router|oflo-engine|oflo-rpc|oflo-node|oflo-mcp|oflo-verifyd|oflo|oflonode|ollama|llama-server|rpc-server)$'
$procNameByPid = @{}
foreach ($psItem in $procSnapshots) {
    $procNameByPid[[int]$psItem.pid] = [string]$psItem.name
}
$portListenersList = New-Object 'System.Collections.Generic.List[object]'
$portSquattersList = New-Object 'System.Collections.Generic.List[object]'
try {
    $seenPorts = New-Object 'System.Collections.Generic.HashSet[string]'
    foreach ($conn in @(Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Where-Object { $ofloCorePorts -contains [int]$_.LocalPort })) {
        $ownerPid = [int]$conn.OwningProcess
        if ($ownerPid -le 4) { continue }
        $pName = if ($procNameByPid.ContainsKey($ownerPid)) { $procNameByPid[$ownerPid] } else { "PID-$ownerPid" }
        $key = "$($conn.LocalPort):$ownerPid"
        if (-not $seenPorts.Add($key)) { continue }
        $isOflo = [bool]($pName -match $ofloExpectedProcRx)
        $entry = [ordered]@{
            port     = [int]$conn.LocalPort
            protocol = 'TCP'
            pid      = $ownerPid
            process  = $pName
            address  = [string]$conn.LocalAddress
            isOflo   = $isOflo
        }
        $portListenersList.Add($entry)
        if (-not $isOflo) { $portSquattersList.Add($entry) }
    }
} catch {}

$snapshot = [ordered]@{
    schemaVersion     = 2
    timestampUtc      = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    machineName       = $env:COMPUTERNAME
    osBuild           = $osBuild
    bootIdUtc         = $bootId
    isAdmin           = (Test-ServerModeAdmin)
    serverMode        = [ordered]@{
        phase           = $serverModeState['phase']
        enabled         = [bool]$serverModeState['enabled']
        activeProfile   = $serverModeState['activeProfile']
        bootTierApplied = [bool]$serverModeState['bootTierApplied']
        rebootPending   = [bool]$serverModeState['rebootPending']
        failedModules   = @($serverModeState['failedModules'])
    }
    ram               = [ordered]@{
        totalMb             = $totalRamMb
        freeMb              = $freeRamMb
        usedMb              = $usedRamMb
        usedPct             = $usedPct
        memoryCompressionMb = $memCompMb
        topProcesses        = $topProcs
    }
    power             = [ordered]@{
        activeSchemeGuid        = $activeSchemeGuid
        activeSchemeName        = $activeSchemeName
        acSleepSec              = $acSleepSec
        acHibernateSec          = $acHibSec
        acPcieAspm              = $acAspm
        acCpuMinCoresPct        = $acMinCores
        acCpuMinProcPct         = $acMinProc
        win32PrioritySeparation = $win32Prio
    }
    kernel            = $kernelLive
    defender          = $defenderInfo
    gpus              = $gpus
    scheduledTasks    = [ordered]@{
        ramGuardState       = $ramGuardState
        helperTasksCount    = $helperTasksCount
    }
    protectedServices = $protectedHealth
    ports             = [ordered]@{
        listeners = @($portListenersList.ToArray())
        squatters = @($portSquattersList.ToArray())
    }
}

if ($Json) {
    Write-Output ($snapshot | ConvertTo-Json -Depth 10)
    return
}

Write-Host '=== JStack Server Mode Health Snapshot ===' -ForegroundColor Cyan
Write-Host "Host: $($snapshot.machineName) | Build $($snapshot.osBuild) | Admin: $($snapshot.isAdmin)" -ForegroundColor Gray
Write-Host "Server Mode: $($snapshot.serverMode.phase) | Profile: $($snapshot.serverMode.activeProfile) | RebootPending: $($snapshot.serverMode.rebootPending)" -ForegroundColor Yellow
Write-Host ''
Write-Host "[RAM] Used: $($snapshot.ram.usedMb) / $($snapshot.ram.totalMb) MB ($($snapshot.ram.usedPct)%) | Free: $($snapshot.ram.freeMb) MB | MemCompression: $($snapshot.ram.memoryCompressionMb) MB" -ForegroundColor Yellow
Write-Host "[Power] Plan: $($snapshot.power.activeSchemeName) ($($snapshot.power.activeSchemeGuid))" -ForegroundColor Yellow
$sleepLabel = if ($null -eq $acSleepSec) { 'Unknown' } elseif ($acSleepSec -eq 0) { 'Disabled (0s)' } else { "Enabled (${acSleepSec}s)" }
$hibLabel = if ($null -eq $acHibSec) { 'Unknown' } elseif ($acHibSec -eq 0) { 'Disabled (0s)' } else { "Enabled (${acHibSec}s)" }
Write-Host "  AC Sleep: $sleepLabel | AC Hibernate: $hibLabel | PCIe ASPM: $acAspm | MinCores: $acMinCores% | MinProc: $acMinProc% | Win32PrioritySep: $win32Prio"
Write-Host "[Kernel] VBS Status: $($kernelLive.vbsStatus) | HVCI Running: $($kernelLive.hvciRunning) | MemCompression: $($kernelLive.memoryCompression) | LockPages: $($kernelLive.hasLockMemoryPrivilege)" -ForegroundColor Yellow
Write-Host "[Defender] RealTime: $($defenderInfo.realtimeEnabled) | ExclPaths: $($defenderInfo.exclusionPathCount) (managed: $($defenderInfo.serverModeManagedPaths)) | ExclProcs: $($defenderInfo.exclusionProcessCount) (managed: $($defenderInfo.serverModeManagedProcs))" -ForegroundColor Yellow
foreach ($g in $gpus) {
    Write-Host "[GPU $($g.index)] $($g.name) | Util: $($g.utilPct)% | VRAM: $($g.vramUsedMb)/$($g.vramTotalMb) MiB (Free: $($g.vramFreeMb) MiB) | Power: $($g.powerDrawW)/$($g.powerLimitW) W | Temp: $($g.tempC) C | Events: $($g.eventReasons)" -ForegroundColor Yellow
    if ($g.clients.Count -gt 0) {
        $cList = ($g.clients | ForEach-Object { "$([System.IO.Path]::GetFileName($_.name))[$($_.type)]" }) -join ', '
        Write-Host "  Clients ($($g.clients.Count)): $cList" -ForegroundColor Gray
    }
}
Write-Host "[Tasks] ServerModeRamGuard: $($snapshot.scheduledTasks.ramGuardState) | TrayHelperTasks: $($snapshot.scheduledTasks.helperTasksCount)" -ForegroundColor Yellow
