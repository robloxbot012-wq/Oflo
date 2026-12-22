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

# --- RAM ---
$os = Get-CimInstance -ClassName Win32_OperatingSystem
$totalRamMb = [math]::Round($os.TotalVisibleMemorySize / 1024, 1)
$freeRamMb = [math]::Round($os.FreePhysicalMemory / 1024, 1)
$usedRamMb = [math]::Round($totalRamMb - $freeRamMb, 1)
$usedPct = if ($totalRamMb -gt 0) { [math]::Round(($usedRamMb / $totalRamMb) * 100, 1) } else { 0 }
$memCompProc = Get-Process -Name 'Memory Compression' -ErrorAction SilentlyContinue
$memCompMb = if ($memCompProc) { [math]::Round($memCompProc.WorkingSet64 / 1MB, 1) } else { 0 }

$topProcs = @(Get-Process | Sort-Object WorkingSet64 -Descending | Select-Object -First 10 | ForEach-Object {
    [ordered]@{
        name = $_.Name
        pid  = $_.Id
        wsMb = [math]::Round($_.WorkingSet64 / 1MB, 1)
        pmMb = [math]::Round($_.PrivateMemorySize64 / 1MB, 1)
    }
})

# --- Power & Scheduler ---
$activeScheme = Parse-PowerCfgActiveGuid -PowerCfgText ((& powercfg /getactivescheme 2>&1) -join "`n")
$acSleepSec = Parse-PowerCfgAcIndex -QueryOutput ((& powercfg /query SCHEME_CURRENT SUB_SLEEP STANDBYIDLE 2>&1) -join "`n")
$acHibSec = Parse-PowerCfgAcIndex -QueryOutput ((& powercfg /query SCHEME_CURRENT SUB_SLEEP HIBERNATEIDLE 2>&1) -join "`n")
$acAspm = Parse-PowerCfgAcIndex -QueryOutput ((& powercfg /query SCHEME_CURRENT SUB_PCIEXPRESS ASPM 2>&1) -join "`n")
$acMinCores = Parse-PowerCfgAcIndex -QueryOutput ((& powercfg /query SCHEME_CURRENT SUB_PROCESSOR CPMINCORES 2>&1) -join "`n")
$acMinProc = Parse-PowerCfgAcIndex -QueryOutput ((& powercfg /query SCHEME_CURRENT SUB_PROCESSOR PROCTHROTTLEMIN 2>&1) -join "`n")
$win32Prio = $null
try { $win32Prio = (Get-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\PriorityControl' -Name 'Win32PrioritySeparation' -ErrorAction SilentlyContinue).Win32PrioritySeparation } catch {}

# --- Kernel / Memory / VBS ---
$kernelLive = & (Join-Path $PSScriptRoot 'kernel-memory-tune.ps1') -VerifyLive

# --- Defender ---
$defenderInfo = [ordered]@{ available = $false; realtimeEnabled = $null; exclusionPathCount = 0; exclusionProcessCount = 0; serverModeManagedPaths = 0; serverModeManagedProcs = 0 }
if (Get-Command Get-MpPreference -ErrorAction SilentlyContinue) {
    try {
        $mp = Get-MpPreference -ErrorAction Stop
        $defenderInfo['available'] = $true
        $defenderInfo['realtimeEnabled'] = -not [bool]$mp.DisableRealtimeMonitoring
        $defenderInfo['exclusionPathCount'] = @($mp.ExclusionPath | Where-Object { $_ }).Count
        $defenderInfo['exclusionProcessCount'] = @($mp.ExclusionProcess | Where-Object { $_ }).Count
    } catch {}
}
$baseline = Read-BaselineSnapshot -StateDir $StateDir
if ($baseline['defenderAdded'] -is [System.Collections.IDictionary]) {
    $defenderInfo['serverModeManagedPaths'] = @($baseline['defenderAdded']['paths']).Count
    $defenderInfo['serverModeManagedProcs'] = @($baseline['defenderAdded']['processes']).Count
}

# --- GPU via nvidia-smi -q -x (Compute + Graphics clients) with CSV fallback ---
$gpus = @()
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $xmlOut = (& nvidia-smi -q -x 2>&1) -join "`n"
    if ($LASTEXITCODE -eq 0 -and $xmlOut) {
        $gpus = @(Parse-NvidiaSmiXml -XmlText $xmlOut)
    }
    if ($gpus.Count -eq 0) {
        $csvOut = (& nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.free,memory.total,power.draw,power.limit,clocks.current.graphics,clocks.current.memory,temperature.gpu,clocks_event_reasons.active --format=csv,noheader,nounits 2>&1) -join "`n"
        if ($LASTEXITCODE -ne 0) {
            $csvOut = (& nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.free,memory.total,power.draw,power.limit,clocks.current.graphics,clocks.current.memory,temperature.gpu,clocks_throttle_reasons.active --format=csv,noheader,nounits 2>&1) -join "`n"
        }
        if ($LASTEXITCODE -eq 0 -and $csvOut) {
            $i = 0
            foreach ($line in ($csvOut -split "`r?`n" | Where-Object { $_.Trim() })) {
                $f = $line -split ',\s*'
                if ($f.Count -ge 11) {
                    $gpus += [ordered]@{
                        index = $i; name = $f[0]; utilPct = [double]$f[1]; vramUsedMb = [double]$f[2]; vramFreeMb = [double]$f[3]
                        vramTotalMb = [double]$f[4]; powerDrawW = [double]$f[5]; powerLimitW = [double]$f[6]
                        graphicsClockMhz = [double]$f[7]; memClockMhz = [double]$f[8]; tempC = [double]$f[9]
                        eventReasons = $f[10]; clients = @()
                    }
                    $i++
                }
            }
        }
    }
}

# --- Server Mode State (reconciled live) ---
$statePath = Join-Path $StateDir 'server-mode-state.json'
$rawState = Read-JsonHashtable -Path $statePath
$serverModeState = if ($rawState) {
    Resolve-ReconciledState -State $rawState -CurrentBootIdUtc $bootId -KernelLiveCheck $kernelLive
} else {
    New-DefaultServerModeState -CurrentBootIdUtc $bootId
}

# --- Scheduled Tasks ---
$ramGuard = Get-ScheduledTask -TaskName 'ServerModeRamGuard' -ErrorAction SilentlyContinue
$helperTasks = @(Get-ScheduledTask -TaskPath '\LocalAideServerMode\' -ErrorAction SilentlyContinue)

# --- Protected Services Health ---
$protectedHealth = @()
foreach ($svcPat in @('sshd', 'Tailscale', 'SharedAccess', 'NVDisplay.ContainerLocalSystem')) {
    $svc = Get-Service -Name $svcPat -ErrorAction SilentlyContinue
    if ($svc) {
        $protectedHealth += [ordered]@{ name = $svc.Name; status = $svc.Status.ToString(); healthy = ($svc.Status -eq 'Running') }
    }
}

$snapshot = [ordered]@{
    schemaVersion     = 2
    timestampUtc      = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    machineName       = $env:COMPUTERNAME
    osBuild           = [string]$os.BuildNumber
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
        activeSchemeGuid        = if ($activeScheme) { $activeScheme.Guid } else { $null }
        activeSchemeName        = if ($activeScheme) { $activeScheme.Name } else { 'Unknown' }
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
        ramGuardState       = if ($ramGuard) { $ramGuard.State.ToString() } else { 'NotRegistered' }
        helperTasksCount    = $helperTasks.Count
    }
    protectedServices = $protectedHealth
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
