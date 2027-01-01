#Requires -Version 5.1
<#
.SYNOPSIS
    Allowlist-guarded RAM & startup bloat optimizer for Windows Server Mode.
    Preserves RegistryValueKind, quarantines Startup stubs with SHA-256 (never deletes),
    backs up scheduled tasks, fixes PS 5.1 WindowsTerminal detection, and supports -Restore / -DryRun.
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [switch]$DisableStartupBloat,
    [switch]$CloseRunningBloat,
    [switch]$RegisterTask,
    [switch]$IncludeWslShutdown,
    [switch]$Restore,
    [switch]$StartupOnly,
    [ValidateSet('Low', 'Medium', 'Aggressive')][string]$Level,
    [ValidateSet('Safe', 'DedicatedAI')][string]$Profile,
    [switch]$DryRun,
    [switch]$Json,
    [int]$TerminalThresholdMb = 0,
    [string]$ConfigPath,
    [string]$StateDir,
    [string]$LogDir
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$scriptRoot = Split-Path -Parent $PSScriptRoot
Import-Module (Join-Path $scriptRoot 'lib\ServerMode.Core.psm1') -Force -DisableNameChecking

$defaults = Get-ServerModeDefaultPaths -ScriptRoot $scriptRoot
if (-not $StateDir) { $StateDir = $defaults.StateDir }
if (-not $LogDir) { $LogDir = $defaults.LogDir }
$cfg = Import-ServerModeConfig -ConfigPath $ConfigPath -ScriptRoot $scriptRoot
$resolvedLevel = Resolve-ServerModeLevel -Level $Level -Profile $Profile -Config $cfg
$plan = Get-ServerModeLevelPlan -Level $resolvedLevel -Config $cfg
$simOnly = [bool]($DryRun -or $WhatIfPreference)
if ($TerminalThresholdMb -le 0) { $TerminalThresholdMb = [int]$cfg['terminalIdleThresholdMb'] }

if (-not $Restore -and -not $DisableStartupBloat -and -not $CloseRunningBloat -and -not $RegisterTask) {
    $DisableStartupBloat = [bool]$plan['disableStartupBloat']
    $CloseRunningBloat = $true
    if ([bool]$plan['allowWslShutdown']) { $IncludeWslShutdown = $true }
}

if (-not $simOnly -and -not (Test-Path -LiteralPath $LogDir)) {
    New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
}
$logFile = Join-Path $LogDir 'ram-optimizer.log'

function Write-RamLog {
    param([string]$Message)
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $Message"
    if (-not $simOnly) {
        try { Add-Content -Path $logFile -Value $line -Encoding UTF8 -ErrorAction SilentlyContinue } catch {}
    }
    if (-not $Json) {
        Write-Host $line
    }
}

function Get-RamUsageSnapshot {
    $mem = Get-PhysicalMemorySnapshot -Decimals 2
    return [ordered]@{ totalMb = [double]$mem['totalMb']; freeMb = [double]$mem['freeMb']; usedMb = [double]$mem['usedMb'] }
}

function Get-FreeRamMb {
    return (Get-RamUsageSnapshot)['freeMb']
}

function Ensure-WorkingSetTrimApi {
    Ensure-ServerModeNativeApi
}

function Invoke-ProcessWorkingSetTrim {
    param(
        [Parameter(Mandatory = $true)][ValidateSet('Low', 'Medium', 'Aggressive')][string]$TrimLevel,
        [Parameter(Mandatory = $true)][System.Collections.IDictionary]$Config,
        [hashtable]$CommandLineByPid,
        [object[]]$AllWmiProcesses,
        [switch]$DryRunMode
    )
    if ($TrimLevel -eq 'Low') { return 0 }
    $minBytes = if ($TrimLevel -eq 'Aggressive') { 25MB } else { 100MB }
    $trimmed = 0

    $wmiProcs = $AllWmiProcesses
    $cmdMap = $CommandLineByPid
    if ($null -eq $cmdMap) {
        $cmdMap = @{}
        if ($null -eq $wmiProcs) {
            $wmiProcs = @(Get-CimInstance -ClassName Win32_Process -ErrorAction SilentlyContinue)
        }
        foreach ($wp in $wmiProcs) {
            if ($null -eq $wp -or $null -eq $wp.ProcessId) { continue }
            $cmdMap[[int]$wp.ProcessId] = [string]$wp.CommandLine
        }
    }
    $parentByPid = @{}
    if ($null -ne $wmiProcs) {
        foreach ($wp in $wmiProcs) {
            if ($null -eq $wp -or $null -eq $wp.ProcessId) { continue }
            if ($null -ne $wp.ParentProcessId) {
                $parentByPid[[int]$wp.ProcessId] = [int]$wp.ParentProcessId
            }
        }
    }

    if (-not $DryRunMode) { Ensure-WorkingSetTrimApi }
    $allProcs = @(Get-Process -ErrorAction SilentlyContinue)
    foreach ($proc in $allProcs) {
        if ($null -eq $proc) { continue }
        try {
            $procId = $proc.Id
            if ($procId -le 4 -or $procId -eq $PID) { continue }
            if ($proc.WorkingSet64 -lt $minBytes) { continue }
            $procName = [string]$proc.ProcessName
            $cmdLine = if ($cmdMap.ContainsKey($procId)) { [string]$cmdMap[$procId] } else { '' }
            if (Test-ProtectedProcess -ProcessName $procName -CommandLine $cmdLine -Config $Config) { continue }
            if ($procName -ieq 'msedgewebview2' -and $null -ne $wmiProcs -and $parentByPid.ContainsKey($procId)) {
                if (Test-ProtectedWebView2 -ParentProcessId $parentByPid[$procId] -AllProcesses $wmiProcs -Config $Config) { continue }
            }
            if ($DryRunMode) {
                $trimmed++
                continue
            }
            try {
                if ([ServerModeNativeApi]::EmptyWorkingSet($proc.Handle)) {
                    $trimmed++
                }
            } catch {}
        } finally {
            $proc.Dispose()
        }
    }
    return $trimmed
}

function Invoke-StandbyListPurge {
    param([switch]$DryRunMode)
    if ($DryRunMode) { return $false }
    if (-not (Test-ServerModeAdmin)) { return $false }
    try {
        Ensure-WorkingSetTrimApi
        # SystemMemoryListInformation = 80, MemoryPurgeStandbyList = 4 (best-effort; never throws if privilege absent)
        $ptr = [System.Runtime.InteropServices.Marshal]::AllocHGlobal(4)
        try {
            [System.Runtime.InteropServices.Marshal]::WriteInt32($ptr, 4)
            $ntStatus = [ServerModeNativeApi]::NtSetSystemInformation(80, $ptr, 4)
            return ($ntStatus -eq 0)
        } finally {
            [System.Runtime.InteropServices.Marshal]::FreeHGlobal($ptr)
        }
    } catch {
        return $false
    }
}

$baseline = Read-BaselineSnapshot -StateDir $StateDir
$baselineDirty = $false
$changes = 0
$beforeRamUsedMb = 0.0
$afterRamUsedMb = 0.0
$freedRamMb = 0.0
$tasksDisabled = 0
$processesStopped = 0
$workingSetTrimmed = 0
$standbyPurged = $false
$warnings = New-Object 'System.Collections.Generic.List[string]'
$errors = New-Object 'System.Collections.Generic.List[string]'

$runKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run'
$startupDir = Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs\Startup'
$quarantineDir = Join-Path $StateDir 'quarantine\startup'

# --- RESTORE PATH ---
if ($Restore) {
    Write-RamLog '=== Restoring Startup Entries, Quarantined Stubs & Scheduled Tasks ==='

    # 1. Restore HKCU Run entries from schema v2 baseline (or legacy disabled-startup-backup.json)
    $runEntries = if ($baseline['startupRun'] -is [System.Collections.IDictionary]) { $baseline['startupRun'] } else { [ordered]@{} }
    if ($runEntries.Count -eq 0) {
        $legacyBackup = Join-Path $LogDir 'disabled-startup-backup.json'
        if (Test-Path -LiteralPath $legacyBackup) {
            $leg = Read-JsonHashtable -Path $legacyBackup
            if ($leg) {
                foreach ($k in $leg.Keys) {
                    $runEntries[$k] = [ordered]@{ registryPath = $runKey; value = [string]$leg[$k]; valueKind = 'String' }
                }
            }
        }
    }

    foreach ($entryName in @($runEntries.Keys)) {
        $meta = $runEntries[$entryName]
        $regPath = if ($meta -is [System.Collections.IDictionary] -and $meta.Contains('registryPath')) { [string]$meta['registryPath'] } else { $runKey }
        $val = if ($meta -is [System.Collections.IDictionary]) { $meta['value'] } else { [string]$meta }
        $kind = if ($meta -is [System.Collections.IDictionary] -and $meta.Contains('valueKind') -and $meta['valueKind']) { [string]$meta['valueKind'] } else { 'String' }

        if ($simOnly) {
            Write-RamLog "[DryRun] Would restore startup Run entry '$entryName' ($kind)"
            $changes++
            continue
        }
        try {
            if (-not (Test-Path -LiteralPath $regPath)) { New-Item -Path $regPath -Force | Out-Null }
            $existing = Get-ItemProperty -LiteralPath $regPath -Name $entryName -ErrorAction SilentlyContinue
            if ($null -eq $existing) {
                New-ItemProperty -LiteralPath $regPath -Name $entryName -Value $val -PropertyType $kind -Force | Out-Null
                Write-RamLog "Restored HKCU Run: $entryName"
                $changes++
            }
        } catch {
            $warnings.Add("Failed to restore HKCU Run '$entryName': $_")
        }
    }

    # 2. Restore quarantined Startup folder stubs with SHA-256 verification
    foreach ($item in @($baseline['startupQuarantine'])) {
        if ($null -eq $item) { continue }
        $qPath = [string]$item['quarantinePath']
        $origPath = [string]$item['originalPath']
        $expectedHash = [string]$item['sha256']
        if (-not (Test-Path -LiteralPath $qPath)) { continue }
        if ($simOnly) {
            Write-RamLog "[DryRun] Would restore quarantined Startup file '$($item['fileName'])' -> $origPath"
            $changes++
            continue
        }
        try {
            $actualHash = Get-FileSha256Hex -Path $qPath
            if ($expectedHash -and $actualHash -ne $expectedHash) {
                $warnings.Add("SHA-256 mismatch on quarantined file $qPath; restoring anyway with warning.")
            }
            $origDir = Split-Path -Parent $origPath
            if ($origDir -and -not (Test-Path -LiteralPath $origDir)) { New-Item -ItemType Directory -Path $origDir -Force | Out-Null }
            Move-Item -LiteralPath $qPath -Destination $origPath -Force
            Write-RamLog "Restored Startup stub: $($item['fileName'])"
            $changes++
        } catch {
            $warnings.Add("Failed to restore Startup stub '$($item['fileName'])': $_")
        }
    }

    if (-not $StartupOnly) {
        # 3. Restore scheduled tasks disabled by Server Mode
        if ($baseline['scheduledTasks'] -is [System.Collections.IDictionary]) {
            foreach ($tk in @($baseline['scheduledTasks'].Keys)) {
                $tInfo = $baseline['scheduledTasks'][$tk]
                if ([string]$tInfo['originalState'] -eq 'Disabled') { continue }
                if ($simOnly) {
                    Write-RamLog "[DryRun] Would re-enable ScheduledTask: $tk"
                    $changes++
                    continue
                }
                try {
                    Enable-ScheduledTask -TaskPath ([string]$tInfo['taskPath']) -TaskName ([string]$tInfo['taskName']) -ErrorAction Stop | Out-Null
                    Write-RamLog "Re-enabled ScheduledTask: $tk"
                    $changes++
                } catch {
                    $warnings.Add("Could not re-enable task ${tk}: $_")
                }
            }
        }

        # 4. Disable ServerModeRamGuard task cleanly while in NormalDesktop
        $guardTask = Get-ScheduledTask -TaskName 'ServerModeRamGuard' -ErrorAction SilentlyContinue
        if ($guardTask -and $guardTask.State -ne 'Disabled') {
            if ($simOnly) {
                Write-RamLog '[DryRun] Would disable ServerModeRamGuard task'
                $changes++
            } else {
                try {
                    Disable-ScheduledTask -TaskName 'ServerModeRamGuard' -ErrorAction Stop | Out-Null
                    Write-RamLog 'Disabled ServerModeRamGuard task (NormalDesktop mode).'
                    $changes++
                } catch {
                    $warnings.Add("Could not disable ServerModeRamGuard: $_")
                }
            }
        }
    }

    $status = if ($errors.Count -gt 0) { 'Failed' } elseif ($changes -gt 0) { 'Applied' } else { 'Unchanged' }
    $restoreResult = [ordered]@{
        status                = $status
        changes               = $changes
        beforeRamUsedMb       = 0.0
        afterRamUsedMb        = 0.0
        freedRamMb            = 0.0
        ramReclaimedMb        = 0.0
        tasksDisabled         = 0
        processesStopped      = 0
        processesTrimmedCount = 0
        warnings              = @($warnings.ToArray())
        errors                = @($errors.ToArray())
    }
    if ($Json) {
        Write-Output ($restoreResult | ConvertTo-Json -Depth 6)
        return
    }
    return $restoreResult
}

# --- APPLY: DISABLE STARTUP BLOAT & TASKS ---
if ($DisableStartupBloat -and [bool]$plan['disableStartupBloat']) {
    Write-RamLog "=== Disabling Startup Bloat (Level=$resolvedLevel) ==="

    $bloatRunEntries = @($plan['disableStartupRun'])
    if (Test-Path -LiteralPath $runKey) {
        $regKeyObj = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Software\Microsoft\Windows\CurrentVersion\Run', $false)
        try {
            if ($null -ne $regKeyObj) {
                foreach ($entry in $bloatRunEntries) {
                    $val = $regKeyObj.GetValue($entry, $null, [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
                    if ($null -eq $val) { continue }
                    if (Test-ProtectedProcess -ProcessName $entry -CommandLine ([string]$val) -Config $cfg) {
                        $warnings.Add("Skipped protected startup entry: $entry")
                        continue
                    }
                    $kind = $regKeyObj.GetValueKind($entry).ToString()
                    $rec = [ordered]@{ registryPath = $runKey; value = [string]$val; valueKind = $kind }
                    if (Save-BaselineKeyOnce -Baseline $baseline -PathSegments @('startupRun', $entry) -Value $rec) { $baselineDirty = $true }
                    if ($simOnly) {
                        Write-RamLog "[DryRun] Would remove HKCU Run entry '$entry' ($kind)"
                        $changes++
                    } else {
                        Remove-ItemProperty -LiteralPath $runKey -Name $entry -ErrorAction SilentlyContinue
                        Write-RamLog "Disabled HKCU Run: $entry"
                        $changes++
                    }
                }
            }
        } finally {
            if ($null -ne $regKeyObj) { $regKeyObj.Dispose() }
        }
    }

    # Quarantine configured Startup folder stubs (never delete permanently!)
    $quarantineList = New-Object System.Collections.ArrayList
    foreach ($existingQ in @($baseline['startupQuarantine'])) { if ($existingQ) { [void]$quarantineList.Add($existingQ) } }
    foreach ($fileName in @($cfg['extraQuarantineStartupFiles'])) {
        $src = Join-Path $startupDir ([string]$fileName)
        if (-not (Test-Path -LiteralPath $src)) { continue }
        if (Test-ProtectedProcess -ProcessName ([System.IO.Path]::GetFileNameWithoutExtension($fileName)) -CommandLine $src -Config $cfg) {
            $warnings.Add("Skipped protected Startup stub: $fileName")
            continue
        }
        $dst = Join-Path $quarantineDir ([string]$fileName)
        if ($simOnly) {
            Write-RamLog "[DryRun] Would quarantine Startup stub '$fileName' -> $dst"
            $changes++
        } else {
            if (-not (Test-Path -LiteralPath $quarantineDir)) { New-Item -ItemType Directory -Path $quarantineDir -Force | Out-Null }
            $hash = Get-FileSha256Hex -Path $src
            Move-Item -LiteralPath $src -Destination $dst -Force
            $alreadyTracked = @($quarantineList | Where-Object { $_['fileName'] -ieq $fileName }).Count -gt 0
            if (-not $alreadyTracked) {
                [void]$quarantineList.Add([ordered]@{ fileName = [string]$fileName; originalPath = $src; quarantinePath = $dst; sha256 = $hash })
                $baselineDirty = $true
            }
            Write-RamLog "Quarantined Startup stub: $fileName (sha256=$hash)"
            $changes++
        }
    }
    $baseline['startupQuarantine'] = @($quarantineList.ToArray())

    # Disable non-essential scheduled tasks (allowlist checked first; fast Schedule.Service COM avoids ~700ms CDXML load)
    $uniqueTaskPatterns = @($plan['disableTasks'])

    $allTasksList = New-Object 'System.Collections.Generic.List[object]'
    $comTasksOk = $false
    try {
        $sched = New-Object -ComObject 'Schedule.Service'
        $sched.Connect()
        try {
            $folderQueue = New-Object 'System.Collections.Generic.Queue[object]'
            $folderQueue.Enqueue($sched.GetFolder('\'))
            while ($folderQueue.Count -gt 0) {
                $curFolder = $folderQueue.Dequeue()
                $fPath = [string]$curFolder.Path
                if (-not $fPath.EndsWith('\')) { $fPath = "$fPath\" }
                foreach ($t in @($curFolder.GetTasks(1))) {
                    $stStr = switch ([int]$t.State) {
                        1 { 'Disabled' }
                        2 { 'Queued' }
                        3 { 'Ready' }
                        4 { 'Running' }
                        default { 'Unknown' }
                    }
                    $allTasksList.Add([pscustomobject]@{
                        TaskPath = $fPath
                        TaskName = [string]$t.Name
                        State    = $stStr
                    })
                }
                foreach ($sub in @($curFolder.GetFolders(0))) {
                    $folderQueue.Enqueue($sub)
                }
            }
            $comTasksOk = $true
        } finally {
            try { [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($sched) } catch {}
        }
    } catch {
        $comTasksOk = $false
    }
    $allTasks = if ($comTasksOk) { @($allTasksList.ToArray()) } else { @(Get-ScheduledTask -ErrorAction SilentlyContinue) }
    foreach ($pat in $uniqueTaskPatterns) {
        $matched = @($allTasks | Where-Object { $_.TaskName -like $pat -or ("$($_.TaskPath)$($_.TaskName)") -like $pat })
        foreach ($task in $matched) {
            if (Test-ProtectedTask -TaskPath $task.TaskPath -TaskName $task.TaskName -Config $cfg) {
                $warnings.Add("Skipped protected task: $($task.TaskPath)$($task.TaskName)")
                continue
            }
            if ($task.State -eq 'Disabled') { continue }
            $fullKey = "$($task.TaskPath)$($task.TaskName)"
            $tRec = [ordered]@{ taskPath = [string]$task.TaskPath; taskName = [string]$task.TaskName; originalState = [string]$task.State }
            if (Save-BaselineKeyOnce -Baseline $baseline -PathSegments @('scheduledTasks', $fullKey) -Value $tRec) { $baselineDirty = $true }

            if ($simOnly) {
                Write-RamLog "[DryRun] Would disable ScheduledTask: $fullKey"
                $tasksDisabled++
                $changes++
            } else {
                try {
                    Disable-ScheduledTask -TaskPath $task.TaskPath -TaskName $task.TaskName -ErrorAction Stop | Out-Null
                    Write-RamLog "Disabled ScheduledTask: $fullKey"
                    $tasksDisabled++
                    $changes++
                } catch {
                    $warnings.Add("Could not disable task ${fullKey}: $_")
                }
            }
        }
    }
}

# --- APPLY: CLOSE RUNNING BLOAT ---
if ($CloseRunningBloat) {
    Write-RamLog "=== Closing Running Bloat (Level=$resolvedLevel) ==="
    $ramSnapBefore = Get-RamUsageSnapshot
    $freeBefore = $ramSnapBefore['freeMb']
    $beforeRamUsedMb = $ramSnapBefore['usedMb']
    $afterRamUsedMb = $beforeRamUsedMb
    Write-RamLog "Free RAM before: $freeBefore MB (Used: $beforeRamUsedMb MB)"

    $killList = New-Object 'System.Collections.Generic.List[string]'
    foreach ($p in @($plan['killProcesses'])) { $killList.Add([string]$p) }
    if ($resolvedLevel -eq 'Medium' -and [bool]$cfg['closeBrowsersInSafe']) {
        foreach ($b in @('chrome', 'msedge')) { $killList.Add($b) }
    }
    if ($resolvedLevel -eq 'Aggressive' -and [bool]$cfg['closeBrowsersInDedicatedAI']) {
        foreach ($b in @('chrome', 'msedge')) { $killList.Add($b) }
    }
    $uniqueKills = Merge-UniqueStringArray @() $killList.ToArray()

    $allWmiProcs = @(Get-CimInstance -ClassName Win32_Process -ErrorAction SilentlyContinue)
    $commandLineByPid = @{}
    foreach ($wpMeta in $allWmiProcs) {
        if ($null -ne $wpMeta -and $null -ne $wpMeta.ProcessId) {
            $commandLineByPid[[int]$wpMeta.ProcessId] = [string]$wpMeta.CommandLine
        }
    }
    $killedPids = New-Object 'System.Collections.Generic.HashSet[int]'

    foreach ($wp in $allWmiProcs) {
        $procId = [int]$wp.ProcessId
        if ($procId -le 4 -or $procId -eq $PID) { continue }
        $pNameNoExt = ([string]$wp.Name) -replace '\.exe$', ''
        $cmdLine = [string]$wp.CommandLine

        $shouldKill = $false
        foreach ($pat in $uniqueKills) {
            if ($pNameNoExt -like $pat -or ([string]$wp.Name) -like $pat) {
                $shouldKill = $true
                break
            }
        }
        if (-not $shouldKill -and $resolvedLevel -eq 'Aggressive' -and -not [string]::IsNullOrWhiteSpace($cmdLine)) {
            foreach ($rx in @($cfg['dedicatedAIKillCmdLinePatterns'])) {
                if ($rx -and $cmdLine -match [string]$rx) {
                    $shouldKill = $true
                    break
                }
            }
        }
        if (-not $shouldKill) { continue }

        # Strict allowlist check FIRST (process name + command line patterns)
        if (Test-ProtectedProcess -ProcessName $pNameNoExt -CommandLine $cmdLine -Config $cfg) {
            $warnings.Add("Protected allowlist blocked stopping $pNameNoExt (PID $procId)")
            continue
        }
        if ($pNameNoExt -ieq 'msedgewebview2' -and (Test-ProtectedWebView2 -ParentProcessId ([int]$wp.ParentProcessId) -AllProcesses $allWmiProcs -Config $cfg)) {
            continue
        }

        if ($simOnly) {
            Write-RamLog "[DryRun] Would stop process $pNameNoExt (PID $procId)"
            $processesStopped++
            $changes++
        } else {
            try {
                Stop-Process -Id $procId -Force -ErrorAction Stop
                [void]$killedPids.Add($procId)
                $processesStopped++
                $changes++
                Write-RamLog "Closed process: $pNameNoExt (PID $procId)"
            } catch {
                $warnings.Add("Could not stop $pNameNoExt (PID $procId): $_")
            }
        }
    }

    # Optional WSL shutdown
    if ($IncludeWslShutdown) {
        $vmmem = @(Get-Process -Name 'vmmemWSL', 'vmmem' -ErrorAction SilentlyContinue)
        $hasVmmem = ($vmmem.Count -gt 0)
        foreach ($vp in $vmmem) { if ($null -ne $vp) { $vp.Dispose() } }
        if ($hasVmmem) {
            if ($simOnly) {
                Write-RamLog '[DryRun] Would run wsl --shutdown (vmmemWSL detected)'
                $changes++
            } else {
                $prevEap = $ErrorActionPreference
                $ErrorActionPreference = 'Continue'
                try {
                    $null = & wsl --shutdown 2>&1
                    Write-RamLog 'WSL shutdown complete.'
                    $changes++
                } catch {
                    $warnings.Add("wsl --shutdown failed: $_")
                } finally {
                    $ErrorActionPreference = $prevEap
                }
            }
        }
    }

    # Close runaway idle WindowsTerminal instances (PS 5.1 safe)
    $terminals = @(Get-Process -Name 'WindowsTerminal' -ErrorAction SilentlyContinue)
    foreach ($term in $terminals) {
        if ($null -eq $term) { continue }
        try {
            if (Test-IdleRunawayTerminal -TerminalPid $term.Id -PrivateMemoryBytes $term.PrivateMemorySize64 -ThresholdMb $TerminalThresholdMb -AllProcesses $allWmiProcs) {
                if ($simOnly) {
                    Write-RamLog "[DryRun] Would close idle runaway WindowsTerminal PID=$($term.Id)"
                    $processesStopped++
                    $changes++
                } else {
                    try {
                        Stop-Process -Id $term.Id -Force -ErrorAction Stop
                        $processesStopped++
                        $changes++
                        Write-RamLog "Closed idle runaway WindowsTerminal PID=$($term.Id) (PM=$([math]::Round($term.PrivateMemorySize64 / 1MB, 1)) MB)"
                    } catch {
                        $warnings.Add("Could not close WindowsTerminal PID=$($term.Id): $_")
                    }
                }
            }
        } finally {
            $term.Dispose()
        }
    }

    # Working-set RAM trim (Medium/Aggressive) & best-effort standby memory reclaim (Aggressive)
    if ([bool]$plan['trimWorkingSet']) {
        $workingSetTrimmed = Invoke-ProcessWorkingSetTrim -TrimLevel $resolvedLevel -Config $cfg -CommandLineByPid $commandLineByPid -AllWmiProcesses $allWmiProcs -DryRunMode:$simOnly
        if ($workingSetTrimmed -gt 0) {
            Write-RamLog "$(if ($simOnly) { '[DryRun] Would trim' } else { 'Trimmed' }) working set on $workingSetTrimmed non-protected process(es) (Level=$resolvedLevel)."
            $changes += $workingSetTrimmed
        }
    }
    if ([bool]$plan['standbyPurge']) {
        $activeInference = @(Get-Process -Name 'oflo-engine', 'oflo-rpc', 'oflo-verifyd' -ErrorAction SilentlyContinue)
        if ($activeInference.Count -gt 0) {
            Write-RamLog 'Skipping standby list purge while oflo-engine/oflo-rpc/oflo-verifyd is active to protect warmed mmap GGUF pages.'
        } else {
            $standbyPurged = Invoke-StandbyListPurge -DryRunMode:$simOnly
            if ($standbyPurged) {
                Write-RamLog 'Purged standby memory list (Aggressive mode).'
                $changes++
            } elseif ($simOnly) {
                Write-RamLog '[DryRun] Would attempt best-effort standby memory list reclaim (Aggressive mode).'
            }
        }
    }

    if (-not $simOnly) {
        Start-Sleep -Seconds 2
        $ramSnapAfter = Get-RamUsageSnapshot
        $freeAfter = $ramSnapAfter['freeMb']
        $afterRamUsedMb = $ramSnapAfter['usedMb']
        $freedRamMb = [math]::Round($beforeRamUsedMb - $afterRamUsedMb, 2)
        Write-RamLog "Free RAM after: $freeAfter MB (Used: $afterRamUsedMb MB, reclaimed: $freedRamMb MB, closed: $processesStopped, trimmed: $workingSetTrimmed)"
    }
}

# --- REGISTER CANONICAL LOGON RAM GUARD ---
if ($RegisterTask) {
    $taskName = 'ServerModeRamGuard'
    $scriptPath = Join-Path $PSScriptRoot 'ram-optimizer.ps1'
    $argParts = New-Object 'System.Collections.Generic.List[string]'
    foreach ($a in @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-WindowStyle', 'Hidden', '-File', "`"$scriptPath`"", '-CloseRunningBloat', '-Level', $resolvedLevel, '-StateDir', "`"$StateDir`"")) {
        $argParts.Add($a)
    }
    if ([bool]$plan['disableStartupBloat']) { $argParts.Add('-DisableStartupBloat') }
    if ($IncludeWslShutdown) { $argParts.Add('-IncludeWslShutdown') }
    if ($ConfigPath) {
        $argParts.Add('-ConfigPath')
        $argParts.Add("`"$ConfigPath`"")
    }
    $argLine = ($argParts.ToArray()) -join ' '

    if ($simOnly) {
        Write-RamLog "[DryRun] Would register logon task '$taskName' (delay $($cfg['ramGuardDelaySec'])s)"
        $changes++
    } else {
        $action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument $argLine
        $trigger = New-ScheduledTaskTrigger -AtLogOn
        $trigger.Delay = "PT$([int]$cfg['ramGuardDelaySec'])S"
        $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable
        $runLevel = if (Test-ServerModeAdmin) { 'Highest' } else { 'Limited' }
        $principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel $runLevel
        Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Description 'JStack Server Mode RAM Optimizer (logon cleanup)' -Force | Out-Null
        Write-RamLog "Registered canonical logon task: $taskName (RunLevel=$runLevel)"
        $changes++
    }
}

if ($baselineDirty -and -not $simOnly) {
    Write-BaselineSnapshot -StateDir $StateDir -Baseline $baseline
}

$totalTrimmed = $processesStopped + $workingSetTrimmed
$status = if ($errors.Count -gt 0) { 'Failed' } elseif ($changes -gt 0) { 'Applied' } else { 'Unchanged' }
$finalResult = [ordered]@{
    status                = $status
    level                 = $resolvedLevel
    changes               = $changes
    beforeRamUsedMb       = $beforeRamUsedMb
    afterRamUsedMb        = $afterRamUsedMb
    freedRamMb            = $freedRamMb
    ramReclaimedMb        = $freedRamMb
    tasksDisabled         = $tasksDisabled
    processesStopped      = $processesStopped
    workingSetTrimmed     = $workingSetTrimmed
    standbyPurged         = $standbyPurged
    trimmedProcessCount   = $totalTrimmed
    processesTrimmedCount = $totalTrimmed
    warnings              = @($warnings.ToArray())
    errors                = @($errors.ToArray())
}
if ($Json) {
    Write-Output ($finalResult | ConvertTo-Json -Depth 6)
    return
}
return $finalResult
