#Requires -Version 5.1
<#
.SYNOPSIS
    DedicatedAI boot-tier kernel & memory optimizer:
    - Disables MMAgent MemoryCompression / ApplicationLaunchPrefetching / ApplicationPreLaunch
    - Grants SeLockMemoryPrivilege to target user SID via built-in secedit
    - Disables VBS / HVCI (Memory Integrity) via DeviceGuard registry keys
    - Opt-in bcdedit hypervisorlaunchtype off (guarded by BitLocker safety check)
    100% reversible via -Restore (requires 1 reboot for kernel/memory changes).
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [switch]$Apply,
    [switch]$Restore,
    [switch]$VerifyLive,
    [switch]$DryRun,
    [string]$TargetUserSid,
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

$dgPath = 'HKLM:\SYSTEM\CurrentControlSet\Control\DeviceGuard'
$hvciPath = 'HKLM:\SYSTEM\CurrentControlSet\Control\DeviceGuard\Scenarios\HypervisorEnforcedCodeIntegrity'

function Get-KernelLiveCheck {
    $vbsStatus = $null
    $secServices = @()
    try {
        $dg = Get-CimInstance -ClassName Win32_DeviceGuard -Namespace 'root\Microsoft\Windows\DeviceGuard' -ErrorAction Stop
        $vbsStatus = [int]$dg.VirtualizationBasedSecurityStatus
        if ($dg.SecurityServicesRunning) { $secServices = @($dg.SecurityServicesRunning) }
    } catch {}

    $memComp = $null
    $appPrefetch = $null
    $appPreLaunch = $null
    try {
        $mm = Get-MMAgent -ErrorAction Stop
        $memComp = [bool]$mm.MemoryCompression
        $appPrefetch = [bool]$mm.ApplicationLaunchPrefetching
        $appPreLaunch = [bool]$mm.ApplicationPreLaunch
    } catch {}

    $hasLockPriv = $false
    try {
        $privOut = (& whoami /priv 2>&1) -join "`n"
        $hasLockPriv = ($privOut -match 'SeLockMemoryPrivilege')
    } catch {}

    return [ordered]@{
        vbsStatus                    = $vbsStatus
        hvciRunning                  = ($secServices -contains 2)
        disableHypervisorLaunch      = [bool]$cfg['disableHypervisorLaunch']
        memoryCompression            = $memComp
        applicationLaunchPrefetching = $appPrefetch
        applicationPreLaunch         = $appPreLaunch
        hasLockMemoryPrivilege       = $hasLockPriv
    }
}

if ($VerifyLive) {
    return Get-KernelLiveCheck
}

if (-not $Apply -and -not $Restore) {
    return [ordered]@{ status = 'NoOp'; changes = 0; rebootRequired = $false; rebootReasons = @(); warnings = @(); errors = @() }
}
if (-not $isAdmin -and -not $simOnly) {
    return [ordered]@{ status = 'Failed'; changes = 0; rebootRequired = $false; rebootReasons = @(); warnings = @(); errors = @('Administrator privileges required for kernel-memory-tune.ps1.') }
}

if ([string]::IsNullOrWhiteSpace($TargetUserSid)) {
    $TargetUserSid = ([Security.Principal.WindowsIdentity]::GetCurrent()).User.Value
}

function Read-RegValueState {
    param([string]$Path, [string]$Name)
    if (-not (Test-Path -LiteralPath $Path)) { return [ordered]@{ existed = $false; value = $null } }
    $p = Get-ItemProperty -LiteralPath $Path -Name $Name -ErrorAction SilentlyContinue
    if ($null -eq $p) { return [ordered]@{ existed = $false; value = $null } }
    return [ordered]@{ existed = $true; value = $p.$Name }
}

function Restore-RegValueState {
    param([string]$Path, [string]$Name, [System.Collections.IDictionary]$Orig)
    if ($null -eq $Orig) { return }
    if ([bool]$Orig['existed']) {
        if (-not (Test-Path -LiteralPath $Path)) { New-Item -Path $Path -Force | Out-Null }
        Set-ItemProperty -LiteralPath $Path -Name $Name -Value ([int]$Orig['value']) -Type DWord -Force
    } elseif (Test-Path -LiteralPath $Path) {
        Remove-ItemProperty -LiteralPath $Path -Name $Name -ErrorAction SilentlyContinue
    }
}

function Invoke-NativeQuiet {
    param([string]$Exe, [string[]]$Arguments)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $out = & $Exe @Arguments 2>&1
        return [pscustomobject]@{ ExitCode = $LASTEXITCODE; Output = (($out | ForEach-Object { [string]$_ }) -join "`n") }
    } finally {
        $ErrorActionPreference = $prev
    }
}

function Invoke-SecEditLockPages {
    param([string]$Sid, [ValidateSet('Add', 'Remove')][string]$Mode)
    $tmpDir = Join-Path $env:TEMP "server-mode-sec-$PID-$([Guid]::NewGuid().ToString('N').Substring(0,6))"
    New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null
    try {
        $expInf = Join-Path $tmpDir 'export.inf'
        $modInf = Join-Path $tmpDir 'apply.inf'
        $sdb = Join-Path $tmpDir 'temp.sdb'
        $log = Join-Path $tmpDir 'secedit.log'
        $rExp = Invoke-NativeQuiet -Exe 'secedit' -Arguments @('/export', '/cfg', $expInf, '/areas', 'USER_RIGHTS', '/quiet')
        if ($rExp.ExitCode -ne 0 -or -not (Test-Path -LiteralPath $expInf)) {
            throw "secedit /export failed (exit $($rExp.ExitCode))"
        }
        $raw = [System.IO.File]::ReadAllText($expInf, [System.Text.Encoding]::Unicode)
        $merged = Merge-SecEditPrivilegeLine -InfContent $raw -PrivilegeName 'SeLockMemoryPrivilege' -Sid $Sid -Mode $Mode
        if (-not $merged.Changed) { return $false }
        [System.IO.File]::WriteAllText($modInf, $merged.Content, [System.Text.Encoding]::Unicode)
        $rCfg = Invoke-NativeQuiet -Exe 'secedit' -Arguments @('/configure', '/db', $sdb, '/cfg', $modInf, '/areas', 'USER_RIGHTS', '/log', $log, '/quiet')
        if ($rCfg.ExitCode -ne 0) {
            throw "secedit /configure failed (exit $($rCfg.ExitCode))"
        }
        return $true
    } finally {
        Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

function Test-BitLockerActive {
    try {
        $r = Invoke-NativeQuiet -Exe 'manage-bde' -Arguments @('-status')
        return ($r.Output -match 'Protection On')
    } catch {
        return $false
    }
}

$baseline = Read-BaselineSnapshot -StateDir $StateDir
$baselineDirty = $false
$changes = 0
$rebootRequired = $false
$rebootReasons = @()
$warnings = @()
$errors = @()

if ($Apply) {
    # 1. MMAgent: disable MemoryCompression, ApplicationLaunchPrefetching, ApplicationPreLaunch
    try {
        $mm = Get-MMAgent -ErrorAction Stop
        $sysMainWasRunning = ($baseline['services'] -is [System.Collections.IDictionary] -and $baseline['services'].Contains('SysMain') -and [bool]$baseline['services']['SysMain']['wasRunning'])
        $origMm = [ordered]@{
            memoryCompression            = [bool]($mm.MemoryCompression -or $sysMainWasRunning)
            applicationLaunchPrefetching = [bool]($mm.ApplicationLaunchPrefetching -or $sysMainWasRunning)
            applicationPreLaunch         = [bool]($mm.ApplicationPreLaunch -or $sysMainWasRunning)
        }
        $mmBaselineWasNew = Save-BaselineKeyOnce -Baseline $baseline -PathSegments @('kernelMemory', 'mmAgent') -Value $origMm
        if ($mmBaselineWasNew) { $baselineDirty = $true }
        $alreadyOff = (-not $mm.MemoryCompression) -and (-not $mm.ApplicationLaunchPrefetching) -and (-not $mm.ApplicationPreLaunch)
        if (-not $alreadyOff -or ($sysMainWasRunning -and $mmBaselineWasNew)) {
            if ($simOnly) {
                Write-Host '[DryRun] Would disable MMAgent MemoryCompression, ApplicationLaunchPrefetching, ApplicationPreLaunch' -ForegroundColor Cyan
                $changes++
                $rebootRequired = $true
                $rebootReasons += 'MMAgent MemoryCompression disabled'
            } else {
                Disable-MMAgent -MemoryCompression -ApplicationLaunchPrefetching -ApplicationPreLaunch -ErrorAction SilentlyContinue
                $changes++
                $rebootRequired = $true
                $rebootReasons += 'MMAgent MemoryCompression disabled'
            }
        }
    } catch {
        $errors += "MMAgent tuning failed: $_"
    }

    # 2. SeLockMemoryPrivilege for target user SID
    try {
        $liveBeforePriv = Get-KernelLiveCheck
        if ($liveBeforePriv.hasLockMemoryPrivilege) {
            # Already active in live token; idempotent no-op
        } elseif ($simOnly) {
            Write-Host "[DryRun] Would ensure SeLockMemoryPrivilege is granted to $TargetUserSid" -ForegroundColor Cyan
            $changes++
        } else {
            $grantedNow = Invoke-SecEditLockPages -Sid $TargetUserSid -Mode Add
            if ($grantedNow) {
                $existingSids = @()
                if ($baseline['kernelMemory'] -is [System.Collections.IDictionary] -and $baseline['kernelMemory'].Contains('seLockMemoryAddedSids')) {
                    $existingSids = @($baseline['kernelMemory']['seLockMemoryAddedSids'])
                }
                if ($existingSids -notcontains $TargetUserSid) {
                    $baseline['kernelMemory']['seLockMemoryAddedSids'] = @($existingSids + $TargetUserSid)
                    $baselineDirty = $true
                }
                $changes++
                $rebootRequired = $true
                $rebootReasons += 'SeLockMemoryPrivilege granted'
            }
        }
    } catch {
        $errors += "SeLockMemoryPrivilege grant failed: $_"
    }

    # 3. VBS / HVCI (Core Isolation - Memory Integrity) via DeviceGuard registry keys
    try {
        $origEnableVbs = Read-RegValueState -Path $dgPath -Name 'EnableVirtualizationBasedSecurity'
        $origHvci = Read-RegValueState -Path $hvciPath -Name 'Enabled'
        $origWasEnabledBy = Read-RegValueState -Path $hvciPath -Name 'WasEnabledBy'
        $origVbs = [ordered]@{
            enableVbs    = $origEnableVbs
            hvciEnabled  = $origHvci
            wasEnabledBy = $origWasEnabledBy
        }
        if (Save-BaselineKeyOnce -Baseline $baseline -PathSegments @('kernelMemory', 'vbsHvci') -Value $origVbs) { $baselineDirty = $true }

        $live = Get-KernelLiveCheck
        $regAlreadyZero = ($origEnableVbs.existed -and [int]$origEnableVbs.value -eq 0) -and ($origHvci.existed -and [int]$origHvci.value -eq 0)
        $needsVbsWrite = (-not $regAlreadyZero) -or ([bool]$live.hvciRunning) -or ([bool]$cfg['disableHypervisorLaunch'] -and $live.vbsStatus -ne 0)
        if ($needsVbsWrite) {
            if ($simOnly) {
                Write-Host '[DryRun] Would set DeviceGuard EnableVirtualizationBasedSecurity=0 and HVCI Enabled=0' -ForegroundColor Cyan
                $changes++
                $rebootRequired = $true
                $rebootReasons += 'VBS/HVCI disabled'
            } else {
                if (-not (Test-Path -LiteralPath $dgPath)) { New-Item -Path $dgPath -Force | Out-Null }
                if (-not (Test-Path -LiteralPath $hvciPath)) { New-Item -Path $hvciPath -Force | Out-Null }
                Set-ItemProperty -LiteralPath $dgPath -Name 'EnableVirtualizationBasedSecurity' -Value 0 -Type DWord -Force
                Set-ItemProperty -LiteralPath $hvciPath -Name 'Enabled' -Value 0 -Type DWord -Force
                $changes++
                $rebootRequired = $true
                $rebootReasons += 'VBS/HVCI disabled'
            }
        }

        # Opt-in bcdedit hypervisorlaunchtype off (default false to preserve WSL2; BitLocker guarded)
        if ([bool]$cfg['disableHypervisorLaunch']) {
            if (Test-BitLockerActive) {
                $warnings += 'Skipped bcdedit hypervisorlaunchtype change because BitLocker protection is active.'
            } else {
                $bcdRes = Invoke-NativeQuiet -Exe 'bcdedit' -Arguments @('/enum', '{current}')
                $origHyper = if ($bcdRes.Output -match 'hypervisorlaunchtype\s+(\S+)') { $Matches[1] } else { 'Auto' }
                if (Save-BaselineKeyOnce -Baseline $baseline -PathSegments @('kernelMemory', 'hypervisorLaunchType') -Value $origHyper) { $baselineDirty = $true }
                if ($origHyper -ine 'off') {
                    if ($simOnly) {
                        Write-Host '[DryRun] Would run bcdedit /set hypervisorlaunchtype off' -ForegroundColor Cyan
                        $changes++
                        $rebootRequired = $true
                        $rebootReasons += 'hypervisorlaunchtype=off'
                    } else {
                        $bSet = Invoke-NativeQuiet -Exe 'bcdedit' -Arguments @('/set', 'hypervisorlaunchtype', 'off')
                        if ($bSet.ExitCode -eq 0) {
                            $changes++
                            $rebootRequired = $true
                            $rebootReasons += 'hypervisorlaunchtype=off'
                        } else {
                            $warnings += "bcdedit /set hypervisorlaunchtype off returned exit $($bSet.ExitCode)"
                        }
                    }
                }
            }
        }
    } catch {
        $errors += "VBS/HVCI tuning failed: $_"
    }
}

if ($Restore) {
    $km = $baseline['kernelMemory']
    if ($km -is [System.Collections.IDictionary]) {
        if ($km.Contains('mmAgent') -and $km['mmAgent'] -is [System.Collections.IDictionary]) {
            $om = $km['mmAgent']
            if ($simOnly) {
                Write-Host '[DryRun] Would restore MMAgent MemoryCompression/Prefetch flags from baseline' -ForegroundColor Cyan
                $changes++
                $rebootRequired = $true
            } else {
                try {
                    if ([bool]$om['memoryCompression']) { Enable-MMAgent -MemoryCompression -ErrorAction Stop }
                    if ([bool]$om['applicationLaunchPrefetching']) { Enable-MMAgent -ApplicationLaunchPrefetching -ErrorAction Stop }
                    if ([bool]$om['applicationPreLaunch']) { Enable-MMAgent -ApplicationPreLaunch -ErrorAction Stop }
                    $changes++
                    $rebootRequired = $true
                    $rebootReasons += 'MMAgent restored'
                } catch {
                    $errors += "MMAgent restore failed: $_"
                }
            }
        }

        if ($km.Contains('seLockMemoryAddedSids')) {
            foreach ($sid in @($km['seLockMemoryAddedSids'])) {
                if ($simOnly) {
                    Write-Host "[DryRun] Would revoke SeLockMemoryPrivilege from $sid" -ForegroundColor Cyan
                    $changes++
                    $rebootRequired = $true
                } else {
                    try {
                        if (Invoke-SecEditLockPages -Sid ([string]$sid) -Mode Remove) {
                            $changes++
                            $rebootRequired = $true
                            $rebootReasons += 'SeLockMemoryPrivilege revoked'
                        }
                    } catch {
                        $errors += "SeLockMemoryPrivilege revoke failed: $_"
                    }
                }
            }
        }

        if ($km.Contains('vbsHvci') -and $km['vbsHvci'] -is [System.Collections.IDictionary]) {
            $ov = $km['vbsHvci']
            if ($simOnly) {
                Write-Host '[DryRun] Would restore DeviceGuard/HVCI registry values from baseline' -ForegroundColor Cyan
                $changes++
                $rebootRequired = $true
            } else {
                try {
                    Restore-RegValueState -Path $dgPath -Name 'EnableVirtualizationBasedSecurity' -Orig $ov['enableVbs']
                    Restore-RegValueState -Path $hvciPath -Name 'Enabled' -Orig $ov['hvciEnabled']
                    Restore-RegValueState -Path $hvciPath -Name 'WasEnabledBy' -Orig $ov['wasEnabledBy']
                    $changes++
                    $rebootRequired = $true
                    $rebootReasons += 'VBS/HVCI restored'
                } catch {
                    $errors += "VBS/HVCI restore failed: $_"
                }
            }
        }

        if ($km.Contains('hypervisorLaunchType') -and $km['hypervisorLaunchType']) {
            $origH = [string]$km['hypervisorLaunchType']
            if ($simOnly) {
                Write-Host "[DryRun] Would run bcdedit /set hypervisorlaunchtype $origH" -ForegroundColor Cyan
                $changes++
                $rebootRequired = $true
            } else {
                $bRest = Invoke-NativeQuiet -Exe 'bcdedit' -Arguments @('/set', 'hypervisorlaunchtype', $origH)
                if ($bRest.ExitCode -eq 0) { $changes++; $rebootRequired = $true; $rebootReasons += "hypervisorlaunchtype=$origH" }
            }
        }
    }
}

if ($baselineDirty -and -not $simOnly) {
    Write-BaselineSnapshot -StateDir $StateDir -Baseline $baseline
}

$status = if ($errors.Count -gt 0) { 'Failed' } elseif ($changes -gt 0 -and $rebootRequired) { 'AppliedRebootRequired' } elseif ($changes -gt 0) { 'Applied' } else { 'Unchanged' }
return [ordered]@{
    status         = $status
    changes        = $changes
    rebootRequired = $rebootRequired
    rebootReasons  = $rebootReasons
    warnings       = $warnings
    errors         = $errors
}
