#Requires -Version 5.1
<#
.SYNOPSIS
    Installs or removes the Admin-ACL'd Server Mode Tray Helper in C:\ProgramData\LocalAideServerMode\
    and 5 argument-free action-pinned Scheduled Tasks under \LocalAideServerMode\ for zero-UAC toggling
    from LocalAideMonitor's single system tray icon.
#>
[CmdletBinding()]
param(
    [string]$SourceRoot,
    [string]$InstallRoot = 'C:\ProgramData\LocalAideServerMode',
    [string]$ConfigPath,
    [string]$TargetUser,
    [string]$TargetUserSid,
    [switch]$Uninstall,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if (-not $SourceRoot) { $SourceRoot = Split-Path -Parent $PSScriptRoot }
Import-Module (Join-Path $SourceRoot 'lib\ServerMode.Core.psm1') -Force -DisableNameChecking

$taskFolder = '\LocalAideServerMode\'
$taskNames = @(
    'Apply-Low',
    'Apply-Medium',
    'Apply-Aggressive',
    'Apply-ClusterAppliance',
    'Apply-Safe',
    'Apply-DedicatedAI',
    'Restore-Live',
    'Restore-Full',
    'Reconcile',
    'Sweep-Processes'
)

if (-not (Test-ServerModeAdmin) -and -not $DryRun) {
    return [ordered]@{ status = 'Failed'; summary = 'Administrator privileges required to install tray helper.'; errors = @('Not Administrator') }
}

if ($Uninstall) {
    $errors = @()
    foreach ($tn in $taskNames) {
        if ($DryRun) {
            Write-Host "[DryRun] Would unregister task $taskFolder$tn" -ForegroundColor Cyan
        } else {
            Unregister-ScheduledTask -TaskPath $taskFolder -TaskName $tn -Confirm:$false -ErrorAction SilentlyContinue
        }
    }
    if (-not $DryRun) {
        try {
            $schedCom = New-Object -ComObject 'Schedule.Service'
            $schedCom.Connect()
            $rootFolder = $schedCom.GetFolder('\')
            $rootFolder.DeleteFolder('LocalAideServerMode', 0)
        } catch {}
    }

    # Clean C:\ProgramData\LocalAideServerMode (guard against accidental root deletion)
    $cleanRoot = if ($InstallRoot) { $InstallRoot.Trim().TrimEnd('\') } else { '' }
    $isSafeRoot = ($cleanRoot -match '^[A-Za-z]:\\.+\\LocalAideServerMode$')
    if ($isSafeRoot -and (Test-Path -LiteralPath $cleanRoot)) {
        if ($DryRun) {
            Write-Host "[DryRun] Would remove helper directory $cleanRoot" -ForegroundColor Cyan
        } else {
            try {
                Remove-Item -LiteralPath $cleanRoot -Recurse -Force -ErrorAction Stop
            } catch {
                $errors += "Failed to remove ${cleanRoot}: $($_.Exception.Message)"
            }
        }
    }

    $status = if ($errors.Count -gt 0) { 'Failed' } else { 'Applied' }
    return [ordered]@{ status = $status; summary = "Removed \LocalAideServerMode\* Scheduled Tasks and cleaned $cleanRoot."; errors = $errors }
}

$curIdentity = [Security.Principal.WindowsIdentity]::GetCurrent()
if ([string]::IsNullOrWhiteSpace($TargetUser)) {
    $TargetUser = $curIdentity.Name
}
if ([string]::IsNullOrWhiteSpace($TargetUserSid)) {
    if ($TargetUser -ieq $curIdentity.Name) {
        $TargetUserSid = $curIdentity.User.Value
    } else {
        $nt = New-Object System.Security.Principal.NTAccount($TargetUser)
        $TargetUserSid = $nt.Translate([System.Security.Principal.SecurityIdentifier]).Value
    }
}

$binDir = Join-Path $InstallRoot 'bin'
$cfgDir = Join-Path $InstallRoot 'config'
$stateDir = Join-Path $InstallRoot 'state'
$destConfig = Join-Path $cfgDir 'server-mode.local.json'

function Set-HardenedAcl {
    param([string]$Path, [bool]$AllowUserExecute)
    $acl = New-Object System.Security.AccessControl.DirectorySecurity
    $acl.SetAccessRuleProtection($true, $false)
    $inherit = [System.Security.AccessControl.InheritanceFlags]'ContainerInherit, ObjectInherit'
    $prop = [System.Security.AccessControl.PropagationFlags]::None
    $allow = [System.Security.AccessControl.AccessControlType]::Allow

    $acl.AddAccessRule((New-Object System.Security.AccessControl.FileSystemAccessRule('NT AUTHORITY\SYSTEM', 'FullControl', $inherit, $prop, $allow)))
    $acl.AddAccessRule((New-Object System.Security.AccessControl.FileSystemAccessRule('BUILTIN\Administrators', 'FullControl', $inherit, $prop, $allow)))
    $userRights = if ($AllowUserExecute) { 'ReadAndExecute' } else { 'Read' }
    $acl.AddAccessRule((New-Object System.Security.AccessControl.FileSystemAccessRule('BUILTIN\Users', $userRights, $inherit, $prop, $allow)))
    Set-Acl -LiteralPath $Path -AclObject $acl
}

if ($DryRun) {
    Write-Host "[DryRun] Would deploy scripts -> $binDir (Admin-ACL), config -> $destConfig, and register 5 tasks under $taskFolder for $TargetUser ($TargetUserSid)" -ForegroundColor Cyan
    return [ordered]@{ status = 'Applied'; summary = "[DryRun] Would install tray helper at $InstallRoot"; errors = @() }
}

foreach ($d in @($InstallRoot, $binDir, (Join-Path $binDir 'lib'), (Join-Path $binDir 'scripts'), $cfgDir, $stateDir)) {
    if (-not (Test-Path -LiteralPath $d)) { New-Item -ItemType Directory -Path $d -Force | Out-Null }
}

# Deploy verified toolkit scripts into Admin-ACL'd bin/ (non-recursive in lib/ and scripts/ to prevent nested duplicates)
Copy-Item -LiteralPath (Join-Path $SourceRoot 'server-mode.ps1') -Destination (Join-Path $binDir 'server-mode.ps1') -Force
Copy-Item -LiteralPath (Join-Path $SourceRoot 'restore-server-mode.ps1') -Destination (Join-Path $binDir 'restore-server-mode.ps1') -Force
Copy-Item -LiteralPath (Join-Path $SourceRoot 'setup-server-mode.ps1') -Destination (Join-Path $binDir 'setup-server-mode.ps1') -Force
Get-ChildItem -LiteralPath (Join-Path $SourceRoot 'lib') -File -ErrorAction SilentlyContinue | ForEach-Object {
    Copy-Item -LiteralPath $_.FullName -Destination (Join-Path (Join-Path $binDir 'lib') $_.Name) -Force
}
Get-ChildItem -LiteralPath (Join-Path $SourceRoot 'scripts') -File -ErrorAction SilentlyContinue | ForEach-Object {
    Copy-Item -LiteralPath $_.FullName -Destination (Join-Path (Join-Path $binDir 'scripts') $_.Name) -Force
}

# Copy local config if supplied or present in SourceRoot
$srcConfig = if ($ConfigPath -and (Test-Path -LiteralPath $ConfigPath)) {
    $ConfigPath
} elseif (Test-Path -LiteralPath (Join-Path $SourceRoot 'server-mode.local.json')) {
    Join-Path $SourceRoot 'server-mode.local.json'
} else {
    $null
}
if ($srcConfig) {
    Copy-Item -LiteralPath $srcConfig -Destination $destConfig -Force
}

Set-HardenedAcl -Path $binDir -AllowUserExecute $true
Set-HardenedAcl -Path $cfgDir -AllowUserExecute $false
Set-HardenedAcl -Path $stateDir -AllowUserExecute $false

$pinnedCtl = Join-Path $binDir 'server-mode.ps1'
$cfgArg = if (Test-Path -LiteralPath $destConfig) { " -ConfigPath `"$destConfig`"" } else { '' }
$baseArgs = "-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$pinnedCtl`" -StateDir `"$stateDir`" -TargetUserSid `"$TargetUserSid`"$cfgArg"

$taskSpecs = @(
    @{ Name = 'Apply-Low';              Args = "$baseArgs -Action Apply -Level Low";        Logon = $false },
    @{ Name = 'Apply-Medium';           Args = "$baseArgs -Action Apply -Level Medium";     Logon = $false },
    @{ Name = 'Apply-Aggressive';       Args = "$baseArgs -Action Apply -Level Aggressive"; Logon = $false },
    @{ Name = 'Apply-ClusterAppliance'; Args = "$baseArgs -Action Apply -Level Aggressive -ClusterAppliance"; Logon = $false },
    @{ Name = 'Apply-Safe';             Args = "$baseArgs -Action Apply -Level Medium";     Logon = $false },
    @{ Name = 'Apply-DedicatedAI';      Args = "$baseArgs -Action Apply -Level Aggressive"; Logon = $false },
    @{ Name = 'Restore-Live';           Args = "$baseArgs -Action Restore -Scope All";      Logon = $false },
    @{ Name = 'Restore-Full';           Args = "$baseArgs -Action Restore -Scope All -RevertBootTier"; Logon = $false },
    @{ Name = 'Reconcile';              Args = "$baseArgs -Action Reconcile";               Logon = $true  },
    @{ Name = 'Sweep-Processes';        Args = "$baseArgs -Action SweepProcesses -ClusterAppliance"; Logon = $false }
)

$principal = New-ScheduledTaskPrincipal -UserId $TargetUser -LogonType Interactive -RunLevel Highest
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Minutes 5) -MultipleInstances IgnoreNew

foreach ($spec in $taskSpecs) {
    $action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument $spec.Args
    if ($spec.Logon) {
        $trigger = New-ScheduledTaskTrigger -AtLogOn -User $TargetUser
        $trigger.Delay = 'PT10S'
        Register-ScheduledTask -TaskPath $taskFolder -TaskName $spec.Name -Action $action -Trigger $trigger -Principal $principal -Settings $settings -Description "JStack Server Mode pinned verb: $($spec.Name)" -Force | Out-Null
    } else {
        Register-ScheduledTask -TaskPath $taskFolder -TaskName $spec.Name -Action $action -Principal $principal -Settings $settings -Description "JStack Server Mode pinned verb: $($spec.Name)" -Force | Out-Null
    }
}

# Grant Read + Execute (GRGX) on the 5 pinned tasks strictly to TargetUserSid so un-elevated LocalAideMonitor can call schtasks /Run with zero UAC prompt
$schedCom = New-Object -ComObject 'Schedule.Service'
$schedCom.Connect()
$folderObj = $schedCom.GetFolder('\LocalAideServerMode')
$ace = "(A;;GRGX;;;$TargetUserSid)"
foreach ($spec in $taskSpecs) {
    $regTask = $folderObj.GetTask($spec.Name)
    $sddl = $regTask.GetSecurityDescriptor(0xF)
    if ($sddl -notmatch [regex]::Escape($ace)) {
        if ($sddl -match 'D:([A-Z]*)') {
            $newSddl = $sddl -replace '(D:[A-Z]*)', "`$1$ace"
            $regTask.SetSecurityDescriptor($newSddl, 0)
        }
    }
}

return [ordered]@{
    status  = 'Applied'
    summary = "Installed Admin-ACL tray helper at $InstallRoot and registered $($taskSpecs.Count) pinned tasks under $taskFolder for $TargetUser ($TargetUserSid)."
    errors  = @()
}
