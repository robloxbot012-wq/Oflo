[CmdletBinding()]
param(
    [string]$TaskName = "LocalAideQwen4NightlyLoRA",
    [string]$StartTime = "00:30",
    [string]$WindowEnd = "05:50",
    [string]$ScriptPath = "A:\qwen4-lora\run-training.ps1"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $ScriptPath)) {
    throw "Training script not found at $ScriptPath"
}

# Disable & unregister broken legacy WSL task LocalAidesNightly if present
$legacyTasks = @("LocalAidesNightly")
foreach ($legacyName in $legacyTasks) {
    $legacy = Get-ScheduledTask -TaskName $legacyName -ErrorAction SilentlyContinue
    if ($legacy) {
        try {
            Disable-ScheduledTask -TaskName $legacyName -ErrorAction SilentlyContinue | Out-Null
            Unregister-ScheduledTask -TaskName $legacyName -Confirm:$false -ErrorAction Stop
            Write-Output "Removed broken legacy scheduled task '$legacyName'."
        } catch {
            Write-Output "Disabled legacy scheduled task '$legacyName' (unregister note: $($_.Exception.Message))."
        }
    }
}

$action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$ScriptPath`" -WindowEnd `"$WindowEnd`"" `
    -WorkingDirectory "A:\qwen4-lora"

$trigger = New-ScheduledTaskTrigger -Daily -At $StartTime

$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Hours 5 -Minutes 25) `
    -MultipleInstances IgnoreNew

$userId = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$principal = New-ScheduledTaskPrincipal -UserId $userId -LogonType Interactive -RunLevel Limited

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $action `
    -Trigger $trigger `
    -Settings $settings `
    -Principal $principal `
    -Description "Nightly Qwen4-35B-A3B QLoRA training and evaluation pipeline for Local-Aide ($StartTime-$WindowEnd nightly window)." `
    -Force | Out-Null

$task = Get-ScheduledTask -TaskName $TaskName
$info = Get-ScheduledTaskInfo -TaskName $TaskName
Write-Output ("Registered task '{0}' | State={1} | StartTime={2} | WindowEnd={3} | NextRunTime={4}" -f $task.TaskName, $task.State, $StartTime, $WindowEnd, $info.NextRunTime)
