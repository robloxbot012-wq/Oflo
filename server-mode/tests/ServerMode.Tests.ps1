#Requires -Version 5.1
<#
.SYNOPSIS
    Zero-dependency deterministic PowerShell 5.1+ test suite for JStack/server-mode.
    Covers AST syntax validation, active powercfg parsing, hex AC index parsing,
    nvidia-smi XML parsing, allowlist & CmdLine protection, write-once baseline immutability,
    secedit privilege merge, PS 5.1 scalar WindowsTerminal edge cases, Startup quarantine SHA-256,
    8-state boot-ID reconciliation, and DryRun zero-mutation guarantees.
#>
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
Import-Module (Join-Path $repoRoot 'lib\ServerMode.Core.psm1') -Force -DisableNameChecking

$script:Passed = 0
$script:Failed = 0

function Assert-True {
    param([bool]$Condition, [string]$Message)
    if ($Condition) {
        $script:Passed++
        Write-Host "  [PASS] $Message" -ForegroundColor Green
    } else {
        $script:Failed++
        Write-Host "  [FAIL] $Message" -ForegroundColor Red
    }
}

function Assert-Equal {
    param($Actual, $Expected, [string]$Message)
    $ok = ($Actual -eq $Expected)
    if (-not $ok) { $Message = "$Message (expected='$Expected', actual='$Actual')" }
    Assert-True -Condition $ok -Message $Message
}

Write-Host '=== 1. AST Syntax Parse Check (All .ps1 / .psm1) ===' -ForegroundColor Cyan
$allScripts = Get-ChildItem -LiteralPath $repoRoot -Recurse -File | Where-Object { $_.Extension -in @('.ps1', '.psm1') }
foreach ($f in $allScripts) {
    $tokens = $null
    $parseErrors = $null
    $null = [System.Management.Automation.Language.Parser]::ParseFile($f.FullName, [ref]$tokens, [ref]$parseErrors)
    Assert-Equal -Actual $parseErrors.Count -Expected 0 -Message "AST parse clean: $($f.Name)"
}

Write-Host '=== 2. Pure PowerCfg Active Plan & Hex Parsing ===' -ForegroundColor Cyan
$sampleList = @"
Existing Power Schemes (* Active)
-----------------------------------
Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced) *
Power Scheme GUID: 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c  (High performance)
"@
$p1 = Parse-PowerCfgActiveGuid -PowerCfgText $sampleList
Assert-Equal -Actual $p1.Guid -Expected '381b4222-f694-41f0-9685-ff5bb260df2e' -Message 'Parse-PowerCfgActiveGuid parses * marker GUID from /list'
Assert-Equal -Actual $p1.Name -Expected 'Balanced' -Message 'Parse-PowerCfgActiveGuid parses plan name'

$sampleActive = 'Power Scheme GUID: e9a42b02-d5df-448d-aa00-03f14749eb61  (Ultimate Performance)'
$p2 = Parse-PowerCfgActiveGuid -PowerCfgText $sampleActive
Assert-Equal -Actual $p2.Guid -Expected 'e9a42b02-d5df-448d-aa00-03f14749eb61' -Message 'Parse-PowerCfgActiveGuid parses /getactivescheme'

$hexZero = "    Current AC Power Setting Index: 0x00000000`r`n    Current DC Power Setting Index: 0x00000384"
$hex900 = "    Current AC Power Setting Index: 0x00000384"
Assert-Equal -Actual (Parse-PowerCfgAcIndex $hexZero) -Expected 0 -Message 'Parse-PowerCfgAcIndex decodes 0x00000000 -> 0'
Assert-Equal -Actual (Parse-PowerCfgAcIndex $hex900) -Expected 900 -Message 'Parse-PowerCfgAcIndex decodes 0x00000384 -> 900'

Write-Host '=== 3. Nvidia-SMI XML Compute + Graphics Client Parser ===' -ForegroundColor Cyan
$sampleXml = @"
<nvidia_smi_log>
  <gpu id="00000000:01:00.0">
    <product_name>NVIDIA RTX PRO 4000 Blackwell</product_name>
    <fb_memory_usage><total>24467 MiB</total><used>22425 MiB</used><free>1591 MiB</free></fb_memory_usage>
    <utilization><gpu_util>91 %</gpu_util></utilization>
    <temperature><gpu_temp>48 C</gpu_temp></temperature>
    <gpu_power_readings><power_draw>138.15 W</power_draw><current_power_limit>145.00 W</current_power_limit></gpu_power_readings>
    <clocks><graphics_clock>2400 MHz</graphics_clock><mem_clock>14001 MHz</mem_clock></clocks>
    <clocks_event_reasons><clocks_event_reason_gpu_idle>Not Active</clocks_event_reason_gpu_idle><clocks_event_reason_sw_power_cap>Active</clocks_event_reason_sw_power_cap></clocks_event_reasons>
    <processes>
      <process_info><pid>11048</pid><type>C</type><process_name>C:\llama-server.exe</process_name><used_memory>21800 MiB</used_memory></process_info>
      <process_info><pid>2460</pid><type>C+G</type><process_name>C:\NVIDIA Overlay.exe</process_name><used_memory>220 MiB</used_memory></process_info>
    </processes>
  </gpu>
</nvidia_smi_log>
"@
$parsedGpus = @(Parse-NvidiaSmiXml -XmlText $sampleXml)
Assert-Equal -Actual $parsedGpus.Count -Expected 1 -Message 'Parse-NvidiaSmiXml extracts GPU entry'
Assert-Equal -Actual $parsedGpus[0]['vramFreeMb'] -Expected 1591 -Message 'Parse-NvidiaSmiXml parses free VRAM MiB'
Assert-Equal -Actual $parsedGpus[0]['clients'].Count -Expected 2 -Message 'Parse-NvidiaSmiXml parses both C and C+G clients'
Assert-Equal -Actual $parsedGpus[0]['eventReasons'] -Expected 'clocks_event_reason_sw_power_cap' -Message 'Parse-NvidiaSmiXml parses active clocks_event_reasons'

Write-Host '=== 4. Allowlist, CommandLine Protection & Boundary Validation ===' -ForegroundColor Cyan
$cfg = Get-DefaultServerModeConfig
Assert-True -Condition (Test-ProtectedProcess -ProcessName 'oflo-engine' -CommandLine '' -Config $cfg) -Message 'Protects oflo-engine process'
Assert-True -Condition (Test-ProtectedProcess -ProcessName 'oflo-rpc' -CommandLine '' -Config $cfg) -Message 'Protects oflo-rpc process'
Assert-True -Condition (-not (Test-ProtectedProcess -ProcessName 'node' -CommandLine '"C:\Program Files\Adobe\Adobe Creative Cloud Experience\libs\node.exe" main.js' -Config $cfg)) -Message 'Does NOT falsely protect Adobe Creative Cloud node.exe'
Assert-True -Condition (Test-ProtectedService -ServiceName 'sshd' -Config $cfg) -Message 'Protects sshd service'
Assert-True -Condition (Test-ProtectedService -ServiceName 'WireGuardTunnel$iphone' -Config $cfg) -Message 'Protects WireGuard* wildcard service'
Assert-True -Condition (-not (Test-ProtectedService -ServiceName 'SaladBowl' -Config $cfg)) -Message 'Allows targeting SaladBowl service'
Assert-True -Condition (-not (Test-ValidDefenderPath 'C:\')) -Message 'Rejects bare drive root C:\ Defender exclusion'
Assert-True -Condition (-not (Test-ValidDefenderPath 'C:\Windows\System32')) -Message 'Rejects C:\Windows Defender exclusion'
Assert-True -Condition (Test-ValidDefenderPath 'D:\ai-models\training') -Message 'Accepts targeted AI folder Defender exclusion'
Assert-True -Condition (-not (Test-ValidDefenderProcess 'C:\Program Files\nodejs\node.exe')) -Message 'Rejects generic interpreter node.exe Defender exclusion'
Assert-True -Condition (Test-ValidDefenderProcess 'C:\Oflo\rust\bin\oflo-engine.exe') -Message 'Accepts targeted oflo-engine.exe Defender exclusion'

# Core Oflo & inference protected processes
foreach ($coreProc in @('Oflo', 'oflo-engine', 'oflo-rpc', 'jstack-router', 'oflo-mcp', 'oflo-verifyd')) {
    Assert-True -Condition (Test-ProtectedProcess -ProcessName $coreProc -CommandLine '' -Config $cfg) -Message "CoreProtectedProcesses protects $coreProc"
}

# Parent-PID WebView2 protection check
$mockProcs = @(
    [pscustomobject]@{ ProcessId = 100; ParentProcessId = 4; Name = 'Oflo.exe'; CommandLine = '' },
    [pscustomobject]@{ ProcessId = 200; ParentProcessId = 4; Name = 'Widgets.exe'; CommandLine = '' }
)
Assert-True -Condition (Test-ProtectedWebView2 -ParentProcessId 100 -AllProcesses $mockProcs -Config $cfg) -Message 'Protects msedgewebview2 owned by protected parent'
Assert-True -Condition (-not (Test-ProtectedWebView2 -ParentProcessId 200 -AllProcesses $mockProcs -Config $cfg)) -Message 'Allows targeting msedgewebview2 owned by bloat parent'

Write-Host '=== 5. PS 5.1 Scalar/Array Idle WindowsTerminal Edge Cases ===' -ForegroundColor Cyan
$wtIdleSingleShell = @(
    [pscustomobject]@{ ProcessId = 500; ParentProcessId = 1; Name = 'WindowsTerminal.exe' },
    [pscustomobject]@{ ProcessId = 501; ParentProcessId = 500; Name = 'powershell.exe' }
)
$wtBusyGrandchild = @(
    [pscustomobject]@{ ProcessId = 600; ParentProcessId = 1; Name = 'WindowsTerminal.exe' },
    [pscustomobject]@{ ProcessId = 601; ParentProcessId = 600; Name = 'powershell.exe' },
    [pscustomobject]@{ ProcessId = 602; ParentProcessId = 601; Name = 'python.exe' }
)
Assert-True -Condition (Test-IdleRunawayTerminal -TerminalPid 500 -PrivateMemoryBytes (600MB) -ThresholdMb 500 -AllProcesses $wtIdleSingleShell) -Message 'Detects runaway idle WindowsTerminal with 1 idle shell child'
Assert-True -Condition (-not (Test-IdleRunawayTerminal -TerminalPid 600 -PrivateMemoryBytes (600MB) -ThresholdMb 500 -AllProcesses $wtBusyGrandchild)) -Message 'Preserves WindowsTerminal with active grandchild job'

Write-Host '=== 6. SecEdit Privilege Merge (Add / Idempotent / Remove) ===' -ForegroundColor Cyan
$sampleInf = "[Unicode]`r`nUnicode=yes`r`n[Privilege Rights]`r`nSeDebugPrivilege = *S-1-5-32-544"
$mAdd = Merge-SecEditPrivilegeLine -InfContent $sampleInf -PrivilegeName 'SeLockMemoryPrivilege' -Sid 'S-1-5-21-1234' -Mode Add
Assert-True -Condition ($mAdd.Changed -and $mAdd.Content -match 'SeLockMemoryPrivilege = \*S-1-5-21-1234') -Message 'Adds SeLockMemoryPrivilege cleanly when absent'
$mAdd2 = Merge-SecEditPrivilegeLine -InfContent $mAdd.Content -PrivilegeName 'SeLockMemoryPrivilege' -Sid 'S-1-5-21-1234' -Mode Add
Assert-True -Condition (-not $mAdd2.Changed) -Message 'Idempotent add does not duplicate SID'
$mRem = Merge-SecEditPrivilegeLine -InfContent $mAdd.Content -PrivilegeName 'SeLockMemoryPrivilege' -Sid 'S-1-5-21-1234' -Mode Remove
Assert-True -Condition ($mRem.Changed -and $mRem.Content -notmatch 'SeLockMemoryPrivilege') -Message 'Removes added SID cleanly on Restore'

Write-Host '=== 7. Write-Once Baseline Immutability & Boot-ID Reconciliation ===' -ForegroundColor Cyan
$tmpState = Join-Path $env:TEMP "server-mode-test-$PID"
if (Test-Path -LiteralPath $tmpState) { Remove-Item -LiteralPath $tmpState -Recurse -Force }
try {
    $base = Read-BaselineSnapshot -StateDir $tmpState
    $firstInsert = Save-BaselineKeyOnce -Baseline $base -PathSegments @('power', 'originalSchemeGuid') -Value 'orig-guid-111'
    $secondInsert = Save-BaselineKeyOnce -Baseline $base -PathSegments @('power', 'originalSchemeGuid') -Value 'mutated-guid-999'
    Assert-True -Condition $firstInsert -Message 'First baseline write succeeds'
    Assert-True -Condition (-not $secondInsert) -Message 'Second baseline write refuses to overwrite original key'
    Assert-Equal -Actual $base['power']['originalSchemeGuid'] -Expected 'orig-guid-111' -Message 'Original pre-Server-Mode baseline preserved byte-for-byte'

    Write-BaselineSnapshot -StateDir $tmpState -Baseline $base
    $hashBefore = Get-FileSha256Hex -Path (Get-BaselineSnapshotPath -StateDir $tmpState)
    $reloaded = Read-BaselineSnapshot -StateDir $tmpState
    $null = Save-BaselineKeyOnce -Baseline $reloaded -PathSegments @('power', 'originalSchemeGuid') -Value 'another-guid'
    Write-BaselineSnapshot -StateDir $tmpState -Baseline $reloaded
    $hashAfter = Get-FileSha256Hex -Path (Get-BaselineSnapshotPath -StateDir $tmpState)
    Assert-Equal -Actual $hashAfter -Expected $hashBefore -Message 'Baseline snapshot SHA-256 invariant across idempotent re-writes'

    # Boot-ID reconciliation transitions (reboot-safe invariant: ANY reboot cleanly resets to desktop)
    $activeMediumState = New-DefaultServerModeState -CurrentBootIdUtc '2026-12-18T01:00:00Z'
    $activeMediumState['phase'] = 'ServerModeMedium'
    $activeMediumState['enabled'] = $true
    $activeMediumState['activeLevel'] = 'medium'
    $activeMediumState['activeProfile'] = 'Safe'
    $activeMediumState['stoppedServices'] = @('SysMain', 'WSearch')
    $activeMediumState['stoppedServiceCount'] = 2

    $sameBootMedium = Resolve-ReconciledState -State $activeMediumState -CurrentBootIdUtc '2026-12-18T01:00:00Z'
    Assert-Equal -Actual $sameBootMedium['phase'] -Expected 'ServerModeMedium' -Message 'Same BootId keeps ServerModeMedium active'
    Assert-Equal -Actual $sameBootMedium['activeLevel'] -Expected 'medium' -Message 'Same BootId preserves activeLevel=medium'

    $postRebootMedium = Resolve-ReconciledState -State $activeMediumState -CurrentBootIdUtc '2026-12-18T02:00:00Z'
    Assert-Equal -Actual $postRebootMedium['phase'] -Expected 'NormalDesktop' -Message 'New BootId auto-reconciles active ServerModeMedium to NormalDesktop'
    Assert-Equal -Actual $postRebootMedium['enabled'] -Expected $false -Message 'New BootId marks enabled=false'
    Assert-Equal -Actual $postRebootMedium['activeLevel'] -Expected 'desktop' -Message 'New BootId resets activeLevel=desktop'
    Assert-Equal -Actual $postRebootMedium['rebootSafe'] -Expected $true -Message 'Reconciled state guarantees rebootSafe=true'
    Assert-Equal -Actual (@($postRebootMedium['stoppedServices']).Count) -Expected 0 -Message 'New BootId clears runtime stoppedServices list'

    $activeAggState = New-DefaultServerModeState -CurrentBootIdUtc '2026-12-18T01:00:00Z'
    $activeAggState['phase'] = 'ServerModeAggressive'
    $activeAggState['enabled'] = $true
    $activeAggState['activeLevel'] = 'aggressive'
    $activeAggState['activeProfile'] = 'DedicatedAI'
    $postRebootAgg = Resolve-ReconciledState -State $activeAggState -CurrentBootIdUtc '2026-12-18T03:00:00Z'
    Assert-Equal -Actual $postRebootAgg['phase'] -Expected 'NormalDesktop' -Message 'New BootId auto-reconciles Aggressive to NormalDesktop'
    Assert-Equal -Actual $postRebootAgg['enabled'] -Expected $false -Message 'New BootId marks Aggressive enabled=false'
    Assert-Equal -Actual $postRebootAgg['activeLevel'] -Expected 'desktop' -Message 'New BootId resets Aggressive activeLevel=desktop'

    # Legacy RebootPending state also cleanly resets on boot change
    $pendingState = New-DefaultServerModeState -CurrentBootIdUtc '2026-12-18T01:00:00Z'
    $pendingState['phase'] = 'ServerModeDedicatedAI_RebootPending'
    $pendingState['enabled'] = $true
    $pendingState['activeProfile'] = 'DedicatedAI'
    $pendingState['bootTierApplied'] = $true
    $pendingState['rebootPending'] = $true
    $postRebootLegacy = Resolve-ReconciledState -State $pendingState -CurrentBootIdUtc '2026-12-18T02:00:00Z'
    Assert-Equal -Actual $postRebootLegacy['phase'] -Expected 'NormalDesktop' -Message 'New BootId resets legacy RebootPending cleanly to NormalDesktop'
    Assert-Equal -Actual $postRebootLegacy['enabled'] -Expected $false -Message 'New BootId marks legacy RebootPending enabled=false'
    Assert-Equal -Actual $postRebootLegacy['activeLevel'] -Expected 'desktop' -Message 'New BootId resets legacy RebootPending activeLevel=desktop'

    # DryRun zero-mutation & 3-tier metrics payload test on controller
    $dryStateDir = Join-Path $tmpState 'dry'
    $dryCfgPath = Join-Path $tmpState 'server-mode.json'
    Write-AtomicJson -Path $dryCfgPath -Object ([ordered]@{ allowThisHost = $true })
    $requiredMetricKeys = @(
        'activeLevel', 'rebootSafe', 'ramReclaimedMb', 'ramTotalMb', 'ramFreeMb',
        'cpuDeltaPct', 'trimmedProcessCount', 'stoppedServiceCount',
        'gpuVramTotalMb', 'gpuVramFreeMb', 'gpuTempC', 'gpuUtilPct',
        'beforeRamUsedMb', 'afterRamUsedMb', 'gpuVramFreedMb',
        'processesTrimmedCount', 'servicesSuspendedCount', 'activePowerPlan'
    )
    foreach ($lvl in @('Low', 'Medium', 'Aggressive')) {
        $dryResFile = Join-Path $tmpState "dry-op-$lvl.json"
        $null = & (Join-Path $repoRoot 'server-mode.ps1') -Action Apply -Level $lvl -DryRun -ConfigPath $dryCfgPath -StateDir $dryStateDir -ResultFile $dryResFile -Json 2>&1
        Assert-True -Condition (-not (Test-Path -LiteralPath (Join-Path $dryStateDir 'server-mode-state.json'))) -Message "DryRun ($lvl) creates zero persistent state files"
        Assert-True -Condition (-not (Test-Path -LiteralPath (Join-Path $dryStateDir 'baseline-snapshot.json'))) -Message "DryRun ($lvl) creates zero baseline snapshot files"
        $dryResObj = Read-JsonHashtable -Path $dryResFile
        Assert-True -Condition ($null -ne $dryResObj -and $dryResObj.Contains('metrics') -and $dryResObj.Contains('reclaimed')) -Message "DryRun ($lvl) emits metrics and reclaimed blocks"
        Assert-Equal -Actual $dryResObj['activeLevel'] -Expected ($lvl.ToLowerInvariant()) -Message "DryRun ($lvl) sets activeLevel=$($lvl.ToLowerInvariant())"
        Assert-Equal -Actual $dryResObj['rebootSafe'] -Expected $true -Message "DryRun ($lvl) sets rebootSafe=true"
        Assert-Equal -Actual $dryResObj['rebootPending'] -Expected $false -Message "DryRun ($lvl) sets rebootPending=false"
        foreach ($mKey in $requiredMetricKeys) {
            Assert-True -Condition ($dryResObj['reclaimed'].Contains($mKey) -and $dryResObj.Contains($mKey)) -Message "DryRun ($lvl) payload contains '$mKey'"
        }
        if ($lvl -eq 'Low') {
            Assert-Equal -Actual ([int]$dryResObj['stoppedServiceCount']) -Expected 0 -Message 'Low tier stops ZERO services'
        }
    }

    Write-Host '=== 7b. 3-Tier Plan Resolution, Alias Mapping & Reboot-Safety Invariants ===' -ForegroundColor Cyan
    Assert-Equal -Actual (Resolve-ServerModeLevel -Config $cfg) -Expected 'Medium' -Message 'Default level is Medium'
    Assert-Equal -Actual (Resolve-ServerModeLevel -Profile 'Safe' -Config $cfg) -Expected 'Medium' -Message 'Alias Safe maps to Medium'
    Assert-Equal -Actual (Resolve-ServerModeLevel -Profile 'DedicatedAI' -Config $cfg) -Expected 'Aggressive' -Message 'Alias DedicatedAI maps to Aggressive'
    Assert-Equal -Actual (Resolve-ServerModeLevel -Level 'Low' -Profile 'DedicatedAI' -Config $cfg) -Expected 'Low' -Message 'Explicit -Level overrides -Profile alias'

    $planLow = Get-ServerModeLevelPlan -Level 'Low' -Config $cfg
    $planMed = Get-ServerModeLevelPlan -Level 'Medium' -Config $cfg
    $planAgg = Get-ServerModeLevelPlan -Level 'Aggressive' -Config $cfg

    Assert-Equal -Actual (@($planLow['stopServices']).Count) -Expected 0 -Message 'Low plan has 0 stopped services'
    Assert-Equal -Actual ([bool]$planLow['trimWorkingSet']) -Expected $false -Message 'Low plan does not trim working sets'
    Assert-True -Condition (@($planLow['killProcesses']) -contains 'Widgets' -and @($planLow['killProcesses']) -contains 'GameBar' -and @($planLow['killProcesses']) -contains 'PhoneExperienceHost' -and @($planLow['killProcesses']) -contains 'CrossDeviceResume') -Message 'Low plan targets exact idle consumer widgets'
    Assert-True -Condition (@($cfg['firewallPorts']) -contains 11434 -and @($cfg['firewallPorts']) -contains 11435 -and @($cfg['firewallPorts']) -contains 11437) -Message 'Default firewallPorts includes 11434, 11435, 11437'

    Assert-True -Condition (@($planMed['killProcesses']) -contains 'Widgets' -and @($planMed['killProcesses']) -contains 'OneDrive' -and @($planMed['killProcesses']) -contains 'Discord' -and @($planMed['killProcesses']) -contains 'Spotify' -and @($planMed['killProcesses']) -contains 'Steam' -and @($planMed['killProcesses']) -contains 'Teams') -Message 'Medium plan includes Low + background apps'
    Assert-True -Condition (@($planMed['stopServices']) -contains 'SysMain' -and @($planMed['stopServices']) -contains 'WSearch' -and @($planMed['stopServices']) -contains 'DiagTrack' -and @($planMed['stopServices']) -contains 'Spooler' -and @($planMed['stopServices']) -contains 'MapsBroker' -and @($planMed['stopServices']) -contains 'lfsvc' -and @($planMed['stopServices']) -contains 'WSAIFabricSvc') -Message 'Medium plan includes exact safe runtime services'
    Assert-Equal -Actual ([bool]$planMed['trimWorkingSet']) -Expected $true -Message 'Medium plan enables standard working-set trim'

    Assert-True -Condition (@($planAgg['killProcesses']) -contains 'OneDrive' -and @($planAgg['killProcesses']) -contains 'SaladBowl' -and @($planAgg['killProcesses']) -contains 'EpicGamesLauncher' -and @($planAgg['killProcesses']) -contains 'Battle.net' -and @($planAgg['killProcesses']) -contains 'Dropbox' -and @($planAgg['killProcesses']) -contains 'GoogleDriveFS' -and @($planAgg['killProcesses']) -contains 'vmmem') -Message 'Aggressive plan includes Medium + expanded user/vendor kills'
    Assert-True -Condition (@($planAgg['stopServices']) -contains 'SysMain' -and @($planAgg['stopServices']) -contains 'NvContainerLocalSystem' -and @($planAgg['stopServices']) -contains 'FvSvc' -and @($planAgg['stopServices']) -contains 'WerSvc' -and @($planAgg['stopServices']) -contains 'PcaSvc' -and @($planAgg['stopServices']) -contains 'XboxGipSvc') -Message 'Aggressive plan includes Medium + expanded runtime services'
    Assert-Equal -Actual ([bool]$planAgg['standbyPurge']) -Expected $true -Message 'Aggressive plan enables best-effort standby memory reclaim'

    # Full Protected Process Allowlist check (never killed even in Aggressive)
    $requiredProtected = @(
        'explorer', 'dwm', 'csrss', 'wininit', 'winlogon', 'lsass', 'services', 'smss',
        'svchost', 'sihost', 'ShellExperienceHost', 'StartMenuExperienceHost', 'TextInputHost',
        'RuntimeBroker', 'sshd', 'wireguard', 'Oflo', 'oflo-engine', 'oflo-rpc', 'oflo-mcp',
        'oflo-verifyd', 'jstack-router', 'jstack-fast'
    )
    foreach ($pp in $requiredProtected) {
        Assert-True -Condition (Test-ProtectedProcess -ProcessName $pp -CommandLine '' -Config $cfg) -Message "Protected allowlist includes $pp"
    }
    Assert-True -Condition (Test-ProtectedProcess -ProcessName 'python' -CommandLine 'python train_sft.py --lora' -Config $cfg) -Message 'Protected allowlist protects python running training'
    Assert-True -Condition (-not (Test-ProtectedProcess -ProcessName 'python' -CommandLine 'python idle_helper.py' -Config $cfg)) -Message 'Does not block non-training python helper'

    # Source-level reboot-safety invariant checks
    $svcTunerSrc = [System.IO.File]::ReadAllText((Join-Path $repoRoot 'scripts\service-tuner.ps1'), [System.Text.Encoding]::UTF8)
    Assert-True -Condition ($svcTunerSrc -notmatch 'Set-Service\b') -Message 'service-tuner.ps1 NEVER calls Set-Service'
    Assert-True -Condition ($svcTunerSrc -notmatch 'StartupType\b') -Message 'service-tuner.ps1 NEVER modifies StartupType'
    Assert-True -Condition ($svcTunerSrc -notmatch "-Name\s+'Start'\s+-Value\s+4") -Message 'service-tuner.ps1 NEVER sets Start=4'
    Assert-True -Condition ($svcTunerSrc -match 'Stop-Service\b' -and $svcTunerSrc -match 'Start-Service\b') -Message 'service-tuner.ps1 uses runtime Stop-Service / Start-Service only'

    $ctrlSrc = [System.IO.File]::ReadAllText((Join-Path $repoRoot 'server-mode.ps1'), [System.Text.Encoding]::UTF8)
    Assert-True -Condition ($ctrlSrc -notmatch 'bcdedit\s+/set\s+hypervisorlaunchtype\s+off') -Message 'server-mode.ps1 NEVER runs bcdedit /set hypervisorlaunchtype off'
    Assert-True -Condition ($ctrlSrc -notmatch 'kernel-memory-tune\.ps1[^`r`n]*-Apply') -Message 'server-mode.ps1 does NOT invoke kernel-memory-tune.ps1 -Apply on default tiers'
    Assert-Equal -Actual ([bool]$cfg['disableHypervisorLaunch']) -Expected $false -Message 'Default config keeps disableHypervisorLaunch=false'

    # GPU multi-metric CSV parser check
    $gpuCsvParsed = Parse-NvidiaSmiGpuMetricsCsv -CsvOutput "24564, 21000, 3564, 42, 18`r`n"
    Assert-Equal -Actual $gpuCsvParsed['gpuVramTotalMb'] -Expected 24564 -Message 'Parse-NvidiaSmiGpuMetricsCsv parses total VRAM'
    Assert-Equal -Actual $gpuCsvParsed['gpuVramFreeMb'] -Expected 21000 -Message 'Parse-NvidiaSmiGpuMetricsCsv parses free VRAM'
    Assert-Equal -Actual $gpuCsvParsed['gpuTempC'] -Expected 42 -Message 'Parse-NvidiaSmiGpuMetricsCsv parses tempC'
    Assert-Equal -Actual $gpuCsvParsed['gpuUtilPct'] -Expected 18 -Message 'Parse-NvidiaSmiGpuMetricsCsv parses utilPct'

    Write-Host '=== 8. Generalization, Oflo Host Authorization & Real Metrics Delta ===' -ForegroundColor Cyan
    Assert-True -Condition ($cfg['dedicatedAIKillProcesses'] -notcontains 'Taskmgr') -Message 'Taskmgr removed from dedicatedAIKillProcesses kill list'
    Assert-True -Condition (-not $cfg.Contains('allowThisHost')) -Message 'Default config does not hardcode allowThisHost=false'
    Assert-Equal -Actual (@($cfg['allowedHostnames']).Count) -Expected 0 -Message 'Default config has empty allowedHostnames (no personal hostname)'

    # Oflo role-based authorization
    $ofloHostCfg = Join-Path $tmpState 'oflo-host.json'
    $ofloClientCfg = Join-Path $tmpState 'oflo-client.json'
    $ofloStandaloneCfg = Join-Path $tmpState 'oflo-standalone.json'
    Write-AtomicJson -Path $ofloHostCfg -Object ([ordered]@{ role = 'Host' })
    Write-AtomicJson -Path $ofloClientCfg -Object ([ordered]@{ role = 'Client' })
    Write-AtomicJson -Path $ofloStandaloneCfg -Object ([ordered]@{ role = 'Standalone' })

    Assert-True -Condition (Test-ServerModeHostAllowed -ComputerName 'ANY-GPU-BOX' -Config $cfg -OfloConfigPath $ofloHostCfg) -Message 'Oflo role=Host authorizes Server Mode on any machine name'
    Assert-True -Condition (-not (Test-ServerModeHostAllowed -ComputerName 'ANY-WORKSTATION' -Config $cfg -OfloConfigPath $ofloClientCfg)) -Message 'Oflo role=Client blocks Server Mode by default'
    Assert-True -Condition (-not (Test-ServerModeHostAllowed -ComputerName 'ANY-SINGLE-PC' -Config $cfg -OfloConfigPath $ofloStandaloneCfg)) -Message 'Oflo role=Standalone blocks Server Mode unless explicitly allowed'

    $explicitAllowCfg = Import-ServerModeConfig -ConfigPath $dryCfgPath
    Assert-True -Condition (Test-ServerModeHostAllowed -ComputerName 'ANY-SINGLE-PC' -Config $explicitAllowCfg -OfloConfigPath $ofloStandaloneCfg) -Message 'server-mode.json allowThisHost:true authorizes Server Mode cleanly'
    Assert-True -Condition (-not (ConvertTo-ConfigBool 'false')) -Message 'ConvertTo-ConfigBool treats string false as false'
    Assert-True -Condition (ConvertTo-ConfigBool 'true') -Message 'ConvertTo-ConfigBool treats string true as true'
    $falseAllowPath = Join-Path $tmpState 'server-mode-false-string.json'
    Write-AtomicJson -Path $falseAllowPath -Object ([ordered]@{ allowThisHost = 'false' })
    $falseAllowCfg = Import-ServerModeConfig -ConfigPath $falseAllowPath
    Assert-True -Condition (-not [bool]$falseAllowCfg['allowThisHost']) -Message 'Import-ServerModeConfig parses allowThisHost string false as false'
    Assert-True -Condition (-not (Test-ServerModeHostAllowed -ComputerName 'ANY-SINGLE-PC' -Config $falseAllowCfg -OfloConfigPath $ofloStandaloneCfg)) -Message 'allowThisHost string false does not authorize Server Mode'
    $bomCfgPath = Join-Path $tmpState 'oflo-host-bom.json'
    $bomBytes = [byte[]](0xEF, 0xBB, 0xBF) + [System.Text.Encoding]::UTF8.GetBytes('{"role":"Host"}')
    [System.IO.File]::WriteAllBytes($bomCfgPath, $bomBytes)
    Assert-True -Condition (Test-ServerModeHostAllowed -ComputerName 'ANY-GPU-BOX' -Config $cfg -OfloConfigPath $bomCfgPath) -Message 'UTF-8 BOM oflo-config.json still authorizes Host role'
    Assert-True -Condition (Test-ServerModeHostAllowed -ComputerName 'ANY-WORKSTATION' -Config $cfg -ForceHost -OfloConfigPath $ofloClientCfg) -Message 'Host safety guard honors explicit -ForceHost opt-in'

    # Metrics delta & nvidia-smi VRAM parser
    Assert-Equal -Actual (Parse-NvidiaSmiVramUsedMb -CsvOutput "1024`r`n512`r`n") -Expected 1536 -Message 'Parse-NvidiaSmiVramUsedMb sums multi-GPU CSV MiB output'
    Assert-True -Condition ($null -eq (Parse-NvidiaSmiVramUsedMb -CsvOutput '')) -Message 'Parse-NvidiaSmiVramUsedMb returns null on empty output'

    $mockBefore = [ordered]@{ ramUsedMb = 14200.5; cpuPct = 28.4; gpuVramUsedMb = 2400.0; activePowerPlan = 'Balanced' }
    $mockAfter  = [ordered]@{ ramUsedMb = 11050.0; cpuPct = 11.2; gpuVramUsedMb = 1950.0; activePowerPlan = 'JStack Server Mode' }
    $delta = New-ServerModeMetricsDelta -Before $mockBefore -After $mockAfter -ProcessesTrimmedCount 7 -ServicesSuspendedCount 9
    Assert-Equal -Actual $delta['beforeRamUsedMb'] -Expected 14200.5 -Message 'Metrics delta records beforeRamUsedMb'
    Assert-Equal -Actual $delta['afterRamUsedMb'] -Expected 11050.0 -Message 'Metrics delta records afterRamUsedMb'
    Assert-Equal -Actual $delta['ramReclaimedMb'] -Expected 3150.5 -Message 'Metrics delta computes exact ramReclaimedMb'
    Assert-Equal -Actual $delta['cpuDeltaPct'] -Expected (-17.2) -Message 'Metrics delta computes exact cpuDeltaPct'
    Assert-Equal -Actual $delta['gpuVramFreedMb'] -Expected 450.0 -Message 'Metrics delta computes exact gpuVramFreedMb'
    Assert-Equal -Actual $delta['processesTrimmedCount'] -Expected 7 -Message 'Metrics delta records processesTrimmedCount'
    Assert-Equal -Actual $delta['servicesSuspendedCount'] -Expected 9 -Message 'Metrics delta records servicesSuspendedCount'
    Assert-Equal -Actual $delta['activePowerPlan'] -Expected 'JStack Server Mode' -Message 'Metrics delta records activePowerPlan'

    # Zero personal/legacy hardcodes across owned server-mode files
    $ownedServerModeFiles = @(
        (Join-Path $repoRoot 'lib\ServerMode.Core.psm1'),
        (Join-Path $repoRoot 'server-mode.ps1'),
        (Join-Path $repoRoot 'scripts\ram-optimizer.ps1'),
        (Join-Path $repoRoot 'server-mode.example.json')
    )
    $forbiddenPatterns = @(
        @{ Label = ('SERVER' + 'PC'); Regex = [regex]::Escape('SERVER' + 'PC') },
        @{ Label = ('Jay' + 'don'); Regex = [regex]::Escape('Jay' + 'don') },
        @{ Label = ('192.168.' + '137.1'); Regex = [regex]::Escape('192.168.' + '137.1') },
        @{ Label = ('100.68.' + '207.44'); Regex = [regex]::Escape('100.68.' + '207.44') },
        @{ Label = ('LocalAide' + 'Monitor'); Regex = [regex]::Escape('LocalAide' + 'Monitor') },
        @{ Label = ('Tail' + 'scale'); Regex = '\b' + [regex]::Escape('Tail' + 'scale') + '\b' }
    )
    foreach ($sf in $ownedServerModeFiles) {
        $txt = [System.IO.File]::ReadAllText($sf, [System.Text.Encoding]::UTF8)
        foreach ($fp in $forbiddenPatterns) {
            Assert-True -Condition ($txt -notmatch $fp.Regex) -Message "Zero hardcode '$($fp.Label)' in $(Split-Path -Leaf $sf)"
        }
    }

    Write-Host '=== 9. Cluster Appliance Protected Binaries, Private Firewall Ports & Sweeper ===' -ForegroundColor Cyan

    # 9a. Cluster binaries strictly protected (with and without .exe)
    foreach ($clusterBin in @('Oflo.exe', 'oflo-engine.exe', 'oflo-rpc.exe', 'oflo-verifyd.exe', 'oflo-mcp.exe', 'jstack-router.exe', 'Oflo', 'oflo-engine', 'oflo-rpc', 'oflo-verifyd', 'oflo-mcp', 'jstack-router')) {
        Assert-True -Condition (Test-ProtectedProcess -ProcessName $clusterBin -CommandLine '' -Config $cfg) -Message "Strict Protected Allowlist protects $clusterBin"
    }

    # 9b. Private LAN cluster firewall ports (:11438, :50052) open; loopback-only and legacy :11440 never exposed; strictly Private profile
    foreach ($cPort in @(11434, 11435, 11437, 11438, 50052)) {
        Assert-True -Condition (@($cfg['firewallPorts']) -contains $cPort) -Message "Default firewallPorts includes Private LAN port $cPort"
    }
    foreach ($loopbackPort in @(11436, 11439, 11440, 11441, 50053)) {
        Assert-True -Condition (@($cfg['firewallPorts']) -notcontains $loopbackPort) -Message "Default firewallPorts NEVER opens loopback/legacy port $loopbackPort"
    }
    $fwPath = Join-Path $repoRoot 'scripts\configure-firewall.ps1'
    $fwSrc = [System.IO.File]::ReadAllText($fwPath, [System.Text.Encoding]::UTF8)
    $fwTokens = $null
    $fwErrors = $null
    $fwAst = [System.Management.Automation.Language.Parser]::ParseFile($fwPath, [ref]$fwTokens, [ref]$fwErrors)
    Assert-Equal -Actual $fwErrors.Count -Expected 0 -Message 'configure-firewall.ps1 parses cleanly with zero AST errors'
    Assert-True -Condition ($fwSrc -notmatch '-Profile[^\r\n]*Public') -Message 'configure-firewall.ps1 NEVER specifies -Profile Public'
    foreach ($reqCidr in @('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16', '169.254.0.0/16')) {
        Assert-True -Condition ($fwSrc -match [regex]::Escape($reqCidr)) -Message "configure-firewall.ps1 scopes RemoteAddress to private/direct-Ethernet CIDR $reqCidr"
    }
    Assert-True -Condition ($fwSrc -notmatch '0\.0\.0\.0/0' -and $fwSrc -notmatch '100\.64\.0\.0/10' -and $fwSrc -notmatch '-RemoteAddress\s+Any\b') -Message 'configure-firewall.ps1 NEVER permits 0.0.0.0/0, Tailscale CGNAT 100.64.0.0/10, or -RemoteAddress Any'
    $fwNewRuleCmds = @($fwAst.FindAll({
        param($node)
        $node -is [System.Management.Automation.Language.CommandAst] -and $node.GetCommandName() -ieq 'New-NetFirewallRule'
    }, $true))
    Assert-True -Condition ($fwNewRuleCmds.Count -ge 2) -Message 'configure-firewall.ps1 defines port and program New-NetFirewallRule calls'
    $allNewRulesSubnetScoped = $true
    foreach ($cmdAst in $fwNewRuleCmds) {
        $elems = @($cmdAst.CommandElements)
        $hasPrivateRemote = $false
        for ($ei = 0; $ei -lt ($elems.Count - 1); $ei++) {
            if ($elems[$ei] -is [System.Management.Automation.Language.CommandParameterAst] -and $elems[$ei].ParameterName -ieq 'RemoteAddress') {
                if ($elems[$ei + 1].Extent.Text -eq '$clusterPrivateSubnets') {
                    $hasPrivateRemote = $true
                }
            }
        }
        if (-not $hasPrivateRemote) { $allNewRulesSubnetScoped = $false }
    }
    Assert-True -Condition $allNewRulesSubnetScoped -Message 'Every New-NetFirewallRule in configure-firewall.ps1 strictly scopes -RemoteAddress $clusterPrivateSubnets (RFC1918 + direct-Ethernet 169.254/16)'
    $fwSetRuleCmds = @($fwAst.FindAll({
        param($node)
        $node -is [System.Management.Automation.Language.CommandAst] -and $node.GetCommandName() -ieq 'Set-NetFirewallRule'
    }, $true))
    $fwSetFilterCmds = @($fwAst.FindAll({
        param($node)
        $node -is [System.Management.Automation.Language.CommandAst] -and $node.GetCommandName() -ieq 'Set-NetFirewallAddressFilter'
    }, $true))
    Assert-True -Condition ($fwSetRuleCmds.Count -gt 0 -and $fwSetFilterCmds.Count -ge $fwSetRuleCmds.Count) -Message 'Every Set-NetFirewallRule in configure-firewall.ps1 is paired with Set-NetFirewallAddressFilter'

    # 9c. Oflo role=Node and role=Cluster authorize Server Mode automatically
    $ofloNodeCfg = Join-Path $tmpState 'oflo-node.json'
    $ofloClusterCfg = Join-Path $tmpState 'oflo-cluster.json'
    Write-AtomicJson -Path $ofloNodeCfg -Object ([ordered]@{ role = 'Node' })
    Write-AtomicJson -Path $ofloClusterCfg -Object ([ordered]@{ role = 'Cluster' })
    Assert-True -Condition (Test-ServerModeHostAllowed -ComputerName 'CLUSTER-APPLIANCE-01' -Config $cfg -OfloConfigPath $ofloNodeCfg) -Message 'Oflo role=Node authorizes Server Mode automatically'
    Assert-True -Condition (Test-ServerModeHostAllowed -ComputerName 'CLUSTER-COORD-01' -Config $cfg -OfloConfigPath $ofloClusterCfg) -Message 'Oflo role=Cluster authorizes Server Mode automatically'

    # 9d. ClusterAppliance sweep plan targets all required browsers & apps/overlays, NEVER touches protected binaries or user allowlist
    $expectedSweepNames = @(
        'chrome', 'msedge', 'firefox', 'brave', 'opera',
        'discord', 'steam', 'steamwebhelper', 'epicgameslauncher', 'spotify',
        'ms-teams', 'teams', 'onedrive', 'widgets', 'widgetservice',
        'wallpaper32', 'wallpaper64', 'icue', 'lghub', 'armourycrate',
        'nzxt_cam', 'razercentral'
    )
    $planCluster = Get-ServerModeLevelPlan -Level 'Aggressive' -Config $cfg -ClusterAppliance
    Assert-Equal -Actual ([bool]$planCluster['clusterAppliance']) -Expected $true -Message 'Get-ServerModeLevelPlan -ClusterAppliance sets clusterAppliance=true'
    foreach ($swName in $expectedSweepNames) {
        Assert-True -Condition (@($planCluster['clusterApplianceSweepProcesses']) -contains $swName) -Message "ClusterAppliance sweep list includes $swName"
    }

    # Build deterministic mock process table with: all 22 hogs + all protected cluster binaries + OS core + custom user allowlist entries (including .exe-suffixed customAllowlistProcesses)
    $customLocalCfgPath = Join-Path $tmpState 'server-mode.local.json'
    Write-AtomicJson -Path $customLocalCfgPath -Object ([ordered]@{
        allowThisHost            = $true
        protectedProcesses       = @('firefox.exe')
        customAllowlistProcesses = @('spotify.exe', 'discord.exe')
        extraKillProcesses       = @('oflo-engine', 'oflo-rpc', 'oflo-verifyd', 'Oflo', 'oflo-mcp', 'jstack-router', 'explorer')
    })
    $customCfg = Import-ServerModeConfig -ConfigPath $customLocalCfgPath
    Assert-True -Condition (Test-ProtectedProcess -ProcessName 'oflo-engine.exe' -CommandLine '' -Config $customCfg) -Message 'Custom server-mode.local.json CANNOT weaken core protection of oflo-engine.exe'
    Assert-True -Condition (Test-ProtectedProcess -ProcessName 'Spotify' -CommandLine '' -Config $customCfg) -Message 'Custom .exe allowlist (spotify.exe) protects bare process name Spotify'
    Assert-True -Condition (Test-ProtectedProcess -ProcessName 'Spotify.exe' -CommandLine '' -Config $customCfg) -Message 'Custom .exe allowlist (spotify.exe) protects Spotify.exe'
    Assert-True -Condition (Test-ProtectedProcess -ProcessName 'Discord' -CommandLine '' -Config $customCfg) -Message 'Custom .exe allowlist (discord.exe) protects bare process name Discord'
    Assert-True -Condition (Test-ProtectedProcess -ProcessName 'firefox' -CommandLine '' -Config $customCfg) -Message 'Protected .exe entry (firefox.exe) protects bare process name firefox'

    $mockSweepProcs = New-Object System.Collections.ArrayList
    $mockVram = @{}
    $nextPid = 5000
    foreach ($hog in $expectedSweepNames) {
        [void]$mockSweepProcs.Add([pscustomobject]@{
            ProcessId       = $nextPid
            ParentProcessId = 4
            Name            = "$hog.exe"
            CommandLine     = "C:\Apps\$hog.exe"
            WorkingSetSize  = [long](100MB)
        })
        if ($hog -in @('chrome', 'msedge', 'wallpaper64')) {
            $mockVram[$nextPid] = 250.0
        }
        $nextPid++
    }
    foreach ($prot in @('oflo-engine.exe', 'oflo-rpc.exe', 'Oflo.exe', 'oflo-verifyd.exe', 'oflo-mcp.exe', 'jstack-router.exe', 'explorer.exe', 'dwm.exe', 'NVDisplay.Container.exe')) {
        [void]$mockSweepProcs.Add([pscustomobject]@{
            ProcessId       = $nextPid
            ParentProcessId = 4
            Name            = $prot
            CommandLine     = "C:\System\$prot"
            WorkingSetSize  = [long](512MB)
        })
        $mockVram[$nextPid] = 4096.0
        $nextPid++
    }

    $drySweep = Invoke-ClusterApplianceProcessSweep -Config $customCfg -DryRun -Processes $mockSweepProcs.ToArray() -GpuVramByPid $mockVram
    Assert-Equal -Actual $drySweep['status'] -Expected 'DryRun' -Message 'ClusterAppliance sweep DryRun reports status=DryRun'
    Assert-Equal -Actual ([bool]$drySweep['dryRun']) -Expected $true -Message 'ClusterAppliance sweep DryRun sets dryRun=true'
    Assert-Equal -Actual ([int]$drySweep['killedCount']) -Expected 0 -Message 'ClusterAppliance sweep DryRun kills ZERO processes'
    # 22 hogs minus 3 user-allowlisted (.exe-suffixed spotify.exe, discord.exe, firefox.exe) = 19 would-kill targets
    Assert-Equal -Actual ([int]$drySweep['wouldKillCount']) -Expected 19 -Message 'ClusterAppliance sweep targets 19 non-allowlisted hogs (22 minus 3 .exe-suffixed user-protected)'
    Assert-Equal -Actual ([double]$drySweep['estimatedRamReclaimMb']) -Expected 1900.0 -Message 'ClusterAppliance sweep estimates exact RAM reclaim (19 * 100 MB = 1900 MB)'
    Assert-Equal -Actual ([double]$drySweep['estimatedVramReclaimMb']) -Expected 750.0 -Message 'ClusterAppliance sweep estimates exact VRAM reclaim (3 * 250 MB = 750 MB)'
    Assert-Equal -Actual ([double]$drySweep['estimatedReclaimedMb']) -Expected 2650.0 -Message 'ClusterAppliance sweep estimates exact total reclaim (2650 MB)'
    $wouldKillNames = @($drySweep['wouldKill'] | ForEach-Object { [string]$_['name'] })
    Assert-True -Condition ($wouldKillNames -notcontains 'spotify' -and $wouldKillNames -notcontains 'discord' -and $wouldKillNames -notcontains 'firefox') -Message 'User .exe-suffixed allowlist (spotify.exe, discord.exe, firefox.exe) excluded from wouldKill'
    foreach ($neverKill in @('oflo-engine', 'oflo-rpc', 'Oflo', 'oflo-verifyd', 'oflo-mcp', 'jstack-router', 'explorer', 'dwm', 'NVDisplay.Container')) {
        Assert-True -Condition ($wouldKillNames -notcontains $neverKill) -Message "Protected binary '$neverKill' NEVER appears in wouldKill even when injected in extraKillProcesses"
    }
    Assert-True -Condition ([int]$drySweep['skippedProtectedCount'] -ge 9) -Message 'ClusterAppliance sweep reports skippedProtected entries for blocked binaries and .exe-suffixed user allowlist'

    # 9e. End-to-end controller DryRun tests for Apply -ClusterAppliance, SweepProcesses, Reconcile, and Restore (zero disk mutations!)
    $clusterDryStateDir = Join-Path $tmpState 'cluster-dry'
    $applyClusterResFile = Join-Path $tmpState 'cluster-apply-dry.json'
    $null = & (Join-Path $repoRoot 'server-mode.ps1') -Action Apply -Level Aggressive -ClusterAppliance -DryRun -ConfigPath $customLocalCfgPath -StateDir $clusterDryStateDir -ResultFile $applyClusterResFile -Json 2>&1
    Assert-Equal -Actual $LASTEXITCODE -Expected 0 -Message 'server-mode.ps1 -Action Apply -Level Aggressive -ClusterAppliance -DryRun exits 0'
    Assert-True -Condition (-not (Test-Path -LiteralPath (Join-Path $clusterDryStateDir 'server-mode-state.json'))) -Message 'Apply -ClusterAppliance -DryRun creates zero server-mode-state.json'
    Assert-True -Condition (-not (Test-Path -LiteralPath (Join-Path $clusterDryStateDir 'baseline-snapshot.json'))) -Message 'Apply -ClusterAppliance -DryRun creates zero baseline-snapshot.json'
    $applyClusterObj = Read-JsonHashtable -Path $applyClusterResFile
    Assert-Equal -Actual ([bool]$applyClusterObj['clusterAppliance']) -Expected $true -Message 'Apply -ClusterAppliance emits clusterAppliance=true'
    Assert-Equal -Actual $applyClusterObj['activeLevel'] -Expected 'aggressive' -Message 'Apply -ClusterAppliance emits activeLevel=aggressive'
    Assert-True -Condition ($null -ne $applyClusterObj['clusterSweep'] -and $applyClusterObj['clusterSweep'].Contains('wouldKill') -and $applyClusterObj['clusterSweep'].Contains('estimatedReclaimedMb')) -Message 'Apply -ClusterAppliance emits clusterSweep wouldKill & estimatedReclaimedMb'

    $sweepResFile = Join-Path $tmpState 'cluster-sweep-dry.json'
    $null = & (Join-Path $repoRoot 'server-mode.ps1') -Action SweepProcesses -DryRun -ConfigPath $customLocalCfgPath -StateDir $clusterDryStateDir -ResultFile $sweepResFile -Json 2>&1
    Assert-Equal -Actual $LASTEXITCODE -Expected 0 -Message 'server-mode.ps1 -Action SweepProcesses -DryRun exits 0'
    $sweepObj = Read-JsonHashtable -Path $sweepResFile
    Assert-Equal -Actual $sweepObj['action'] -Expected 'SweepProcesses' -Message 'SweepProcesses emits action=SweepProcesses'
    Assert-Equal -Actual ([int]$sweepObj['killedCount']) -Expected 0 -Message 'SweepProcesses -DryRun kills ZERO processes'
    Assert-True -Condition ($sweepObj.Contains('wouldKill') -and $sweepObj.Contains('estimatedReclaimedMb')) -Message 'SweepProcesses -DryRun reports wouldKill and estimatedReclaimedMb'

    $reconcileResFile = Join-Path $tmpState 'cluster-reconcile-dry.json'
    $null = & (Join-Path $repoRoot 'server-mode.ps1') -Action Reconcile -ClusterAppliance -DryRun -ConfigPath $customLocalCfgPath -StateDir $clusterDryStateDir -ResultFile $reconcileResFile -Json 2>&1
    Assert-Equal -Actual $LASTEXITCODE -Expected 0 -Message 'server-mode.ps1 -Action Reconcile -ClusterAppliance -DryRun exits 0'
    $reconcileObj = Read-JsonHashtable -Path $reconcileResFile
    Assert-Equal -Actual ([bool]$reconcileObj['clusterAppliance']) -Expected $true -Message 'Reconcile -ClusterAppliance emits clusterAppliance=true'
    Assert-True -Condition ($null -ne $reconcileObj['clusterSweep']) -Message 'Reconcile -ClusterAppliance integrates clusterSweep report'

    # 9f. 1-command restore-server-mode.ps1 DryRun rollback preserves immutable baseline-snapshot.json
    $rollbackStateDir = Join-Path $tmpState 'rollback-check'
    $rbBase = Read-BaselineSnapshot -StateDir $rollbackStateDir
    $null = Save-BaselineKeyOnce -Baseline $rbBase -PathSegments @('power', 'originalSchemeGuid') -Value 'orig-scheme-guid-aaa'
    $rbBase['firewallRulesAdded'] = @('ServerModeLanPort-11438', 'ServerModeLanPort-50052')
    Write-BaselineSnapshot -StateDir $rollbackStateDir -Baseline $rbBase
    $rbHashBefore = Get-FileSha256Hex -Path (Get-BaselineSnapshotPath -StateDir $rollbackStateDir)
    $null = & (Join-Path $repoRoot 'restore-server-mode.ps1') -DryRun -ConfigPath $customLocalCfgPath -StateDir $rollbackStateDir -Json 2>&1
    Assert-Equal -Actual $LASTEXITCODE -Expected 0 -Message 'restore-server-mode.ps1 -DryRun exits 0'
    $rbHashAfter = Get-FileSha256Hex -Path (Get-BaselineSnapshotPath -StateDir $rollbackStateDir)
    Assert-Equal -Actual $rbHashAfter -Expected $rbHashBefore -Message 'restore-server-mode.ps1 -DryRun preserves baseline-snapshot.json SHA-256 unchanged'

    # 9g. Independent scripts/build-oflo-node.ps1 PowerShell 5.1 AST syntax validation
    $buildNodeScript = Join-Path (Split-Path -Parent $repoRoot) 'scripts\build-oflo-node.ps1'
    if (Test-Path -LiteralPath $buildNodeScript) {
        $bnTokens = $null
        $bnErrors = $null
        $null = [System.Management.Automation.Language.Parser]::ParseFile($buildNodeScript, [ref]$bnTokens, [ref]$bnErrors)
        Assert-Equal -Actual $bnErrors.Count -Expected 0 -Message 'AST parse clean: scripts/build-oflo-node.ps1 (PS 5.1)'
    }

    Write-Host '=== 10. S6 Fault-Injection: Atomic JSON, Lock Reclamation, Reconciler & Real CmdLine Protection ===' -ForegroundColor Cyan

    # 10a. Write-AtomicJson / Read-JsonHashtable: valid .bak rotation, corrupt primary recovery, corrupt primary does NOT clobber .bak, 3-file quarantine cap
    $atomicDir = Join-Path $tmpState 's6-atomic'
    New-Item -ItemType Directory -Path $atomicDir -Force | Out-Null
    $atomicPath = Join-Path $atomicDir 'state.json'
    $atomicBakPath = "$atomicPath.bak"

    Write-AtomicJson -Path $atomicPath -Object ([ordered]@{ version = 1; tag = 'v1' })
    Assert-True -Condition (Test-Path -LiteralPath $atomicPath) -Message 'Write-AtomicJson creates initial primary JSON'
    Assert-True -Condition (-not (Test-Path -LiteralPath $atomicBakPath)) -Message 'Write-AtomicJson initial write creates no .bak yet'

    Write-AtomicJson -Path $atomicPath -Object ([ordered]@{ version = 2; tag = 'v2' })
    Assert-True -Condition (Test-Path -LiteralPath $atomicBakPath) -Message 'Write-AtomicJson rotates prior valid primary to .bak on overwrite'
    $primaryV2 = Read-JsonHashtable -Path $atomicPath
    $bakV1 = Read-JsonHashtable -Path $atomicBakPath
    Assert-Equal -Actual ([int]$primaryV2['version']) -Expected 2 -Message 'Write-AtomicJson primary contains v2'
    Assert-Equal -Actual ([int]$bakV1['version']) -Expected 1 -Message 'Write-AtomicJson .bak contains rotated v1'
    $leftoverTmp1 = @(Get-ChildItem -LiteralPath $atomicDir -Filter '*.tmp' -File -ErrorAction SilentlyContinue)
    Assert-Equal -Actual $leftoverTmp1.Count -Expected 0 -Message 'Write-AtomicJson leaves zero .tmp files after rotation'

    # Corrupt primary must NOT overwrite valid .bak on subsequent Write-AtomicJson
    [System.IO.File]::WriteAllText($atomicPath, '{"version": 999, "truncated": ', (New-Object System.Text.UTF8Encoding($false)))
    Write-AtomicJson -Path $atomicPath -Object ([ordered]@{ version = 3; tag = 'v3' })
    $primaryV3 = Read-JsonHashtable -Path $atomicPath
    $bakPreserved = Read-JsonHashtable -Path $atomicBakPath
    Assert-Equal -Actual ([int]$primaryV3['version']) -Expected 3 -Message 'Write-AtomicJson succeeds over corrupt primary (writes v3)'
    Assert-Equal -Actual ([int]$bakPreserved['version']) -Expected 1 -Message 'Write-AtomicJson does NOT overwrite valid .bak when existing primary is corrupt'
    $leftoverTmp2 = @(Get-ChildItem -LiteralPath $atomicDir -Filter '*.tmp' -File -ErrorAction SilentlyContinue)
    Assert-Equal -Actual $leftoverTmp2.Count -Expected 0 -Message 'Write-AtomicJson leaves zero .tmp files after replacing corrupt primary'

    # Corrupt primary -> Read-JsonHashtable quarantines primary and recovers valid .bak
    [System.IO.File]::WriteAllText($atomicPath, '{ broken json payload', (New-Object System.Text.UTF8Encoding($false)))
    $recovered = Read-JsonHashtable -Path $atomicPath
    Assert-True -Condition ($null -ne $recovered) -Message 'Read-JsonHashtable recovers from .bak when primary is corrupt'
    Assert-Equal -Actual ([int]$recovered['version']) -Expected 1 -Message 'Read-JsonHashtable returns exact .bak version (v1) on corrupt primary'
    Assert-True -Condition (-not (Test-Path -LiteralPath $atomicPath)) -Message 'Read-JsonHashtable moves corrupt primary out to quarantine'
    $quarantined1 = @(Get-ChildItem -LiteralPath $atomicDir -Filter 'state.json.corrupt.*.json' -File -ErrorAction SilentlyContinue)
    Assert-Equal -Actual $quarantined1.Count -Expected 1 -Message 'Read-JsonHashtable creates .corrupt.*.json quarantine file'

    # .corrupt.* quarantine retention strictly capped at 3 files across 5 consecutive corruptions
    for ($ci = 1; $ci -le 5; $ci++) {
        Start-Sleep -Milliseconds 25
        [System.IO.File]::WriteAllText($atomicPath, "{`"corrupt_iter`": $ci, broken", (New-Object System.Text.UTF8Encoding($false)))
        $recLoop = Read-JsonHashtable -Path $atomicPath
        Assert-Equal -Actual ([int]$recLoop['version']) -Expected 1 -Message "Read-JsonHashtable recovers .bak on repeated corruption #$ci"
    }
    $quarantinedCap = @(Get-ChildItem -LiteralPath $atomicDir -Filter 'state.json.corrupt.*.json' -File -ErrorAction SilentlyContinue)
    Assert-Equal -Actual $quarantinedCap.Count -Expected 3 -Message 'Read-JsonHashtable caps .corrupt.*.json quarantine retention at 3 files'

    # 10b. Enter-ServerModeLock: dead-PID reclamation, corrupt operation-in-progress.json reclamation, processStartUtc PID-reuse detection
    $lockDir = Join-Path $tmpState 's6-lock'
    New-Item -ItemType Directory -Path $lockDir -Force | Out-Null
    $lockInProgPath = Join-Path $lockDir 'operation-in-progress.json'
    $testMutexName = "Local\OfloServerModeS6Lock_$([Guid]::NewGuid().ToString('N'))"

    # Spawn a short-lived process and wait for exit to obtain a guaranteed dead PID
    $deadProc = Start-Process -FilePath 'cmd.exe' -ArgumentList '/c', 'exit 0' -WindowStyle Hidden -PassThru
    $deadProc.WaitForExit()
    $deadPid = $deadProc.Id
    $deadProc.Dispose()

    Write-AtomicJson -Path $lockInProgPath -Object ([ordered]@{
        pid             = $deadPid
        processStartUtc = (Get-Date).ToUniversalTime().AddMinutes(-5).ToString('o')
        startedUtc      = (Get-Date).ToUniversalTime().AddMinutes(-5).ToString('yyyy-MM-ddTHH:mm:ssZ')
    })
    $deadLockObj = Read-JsonHashtable -Path $lockInProgPath
    Assert-True -Condition (Test-ServerModeLockStale -LockInfo $deadLockObj) -Message "Test-ServerModeLockStale detects dead PID ($deadPid)"
    Assert-True -Condition (-not (Test-ServerModeLockActive -StateDir $lockDir)) -Message 'Test-ServerModeLockActive returns false for dead-PID lockfile'

    $lockHandle1 = Enter-ServerModeLock -StateDir $lockDir -TimeoutMs 5000 -MutexName $testMutexName
    try {
        Assert-True -Condition ($null -ne $lockHandle1) -Message 'Enter-ServerModeLock reclaims dead-PID lockfile'
        $reclaimed1 = Read-JsonHashtable -Path $lockInProgPath
        Assert-Equal -Actual ([int]$reclaimed1['pid']) -Expected $PID -Message 'Enter-ServerModeLock overwrites dead-PID lockfile with current PID'
        Assert-True -Condition (Test-ServerModeLockActive -StateDir $lockDir) -Message 'Test-ServerModeLockActive returns true while current process holds lock'
    } finally {
        Exit-ServerModeLock -LockHandle $lockHandle1
    }
    Assert-True -Condition (-not (Test-Path -LiteralPath $lockInProgPath)) -Message 'Exit-ServerModeLock removes operation-in-progress.json'
    Assert-True -Condition (-not (Test-ServerModeLockActive -StateDir $lockDir)) -Message 'Test-ServerModeLockActive returns false after Exit-ServerModeLock'

    # Corrupt operation-in-progress.json reclamation
    [System.IO.File]::WriteAllText($lockInProgPath, '{"pid": "corrupt', (New-Object System.Text.UTF8Encoding($false)))
    Assert-True -Condition (-not (Test-ServerModeLockActive -StateDir $lockDir)) -Message 'Test-ServerModeLockActive returns false for corrupt operation-in-progress.json'
    $lockHandle2 = Enter-ServerModeLock -StateDir $lockDir -TimeoutMs 5000 -MutexName $testMutexName
    try {
        $reclaimed2 = Read-JsonHashtable -Path $lockInProgPath
        Assert-Equal -Actual ([int]$reclaimed2['pid']) -Expected $PID -Message 'Enter-ServerModeLock reclaims corrupt operation-in-progress.json and writes current PID'
    } finally {
        Exit-ServerModeLock -LockHandle $lockHandle2
    }

    # processStartUtc PID-reuse detection (alive PID with mismatched start timestamp)
    $selfProcObj = Get-Process -Id $PID
    $realSelfStartUtc = $selfProcObj.StartTime.ToUniversalTime()
    $selfProcObj.Dispose()
    $staleStartUtc = $realSelfStartUtc.AddHours(-2).ToString('o')
    Write-AtomicJson -Path $lockInProgPath -Object ([ordered]@{
        pid             = $PID
        processStartUtc = $staleStartUtc
        startedUtc      = (Get-Date).ToUniversalTime().AddHours(-2).ToString('yyyy-MM-ddTHH:mm:ssZ')
    })
    $reusedPidLock = Read-JsonHashtable -Path $lockInProgPath
    Assert-True -Condition (Test-ServerModeLockStale -LockInfo $reusedPidLock) -Message 'Test-ServerModeLockStale detects PID reuse via mismatched processStartUtc (>2s skew)'
    Assert-True -Condition (-not (Test-ServerModeLockActive -StateDir $lockDir)) -Message 'Test-ServerModeLockActive returns false on PID-reused lockfile'

    $lockHandle3 = Enter-ServerModeLock -StateDir $lockDir -TimeoutMs 5000 -MutexName $testMutexName
    try {
        $reclaimed3 = Read-JsonHashtable -Path $lockInProgPath
        Assert-Equal -Actual ([int]$reclaimed3['pid']) -Expected $PID -Message 'Enter-ServerModeLock reclaims PID-reused lockfile'
        $updatedStartUtc = [DateTimeOffset]::Parse([string]$reclaimed3['processStartUtc'], [System.Globalization.CultureInfo]::InvariantCulture).UtcDateTime
        Assert-True -Condition ([math]::Abs(($updatedStartUtc - $realSelfStartUtc).TotalSeconds) -le 2.0) -Message 'Enter-ServerModeLock refreshes processStartUtc to real current process start time'
    } finally {
        Exit-ServerModeLock -LockHandle $lockHandle3
    }

    # 10c. Resolve-ReconciledState: stranded Applying / Restoring reconciliation (unlocked -> Degraded, reboot -> NormalDesktop, active lock -> preserved)
    $bootSame = '2026-12-27T10:00:00Z'
    $bootAfterReboot = '2026-12-27T18:30:00Z'

    $strandedApplying = [ordered]@{
        phase            = 'Applying'
        enabled          = $false
        activeLevel      = 'medium'
        appliedAtBootUtc = $bootSame
        failedModules    = @()
    }
    $recApplyUnlocked = Resolve-ReconciledState -State $strandedApplying -CurrentBootIdUtc $bootSame -HasActiveLock $false
    Assert-Equal -Actual $recApplyUnlocked['phase'] -Expected 'Degraded' -Message 'Resolve-ReconciledState reconciles unlocked stranded Applying -> Degraded'
    Assert-Equal -Actual ([bool]$recApplyUnlocked['enabled']) -Expected $false -Message 'Stranded Applying -> Degraded sets enabled=false'
    Assert-Equal -Actual $recApplyUnlocked['activeLevel'] -Expected 'desktop' -Message 'Stranded Applying -> Degraded resets activeLevel=desktop'
    Assert-True -Condition (@($recApplyUnlocked['failedModules']) -contains 'interrupted_apply') -Message 'Stranded Applying -> Degraded records interrupted_apply in failedModules'

    $recApplyReboot = Resolve-ReconciledState -State $strandedApplying -CurrentBootIdUtc $bootAfterReboot -HasActiveLock $false
    Assert-Equal -Actual $recApplyReboot['phase'] -Expected 'NormalDesktop' -Message 'Resolve-ReconciledState reconciles rebooted stranded Applying -> NormalDesktop'
    Assert-Equal -Actual ([bool]$recApplyReboot['autoReconciledReboot']) -Expected $true -Message 'Rebooted stranded Applying sets autoReconciledReboot=true'
    Assert-Equal -Actual (@($recApplyReboot['failedModules']).Count) -Expected 0 -Message 'Rebooted stranded Applying clears failedModules'

    $recApplyLocked = Resolve-ReconciledState -State $strandedApplying -CurrentBootIdUtc $bootSame -HasActiveLock $true
    Assert-Equal -Actual $recApplyLocked['phase'] -Expected 'Applying' -Message 'Resolve-ReconciledState preserves Applying phase while active lock is held'

    $strandedRestoring = [ordered]@{
        phase            = 'Restoring'
        enabled          = $true
        activeLevel      = 'aggressive'
        appliedAtBootUtc = $bootSame
        failedModules    = @()
    }
    $recRestoreUnlocked = Resolve-ReconciledState -State $strandedRestoring -CurrentBootIdUtc $bootSame -HasActiveLock $false
    Assert-Equal -Actual $recRestoreUnlocked['phase'] -Expected 'Degraded' -Message 'Resolve-ReconciledState reconciles unlocked stranded Restoring -> Degraded'
    Assert-True -Condition (@($recRestoreUnlocked['failedModules']) -contains 'interrupted_restore') -Message 'Stranded Restoring -> Degraded records interrupted_restore in failedModules'

    $recRestoreReboot = Resolve-ReconciledState -State $strandedRestoring -CurrentBootIdUtc $bootAfterReboot -HasActiveLock $false
    Assert-Equal -Actual $recRestoreReboot['phase'] -Expected 'NormalDesktop' -Message 'Resolve-ReconciledState reconciles rebooted stranded Restoring -> NormalDesktop'
    Assert-Equal -Actual ([bool]$recRestoreReboot['autoReconciledReboot']) -Expected $true -Message 'Rebooted stranded Restoring sets autoReconciledReboot=true'

    $recRestoreLocked = Resolve-ReconciledState -State $strandedRestoring -CurrentBootIdUtc $bootSame -HasActiveLock $true
    Assert-Equal -Actual $recRestoreLocked['phase'] -Expected 'Restoring' -Message 'Resolve-ReconciledState preserves Restoring phase while active lock is held'

    # 10d. Test-ProtectedProcess with real command lines & ram-optimizer.ps1 AST verification (-CommandLineByPid, never -CommandLine '')
    Assert-True -Condition (Test-ProtectedProcess -ProcessName 'python' -CommandLine 'C:\Offload\local-aide\training-staging\.venv\Scripts\python.exe -m torchrun train_sft.py --lora' -Config $cfg) -Message 'Test-ProtectedProcess protects python with real training CommandLine'
    Assert-True -Condition (-not (Test-ProtectedProcess -ProcessName 'python' -CommandLine '' -Config $cfg)) -Message 'Test-ProtectedProcess returns false for python with empty CommandLine (proving real cmdline is required)'
    Assert-True -Condition (Test-ProtectedProcess -ProcessName 'wrapper' -CommandLine 'wrapper.exe --target oflo-engine --port 11436' -Config $cfg) -Message 'Test-ProtectedProcess protects process with oflo-engine CommandLine'
    Assert-True -Condition (-not (Test-ProtectedProcess -ProcessName 'wrapper' -CommandLine '' -Config $cfg)) -Message 'Test-ProtectedProcess returns false for wrapper with empty CommandLine (proving real cmdline is required)'

    $ramOptPath = Join-Path $repoRoot 'scripts\ram-optimizer.ps1'
    $ramTokens = $null
    $ramErrors = $null
    $ramAst = [System.Management.Automation.Language.Parser]::ParseFile($ramOptPath, [ref]$ramTokens, [ref]$ramErrors)
    Assert-Equal -Actual $ramErrors.Count -Expected 0 -Message 'ram-optimizer.ps1 parses cleanly with zero AST errors'

    $wsTrimCalls = @($ramAst.FindAll({
        param($node)
        $node -is [System.Management.Automation.Language.CommandAst] -and $node.GetCommandName() -ieq 'Invoke-ProcessWorkingSetTrim'
    }, $true))
    Assert-True -Condition ($wsTrimCalls.Count -ge 1) -Message 'ram-optimizer.ps1 invokes Invoke-ProcessWorkingSetTrim'
    $wsTrimPassesCmdMap = $true
    foreach ($callAst in $wsTrimCalls) {
        $hasCmdLineByPidParam = $false
        foreach ($el in @($callAst.CommandElements)) {
            if ($el -is [System.Management.Automation.Language.CommandParameterAst] -and $el.ParameterName -ieq 'CommandLineByPid') {
                $hasCmdLineByPidParam = $true
            }
        }
        if (-not $hasCmdLineByPidParam) { $wsTrimPassesCmdMap = $false }
    }
    Assert-True -Condition $wsTrimPassesCmdMap -Message 'ram-optimizer.ps1 passes -CommandLineByPid on every Invoke-ProcessWorkingSetTrim call'

    $protProcCalls = @($ramAst.FindAll({
        param($node)
        $node -is [System.Management.Automation.Language.CommandAst] -and $node.GetCommandName() -ieq 'Test-ProtectedProcess'
    }, $true))
    Assert-True -Condition ($protProcCalls.Count -ge 2) -Message 'ram-optimizer.ps1 checks Test-ProtectedProcess in both bloat-kill and working-set-trim paths'
    $allProtCallsUseRealCmdLine = $true
    foreach ($pCall in $protProcCalls) {
        $pElems = @($pCall.CommandElements)
        $foundNonEmptyCmdArg = $false
        for ($pi = 0; $pi -lt ($pElems.Count - 1); $pi++) {
            if ($pElems[$pi] -is [System.Management.Automation.Language.CommandParameterAst] -and $pElems[$pi].ParameterName -ieq 'CommandLine') {
                $argText = $pElems[$pi + 1].Extent.Text.Trim()
                if ($argText -ne "''" -and $argText -ne '""' -and $argText -ne '$null') {
                    $foundNonEmptyCmdArg = $true
                }
            }
        }
        if (-not $foundNonEmptyCmdArg) { $allProtCallsUseRealCmdLine = $false }
    }
    Assert-True -Condition $allProtCallsUseRealCmdLine -Message 'ram-optimizer.ps1 NEVER passes -CommandLine '''' to Test-ProtectedProcess (always passes real command line)'
} finally {
    if (Test-Path -LiteralPath $tmpState) { Remove-Item -LiteralPath $tmpState -Recurse -Force -ErrorAction SilentlyContinue }
}

Write-Host '=== 11. Self-Healing Diagnostics, Helper Task Parity & Firewall Verification ===' -ForegroundColor Cyan
$helperSrc = Get-Content -LiteralPath (Join-Path $repoRoot 'scripts\install-tray-helper.ps1') -Raw
Assert-True -Condition ($helperSrc -match "'Apply-ClusterAppliance'[^`r`n]*-ClusterAppliance") -Message 'install-tray-helper.ps1 passes -ClusterAppliance for Apply-ClusterAppliance task'
Assert-True -Condition ($helperSrc -match "'Apply-Low'" -and $helperSrc -match "'Apply-Medium'" -and $helperSrc -match "'Apply-Aggressive'") -Message 'install-tray-helper.ps1 includes tier tasks in uninstall list'

$fwSrc = Get-Content -LiteralPath (Join-Path $repoRoot 'scripts\configure-firewall.ps1') -Raw
Assert-True -Condition ($fwSrc -match 'Get-ServerModePortSquatters') -Message 'configure-firewall.ps1 includes port squatter detection'
Assert-True -Condition ($fwSrc -match 'Post-apply verification failed') -Message 'configure-firewall.ps1 verifies rule state after apply'
Assert-True -Condition ($fwSrc -match 'Set-NetFirewallRule -DisplayName \$ruleName -Enabled True') -Message 'configure-firewall.ps1 re-enables disabled rules on apply'

$svcSrc = Get-Content -LiteralPath (Join-Path $repoRoot 'scripts\service-tuner.ps1') -Raw
Assert-True -Condition ($svcSrc -match 'Stop-Service -Name \$svc\.Name -Force -ErrorAction Stop') -Message 'service-tuner.ps1 does not swallow Stop-Service failures'

$tmpFwState = Join-Path $env:TEMP ("sm-fw-test-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Path $tmpFwState -Force | Out-Null
try {
    $fwDry = & (Join-Path $repoRoot 'scripts\configure-firewall.ps1') -DryRun -StateDir $tmpFwState
    Assert-True -Condition ($fwDry.Contains('verified')) -Message 'configure-firewall.ps1 -DryRun returns verified field'
    Assert-True -Condition ($fwDry.Contains('portSquatters')) -Message 'configure-firewall.ps1 -DryRun returns portSquatters field'
} finally {
    if (Test-Path -LiteralPath $tmpFwState) { Remove-Item -LiteralPath $tmpFwState -Recurse -Force -ErrorAction SilentlyContinue }
}

$healthJsonRaw = & (Join-Path $repoRoot 'scripts\server-health.ps1') -Json
$healthObj = $healthJsonRaw | ConvertFrom-Json
Assert-True -Condition ($null -ne $healthObj.ports) -Message 'server-health.ps1 -Json includes ports diagnostic section'

Write-Host ''
Write-Host "ServerMode Tests Complete: $script:Passed passed, $script:Failed failed." -ForegroundColor $(if ($script:Failed -eq 0) { 'Green' } else { 'Red' })
exit $(if ($script:Failed -eq 0) { 0 } else { 1 })
