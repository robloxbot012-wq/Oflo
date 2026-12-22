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
Assert-True -Condition (Test-ProtectedProcess -ProcessName 'llama-server' -CommandLine '' -Config $cfg) -Message 'Protects llama-server process'
Assert-True -Condition (Test-ProtectedProcess -ProcessName 'node' -CommandLine 'node C:\local-aide\engine\llama-router.mjs' -Config $cfg) -Message 'Protects node.exe running llama-router.mjs via CmdLine regex'
Assert-True -Condition (-not (Test-ProtectedProcess -ProcessName 'node' -CommandLine '"C:\Program Files\Adobe\Adobe Creative Cloud Experience\libs\node.exe" main.js' -Config $cfg)) -Message 'Does NOT falsely protect Adobe Creative Cloud node.exe'
Assert-True -Condition (Test-ProtectedService -ServiceName 'sshd' -Config $cfg) -Message 'Protects sshd service'
Assert-True -Condition (Test-ProtectedService -ServiceName 'WireGuardTunnel$iphone' -Config $cfg) -Message 'Protects WireGuard* wildcard service'
Assert-True -Condition (-not (Test-ProtectedService -ServiceName 'SaladBowl' -Config $cfg)) -Message 'Allows targeting SaladBowl service'
Assert-True -Condition (-not (Test-ValidDefenderPath 'C:\')) -Message 'Rejects bare drive root C:\ Defender exclusion'
Assert-True -Condition (-not (Test-ValidDefenderPath 'C:\Windows\System32')) -Message 'Rejects C:\Windows Defender exclusion'
Assert-True -Condition (Test-ValidDefenderPath 'D:\ai-models\training') -Message 'Accepts targeted AI folder Defender exclusion'
Assert-True -Condition (-not (Test-ValidDefenderProcess 'C:\Program Files\nodejs\node.exe')) -Message 'Rejects generic interpreter node.exe Defender exclusion'
Assert-True -Condition (Test-ValidDefenderProcess 'C:\Ollama\llama-server.exe') -Message 'Accepts targeted llama-server.exe Defender exclusion'

# Core Oflo & inference protected processes
foreach ($coreProc in @('Oflo', 'oflo-mcp', 'jstack-router', 'llama-server', 'ollama')) {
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

    # Boot-ID reconciliation transitions
    $pendingState = New-DefaultServerModeState -CurrentBootIdUtc '2026-12-18T01:00:00Z'
    $pendingState['phase'] = 'ServerModeDedicatedAI_RebootPending'
    $pendingState['enabled'] = $true
    $pendingState['activeProfile'] = 'DedicatedAI'
    $pendingState['bootTierApplied'] = $true
    $pendingState['rebootPending'] = $true

    $stillPending = Resolve-ReconciledState -State $pendingState -CurrentBootIdUtc '2026-12-18T01:00:00Z' -KernelLiveCheck ([ordered]@{ vbsStatus = 2; memoryCompression = $true })
    Assert-Equal -Actual $stillPending['phase'] -Expected 'ServerModeDedicatedAI_RebootPending' -Message 'Same BootId keeps RebootPending'

    $activePostBoot = Resolve-ReconciledState -State $pendingState -CurrentBootIdUtc '2026-12-18T02:00:00Z' -KernelLiveCheck ([ordered]@{ vbsStatus = 2; hvciRunning = $false; disableHypervisorLaunch = $false; memoryCompression = $false })
    Assert-Equal -Actual $activePostBoot['phase'] -Expected 'ServerModeDedicatedAI_Active' -Message 'New BootId + HVCI=False & MemComp=False promotes to Active (WSL2 hypervisor intact)'

    $degradedUefiLock = Resolve-ReconciledState -State $pendingState -CurrentBootIdUtc '2026-12-18T02:00:00Z' -KernelLiveCheck ([ordered]@{ vbsStatus = 2; hvciRunning = $true; disableHypervisorLaunch = $false; memoryCompression = $false })
    Assert-Equal -Actual $degradedUefiLock['phase'] -Expected 'Degraded' -Message 'New BootId with UEFI-locked HVCI honestly surfaces Degraded'

    # DryRun zero-mutation & metrics payload test on controller
    $dryStateDir = Join-Path $tmpState 'dry'
    $dryCfgPath = Join-Path $tmpState 'server-mode.json'
    Write-AtomicJson -Path $dryCfgPath -Object ([ordered]@{ allowThisHost = $true })
    $dryResFile = Join-Path $tmpState 'dry-op-result.json'
    $null = & (Join-Path $repoRoot 'server-mode.ps1') -Action Apply -Profile DedicatedAI -DryRun -ConfigPath $dryCfgPath -StateDir $dryStateDir -ResultFile $dryResFile -Json 2>&1
    Assert-True -Condition (-not (Test-Path -LiteralPath (Join-Path $dryStateDir 'server-mode-state.json'))) -Message 'DryRun creates zero persistent state files'
    Assert-True -Condition (-not (Test-Path -LiteralPath (Join-Path $dryStateDir 'baseline-snapshot.json'))) -Message 'DryRun creates zero baseline snapshot files'
    Assert-True -Condition (Test-Path -LiteralPath $dryResFile) -Message 'DryRun writes ResultFile payload with metrics'
    $dryResObj = Read-JsonHashtable -Path $dryResFile
    Assert-True -Condition ($null -ne $dryResObj -and $dryResObj.Contains('metrics') -and $dryResObj.Contains('reclaimed')) -Message 'Apply emits both metrics and oflo-core reclaimed blocks in operation result'
    foreach ($mKey in @('beforeRamUsedMb', 'afterRamUsedMb', 'ramReclaimedMb', 'cpuDeltaPct', 'gpuVramFreedMb', 'processesTrimmedCount', 'servicesSuspendedCount', 'activePowerPlan')) {
        Assert-True -Condition ($dryResObj['reclaimed'].Contains($mKey) -and $dryResObj.Contains($mKey)) -Message "Apply reclaimed & top-level payload contains key '$mKey'"
    }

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
    $forbiddenTokens = @(
        ('SERVER' + 'PC'),
        ('Jay' + 'don'),
        ('192.168.' + '137.1'),
        ('100.68.' + '207.44'),
        ('LocalAide' + 'Monitor'),
        ('Tail' + 'scale')
    )
    foreach ($sf in $ownedServerModeFiles) {
        $txt = [System.IO.File]::ReadAllText($sf, [System.Text.Encoding]::UTF8)
        foreach ($tok in $forbiddenTokens) {
            Assert-True -Condition ($txt -notmatch [regex]::Escape($tok)) -Message "Zero hardcode '$tok' in $(Split-Path -Leaf $sf)"
        }
    }
} finally {
    if (Test-Path -LiteralPath $tmpState) { Remove-Item -LiteralPath $tmpState -Recurse -Force -ErrorAction SilentlyContinue }
}

Write-Host ''
Write-Host "ServerMode Tests Complete: $script:Passed passed, $script:Failed failed." -ForegroundColor $(if ($script:Failed -eq 0) { 'Green' } else { 'Red' })
exit $(if ($script:Failed -eq 0) { 0 } else { 1 })
