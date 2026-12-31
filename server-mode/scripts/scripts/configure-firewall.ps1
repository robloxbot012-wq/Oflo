#Requires -Version 5.1
<#
.SYNOPSIS
    Delta-tracked Windows Firewall rule configurator for Server Mode LAN ports.
    Adds inbound TCP rules on the Private profile and tracks newly created rules in baseline.
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [int[]]$Ports,
    [string]$RulePrefix = 'ServerModeLanPort',
    [switch]$Remove,
    [switch]$DryRun,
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
if (-not $Ports -or $Ports.Count -eq 0) { $Ports = @($cfg['firewallPorts'] | ForEach-Object { [int]$_ }) }

$isAdmin = Test-ServerModeAdmin
$simOnly = [bool]($DryRun -or $WhatIfPreference)
if (-not $isAdmin -and -not $simOnly) {
    return [ordered]@{ status = 'Failed'; changes = 0; warnings = @(); errors = @('Administrator privileges required for configure-firewall.ps1.') }
}

$baseline = Read-BaselineSnapshot -StateDir $StateDir
$baselineDirty = $false
$changes = 0
$warnings = @()
$errors = @()
$portSquatters = @()
$verified = $true

function Get-ServerModePortSquatters {
    param([int[]]$CheckPorts)
    $found = New-Object System.Collections.ArrayList
    $ofloProcRx = '^(jstack-router|oflo-engine|oflo-rpc|oflo-node|oflo-mcp|oflo-verifyd|oflo|oflonode|ollama|llama-server|rpc-server)$'
    $procNames = @{}
    try {
        foreach ($p in @(Get-Process -ErrorAction SilentlyContinue)) {
            if ($null -ne $p) { $procNames[[int]$p.Id] = [string]$p.ProcessName }
        }
    } catch {}

    $tcpCheck = @($CheckPorts | Where-Object { $_ -ne 11437 })
    $udpCheck = @($CheckPorts | Where-Object { $_ -eq 11437 })
    try {
        $seenTcp = New-Object 'System.Collections.Generic.HashSet[string]'
        foreach ($c in @(Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Where-Object { $tcpCheck -contains [int]$_.LocalPort })) {
            $ownerPid = [int]$c.OwningProcess
            if ($ownerPid -le 4) { continue }
            $pName = if ($procNames.ContainsKey($ownerPid)) { $procNames[$ownerPid] } else { "PID-$ownerPid" }
            if ($pName -match $ofloProcRx) { continue }
            if ($seenTcp.Add("$($c.LocalPort):$ownerPid")) {
                [void]$found.Add([ordered]@{ protocol = 'TCP'; port = [int]$c.LocalPort; pid = $ownerPid; process = $pName; address = [string]$c.LocalAddress })
            }
        }
    } catch {}
    if ($udpCheck.Count -gt 0) {
        try {
            $seenUdp = New-Object 'System.Collections.Generic.HashSet[string]'
            foreach ($u in @(Get-NetUDPEndpoint -ErrorAction SilentlyContinue | Where-Object { $udpCheck -contains [int]$_.LocalPort })) {
                $ownerPid = [int]$u.OwningProcess
                if ($ownerPid -le 4) { continue }
                $pName = if ($procNames.ContainsKey($ownerPid)) { $procNames[$ownerPid] } else { "PID-$ownerPid" }
                if ($pName -match $ofloProcRx) { continue }
                if ($seenUdp.Add("$($u.LocalPort):$ownerPid")) {
                    [void]$found.Add([ordered]@{ protocol = 'UDP'; port = [int]$u.LocalPort; pid = $ownerPid; process = $pName; address = [string]$u.LocalAddress })
                }
            }
        } catch {}
    }
    return @($found.ToArray())
}

if ($Remove) {
    $tracked = @($baseline['firewallRulesAdded'])
    $rulesToRemove = if ($tracked.Count -gt 0) { $tracked } else { @(Get-NetFirewallRule -DisplayName "$RulePrefix*" -ErrorAction SilentlyContinue | Select-Object -ExpandProperty DisplayName) }
    $remaining = New-Object System.Collections.ArrayList
    foreach ($ruleName in @($rulesToRemove)) {
        $existing = Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue
        if (-not $existing) { continue }
        if ($simOnly) {
            Write-Host "[DryRun] Would remove firewall rule: $ruleName" -ForegroundColor Cyan
            $changes++
            continue
        }
        try {
            Remove-NetFirewallRule -DisplayName $ruleName -ErrorAction Stop
            $changes++
            $baselineDirty = $true
        } catch {
            $warnings += "Could not remove rule ${ruleName}: $_"
            [void]$remaining.Add($ruleName)
        }
    }
    if (-not $simOnly) { $baseline['firewallRulesAdded'] = @($remaining.ToArray()) }
} else {
    $addedList = New-Object System.Collections.ArrayList
    foreach ($r in @($baseline['firewallRulesAdded'])) { if ($r) { [void]$addedList.Add([string]$r) } }

    $clusterPrivateSubnets = @('10.0.0.0/8','172.16.0.0/12','192.168.0.0/16','169.254.0.0/16')
    $clusterAllPorts = @(11434, 11435, 11436, 11437, 11438, 11440, 11441, 11442, 50052)

    # Remove any conflicting inbound Block rules for Oflo executables (Windows Firewall evaluates Block before Allow)
    if (-not $simOnly) {
        try {
            $ofloBlockPat = '(jstack-router|oflo-engine|oflo-rpc|oflo-node|oflo-mcp|oflo-verifyd|oflo|oflonode)\.exe$'
            foreach ($br in (Get-NetFirewallRule -Direction Inbound -Action Block -Enabled True -ErrorAction SilentlyContinue)) {
                try {
                    $af = $br | Get-NetFirewallApplicationFilter -ErrorAction SilentlyContinue
                    if ($af -and $af.Program -and ($af.Program -match $ofloBlockPat)) {
                        Remove-NetFirewallRule -Name $br.Name -ErrorAction SilentlyContinue
                        $changes++
                    }
                } catch {}
            }
        } catch {}
    }
    $effectivePorts = New-Object System.Collections.ArrayList
    foreach ($p in $Ports) { if ($effectivePorts -notcontains [int]$p) { [void]$effectivePorts.Add([int]$p) } }
    foreach ($cp in $clusterAllPorts) { if ($effectivePorts -notcontains $cp) { [void]$effectivePorts.Add($cp) } }

    foreach ($port in $effectivePorts) {
        $proto = if ($port -eq 11437) { 'UDP' } else { 'TCP' }
        $ruleName = "$RulePrefix-$port"
        $existing = Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue
        if ($simOnly) {
            Write-Host "[DryRun] Would ensure subnet-scoped $proto firewall rule $ruleName (port $port, Profile Any, RFC1918+169.254/16)" -ForegroundColor Cyan
            $changes++
            continue
        }
        try {
            if (-not $existing) {
                New-NetFirewallRule `
                    -DisplayName $ruleName `
                    -Direction Inbound `
                    -Protocol $proto `
                    -LocalPort $port `
                    -RemoteAddress $clusterPrivateSubnets `
                    -Action Allow `
                    -Profile Any `
                    -Description "Offload Cluster private-subnet LAN/direct-Ethernet access for $proto/$port" `
                    -ErrorAction Stop | Out-Null
                if ($addedList -notcontains $ruleName) { [void]$addedList.Add($ruleName); $baselineDirty = $true }
                $changes++
            } else {
                try {
                    Set-NetFirewallRule -DisplayName $ruleName -Enabled True -Profile Any -Action Allow -ErrorAction Stop | Out-Null
                    $existing | Get-NetFirewallAddressFilter -ErrorAction Stop | Set-NetFirewallAddressFilter -RemoteAddress $clusterPrivateSubnets -ErrorAction Stop | Out-Null
                } catch {
                    # Self-heal corrupt or mismatched existing rule by removing and recreating cleanly
                    Remove-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue
                    New-NetFirewallRule `
                        -DisplayName $ruleName `
                        -Direction Inbound `
                        -Protocol $proto `
                        -LocalPort $port `
                        -RemoteAddress $clusterPrivateSubnets `
                        -Action Allow `
                        -Profile Any `
                        -Description "Offload Cluster private-subnet LAN/direct-Ethernet access for $proto/$port" `
                        -ErrorAction Stop | Out-Null
                    if ($addedList -notcontains $ruleName) { [void]$addedList.Add($ruleName); $baselineDirty = $true }
                    $changes++
                    $warnings += "Self-healed firewall rule $ruleName via recreate."
                }
            }
        } catch {
            $errors += "Could not configure rule ${ruleName}: $_"
        }
    }

    # Distributed training range TCP 29500-29520 (PyTorch DDP / Gloo / NCCL / control & tensor ports)
    $trainRangeRule = "$RulePrefix-29500-29520"
    $existingTrainRange = Get-NetFirewallRule -DisplayName $trainRangeRule -ErrorAction SilentlyContinue
    if ($simOnly) {
        Write-Host "[DryRun] Would ensure subnet-scoped TCP firewall rule $trainRangeRule (ports 29500-29520, Profile Any, RFC1918+169.254/16)" -ForegroundColor Cyan
        $changes++
    } else {
        try {
            if (-not $existingTrainRange) {
                New-NetFirewallRule `
                    -DisplayName $trainRangeRule `
                    -Direction Inbound `
                    -Protocol TCP `
                    -LocalPort '29500-29520' `
                    -RemoteAddress $clusterPrivateSubnets `
                    -Action Allow `
                    -Profile Any `
                    -Description "Offload Cluster distributed training TCP ports 29500-29520" `
                    -ErrorAction Stop | Out-Null
                if ($addedList -notcontains $trainRangeRule) { [void]$addedList.Add($trainRangeRule); $baselineDirty = $true }
                $changes++
            } else {
                try {
                    Set-NetFirewallRule -DisplayName $trainRangeRule -Enabled True -Profile Any -Action Allow -ErrorAction Stop | Out-Null
                    $existingTrainRange | Get-NetFirewallAddressFilter -ErrorAction Stop | Set-NetFirewallAddressFilter -RemoteAddress $clusterPrivateSubnets -ErrorAction Stop | Out-Null
                } catch {
                    Remove-NetFirewallRule -DisplayName $trainRangeRule -ErrorAction SilentlyContinue
                    New-NetFirewallRule `
                        -DisplayName $trainRangeRule `
                        -Direction Inbound `
                        -Protocol TCP `
                        -LocalPort '29500-29520' `
                        -RemoteAddress $clusterPrivateSubnets `
                        -Action Allow `
                        -Profile Any `
                        -Description "Offload Cluster distributed training TCP ports 29500-29520" `
                        -ErrorAction Stop | Out-Null
                    if ($addedList -notcontains $trainRangeRule) { [void]$addedList.Add($trainRangeRule); $baselineDirty = $true }
                    $changes++
                    $warnings += "Self-healed firewall rule $trainRangeRule via recreate."
                }
            }
        } catch {
            $errors += "Could not configure rule ${trainRangeRule}: $_"
        }
    }

    $repoRoot = Split-Path -Parent $scriptRoot
    $userLocalAide = Join-Path $env:USERPROFILE 'local-aide'
    $programRuleSpecs = @(
        @{ Name = "$RulePrefix-Prog-oflo-mcp"; Paths = @((Join-Path $userLocalAide 'bin\oflo-mcp.exe'), (Join-Path $repoRoot 'rust\bin\oflo-mcp.exe'), (Join-Path $repoRoot 'oflo-mcp.exe')) },
        @{ Name = "$RulePrefix-Prog-oflo-node"; Paths = @((Join-Path $userLocalAide 'bin\oflo-node.exe'), (Join-Path $repoRoot 'rust\bin\oflo-node.exe'), (Join-Path $repoRoot 'oflo-node.exe'), (Join-Path $repoRoot 'dist-node\oflo-node.exe')) },
        @{ Name = "$RulePrefix-Prog-jstack-router"; Paths = @((Join-Path $userLocalAide 'bin\jstack-router.exe'), (Join-Path $repoRoot 'rust\bin\jstack-router.exe'), (Join-Path $repoRoot 'dist\jstack-router.exe'), (Join-Path $userLocalAide 'engine\jstack-router.exe')) },
        @{ Name = "$RulePrefix-Prog-oflo-engine"; Paths = @((Join-Path $userLocalAide 'bin\oflo-engine.exe'), (Join-Path $repoRoot 'rust\bin\oflo-engine.exe'), (Join-Path $repoRoot 'dist\oflo-engine.exe'), (Join-Path $userLocalAide 'engine\oflo-engine.exe')) },
        @{ Name = "$RulePrefix-Prog-oflo-rpc"; Paths = @((Join-Path $userLocalAide 'bin\oflo-rpc.exe'), (Join-Path $repoRoot 'rust\bin\oflo-rpc.exe'), (Join-Path $repoRoot 'dist-node\oflo-rpc.exe'), (Join-Path $userLocalAide 'engine\oflo-rpc.exe')) },
        @{ Name = "$RulePrefix-Prog-oflo-verifyd"; Paths = @((Join-Path $userLocalAide 'bin\oflo-verifyd.exe'), (Join-Path $repoRoot 'rust\bin\oflo-verifyd.exe')) },
        @{ Name = "$RulePrefix-Prog-llama-server"; Paths = @((Join-Path $userLocalAide 'engine\llama-server.exe'), (Join-Path $userLocalAide 'llama-cpp\llama-server.exe'), (Join-Path $userLocalAide 'bin\llama-server.exe')) },
        @{ Name = "$RulePrefix-Prog-rpc-server"; Paths = @((Join-Path $userLocalAide 'engine\rpc-server.exe'), (Join-Path $userLocalAide 'engine\ggml-rpc-server.exe'), (Join-Path $userLocalAide 'llama-cpp\rpc-server.exe'), 'C:\OfloClusterWorker\engine\rpc-server.exe') },
        @{ Name = "$RulePrefix-Prog-Oflo"; Paths = @((Join-Path $repoRoot 'Oflo.exe'), (Join-Path $repoRoot 'dist\Oflo.exe')) },
        @{ Name = "$RulePrefix-Prog-OfloNode"; Paths = @((Join-Path $repoRoot 'OfloNode.exe'), (Join-Path $repoRoot 'dist-node\OfloNode.exe')) },
        @{ Name = "$RulePrefix-Prog-PythonVenv"; Paths = @((Join-Path $repoRoot 'local-aide\training-staging\.venv\Scripts\python.exe'), (Join-Path $userLocalAide 'training-staging\.venv\Scripts\python.exe'), (Join-Path $env:USERPROFILE 'oflo\training\.venv\Scripts\python.exe')) }
    )
    foreach ($pr in $programRuleSpecs) {
        $progPath = $pr.Paths | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1
        if (-not $progPath) { continue }
        $ruleName = $pr.Name
        $existingProg = Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue
        if ($simOnly) {
            Write-Host "[DryRun] Would ensure program firewall rule $ruleName ($progPath, Profile Any, RFC1918+169.254/16)" -ForegroundColor Cyan
            $changes++
            continue
        }
        try {
            if (-not $existingProg) {
                New-NetFirewallRule `
                    -DisplayName $ruleName `
                    -Direction Inbound `
                    -Program $progPath `
                    -RemoteAddress $clusterPrivateSubnets `
                    -Action Allow `
                    -Profile Any `
                    -Description "Offload Cluster program allow rule for $progPath" `
                    -ErrorAction Stop | Out-Null
                if ($addedList -notcontains $ruleName) { [void]$addedList.Add($ruleName); $baselineDirty = $true }
                $changes++
            } else {
                Set-NetFirewallRule -DisplayName $ruleName -Enabled True -Program $progPath -Profile Any -Action Allow -ErrorAction Stop | Out-Null
                $existingProg | Get-NetFirewallAddressFilter -ErrorAction SilentlyContinue | Set-NetFirewallAddressFilter -RemoteAddress $clusterPrivateSubnets -ErrorAction SilentlyContinue | Out-Null
            }
        } catch {
            $errors += "Could not configure program rule ${ruleName}: $_"
        }
    }
    $baseline['firewallRulesAdded'] = @($addedList.ToArray())

    # Detect non-Oflo port squatters on required cluster ports
    $portSquatters = @(Get-ServerModePortSquatters -CheckPorts @($effectivePorts.ToArray()))
    foreach ($sq in $portSquatters) {
        $warnings += "Port squatter detected on $($sq['protocol'])/$($sq['port']): $($sq['process']) (PID $($sq['pid']), $($sq['address']))"
    }

    # Post-apply rule state verification (non-DryRun)
    if (-not $simOnly) {
        foreach ($port in $effectivePorts) {
            $ruleName = "$RulePrefix-$port"
            $chk = Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($null -eq $chk -or $chk.Enabled -ne 'True' -or $chk.Action -ne 'Allow' -or $chk.Profile -ne 'Any') {
                $verified = $false
                $errors += "Post-apply verification failed for firewall rule $ruleName."
            }
        }
        $chkTrain = Get-NetFirewallRule -DisplayName $trainRangeRule -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($null -eq $chkTrain -or $chkTrain.Enabled -ne 'True' -or $chkTrain.Action -ne 'Allow' -or $chkTrain.Profile -ne 'Any') {
            $verified = $false
            $errors += "Post-apply verification failed for firewall rule $trainRangeRule."
        }
    }
}

if ($baselineDirty -and -not $simOnly) {
    Write-BaselineSnapshot -StateDir $StateDir -Baseline $baseline
}

$status = if ($errors.Count -gt 0) { 'Failed' } elseif ($changes -gt 0) { 'Applied' } else { 'Unchanged' }
return [ordered]@{
    status        = $status
    changes       = $changes
    verified      = $verified
    portSquatters = $portSquatters
    warnings      = $warnings
    errors        = $errors
}
