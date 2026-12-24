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
    $clusterAllPorts = @(11434, 11435, 11437, 11438, 11440, 11442, 29500, 50052)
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
                Set-NetFirewallRule -DisplayName $ruleName -Profile Any -Action Allow -ErrorAction Stop | Out-Null
                $existing | Get-NetFirewallAddressFilter -ErrorAction SilentlyContinue | Set-NetFirewallAddressFilter -RemoteAddress $clusterPrivateSubnets -ErrorAction SilentlyContinue | Out-Null
            }
        } catch {
            $errors += "Could not configure rule ${ruleName}: $_"
        }
    }

    $repoRoot = Split-Path -Parent $scriptRoot
    $programRuleSpecs = @(
        @{ Name = "$RulePrefix-Prog-oflo-mcp"; Paths = @((Join-Path $repoRoot 'rust\bin\oflo-mcp.exe'), (Join-Path $repoRoot 'oflo-mcp.exe')) },
        @{ Name = "$RulePrefix-Prog-oflo-node"; Paths = @((Join-Path $repoRoot 'rust\bin\oflo-node.exe'), (Join-Path $repoRoot 'oflo-node.exe'), (Join-Path $repoRoot 'dist-node\oflo-node.exe')) },
        @{ Name = "$RulePrefix-Prog-Oflo"; Paths = @((Join-Path $repoRoot 'Oflo.exe'), (Join-Path $repoRoot 'dist\Oflo.exe')) },
        @{ Name = "$RulePrefix-Prog-OfloNode"; Paths = @((Join-Path $repoRoot 'OfloNode.exe'), (Join-Path $repoRoot 'dist-node\OfloNode.exe')) },
        @{ Name = "$RulePrefix-Prog-PythonVenv"; Paths = @((Join-Path $repoRoot 'local-aide\training-staging\.venv\Scripts\python.exe')) }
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
                Set-NetFirewallRule -DisplayName $ruleName -Program $progPath -Profile Any -Action Allow -ErrorAction Stop | Out-Null
                $existingProg | Get-NetFirewallAddressFilter -ErrorAction SilentlyContinue | Set-NetFirewallAddressFilter -RemoteAddress $clusterPrivateSubnets -ErrorAction SilentlyContinue | Out-Null
            }
        } catch {
            $errors += "Could not configure program rule ${ruleName}: $_"
        }
    }
    $baseline['firewallRulesAdded'] = @($addedList.ToArray())
}

if ($baselineDirty -and -not $simOnly) {
    Write-BaselineSnapshot -StateDir $StateDir -Baseline $baseline
}

$status = if ($errors.Count -gt 0) { 'Failed' } elseif ($changes -gt 0) { 'Applied' } else { 'Unchanged' }
return [ordered]@{
    status   = $status
    changes  = $changes
    warnings = $warnings
    errors   = $errors
}
