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
    $clusterDirectPorts = @(11438, 11442, 50052)
    $effectivePorts = New-Object System.Collections.ArrayList
    foreach ($p in $Ports) { if ($effectivePorts -notcontains [int]$p) { [void]$effectivePorts.Add([int]$p) } }
    foreach ($cp in $clusterDirectPorts) { if ($effectivePorts -notcontains $cp) { [void]$effectivePorts.Add($cp) } }

    foreach ($port in $effectivePorts) {
        $proto = if ($port -eq 11437) { 'UDP' } else { 'TCP' }
        $isClusterDirect = $clusterDirectPorts -contains [int]$port
        $ruleName = "$RulePrefix-$port"
        $existing = Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue
        if ($existing) { continue }
        if ($simOnly) {
            if ($isClusterDirect) {
                Write-Host "[DryRun] Would add subnet-scoped direct-Ethernet $proto firewall rule $ruleName (port $port, Profile Any, RFC1918+169.254/16)" -ForegroundColor Cyan
            } else {
                Write-Host "[DryRun] Would add Private $proto firewall rule $ruleName (port $port)" -ForegroundColor Cyan
            }
            $changes++
            continue
        }
        try {
            if ($isClusterDirect) {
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
            } else {
                New-NetFirewallRule `
                    -DisplayName $ruleName `
                    -Direction Inbound `
                    -Protocol $proto `
                    -LocalPort $port `
                    -Action Allow `
                    -Profile Private `
                    -Description "Offload Server Mode LAN access for $proto/$port" `
                    -ErrorAction Stop | Out-Null
            }
            if ($addedList -notcontains $ruleName) { [void]$addedList.Add($ruleName); $baselineDirty = $true }
            $changes++
        } catch {
            $errors += "Could not add rule ${ruleName}: $_"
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
