#Requires -Version 5.1
<#
.SYNOPSIS
    Records Server Mode application-level LAN access: explicit bind addresses,
    peer allowlist CIDRs, and listen-port squatter checks.
.DESCRIPTION
    Records explicit bind addresses, peer allowlist CIDRs, and listen-port squatter checks.
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [int[]]$Ports,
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
if (-not $Ports -or $Ports.Count -eq 0) {
    if ($cfg.Contains('lanListenPorts') -and $null -ne $cfg['lanListenPorts']) {
        $Ports = @($cfg['lanListenPorts'] | ForEach-Object { [int]$_ })
    } else {
        $Ports = @(11434, 11435, 11437, 11438, 50052)
    }
}

$simOnly = [bool]($DryRun -or $WhatIfPreference)
$baseline = Read-BaselineSnapshot -StateDir $StateDir
$baselineDirty = $false
$changes = 0
$warnings = @()
$errors = @()
$portSquatters = @()
$verified = $true
$clusterPrivateSubnets = @('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16', '169.254.0.0/16')
$loopbackOnlyPorts = @(11436, 11439, 11440, 11441, 50053)

function Get-ServerModePortSquatters {
    param([int[]]$CheckPorts)
    $found = New-Object System.Collections.ArrayList
    $ofloProcRx = '^(jstack-router|oflo-engine|oflo-rpc|oflo-mcp|oflo-verifyd|oflo)$'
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

function Get-ExplicitLanBindAddresses {
    $found = New-Object System.Collections.ArrayList
    try {
        foreach ($nic in [System.Net.NetworkInformation.NetworkInterface]::GetAllNetworkInterfaces()) {
            if ($nic.OperationalStatus -ne 'Up') { continue }
            $label = ([string]$nic.Name + ' ' + [string]$nic.Description)
            if ($label -match '(?i)(vEthernet|WSL|Docker|Hyper-V|Tailscale|ZeroTier|VirtualBox|VMware|TAP-Windows|Wintun|WireGuard)') { continue }
            foreach ($ua in $nic.GetIPProperties().UnicastAddresses) {
                if ($ua.Address.AddressFamily -ne [System.Net.Sockets.AddressFamily]::InterNetwork) { continue }
                $b = $ua.Address.GetAddressBytes()
                $ok = ($b[0] -eq 10) -or ($b[0] -eq 172 -and $b[1] -ge 16 -and $b[1] -le 31) -or ($b[0] -eq 192 -and $b[1] -eq 168) -or ($b[0] -eq 169 -and $b[1] -eq 254) -or ($b[0] -eq 127)
                if ($ok) {
                    $ip = [string]$ua.Address
                    if (-not $found.Contains($ip)) { [void]$found.Add($ip) }
                }
            }
        }
    } catch {}
    if (-not $found.Contains('127.0.0.1')) { [void]$found.Add('127.0.0.1') }
    return @($found.ToArray())
}

$policyPath = Join-Path $StateDir 'lan-access-policy.json'

if ($Remove) {
    if ($simOnly) {
        Write-Host "[DryRun] Would remove LAN access policy $policyPath" -ForegroundColor Cyan
        $changes++
    } elseif (Test-Path -LiteralPath $policyPath) {
        Remove-Item -LiteralPath $policyPath -Force
        $changes++
        $baselineDirty = $true
    }
    if (-not $simOnly) { $baseline['lanAccessPolicyApplied'] = $false }
} else {
    foreach ($p in $Ports) {
        if ($loopbackOnlyPorts -contains [int]$p) {
            $errors += "LAN listen ports must not include loopback-only port $p."
            $verified = $false
        }
    }
    $bindAddresses = @(Get-ExplicitLanBindAddresses)
    $policy = [ordered]@{
        bindAddresses     = $bindAddresses
        peerAllowlist     = $clusterPrivateSubnets
        lanListenPorts    = @($Ports)
        loopbackOnlyPorts = $loopbackOnlyPorts
        updatedAtUtc      = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    }
    if ($simOnly) {
        Write-Host "[DryRun] Would write LAN access policy with bind addresses: $($bindAddresses -join ', ')" -ForegroundColor Cyan
        $changes++
    } else {
        if (-not (Test-Path -LiteralPath $StateDir)) {
            New-Item -ItemType Directory -Path $StateDir -Force | Out-Null
        }
        ($policy | ConvertTo-Json -Depth 5) | Set-Content -LiteralPath $policyPath -Encoding UTF8
        $changes++
        $baseline['lanAccessPolicyApplied'] = $true
        $baselineDirty = $true
        if (-not (Test-Path -LiteralPath $policyPath)) {
            $verified = $false
            $errors += 'Post-apply verification failed: LAN access policy file missing.'
        }
    }

    $portSquatters = @(Get-ServerModePortSquatters -CheckPorts @($Ports))
    foreach ($sq in $portSquatters) {
        $warnings += "Port squatter detected on $($sq['protocol'])/$($sq['port']): $($sq['process']) (PID $($sq['pid']), $($sq['address']))"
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
    bindAddresses = @(Get-ExplicitLanBindAddresses)
    peerAllowlist = $clusterPrivateSubnets
    warnings      = $warnings
    errors        = $errors
}
