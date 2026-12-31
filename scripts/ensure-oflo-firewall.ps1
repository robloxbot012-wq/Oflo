#Requires -Version 5.1
<#
.SYNOPSIS
    Idempotently ensures Windows Firewall allows Oflo & OfloNode LAN/Cluster traffic across ALL profiles (Private, Public, Domain)
    scoped strictly to RFC1918 + RFC3927 link-local subnets, and removes any conflicting inbound Block rules for Oflo binaries.
.PARAMETER CheckOnly
    Read-only check (no admin required). Exits 0 if all required rules are present and no conflicting Block rules exist; exits 2 otherwise.
.PARAMETER ElevateIfNeeded
    If not running as Administrator and -CheckOnly finds missing/conflicting rules, self-elevates once via UAC (Start-Process -Verb RunAs).
#>
[CmdletBinding()]
param(
    [switch]$CheckOnly,
    [switch]$ElevateIfNeeded,
    [string]$InstallRoot = ""
)

$ErrorActionPreference = 'Stop'

$clusterSubnets = @('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16', '169.254.0.0/16')
$ofloExePattern = '(jstack-router|oflo-engine|oflo-rpc|oflo-node|oflo-mcp|oflo-verifyd|oflo|oflonode)\.exe$'

$portRules = @(
    @{ Name = 'Oflo Router API (11434)';               Port = '11434';       Proto = 'TCP' },
    @{ Name = 'Oflo Monitor Control (11435)';          Port = '11435';       Proto = 'TCP' },
    @{ Name = 'Oflo Engine (11436)';                   Port = '11436';       Proto = 'TCP' },
    @{ Name = 'Oflo LAN Discovery (11437 UDP)';        Port = '11437';       Proto = 'UDP' },
    @{ Name = 'Oflo Cluster Control Plane (11438)';    Port = '11438';       Proto = 'TCP' },
    @{ Name = 'Oflo Cluster Helper Draft (11440)';     Port = '11440';       Proto = 'TCP' },
    @{ Name = 'Oflo Cluster Verifyd (11441)';          Port = '11441';       Proto = 'TCP' },
    @{ Name = 'Oflo Cluster Slot Guard (11442)';       Port = '11442';       Proto = 'TCP' },
    @{ Name = 'Oflo Cluster RPC Guard (50052)';        Port = '50052';       Proto = 'TCP' },
    @{ Name = 'Oflo Pipeline Training (29500-29520)';  Port = '29500-29520'; Proto = 'TCP' }
)

function Test-IsAdmin {
    try {
        $id = [Security.Principal.WindowsIdentity]::GetCurrent()
        $p = New-Object Security.Principal.WindowsPrincipal($id)
        return $p.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
    } catch { return $false }
}

function Get-ConflictingOfloBlockRules {
    $conflicts = New-Object System.Collections.ArrayList
    try {
        $blockRules = Get-NetFirewallRule -Direction Inbound -Action Block -Enabled True -ErrorAction SilentlyContinue
        foreach ($br in $blockRules) {
            try {
                $af = $br | Get-NetFirewallApplicationFilter -ErrorAction SilentlyContinue
                if ($af -and $af.Program -and ($af.Program -match $ofloExePattern)) {
                    [void]$conflicts.Add($br)
                }
            } catch {}
        }
    } catch {}
    return $conflicts
}

function Test-OfloFirewallReady {
    foreach ($pr in $portRules) {
        $existing = Get-NetFirewallRule -DisplayName $pr.Name -ErrorAction SilentlyContinue | Select-Object -First 1
        if (-not $existing) { return $false }
        if ($existing.Enabled -ne 'True' -or $existing.Action -ne 'Allow' -or $existing.Profile -ne 'Any') { return $false }
    }
    $conflicts = Get-ConflictingOfloBlockRules
    if ($conflicts.Count -gt 0) { return $false }
    return $true
}

if ($CheckOnly) {
    if (Test-OfloFirewallReady) {
        Write-Output "OFLO_FIREWALL_READY=True"
        exit 0
    } else {
        Write-Output "OFLO_FIREWALL_READY=False"
        exit 2
    }
}

if (Test-OfloFirewallReady) {
    Write-Output "OFLO_FIREWALL_ALREADY_CONFIGURED"
    exit 0
}

if (-not (Test-IsAdmin)) {
    if ($ElevateIfNeeded) {
        $argList = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$PSCommandPath`"")
        if (-not [string]::IsNullOrWhiteSpace($InstallRoot)) {
            $argList += @('-InstallRoot', "`"$InstallRoot`"")
        }
        $proc = Start-Process -FilePath 'powershell.exe' -ArgumentList $argList -Verb RunAs -PassThru -Wait
        exit $proc.ExitCode
    }
    Write-Error "Administrator privileges required to configure Windows Firewall rules. Re-run with -ElevateIfNeeded."
    exit 5
}

# 1. Remove any conflicting inbound Block rules for Oflo executables (Windows Firewall evaluates Block before Allow!)
$removedBlocks = 0
foreach ($br in (Get-ConflictingOfloBlockRules)) {
    try {
        Remove-NetFirewallRule -Name $br.Name -ErrorAction Stop
        $removedBlocks++
    } catch {}
}

# 2. Ensure all RFC1918 + link-local Profile=Any inbound port rules
foreach ($pr in $portRules) {
    $existing = Get-NetFirewallRule -DisplayName $pr.Name -ErrorAction SilentlyContinue
    if (-not $existing) {
        New-NetFirewallRule `
            -DisplayName $pr.Name `
            -Direction Inbound `
            -Action Allow `
            -Protocol $pr.Proto `
            -LocalPort $pr.Port `
            -RemoteAddress $clusterSubnets `
            -Profile Any `
            -Description "Oflo LAN/Cluster allow rule ($($pr.Proto)/$($pr.Port), RFC1918+link-local)" `
            -ErrorAction Stop | Out-Null
    } else {
        Set-NetFirewallRule -DisplayName $pr.Name -Enabled True -Profile Any -Action Allow -ErrorAction Stop | Out-Null
        $existing | Get-NetFirewallAddressFilter -ErrorAction SilentlyContinue | Set-NetFirewallAddressFilter -RemoteAddress $clusterSubnets -ErrorAction SilentlyContinue | Out-Null
    }
}

# 3. Ensure program-level Allow rules for every installed Oflo executable
$userLocalAide = Join-Path $env:USERPROFILE 'local-aide'
$searchRoots = New-Object System.Collections.ArrayList
if (-not [string]::IsNullOrWhiteSpace($InstallRoot) -and (Test-Path -LiteralPath $InstallRoot)) {
    [void]$searchRoots.Add($InstallRoot)
}
$scriptParent = Split-Path -Parent $PSScriptRoot
if ($scriptParent -and (Test-Path -LiteralPath $scriptParent)) { [void]$searchRoots.Add($scriptParent) }
if (Test-Path -LiteralPath $userLocalAide) { [void]$searchRoots.Add($userLocalAide) }

$progNames = @(
    @{ Rule = 'Oflo Program Allow - jstack-router.exe'; Exe = 'jstack-router.exe' },
    @{ Rule = 'Oflo Program Allow - oflo-engine.exe';   Exe = 'oflo-engine.exe' },
    @{ Rule = 'Oflo Program Allow - oflo-rpc.exe';      Exe = 'oflo-rpc.exe' },
    @{ Rule = 'Oflo Program Allow - oflo-node.exe';     Exe = 'oflo-node.exe' },
    @{ Rule = 'Oflo Program Allow - oflo-mcp.exe';      Exe = 'oflo-mcp.exe' },
    @{ Rule = 'Oflo Program Allow - Oflo.exe';          Exe = 'Oflo.exe' },
    @{ Rule = 'Oflo Program Allow - OfloNode.exe';      Exe = 'OfloNode.exe' }
)
foreach ($pn in $progNames) {
    $candidates = @()
    foreach ($root in $searchRoots) {
        $candidates += @(
            (Join-Path $root $pn.Exe),
            (Join-Path $root ("bin\" + $pn.Exe)),
            (Join-Path $root ("rust\bin\" + $pn.Exe)),
            (Join-Path $root ("engine\" + $pn.Exe))
        )
    }
    $foundExe = $candidates | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1
    if (-not $foundExe) { continue }
    $existingPf = Get-NetFirewallRule -DisplayName $pn.Rule -ErrorAction SilentlyContinue
    if (-not $existingPf) {
        New-NetFirewallRule -DisplayName $pn.Rule -Direction Inbound -Action Allow -Program $foundExe -RemoteAddress $clusterSubnets -Profile Any -ErrorAction SilentlyContinue | Out-Null
    } else {
        Set-NetFirewallRule -DisplayName $pn.Rule -Enabled True -Program $foundExe -Profile Any -Action Allow -ErrorAction SilentlyContinue | Out-Null
        $existingPf | Get-NetFirewallAddressFilter -ErrorAction SilentlyContinue | Set-NetFirewallAddressFilter -RemoteAddress $clusterSubnets -ErrorAction SilentlyContinue | Out-Null
    }
}

Write-Output "OFLO_FIREWALL_APPLIED=True REMOVED_BLOCKS=$removedBlocks"
exit 0
