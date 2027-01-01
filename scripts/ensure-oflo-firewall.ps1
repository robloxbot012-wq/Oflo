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
    @{ Name = 'Oflo Cluster RPC Backend (50053)';      Port = '50053';       Proto = 'TCP' },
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

function Get-OfloPortSquatters {
    $squatters = New-Object System.Collections.ArrayList
    $expectedOfloProcPattern = '^(jstack-router|oflo-engine|oflo-rpc|oflo-node|oflo-mcp|oflo-verifyd|oflo|oflonode|ollama|llama-server|rpc-server)$'
    $tcpPorts = @(11434, 11435, 11436, 11438, 11440, 11441, 11442, 50052)
    $udpPorts = @(11437)

    $procNameCache = @{}
    try {
        foreach ($p in @(Get-Process -ErrorAction SilentlyContinue)) {
            if ($null -ne $p) { $procNameCache[[int]$p.Id] = [string]$p.ProcessName }
        }
    } catch {}

    try {
        $tcpListeners = @(Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Where-Object { $tcpPorts -contains [int]$_.LocalPort })
        $seen = New-Object 'System.Collections.Generic.HashSet[string]'
        foreach ($conn in $tcpListeners) {
            $ownerPid = [int]$conn.OwningProcess
            if ($ownerPid -le 4) { continue }
            $pName = if ($procNameCache.ContainsKey($ownerPid)) { $procNameCache[$ownerPid] } else { "PID-$ownerPid" }
            if ($pName -match $expectedOfloProcPattern) { continue }
            $key = "TCP:$($conn.LocalPort):$ownerPid"
            if ($seen.Add($key)) {
                [void]$squatters.Add([ordered]@{
                    protocol = 'TCP'
                    port     = [int]$conn.LocalPort
                    pid      = $ownerPid
                    process  = $pName
                    address  = [string]$conn.LocalAddress
                })
            }
        }
    } catch {}

    try {
        $udpEndpoints = @(Get-NetUDPEndpoint -ErrorAction SilentlyContinue | Where-Object { $udpPorts -contains [int]$_.LocalPort })
        $seenUdp = New-Object 'System.Collections.Generic.HashSet[string]'
        foreach ($ep in $udpEndpoints) {
            $ownerPid = [int]$ep.OwningProcess
            if ($ownerPid -le 4) { continue }
            $pName = if ($procNameCache.ContainsKey($ownerPid)) { $procNameCache[$ownerPid] } else { "PID-$ownerPid" }
            if ($pName -match $expectedOfloProcPattern) { continue }
            $key = "UDP:$($ep.LocalPort):$ownerPid"
            if ($seenUdp.Add($key)) {
                [void]$squatters.Add([ordered]@{
                    protocol = 'UDP'
                    port     = [int]$ep.LocalPort
                    pid      = $ownerPid
                    process  = $pName
                    address  = [string]$ep.LocalAddress
                })
            }
        }
    } catch {}

    return @($squatters.ToArray())
}

function Write-PortSquatterDiagnostics {
    param([object[]]$Squatters)
    foreach ($sq in @($Squatters)) {
        if ($null -eq $sq) { continue }
        Write-Output ("OFLO_PORT_SQUATTER={0}/{1} PID={2} PROCESS={3} ADDR={4}" -f $sq['protocol'], $sq['port'], $sq['pid'], $sq['process'], $sq['address'])
    }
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

$squatters = @(Get-OfloPortSquatters)

if ($CheckOnly) {
    # Guard against legacy v8.1.1 apply-oflo-update.ps1 hanging forever on -Verb RunAs -Wait before relaunching Oflo.exe;
    # v8.2.0+ Oflo.exe runs FirewallHelper asynchronously right after launch.
    try {
        $selfProc = Get-CimInstance Win32_Process -Filter "ProcessId=$PID" -ErrorAction SilentlyContinue
        if ($selfProc -and $selfProc.ParentProcessId) {
            $parentProc = Get-CimInstance Win32_Process -Filter "ProcessId=$($selfProc.ParentProcessId)" -ErrorAction SilentlyContinue
            if ($parentProc -and $parentProc.CommandLine -match 'apply-oflo-update\.ps1') {
                Write-Output "OFLO_FIREWALL_DEFERRED_TO_POST_RELAUNCH=True"
                exit 0
            }
        }
    } catch {}

    Write-PortSquatterDiagnostics -Squatters $squatters
    if (Test-OfloFirewallReady) {
        Write-Output "OFLO_FIREWALL_READY=True"
        exit 0
    } else {
        Write-Output "OFLO_FIREWALL_READY=False"
        exit 2
    }
}

if (Test-OfloFirewallReady) {
    Write-PortSquatterDiagnostics -Squatters $squatters
    Write-Output "OFLO_FIREWALL_ALREADY_CONFIGURED"
    exit 0
}

if (-not (Test-IsAdmin)) {
    if ($ElevateIfNeeded) {
        $argList = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$PSCommandPath`"")
        if (-not [string]::IsNullOrWhiteSpace($InstallRoot)) {
            $argList += @('-InstallRoot', "`"$InstallRoot`"")
        }
        try {
            $proc = Start-Process -FilePath 'powershell.exe' -ArgumentList $argList -Verb RunAs -PassThru -Wait
            if ($null -eq $proc) {
                Write-Error "Elevated firewall configuration did not start."
                exit 5
            }
            exit $proc.ExitCode
        } catch {
            Write-Error "UAC elevation cancelled or failed: $($_.Exception.Message)"
            exit 5
        }
    }
    Write-Error "Administrator privileges required to configure Windows Firewall rules. Re-run with -ElevateIfNeeded."
    exit 5
}

$applyErrors = New-Object 'System.Collections.Generic.List[string]'

# 1. Remove any conflicting inbound Block rules for Oflo executables (Windows Firewall evaluates Block before Allow!)
$removedBlocks = 0
foreach ($br in (Get-ConflictingOfloBlockRules)) {
    try {
        Remove-NetFirewallRule -Name $br.Name -ErrorAction Stop
        $removedBlocks++
    } catch {
        $applyErrors.Add("Failed to remove conflicting Block rule '$($br.DisplayName)': $($_.Exception.Message)")
    }
}

# 2. Ensure all RFC1918 + link-local Profile=Any inbound port rules (with self-healing recreate on partial/corrupt rule failure)
$recreatedRules = 0
foreach ($pr in $portRules) {
    try {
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
            try {
                Set-NetFirewallRule -DisplayName $pr.Name -Enabled True -Profile Any -Action Allow -ErrorAction Stop | Out-Null
                $existing | Get-NetFirewallAddressFilter -ErrorAction Stop | Set-NetFirewallAddressFilter -RemoteAddress $clusterSubnets -ErrorAction Stop | Out-Null
            } catch {
                # Self-heal corrupt or mismatched existing rule by removing and recreating cleanly
                Remove-NetFirewallRule -DisplayName $pr.Name -ErrorAction SilentlyContinue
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
                $recreatedRules++
            }
        }
    } catch {
        $applyErrors.Add("Failed to configure port rule '$($pr.Name)': $($_.Exception.Message)")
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

# 4. Post-apply rule state verification & port squatter diagnostics
Write-PortSquatterDiagnostics -Squatters $squatters
$verified = Test-OfloFirewallReady
if ($applyErrors.Count -gt 0 -or -not $verified) {
    foreach ($err in $applyErrors) {
        Write-Warning "[ensure-oflo-firewall] $err"
    }
    Write-Output "OFLO_FIREWALL_APPLIED=False VERIFIED=$verified REMOVED_BLOCKS=$removedBlocks RECREATED=$recreatedRules ERRORS=$($applyErrors.Count) SQUATTERS=$($squatters.Count)"
    exit 3
}

Write-Output "OFLO_FIREWALL_APPLIED=True VERIFIED=True REMOVED_BLOCKS=$removedBlocks RECREATED=$recreatedRules SQUATTERS=$($squatters.Count)"
exit 0
