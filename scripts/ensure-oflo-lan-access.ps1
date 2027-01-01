#Requires -Version 5.1
<#
.SYNOPSIS
    Idempotently writes and verifies Oflo application-level LAN access policy:
    explicit bind addresses plus an RFC1918 + link-local peer allowlist.
.DESCRIPTION
    Oflo listeners bind to discovered private LAN / Direct-Ethernet addresses
    (or loopback for solo), and accept peers only when LanAddressPolicy /
    lan_policy allowlists match.
.PARAMETER CheckOnly
    Read-only check. Exits 0 if the policy file is present and bind addresses are allowlisted; exits 2 otherwise.
.PARAMETER InstallRoot
    Optional install root used only to locate the policy file directory.
#>
[CmdletBinding()]
param(
    [switch]$CheckOnly,
    [string]$InstallRoot = ""
)

$ErrorActionPreference = 'Stop'

$clusterSubnets = @('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16', '169.254.0.0/16', '127.0.0.0/8')
$lanListenPorts = @(11434, 11435, 11437, 11438, 11440, 11442, 50052, 29500, 29510, 29520)

function Get-LanAccessPolicyPath {
    if (-not [string]::IsNullOrWhiteSpace($InstallRoot)) {
        return (Join-Path $InstallRoot 'lan-access-policy.json')
    }
    $homeDir = $env:USERPROFILE
    if ([string]::IsNullOrWhiteSpace($homeDir)) { $homeDir = $HOME }
    return (Join-Path $homeDir 'oflo\lan-access-policy.json')
}

function Test-Ipv4InCidr {
    param([string]$Ip, [string]$Cidr)
    try {
        $parts = $Cidr.Split('/')
        $net = [System.Net.IPAddress]::Parse($parts[0]).GetAddressBytes()
        $addr = [System.Net.IPAddress]::Parse($Ip).GetAddressBytes()
        if ($net.Length -ne 4 -or $addr.Length -ne 4) { return $false }
        $prefix = [int]$parts[1]
        $mask = [uint32]0
        if ($prefix -gt 0) {
            $mask = [uint32]([math]::Pow(2, 32) - [math]::Pow(2, (32 - $prefix)))
        }
        $netVal = [uint32](($net[0] -shl 24) -bor ($net[1] -shl 16) -bor ($net[2] -shl 8) -bor $net[3])
        $addrVal = [uint32](($addr[0] -shl 24) -bor ($addr[1] -shl 16) -bor ($addr[2] -shl 8) -bor $addr[3])
        return (($addrVal -band $mask) -eq ($netVal -band $mask))
    } catch {
        return $false
    }
}

function Test-AllowlistedPeerIp {
    param([string]$Ip)
    if ([string]::IsNullOrWhiteSpace($Ip)) { return $false }
    if ($Ip -eq '::1') { return $true }
    foreach ($cidr in $clusterSubnets) {
        if (Test-Ipv4InCidr -Ip $Ip -Cidr $cidr) { return $true }
    }
    return $false
}

function Get-ExplicitLanBindAddresses {
    $found = New-Object System.Collections.ArrayList
    try {
        $nics = [System.Net.NetworkInformation.NetworkInterface]::GetAllNetworkInterfaces()
        foreach ($nic in $nics) {
            if ($nic.OperationalStatus -ne 'Up') { continue }
            $name = [string]$nic.Name + ' ' + [string]$nic.Description
            if ($name -match '(?i)(vEthernet|WSL|Docker|Hyper-V|Tailscale|ZeroTier|Loopback|VirtualBox|VMware|TAP-Windows|Wintun|WireGuard|OpenVPN|NordLynx|Bluetooth)') {
                continue
            }
            foreach ($ua in $nic.GetIPProperties().UnicastAddresses) {
                if ($ua.Address.AddressFamily -ne [System.Net.Sockets.AddressFamily]::InterNetwork) { continue }
                $ip = [string]$ua.Address
                if (Test-AllowlistedPeerIp -Ip $ip) {
                    if (-not $found.Contains($ip)) { [void]$found.Add($ip) }
                }
            }
        }
    } catch {}
    if (-not $found.Contains('127.0.0.1')) { [void]$found.Add('127.0.0.1') }
    return @($found.ToArray())
}

function Test-LanAccessPolicyReady {
    $path = Get-LanAccessPolicyPath
    if (-not (Test-Path -LiteralPath $path)) { return $false }
    try {
        $raw = Get-Content -LiteralPath $path -Raw -Encoding UTF8
        $obj = $raw | ConvertFrom-Json
        if ($null -eq $obj) { return $false }
        $binds = @($obj.bindAddresses)
        if ($binds.Count -eq 0) { return $false }
        foreach ($b in $binds) {
            if (-not (Test-AllowlistedPeerIp -Ip ([string]$b))) { return $false }
        }
        $allow = @($obj.peerAllowlist)
        foreach ($req in @('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16', '169.254.0.0/16')) {
            if ($allow -notcontains $req) { return $false }
        }
        return $true
    } catch {
        return $false
    }
}

if ($CheckOnly) {
    if (Test-LanAccessPolicyReady) {
        Write-Output 'OFLO_LAN_ACCESS_READY=True'
        exit 0
    }
    Write-Output 'OFLO_LAN_ACCESS_READY=False'
    exit 2
}

$bindAddresses = @(Get-ExplicitLanBindAddresses)
$policy = [ordered]@{
    bindAddresses  = $bindAddresses
    peerAllowlist  = @('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16', '169.254.0.0/16', '127.0.0.0/8')
    lanListenPorts = $lanListenPorts
    loopbackOnlyPorts = @(11436, 11439, 11441, 50053)
    updatedAtUtc   = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
}

$path = Get-LanAccessPolicyPath
$dir = Split-Path -Parent $path
if (-not (Test-Path -LiteralPath $dir)) {
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
}
$json = $policy | ConvertTo-Json -Depth 5
Set-Content -LiteralPath $path -Value $json -Encoding UTF8
Write-Output ("OFLO_LAN_ACCESS_WRITTEN=" + $path)
Write-Output ("OFLO_LAN_BIND_ADDRESSES=" + ($bindAddresses -join ','))
exit 0
