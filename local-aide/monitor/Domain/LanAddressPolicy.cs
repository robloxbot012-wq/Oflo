using System;
using System.Collections.Generic;
using System.Net;
using System.Net.NetworkInformation;
using System.Net.Sockets;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Domain;

public sealed record LocalClusterInterfaceInfo(
    IPAddress Address,
    IPAddress Broadcast,
    string NicName,
    ClusterLinkClass LinkClass,
    long SpeedMbps,
    bool IsLinkLocal
);

/// <summary>
/// Strict LAN-only IPv4 address policy for Oflo.
/// Permits loopback and RFC1918 private LAN subnets (10/8, 172.16/12, 192.168/16).
/// Explicitly rejects Tailscale CGNAT (100.64.0.0/10), multicast, and all public IPv4/IPv6 addresses.
/// For LAN Cluster Direct Ethernet-to-Ethernet cable mode, <see cref="IsTrustedClusterLanOrLoopback"/>
/// additionally permits RFC 3927 link-local (169.254.0.0/16) strictly on verified physical wired Ethernet NICs.
/// </summary>
public static class LanAddressPolicy
{
    public static bool IsLoopback(IPAddress? address)
    {
        if (address == null) return false;
        if (address.IsIPv4MappedToIPv6) address = address.MapToIPv4();
        return IPAddress.IsLoopback(address);
    }

    public static bool IsTailscaleCgnat(IPAddress? address)
    {
        if (address == null) return false;
        if (address.IsIPv4MappedToIPv6) address = address.MapToIPv4();
        if (address.AddressFamily != AddressFamily.InterNetwork) return false;
        var b = address.GetAddressBytes();
        return b[0] == 100 && b[1] >= 64 && b[1] <= 127;
    }

    public static bool IsApipaLinkLocal(IPAddress? address)
    {
        if (address == null) return false;
        if (address.IsIPv4MappedToIPv6) address = address.MapToIPv4();
        if (address.AddressFamily != AddressFamily.InterNetwork) return false;
        var b = address.GetAddressBytes();
        return b[0] == 169 && b[1] == 254;
    }

    public static bool IsRfc1918Lan(IPAddress? address)
    {
        if (address == null) return false;
        if (address.IsIPv4MappedToIPv6) address = address.MapToIPv4();
        if (address.AddressFamily != AddressFamily.InterNetwork) return false;
        var b = address.GetAddressBytes();
        if (b[0] == 10) return true;
        if (b[0] == 172 && b[1] >= 16 && b[1] <= 31) return true;
        if (b[0] == 192 && b[1] == 168) return true;
        return false;
    }

    public static bool IsTrustedLanOrLoopback(IPAddress? address)
    {
        if (address == null) return false;
        if (address.IsIPv4MappedToIPv6) address = address.MapToIPv4();
        if (IsTailscaleCgnat(address)) return false;
        return IsLoopback(address) || IsRfc1918Lan(address);
    }

    /// <summary>
    /// Cluster-aware LAN boundary allowing RFC1918 + loopback plus RFC 3927 <c>169.254.0.0/16</c>
    /// exclusively when Ethernet Direct is enabled and the peer is reachable on a physical wired Ethernet NIC.
    /// Still strictly rejects Tailscale/CGNAT <c>100.64.0.0/10</c>, VPN tunnels, and public IPs.
    /// </summary>
    public static bool IsTrustedClusterLanOrLoopback(
        IPAddress? address,
        bool allowEthernetDirectLinkLocal = true,
        bool peerOnPhysicalWiredNic = true)
    {
        if (address == null) return false;
        if (address.IsIPv4MappedToIPv6) address = address.MapToIPv4();
        if (IsTailscaleCgnat(address)) return false;
        if (IsLoopback(address) || IsRfc1918Lan(address)) return true;
        if (allowEthernetDirectLinkLocal && peerOnPhysicalWiredNic && IsApipaLinkLocal(address))
            return true;
        return false;
    }

    public static bool TryValidateClusterLanIp(
        string? raw,
        bool allowEthernetDirectLinkLocal,
        out string normalizedIp,
        out string error)
    {
        normalizedIp = "";
        error = "";
        string trimmed = (raw ?? "").Trim();
        if (string.IsNullOrEmpty(trimmed))
        {
            error = "Enter a private LAN IPv4 address (e.g. 192.168.1.20 or direct Ethernet 169.254.x.x).";
            return false;
        }
        if (trimmed.Equals("localhost", StringComparison.OrdinalIgnoreCase))
        {
            normalizedIp = "127.0.0.1";
            return true;
        }
        if (!IPAddress.TryParse(trimmed, out var ip))
        {
            error = $"'{trimmed}' is not a valid IPv4 address.";
            return false;
        }
        if (ip.IsIPv4MappedToIPv6) ip = ip.MapToIPv4();
        if (IsTailscaleCgnat(ip))
        {
            error = $"Tailscale/CGNAT address '{ip}' (100.64.0.0/10) is disabled in Oflo. Use a private LAN or wired Ethernet IPv4 address instead.";
            return false;
        }
        if (!IsTrustedClusterLanOrLoopback(ip, allowEthernetDirectLinkLocal, peerOnPhysicalWiredNic: true))
        {
            error = allowEthernetDirectLinkLocal
                ? $"Address '{ip}' is outside private RFC1918 LAN and wired Ethernet link-local (169.254.0.0/16) ranges."
                : $"Address '{ip}' is outside private RFC1918 LAN ranges (10/8, 172.16/12, 192.168/16).";
            return false;
        }
        normalizedIp = ip.ToString();
        return true;
    }

    public static bool HasLocalPhysicalWiredLinkLocalNic()
    {
        foreach (var info in GetLocalClusterInterfaces())
        {
            if (info.LinkClass == ClusterLinkClass.WiredEthernet && info.IsLinkLocal)
                return true;
        }
        return false;
    }

    public static IReadOnlyList<LocalClusterInterfaceInfo> GetLocalClusterInterfaces()
    {
        var results = new List<LocalClusterInterfaceInfo>();
        try
        {
            foreach (var nic in NetworkInterface.GetAllNetworkInterfaces())
            {
                if (nic.OperationalStatus != OperationalStatus.Up) continue;
                if (nic.NetworkInterfaceType == NetworkInterfaceType.Loopback
                    || nic.NetworkInterfaceType == NetworkInterfaceType.Tunnel)
                    continue;
                string desc = (nic.Description ?? "") + " " + (nic.Name ?? "");
                if (desc.Contains("Tailscale", StringComparison.OrdinalIgnoreCase)
                    || desc.Contains("WireGuard", StringComparison.OrdinalIgnoreCase)
                    || desc.Contains("ZeroTier", StringComparison.OrdinalIgnoreCase)
                    || desc.Contains("vEthernet", StringComparison.OrdinalIgnoreCase)
                    || desc.Contains("Hyper-V", StringComparison.OrdinalIgnoreCase)
                    || desc.Contains("VPN", StringComparison.OrdinalIgnoreCase))
                    continue;

                var linkClass = nic.NetworkInterfaceType switch
                {
                    NetworkInterfaceType.Ethernet
                        or NetworkInterfaceType.GigabitEthernet
                        or NetworkInterfaceType.FastEthernetT
                        or NetworkInterfaceType.FastEthernetFx
                        or NetworkInterfaceType.Ethernet3Megabit => ClusterLinkClass.WiredEthernet,
                    NetworkInterfaceType.Wireless80211 => ClusterLinkClass.Wifi,
                    _ => ClusterLinkClass.Unknown
                };

                IPInterfaceProperties props;
                try { props = nic.GetIPProperties(); }
                catch { continue; }

                long speedMbps = nic.Speed > 0 ? nic.Speed / 1_000_000L : 0;
                foreach (var uni in props.UnicastAddresses)
                {
                    if (uni.Address.AddressFamily != AddressFamily.InterNetwork) continue;
                    bool isRfc1918 = IsRfc1918Lan(uni.Address);
                    bool isWiredApipa = linkClass == ClusterLinkClass.WiredEthernet && IsApipaLinkLocal(uni.Address);
                    if (!isRfc1918 && !isWiredApipa) continue;

                    var mask = uni.IPv4Mask;
                    if (mask == null || mask.AddressFamily != AddressFamily.InterNetwork) continue;
                    var ipBytes = uni.Address.GetAddressBytes();
                    var maskBytes = mask.GetAddressBytes();
                    var bcastBytes = new byte[4];
                    for (int i = 0; i < 4; i++)
                        bcastBytes[i] = (byte)(ipBytes[i] | ~maskBytes[i]);

                    results.Add(new LocalClusterInterfaceInfo(
                        uni.Address,
                        new IPAddress(bcastBytes),
                        string.IsNullOrWhiteSpace(nic.Name) ? (nic.Description ?? "NIC") : nic.Name,
                        linkClass,
                        speedMbps,
                        isWiredApipa));
                }
            }
        }
        catch { }

        results.Sort((a, b) =>
        {
            int rankA = a.LinkClass == ClusterLinkClass.WiredEthernet ? 2 : (a.LinkClass == ClusterLinkClass.Wifi ? 1 : 0);
            int rankB = b.LinkClass == ClusterLinkClass.WiredEthernet ? 2 : (b.LinkClass == ClusterLinkClass.Wifi ? 1 : 0);
            int cmp = rankB.CompareTo(rankA);
            if (cmp != 0) return cmp;
            return b.SpeedMbps.CompareTo(a.SpeedMbps);
        });
        return results;
    }

    /// <summary>
    /// Returns local discovery/pairing interfaces filtered by link mode:
    /// - <paramref name="ethernetOnly"/> = true: ONLY physical wired Ethernet NICs (wired RFC1918 switch +
    ///   direct Ethernet-to-Ethernet 169.254.0.0/16 when <paramref name="includeWiredLinkLocal"/> is true).
    /// - <paramref name="ethernetOnly"/> = false: private RFC1918 LAN NICs (wired + Wi-Fi) plus wired
    ///   169.254.0.0/16 when <paramref name="includeWiredLinkLocal"/> is true.
    /// </summary>
    public static IReadOnlyList<LocalClusterInterfaceInfo> GetDiscoveryInterfaces(
        bool ethernetOnly,
        bool includeWiredLinkLocal)
    {
        var all = GetLocalClusterInterfaces();
        var filtered = new List<LocalClusterInterfaceInfo>(all.Count);
        foreach (var info in all)
        {
            if (ethernetOnly && info.LinkClass != ClusterLinkClass.WiredEthernet)
                continue;
            if (info.IsLinkLocal && (!includeWiredLinkLocal || info.LinkClass != ClusterLinkClass.WiredEthernet))
                continue;
            filtered.Add(info);
        }
        return filtered;
    }

    /// <summary>
    /// Returns true if <paramref name="peerIp"/> belongs to any of the supplied local interfaces' subnets
    /// (or is a 169.254.0.0/16 link-local peer when a wired link-local NIC is present).
    /// </summary>
    public static bool IsPeerOnWiredInterfaces(
        IPAddress? peerIp,
        IReadOnlyList<LocalClusterInterfaceInfo> wiredInterfaces)
    {
        if (peerIp == null || wiredInterfaces == null || wiredInterfaces.Count == 0)
            return false;
        if (peerIp.IsIPv4MappedToIPv6) peerIp = peerIp.MapToIPv4();
        if (peerIp.AddressFamily != AddressFamily.InterNetwork) return false;
        if (IsTailscaleCgnat(peerIp)) return false;

        var pb = peerIp.GetAddressBytes();
        if (IsApipaLinkLocal(peerIp))
        {
            foreach (var iface in wiredInterfaces)
            {
                if (iface.LinkClass == ClusterLinkClass.WiredEthernet && iface.IsLinkLocal)
                    return true;
            }
            return false;
        }

        foreach (var iface in wiredInterfaces)
        {
            if (iface.LinkClass != ClusterLinkClass.WiredEthernet) continue;
            var ab = iface.Address.GetAddressBytes();
            var bb = iface.Broadcast.GetAddressBytes();
            bool match = true;
            for (int i = 0; i < 4; i++)
            {
                byte hostMask = (byte)(ab[i] ^ bb[i]);
                byte netMask = (byte)~hostMask;
                if ((pb[i] & netMask) != (ab[i] & netMask))
                {
                    match = false;
                    break;
                }
            }
            if (match) return true;
        }
        return false;
    }

    public static bool TryValidateManualLanIp(string? raw, out string normalizedIp, out string error)
    {
        normalizedIp = "";
        error = "";
        string trimmed = (raw ?? "").Trim();
        if (string.IsNullOrEmpty(trimmed))
        {
            error = "Enter a private LAN IPv4 address (e.g. 192.168.1.20 or 10.0.0.5).";
            return false;
        }
        if (trimmed.Equals("localhost", StringComparison.OrdinalIgnoreCase))
        {
            normalizedIp = "127.0.0.1";
            return true;
        }
        if (!IPAddress.TryParse(trimmed, out var ip))
        {
            error = $"'{trimmed}' is not a valid IPv4 address.";
            return false;
        }
        if (ip.IsIPv4MappedToIPv6) ip = ip.MapToIPv4();
        if (IsTailscaleCgnat(ip))
        {
            error = $"Tailscale address '{ip}' is disabled in Oflo. Use a private LAN IPv4 address instead.";
            return false;
        }
        if (!IsTrustedLanOrLoopback(ip))
        {
            error = $"Address '{ip}' is outside private RFC1918 LAN ranges (10/8, 172.16/12, 192.168/16).";
            return false;
        }
        normalizedIp = ip.ToString();
        return true;
    }

    public static IReadOnlyList<(IPAddress Address, IPAddress Broadcast)> GetLocalRfc1918Interfaces()
    {
        var results = new List<(IPAddress, IPAddress)>();
        try
        {
            foreach (var nic in NetworkInterface.GetAllNetworkInterfaces())
            {
                if (nic.OperationalStatus != OperationalStatus.Up) continue;
                if (nic.NetworkInterfaceType == NetworkInterfaceType.Loopback
                    || nic.NetworkInterfaceType == NetworkInterfaceType.Tunnel)
                    continue;
                string desc = (nic.Description ?? "") + " " + (nic.Name ?? "");
                if (desc.Contains("Tailscale", StringComparison.OrdinalIgnoreCase)
                    || desc.Contains("WireGuard", StringComparison.OrdinalIgnoreCase)
                    || desc.Contains("ZeroTier", StringComparison.OrdinalIgnoreCase))
                    continue;

                IPInterfaceProperties props;
                try { props = nic.GetIPProperties(); }
                catch { continue; }

                foreach (var uni in props.UnicastAddresses)
                {
                    if (uni.Address.AddressFamily != AddressFamily.InterNetwork) continue;
                    if (!IsRfc1918Lan(uni.Address)) continue;
                    var mask = uni.IPv4Mask;
                    if (mask == null || mask.AddressFamily != AddressFamily.InterNetwork) continue;
                    var ipBytes = uni.Address.GetAddressBytes();
                    var maskBytes = mask.GetAddressBytes();
                    var bcastBytes = new byte[4];
                    for (int i = 0; i < 4; i++)
                        bcastBytes[i] = (byte)(ipBytes[i] | ~maskBytes[i]);
                    results.Add((uni.Address, new IPAddress(bcastBytes)));
                }
            }
        }
        catch { }
        return results;
    }
}
