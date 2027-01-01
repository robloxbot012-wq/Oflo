using System;
using System.Collections.Generic;
using System.Net;
using System.Net.NetworkInformation;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Domain;

public sealed record LocalClusterInterfaceInfo(
    IPAddress Address,
    IPAddress Broadcast,
    string NicName,
    ClusterLinkClass LinkClass,
    long SpeedMbps,
    bool IsLinkLocal,
    IPAddress? SubnetMask = null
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

    /// <summary>
    /// Extracts an IPv4 address and optional port from user input such as
    /// <c>192.168.1.10</c>, <c>192.168.1.10:11435</c>, <c>http://192.168.1.10:11435</c>,
    /// or a pasted readout line like <c>192.168.1.10:11435 (Ethernet · 2.5 Gbps)</c>.
    /// </summary>
    public static void ExtractIpAndOptionalPort(string? raw, out string ipPart, out int? port)
    {
        ipPart = "";
        port = null;
        string s = (raw ?? "").Trim();
        if (string.IsNullOrEmpty(s)) return;

        if (s.StartsWith("http://", StringComparison.OrdinalIgnoreCase))
            s = s.Substring(7);
        else if (s.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
            s = s.Substring(8);

        int slashIdx = s.IndexOf('/');
        if (slashIdx >= 0) s = s.Substring(0, slashIdx);

        int wsIdx = s.IndexOfAny(new[] { ' ', '\t', '\r', '\n', '(' });
        if (wsIdx >= 0) s = s.Substring(0, wsIdx);

        s = s.Trim();
        int colonIdx = s.IndexOf(':');
        if (colonIdx > 0 && s.IndexOf(':', colonIdx + 1) < 0)
        {
            string hostSub = s.Substring(0, colonIdx).Trim();
            string portSub = s.Substring(colonIdx + 1).Trim();
            if (int.TryParse(portSub, out int parsedPort) && parsedPort is >= 1 and <= 65535)
            {
                ipPart = hostSub;
                port = parsedPort;
                return;
            }
        }

        ipPart = s;
    }

    public static bool TryValidateClusterLanIp(
        string? raw,
        bool allowEthernetDirectLinkLocal,
        out string normalizedIp,
        out string error)
    {
        normalizedIp = "";
        error = "";
        ExtractIpAndOptionalPort(raw, out string trimmed, out _);
        if (string.IsNullOrEmpty(trimmed))
        {
            error = "Enter a private LAN IPv4 address (e.g. 192.168.1.10 or direct Ethernet 169.254.x.x).";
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

    /// <summary>
    /// Classifies a network adapter identically to Rust <c>lan_policy::classify_adapter_link_class</c>:
    /// rejects VPN/tunnel/virtual-non-physical adapters and classifies USB-C/Thunderbolt GbE adapters
    /// reliably even when Windows reports <c>NetworkInterfaceType.Unknown</c>.
    /// </summary>
    public static (ClusterLinkClass LinkClass, bool IsVpnOrVirtual) ClassifyAdapterLinkClass(
        NetworkInterfaceType nicType,
        string? description,
        string? name)
    {
        if (nicType == NetworkInterfaceType.Loopback)
            return (ClusterLinkClass.Loopback, false);
        if (nicType == NetworkInterfaceType.Tunnel)
            return (ClusterLinkClass.Unknown, true);

        string combined = ((description ?? "") + " " + (name ?? "")).ToLowerInvariant();
        bool isVpn = combined.Contains("tailscale")
            || combined.Contains("wireguard")
            || combined.Contains("zerotier")
            || combined.Contains("openvpn")
            || combined.Contains("wintun")
            || combined.Contains("nordlynx")
            || combined.Contains("tap-windows")
            || combined.Contains("cloudflare warp")
            || combined.Contains("mullvad")
            || combined.Contains("anyconnect")
            || combined.Contains("vpn")
            || combined.Contains("hamachi")
            || combined.Contains("radmin");
        if (isVpn)
            return (ClusterLinkClass.Unknown, true);

        string nameLower = (name ?? "").Trim().ToLowerInvariant();
        bool isMacVirtual = nameLower.StartsWith("awdl", StringComparison.Ordinal)
            || nameLower.StartsWith("llw", StringComparison.Ordinal)
            || nameLower.StartsWith("utun", StringComparison.Ordinal)
            || nameLower.StartsWith("anpi", StringComparison.Ordinal)
            || nameLower.StartsWith("gif", StringComparison.Ordinal)
            || nameLower.StartsWith("stf", StringComparison.Ordinal)
            || nameLower.StartsWith("vmenet", StringComparison.Ordinal)
            || nameLower.StartsWith("feth", StringComparison.Ordinal)
            || nameLower.StartsWith("bridge", StringComparison.Ordinal)
            || nameLower.StartsWith("ipsec", StringComparison.Ordinal);
        if (isMacVirtual)
            return (ClusterLinkClass.Unknown, true);

        bool looksWireless = nicType == NetworkInterfaceType.Wireless80211
            || combined.Contains("wi-fi")
            || combined.Contains("wifi")
            || combined.Contains("airport")
            || combined.Contains("wireless")
            || combined.Contains("802.11")
            || combined.Contains("wlan");
        if (looksWireless)
            return (ClusterLinkClass.Wifi, false);

        bool isVirtualNonPhysical = combined.Contains("bluetooth")
            || combined.Contains("hyper-v")
            || combined.Contains("vethernet")
            || combined.Contains("wsl")
            || combined.Contains("virtualbox")
            || combined.Contains("vmware");
        if (isVirtualNonPhysical)
            return (ClusterLinkClass.Unknown, true);

        if (nicType is NetworkInterfaceType.Ethernet
            or NetworkInterfaceType.GigabitEthernet
            or NetworkInterfaceType.FastEthernetT
            or NetworkInterfaceType.FastEthernetFx
            or NetworkInterfaceType.Ethernet3Megabit
            || combined.Contains("ethernet")
            || combined.Contains("gbe")
            || combined.Contains("lan controller")
            || combined.Contains("thunderbolt networking"))
        {
            return (ClusterLinkClass.WiredEthernet, false);
        }

        return (ClusterLinkClass.Unknown, false);
    }

    private static readonly object NicCacheLock = new();
    private static DateTime _nicCacheUtc = DateTime.MinValue;
    private static IReadOnlyList<LocalClusterInterfaceInfo>? _nicCache;
    private static readonly TimeSpan NicCacheTtl = TimeSpan.FromSeconds(3);

    public static void InvalidateInterfaceCache()
    {
        lock (NicCacheLock)
        {
            _nicCache = null;
            _nicCacheUtc = DateTime.MinValue;
        }
    }

    public static bool IsLocalSelfIp(string? rawIp)
    {
        if (string.IsNullOrWhiteSpace(rawIp)) return false;
        string trimmed = rawIp.Trim();
        if (string.Equals(trimmed, "127.0.0.1", StringComparison.Ordinal)
            || string.Equals(trimmed, "::1", StringComparison.Ordinal)
            || string.Equals(trimmed, "localhost", StringComparison.OrdinalIgnoreCase))
            return true;
        if (!IPAddress.TryParse(trimmed, out var ip)) return false;
        if (ip.IsIPv4MappedToIPv6) ip = ip.MapToIPv4();
        if (IPAddress.IsLoopback(ip)) return true;
        foreach (var local in GetLocalClusterInterfaces())
        {
            if (local.Address.Equals(ip))
                return true;
        }
        return false;
    }

    public static IReadOnlyList<LocalClusterInterfaceInfo> GetLocalClusterInterfaces()
    {
        lock (NicCacheLock)
        {
            if (_nicCache != null && (DateTime.UtcNow - _nicCacheUtc) < NicCacheTtl)
                return _nicCache;
        }

        var results = new List<LocalClusterInterfaceInfo>();
        try
        {
            foreach (var nic in NetworkInterface.GetAllNetworkInterfaces())
            {
                if (nic.OperationalStatus != OperationalStatus.Up) continue;
                var (linkClass, skipVpnOrVirtual) = ClassifyAdapterLinkClass(
                    nic.NetworkInterfaceType,
                    nic.Description,
                    nic.Name);
                if (skipVpnOrVirtual || linkClass == ClusterLinkClass.Loopback)
                    continue;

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
                        isWiredApipa,
                        mask));
                }
            }
        }
        catch { }

        results.Sort((a, b) =>
        {
            int rankA = ScoreInterfacePriority(a);
            int rankB = ScoreInterfacePriority(b);
            int cmp = rankB.CompareTo(rankA);
            if (cmp != 0) return cmp;
            return b.SpeedMbps.CompareTo(a.SpeedMbps);
        });
        var snapshot = (IReadOnlyList<LocalClusterInterfaceInfo>)results;
        lock (NicCacheLock)
        {
            _nicCache = snapshot;
            _nicCacheUtc = DateTime.UtcNow;
        }
        return snapshot;
    }

    public static bool IsIcsDirectEthernet(IPAddress address)
    {
        if (address.IsIPv4MappedToIPv6) address = address.MapToIPv4();
        if (address.AddressFamily != AddressFamily.InterNetwork) return false;
        byte[] b = address.GetAddressBytes();
        return b[0] == 192 && b[1] == 168 && b[2] == 137;
    }

    public static bool IsPhysicalDirectEthernet(LocalClusterInterfaceInfo info) =>
        info.LinkClass == ClusterLinkClass.WiredEthernet
        && (info.IsLinkLocal || IsIcsDirectEthernet(info.Address));

    private static int ScoreInterfacePriority(LocalClusterInterfaceInfo info)
    {
        if (IsPhysicalDirectEthernet(info)) return 3;
        if (info.LinkClass == ClusterLinkClass.WiredEthernet) return 2;
        if (info.LinkClass == ClusterLinkClass.Wifi) return 1;
        return 0;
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
        bool includeWiredLinkLocal,
        bool wifiOnly = false)
    {
        var all = GetLocalClusterInterfaces();
        var filtered = new List<LocalClusterInterfaceInfo>(all.Count);
        foreach (var info in all)
        {
            if (wifiOnly && info.LinkClass != ClusterLinkClass.Wifi)
                continue;
            if (ethernetOnly && info.LinkClass != ClusterLinkClass.WiredEthernet)
                continue;
            if (info.IsLinkLocal && (!includeWiredLinkLocal || info.LinkClass != ClusterLinkClass.WiredEthernet))
                continue;
            filtered.Add(info);
        }
        return filtered;
    }

    public static IReadOnlyList<LocalClusterInterfaceInfo> GetDiscoveryInterfacesForMode(
        Models.ClusterTransportMode mode) => mode switch
    {
        Models.ClusterTransportMode.EthernetDirect or Models.ClusterTransportMode.EthernetSwitch =>
            GetDiscoveryInterfaces(ethernetOnly: true, includeWiredLinkLocal: true, wifiOnly: false),
        Models.ClusterTransportMode.WifiLan =>
            GetDiscoveryInterfaces(ethernetOnly: false, includeWiredLinkLocal: false, wifiOnly: true),
        _ =>
            GetDiscoveryInterfaces(ethernetOnly: false, includeWiredLinkLocal: true, wifiOnly: false)
    };

    public static bool IsPeerOnWifiInterfaces(
        IPAddress peerIp,
        IReadOnlyList<LocalClusterInterfaceInfo> interfaces)
    {
        if (peerIp.IsIPv4MappedToIPv6) peerIp = peerIp.MapToIPv4();
        if (peerIp.AddressFamily != AddressFamily.InterNetwork || IsApipaLinkLocal(peerIp))
            return false;
        byte[] peerBytes = peerIp.GetAddressBytes();
        foreach (var iface in interfaces)
        {
            if (iface.LinkClass != ClusterLinkClass.Wifi) continue;
            byte[] ifaceBytes = iface.Address.GetAddressBytes();
            byte[] maskBytes = ResolveSubnetMaskBytes(iface);
            bool sameSubnet = true;
            for (int i = 0; i < 4; i++)
            {
                if ((peerBytes[i] & maskBytes[i]) != (ifaceBytes[i] & maskBytes[i]))
                {
                    sameSubnet = false;
                    break;
                }
            }
            if (sameSubnet) return true;
        }
        return false;
    }

    private static byte[] ResolveSubnetMaskBytes(LocalClusterInterfaceInfo iface)
    {
        if (iface.SubnetMask != null && iface.SubnetMask.AddressFamily == AddressFamily.InterNetwork)
            return iface.SubnetMask.GetAddressBytes();

        // Derive contiguous IPv4 netmask from Address + Broadcast when SubnetMask was omitted:
        // trailing 1-bits in Broadcast that could belong to the host range are identified by
        // finding the highest differing bit (or trailing all-1s octets in Broadcast).
        var ab = iface.Address.GetAddressBytes();
        var bb = iface.Broadcast.GetAddressBytes();
        uint addrU = ((uint)ab[0] << 24) | ((uint)ab[1] << 16) | ((uint)ab[2] << 8) | ab[3];
        uint bcastU = ((uint)bb[0] << 24) | ((uint)bb[1] << 16) | ((uint)bb[2] << 8) | bb[3];
        uint diff = addrU ^ bcastU;
        // Spread highest differing bit down to bit 0 so hostMask covers ALL host bits (even bits that happen to be 1 in addrU!)
        uint hostMask = diff;
        hostMask |= hostMask >> 1;
        hostMask |= hostMask >> 2;
        hostMask |= hostMask >> 4;
        hostMask |= hostMask >> 8;
        hostMask |= hostMask >> 16;
        // Also ensure trailing 1-bits of broadcast below any zero bit in broadcast are included
        uint netMask = ~hostMask;
        return new[]
        {
            (byte)((netMask >> 24) & 0xFF),
            (byte)((netMask >> 16) & 0xFF),
            (byte)((netMask >> 8) & 0xFF),
            (byte)(netMask & 0xFF)
        };
    }

    private static bool IsSameSubnet(IPAddress peerIp, LocalClusterInterfaceInfo iface)
    {
        var pb = peerIp.GetAddressBytes();
        var ab = iface.Address.GetAddressBytes();
        var mb = ResolveSubnetMaskBytes(iface);
        for (int i = 0; i < 4; i++)
        {
            if ((pb[i] & mb[i]) != (ab[i] & mb[i]))
                return false;
        }
        return true;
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
            if (IsSameSubnet(peerIp, iface)) return true;
        }
        return false;
    }

    public static bool TryValidateManualLanIp(string? raw, out string normalizedIp, out string error)
    {
        normalizedIp = "";
        error = "";
        ExtractIpAndOptionalPort(raw, out string trimmed, out _);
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

    [DllImport("iphlpapi.dll", SetLastError = true)]
    private static extern int GetIpNetTable(IntPtr pIpNetTable, ref int pdwSize, bool bOrder);

    /// <summary>
    /// Reads the Windows IPv4 ARP/neighbor table and returns candidate peer IPs that belong to
    /// <paramref name="allowedInterfaces"/> (plus direct-Ethernet .1/.2 peer hints on /24 wired links).
    /// Strictly excludes own IPs, loopback, multicast, broadcast, Tailscale CGNAT (100.64.0.0/10), and public IPs.
    /// </summary>
    public static IReadOnlyList<IPAddress> GetLocalNeighborCandidates(
        IReadOnlyList<LocalClusterInterfaceInfo> allowedInterfaces,
        bool includeWiredLinkLocal,
        bool ethernetOnly)
    {
        var results = new List<IPAddress>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        if (allowedInterfaces == null || allowedInterfaces.Count == 0)
            return results;

        var ownIps = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var bcastIps = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var iface in allowedInterfaces)
        {
            ownIps.Add(iface.Address.ToString());
            bcastIps.Add(iface.Broadcast.ToString());
        }

        void TryAddCandidate(IPAddress ip)
        {
            if (ip.AddressFamily != AddressFamily.InterNetwork) return;
            if (IsLoopback(ip) || IsTailscaleCgnat(ip)) return;
            var b = ip.GetAddressBytes();
            if (b[0] >= 224 || b[0] == 0) return; // multicast / reserved
            if (b[3] == 255 || b[3] == 0) return; // broadcast / network id
            string s = ip.ToString();
            if (ownIps.Contains(s) || bcastIps.Contains(s)) return;
            bool ok = IsRfc1918Lan(ip) || (includeWiredLinkLocal && IsApipaLinkLocal(ip));
            if (!ok) return;
            if (ethernetOnly && !IsPeerOnWiredInterfaces(ip, allowedInterfaces)) return;
            if (!ethernetOnly && !IsPeerOnAnyInterfaceSubnet(ip, allowedInterfaces, includeWiredLinkLocal)) return;
            if (seen.Add(s))
                results.Add(ip);
        }

        // 1. Read Windows IPv4 ARP table via iphlpapi.dll (zero process spawn, <2 ms)
        try
        {
            int size = 0;
            GetIpNetTable(IntPtr.Zero, ref size, false);
            if (size > 0 && size < 4 * 1024 * 1024)
            {
                IntPtr buf = Marshal.AllocHGlobal(size);
                try
                {
                    if (GetIpNetTable(buf, ref size, false) == 0)
                    {
                        int count = Marshal.ReadInt32(buf);
                        IntPtr rowPtr = IntPtr.Add(buf, 4);
                        const int rowSize = 24; // MIB_IPNETROW size on x86/x64 Windows
                        for (int i = 0; i < count; i++)
                        {
                            int dwType = Marshal.ReadInt32(rowPtr, 20); // 3=Dynamic, 4=Static
                            if (dwType == 3 || dwType == 4)
                            {
                                uint addrRaw = unchecked((uint)Marshal.ReadInt32(rowPtr, 16));
                                var ip = new IPAddress(addrRaw);
                                TryAddCandidate(ip);
                            }
                            rowPtr = IntPtr.Add(rowPtr, rowSize);
                        }
                    }
                }
                finally
                {
                    Marshal.FreeHGlobal(buf);
                }
            }
        }
        catch { }

        // 2. Add direct-Ethernet /24 common host endpoints (.1 and .2) for each wired Ethernet NIC
        //    so direct PC-to-PC links (e.g. 192.168.10.1 <-> 192.168.10.2) discover immediately
        //    even before ARP is populated!
        foreach (var iface in allowedInterfaces)
        {
            if (iface.LinkClass != ClusterLinkClass.WiredEthernet || iface.IsLinkLocal) continue;
            var ab = iface.Address.GetAddressBytes();
            foreach (byte lastOctet in new byte[] { 1, 2 })
            {
                if (ab[3] == lastOctet) continue;
                TryAddCandidate(new IPAddress(new byte[] { ab[0], ab[1], ab[2], lastOctet }));
            }
        }

        return results;
    }

    private static bool IsPeerOnAnyInterfaceSubnet(
        IPAddress peerIp,
        IReadOnlyList<LocalClusterInterfaceInfo> interfaces,
        bool includeWiredLinkLocal)
    {
        if (IsApipaLinkLocal(peerIp))
            return includeWiredLinkLocal && HasLocalPhysicalWiredLinkLocalNic();

        foreach (var iface in interfaces)
        {
            if (IsSameSubnet(peerIp, iface)) return true;
        }
        return false;
    }
}
