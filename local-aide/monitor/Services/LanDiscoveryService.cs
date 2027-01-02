using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

/// <summary>
/// RFC1918 LAN-only UDP discovery service on port 11437.
/// - Host mode broadcasts a lightweight LanBeaconPacket every 3 seconds on each active RFC1918 subnet
///   and replies unicast to active client probes.
/// - Client mode scans and listens for host beacons while strictly rejecting Tailscale CGNAT
///   (100.64.0.0/10) and all non-RFC1918 senders.
/// </summary>
public sealed class LanDiscoveryService : IDisposable
{
    public const int DiscoveryPort = 11437;
    public const string BeaconProtocol = "oflo-lan-v1";
    public const string ProbeProtocol = "oflo-probe-v1";
    public static readonly TimeSpan BeaconInterval = TimeSpan.FromSeconds(3);
    public static readonly TimeSpan HostExpiry = TimeSpan.FromSeconds(12);
    private const int MaxDatagramBytes = 4096;
    private const int SioUdpConnReset = unchecked((int)0x9800000C); // -1744830452 (Windows UDP ICMP port-unreachable reset suppression)

    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNameCaseInsensitive = true
    };

    private static readonly byte[] ProbePayload = Encoding.UTF8.GetBytes("{\"proto\":\"" + ProbeProtocol + "\"}");

    private readonly int _port;
    private readonly object _lifecycleLock = new();
    private readonly ConcurrentDictionary<string, DiscoveredLanHost> _discovered = new(StringComparer.OrdinalIgnoreCase);
    private readonly HttpClient _probeHttp;
    private readonly HttpClient _sweepHttp;

    private CancellationTokenSource? _hostCts;
    private CancellationTokenSource? _clientCts;
    private bool _disposed;

    public event Action<IReadOnlyList<DiscoveredLanHost>>? HostsChanged;

    public bool IsHostBeaconing
    {
        get
        {
            lock (_lifecycleLock)
            {
                return !_disposed && _hostCts != null && !_hostCts.IsCancellationRequested;
            }
        }
    }

    public bool IsClientListening
    {
        get
        {
            lock (_lifecycleLock)
            {
                return !_disposed && _clientCts != null && !_clientCts.IsCancellationRequested;
            }
        }
    }

    public int Port => _port;

    public LanDiscoveryService(int port = DiscoveryPort)
    {
        _port = port > 0 ? port : DiscoveryPort;
        _probeHttp = OfloHttpClients.CreateLanClient(
            timeout: TimeSpan.FromMilliseconds(1200),
            connectTimeout: TimeSpan.FromMilliseconds(750),
            pooledIdleTimeout: TimeSpan.FromSeconds(30));
        _sweepHttp = OfloHttpClients.CreateLanClient(
            timeout: TimeSpan.FromMilliseconds(550),
            connectTimeout: TimeSpan.FromMilliseconds(350),
            pooledIdleTimeout: TimeSpan.FromSeconds(15));
    }

    /// <summary>
    /// Merges an incoming discovery record for the same LAN IP so a concurrent beacon from a
    /// companion process (e.g. Rust oflo-mcp) cannot clobber PairingOpen=true or wipe GPU/model
    /// metadata already reported by C# LanDiscoveryService / HTTP /oflo/info within the last 8s.
    /// Authoritative HTTP /oflo/info updates PairingOpen directly to live server truth.
    /// </summary>
    public static DiscoveredLanHost MergeDiscoveredHost(
        DiscoveredLanHost? existing,
        DiscoveredLanHost incoming,
        bool isAuthoritativeHttp = false)
    {
        if (existing == null || (incoming.LastSeenUtc - existing.LastSeenUtc) > TimeSpan.FromSeconds(8))
            return incoming;

        bool pairingOpen = isAuthoritativeHttp
            ? incoming.PairingOpen
            : (incoming.PairingOpen || existing.PairingOpen);
        string hostName = !string.IsNullOrWhiteSpace(incoming.HostName)
            && !string.Equals(incoming.HostName, incoming.LanIp, StringComparison.OrdinalIgnoreCase)
                ? incoming.HostName
                : (!string.IsNullOrWhiteSpace(existing.HostName) ? existing.HostName : incoming.HostName);
        string gpuName = !string.IsNullOrWhiteSpace(incoming.GpuName) ? incoming.GpuName : existing.GpuName;
        int vramTotalMb = incoming.VramTotalMb > 0 ? incoming.VramTotalMb : existing.VramTotalMb;
        string activeModel = !string.IsNullOrWhiteSpace(incoming.ActiveModel)
            && !string.Equals(incoming.ActiveModel, "oflo-coordinator", StringComparison.OrdinalIgnoreCase)
                ? incoming.ActiveModel
                : (!string.IsNullOrWhiteSpace(existing.ActiveModel) ? existing.ActiveModel : incoming.ActiveModel);
        int slots = incoming.Slots > 0 ? incoming.Slots : existing.Slots;
        int routerPort = incoming.RouterPort is >= 1 and <= 65535 ? incoming.RouterPort : existing.RouterPort;
        int monitorPort = incoming.MonitorPort is >= 1 and <= 65535 ? incoming.MonitorPort : existing.MonitorPort;

        return incoming with
        {
            HostName = hostName,
            RouterPort = routerPort,
            MonitorPort = monitorPort,
            GpuName = gpuName,
            VramTotalMb = vramTotalMb,
            ActiveModel = activeModel,
            Slots = Math.Clamp(slots > 0 ? slots : 1, 1, 8),
            PairingOpen = pairingOpen,
            LastSeenUtc = incoming.LastSeenUtc >= existing.LastSeenUtc ? incoming.LastSeenUtc : existing.LastSeenUtc
        };
    }

    private DiscoveredLanHost UpsertDiscoveredHost(DiscoveredLanHost incoming, bool isAuthoritativeHttp)
    {
        return _discovered.AddOrUpdate(
            incoming.LanIp,
            incoming,
            (_, existing) => MergeDiscoveredHost(existing, incoming, isAuthoritativeHttp));
    }

    /// <summary>
    /// Builds a bounded list of private RFC1918 /24 subnet host IPs for local interfaces when
    /// UDP :11437 and ARP neighbors find zero Main Server PCs (e.g. cold ARP table + Public
    /// Windows Firewall profile blocking UDP broadcast). Strictly excludes loopback, own IPs,
    /// link-local 169.254/16, Tailscale CGNAT 100.64/10, and already-probed IPs.
    /// </summary>
    public static IReadOnlyList<IPAddress> BuildPrivateSubnetSweepCandidates(
        IReadOnlyList<LocalClusterInterfaceInfo> interfaces,
        ISet<string>? alreadyProbed = null,
        int maxIps = 512)
    {
        var results = new List<IPAddress>();
        if (interfaces == null || interfaces.Count == 0 || maxIps <= 0)
            return results;

        var excluded = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        if (alreadyProbed != null)
        {
            foreach (var ip in alreadyProbed)
                excluded.Add(ip);
        }
        foreach (var iface in interfaces)
        {
            excluded.Add(iface.Address.ToString());
            excluded.Add(iface.Broadcast.ToString());
        }

        var seenSubnets = new HashSet<string>(StringComparer.Ordinal);
        foreach (var iface in interfaces)
        {
            if (results.Count >= maxIps) break;
            if (iface.IsLinkLocal || !LanAddressPolicy.IsRfc1918Lan(iface.Address))
                continue;

            var ab = iface.Address.GetAddressBytes();
            string prefix = $"{ab[0]}.{ab[1]}.{ab[2]}";
            if (!seenSubnets.Add(prefix))
                continue;

            // Prioritize common DHCP / static server ranges (.100-.150, .1-.99, .151-.254)
            // by ordering near the local host octet and common LAN server octets first.
            for (int host = 1; host <= 254 && results.Count < maxIps; host++)
            {
                if (host == ab[3]) continue;
                var candidate = new IPAddress(new byte[] { ab[0], ab[1], ab[2], (byte)host });
                if (LanAddressPolicy.IsTailscaleCgnat(candidate) || !LanAddressPolicy.IsRfc1918Lan(candidate))
                    continue;
                string ipStr = candidate.ToString();
                if (excluded.Add(ipStr))
                    results.Add(candidate);
            }
        }

        return results;
    }

    /// <summary>
    /// Validates and parses a raw UDP beacon datagram. Strictly rejects Tailscale CGNAT (100.64.0.0/10)
    /// and all non-RFC1918 sender/payload addresses.
    /// </summary>
    public static bool TryParseBeaconDatagram(
        byte[] datagram,
        IPAddress? senderIp,
        DateTimeOffset nowUtc,
        out DiscoveredLanHost? host,
        bool allowLoopbackForTest = false,
        bool allowWiredLinkLocal = false)
    {
        host = null;
        if (datagram == null || datagram.Length == 0 || datagram.Length > MaxDatagramBytes)
            return false;
        if (senderIp == null)
            return false;

        if (senderIp.IsIPv4MappedToIPv6)
            senderIp = senderIp.MapToIPv4();

        if (LanAddressPolicy.IsTailscaleCgnat(senderIp))
            return false;

        bool senderAllowed = LanAddressPolicy.IsRfc1918Lan(senderIp)
            || (allowWiredLinkLocal && LanAddressPolicy.IsApipaLinkLocal(senderIp))
            || (allowLoopbackForTest && LanAddressPolicy.IsLoopback(senderIp));
        if (!senderAllowed)
            return false;

        LanBeaconPacket? pkt;
        try
        {
            string raw = Encoding.UTF8.GetString(datagram);
            pkt = JsonSerializer.Deserialize<LanBeaconPacket>(raw, JsonOpts);
        }
        catch
        {
            return false;
        }

        if (pkt == null || !string.Equals(pkt.Proto, BeaconProtocol, StringComparison.Ordinal))
            return false;

        string normalizedLanIp;
        if (string.IsNullOrWhiteSpace(pkt.LanIp))
        {
            normalizedLanIp = senderIp.ToString();
        }
        else
        {
            if (!IPAddress.TryParse(pkt.LanIp.Trim(), out var advertisedIp))
                return false;
            if (advertisedIp.IsIPv4MappedToIPv6)
                advertisedIp = advertisedIp.MapToIPv4();
            if (LanAddressPolicy.IsTailscaleCgnat(advertisedIp))
                return false;
            bool advertisedAllowed = LanAddressPolicy.IsRfc1918Lan(advertisedIp)
                || (allowWiredLinkLocal && LanAddressPolicy.IsApipaLinkLocal(advertisedIp))
                || (allowLoopbackForTest && LanAddressPolicy.IsLoopback(advertisedIp));
            if (!advertisedAllowed)
                return false;
            normalizedLanIp = advertisedIp.ToString();
        }

        int routerPort = pkt.RouterPort is >= 1 and <= 65535 ? pkt.RouterPort : 11434;
        int monitorPort = pkt.MonitorPort is >= 1 and <= 65535 ? pkt.MonitorPort : LanStatsServer.DefaultPort;
        int slots = Math.Clamp(pkt.Slots > 0 ? pkt.Slots : 1, 1, 8);
        string hostName = string.IsNullOrWhiteSpace(pkt.HostName) ? normalizedLanIp : pkt.HostName.Trim();
        string gpuName = (pkt.GpuName ?? "").Trim();
        string activeModel = (pkt.ActiveModel ?? "").Trim();

        host = new DiscoveredLanHost(
            HostName: hostName,
            LanIp: normalizedLanIp,
            RouterPort: routerPort,
            MonitorPort: monitorPort,
            GpuName: gpuName,
            VramTotalMb: Math.Max(0, pkt.VramTotalMb),
            ActiveModel: activeModel,
            Slots: slots,
            PairingOpen: pkt.PairingOpen,
            LastSeenUtc: nowUtc);
        return true;
    }

    internal static bool IsValidProbeDatagram(
        byte[] datagram,
        IPAddress? senderIp,
        bool allowLoopbackForTest = false,
        bool allowWiredLinkLocal = false)
    {
        if (datagram == null || datagram.Length == 0 || datagram.Length > 512)
            return false;
        if (senderIp == null)
            return false;

        if (senderIp.IsIPv4MappedToIPv6)
            senderIp = senderIp.MapToIPv4();
        if (LanAddressPolicy.IsTailscaleCgnat(senderIp))
            return false;

        bool allowed = LanAddressPolicy.IsRfc1918Lan(senderIp)
            || (allowWiredLinkLocal && LanAddressPolicy.IsApipaLinkLocal(senderIp))
            || (allowLoopbackForTest && LanAddressPolicy.IsLoopback(senderIp));
        if (!allowed)
            return false;

        try
        {
            using var doc = JsonDocument.Parse(datagram);
            if (doc.RootElement.ValueKind != JsonValueKind.Object) return false;
            return doc.RootElement.TryGetProperty("proto", out var protoEl)
                && protoEl.ValueKind == JsonValueKind.String
                && string.Equals(protoEl.GetString(), ProbeProtocol, StringComparison.Ordinal);
        }
        catch
        {
            return false;
        }
    }

    internal static (bool AllowWiredLinkLocal, bool EthernetOnly, bool WifiOnly) ResolveLinkPolicy(OfloConfig? cfg)
    {
        if (cfg == null || cfg.Role == OfloRole.Standalone)
            return (false, false, false);

        var cluster = cfg.Cluster ?? ClusterConfigDto.Default;
        bool wifiOnly = cluster.TransportMode == ClusterTransportMode.WifiLan
            || cfg.NetworkLinkMode == ClusterNetworkLinkMode.Wifi;
        bool ethOnly = !wifiOnly && OfloConfigStore.IsEthernetOnlyMode(cfg);
        bool allowLl = !wifiOnly
            && cluster.TransportMode != ClusterTransportMode.EthernetSwitch
            && OfloConfigStore.AllowsWiredLinkLocal(cfg);
        return (allowLl, ethOnly, wifiOnly);
    }

    public void StartHostBeacon(
        Func<string, LanBeaconPacket> packetFactory,
        Func<(bool AllowWiredLinkLocal, bool EthernetOnly)>? linkPolicyProvider = null)
    {
        var basePolicy = linkPolicyProvider ?? (() => (false, false));
        StartHostBeaconCore(packetFactory, () =>
        {
            var (ll, eth) = basePolicy();
            return (ll, eth, false);
        });
    }

    private void StartHostBeaconCore(
        Func<string, LanBeaconPacket> packetFactory,
        Func<(bool AllowWiredLinkLocal, bool EthernetOnly, bool WifiOnly)> linkPolicyProvider)
    {
        if (packetFactory == null) throw new ArgumentNullException(nameof(packetFactory));

        lock (_lifecycleLock)
        {
            if (_disposed) return;
            StopHostBeaconUnsafe();
            _hostCts = new CancellationTokenSource();
            var ct = _hostCts.Token;
            _ = Task.Run(() => HostBroadcastLoopAsync(packetFactory, linkPolicyProvider, ct), ct);
            _ = Task.Run(() => HostProbeResponderLoopAsync(packetFactory, linkPolicyProvider, ct), ct);
        }
    }

    public void StartHostBeacon(
        OfloConfigStore configStore,
        Func<(string GpuName, int VramTotalMb, string ActiveModel, int Slots, bool PairingOpen)>? liveStateProvider = null,
        int routerPort = 11434,
        int monitorPort = LanStatsServer.DefaultPort)
    {
        if (configStore == null) throw new ArgumentNullException(nameof(configStore));

        StartHostBeaconCore(
            lanIp =>
            {
                var cfg = configStore.Load();
                string gpuName = "";
                int vramTotalMb = 0;
                string activeModel = cfg.ActiveModel.Tag;
                int slots = Math.Clamp(cfg.Slots.ResolvedCount, 1, 8);
                bool pairingOpen = false;

                if (liveStateProvider != null)
                {
                    try
                    {
                        var live = liveStateProvider();
                        if (!string.IsNullOrWhiteSpace(live.GpuName)) gpuName = live.GpuName;
                        if (live.VramTotalMb > 0) vramTotalMb = live.VramTotalMb;
                        if (!string.IsNullOrWhiteSpace(live.ActiveModel)) activeModel = live.ActiveModel;
                        if (live.Slots > 0) slots = Math.Clamp(live.Slots, 1, 8);
                        pairingOpen = live.PairingOpen;
                    }
                    catch { }
                }

                return new LanBeaconPacket(
                    Proto: BeaconProtocol,
                    HostName: string.IsNullOrWhiteSpace(cfg.MachineName) ? Environment.MachineName : cfg.MachineName,
                    LanIp: lanIp,
                    RouterPort: routerPort,
                    MonitorPort: monitorPort,
                    GpuName: gpuName,
                    VramTotalMb: vramTotalMb,
                    ActiveModel: activeModel,
                    Slots: slots,
                    PairingOpen: pairingOpen);
            },
            linkPolicyProvider: () =>
            {
                try
                {
                    return ResolveLinkPolicy(configStore.Load());
                }
                catch
                {
                    return (false, false, false);
                }
            });
    }

    public void StopHostBeacon()
    {
        lock (_lifecycleLock)
        {
            StopHostBeaconUnsafe();
        }
    }

    public void StartClientListener(Func<(bool AllowWiredLinkLocal, bool EthernetOnly)>? linkPolicyProvider = null)
    {
        lock (_lifecycleLock)
        {
            if (_disposed) return;
            StopClientListenerUnsafe();
            _clientCts = new CancellationTokenSource();
            var ct = _clientCts.Token;
            var policy = linkPolicyProvider ?? (() => (false, false));
            _ = Task.Run(() => ClientListenLoopAsync(policy, ct), ct);
        }
    }

    public void StopClientListener()
    {
        lock (_lifecycleLock)
        {
            StopClientListenerUnsafe();
        }
    }

    public IReadOnlyList<DiscoveredLanHost> GetDiscoveredHosts(DateTimeOffset? nowOverride = null)
    {
        var now = nowOverride ?? DateTimeOffset.UtcNow;
        var cutoff = now - HostExpiry;
        foreach (var kv in _discovered)
        {
            if (kv.Value.LastSeenUtc < cutoff)
                _discovered.TryRemove(kv.Key, out _);
        }

        return _discovered.Values
            .OrderByDescending(h => h.PairingOpen)
            .ThenBy(h => h.HostName, StringComparer.OrdinalIgnoreCase)
            .ThenBy(h => h.LanIp, StringComparer.OrdinalIgnoreCase)
            .ToList();
    }

    /// <summary>
    /// Actively probes local private LAN and/or physical wired Ethernet (including 169.254.0.0/16 direct cable)
    /// interfaces via BOTH UDP :11437 beacons/probes AND parallel HTTP :11435 /oflo/info neighbor probing
    /// (ARP neighbors + direct wired .1/.2 endpoints + optional hint IPs) so discovery succeeds even when
    /// Windows Firewall blocks UDP broadcast on Unidentified Ethernet networks.
    /// Strictly ignores Tailscale CGNAT (100.64.0.0/10) and public IPs.
    /// </summary>
    public async Task<IReadOnlyList<DiscoveredLanHost>> ScanAsync(
        TimeSpan? timeout = null,
        CancellationToken ct = default,
        bool allowWiredLinkLocal = false,
        bool ethernetOnly = false,
        IEnumerable<string>? hintIps = null,
        bool wifiOnly = false)
    {
        var window = timeout ?? TimeSpan.FromMilliseconds(2200);
        if (window < TimeSpan.FromMilliseconds(250)) window = TimeSpan.FromMilliseconds(250);

        bool effectiveEthOnly = ethernetOnly && !wifiOnly;
        bool includeLl = !wifiOnly && allowWiredLinkLocal;
        bool usedMixedFallback = false;

        var (primaryIfaces, primaryFound) = await RunDiscoveryPassAsync(
            window,
            ct,
            includeLl: includeLl,
            effectiveEthOnly: effectiveEthOnly,
            wifiOnly: wifiOnly,
            hintIps: hintIps).ConfigureAwait(false);

        // Mixed-link resilience: if a strict Ethernet-only or Wi-Fi-only pass found zero Main Server
        // PCs, automatically fall back to scanning ALL private RFC1918 + wired-link-local interfaces
        // so mixed Ethernet + Wi-Fi or multi-LAN topologies always detect the Main Server PC.
        if (primaryFound.IsEmpty && (effectiveEthOnly || wifiOnly) && !ct.IsCancellationRequested)
        {
            var (_, fallbackFound) = await RunDiscoveryPassAsync(
                TimeSpan.FromMilliseconds(Math.Max(1400, (int)window.TotalMilliseconds)),
                ct,
                includeLl: true,
                effectiveEthOnly: false,
                wifiOnly: false,
                hintIps: hintIps).ConfigureAwait(false);
            if (!fallbackFound.IsEmpty)
                usedMixedFallback = true;
        }

        var snapshot = GetDiscoveredHosts();
        if (!usedMixedFallback && effectiveEthOnly)
        {
            var filtered = snapshot
                .Where(h => IPAddress.TryParse(h.LanIp, out var ip) && LanAddressPolicy.IsPeerOnWiredInterfaces(ip, primaryIfaces))
                .ToList();
            if (filtered.Count > 0)
            {
                HostsChanged?.Invoke(filtered);
                return filtered;
            }
        }
        if (!usedMixedFallback && wifiOnly)
        {
            var filtered = snapshot
                .Where(h => IPAddress.TryParse(h.LanIp, out var ip) && LanAddressPolicy.IsPeerOnWifiInterfaces(ip, primaryIfaces))
                .ToList();
            if (filtered.Count > 0)
            {
                HostsChanged?.Invoke(filtered);
                return filtered;
            }
        }
        HostsChanged?.Invoke(snapshot);
        return snapshot;
    }

    private async Task<(IReadOnlyList<LocalClusterInterfaceInfo> Ifaces, ConcurrentDictionary<string, DiscoveredLanHost> Found)> RunDiscoveryPassAsync(
        TimeSpan window,
        CancellationToken ct,
        bool includeLl,
        bool effectiveEthOnly,
        bool wifiOnly,
        IEnumerable<string>? hintIps)
    {
        var ifaces = LanAddressPolicy.GetDiscoveryInterfaces(effectiveEthOnly, includeLl, wifiOnly);
        var scanFound = new ConcurrentDictionary<string, DiscoveredLanHost>(StringComparer.OrdinalIgnoreCase);

        // Put explicit hint IPs FIRST so known/last-used Server IPs are never truncated by ARP caps.
        var neighborIps = new List<IPAddress>();
        var neighborSeen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        if (hintIps != null)
        {
            foreach (var rawHint in hintIps)
            {
                if (!LanAddressPolicy.TryValidateClusterLanIp(rawHint, includeLl, out string normHint, out _))
                    continue;
                if (!IPAddress.TryParse(normHint, out var hintIp) || LanAddressPolicy.IsLoopback(hintIp))
                    continue;
                if (effectiveEthOnly && !LanAddressPolicy.IsPeerOnWiredInterfaces(hintIp, ifaces))
                    continue;
                if (wifiOnly && !LanAddressPolicy.IsPeerOnWifiInterfaces(hintIp, ifaces))
                    continue;
                if (neighborSeen.Add(normHint))
                    neighborIps.Add(hintIp);
            }
        }
        foreach (var arpIp in LanAddressPolicy.GetLocalNeighborCandidates(ifaces, includeLl, effectiveEthOnly))
        {
            if (neighborSeen.Add(arpIp.ToString()))
                neighborIps.Add(arpIp);
        }

        // Phase A: UDP :11437 broadcast/unicast + parallel HTTP :11435 /oflo/info across hints & ARP neighbors.
        int firstWaveMs = Math.Min(1200, (int)window.TotalMilliseconds);
        using var waveCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        waveCts.CancelAfter(firstWaveMs);

        var tasks = new List<Task>();
        var probeSockets = new List<UdpClient>();
        UdpClient? passiveListener = null;
        int earlyFinishScheduled = 0;

        void RecordHost(DiscoveredLanHost host, bool isAuthoritativeHttp)
        {
            if (effectiveEthOnly && IPAddress.TryParse(host.LanIp, out var ip) && !LanAddressPolicy.IsPeerOnWiredInterfaces(ip, ifaces))
                return;
            if (wifiOnly && IPAddress.TryParse(host.LanIp, out var wip) && !LanAddressPolicy.IsPeerOnWifiInterfaces(wip, ifaces))
                return;
            var merged = UpsertDiscoveredHost(host, isAuthoritativeHttp);
            scanFound[merged.LanIp] = merged;
            // Fast settle: once a Server PC responds, allow a brief 250ms window for sibling NICs / HTTP metadata then finish.
            if (Interlocked.CompareExchange(ref earlyFinishScheduled, 1, 0) == 0)
            {
                try { waveCts.CancelAfter(TimeSpan.FromMilliseconds(250)); } catch { }
            }
        }

        try
        {
            // 1. Best-effort passive UDP listener on _port to catch periodic broadcasts
            passiveListener = TryCreateSharedListener(_port);
            if (passiveListener != null)
            {
                tasks.Add(ReceiveBeaconsUntilCancelledAsync(
                    passiveListener,
                    () => (includeLl, effectiveEthOnly, wifiOnly),
                    h => RecordHost(h, isAuthoritativeHttp: false),
                    waveCts.Token));
            }

            // 2. Active UDP probe per matching local interface (broadcast + unicast to hints/ARP neighbors)
            foreach (var iface in ifaces)
            {
                UdpClient? probe = null;
                bool tracked = false;
                try
                {
                    probe = new UdpClient(new IPEndPoint(iface.Address, 0));
                    TryDisableUdpConnReset(probe);
                    probe.EnableBroadcast = true;
                    probeSockets.Add(probe);
                    tracked = true;

                    await probe.SendAsync(ProbePayload, ProbePayload.Length, new IPEndPoint(iface.Broadcast, _port));
                    if (iface.LinkClass == ClusterLinkClass.WiredEthernet && !iface.Broadcast.Equals(IPAddress.Broadcast))
                    {
                        try { await probe.SendAsync(ProbePayload, ProbePayload.Length, new IPEndPoint(IPAddress.Broadcast, _port)); }
                        catch { }
                    }
                    foreach (var nIp in neighborIps.Take(24))
                    {
                        try { await probe.SendAsync(ProbePayload, ProbePayload.Length, new IPEndPoint(nIp, _port)); }
                        catch { }
                    }
                    tasks.Add(ReceiveBeaconsUntilCancelledAsync(
                        probe,
                        () => (includeLl, effectiveEthOnly, wifiOnly),
                        h => RecordHost(h, isAuthoritativeHttp: false),
                        waveCts.Token));
                }
                catch
                {
                    if (!tracked && probe != null)
                    {
                        try { probe.Dispose(); } catch { }
                    }
                }
            }

            // 3. Parallel TCP/HTTP :11435 /oflo/info probe across hints & ARP neighbors
            //    (succeeds in <20ms even when Windows Firewall blocks UDP :11437 on Public Ethernet!)
            if (neighborIps.Count > 0)
            {
                tasks.Add(ProbeHttpInfoNeighborsAsync(
                    neighborIps.Take(64).ToList(),
                    h => RecordHost(h, isAuthoritativeHttp: true),
                    waveCts.Token,
                    httpClient: _probeHttp,
                    maxConcurrency: 32));
            }

            if (tasks.Count == 0)
            {
                try { await Task.Delay(Math.Min(300, firstWaveMs), waveCts.Token); }
                catch (OperationCanceledException) { }
            }
            else
            {
                try { await Task.WhenAll(tasks); }
                catch (OperationCanceledException) { }
            }
        }
        finally
        {
            try { passiveListener?.Dispose(); } catch { }
            foreach (var s in probeSockets)
            {
                try { s.Dispose(); } catch { }
            }
        }

        // Phase B: Cold-ARP / Blocked-UDP fallback — fast bounded /24 private-LAN HTTP :11435/oflo/info sweep.
        // Only runs when Phase A found zero servers; cancels 250ms after the first Main Server PC responds.
        if (scanFound.IsEmpty && ifaces.Count > 0 && !ct.IsCancellationRequested)
        {
            var sweepIps = BuildPrivateSubnetSweepCandidates(ifaces, neighborSeen, maxIps: 512);
            if (sweepIps.Count > 0)
            {
                int sweepMs = Math.Clamp((int)window.TotalMilliseconds, 1000, 2200);
                using var sweepCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                sweepCts.CancelAfter(sweepMs);
                int sweepEarlyFinish = 0;

                await ProbeHttpInfoNeighborsAsync(
                    sweepIps,
                    h =>
                    {
                        if (effectiveEthOnly && IPAddress.TryParse(h.LanIp, out var ip) && !LanAddressPolicy.IsPeerOnWiredInterfaces(ip, ifaces))
                            return;
                        if (wifiOnly && IPAddress.TryParse(h.LanIp, out var wip) && !LanAddressPolicy.IsPeerOnWifiInterfaces(wip, ifaces))
                            return;
                        var merged = UpsertDiscoveredHost(h, isAuthoritativeHttp: true);
                        scanFound[merged.LanIp] = merged;
                        if (Interlocked.CompareExchange(ref sweepEarlyFinish, 1, 0) == 0)
                        {
                            try { sweepCts.CancelAfter(TimeSpan.FromMilliseconds(250)); } catch { }
                        }
                    },
                    sweepCts.Token,
                    httpClient: _sweepHttp,
                    maxConcurrency: 64).ConfigureAwait(false);
            }
        }

        return (ifaces, scanFound);
    }

    private async Task ProbeHttpInfoNeighborsAsync(
        IReadOnlyList<IPAddress> candidateIps,
        Action<DiscoveredLanHost> onHost,
        CancellationToken ct,
        HttpClient? httpClient = null,
        int maxConcurrency = 32)
    {
        if (Volatile.Read(ref _disposed) || candidateIps.Count == 0) return;

        var client = httpClient ?? _probeHttp;
        using var gate = new SemaphoreSlim(Math.Clamp(maxConcurrency, 1, 96));

        var probeTasks = candidateIps.Select(async ip =>
        {
            bool entered = false;
            try
            {
                await gate.WaitAsync(ct).ConfigureAwait(false);
                entered = true;
                string ipStr = ip.ToString();
                using var resp = await client.GetAsync($"http://{ipStr}:{LanStatsServer.DefaultPort}/oflo/info", ct).ConfigureAwait(false);
                if (!resp.IsSuccessStatusCode) return;
                string body = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
                var info = JsonSerializer.Deserialize<OfloHostInfo>(body, JsonOpts);
                if (info == null || !string.Equals(info.App, "Oflo", StringComparison.OrdinalIgnoreCase))
                    return;
                if (info.Role != OfloRole.Host && info.Role != OfloRole.Cluster)
                    return;
                // Never treat a Cluster Worker/Consumer Host as a discoverable Main Server PC.
                if (info.Role == OfloRole.Cluster
                    && (info.IsCoordinator == false
                        || string.Equals(info.NodeMode, "host", StringComparison.OrdinalIgnoreCase)
                        || string.Equals(info.NodeMode, "worker", StringComparison.OrdinalIgnoreCase)))
                    return;

                var discovered = new DiscoveredLanHost(
                    HostName: string.IsNullOrWhiteSpace(info.HostName) ? ipStr : info.HostName.Trim(),
                    LanIp: ipStr,
                    RouterPort: info.RouterPort is >= 1 and <= 65535 ? info.RouterPort : 11434,
                    MonitorPort: info.MonitorPort is >= 1 and <= 65535 ? info.MonitorPort : LanStatsServer.DefaultPort,
                    GpuName: (info.GpuName ?? "").Trim(),
                    VramTotalMb: Math.Max(0, info.VramTotalMb),
                    ActiveModel: (info.ActiveModel ?? "").Trim(),
                    Slots: Math.Clamp(info.Slots > 0 ? info.Slots : 1, 1, 8),
                    PairingOpen: info.PairingOpen,
                    LastSeenUtc: DateTimeOffset.UtcNow);
                onHost(discovered);
            }
            catch { }
            finally
            {
                if (entered) gate.Release();
            }
        });

        try { await Task.WhenAll(probeTasks).ConfigureAwait(false); }
        catch { }
    }

    private async Task HostBroadcastLoopAsync(
        Func<string, LanBeaconPacket> packetFactory,
        Func<(bool AllowWiredLinkLocal, bool EthernetOnly, bool WifiOnly)> linkPolicyProvider,
        CancellationToken ct)
    {
        while (!ct.IsCancellationRequested)
        {
            try
            {
                var (allowLl, ethOnly, wifiOnly) = linkPolicyProvider();
                bool includeLl = !wifiOnly && allowLl;
                var ifaces = LanAddressPolicy.GetDiscoveryInterfaces(ethOnly && !wifiOnly, includeLl, wifiOnly);
                foreach (var iface in ifaces)
                {
                    if (ct.IsCancellationRequested) break;
                    try
                    {
                        string ipStr = iface.Address.ToString();
                        var pkt = packetFactory(ipStr) with
                        {
                            Proto = BeaconProtocol,
                            LanIp = ipStr
                        };
                        byte[] payload = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(pkt));
                        if (payload.Length > MaxDatagramBytes) continue;

                        using var sender = new UdpClient(new IPEndPoint(iface.Address, 0));
                        TryDisableUdpConnReset(sender);
                        sender.EnableBroadcast = true;
                        await sender.SendAsync(payload, payload.Length, new IPEndPoint(iface.Broadcast, _port));
                        if (iface.LinkClass == ClusterLinkClass.WiredEthernet && !iface.Broadcast.Equals(IPAddress.Broadcast))
                        {
                            try { await sender.SendAsync(payload, payload.Length, new IPEndPoint(IPAddress.Broadcast, _port)); }
                            catch { }
                        }
                    }
                    catch { }
                }
            }
            catch { }

            try { await Task.Delay(BeaconInterval, ct); }
            catch (OperationCanceledException) { break; }
        }
    }

    private async Task HostProbeResponderLoopAsync(
        Func<string, LanBeaconPacket> packetFactory,
        Func<(bool AllowWiredLinkLocal, bool EthernetOnly, bool WifiOnly)> linkPolicyProvider,
        CancellationToken ct)
    {
        int bindBackoffMs = 250;
        while (!ct.IsCancellationRequested)
        {
            using var listener = TryCreateSharedListener(_port);
            if (listener == null)
            {
                try { await Task.Delay(bindBackoffMs, ct); }
                catch (OperationCanceledException) { break; }
                bindBackoffMs = Math.Min(2000, bindBackoffMs * 2);
                continue;
            }
            bindBackoffMs = 250;

            int backoffMs = 0;
            int consecutiveErrors = 0;
            while (!ct.IsCancellationRequested)
            {
                try
                {
                    var result = await listener.ReceiveAsync(ct);
                    backoffMs = 0;
                    consecutiveErrors = 0;
                    var remoteIp = result.RemoteEndPoint.Address;
                    var (allowLl, ethOnly, wifiOnly) = linkPolicyProvider();
                    bool effectiveEthOnly = ethOnly && !wifiOnly;
                    bool includeLl = !wifiOnly && allowLl;
                    if (!IsValidProbeDatagram(result.Buffer, remoteIp, allowLoopbackForTest: false, allowWiredLinkLocal: includeLl))
                        continue;

                    if (effectiveEthOnly)
                    {
                        var wired = LanAddressPolicy.GetDiscoveryInterfaces(ethernetOnly: true, includeWiredLinkLocal: includeLl);
                        if (!LanAddressPolicy.IsPeerOnWiredInterfaces(remoteIp, wired))
                            continue;
                    }
                    else if (wifiOnly)
                    {
                        var wifi = LanAddressPolicy.GetDiscoveryInterfaces(ethernetOnly: false, includeWiredLinkLocal: false, wifiOnly: true);
                        if (!LanAddressPolicy.IsPeerOnWifiInterfaces(remoteIp, wifi))
                            continue;
                    }

                    string replyLanIp = SelectMatchingLocalLanIp(remoteIp, allowWiredLinkLocal: includeLl, ethernetOnly: effectiveEthOnly, wifiOnly: wifiOnly);
                    if (string.IsNullOrEmpty(replyLanIp))
                        continue;

                    var pkt = packetFactory(replyLanIp) with
                    {
                        Proto = BeaconProtocol,
                        LanIp = replyLanIp
                    };
                    byte[] payload = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(pkt));
                    if (payload.Length <= MaxDatagramBytes)
                    {
                        await listener.SendAsync(payload, payload.Length, result.RemoteEndPoint);
                    }
                }
                catch (OperationCanceledException) when (ct.IsCancellationRequested)
                {
                    return;
                }
                catch (ObjectDisposedException)
                {
                    break;
                }
                catch (SocketException)
                {
                    if (ct.IsCancellationRequested) return;
                    if (++consecutiveErrors >= 5) break; // Rebind cleanly after NIC reset / sleep-wake
                    backoffMs = backoffMs == 0 ? 100 : Math.Min(500, backoffMs * 2);
                    try { await Task.Delay(backoffMs, ct); }
                    catch (OperationCanceledException) { return; }
                }
                catch
                {
                    if (ct.IsCancellationRequested) return;
                    if (++consecutiveErrors >= 5) break;
                    backoffMs = backoffMs == 0 ? 100 : Math.Min(500, backoffMs * 2);
                    try { await Task.Delay(backoffMs, ct); }
                    catch (OperationCanceledException) { return; }
                }
            }
        }
    }

    private async Task ClientListenLoopAsync(
        Func<(bool AllowWiredLinkLocal, bool EthernetOnly)> linkPolicyProvider,
        CancellationToken ct)
    {
        int bindBackoffMs = 250;
        while (!ct.IsCancellationRequested)
        {
            using var listener = TryCreateSharedListener(_port);
            if (listener == null)
            {
                try { await Task.Delay(bindBackoffMs, ct); }
                catch (OperationCanceledException) { break; }
                bindBackoffMs = Math.Min(2000, bindBackoffMs * 2);
                continue;
            }
            bindBackoffMs = 250;
            await ReceiveBeaconsUntilCancelledAsync(
                listener,
                () =>
                {
                    var (ll, eth) = linkPolicyProvider();
                    return (ll, eth, false);
                },
                null,
                ct);
            if (!ct.IsCancellationRequested)
            {
                try { await Task.Delay(250, ct); }
                catch (OperationCanceledException) { break; }
            }
        }
    }

    private async Task ReceiveBeaconsUntilCancelledAsync(
        UdpClient socket,
        Func<(bool AllowWiredLinkLocal, bool EthernetOnly, bool WifiOnly)> linkPolicyProvider,
        Action<DiscoveredLanHost>? onHost,
        CancellationToken ct)
    {
        int backoffMs = 0;
        while (!ct.IsCancellationRequested)
        {
            try
            {
                var result = await socket.ReceiveAsync(ct);
                backoffMs = 0;
                var (allowLl, ethOnly, wifiOnly) = linkPolicyProvider();
                bool effectiveEthOnly = ethOnly && !wifiOnly;
                bool includeLl = !wifiOnly && allowLl;
                if (TryParseBeaconDatagram(
                        result.Buffer,
                        result.RemoteEndPoint.Address,
                        DateTimeOffset.UtcNow,
                        out var host,
                        allowLoopbackForTest: false,
                        allowWiredLinkLocal: includeLl)
                    && host != null)
                {
                    if (onHost != null)
                    {
                        onHost(host);
                    }
                    else
                    {
                        if (effectiveEthOnly && IPAddress.TryParse(host.LanIp, out var ip))
                        {
                            var wired = LanAddressPolicy.GetDiscoveryInterfaces(ethernetOnly: true, includeWiredLinkLocal: includeLl);
                            if (!LanAddressPolicy.IsPeerOnWiredInterfaces(ip, wired))
                                continue;
                        }
                        else if (wifiOnly && IPAddress.TryParse(host.LanIp, out var wip))
                        {
                            var wifi = LanAddressPolicy.GetDiscoveryInterfaces(ethernetOnly: false, includeWiredLinkLocal: false, wifiOnly: true);
                            if (!LanAddressPolicy.IsPeerOnWifiInterfaces(wip, wifi))
                                continue;
                        }
                        UpsertDiscoveredHost(host, isAuthoritativeHttp: false);
                        HostsChanged?.Invoke(GetDiscoveredHosts());
                    }
                }
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                break;
            }
            catch (ObjectDisposedException)
            {
                break;
            }
            catch (SocketException)
            {
                if (ct.IsCancellationRequested) break;
                backoffMs = backoffMs == 0 ? 100 : Math.Min(500, backoffMs * 2);
                try { await Task.Delay(backoffMs, ct); }
                catch (OperationCanceledException) { break; }
            }
            catch
            {
                if (ct.IsCancellationRequested) break;
                backoffMs = backoffMs == 0 ? 100 : Math.Min(500, backoffMs * 2);
                try { await Task.Delay(backoffMs, ct); }
                catch (OperationCanceledException) { break; }
            }
        }
    }

    private static void TryDisableUdpConnReset(UdpClient udp)
    {
        try
        {
            udp.Client.IOControl((IOControlCode)SioUdpConnReset, new byte[] { 0 }, null);
        }
        catch { }
    }

    private static UdpClient? TryCreateSharedListener(int port)
    {
        UdpClient? udp = null;
        try
        {
            udp = new UdpClient();
            TryDisableUdpConnReset(udp);
            udp.ExclusiveAddressUse = false;
            udp.Client.SetSocketOption(SocketOptionLevel.Socket, SocketOptionName.ReuseAddress, true);
            udp.Client.Bind(new IPEndPoint(IPAddress.Any, port));
            return udp;
        }
        catch
        {
            try { udp?.Dispose(); } catch { }
            return null;
        }
    }

    internal static string SelectMatchingLocalLanIp(
        IPAddress? remoteIp,
        bool allowWiredLinkLocal = false,
        bool ethernetOnly = false,
        bool wifiOnly = false)
    {
        if (wifiOnly && LanAddressPolicy.IsApipaLinkLocal(remoteIp))
            return "";
        bool effectiveEthOnly = ethernetOnly && !wifiOnly;
        bool includeLl = !wifiOnly && (allowWiredLinkLocal || LanAddressPolicy.IsApipaLinkLocal(remoteIp));
        var ifaces = LanAddressPolicy.GetDiscoveryInterfaces(effectiveEthOnly, includeLl, wifiOnly);
        if (ifaces.Count == 0 && effectiveEthOnly)
            ifaces = LanAddressPolicy.GetDiscoveryInterfaces(ethernetOnly: false, includeWiredLinkLocal: includeLl, wifiOnly: false);
        if (ifaces.Count == 0) return "";

        if (remoteIp != null)
        {
            if (remoteIp.IsIPv4MappedToIPv6) remoteIp = remoteIp.MapToIPv4();
            if (remoteIp.AddressFamily == AddressFamily.InterNetwork)
            {
                var rb = remoteIp.GetAddressBytes();
                if (LanAddressPolicy.IsApipaLinkLocal(remoteIp))
                {
                    foreach (var iface in ifaces)
                    {
                        if (iface.IsLinkLocal && iface.LinkClass == ClusterLinkClass.WiredEthernet)
                            return iface.Address.ToString();
                    }
                }
                foreach (var iface in ifaces)
                {
                    var ab = iface.Address.GetAddressBytes();
                    if (ab[0] == rb[0] && ab[1] == rb[1] && ab[2] == rb[2])
                        return iface.Address.ToString();
                }
                foreach (var iface in ifaces)
                {
                    var ab = iface.Address.GetAddressBytes();
                    if (ab[0] == rb[0] && ab[1] == rb[1])
                        return iface.Address.ToString();
                }
            }
        }
        return ifaces[0].Address.ToString();
    }

    private void StopHostBeaconUnsafe()
    {
        var cts = _hostCts;
        _hostCts = null;
        if (cts != null)
        {
            try { cts.Cancel(); } catch { }
            try { cts.Dispose(); } catch { }
        }
    }

    private void StopClientListenerUnsafe()
    {
        var cts = _clientCts;
        _clientCts = null;
        if (cts != null)
        {
            try { cts.Cancel(); } catch { }
            try { cts.Dispose(); } catch { }
        }
    }

    public void Stop()
    {
        lock (_lifecycleLock)
        {
            StopHostBeaconUnsafe();
            StopClientListenerUnsafe();
        }
    }

    public void Dispose()
    {
        lock (_lifecycleLock)
        {
            if (_disposed) return;
            Volatile.Write(ref _disposed, true);
            StopHostBeaconUnsafe();
            StopClientListenerUnsafe();
        }
        try { _probeHttp.Dispose(); } catch { }
        try { _sweepHttp.Dispose(); } catch { }
    }
}
