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

        int? clusterPort = pkt.ClusterPort is >= 1 and <= 65535 ? pkt.ClusterPort : null;
        ClusterLinkClass? linkClass = pkt.LinkClass != ClusterLinkClass.Unknown ? pkt.LinkClass : null;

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
            LastSeenUtc: nowUtc,
            ClusterCapable: pkt.ClusterCapable,
            ClusterPort: clusterPort,
            LinkClass: linkClass);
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

                bool clusterCapable = cfg.Role == OfloRole.Host || OfloConfigStore.IsClusterServer(cfg);
                int clusterPort = cfg.Cluster?.CoordinatorPort is >= 1024 and <= 65535
                    ? cfg.Cluster.CoordinatorPort
                    : ClusterConfigDto.DefaultCoordinatorPort;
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
                    PairingOpen: pairingOpen,
                    ClusterCapable: clusterCapable,
                    ClusterPort: clusterCapable ? clusterPort : 0);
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
        var basePolicy = linkPolicyProvider ?? (() => (false, false));
        StartClientListener(() =>
        {
            var (ll, eth) = basePolicy();
            return (ll, eth, false);
        });
    }

    public void StartClientListener(Func<(bool AllowWiredLinkLocal, bool EthernetOnly, bool WifiOnly)> linkPolicyProvider)
    {
        lock (_lifecycleLock)
        {
            if (_disposed) return;
            StopClientListenerUnsafe();
            _clientCts = new CancellationTokenSource();
            var ct = _clientCts.Token;
            _ = Task.Run(() => ClientListenLoopAsync(linkPolicyProvider, ct), ct);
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

        using var scanCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        scanCts.CancelAfter(window);

        var tasks = new List<Task>();
        var probeSockets = new List<UdpClient>();
        UdpClient? passiveListener = null;

        bool effectiveEthOnly = ethernetOnly && !wifiOnly;
        bool includeLl = !wifiOnly && allowWiredLinkLocal;
        var ifaces = LanAddressPolicy.GetDiscoveryInterfaces(effectiveEthOnly, includeLl, wifiOnly);
        var scanFound = new ConcurrentDictionary<string, DiscoveredLanHost>(StringComparer.OrdinalIgnoreCase);
        int earlyFinishScheduled = 0;

        void RecordHost(DiscoveredLanHost host)
        {
            if (effectiveEthOnly && IPAddress.TryParse(host.LanIp, out var ip) && !LanAddressPolicy.IsPeerOnWiredInterfaces(ip, ifaces))
                return;
            if (wifiOnly && IPAddress.TryParse(host.LanIp, out var wip) && !LanAddressPolicy.IsPeerOnWifiInterfaces(wip, ifaces))
                return;
            _discovered[host.LanIp] = host;
            scanFound[host.LanIp] = host;
            // Fast settle: once a Server PC responds, allow a brief 250ms window for sibling NICs then finish immediately.
            if (Interlocked.CompareExchange(ref earlyFinishScheduled, 1, 0) == 0)
            {
                try { scanCts.CancelAfter(TimeSpan.FromMilliseconds(250)); } catch { }
            }
        }

        // Gather ARP neighbors + wired direct .1/.2 + explicit hint IPs (e.g. LastKnownLanHost)
        var neighborIps = LanAddressPolicy.GetLocalNeighborCandidates(ifaces, includeLl, effectiveEthOnly).ToList();
        var neighborSeen = new HashSet<string>(neighborIps.Select(i => i.ToString()), StringComparer.OrdinalIgnoreCase);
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

        try
        {
            // 1. Best-effort passive UDP listener on _port to catch periodic broadcasts
            passiveListener = TryCreateSharedListener(_port);
            if (passiveListener != null)
            {
                tasks.Add(ReceiveBeaconsUntilCancelledAsync(
                    passiveListener,
                    () => (includeLl, effectiveEthOnly, wifiOnly),
                    RecordHost,
                    scanCts.Token));
            }

            // 2. Active UDP probe per matching local interface (broadcast + unicast to ARP neighbors)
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
                    foreach (var nIp in neighborIps.Take(16))
                    {
                        try { await probe.SendAsync(ProbePayload, ProbePayload.Length, new IPEndPoint(nIp, _port)); }
                        catch { }
                    }
                    tasks.Add(ReceiveBeaconsUntilCancelledAsync(
                        probe,
                        () => (includeLl, effectiveEthOnly, wifiOnly),
                        RecordHost,
                        scanCts.Token));
                }
                catch
                {
                    if (!tracked && probe != null)
                    {
                        try { probe.Dispose(); } catch { }
                    }
                }
            }

            // 3. Parallel TCP/HTTP :11435 /oflo/info probe across ARP neighbors & wired peer hints
            //    (succeeds in <20ms even when Windows Firewall blocks UDP :11437 on Public Ethernet!)
            if (neighborIps.Count > 0)
            {
                tasks.Add(ProbeHttpInfoNeighborsAsync(neighborIps.Take(32).ToList(), RecordHost, scanCts.Token));
            }

            if (tasks.Count == 0)
            {
                try { await Task.Delay(Math.Min(500, (int)window.TotalMilliseconds), scanCts.Token); }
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

        var snapshot = GetDiscoveredHosts();
        if (ethernetOnly && !wifiOnly)
        {
            var filtered = snapshot
                .Where(h => IPAddress.TryParse(h.LanIp, out var ip) && LanAddressPolicy.IsPeerOnWiredInterfaces(ip, ifaces))
                .ToList();
            HostsChanged?.Invoke(filtered);
            return filtered;
        }
        if (wifiOnly)
        {
            var filtered = snapshot
                .Where(h => IPAddress.TryParse(h.LanIp, out var ip) && LanAddressPolicy.IsPeerOnWifiInterfaces(ip, ifaces))
                .ToList();
            HostsChanged?.Invoke(filtered);
            return filtered;
        }
        HostsChanged?.Invoke(snapshot);
        return snapshot;
    }

    private async Task ProbeHttpInfoNeighborsAsync(
        IReadOnlyList<IPAddress> candidateIps,
        Action<DiscoveredLanHost> onHost,
        CancellationToken ct)
    {
        if (Volatile.Read(ref _disposed)) return;

        var probeTasks = candidateIps.Select(async ip =>
        {
            string ipStr = ip.ToString();
            try
            {
                using var resp = await _probeHttp.GetAsync($"http://{ipStr}:{LanStatsServer.DefaultPort}/oflo/info", ct).ConfigureAwait(false);
                if (!resp.IsSuccessStatusCode) return;
                string body = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
                var info = JsonSerializer.Deserialize<OfloHostInfo>(body, JsonOpts);
                if (info == null || !IsDiscoverableMainServer(info))
                    return;

                bool clusterCapable = info.IsCoordinator == true
                    || info.Role == OfloRole.Host
                    || string.Equals(info.NodeMode, "server", StringComparison.OrdinalIgnoreCase);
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
                    LastSeenUtc: DateTimeOffset.UtcNow,
                    ClusterCapable: clusterCapable,
                    ClusterPort: clusterCapable ? ClusterConfigDto.DefaultCoordinatorPort : null);
                onHost(discovered);
            }
            catch { }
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
                            LanIp = ipStr,
                            LinkClass = iface.LinkClass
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
                    if (IPAddress.TryParse(replyLanIp, out var replyAddr)
                        && LanAddressPolicy.IsApipaLinkLocal(replyAddr)
                        && pkt.LinkClass == ClusterLinkClass.Unknown)
                    {
                        pkt = pkt with { LinkClass = ClusterLinkClass.WiredEthernet };
                    }
                    byte[] payload = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(pkt));
                    if (payload.Length <= MaxDatagramBytes)
                    {
                        bool sentViaIface = false;
                        if (ShouldSendProbeReplyViaBoundInterface(replyLanIp)
                            && IPAddress.TryParse(replyLanIp, out var ifaceAddr))
                        {
                            sentViaIface = await TrySendViaInterfaceAsync(ifaceAddr, payload, result.RemoteEndPoint);
                        }
                        if (!sentViaIface)
                        {
                            await listener.SendAsync(payload, payload.Length, result.RemoteEndPoint);
                        }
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
            await ReceiveBeaconsUntilCancelledAsync(
                listener,
                linkPolicyProvider,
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
                        _discovered[host.LanIp] = host;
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

    /// <summary>
    /// Direct-Ethernet 169.254/16 probe replies must leave the wired NIC; sending from the
    /// shared 0.0.0.0:11437 socket is misrouted over Wi-Fi on dual-homed Windows hosts.
    /// </summary>
    internal static bool ShouldSendProbeReplyViaBoundInterface(string? replyLanIp)
        => IPAddress.TryParse(replyLanIp, out var ip) && LanAddressPolicy.IsApipaLinkLocal(ip);

    internal static bool IsDiscoverableMainServer(OfloHostInfo? info)
    {
        if (info == null || !string.Equals(info.App, "Oflo", StringComparison.OrdinalIgnoreCase))
            return false;
        if (info.Role == OfloRole.Host)
            return true;
        if (info.Role != OfloRole.Cluster)
            return false;
        if (info.IsCoordinator == true)
            return true;
        if (string.Equals(info.NodeMode, "server", StringComparison.OrdinalIgnoreCase)
            || string.Equals(info.NodeMode, "coordinator", StringComparison.OrdinalIgnoreCase))
            return true;
        // Older daemons omitted isCoordinator/nodeMode. Keep Host-role servers discoverable
        // above; Cluster workers advertise host/worker and must not look like the Main Server.
        if (info.IsCoordinator == false)
            return false;
        if (string.Equals(info.NodeMode, "host", StringComparison.OrdinalIgnoreCase)
            || string.Equals(info.NodeMode, "worker", StringComparison.OrdinalIgnoreCase)
            || string.Equals(info.NodeMode, "node", StringComparison.OrdinalIgnoreCase))
            return false;
        return true;
    }

    private static async Task<bool> TrySendViaInterfaceAsync(IPAddress localIp, byte[] payload, IPEndPoint remote)
    {
        try
        {
            using var ifaceSock = new UdpClient(new IPEndPoint(localIp, 0));
            TryDisableUdpConnReset(ifaceSock);
            ifaceSock.EnableBroadcast = true;
            await ifaceSock.SendAsync(payload, payload.Length, remote);
            return true;
        }
        catch
        {
            return false;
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
    }
}
