using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Net;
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

    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNameCaseInsensitive = true
    };

    private static readonly byte[] ProbePayload = Encoding.UTF8.GetBytes("{\"proto\":\"" + ProbeProtocol + "\"}");

    private readonly int _port;
    private readonly object _lifecycleLock = new();
    private readonly ConcurrentDictionary<string, DiscoveredLanHost> _discovered = new(StringComparer.OrdinalIgnoreCase);

    private CancellationTokenSource? _hostCts;
    private CancellationTokenSource? _clientCts;
    private bool _disposed;

    public event Action<IReadOnlyList<DiscoveredLanHost>>? HostsChanged;

    public bool IsHostBeaconing => _hostCts != null && !_hostCts.IsCancellationRequested;
    public bool IsClientListening => _clientCts != null && !_clientCts.IsCancellationRequested;
    public int Port => _port;

    public LanDiscoveryService(int port = DiscoveryPort)
    {
        _port = port > 0 ? port : DiscoveryPort;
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
        bool allowLoopbackForTest = false)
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

    internal static bool IsValidProbeDatagram(byte[] datagram, IPAddress? senderIp, bool allowLoopbackForTest = false)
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

    public void StartHostBeacon(Func<string, LanBeaconPacket> packetFactory)
    {
        if (packetFactory == null) throw new ArgumentNullException(nameof(packetFactory));

        lock (_lifecycleLock)
        {
            if (_disposed) return;
            StopHostBeaconUnsafe();
            _hostCts = new CancellationTokenSource();
            var ct = _hostCts.Token;
            _ = Task.Run(() => HostBroadcastLoopAsync(packetFactory, ct), ct);
            _ = Task.Run(() => HostProbeResponderLoopAsync(packetFactory, ct), ct);
        }
    }

    public void StartHostBeacon(
        OfloConfigStore configStore,
        Func<(string GpuName, int VramTotalMb, string ActiveModel, int Slots, bool PairingOpen)>? liveStateProvider = null,
        int routerPort = 11434,
        int monitorPort = LanStatsServer.DefaultPort)
    {
        if (configStore == null) throw new ArgumentNullException(nameof(configStore));

        StartHostBeacon(lanIp =>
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
        });
    }

    public void StopHostBeacon()
    {
        lock (_lifecycleLock)
        {
            StopHostBeaconUnsafe();
        }
    }

    public void StartClientListener()
    {
        lock (_lifecycleLock)
        {
            if (_disposed) return;
            StopClientListenerUnsafe();
            _clientCts = new CancellationTokenSource();
            var ct = _clientCts.Token;
            _ = Task.Run(() => ClientListenLoopAsync(ct), ct);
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
    /// Actively probes all local RFC1918 subnets on UDP :11437 and collects both direct probe replies
    /// and periodic host beacons during the scan window. Strictly ignores Tailscale and public IPs.
    /// </summary>
    public async Task<IReadOnlyList<DiscoveredLanHost>> ScanAsync(
        TimeSpan? timeout = null,
        CancellationToken ct = default)
    {
        var window = timeout ?? TimeSpan.FromMilliseconds(2200);
        if (window < TimeSpan.FromMilliseconds(250)) window = TimeSpan.FromMilliseconds(250);

        using var scanCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        scanCts.CancelAfter(window);

        var tasks = new List<Task>();
        var probeSockets = new List<UdpClient>();
        UdpClient? passiveListener = null;

        try
        {
            // 1. Best-effort passive listener on _port to catch periodic broadcasts
            passiveListener = TryCreateSharedListener(_port);
            if (passiveListener != null)
            {
                tasks.Add(ReceiveBeaconsUntilCancelledAsync(passiveListener, scanCts.Token));
            }

            // 2. Active probe per local RFC1918 interface so hosts reply immediately via unicast
            var ifaces = LanAddressPolicy.GetLocalRfc1918Interfaces();
            foreach (var (localIp, broadcastIp) in ifaces)
            {
                try
                {
                    var probe = new UdpClient(new IPEndPoint(localIp, 0));
                    probe.EnableBroadcast = true;
                    probeSockets.Add(probe);

                    var targetEp = new IPEndPoint(broadcastIp, _port);
                    await probe.SendAsync(ProbePayload, ProbePayload.Length, targetEp);
                    tasks.Add(ReceiveBeaconsUntilCancelledAsync(probe, scanCts.Token));
                }
                catch { }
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
        HostsChanged?.Invoke(snapshot);
        return snapshot;
    }

    private async Task HostBroadcastLoopAsync(Func<string, LanBeaconPacket> packetFactory, CancellationToken ct)
    {
        while (!ct.IsCancellationRequested)
        {
            try
            {
                var ifaces = LanAddressPolicy.GetLocalRfc1918Interfaces();
                foreach (var (localIp, broadcastIp) in ifaces)
                {
                    if (ct.IsCancellationRequested) break;
                    try
                    {
                        string ipStr = localIp.ToString();
                        var pkt = packetFactory(ipStr) with
                        {
                            Proto = BeaconProtocol,
                            LanIp = ipStr
                        };
                        byte[] payload = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(pkt));
                        if (payload.Length > MaxDatagramBytes) continue;

                        using var sender = new UdpClient(new IPEndPoint(localIp, 0));
                        sender.EnableBroadcast = true;
                        await sender.SendAsync(payload, payload.Length, new IPEndPoint(broadcastIp, _port));
                    }
                    catch { }
                }
            }
            catch { }

            try { await Task.Delay(BeaconInterval, ct); }
            catch (OperationCanceledException) { break; }
        }
    }

    private async Task HostProbeResponderLoopAsync(Func<string, LanBeaconPacket> packetFactory, CancellationToken ct)
    {
        using var listener = TryCreateSharedListener(_port);
        if (listener == null) return;

        while (!ct.IsCancellationRequested)
        {
            try
            {
                var result = await listener.ReceiveAsync(ct);
                var remoteIp = result.RemoteEndPoint.Address;
                if (!IsValidProbeDatagram(result.Buffer, remoteIp))
                    continue;

                string replyLanIp = SelectMatchingLocalLanIp(remoteIp);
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
                break;
            }
            catch (ObjectDisposedException)
            {
                break;
            }
            catch { }
        }
    }

    private async Task ClientListenLoopAsync(CancellationToken ct)
    {
        using var listener = TryCreateSharedListener(_port);
        if (listener == null) return;
        await ReceiveBeaconsUntilCancelledAsync(listener, ct);
    }

    private async Task ReceiveBeaconsUntilCancelledAsync(UdpClient socket, CancellationToken ct)
    {
        while (!ct.IsCancellationRequested)
        {
            try
            {
                var result = await socket.ReceiveAsync(ct);
                if (TryParseBeaconDatagram(result.Buffer, result.RemoteEndPoint.Address, DateTimeOffset.UtcNow, out var host)
                    && host != null)
                {
                    _discovered[host.LanIp] = host;
                    HostsChanged?.Invoke(GetDiscoveredHosts());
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
            catch { }
        }
    }

    private static UdpClient? TryCreateSharedListener(int port)
    {
        try
        {
            var udp = new UdpClient();
            udp.ExclusiveAddressUse = false;
            udp.Client.SetSocketOption(SocketOptionLevel.Socket, SocketOptionName.ReuseAddress, true);
            udp.Client.Bind(new IPEndPoint(IPAddress.Any, port));
            return udp;
        }
        catch
        {
            return null;
        }
    }

    internal static string SelectMatchingLocalLanIp(IPAddress? remoteIp)
    {
        var ifaces = LanAddressPolicy.GetLocalRfc1918Interfaces();
        if (ifaces.Count == 0) return "";

        if (remoteIp != null)
        {
            if (remoteIp.IsIPv4MappedToIPv6) remoteIp = remoteIp.MapToIPv4();
            if (remoteIp.AddressFamily == AddressFamily.InterNetwork)
            {
                var rb = remoteIp.GetAddressBytes();
                foreach (var (addr, _) in ifaces)
                {
                    var ab = addr.GetAddressBytes();
                    if (ab[0] == rb[0] && ab[1] == rb[1] && ab[2] == rb[2])
                        return addr.ToString();
                }
                foreach (var (addr, _) in ifaces)
                {
                    var ab = addr.GetAddressBytes();
                    if (ab[0] == rb[0] && ab[1] == rb[1])
                        return addr.ToString();
                }
            }
        }
        return ifaces[0].Address.ToString();
    }

    private void StopHostBeaconUnsafe()
    {
        if (_hostCts != null)
        {
            try { _hostCts.Cancel(); } catch { }
            try { _hostCts.Dispose(); } catch { }
            _hostCts = null;
        }
    }

    private void StopClientListenerUnsafe()
    {
        if (_clientCts != null)
        {
            try { _clientCts.Cancel(); } catch { }
            try { _clientCts.Dispose(); } catch { }
            _clientCts = null;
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
            _disposed = true;
            StopHostBeaconUnsafe();
            StopClientListenerUnsafe();
        }
    }
}
