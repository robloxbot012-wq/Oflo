using System.Diagnostics;
using System.IO;
using System.Net.Http;
using System.Net.Http.Json;
using System.Net.NetworkInformation;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using OfloNode.Models;

namespace OfloNode.Services;

public sealed record LocalNicCandidate(
    NetworkInterfaceType InterfaceType,
    string Name,
    string Description,
    string IpAddress,
    double SpeedMbps,
    bool IsUp = true);

public sealed class NodeSupervisorClient : IDisposable
{
    public const string DefaultBaseUrl = "http://127.0.0.1:11438";
    public const string StatusEndpointPath = "/oflo/node/status";

    private readonly HttpClient _http;
    private readonly bool _ownsHttp;
    private readonly bool _hasCustomHandler;
    private readonly string _baseUrl;
    private int _preferredTransport = (int)ClusterTransportMode.Auto;
    private int _daemonLaunchAttempted;

    public string BaseUrl => _baseUrl;
    public string StatusEndpointUrl => $"{_baseUrl}{StatusEndpointPath}";
    public string LastError { get; private set; } = string.Empty;

    public NodeSupervisorClient(string? baseUrl = null, HttpMessageHandler? handler = null)
    {
        if (string.IsNullOrWhiteSpace(baseUrl))
        {
            _baseUrl = DefaultBaseUrl;
        }
        else
        {
            if (!NodeApplianceFormatting.TryValidateSupervisorEndpoint(
                baseUrl,
                ClusterTransportMode.Auto,
                out string validatedBaseUrl,
                out string validationError))
            {
                throw new ArgumentException(validationError, nameof(baseUrl));
            }
            _baseUrl = validatedBaseUrl;
        }

        _hasCustomHandler = handler != null;
        if (handler != null)
        {
            _http = new HttpClient(handler, disposeHandler: false) { Timeout = Timeout.InfiniteTimeSpan };
            _ownsHttp = true;
        }
        else
        {
            var defaultHandler = new SocketsHttpHandler
            {
                UseProxy = false,
                ConnectTimeout = TimeSpan.FromSeconds(2),
                PooledConnectionLifetime = TimeSpan.FromMinutes(2),
                PooledConnectionIdleTimeout = TimeSpan.FromSeconds(90)
            };
            _http = new HttpClient(defaultHandler, disposeHandler: true) { Timeout = Timeout.InfiniteTimeSpan };
            _ownsHttp = true;
        }
    }

    public static string? ResolveNodeDaemonPath(string? baseDirectoryOverride = null)
    {
        string baseDir = string.IsNullOrWhiteSpace(baseDirectoryOverride)
            ? AppContext.BaseDirectory
            : baseDirectoryOverride;

        var candidates = new List<string>
        {
            Path.Combine(baseDir, "oflo-node.exe")
        };

        string? cursor = baseDir;
        for (int depth = 0; depth < 6 && !string.IsNullOrWhiteSpace(cursor); depth++)
        {
            candidates.Add(Path.Combine(cursor, "rust", "bin", "oflo-node.exe"));
            candidates.Add(Path.Combine(cursor, "dist-node", "oflo-node.exe"));
            cursor = Directory.GetParent(cursor)?.FullName;
        }

        string userProfile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        if (!string.IsNullOrWhiteSpace(userProfile))
        {
            candidates.Add(Path.Combine(userProfile, "OfloNode", "oflo-node.exe"));
            candidates.Add(Path.Combine(userProfile, "local-aide", "bin", "oflo-node.exe"));
        }

        foreach (string c in candidates)
        {
            if (File.Exists(c)) return c;
        }
        return null;
    }

    public static string? ResolveServerModeScriptPath(string scriptName = "server-mode.ps1", string? baseDirectoryOverride = null)
    {
        string baseDir = string.IsNullOrWhiteSpace(baseDirectoryOverride)
            ? AppContext.BaseDirectory
            : baseDirectoryOverride;

        var candidates = new List<string>
        {
            Path.Combine(baseDir, "server-mode", scriptName)
        };

        string? cursor = baseDir;
        for (int depth = 0; depth < 6 && !string.IsNullOrWhiteSpace(cursor); depth++)
        {
            candidates.Add(Path.Combine(cursor, "server-mode", scriptName));
            cursor = Directory.GetParent(cursor)?.FullName;
        }

        string userProfile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        if (!string.IsNullOrWhiteSpace(userProfile))
        {
            candidates.Add(Path.Combine(userProfile, "OfloNode", "server-mode", scriptName));
        }

        foreach (string c in candidates)
        {
            if (File.Exists(c)) return c;
        }
        return null;
    }

    public static string? ResolveRpcDaemonPath(string? baseDirectoryOverride = null)
    {
        string baseDir = string.IsNullOrWhiteSpace(baseDirectoryOverride)
            ? AppContext.BaseDirectory
            : baseDirectoryOverride;

        var candidates = new List<string>
        {
            Path.Combine(baseDir, "oflo-rpc.exe")
        };

        string? cursor = baseDir;
        for (int depth = 0; depth < 6 && !string.IsNullOrWhiteSpace(cursor); depth++)
        {
            candidates.Add(Path.Combine(cursor, "rust", "bin", "oflo-rpc.exe"));
            candidates.Add(Path.Combine(cursor, "dist-node", "oflo-rpc.exe"));
            cursor = Directory.GetParent(cursor)?.FullName;
        }

        string userProfile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        if (!string.IsNullOrWhiteSpace(userProfile))
        {
            candidates.Add(Path.Combine(userProfile, "OfloNode", "oflo-rpc.exe"));
            candidates.Add(Path.Combine(userProfile, "local-aide", "bin", "oflo-rpc.exe"));
            candidates.Add(Path.Combine(userProfile, "local-aide", "engine", "strata", "oflo-rpc.exe"));
            candidates.Add(Path.Combine(userProfile, "local-aide", "engine", "oflo-rpc.exe"));
        }

        foreach (string c in candidates)
        {
            if (File.Exists(c)) return c;
        }
        return null;
    }

    public static bool IsProcessRunning(string processName)
    {
        try
        {
            var procs = Process.GetProcessesByName(processName);
            try
            {
                return procs.Length > 0;
            }
            finally
            {
                foreach (var p in procs)
                {
                    try { p.Dispose(); } catch { }
                }
            }
        }
        catch (Exception ex)
        {
            Trace.WriteLine($"[NodeSupervisorClient] IsProcessRunning({processName}) error: {ex.Message}");
            return false;
        }
    }

    public bool TryEnsureDaemonRunning()
    {
        if (Interlocked.Exchange(ref _daemonLaunchAttempted, 1) != 0) return false;
        return TryStartDaemonProcess().Ok;
    }

    public (bool Ok, string Message) TryStartDaemonProcess()
    {
        try
        {
            if (IsProcessRunning("oflo-node"))
            {
                LastError = string.Empty;
                return (true, "oflo-node.exe already running.");
            }
            string? daemonPath = ResolveNodeDaemonPath();
            if (string.IsNullOrWhiteSpace(daemonPath) || !File.Exists(daemonPath))
            {
                LastError = "oflo-node.exe binary not found.";
                Trace.WriteLine($"[NodeSupervisorClient] {LastError}");
                return (false, LastError);
            }
            var psi = NodeSelfHealSupervisor.CreateNonElevatedStartInfo(
                daemonPath,
                "--headless",
                Path.GetDirectoryName(daemonPath) ?? AppContext.BaseDirectory);
            using var proc = Process.Start(psi);
            if (proc == null)
            {
                LastError = "Process.Start returned null for oflo-node.exe.";
                return (false, LastError);
            }
            LastError = string.Empty;
            return (true, $"Started oflo-node.exe (PID {proc.Id}).");
        }
        catch (Exception ex)
        {
            LastError = $"Failed to launch oflo-node.exe: {ex.Message}";
            Trace.WriteLine($"[NodeSupervisorClient] {LastError}");
            return (false, LastError);
        }
    }

    public (bool Ok, string Message) TryStartRpcProcess(int port = 50052)
    {
        try
        {
            if (IsProcessRunning("oflo-rpc"))
            {
                LastError = string.Empty;
                return (true, "oflo-rpc.exe already running.");
            }
            string? rpcPath = ResolveRpcDaemonPath();
            if (string.IsNullOrWhiteSpace(rpcPath) || !File.Exists(rpcPath))
            {
                LastError = "oflo-rpc.exe binary not found.";
                Trace.WriteLine($"[NodeSupervisorClient] {LastError}");
                return (false, LastError);
            }
            int safePort = port is >= 1024 and <= 65535 ? port : 50052;
            var psi = NodeSelfHealSupervisor.CreateNonElevatedStartInfo(
                rpcPath,
                $"--host 0.0.0.0 --port {safePort}",
                Path.GetDirectoryName(rpcPath) ?? AppContext.BaseDirectory);
            using var proc = Process.Start(psi);
            if (proc == null)
            {
                LastError = "Process.Start returned null for oflo-rpc.exe.";
                return (false, LastError);
            }
            LastError = string.Empty;
            return (true, $"Started oflo-rpc.exe on :{safePort} (PID {proc.Id}).");
        }
        catch (Exception ex)
        {
            LastError = $"Failed to launch oflo-rpc.exe: {ex.Message}";
            Trace.WriteLine($"[NodeSupervisorClient] {LastError}");
            return (false, LastError);
        }
    }

    /// <summary>
    /// Classifies a network adapter identically to Rust <c>lan_policy::classify_adapter_link_class</c>
    /// and Oflo Monitor's <c>LanAddressPolicy</c>: filters VPN/tunnel/virtual non-physical adapters first,
    /// checks wireless indicators BEFORE Ethernet so NDIS Wi-Fi/hotspot adapters are never misclassified as
    /// physical wired Ethernet (preventing Wi-Fi <c>169.254.0.0/16</c> leakage), and recognizes USB-C /
    /// Thunderbolt / 2.5GbE / 10GbE wired adapters even when Windows reports <see cref="NetworkInterfaceType.Unknown"/>.
    /// </summary>
    public static (NodeLinkClass LinkClass, bool IsVpnOrVirtual) ClassifyAdapterLinkClass(
        NetworkInterfaceType nicType,
        string? description,
        string? name)
    {
        if (nicType == NetworkInterfaceType.Loopback)
            return (NodeLinkClass.Loopback, false);
        if (nicType == NetworkInterfaceType.Tunnel)
            return (NodeLinkClass.Unknown, true);

        string combined = ((description ?? string.Empty) + " " + (name ?? string.Empty)).ToLowerInvariant();
        if (combined.Contains("tailscale")
            || combined.Contains("wireguard")
            || combined.Contains("zerotier")
            || combined.Contains("openvpn")
            || combined.Contains("wintun")
            || combined.Contains("nordlynx")
            || combined.Contains("tap-windows")
            || combined.Contains("cloudflare warp")
            || combined.Contains("mullvad")
            || combined.Contains("anyconnect")
            || combined.Contains("hamachi")
            || combined.Contains("radmin")
            || combined.Contains("vpn"))
        {
            return (NodeLinkClass.Unknown, true);
        }

        if (combined.Contains("bluetooth")
            || combined.Contains("hyper-v")
            || combined.Contains("vethernet")
            || combined.Contains("wsl")
            || combined.Contains("docker")
            || combined.Contains("vmware")
            || combined.Contains("virtualbox")
            || combined.Contains("virtual")
            || combined.Contains("npcap")
            || combined.Contains("teredo")
            || combined.Contains("isatap")
            || combined.Contains("6to4")
            || combined.Contains("km-test"))
        {
            return (NodeLinkClass.Unknown, true);
        }

        bool looksWireless = nicType == NetworkInterfaceType.Wireless80211
            || combined.Contains("wi-fi")
            || combined.Contains("wifi")
            || combined.Contains("wireless")
            || combined.Contains("802.11")
            || combined.Contains("wlan");
        if (looksWireless)
            return (NodeLinkClass.Wifi, false);

        if (nicType is NetworkInterfaceType.Ethernet
            or NetworkInterfaceType.GigabitEthernet
            or NetworkInterfaceType.FastEthernetT
            or NetworkInterfaceType.FastEthernetFx
            or NetworkInterfaceType.Ethernet3Megabit
            || combined.Contains("ethernet")
            || combined.Contains("gbe")
            || combined.Contains("lan controller")
            || combined.Contains("thunderbolt")
            || combined.Contains("rtl815")
            || combined.Contains("ax88179")
            || combined.Contains("asix")
            || combined.Contains("usbgbe")
            || combined.Contains("realtek pcie")
            || combined.Contains("i225")
            || combined.Contains("i226")
            || combined.Contains("i219")
            || combined.Contains("marvell")
            || combined.Contains("aquantia")
            || combined.Contains("mellanox")
            || combined.Contains("connectx"))
        {
            return (NodeLinkClass.WiredEthernet, false);
        }

        return (NodeLinkClass.Unknown, false);
    }

    public static NodeNetworkInfo SelectBestLocalNetwork(
        IEnumerable<LocalNicCandidate> candidates,
        ClusterTransportMode preferredMode = ClusterTransportMode.Auto)
    {
        var fallback = new NodeNetworkInfo
        {
            TransportMode = preferredMode,
            LinkClass = NodeLinkClass.Unknown,
            AdapterName = "No active LAN adapter",
            LocalIp = string.Empty,
            LinkSpeedMbps = 0
        };

        var scored = new List<(NodeLinkClass Link, string Name, string Ip, double SpeedMbps, int Score)>();
        foreach (var cand in candidates)
        {
            if (!cand.IsUp) continue;
            var (linkClass, isVpnOrVirtual) = ClassifyAdapterLinkClass(cand.InterfaceType, cand.Description, cand.Name);
            if (isVpnOrVirtual || linkClass is NodeLinkClass.Unknown or NodeLinkClass.Loopback) continue;

            if (preferredMode == ClusterTransportMode.WifiLan && linkClass != NodeLinkClass.Wifi) continue;
            if (preferredMode is ClusterTransportMode.EthernetDirect or ClusterTransportMode.EthernetSwitch
                && linkClass != NodeLinkClass.WiredEthernet) continue;

            string ip = (cand.IpAddress ?? string.Empty).Trim();
            if (!NodeApplianceFormatting.IsTrustedClusterLanIp(ip, linkClass)) continue;
            if (preferredMode == ClusterTransportMode.WifiLan && NodeApplianceFormatting.IsEthernetDirectLinkLocalIp(ip)) continue;

            bool isApipa = linkClass == NodeLinkClass.WiredEthernet && NodeApplianceFormatting.IsEthernetDirectLinkLocalIp(ip);
            bool isIcs = linkClass == NodeLinkClass.WiredEthernet && NodeApplianceFormatting.IsIcsDirectEthernetIp(ip);
            bool isRfc1918 = NodeApplianceFormatting.IsRfc1918Ip(ip);

            int score;
            if (preferredMode == ClusterTransportMode.WifiLan)
            {
                score = 1000;
            }
            else if (preferredMode == ClusterTransportMode.EthernetDirect)
            {
                score = isApipa ? 1600 : (isIcs ? 1550 : 1200);
            }
            else if (preferredMode == ClusterTransportMode.EthernetSwitch)
            {
                // Switched wired RFC1918 (non-ICS) outranks APIPA 169.254/16 when user explicitly chooses EthernetSwitch
                score = (isRfc1918 && !isIcs) ? 1600 : (isIcs ? 1350 : 1100);
            }
            else
            {
                // Auto / MixedLan: prefer physical wired direct (169.254/16 or ICS) > wired RFC1918 > Wi-Fi RFC1918
                score = linkClass == NodeLinkClass.WiredEthernet
                    ? (isApipa ? 1550 : (isIcs ? 1500 : 1250))
                    : 300;
            }

            double speedMbps = double.IsFinite(cand.SpeedMbps) && cand.SpeedMbps > 0 ? cand.SpeedMbps : 0;
            score += (int)Math.Min(speedMbps / 100.0, 200.0);
            string adapterLabel = string.IsNullOrWhiteSpace(cand.Name) ? (cand.Description ?? "LAN") : cand.Name;
            scored.Add((linkClass, adapterLabel, ip, speedMbps, score));
        }

        if (scored.Count == 0) return fallback;

        var best = scored
            .OrderByDescending(c => c.Score)
            .ThenByDescending(c => c.SpeedMbps)
            .ThenBy(c => c.Name, StringComparer.OrdinalIgnoreCase)
            .ThenBy(c => c.Ip, StringComparer.Ordinal)
            .First();

        return new NodeNetworkInfo
        {
            TransportMode = preferredMode,
            LinkClass = best.Link,
            AdapterName = best.Name,
            LocalIp = best.Ip,
            LinkSpeedMbps = best.SpeedMbps
        };
    }

    public static NodeNetworkInfo DetectLocalNetworkSnapshot(ClusterTransportMode preferredMode = ClusterTransportMode.Auto)
    {
        try
        {
            var candidates = new List<LocalNicCandidate>();
            foreach (NetworkInterface nic in NetworkInterface.GetAllNetworkInterfaces())
            {
                if (nic.OperationalStatus != OperationalStatus.Up) continue;
                IPInterfaceProperties props;
                try { props = nic.GetIPProperties(); }
                catch { continue; }

                double speedMbps = nic.Speed > 0 ? Math.Round(nic.Speed / 1_000_000.0, 1) : 0;
                foreach (UnicastIPAddressInformation ua in props.UnicastAddresses)
                {
                    if (ua.Address.AddressFamily != AddressFamily.InterNetwork) continue;
                    candidates.Add(new LocalNicCandidate(
                        nic.NetworkInterfaceType,
                        nic.Name ?? string.Empty,
                        nic.Description ?? string.Empty,
                        ua.Address.ToString(),
                        speedMbps,
                        IsUp: true));
                }
            }
            return SelectBestLocalNetwork(candidates, preferredMode);
        }
        catch
        {
            return new NodeNetworkInfo
            {
                TransportMode = preferredMode,
                LinkClass = NodeLinkClass.Unknown,
                AdapterName = "No active LAN adapter",
                LocalIp = string.Empty,
                LinkSpeedMbps = 0
            };
        }
    }

    public async Task<NodeApplianceStatus> GetStatusAsync(CancellationToken ct = default)
    {
        try
        {
            using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            timeoutCts.CancelAfter(TimeSpan.FromSeconds(3));
            using var resp = await _http.GetAsync(StatusEndpointUrl, timeoutCts.Token).ConfigureAwait(false);
            if (resp.IsSuccessStatusCode)
            {
                string raw = await resp.Content.ReadAsStringAsync(timeoutCts.Token).ConfigureAwait(false);
                var parsed = JsonSerializer.Deserialize<NodeApplianceStatus>(raw, NodeJson.Options);
                if (parsed != null)
                {
                    parsed.DaemonOnline = true;
                    NodeApplianceFormatting.NormalizeParsedStatus(parsed, _baseUrl);
                    Volatile.Write(ref _preferredTransport, (int)parsed.Network.TransportMode);
                    LastError = string.Empty;
                    return parsed;
                }
            }
            else
            {
                LastError = $"Status endpoint returned HTTP {(int)resp.StatusCode}";
            }
        }
        catch (Exception ex)
        {
            LastError = $"Daemon unreachable at {_baseUrl}: {ex.Message}";
            Trace.WriteLine($"[NodeSupervisorClient] GetStatusAsync failed: {ex.Message}");
        }

        var prefMode = (ClusterTransportMode)Volatile.Read(ref _preferredTransport);
        var localNet = DetectLocalNetworkSnapshot(prefMode);
        string? daemonPath = ResolveNodeDaemonPath();
        string standbyMsg = daemonPath != null
            ? $"oflo-node standby ({Path.GetFileName(daemonPath)} staged) — waiting for local daemon on {_baseUrl}"
            : $"oflo-node daemon offline — standby ready on {_baseUrl}";

        var standby = NodeApplianceStatus.CreateDefaultStandby(_baseUrl, localNet, standbyMsg);
        NodeApplianceFormatting.NormalizeParsedStatus(standby, _baseUrl);
        return standby;
    }

    /// <summary>
    /// Fetches <c>/oflo/node/status</c> and best-effort enriches missing live GPU utilization/temperature,
    /// cluster role/model telemetry (<c>/oflo/backend/telemetry</c>, <c>/oflo/cluster/status</c>), and local
    /// standalone <c>oflo-engine</c> / <c>oflo-config.json</c> active model metadata.
    /// </summary>
    public async Task<NodeApplianceStatus> GetEnrichedStatusAsync(CancellationToken ct = default)
    {
        var status = await GetStatusAsync(ct).ConfigureAwait(false);
        if (_hasCustomHandler)
            return status;

        if (status.DaemonOnline)
        {
            if (!status.Gpu.TempC.HasValue || !status.Gpu.UtilPct.HasValue)
            {
                string? telemetryJson = await TryGetStringAsync($"{_baseUrl}/oflo/backend/telemetry", TimeSpan.FromMilliseconds(900), ct).ConfigureAwait(false);
                if (!string.IsNullOrWhiteSpace(telemetryJson))
                    MergeBackendTelemetryJson(status, telemetryJson);
            }

            var resolvedModel = NodeApplianceFormatting.ResolveActiveModelTelemetry(status);
            if (string.IsNullOrEmpty(resolvedModel.ModelTag)
                || !resolvedModel.TokensPerSec.HasValue
                || string.IsNullOrWhiteSpace(status.AssignedInferenceRole)
                || string.IsNullOrWhiteSpace(status.NodeMode))
            {
                string? clusterJson = await TryGetStringAsync($"{_baseUrl}/oflo/cluster/status", TimeSpan.FromMilliseconds(900), ct).ConfigureAwait(false);
                if (!string.IsNullOrWhiteSpace(clusterJson))
                    MergeClusterStatusJson(status, clusterJson);
            }
        }

        // Best-effort Host / standalone local oflo-engine + oflo-config.json reconciliation (loopback only)
        var currentModel = NodeApplianceFormatting.ResolveActiveModelTelemetry(status);
        if (string.IsNullOrEmpty(currentModel.ModelTag) || currentModel.LoadState != NodeModelLoadState.Loaded)
        {
            string? routerJson = await TryGetStringAsync("http://127.0.0.1:11434/router/status", TimeSpan.FromMilliseconds(500), ct).ConfigureAwait(false);
            if (!string.IsNullOrWhiteSpace(routerJson))
                MergeRouterStatusJson(status, routerJson);

            TryMergeLocalConfigFile(status);
        }

        NodeApplianceFormatting.NormalizeParsedStatus(status, _baseUrl);
        return status;
    }

    private async Task<string?> TryGetStringAsync(string url, TimeSpan timeout, CancellationToken ct)
    {
        try
        {
            using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            timeoutCts.CancelAfter(timeout);
            using var resp = await _http.GetAsync(url, timeoutCts.Token).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode) return null;
            return await resp.Content.ReadAsStringAsync(timeoutCts.Token).ConfigureAwait(false);
        }
        catch
        {
            return null;
        }
    }

    private static void TryMergeLocalConfigFile(NodeApplianceStatus status)
    {
        try
        {
            string cfgPath = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                "local-aide", "state", "oflo-config.json");
            if (!File.Exists(cfgPath)) return;
            string raw = File.ReadAllText(cfgPath, Encoding.UTF8).TrimStart('\uFEFF');
            if (!string.IsNullOrWhiteSpace(raw))
                MergeLocalConfigJson(status, raw);
        }
        catch { }
    }

    public static void MergeBackendTelemetryJson(NodeApplianceStatus status, string json)
    {
        if (status == null || string.IsNullOrWhiteSpace(json)) return;
        try
        {
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object) return;

            if (root.TryGetProperty("gpus", out var gpusEl) && gpusEl.ValueKind == JsonValueKind.Array)
            {
                foreach (var g in gpusEl.EnumerateArray())
                {
                    if (g.ValueKind != JsonValueKind.Object) continue;
                    if (TryGetDoubleProp(g, "utilizationPct", "utilization_pct", "utilPct", out double util) && double.IsFinite(util))
                        status.Gpu.UtilPct = util;
                    if (TryGetDoubleProp(g, "tempC", "temp_c", "temperatureC", out double temp) && double.IsFinite(temp))
                        status.Gpu.TempC = temp;
                    if (TryGetDoubleProp(g, "vramTotalMb", "vram_total_mb", out double vt) && double.IsFinite(vt) && vt > 0)
                    {
                        status.Gpu.Available = true;
                        status.Gpu.VramTotalMb = vt;
                    }
                    if (TryGetDoubleProp(g, "vramUsedMb", "vram_used_mb", out double vu) && double.IsFinite(vu) && vu >= 0)
                        status.Gpu.VramUsedMb = vu;
                    if (TryGetDoubleProp(g, "vramFreeMb", "vram_free_mb", out double vf) && double.IsFinite(vf) && vf >= 0)
                        status.Gpu.VramFreeMb = vf;
                    if (string.IsNullOrWhiteSpace(status.Gpu.Name) && TryGetStringProp(g, "name", out string gname))
                        status.Gpu.Name = gname;
                    break;
                }
            }
        }
        catch { }
    }

    public static void MergeClusterStatusJson(NodeApplianceStatus status, string json)
    {
        if (status == null || string.IsNullOrWhiteSpace(json)) return;
        try
        {
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object) return;

            if (string.IsNullOrWhiteSpace(status.NodeMode) && TryGetStringProp(root, "nodeMode", "node_mode", out string nm))
                status.NodeMode = nm;

            if (!status.MeasuredTokPerSec.HasValue && TryGetDoubleProp(root, "measuredTokPerSec", "measured_tok_per_sec", out double mtps) && double.IsFinite(mtps) && mtps > 0)
                status.MeasuredTokPerSec = mtps;

            if (root.TryGetProperty("activePlan", out var planEl) && planEl.ValueKind == JsonValueKind.Object)
            {
                if (TryGetStringProp(planEl, "modelId", "model_id", out string planModel))
                {
                    string canon = NodeApplianceFormatting.CanonicalizeModelTag(planModel);
                    if (!string.IsNullOrEmpty(canon) && string.IsNullOrWhiteSpace(status.ActiveModelTag))
                        status.ActiveModelTag = canon;
                }
            }

            if (root.TryGetProperty("localWorkerWorkUnit", out var wuEl) && wuEl.ValueKind == JsonValueKind.Object)
            {
                if (TryGetStringProp(wuEl, "kind", out string kind))
                {
                    string normKind = kind.Trim().ToLowerInvariant();
                    if (string.IsNullOrWhiteSpace(status.AssignedInferenceRole))
                    {
                        status.AssignedInferenceRole = normKind switch
                        {
                            "rpcbackbone" => "rpc_backend",
                            "slotworker" => "slot_worker",
                            "drafthelper" => "draft_helper",
                            _ => status.AssignedInferenceRole
                        };
                    }
                }
                if (TryGetStringProp(wuEl, "modelTag", "model_tag", "draftModelTag", "draft_model_tag", out string wuModel))
                {
                    string canon = NodeApplianceFormatting.CanonicalizeModelTag(wuModel);
                    if (!string.IsNullOrEmpty(canon))
                        status.ActiveModelTag = canon;
                }
            }

            if (root.TryGetProperty("leases", out var leasesEl) && leasesEl.ValueKind == JsonValueKind.Array
                && !string.IsNullOrWhiteSpace(status.NodeId))
            {
                foreach (var leaseEl in leasesEl.EnumerateArray())
                {
                    if (leaseEl.ValueKind != JsonValueKind.Object) continue;
                    if (!TryGetStringProp(leaseEl, "nodeId", "node_id", out string nid)
                        || !nid.Equals(status.NodeId, StringComparison.OrdinalIgnoreCase))
                        continue;

                    if (string.IsNullOrWhiteSpace(status.AssignedInferenceRole)
                        && TryGetStringProp(leaseEl, "assignedInferenceRole", "assigned_inference_role", out string air))
                        status.AssignedInferenceRole = air;

                    if (string.IsNullOrWhiteSpace(status.AssignedTrainingTier)
                        && TryGetStringProp(leaseEl, "assignedTrainingTier", "assigned_training_tier", out string att))
                        status.AssignedTrainingTier = att;
                    break;
                }
            }
        }
        catch { }
    }

    public static void MergeRouterStatusJson(NodeApplianceStatus status, string json)
    {
        if (status == null || string.IsNullOrWhiteSpace(json)) return;
        try
        {
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object) return;

            string? rawModel = null;
            if (TryGetStringProp(root, "activeModel", "active_model", "model", "modelTag", "model_tag", out string rm))
                rawModel = rm;
            string canon = NodeApplianceFormatting.CanonicalizeModelTag(rawModel);

            bool hasLoaded = TryGetBoolProp(root, "loaded", "modelLoaded", "ready", "healthy", out bool loadedVal);
            string rawEngine = TryGetStringProp(root, "engineMode", "engine_mode", "engine", out string re) ? re : string.Empty;
            bool hasTps = TryGetDoubleProp(root, "tokPerSec", "tokensPerSec", "measuredTokPerSec", "decodeTps", out double tpsVal) && double.IsFinite(tpsVal) && tpsVal > 0;

            if (!string.IsNullOrEmpty(canon) || hasLoaded || !string.IsNullOrEmpty(rawEngine) || hasTps)
            {
                status.ActiveModel ??= new NodeActiveModelTelemetry();
                if (!string.IsNullOrEmpty(canon))
                {
                    if (string.IsNullOrEmpty(NodeApplianceFormatting.CanonicalizeModelTag(status.ActiveModel.Tag)))
                        status.ActiveModel.Tag = canon;
                    if (string.IsNullOrEmpty(NodeApplianceFormatting.CanonicalizeModelTag(status.ActiveModelTag)))
                        status.ActiveModelTag = canon;
                }
                if (hasLoaded && !status.ActiveModel.Loaded.HasValue)
                    status.ActiveModel.Loaded = loadedVal;
                if (!string.IsNullOrEmpty(rawEngine))
                    status.ActiveModel.EngineMode = NodeApplianceFormatting.NormalizeEngineMode(rawEngine, status.ActiveModel.Tag);
                if (hasTps && (!status.ActiveModel.TokensPerSec.HasValue || status.ActiveModel.TokensPerSec.Value <= 0))
                    status.ActiveModel.TokensPerSec = tpsVal;
            }
        }
        catch { }
    }

    public static void MergeLocalConfigJson(NodeApplianceStatus status, string json)
    {
        if (status == null || string.IsNullOrWhiteSpace(json)) return;
        try
        {
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object) return;

            if (string.IsNullOrWhiteSpace(status.NodeMode))
            {
                if (root.TryGetProperty("cluster", out var clusterEl) && clusterEl.ValueKind == JsonValueKind.Object
                    && TryGetStringProp(clusterEl, "nodeMode", "node_mode", out string cnm))
                {
                    status.NodeMode = cnm;
                }
                else if (TryGetStringProp(root, "role", out string topRole))
                {
                    status.NodeMode = topRole;
                }
            }

            if (root.TryGetProperty("activeModel", out var amEl) && amEl.ValueKind == JsonValueKind.Object)
            {
                string rawTag = TryGetStringProp(amEl, "tag", "modelTag", out string t) ? t : string.Empty;
                string canon = NodeApplianceFormatting.CanonicalizeModelTag(rawTag);
                string rawEngine = TryGetStringProp(amEl, "engineMode", "engine_mode", out string em) ? em : string.Empty;

                if (!string.IsNullOrEmpty(canon))
                {
                    status.ActiveModel ??= new NodeActiveModelTelemetry();
                    if (string.IsNullOrEmpty(NodeApplianceFormatting.CanonicalizeModelTag(status.ActiveModel.Tag)))
                        status.ActiveModel.Tag = canon;
                    if (string.IsNullOrEmpty(NodeApplianceFormatting.CanonicalizeModelTag(status.ActiveModelTag)))
                        status.ActiveModelTag = canon;
                    status.ActiveModel.EngineMode = NodeApplianceFormatting.NormalizeEngineMode(rawEngine, status.ActiveModel.Tag);
                    if (string.IsNullOrWhiteSpace(status.EngineMode))
                        status.EngineMode = status.ActiveModel.EngineMode;
                    if (string.IsNullOrWhiteSpace(status.ActiveModel.Quant) && TryGetStringProp(amEl, "quant", out string q))
                        status.ActiveModel.Quant = q;
                    if (string.IsNullOrWhiteSpace(status.ActiveModel.ParamSize) && TryGetStringProp(amEl, "paramSize", out string ps))
                        status.ActiveModel.ParamSize = ps;
                }
                else if (!string.IsNullOrEmpty(rawEngine) && string.IsNullOrWhiteSpace(status.EngineMode))
                {
                    status.EngineMode = NodeApplianceFormatting.NormalizeEngineMode(rawEngine, status.ActiveModelTag);
                }
            }
        }
        catch { }
    }

    private static bool TryGetStringProp(JsonElement obj, params string[] names)
    {
        return TryGetStringProp(obj, names, out _);
    }

    private static bool TryGetStringProp(JsonElement obj, string n1, out string value)
        => TryGetStringProp(obj, new[] { n1 }, out value);

    private static bool TryGetStringProp(JsonElement obj, string n1, string n2, out string value)
        => TryGetStringProp(obj, new[] { n1, n2 }, out value);

    private static bool TryGetStringProp(JsonElement obj, string n1, string n2, string n3, out string value)
        => TryGetStringProp(obj, new[] { n1, n2, n3 }, out value);

    private static bool TryGetStringProp(JsonElement obj, string n1, string n2, string n3, string n4, out string value)
        => TryGetStringProp(obj, new[] { n1, n2, n3, n4 }, out value);

    private static bool TryGetStringProp(JsonElement obj, string n1, string n2, string n3, string n4, string n5, out string value)
        => TryGetStringProp(obj, new[] { n1, n2, n3, n4, n5 }, out value);

    private static bool TryGetStringProp(JsonElement obj, string[] names, out string value)
    {
        value = string.Empty;
        foreach (string n in names)
        {
            if (obj.TryGetProperty(n, out var el) && el.ValueKind == JsonValueKind.String)
            {
                string s = (el.GetString() ?? string.Empty).Trim();
                if (!string.IsNullOrEmpty(s))
                {
                    value = s;
                    return true;
                }
            }
        }
        return false;
    }

    private static bool TryGetDoubleProp(JsonElement obj, string n1, string n2, out double value)
        => TryGetDoubleProp(obj, new[] { n1, n2 }, out value);

    private static bool TryGetDoubleProp(JsonElement obj, string n1, string n2, string n3, out double value)
        => TryGetDoubleProp(obj, new[] { n1, n2, n3 }, out value);

    private static bool TryGetDoubleProp(JsonElement obj, string n1, string n2, string n3, string n4, out double value)
        => TryGetDoubleProp(obj, new[] { n1, n2, n3, n4 }, out value);

    private static bool TryGetDoubleProp(JsonElement obj, string[] names, out double value)
    {
        value = 0;
        foreach (string n in names)
        {
            if (obj.TryGetProperty(n, out var el) && el.ValueKind == JsonValueKind.Number && el.TryGetDouble(out double d))
            {
                value = d;
                return true;
            }
        }
        return false;
    }

    private static bool TryGetBoolProp(JsonElement obj, string n1, string n2, string n3, string n4, out bool value)
    {
        value = false;
        foreach (string n in new[] { n1, n2, n3, n4 })
        {
            if (obj.TryGetProperty(n, out var el) && el.ValueKind is JsonValueKind.True or JsonValueKind.False)
            {
                value = el.GetBoolean();
                return true;
            }
        }
        return false;
    }

    public async Task<NodeCommandResult> JoinCoordinatorAsync(
        string coordinatorIp,
        string pin,
        ClusterTransportMode transportMode,
        bool autoRejoin = true,
        CancellationToken ct = default)
    {
        string cleanPin = new string((pin ?? string.Empty).Where(char.IsDigit).ToArray());

        if (!NodeApplianceFormatting.TryValidateCoordinatorJoinIp(
            coordinatorIp,
            transportMode,
            out string cleanIp,
            out int? monitorPort,
            out string validationErr))
        {
            return new NodeCommandResult
            {
                Ok = false,
                ExitCode = 403,
                Message = validationErr
            };
        }

        if (cleanPin.Length != 6)
        {
            return new NodeCommandResult
            {
                Ok = false,
                ExitCode = 400,
                Message = "Pairing PIN must be exactly 6 digits."
            };
        }

        var payload = new JoinCoordinatorRequest
        {
            Ip = cleanIp,
            Pin = cleanPin,
            TransportMode = transportMode,
            AutoRejoin = autoRejoin,
            MonitorPort = monitorPort
        };
        return await PostCommandAsync("/oflo/node/join", payload, "Coordinator join request sent.", ct, TimeSpan.FromSeconds(60))
            .ConfigureAwait(false);
    }

    public async Task<NodeCommandResult> SetTransportModeAsync(ClusterTransportMode mode, CancellationToken ct = default)
    {
        Volatile.Write(ref _preferredTransport, (int)mode);
        var res = await PostCommandAsync(
            "/oflo/node/transport",
            new TransportModeRequest { TransportMode = mode },
            $"Transport mode set to {mode}.",
            ct).ConfigureAwait(false);

        if (!res.Ok && res.ExitCode == -1)
        {
            return new NodeCommandResult
            {
                Ok = true,
                ExitCode = 0,
                Message = $"Transport mode staged locally as {mode} (daemon standby; will apply on connect)."
            };
        }
        return res;
    }

    public async Task<NodeCommandResult> ApplyAggressiveServerModeAsync(bool dryRun = false, CancellationToken ct = default)
    {
        var req = new ServerModeActionRequest
        {
            Action = "Apply",
            Level = "Aggressive",
            ClusterAppliance = true,
            DryRun = dryRun
        };
        var res = await PostCommandAsync("/oflo/node/server-mode/apply", req, "Aggressive Server Mode applied.", ct, TimeSpan.FromSeconds(90))
            .ConfigureAwait(false);
        if (res.Ok || res.ExitCode != -1) return res;

        return await InvokeLocalServerModeScriptAsync(
            "server-mode.ps1",
            $"-Action Apply -Level Aggressive -ClusterAppliance -ForceHost{(dryRun ? " -DryRun" : string.Empty)} -Json",
            dryRun,
            ct).ConfigureAwait(false);
    }

    public async Task<NodeCommandResult> SweepBackgroundProcessesAsync(bool dryRun = true, CancellationToken ct = default)
    {
        var req = new ServerModeActionRequest
        {
            Action = "SweepProcesses",
            Level = "Aggressive",
            ClusterAppliance = true,
            DryRun = dryRun
        };
        var res = await PostCommandAsync("/oflo/node/server-mode/sweep", req, "Background process sweep complete.", ct, TimeSpan.FromSeconds(90))
            .ConfigureAwait(false);
        if (res.Ok || res.ExitCode != -1) return res;

        return await InvokeLocalServerModeScriptAsync(
            "server-mode.ps1",
            $"-Action SweepProcesses -ClusterAppliance -ForceHost{(dryRun ? " -DryRun" : string.Empty)} -Json",
            dryRun,
            ct).ConfigureAwait(false);
    }

    public async Task<NodeCommandResult> RestoreDesktopBaselineAsync(
        bool revertBootTier = false,
        bool dryRun = false,
        CancellationToken ct = default)
    {
        var req = new ServerModeActionRequest
        {
            Action = "Restore",
            Level = "Desktop",
            ClusterAppliance = false,
            DryRun = dryRun,
            RevertBootTier = revertBootTier
        };
        var res = await PostCommandAsync("/oflo/node/server-mode/restore", req, "Desktop baseline restored.", ct, TimeSpan.FromSeconds(90))
            .ConfigureAwait(false);
        if (res.Ok || res.ExitCode != -1) return res;

        string bootArg = revertBootTier ? " -RevertBootTier" : string.Empty;
        string dryArg = dryRun ? " -DryRun" : string.Empty;
        return await InvokeLocalServerModeScriptAsync(
            "restore-server-mode.ps1",
            $"{bootArg}{dryArg} -Json".Trim(),
            dryRun,
            ct).ConfigureAwait(false);
    }

    private async Task<NodeCommandResult> PostCommandAsync<T>(
        string path,
        T payload,
        string defaultSuccessMsg,
        CancellationToken ct,
        TimeSpan? timeout = null)
    {
        try
        {
            using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            timeoutCts.CancelAfter(timeout ?? TimeSpan.FromSeconds(15));
            using var resp = await _http.PostAsJsonAsync($"{_baseUrl}{path}", payload, NodeJson.Options, timeoutCts.Token)
                .ConfigureAwait(false);
            string raw = await resp.Content.ReadAsStringAsync(timeoutCts.Token).ConfigureAwait(false);
            if (!string.IsNullOrWhiteSpace(raw))
            {
                try
                {
                    var parsed = JsonSerializer.Deserialize<NodeCommandResult>(raw, NodeJson.Options);
                    if (parsed != null)
                    {
                        if (parsed.UpdatedStatus != null)
                        {
                            parsed.UpdatedStatus.DaemonOnline = true;
                            NodeApplianceFormatting.NormalizeParsedStatus(parsed.UpdatedStatus, _baseUrl);
                        }
                        if (string.IsNullOrWhiteSpace(parsed.Message))
                            parsed.Message = resp.IsSuccessStatusCode ? defaultSuccessMsg : $"HTTP {(int)resp.StatusCode}";
                        return parsed;
                    }
                }
                catch
                {
                    // Fall through to status-based result.
                }
            }

            return new NodeCommandResult
            {
                Ok = resp.IsSuccessStatusCode,
                ExitCode = (int)resp.StatusCode,
                Message = resp.IsSuccessStatusCode ? defaultSuccessMsg : $"Daemon returned HTTP {(int)resp.StatusCode}"
            };
        }
        catch (HttpRequestException)
        {
            return new NodeCommandResult
            {
                Ok = false,
                ExitCode = -1,
                Message = $"Local oflo-node daemon unreachable at {_baseUrl}."
            };
        }
        catch (TaskCanceledException)
        {
            return new NodeCommandResult
            {
                Ok = false,
                ExitCode = 408,
                Message = ct.IsCancellationRequested
                    ? $"Request to {_baseUrl}{path} was cancelled."
                    : $"Timed out waiting for local oflo-node daemon at {_baseUrl}{path}."
            };
        }
    }

    private static async Task<NodeCommandResult> InvokeLocalServerModeScriptAsync(
        string scriptName,
        string scriptArgs,
        bool dryRun,
        CancellationToken ct)
    {
        string? scriptPath = ResolveServerModeScriptPath(scriptName);
        if (string.IsNullOrWhiteSpace(scriptPath) || !File.Exists(scriptPath))
        {
            return new NodeCommandResult
            {
                Ok = false,
                ExitCode = 2,
                DryRun = dryRun,
                Message = $"server-mode/{scriptName} not found beside OfloNode.exe."
            };
        }

        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = "powershell.exe",
                Arguments = $"-NoProfile -NonInteractive -ExecutionPolicy Bypass -File \"{scriptPath}\" {scriptArgs}",
                WorkingDirectory = Path.GetDirectoryName(scriptPath) ?? AppContext.BaseDirectory,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            using var proc = Process.Start(psi);
            if (proc == null)
            {
                return new NodeCommandResult { Ok = false, ExitCode = 1, DryRun = dryRun, Message = "Failed to start PowerShell." };
            }

            Task<string> stdoutTask = proc.StandardOutput.ReadToEndAsync();
            Task<string> stderrTask = proc.StandardError.ReadToEndAsync();
            await proc.WaitForExitAsync(ct).ConfigureAwait(false);
            string stdout = await stdoutTask.ConfigureAwait(false);
            string stderr = await stderrTask.ConfigureAwait(false);

            return ParseServerModeScriptOutput(stdout, stderr, proc.ExitCode, dryRun);
        }
        catch (Exception ex)
        {
            return new NodeCommandResult
            {
                Ok = false,
                ExitCode = 1,
                DryRun = dryRun,
                Message = $"Server Mode invocation failed: {ex.Message}"
            };
        }
    }

    internal static NodeCommandResult ParseServerModeScriptOutput(string stdout, string stderr, int exitCode, bool dryRun)
    {
        var result = new NodeCommandResult
        {
            Ok = exitCode == 0,
            ExitCode = exitCode,
            DryRun = dryRun
        };

        int firstBrace = stdout.IndexOf('{');
        int lastBrace = stdout.LastIndexOf('}');
        if (firstBrace >= 0 && lastBrace > firstBrace)
        {
            string jsonSlice = stdout.Substring(firstBrace, lastBrace - firstBrace + 1);
            try
            {
                using var doc = JsonDocument.Parse(jsonSlice);
                var root = doc.RootElement;
                if (root.TryGetProperty("summary", out var sumEl) && sumEl.ValueKind == JsonValueKind.String)
                {
                    result.Message = sumEl.GetString() ?? string.Empty;
                }
                if (root.TryGetProperty("wouldKillCount", out var wkCountEl) && wkCountEl.TryGetInt32(out int wkCount))
                {
                    result.WouldKillCount = wkCount;
                }
                if (root.TryGetProperty("estimatedReclaimedMb", out var estEl) && estEl.TryGetDouble(out double estMb))
                {
                    result.EstimatedReclaimedMb = estMb;
                }

                JsonElement sweepListEl = default;
                bool hasList = false;
                if (root.TryGetProperty(dryRun ? "wouldKill" : "killed", out sweepListEl) &&
                    sweepListEl.ValueKind == JsonValueKind.Array)
                {
                    hasList = true;
                }
                else if (root.TryGetProperty("clusterSweep", out var csEl) && csEl.ValueKind == JsonValueKind.Object)
                {
                    if (csEl.TryGetProperty("wouldKillCount", out var cwk) && cwk.TryGetInt32(out int cwkVal))
                        result.WouldKillCount = cwkVal;
                    if (csEl.TryGetProperty("estimatedReclaimedMb", out var cest) && cest.TryGetDouble(out double cestVal))
                        result.EstimatedReclaimedMb = cestVal;
                    if (csEl.TryGetProperty(dryRun ? "wouldKill" : "killed", out sweepListEl) &&
                        sweepListEl.ValueKind == JsonValueKind.Array)
                    {
                        hasList = true;
                    }
                }

                if (hasList)
                {
                    foreach (var item in sweepListEl.EnumerateArray())
                    {
                        var entry = new SweptProcessEntry
                        {
                            Pid = item.TryGetProperty("pid", out var pidEl) && pidEl.TryGetInt32(out int pid) ? pid : 0,
                            Name = item.TryGetProperty("name", out var nameEl) ? (nameEl.GetString() ?? string.Empty) : string.Empty,
                            RamMb = item.TryGetProperty("ramMb", out var ramEl) && ramEl.TryGetDouble(out double ram) ? ram : 0,
                            VramMb = item.TryGetProperty("vramMb", out var vramEl) && vramEl.TryGetDouble(out double vram) ? vram : 0,
                            SweptAtUtc = DateTime.UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ")
                        };
                        result.SweptProcesses.Add(entry);
                    }
                }
            }
            catch
            {
                // Keep exit-code message below if output wasn't clean JSON.
            }
        }

        if (string.IsNullOrWhiteSpace(result.Message))
        {
            string trimmedErr = (stderr ?? string.Empty).Trim();
            result.Message = exitCode == 0
                ? (dryRun ? "Server Mode dry-run complete." : "Server Mode operation complete.")
                : (string.IsNullOrWhiteSpace(trimmedErr) ? $"Server Mode exited with code {exitCode}." : trimmedErr);
        }

        return result;
    }

    public void Dispose()
    {
        if (_ownsHttp)
        {
            _http.Dispose();
        }
    }
}
