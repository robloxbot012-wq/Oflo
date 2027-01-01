using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

public sealed record OfloHostInfo(
    [property: JsonPropertyName("app")] string App,
    [property: JsonPropertyName("hostName")] string HostName,
    [property: JsonPropertyName("role")] OfloRole Role,
    [property: JsonPropertyName("lanIps")] string[] LanIps,
    [property: JsonPropertyName("routerPort")] int RouterPort,
    [property: JsonPropertyName("monitorPort")] int MonitorPort,
    [property: JsonPropertyName("gpuName")] string GpuName,
    [property: JsonPropertyName("vramTotalMb")] int VramTotalMb,
    [property: JsonPropertyName("activeModel")] string ActiveModel,
    [property: JsonPropertyName("slots")] int Slots,
    [property: JsonPropertyName("pairingOpen")] bool PairingOpen,
    [property: JsonPropertyName("configVersion")] long ConfigVersion,
    [property: JsonPropertyName("appVersion")] string AppVersion = "",
    [property: JsonPropertyName("isCoordinator")] bool? IsCoordinator = null,
    [property: JsonPropertyName("nodeMode")] string NodeMode = ""
);

public sealed record OfloHostStatusResponse(
    [property: JsonPropertyName("ok")] bool Ok,
    [property: JsonPropertyName("app")] string App,
    [property: JsonPropertyName("hostName")] string HostName,
    [property: JsonPropertyName("role")] OfloRole Role,
    [property: JsonPropertyName("nodeMode")] string NodeMode,
    [property: JsonPropertyName("isCoordinator")] bool IsCoordinator,
    [property: JsonPropertyName("boundAddress")] string BoundAddress,
    [property: JsonPropertyName("monitorPort")] int MonitorPort,
    [property: JsonPropertyName("routerPort")] int RouterPort,
    [property: JsonPropertyName("engineMode")] string EngineMode,
    [property: JsonPropertyName("routerHealthy")] bool RouterHealthy,
    [property: JsonPropertyName("inferenceLoading")] bool InferenceLoading,
    [property: JsonPropertyName("serverOnline")] bool ServerOnline,
    [property: JsonPropertyName("activeModel")] string ActiveModel,
    [property: JsonPropertyName("slots")] int Slots,
    [property: JsonPropertyName("pairingOpen")] bool PairingOpen,
    [property: JsonPropertyName("pairedClientsCount")] int PairedClientsCount,
    [property: JsonPropertyName("lanIps")] string[] LanIps,
    [property: JsonPropertyName("networkLinkMode")] ClusterNetworkLinkMode NetworkLinkMode,
    [property: JsonPropertyName("transportMode")] ClusterTransportMode TransportMode,
    [property: JsonPropertyName("allowWiredLinkLocal")] bool AllowWiredLinkLocal,
    [property: JsonPropertyName("gpuName")] string GpuName,
    [property: JsonPropertyName("vramTotalMb")] int VramTotalMb,
    [property: JsonPropertyName("vramUsedMb")] int VramUsedMb,
    [property: JsonPropertyName("configVersion")] long ConfigVersion
);

public sealed record OfloUpdateStatusResponse(
    [property: JsonPropertyName("ok")] bool Ok,
    [property: JsonPropertyName("appVersion")] string AppVersion,
    [property: JsonPropertyName("exeSha256")] string ExeSha256 = "",
    [property: JsonPropertyName("updating")] bool Updating = false,
    [property: JsonPropertyName("deferred")] bool Deferred = false,
    [property: JsonPropertyName("autoUpdateEnabled")] bool AutoUpdateEnabled = true,
    [property: JsonPropertyName("lastStatus")] string LastStatus = "",
    [property: JsonPropertyName("lastCheckedUtc")] DateTimeOffset? LastCheckedUtc = null,
    [property: JsonPropertyName("supportsLanPush")] bool SupportsLanPush = true
);

public sealed record OfloUpdateApplyResponse(
    [property: JsonPropertyName("ok")] bool Ok,
    [property: JsonPropertyName("restartInitiated")] bool RestartInitiated,
    [property: JsonPropertyName("deferred")] bool Deferred = false,
    [property: JsonPropertyName("targetVersion")] string TargetVersion = "",
    [property: JsonPropertyName("message")] string Message = "",
    [property: JsonPropertyName("error")] string Error = ""
);

public sealed record OfloNodeUpdateStatusResponse(
    [property: JsonPropertyName("ok")] bool Ok,
    [property: JsonPropertyName("app")] string App = "",
    [property: JsonPropertyName("standaloneNode")] bool StandaloneNode = false,
    [property: JsonPropertyName("appVersion")] string AppVersion = "",
    [property: JsonPropertyName("installedSha256")] string InstalledSha256 = "",
    [property: JsonPropertyName("updating")] bool Updating = false,
    [property: JsonPropertyName("autoUpdateEnabled")] bool AutoUpdateEnabled = true,
    [property: JsonPropertyName("installDir")] string InstallDir = "",
    [property: JsonPropertyName("lastSource")] string LastSource = "",
    [property: JsonPropertyName("lastStatus")] string LastStatus = "",
    [property: JsonPropertyName("lastError")] string LastError = ""
);

public sealed record OfloRevokeResponse(
    [property: JsonPropertyName("ok")] bool Ok,
    [property: JsonPropertyName("revokedClients")] int RevokedClients,
    [property: JsonPropertyName("tokenRotated")] bool TokenRotated
);

public sealed record OfloEngineEnsureResponse(
    [property: JsonPropertyName("ok")] bool Ok,
    [property: JsonPropertyName("routerHealthy")] bool RouterHealthy = false,
    [property: JsonPropertyName("engineMode")] string EngineMode = "oflo-engine",
    [property: JsonPropertyName("message")] string Message = ""
);

public sealed record PromptDispatchResult(
    bool Ok,
    int StatusCode,
    string Body,
    string Error = "",
    bool TriggeredSelfHeal = false,
    bool UsedLocalFallback = false
);

public sealed record OfloModelsResponse(
    [property: JsonPropertyName("models")] List<OllamaModelDescriptor> Models,
    [property: JsonPropertyName("activeModelTag")] string ActiveModelTag,
    [property: JsonPropertyName("gpuVramTotalMb")] long GpuVramTotalMb,
    [property: JsonPropertyName("catalogVersion")] ulong CatalogVersion = 0,
    [property: JsonPropertyName("unifiedModels")] List<UnifiedModelEntry>? UnifiedModels = null
);

public sealed record OfloModelPullRequest(
    [property: JsonPropertyName("tag")] string Tag
);

public sealed record OfloModelPullStartResponse(
    [property: JsonPropertyName("ok")] bool Ok,
    [property: JsonPropertyName("tag")] string Tag,
    [property: JsonPropertyName("message")] string Message,
    [property: JsonPropertyName("jobId")] string JobId = "",
    [property: JsonPropertyName("state")] HfDownloadProgress? State = null
);

public sealed record OfloApplyModelRequest(
    [property: JsonPropertyName("tag")] string Tag,
    [property: JsonPropertyName("slotMode")] SlotAllocationMode? SlotMode = null,
    [property: JsonPropertyName("manualSlots")] int? ManualSlots = null,
    [property: JsonPropertyName("kvCacheType")] string? KvCacheType = null,
    [property: JsonPropertyName("restartEngine")] bool RestartEngine = true,
    [property: JsonPropertyName("contextMode")] ContextWindowMode? ContextMode = null,
    [property: JsonPropertyName("manualContextTokens")] int? ManualContextTokens = null,
    [property: JsonPropertyName("strataMode")] string? StrataMode = null
);

public sealed record OfloApplySlotsRequest(
    [property: JsonPropertyName("mode")] SlotAllocationMode Mode,
    [property: JsonPropertyName("manualCount")] int? ManualCount = null,
    [property: JsonPropertyName("kvCacheType")] string? KvCacheType = null,
    [property: JsonPropertyName("restartEngine")] bool RestartEngine = true,
    [property: JsonPropertyName("contextMode")] ContextWindowMode? ContextMode = null,
    [property: JsonPropertyName("manualContextTokens")] int? ManualContextTokens = null,
    [property: JsonPropertyName("strataMode")] string? StrataMode = null
);

public sealed record OfloTrainingConfigResponse(
    [property: JsonPropertyName("ok")] bool Ok,
    [property: JsonPropertyName("message")] string Message,
    [property: JsonPropertyName("config")] OfloConfig? Config
);

public sealed record OfloRoutingConfigResponse(
    [property: JsonPropertyName("ok")] bool Ok,
    [property: JsonPropertyName("message")] string Message,
    [property: JsonPropertyName("routing")] RoutingPolicyConfig Routing,
    [property: JsonPropertyName("config")] OfloConfig? Config = null
);

public sealed record OfloApiResult<T>(
    bool Ok,
    int StatusCode,
    T? Data,
    string Error
)
{
    public static OfloApiResult<T> Success(T data, int statusCode = 200)
        => new(true, statusCode, data, "");

    public static OfloApiResult<T> Fail(int statusCode, string error)
        => new(false, statusCode, default, error);
}

/// <summary>
/// LAN-only HTTP control client targeting http://&lt;lanIp&gt;:11435 with Bearer auth from DPAPI secrets.
/// Strictly enforces LanAddressPolicy (RFC1918 + loopback only; rejects Tailscale 100.64.0.0/10
/// and public IPs before sending any HTTP request).
/// </summary>
public sealed class OfloControlClient : IDisposable
{
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNameCaseInsensitive = true
    };

    private static readonly TimeSpan DefaultRequestTimeout = TimeSpan.FromSeconds(8);
    private static readonly TimeSpan EngineApplyTimeout = TimeSpan.FromSeconds(125);
    private static readonly TimeSpan UpdatePushTimeout = TimeSpan.FromSeconds(240);

    private readonly OfloConfigStore? _configStore;
    private readonly HttpClient _http;
    private readonly bool _ownsHttpClient;

    public OfloControlClient(OfloConfigStore configStore, HttpClient? httpClient = null)
    {
        _configStore = configStore ?? throw new ArgumentNullException(nameof(configStore));
        if (httpClient != null)
        {
            _http = httpClient;
            _ownsHttpClient = false;
        }
        else
        {
            _http = CreateDefaultHttpClient();
            _ownsHttpClient = true;
        }
    }

    public OfloControlClient(HttpClient? httpClient = null)
    {
        _configStore = null;
        if (httpClient != null)
        {
            _http = httpClient;
            _ownsHttpClient = false;
        }
        else
        {
            _http = CreateDefaultHttpClient();
            _ownsHttpClient = true;
        }
    }

    private static HttpClient CreateDefaultHttpClient() =>
        OfloHttpClients.CreateLanClient(
            timeout: TimeSpan.FromSeconds(240),
            connectTimeout: TimeSpan.FromSeconds(3));

    public static bool TryBuildValidatedBaseUri(string? hostIp, int monitorPort, out Uri? baseUri, out string error)
        => TryBuildValidatedBaseUri(hostIp, monitorPort, allowEthernetDirectLinkLocal: false, out baseUri, out error);

    public static bool TryBuildValidatedBaseUri(
        string? hostIp,
        int monitorPort,
        bool allowEthernetDirectLinkLocal,
        out Uri? baseUri,
        out string error)
    {
        baseUri = null;
        bool valid = allowEthernetDirectLinkLocal
            ? LanAddressPolicy.TryValidateClusterLanIp(hostIp, allowEthernetDirectLinkLocal: true, out string normalizedIp, out error)
            : LanAddressPolicy.TryValidateManualLanIp(hostIp, out normalizedIp, out error);
        if (!valid)
            return false;

        int port = monitorPort is >= 1 and <= 65535 ? monitorPort : LanStatsServer.DefaultPort;
        baseUri = new Uri($"http://{normalizedIp}:{port}", UriKind.Absolute);
        return true;
    }

    private bool ShouldAllowClusterWiredLinkLocalForRemoteCalls()
    {
        if (_configStore == null) return false;
        var cfg = _configStore.Load();
        return LanDiscoveryService.ResolveLinkPolicy(cfg).AllowWiredLinkLocal;
    }

    private bool TryResolveTarget(
        string? hostIpOverride,
        int? monitorPortOverride,
        string? bearerTokenOverride,
        bool allowEthernetDirectLinkLocal,
        out Uri? baseUri,
        out string normalizedIp,
        out int resolvedPort,
        out string? token,
        out string error)
    {
        baseUri = null;
        normalizedIp = "";
        resolvedPort = LanStatsServer.DefaultPort;
        token = null;
        error = "";

        string? rawIp = hostIpOverride;
        int port = monitorPortOverride ?? 0;

        if (string.IsNullOrWhiteSpace(rawIp) && _configStore != null)
        {
            var cfg = _configStore.Load();
            string? activeIp = App.Instance?.StatsPoller?.ActiveServerHost;
            if (!string.IsNullOrWhiteSpace(activeIp)
                && !string.Equals(activeIp, "127.0.0.1", StringComparison.OrdinalIgnoreCase)
                && !string.Equals(activeIp, "localhost", StringComparison.OrdinalIgnoreCase)
                && LanAddressPolicy.TryValidateClusterLanIp(activeIp, allowEthernetDirectLinkLocal, out string validActiveIp, out _))
            {
                rawIp = validActiveIp;
                if (port <= 0 && cfg.LanHost != null) port = cfg.LanHost.MonitorPort;
            }
            else if (cfg.LanHost != null)
            {
                rawIp = cfg.LanHost.Ip;
                if (port <= 0) port = cfg.LanHost.MonitorPort;
            }
        }

        if (port <= 0) port = LanStatsServer.DefaultPort;
        resolvedPort = port;

        bool validIp = allowEthernetDirectLinkLocal
            ? LanAddressPolicy.TryValidateClusterLanIp(rawIp, allowEthernetDirectLinkLocal: true, out normalizedIp, out error)
            : LanAddressPolicy.TryValidateManualLanIp(rawIp, out normalizedIp, out error);
        if (!validIp)
            return false;

        baseUri = new Uri($"http://{normalizedIp}:{resolvedPort}", UriKind.Absolute);

        if (!string.IsNullOrWhiteSpace(bearerTokenOverride))
        {
            token = bearerTokenOverride.Trim();
        }
        else if (_configStore != null)
        {
            var secrets = _configStore.LoadSecrets();
            string stored = (secrets.PairedHostToken ?? "").Trim();
            if (!string.IsNullOrEmpty(stored))
                token = stored;
        }

        return true;
    }

    public Task<OfloApiResult<PairUnpairResponse>> NotifyUnpairAsync(
        string hostIp,
        int monitorPort = LanStatsServer.DefaultPort,
        string? bearerToken = null,
        string? clientName = null,
        string? nodeId = null,
        bool allowEthernetDirectLinkLocal = false,
        CancellationToken ct = default)
    {
        var req = new PairUnpairRequest(
            ClientName: string.IsNullOrWhiteSpace(clientName) ? Environment.MachineName : clientName.Trim(),
            NodeId: nodeId);
        return SendJsonCoreAsync<PairUnpairResponse>(
            HttpMethod.Post,
            "/oflo/pair/unpair",
            bodyObj: req,
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            allowEthernetDirectLinkLocal: allowEthernetDirectLinkLocal || ShouldAllowClusterWiredLinkLocalForRemoteCalls(),
            timeout: TimeSpan.FromSeconds(2.5),
            ct: ct);
    }

    public Task<OfloApiResult<PairStatusResponse>> CheckPairStatusAsync(
        string hostIp,
        int monitorPort = LanStatsServer.DefaultPort,
        string? bearerToken = null,
        bool allowEthernetDirectLinkLocal = false,
        CancellationToken ct = default)
    {
        return SendJsonCoreAsync<PairStatusResponse>(
            HttpMethod.Get,
            "/oflo/pair/status",
            bodyObj: null,
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            allowEthernetDirectLinkLocal: allowEthernetDirectLinkLocal || ShouldAllowClusterWiredLinkLocalForRemoteCalls(),
            timeout: TimeSpan.FromSeconds(2.5),
            ct: ct);
    }

    public Task<OfloApiResult<OfloHostInfo>> GetInfoAsync(
        string? hostIp = null,
        int? monitorPort = null,
        CancellationToken ct = default)
    {
        return SendJsonAsync<OfloHostInfo>(
            HttpMethod.Get,
            "/oflo/info",
            bodyObj: null,
            includeBearer: false,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: null,
            timeout: DefaultRequestTimeout,
            ct: ct);
    }

    public Task<OfloApiResult<OfloHostStatusResponse>> GetStatusAsync(
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendJsonAsync<OfloHostStatusResponse>(
            HttpMethod.Get,
            "/oflo/status",
            bodyObj: null,
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: DefaultRequestTimeout,
            ct: ct);
    }

    public async Task<OfloApiResult<PairClaimResponse>> ClaimPairAsync(
        string hostIp,
        string pin,
        string? clientName = null,
        int monitorPort = LanStatsServer.DefaultPort,
        bool persistToStore = true,
        CancellationToken ct = default,
        bool allowEthernetDirectLinkLocal = false,
        bool preserveClusterRole = false)
    {
        string normalizedIp;
        string ipError;
        bool validIp = allowEthernetDirectLinkLocal
            ? LanAddressPolicy.TryValidateClusterLanIp(hostIp, allowEthernetDirectLinkLocal: true, out normalizedIp, out ipError)
            : LanAddressPolicy.TryValidateManualLanIp(hostIp, out normalizedIp, out ipError);
        if (!validIp)
            return OfloApiResult<PairClaimResponse>.Fail(403, ipError);

        string cleanPin = (pin ?? "").Trim();
        string effectiveClientName = string.IsNullOrWhiteSpace(clientName) ? Environment.MachineName : clientName.Trim();
        var reqPayload = new PairClaimRequest(cleanPin, effectiveClientName);

        var result = await SendJsonCoreAsync<PairClaimResponse>(
            HttpMethod.Post,
            "/pair/claim",
            bodyObj: reqPayload,
            includeBearer: false,
            hostIpOverride: normalizedIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: null,
            allowEthernetDirectLinkLocal: allowEthernetDirectLinkLocal,
            timeout: DefaultRequestTimeout,
            ct: ct);

        if (result.Ok && result.Data != null && persistToStore && _configStore != null)
        {
            var claimed = result.Data;
            var secrets = _configStore.LoadSecrets();
            secrets.PairedHostToken = claimed.Token;
            _configStore.SaveSecrets(secrets);

            var localCfg = _configStore.Load();
            var remoteCfg = claimed.Config ?? OfloConfig.Default;
            var boundPort = claimed.MonitorPort is >= 1 and <= 65535 ? claimed.MonitorPort : monitorPort;
            var routerPort = claimed.RouterPort is >= 1 and <= 65535 ? claimed.RouterPort : 11434;

            var binding = new LanHostBinding(
                Ip: normalizedIp,
                HostName: string.IsNullOrWhiteSpace(claimed.HostName) ? normalizedIp : claimed.HostName,
                RouterPort: routerPort,
                MonitorPort: boundPort,
                PairedAtUtc: claimed.PairedAtUtc);

            bool keepCluster = preserveClusterRole || localCfg.Role == OfloRole.Cluster;
            var existingCluster = localCfg.Cluster ?? ClusterConfigDto.Default;
            bool pairedViaDirectLinkLocal = IPAddress.TryParse(normalizedIp, out var pairedAddr)
                && LanAddressPolicy.IsApipaLinkLocal(pairedAddr);
            var effectiveLinkMode = pairedViaDirectLinkLocal
                && (localCfg.NetworkLinkMode == ClusterNetworkLinkMode.Wifi
                    || existingCluster.TransportMode is ClusterTransportMode.WifiLan or ClusterTransportMode.EthernetSwitch)
                ? ClusterNetworkLinkMode.Ethernet
                : localCfg.NetworkLinkMode;
            var effectiveTransportMode = pairedViaDirectLinkLocal
                && !existingCluster.TransportMode.AllowsWiredLinkLocal()
                ? ClusterTransportMode.EthernetDirect
                : existingCluster.TransportMode;

            var localWithBinding = keepCluster
                ? localCfg with
                {
                    Role = OfloRole.Cluster,
                    NetworkLinkMode = effectiveLinkMode,
                    Cluster = existingCluster with
                    {
                        Enabled = true,
                        NodeMode = ClusterMachineRole.Host,
                        NetworkLinkMode = effectiveLinkMode,
                        TransportMode = effectiveTransportMode
                    },
                    LanHost = binding,
                    LastKnownLanHost = binding
                }
                : localCfg with
                {
                    Role = OfloRole.Client,
                    NetworkLinkMode = effectiveLinkMode,
                    Cluster = existingCluster with
                    {
                        NetworkLinkMode = effectiveLinkMode,
                        TransportMode = effectiveTransportMode
                    },
                    LanHost = binding,
                    LastKnownLanHost = binding
                };

            var updated = OfloConfigStore.MergeRemoteHostConfig(localWithBinding, remoteCfg);
            bool effectiveAllowLl = allowEthernetDirectLinkLocal
                || pairedViaDirectLinkLocal
                || effectiveTransportMode.AllowsWiredLinkLocal();
            var mergedClusterBase = updated.Cluster ?? ClusterConfigDto.Default;
            var peerIps = new List<string> { normalizedIp };
            if (claimed.LanIps is { Length: > 0 })
            {
                foreach (var extraRaw in claimed.LanIps)
                {
                    if (LanAddressPolicy.TryValidateClusterLanIp(
                            extraRaw,
                            allowEthernetDirectLinkLocal: effectiveAllowLl,
                            out string cleanExtra,
                            out _)
                        && !peerIps.Exists(p => string.Equals(p, cleanExtra, StringComparison.OrdinalIgnoreCase)))
                    {
                        peerIps.Add(cleanExtra);
                    }
                }
            }
            if (existingCluster.ManualPeerIps != null)
            {
                foreach (var oldIp in existingCluster.ManualPeerIps)
                {
                    if (LanAddressPolicy.TryValidateClusterLanIp(
                            oldIp,
                            allowEthernetDirectLinkLocal: effectiveAllowLl,
                            out string cleanOld,
                            out _)
                        && !peerIps.Exists(p => string.Equals(p, cleanOld, StringComparison.OrdinalIgnoreCase)))
                    {
                        peerIps.Add(cleanOld);
                    }
                }
            }

            if (keepCluster)
            {
                updated = updated with
                {
                    Role = OfloRole.Cluster,
                    NetworkLinkMode = effectiveLinkMode,
                    Cluster = mergedClusterBase with
                    {
                        Enabled = true,
                        NodeMode = ClusterMachineRole.Host,
                        ContributeHostHardware = existingCluster.ContributeHostHardware,
                        NetworkLinkMode = effectiveLinkMode,
                        TransportMode = effectiveTransportMode,
                        ManualPeerIps = peerIps
                    }
                };
            }
            else
            {
                updated = updated with
                {
                    Role = OfloRole.Client,
                    NetworkLinkMode = effectiveLinkMode,
                    Cluster = mergedClusterBase with
                    {
                        NetworkLinkMode = effectiveLinkMode,
                        TransportMode = effectiveTransportMode,
                        ManualPeerIps = peerIps
                    }
                };
            }
            _configStore.SaveConfig(updated, projectCompatFiles: true);
        }

        return result;
    }

    public Task<OfloApiResult<StatsSnapshot>> GetStatsAsync(
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendJsonAsync<StatsSnapshot>(
            HttpMethod.Get,
            "/stats",
            bodyObj: null,
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: DefaultRequestTimeout,
            ct: ct);
    }

    public Task<OfloApiResult<OfloConfig>> GetConfigAsync(
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendJsonAsync<OfloConfig>(
            HttpMethod.Get,
            "/oflo/config",
            bodyObj: null,
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: DefaultRequestTimeout,
            ct: ct);
    }

    public async Task<OfloApiResult<OfloModelsResponse>> GetModelsAsync(
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        var raw = await SendJsonAsync<JsonElement>(
            HttpMethod.Get,
            "/oflo/models",
            bodyObj: null,
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: TimeSpan.FromSeconds(15),
            ct: ct).ConfigureAwait(false);
        if (!raw.Ok)
            return OfloApiResult<OfloModelsResponse>.Fail(raw.StatusCode, raw.Error);

        try
        {
            string rawText = raw.Data.GetRawText();
            var parsed = JsonSerializer.Deserialize<OfloModelsResponse>(rawText, JsonOpts);
            long gpuVramMb = parsed?.GpuVramTotalMb ?? 0;
            string activeTag = parsed?.ActiveModelTag ?? "";
            ulong catalogVer = parsed?.CatalogVersion ?? 0;

            var root = raw.Data;
            if (root.ValueKind == JsonValueKind.Object)
            {
                if (string.IsNullOrWhiteSpace(activeTag)
                    && (root.TryGetProperty("activeModelId", out var amEl) || root.TryGetProperty("active_model_id", out amEl))
                    && amEl.ValueKind == JsonValueKind.String)
                {
                    activeTag = amEl.GetString() ?? "";
                }
                if (catalogVer == 0
                    && (root.TryGetProperty("catalogVersion", out var cvEl) || root.TryGetProperty("catalog_version", out cvEl))
                    && cvEl.TryGetUInt64(out ulong cvVal))
                {
                    catalogVer = cvVal;
                }
                if (gpuVramMb == 0
                    && (root.TryGetProperty("gpuVramTotalMb", out var gvEl) || root.TryGetProperty("gpu_vram_total_mb", out gvEl))
                    && gvEl.TryGetInt64(out long gvVal))
                {
                    gpuVramMb = gvVal;
                }
            }

            // Rust `:11438 GET /oflo/models` returns UnifiedModelEntry items inside `models[]`
            // (with `id`, `totalBytes`, `contextLength`, `shardState`). Project cleanly into both
            // `UnifiedModels` and `Models` (`OllamaModelDescriptor`) whenever legacy `Tag` is absent.
            var unified = parsed?.UnifiedModels;
            if ((unified == null || unified.Count == 0) && root.ValueKind == JsonValueKind.Object)
            {
                var parsedUnified = ControlPlaneSnapshot.ParseModels(root);
                if (parsedUnified.Count > 0)
                    unified = parsedUnified;
            }

            var descriptors = parsed?.Models?.Where(m => m != null && !string.IsNullOrWhiteSpace(m.Tag)).ToList()
                ?? new List<OllamaModelDescriptor>();
            if (descriptors.Count == 0 && unified is { Count: > 0 })
            {
                descriptors = unified.Select(u => u.ToDescriptor(gpuVramMb)).ToList();
            }

            return OfloApiResult<OfloModelsResponse>.Success(
                new OfloModelsResponse(descriptors, activeTag, gpuVramMb, catalogVer, unified),
                raw.StatusCode);
        }
        catch (Exception ex)
        {
            return OfloApiResult<OfloModelsResponse>.Fail(raw.StatusCode, $"Failed to parse /oflo/models: {ex.Message}");
        }
    }

    public async Task<OfloApiResult<HfInspectResponse>> InspectHfModelAsync(
        string repoId,
        string? hfToken = null,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        var raw = await SendControlOrRemoteJsonAsync<JsonElement>(
            HttpMethod.Post,
            "/oflo/models/hf/inspect",
            bodyObj: new { repoId = (repoId ?? "").Trim(), revision = "main", hfToken = string.IsNullOrWhiteSpace(hfToken) ? null : hfToken.Trim() },
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: TimeSpan.FromSeconds(25),
            ct: ct).ConfigureAwait(false);
        if (!raw.Ok)
            return OfloApiResult<HfInspectResponse>.Fail(raw.StatusCode, raw.Error);
        var parsed = HfInspectResponse.ParseFlexibleJson(raw.Data.GetRawText());
        return parsed != null
            ? OfloApiResult<HfInspectResponse>.Success(parsed, raw.StatusCode)
            : OfloApiResult<HfInspectResponse>.Fail(raw.StatusCode, "Failed to parse HuggingFace inspect response.");
    }

    public async Task<OfloApiResult<OfloModelPullStartResponse>> StartHfDownloadAsync(
        HfDownloadRequest request,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        var raw = await SendControlOrRemoteJsonAsync<JsonElement>(
            HttpMethod.Post,
            "/oflo/models/download",
            bodyObj: request,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: TimeSpan.FromSeconds(20),
            ct: ct).ConfigureAwait(false);
        if (!raw.Ok)
            return OfloApiResult<OfloModelPullStartResponse>.Fail(raw.StatusCode, raw.Error);

        try
        {
            var root = raw.Data;
            if (root.ValueKind == JsonValueKind.Object)
            {
                bool ok = !root.TryGetProperty("ok", out var okEl) || okEl.ValueKind != JsonValueKind.False;
                string jobId = root.TryGetProperty("jobId", out var jEl) && jEl.ValueKind == JsonValueKind.String
                    ? (jEl.GetString() ?? "").Trim()
                    : (root.TryGetProperty("job_id", out var jsEl) && jsEl.ValueKind == JsonValueKind.String
                        ? (jsEl.GetString() ?? "").Trim()
                        : (root.TryGetProperty("tag", out var tEl) && tEl.ValueKind == JsonValueKind.String
                            ? (tEl.GetString() ?? "").Trim()
                            : ""));
                string msg = root.TryGetProperty("message", out var mEl) && mEl.ValueKind == JsonValueKind.String
                    ? (mEl.GetString() ?? "")
                    : (root.TryGetProperty("statusText", out var stEl) && stEl.ValueKind == JsonValueKind.String
                        ? (stEl.GetString() ?? "")
                        : (root.TryGetProperty("error", out var errEl) && errEl.ValueKind == JsonValueKind.String
                            ? (errEl.GetString() ?? "")
                            : ""));
                var start = new OfloModelPullStartResponse(
                    ok,
                    string.IsNullOrWhiteSpace(jobId) ? request.RepoId : jobId,
                    msg);
                if (!ok)
                {
                    return OfloApiResult<OfloModelPullStartResponse>.Fail(
                        raw.StatusCode,
                        string.IsNullOrWhiteSpace(msg) ? "HuggingFace download was rejected by the host." : msg);
                }
                return OfloApiResult<OfloModelPullStartResponse>.Success(start, raw.StatusCode);
            }
        }
        catch (Exception ex)
        {
            return OfloApiResult<OfloModelPullStartResponse>.Fail(
                raw.StatusCode,
                $"Failed to parse HuggingFace download start response: {ex.Message}");
        }

        return OfloApiResult<OfloModelPullStartResponse>.Fail(
            raw.StatusCode,
            "Failed to parse HuggingFace download start response.");
    }

    public async Task<OfloApiResult<List<HfDownloadProgress>>> GetHfDownloadsAsync(
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        var raw = await SendControlOrRemoteJsonAsync<JsonElement>(
            HttpMethod.Get,
            "/oflo/models/downloads",
            bodyObj: null,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: DefaultRequestTimeout,
            ct: ct).ConfigureAwait(false);

        if (!raw.Ok)
            return OfloApiResult<List<HfDownloadProgress>>.Fail(raw.StatusCode, raw.Error);

        var list = new List<HfDownloadProgress>();
        try
        {
            var root = raw.Data;
            if (root.ValueKind == JsonValueKind.Array)
            {
                foreach (var el in root.EnumerateArray())
                {
                    var dl = ControlPlaneSnapshot.ParseSingleDownload(el);
                    if (dl != null) list.Add(dl);
                }
            }
            else if (root.ValueKind == JsonValueKind.Object)
            {
                if ((root.TryGetProperty("downloads", out var arr) || root.TryGetProperty("activeDownloads", out arr) || root.TryGetProperty("active_downloads", out arr))
                    && arr.ValueKind == JsonValueKind.Array)
                {
                    foreach (var el in arr.EnumerateArray())
                    {
                        var dl = ControlPlaneSnapshot.ParseSingleDownload(el);
                        if (dl != null) list.Add(dl);
                    }
                }
                else
                {
                    var single = ControlPlaneSnapshot.ParseSingleDownload(root);
                    if (single != null) list.Add(single);
                }
            }
        }
        catch (Exception ex)
        {
            return OfloApiResult<List<HfDownloadProgress>>.Fail(
                raw.StatusCode,
                $"Failed to parse HuggingFace downloads response: {ex.Message}");
        }

        return OfloApiResult<List<HfDownloadProgress>>.Success(list, raw.StatusCode);
    }

    public Task<OfloApiResult<JsonElement>> CancelHfDownloadAsync(
        string jobId,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        string safeId = Uri.EscapeDataString((jobId ?? "").Trim());
        return SendControlOrRemoteJsonAsync<JsonElement>(
            HttpMethod.Post,
            $"/oflo/models/download/{safeId}/cancel",
            bodyObj: new { jobId = (jobId ?? "").Trim() },
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: DefaultRequestTimeout,
            ct: ct);
    }

    public Task<OfloApiResult<JsonElement>> RescanModelsAsync(
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendControlOrRemoteJsonAsync<JsonElement>(
            HttpMethod.Post,
            "/oflo/models/scan",
            bodyObj: new { },
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: TimeSpan.FromSeconds(15),
            ct: ct);
    }

    public async Task<OfloApiResult<ControlPlaneSnapshot>> GetControlSnapshotAsync(
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        var raw = await SendControlOrRemoteJsonAsync<JsonElement>(
            HttpMethod.Get,
            "/oflo/control/snapshot",
            bodyObj: null,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: DefaultRequestTimeout,
            ct: ct).ConfigureAwait(false);
        if (!raw.Ok)
            return OfloApiResult<ControlPlaneSnapshot>.Fail(raw.StatusCode, raw.Error);
        var snap = ControlPlaneSnapshot.ParseFlexibleJson(raw.Data.GetRawText());
        return snap != null
            ? OfloApiResult<ControlPlaneSnapshot>.Success(snap, raw.StatusCode)
            : OfloApiResult<ControlPlaneSnapshot>.Fail(raw.StatusCode, "Failed to parse ControlPlaneSnapshot.");
    }

    /// <summary>
    /// Subscribes to <c>GET /oflo/events</c> SSE on <c>127.0.0.1:11438</c> (or a specified control-plane URL)
    /// with automatic <c>Last-Event-ID</c> resumption on disconnect so catalog updates, downloads, and readiness
    /// changes propagate immediately with zero 12s/15s polling race.
    /// </summary>
    public static async Task SubscribeControlEventsAsync(
        string baseUrl,
        string? bearerToken,
        Action<ControlPlaneSseEvent> onEvent,
        CancellationToken ct,
        HttpClient? httpClientOverride = null,
        Func<string?>? lastEventIdGetter = null,
        Action<string>? lastEventIdSetter = null,
        int maxReconnectsForTest = 0)
    {
        if (string.IsNullOrWhiteSpace(baseUrl) || onEvent == null) return;
        string cleanBase = baseUrl.TrimEnd('/');
        string lastId = lastEventIdGetter?.Invoke() ?? "";
        HttpClient? owned = null;
        var http = httpClientOverride ?? (owned = OfloHttpClients.CreateLanClient(
            timeout: Timeout.InfiniteTimeSpan,
            connectTimeout: TimeSpan.FromSeconds(3)));

        int backoffMs = 500;
        int attempts = 0;
        try
        {
            while (!ct.IsCancellationRequested)
            {
                if (maxReconnectsForTest > 0 && attempts >= maxReconnectsForTest)
                    break;
                attempts++;
                try
                {
                    using var req = new HttpRequestMessage(HttpMethod.Get, $"{cleanBase}/oflo/events");
                    req.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("text/event-stream"));
                    if (!string.IsNullOrWhiteSpace(bearerToken))
                        req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", bearerToken.Trim());
                    string curLastId = !string.IsNullOrWhiteSpace(lastId) ? lastId : (lastEventIdGetter?.Invoke() ?? "");
                    if (!string.IsNullOrWhiteSpace(curLastId))
                        req.Headers.TryAddWithoutValidation("Last-Event-ID", curLastId);

                    using var resp = await http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
                    if (!resp.IsSuccessStatusCode)
                    {
                        await Task.Delay(backoffMs, ct).ConfigureAwait(false);
                        backoffMs = Math.Min(10_000, backoffMs * 2);
                        continue;
                    }

                    backoffMs = 500;
                    await using var stream = await resp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
                    using var reader = new StreamReader(stream, Encoding.UTF8);

                    string eventId = "";
                    string eventType = "message";
                    var dataLines = new List<string>();

                    string? line;
                    while (!ct.IsCancellationRequested && (line = await reader.ReadLineAsync().WaitAsync(ct).ConfigureAwait(false)) != null)
                    {
                        if (line.Length == 0)
                        {
                            if (dataLines.Count > 0)
                            {
                                string payload = string.Join("\n", dataLines);
                                var parsed = ParseControlSseFrame(eventId, eventType, payload);
                                if (!string.IsNullOrWhiteSpace(parsed.EventId))
                                {
                                    lastId = parsed.EventId;
                                    lastEventIdSetter?.Invoke(lastId);
                                }
                                onEvent(parsed);
                            }
                            eventId = "";
                            eventType = "message";
                            dataLines.Clear();
                            continue;
                        }

                        if (line.StartsWith(":", StringComparison.Ordinal))
                            continue;
                        if (line.StartsWith("id:", StringComparison.OrdinalIgnoreCase))
                            eventId = line[3..].Trim();
                        else if (line.StartsWith("event:", StringComparison.OrdinalIgnoreCase))
                            eventType = line[6..].Trim();
                        else if (line.StartsWith("data:", StringComparison.OrdinalIgnoreCase))
                            dataLines.Add(line[5..].TrimStart());
                    }

                    if (dataLines.Count > 0)
                    {
                        string payload = string.Join("\n", dataLines);
                        var parsed = ParseControlSseFrame(eventId, eventType, payload);
                        if (!string.IsNullOrWhiteSpace(parsed.EventId))
                        {
                            lastId = parsed.EventId;
                            lastEventIdSetter?.Invoke(lastId);
                        }
                        onEvent(parsed);
                    }
                }
                catch (OperationCanceledException) when (ct.IsCancellationRequested)
                {
                    break;
                }
                catch
                {
                    // Exponential backoff reconnect with Last-Event-ID preserved
                }

                if (maxReconnectsForTest > 0 && attempts >= maxReconnectsForTest)
                    break;
                try { await Task.Delay(backoffMs, ct).ConfigureAwait(false); }
                catch (OperationCanceledException) { break; }
                backoffMs = Math.Min(10_000, backoffMs * 2);
            }
        }
        finally
        {
            owned?.Dispose();
        }
    }

    public static ControlPlaneSseEvent ParseControlSseFrame(string eventId, string eventType, string data)
    {
        ControlPlaneSnapshot? snap = null;
        HfDownloadProgress? download = null;
        ulong stateVer = 0;
        ulong catalogVer = 0;
        InferenceReadiness? readinessDelta = null;
        string? readinessDetailDelta = null;
        List<UnifiedModelEntry>? modelsDelta = null;
        ConnectivityRole? roleDelta = null;
        string? activeModelDelta = null;

        string normType = (eventType ?? "").Trim().Replace("-", "_").ToLowerInvariant();
        if (!string.IsNullOrWhiteSpace(data))
        {
            try
            {
                using var doc = JsonDocument.Parse(data.TrimStart('\uFEFF'));
                var root = doc.RootElement;
                if (root.ValueKind == JsonValueKind.Object)
                {
                    string embeddedEvent = root.TryGetProperty("event", out var evEl) && evEl.ValueKind == JsonValueKind.String
                        ? (evEl.GetString() ?? "").Trim().Replace("-", "_").ToLowerInvariant()
                        : "";
                    string effectiveKind = !string.IsNullOrEmpty(embeddedEvent) ? embeddedEvent : normType;

                    bool isFullSnapshot = root.TryGetProperty("snapshot", out var snapObj) && snapObj.ValueKind == JsonValueKind.Object
                        || effectiveKind is "snapshot" or "" or "message"
                        || (root.TryGetProperty("controlOnline", out _) || root.TryGetProperty("control_online", out _)
                            || root.TryGetProperty("ownsLocalInference", out _) || root.TryGetProperty("owns_local_inference", out _));

                    if (isFullSnapshot
                        && !effectiveKind.Contains("download", StringComparison.Ordinal)
                        && !effectiveKind.Contains("readiness", StringComparison.Ordinal)
                        && !effectiveKind.Contains("catalog", StringComparison.Ordinal)
                        && !effectiveKind.Contains("config", StringComparison.Ordinal)
                        && !effectiveKind.Contains("peer", StringComparison.Ordinal))
                    {
                        snap = ControlPlaneSnapshot.ParseFlexibleJson(data);
                        if (snap != null)
                        {
                            stateVer = snap.StateVersion;
                            catalogVer = snap.CatalogVersion;
                        }
                    }

                    if (stateVer == 0 && (root.TryGetProperty("stateVersion", out var sv) || root.TryGetProperty("state_version", out sv)) && sv.TryGetUInt64(out ulong svVal))
                        stateVer = svVal;
                    if (catalogVer == 0 && (root.TryGetProperty("catalogVersion", out var cv) || root.TryGetProperty("catalog_version", out cv)) && cv.TryGetUInt64(out ulong cvVal))
                        catalogVer = cvVal;

                    if (root.TryGetProperty("download", out var dlEl) && dlEl.ValueKind == JsonValueKind.Object)
                        download = ControlPlaneSnapshot.ParseSingleDownload(dlEl);
                    else if (effectiveKind.Contains("download", StringComparison.Ordinal))
                        download = ControlPlaneSnapshot.ParseSingleDownload(root);

                    if (effectiveKind.Contains("catalog", StringComparison.Ordinal))
                    {
                        var parsedModels = ControlPlaneSnapshot.ParseModels(root);
                        if (parsedModels.Count > 0 || root.TryGetProperty("models", out _))
                            modelsDelta = parsedModels;
                    }

                    if (effectiveKind.Contains("readiness", StringComparison.Ordinal))
                    {
                        readinessDelta = ControlPlaneSnapshot.ReadReadiness(root);
                        if ((root.TryGetProperty("readinessDetail", out var rdEl) || root.TryGetProperty("readiness_detail", out rdEl))
                            && rdEl.ValueKind == JsonValueKind.String)
                            readinessDetailDelta = rdEl.GetString();
                    }

                    if (effectiveKind.Contains("config", StringComparison.Ordinal))
                    {
                        if ((root.TryGetProperty("connectivityRole", out var crEl) || root.TryGetProperty("connectivity_role", out crEl))
                            && crEl.ValueKind == JsonValueKind.String
                            && ControlPlaneRoleExtensions.TryParse(crEl.GetString(), out var parsedRole))
                        {
                            roleDelta = parsedRole;
                        }
                        if ((root.TryGetProperty("activeModelId", out var amEl) || root.TryGetProperty("active_model_id", out amEl))
                            && amEl.ValueKind == JsonValueKind.String)
                        {
                            activeModelDelta = amEl.GetString();
                        }
                    }
                }
            }
            catch { }
        }

        string effectiveId = !string.IsNullOrWhiteSpace(eventId)
            ? eventId
            : (stateVer > 0 ? stateVer.ToString(System.Globalization.CultureInfo.InvariantCulture) : "");

        return new ControlPlaneSseEvent(
            EventId: effectiveId,
            EventType: string.IsNullOrWhiteSpace(eventType) ? "snapshot" : eventType,
            StateVersion: stateVer,
            CatalogVersion: catalogVer,
            Snapshot: snap,
            Download: download,
            RawData: data ?? "",
            ReadinessDelta: readinessDelta,
            ReadinessDetailDelta: readinessDetailDelta,
            ModelsDelta: modelsDelta,
            RoleDelta: roleDelta,
            ActiveModelIdDelta: activeModelDelta);
    }

    private Task<OfloApiResult<T>> SendControlOrRemoteJsonAsync<T>(
        HttpMethod method,
        string route,
        object? bodyObj,
        string? hostIpOverride,
        int? monitorPortOverride,
        string? bearerTokenOverride,
        TimeSpan timeout,
        CancellationToken ct)
    {
        if (string.IsNullOrWhiteSpace(hostIpOverride) && _configStore != null)
        {
            var cfg = _configStore.Load();
            var role = ControlPlaneRoleExtensions.FromOfloConfig(cfg);
            if (role.OwnsLocalInference())
            {
                int daemonPort = cfg.Cluster?.CoordinatorPort is >= 1024 and <= 65535
                    ? cfg.Cluster.CoordinatorPort
                    : ClusterConfigDto.DefaultCoordinatorPort;
                string localToken = !string.IsNullOrWhiteSpace(bearerTokenOverride)
                    ? bearerTokenOverride.Trim()
                    : _configStore.EnsureHostAuthToken();
                return SendJsonCoreAsync<T>(
                    method,
                    route,
                    bodyObj,
                    includeBearer: true,
                    hostIpOverride: "127.0.0.1",
                    monitorPortOverride: monitorPortOverride ?? daemonPort,
                    bearerTokenOverride: localToken,
                    allowEthernetDirectLinkLocal: true,
                    timeout: timeout,
                    ct: ct);
            }
        }

        return SendJsonAsync<T>(
            method,
            route,
            bodyObj,
            includeBearer: true,
            hostIpOverride: hostIpOverride,
            monitorPortOverride: monitorPortOverride,
            bearerTokenOverride: bearerTokenOverride,
            timeout: timeout,
            ct: ct);
    }

    public Task<OfloApiResult<EngineApplyResult>> ApplyModelAsync(
        OfloApplyModelRequest request,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendJsonAsync<EngineApplyResult>(
            HttpMethod.Post,
            "/oflo/model",
            bodyObj: request,
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: EngineApplyTimeout,
            ct: ct);
    }

    public Task<OfloApiResult<EngineApplyResult>> ApplyModelAsync(
        string tag,
        SlotAllocationMode? slotMode = null,
        int? manualSlots = null,
        string? kvCacheType = null,
        bool restartEngine = true,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default,
        ContextWindowMode? contextMode = null,
        int? manualContextTokens = null,
        string? strataMode = null)
    {
        var req = new OfloApplyModelRequest(tag, slotMode, manualSlots, kvCacheType, restartEngine, contextMode, manualContextTokens, strataMode);
        return ApplyModelAsync(req, hostIp, monitorPort, bearerToken, ct);
    }

    public Task<OfloApiResult<EngineApplyResult>> ApplySlotsAsync(
        OfloApplySlotsRequest request,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendJsonAsync<EngineApplyResult>(
            HttpMethod.Post,
            "/oflo/slots",
            bodyObj: request,
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: EngineApplyTimeout,
            ct: ct);
    }

    public Task<OfloApiResult<EngineApplyResult>> ApplySlotsAsync(
        SlotAllocationMode mode,
        int? manualCount = null,
        string? kvCacheType = null,
        bool restartEngine = true,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default,
        ContextWindowMode? contextMode = null,
        int? manualContextTokens = null,
        string? strataMode = null)
    {
        var req = new OfloApplySlotsRequest(mode, manualCount, kvCacheType, restartEngine, contextMode, manualContextTokens, strataMode);
        return ApplySlotsAsync(req, hostIp, monitorPort, bearerToken, ct);
    }

    public Task<OfloApiResult<TrainingAdvisorRecommendation>> GetTrainingAdvisorAsync(
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendJsonAsync<TrainingAdvisorRecommendation>(
            HttpMethod.Get,
            "/oflo/training/advisor",
            bodyObj: null,
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: DefaultRequestTimeout,
            ct: ct);
    }

    public Task<OfloApiResult<OfloTrainingConfigResponse>> ApplyTrainingConfigAsync(
        TrainingSelectionConfig trainingConfig,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendJsonAsync<OfloTrainingConfigResponse>(
            HttpMethod.Post,
            "/oflo/training/config",
            bodyObj: trainingConfig,
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: DefaultRequestTimeout,
            ct: ct);
    }

    public async Task<OfloConfig?> ApplyClusterTrainingConfigAsync(
        ClusterTrainingConfigDto training,
        CancellationToken ct = default)
    {
        return await ApplyClusterTrainingConfigAsync(training, hostIp: null, monitorPort: null, bearerToken: null, ct).ConfigureAwait(false);
    }

    public async Task<OfloConfig?> ApplyClusterTrainingConfigAsync(
        ClusterTrainingConfigDto training,
        string? hostIp,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        var res = await SendJsonAsync<OfloTrainingConfigResponse>(
            HttpMethod.Post,
            "/oflo/cluster/training/config",
            bodyObj: training ?? ClusterTrainingConfigDto.Default,
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: DefaultRequestTimeout,
            ct: ct).ConfigureAwait(false);

        return res.Ok && res.Data?.Ok == true ? res.Data.Config : null;
    }

    public async Task<OfloApiResult<RoutingPolicyConfig>> GetRoutingConfigAsync(
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        var rawRes = await SendJsonAsync<JsonElement>(
            HttpMethod.Get,
            "/oflo/routing",
            bodyObj: null,
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: DefaultRequestTimeout,
            ct: ct);

        if (!rawRes.Ok)
            return OfloApiResult<RoutingPolicyConfig>.Fail(rawRes.StatusCode, rawRes.Error);

        try
        {
            var root = rawRes.Data;
            if (root.ValueKind == JsonValueKind.Object && root.TryGetProperty("routing", out var nested) && nested.ValueKind == JsonValueKind.Object)
            {
                var unwrapped = JsonSerializer.Deserialize<RoutingPolicyConfig>(nested.GetRawText(), JsonOpts);
                if (unwrapped != null)
                    return OfloApiResult<RoutingPolicyConfig>.Success(unwrapped, rawRes.StatusCode);
            }

            var direct = JsonSerializer.Deserialize<RoutingPolicyConfig>(root.GetRawText(), JsonOpts);
            if (direct != null)
                return OfloApiResult<RoutingPolicyConfig>.Success(direct, rawRes.StatusCode);
        }
        catch (Exception ex)
        {
            return OfloApiResult<RoutingPolicyConfig>.Fail(rawRes.StatusCode, $"Failed to parse routing policy: {ex.Message}");
        }

        return OfloApiResult<RoutingPolicyConfig>.Fail(rawRes.StatusCode, "Failed to deserialize Host routing policy.");
    }

    public async Task<OfloApiResult<OfloRoutingConfigResponse>> SetRoutingModeAsync(
        RoutingPolicyConfig routingPolicy,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        var payload = routingPolicy ?? new RoutingPolicyConfig();
        var rawRes = await SendJsonAsync<JsonElement>(
            HttpMethod.Post,
            "/oflo/routing",
            bodyObj: payload,
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: DefaultRequestTimeout,
            ct: ct);

        if (!rawRes.Ok)
            return OfloApiResult<OfloRoutingConfigResponse>.Fail(rawRes.StatusCode, rawRes.Error);

        try
        {
            var root = rawRes.Data;
            if (root.ValueKind == JsonValueKind.Object && root.TryGetProperty("routing", out var nested) && nested.ValueKind == JsonValueKind.Object)
            {
                var resp = JsonSerializer.Deserialize<OfloRoutingConfigResponse>(root.GetRawText(), JsonOpts);
                if (resp != null)
                    return OfloApiResult<OfloRoutingConfigResponse>.Success(resp, rawRes.StatusCode);
            }

            if (root.ValueKind == JsonValueKind.Object && root.TryGetProperty("mode", out _))
            {
                var bare = JsonSerializer.Deserialize<RoutingPolicyConfig>(root.GetRawText(), JsonOpts) ?? payload;
                return OfloApiResult<OfloRoutingConfigResponse>.Success(
                    new OfloRoutingConfigResponse(true, $"Routing policy updated ({bare.Mode}).", bare, null),
                    rawRes.StatusCode);
            }
        }
        catch (Exception ex)
        {
            return OfloApiResult<OfloRoutingConfigResponse>.Fail(rawRes.StatusCode, $"Failed to parse routing response: {ex.Message}");
        }

        return OfloApiResult<OfloRoutingConfigResponse>.Fail(
            rawRes.StatusCode,
            "Failed to parse routing update response.");
    }

    public Task<OfloApiResult<ServerModeSnapshot>> GetServerModeStatusAsync(
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendJsonAsync<ServerModeSnapshot>(
            HttpMethod.Get,
            "/server-mode/status",
            bodyObj: null,
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: DefaultRequestTimeout,
            ct: ct);
    }

    public Task<OfloApiResult<ServerModeOperationResult>> ApplyServerModeAsync(
        ServerModeLevel level,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        var action = ServerModeController.ToLevelAction(level);
        return SendJsonAsync<ServerModeOperationResult>(
            HttpMethod.Post,
            "/server-mode/apply",
            bodyObj: new ServerModeActionRequest
            {
                Action = action.ToString(),
                Level = ServerModeConfig.ToLevelString(level)
            },
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: TimeSpan.FromSeconds(95),
            ct: ct);
    }

    public Task<OfloApiResult<ServerModeOperationResult>> ApplyServerModeAsync(
        ServerModeProfile profile = ServerModeProfile.Safe,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default,
        string? level = null)
    {
        ServerModeActionKind action;
        string? reqLevel = null;
        if (!string.IsNullOrWhiteSpace(level))
        {
            reqLevel = ServerModeConfig.NormalizeLevel(level);
            action = ServerModeController.ToLevelAction(ServerModeConfig.ParseLevel(reqLevel));
        }
        else
        {
            action = profile == ServerModeProfile.DedicatedAI
                ? ServerModeActionKind.ApplyDedicatedAI
                : ServerModeActionKind.ApplySafe;
        }
        return SendJsonAsync<ServerModeOperationResult>(
            HttpMethod.Post,
            "/server-mode/apply",
            bodyObj: new ServerModeActionRequest
            {
                Action = action.ToString(),
                Profile = profile.ToString(),
                Level = reqLevel
            },
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: TimeSpan.FromSeconds(95),
            ct: ct);
    }

    public Task<OfloApiResult<ServerModeOperationResult>> RestoreServerModeAsync(
        bool revertBootTier = false,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        var action = revertBootTier ? ServerModeActionKind.RestoreFull : ServerModeActionKind.RestoreLive;
        return SendJsonAsync<ServerModeOperationResult>(
            HttpMethod.Post,
            "/server-mode/restore",
            bodyObj: new ServerModeActionRequest { Action = action.ToString(), RevertBootTier = revertBootTier },
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: TimeSpan.FromSeconds(95),
            ct: ct);
    }

    // ── LAN Cluster Control Plane (/oflo/cluster/* -> :11435 -> 127.0.0.1:11438) ──

    private bool ResolveClusterEthernetDirectAllowed()
    {
        if (_configStore == null) return true;
        var cfg = _configStore.Load();
        return LanDiscoveryService.ResolveLinkPolicy(cfg).AllowWiredLinkLocal;
    }

    public Task<OfloApiResult<ClusterStatusSnapshot>> GetClusterStatusAsync(
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendClusterJsonAsync<ClusterStatusSnapshot>(
            HttpMethod.Get,
            "/oflo/cluster/status",
            bodyObj: null,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: DefaultRequestTimeout,
            ct: ct);
    }

    public Task<OfloApiResult<ClusterPeerDto>> GetClusterProfileAsync(
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendClusterJsonAsync<ClusterPeerDto>(
            HttpMethod.Get,
            "/oflo/cluster/profile",
            bodyObj: null,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: TimeSpan.FromSeconds(15),
            ct: ct);
    }

    public Task<OfloApiResult<PlacementPlanDto>> ComputeClusterPlanAsync(
        object? request = null,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendClusterJsonAsync<PlacementPlanDto>(
            HttpMethod.Post,
            "/oflo/cluster/plan",
            bodyObj: request ?? new { },
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: TimeSpan.FromSeconds(15),
            ct: ct);
    }

    public Task<OfloApiResult<ClusterActionResponse>> StartClusterAsync(
        object? request = null,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendClusterJsonAsync<ClusterActionResponse>(
            HttpMethod.Post,
            "/oflo/cluster/start",
            bodyObj: request ?? new { },
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: EngineApplyTimeout,
            ct: ct);
    }

    public Task<OfloApiResult<ClusterActionResponse>> StopClusterAsync(
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendClusterJsonAsync<ClusterActionResponse>(
            HttpMethod.Post,
            "/oflo/cluster/stop",
            bodyObj: new { },
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: TimeSpan.FromSeconds(30),
            ct: ct);
    }

    public Task<OfloApiResult<ClusterActionResponse>> RebalanceClusterAsync(
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendClusterJsonAsync<ClusterActionResponse>(
            HttpMethod.Post,
            "/oflo/cluster/rebalance",
            bodyObj: new { },
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: EngineApplyTimeout,
            ct: ct);
    }

    public Task<OfloApiResult<ClusterActionResponse>> UpdateClusterPeerRoleAsync(
        ClusterRoleUpdateRequest request,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendClusterJsonAsync<ClusterActionResponse>(
            HttpMethod.Post,
            "/oflo/cluster/role",
            bodyObj: request,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: TimeSpan.FromSeconds(15),
            ct: ct);
    }

    public Task<OfloApiResult<HostContributionAckDto>> ReportHostContributionAsync(
        HostContributionReportDto report,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        if (report == null) throw new ArgumentNullException(nameof(report));
        if (string.IsNullOrWhiteSpace(hostIp) && _configStore != null)
        {
            var cfg = _configStore.Load();
            if (OfloConfigStore.IsClusterConsumerHost(cfg) && cfg.LanHost == null)
            {
                return Task.FromResult(OfloApiResult<HostContributionAckDto>.Fail(
                    400,
                    "Cluster Host is not paired with a Main Server PC."));
            }
        }
        return SendClusterJsonAsync<HostContributionAckDto>(
            HttpMethod.Post,
            "/oflo/cluster/peers/contribute",
            bodyObj: report,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: DefaultRequestTimeout,
            ct: ct);
    }

    // ── Multi-GPU Cluster Training Control Plane (/oflo/cluster/train/*) ──

    public Task<OfloApiResult<ClusterTrainingStatusSnapshot>> GetClusterTrainingStatusAsync(
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendClusterJsonAsync<ClusterTrainingStatusSnapshot>(
            HttpMethod.Get,
            "/oflo/cluster/train/status",
            bodyObj: null,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: DefaultRequestTimeout,
            ct: ct);
    }

    public Task<OfloApiResult<ClusterTrainingPlanResponse>> ComputeClusterTrainingPlanAsync(
        ClusterTrainingPlanRequest? request = null,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendClusterJsonAsync<ClusterTrainingPlanResponse>(
            HttpMethod.Post,
            "/oflo/cluster/train/plan",
            bodyObj: request ?? new ClusterTrainingPlanRequest(),
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: TimeSpan.FromSeconds(15),
            ct: ct);
    }

    public Task<OfloApiResult<ClusterTrainingActionResponse>> StartClusterTrainingAsync(
        ClusterTrainingPlanRequest? request = null,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendClusterJsonAsync<ClusterTrainingActionResponse>(
            HttpMethod.Post,
            "/oflo/cluster/train/start",
            bodyObj: request ?? new ClusterTrainingPlanRequest(),
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: EngineApplyTimeout,
            ct: ct);
    }

    public static ClusterTrainingPlanRequest BuildClusterTrainingPlanRequest(
        OfloConfig? cfg,
        bool hasPairedPeers = false,
        bool? freshSessionOverride = null,
        string? parallelismModeOverride = null,
        string? trainerBackendOverride = null,
        bool? containerEngineOverride = null,
        bool? requireClusterOverride = null,
        int? totalRounds = null)
    {
        var cluster = cfg?.Cluster ?? ClusterConfigDto.Default;
        var trainCfg = cluster.Training ?? ClusterTrainingConfigDto.Default;
        var tr = cfg?.Training ?? TrainingSelectionConfig.Default;

        string baseModel = !string.IsNullOrWhiteSpace(tr.BaseModelTag)
            ? tr.BaseModelTag.Trim()
            : (!string.IsNullOrWhiteSpace(cfg?.ActiveModel?.Tag) ? cfg!.ActiveModel.Tag.Trim() : "");
        string method = tr.Method switch
        {
            TrainingMethod.Grpo => "grpo",
            TrainingMethod.Dpo => "dpo",
            _ => "sft"
        };
        var effParallelism = !string.IsNullOrWhiteSpace(parallelismModeOverride)
            ? ClusterEnumExtensions.ParseParallelismMode(parallelismModeOverride)
            : trainCfg.ParallelismMode;
        string parallelismWire = effParallelism switch
        {
            ClusterParallelismMode.DataParallel => "data_parallel",
            ClusterParallelismMode.PipelineModelParallel => "pipeline_model_parallel",
            ClusterParallelismMode.Hybrid => "hybrid",
            _ => "auto"
        };
        bool effectiveContainer = containerEngineOverride ?? trainCfg.ContainerEngine;
        string effectiveBackend = ClusterTrainerBackendCatalog.Normalize(
            !string.IsNullOrWhiteSpace(trainerBackendOverride) ? trainerBackendOverride : trainCfg.TrainerBackend);
        bool effectiveRequireCluster = requireClusterOverride ?? trainCfg.EffectiveRequireCluster(hasPairedPeers);
        bool effectiveAllowDegraded = !effectiveRequireCluster && (trainCfg.AllowDegradedSolo == true || !hasPairedPeers);
        bool effectiveFresh = freshSessionOverride ?? trainCfg.FreshSession;

        return new ClusterTrainingPlanRequest
        {
            BaseModel = string.IsNullOrWhiteSpace(baseModel) ? null : baseModel,
            Method = method,
            SyncStrategy = trainCfg.SyncStrategy,
            ParallelismMode = parallelismWire,
            ContainerEngine = effectiveContainer,
            TrainerBackend = effectiveBackend,
            RequireCluster = effectiveRequireCluster,
            FreshSession = effectiveFresh,
            AllowDegraded = effectiveAllowDegraded,
            SyncEverySteps = Math.Clamp(trainCfg.SyncEverySteps > 0 ? trainCfg.SyncEverySteps : 8, 1, 256),
            TotalRounds = totalRounds,
            IncludeContributingHost = trainCfg.IncludeContributingHost
        };
    }

    public Task<OfloApiResult<ClusterTrainingActionResponse>> StopClusterTrainingAsync(
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
        => StopClusterTrainingAsync(force: false, hostIp, monitorPort, bearerToken, ct);

    public Task<OfloApiResult<ClusterTrainingActionResponse>> StopClusterTrainingAsync(
        bool force,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendClusterJsonAsync<ClusterTrainingActionResponse>(
            HttpMethod.Post,
            "/oflo/cluster/train/stop",
            bodyObj: new { force },
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: TimeSpan.FromSeconds(30),
            ct: ct);
    }

    private Task<OfloApiResult<T>> SendClusterJsonAsync<T>(
        HttpMethod method,
        string route,
        object? bodyObj,
        string? hostIpOverride,
        int? monitorPortOverride,
        string? bearerTokenOverride,
        TimeSpan timeout,
        CancellationToken ct)
    {
        string effectiveHost = hostIpOverride ?? "";
        int effectivePort = monitorPortOverride ?? 0;
        if (string.IsNullOrWhiteSpace(effectiveHost) && _configStore != null)
        {
            var cfg = _configStore.Load();
            if (OfloConfigStore.IsClusterServer(cfg))
            {
                effectiveHost = "127.0.0.1";
                if (effectivePort <= 0)
                    effectivePort = cfg.Cluster?.CoordinatorPort is >= 1024 and <= 65535
                        ? cfg.Cluster.CoordinatorPort
                        : ClusterConfigDto.DefaultCoordinatorPort;
            }
            else if (cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip))
            {
                string? activeFailoverIp = App.Instance?.StatsPoller?.ActiveServerHost;
                effectiveHost = !string.IsNullOrWhiteSpace(activeFailoverIp)
                    ? activeFailoverIp.Trim()
                    : cfg.LanHost.Ip;
                if (effectivePort <= 0) effectivePort = cfg.LanHost.MonitorPort;
            }
            else
            {
                effectiveHost = "127.0.0.1";
                if (effectivePort <= 0) effectivePort = ClusterConfigDto.DefaultCoordinatorPort;
            }
        }
        else if (string.IsNullOrWhiteSpace(effectiveHost))
        {
            effectiveHost = "127.0.0.1";
            if (effectivePort <= 0) effectivePort = ClusterConfigDto.DefaultCoordinatorPort;
        }

        string? effectiveBearer = bearerTokenOverride;
        if (string.IsNullOrWhiteSpace(effectiveBearer)
            && _configStore != null
            && IPAddress.TryParse(effectiveHost, out var clusterTargetIp)
            && LanAddressPolicy.IsLoopback(clusterTargetIp))
        {
            // Local cluster daemon (:11438) ALWAYS requires this PC's own HostAuthToken
            // (never a stale remote PairedHostToken and never an empty header).
            effectiveBearer = _configStore.EnsureHostAuthToken();
        }

        return SendJsonCoreAsync<T>(
            method,
            route,
            bodyObj,
            includeBearer: true,
            hostIpOverride: effectiveHost,
            monitorPortOverride: effectivePort,
            bearerTokenOverride: effectiveBearer,
            allowEthernetDirectLinkLocal: ResolveClusterEthernetDirectAllowed(),
            timeout: timeout,
            ct: ct);
    }

    private Task<OfloApiResult<T>> SendJsonAsync<T>(
        HttpMethod method,
        string route,
        object? bodyObj,
        bool includeBearer,
        string? hostIpOverride,
        int? monitorPortOverride,
        string? bearerTokenOverride,
        TimeSpan timeout,
        CancellationToken ct)
    {
        return SendJsonCoreAsync<T>(
            method,
            route,
            bodyObj,
            includeBearer,
            hostIpOverride,
            monitorPortOverride,
            bearerTokenOverride,
            allowEthernetDirectLinkLocal: ShouldAllowClusterWiredLinkLocalForRemoteCalls(),
            timeout: timeout,
            ct: ct);
    }

    private async Task<OfloApiResult<T>> SendJsonCoreAsync<T>(
        HttpMethod method,
        string route,
        object? bodyObj,
        bool includeBearer,
        string? hostIpOverride,
        int? monitorPortOverride,
        string? bearerTokenOverride,
        bool allowEthernetDirectLinkLocal,
        TimeSpan timeout,
        CancellationToken ct)
    {
        if (!TryResolveTarget(
                hostIpOverride,
                monitorPortOverride,
                bearerTokenOverride,
                allowEthernetDirectLinkLocal,
                out var baseUri,
                out _,
                out _,
                out var token,
                out var policyError))
        {
            return OfloApiResult<T>.Fail(403, policyError);
        }

        using var req = new HttpRequestMessage(method, new Uri(baseUri!, route));
        if (includeBearer && !string.IsNullOrWhiteSpace(token))
        {
            req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
        }
        if (bodyObj != null)
        {
            string json = JsonSerializer.Serialize(bodyObj, JsonOpts);
            req.Content = new StringContent(json, Encoding.UTF8, "application/json");
        }

        using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        timeoutCts.CancelAfter(timeout);

        try
        {
            using var resp = await _http.SendAsync(req, timeoutCts.Token);
            int statusCode = (int)resp.StatusCode;
            string rawBody = await resp.Content.ReadAsStringAsync(timeoutCts.Token);

            if (!resp.IsSuccessStatusCode)
            {
                string errMsg = ExtractErrorMessage(rawBody, $"HTTP {statusCode} ({resp.ReasonPhrase})");
                return OfloApiResult<T>.Fail(statusCode, errMsg);
            }

            if (string.IsNullOrWhiteSpace(rawBody))
            {
                return OfloApiResult<T>.Fail(statusCode, "Empty response body from Host.");
            }

            var data = JsonSerializer.Deserialize<T>(rawBody, JsonOpts);
            if (data == null)
            {
                return OfloApiResult<T>.Fail(statusCode, "Failed to deserialize Host response.");
            }

            return OfloApiResult<T>.Success(data, statusCode);
        }
        catch (OperationCanceledException) when (!ct.IsCancellationRequested)
        {
            return OfloApiResult<T>.Fail(408, $"Request to {baseUri}{route} timed out.");
        }
        catch (Exception ex)
        {
            return OfloApiResult<T>.Fail(0, ex.Message);
        }
    }

    public Task<OfloApiResult<OfloUpdateStatusResponse>> GetServerUpdateStatusAsync(
        string? hostIpOverride = null,
        int? monitorPortOverride = null,
        string? bearerTokenOverride = null,
        bool? allowEthernetDirectLinkLocal = null,
        CancellationToken ct = default)
    {
        return SendJsonCoreAsync<OfloUpdateStatusResponse>(
            HttpMethod.Get,
            "/oflo/update/status",
            bodyObj: null,
            includeBearer: true,
            hostIpOverride,
            monitorPortOverride,
            bearerTokenOverride,
            allowEthernetDirectLinkLocal ?? ShouldAllowClusterWiredLinkLocalForRemoteCalls(),
            DefaultRequestTimeout,
            ct);
    }

    public Task<OfloApiResult<OfloUpdateApplyResponse>> TriggerServerUpdateCheckAsync(
        bool force = true,
        string? hostIpOverride = null,
        int? monitorPortOverride = null,
        string? bearerTokenOverride = null,
        bool? allowEthernetDirectLinkLocal = null,
        CancellationToken ct = default)
    {
        return SendJsonCoreAsync<OfloUpdateApplyResponse>(
            HttpMethod.Post,
            "/oflo/update/trigger",
            bodyObj: new { force },
            includeBearer: true,
            hostIpOverride,
            monitorPortOverride,
            bearerTokenOverride,
            allowEthernetDirectLinkLocal ?? ShouldAllowClusterWiredLinkLocalForRemoteCalls(),
            TimeSpan.FromSeconds(60),
            ct);
    }

    public async Task<OfloApiResult<OfloUpdateApplyResponse>> PushUpdateArchiveAsync(
        string zipPath,
        string targetVersion,
        string sha256Hex,
        bool force = false,
        string? hostIpOverride = null,
        int? monitorPortOverride = null,
        string? bearerTokenOverride = null,
        bool? allowEthernetDirectLinkLocal = null,
        string? exeSha256Hex = null,
        CancellationToken ct = default)
    {
        if (string.IsNullOrWhiteSpace(zipPath) || !File.Exists(zipPath))
            return OfloApiResult<OfloUpdateApplyResponse>.Fail(400, "Update archive file does not exist.");

        if (!TryResolveTarget(
                hostIpOverride,
                monitorPortOverride,
                bearerTokenOverride,
                allowEthernetDirectLinkLocal ?? ShouldAllowClusterWiredLinkLocalForRemoteCalls(),
                out var baseUri,
                out _,
                out _,
                out var token,
                out var policyError))
        {
            return OfloApiResult<OfloUpdateApplyResponse>.Fail(403, policyError);
        }

        if (string.IsNullOrWhiteSpace(token))
            return OfloApiResult<OfloUpdateApplyResponse>.Fail(401, "Paired Server PC bearer token is missing.");

        var fi = new FileInfo(zipPath);
        if (fi.Length <= 0)
            return OfloApiResult<OfloUpdateApplyResponse>.Fail(400, "Update archive file is empty.");

        using var fileStream = new FileStream(zipPath, FileMode.Open, FileAccess.Read, FileShare.Read, 81920, useAsync: true);
        using var content = new StreamContent(fileStream, 81920);
        content.Headers.ContentType = new MediaTypeHeaderValue("application/zip");
        content.Headers.ContentLength = fi.Length;

        using var req = new HttpRequestMessage(HttpMethod.Post, new Uri(baseUri!, "/oflo/update/push"))
        {
            Content = content
        };
        req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
        req.Headers.TryAddWithoutValidation("X-Oflo-Update-Version", targetVersion ?? "");
        if (!string.IsNullOrWhiteSpace(sha256Hex))
            req.Headers.TryAddWithoutValidation("X-Oflo-Update-Sha256", sha256Hex.Trim());
        if (!string.IsNullOrWhiteSpace(exeSha256Hex))
            req.Headers.TryAddWithoutValidation("X-Oflo-Update-Exe-Sha256", exeSha256Hex.Trim());
        req.Headers.TryAddWithoutValidation("X-Oflo-Update-Force", force ? "1" : "0");

        using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        timeoutCts.CancelAfter(UpdatePushTimeout);

        try
        {
            using var resp = await _http.SendAsync(req, timeoutCts.Token);
            int statusCode = (int)resp.StatusCode;
            string rawBody = await resp.Content.ReadAsStringAsync(timeoutCts.Token);

            if (!resp.IsSuccessStatusCode)
            {
                string errMsg = ExtractErrorMessage(rawBody, $"HTTP {statusCode} ({resp.ReasonPhrase})");
                return OfloApiResult<OfloUpdateApplyResponse>.Fail(statusCode, errMsg);
            }

            if (string.IsNullOrWhiteSpace(rawBody))
                return OfloApiResult<OfloUpdateApplyResponse>.Fail(statusCode, "Empty response body from Server PC.");

            var data = JsonSerializer.Deserialize<OfloUpdateApplyResponse>(rawBody, JsonOpts);
            if (data == null)
                return OfloApiResult<OfloUpdateApplyResponse>.Fail(statusCode, "Failed to deserialize Server PC update response.");

            return OfloApiResult<OfloUpdateApplyResponse>.Success(data, statusCode);
        }
        catch (OperationCanceledException) when (!ct.IsCancellationRequested)
        {
            return OfloApiResult<OfloUpdateApplyResponse>.Fail(408, $"Update push to {baseUri}/oflo/update/push timed out.");
        }
        catch (Exception ex)
        {
            return OfloApiResult<OfloUpdateApplyResponse>.Fail(0, ex.Message);
        }
    }

    public Task<OfloApiResult<OfloNodeUpdateStatusResponse>> GetNodeUpdateStatusAsync(
        string peerIp,
        int clusterPort = 11438,
        string? bearerTokenOverride = null,
        CancellationToken ct = default)
    {
        return SendJsonCoreAsync<OfloNodeUpdateStatusResponse>(
            HttpMethod.Get,
            "/oflo/node/update/status",
            bodyObj: null,
            includeBearer: true,
            hostIpOverride: peerIp,
            monitorPortOverride: clusterPort > 0 ? clusterPort : 11438,
            bearerTokenOverride: bearerTokenOverride,
            allowEthernetDirectLinkLocal: true,
            timeout: DefaultRequestTimeout,
            ct: ct);
    }

    public async Task<OfloApiResult<OfloUpdateApplyResponse>> PushNodeUpdateArchiveAsync(
        string zipPath,
        string targetVersion,
        string sha256Hex,
        string peerIp,
        int clusterPort = 11438,
        bool force = false,
        string? bearerTokenOverride = null,
        CancellationToken ct = default)
    {
        if (string.IsNullOrWhiteSpace(zipPath) || !File.Exists(zipPath))
            return OfloApiResult<OfloUpdateApplyResponse>.Fail(400, "OfloNode update archive does not exist.");

        if (!TryResolveTarget(
                peerIp,
                clusterPort > 0 ? clusterPort : 11438,
                bearerTokenOverride,
                allowEthernetDirectLinkLocal: true,
                out var baseUri,
                out _,
                out _,
                out var token,
                out var policyError))
        {
            return OfloApiResult<OfloUpdateApplyResponse>.Fail(403, policyError);
        }

        if (string.IsNullOrWhiteSpace(token))
            return OfloApiResult<OfloUpdateApplyResponse>.Fail(401, "Cluster bearer token is missing.");

        var fi = new FileInfo(zipPath);
        if (fi.Length <= 0)
            return OfloApiResult<OfloUpdateApplyResponse>.Fail(400, "OfloNode update archive is empty.");

        using var fileStream = new FileStream(zipPath, FileMode.Open, FileAccess.Read, FileShare.Read, 81920, useAsync: true);
        using var content = new StreamContent(fileStream, 81920);
        content.Headers.ContentType = new MediaTypeHeaderValue("application/zip");
        content.Headers.ContentLength = fi.Length;

        using var req = new HttpRequestMessage(HttpMethod.Post, new Uri(baseUri!, "/oflo/node/update/push"))
        {
            Content = content
        };
        req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
        req.Headers.TryAddWithoutValidation("X-Oflo-Update-Version", targetVersion ?? "");
        if (!string.IsNullOrWhiteSpace(sha256Hex))
            req.Headers.TryAddWithoutValidation("X-Oflo-Update-Sha256", sha256Hex.Trim());
        req.Headers.TryAddWithoutValidation("X-Oflo-Update-Force", force ? "1" : "0");

        using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        timeoutCts.CancelAfter(UpdatePushTimeout);

        try
        {
            using var resp = await _http.SendAsync(req, timeoutCts.Token);
            int statusCode = (int)resp.StatusCode;
            string rawBody = await resp.Content.ReadAsStringAsync(timeoutCts.Token);
            if (!resp.IsSuccessStatusCode)
            {
                string errMsg = ExtractErrorMessage(rawBody, $"HTTP {statusCode} ({resp.ReasonPhrase})");
                return OfloApiResult<OfloUpdateApplyResponse>.Fail(statusCode, errMsg);
            }
            if (string.IsNullOrWhiteSpace(rawBody))
                return OfloApiResult<OfloUpdateApplyResponse>.Fail(statusCode, "Empty response from OfloNode.");
            var data = JsonSerializer.Deserialize<OfloUpdateApplyResponse>(rawBody, JsonOpts);
            if (data == null)
                return OfloApiResult<OfloUpdateApplyResponse>.Fail(statusCode, "Failed to deserialize OfloNode update response.");
            return OfloApiResult<OfloUpdateApplyResponse>.Success(data, statusCode);
        }
        catch (OperationCanceledException) when (!ct.IsCancellationRequested)
        {
            return OfloApiResult<OfloUpdateApplyResponse>.Fail(408, $"OfloNode update push to {baseUri}/oflo/node/update/push timed out.");
        }
        catch (Exception ex)
        {
            return OfloApiResult<OfloUpdateApplyResponse>.Fail(0, ex.Message);
        }
    }

    private static string ExtractErrorMessage(string rawBody, string fallback)
    {
        if (string.IsNullOrWhiteSpace(rawBody)) return fallback;
        try
        {
            using var doc = JsonDocument.Parse(rawBody);
            if (doc.RootElement.ValueKind == JsonValueKind.Object)
            {
                foreach (string key in new[] { "clusterError", "cluster_error", "error", "detail", "message" })
                {
                    if (doc.RootElement.TryGetProperty(key, out var prop) && prop.ValueKind == JsonValueKind.String)
                    {
                        var s = prop.GetString();
                        if (!string.IsNullOrWhiteSpace(s)) return s.Trim();
                    }
                }
            }
        }
        catch { }
        return rawBody.Length > 512 ? rawBody[..512] : rawBody;
    }

    private static readonly HttpClient RouterProbeHttp =
        OfloHttpClients.CreateLanClient(
            timeout: TimeSpan.FromMilliseconds(2500),
            connectTimeout: TimeSpan.FromSeconds(2));

    private static readonly HttpClient PromptDispatchHttp =
        OfloHttpClients.CreateLanClient(
            timeout: TimeSpan.FromSeconds(120),
            connectTimeout: TimeSpan.FromSeconds(3));

    /// <summary>
    /// Probes the inference router port (<c>:11434</c>) directly with a bounded 2s TCP connect / 2.5s total timeout.
    /// Checks <c>/router/health</c> first and falls back to <c>/health</c> on 404/405.
    /// Prevents false-green "Connected" UI when control <c>:11435</c> is reachable but <c>:11434</c> is blocked or stopped.
    /// </summary>
    public static async Task<bool> ProbeInferenceRouterHealthAsync(
        string hostIp,
        int routerPort = 11434,
        CancellationToken ct = default,
        HttpClient? httpOverride = null)
    {
        if (string.IsNullOrWhiteSpace(hostIp)) return false;
        int port = routerPort is >= 1 and <= 65535 ? routerPort : 11434;
        var client = httpOverride ?? RouterProbeHttp;
        string baseUrl = $"http://{hostIp.Trim()}:{port}";

        foreach (string path in new[] { "/v1/health", "/router/health", "/health" })
        {
            try
            {
                using var probeCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                probeCts.CancelAfter(TimeSpan.FromMilliseconds(2500));
                using var resp = await client.GetAsync(baseUrl + path, probeCts.Token).ConfigureAwait(false);
                if (resp.IsSuccessStatusCode) return true;
                if (resp.StatusCode != HttpStatusCode.NotFound && resp.StatusCode != HttpStatusCode.MethodNotAllowed)
                    return false;
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                throw;
            }
            catch
            {
                return false;
            }
        }
        return false;
    }

    /// <summary>
    /// Requests the target control plane (<c>:11438</c> locally or <c>:11435</c> proxy remotely)
    /// to execute a real 1-token micro-probe Self-Heal on the inference engine.
    /// </summary>
    public Task<OfloApiResult<OfloEngineEnsureResponse>> EnsureEngineAsync(
        string? hostIpOverride = null,
        int? monitorPortOverride = null,
        string? bearerTokenOverride = null,
        CancellationToken ct = default,
        bool runMicroProbe = true)
    {
        return SendJsonAsync<OfloEngineEnsureResponse>(
            HttpMethod.Post,
            "/oflo/engine/ensure",
            bodyObj: new { runMicroProbe },
            includeBearer: true,
            hostIpOverride: hostIpOverride,
            monitorPortOverride: monitorPortOverride,
            bearerTokenOverride: bearerTokenOverride,
            timeout: TimeSpan.FromSeconds(30),
            ct: ct);
    }

    /// <summary>
    /// Dispatches a JSON prompt request with a strict 3-second TCP connect timeout (never 21s Winsock 10060 hang).
    /// On connect failure/timeout, triggers router ensure/self-heal over <c>:11435</c> and retries once;
    /// if still unreachable and <paramref name="allowLocalFallbackOnGpuHost"/> is true, falls back cleanly to local <c>127.0.0.1:11434</c>.
    /// </summary>
    public async Task<PromptDispatchResult> DispatchPromptWithSelfHealAsync(
        Uri primaryRouterUri,
        string jsonPayload,
        string? controlHostIp = null,
        int controlMonitorPort = LanStatsServer.DefaultPort,
        string? bearerToken = null,
        bool allowLocalFallbackOnGpuHost = false,
        HttpClient? promptHttpOverride = null,
        Func<CancellationToken, Task<bool>>? ensureOverride = null,
        CancellationToken ct = default)
    {
        if (primaryRouterUri == null)
            return new PromptDispatchResult(false, 0, "", "Primary router URI is required.");

        var client = promptHttpOverride ?? PromptDispatchHttp;

        static async Task<(bool Ok, bool TransportError, int StatusCode, string Body, string Error)> TryPostOnceAsync(
            HttpClient http, Uri uri, string payload, CancellationToken token)
        {
            try
            {
                using var req = new HttpRequestMessage(HttpMethod.Post, uri)
                {
                    Content = new StringContent(payload ?? "{}", Encoding.UTF8, "application/json")
                };
                using var resp = await http.SendAsync(req, token).ConfigureAwait(false);
                string body = await resp.Content.ReadAsStringAsync(token).ConfigureAwait(false);
                int code = (int)resp.StatusCode;
                return resp.IsSuccessStatusCode
                    ? (true, false, code, body, "")
                    : (false, false, code, body, $"HTTP {code} ({resp.ReasonPhrase})");
            }
            catch (OperationCanceledException) when (token.IsCancellationRequested)
            {
                throw;
            }
            catch (Exception ex)
            {
                return (false, true, 0, "", ex.Message);
            }
        }

        var first = await TryPostOnceAsync(client, primaryRouterUri, jsonPayload, ct).ConfigureAwait(false);
        if (first.Ok || !first.TransportError)
            return new PromptDispatchResult(first.Ok, first.StatusCode, first.Body, first.Error);

        // Connect timeout / socket failure: trigger router self-heal over :11435
        bool triggeredHeal = false;
        try
        {
            triggeredHeal = true;
            if (ensureOverride != null)
            {
                await ensureOverride(ct).ConfigureAwait(false);
            }
            else if (!string.IsNullOrWhiteSpace(controlHostIp))
            {
                await EnsureEngineAsync(controlHostIp, controlMonitorPort, bearerToken, ct).ConfigureAwait(false);
            }
        }
        catch { }

        // Retry primary once after self-heal
        var second = await TryPostOnceAsync(client, primaryRouterUri, jsonPayload, ct).ConfigureAwait(false);
        if (second.Ok || !second.TransportError)
            return new PromptDispatchResult(second.Ok, second.StatusCode, second.Body, second.Error, TriggeredSelfHeal: triggeredHeal);

        // Clean local fallback when running on a GPU-capable host
        bool isLoopback = string.Equals(primaryRouterUri.Host, "127.0.0.1", StringComparison.OrdinalIgnoreCase)
            || string.Equals(primaryRouterUri.Host, "localhost", StringComparison.OrdinalIgnoreCase);
        if (allowLocalFallbackOnGpuHost && !isLoopback)
        {
            var localUri = new Uri($"http://127.0.0.1:11434{primaryRouterUri.PathAndQuery}", UriKind.Absolute);
            var fallback = await TryPostOnceAsync(client, localUri, jsonPayload, ct).ConfigureAwait(false);
            if (fallback.Ok)
                return new PromptDispatchResult(true, fallback.StatusCode, fallback.Body, "", TriggeredSelfHeal: triggeredHeal, UsedLocalFallback: true);
        }

        return new PromptDispatchResult(
            false,
            0,
            "",
            $"Inference port :{primaryRouterUri.Port} on {primaryRouterUri.Host} unreachable after self-heal — check firewall or router ({second.Error})",
            TriggeredSelfHeal: triggeredHeal,
            UsedLocalFallback: false);
    }

    public void Dispose()
    {
        if (_ownsHttpClient)
        {
            _http.Dispose();
        }
    }
}
