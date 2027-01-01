using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Net.NetworkInformation;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

public sealed partial class StatsPoller : IDisposable
{
    private readonly TelemetryStore _localStore;
    private readonly LossHistoryStore _lossHistory = new(isServerHost: false);
    private readonly HttpClient _http;
    private readonly HttpClient _syncHttp;
    private readonly HttpClient _routerHttp;
    private readonly CancellationTokenSource _cts = new();
    private readonly object _hostServerLock = new();
    private LanStatsServer? _hostServer;
    internal Func<Task>? FirewallEnsureOverride { get; set; }
    private int _disposed;
    private readonly PeerCircuitBreaker _peerBreaker = new();
    private static readonly ThrottledTraceLogger StaticLog = new("StatsPoller");
    private readonly ThrottledTraceLogger _log = new("StatsPoller");
    private DateTime _lastLossSyncUtc = DateTime.MinValue;
    private RouterStatusSnapshot? _latestRouterStatus;
    private volatile string _activeServerHost = "";
    private static readonly string[] DefaultRemoteHosts = Array.Empty<string>();
    private volatile string[] _remoteHosts = DefaultRemoteHosts;
    private readonly OfloConfigStore _ofloStore;
    private readonly OfloControlClient _controlClient;
    private readonly bool _ownsControlClient;
    private LanPairingManager? _pairingManager;
    private GgufModelCatalog? _modelCatalog;
    private EngineOrchestratorService? _engineOrchestrator;
    private AutoUpdateService? _autoUpdateService;
    private ControlPlaneSnapshot? _latestControlSnapshot;
    private long _latestCatalogVersion;
    private string _lastSseEventId = "";
    private int _sseLoopStarted;
    private Func<OfloConfig, TrainingAdvisorRecommendation>? _trainingAdvisorOverride;
    private Func<TrainingSelectionConfig, (bool Ok, string Message, OfloConfig Config)>? _trainingApplyOverride;
    private static readonly string PrefsPath = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
        "local-aide", "state", "monitor-prefs.json");
    private static readonly string ClientActiveModelPath = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
        "local-aide", "state", "active-model.json");
    private static readonly object PrefsLock = new();
    private static bool? _cachedPersistedContinuous;
    private string _lastSyncedModelDigest = "";
    private readonly string _localTelemetryPath;
    private readonly string _configPath;
    private long _lastSyncedFileLen = -1;
    private int _syncedLineCount = 0;
    private int _syncInFlight = 0;
    private int _pollInFlight = 0;
    private readonly object _pollWaitLock = new();
    private TaskCompletionSource<StatsSnapshot>? _activePollTcs;
    private readonly object _netChangeDebounceLock = new();
    private CancellationTokenSource? _netChangeDebounceCts;
    private string? _lastReloadIdentity;
    private int _syncPending = 0;
    private int _syncForcePending = 0;
    private int _configSyncInFlight = 0;
    private long _lastSyncedRemoteConfigVersion = 0;
    private volatile string? _lastRemoteHostIp;
    private int _consecutiveRemoteFailures = 0;
    private DateTime _firstRemoteFailureUtc = DateTime.MinValue;
    private DateTime _lastPrimaryFailbackProbeUtc = DateTime.MinValue;
    private int _clusterStatusMissStreak = 0;
    private StatsSnapshot? _lastRemoteSnap;
    private DateTime _lastRemoteSnapUtc = DateTime.MinValue;
    private string? _remoteGatewayUrl;
    private string? _remoteGatewayToken;
    private DateTime _lastConfigLoadUtc = DateTime.MinValue;
    private readonly ServerModeController _localServerModeController = new();
    private DateTime _lastHostContributionReportUtc = DateTime.MinValue;
    private bool? _lastReportedContributeState;
    private int _hostContributionInFlight = 0;
    private DateTime _lastRemotePairStatusCheckUtc = DateTime.MinValue;
    private int _consecutivePairing401Count = 0;
    private DateTime _firstPairing401Utc = DateTime.MinValue;
    private GpuInfo? _cachedLocalContribGpu;
    private DateTime _cachedLocalContribGpuUtc = DateTime.MinValue;
    private readonly object _discoveredServerIpsLock = new();
    private readonly HashSet<string> _discoveredServerLanIps = new(StringComparer.OrdinalIgnoreCase);
    private string _lastPushedServerIpsSignature = "";
    private int _splitBrainMissStreak = 0;
    private List<ContributingGpuNodeDto>? _lastRawRemoteContributingNodes;
    private DateTime _lastSplitBrainHealUtc = DateTime.MinValue;
    private DateTime _lastRouterEnsureHealUtc = DateTime.MinValue;
    private DateTime _lastServerRediscoveryUtc = DateTime.MinValue;
    private double? _lastRemoteRttMs;
    private string _lastRemoteError = "";
    private string _lastSelfHealAction = "";
    private bool _lastAuthRejected;

    public event Action<StatsSnapshot>? SnapshotUpdated;
    public event Action<ConnectionHealthSnapshot>? ConnectionHealthChanged;
    public event Action<OfloConfig>? RemoteConfigSynced;
    public event Action<string, string>? RemotePairingRevoked;
    public event Action? ForceRefreshRequested;
    public event Action<ControlPlaneSnapshot>? ControlSnapshotUpdated;
    public event Action<ulong>? CatalogVersionChanged;
    public event Action<HfDownloadProgress>? DownloadProgressUpdated;

    /// <summary>
    /// Optional test override to intercept poll execution and verify coalesced RequestSync behavior.
    /// </summary>
    internal Func<CancellationToken, Task<StatsSnapshot>>? PollOverrideAsync { get; set; }
    internal Func<GpuInfo>? LocalGpuProbeOverride { get; set; }
    internal Func<long>? LocalRamMbProbeOverride { get; set; }
    internal Func<string, int, string?, CancellationToken, Task<StatsSnapshot?>>? RemoteStatsFetcherOverride { get; set; }
    internal Func<string, int, CancellationToken, Task<bool>>? RemoteRouterHealthProbeOverride { get; set; }
    internal Func<string, int, string?, CancellationToken, Task<bool>>? RemoteRouterEnsureOverride { get; set; }
    internal Func<string, int, string?, CancellationToken, Task<int?>>? RemotePairStatusCheckerOverride { get; set; }
    internal Func<string, IReadOnlyList<string>, CancellationToken, Task<bool>>? SplitBrainSelfHealOverride { get; set; }
    internal Func<CancellationToken, Task<IReadOnlyList<DiscoveredLanHost>>>? LanDiscoveryScanOverride { get; set; }
    internal PeerCircuitBreaker PeerBreaker => _peerBreaker;
    public bool IsServerHostMode => Volatile.Read(ref _hostServer) != null;
    public OfloConfigStore OfloConfigStore => _ofloStore;
    public LanStatsServer? HostServer => Volatile.Read(ref _hostServer);
    public OfloControlClient ControlClient => _controlClient;
    public LanPairingManager? PairingManager => _pairingManager ?? Volatile.Read(ref _hostServer)?.PairingManager;
    public LossHistoryStore LossHistory => Volatile.Read(ref _hostServer)?.LossHistory ?? _lossHistory;
    public StatsSnapshot Latest { get; private set; } = new();
    public ConnectionHealthSnapshot LatestConnectionHealth { get; private set; } = new();
    public RouterStatusSnapshot? LatestRouterStatus => _latestRouterStatus;
    public ControlPlaneSnapshot? LatestControlSnapshot => Volatile.Read(ref _latestControlSnapshot);
    public ulong LatestCatalogVersion => (ulong)Math.Max(0L, Interlocked.Read(ref _latestCatalogVersion));
    public string ActiveServerHost => _activeServerHost;

    public void ConfigureHostServices(
        LanPairingManager? pairingManager = null,
        GgufModelCatalog? modelCatalog = null,
        EngineOrchestratorService? engineOrchestrator = null,
        Func<OfloConfig, TrainingAdvisorRecommendation>? trainingAdvisorOverride = null,
        Func<TrainingSelectionConfig, (bool Ok, string Message, OfloConfig Config)>? trainingApplyOverride = null,
        AutoUpdateService? autoUpdateService = null)
    {
        if (pairingManager != null) _pairingManager = pairingManager;
        if (modelCatalog != null) _modelCatalog = modelCatalog;
        if (engineOrchestrator != null) _engineOrchestrator = engineOrchestrator;
        if (trainingAdvisorOverride != null) _trainingAdvisorOverride = trainingAdvisorOverride;
        if (trainingApplyOverride != null) _trainingApplyOverride = trainingApplyOverride;
        if (autoUpdateService != null) _autoUpdateService = autoUpdateService;

        ApplyHostServicesToServer(Volatile.Read(ref _hostServer));
    }

    private void ApplyHostServicesToServer(LanStatsServer? srv)
    {
        if (srv == null) return;
        srv.OfloConfigStore = _ofloStore;
        if (_pairingManager != null)
            srv.PairingManager = _pairingManager;
        else if (srv.PairingManager == null)
            srv.PairingManager = _pairingManager = new LanPairingManager(_ofloStore);
        if (_modelCatalog != null) srv.ModelCatalog = _modelCatalog;
        if (_engineOrchestrator != null) srv.EngineOrchestrator = _engineOrchestrator;
        if (_trainingAdvisorOverride != null) srv.TrainingAdvisorOverride = _trainingAdvisorOverride;
        if (_trainingApplyOverride != null) srv.TrainingApplyOverride = _trainingApplyOverride;
        if (_autoUpdateService != null) srv.AutoUpdateService = _autoUpdateService;
    }

    internal void ApplyControlPlaneEvent(ControlPlaneSseEvent ev)
    {
        if (ev == null) return;
        if (!string.IsNullOrWhiteSpace(ev.EventId))
            _lastSseEventId = ev.EventId;

        if (ev.Snapshot != null)
        {
            Volatile.Write(ref _latestControlSnapshot, ev.Snapshot);
            try { ControlSnapshotUpdated?.Invoke(ev.Snapshot); } catch { }
        }
        else if (ev.ReadinessDelta.HasValue || ev.ModelsDelta != null || ev.RoleDelta.HasValue || ev.ActiveModelIdDelta != null)
        {
            var prevSnap = Volatile.Read(ref _latestControlSnapshot);
            if (prevSnap != null)
            {
                var nextReadiness = ev.ReadinessDelta ?? prevSnap.Readiness;
                string? nextError = ev.ReadinessDetailDelta;
                if (nextError == null)
                    nextError = nextReadiness == InferenceReadiness.Ready ? null : prevSnap.LastError;
                var mergedSnap = prevSnap with
                {
                    StateVersion = ev.StateVersion > 0 ? ev.StateVersion : prevSnap.StateVersion,
                    CatalogVersion = ev.CatalogVersion > 0 ? ev.CatalogVersion : prevSnap.CatalogVersion,
                    Readiness = nextReadiness,
                    LastError = nextError,
                    Models = ev.ModelsDelta ?? prevSnap.Models,
                    Role = ev.RoleDelta ?? prevSnap.Role,
                    ActiveModelId = ev.ActiveModelIdDelta ?? prevSnap.ActiveModelId,
                    UpdatedUtc = DateTimeOffset.UtcNow
                };
                Volatile.Write(ref _latestControlSnapshot, mergedSnap);
                try { ControlSnapshotUpdated?.Invoke(mergedSnap); } catch { }
            }
        }

        ulong nextCatalog = ev.Snapshot?.CatalogVersion ?? ev.CatalogVersion;
        if (nextCatalog > 0)
        {
            long prev = Interlocked.Read(ref _latestCatalogVersion);
            if ((long)nextCatalog > prev)
            {
                Interlocked.Exchange(ref _latestCatalogVersion, (long)nextCatalog);
                try { CatalogVersionChanged?.Invoke(nextCatalog); } catch { }
            }
        }

        if (ev.Download != null)
        {
            try { DownloadProgressUpdated?.Invoke(ev.Download); } catch { }
        }
        else if (ev.Snapshot?.ActiveDownloads is { Count: > 0 } dls)
        {
            foreach (var dl in dls)
            {
                try { DownloadProgressUpdated?.Invoke(dl); } catch { }
            }
        }
    }

    /// <summary>
    /// Computes authoritative <see cref="StatsSnapshot.ServerOnline"/> enforcing Invariant 1:
    /// when <paramref name="role"/> owns local inference, derives strictly from <paramref name="controlSnap"/>
    /// (and never blocks local router recovery behind a <c>_hostServer == null</c> check).
    /// </summary>
    public static bool ResolveServerOnline(
        ConnectivityRole role,
        ControlPlaneSnapshot? controlSnap,
        bool currentServerOnline,
        RouterStatusSnapshot? routerSnap,
        ConnectionHealthSnapshot? connHealth,
        bool isCachedFallback)
    {
        if (role.OwnsLocalInference())
        {
            if (controlSnap != null)
            {
                if (controlSnap.EffectiveServerOnline)
                    return true;
                // If control plane explicitly reports Degraded/Stopped, only allow healthy router recovery
                // when router reports active un-locked slots.
                return routerSnap != null && !routerSnap.Locked && routerSnap.Slots.Count > 0;
            }
            if (currentServerOnline)
                return true;
            return routerSnap != null && !routerSnap.Locked && routerSnap.Slots.Count > 0;
        }

        // Remote roles (LanClient / ClusterWorker): honor paired host health & router reachability
        if (isCachedFallback) return false;
        if (connHealth != null && connHealth.MonitorReachable && !connHealth.RouterReachable)
            return false;
        return currentServerOnline || (connHealth?.RouterReachable == true);
    }

    public async Task<SavedLossHistory> SyncLossHistoryAsync()
    {
        var hostSrv = Volatile.Read(ref _hostServer);
        if (hostSrv != null)
            return hostSrv.LossHistory.GetSnapshot();

        RefreshRemoteConfigIfNeeded();
        var hosts = _remoteHosts;
        foreach (var host in hosts)
        {
            try
            {
                int monitorPort = ResolveMonitorPortForHost(host);
                var json = await _syncHttp.GetStringAsync($"http://{host}:{monitorPort}/train/loss-history");
                var remote = JsonSerializer.Deserialize<SavedLossHistory>(json);
                if (remote != null)
                {
                    _lossHistory.MergeFromRemote(remote);
                    _lastLossSyncUtc = DateTime.UtcNow;
                    return _lossHistory.GetSnapshot();
                }
            }
            catch (Exception ex)
            {
                if (!_cts.IsCancellationRequested) _log.Log("SyncLossHistory.Lan", ex, host);
            }
        }

        if (!string.IsNullOrWhiteSpace(_remoteGatewayUrl))
        {
            try
            {
                using var req = new HttpRequestMessage(HttpMethod.Get, $"{_remoteGatewayUrl}/train/loss-history");
                if (!string.IsNullOrWhiteSpace(_remoteGatewayToken))
                    req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", _remoteGatewayToken);
                using var resp = await _syncHttp.SendAsync(req);
                if (resp.IsSuccessStatusCode)
                {
                    var json = await resp.Content.ReadAsStringAsync();
                    var remote = JsonSerializer.Deserialize<SavedLossHistory>(json);
                    if (remote != null)
                    {
                        _lossHistory.MergeFromRemote(remote);
                        _lastLossSyncUtc = DateTime.UtcNow;
                    }
                }
            }
            catch (Exception ex)
            {
                if (!_cts.IsCancellationRequested) _log.Log("SyncLossHistory.Gateway", ex);
            }
        }
        return _lossHistory.GetSnapshot();
    }

    public async Task<(bool RemoteReset, string? Error)> ResetLossHistoryAsync()
    {
        var hostSrv = Volatile.Read(ref _hostServer);
        if (hostSrv != null)
        {
            hostSrv.HandleTrainLossHistoryReset();
            await PollOnceAsync();
            return (true, null);
        }

        _lossHistory.Reset();
        RefreshRemoteConfigIfNeeded();
        string? lastError = null;
        bool anyRemoteOk = false;

        foreach (var host in _remoteHosts)
        {
            try
            {
                int monitorPort = ResolveMonitorPortForHost(host);
                using var req = new HttpRequestMessage(HttpMethod.Post, $"http://{host}:{monitorPort}/train/loss-history/reset");
                if (!string.IsNullOrWhiteSpace(_remoteGatewayToken))
                    req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", _remoteGatewayToken);
                using var resp = await _syncHttp.SendAsync(req);
                if (resp.IsSuccessStatusCode)
                {
                    anyRemoteOk = true;
                    lastError = null;
                    break;
                }
                lastError = $"HTTP {(int)resp.StatusCode}";
            }
            catch (Exception ex)
            {
                lastError = ex.Message;
            }
        }

        await PollOnceAsync();
        return (anyRemoteOk, lastError);
    }

    public async Task<bool> FinishActiveJobAsync(
        string jobId,
        int slot,
        string summary,
        CancellationToken ct = default)
    {
        if (string.IsNullOrWhiteSpace(jobId)) return false;

        var ev = new TelemetryEvent
        {
            Ts = DateTime.UtcNow.ToString("o"),
            JobId = jobId,
            Slot = slot,
            SourceHost = Environment.MachineName,
            TargetHost = string.IsNullOrWhiteSpace(_activeServerHost) ? "localhost" : _activeServerHost,
            Mode = "local-agent",
            Summary = summary,
            Status = "stopped"
        };

        try { _localStore.RecordFinish(ev, persistToDisk: false); } catch { }

        if (Volatile.Read(ref _hostServer) != null)
            return true;

        RefreshRemoteConfigIfNeeded();
        var body = JsonSerializer.Serialize(ev);
        foreach (var host in _remoteHosts)
        {
            try
            {
                int monitorPort = ResolveMonitorPortForHost(host);
                using var req = new HttpRequestMessage(HttpMethod.Post, $"http://{host}:{monitorPort}/ingest/finish");
                req.Content = new StringContent(body, Encoding.UTF8, "application/json");
                if (!string.IsNullOrWhiteSpace(_remoteGatewayToken))
                    req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", _remoteGatewayToken);
                using var resp = await _syncHttp.SendAsync(req, ct);
                if (resp.IsSuccessStatusCode)
                    return true;
            }
            catch (Exception ex)
            {
                if (!ct.IsCancellationRequested) _log.Log("ReportLocalAgentFinish", ex, host);
            }
        }
        return false;
    }

    public bool TryLocalHostTrainAction(bool start, bool forceStop, out string error)
    {
        error = "";
        var hostSrv = Volatile.Read(ref _hostServer);
        if (hostSrv == null) return false;
        var (status, body) = start
            ? hostSrv.HandleTrainStart()
            : hostSrv.HandleTrainStop(forceStop);
        if (status.StartsWith("200", StringComparison.Ordinal) || status.StartsWith("409", StringComparison.Ordinal))
            return true;
        error = ExtractActionErrorDetail(status, body);
        return false;
    }

    internal static string ExtractActionErrorDetail(string status, string body)
    {
        if (!string.IsNullOrWhiteSpace(body))
        {
            try
            {
                using var doc = JsonDocument.Parse(body);
                if (doc.RootElement.ValueKind == JsonValueKind.Object)
                {
                    foreach (var key in new[] { "clusterError", "cluster_error", "error", "message" })
                    {
                        if (doc.RootElement.TryGetProperty(key, out var el) && el.ValueKind == JsonValueKind.String)
                        {
                            string s = (el.GetString() ?? "").Trim();
                            if (!string.IsNullOrEmpty(s))
                                return s;
                        }
                    }
                }
            }
            catch { }
        }
        return $"{status}: {body}";
    }

    public ClusterDaemonService? ClusterDaemon { get; set; }
    public ClusterStatusSnapshot? LatestClusterStatus { get; internal set; }
    public ClusterStatusSnapshot? LatestLocalClusterStatus { get; private set; }
    public string LastClusterDaemonError { get; private set; } = "";
    private DateTime _lastClusterStatusFetchUtc = DateTime.MinValue;
    private DateTime _lastControlSnapshotFetchUtc = DateTime.MinValue;

    internal void ClearLiveControlSnapshot()
    {
        Volatile.Write(ref _latestControlSnapshot, null);
        _lastSseEventId = "";
        _lastControlSnapshotFetchUtc = DateTime.MinValue;
    }

    private async Task RefreshLiveControlSnapshotIfStaleAsync(OfloConfig cfg)
    {
        var role = ControlPlaneRoleExtensions.FromOfloConfig(cfg);
        if (!role.RunsLocalControlDaemon())
        {
            ClearLiveControlSnapshot();
            return;
        }

        var current = Volatile.Read(ref _latestControlSnapshot);
        var now = DateTime.UtcNow;
        bool sseFresh = current != null
            && current.UpdatedUtc != default
            && (now - current.UpdatedUtc.UtcDateTime).TotalSeconds < 2.0;
        if (sseFresh) return;

        _lastControlSnapshotFetchUtc = now;
        try
        {
            using var cts = CancellationTokenSource.CreateLinkedTokenSource(_cts.Token);
            cts.CancelAfter(TimeSpan.FromMilliseconds(1500));
            var res = await _controlClient.GetControlSnapshotAsync(ct: cts.Token).ConfigureAwait(false);
            if (res.Ok && res.Data != null)
            {
                Volatile.Write(ref _latestControlSnapshot, res.Data);
                try { ControlSnapshotUpdated?.Invoke(res.Data); } catch { }
            }
            else if (current != null
                && current.UpdatedUtc != default
                && (now - current.UpdatedUtc.UtcDateTime).TotalSeconds >= 5.0)
            {
                ClearLiveControlSnapshot();
            }
        }
        catch (OperationCanceledException) when (_cts.IsCancellationRequested)
        {
        }
        catch
        {
            if (current != null
                && current.UpdatedUtc != default
                && (now - current.UpdatedUtc.UtcDateTime).TotalSeconds >= 5.0)
            {
                ClearLiveControlSnapshot();
            }
        }
    }

    private ClusterDaemonService? ResolveClusterDaemon() =>
        ClusterDaemon ?? App.Instance?.ClusterDaemonService;

    /// <summary>
    /// Pushes current cluster config/toggles immediately to the local Rust <c>:11438</c> daemon
    /// (<c>POST /oflo/cluster/config</c>). Never silently swallows failures: captures any error in
    /// <see cref="LastClusterDaemonError"/> so the UI renders actionable banners.
    /// </summary>
    public async Task<(bool Ok, string Message)> PushLocalClusterConfigAsync(OfloConfig? cfg = null, CancellationToken ct = default)
    {
        var daemon = ResolveClusterDaemon();
        if (daemon == null)
            return (false, "Cluster daemon service is not attached.");
        var effectiveCfg = cfg ?? _ofloStore.Load();
        var (ok, msg) = await daemon.PushLocalConfigAsync(effectiveCfg, ct).ConfigureAwait(false);
        LastClusterDaemonError = ok ? "" : (string.IsNullOrWhiteSpace(daemon.LastError) ? msg : daemon.LastError);
        return (ok, msg);
    }

    /// <summary>
    /// Merges live Rust <c>:11438</c> lease telemetry (<c>WorkerPhase</c>, <c>WorkerError</c>,
    /// <c>AssignedTrainingTier</c>, <c>AssignedInferenceRole</c>, <c>LinkClass</c>,
    /// <c>ThroughputMetric</c>, GPU %, and VRAM) AND local daemon worker status
    /// (<c>localWorkerPhase</c>, <c>localWorkerError</c>, <c>localWorkerThroughput</c>)
    /// plus live local <c>nvidia-smi</c> GPU % into <paramref name="snap"/>.<see cref="StatsSnapshot.ContributingNodes"/>.
    /// </summary>
    public static void EnrichContributingNodesFromStatus(
        StatsSnapshot snap,
        ClusterStatusSnapshot? status,
        OfloConfig? cfg = null,
        ClusterStatusSnapshot? localStatus = null,
        GpuInfo? liveLocalGpu = null)
    {
        if (snap == null)
            return;

        var effectiveLocalStatus = localStatus ?? status;
        bool hasLeases = status?.Leases is { Count: > 0 };
        bool hasTrainingDevices = status?.Training?.Devices is { Count: > 0 };
        bool hasLocalWorkerFields = effectiveLocalStatus != null
            && (!string.IsNullOrWhiteSpace(effectiveLocalStatus.LocalWorkerPhase)
                || !string.IsNullOrWhiteSpace(effectiveLocalStatus.LocalWorkerError)
                || effectiveLocalStatus.LocalWorkerThroughput.HasValue);
        bool hasLiveLocalGpu = liveLocalGpu is { Available: true, VramTotalMb: > 0 };

        // Always bridge container training metadata & loud errors from Rust :11438 status into TrainingStatus
        if (snap.TrainingStatus != null && status != null)
        {
            LanStatsServer.OverlayLiveClusterTrainingIntoStatus(snap.TrainingStatus, status);
            if (!string.IsNullOrWhiteSpace(localStatus?.LocalWorkerError)
                && string.IsNullOrWhiteSpace(snap.TrainingStatus.ClusterError))
            {
                snap.TrainingStatus.ClusterError = localStatus!.LocalWorkerError!.Trim();
            }
        }

        if (!hasLeases && !hasTrainingDevices && !hasLocalWorkerFields && !hasLiveLocalGpu)
        {
            if (snap.ContributingNodes is { Count: > 1 })
                snap.ContributingNodes = ClusterTelemetryFormatter.DeduplicateContributingNodes(snap.ContributingNodes);
            return;
        }

        string localMachine = !string.IsNullOrWhiteSpace(cfg?.MachineName)
            ? cfg!.MachineName.Trim()
            : Environment.MachineName;
        string localHostNodeId = cfg != null ? BuildLocalHostNodeId(cfg) : "";
        string localClusterIp = cfg != null ? ResolveBestLocalClusterIp(cfg) : "";
        string localMachineCanonical = ClusterTelemetryFormatter.StripNodeIdentityPrefix(localMachine);
        bool isClusterHost = cfg != null && OfloConfigStore.IsClusterConsumerHost(cfg);
        bool hostContribute = (cfg?.Cluster ?? ClusterConfigDto.Default).ContributeHostHardware;

        var existing = ClusterTelemetryFormatter.DeduplicateContributingNodes(snap.ContributingNodes);
        var leases = hasLeases ? status!.Leases : new List<ClusterLeaseRecordDto>();

        // Project and deduplicate active/draining leases first so duplicate leases for one physical PC
        // (e.g. node-desktop-* + host-desktop-*) never create duplicate cards or mis-match existing nodes.
        var rawProjectedLeases = new List<ContributingGpuNodeDto>(leases.Count);
        foreach (var lease in leases)
        {
            if (lease == null) continue;
            if (lease.LeaseState is ClusterLeaseState.Expired or ClusterLeaseState.OptedOut) continue;
            var cap = lease.Capability;
            if (cap != null && !cap.Online) continue;

            var dto = ClusterTelemetryFormatter.FromLease(lease, localMachine, localHostNodeId);
            if (isClusterHost && !hostContribute && MatchesLocalHostNode(dto, localHostNodeId, localMachine, localClusterIp))
                continue;
            if (string.Equals(dto.Role, "host", StringComparison.OrdinalIgnoreCase) && cap != null && !cap.ContributeHardware)
                continue;
            rawProjectedLeases.Add(dto);
        }

        var projectedLeases = ClusterTelemetryFormatter.DeduplicateContributingNodes(rawProjectedLeases);
        var result = new List<ContributingGpuNodeDto>(Math.Max(existing.Count, projectedLeases.Count));
        var leaseIdxByNodeId = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        var leaseIdxByCanonicalKey = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        var leaseIdxByIp = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);

        for (int i = 0; i < projectedLeases.Count; i++)
        {
            var p = projectedLeases[i];
            if (!string.IsNullOrWhiteSpace(p.NodeId))
                leaseIdxByNodeId[p.NodeId.Trim()] = i;
            string pKey = ClusterTelemetryFormatter.GetCanonicalMachineKey(p);
            if (!string.IsNullOrEmpty(pKey))
                leaseIdxByCanonicalKey[pKey] = i;
            string pIp = (p.PreferredIp ?? "").Trim();
            if (!string.IsNullOrEmpty(pIp) && !string.Equals(pIp, "127.0.0.1", StringComparison.Ordinal))
                leaseIdxByIp[pIp] = i;
        }

        var matchedLeaseIndices = new HashSet<int>();
        foreach (var node in existing)
        {
            if (node == null) continue;
            int matchedIdx = -1;
            if (!string.IsNullOrWhiteSpace(node.NodeId) && leaseIdxByNodeId.TryGetValue(node.NodeId.Trim(), out int byId))
                matchedIdx = byId;
            else
            {
                string nKey = ClusterTelemetryFormatter.GetCanonicalMachineKey(node);
                if (!string.IsNullOrEmpty(nKey) && leaseIdxByCanonicalKey.TryGetValue(nKey, out int byCanon))
                    matchedIdx = byCanon;
                else
                {
                    string nIp = (node.PreferredIp ?? "").Trim();
                    if (!string.IsNullOrEmpty(nIp)
                        && !string.Equals(nIp, "127.0.0.1", StringComparison.Ordinal)
                        && leaseIdxByIp.TryGetValue(nIp, out int byIp))
                    {
                        matchedIdx = byIp;
                    }
                }
            }

            if (matchedIdx >= 0)
            {
                matchedLeaseIndices.Add(matchedIdx);
                var projected = projectedLeases[matchedIdx];
                bool isLocal = node.IsLocalMachine
                    || projected.IsLocalMachine
                    || MatchesLocalHostNode(node, localHostNodeId, localMachine, localClusterIp);
                bool projectedExplicitlyHealthy = !string.IsNullOrWhiteSpace(projected.WorkerPhase)
                    && !string.Equals(projected.WorkerPhase, "error", StringComparison.OrdinalIgnoreCase);
                string? mergedWorkerError = !string.IsNullOrWhiteSpace(projected.WorkerError)
                    ? projected.WorkerError
                    : (projectedExplicitlyHealthy ? null : node.WorkerError);
                string? mergedWorkerErrorDomain = !string.IsNullOrWhiteSpace(mergedWorkerError)
                    ? (!string.IsNullOrWhiteSpace(projected.WorkerErrorDomain) ? projected.WorkerErrorDomain : node.WorkerErrorDomain)
                    : null;
                result.Add(node with
                {
                    IsLocalMachine = isLocal,
                    VramTotalMb = node.VramTotalMb > 0 ? Math.Max(node.VramTotalMb, projected.VramTotalMb) : projected.VramTotalMb,
                    VramUsedMb = isLocal && node.VramTotalMb > 0
                        ? node.VramUsedMb
                        : (projected.VramUsedMb > 0 ? projected.VramUsedMb : node.VramUsedMb),
                    UtilPct = isLocal
                        ? Math.Max(node.UtilPct, projected.UtilPct)
                        : (projected.Online ? projected.UtilPct : node.UtilPct),
                    WorkerPhase = !string.IsNullOrWhiteSpace(projected.WorkerPhase) ? projected.WorkerPhase : node.WorkerPhase,
                    WorkerError = mergedWorkerError,
                    WorkerErrorDomain = mergedWorkerErrorDomain,
                    AssignedTrainingTier = !string.IsNullOrWhiteSpace(projected.AssignedTrainingTier) ? projected.AssignedTrainingTier : node.AssignedTrainingTier,
                    AssignedInferenceRole = !string.IsNullOrWhiteSpace(projected.AssignedInferenceRole) ? projected.AssignedInferenceRole : node.AssignedInferenceRole,
                    LinkClass = !string.IsNullOrWhiteSpace(projected.LinkClass) ? projected.LinkClass : node.LinkClass,
                    ThroughputMetric = Math.Max(node.ThroughputMetric, projected.ThroughputMetric),
                    LeaseState = !string.IsNullOrWhiteSpace(projected.LeaseState) ? projected.LeaseState : node.LeaseState,
                    PreferredIp = !string.IsNullOrWhiteSpace(projected.PreferredIp) ? projected.PreferredIp : (node.PreferredIp ?? ""),
                    ObservedPeerIp = !string.IsNullOrWhiteSpace(projected.ObservedPeerIp) ? projected.ObservedPeerIp : node.ObservedPeerIp,
                    CoordinatorRouteIp = !string.IsNullOrWhiteSpace(projected.CoordinatorRouteIp) ? projected.CoordinatorRouteIp : node.CoordinatorRouteIp,
                    LastRttMs = projected.LastRttMs ?? node.LastRttMs,
                    GoodputMbps = projected.GoodputMbps ?? node.GoodputMbps,
                    EstimatedBandwidthMbps = Math.Max(node.EstimatedBandwidthMbps, projected.EstimatedBandwidthMbps),
                    FreeDiskGb = Math.Max(node.FreeDiskGb, projected.FreeDiskGb),
                    ParallelismMode = !string.IsNullOrWhiteSpace(projected.ParallelismMode) ? projected.ParallelismMode : node.ParallelismMode,
                    SyncCoupling = !string.IsNullOrWhiteSpace(projected.SyncCoupling) ? projected.SyncCoupling : node.SyncCoupling,
                    AsyncReplica = projected.AsyncReplica ?? node.AsyncReplica,
                    LeaseTtlSec = projected.LeaseTtlSec ?? node.LeaseTtlSec,
                    LastStalenessTau = projected.LastStalenessTau ?? node.LastStalenessTau,
                    DeltaCompressionRatio = projected.DeltaCompressionRatio ?? node.DeltaCompressionRatio,
                    AsyncAcceptedCount = projected.AsyncAcceptedCount ?? node.AsyncAcceptedCount,
                    AsyncRejectedStaleCount = projected.AsyncRejectedStaleCount ?? node.AsyncRejectedStaleCount,
                    AsyncRejectedCosineCount = projected.AsyncRejectedCosineCount ?? node.AsyncRejectedCosineCount,
                    AsyncPendingCount = projected.AsyncPendingCount ?? node.AsyncPendingCount,
                    BaselineStackSps = projected.BaselineStackSps ?? node.BaselineStackSps,
                    CurrentStackSps = projected.CurrentStackSps ?? node.CurrentStackSps,
                    MonotonicSpeedupPct = projected.MonotonicSpeedupPct ?? node.MonotonicSpeedupPct,
                    AutoReroutedReason = !string.IsNullOrWhiteSpace(projected.AutoReroutedReason) ? projected.AutoReroutedReason : node.AutoReroutedReason,
                    BoundCoordinatorEndpoints = (projected.BoundCoordinatorEndpoints is { Count: > 0 }) ? projected.BoundCoordinatorEndpoints : node.BoundCoordinatorEndpoints,
                    DeviceBackend = !string.IsNullOrWhiteSpace(projected.DeviceBackend) ? projected.DeviceBackend : node.DeviceBackend
                });
            }
            else
            {
                result.Add(node);
            }
        }

        for (int i = 0; i < projectedLeases.Count; i++)
        {
            if (matchedLeaseIndices.Contains(i)) continue;
            result.Add(projectedLeases[i]);
        }

        // Overlay live container training per-device telemetry (real CUDA/ROCm/XPU/MPS/CPU util, VRAM, link RTT/Mbps & errors)
        if (hasTrainingDevices)
        {
            result = LanStatsServer.MergeContainerDeviceTelemetryIntoNodes(result, status!.Training!.Devices, localMachine);
        }

        // Deduplicate merged remote /stats + :11438 leases before overlaying live local GPU metrics
        result = ClusterTelemetryFormatter.DeduplicateContributingNodes(result);

        // Overlay authoritative local daemon worker phase/error/throughput and live local nvidia-smi GPU %
        // onto the local machine node so Host mode never shows stale coordinator-cached phase or GPU %.
        if ((hasLocalWorkerFields || hasLiveLocalGpu) && result.Count > 0)
        {
            string normLocalPhase = ClusterTelemetryFormatter.NormalizeWorkerPhaseKey(effectiveLocalStatus?.LocalWorkerPhase);
            bool localPhaseAuthoritative = localStatus != null || effectiveLocalStatus?.IsCoordinator == false;
            string? localErr = string.IsNullOrWhiteSpace(effectiveLocalStatus?.LocalWorkerError)
                ? null
                : effectiveLocalStatus!.LocalWorkerError!.Trim();
            double? localTps = effectiveLocalStatus?.LocalWorkerThroughput is double lt && double.IsFinite(lt) && lt > 0
                ? lt
                : null;

            bool updatedLocalGpu = false;
            for (int i = 0; i < result.Count; i++)
            {
                var n = result[i];
                string nCanon = ClusterTelemetryFormatter.GetCanonicalMachineKey(n);
                bool isLocal = n.IsLocalMachine
                    || MatchesLocalHostNode(n, localHostNodeId, localMachine, localClusterIp)
                    || (!isClusterHost && !string.IsNullOrEmpty(localMachineCanonical)
                        && string.Equals(nCanon, localMachineCanonical, StringComparison.OrdinalIgnoreCase));
                if (!isLocal) continue;

                bool applyLocalPhase = !string.IsNullOrWhiteSpace(normLocalPhase)
                    && (localPhaseAuthoritative
                        || !string.Equals(normLocalPhase, "idle", StringComparison.OrdinalIgnoreCase)
                        || string.IsNullOrWhiteSpace(n.WorkerPhase));
                string nextPhase = applyLocalPhase ? normLocalPhase : n.WorkerPhase;
                string? nextErr = localErr != null
                    ? localErr
                    : (applyLocalPhase
                       && !string.Equals(normLocalPhase, "error", StringComparison.OrdinalIgnoreCase)
                        ? null
                        : n.WorkerError);
                double nextTps = localTps ?? n.ThroughputMetric;

                long nextVramTotal = n.VramTotalMb;
                long nextVramUsed = n.VramUsedMb;
                int nextUtil = n.UtilPct;
                if (hasLiveLocalGpu && (!isClusterHost || hostContribute))
                {
                    nextVramTotal = Math.Max(0L, liveLocalGpu!.VramTotalMb);
                    nextVramUsed = Math.Clamp(liveLocalGpu.VramUsedMb, 0L, nextVramTotal);
                    nextUtil = Math.Clamp(liveLocalGpu.UtilizationPct, 0, 100);
                    updatedLocalGpu = true;
                }

                result[i] = n with
                {
                    IsLocalMachine = true,
                    WorkerPhase = nextPhase,
                    WorkerError = nextErr,
                    ThroughputMetric = nextTps,
                    VramTotalMb = nextVramTotal,
                    VramUsedMb = nextVramUsed,
                    UtilPct = nextUtil,
                    PreferredIp = string.IsNullOrWhiteSpace(n.PreferredIp) ? localClusterIp : n.PreferredIp
                };
            }

            result = ClusterTelemetryFormatter.DeduplicateContributingNodes(result);
            if (isClusterHost && !hostContribute)
                result.RemoveAll(n => MatchesLocalHostNode(n, localHostNodeId, localMachine, localClusterIp));

            if (updatedLocalGpu && isClusterHost && hostContribute)
            {
                snap.Gpu = LanStatsServer.AggregatePooledGpu(result, liveLocalGpu!);
            }
        }
        else if (isClusterHost && !hostContribute)
        {
            result.RemoveAll(n => MatchesLocalHostNode(n, localHostNodeId, localMachine, localClusterIp));
        }

        snap.ContributingNodes = result;
    }

    public async Task<ServerModeOperationResult> ExecuteServerModeActionAsync(
        ServerModeActionKind action,
        CancellationToken ct = default)
    {
        // Execute locally on Standalone, Host, and Cluster (including Cluster Consumer Host,
        // because the Host PC manages its own local Windows Server Mode).
        // Pure Client PCs NEVER invoke local Server Mode against themselves;
        // they forward strictly to the paired Host over authenticated LAN HTTP (:11435).
        var hostSrv = Volatile.Read(ref _hostServer);
        if (hostSrv != null)
        {
            var res = await hostSrv.HandleServerModeActionAsync(action, ct);
            _ = PollOnceAsync();
            return res;
        }

        var currentCfg = _ofloStore.Load();
        if (currentCfg.Role == OfloRole.Standalone
            || currentCfg.Role == OfloRole.Host
            || currentCfg.Role == OfloRole.Cluster)
        {
            var res = await _localServerModeController.ExecuteActionAsync(action, ct);
            _ = PollOnceAsync();
            return res;
        }

        RefreshRemoteConfigIfNeeded();
        var payload = JsonSerializer.Serialize(new ServerModeActionRequest { Action = action.ToString() });
        string lastError = "Host unreachable over LAN (:11435).";

        foreach (var host in _remoteHosts)
        {
            try
            {
                int monitorPort = ResolveMonitorPortForHost(host);
                using var req = new HttpRequestMessage(HttpMethod.Post, $"http://{host}:{monitorPort}/server-mode/action");
                req.Content = new StringContent(payload, Encoding.UTF8, "application/json");
                if (!string.IsNullOrWhiteSpace(_remoteGatewayToken))
                    req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", _remoteGatewayToken);
                using var client = CreateFreshHttpClient(TimeSpan.FromSeconds(95));
                using var resp = await client.SendAsync(req, ct);
                var body = await resp.Content.ReadAsStringAsync(ct);
                var parsed = ServerModeController.ParseOperationResultJson(body);
                if (parsed != null)
                {
                    _ = PollOnceAsync();
                    return parsed;
                }
                lastError = $"HTTP {(int)resp.StatusCode} from {host}: {body}";
                if (resp.StatusCode == System.Net.HttpStatusCode.Unauthorized || resp.StatusCode == System.Net.HttpStatusCode.Forbidden)
                    break;
            }
            catch (Exception ex)
            {
                lastError = $"{host}: {ex.Message}";
            }
        }

        return new ServerModeOperationResult
        {
            Ok = false,
            Action = action.ToString(),
            ExitCode = 1,
            Summary = lastError
        };
    }

    public StatsPoller(TelemetryStore localStore)
        : this(localStore, null, null)
    {
    }

    public StatsPoller(
        TelemetryStore localStore,
        OfloConfigStore? ofloConfigStore,
        OfloControlClient? controlClient = null)
    {
        _localStore = localStore;
        _ofloStore = ofloConfigStore ?? new OfloConfigStore(Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
            "local-aide", "state"));
        _localTelemetryPath = Path.Combine(_ofloStore.StateDir, "telemetry.jsonl");
        _configPath = Path.Combine(Path.GetDirectoryName(_ofloStore.StateDir) ?? _ofloStore.StateDir, "config.json");
        if (controlClient != null)
        {
            _controlClient = controlClient;
            _ownsControlClient = false;
        }
        else
        {
            _controlClient = new OfloControlClient(_ofloStore);
            _ownsControlClient = true;
        }
        _http = CreateFreshHttpClient(TimeSpan.FromMilliseconds(4500));
        _syncHttp = CreateFreshHttpClient(TimeSpan.FromSeconds(6));
        _routerHttp = CreateFreshHttpClient(TimeSpan.FromMilliseconds(2000));
        RefreshRemoteConfigIfNeeded();
    }

    private static HttpClient CreateFreshHttpClient(TimeSpan timeout) =>
        OfloHttpClients.CreateLanClient(
            timeout: timeout,
            connectTimeout: TimeSpan.FromMilliseconds(1500));

    internal static string[] ParseConfiguredHosts(JsonElement root)
    {
        var list = new List<string>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        void AddLanHost(string? raw)
        {
            var h = (raw ?? "").Trim();
            if (string.IsNullOrWhiteSpace(h)) return;
            if (!Domain.LanAddressPolicy.TryValidateManualLanIp(h, out var normalized, out _))
                return;
            if (seen.Add(normalized))
                list.Add(normalized);
        }

        if (root.ValueKind == JsonValueKind.Object &&
            root.TryGetProperty("hosts", out var hostsProp) &&
            hostsProp.ValueKind == JsonValueKind.Array)
        {
            foreach (var item in hostsProp.EnumerateArray())
            {
                if (item.ValueKind == JsonValueKind.String)
                    AddLanHost(item.GetString());
            }
        }

        // Tailscale hosts are intentionally excluded (Oflo is LAN-only).
        return list.ToArray();
    }

    private void RefreshRemoteConfigIfNeeded()
    {
        if ((DateTime.UtcNow - _lastConfigLoadUtc).TotalSeconds < 10) return;
        _lastConfigLoadUtc = DateTime.UtcNow;
        try
        {
            var hostList = new List<string>();
            var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

            var ofloCfg = _ofloStore.Load();
            bool isClusterHost = OfloConfigStore.IsClusterConsumerHost(ofloCfg);
            bool allowDirect = LanDiscoveryService.ResolveLinkPolicy(ofloCfg).AllowWiredLinkLocal;

            void AddLan(string? raw, bool allowClusterDirect)
            {
                bool valid = allowClusterDirect
                    ? Domain.LanAddressPolicy.TryValidateClusterLanIp(raw, allowEthernetDirectLinkLocal: true, out var norm, out _)
                    : Domain.LanAddressPolicy.TryValidateManualLanIp(raw, out norm, out _);
                if (valid && seen.Add(norm))
                    hostList.Add(norm);
            }

            // 1. Authoritative Oflo config (LAN-only paired host/server + DPAPI token)
            bool hasExplicitPairing = OfloConfigStore.UsesRemoteServerEngine(ofloCfg) && ofloCfg.LanHost != null;
            if (hasExplicitPairing)
            {
                AddLan(ofloCfg.LanHost!.Ip, allowDirect);
            }

            string? tok = _ofloStore.LoadSecrets().PairedHostToken;
            if (string.IsNullOrWhiteSpace(tok))
                tok = Environment.GetEnvironmentVariable("LOCAL_AIDE_TOKEN");

            // 2. Fallback to local-aide/config.json LAN hosts ONLY when NOT explicitly paired
            //    and NOT an unpaired Cluster Host (which must strictly target its paired Main Server PC).
            if (File.Exists(_configPath))
            {
                using var doc = JsonDocument.Parse(TelemetryStore.StripUtf8Bom(File.ReadAllText(_configPath, Encoding.UTF8)));
                if (!hasExplicitPairing && !isClusterHost)
                {
                    foreach (var h in ParseConfiguredHosts(doc.RootElement))
                        AddLan(h, allowClusterDirect: false);
                }
                if (string.IsNullOrWhiteSpace(tok) && doc.RootElement.TryGetProperty("remoteToken", out var t) && t.ValueKind == JsonValueKind.String)
                    tok = t.GetString();
            }

            _remoteHosts = hostList.ToArray();
            _remoteGatewayUrl = null;
            _remoteGatewayToken = string.IsNullOrWhiteSpace(tok) ? null : tok.Trim();
        }
        catch { }
    }

    public static string BuildLocalHostNodeId(OfloConfig? cfg)
    {
        string machine = !string.IsNullOrWhiteSpace(cfg?.MachineName)
            ? cfg!.MachineName.Trim()
            : Environment.MachineName;
        return $"host-{machine.ToLowerInvariant()}";
    }

    internal static string ResolveBestLocalClusterIp(OfloConfig cfg)
    {
        try
        {
            var ifaces = Domain.LanAddressPolicy.GetLocalClusterInterfaces();
            var clusterCfg = cfg.Cluster ?? ClusterConfigDto.Default;
            // Always prefer fastest wired Ethernet (Direct Ethernet > Wired Switch > Wi-Fi)
            // unless the user explicitly pinned WifiLan mode.
            bool wifiOnly = clusterCfg.TransportMode == ClusterTransportMode.WifiLan
                || clusterCfg.NetworkLinkMode == ClusterNetworkLinkMode.Wifi;
            bool preferWired = !wifiOnly;

            string targetRaw = (cfg.LanHost?.Ip ?? "").Trim();
            if (!string.IsNullOrEmpty(targetRaw) && System.Net.IPAddress.TryParse(targetRaw, out var targetIp))
            {
                if (targetIp.IsIPv4MappedToIPv6) targetIp = targetIp.MapToIPv4();
                if (Domain.LanAddressPolicy.IsLoopback(targetIp))
                    return "127.0.0.1";

                if (Domain.LanAddressPolicy.IsApipaLinkLocal(targetIp))
                {
                    // Match wired RFC 3927 169.254.0.0/16 subnet class ONLY when Server is on 169.254/16.
                    foreach (var iface in ifaces)
                    {
                        if (iface.IsLinkLocal && iface.LinkClass == ClusterLinkClass.WiredEthernet)
                            return iface.Address.ToString();
                    }
                    return "";
                }

                if (Domain.LanAddressPolicy.IsRfc1918Lan(targetIp))
                {
                    // First match the exact same /24 subnet as the Server PC (ifaces is already sorted
                    // DirectEthernet > WiredEthernet > Wifi, fastest speed first).
                    var tb = targetIp.GetAddressBytes();
                    foreach (var iface in ifaces)
                    {
                        if (iface.IsLinkLocal) continue;
                        if (wifiOnly && iface.LinkClass != ClusterLinkClass.Wifi) continue;
                        var ab = iface.Address.GetAddressBytes();
                        if (ab.Length == 4 && tb.Length == 4 && ab[0] == tb[0] && ab[1] == tb[1] && ab[2] == tb[2])
                            return iface.Address.ToString();
                    }
                    // Otherwise pick fastest wired Ethernet NIC in RFC1918 space.
                    if (preferWired)
                    {
                        foreach (var iface in ifaces)
                        {
                            if (!iface.IsLinkLocal && iface.LinkClass == ClusterLinkClass.WiredEthernet)
                                return iface.Address.ToString();
                        }
                    }
                    foreach (var iface in ifaces)
                    {
                        if (!iface.IsLinkLocal)
                            return iface.Address.ToString();
                    }
                    return "";
                }
            }

            if (preferWired)
            {
                foreach (var iface in ifaces)
                {
                    if (!iface.IsLinkLocal && iface.LinkClass == ClusterLinkClass.WiredEthernet)
                        return iface.Address.ToString();
                }
                foreach (var iface in ifaces)
                {
                    if (iface.IsLinkLocal && iface.LinkClass == ClusterLinkClass.WiredEthernet)
                        return iface.Address.ToString();
                }
            }
            foreach (var iface in ifaces)
            {
                if (!iface.IsLinkLocal)
                    return iface.Address.ToString();
            }
            return "";
        }
        catch
        {
            return "";
        }
    }

    private GpuInfo ProbeLocalGpuForContribution(bool forceRefresh = false)
    {
        if (LocalGpuProbeOverride != null)
            return LocalGpuProbeOverride() ?? new GpuInfo();

        if (!forceRefresh
            && _cachedLocalContribGpu != null
            && (DateTime.UtcNow - _cachedLocalContribGpuUtc).TotalSeconds < 2.0)
        {
            return _cachedLocalContribGpu;
        }

        var queried = LanStatsServer.QueryNvidiaSmi();
        _cachedLocalContribGpu = queried;
        _cachedLocalContribGpuUtc = DateTime.UtcNow;
        return queried;
    }

    private long ProbeLocalRamMb()
    {
        if (LocalRamMbProbeOverride != null)
            return Math.Max(0L, LocalRamMbProbeOverride());
        return LanStatsServer.GetLocalTotalRamMb();
    }

    private HostContributionReportDto BuildHostContributionReport(OfloConfig cfg, bool contribute, bool forceGpuProbe = false)
    {
        string machine = !string.IsNullOrWhiteSpace(cfg.MachineName)
            ? cfg.MachineName.Trim()
            : Environment.MachineName;
        string nodeId = BuildLocalHostNodeId(cfg);
        string lanIp = ResolveBestLocalClusterIp(cfg);

        if (!contribute)
        {
            return new HostContributionReportDto
            {
                NodeId = nodeId,
                MachineName = machine,
                LanIp = lanIp,
                ContributeHostHardware = false,
                GpuName = "",
                VramTotalMb = 0,
                VramUsedMb = 0,
                RamTotalMb = 0,
                UtilPct = 0
            };
        }

        var gpu = ProbeLocalGpuForContribution(forceRefresh: forceGpuProbe);
        return new HostContributionReportDto
        {
            NodeId = nodeId,
            MachineName = machine,
            LanIp = lanIp,
            ContributeHostHardware = true,
            GpuName = gpu.Available ? gpu.Name : "",
            VramTotalMb = gpu.Available ? Math.Max(0L, gpu.VramTotalMb) : 0,
            VramUsedMb = gpu.Available ? Math.Clamp(gpu.VramUsedMb, 0, Math.Max(0, gpu.VramTotalMb)) : 0,
            RamTotalMb = ProbeLocalRamMb(),
            UtilPct = gpu.Available ? Math.Clamp(gpu.UtilizationPct, 0, 100) : 0
        };
    }

    /// <summary>
    /// Immediately pushes this Cluster Consumer Host's current ContributeHostHardware state and
    /// live local GPU telemetry (or immediate opt-out removal) to the paired Main Server PC.
    /// </summary>
    public async Task<bool> NotifyHostContributionChangedAsync(OfloConfig? cfg = null, CancellationToken ct = default)
    {
        _lastConfigLoadUtc = DateTime.MinValue;
        RefreshRemoteConfigIfNeeded();

        var effectiveCfg = cfg ?? _ofloStore.Load();

        // Push config/toggle changes immediately to local Rust :11438 daemon (zero silent errors).
        var localDaemon = ResolveClusterDaemon();
        if (localDaemon != null)
        {
            try
            {
                var (pushed, pushMsg) = await localDaemon.PushLocalConfigAsync(effectiveCfg, ct).ConfigureAwait(false);
                LastClusterDaemonError = pushed ? "" : (string.IsNullOrWhiteSpace(localDaemon.LastError) ? pushMsg : localDaemon.LastError);
            }
            catch (Exception ex)
            {
                LastClusterDaemonError = ex.Message;
            }
        }

        if (!OfloConfigStore.IsClusterConsumerHost(effectiveCfg))
            return localDaemon != null && string.IsNullOrEmpty(LastClusterDaemonError);

        if (OfloConfigStore.ResolveEngineTargetMode(effectiveCfg) != EngineTargetMode.ClientPaired
            || effectiveCfg.LanHost == null)
        {
            return false;
        }

        bool contribute = (effectiveCfg.Cluster ?? ClusterConfigDto.Default).ContributeHostHardware;
        var report = BuildHostContributionReport(effectiveCfg, contribute, forceGpuProbe: contribute);

        _lastRemoteSnap = null;
        _lastRemoteSnapUtc = DateTime.MinValue;
        _lastHostContributionReportUtc = DateTime.UtcNow;
        _lastReportedContributeState = contribute;

        string? freshToken = ResolveFreshRemoteToken();
        if (string.IsNullOrWhiteSpace(freshToken))
            return false;

        var candidates = ResolveServerCandidateIps(effectiveCfg);
        if (candidates.Count == 0 && !string.IsNullOrWhiteSpace(effectiveCfg.LanHost.Ip))
            candidates.Add(effectiveCfg.LanHost.Ip.Trim());

        var (planned, allOpen) = SelectPeersWithCircuitBreaker(candidates, ResolveMonitorPortForHost);
        foreach (var (targetIp, targetPort) in planned)
        {
            bool isProbe = false;
            if (!allOpen && !_peerBreaker.TryEnter(targetIp, targetPort, out isProbe))
                continue;
            bool outcomeRecorded = false;
            try
            {
                using var reqCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                reqCts.CancelAfter(TimeSpan.FromMilliseconds(planned.Count > 1 ? 2500 : 4500));
                var res = await _controlClient.ReportHostContributionAsync(
                    report,
                    hostIp: targetIp,
                    monitorPort: targetPort,
                    bearerToken: freshToken,
                    ct: reqCts.Token).ConfigureAwait(false);
                if (res.StatusCode == 401)
                {
                    _peerBreaker.RecordFailure(targetIp, targetPort, 401);
                    outcomeRecorded = true;
                    HandleRemoteAuth401(targetIp, res.Error, freshToken);
                    return false;
                }
                if (res.Ok)
                {
                    _consecutivePairing401Count = 0;
                    _firstPairing401Utc = DateTime.MinValue;
                    _peerBreaker.RecordSuccess(targetIp, targetPort);
                    outcomeRecorded = true;
                    return true;
                }
                _peerBreaker.RecordFailure(targetIp, targetPort, res.StatusCode > 0 ? res.StatusCode : null);
                outcomeRecorded = true;
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                break;
            }
            catch
            {
                _peerBreaker.RecordFailure(targetIp, targetPort, null);
                outcomeRecorded = true;
            }
            finally
            {
                if (isProbe && !outcomeRecorded)
                    _peerBreaker.ReleaseHalfOpenProbe(targetIp, targetPort);
            }
        }
        return false;
    }

    private string? ResolveFreshRemoteToken()
    {
        try
        {
            string stored = (_ofloStore.LoadSecrets().PairedHostToken ?? "").Trim();
            if (!string.IsNullOrEmpty(stored))
            {
                _remoteGatewayToken = stored;
                return stored;
            }
        }
        catch { }
        return string.IsNullOrWhiteSpace(_remoteGatewayToken) ? null : _remoteGatewayToken.Trim();
    }

    private void TriggerBackgroundHostContributionReport(OfloConfig cfg, bool contribute)
    {
        if (cfg.LanHost == null) return;
        string? token = ResolveFreshRemoteToken();
        if (string.IsNullOrWhiteSpace(token)) return;
        if (Interlocked.CompareExchange(ref _hostContributionInFlight, 1, 0) != 0) return;
        var candidates = ResolveServerCandidateIps(cfg);
        if (candidates.Count == 0 && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip))
            candidates.Add(cfg.LanHost.Ip.Trim());
        _lastHostContributionReportUtc = DateTime.UtcNow;
        _lastReportedContributeState = contribute;

        _ = Task.Run(async () =>
        {
            try
            {
                var report = BuildHostContributionReport(cfg, contribute);
                var (planned, allOpen) = SelectPeersWithCircuitBreaker(candidates, ResolveMonitorPortForHost);
                foreach (var (targetIp, targetPort) in planned)
                {
                    bool isProbe = false;
                    if (!allOpen && !_peerBreaker.TryEnter(targetIp, targetPort, out isProbe))
                        continue;
                    bool outcomeRecorded = false;
                    try
                    {
                        using var reqCts = CancellationTokenSource.CreateLinkedTokenSource(_cts.Token);
                        reqCts.CancelAfter(TimeSpan.FromMilliseconds(2500));
                        var res = await _controlClient.ReportHostContributionAsync(
                            report,
                            hostIp: targetIp,
                            monitorPort: targetPort,
                            bearerToken: token,
                            ct: reqCts.Token).ConfigureAwait(false);
                        if (res.StatusCode == 401)
                        {
                            _peerBreaker.RecordFailure(targetIp, targetPort, 401);
                            outcomeRecorded = true;
                            HandleRemoteAuth401(targetIp, res.Error, token);
                            break;
                        }
                        if (res.Ok)
                        {
                            _consecutivePairing401Count = 0;
                            _firstPairing401Utc = DateTime.MinValue;
                            _peerBreaker.RecordSuccess(targetIp, targetPort);
                            outcomeRecorded = true;
                            break;
                        }
                        _peerBreaker.RecordFailure(targetIp, targetPort, res.StatusCode > 0 ? res.StatusCode : null);
                        outcomeRecorded = true;
                    }
                    catch
                    {
                        _peerBreaker.RecordFailure(targetIp, targetPort, null);
                        outcomeRecorded = true;
                    }
                    finally
                    {
                        if (isProbe && !outcomeRecorded)
                            _peerBreaker.ReleaseHalfOpenProbe(targetIp, targetPort);
                    }
                }
            }
            catch { }
            finally
            {
                Interlocked.Exchange(ref _hostContributionInFlight, 0);
            }
        });
    }

    private bool HandleRemoteAuth401(
        string serverIp,
        string? errorBody,
        string? rejectedToken = null,
        bool allowImmediateUnpairOverride = false)
    {
        if (!string.IsNullOrWhiteSpace(errorBody)
            && errorBody.Contains("host_token_not_configured", StringComparison.OrdinalIgnoreCase))
        {
            _lastAuthRejected = true;
            _lastRemoteError = "Reconnecting to Server PC (initializing)...";
            return false;
        }

        bool explicitRevoke = allowImmediateUnpairOverride
            || (!string.IsNullOrWhiteSpace(errorBody)
                && (errorBody.Contains("client_unpaired", StringComparison.OrdinalIgnoreCase)
                    || errorBody.Contains("token_revoked", StringComparison.OrdinalIgnoreCase)));
        if (explicitRevoke)
        {
            HandleRemoteUnpairedByServer(serverIp, "Unpaired by Server PC.", rejectedToken);
            return true;
        }

        if (_consecutivePairing401Count == 0)
            _firstPairing401Utc = DateTime.UtcNow;
        _consecutivePairing401Count++;
        if (_consecutivePairing401Count >= 5 && (DateTime.UtcNow - _firstPairing401Utc).TotalSeconds >= 15.0)
        {
            HandleRemoteUnpairedByServer(serverIp, "Unpaired by Server PC.", rejectedToken);
            return true;
        }

        _lastAuthRejected = true;
        _lastRemoteError = "Reconnecting to Server PC (auth retry)...";
        return false;
    }

    private void HandleRemoteUnpairedByServer(string serverIp, string? reason, string? rejectedToken = null)
    {
        try
        {
            var cur = _ofloStore.Load();
            if (cur.LanHost == null) return;
            // Guard against stale in-flight polls from before a fresh ClaimPairAsync wiping a newer pairing
            if (!string.IsNullOrWhiteSpace(rejectedToken))
            {
                string currentToken = (_ofloStore.LoadSecrets().PairedHostToken ?? "").Trim();
                if (!string.IsNullOrEmpty(currentToken)
                    && !string.Equals(currentToken, rejectedToken.Trim(), StringComparison.Ordinal))
                {
                    return;
                }
            }
            _ofloStore.UnpairClient(projectCompatFiles: true);
        }
        catch { return; }

        _remoteGatewayToken = null;
        _activeServerHost = "";
        _lastRemoteSnap = null;
        _lastRemoteSnapUtc = DateTime.MinValue;
        _lastReportedContributeState = null;
        _lastRemotePairStatusCheckUtc = DateTime.MinValue;
        _lastConfigLoadUtc = DateTime.MinValue;
        _lastAuthRejected = true;
        _lastRemoteError = string.IsNullOrWhiteSpace(reason) ? "Unpaired by Server PC." : reason;
        RemotePairingRevoked?.Invoke(serverIp, _lastRemoteError);
    }

    private Task<bool> CheckRemotePairingAliveAsync(string serverIp, int monitorPort)
        => CheckRemotePairingAliveAcrossCandidatesAsync(new[] { serverIp }, _ => monitorPort);

    private async Task<bool> CheckRemotePairingAliveAcrossCandidatesAsync(
        IReadOnlyList<string> candidateIps,
        Func<string, int> portResolver)
    {
        if (RemoteStatsFetcherOverride != null && RemotePairStatusCheckerOverride == null)
            return true;
        if ((DateTime.UtcNow - _lastRemotePairStatusCheckUtc).TotalSeconds < 2.0)
            return true;
        _lastRemotePairStatusCheckUtc = DateTime.UtcNow;

        string? activeToken = ResolveFreshRemoteToken();
        if (RemotePairStatusCheckerOverride != null)
        {
            foreach (var ip in candidateIps)
            {
                int port = portResolver(ip);
                int? overrideStatus = await RemotePairStatusCheckerOverride(ip, port, activeToken, _cts.Token);
                if (overrideStatus == 401)
                {
                    HandleRemoteAuth401(ip, "client_unpaired", activeToken, allowImmediateUnpairOverride: true);
                    return false;
                }
                if (overrideStatus is >= 200 and < 300)
                    return true;
            }
            return true;
        }

        if (string.IsNullOrWhiteSpace(activeToken))
            return true;

        var curCfg = _ofloStore.Load();
        foreach (var serverIp in candidateIps)
        {
            int monitorPort = portResolver(serverIp);
            try
            {
                using var reqCts = CancellationTokenSource.CreateLinkedTokenSource(_cts.Token);
                reqCts.CancelAfter(TimeSpan.FromMilliseconds(2500));
                using var req = new HttpRequestMessage(HttpMethod.Get, $"http://{serverIp}:{monitorPort}/oflo/pair/status");
                req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", activeToken);
                using var resp = await _http.SendAsync(req, reqCts.Token).ConfigureAwait(false);
                int code = (int)resp.StatusCode;
                if (code == 401)
                {
                    string errBody = "";
                    try { errBody = await resp.Content.ReadAsStringAsync(reqCts.Token).ConfigureAwait(false); } catch { }
                    if (HandleRemoteAuth401(serverIp, errBody, activeToken))
                        return false;
                    return true;
                }
                if (resp.IsSuccessStatusCode)
                {
                    _consecutivePairing401Count = 0;
                    _firstPairing401Utc = DateTime.MinValue;
                    try
                    {
                        string raw = await resp.Content.ReadAsStringAsync(reqCts.Token).ConfigureAwait(false);
                        var parsed = JsonSerializer.Deserialize<PairStatusResponse>(raw);
                        if (parsed?.LanIps is { Length: > 0 })
                            IngestDiscoveredServerLanIps(parsed.LanIps, curCfg);
                    }
                    catch { }
                    return true;
                }
                if (code == 404)
                {
                    // Older Server PC without /oflo/pair/status: verify token via /oflo/config
                    using var cfgReq = new HttpRequestMessage(HttpMethod.Get, $"http://{serverIp}:{monitorPort}/oflo/config");
                    cfgReq.Headers.Authorization = new AuthenticationHeaderValue("Bearer", activeToken);
                    using var cfgResp = await _http.SendAsync(cfgReq, reqCts.Token).ConfigureAwait(false);
                    if ((int)cfgResp.StatusCode == 401)
                    {
                        string cfgErrBody = "";
                        try { cfgErrBody = await cfgResp.Content.ReadAsStringAsync(reqCts.Token).ConfigureAwait(false); } catch { }
                        if (HandleRemoteAuth401(serverIp, cfgErrBody, activeToken))
                            return false;
                        return true;
                    }
                    if (cfgResp.IsSuccessStatusCode)
                    {
                        _consecutivePairing401Count = 0;
                        _firstPairing401Utc = DateTime.MinValue;
                        return true;
                    }
                }
            }
            catch { }
        }

        return true;
    }

    private void TeardownHostServer()
    {
        LanStatsServer? old;
        lock (_hostServerLock)
        {
            old = Interlocked.Exchange(ref _hostServer, null);
        }
        if (old != null)
        {
            try { old.Dispose(); }
            catch (Exception ex) { _log.Log("TeardownHostServer.Dispose", ex); }
        }
    }

    private (List<(string Host, int Port)> Candidates, bool AllOpen) SelectPeersWithCircuitBreaker(
        IReadOnlyList<string> candidates,
        Func<string, int> portResolver)
    {
        var eligible = new List<(string Host, int Port)>();
        var skipped = new List<(string Host, int Port, DateTimeOffset OpenUntilUtc)>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (var raw in candidates)
        {
            string host = (raw ?? string.Empty).Trim();
            if (string.IsNullOrEmpty(host)) continue;
            int port = portResolver(host);
            string dedupeKey = $"{host}:{port}";
            if (!seen.Add(dedupeKey)) continue;

            if (!_peerBreaker.IsOpen(host, port))
            {
                eligible.Add((host, port));
            }
            else
            {
                skipped.Add((host, port, _peerBreaker.GetOpenUntilUtc(host, port)));
            }
        }

        if (eligible.Count > 0)
            return (eligible, false);

        // All candidates are currently open: allow fallback attempts ordered by earliest backoff expiry.
        skipped.Sort(static (a, b) => a.OpenUntilUtc.CompareTo(b.OpenUntilUtc));
        var fallback = new List<(string Host, int Port)>(skipped.Count);
        foreach (var item in skipped)
            fallback.Add((item.Host, item.Port));
        return (fallback, true);
    }

    public void ReloadOfloConfig()
    {
        _lastConfigLoadUtc = DateTime.MinValue;
        _peerBreaker.ResetAll();
        _lastAuthRejected = false;
        _splitBrainMissStreak = 0;
        _lastSplitBrainHealUtc = DateTime.MinValue;
        _lastServerRediscoveryUtc = DateTime.MinValue;
        RefreshRemoteConfigIfNeeded();
        var cfg = _ofloStore.Load();
        string reloadIdentity =
            $"{cfg.Role}|{cfg.LanHost?.Ip ?? ""}|{cfg.LanHost?.MonitorPort ?? 0}|{cfg.NetworkLinkMode}|{cfg.Cluster?.NodeMode}|{cfg.Cluster?.TransportMode}";
        bool topologyChanged = _lastReloadIdentity != null
            && !string.Equals(_lastReloadIdentity, reloadIdentity, StringComparison.OrdinalIgnoreCase);
        _lastReloadIdentity = reloadIdentity;

        if (topologyChanged)
        {
            _activeServerHost = "";
            _lastRemoteSnap = null;
            _lastRemoteSnapUtc = DateTime.MinValue;
            _consecutiveRemoteFailures = 0;
            _lastSyncedRemoteConfigVersion = 0;
            var nextRole = ControlPlaneRoleExtensions.FromOfloConfig(cfg);
            if (!nextRole.RunsLocalControlDaemon())
                ClearLiveControlSnapshot();
        }

        if (OfloConfigStore.UsesRemoteServerEngine(cfg))
        {
            TeardownHostServer();
            return;
        }

        bool isServerCoordinator = cfg.Role == OfloRole.Host || OfloConfigStore.IsClusterServer(cfg);
        if (isServerCoordinator && Volatile.Read(ref _hostServer) == null)
        {
            PromoteToHostMode();
        }
    }

    public void Start()
    {
        var cfg = _ofloStore.Load();
        bool isServerCoordinator = cfg.Role == OfloRole.Host || OfloConfigStore.IsClusterServer(cfg);
        if (isServerCoordinator)
        {
            PromoteToHostMode();
        }
        else if (!OfloConfigStore.UsesRemoteServerEngine(cfg))
        {
            string trainStateDir = Path.Combine(_ofloStore.ResolveTrainingDir(cfg), "state");
            if (Directory.Exists(trainStateDir))
                PromoteToHostMode();
        }
        NetworkChange.NetworkAvailabilityChanged += OnNetworkChanged;
        NetworkChange.NetworkAddressChanged += OnNetworkChanged;
        _ = Task.Run(() => PollLoopAsync(_cts.Token));
        StartControlPlaneSseLoop();
    }

    private void StartControlPlaneSseLoop()
    {
        if (Interlocked.CompareExchange(ref _sseLoopStarted, 1, 0) != 0) return;
        _ = Task.Run(async () =>
        {
            while (!_cts.IsCancellationRequested && Volatile.Read(ref _disposed) == 0)
            {
                var cfg = _ofloStore.Load();
                var role = ControlPlaneRoleExtensions.FromOfloConfig(cfg);
                if (!role.RunsLocalControlDaemon())
                {
                    ClearLiveControlSnapshot();
                    try { await Task.Delay(2000, _cts.Token).ConfigureAwait(false); }
                    catch (OperationCanceledException) { break; }
                    continue;
                }

                int port = cfg.Cluster?.CoordinatorPort is >= 1024 and <= 65535
                    ? cfg.Cluster.CoordinatorPort
                    : ClusterConfigDto.DefaultCoordinatorPort;
                string token = _ofloStore.EnsureHostAuthToken();
                try
                {
                    await OfloControlClient.SubscribeControlEventsAsync(
                        baseUrl: $"http://127.0.0.1:{port}",
                        bearerToken: token,
                        onEvent: ApplyControlPlaneEvent,
                        ct: _cts.Token,
                        lastEventIdGetter: () => _lastSseEventId,
                        lastEventIdSetter: id => _lastSseEventId = id).ConfigureAwait(false);
                }
                catch (OperationCanceledException) { break; }
                catch { }

                try { await Task.Delay(1500, _cts.Token).ConfigureAwait(false); }
                catch (OperationCanceledException) { break; }
            }
        }, _cts.Token);
    }

    private void OnNetworkChanged(object? sender, EventArgs e)
    {
        if (_cts.IsCancellationRequested || Volatile.Read(ref _disposed) != 0) return;
        CancellationTokenSource linkedCts;
        lock (_netChangeDebounceLock)
        {
            try { _netChangeDebounceCts?.Cancel(); } catch { }
            try { _netChangeDebounceCts?.Dispose(); } catch { }
            _netChangeDebounceCts = CancellationTokenSource.CreateLinkedTokenSource(_cts.Token);
            linkedCts = _netChangeDebounceCts;
        }
        var token = linkedCts.Token;
        _ = Task.Run(async () =>
        {
            try
            {
                await Task.Delay(400, token).ConfigureAwait(false);
                Domain.LanAddressPolicy.InvalidateInterfaceCache();
                _peerBreaker.ResetAll();
                _lastServerRediscoveryUtc = DateTime.MinValue;
                _lastSplitBrainHealUtc = DateTime.MinValue;
                var daemon = ResolveClusterDaemon();
                if (daemon != null)
                {
                    try { await daemon.NotifyNetworkRefreshAsync(token).ConfigureAwait(false); }
                    catch { }
                }
                await PollOnceAsync().ConfigureAwait(false);
            }
            catch (OperationCanceledException) { }
            catch (Exception ex) { _log.Log("OnNetworkChanged", ex); }
        });
    }

    public static bool LoadPersistedContinuousMode()
    {
        lock (PrefsLock)
        {
            if (_cachedPersistedContinuous.HasValue) return _cachedPersistedContinuous.Value;
            try
            {
                if (AtomicFileStore.TryReadJsonDocumentWithRecovery(
                        PrefsPath,
                        out var doc,
                        out bool recoveredFromBackup,
                        out string? err)
                    && doc != null)
                {
                    using (doc)
                    {
                        if (recoveredFromBackup)
                            StaticLog.Log("LoadPersistedContinuousMode", null, $"Recovered monitor-prefs.json from .bak ({PrefsPath})");

                        if (doc.RootElement.TryGetProperty("continuousEnabled", out var ce)
                            && (ce.ValueKind == JsonValueKind.True || ce.ValueKind == JsonValueKind.False))
                        {
                            _cachedPersistedContinuous = ce.GetBoolean();
                            return _cachedPersistedContinuous.Value;
                        }
                    }
                }
                else if (!string.IsNullOrWhiteSpace(err))
                {
                    StaticLog.Log("LoadPersistedContinuousMode", null, err);
                }
            }
            catch (Exception ex)
            {
                StaticLog.Log("LoadPersistedContinuousMode", ex);
            }
            _cachedPersistedContinuous = false;
            return false;
        }
    }

    public static void SavePersistedContinuousMode(bool enabled)
    {
        lock (PrefsLock)
        {
            if (_cachedPersistedContinuous.HasValue && _cachedPersistedContinuous.Value == enabled) return;
            _cachedPersistedContinuous = enabled;
            try
            {
                var json = JsonSerializer.Serialize(new
                {
                    continuousEnabled = enabled,
                    updatedUtc = DateTimeOffset.UtcNow.ToString("o")
                });
                AtomicFileStore.WriteTextAtomic(PrefsPath, json, AtomicFileStore.IsValidJson);
            }
            catch (Exception ex)
            {
                StaticLog.Log("SavePersistedContinuousMode", ex);
            }
        }
    }

    private void SyncActiveModelCacheIfChanged(TrainingStatus? ts)
    {
        if (ts == null) return;
        var digest = (ts.ActiveModelDigest ?? "").Trim();
        if (string.IsNullOrEmpty(digest)) return;
        if (string.Equals(_lastSyncedModelDigest, digest, StringComparison.Ordinal)) return;

        try
        {
            string existing = "";
            if (AtomicFileStore.TryReadJsonDocumentWithRecovery(ClientActiveModelPath, out var doc, out _, out _)
                && doc != null)
            {
                using (doc)
                {
                    if (doc.RootElement.TryGetProperty("digest", out var d) && d.ValueKind == JsonValueKind.String)
                        existing = (d.GetString() ?? "").Trim();
                }
            }
            _lastSyncedModelDigest = digest;
            if (string.Equals(existing, digest, StringComparison.Ordinal)) return;

            var activeTag = _ofloStore.Load().ActiveModel.Tag;
            string modelTag = !string.IsNullOrWhiteSpace(activeTag)
                ? activeTag
                : (!string.IsNullOrWhiteSpace(ts.BaseModelTag) ? ts.BaseModelTag : "");

            var payload = JsonSerializer.Serialize(new
            {
                model = modelTag,
                version = string.IsNullOrWhiteSpace(ts.ActiveVersion) ? "base" : ts.ActiveVersion,
                digest,
                syncedUtc = DateTimeOffset.UtcNow.ToString("o")
            }, AtomicFileStore.IndentedJsonOptions);
            AtomicFileStore.WriteTextAtomic(ClientActiveModelPath, payload, AtomicFileStore.IsValidJson);
        }
        catch (Exception ex)
        {
            _log.Log("SyncActiveModelCache", ex);
        }
    }

    internal static bool IsRouterHealthServerResponse(string? json)
    {
        if (string.IsNullOrWhiteSpace(json)) return false;
        try
        {
            using var doc = JsonDocument.Parse(TelemetryStore.StripUtf8Bom(json));
            if (doc.RootElement.ValueKind != JsonValueKind.Object) return false;
            return doc.RootElement.TryGetProperty("router", out var routerProp)
                && routerProp.ValueKind == JsonValueKind.String
                && !string.IsNullOrWhiteSpace(routerProp.GetString());
        }
        catch
        {
            return false;
        }
    }

    internal static async Task<bool> ShouldPromoteToHostModeAsync(
        HttpClient http,
        string routerHealthUrl,
        Func<bool> hasLoraStateDir,
        CancellationToken ct = default)
    {
        if (hasLoraStateDir()) return true;
        try
        {
            using var resp = await http.GetAsync(routerHealthUrl, ct);
            if (!resp.IsSuccessStatusCode) return false;
            var body = await resp.Content.ReadAsStringAsync(ct);
            return IsRouterHealthServerResponse(body);
        }
        catch
        {
            return false;
        }
    }

    private void PromoteToHostMode()
    {
        if (Volatile.Read(ref _disposed) != 0 || Volatile.Read(ref _hostServer) != null) return;
        lock (_hostServerLock)
        {
            if (Volatile.Read(ref _disposed) != 0 || _hostServer != null) return;
            LanStatsServer? srv = null;
            try
            {
                var pairing = _pairingManager ?? new LanPairingManager(_ofloStore);
                _pairingManager = pairing;
                srv = new LanStatsServer(
                    _localStore,
                    LanStatsServer.DefaultPort,
                    enableBackgroundServices: true,
                    lossHistoryOverride: null,
                    ofloConfigStore: _ofloStore,
                    pairingManager: pairing,
                    modelCatalog: _modelCatalog,
                    engineOrchestrator: _engineOrchestrator);
                ApplyHostServicesToServer(srv);
                if (FirewallEnsureOverride != null)
                    srv.FirewallEnsureOverride = FirewallEnsureOverride;
                srv.Start();
                Interlocked.Exchange(ref _hostServer, srv);
            }
            catch (Exception ex)
            {
                if (srv != null)
                {
                    try { srv.Dispose(); } catch { }
                }
                _log.Log("PromoteToHostMode", ex);
            }
        }
    }

    private async Task TryPromoteToHostModeAsync(CancellationToken ct)
    {
        var cfg = _ofloStore.Load();
        if (OfloConfigStore.UsesRemoteServerEngine(cfg))
        {
            TeardownHostServer();
            return;
        }
        if (Volatile.Read(ref _hostServer) != null) return;
        if (cfg.Role == OfloRole.Host || OfloConfigStore.IsClusterServer(cfg))
        {
            PromoteToHostMode();
            return;
        }
        string trainStateDir = Path.Combine(_ofloStore.ResolveTrainingDir(cfg), "state");
        bool isHost = await ShouldPromoteToHostModeAsync(
            _routerHttp,
            "http://127.0.0.1:11434/router/health",
            () => Directory.Exists(trainStateDir),
            ct);
        if (isHost)
        {
            PromoteToHostMode();
        }
    }

    private int ResolveMonitorPortForHost(string host)
    {
        var cfg = _ofloStore.Load();
        if (cfg.LanHost != null
            && string.Equals(cfg.LanHost.Ip, host, StringComparison.OrdinalIgnoreCase)
            && cfg.LanHost.MonitorPort is >= 1 and <= 65535)
        {
            return cfg.LanHost.MonitorPort;
        }
        return LanStatsServer.DefaultPort;
    }

    private void TriggerRemoteConfigSync(string hostIp, int monitorPort, long expectedMinVersion)
    {
        if (Interlocked.CompareExchange(ref _configSyncInFlight, 1, 0) != 0) return;
        _ = Task.Run(async () =>
        {
            try
            {
                await SyncRemoteConfigOnceAsync(hostIp, monitorPort, expectedMinVersion, _cts.Token);
            }
            catch { }
            finally
            {
                Interlocked.Exchange(ref _configSyncInFlight, 0);
            }
        });
    }

    internal async Task<bool> SyncRemoteConfigOnceAsync(
        string hostIp,
        int monitorPort,
        long expectedMinVersion,
        CancellationToken ct = default)
    {
        var local = _ofloStore.Load();
        if (!OfloConfigStore.UsesRemoteServerEngine(local))
            return false;

        var res = await _controlClient.GetConfigAsync(hostIp, monitorPort, _remoteGatewayToken, ct);
        if (!res.Ok || res.Data == null)
            return false;

        var remote = res.Data;
        bool localIsNewer = local.ConfigVersion > remote.ConfigVersion
            || (local.ConfigVersion == remote.ConfigVersion && local.UpdatedUtc > remote.UpdatedUtc);
        var merged = OfloConfigStore.MergeRemoteHostConfig(local, remote);

        var (saved, _) = _ofloStore.SaveConfig(merged, projectCompatFiles: true, origin: ConfigSaveOrigin.RemoteSync);
        _lastSyncedRemoteConfigVersion = remote.ConfigVersion > 0
            ? remote.ConfigVersion
            : expectedMinVersion;

        if (localIsNewer && OfloConfigStore.UsesRemoteServerEngine(local))
        {
            // Push locally saved Client / Cluster Host settings that were changed while Server PC was unreachable
            _ = Task.Run(async () =>
            {
                try
                {
                    if (local.Routing != null)
                        await _controlClient.SetRoutingModeAsync(local.Routing, hostIp, monitorPort, _remoteGatewayToken, ct).ConfigureAwait(false);
                    if (local.Training != null)
                        await _controlClient.ApplyTrainingConfigAsync(local.Training, hostIp, monitorPort, _remoteGatewayToken, ct).ConfigureAwait(false);
                    if (local.Cluster?.Training != null)
                    {
                        var updatedRemote = await _controlClient.ApplyClusterTrainingConfigAsync(
                            local.Cluster.Training, hostIp, monitorPort, _remoteGatewayToken, ct).ConfigureAwait(false);
                        if (updatedRemote != null)
                        {
                            var latestLocal = _ofloStore.Load();
                            var reconciled = OfloConfigStore.MergeRemoteHostConfig(latestLocal, updatedRemote);
                            var (reconciledSaved, _) = _ofloStore.SaveConfig(reconciled, projectCompatFiles: true, origin: ConfigSaveOrigin.RemoteSync);
                            if (updatedRemote.ConfigVersion > 0)
                                _lastSyncedRemoteConfigVersion = updatedRemote.ConfigVersion;
                            RemoteConfigSynced?.Invoke(reconciledSaved);
                        }
                    }
                }
                catch { }
            }, ct);
        }

        RemoteConfigSynced?.Invoke(saved);
        return true;
    }

    public static bool IsRemoteHostSnapshot(StatsSnapshot? snap)
    {
        if (snap == null) return false;
        return snap.SourceKind == SnapshotSourceKind.RemoteLanHost;
    }

    /// <summary>
    /// Coalesced manual sync trigger (Bug 5 fix): if a poll is already in flight, queues a single
    /// follow-up pass (and invalidates caches when forceRefresh=true) instead of dropping the click.
    /// </summary>
    public void RequestSync(bool forceRefresh = true)
    {
        _ = RequestSyncAsync(forceRefresh);
    }

    public async Task<StatsSnapshot> RequestSyncAsync(bool forceRefresh = true)
    {
        if (forceRefresh)
        {
            _peerBreaker.ResetAll();
            Interlocked.Exchange(ref _syncForcePending, 1);
            _lastConfigLoadUtc = DateTime.MinValue;
            _lastLossSyncUtc = DateTime.MinValue;
        }
        Interlocked.Exchange(ref _syncPending, 1);

        if (Interlocked.CompareExchange(ref _pollInFlight, 1, 0) != 0)
        {
            // A poll is already running; await its completion cleanly instead of spin-waiting.
            Task<StatsSnapshot>? waitTask;
            lock (_pollWaitLock)
            {
                if (Volatile.Read(ref _pollInFlight) != 0)
                {
                    _activePollTcs ??= new TaskCompletionSource<StatsSnapshot>(TaskCreationOptions.RunContinuationsAsynchronously);
                    waitTask = _activePollTcs.Task;
                }
                else
                {
                    waitTask = null;
                }
            }
            if (waitTask != null)
            {
                try { return await waitTask.WaitAsync(_cts.Token).ConfigureAwait(false); }
                catch (OperationCanceledException) { return Latest; }
            }
            return Latest;
        }

        return await RunPollDrainingCoalescedAsync();
    }

    public async Task<StatsSnapshot> PollOnceAsync()
    {
        if (Interlocked.CompareExchange(ref _pollInFlight, 1, 0) != 0)
            return Latest;
        return await RunPollDrainingCoalescedAsync();
    }

    private async Task<StatsSnapshot> RunPollDrainingCoalescedAsync()
    {
        try
        {
            while (true)
            {
                Interlocked.Exchange(ref _syncPending, 0);
                if (Interlocked.Exchange(ref _syncForcePending, 0) != 0)
                {
                    _lastConfigLoadUtc = DateTime.MinValue;
                    _lastLossSyncUtc = DateTime.MinValue;
                    try { ForceRefreshRequested?.Invoke(); } catch { }
                }

                await ExecuteSinglePollPassAsync();

                if (Volatile.Read(ref _syncPending) == 0 || _cts.IsCancellationRequested)
                    break;
            }
            return Latest;
        }
        finally
        {
            TaskCompletionSource<StatsSnapshot>? waiter;
            lock (_pollWaitLock)
            {
                waiter = _activePollTcs;
                _activePollTcs = null;
                Interlocked.Exchange(ref _pollInFlight, 0);
            }
            waiter?.TrySetResult(Latest);
        }
    }

    private async Task ExecuteSinglePollPassAsync()
    {
        if (PollOverrideAsync != null)
        {
            var custom = await PollOverrideAsync(_cts.Token);
            Latest = custom;
            SnapshotUpdated?.Invoke(custom);
            return;
        }

        // Honor explicit Host / Cluster Server role immediately and NEVER promote when UsesRemoteServerEngine(cfg).
        await TryPromoteToHostModeAsync(_cts.Token);

        StatsSnapshot snap;
        var hostSrv = Volatile.Read(ref _hostServer);
        if (hostSrv != null)
        {
            snap = hostSrv.GetSnapshot();
            snap.SourceKind = SnapshotSourceKind.Local;
            _activeServerHost = "127.0.0.1";
        }
        else
        {
            snap = await FetchFromHostOrFallbackAsync();
            if (IsRemoteHostSnapshot(snap))
            {
                SyncActiveModelCacheIfChanged(snap.TrainingStatus);
                _lossHistory.IngestTrainingStatus(snap.TrainingStatus);
                if ((DateTime.UtcNow - _lastLossSyncUtc).TotalSeconds >= 15)
                {
                    _lastLossSyncUtc = DateTime.UtcNow;
                    _ = Task.Run(() => SyncLossHistoryAsync());
                }

                // Auto-sync updated active model, slots, and training config whenever Server/Host bumps ConfigVersion
                if (snap.ConfigVersion > 0 && !string.IsNullOrWhiteSpace(_lastRemoteHostIp))
                {
                    var localCfg = _ofloStore.Load();
                    bool shouldSync = OfloConfigStore.IsClusterConsumerHost(localCfg)
                        ? (_lastSyncedRemoteConfigVersion == 0 || snap.ConfigVersion != _lastSyncedRemoteConfigVersion)
                        : (snap.ConfigVersion > localCfg.ConfigVersion
                           || (_lastSyncedRemoteConfigVersion > 0 && snap.ConfigVersion > _lastSyncedRemoteConfigVersion));
                    if (shouldSync)
                    {
                        string syncHost = _lastRemoteHostIp!;
                        int syncPort = ResolveMonitorPortForHost(syncHost);
                        TriggerRemoteConfigSync(syncHost, syncPort, snap.ConfigVersion);
                    }
                }
            }
        }
        var pollCfg = _ofloStore.Load();
        var clusterTask = RefreshLiveClusterStatusForPollAsync(snap, pollCfg);
        var routerTask = ProbeRouterStatusAsync(snap);
        var controlTask = RefreshLiveControlSnapshotIfStaleAsync(pollCfg);
        await Task.WhenAll(clusterTask, routerTask, controlTask);
        if (snap.ContributingNodes is { Count: > 1 })
            snap.ContributingNodes = ClusterTelemetryFormatter.DeduplicateContributingNodes(snap.ContributingNodes);
        var routerSnap = routerTask.Result;
        _latestRouterStatus = routerSnap;
        snap.RouterStatus = routerSnap;
        await EvaluateConnectionHealthAndSelfHealAsync(snap, pollCfg);
        var connectivityRole = ControlPlaneRoleExtensions.FromOfloConfig(pollCfg);
        var ctrlSnap = Volatile.Read(ref _latestControlSnapshot);
        snap.ServerOnline = ResolveServerOnline(
            connectivityRole,
            ctrlSnap,
            snap.ServerOnline,
            routerSnap,
            LatestConnectionHealth,
            isCachedFallback: snap.SourceKind == SnapshotSourceKind.CachedFallback);
        if (routerSnap != null && snap.CurrentTps <= 0.1 && routerSnap.Mtp != null && routerSnap.Mtp.StrataDecodeTps > 0.1)
            snap.CurrentTps = routerSnap.Mtp.StrataDecodeTps;
        Latest = snap;
        SnapshotUpdated?.Invoke(snap);
    }

    private async Task PollLoopAsync(CancellationToken ct)
    {
        while (!ct.IsCancellationRequested)
        {
            try
            {
                await PollOnceAsync();
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                break;
            }
            catch (Exception ex)
            {
                _log.Log("PollLoop", ex);
            }

            try { await Task.Delay(1000, ct); }
            catch (OperationCanceledException) { break; }
        }
    }

    private async Task<RouterStatusSnapshot?> ProbeRouterStatusAsync(StatsSnapshot snap)
    {
        var candidates = new List<string>();
        var cfg = _ofloStore.Load();
        bool usesRemote = OfloConfigStore.UsesRemoteServerEngine(cfg);
        if (Volatile.Read(ref _hostServer) != null)
        {
            candidates.Add("127.0.0.1");
        }
        else
        {
            if (!string.IsNullOrWhiteSpace(_activeServerHost))
                candidates.Add(_activeServerHost);
            foreach (var h in ResolveServerCandidateIps(cfg))
            {
                if (!string.IsNullOrWhiteSpace(h) && !candidates.Contains(h))
                    candidates.Add(h);
            }
            if (usesRemote && !string.Equals(cfg.LanHost?.Ip, "127.0.0.1", StringComparison.OrdinalIgnoreCase))
                candidates.RemoveAll(h => string.Equals(h, "127.0.0.1", StringComparison.OrdinalIgnoreCase));
        }

        int routerPort = (Volatile.Read(ref _hostServer) != null || !usesRemote)
            ? 11434
            : (cfg.LanHost?.RouterPort is >= 1 and <= 65535 ? cfg.LanHost.RouterPort : 11434);
        var (planned, allOpen) = SelectPeersWithCircuitBreaker(candidates, _ => routerPort);
        foreach (var (host, port) in planned)
        {
            bool isProbe = false;
            if (!allOpen && !_peerBreaker.TryEnter(host, port, out isProbe))
                continue;
            bool outcomeRecorded = false;
            try
            {
                using var resp = await _routerHttp.GetAsync($"http://{host}:{port}/router/status", _cts.Token);
                if (!resp.IsSuccessStatusCode)
                {
                    _peerBreaker.RecordFailure(host, port, (int)resp.StatusCode);
                    outcomeRecorded = true;
                    continue;
                }
                var json = await resp.Content.ReadAsStringAsync(_cts.Token);
                var parsed = JsonSerializer.Deserialize<RouterStatusSnapshot>(json);
                if (parsed != null && parsed.MaxSlots > 0)
                {
                    _peerBreaker.RecordSuccess(host, port);
                    outcomeRecorded = true;
                    _activeServerHost = host;
                    return parsed;
                }
            }
            catch (OperationCanceledException) when (_cts.IsCancellationRequested)
            {
                break;
            }
            catch (Exception ex)
            {
                _peerBreaker.RecordFailure(host, port, null);
                outcomeRecorded = true;
                _log.Log("ProbeRouterStatus", ex, host);
            }
            finally
            {
                if (isProbe && !outcomeRecorded)
                    _peerBreaker.ReleaseHalfOpenProbe(host, port);
            }
        }
        return null;
    }

    private static bool MatchesLocalHostNode(
        ContributingGpuNodeDto? node,
        string localHostNodeId,
        string localMachineName,
        string? localClusterIp = null)
    {
        if (node == null) return false;
        if (string.Equals(node.Role, "server", StringComparison.OrdinalIgnoreCase))
            return false;

        if (!string.IsNullOrWhiteSpace(node.NodeId)
            && !string.IsNullOrWhiteSpace(localHostNodeId)
            && string.Equals(node.NodeId.Trim(), localHostNodeId.Trim(), StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        string nodeKey = ClusterTelemetryFormatter.GetCanonicalMachineKey(node);
        string localMachineKey = ClusterTelemetryFormatter.StripNodeIdentityPrefix(localMachineName);
        string localIdKey = ClusterTelemetryFormatter.StripNodeIdentityPrefix(localHostNodeId);
        if (!string.IsNullOrEmpty(nodeKey)
            && ((!string.IsNullOrEmpty(localMachineKey) && string.Equals(nodeKey, localMachineKey, StringComparison.OrdinalIgnoreCase))
                || (!string.IsNullOrEmpty(localIdKey) && string.Equals(nodeKey, localIdKey, StringComparison.OrdinalIgnoreCase))))
        {
            return true;
        }

        string cleanLocalIp = (localClusterIp ?? "").Trim();
        if (!string.IsNullOrEmpty(cleanLocalIp)
            && !string.Equals(cleanLocalIp, "127.0.0.1", StringComparison.Ordinal)
            && !string.IsNullOrWhiteSpace(node.PreferredIp)
            && string.Equals(node.PreferredIp.Trim(), cleanLocalIp, StringComparison.OrdinalIgnoreCase)
            && (string.Equals(node.Role, "host", StringComparison.OrdinalIgnoreCase)
                || System.Net.IPAddress.TryParse(nodeKey, out _)))
        {
            return true;
        }

        return false;
    }

    private StatsSnapshot ApplyClusterHostContributionProjection(StatsSnapshot remote, OfloConfig cfg, bool contribute)
    {
        string localMachine = !string.IsNullOrWhiteSpace(cfg.MachineName)
            ? cfg.MachineName.Trim()
            : Environment.MachineName;
        string localNodeId = BuildLocalHostNodeId(cfg);
        string localIp = ResolveBestLocalClusterIp(cfg);

        var existingNodes = ClusterTelemetryFormatter.DeduplicateContributingNodes(remote.ContributingNodes);

        if (!contribute)
        {
            // Contribute == OFF: STRICTLY exclude this local Host PC from ContributingNodes & pooled GPU!
            bool hadLocalHost = false;
            var filtered = new List<ContributingGpuNodeDto>(existingNodes.Count);
            foreach (var n in existingNodes)
            {
                if (MatchesLocalHostNode(n, localNodeId, localMachine, localIp))
                {
                    hadLocalHost = true;
                    continue;
                }
                filtered.Add(n with { IsLocalMachine = false });
            }

            filtered = ClusterTelemetryFormatter.DeduplicateContributingNodes(filtered);
            remote.ContributingNodes = filtered;
            if (hadLocalHost)
            {
                remote.Gpu = filtered.Count > 0
                    ? LanStatsServer.AggregatePooledGpu(filtered, new GpuInfo { Available = false })
                    : new GpuInfo { Available = false, Name = "Server GPU" };
            }
            return remote;
        }

        // Contribute == ON: normalize IsLocalMachine flags and overlay fresh 1s local GPU stats on THIS Host!
        bool alreadyIncludesThisHost = false;
        var freshLocalGpu = ProbeLocalGpuForContribution();
        var normalized = new List<ContributingGpuNodeDto>(existingNodes.Count + 2);
        foreach (var n in existingNodes)
        {
            bool isThisHost = MatchesLocalHostNode(n, localNodeId, localMachine, localIp);
            if (isThisHost)
            {
                alreadyIncludesThisHost = true;
                if (freshLocalGpu.Available && freshLocalGpu.VramTotalMb > 0)
                {
                    normalized.Add(n with
                    {
                        IsLocalMachine = true,
                        GpuName = !string.IsNullOrWhiteSpace(freshLocalGpu.Name) ? freshLocalGpu.Name.Trim() : n.GpuName,
                        UtilPct = Math.Clamp(freshLocalGpu.UtilizationPct, 0, 100),
                        VramUsedMb = Math.Clamp(freshLocalGpu.VramUsedMb, 0, Math.Max(0, freshLocalGpu.VramTotalMb)),
                        VramTotalMb = Math.Max(0L, freshLocalGpu.VramTotalMb),
                        PreferredIp = string.IsNullOrWhiteSpace(n.PreferredIp) ? localIp : n.PreferredIp
                    });
                    continue;
                }
            }
            normalized.Add(n with { IsLocalMachine = isThisHost });
        }

        if (alreadyIncludesThisHost)
        {
            normalized = ClusterTelemetryFormatter.DeduplicateContributingNodes(normalized);
            remote.ContributingNodes = normalized;
            remote.Gpu = LanStatsServer.AggregatePooledGpu(normalized, remote.Gpu);
            return remote;
        }

        // First poll before Server ingested our heartbeat (or Server didn't return ContributingNodes):
        // merge local Host GPU capacity cleanly once with zero double-counting.
        var localGpu = freshLocalGpu;
        if (localGpu.Available && localGpu.VramTotalMb > 0)
        {
            bool hasServerNode = normalized.Any(n => string.Equals(n.Role, "server", StringComparison.OrdinalIgnoreCase));
            if (!hasServerNode && remote.Gpu != null && remote.Gpu.Available && remote.Gpu.VramTotalMb > 0)
            {
                string srvName = !string.IsNullOrWhiteSpace(remote.ServerHost)
                    ? remote.ServerHost.Trim()
                    : (cfg.LanHost?.HostName ?? cfg.LanHost?.Ip ?? "Main Server");
                normalized.Add(new ContributingGpuNodeDto
                {
                    NodeId = $"server-{srvName.ToLowerInvariant()}",
                    MachineName = srvName,
                    Role = "server",
                    GpuName = remote.Gpu.Name,
                    VramTotalMb = remote.Gpu.VramTotalMb,
                    VramUsedMb = remote.Gpu.VramUsedMb,
                    RamTotalMb = 0,
                    UtilPct = Math.Clamp(remote.Gpu.UtilizationPct, 0, 100),
                    Online = true,
                    IsLocalMachine = false,
                    PreferredIp = (cfg.LanHost?.Ip ?? "").Trim()
                });
            }

            normalized.Add(new ContributingGpuNodeDto
            {
                NodeId = localNodeId,
                MachineName = localMachine,
                Role = "host",
                GpuName = localGpu.Name,
                VramTotalMb = Math.Max(0L, localGpu.VramTotalMb),
                VramUsedMb = Math.Clamp(localGpu.VramUsedMb, 0, Math.Max(0, localGpu.VramTotalMb)),
                RamTotalMb = ProbeLocalRamMb(),
                UtilPct = Math.Clamp(localGpu.UtilizationPct, 0, 100),
                Online = true,
                IsLocalMachine = true,
                PreferredIp = localIp
            });
            normalized = ClusterTelemetryFormatter.DeduplicateContributingNodes(normalized);
            remote.ContributingNodes = normalized;
            remote.Gpu = LanStatsServer.AggregatePooledGpu(normalized, localGpu);
        }
        else
        {
            remote.ContributingNodes = ClusterTelemetryFormatter.DeduplicateContributingNodes(normalized);
        }

        return remote;
    }

    private StatsSnapshot BuildDisconnectedClusterHostSnapshot(OfloConfig cfg, string reason)
    {
        string targetHost = cfg.LanHost != null
            ? (!string.IsNullOrWhiteSpace(cfg.LanHost.HostName) ? cfg.LanHost.HostName : cfg.LanHost.Ip)
            : "";
        bool showLocalContrib = cfg.LanHost != null
            && OfloConfigStore.IsClusterConsumerHost(cfg)
            && (cfg.Cluster ?? ClusterConfigDto.Default).ContributeHostHardware;
        GpuInfo gpu = new()
        {
            Available = false,
            Name = reason
        };
        var nodes = new List<ContributingGpuNodeDto>();
        if (showLocalContrib)
        {
            var localGpu = ProbeLocalGpuForContribution();
            if (localGpu.Available && localGpu.VramTotalMb > 0)
            {
                gpu = localGpu;
                string localMachine = !string.IsNullOrWhiteSpace(cfg.MachineName) ? cfg.MachineName.Trim() : Environment.MachineName;
                nodes.Add(new ContributingGpuNodeDto
                {
                    NodeId = BuildLocalHostNodeId(cfg),
                    MachineName = localMachine,
                    Role = "host",
                    GpuName = localGpu.Name,
                    VramTotalMb = Math.Max(0L, localGpu.VramTotalMb),
                    VramUsedMb = Math.Clamp(localGpu.VramUsedMb, 0, Math.Max(0, localGpu.VramTotalMb)),
                    RamTotalMb = ProbeLocalRamMb(),
                    UtilPct = Math.Clamp(localGpu.UtilizationPct, 0, 100),
                    Online = true,
                    IsLocalMachine = true,
                    PreferredIp = ResolveBestLocalClusterIp(cfg)
                });
            }
        }
        return new StatsSnapshot
        {
            GeneratedUtc = DateTime.UtcNow,
            Source = cfg.LanHost != null ? $"cluster-server-offline ({cfg.LanHost.Ip})" : "cluster-unpaired",
            SourceKind = SnapshotSourceKind.CachedFallback,
            ServerOnline = false,
            ServerHost = targetHost,
            MaxSlots = Math.Clamp(cfg.Slots.ResolvedCount, 1, 8),
            Gpu = gpu,
            LoadedModels = new List<OllamaModelInfo>(),
            ContributingNodes = nodes
        };
    }

    private async Task<StatsSnapshot?> FetchRemoteStatsSnapshotAsync(string host, int monitorPort)
    {
        var (snap, _) = await FetchRemoteStatsSnapshotWithStatusAsync(host, monitorPort).ConfigureAwait(false);
        return snap;
    }

    private async Task<(StatsSnapshot? Snapshot, int StatusCode)> FetchRemoteStatsSnapshotWithStatusAsync(string host, int monitorPort)
    {
        if (RemoteStatsFetcherOverride != null)
        {
            var custom = await RemoteStatsFetcherOverride(host, monitorPort, _remoteGatewayToken, _cts.Token).ConfigureAwait(false);
            return (custom, custom != null ? 200 : 0);
        }

        using var req = new HttpRequestMessage(HttpMethod.Get, $"http://{host}:{monitorPort}/stats");
        if (!string.IsNullOrWhiteSpace(_remoteGatewayToken))
            req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", _remoteGatewayToken);
        using var resp = await _http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, _cts.Token).ConfigureAwait(false);
        int statusCode = (int)resp.StatusCode;
        if (!resp.IsSuccessStatusCode)
            return (null, statusCode);

        await using var stream = await resp.Content.ReadAsStreamAsync(_cts.Token).ConfigureAwait(false);
        using var doc = await JsonDocument.ParseAsync(stream, cancellationToken: _cts.Token).ConfigureAwait(false);
        var snap = JsonSerializer.Deserialize<StatsSnapshot>(doc.RootElement);
        if (snap?.TrainingStatus != null
            && doc.RootElement.TryGetProperty("trainingStatus", out var tsEl)
            && tsEl.ValueKind == JsonValueKind.Object)
        {
            try
            {
                var telemetry = ClusterTrainingTelemetryStore.TryParseFromJsonElement(tsEl);
                if (telemetry != null)
                    ClusterTrainingTelemetryStore.Attach(snap.TrainingStatus, telemetry);
            }
            catch (Exception ex)
            {
                _log.Log("FetchRemoteStats.Telemetry", ex, host);
            }
        }
        return (snap, statusCode);
    }

    private async Task<StatsSnapshot> FetchFromHostOrFallbackAsync()
    {
        RefreshRemoteConfigIfNeeded();
        var ofloCfg = _ofloStore.Load();
        bool isClusterHost = OfloConfigStore.IsClusterConsumerHost(ofloCfg);
        bool contributeHost = (ofloCfg.Cluster ?? ClusterConfigDto.Default).ContributeHostHardware;

        if (isClusterHost)
        {
            if (OfloConfigStore.ResolveEngineTargetMode(ofloCfg) != EngineTargetMode.ClientPaired
                || ofloCfg.LanHost == null)
            {
                _activeServerHost = "";
                return BuildDisconnectedClusterHostSnapshot(ofloCfg, "Waiting for Main Server PC connection");
            }

            // Push Host contribution status to Main Server PC:
            // - Immediately on state transitions (e.g. startup/connect or OFF <-> ON toggle)
            // - Throttled every ~5s while Contribute=ON (to keep Server's 30s TTL & live VRAM fresh)
            bool stateChanged = !_lastReportedContributeState.HasValue
                || _lastReportedContributeState.Value != contributeHost;
            double secsSinceReport = (DateTime.UtcNow - _lastHostContributionReportUtc).TotalSeconds;
            if (stateChanged)
            {
                try
                {
                    await NotifyHostContributionChangedAsync(ofloCfg, _cts.Token);
                }
                catch (Exception ex)
                {
                    if (!_cts.IsCancellationRequested) _log.Log("FetchFromHost.NotifyContribution", ex);
                }
            }
            else if (contributeHost && secsSinceReport >= 2.0)
            {
                TriggerBackgroundHostContributionReport(ofloCfg, true);
            }
            else if (!contributeHost && secsSinceReport >= 15.0)
            {
                TriggerBackgroundHostContributionReport(ofloCfg, false);
            }

            var candidateIps = ResolveServerCandidateIps(ofloCfg);
            if (candidateIps.Count == 0)
                candidateIps.Add(ofloCfg.LanHost.Ip);

            string primaryServerIp = candidateIps[0];
            if (!await CheckRemotePairingAliveAcrossCandidatesAsync(candidateIps, ResolveMonitorPortForHost))
            {
                var unpairedCfg = _ofloStore.Load();
                return BuildDisconnectedClusterHostSnapshot(unpairedCfg, "Unpaired by Main Server PC");
            }

            var (plannedCluster, allClusterOpen) = SelectPeersWithCircuitBreaker(candidateIps, ResolveMonitorPortForHost);
            string lastAttemptErr = "";
            foreach (var (candidateIp, monitorPort) in plannedCluster)
            {
                bool isProbe = false;
                if (!allClusterOpen && !_peerBreaker.TryEnter(candidateIp, monitorPort, out isProbe))
                    continue;
                bool outcomeRecorded = false;
                try
                {
                    var sw = Stopwatch.StartNew();
                    var (remote, statusCode) = await FetchRemoteStatsSnapshotWithStatusAsync(candidateIp, monitorPort);
                    sw.Stop();
                    if (remote != null)
                    {
                        _peerBreaker.RecordSuccess(candidateIp, monitorPort);
                        outcomeRecorded = true;
                        string prevHost = _activeServerHost;
                        _consecutiveRemoteFailures = 0;
                        _firstRemoteFailureUtc = DateTime.MinValue;
                        _lastAuthRejected = false;
                        _lastRemoteError = "";
                        _lastRemoteRttMs = Math.Round(sw.Elapsed.TotalMilliseconds, 1);
                        _lastRemoteHostIp = candidateIp;
                        _activeServerHost = candidateIp;
                        if (!string.IsNullOrEmpty(prevHost)
                            && !string.Equals(prevHost, candidateIp, StringComparison.OrdinalIgnoreCase))
                        {
                            _lastSelfHealAction = $"Failed over seamlessly from {prevHost} to {candidateIp}";
                        }
                        if (remote.ServerLanIps is { Count: > 0 })
                            IngestDiscoveredServerLanIps(remote.ServerLanIps, ofloCfg);
                        remote.Source = $"lan-host ({candidateIp})";
                        remote.SourceKind = SnapshotSourceKind.RemoteLanHost;
                        _lastRawRemoteContributingNodes = remote.ContributingNodes?.ToList();
                        remote = ApplyClusterHostContributionProjection(remote, ofloCfg, contributeHost);
                        _lastRemoteSnap = remote;
                        _lastRemoteSnapUtc = DateTime.UtcNow;
                        TriggerBackgroundTelemetrySync(candidateIp);
                        return remote;
                    }
                    lastAttemptErr = statusCode > 0
                        ? $"HTTP {statusCode} from {candidateIp}:{monitorPort}"
                        : $"No response from {candidateIp}:{monitorPort}";
                    _peerBreaker.RecordFailure(candidateIp, monitorPort, statusCode > 0 ? statusCode : null);
                    outcomeRecorded = true;
                }
                catch (OperationCanceledException) when (_cts.IsCancellationRequested)
                {
                    break;
                }
                catch (Exception ex)
                {
                    lastAttemptErr = $"{candidateIp}:{monitorPort} — {ex.Message}";
                    _peerBreaker.RecordFailure(candidateIp, monitorPort, null);
                    outcomeRecorded = true;
                    _log.Log("FetchFromHost.ClusterPeer", ex, $"{candidateIp}:{monitorPort}");
                }
                finally
                {
                    if (isProbe && !outcomeRecorded)
                        _peerBreaker.ReleaseHalfOpenProbe(candidateIp, monitorPort);
                }
            }

            if (_consecutiveRemoteFailures == 0)
                _firstRemoteFailureUtc = DateTime.UtcNow;
            _consecutiveRemoteFailures++;
            _lastRemoteError = string.IsNullOrWhiteSpace(lastAttemptErr)
                ? $"Main Server PC unreachable ({primaryServerIp})"
                : lastAttemptErr;

            // Self-heal: when ALL known IPs fail, attempt LAN/Ethernet auto-rediscovery and retry once immediately.
            if (_consecutiveRemoteFailures >= 2)
            {
                string? healedIp = await TrySelfHealRediscoverServerAsync(ofloCfg).ConfigureAwait(false);
                if (!string.IsNullOrWhiteSpace(healedIp))
                {
                    try
                    {
                        int healedPort = ResolveMonitorPortForHost(healedIp);
                        var (healedRemote, _) = await FetchRemoteStatsSnapshotWithStatusAsync(healedIp, healedPort).ConfigureAwait(false);
                        if (healedRemote != null)
                        {
                            _consecutiveRemoteFailures = 0;
                            _firstRemoteFailureUtc = DateTime.MinValue;
                            _lastRemoteError = "";
                            _lastRemoteHostIp = healedIp;
                            _activeServerHost = healedIp;
                            if (healedRemote.ServerLanIps is { Count: > 0 })
                                IngestDiscoveredServerLanIps(healedRemote.ServerLanIps, ofloCfg);
                            healedRemote.Source = $"lan-host ({healedIp})";
                            healedRemote.SourceKind = SnapshotSourceKind.RemoteLanHost;
                            _lastRawRemoteContributingNodes = healedRemote.ContributingNodes?.ToList();
                            healedRemote = ApplyClusterHostContributionProjection(healedRemote, ofloCfg, contributeHost);
                            _lastRemoteSnap = healedRemote;
                            _lastRemoteSnapUtc = DateTime.UtcNow;
                            return healedRemote;
                        }
                    }
                    catch { }
                }
            }

            // Short jitter grace (<=2 misses / <8s) so brief Wi-Fi hiccups don't flicker, without masking
            // genuine disconnects for 25s as "Connected".
            if (_lastRemoteSnap != null
                && _lastReportedContributeState == contributeHost
                && _consecutiveRemoteFailures < 3
                && (DateTime.UtcNow - _firstRemoteFailureUtc).TotalSeconds < 8)
            {
                return _lastRemoteSnap;
            }

            // NEVER leak local PC nvidia-smi GPU metrics when Server PC is unreachable!
            return BuildDisconnectedClusterHostSnapshot(ofloCfg, $"Server PC unreachable ({primaryServerIp})");
        }

        var hosts = ResolveServerCandidateIps(ofloCfg);
        if (hosts.Count == 0 && _remoteHosts.Length > 0)
            hosts = _remoteHosts.ToList();
        if (ofloCfg.Role == OfloRole.Client && ofloCfg.LanHost != null && !string.IsNullOrWhiteSpace(ofloCfg.LanHost.Ip))
        {
            var clientCandidates = hosts.Count > 0 ? hosts : new List<string> { ofloCfg.LanHost.Ip };
            if (!await CheckRemotePairingAliveAcrossCandidatesAsync(clientCandidates, ResolveMonitorPortForHost))
            {
                _activeServerHost = "";
                return BuildDisconnectedClusterHostSnapshot(_ofloStore.Load(), "Unpaired by GPU Server");
            }
        }
        var (plannedHosts, allHostsOpen) = SelectPeersWithCircuitBreaker(hosts, ResolveMonitorPortForHost);
        foreach (var (host, monitorPort) in plannedHosts)
        {
            bool isProbe = false;
            if (!allHostsOpen && !_peerBreaker.TryEnter(host, monitorPort, out isProbe))
                continue;
            bool outcomeRecorded = false;
            try
            {
                var sw = Stopwatch.StartNew();
                var (remote, statusCode) = await FetchRemoteStatsSnapshotWithStatusAsync(host, monitorPort);
                sw.Stop();
                if (remote != null)
                {
                    _peerBreaker.RecordSuccess(host, monitorPort);
                    outcomeRecorded = true;
                    _consecutiveRemoteFailures = 0;
                    _lastAuthRejected = false;
                    _lastRemoteError = "";
                    _lastRemoteRttMs = Math.Round(sw.Elapsed.TotalMilliseconds, 1);
                    _lastRemoteHostIp = host;
                    _activeServerHost = host;
                    if (remote.ServerLanIps is { Count: > 0 })
                        IngestDiscoveredServerLanIps(remote.ServerLanIps, ofloCfg);
                    remote.Source = $"lan-host ({host})";
                    remote.SourceKind = SnapshotSourceKind.RemoteLanHost;
                    _lastRemoteSnap = remote;
                    _lastRemoteSnapUtc = DateTime.UtcNow;
                    TriggerBackgroundTelemetrySync(host);
                    return remote;
                }
                _peerBreaker.RecordFailure(host, monitorPort, statusCode > 0 ? statusCode : null);
                outcomeRecorded = true;
            }
            catch (OperationCanceledException) when (_cts.IsCancellationRequested)
            {
                break;
            }
            catch (Exception ex)
            {
                _lastRemoteError = $"{host}:{monitorPort} — {ex.Message}";
                _peerBreaker.RecordFailure(host, monitorPort, null);
                outcomeRecorded = true;
                _log.Log("FetchFromHost.LanPeer", ex, $"{host}:{monitorPort}");
            }
            finally
            {
                if (isProbe && !outcomeRecorded)
                    _peerBreaker.ReleaseHalfOpenProbe(host, monitorPort);
            }
        }

        // Optional HTTPS cloud gateway fallback (when off-LAN)
        if (!string.IsNullOrWhiteSpace(_remoteGatewayUrl))
        {
            try
            {
                using var req = new HttpRequestMessage(HttpMethod.Get, $"{_remoteGatewayUrl}/stats");
                if (!string.IsNullOrWhiteSpace(_remoteGatewayToken))
                    req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", _remoteGatewayToken);
                using var resp = await _http.SendAsync(req, _cts.Token);
                if (resp.IsSuccessStatusCode)
                {
                    var json = await resp.Content.ReadAsStringAsync(_cts.Token);
                    var remote = JsonSerializer.Deserialize<StatsSnapshot>(json);
                    if (remote != null)
                    {
                        _consecutiveRemoteFailures = 0;
                        remote.Source = "remote-cloud";
                        remote.SourceKind = SnapshotSourceKind.RemoteLanHost;
                        _lastRemoteSnap = remote;
                        _lastRemoteSnapUtc = DateTime.UtcNow;
                        return remote;
                    }
                }
            }
            catch (OperationCanceledException) when (_cts.IsCancellationRequested) { }
            catch (Exception ex)
            {
                _log.Log("FetchFromHost.Gateway", ex);
            }
        }

        _consecutiveRemoteFailures++;
        if (_lastRemoteSnap != null && _consecutiveRemoteFailures < 3 && (DateTime.UtcNow - _lastRemoteSnapUtc).TotalSeconds < 6)
        {
            return _lastRemoteSnap;
        }

        if (ofloCfg.Role == OfloRole.Client && ofloCfg.LanHost != null && !string.IsNullOrWhiteSpace(ofloCfg.LanHost.Ip))
        {
            // Paired Client PCs whose Main Server is unreachable must NOT fall back to local 127.0.0.1 Ollama.
            return BuildDisconnectedClusterHostSnapshot(ofloCfg, $"Main Server PC unreachable ({ofloCfg.LanHost.Ip})");
        }

        // Fallback: Host monitor isn't reachable — poll local/LAN Ollama /api/ps directly + show local telemetry
        bool ollamaUp = false;
        string activeHost = hosts.Count > 0 ? hosts[0] : "127.0.0.1";
        var models = new List<OllamaModelInfo>();
        var (plannedOllama, allOllamaOpen) = SelectPeersWithCircuitBreaker(hosts, _ => 11434);
        foreach (var (host, port) in plannedOllama)
        {
            bool isProbe = false;
            if (!allOllamaOpen && !_peerBreaker.TryEnter(host, port, out isProbe))
                continue;
            bool outcomeRecorded = false;
            try
            {
                var psJson = await _http.GetStringAsync($"http://{host}:{port}/api/ps", _cts.Token);
                _peerBreaker.RecordSuccess(host, port);
                outcomeRecorded = true;
                ollamaUp = true;
                activeHost = host;
                models = LanStatsServer.ParseOllamaPs(psJson);
                break;
            }
            catch (OperationCanceledException) when (_cts.IsCancellationRequested)
            {
                break;
            }
            catch (Exception ex)
            {
                _peerBreaker.RecordFailure(host, port, null);
                outcomeRecorded = true;
                _log.Log("FetchFromHost.OllamaFallback", ex, host);
            }
            finally
            {
                if (isProbe && !outcomeRecorded)
                    _peerBreaker.ReleaseHalfOpenProbe(host, port);
            }
        }
        _localStore.SampleTick(new GpuInfo());
        var fallback = _localStore.BuildSnapshot($"local-fallback ({activeHost})", activeHost, ollamaUp, new GpuInfo(), models);
        fallback.SourceKind = SnapshotSourceKind.CachedFallback;
        return fallback;
    }

    private void TriggerBackgroundTelemetrySync(string host)
    {
        if (Interlocked.CompareExchange(ref _syncInFlight, 1, 0) != 0) return;
        _ = Task.Run(async () =>
        {
            try { await SyncUnsentLocalTelemetryAsync(host); }
            catch (Exception ex)
            {
                if (!_cts.IsCancellationRequested) _log.Log("TriggerBackgroundTelemetrySync", ex, host);
            }
            finally { Interlocked.Exchange(ref _syncInFlight, 0); }
        });
    }

    private async Task SyncUnsentLocalTelemetryAsync(string host)
    {
        try
        {
            if (!File.Exists(_localTelemetryPath)) return;
            long len = new FileInfo(_localTelemetryPath).Length;
            if (len == _lastSyncedFileLen) return;
            List<string> pendingLines;
            using (var fs = new FileStream(_localTelemetryPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
            {
                if (_lastSyncedFileLen > 0 && len > _lastSyncedFileLen)
                {
                    fs.Seek(_lastSyncedFileLen, SeekOrigin.Begin);
                    using var sr = new StreamReader(fs, Encoding.UTF8);
                    var delta = await sr.ReadToEndAsync();
                    pendingLines = delta.Split(new[] { "\r\n", "\n" }, StringSplitOptions.RemoveEmptyEntries).ToList();
                }
                else
                {
                    using var sr = new StreamReader(fs, Encoding.UTF8);
                    var content = await sr.ReadToEndAsync();
                    var all = content.Split(new[] { "\r\n", "\n" }, StringSplitOptions.RemoveEmptyEntries);
                    if (_lastSyncedFileLen < 0 && _syncedLineCount == 0 && all.Length > 25)
                        _syncedLineCount = all.Length - 25;
                    if (all.Length < _syncedLineCount) _syncedLineCount = 0;
                    pendingLines = all.Skip(_syncedLineCount).ToList();
                }
            }
            int monitorPort = ResolveMonitorPortForHost(host);
            for (int i = 0; i < pendingLines.Count; i++)
            {
                if (_cts.IsCancellationRequested) return;
                var line = TelemetryStore.StripUtf8Bom(pendingLines[i]).Trim();
                if (string.IsNullOrEmpty(line)) continue;
                using var body = new StringContent(line, Encoding.UTF8, "application/json");
                using var resp = await _syncHttp.PostAsync($"http://{host}:{monitorPort}/ingest/finish", body, _cts.Token);
                if (!resp.IsSuccessStatusCode) return;
                _syncedLineCount++;
            }
            _lastSyncedFileLen = len;
        }
        catch (OperationCanceledException) when (_cts.IsCancellationRequested) { }
        catch (Exception ex)
        {
            _log.Log("SyncUnsentLocalTelemetry", ex, host);
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;

        NetworkChange.NetworkAvailabilityChanged -= OnNetworkChanged;
        NetworkChange.NetworkAddressChanged -= OnNetworkChanged;
        try { _cts.Cancel(); } catch { }
        TeardownHostServer();
        if (_ownsControlClient)
        {
            try { _controlClient.Dispose(); } catch { }
        }
        try { _http.Dispose(); } catch { }
        try { _syncHttp.Dispose(); } catch { }
        try { _routerHttp.Dispose(); } catch { }
        try { _cts.Dispose(); } catch { }
    }
}
