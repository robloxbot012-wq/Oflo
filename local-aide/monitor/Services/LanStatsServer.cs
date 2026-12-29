using System;
using System.Buffers;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

public sealed class LanStatsServer : IDisposable
{
    public const int DefaultPort = 11435;
    internal const int MaxRequestBytes = 512 * 1024;
    internal const int MaxHeaderBytes = 32 * 1024;
    internal const long MaxUpdatePushBytes = 350L * 1024 * 1024;
    internal const int MaxSampleBodyBytes = 64 * 1024;
    private static readonly UTF8Encoding Utf8NoBom = AtomicFileStore.Utf8NoBom;
    private static readonly JsonSerializerOptions IndentedJsonOpts = AtomicFileStore.IndentedJsonOptions;
    private static readonly byte[] ChunkedCrlf = Encoding.ASCII.GetBytes("\r\n");
    private static readonly byte[] ChunkedFinal = Encoding.ASCII.GetBytes("0\r\n\r\n");
    private static readonly TimeSpan ResponseWriteTimeout = TimeSpan.FromSeconds(5);

    private readonly TelemetryStore _store;
    private readonly int _port;
    private readonly bool _enableBackgroundServices;
    private readonly HttpClient _http = new() { Timeout = TimeSpan.FromSeconds(2) };
    private readonly CancellationTokenSource _cts = new();
    private readonly SemaphoreSlim _clientConcurrencyGate = new(64, 64);
    private TcpListener? _listener;
    private readonly object _sampleWriteLock = new();

    internal string? SampleInboxPathOverride { get; set; }
    internal string? TrainingStatusPathOverride { get; set; }
    internal string? LoraStateDirOverride { get; set; }
    internal Func<int, bool>? ProcessAliveCheckOverride { get; set; }
    internal Func<DateTimeOffset>? UtcNowOverride { get; set; }
    internal Func<bool, bool, (string HttpStatus, string JsonBody)>? TrainStartHandlerOverride { get; set; }
    internal Func<CancellationToken, Task<bool>>? RouterSlotsBusyProbeOverride { get; set; }
    internal Func<IPAddress?, IPAddress?>? RemoteIpResolverOverride { get; set; }
    internal Func<string, CancellationToken, Task<bool>>? EngineEnsureRunnerOverride { get; set; }
    internal Func<string?>? RustMcpExeResolverOverride { get; set; }
    internal Func<string>? EngineModeOverride { get; set; }
    internal Func<CancellationToken, Task<bool>>? InferenceHealthProbeOverride { get; set; }
    internal string RouterHealthUrlOverride { get; set; } = "http://127.0.0.1:11434/router/health";
    internal string EngineHealthUrlOverride { get; set; } = "http://127.0.0.1:11436/health";
    internal string RouterStatusUrlOverride { get; set; } = "http://127.0.0.1:11434/router/status";
    internal string ClusterDaemonBaseUrlOverride { get; set; } = "http://127.0.0.1:11438";
    internal Func<IPAddress?, bool>? PhysicalWiredNicCheckOverride { get; set; }
    internal Func<IReadOnlyList<ClusterPeerDto>?>? ClusterPeersProviderOverride { get; set; }
    internal Func<ClusterStatusSnapshot?>? ClusterStatusProviderOverride { get; set; }
    private readonly HttpClient _clusterProxyHttp = new() { Timeout = Timeout.InfiniteTimeSpan };
    private readonly HttpClient _clusterTrainHttp = new() { Timeout = Timeout.InfiniteTimeSpan };
    internal bool BackgroundServicesEnabled => _enableBackgroundServices;
    internal int BoundPort => (Volatile.Read(ref _listener)?.LocalEndpoint as IPEndPoint)?.Port ?? _port;

    internal sealed record RecordedHostContribution(
        HostContributionReportDto Report,
        DateTimeOffset RecordedUtc);

    internal static readonly TimeSpan HostContributionTtl = TimeSpan.FromSeconds(30);
    // Deprecated compatibility shim: Rust :11438 ClusterLeaseRegistry is authoritative; retained for legacy test callers.
    private readonly ConcurrentDictionary<string, RecordedHostContribution> _hostContributions =
        new(StringComparer.OrdinalIgnoreCase);
    private readonly ConcurrentDictionary<string, DateTimeOffset> _optedOutHosts =
        new(StringComparer.OrdinalIgnoreCase);
    private IReadOnlyList<ClusterPeerDto>? _cachedClusterPeers;
    private ClusterStatusSnapshot? _cachedClusterStatus;
    private DateTimeOffset _lastClusterPeerRefreshUtc = DateTimeOffset.MinValue;
    private int _clusterPeersMissStreak;
    private int _inferenceOnlineMissStreak;
    private volatile bool _llamaLoading;
    private double _prevLlamaPredTokens = -1;
    private double _prevLlamaPredSec = -1;
    private DateTimeOffset _prevLlamaMetricsUtc = DateTimeOffset.MinValue;
    private static readonly HttpClient LlamaMetricsHttp = new() { Timeout = TimeSpan.FromMilliseconds(600) };

    public OfloConfigStore? OfloConfigStore { get; set; }
    public LanPairingManager? PairingManager { get; set; }
    public OllamaCatalogService? OllamaCatalog { get; set; }
    public EngineOrchestratorService? EngineOrchestrator { get; set; }
    public AutoUpdateService? AutoUpdateService { get; set; }
    public Func<OfloConfig, TrainingAdvisorRecommendation>? TrainingAdvisorOverride { get; set; }
    public Func<TrainingSelectionConfig, (bool Ok, string Message, OfloConfig Config)>? TrainingApplyOverride { get; set; }

    private GpuInfo _latestGpu = new();
    internal GpuInfo LocalGpuForTesting
    {
        get => _latestGpu;
        set => _latestGpu = value ?? new GpuInfo();
    }
    private List<OllamaModelInfo> _latestModels = new();
    private bool _ollamaOnline;

    private readonly object _trainLock = new();
    private readonly LossHistoryStore _lossHistory;
    private int _launchedTrainPid;
    private long _lastInferenceActivityUtcTicks = DateTimeOffset.MinValue.UtcTicks;
    private ServerModeController _serverModeController = new();

    private static readonly TimeSpan StaleLockGracePeriod = TimeSpan.FromSeconds(15);
    private static readonly TimeSpan LlamaCrashLoopWindow = TimeSpan.FromMinutes(10);
    private const int LlamaCrashLoopThreshold = 3;

    private readonly object _watchdogLock = new();
    private readonly Queue<DateTimeOffset> _llamaFailureTimestamps = new();
    private int _consecutiveInferenceFailures;
    private int _inferenceRecoveryInFlight;
    private int _inferenceRecoveryAttempt;
    private DateTimeOffset _nextInferenceRecoveryAllowedUtc = DateTimeOffset.MinValue;
    private DateTimeOffset? _staleLockFirstObservedUtc;
    private Task? _lastAutoRecoveryTask;

    private readonly object _recoveryErrorLock = new();
    private string _lastRecoveryError = "";
    private readonly List<string> _recentRecoveryErrors = new();
    private readonly ConcurrentDictionary<string, long> _throttledRecoveryTicks = new(StringComparer.Ordinal);

    internal int ConsecutiveInferenceFailures => Volatile.Read(ref _consecutiveInferenceFailures);
    internal Task? LastAutoRecoveryTask => Volatile.Read(ref _lastAutoRecoveryTask);
    internal string LastRecoveryError
    {
        get { lock (_recoveryErrorLock) return _lastRecoveryError; }
    }
    internal IReadOnlyList<string> GetRecentRecoveryErrors()
    {
        lock (_recoveryErrorLock) return _recentRecoveryErrors.ToArray();
    }
    internal int RecentLlamaFailureCount
    {
        get
        {
            var now = UtcNow();
            lock (_watchdogLock)
            {
                PruneLlamaFailureWindowLocked(now);
                return _llamaFailureTimestamps.Count;
            }
        }
    }

    private DateTimeOffset GetLastInferenceActivityUtc()
        => new DateTimeOffset(Interlocked.Read(ref _lastInferenceActivityUtcTicks), TimeSpan.Zero);

    private void SetLastInferenceActivityUtc(DateTimeOffset utc)
        => Interlocked.Exchange(ref _lastInferenceActivityUtcTicks, utc.UtcTicks);

    private void RecordRecoveryError(string stage, Exception? ex, string? detail = null)
    {
        var msg = ex != null
            ? $"[{UtcNow():o}] {stage}: {ex.GetType().Name}: {ex.Message}{(string.IsNullOrWhiteSpace(detail) ? "" : $" ({detail})")}"
            : $"[{UtcNow():o}] {stage}: {detail ?? "unknown error"}";
        lock (_recoveryErrorLock)
        {
            _lastRecoveryError = msg;
            _recentRecoveryErrors.Add(msg);
            if (_recentRecoveryErrors.Count > 20)
                _recentRecoveryErrors.RemoveAt(0);
        }
        Trace.WriteLine($"[LanStatsServer] {msg}");
    }

    private void RecordRecoveryErrorThrottled(string stage, Exception? ex, string? detail = null, int minIntervalSeconds = 10)
    {
        string key = ex != null ? $"{stage}|{ex.GetType().Name}" : stage;
        long nowTicks = UtcNow().UtcTicks;
        long minTicks = TimeSpan.FromSeconds(Math.Max(1, minIntervalSeconds)).Ticks;
        if (_throttledRecoveryTicks.TryGetValue(key, out long prevTicks) && (nowTicks - prevTicks) < minTicks)
            return;

        if (_throttledRecoveryTicks.Count > 128)
            _throttledRecoveryTicks.Clear();

        _throttledRecoveryTicks[key] = nowTicks;
        RecordRecoveryError(stage, ex, detail);
    }

    internal static void MoveFileAtomicWithRetry(string tmpPath, string destPath, int maxAttempts = 5)
    {
        int attempts = Math.Max(1, maxAttempts);
        for (int attempt = 1; attempt <= attempts; attempt++)
        {
            try
            {
                File.Move(tmpPath, destPath, overwrite: true);
                return;
            }
            catch (Exception ex) when (
                (ex is IOException || ex is UnauthorizedAccessException)
                && ex is not FileNotFoundException
                && ex is not DirectoryNotFoundException
                && attempt < attempts)
            {
                Thread.Sleep(40 * attempt);
            }
        }
    }

    internal static async Task MoveFileAtomicWithRetryAsync(
        string tmpPath,
        string destPath,
        int maxAttempts = 5,
        CancellationToken ct = default)
    {
        int attempts = Math.Max(1, maxAttempts);
        for (int attempt = 1; attempt <= attempts; attempt++)
        {
            try
            {
                File.Move(tmpPath, destPath, overwrite: true);
                return;
            }
            catch (Exception ex) when (
                (ex is IOException || ex is UnauthorizedAccessException)
                && ex is not FileNotFoundException
                && ex is not DirectoryNotFoundException
                && attempt < attempts)
            {
                await Task.Delay(40 * attempt, ct).ConfigureAwait(false);
            }
        }
    }

    private void DeleteFileWithRetry(string path, int maxAttempts = 5)
    {
        int attempts = Math.Max(1, maxAttempts);
        for (int attempt = 1; attempt <= attempts; attempt++)
        {
            try
            {
                if (File.Exists(path))
                    File.Delete(path);
                return;
            }
            catch (Exception ex) when ((ex is IOException || ex is UnauthorizedAccessException) && attempt < attempts)
            {
                Thread.Sleep(40 * attempt);
            }
            catch (Exception ex)
            {
                RecordRecoveryError($"DeleteFileWithRetry({Path.GetFileName(path)})", ex);
                return;
            }
        }
    }

    internal async Task DeleteFileWithRetryAsync(string path, int maxAttempts = 5, CancellationToken ct = default)
    {
        int attempts = Math.Max(1, maxAttempts);
        for (int attempt = 1; attempt <= attempts; attempt++)
        {
            try
            {
                if (File.Exists(path))
                    File.Delete(path);
                return;
            }
            catch (Exception ex) when ((ex is IOException || ex is UnauthorizedAccessException) && attempt < attempts)
            {
                await Task.Delay(40 * attempt, ct).ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                RecordRecoveryError($"DeleteFileWithRetryAsync({Path.GetFileName(path)})", ex);
                return;
            }
        }
    }

    private static void TryCleanupTempFile(string tmpPath)
    {
        try
        {
            if (File.Exists(tmpPath)) File.Delete(tmpPath);
        }
        catch { }
    }

    private bool IsHostOrStandaloneRole()
    {
        var cfg = OfloConfigStore?.Load();
        if (cfg == null) return true;
        return cfg.Role == OfloRole.Host
            || cfg.Role == OfloRole.Standalone
            || OfloConfigStore.IsClusterServer(cfg);
    }

    private string ResolveTrainingRootDir()
    {
        if (OfloConfigStore != null)
            return OfloConfigStore.ResolveTrainingDir();
        string? env = Environment.GetEnvironmentVariable("OFLO_TRAINING_DIR")
                   ?? Environment.GetEnvironmentVariable("LOCAL_AIDE_TRAINING_DIR");
        if (!string.IsNullOrWhiteSpace(env)) return env;
        return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "oflo", "training");
    }

    private string EffectiveTrainingStateDir => LoraStateDirOverride ?? Path.Combine(ResolveTrainingRootDir(), "state");
    private string EffectiveTrainingStatusPath => TrainingStatusPathOverride ?? Path.Combine(EffectiveTrainingStateDir, "training-status.json");
    private string EffectiveContinuousModePath => Path.Combine(EffectiveTrainingStateDir, "continuous-mode.json");
    private string EffectiveContinuousMetricsPath => Path.Combine(EffectiveTrainingStateDir, "continuous-metrics.json");
    private string EffectiveStopFlagPath => Path.Combine(EffectiveTrainingStateDir, "stop-requested.flag");
    private string EffectiveActiveModelPath => Path.Combine(EffectiveTrainingStateDir, "active-model.json");
    private string EffectiveRunLockPath => Path.Combine(EffectiveTrainingStateDir, "run-lock.json");
    private string EffectivePauseForQueryPath => Path.Combine(EffectiveTrainingStateDir, "pause-for-query.json");
    private string EffectiveTrainingScriptPath => Path.Combine(ResolveTrainingRootDir(), "run-training.ps1");
    private string EffectiveTrainingWorkDir => ResolveTrainingRootDir();
    private string EffectiveTrainingLogsDir => Path.Combine(ResolveTrainingRootDir(), "logs");
    private string EffectiveIntelligenceReportPath => Path.Combine(ResolveTrainingRootDir(), "reports", "intelligence_latest.json");

    private DateTimeOffset UtcNow() => UtcNowOverride?.Invoke() ?? DateTimeOffset.UtcNow;

    internal readonly record struct TrainingLockState(
        bool ActiveLocked,
        bool PidAlive,
        int LivePid,
        bool PausedForQuery,
        string Reason);

    public LossHistoryStore LossHistory => _lossHistory;
    internal ServerModeController ServerModeController
    {
        get => _serverModeController;
        set => _serverModeController = value ?? new ServerModeController();
    }
    private static readonly JsonSerializerOptions _jsonOpts = new()
    {
        PropertyNameCaseInsensitive = true,
        NumberHandling = JsonNumberHandling.AllowReadingFromString
    };

    public LanStatsServer(
        TelemetryStore store,
        int port = DefaultPort,
        bool enableBackgroundServices = true,
        LossHistoryStore? lossHistoryOverride = null,
        OfloConfigStore? ofloConfigStore = null,
        LanPairingManager? pairingManager = null,
        OllamaCatalogService? ollamaCatalog = null,
        EngineOrchestratorService? engineOrchestrator = null)
    {
        _store = store;
        _port = port;
        _enableBackgroundServices = enableBackgroundServices;
        _lossHistory = lossHistoryOverride ?? new LossHistoryStore(isServerHost: true);
        OfloConfigStore = ofloConfigStore;
        PairingManager = pairingManager ?? (ofloConfigStore != null ? new LanPairingManager(ofloConfigStore) : null);
        OllamaCatalog = ollamaCatalog;
        EngineOrchestrator = engineOrchestrator;
    }

    public bool IsRunning => Volatile.Read(ref _listener) != null;

    public void Start()
    {
        if (!TryBindAndStartListenerOnce())
        {
            // Self-healing listener recovery: retry binding every 2s if port was briefly busy during restart.
            _ = Task.Run(() => EnsureListenerBoundLoopAsync(_cts.Token));
        }
        if (_enableBackgroundServices)
        {
            _ = Task.Run(() => HardwarePollLoopAsync(_cts.Token));
            _ = Task.Run(() => AutoResumeContinuousIfArmedAsync(_cts.Token));
            _ = Task.Run(() => IdleResumeWatchdogLoopAsync(_cts.Token));
        }
    }

    private bool TryBindAndStartListenerOnce()
    {
        try
        {
            var listener = new TcpListener(IPAddress.Any, _port);
            listener.Start();
            Volatile.Write(ref _listener, listener);
            _ = Task.Run(() => AcceptLoopAsync(_cts.Token));
            return true;
        }
        catch (Exception ex)
        {
            Volatile.Write(ref _listener, null);
            RecordRecoveryError("Start(TcpListener)", ex);
            return false;
        }
    }

    private async Task EnsureListenerBoundLoopAsync(CancellationToken ct)
    {
        while (!ct.IsCancellationRequested && Volatile.Read(ref _listener) == null)
        {
            try { await Task.Delay(2000, ct); } catch { break; }
            if (ct.IsCancellationRequested || Volatile.Read(ref _listener) != null) break;
            if (TryBindAndStartListenerOnce()) break;
        }
    }

    private (bool Enabled, string PauseReason) ReadContinuousModeState()
    {
        try
        {
            var path = EffectiveContinuousModePath;
            if (!AtomicFileStore.TryReadJsonDocumentWithRecovery(path, out var doc, out bool recovered, out string? err)
                || doc == null)
            {
                if (!string.IsNullOrWhiteSpace(err))
                    RecordRecoveryErrorThrottled("ReadContinuousModeState", null, err);
                return (false, "");
            }

            using (doc)
            {
                if (recovered)
                    RecordRecoveryErrorThrottled("ReadContinuousModeState.RecoveredFromBackup", null, path);

                bool enabled = doc.RootElement.TryGetProperty("continuousEnabled", out var ce)
                    && (ce.ValueKind == JsonValueKind.True || ce.ValueKind == JsonValueKind.False)
                    && ce.GetBoolean();
                string reason = doc.RootElement.TryGetProperty("pauseReason", out var pr) && pr.ValueKind == JsonValueKind.String
                    ? (pr.GetString() ?? "")
                    : "";
                return (enabled, reason);
            }
        }
        catch (Exception ex)
        {
            RecordRecoveryErrorThrottled("ReadContinuousModeState", ex);
        }
        return (false, "");
    }

    private bool ReadContinuousModeEnabled() => ReadContinuousModeState().Enabled;

    private void WriteContinuousModeEnabled(bool enabled)
    {
        try
        {
            var path = EffectiveContinuousModePath;
            var json = JsonSerializer.Serialize(new
            {
                continuousEnabled = enabled,
                updatedUtc = UtcNow().ToString("o")
            }, IndentedJsonOpts);
            AtomicFileStore.WriteTextAtomic(path, json, AtomicFileStore.IsValidJson);
        }
        catch (Exception ex)
        {
            RecordRecoveryError("WriteContinuousModeEnabled", ex);
        }
    }

    internal PauseForQueryState? ReadPauseForQueryState()
    {
        try
        {
            var path = EffectivePauseForQueryPath;
            if (!File.Exists(path)) return null;
            using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            using var sr = new StreamReader(fs, Utf8NoBom, detectEncodingFromByteOrderMarks: true);
            var raw = TelemetryStore.StripUtf8Bom(sr.ReadToEnd());
            if (string.IsNullOrWhiteSpace(raw)) return null;
            return JsonSerializer.Deserialize<PauseForQueryState>(raw, _jsonOpts);
        }
        catch (Exception ex)
        {
            RecordRecoveryErrorThrottled("ReadPauseForQueryState", ex);
            return null;
        }
    }

    private void WritePauseForQueryState(PauseForQueryState state)
    {
        var path = EffectivePauseForQueryPath;
        var json = JsonSerializer.Serialize(state, IndentedJsonOpts);
        AtomicFileStore.WriteTextAtomic(path, json, AtomicFileStore.IsValidJson);
    }

    private void DeletePauseForQueryState()
    {
        try
        {
            var path = EffectivePauseForQueryPath;
            if (File.Exists(path)) File.Delete(path);
        }
        catch { }
    }

    internal static DateTimeOffset ToShanghaiTime(DateTimeOffset utc)
    {
        try
        {
            var tz = TimeZoneInfo.FindSystemTimeZoneById("China Standard Time");
            return TimeZoneInfo.ConvertTime(utc, tz);
        }
        catch
        {
            return utc.ToOffset(TimeSpan.FromHours(8));
        }
    }

    internal static bool IsInNightlyTrainingWindow(DateTimeOffset utcNow)
    {
        var shanghai = ToShanghaiTime(utcNow);
        int hm = shanghai.Hour * 100 + shanghai.Minute;
        return hm >= 30 && hm < 550;
    }

    internal static bool IsBeforeNightlyWindowEnd(DateTimeOffset utcNow)
    {
        var shanghai = ToShanghaiTime(utcNow);
        int hm = shanghai.Hour * 100 + shanghai.Minute;
        return hm < 550;
    }

    private async Task AutoResumeContinuousIfArmedAsync(CancellationToken ct)
    {
        try
        {
            await Task.Delay(4000, ct);
            // Wait up to 30s for the configured training drive/directory to come online after Host reboot
            for (int i = 0; i < 13 && !ct.IsCancellationRequested; i++)
            {
                if (File.Exists(EffectiveTrainingScriptPath)) break;
                await Task.Delay(2000, ct);
            }
            if (ct.IsCancellationRequested) return;
            var (contEnabled, pauseReason) = ReadContinuousModeState();
            if (!contEnabled) return;
            if (string.Equals(pauseReason, "max_consecutive_rejections", StringComparison.OrdinalIgnoreCase)) return;
            if (File.Exists(EffectiveStopFlagPath)) return;
            if (File.Exists(EffectivePauseForQueryPath)) return;
            var cur = ReadTrainingStatus();
            if (string.Equals(cur.State, "paused_rejections", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(cur.LoopHealth, "paused_rejections", StringComparison.OrdinalIgnoreCase))
                return;
            var lockState = EvaluateTrainingLockState();
            if (!lockState.PidAlive)
            {
                HandleTrainStart(autoResume: true);
            }
        }
        catch { }
    }

    internal static long GetLocalTotalRamMb()
    {
        try
        {
            long bytes = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
            return bytes > 0 ? bytes / (1024L * 1024L) : 0;
        }
        catch
        {
            return 0;
        }
    }

    internal static string FormatShortGpuLabel(string? raw)
    {
        string s = (raw ?? "").Trim();
        if (string.IsNullOrEmpty(s)) return "GPU";
        if (s.StartsWith("NVIDIA GeForce ", StringComparison.OrdinalIgnoreCase))
            s = s["NVIDIA GeForce ".Length..].Trim();
        else if (s.StartsWith("NVIDIA ", StringComparison.OrdinalIgnoreCase))
            s = s["NVIDIA ".Length..].Trim();
        else if (s.StartsWith("AMD Radeon ", StringComparison.OrdinalIgnoreCase))
            s = s["AMD Radeon ".Length..].Trim();
        return string.IsNullOrEmpty(s) ? "GPU" : s;
    }

    public static GpuInfo AggregatePooledGpu(
        IReadOnlyList<ContributingGpuNodeDto>? nodes,
        GpuInfo? fallbackLocalGpu = null)
    {
        var fallback = fallbackLocalGpu ?? new GpuInfo();
        if (nodes == null || nodes.Count == 0)
            return fallback;

        var active = nodes
            .Where(n => n != null && n.Online && (n.VramTotalMb > 0 || !string.IsNullOrWhiteSpace(n.GpuName)))
            .ToList();
        if (active.Count == 0)
            return fallback;

        if (active.Count == 1)
        {
            var only = active[0];
            return new GpuInfo
            {
                Available = only.VramTotalMb > 0 || !string.IsNullOrWhiteSpace(only.GpuName),
                Name = string.IsNullOrWhiteSpace(only.GpuName) ? fallback.Name : only.GpuName.Trim(),
                VramTotalMb = (int)Math.Min(int.MaxValue, Math.Max(0L, only.VramTotalMb)),
                VramUsedMb = (int)Math.Min(int.MaxValue, Math.Max(0L, only.VramUsedMb)),
                UtilizationPct = Math.Clamp(only.UtilPct, 0, 100),
                TempC = only.IsLocalMachine && fallback.Available ? fallback.TempC : 0.0
            };
        }

        long totalVram = active.Sum(n => Math.Max(0L, n.VramTotalMb));
        long usedVram = active.Sum(n => Math.Clamp(n.VramUsedMb, 0L, Math.Max(0L, n.VramTotalMb)));
        double weightedUtil = totalVram > 0
            ? active.Sum(n => Math.Clamp(n.UtilPct, 0, 100) * (double)Math.Max(0L, n.VramTotalMb)) / totalVram
            : active.Average(n => Math.Clamp(n.UtilPct, 0, 100));

        var labels = active.Take(3).Select(n => FormatShortGpuLabel(n.GpuName)).ToList();
        string gpuList = string.Join(" + ", labels);
        if (active.Count > 3)
            gpuList += $" + {active.Count - 3} more";

        return new GpuInfo
        {
            Available = totalVram > 0 || active.Any(n => !string.IsNullOrWhiteSpace(n.GpuName)),
            Name = $"{active.Count} GPUs pooled ({gpuList})",
            VramTotalMb = (int)Math.Min(int.MaxValue, totalVram),
            VramUsedMb = (int)Math.Min(int.MaxValue, usedVram),
            UtilizationPct = Math.Clamp((int)Math.Round(weightedUtil), 0, 100),
            TempC = fallback.Available ? fallback.TempC : 0.0
        };
    }

    private void PruneExpiredHostContributions(DateTimeOffset now)
    {
        foreach (var kv in _hostContributions)
        {
            if ((now - kv.Value.RecordedUtc) > HostContributionTtl)
                _hostContributions.TryRemove(kv.Key, out _);
        }
        foreach (var kv in _optedOutHosts)
        {
            if ((now - kv.Value) > HostContributionTtl)
                _optedOutHosts.TryRemove(kv.Key, out _);
        }
    }

    private bool IsHostExplicitlyOptedOut(string? nodeId, string? machineName, string? lanIp, DateTimeOffset now)
    {
        if (!string.IsNullOrWhiteSpace(nodeId)
            && _optedOutHosts.TryGetValue(nodeId.Trim(), out var ts1)
            && (now - ts1) <= HostContributionTtl)
        {
            return true;
        }
        if (!string.IsNullOrWhiteSpace(machineName)
            && _optedOutHosts.TryGetValue($"name:{machineName.Trim()}", out var ts2)
            && (now - ts2) <= HostContributionTtl)
        {
            return true;
        }
        string canonMachine = ClusterTelemetryFormatter.StripNodeIdentityPrefix(machineName);
        if (!string.IsNullOrEmpty(canonMachine)
            && _optedOutHosts.TryGetValue($"name:{canonMachine}", out var ts2c)
            && (now - ts2c) <= HostContributionTtl)
        {
            return true;
        }
        string canonNode = ClusterTelemetryFormatter.StripNodeIdentityPrefix(nodeId);
        if (!string.IsNullOrEmpty(canonNode)
            && _optedOutHosts.TryGetValue($"name:{canonNode}", out var ts2n)
            && (now - ts2n) <= HostContributionTtl)
        {
            return true;
        }
        string cleanIp = (lanIp ?? "").Trim();
        if (!string.IsNullOrEmpty(cleanIp)
            && !string.Equals(cleanIp, "127.0.0.1", StringComparison.Ordinal)
            && _optedOutHosts.TryGetValue($"ip:{cleanIp}", out var ts3)
            && (now - ts3) <= HostContributionTtl)
        {
            return true;
        }
        return false;
    }

    internal List<ContributingGpuNodeDto> BuildClusterContributingNodes(OfloConfig? cfg)
    {
        var result = new List<ContributingGpuNodeDto>();
        if (!OfloConfigStore.IsClusterServer(cfg))
            return result;

        var now = UtcNow();
        PruneExpiredHostContributions(now);

        string serverMachine = !string.IsNullOrWhiteSpace(cfg?.MachineName)
            ? cfg!.MachineName.Trim()
            : Environment.MachineName;
        string serverNodeId = $"server-{serverMachine.ToLowerInvariant()}";
        string serverCanonicalKey = ClusterTelemetryFormatter.StripNodeIdentityPrefix(serverMachine);

        // Preferred authoritative source: live leases from Rust :11438 control plane
        var liveClusterStatus = ClusterStatusProviderOverride != null
            ? ClusterStatusProviderOverride()
            : Volatile.Read(ref _cachedClusterStatus);
        if (liveClusterStatus?.Leases is { Count: > 0 } liveLeases)
        {
            bool sawLeaseServer = false;

            foreach (var lease in liveLeases)
            {
                if (lease == null) continue;
                if (lease.LeaseState is ClusterLeaseState.Expired or ClusterLeaseState.OptedOut) continue;
                var cap = lease.Capability;
                if (cap != null && !cap.Online) continue;
                var nodeDto = ClusterTelemetryFormatter.FromLease(lease, serverMachine, serverNodeId);
                string nodeCanonicalKey = ClusterTelemetryFormatter.GetCanonicalMachineKey(nodeDto);
                bool isServerNode = string.Equals(nodeDto.Role, "server", StringComparison.OrdinalIgnoreCase)
                    || string.Equals(nodeDto.NodeId, serverNodeId, StringComparison.OrdinalIgnoreCase)
                    || (!string.IsNullOrEmpty(serverCanonicalKey)
                        && string.Equals(nodeCanonicalKey, serverCanonicalKey, StringComparison.OrdinalIgnoreCase));
                if (!isServerNode)
                {
                    if (string.Equals(nodeDto.Role, "host", StringComparison.OrdinalIgnoreCase)
                        && cap != null && !cap.ContributeHardware)
                    {
                        continue;
                    }
                    if (IsHostExplicitlyOptedOut(nodeDto.NodeId, nodeDto.MachineName, nodeDto.PreferredIp, now))
                        continue;
                }
                if (isServerNode)
                {
                    sawLeaseServer = true;
                    // Overlay fresh 1s local GPU telemetry on Server node while keeping live Rust worker phase/tier/errors
                    var leaseServer = (_latestGpu.Available || _latestGpu.VramTotalMb > 0)
                        ? nodeDto with
                        {
                            MachineName = serverMachine,
                            Role = "server",
                            GpuName = !string.IsNullOrWhiteSpace(_latestGpu.Name) ? _latestGpu.Name.Trim() : nodeDto.GpuName,
                            VramTotalMb = _latestGpu.VramTotalMb > 0 ? _latestGpu.VramTotalMb : nodeDto.VramTotalMb,
                            VramUsedMb = _latestGpu.VramTotalMb > 0 ? Math.Clamp(_latestGpu.VramUsedMb, 0L, _latestGpu.VramTotalMb) : nodeDto.VramUsedMb,
                            RamTotalMb = nodeDto.RamTotalMb > 0 ? nodeDto.RamTotalMb : GetLocalTotalRamMb(),
                            UtilPct = Math.Clamp(_latestGpu.UtilizationPct, 0, 100),
                            Online = true,
                            IsLocalMachine = true
                        }
                        : nodeDto with { MachineName = serverMachine, Role = "server", IsLocalMachine = true };
                    result.Add(leaseServer);
                }
                else
                {
                    result.Add(nodeDto);
                }
            }

            if (!sawLeaseServer && (_latestGpu.Available || _latestGpu.VramTotalMb > 0))
            {
                result.Add(new ContributingGpuNodeDto
                {
                    NodeId = serverNodeId,
                    MachineName = serverMachine,
                    Role = "server",
                    GpuName = !string.IsNullOrWhiteSpace(_latestGpu.Name) ? _latestGpu.Name.Trim() : "Server GPU",
                    VramTotalMb = Math.Max(0L, _latestGpu.VramTotalMb),
                    VramUsedMb = Math.Clamp(_latestGpu.VramUsedMb, 0, Math.Max(0, _latestGpu.VramTotalMb)),
                    RamTotalMb = GetLocalTotalRamMb(),
                    UtilPct = Math.Clamp(_latestGpu.UtilizationPct, 0, 100),
                    Online = true,
                    IsLocalMachine = true,
                    LeaseState = "active"
                });
            }

            return ClusterTelemetryFormatter.DeduplicateContributingNodes(
                MergeContainerDeviceTelemetryIntoNodes(result, liveClusterStatus?.Training?.Devices, serverMachine));
        }

        // Active contributing nodes strictly reflect lease_registry.active_leases(now) (plus local server GPU).
        // Passive unleased _hostContributions are NEVER included here; they are exposed solely in
        // BuildConfiguredPendingNodes() so active VRAM and compute pools are never inflated.
        if (_latestGpu.Available || _latestGpu.VramTotalMb > 0)
        {
            result.Add(new ContributingGpuNodeDto
            {
                NodeId = serverNodeId,
                MachineName = serverMachine,
                Role = "server",
                GpuName = !string.IsNullOrWhiteSpace(_latestGpu.Name) ? _latestGpu.Name.Trim() : "Server GPU",
                VramTotalMb = Math.Max(0L, _latestGpu.VramTotalMb),
                VramUsedMb = Math.Clamp(_latestGpu.VramUsedMb, 0, Math.Max(0, _latestGpu.VramTotalMb)),
                RamTotalMb = GetLocalTotalRamMb(),
                UtilPct = Math.Clamp(_latestGpu.UtilizationPct, 0, 100),
                Online = true,
                IsLocalMachine = true,
                LeaseState = "active",
                DeviceBackend = HardwareBackendFormatter.NormalizeOrNull(_latestGpu.Backend, null, _latestGpu.Name)
            });
        }

        return ClusterTelemetryFormatter.DeduplicateContributingNodes(
            MergeContainerDeviceTelemetryIntoNodes(result, liveClusterStatus?.Training?.Devices, serverMachine));
    }

    internal static List<ContributingGpuNodeDto> MergeContainerDeviceTelemetryIntoNodes(
        IReadOnlyList<ContributingGpuNodeDto> existing,
        IReadOnlyList<ClusterTrainingDeviceTelemetryDto>? devices,
        string? localMachineName)
    {
        var list = existing != null ? new List<ContributingGpuNodeDto>(existing) : new List<ContributingGpuNodeDto>();
        if (devices == null || devices.Count == 0)
            return list;

        int? totalStages = devices.Any(d => d?.StageIndex.HasValue == true)
            ? devices.Where(d => d?.StageIndex.HasValue == true).Select(d => d!.StageIndex!.Value).Distinct().Count()
            : null;

        foreach (var dev in devices)
        {
            if (dev == null) continue;
            var projected = dev.ToContributingGpuNodeDto(localMachineName, totalStages);
            string pKey = ClusterTelemetryFormatter.GetCanonicalMachineKey(projected);
            int idx = -1;
            for (int i = 0; i < list.Count; i++)
            {
                var cur = list[i];
                if ((!string.IsNullOrWhiteSpace(projected.NodeId) && string.Equals(cur.NodeId, projected.NodeId, StringComparison.OrdinalIgnoreCase))
                    || (!string.IsNullOrEmpty(pKey) && string.Equals(ClusterTelemetryFormatter.GetCanonicalMachineKey(cur), pKey, StringComparison.OrdinalIgnoreCase)))
                {
                    idx = i;
                    break;
                }
            }

            if (idx >= 0)
            {
                var cur = list[idx];
                list[idx] = cur with
                {
                    GpuName = !string.IsNullOrWhiteSpace(projected.GpuName) && !string.Equals(projected.GpuName, "Training Device", StringComparison.OrdinalIgnoreCase)
                        ? projected.GpuName : cur.GpuName,
                    VramTotalMb = projected.VramTotalMb > 0 ? projected.VramTotalMb : cur.VramTotalMb,
                    VramUsedMb = projected.VramUsedMb > 0 ? projected.VramUsedMb : cur.VramUsedMb,
                    UtilPct = projected.UtilPct > 0 || cur.UtilPct == 0 ? projected.UtilPct : cur.UtilPct,
                    Online = projected.Online && cur.Online,
                    WorkerPhase = !string.IsNullOrWhiteSpace(projected.WorkerError) ? "error" : (!string.IsNullOrWhiteSpace(cur.WorkerPhase) ? cur.WorkerPhase : projected.WorkerPhase),
                    WorkerError = projected.WorkerError ?? cur.WorkerError,
                    LinkClass = !string.IsNullOrWhiteSpace(projected.LinkClass) ? projected.LinkClass : cur.LinkClass,
                    LastRttMs = projected.LastRttMs ?? cur.LastRttMs,
                    GoodputMbps = projected.GoodputMbps ?? cur.GoodputMbps,
                    ThroughputMetric = projected.ThroughputMetric > 0 ? projected.ThroughputMetric : cur.ThroughputMetric,
                    PipelineStageIndex = projected.PipelineStageIndex ?? cur.PipelineStageIndex,
                    PipelineTotalStages = projected.PipelineTotalStages ?? cur.PipelineTotalStages,
                    LayerStart = projected.LayerStart ?? cur.LayerStart,
                    LayerEnd = projected.LayerEnd ?? cur.LayerEnd,
                    DeviceBackend = !string.IsNullOrWhiteSpace(projected.DeviceBackend) ? projected.DeviceBackend : cur.DeviceBackend
                };
            }
            else
            {
                list.Add(projected);
            }
        }
        return list;
    }

    internal List<ContributingGpuNodeDto> BuildConfiguredPendingNodes(OfloConfig? cfg)
    {
        var pending = new List<ContributingGpuNodeDto>();
        if (!OfloConfigStore.IsClusterServer(cfg))
            return pending;

        var now = UtcNow();
        PruneExpiredHostContributions(now);

        string serverMachine = !string.IsNullOrWhiteSpace(cfg?.MachineName)
            ? cfg!.MachineName.Trim()
            : Environment.MachineName;
        string serverNodeId = $"server-{serverMachine.ToLowerInvariant()}";
        string serverCanonicalKey = ClusterTelemetryFormatter.StripNodeIdentityPrefix(serverMachine);

        var activeNodes = BuildClusterContributingNodes(cfg);
        var activeCanonicalKeys = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var activeIps = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var a in activeNodes)
        {
            string ak = ClusterTelemetryFormatter.GetCanonicalBaseMachineKey(a);
            if (!string.IsNullOrEmpty(ak)) activeCanonicalKeys.Add(ak);
            if (!string.IsNullOrWhiteSpace(a.PreferredIp) && !string.Equals(a.PreferredIp, "127.0.0.1", StringComparison.Ordinal))
                activeIps.Add(a.PreferredIp.Trim());
        }

        var liveClusterStatus = ClusterStatusProviderOverride != null
            ? ClusterStatusProviderOverride()
            : Volatile.Read(ref _cachedClusterStatus);
        if (liveClusterStatus?.ConfiguredPendingNodes is { Count: > 0 } daemonPending)
        {
            foreach (var dp in daemonPending)
            {
                if (dp == null) continue;
                string dk = ClusterTelemetryFormatter.GetCanonicalBaseMachineKey(dp);
                if (!string.IsNullOrEmpty(dk) && activeCanonicalKeys.Contains(dk)) continue;
                pending.Add(dp with { IsPendingLease = true, LeaseState = "pending" });
            }
        }

        foreach (var kv in _hostContributions)
        {
            var entry = kv.Value;
            if ((now - entry.RecordedUtc) > HostContributionTtl)
            {
                _hostContributions.TryRemove(kv.Key, out _);
                continue;
            }
            var r = entry.Report;
            if (!r.ContributeHostHardware) continue;
            string nodeId = !string.IsNullOrWhiteSpace(r.NodeId) ? r.NodeId.Trim() : kv.Key;
            if (string.Equals(nodeId, serverNodeId, StringComparison.OrdinalIgnoreCase)) continue;
            string machine = !string.IsNullOrWhiteSpace(r.MachineName) ? r.MachineName.Trim() : nodeId;
            string canonKey = ClusterTelemetryFormatter.StripNodeIdentityPrefix(machine);
            if (!string.IsNullOrEmpty(serverCanonicalKey)
                && string.Equals(canonKey, serverCanonicalKey, StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }
            if (r.VramTotalMb <= 0 && string.IsNullOrWhiteSpace(r.GpuName)) continue;
            string reportIp = (r.LanIp ?? "").Trim();
            if (IsHostExplicitlyOptedOut(nodeId, machine, reportIp, now)) continue;
            if ((!string.IsNullOrEmpty(canonKey) && activeCanonicalKeys.Contains(canonKey))
                || (!string.IsNullOrEmpty(reportIp) && activeIps.Contains(reportIp)))
            {
                continue;
            }

            pending.Add(new ContributingGpuNodeDto
            {
                NodeId = nodeId,
                MachineName = machine,
                Role = "host",
                GpuName = string.IsNullOrWhiteSpace(r.GpuName) ? "Host GPU" : r.GpuName.Trim(),
                VramTotalMb = Math.Max(0L, r.VramTotalMb),
                VramUsedMb = Math.Clamp(r.VramUsedMb, 0L, Math.Max(0L, r.VramTotalMb)),
                RamTotalMb = Math.Max(0L, r.RamTotalMb),
                UtilPct = Math.Clamp(r.UtilPct, 0, 100),
                Online = false,
                IsLocalMachine = false,
                IsPendingLease = true,
                LeaseState = "pending",
                PreferredIp = reportIp
            });
        }

        return ClusterTelemetryFormatter.DeduplicateContributingNodes(pending);
    }

    internal long ResolveEffectiveContributingVramMb(OfloConfig? cfg)
    {
        if (OfloConfigStore.IsClusterServer(cfg))
        {
            var nodes = BuildClusterContributingNodes(cfg);
            if (nodes.Count > 0)
            {
                long pooled = nodes.Sum(n => Math.Max(0L, n.VramTotalMb));
                if (pooled > 0) return pooled;
            }
        }
        return _latestGpu.VramTotalMb > 0 ? _latestGpu.VramTotalMb : 0;
    }

    internal (string HttpStatus, string JsonBody) HandleHostContributionBody(
        IPAddress? remoteIp,
        string bodyPart,
        IReadOnlyDictionary<string, string>? headers = null)
    {
        if (string.IsNullOrWhiteSpace(bodyPart))
            return ("400 Bad Request", "{\"ok\":false,\"error\":\"invalid_host_contribution_report\"}");

        HostContributionReportDto? report;
        try
        {
            report = JsonSerializer.Deserialize<HostContributionReportDto>(bodyPart, _jsonOpts);
        }
        catch
        {
            return ("400 Bad Request", "{\"ok\":false,\"error\":\"invalid_host_contribution_report\"}");
        }

        if (report == null
            || (string.IsNullOrWhiteSpace(report.NodeId) && string.IsNullOrWhiteSpace(report.MachineName)))
        {
            return ("400 Bad Request", "{\"ok\":false,\"error\":\"node_id_or_machine_name_required\"}");
        }

        string machineName = !string.IsNullOrWhiteSpace(report.MachineName)
            ? report.MachineName.Trim()
            : report.NodeId.Trim();
        string nodeId = !string.IsNullOrWhiteSpace(report.NodeId)
            ? report.NodeId.Trim()
            : $"host-{machineName.ToLowerInvariant()}";
        string rawReportIp = (report.LanIp ?? "").Trim();
        string lanIp;
        if (!string.IsNullOrEmpty(rawReportIp))
        {
            var clusterCfg = OfloConfigStore?.Load().Cluster ?? ClusterConfigDto.Default;
            bool allowDirect = clusterCfg.TransportMode.AllowsWiredLinkLocal();
            if (!LanAddressPolicy.TryValidateClusterLanIp(rawReportIp, allowDirect, out string normReportIp, out _))
                return ("403 Forbidden", "{\"ok\":false,\"error\":\"forbidden\"}");

            if (IPAddress.TryParse(normReportIp, out var parsedReportIp)
                && LanAddressPolicy.IsApipaLinkLocal(parsedReportIp))
            {
                bool onPhysicalWiredNic = PhysicalWiredNicCheckOverride != null
                    ? PhysicalWiredNicCheckOverride(parsedReportIp)
                    : LanAddressPolicy.HasLocalPhysicalWiredLinkLocalNic();
                if (!onPhysicalWiredNic)
                    return ("403 Forbidden", "{\"ok\":false,\"error\":\"forbidden\"}");
            }
            lanIp = normReportIp;
        }
        else
        {
            lanIp = remoteIp != null
                ? (remoteIp.IsIPv4MappedToIPv6 ? remoteIp.MapToIPv4() : remoteIp).ToString()
                : "";
        }

        long cleanTotal = Math.Max(0L, report.VramTotalMb);
        long cleanUsed = Math.Clamp(report.VramUsedMb, 0L, cleanTotal);
        var normalized = report with
        {
            NodeId = nodeId,
            MachineName = machineName,
            LanIp = lanIp,
            VramTotalMb = cleanTotal,
            VramUsedMb = cleanUsed,
            RamTotalMb = Math.Max(0L, report.RamTotalMb),
            UtilPct = Math.Clamp(report.UtilPct, 0, 100)
        };

        var now = UtcNow();
        PruneExpiredHostContributions(now);

        bool hasNonLoopbackIp = !string.IsNullOrEmpty(lanIp) && !string.Equals(lanIp, "127.0.0.1", StringComparison.Ordinal);
        string canonMachine = ClusterTelemetryFormatter.StripNodeIdentityPrefix(machineName);
        if (normalized.ContributeHostHardware)
        {
            _optedOutHosts.TryRemove(nodeId, out _);
            _optedOutHosts.TryRemove($"name:{machineName}", out _);
            if (!string.IsNullOrEmpty(canonMachine)) _optedOutHosts.TryRemove($"name:{canonMachine}", out _);
            if (hasNonLoopbackIp) _optedOutHosts.TryRemove($"ip:{lanIp}", out _);
            foreach (var kv in _hostContributions)
            {
                if (!string.Equals(kv.Key, nodeId, StringComparison.OrdinalIgnoreCase)
                    && (string.Equals(kv.Value.Report.MachineName, machineName, StringComparison.OrdinalIgnoreCase)
                        || (!string.IsNullOrEmpty(canonMachine)
                            && string.Equals(ClusterTelemetryFormatter.StripNodeIdentityPrefix(kv.Value.Report.MachineName), canonMachine, StringComparison.OrdinalIgnoreCase))
                        || (hasNonLoopbackIp && string.Equals(kv.Value.Report.LanIp, lanIp, StringComparison.OrdinalIgnoreCase))))
                {
                    _hostContributions.TryRemove(kv.Key, out _);
                }
            }
            _hostContributions[nodeId] = new RecordedHostContribution(normalized, now);
        }
        else
        {
            _hostContributions.TryRemove(nodeId, out _);
            foreach (var kv in _hostContributions)
            {
                if (string.Equals(kv.Value.Report.NodeId, nodeId, StringComparison.OrdinalIgnoreCase)
                    || string.Equals(kv.Value.Report.MachineName, machineName, StringComparison.OrdinalIgnoreCase)
                    || (!string.IsNullOrEmpty(canonMachine)
                        && string.Equals(ClusterTelemetryFormatter.StripNodeIdentityPrefix(kv.Value.Report.MachineName), canonMachine, StringComparison.OrdinalIgnoreCase))
                    || (hasNonLoopbackIp && string.Equals(kv.Value.Report.LanIp, lanIp, StringComparison.OrdinalIgnoreCase)))
                {
                    _hostContributions.TryRemove(kv.Key, out _);
                }
            }
            _optedOutHosts[nodeId] = now;
            _optedOutHosts[$"name:{machineName}"] = now;
            if (!string.IsNullOrEmpty(canonMachine)) _optedOutHosts[$"name:{canonMachine}"] = now;
            if (hasNonLoopbackIp) _optedOutHosts[$"ip:{lanIp}"] = now;
        }

        // Best-effort forward to local Rust cluster supervisor (:11438) when active
        if (_enableBackgroundServices
            || !string.Equals(ClusterDaemonBaseUrlOverride, "http://127.0.0.1:11438", StringComparison.OrdinalIgnoreCase))
        {
            string forwardBody = JsonSerializer.Serialize(normalized);
            var hdrs = headers ?? new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            _ = Task.Run(async () =>
            {
                try
                {
                    using var fwdCts = CancellationTokenSource.CreateLinkedTokenSource(_cts.Token);
                    fwdCts.CancelAfter(TimeSpan.FromSeconds(2));
                    await ProxyClusterRequestAsync("POST", "/oflo/cluster/peers/contribute", forwardBody, hdrs, fwdCts.Token)
                        .ConfigureAwait(false);
                }
                catch { }
            });
        }

        var contributingNodes = BuildClusterContributingNodes(OfloConfigStore?.Load());
        var ack = new HostContributionAckDto
        {
            Ok = true,
            Message = normalized.ContributeHostHardware
                ? $"Host '{machineName}' added to contributing GPU pool."
                : $"Host '{machineName}' removed from contributing GPU pool.",
            NodeId = nodeId,
            Contributing = normalized.ContributeHostHardware,
            ContributingNodes = contributingNodes
        };
        return ("200 OK", JsonSerializer.Serialize(ack));
    }

    public int RemoveHostContribution(IPAddress? remoteIp, string? nodeId = null, string? machineName = null)
    {
        string cleanIp = "";
        if (remoteIp != null)
        {
            var normalized = remoteIp.IsIPv4MappedToIPv6 ? remoteIp.MapToIPv4() : remoteIp;
            cleanIp = normalized.ToString();
        }
        string cleanNodeId = (nodeId ?? "").Trim();
        string cleanMachine = (machineName ?? "").Trim();
        bool hasNonLoopbackIp = !string.IsNullOrEmpty(cleanIp) && !string.Equals(cleanIp, "127.0.0.1", StringComparison.Ordinal);

        int removed = 0;
        foreach (var kv in _hostContributions)
        {
            var r = kv.Value.Report;
            bool match =
                (!string.IsNullOrEmpty(cleanNodeId)
                    && (string.Equals(kv.Key, cleanNodeId, StringComparison.OrdinalIgnoreCase)
                        || string.Equals(r.NodeId, cleanNodeId, StringComparison.OrdinalIgnoreCase)))
                || (!string.IsNullOrEmpty(cleanMachine)
                    && string.Equals(r.MachineName, cleanMachine, StringComparison.OrdinalIgnoreCase))
                || (hasNonLoopbackIp
                    && string.Equals(r.LanIp, cleanIp, StringComparison.OrdinalIgnoreCase));
            if (match && _hostContributions.TryRemove(kv.Key, out _))
                removed++;
        }
        return removed;
    }

    public void ClearAllHostContributions()
    {
        _hostContributions.Clear();
    }

    private (string HttpStatus, string JsonBody) HandlePairUnpairBody(IPAddress? remoteIp, string bodyPart, bool markIpRevoked)
    {
        PairUnpairRequest? req = null;
        try
        {
            if (!string.IsNullOrWhiteSpace(bodyPart))
                req = JsonSerializer.Deserialize<PairUnpairRequest>(bodyPart, _jsonOpts);
        }
        catch { }

        IPAddress? effectiveIp = remoteIp;
        if (!string.IsNullOrWhiteSpace(req?.RemoteIp) && IPAddress.TryParse(req.RemoteIp.Trim(), out var parsedOverride))
        {
            if (IsLoopbackIp(remoteIp))
                effectiveIp = parsedOverride;
        }
        string ipStr = effectiveIp != null
            ? (effectiveIp.IsIPv4MappedToIPv6 ? effectiveIp.MapToIPv4() : effectiveIp).ToString()
            : "";

        int removedClients = PairingManager?.RemovePairedClient(
            remoteIp: string.Equals(ipStr, "127.0.0.1", StringComparison.Ordinal) ? null : ipStr,
            clientName: req?.ClientName,
            clientId: req?.ClientId,
            markIpRevoked: markIpRevoked) ?? 0;
        RemoveHostContribution(
            string.Equals(ipStr, "127.0.0.1", StringComparison.Ordinal) ? null : effectiveIp,
            nodeId: req?.NodeId,
            machineName: req?.ClientName);

        return ("200 OK", JsonSerializer.Serialize(new PairUnpairResponse(true, true, removedClients)));
    }

    internal bool IsClusterOrchestratedInference()
    {
        var cfg = OfloConfigStore?.Load();
        if (!OfloConfigStore.IsClusterServer(cfg))
            return false;

        var clusterStatus = ClusterStatusProviderOverride?.Invoke() ?? Volatile.Read(ref _cachedClusterStatus);
        if (clusterStatus != null)
        {
            if (clusterStatus.InferencePoolMode != ClusterInferencePoolMode.Solo)
                return true;

            string phase = (clusterStatus.OrchestratorPhase ?? "").Trim();
            if (!string.IsNullOrEmpty(phase)
                && !string.Equals(phase, "solo", StringComparison.OrdinalIgnoreCase)
                && !string.Equals(phase, "idle", StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }

            if (clusterStatus.Leases is { Count: > 0 })
            {
                foreach (var lease in clusterStatus.Leases)
                {
                    if (lease == null || lease.Capability == null) continue;
                    if (lease.LeaseState is not (ClusterLeaseState.Active or ClusterLeaseState.Draining)) continue;
                    if (!lease.Capability.Online || !lease.Capability.ContributeHardware) continue;
                    if (!string.Equals(lease.Capability.Role, "server", StringComparison.OrdinalIgnoreCase))
                        return true;
                }
            }
        }

        var peers = ClusterPeersProviderOverride?.Invoke() ?? Volatile.Read(ref _cachedClusterPeers);
        if (peers is { Count: > 0 })
        {
            foreach (var p in peers)
            {
                if (p == null || !p.Online || !p.ContributeHostHardware) continue;
                bool isSelfServer = p.IsCoordinator
                    || string.Equals(p.NodeMode, "server", StringComparison.OrdinalIgnoreCase)
                    || string.Equals(p.Role, "server", StringComparison.OrdinalIgnoreCase)
                    || string.Equals(p.Role, "coordinator", StringComparison.OrdinalIgnoreCase);
                if (!isSelfServer)
                    return true;
            }
        }

        return cfg?.Cluster?.Enabled == true && cfg.Cluster.ForcePipelinePool;
    }

    internal bool IsClusterReconfiguringNow()
    {
        var clusterStatus = ClusterStatusProviderOverride?.Invoke() ?? Volatile.Read(ref _cachedClusterStatus);
        if (clusterStatus == null) return false;
        string phase = (clusterStatus.OrchestratorPhase ?? "").Trim().ToLowerInvariant();
        return phase is "reconfiguring" or "draining" or "loading" or "starting";
    }

    private async Task RefreshClusterPeersCacheAsync(CancellationToken ct)
    {
        try
        {
            string baseUrl = (ClusterDaemonBaseUrlOverride ?? "http://127.0.0.1:11438").TrimEnd('/');
            using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            timeoutCts.CancelAfter(TimeSpan.FromMilliseconds(2500));
            using var req = new HttpRequestMessage(HttpMethod.Get, $"{baseUrl}/oflo/cluster/status");
            string? token = ResolveExpectedHostToken();
            if (!string.IsNullOrWhiteSpace(token))
                req.Headers.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", token);
            using var resp = await _http.SendAsync(req, timeoutCts.Token);
            if (!resp.IsSuccessStatusCode)
            {
                if (++_clusterPeersMissStreak >= 3)
                {
                    Volatile.Write(ref _cachedClusterPeers, null);
                    Volatile.Write(ref _cachedClusterStatus, null);
                }
                return;
            }
            string body = await resp.Content.ReadAsStringAsync(timeoutCts.Token);
            var parsed = JsonSerializer.Deserialize<ClusterStatusSnapshot>(body, _jsonOpts);
            _clusterPeersMissStreak = 0;
            Volatile.Write(ref _cachedClusterStatus, parsed);
            Volatile.Write(ref _cachedClusterPeers, parsed?.Peers);
        }
        catch
        {
            if (++_clusterPeersMissStreak >= 3)
            {
                Volatile.Write(ref _cachedClusterPeers, null);
                Volatile.Write(ref _cachedClusterStatus, null);
            }
        }
    }

    public StatsSnapshot GetSnapshot()
    {
        var trainingStatus = ReadTrainingStatus();
        var lockState = EvaluateTrainingLockState();
        bool isTrainingActive = lockState.ActiveLocked;
        bool isClusterReconfiguring = IsClusterReconfiguringNow();
        bool serverOnline = _ollamaOnline || _llamaLoading || isTrainingActive || isClusterReconfiguring;
        var ofloCfg = OfloConfigStore?.Load();
        var contributingNodes = BuildClusterContributingNodes(ofloCfg);
        var pendingNodes = BuildConfiguredPendingNodes(ofloCfg);
        var effectiveGpu = contributingNodes.Count > 0
            ? AggregatePooledGpu(contributingNodes, _latestGpu)
            : _latestGpu;
        var snap = _store.BuildSnapshot("serverpc-host", Environment.MachineName, serverOnline, effectiveGpu, _latestModels);
        snap.ContributingNodes = contributingNodes;
        snap.ConfiguredPendingNodes = pendingNodes;
        try
        {
            bool ethOnly = OfloConfigStore.IsEthernetOnlyMode(ofloCfg);
            bool allowLl = OfloConfigStore.AllowsWiredLinkLocal(ofloCfg);
            var activeIps = LanAddressPolicy.GetDiscoveryInterfaces(ethOnly, allowLl)
                .Select(i => i.Address.ToString())
                .Distinct(StringComparer.OrdinalIgnoreCase)
                .ToList();
            if (activeIps.Count > 0)
                snap.ServerLanIps = activeIps;
        }
        catch { }
        if (ofloCfg != null)
        {
            snap.ConfigVersion = ofloCfg.ConfigVersion;
            snap.MaxSlots = Math.Clamp(ofloCfg.Slots.ResolvedCount, 1, 8);
        }
        else
        {
            snap.ConfigVersion = 0;
        }
        snap.QuietHours = false;
        snap.ActiveLocked = lockState.ActiveLocked;
        snap.PidAlive = lockState.PidAlive;
        snap.PausedForQuery = lockState.PausedForQuery;
        snap.TrainingStatus = trainingStatus;
        snap.ServerMode = _serverModeController.ReadStatus();
        _lossHistory.IngestTrainingStatus(snap.TrainingStatus);
        return snap;
    }

    private TrainingStatus ReadTrainingStatus()
    {
        TrainingStatus status = new();
        try
        {
            var statusPath = EffectiveTrainingStatusPath;
            if (AtomicFileStore.TryReadTextWithRecovery(
                    statusPath,
                    AtomicFileStore.IsValidJson,
                    out string? raw,
                    out bool recovered,
                    out string? err)
                && !string.IsNullOrWhiteSpace(raw))
            {
                if (recovered)
                    RecordRecoveryErrorThrottled("ReadTrainingStatus.RecoveredFromBackup", null, statusPath);
                status = ParseTrainingStatusTolerant(raw);
            }
            else if (!string.IsNullOrWhiteSpace(err))
            {
                RecordRecoveryErrorThrottled("ReadTrainingStatus", null, err);
            }
        }
        catch (Exception ex)
        {
            RecordRecoveryErrorThrottled("ReadTrainingStatus", ex);
        }

        NormalizeTrainingStatus(status);

        bool isActiveState = string.Equals(status.State, "running", StringComparison.OrdinalIgnoreCase)
            || string.Equals(status.State, "evaluating", StringComparison.OrdinalIgnoreCase)
            || string.Equals(status.State, "stopping", StringComparison.OrdinalIgnoreCase);

        bool hasPauseMarker = File.Exists(EffectivePauseForQueryPath);
        int runLockLivePid = ReadLiveRunLockPid();
        var liveClusterStatus = ClusterStatusProviderOverride != null
            ? ClusterStatusProviderOverride()
            : Volatile.Read(ref _cachedClusterStatus);
        OverlayLiveClusterTrainingIntoStatus(status, liveClusterStatus);
        isActiveState = string.Equals(status.State, "running", StringComparison.OrdinalIgnoreCase)
            || string.Equals(status.State, "evaluating", StringComparison.OrdinalIgnoreCase)
            || string.Equals(status.State, "stopping", StringComparison.OrdinalIgnoreCase)
            || string.Equals(status.State, "preflight", StringComparison.OrdinalIgnoreCase)
            || string.Equals(status.State, "calibrating", StringComparison.OrdinalIgnoreCase)
            || string.Equals(status.State, "starting", StringComparison.OrdinalIgnoreCase);

        if (isActiveState)
        {
            bool containerManagedActive = status.ContainerEngine && liveClusterStatus?.Training?.Active == true;
            int pid = status.Pid ?? 0;
            bool pidLive = containerManagedActive || (pid > 0 && CheckProcessAlive(pid));
            if (!pidLive)
            {
                if (runLockLivePid > 0)
                {
                    status.Pid = runLockLivePid;
                    pidLive = true;
                }
                else if (_launchedTrainPid > 0 && CheckProcessAlive(_launchedTrainPid))
                {
                    status.Pid = _launchedTrainPid;
                    pidLive = true;
                }
                else
                {
                    status.State = hasPauseMarker ? "paused_for_query" : "stopped";
                    status.Pid = 0;
                    status.ClusterTrainingActive = false;
                    if (!hasPauseMarker)
                        status.LoopHealth = "stopped";
                    isActiveState = false;
                }
            }
        }
        else if (hasPauseMarker && runLockLivePid <= 0 && !(_launchedTrainPid > 0 && CheckProcessAlive(_launchedTrainPid)))
        {
            if (string.Equals(status.State, "stopped", StringComparison.OrdinalIgnoreCase)
                || string.Equals(status.State, "idle", StringComparison.OrdinalIgnoreCase))
            {
                status.State = "paused_for_query";
            }
        }

        if (!isActiveState && liveClusterStatus?.Training?.Active != true)
        {
            status.ClusterTrainingActive = false;
            if ((string.Equals(status.State, "stopped", StringComparison.OrdinalIgnoreCase)
                    || string.Equals(status.State, "idle", StringComparison.OrdinalIgnoreCase))
                && string.Equals(status.LoopHealth, "healthy", StringComparison.OrdinalIgnoreCase))
            {
                status.LoopHealth = "stopped";
            }
        }

        if (isActiveState && !string.IsNullOrWhiteSpace(status.StartedUtc) &&
            DateTimeOffset.TryParse(
                status.StartedUtc,
                CultureInfo.InvariantCulture,
                DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal,
                out var startedDto))
        {
            status.ElapsedSec = Math.Max(0, (int)(UtcNow() - startedDto).TotalSeconds);
        }

        if (LoraStateDirOverride == null && (isActiveState || status.LogTail.Count == 0))
        {
            var freshTail = ReadNewestTrainingLogTail(16);
            if (freshTail.Count > 0) status.LogTail = freshTail;
        }

        // Hydrate Artificial Analysis Intelligence Index scores from latest report if absent in status file
        if (LoraStateDirOverride == null && (!status.BaseIntelligenceScore.HasValue || !status.CurrentIntelligenceScore.HasValue))
        {
            HydrateIntelligenceScores(status);
        }
        // Hydrate cumulative batches/steps and latest candidate version from continuous-metrics.json if missing
        try
        {
            var metricsPath = EffectiveContinuousMetricsPath;
            if ((status.GlobalStep == 0 || status.CompletedRounds == 0 || status.HighestVersionNum == 0) && File.Exists(metricsPath))
            {
                using var doc = JsonDocument.Parse(TelemetryStore.StripUtf8Bom(File.ReadAllText(metricsPath, Encoding.UTF8)));
                var r = doc.RootElement;
                if (status.GlobalStep == 0 && r.TryGetProperty("globalStep", out var gs) && gs.TryGetInt32(out var gsv)) status.GlobalStep = gsv;
                if (status.CompletedRounds == 0 && r.TryGetProperty("round", out var rd) && rd.TryGetInt32(out var rdv)) status.CompletedRounds = rdv;
                if (status.HighestVersionNum == 0 && r.TryGetProperty("highestVersionNum", out var hv) && hv.TryGetInt32(out var hvv)) status.HighestVersionNum = hvv;
            }
        }
        catch { }

        status.ContinuousEnabled = ReadContinuousModeEnabled();
        status.StopRequested = File.Exists(EffectiveStopFlagPath);
        var activeModelPath = EffectiveActiveModelPath;
        try
        {
            if (AtomicFileStore.TryReadJsonDocumentWithRecovery(
                    activeModelPath,
                    out var amDoc,
                    out bool amRecovered,
                    out string? amErr)
                && amDoc != null)
            {
                using (amDoc)
                {
                    if (amRecovered)
                        RecordRecoveryErrorThrottled("ReadActiveModel.RecoveredFromBackup", null, activeModelPath);

                    var r = amDoc.RootElement;
                    if (r.TryGetProperty("version", out var v) && v.ValueKind == JsonValueKind.String && !string.IsNullOrWhiteSpace(v.GetString()))
                    {
                        string activeVer = v.GetString()!.Trim();
                        status.ActiveVersion = activeVer;
                        if (string.IsNullOrWhiteSpace(status.AdapterVersion)
                            || (string.Equals(status.AdapterVersion, "base", StringComparison.OrdinalIgnoreCase)
                                && string.IsNullOrWhiteSpace(status.CandidateVersion)))
                        {
                            status.AdapterVersion = activeVer;
                        }
                    }
                    if (r.TryGetProperty("digest", out var d) && d.ValueKind == JsonValueKind.String && !string.IsNullOrWhiteSpace(d.GetString()))
                        status.ActiveModelDigest = d.GetString()!;
                    if (!status.LiveTestingLoss.HasValue && r.TryGetProperty("testingLoss", out var tl) && tl.TryGetDouble(out var tlv) && double.IsFinite(tlv))
                        status.LiveTestingLoss = tlv;
                }
            }
            else if (!string.IsNullOrWhiteSpace(amErr))
            {
                RecordRecoveryErrorThrottled("ReadActiveModel", null, amErr);
            }
        }
        catch (Exception ex)
        {
            RecordRecoveryErrorThrottled("ReadActiveModel", ex);
        }

        ReconcileTrainingEvalAndVersionFields(status);
        return status;
    }

    internal static void OverlayLiveClusterTrainingIntoStatus(TrainingStatus status, ClusterStatusSnapshot? liveCluster)
    {
        if (status == null || liveCluster == null) return;
        var tr = liveCluster.Training;
        if (tr != null)
        {
            if (tr.ContainerEngine.HasValue)
                status.ContainerEngine = tr.ContainerEngine.Value;
            if (!string.IsNullOrWhiteSpace(tr.TrainerBackend))
                status.TrainerBackend = ClusterTrainerBackendCatalog.Normalize(tr.TrainerBackend);
            if (!string.IsNullOrWhiteSpace(tr.HardwareBackend))
                status.HardwareBackend = tr.HardwareBackend.Trim();
            if (!string.IsNullOrWhiteSpace(tr.RuntimeMode))
                status.RuntimeMode = tr.RuntimeMode.Trim();
            if (!string.IsNullOrWhiteSpace(tr.ActiveLinkClass))
                status.ActiveLinkClass = tr.ActiveLinkClass.Trim();
            if (tr.RttMs.HasValue && double.IsFinite(tr.RttMs.Value))
                status.RttMs = tr.RttMs.Value;
            if (tr.GoodputMbps.HasValue && double.IsFinite(tr.GoodputMbps.Value))
                status.GoodputMbps = tr.GoodputMbps.Value;
            if (!string.IsNullOrWhiteSpace(tr.TelemetryUrl))
                status.TelemetryUrl = tr.TelemetryUrl.Trim();
            if (!string.IsNullOrWhiteSpace(tr.ParallelismMode) && string.IsNullOrWhiteSpace(status.ParallelismMode))
                status.ParallelismMode = tr.ParallelismMode.Trim();
            status.ClusterTrainingActive = tr.Active;
            if (tr.Active)
            {
                if (!string.IsNullOrWhiteSpace(tr.State))
                    status.State = tr.State.Trim();
                else if (string.Equals(status.State, "idle", StringComparison.OrdinalIgnoreCase)
                    || string.Equals(status.State, "stopped", StringComparison.OrdinalIgnoreCase))
                    status.State = "running";
            }
            else if (string.Equals(tr.State, "failed", StringComparison.OrdinalIgnoreCase))
            {
                status.State = "failed";
            }

            if (tr.Step is int stp && stp > status.Step) status.Step = stp;
            if (tr.TotalSteps is int tstp && tstp > 0) status.TotalSteps = tstp;
            if (tr.Loss is double lv && double.IsFinite(lv)) status.Loss = lv;
            if (tr.EvalLoss is double elv && double.IsFinite(elv)) status.EvalLoss = elv;
            if (tr.GradNorm is double gn && double.IsFinite(gn)) status.GradNorm = gn;
            if (tr.TokensPerSec is double tps && double.IsFinite(tps) && tps > 0) status.TrainTokensPerSec = tps;
            if (tr.CombinedVramMb > 0 && status.CombinedVramMb <= 0) status.CombinedVramMb = tr.CombinedVramMb;
            if (tr.Devices is { Count: > 0 } devs)
            {
                status.Devices = new List<ClusterTrainingDeviceTelemetryDto>(devs);
                if (status.ParticipatingNodes.Count == 0)
                {
                    status.ParticipatingNodes = devs
                        .Where(d => d != null)
                        .Select(d => string.IsNullOrWhiteSpace(d.DeviceName)
                            ? (!string.IsNullOrWhiteSpace(d.Hostname) ? d.Hostname : d.NodeId)
                            : $"{(!string.IsNullOrWhiteSpace(d.Hostname) ? d.Hostname : d.NodeId)} ({d.DeviceName})")
                        .ToList();
                }
            }

            string? trErr = !string.IsNullOrWhiteSpace(tr.ClusterError)
                ? tr.ClusterError.Trim()
                : (!string.IsNullOrWhiteSpace(tr.LastError) ? tr.LastError.Trim() : null);
            if (!string.IsNullOrWhiteSpace(trErr) && string.IsNullOrWhiteSpace(status.ClusterError))
                status.ClusterError = trErr;
            if (!string.IsNullOrWhiteSpace(tr.DegradedSoloReason) && string.IsNullOrWhiteSpace(status.DegradedSoloReason))
                status.DegradedSoloReason = tr.DegradedSoloReason.Trim();
        }

        if (string.IsNullOrWhiteSpace(status.ClusterError))
        {
            if (!string.IsNullOrWhiteSpace(liveCluster.ClusterError))
                status.ClusterError = liveCluster.ClusterError.Trim();
            else if (liveCluster.ClusterErrors is { Count: > 0 })
                status.ClusterError = string.Join(" | ", liveCluster.ClusterErrors.Where(e => !string.IsNullOrWhiteSpace(e)));
        }
        if (string.IsNullOrWhiteSpace(status.DegradedSoloReason) && !string.IsNullOrWhiteSpace(liveCluster.DegradedSoloReason))
            status.DegradedSoloReason = liveCluster.DegradedSoloReason.Trim();

        // Surface any per-device container worker crash loudly without swallowing it
        if (string.IsNullOrWhiteSpace(status.ClusterError) && status.Devices is { Count: > 0 })
        {
            var devErrors = status.Devices
                .Where(d => d != null && (!string.IsNullOrWhiteSpace(d.Error) || !d.Healthy))
                .Select(d => $"{(!string.IsNullOrWhiteSpace(d.Hostname) ? d.Hostname : d.NodeId)}: {(string.IsNullOrWhiteSpace(d.Error) ? "unhealthy" : d.Error)}")
                .ToList();
            if (devErrors.Count > 0)
                status.ClusterError = string.Join(" | ", devErrors);
        }
    }

    private void HydrateIntelligenceScores(TrainingStatus status)
    {
        string intelPath = EffectiveIntelligenceReportPath;
        try
        {
            if (!File.Exists(intelPath)) return;
            using var doc = JsonDocument.Parse(File.ReadAllText(intelPath, Encoding.UTF8));
            var root = doc.RootElement;
            if (!status.BaseIntelligenceScore.HasValue && root.TryGetProperty("baseIntelligenceScore", out var b) && b.TryGetDouble(out var bv))
                status.BaseIntelligenceScore = Math.Round(bv, 1);
            if (!status.CurrentIntelligenceScore.HasValue && root.TryGetProperty("currentIntelligenceScore", out var c) && c.TryGetDouble(out var cv))
                status.CurrentIntelligenceScore = Math.Round(cv, 1);
            if (status.IntelligenceBreakdown == null && root.TryGetProperty("intelligenceBreakdown", out var br) && br.ValueKind == JsonValueKind.Object)
            {
                status.IntelligenceBreakdown = new IntelligenceBreakdown
                {
                    Coding = br.TryGetProperty("coding", out var c1) && c1.TryGetDouble(out var v1) ? Math.Round(v1, 1) : 0,
                    KnowledgeWork = br.TryGetProperty("knowledgeWork", out var c2) && c2.TryGetDouble(out var v2) ? Math.Round(v2, 1) : 0,
                    Science = br.TryGetProperty("science", out var c3) && c3.TryGetDouble(out var v3) ? Math.Round(v3, 1) : 0,
                    General = br.TryGetProperty("general", out var c4) && c4.TryGetDouble(out var v4) ? Math.Round(v4, 1) : 0
                };
            }
        }
        catch { }
    }

    internal static TrainingStatus ParseTrainingStatusTolerant(string raw)
    {
        var s = new TrainingStatus();
        using var doc = JsonDocument.Parse(raw);
        var root = doc.RootElement;
        if (root.ValueKind != JsonValueKind.Object) return s;

        bool TryProp(string name, out JsonElement el)
        {
            if (root.TryGetProperty(name, out el)) return true;
            foreach (var p in root.EnumerateObject())
            {
                if (string.Equals(p.Name, name, StringComparison.OrdinalIgnoreCase))
                {
                    el = p.Value;
                    return true;
                }
            }
            el = default;
            return false;
        }

        string GetStr(string name, string def = "")
        {
            if (!TryProp(name, out var el) || el.ValueKind == JsonValueKind.Null) return def;
            return el.ValueKind == JsonValueKind.String ? (el.GetString() ?? def) : el.ToString();
        }

        int? GetInt(string name)
        {
            if (!TryProp(name, out var el) || el.ValueKind == JsonValueKind.Null) return null;
            if (el.ValueKind == JsonValueKind.Number)
            {
                if (el.TryGetInt32(out var iv)) return iv;
                if (el.TryGetDouble(out var dv) && double.IsFinite(dv)) return (int)Math.Round(dv);
            }
            else if (el.ValueKind == JsonValueKind.String && double.TryParse(el.GetString(), NumberStyles.Float, CultureInfo.InvariantCulture, out var sv) && double.IsFinite(sv))
            {
                return (int)Math.Round(sv);
            }
            return null;
        }

        double? GetDbl(string name)
        {
            if (!TryProp(name, out var el) || el.ValueKind == JsonValueKind.Null) return null;
            if (el.ValueKind == JsonValueKind.Number && el.TryGetDouble(out var dv) && double.IsFinite(dv)) return dv;
            if (el.ValueKind == JsonValueKind.String && double.TryParse(el.GetString(), NumberStyles.Float, CultureInfo.InvariantCulture, out var sv) && double.IsFinite(sv)) return sv;
            return null;
        }

        List<double> GetDblList(string name)
        {
            var list = new List<double>();
            if (!TryProp(name, out var el) || el.ValueKind != JsonValueKind.Array) return list;
            foreach (var item in el.EnumerateArray())
            {
                if (item.ValueKind == JsonValueKind.Number && item.TryGetDouble(out var d) && double.IsFinite(d))
                    list.Add(d);
            }
            return list;
        }

        List<string> GetStrList(string name)
        {
            var list = new List<string>();
            if (!TryProp(name, out var el) || el.ValueKind != JsonValueKind.Array) return list;
            foreach (var item in el.EnumerateArray())
            {
                var txt = item.ValueKind == JsonValueKind.String ? item.GetString() : (item.ValueKind == JsonValueKind.Null ? null : item.ToString());
                if (!string.IsNullOrWhiteSpace(txt)) list.Add(txt);
            }
            return list;
        }

        bool GetBool(string name, bool def = false)
        {
            if (!TryProp(name, out var el) || el.ValueKind == JsonValueKind.Null) return def;
            if (el.ValueKind == JsonValueKind.True) return true;
            if (el.ValueKind == JsonValueKind.False) return false;
            if (el.ValueKind == JsonValueKind.String && bool.TryParse(el.GetString(), out var b)) return b;
            return def;
        }

        List<int> GetIntList(string name)
        {
            var list = new List<int>();
            if (!TryProp(name, out var el) || el.ValueKind != JsonValueKind.Array) return list;
            foreach (var item in el.EnumerateArray())
            {
                if (item.ValueKind == JsonValueKind.Number && item.TryGetInt32(out var iv)) list.Add(iv);
            }
            return list;
        }

        s.State = GetStr("state", "idle");
        s.Stage = GetStr("stage");
        s.StageDetail = GetStr("stageDetail");
        s.StageIndex = GetInt("stageIndex") ?? 0;
        s.StageTotal = GetInt("stageTotal") ?? 5;
        s.StartedUtc = GetStr("startedUtc");
        s.UpdatedUtc = GetStr("updatedUtc");
        s.ElapsedSec = GetInt("elapsedSec") ?? 0;
        s.EtaSec = GetInt("etaSec");
        s.Step = GetInt("step") ?? 0;
        s.TotalSteps = GetInt("totalSteps") ?? GetInt("total_steps") ?? 0;
        s.Epoch = GetDbl("epoch") ?? 0;
        s.TotalEpochs = GetDbl("totalEpochs") ?? GetDbl("total_epochs") ?? 0;
        s.ProgressPct = GetDbl("progressPct") ?? GetDbl("progress_pct") ?? 0;
        s.Loss = GetDbl("loss");
        s.StartLoss = GetDbl("startLoss") ?? GetDbl("start_loss");
        s.BestLoss = GetDbl("bestLoss") ?? GetDbl("best_loss");
        s.EvalLoss = GetDbl("evalLoss") ?? GetDbl("eval_loss");
        s.LearningRate = GetDbl("learningRate") ?? GetDbl("learning_rate");
        s.GradNorm = GetDbl("gradNorm") ?? GetDbl("grad_norm");
        s.TrainTokensPerSec = GetDbl("trainTokensPerSec") ?? GetDbl("train_tokens_per_sec") ?? GetDbl("tokensPerSec") ?? GetDbl("tokens_per_sec") ?? 0;
        s.SamplesPerSec = GetDbl("samplesPerSec") ?? GetDbl("samples_per_sec") ?? 0;
        s.LossHistory = GetDblList("lossHistory");
        var evalHist = GetDblList("evalLossHistory");
        if (evalHist.Count == 0) evalHist = GetDblList("eval_loss_history");
        s.EvalLossHistory = evalHist;
        s.DatasetRows = GetInt("datasetRows") ?? 0;
        s.HoldoutRows = GetInt("holdoutRows") ?? 0;
        var adapterVer = GetStr("adapterVersion");
        if (string.IsNullOrWhiteSpace(adapterVer)) adapterVer = GetStr("adapter_version");
        s.AdapterVersion = adapterVer;
        s.BaseModelLabel = GetStr("baseModelLabel");
        s.LoraConfigSummary = GetStr("loraConfigSummary");
        s.DownloadGb = GetDbl("downloadGb") ?? 0;
        s.DownloadTotalGb = GetDbl("downloadTotalGb") ?? 0;
        s.BaselineScore = GetDbl("baselineScore");
        s.BaseIntelligenceScore = GetDbl("baseIntelligenceScore");
        s.CurrentIntelligenceScore = GetDbl("currentIntelligenceScore");
        if (TryProp("intelligenceBreakdown", out var ib) && ib.ValueKind == JsonValueKind.Object)
        {
            s.IntelligenceBreakdown = new IntelligenceBreakdown
            {
                Coding = ib.TryGetProperty("coding", out var c1) && c1.TryGetDouble(out var v1) ? Math.Round(v1, 1) : 0,
                KnowledgeWork = ib.TryGetProperty("knowledgeWork", out var c2) && c2.TryGetDouble(out var v2) ? Math.Round(v2, 1) : 0,
                Science = ib.TryGetProperty("science", out var c3) && c3.TryGetDouble(out var v3) ? Math.Round(v3, 1) : 0,
                General = ib.TryGetProperty("general", out var c4) && c4.TryGetDouble(out var v4) ? Math.Round(v4, 1) : 0
            };
        }
        s.LogTail = GetStrList("logTail");
        s.LastResult = GetStr("lastResult");
        s.LastScore = GetDbl("lastScore");
        s.ActiveVersion = GetStr("activeVersion", "base");
        s.Pid = GetInt("pid") ?? GetInt("hostPid") ?? GetInt("host_pid") ?? 0;
        s.ContinuousEnabled = GetBool("continuousEnabled", false);
        s.StopRequested = GetBool("stopRequested", false);
        s.Round = GetInt("round") ?? 0;
        s.PromotedCount = GetInt("promotedCount") ?? 0;
        s.ImprovedSincePromote = GetInt("improvedSincePromote") ?? 0;
        s.TestingLoss = GetDbl("testingLoss");
        s.BaseTestingLoss = GetDbl("baseTestingLoss");
        s.BestTestingLoss = GetDbl("bestTestingLoss");
        s.LiveTestingLoss = GetDbl("liveTestingLoss");
        s.FreshTestingLoss = GetDbl("freshTestingLoss");
        s.MicroTestingLoss = GetDbl("microTestingLoss");
        s.TestingLossCi95 = GetDbl("testingLossCi95");
        s.TestingLossPairedSe = GetDbl("testingLossPairedSe");
        s.TestingLossPairedZ = GetDbl("testingLossPairedZ");
        s.AnchorFreshDrift = GetDbl("anchorFreshDrift");
        s.AnchorFreshDriftEma = GetDbl("anchorFreshDriftEma");
        s.AuditTestingLoss = GetDbl("auditTestingLoss");
        s.LiveAuditTestingLoss = GetDbl("liveAuditTestingLoss");
        s.AuditPairedSe = GetDbl("auditPairedSe");
        s.AuditPairedZ = GetDbl("auditPairedZ");
        s.EvalSchemaVersion = GetInt("evalSchemaVersion") ?? 1;
        if (TryProp("testingLossCategories", out var catEl) && catEl.ValueKind == JsonValueKind.Object)
        {
            var catMap = new Dictionary<string, TestingLossCategoryModel>(StringComparer.OrdinalIgnoreCase);
            foreach (var prop in catEl.EnumerateObject())
            {
                if (prop.Value.ValueKind != JsonValueKind.Object) continue;
                try
                {
                    var cm = JsonSerializer.Deserialize<TestingLossCategoryModel>(prop.Value.GetRawText());
                    if (cm != null)
                    {
                        if (string.IsNullOrWhiteSpace(cm.Category)) cm.Category = prop.Name;
                        catMap[prop.Name] = cm;
                    }
                }
                catch { }
            }
            s.TestingLossCategories = catMap;
        }
        var testHist = GetDblList("testingLossHistory");
        if (testHist.Count == 0) testHist = GetDblList("testing_loss_history");
        s.TestingLossHistory = testHist;
        s.TestingLossStepIndices = GetIntList("testingLossStepIndices");
        s.LossStepIndices = GetIntList("lossStepIndices");
        s.LossHistoryStartStep = GetInt("lossHistoryStartStep") ?? 0;
        s.GlobalStep = GetInt("globalStep") ?? 0;
        s.CompletedRounds = GetInt("completedRounds") ?? 0;
        s.HighestVersionNum = GetInt("highestVersionNum") ?? 0;
        var candVer = GetStr("candidateVersion");
        if (string.IsNullOrWhiteSpace(candVer)) candVer = GetStr("candidate_version");
        s.CandidateVersion = candVer;
        s.ConsecutiveRejections = GetInt("consecutiveRejections") ?? 0;
        s.MaxConsecutiveRejections = GetInt("maxConsecutiveRejections") ?? 3;
        s.LoopHealth = GetStr("loopHealth");
        if (TryProp("diskWarnings", out var dwEl) && dwEl.ValueKind == JsonValueKind.Array)
        {
            var dw = new List<string>();
            foreach (var item in dwEl.EnumerateArray())
                if (item.ValueKind == JsonValueKind.String && !string.IsNullOrWhiteSpace(item.GetString()))
                    dw.Add(item.GetString()!);
            s.DiskWarnings = dw;
        }
        if (TryProp("aaProbeDelta", out var aaEl) && aaEl.ValueKind == JsonValueKind.Object)
        {
            try { s.AaProbeDelta = JsonSerializer.Deserialize<AaProbeDeltaModel>(aaEl.GetRawText()); }
            catch { s.AaProbeDelta = null; }
        }
        s.TestRows = GetInt("testRows") ?? 0;
        s.DiskFreedGb = GetDbl("diskFreedGb") ?? 0;
        s.OllamaQwenTags = GetInt("ollamaQwenTags") ?? 1;
        s.ActiveModelDigest = GetStr("activeModelDigest");
        s.WeightDecay = GetDbl("weightDecay");
        s.RoundSteps = GetInt("roundSteps");
        s.ReuseFraction = GetDbl("reuseFraction");
        if (TryProp("fit", out var fitEl) && fitEl.ValueKind == JsonValueKind.Object)
        {
            try
            {
                s.Fit = JsonSerializer.Deserialize<FitStatusModel>(fitEl.GetRawText());
            }
            catch { s.Fit = null; }
        }
        if (TryProp("fitTimeline", out var ftEl) && ftEl.ValueKind == JsonValueKind.Array)
        {
            var list = new List<FitTimelinePointModel>();
            foreach (var item in ftEl.EnumerateArray())
            {
                if (item.ValueKind != JsonValueKind.Object) continue;
                try
                {
                    var pt = JsonSerializer.Deserialize<FitTimelinePointModel>(item.GetRawText());
                    if (pt != null && !string.IsNullOrWhiteSpace(pt.State))
                    {
                        pt.Confidence = Math.Clamp(pt.Confidence, 0.0, 1.0);
                        list.Add(pt);
                    }
                }
                catch { }
            }
            s.FitTimeline = list;
        }
        s.Method = GetStr("method");
        var dsList = GetStrList("datasets");
        if (dsList.Count == 0) dsList = GetStrList("activeDatasetPacks");
        s.Datasets = dsList;
        s.BaseModelTag = GetStr("baseModelTag");
        s.BaseModelDigest = GetStr("baseModelDigest");
        s.GrpoMeanReward = GetDbl("grpoMeanReward") ?? GetDbl("grpo_mean_reward") ?? GetDbl("rewardMean");
        s.GrpoPassRate = GetDbl("grpoPassRate") ?? GetDbl("grpo_pass_rate") ?? GetDbl("verifierPassRate");
        s.GrpoKlDivergence = GetDbl("grpoKlDivergence") ?? GetDbl("grpo_kl_divergence") ?? GetDbl("klDivergence");
        s.DpoRewardMargin = GetDbl("dpoRewardMargin") ?? GetDbl("dpo_reward_margin") ?? GetDbl("dpoMargin");
        s.DpoWinAccuracy = GetDbl("dpoWinAccuracy") ?? GetDbl("dpo_win_accuracy") ?? GetDbl("dpoPreferenceAcc");
        if ((TryProp("workloadMetrics", out var wmEl) || TryProp("workload_metrics", out wmEl))
            && wmEl.ValueKind == JsonValueKind.Object)
        {
            static double? ReadNestedDbl(JsonElement obj, params string[] names)
            {
                foreach (var n in names)
                {
                    if (obj.TryGetProperty(n, out var p) && p.ValueKind == JsonValueKind.Number && p.TryGetDouble(out var d) && double.IsFinite(d))
                        return d;
                }
                return null;
            }
            s.GrpoMeanReward ??= ReadNestedDbl(wmEl, "grpoMeanReward", "grpo_mean_reward");
            s.GrpoPassRate ??= ReadNestedDbl(wmEl, "grpoPassRate", "grpo_pass_rate");
            s.GrpoKlDivergence ??= ReadNestedDbl(wmEl, "grpoKlDivergence", "grpo_kl_divergence");
            s.DpoRewardMargin ??= ReadNestedDbl(wmEl, "dpoRewardMargin", "dpo_reward_margin");
            s.DpoWinAccuracy ??= ReadNestedDbl(wmEl, "dpoWinAccuracy", "dpo_win_accuracy");
        }
        s.ClusterTrainingActive = GetBool("clusterTrainingActive", false) || GetBool("cluster_training_active", false);
        var clusterNodes = GetStrList("participatingNodes");
        if (clusterNodes.Count == 0) clusterNodes = GetStrList("participating_nodes");
        s.ParticipatingNodes = clusterNodes;
        var syncStrat = GetStr("syncStrategy");
        if (string.IsNullOrEmpty(syncStrat)) syncStrat = GetStr("sync_strategy");
        s.SyncStrategy = syncStrat;
        s.CombinedVramMb = GetInt("combinedVramMb") ?? GetInt("combined_vram_mb") ?? 0;
        s.ClusterSyncRound = GetInt("clusterSyncRound") ?? GetInt("cluster_sync_round") ?? s.Round;
        var coordUrl = GetStr("clusterCoordinatorUrl");
        if (string.IsNullOrEmpty(coordUrl)) coordUrl = GetStr("cluster_coordinator_url");
        s.ClusterCoordinatorUrl = coordUrl;
        var sessId = GetStr("trainingSessionId");
        if (string.IsNullOrEmpty(sessId)) sessId = GetStr("training_session_id");
        s.TrainingSessionId = sessId;
        var runOrigin = GetStr("runOrigin");
        if (string.IsNullOrEmpty(runOrigin)) runOrigin = GetStr("run_origin");
        s.RunOrigin = runOrigin;
        s.FreshSession = GetBool("freshSession", false) || GetBool("fresh_session", false);
        var parMode = GetStr("parallelismMode");
        if (string.IsNullOrEmpty(parMode)) parMode = GetStr("parallelism_mode");
        s.ParallelismMode = parMode;
        var clusterErr = GetStr("clusterError");
        if (string.IsNullOrEmpty(clusterErr)) clusterErr = GetStr("cluster_error");
        if (string.IsNullOrEmpty(clusterErr)) clusterErr = GetStr("lastError");
        if (string.IsNullOrEmpty(clusterErr)) clusterErr = GetStr("last_error");
        s.ClusterError = clusterErr;
        var soloReason = GetStr("degradedSoloReason");
        if (string.IsNullOrEmpty(soloReason)) soloReason = GetStr("degraded_solo_reason");
        s.DegradedSoloReason = soloReason;
        s.ContainerEngine = GetBool("containerEngine", false) || GetBool("container_engine", false);
        var trBackend = GetStr("trainerBackend");
        if (string.IsNullOrEmpty(trBackend)) trBackend = GetStr("trainer_backend");
        s.TrainerBackend = trBackend;
        var hwBackend = GetStr("hardwareBackend");
        if (string.IsNullOrEmpty(hwBackend)) hwBackend = GetStr("hardware_backend");
        s.HardwareBackend = hwBackend;
        var rtMode = GetStr("runtimeMode");
        if (string.IsNullOrEmpty(rtMode)) rtMode = GetStr("runtime_mode");
        s.RuntimeMode = rtMode;
        var actLink = GetStr("activeLinkClass");
        if (string.IsNullOrEmpty(actLink)) actLink = GetStr("active_link_class");
        s.ActiveLinkClass = actLink;
        s.RttMs = GetDbl("rttMs") ?? GetDbl("rtt_ms");
        s.GoodputMbps = GetDbl("goodputMbps") ?? GetDbl("goodput_mbps");
        var telUrl = GetStr("telemetryUrl");
        if (string.IsNullOrEmpty(telUrl)) telUrl = GetStr("telemetry_url");
        s.TelemetryUrl = string.IsNullOrWhiteSpace(telUrl) ? null : telUrl;

        if ((TryProp("devices", out var devArr) || TryProp("nodes", out devArr))
            && devArr.ValueKind == JsonValueKind.Array)
        {
            var devList = new List<ClusterTrainingDeviceTelemetryDto>();
            foreach (var item in devArr.EnumerateArray())
            {
                if (item.ValueKind != JsonValueKind.Object) continue;
                try
                {
                    var d = JsonSerializer.Deserialize<ClusterTrainingDeviceTelemetryDto>(item.GetRawText(), _jsonOpts);
                    if (d != null) devList.Add(d);
                }
                catch { }
            }
            s.Devices = devList;
            if (string.IsNullOrWhiteSpace(s.ClusterError))
            {
                var devErrs = devList
                    .Where(d => !string.IsNullOrWhiteSpace(d.Error) || !d.Healthy)
                    .Select(d => $"{(!string.IsNullOrWhiteSpace(d.Hostname) ? d.Hostname : d.NodeId)}: {(string.IsNullOrWhiteSpace(d.Error) ? "unhealthy" : d.Error)}")
                    .ToList();
                if (devErrs.Count > 0)
                    s.ClusterError = string.Join(" | ", devErrs);
            }
        }

        var clusterTelemetry = ClusterTrainingTelemetryStore.TryParseFromJsonElement(root);
        if (clusterTelemetry != null)
        {
            if (clusterTelemetry.ParticipatingNodes.Count == 0 && s.ParticipatingNodes.Count > 0)
                clusterTelemetry = clusterTelemetry with { ParticipatingNodes = new List<string>(s.ParticipatingNodes) };
            ClusterTrainingTelemetryStore.Attach(s, clusterTelemetry);
            if (clusterTelemetry.StrataTraining != null)
                s.StrataTraining = clusterTelemetry.StrataTraining;
            if (!string.IsNullOrWhiteSpace(clusterTelemetry.ExportedGgufLoraPath))
                s.ExportedGgufLoraPath = clusterTelemetry.ExportedGgufLoraPath;
        }
        if (string.IsNullOrWhiteSpace(s.ExportedGgufLoraPath))
        {
            var exported = GetStr("exportedGgufLoraPath");
            if (string.IsNullOrEmpty(exported)) exported = GetStr("exported_gguf_lora_path");
            if (!string.IsNullOrWhiteSpace(exported)) s.ExportedGgufLoraPath = exported;
        }

        ReconcileTrainingEvalAndVersionFields(s);
        return s;
    }

    internal static void ReconcileTrainingEvalAndVersionFields(TrainingStatus? s)
    {
        if (s == null) return;
        s.EvalLossHistory ??= new List<double>();
        s.TestingLossHistory ??= new List<double>();

        // Mirror TestingLossHistory <-> EvalLossHistory when one is populated and the other is empty
        if (s.EvalLossHistory.Count == 0 && s.TestingLossHistory.Count > 0)
            s.EvalLossHistory = new List<double>(s.TestingLossHistory);
        else if (s.TestingLossHistory.Count == 0 && s.EvalLossHistory.Count > 0)
            s.TestingLossHistory = new List<double>(s.EvalLossHistory);

        // Fill EvalLoss from latest EvalLossHistory point (or TestingLoss) when missing
        if (!s.EvalLoss.HasValue || !double.IsFinite(s.EvalLoss.Value))
        {
            if (s.EvalLossHistory.Count > 0)
            {
                double lastEval = s.EvalLossHistory[^1];
                if (double.IsFinite(lastEval))
                    s.EvalLoss = lastEval;
            }
            else if (s.TestingLoss.HasValue && double.IsFinite(s.TestingLoss.Value))
            {
                s.EvalLoss = s.TestingLoss.Value;
            }
        }

        // Fill TestingLoss from EvalLoss if TestingLoss is missing
        if ((!s.TestingLoss.HasValue || !double.IsFinite(s.TestingLoss.Value))
            && s.EvalLoss.HasValue && double.IsFinite(s.EvalLoss.Value))
        {
            s.TestingLoss = s.EvalLoss.Value;
        }

        // Preserve AdapterVersion from CandidateVersion or ActiveVersion when blank
        if (string.IsNullOrWhiteSpace(s.AdapterVersion))
        {
            if (!string.IsNullOrWhiteSpace(s.CandidateVersion))
                s.AdapterVersion = s.CandidateVersion.Trim();
            else if (!string.IsNullOrWhiteSpace(s.ActiveVersion))
                s.AdapterVersion = s.ActiveVersion.Trim();
        }
    }

    internal static string SerializeStatsSnapshot(StatsSnapshot snap)
        => Utf8NoBom.GetString(SerializeStatsSnapshotUtf8(snap));

    internal static byte[] SerializeStatsSnapshotUtf8(StatsSnapshot snap)
    {
        ReconcileTrainingEvalAndVersionFields(snap?.TrainingStatus);
        byte[] baseBytes = JsonSerializer.SerializeToUtf8Bytes(snap);
        var telemetry = ClusterTrainingTelemetryStore.Get(snap?.TrainingStatus);
        if (telemetry == null || !telemetry.HasAnyMetric)
            return baseBytes;

        try
        {
            using var doc = JsonDocument.Parse(baseBytes);
            if (doc.RootElement.ValueKind != JsonValueKind.Object)
                return baseBytes;

            var buffer = new ArrayBufferWriter<byte>(baseBytes.Length + 512);
            using (var writer = new Utf8JsonWriter(buffer))
            {
                writer.WriteStartObject();
                foreach (var prop in doc.RootElement.EnumerateObject())
                {
                    if (prop.NameEquals("trainingStatus") && prop.Value.ValueKind == JsonValueKind.Object)
                    {
                        writer.WritePropertyName("trainingStatus");
                        writer.WriteStartObject();
                        foreach (var tsProp in prop.Value.EnumerateObject())
                        {
                            if (!WillTelemetryOverrideTrainingStatusProp(tsProp.Name, telemetry, snap?.TrainingStatus))
                                tsProp.WriteTo(writer);
                        }
                        WriteClusterTelemetryOverlayProperties(writer, telemetry, snap?.TrainingStatus);
                        writer.WriteEndObject();
                    }
                    else
                    {
                        prop.WriteTo(writer);
                    }
                }
                writer.WriteEndObject();
            }
            return buffer.WrittenSpan.ToArray();
        }
        catch
        {
            return baseBytes;
        }
    }

    private static bool WillTelemetryOverrideTrainingStatusProp(
        string propName,
        ClusterTrainingTelemetrySnapshot telemetry,
        TrainingStatus? ts)
    {
        return propName switch
        {
            "clusterSamplesPerSec" => telemetry.ClusterSamplesPerSec.HasValue && double.IsFinite(telemetry.ClusterSamplesPerSec.Value),
            "clusterTokensPerSec" => telemetry.ClusterTokensPerSec.HasValue && double.IsFinite(telemetry.ClusterTokensPerSec.Value),
            "clusterSpeedupRatio" => telemetry.ClusterSpeedupRatio.HasValue && double.IsFinite(telemetry.ClusterSpeedupRatio.Value),
            "parallelismMode" => !string.IsNullOrWhiteSpace(telemetry.ParallelismMode),
            "syncCoupling" => !string.IsNullOrWhiteSpace(telemetry.SyncCoupling),
            "asyncReplica" => telemetry.AsyncReplica.HasValue,
            "leaseTtlSec" => telemetry.LeaseTtlSec.HasValue,
            "lastStalenessTau" => telemetry.LastStalenessTau.HasValue,
            "deltaCompressionRatio" => telemetry.DeltaCompressionRatio.HasValue && double.IsFinite(telemetry.DeltaCompressionRatio.Value),
            "asyncAcceptedCount" => telemetry.AsyncAcceptedCount.HasValue,
            "asyncRejectedStaleCount" => telemetry.AsyncRejectedStaleCount.HasValue,
            "asyncRejectedCosineCount" => telemetry.AsyncRejectedCosineCount.HasValue,
            "asyncPendingCount" => telemetry.AsyncPendingCount.HasValue,
            "baselineStackSps" => telemetry.BaselineStackSps.HasValue && double.IsFinite(telemetry.BaselineStackSps.Value),
            "currentStackSps" => telemetry.CurrentStackSps.HasValue && double.IsFinite(telemetry.CurrentStackSps.Value),
            "monotonicSpeedupPct" => telemetry.MonotonicSpeedupPct.HasValue && double.IsFinite(telemetry.MonotonicSpeedupPct.Value),
            "autoReroutedReason" => !string.IsNullOrWhiteSpace(telemetry.AutoReroutedReason),
            "boundCoordinatorEndpoints" => telemetry.BoundCoordinatorEndpoints is { Count: > 0 },
            "containerEngine" => telemetry.ContainerEngine.HasValue,
            "trainerBackend" => !string.IsNullOrWhiteSpace(telemetry.TrainerBackend),
            "hardwareBackend" => !string.IsNullOrWhiteSpace(telemetry.HardwareBackend),
            "runtimeMode" => !string.IsNullOrWhiteSpace(telemetry.RuntimeMode),
            "activeLinkClass" => !string.IsNullOrWhiteSpace(telemetry.ActiveLinkClass),
            "rttMs" => telemetry.RttMs.HasValue && double.IsFinite(telemetry.RttMs.Value),
            "goodputMbps" => telemetry.GoodputMbps.HasValue && double.IsFinite(telemetry.GoodputMbps.Value),
            "clusterError" => !string.IsNullOrWhiteSpace(telemetry.ClusterError) && string.IsNullOrWhiteSpace(ts?.ClusterError),
            "degradedSoloReason" => !string.IsNullOrWhiteSpace(telemetry.DegradedSoloReason) && string.IsNullOrWhiteSpace(ts?.DegradedSoloReason),
            _ => false
        };
    }

    private static void WriteClusterTelemetryOverlayProperties(
        Utf8JsonWriter writer,
        ClusterTrainingTelemetrySnapshot telemetry,
        TrainingStatus? ts)
    {
        if (telemetry.ClusterSamplesPerSec.HasValue && double.IsFinite(telemetry.ClusterSamplesPerSec.Value))
            writer.WriteNumber("clusterSamplesPerSec", telemetry.ClusterSamplesPerSec.Value);
        if (telemetry.ClusterTokensPerSec.HasValue && double.IsFinite(telemetry.ClusterTokensPerSec.Value))
            writer.WriteNumber("clusterTokensPerSec", telemetry.ClusterTokensPerSec.Value);
        if (telemetry.ClusterSpeedupRatio.HasValue && double.IsFinite(telemetry.ClusterSpeedupRatio.Value))
            writer.WriteNumber("clusterSpeedupRatio", telemetry.ClusterSpeedupRatio.Value);
        if (!string.IsNullOrWhiteSpace(telemetry.ParallelismMode))
            writer.WriteString("parallelismMode", telemetry.ParallelismMode);
        if (!string.IsNullOrWhiteSpace(telemetry.SyncCoupling))
            writer.WriteString("syncCoupling", telemetry.SyncCoupling);
        if (telemetry.AsyncReplica.HasValue)
            writer.WriteBoolean("asyncReplica", telemetry.AsyncReplica.Value);
        if (telemetry.LeaseTtlSec.HasValue)
            writer.WriteNumber("leaseTtlSec", telemetry.LeaseTtlSec.Value);
        if (telemetry.LastStalenessTau.HasValue)
            writer.WriteNumber("lastStalenessTau", telemetry.LastStalenessTau.Value);
        if (telemetry.DeltaCompressionRatio.HasValue && double.IsFinite(telemetry.DeltaCompressionRatio.Value))
            writer.WriteNumber("deltaCompressionRatio", telemetry.DeltaCompressionRatio.Value);
        if (telemetry.AsyncAcceptedCount.HasValue)
            writer.WriteNumber("asyncAcceptedCount", telemetry.AsyncAcceptedCount.Value);
        if (telemetry.AsyncRejectedStaleCount.HasValue)
            writer.WriteNumber("asyncRejectedStaleCount", telemetry.AsyncRejectedStaleCount.Value);
        if (telemetry.AsyncRejectedCosineCount.HasValue)
            writer.WriteNumber("asyncRejectedCosineCount", telemetry.AsyncRejectedCosineCount.Value);
        if (telemetry.AsyncPendingCount.HasValue)
            writer.WriteNumber("asyncPendingCount", telemetry.AsyncPendingCount.Value);
        if (telemetry.BaselineStackSps.HasValue && double.IsFinite(telemetry.BaselineStackSps.Value))
            writer.WriteNumber("baselineStackSps", telemetry.BaselineStackSps.Value);
        if (telemetry.CurrentStackSps.HasValue && double.IsFinite(telemetry.CurrentStackSps.Value))
            writer.WriteNumber("currentStackSps", telemetry.CurrentStackSps.Value);
        if (telemetry.MonotonicSpeedupPct.HasValue && double.IsFinite(telemetry.MonotonicSpeedupPct.Value))
            writer.WriteNumber("monotonicSpeedupPct", telemetry.MonotonicSpeedupPct.Value);
        if (!string.IsNullOrWhiteSpace(telemetry.AutoReroutedReason))
            writer.WriteString("autoReroutedReason", telemetry.AutoReroutedReason);
        if (telemetry.BoundCoordinatorEndpoints is { Count: > 0 } eps)
        {
            writer.WritePropertyName("boundCoordinatorEndpoints");
            JsonSerializer.Serialize(writer, eps);
        }
        if (telemetry.ContainerEngine.HasValue)
            writer.WriteBoolean("containerEngine", telemetry.ContainerEngine.Value);
        if (!string.IsNullOrWhiteSpace(telemetry.TrainerBackend))
            writer.WriteString("trainerBackend", telemetry.TrainerBackend);
        if (!string.IsNullOrWhiteSpace(telemetry.HardwareBackend))
            writer.WriteString("hardwareBackend", telemetry.HardwareBackend);
        if (!string.IsNullOrWhiteSpace(telemetry.RuntimeMode))
            writer.WriteString("runtimeMode", telemetry.RuntimeMode);
        if (!string.IsNullOrWhiteSpace(telemetry.ActiveLinkClass))
            writer.WriteString("activeLinkClass", telemetry.ActiveLinkClass);
        if (telemetry.RttMs.HasValue && double.IsFinite(telemetry.RttMs.Value))
            writer.WriteNumber("rttMs", telemetry.RttMs.Value);
        if (telemetry.GoodputMbps.HasValue && double.IsFinite(telemetry.GoodputMbps.Value))
            writer.WriteNumber("goodputMbps", telemetry.GoodputMbps.Value);
        if (!string.IsNullOrWhiteSpace(telemetry.ClusterError) && string.IsNullOrWhiteSpace(ts?.ClusterError))
            writer.WriteString("clusterError", telemetry.ClusterError);
        if (!string.IsNullOrWhiteSpace(telemetry.DegradedSoloReason) && string.IsNullOrWhiteSpace(ts?.DegradedSoloReason))
            writer.WriteString("degradedSoloReason", telemetry.DegradedSoloReason);
    }

    internal static void NormalizeTrainingStatus(TrainingStatus status)
    {
        status.State ??= "idle";
        status.Stage ??= "";
        status.StageDetail ??= "";
        if (status.StageTotal <= 0) status.StageTotal = 5;
        status.StartedUtc ??= "";
        status.UpdatedUtc ??= "";
        status.AdapterVersion ??= "";
        status.BaseModelLabel ??= "";
        status.LoraConfigSummary ??= "";
        status.LastResult ??= "";
        status.ActiveVersion = string.IsNullOrWhiteSpace(status.ActiveVersion) ? "base" : status.ActiveVersion;
        status.ActiveModelDigest ??= "";
        status.ParticipatingNodes ??= new List<string>();
        status.SyncStrategy ??= "";
        status.TrainingSessionId ??= "";
        status.RunOrigin ??= "";
        status.ParallelismMode ??= "";
        status.ClusterError ??= "";
        status.DegradedSoloReason ??= "";
        status.TrainerBackend ??= "";
        status.HardwareBackend ??= "";
        status.RuntimeMode ??= "";
        status.ActiveLinkClass ??= "";
        status.Devices ??= new List<ClusterTrainingDeviceTelemetryDto>();
        status.Method ??= "";
        status.Datasets ??= new List<string>();
        status.BaseModelTag ??= "";
        status.BaseModelDigest ??= "";
        status.LossHistory ??= new List<double>();
        status.EvalLossHistory ??= new List<double>();
        status.TestingLossHistory ??= new List<double>();
        status.TestingLossStepIndices ??= new List<int>();
        status.TestingLossCategories ??= new Dictionary<string, TestingLossCategoryModel>();
        status.LogTail ??= new List<string>();
        status.FitTimeline ??= new List<FitTimelinePointModel>();
        if (status.Fit != null)
        {
            status.Fit.State = string.IsNullOrWhiteSpace(status.Fit.State) ? "warming_up" : status.Fit.State;
            status.Fit.Severity = string.IsNullOrWhiteSpace(status.Fit.Severity) ? "neutral" : status.Fit.Severity;
            status.Fit.Explanation ??= "";
            status.Fit.Confidence = Math.Clamp(status.Fit.Confidence, 0.0, 1.0);
        }
        ReconcileTrainingEvalAndVersionFields(status);
    }

    private List<string> ReadNewestTrainingLogTail(int maxLines = 16)
    {
        var result = new List<string>();
        try
        {
            string logsDir = EffectiveTrainingLogsDir;
            if (!Directory.Exists(logsDir)) return result;

            FileInfo? newest = null;
            foreach (var path in Directory.EnumerateFiles(logsDir, "train-*.log"))
            {
                var fi = new FileInfo(path);
                if (newest == null || fi.LastWriteTimeUtc > newest.LastWriteTimeUtc)
                {
                    newest = fi;
                }
            }

            if (newest == null || newest.Length == 0) return result;

            using var fs = new FileStream(newest.FullName, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            const long maxTailBytes = 32 * 1024;
            bool seeked = fs.Length > maxTailBytes;
            if (seeked)
            {
                fs.Seek(-maxTailBytes, SeekOrigin.End);
            }

            using var sr = new StreamReader(fs, Encoding.UTF8, detectEncodingFromByteOrderMarks: !seeked);
            if (seeked)
            {
                _ = sr.ReadLine(); // Discard partial line after seek
            }

            var queue = new Queue<string>(maxLines + 1);
            string? line;
            while ((line = sr.ReadLine()) != null)
            {
                var trimmed = line.TrimEnd('\r', '\n');
                if (string.IsNullOrWhiteSpace(trimmed)) continue;
                if (queue.Count >= maxLines) queue.Dequeue();
                queue.Enqueue(trimmed);
            }
            result.AddRange(queue);
        }
        catch { }
        return result;
    }

    private void SweepLingeringTrainingPython()
    {
        try
        {
            const string script =
                "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" -ErrorAction SilentlyContinue | " +
                "Where-Object { $_.CommandLine -and ($_.CommandLine.IndexOf('continuous_trainer.py', [System.StringComparison]::OrdinalIgnoreCase) -ge 0 -or $_.CommandLine.IndexOf('train_lora.py', [System.StringComparison]::OrdinalIgnoreCase) -ge 0) } | " +
                "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }";
            var encoded = Convert.ToBase64String(Encoding.Unicode.GetBytes(script));
            var psi = new ProcessStartInfo
            {
                FileName = "powershell.exe",
                Arguments = $"-NoProfile -NonInteractive -WindowStyle Hidden -EncodedCommand {encoded}",
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            };
            using var p = Process.Start(psi);
            if (p == null)
            {
                RecordRecoveryError("SweepLingeringTrainingPython", null, "Process.Start returned null");
                return;
            }
            p.WaitForExit(5000);
        }
        catch (Exception ex)
        {
            RecordRecoveryError("SweepLingeringTrainingPython", ex);
        }
    }

    private void WriteTrainingStatusFile(TrainingStatus status)
    {
        try
        {
            var path = EffectiveTrainingStatusPath;
            var json = JsonSerializer.Serialize(status, IndentedJsonOpts);
            AtomicFileStore.WriteTextAtomic(path, json, AtomicFileStore.IsValidJson);
        }
        catch (Exception ex)
        {
            RecordRecoveryError("WriteTrainingStatusFile", ex);
        }
    }

    internal static bool IsProcessAlive(int pid)
    {
        if (pid <= 0) return false;
        try
        {
            using var p = Process.GetProcessById(pid);
            return !p.HasExited;
        }
        catch
        {
            return false;
        }
    }

    private bool CheckProcessAlive(int pid)
    {
        if (pid <= 0) return false;
        return ProcessAliveCheckOverride != null
            ? ProcessAliveCheckOverride(pid)
            : IsProcessAlive(pid);
    }

    private int ReadPidFromRunLockFile(string lockPath)
    {
        try
        {
            if (!File.Exists(lockPath)) return 0;
            using var fs = new FileStream(lockPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            using var sr = new StreamReader(fs, Utf8NoBom, detectEncodingFromByteOrderMarks: true);
            var raw = TelemetryStore.StripUtf8Bom(sr.ReadToEnd());
            if (string.IsNullOrWhiteSpace(raw)) return 0;
            using var doc = JsonDocument.Parse(raw);
            if (doc.RootElement.ValueKind != JsonValueKind.Object) return 0;
            if (doc.RootElement.TryGetProperty("pid", out var pEl))
            {
                if (pEl.ValueKind == JsonValueKind.Number && pEl.TryGetInt32(out var iv)) return iv;
                if (pEl.ValueKind == JsonValueKind.String && int.TryParse(pEl.GetString(), out var sv)) return sv;
            }
        }
        catch { }
        return 0;
    }

    private (string State, int Pid, int ChildPid) ReadRawTrainingStatusStateAndPids(string statusPath)
    {
        string state = "";
        int statusPid = 0;
        int childPid = 0;
        try
        {
            if (!File.Exists(statusPath)) return (state, statusPid, childPid);
            using var fs = new FileStream(statusPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            using var sr = new StreamReader(fs, Utf8NoBom, detectEncodingFromByteOrderMarks: true);
            var raw = TelemetryStore.StripUtf8Bom(sr.ReadToEnd());
            if (string.IsNullOrWhiteSpace(raw)) return (state, statusPid, childPid);
            using var doc = JsonDocument.Parse(raw);
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object) return (state, statusPid, childPid);
            foreach (var prop in root.EnumerateObject())
            {
                if (prop.Name.Equals("state", StringComparison.OrdinalIgnoreCase) && prop.Value.ValueKind == JsonValueKind.String)
                {
                    state = (prop.Value.GetString() ?? "").Trim();
                }
                else if (prop.Name.Equals("pid", StringComparison.OrdinalIgnoreCase))
                {
                    if (prop.Value.ValueKind == JsonValueKind.Number && prop.Value.TryGetInt32(out var iv))
                        statusPid = iv;
                    else if (prop.Value.ValueKind == JsonValueKind.String && int.TryParse(prop.Value.GetString(), out var sv))
                        statusPid = sv;
                }
                else if (prop.Name.Equals("childPid", StringComparison.OrdinalIgnoreCase))
                {
                    if (prop.Value.ValueKind == JsonValueKind.Number && prop.Value.TryGetInt32(out var iv))
                        childPid = iv;
                    else if (prop.Value.ValueKind == JsonValueKind.String && int.TryParse(prop.Value.GetString(), out var sv))
                        childPid = sv;
                }
            }
        }
        catch { }
        return (state, statusPid, childPid);
    }

    private void PatchTrainingStatusRecoveredStaleLock(string statusPath, int deadPid, DateTimeOffset now)
    {
        try
        {
            JsonObject node;
            if (AtomicFileStore.TryReadTextWithRecovery(statusPath, AtomicFileStore.IsValidJson, out string? raw, out _, out _)
                && !string.IsNullOrWhiteSpace(raw))
            {
                try
                {
                    node = (JsonNode.Parse(raw) as JsonObject) ?? new JsonObject();
                }
                catch
                {
                    node = new JsonObject();
                }
            }
            else
            {
                node = new JsonObject();
            }

            string nowIso = now.ToString("o");
            node["state"] = "failed";
            node["stage"] = "recovered_stale_lock";
            node["stageDetail"] = deadPid > 0
                ? $"Recovered stale training lock (dead PID {deadPid})"
                : "Recovered stale training lock (process no longer alive)";
            node["pid"] = 0;
            node["childPid"] = 0;
            node["updatedUtc"] = nowIso;
            node["lastResult"] = "Recovered from stale training lock";

            AtomicFileStore.WriteTextAtomic(statusPath, node.ToJsonString(IndentedJsonOpts), AtomicFileStore.IsValidJson);
        }
        catch (Exception ex)
        {
            RecordRecoveryError("PatchTrainingStatusRecoveredStaleLock", ex);
        }
    }

    internal bool ReapStaleTrainingLockIfDead()
    {
        bool reaped = false;
        lock (_trainLock)
        {
            var now = UtcNow();
            string runLockPath = EffectiveRunLockPath;
            string statusPath = EffectiveTrainingStatusPath;

            bool runLockExists = File.Exists(runLockPath);
            int runLockPid = runLockExists ? ReadPidFromRunLockFile(runLockPath) : 0;

            bool statusExists = File.Exists(statusPath);
            var (rawState, statusPid, statusChildPid) = statusExists
                ? ReadRawTrainingStatusStateAndPids(statusPath)
                : ("", 0, 0);

            bool statusClaimsActive = rawState.Equals("running", StringComparison.OrdinalIgnoreCase)
                || rawState.Equals("evaluating", StringComparison.OrdinalIgnoreCase)
                || rawState.Equals("training", StringComparison.OrdinalIgnoreCase);

            if (!runLockExists && !statusClaimsActive)
            {
                _staleLockFirstObservedUtc = null;
                return false;
            }

            var liveClusterForReap = ClusterStatusProviderOverride != null
                ? ClusterStatusProviderOverride()
                : Volatile.Read(ref _cachedClusterStatus);
            bool containerTrainingActive = liveClusterForReap?.Training?.Active == true;

            bool anyPidAlive = containerTrainingActive
                || (_launchedTrainPid > 0 && CheckProcessAlive(_launchedTrainPid))
                || (runLockPid > 0 && CheckProcessAlive(runLockPid))
                || (statusPid > 0 && CheckProcessAlive(statusPid))
                || (statusChildPid > 0 && CheckProcessAlive(statusChildPid));

            if (anyPidAlive)
            {
                _staleLockFirstObservedUtc = null;
                return false;
            }

            if (!_staleLockFirstObservedUtc.HasValue || now < _staleLockFirstObservedUtc.Value)
            {
                _staleLockFirstObservedUtc = now;
                return false;
            }

            if ((now - _staleLockFirstObservedUtc.Value) <= StaleLockGracePeriod)
            {
                return false;
            }

            int deadPid = runLockPid > 0
                ? runLockPid
                : (statusPid > 0 ? statusPid : (statusChildPid > 0 ? statusChildPid : _launchedTrainPid));

            if (runLockExists)
            {
                DeleteFileWithRetry(runLockPath);
            }

            if (statusClaimsActive || !statusExists || string.IsNullOrWhiteSpace(rawState))
            {
                PatchTrainingStatusRecoveredStaleLock(statusPath, deadPid, now);
            }

            _launchedTrainPid = 0;
            _staleLockFirstObservedUtc = null;
            reaped = true;
        }

        if (reaped && IsHostOrStandaloneRole())
        {
            Volatile.Write(
                ref _lastAutoRecoveryTask,
                TryAutoRecoverInferenceAsync(_cts.Token, bypassBackoff: true, fromStaleLockReap: true));
        }

        return reaped;
    }

    private int ReadLiveRunLockPid()
    {
        int pid = ReadPidFromRunLockFile(EffectiveRunLockPath);
        return pid > 0 && CheckProcessAlive(pid) ? pid : 0;
    }

    internal TrainingLockState EvaluateTrainingLockState()
    {
        bool hasPauseMarker = File.Exists(EffectivePauseForQueryPath);
        int livePid = 0;
        string state = "";
        bool statusContainerEngine = false;

        if (_launchedTrainPid > 0 && CheckProcessAlive(_launchedTrainPid))
        {
            livePid = _launchedTrainPid;
        }

        if (livePid <= 0)
        {
            livePid = ReadLiveRunLockPid();
        }

        try
        {
            var statusPath = EffectiveTrainingStatusPath;
            if (File.Exists(statusPath))
            {
                using var fs = new FileStream(statusPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
                using var sr = new StreamReader(fs, Utf8NoBom, detectEncodingFromByteOrderMarks: true);
                var raw = TelemetryStore.StripUtf8Bom(sr.ReadToEnd());
                if (!string.IsNullOrWhiteSpace(raw))
                {
                    using var doc = JsonDocument.Parse(raw);
                    var root = doc.RootElement;
                    if (root.ValueKind == JsonValueKind.Object)
                    {
                        int statusPid = 0;
                        int childPid = 0;
                        foreach (var prop in root.EnumerateObject())
                        {
                            if (prop.Name.Equals("state", StringComparison.OrdinalIgnoreCase) && prop.Value.ValueKind == JsonValueKind.String)
                            {
                                state = (prop.Value.GetString() ?? "").Trim();
                            }
                            else if (prop.Name.Equals("containerEngine", StringComparison.OrdinalIgnoreCase)
                                && (prop.Value.ValueKind == JsonValueKind.True || prop.Value.ValueKind == JsonValueKind.False))
                            {
                                statusContainerEngine = prop.Value.GetBoolean();
                            }
                            else if (prop.Name.Equals("pid", StringComparison.OrdinalIgnoreCase))
                            {
                                if (prop.Value.ValueKind == JsonValueKind.Number && prop.Value.TryGetInt32(out var iv))
                                    statusPid = iv;
                                else if (prop.Value.ValueKind == JsonValueKind.String && int.TryParse(prop.Value.GetString(), out var sv))
                                    statusPid = sv;
                            }
                            else if (prop.Name.Equals("childPid", StringComparison.OrdinalIgnoreCase))
                            {
                                if (prop.Value.ValueKind == JsonValueKind.Number && prop.Value.TryGetInt32(out var iv))
                                    childPid = iv;
                                else if (prop.Value.ValueKind == JsonValueKind.String && int.TryParse(prop.Value.GetString(), out var sv))
                                    childPid = sv;
                            }
                        }

                        bool stateIsActive = state.Equals("running", StringComparison.OrdinalIgnoreCase)
                            || state.Equals("evaluating", StringComparison.OrdinalIgnoreCase)
                            || state.Equals("stopping", StringComparison.OrdinalIgnoreCase)
                            || state.Equals("training", StringComparison.OrdinalIgnoreCase);

                        if (livePid <= 0 && stateIsActive)
                        {
                            if (statusPid > 0 && CheckProcessAlive(statusPid))
                                livePid = statusPid;
                            else if (childPid > 0 && CheckProcessAlive(childPid))
                                livePid = childPid;
                        }
                    }
                }
            }
        }
        catch { }

        var liveClusterForLock = ClusterStatusProviderOverride != null
            ? ClusterStatusProviderOverride()
            : Volatile.Read(ref _cachedClusterStatus);
        bool containerManagedActive = (statusContainerEngine || liveClusterForLock?.Training?.ContainerEngine == true)
            && liveClusterForLock?.Training?.Active == true;

        bool pidAlive = livePid > 0;
        bool activeLocked = pidAlive || containerManagedActive;
        bool pausedForQuery = !activeLocked && (hasPauseMarker || state.Equals("paused_for_query", StringComparison.OrdinalIgnoreCase));
        string reason = pidAlive
            ? (hasPauseMarker ? "pausing_for_query" : "training_pid_alive")
            : (containerManagedActive
                ? "container_cluster_training_active"
                : (pausedForQuery ? "paused_for_query" : "unlocked"));

        return new TrainingLockState(
            ActiveLocked: activeLocked,
            PidAlive: pidAlive,
            LivePid: livePid,
            PausedForQuery: pausedForQuery,
            Reason: reason);
    }

    internal static string BuildTrainingScriptArguments(
        string trainingScriptPath,
        string trainingWorkDir,
        bool enableContinuous,
        OfloConfig? cfg,
        IReadOnlyList<ClusterTrainParticipantDto>? activeParticipants = null,
        string? clusterRoleOverride = null,
        string? clusterNodesFilePath = null,
        bool freshSession = false,
        string? trainingSessionId = null)
    {
        var sb = new StringBuilder();
        sb.Append(enableContinuous
            ? $"-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File \"{trainingScriptPath}\" -BaseDir \"{trainingWorkDir}\" -Force -Continuous"
            : $"-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File \"{trainingScriptPath}\" -BaseDir \"{trainingWorkDir}\" -WindowEnd 05:50");

        if (freshSession)
            sb.Append(" -FreshSession");
        if (!string.IsNullOrWhiteSpace(trainingSessionId))
            sb.Append($" -TrainingSessionId \"{trainingSessionId.Trim()}\"");

        var cluster = cfg?.Cluster;
        var trainCfg = cluster?.Training;
        bool clusterTrainActive = !string.IsNullOrWhiteSpace(clusterRoleOverride)
            || (cfg != null
                && cluster != null
                && trainCfg != null
                && (cfg.Role == OfloRole.Cluster || cluster.Enabled)
                && trainCfg.Enabled);

        if (clusterTrainActive)
        {
            string clusterRoleArg = !string.IsNullOrWhiteSpace(clusterRoleOverride)
                ? clusterRoleOverride.Trim()
                : (cluster != null && cluster.NodeMode == ClusterMachineRole.Host ? "worker" : "server");
            string syncStrategyArg = (trainCfg?.SyncStrategy ?? ClusterTrainSyncStrategy.DiLoCo).ToCliArg();
            string parallelismModeArg = (trainCfg?.ParallelismMode ?? ClusterParallelismMode.Auto) switch
            {
                ClusterParallelismMode.DataParallel => "data_parallel",
                ClusterParallelismMode.PipelineModelParallel => "pipeline_model_parallel",
                ClusterParallelismMode.Hybrid => "hybrid",
                _ => "auto",
            };
            int syncEverySteps = Math.Clamp(trainCfg != null && trainCfg.SyncEverySteps > 0 ? trainCfg.SyncEverySteps : 8, 1, 256);
            string networkModeArg = (cluster?.NetworkLinkMode ?? ClusterNetworkLinkMode.Lan).ToCliArg();

            sb.Append(" -ClusterMode");
            sb.Append($" -ClusterRole \"{clusterRoleArg}\"");
            sb.Append($" -SyncStrategy \"{syncStrategyArg}\"");
            sb.Append($" -ParallelismMode \"{parallelismModeArg}\"");
            sb.Append($" -SyncEverySteps {syncEverySteps}");
            sb.Append($" -ClusterNetworkMode \"{networkModeArg}\"");
            if (trainCfg?.RequireCluster == true)
                sb.Append(" -RequireCluster");
            string normTrainerBackend = ClusterTrainerBackendCatalog.Normalize(trainCfg?.TrainerBackend);
            if (!string.Equals(normTrainerBackend, "native", StringComparison.OrdinalIgnoreCase))
                sb.Append($" -TrainerBackend \"{normTrainerBackend}\"");

            if (!string.IsNullOrWhiteSpace(clusterNodesFilePath))
            {
                // File reference (@path) avoids Windows PowerShell 5.1 command-line JSON quote-mangling
                sb.Append($" -ClusterNodesJson \"@{clusterNodesFilePath}\"");
            }
            else if (activeParticipants != null && activeParticipants.Count > 0)
            {
                string nodesJson = ClusterTrainingParticipantPlanner.SerializeActiveParticipantsJson(activeParticipants);
                string escapedJson = nodesJson.Replace("\\", "\\\\").Replace("\"", "\\\"");
                sb.Append($" -ClusterNodesJson \"{escapedJson}\"");
            }
        }

        return sb.ToString();
    }

    internal static readonly string[] RequiredHybridTrainingModules =
    {
        "wire_codec.py",
        "async_diloco_merge.py",
        "background_uploader.py",
        "cluster_trainer.py",
        "cluster_worker_runner.py",
        "cluster_client.py",
        "continuous_trainer.py",
        "dataset_cursor.py",
        "method_runners.py",
        "requirements-training.txt"
    };

    internal static bool IsStageableTrainingFile(string fileName)
    {
        if (string.IsNullOrWhiteSpace(fileName)) return false;
        if (fileName.Equals("config.json", StringComparison.OrdinalIgnoreCase)
            || fileName.Equals("gold.jsonl", StringComparison.OrdinalIgnoreCase))
            return false;
        string ext = Path.GetExtension(fileName);
        return ext.Equals(".py", StringComparison.OrdinalIgnoreCase)
            || ext.Equals(".ps1", StringComparison.OrdinalIgnoreCase)
            || fileName.Equals("training-packs.json", StringComparison.OrdinalIgnoreCase)
            || fileName.Equals("requirements-training.txt", StringComparison.OrdinalIgnoreCase);
    }

    internal static int SyncTrainingStagingDirectory(string bundledDir, string trainingWorkDir)
    {
        if (string.IsNullOrWhiteSpace(bundledDir) || string.IsNullOrWhiteSpace(trainingWorkDir))
            return 0;
        if (!Directory.Exists(bundledDir) || !Directory.Exists(trainingWorkDir))
            return 0;
        if (string.Equals(Path.GetFullPath(bundledDir), Path.GetFullPath(trainingWorkDir), StringComparison.OrdinalIgnoreCase))
            return 0;

        int copied = 0;
        string scriptsSubDir = Path.Combine(trainingWorkDir, "scripts");
        foreach (string src in Directory.EnumerateFiles(bundledDir))
        {
            string fn = Path.GetFileName(src);
            if (!IsStageableTrainingFile(fn))
                continue;

            var srcInfo = new FileInfo(src);
            static bool NeedsCopy(FileInfo srcFi, string dstPath)
            {
                if (!File.Exists(dstPath)) return true;
                var dstFi = new FileInfo(dstPath);
                return srcFi.LastWriteTimeUtc > dstFi.LastWriteTimeUtc || srcFi.Length != dstFi.Length;
            }

            string dst = Path.Combine(trainingWorkDir, fn);
            if (NeedsCopy(srcInfo, dst))
            {
                try
                {
                    File.Copy(src, dst, overwrite: true);
                    copied++;
                }
                catch { }
            }
            if (!fn.Equals("run-training.ps1", StringComparison.OrdinalIgnoreCase) && Directory.Exists(scriptsSubDir))
            {
                string dstScript = Path.Combine(scriptsSubDir, fn);
                if (NeedsCopy(srcInfo, dstScript))
                {
                    try { File.Copy(src, dstScript, overwrite: true); } catch { }
                }
            }
        }
        return copied;
    }

    private void SyncBundledTrainingScriptsBeforeLaunch(string trainingWorkDir)
    {
        if (string.IsNullOrWhiteSpace(trainingWorkDir) || !Directory.Exists(trainingWorkDir)) return;
        try
        {
            string? bundledDir = null;
            string? installRoot = AutoUpdateService.DeriveInstallRootFromExe(Environment.ProcessPath);
            if (!string.IsNullOrWhiteSpace(installRoot))
            {
                string candidate = Path.Combine(installRoot, "local-aide", "training-staging");
                if (Directory.Exists(candidate))
                    bundledDir = candidate;
            }
            if (bundledDir == null)
            {
                string repoRoot = OfloConfigStore?.ResolveRepoRoot() ?? "";
                if (!string.IsNullOrWhiteSpace(repoRoot))
                {
                    string repoCand = Path.Combine(repoRoot, "local-aide", "training-staging");
                    if (Directory.Exists(repoCand))
                        bundledDir = repoCand;
                }
            }
            if (bundledDir != null)
            {
                SyncTrainingStagingDirectory(bundledDir, trainingWorkDir);
            }
        }
        catch { }
    }

    internal static bool ShouldSilentlyFallbackToSolo(bool isClusterLaunch, bool earlyCrash, int exitCode) => false;

    internal static void ApplyWatchdogClusterFailureStatus(
        TrainingStatus cur,
        bool isClusterLaunch,
        int exitCode,
        double aliveSecs,
        string errSummary,
        List<string> tailSnapshot,
        DateTimeOffset nowUtc)
    {
        cur.State = "failed";
        cur.Stage = isClusterLaunch ? "cluster_error" : "startup_error";
        cur.StageDetail = isClusterLaunch
            ? $"Cluster trainer exited (code {exitCode} after {aliveSecs:0.1}s): {errSummary}"
            : $"Trainer exited (code {exitCode}): {errSummary}";
        cur.LastResult = errSummary;
        cur.Pid = 0;
        cur.UpdatedUtc = nowUtc.ToString("o");
        if (isClusterLaunch)
        {
            cur.ClusterError = errSummary;
            cur.DegradedSoloReason = $"Cluster launch exited early (code {exitCode} after {aliveSecs:0.1}s); silent solo fallback is disabled.";
        }
        if (tailSnapshot.Count > 0)
            cur.LogTail = tailSnapshot;
    }

    private void AttachTrainingProcessWatchdog(
        Process proc,
        int pid,
        bool isClusterLaunch,
        bool enableContinuous,
        bool allowClusterFallback)
    {
        var capturedLines = new List<string>(64);
        var lineLock = new object();

        void AddLine(string prefix, string? line)
        {
            if (string.IsNullOrWhiteSpace(line)) return;
            lock (lineLock)
            {
                capturedLines.Add($"[{DateTime.Now:yyyy-MM-dd HH:mm:ss}] {prefix}{line.TrimEnd()}");
                if (capturedLines.Count > 40) capturedLines.RemoveAt(0);
            }
        }

        proc.OutputDataReceived += (_, e) => AddLine("", e.Data);
        proc.ErrorDataReceived += (_, e) => AddLine("[ERR] ", e.Data);
        try { proc.BeginOutputReadLine(); } catch { }
        try { proc.BeginErrorReadLine(); } catch { }

        var launchedAt = DateTime.UtcNow;
        _ = Task.Run(() =>
        {
            try
            {
                proc.WaitForExit();
                int exitCode = proc.ExitCode;
                double aliveSecs = (DateTime.UtcNow - launchedAt).TotalSeconds;
                bool earlyCrash = exitCode != 0 && aliveSecs < 30.0;

                List<string> tailSnapshot;
                lock (lineLock) tailSnapshot = new List<string>(capturedLines);

                if (exitCode != 0)
                {
                    string errSummary = tailSnapshot.LastOrDefault(l => l.Contains("[ERR]", StringComparison.Ordinal) || l.Contains("FATAL", StringComparison.OrdinalIgnoreCase))
                        ?? tailSnapshot.LastOrDefault()
                        ?? $"Training script exited with code {exitCode} after {aliveSecs:0.1}s";

                    RecordRecoveryError("TrainingProcessExit", null, $"PID {pid} exit={exitCode} ({aliveSecs:0.1}s): {errSummary}");

                    // Never silently mask cluster launch failures by restarting with forceDisableCluster: true.
                    // Surface explicit clusterError / degradedSoloReason telemetry directly to the UI.
                    if (isClusterLaunch && !File.Exists(EffectiveStopFlagPath) && !_cts.IsCancellationRequested)
                    {
                        RecordRecoveryError("ClusterTrainError", null, $"Cluster launch failed (exit={exitCode}, {aliveSecs:0.1}s): {errSummary}");
                    }

                    // Write exact captured stderr/stdout into training-status.json so UI never shows blind "dead PID"
                    var cur = ReadTrainingStatus();
                    bool stillClaimsActive = string.Equals(cur.State, "running", StringComparison.OrdinalIgnoreCase)
                        || string.Equals(cur.State, "evaluating", StringComparison.OrdinalIgnoreCase);
                    if (stillClaimsActive && (cur.Pid == pid || cur.Pid == 0))
                    {
                        ApplyWatchdogClusterFailureStatus(cur, isClusterLaunch, exitCode, aliveSecs, errSummary, tailSnapshot, UtcNow());
                        WriteTrainingStatusFile(cur);
                    }
                }
            }
            catch { }
            finally
            {
                try { proc.Dispose(); } catch { }
            }
        });
    }

    internal List<ClusterPeerDto> BuildCombinedClusterPeersForTraining()
        => MergeClusterPeersForTraining(TryFetchLiveClusterPeersSync());

    internal async Task<List<ClusterPeerDto>> BuildCombinedClusterPeersForTrainingAsync(CancellationToken ct = default)
        => MergeClusterPeersForTraining(await TryFetchLiveClusterPeersAsync(ct).ConfigureAwait(false));

    private List<ClusterPeerDto> MergeClusterPeersForTraining(IReadOnlyList<ClusterPeerDto>? livePeers)
    {
        var merged = new List<ClusterPeerDto>();
        var seenIds = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var seenMachines = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        if (livePeers != null)
        {
            foreach (var p in livePeers)
            {
                if (p == null) continue;
                merged.Add(p);
                if (!string.IsNullOrWhiteSpace(p.NodeId)) seenIds.Add(p.NodeId.Trim());
                if (!string.IsNullOrWhiteSpace(p.HostName)) seenMachines.Add(p.HostName.Trim());
            }
        }

        // Merge live contributing Host PCs reported via /oflo/cluster/host-contribution (:11435)
        // so paired workstations (e.g. RTX 5080 Host) are ALWAYS pooled with ServerPC even when
        // they report on :11435 rather than the :11438 Rust supervisor.
        var now = DateTime.UtcNow;
        foreach (var kv in _hostContributions)
        {
            var entry = kv.Value;
            if ((now - entry.RecordedUtc) > HostContributionTtl) continue;
            var r = entry.Report;
            if (!r.ContributeHostHardware) continue;
            if (r.VramTotalMb <= 0 && string.IsNullOrWhiteSpace(r.GpuName)) continue;

            string nodeId = !string.IsNullOrWhiteSpace(r.NodeId) ? r.NodeId.Trim() : kv.Key;
            string machine = !string.IsNullOrWhiteSpace(r.MachineName) ? r.MachineName.Trim() : nodeId;
            if (seenIds.Contains(nodeId) || seenMachines.Contains(machine)) continue;

            seenIds.Add(nodeId);
            seenMachines.Add(machine);
            string lanIp = (r.LanIp ?? "").Trim();
            merged.Add(new ClusterPeerDto
            {
                NodeId = nodeId,
                HostName = machine,
                LanIp = lanIp,
                NodeMode = "host",
                ContributeHostHardware = true,
                Online = true,
                Healthy = true,
                TrainingCapable = true,
                LinkClass = lanIp.StartsWith("192.168.137.", StringComparison.Ordinal) || lanIp.StartsWith("169.254.", StringComparison.Ordinal)
                    ? ClusterLinkClass.WiredEthernet
                    : ClusterLinkClass.WiredEthernet,
                Gpus = new List<GpuDeviceSpecDto>
                {
                    new()
                    {
                        Name = string.IsNullOrWhiteSpace(r.GpuName) ? "Host GPU" : r.GpuName.Trim(),
                        VramTotalMb = Math.Max(0L, r.VramTotalMb),
                        VramFreeMb = Math.Max(0L, r.VramTotalMb - Math.Max(0L, r.VramUsedMb))
                    }
                }
            });
        }

        return merged;
    }

    private async Task<IReadOnlyList<ClusterPeerDto>?> TryFetchLiveClusterPeersAsync(CancellationToken ct = default)
    {
        try
        {
            string baseUrl = (ClusterDaemonBaseUrlOverride ?? "http://127.0.0.1:11438").TrimEnd('/');
            using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            cts.CancelAfter(TimeSpan.FromMilliseconds(600));
            using var req = new HttpRequestMessage(HttpMethod.Get, $"{baseUrl}/oflo/cluster/status");
            string? token = ResolveExpectedHostToken();
            if (!string.IsNullOrWhiteSpace(token))
                req.Headers.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", token);
            using var resp = await _http.SendAsync(req, cts.Token).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode) return null;
            string body = await resp.Content.ReadAsStringAsync(cts.Token).ConfigureAwait(false);
            var snap = JsonSerializer.Deserialize<ClusterStatusSnapshot>(body, _jsonOpts);
            return snap?.Peers;
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            return null;
        }
        catch (Exception ex)
        {
            RecordRecoveryErrorThrottled("TryFetchLiveClusterPeersAsync", ex);
            return null;
        }
    }

    private IReadOnlyList<ClusterPeerDto>? TryFetchLiveClusterPeersSync()
    {
        try
        {
            string baseUrl = (ClusterDaemonBaseUrlOverride ?? "http://127.0.0.1:11438").TrimEnd('/');
            using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(600));
            using var req = new HttpRequestMessage(HttpMethod.Get, $"{baseUrl}/oflo/cluster/status");
            string? token = ResolveExpectedHostToken();
            if (!string.IsNullOrWhiteSpace(token))
                req.Headers.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", token);
            using var resp = _http.SendAsync(req, cts.Token).GetAwaiter().GetResult();
            if (!resp.IsSuccessStatusCode) return null;
            string body = resp.Content.ReadAsStringAsync(cts.Token).GetAwaiter().GetResult();
            var snap = JsonSerializer.Deserialize<ClusterStatusSnapshot>(body, _jsonOpts);
            return snap?.Peers;
        }
        catch (Exception ex)
        {
            RecordRecoveryErrorThrottled("TryFetchLiveClusterPeersSync", ex);
            return null;
        }
    }

    internal async Task<(string HttpStatus, string JsonBody)> HandleTrainStartAsync(
        bool autoResume = false,
        bool? continuousOverride = null,
        bool forceDisableCluster = false,
        bool? freshSessionOverride = null,
        string? parallelismModeOverride = null,
        string? trainerBackendOverride = null,
        bool? containerEngineOverride = null,
        bool? requireClusterOverride = null,
        CancellationToken ct = default)
    {
        bool enableContinuous = continuousOverride ?? true;
        TrainingStatus current;
        OfloConfig? preCfg;
        bool preClusterRole;
        bool preContainerEnabled;

        lock (_trainLock)
        {
            current = ReadTrainingStatus();
            var lockState = EvaluateTrainingLockState();
            if (lockState.PidAlive || lockState.ActiveLocked)
            {
                if (enableContinuous) WriteContinuousModeEnabled(true);
                return ("409 Conflict", JsonSerializer.Serialize(new { ok = false, error = "Training already running", pid = lockState.LivePid }));
            }

            if (TrainStartHandlerOverride != null)
            {
                DeletePauseForQueryState();
                try { if (File.Exists(EffectiveStopFlagPath)) File.Delete(EffectiveStopFlagPath); } catch { }
                return TrainStartHandlerOverride(autoResume, enableContinuous);
            }

            preCfg = OfloConfigStore?.Load();
            preClusterRole = !forceDisableCluster
                && preCfg != null
                && (((preCfg.Role == OfloRole.Cluster || preCfg.Cluster.Enabled) && preCfg.Cluster.Training.Enabled)
                    || containerEngineOverride == true);
            preContainerEnabled = containerEngineOverride ?? (preCfg?.Cluster?.Training?.ContainerEngine ?? true);
        }

        List<ClusterPeerDto>? prefetchedPeers = null;
        if (preClusterRole && preCfg != null)
        {
            prefetchedPeers = await BuildCombinedClusterPeersForTrainingAsync(ct).ConfigureAwait(false);
            if (preContainerEnabled)
            {
                bool hasPairedPeers = prefetchedPeers.Count >= 2
                    || preCfg.LanHost != null
                    || (PairingManager?.GetPairedClients().Count ?? 0) > 0;
                bool effectiveRequireCluster = requireClusterOverride
                    ?? preCfg.Cluster.Training.EffectiveRequireCluster(hasPairedPeers);
                var planReq = OfloControlClient.BuildClusterTrainingPlanRequest(
                    preCfg,
                    hasPairedPeers: hasPairedPeers,
                    freshSessionOverride: freshSessionOverride,
                    parallelismModeOverride: parallelismModeOverride,
                    trainerBackendOverride: trainerBackendOverride,
                    containerEngineOverride: true,
                    requireClusterOverride: effectiveRequireCluster);

                var (handled, httpStatus, jsonBody) = await TryDispatchContainerClusterTrainStartAsync(
                    planReq,
                    current,
                    enableContinuous,
                    autoResume,
                    effectiveRequireCluster,
                    ct).ConfigureAwait(false);
                if (handled)
                    return (httpStatus, jsonBody);
            }
        }

        return HandleTrainStartCore(
            autoResume,
            continuousOverride,
            forceDisableCluster,
            freshSessionOverride,
            parallelismModeOverride,
            trainerBackendOverride,
            containerEngineOverride,
            requireClusterOverride,
            prefetchedPeers: prefetchedPeers,
            skipContainerDispatch: true);
    }

    internal (string HttpStatus, string JsonBody) HandleTrainStart(
        bool autoResume = false,
        bool? continuousOverride = null,
        bool forceDisableCluster = false,
        bool? freshSessionOverride = null,
        string? parallelismModeOverride = null,
        string? trainerBackendOverride = null,
        bool? containerEngineOverride = null,
        bool? requireClusterOverride = null)
    {
        bool enableContinuous = continuousOverride ?? true;
        TrainingStatus current;
        OfloConfig? preCfg;
        bool preClusterRole;
        bool preContainerEnabled;

        lock (_trainLock)
        {
            current = ReadTrainingStatus();
            var lockState = EvaluateTrainingLockState();
            if (lockState.PidAlive || lockState.ActiveLocked)
            {
                if (enableContinuous) WriteContinuousModeEnabled(true);
                return ("409 Conflict", JsonSerializer.Serialize(new { ok = false, error = "Training already running", pid = lockState.LivePid }));
            }

            if (TrainStartHandlerOverride != null)
            {
                DeletePauseForQueryState();
                try { if (File.Exists(EffectiveStopFlagPath)) File.Delete(EffectiveStopFlagPath); } catch { }
                return TrainStartHandlerOverride(autoResume, enableContinuous);
            }

            preCfg = OfloConfigStore?.Load();
            preClusterRole = !forceDisableCluster
                && preCfg != null
                && (((preCfg.Role == OfloRole.Cluster || preCfg.Cluster.Enabled) && preCfg.Cluster.Training.Enabled)
                    || containerEngineOverride == true);
            preContainerEnabled = containerEngineOverride ?? (preCfg?.Cluster?.Training?.ContainerEngine ?? true);
        }

        List<ClusterPeerDto>? prefetchedPeers = null;
        if (preClusterRole && preCfg != null)
        {
            prefetchedPeers = BuildCombinedClusterPeersForTraining();
            if (preContainerEnabled)
            {
                bool hasPairedPeers = prefetchedPeers.Count >= 2
                    || preCfg.LanHost != null
                    || (PairingManager?.GetPairedClients().Count ?? 0) > 0;
                bool effectiveRequireCluster = requireClusterOverride
                    ?? preCfg.Cluster.Training.EffectiveRequireCluster(hasPairedPeers);
                var planReq = OfloControlClient.BuildClusterTrainingPlanRequest(
                    preCfg,
                    hasPairedPeers: hasPairedPeers,
                    freshSessionOverride: freshSessionOverride,
                    parallelismModeOverride: parallelismModeOverride,
                    trainerBackendOverride: trainerBackendOverride,
                    containerEngineOverride: true,
                    requireClusterOverride: effectiveRequireCluster);

                var (handled, httpStatus, jsonBody) = TryDispatchContainerClusterTrainStart(
                    planReq,
                    current,
                    enableContinuous,
                    autoResume,
                    effectiveRequireCluster);
                if (handled)
                    return (httpStatus, jsonBody);
            }
        }

        return HandleTrainStartCore(
            autoResume,
            continuousOverride,
            forceDisableCluster,
            freshSessionOverride,
            parallelismModeOverride,
            trainerBackendOverride,
            containerEngineOverride,
            requireClusterOverride,
            prefetchedPeers: prefetchedPeers,
            skipContainerDispatch: true);
    }

    private (string HttpStatus, string JsonBody) HandleTrainStartCore(
        bool autoResume,
        bool? continuousOverride,
        bool forceDisableCluster,
        bool? freshSessionOverride,
        string? parallelismModeOverride,
        string? trainerBackendOverride,
        bool? containerEngineOverride,
        bool? requireClusterOverride,
        List<ClusterPeerDto>? prefetchedPeers,
        bool skipContainerDispatch)
    {
        lock (_trainLock)
        {
            var current = ReadTrainingStatus();
            var lockState = EvaluateTrainingLockState();
            bool isRunning = lockState.PidAlive || lockState.ActiveLocked;
            int existingPid = lockState.LivePid;
            bool enableContinuous = continuousOverride ?? true;

            if (isRunning)
            {
                if (enableContinuous) WriteContinuousModeEnabled(true);
                return ("409 Conflict", JsonSerializer.Serialize(new { ok = false, error = "Training already running", pid = existingPid }));
            }

            if (TrainStartHandlerOverride != null)
            {
                DeletePauseForQueryState();
                try { if (File.Exists(EffectiveStopFlagPath)) File.Delete(EffectiveStopFlagPath); } catch { }
                return TrainStartHandlerOverride(autoResume, enableContinuous);
            }

            // Native containerized cluster training dispatch via Rust :11438 (/oflo/cluster/train/start)
            var preCfg = OfloConfigStore?.Load();
            bool preClusterRole = !forceDisableCluster
                && preCfg != null
                && (((preCfg.Role == OfloRole.Cluster || preCfg.Cluster.Enabled) && preCfg.Cluster.Training.Enabled)
                    || containerEngineOverride == true);
            bool preContainerEnabled = containerEngineOverride ?? (preCfg?.Cluster?.Training?.ContainerEngine ?? true);
            if (!skipContainerDispatch && preClusterRole && preContainerEnabled && preCfg != null)
            {
                var preLivePeers = BuildCombinedClusterPeersForTraining();
                bool hasPairedPeers = preLivePeers.Count >= 2
                    || preCfg.LanHost != null
                    || (PairingManager?.GetPairedClients().Count ?? 0) > 0;
                bool effectiveRequireCluster = requireClusterOverride
                    ?? preCfg.Cluster.Training.EffectiveRequireCluster(hasPairedPeers);
                var planReq = OfloControlClient.BuildClusterTrainingPlanRequest(
                    preCfg,
                    hasPairedPeers: hasPairedPeers,
                    freshSessionOverride: freshSessionOverride,
                    parallelismModeOverride: parallelismModeOverride,
                    trainerBackendOverride: trainerBackendOverride,
                    containerEngineOverride: true,
                    requireClusterOverride: effectiveRequireCluster);

                var (handled, httpStatus, jsonBody) = TryDispatchContainerClusterTrainStart(
                    planReq,
                    current,
                    enableContinuous,
                    autoResume,
                    effectiveRequireCluster);
                if (handled)
                    return (httpStatus, jsonBody);
            }

            string trainingScriptPath = EffectiveTrainingScriptPath;
            if (!File.Exists(trainingScriptPath))
            {
                return ("404 Not Found", JsonSerializer.Serialize(new { ok = false, error = $"Training script not found: {trainingScriptPath}" }));
            }

            try
            {
                if (enableContinuous) WriteContinuousModeEnabled(true);
                DeletePauseForQueryState();
                try { if (File.Exists(EffectiveStopFlagPath)) File.Delete(EffectiveStopFlagPath); } catch { }

                if (!autoResume && File.Exists(EffectiveContinuousMetricsPath))
                {
                    try
                    {
                        using var mdoc = JsonDocument.Parse(TelemetryStore.StripUtf8Bom(File.ReadAllText(EffectiveContinuousMetricsPath, Encoding.UTF8)));
                        var mr = mdoc.RootElement;
                        double? btl = mr.TryGetProperty("baseTestingLoss", out var p1) && p1.TryGetDouble(out var v1) ? v1 : current.BaseTestingLoss;
                        double? ltl = mr.TryGetProperty("liveTestingLoss", out var p2) && p2.TryGetDouble(out var v2) ? v2 : current.LiveTestingLoss;
                        int pc = mr.TryGetProperty("promotedCount", out var p3) && p3.TryGetInt32(out var v3) ? v3 : current.PromotedCount;
                        double dfg = mr.TryGetProperty("diskFreedGb", out var p4) && p4.TryGetDouble(out var v4) ? v4 : current.DiskFreedGb;
                        int esv = mr.TryGetProperty("evalSchemaVersion", out var p5) && p5.TryGetInt32(out var v5) ? v5 : current.EvalSchemaVersion;
                        double? latl = mr.TryGetProperty("liveAuditTestingLoss", out var p6) && p6.TryGetDouble(out var v6) ? v6 : current.LiveAuditTestingLoss;
                        object? lTaskLosses = mr.TryGetProperty("liveTaskLosses", out var p7) && p7.ValueKind == JsonValueKind.Object
                            ? JsonSerializer.Deserialize<Dictionary<string, double>>(p7.GetRawText())
                            : null;
                        object? lAuditTaskLosses = mr.TryGetProperty("liveAuditTaskLosses", out var p8) && p8.ValueKind == JsonValueKind.Object
                            ? JsonSerializer.Deserialize<Dictionary<string, double>>(p8.GetRawText())
                            : null;
                        var resetObj = new Dictionary<string, object?>
                        {
                            ["round"] = 0,
                            ["globalStep"] = 0,
                            ["evalSchemaVersion"] = esv,
                            ["baseTestingLoss"] = btl,
                            ["liveTestingLoss"] = ltl,
                            ["bestTestingLoss"] = ltl,
                            ["liveTaskLosses"] = lTaskLosses ?? new Dictionary<string, double>(),
                            ["bestTaskLosses"] = lTaskLosses ?? new Dictionary<string, double>(),
                            ["liveAuditTestingLoss"] = latl,
                            ["auditTestingLoss"] = latl,
                            ["liveAuditTaskLosses"] = lAuditTaskLosses ?? new Dictionary<string, double>(),
                            ["improvedSincePromote"] = 0,
                            ["worseStreak"] = 0,
                            ["lossHistory"] = Array.Empty<double>(),
                            ["testingLossHistory"] = Array.Empty<double>(),
                            ["testingLossStepIndices"] = Array.Empty<int>(),
                            ["promotedCount"] = pc,
                            ["diskFreedGb"] = dfg,
                            ["startLoss"] = null,
                            ["bestTrainLoss"] = null,
                            ["currentLr"] = null,
                            ["currentWeightDecay"] = null,
                            ["currentRoundSteps"] = null,
                            ["currentReuseFraction"] = null,
                            ["fit"] = null
                        };
                        AtomicFileStore.WriteTextAtomic(
                            EffectiveContinuousMetricsPath,
                            JsonSerializer.Serialize(resetObj, IndentedJsonOpts),
                            AtomicFileStore.IsValidJson);
                    }
                    catch { }
                }

                string trainingWorkDir = EffectiveTrainingWorkDir;
                SyncBundledTrainingScriptsBeforeLaunch(trainingWorkDir);
                var ofloCfg = OfloConfigStore?.Load();
                bool isClusterRole = !forceDisableCluster
                    && ofloCfg != null
                    && (ofloCfg.Role == OfloRole.Cluster || ofloCfg.Cluster.Enabled);

                ClusterTrainingPoolSummary? clusterPool = null;
                string? clusterNodesFilePath = null;
                bool isClusterTraining = false;
                string clusterCoordinatorUrl = "";

                if (isClusterRole && ofloCfg != null)
                {
                    var livePeers = prefetchedPeers ?? BuildCombinedClusterPeersForTraining();
                    clusterPool = ClusterTrainingParticipantPlanner.EvaluateParticipants(
                        ofloCfg,
                        localGpuName: _latestGpu.Available ? _latestGpu.Name : null,
                        localVramTotalMb: _latestGpu.Available ? _latestGpu.VramTotalMb : 0,
                        livePeers: livePeers);

                    // Respect explicit cluster.training.enabled toggle instead of auto-forcing cluster mode on >=2 GPUs.
                    isClusterTraining = ofloCfg.Cluster.Training.Enabled;

                    if (isClusterTraining)
                    {
                        var liveCluster = ClusterStatusProviderOverride != null
                            ? ClusterStatusProviderOverride()
                            : Volatile.Read(ref _cachedClusterStatus);
                        bool hasLiveRustLeases = liveCluster?.Leases is { Count: > 0 };

                        // Deprecated fallback: only write static cluster-training-nodes.json when
                        // live Rust :11438 leases are absent; otherwise continuous_trainer queries :11438 directly.
                        if (!hasLiveRustLeases)
                        {
                            try
                            {
                                clusterNodesFilePath = Path.Combine(EffectiveTrainingStateDir, "cluster-training-nodes.json");
                                string nodesJson = ClusterTrainingParticipantPlanner.SerializeActiveParticipantsJson(clusterPool.IncludedParticipants);
                                AtomicFileStore.WriteTextAtomic(clusterNodesFilePath, nodesJson, AtomicFileStore.IsValidJson);
                            }
                            catch (Exception ex)
                            {
                                RecordRecoveryErrorThrottled("WriteClusterTrainingNodes", ex);
                            }
                        }

                        bool ethOnly = OfloConfigStore.IsEthernetOnlyMode(ofloCfg);
                        bool allowLl = OfloConfigStore.AllowsWiredLinkLocal(ofloCfg);
                        string advertiseIp = LanAddressPolicy.GetDiscoveryInterfaces(ethOnly, allowLl)
                            .Select(x => x.Address.ToString())
                            .FirstOrDefault() ?? "127.0.0.1";
                        int coordPort = ofloCfg.Cluster.CoordinatorPort is >= 1024 and <= 65535
                            ? ofloCfg.Cluster.CoordinatorPort
                            : ClusterConfigDto.DefaultCoordinatorPort;
                        clusterCoordinatorUrl = $"http://{advertiseIp}:{coordPort}";
                    }
                }

                var effectiveParallelismMode = !string.IsNullOrWhiteSpace(parallelismModeOverride)
                    ? ClusterEnumExtensions.ParseParallelismMode(parallelismModeOverride)
                    : (ofloCfg?.Cluster?.Training?.ParallelismMode ?? ClusterParallelismMode.Auto);
                var effectiveCfgForArgs = ofloCfg;
                if (effectiveCfgForArgs != null && (forceDisableCluster || !string.IsNullOrWhiteSpace(parallelismModeOverride)))
                {
                    var effCluster = effectiveCfgForArgs.Cluster;
                    var effTrain = effCluster.Training;
                    if (forceDisableCluster)
                        effCluster = effCluster with { Enabled = false };
                    effTrain = effTrain with
                    {
                        Enabled = forceDisableCluster ? false : effTrain.Enabled,
                        ParallelismMode = effectiveParallelismMode
                    };
                    effectiveCfgForArgs = effectiveCfgForArgs with { Cluster = effCluster with { Training = effTrain } };
                }

                bool effectiveFreshSession = freshSessionOverride
                    ?? (!autoResume && (ofloCfg?.Cluster?.Training?.FreshSession == true));
                string trainingSessionId = effectiveFreshSession || string.IsNullOrWhiteSpace(current.TrainingSessionId)
                    ? Guid.NewGuid().ToString("D")
                    : current.TrainingSessionId.Trim();
                string runOrigin = effectiveFreshSession ? "new" : "resume";
                string parallelismModeArg = effectiveParallelismMode switch
                {
                    ClusterParallelismMode.DataParallel => "data_parallel",
                    ClusterParallelismMode.PipelineModelParallel => "pipeline_model_parallel",
                    ClusterParallelismMode.Hybrid => "hybrid",
                    _ => "auto",
                };

                var scriptArgs = BuildTrainingScriptArguments(
                    trainingScriptPath,
                    trainingWorkDir,
                    enableContinuous,
                    effectiveCfgForArgs,
                    isClusterTraining ? clusterPool?.IncludedParticipants : null,
                    clusterNodesFilePath: isClusterTraining ? clusterNodesFilePath : null,
                    freshSession: effectiveFreshSession,
                    trainingSessionId: trainingSessionId);

                var psi = new ProcessStartInfo
                {
                    FileName = "powershell.exe",
                    Arguments = scriptArgs,
                    WorkingDirectory = Directory.Exists(trainingWorkDir) ? trainingWorkDir : Environment.CurrentDirectory,
                    UseShellExecute = false,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    CreateNoWindow = true
                };
                if (!string.IsNullOrWhiteSpace(trainingWorkDir))
                {
                    psi.Environment["OFLO_TRAINING_DIR"] = trainingWorkDir;
                }
                if (!string.IsNullOrWhiteSpace(clusterNodesFilePath))
                {
                    psi.Environment["OFLO_CLUSTER_NODES_FILE"] = clusterNodesFilePath;
                }
                string? clusterTok = ResolveExpectedHostToken();
                if (string.IsNullOrWhiteSpace(clusterTok))
                    clusterTok = OfloConfigStore?.EnsureHostAuthToken();
                ApplyClusterCoordinatorEnvironment(psi, ofloCfg, ClusterDaemonBaseUrlOverride, clusterTok);
                var proc = Process.Start(psi);
                if (proc == null)
                {
                    return ("500 Internal Server Error", "{\"ok\":false,\"error\":\"Failed to start training process\"}");
                }

                _launchedTrainPid = proc.Id;
                AttachTrainingProcessWatchdog(proc, proc.Id, isClusterTraining, enableContinuous, allowClusterFallback: false);
                var nowIso = UtcNow().ToString("o");
                var next = new TrainingStatus
                {
                    State = "running",
                    Stage = "starting",
                    StageDetail = autoResume ? "Auto-resumed rsLoRA training pipeline..." : "Launching continuous rsLoRA pipeline...",
                    StageIndex = 1,
                    StageTotal = 5,
                    StartedUtc = nowIso,
                    UpdatedUtc = nowIso,
                    ElapsedSec = 0,
                    EtaSec = null,
                    Step = 0,
                    TotalSteps = 0,
                    Epoch = 0,
                    TotalEpochs = 0,
                    ProgressPct = 0,
                    Loss = null,
                    StartLoss = null,
                    BestLoss = null,
                    EvalLoss = null,
                    LearningRate = null,
                    GradNorm = null,
                    TrainTokensPerSec = 0,
                    SamplesPerSec = 0,
                    LossHistory = new List<double>(),
                    EvalLossHistory = new List<double>(),
                    TestingLoss = current.LiveTestingLoss ?? current.TestingLoss,
                    BaseTestingLoss = current.BaseTestingLoss,
                    BestTestingLoss = current.LiveTestingLoss ?? current.BestTestingLoss,
                    LiveTestingLoss = current.LiveTestingLoss,
                    FreshTestingLoss = current.FreshTestingLoss,
                    MicroTestingLoss = current.MicroTestingLoss,
                    TestingLossCi95 = current.TestingLossCi95,
                    TestingLossPairedSe = current.TestingLossPairedSe,
                    TestingLossPairedZ = current.TestingLossPairedZ,
                    AnchorFreshDrift = current.AnchorFreshDrift,
                    AnchorFreshDriftEma = current.AnchorFreshDriftEma,
                    TestingLossCategories = current.TestingLossCategories ?? new Dictionary<string, TestingLossCategoryModel>(),
                    AuditTestingLoss = current.AuditTestingLoss ?? current.LiveAuditTestingLoss,
                    LiveAuditTestingLoss = current.LiveAuditTestingLoss,
                    AuditPairedSe = current.AuditPairedSe,
                    AuditPairedZ = current.AuditPairedZ,
                    EvalSchemaVersion = current.EvalSchemaVersion,
                    TestingLossHistory = new List<double>(),
                    TestingLossStepIndices = new List<int>(),
                    TestRows = current.TestRows,
                    PromotedCount = current.PromotedCount,
                    DiskFreedGb = current.DiskFreedGb,
                    OllamaQwenTags = current.OllamaQwenTags > 0 ? current.OllamaQwenTags : 1,
                    ActiveModelDigest = current.ActiveModelDigest ?? "",
                    ContinuousEnabled = enableContinuous,
                    StopRequested = false,
                    DatasetRows = 0,
                    HoldoutRows = current.HoldoutRows,
                    AdapterVersion = "",
                    BaseModelLabel = "",
                    LoraConfigSummary = "",
                    DownloadGb = 0,
                    DownloadTotalGb = 0,
                    BaselineScore = current.BaselineScore,
                    BaseIntelligenceScore = current.BaseIntelligenceScore,
                    CurrentIntelligenceScore = current.CurrentIntelligenceScore,
                    IntelligenceBreakdown = current.IntelligenceBreakdown,
                    LogTail = new List<string>(),
                    LastResult = current.LastResult ?? "",
                    LastScore = current.LastScore,
                    ActiveVersion = string.IsNullOrWhiteSpace(current.ActiveVersion) ? "base" : current.ActiveVersion,
                    Pid = proc.Id,
                    Method = current.Method ?? "",
                    Datasets = current.Datasets ?? new List<string>(),
                    BaseModelTag = current.BaseModelTag ?? "",
                    BaseModelDigest = current.BaseModelDigest ?? "",
                    ClusterTrainingActive = isClusterTraining,
                    SyncStrategy = isClusterTraining && ofloCfg != null ? ofloCfg.Cluster.Training.SyncStrategy.ToCliArg() : "",
                    ParticipatingNodes = clusterPool != null
                        ? clusterPool.IncludedParticipants.Select(p => $"{p.HostName} ({p.GpuName})").ToList()
                        : new List<string>(),
                    CombinedVramMb = clusterPool?.CombinedVramMb ?? 0,
                    ClusterSyncRound = 0,
                    ClusterCoordinatorUrl = clusterCoordinatorUrl,
                    TrainingSessionId = trainingSessionId,
                    RunOrigin = runOrigin,
                    FreshSession = effectiveFreshSession,
                    ParallelismMode = isClusterTraining ? parallelismModeArg : "",
                    ClusterError = "",
                    DegradedSoloReason = ""
                };
                WriteTrainingStatusFile(next);
                return ("200 OK", JsonSerializer.Serialize(new { ok = true, pid = proc.Id, state = "running", continuousEnabled = enableContinuous, autoResume, clusterTrainingActive = isClusterTraining, clusterCoordinatorUrl, trainingSessionId, runOrigin, freshSession = effectiveFreshSession, parallelismMode = isClusterTraining ? parallelismModeArg : "" }));
            }
            catch (Exception ex)
            {
                return ("500 Internal Server Error", JsonSerializer.Serialize(new { ok = false, error = ex.Message }));
            }
        }
    }

    /// <summary>
    /// Always injects <c>OFLO_CLUSTER_COORDINATOR_URL</c> and <c>OFLO_CLUSTER_TOKEN</c> into
    /// spawned training processes whenever this PC is Server/Coordinator (even before any cluster
    /// peer has joined) so workers hot-joining mid-run attach to the live training session immediately.
    /// </summary>
    internal static void ApplyClusterCoordinatorEnvironment(
        ProcessStartInfo psi,
        OfloConfig? ofloCfg,
        string? coordinatorBaseUrlOverride,
        string? clusterToken)
    {
        if (psi == null) return;
        bool isConsumerHost = ofloCfg != null && OfloConfigStore.IsClusterConsumerHost(ofloCfg);
        if (isConsumerHost) return;

        int coordPort = ofloCfg?.Cluster?.CoordinatorPort is >= 1024 and <= 65535
            ? ofloCfg!.Cluster.CoordinatorPort
            : ClusterConfigDto.DefaultCoordinatorPort;
        string defaultLocalUrl = $"http://127.0.0.1:{coordPort}";
        string effectiveUrl = !string.IsNullOrWhiteSpace(coordinatorBaseUrlOverride)
            && !string.Equals(coordinatorBaseUrlOverride.TrimEnd('/'), "http://127.0.0.1:11438", StringComparison.OrdinalIgnoreCase)
            ? coordinatorBaseUrlOverride.TrimEnd('/')
            : defaultLocalUrl;

        psi.Environment["OFLO_CLUSTER_COORDINATOR_URL"] = effectiveUrl;
        if (!string.IsNullOrWhiteSpace(clusterToken))
            psi.Environment["OFLO_CLUSTER_TOKEN"] = clusterToken.Trim();
    }

    internal async Task<(bool Handled, string HttpStatus, string JsonBody)> TryDispatchContainerClusterTrainStartAsync(
        ClusterTrainingPlanRequest planReq,
        TrainingStatus current,
        bool enableContinuous,
        bool autoResume,
        bool effectiveRequireCluster,
        CancellationToken ct = default)
    {
        string baseUrl = (ClusterDaemonBaseUrlOverride ?? "http://127.0.0.1:11438").TrimEnd('/');
        string? token = ResolveExpectedHostToken();
        if (string.IsNullOrWhiteSpace(token))
            token = OfloConfigStore?.EnsureHostAuthToken();

        try
        {
            using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            cts.CancelAfter(TimeSpan.FromSeconds(15));
            using var req = new HttpRequestMessage(HttpMethod.Post, $"{baseUrl}/oflo/cluster/train/start")
            {
                Content = new StringContent(JsonSerializer.Serialize(planReq), Encoding.UTF8, "application/json")
            };
            if (!string.IsNullOrWhiteSpace(token))
                req.Headers.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", token.Trim());

            using var resp = await _clusterTrainHttp.SendAsync(req, cts.Token).ConfigureAwait(false);
            string rawBody = await resp.Content.ReadAsStringAsync(cts.Token).ConfigureAwait(false);
            int code = (int)resp.StatusCode;
            bool isSuccess = resp.IsSuccessStatusCode;

            lock (_trainLock)
            {
                return FinalizeContainerClusterTrainStartResponseLocked(
                    isSuccess,
                    code,
                    rawBody,
                    baseUrl,
                    planReq,
                    current,
                    enableContinuous,
                    autoResume,
                    effectiveRequireCluster);
            }
        }
        catch (Exception ex)
        {
            lock (_trainLock)
            {
                return HandleContainerClusterTrainStartExceptionLocked(
                    ex,
                    baseUrl,
                    planReq,
                    current,
                    effectiveRequireCluster);
            }
        }
    }

    internal (bool Handled, string HttpStatus, string JsonBody) TryDispatchContainerClusterTrainStart(
        ClusterTrainingPlanRequest planReq,
        TrainingStatus current,
        bool enableContinuous,
        bool autoResume,
        bool effectiveRequireCluster)
    {
        string baseUrl = (ClusterDaemonBaseUrlOverride ?? "http://127.0.0.1:11438").TrimEnd('/');
        string? token = ResolveExpectedHostToken();
        if (string.IsNullOrWhiteSpace(token))
            token = OfloConfigStore?.EnsureHostAuthToken();

        try
        {
            using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(15));
            using var req = new HttpRequestMessage(HttpMethod.Post, $"{baseUrl}/oflo/cluster/train/start")
            {
                Content = new StringContent(JsonSerializer.Serialize(planReq), Encoding.UTF8, "application/json")
            };
            if (!string.IsNullOrWhiteSpace(token))
                req.Headers.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", token.Trim());

            using var resp = _clusterTrainHttp.SendAsync(req, cts.Token).GetAwaiter().GetResult();
            string rawBody = resp.Content.ReadAsStringAsync(cts.Token).GetAwaiter().GetResult();
            int code = (int)resp.StatusCode;

            lock (_trainLock)
            {
                return FinalizeContainerClusterTrainStartResponseLocked(
                    resp.IsSuccessStatusCode,
                    code,
                    rawBody,
                    baseUrl,
                    planReq,
                    current,
                    enableContinuous,
                    autoResume,
                    effectiveRequireCluster);
            }
        }
        catch (Exception ex)
        {
            lock (_trainLock)
            {
                return HandleContainerClusterTrainStartExceptionLocked(
                    ex,
                    baseUrl,
                    planReq,
                    current,
                    effectiveRequireCluster);
            }
        }
    }

    private (bool Handled, string HttpStatus, string JsonBody) FinalizeContainerClusterTrainStartResponseLocked(
        bool isSuccessStatusCode,
        int code,
        string rawBody,
        string baseUrl,
        ClusterTrainingPlanRequest planReq,
        TrainingStatus current,
        bool enableContinuous,
        bool autoResume,
        bool effectiveRequireCluster)
    {
        ClusterTrainingActionResponse? actionResp = null;
        try
        {
            if (!string.IsNullOrWhiteSpace(rawBody))
                actionResp = JsonSerializer.Deserialize<ClusterTrainingActionResponse>(rawBody, _jsonOpts);
        }
        catch { }

        if (isSuccessStatusCode && (actionResp == null || actionResp.Ok))
        {
                if (enableContinuous) WriteContinuousModeEnabled(true);
                DeletePauseForQueryState();
                try { if (File.Exists(EffectiveStopFlagPath)) File.Delete(EffectiveStopFlagPath); } catch { }

                var nowIso = UtcNow().ToString("o");
                var st = actionResp?.Status;
                var pl = actionResp?.Plan;
                string resolvedBackend = ClusterTrainerBackendCatalog.Normalize(
                    st?.TrainerBackend ?? pl?.TrainerBackend ?? planReq.TrainerBackend);
                string resolvedParallelism = !string.IsNullOrWhiteSpace(st?.ParallelismMode)
                    ? st!.ParallelismMode!
                    : (!string.IsNullOrWhiteSpace(pl?.ParallelismMode) ? pl!.ParallelismMode! : (planReq.ParallelismMode ?? "auto"));
                string resolvedHw = !string.IsNullOrWhiteSpace(st?.HardwareBackend)
                    ? st!.HardwareBackend!
                    : (pl?.HardwareBackend ?? "");
                string resolvedRuntime = !string.IsNullOrWhiteSpace(st?.RuntimeMode)
                    ? st!.RuntimeMode!
                    : (pl?.RuntimeMode ?? "docker_nat");
                string resolvedLink = !string.IsNullOrWhiteSpace(st?.ActiveLinkClass)
                    ? st!.ActiveLinkClass!
                    : (pl?.ActiveLinkClass ?? "");
                string resolvedErr = !string.IsNullOrWhiteSpace(st?.ClusterError)
                    ? st!.ClusterError!
                    : (st?.LastError ?? "");
                string resolvedSolo = st?.DegradedSoloReason ?? "";
                string resolvedState = !string.IsNullOrWhiteSpace(st?.State) ? st!.State! : "running";
                string sessionId = !string.IsNullOrWhiteSpace(st?.RunId)
                    ? st!.RunId!
                    : ((planReq.FreshSession == true || string.IsNullOrWhiteSpace(current.TrainingSessionId))
                        ? Guid.NewGuid().ToString("D")
                        : current.TrainingSessionId.Trim());

                var next = new TrainingStatus
                {
                    State = resolvedState,
                    Stage = resolvedState == "preflight" ? "preflight" : "starting",
                    StageDetail = !string.IsNullOrWhiteSpace(actionResp?.Message)
                        ? actionResp!.Message
                        : $"Containerized cluster training started ({ClusterTrainerBackendCatalog.ToDisplayLabel(resolvedBackend)} · {resolvedParallelism}).",
                    StageIndex = 1,
                    StageTotal = 5,
                    StartedUtc = nowIso,
                    UpdatedUtc = nowIso,
                    ContinuousEnabled = enableContinuous,
                    StopRequested = false,
                    ActiveVersion = string.IsNullOrWhiteSpace(current.ActiveVersion) ? "base" : current.ActiveVersion,
                    Method = planReq.Method ?? current.Method ?? "sft",
                    Datasets = current.Datasets ?? new List<string>(),
                    BaseModelTag = planReq.BaseModel ?? current.BaseModelTag ?? "",
                    BaseModelDigest = current.BaseModelDigest ?? "",
                    ClusterTrainingActive = true,
                    ContainerEngine = true,
                    TrainerBackend = resolvedBackend,
                    HardwareBackend = resolvedHw,
                    RuntimeMode = resolvedRuntime,
                    ActiveLinkClass = resolvedLink,
                    RttMs = st?.RttMs,
                    GoodputMbps = st?.GoodputMbps,
                    TelemetryUrl = st?.TelemetryUrl ?? $"http://127.0.0.1:{pl?.TelemetryPort ?? 29520}",
                    SyncStrategy = (planReq.SyncStrategy ?? ClusterTrainSyncStrategy.DiLoCo).ToCliArg(),
                    ParallelismMode = resolvedParallelism,
                    ParticipatingNodes = st?.Participants is { Count: > 0 } parts
                        ? parts.Where(p => p.Included).Select(p => $"{p.HostName} ({p.GpuName})").ToList()
                        : new List<string>(),
                    CombinedVramMb = st?.CombinedVramMb ?? pl?.CombinedVramMb ?? 0,
                    ClusterCoordinatorUrl = baseUrl,
                    TrainingSessionId = sessionId,
                    RunOrigin = planReq.FreshSession == true ? "new" : "resume",
                    FreshSession = planReq.FreshSession == true,
                    ClusterError = resolvedErr,
                    DegradedSoloReason = resolvedSolo,
                    Devices = st?.Devices is { Count: > 0 } ds ? new List<ClusterTrainingDeviceTelemetryDto>(ds) : new List<ClusterTrainingDeviceTelemetryDto>()
                };
                WriteTrainingStatusFile(next);
                return (true, "200 OK", JsonSerializer.Serialize(new
                {
                    ok = true,
                    state = resolvedState,
                    containerEngine = true,
                    trainerBackend = resolvedBackend,
                    parallelismMode = resolvedParallelism,
                    requireCluster = effectiveRequireCluster,
                    telemetryUrl = next.TelemetryUrl,
                    trainingSessionId = sessionId,
                    clusterTrainingActive = true,
                    clusterError = resolvedErr,
                    degradedSoloReason = resolvedSolo,
                    message = actionResp?.Message ?? "Containerized cluster training started"
                }));
            }

            // Explicit non-2xx or ok=false from Rust cluster orchestrator -> FAIL LOUD, never silently degrade to solo!
            string errMsg = actionResp?.Status?.ClusterError
                ?? actionResp?.Status?.LastError
                ?? actionResp?.Message
                ?? "";
            string soloReason = actionResp?.Status?.DegradedSoloReason ?? "";
            if (!string.IsNullOrWhiteSpace(rawBody))
            {
                try
                {
                    using var edoc = JsonDocument.Parse(rawBody);
                    if (edoc.RootElement.ValueKind == JsonValueKind.Object)
                    {
                        if (string.IsNullOrWhiteSpace(errMsg))
                        {
                            foreach (var k in new[] { "clusterError", "cluster_error", "error", "detail", "message" })
                            {
                                if (edoc.RootElement.TryGetProperty(k, out var el) && el.ValueKind == JsonValueKind.String && !string.IsNullOrWhiteSpace(el.GetString()))
                                {
                                    errMsg = el.GetString()!.Trim();
                                    break;
                                }
                            }
                        }
                        if (string.IsNullOrWhiteSpace(soloReason))
                        {
                            foreach (var k in new[] { "degradedSoloReason", "degraded_solo_reason" })
                            {
                                if (edoc.RootElement.TryGetProperty(k, out var el) && el.ValueKind == JsonValueKind.String && !string.IsNullOrWhiteSpace(el.GetString()))
                                {
                                    soloReason = el.GetString()!.Trim();
                                    break;
                                }
                            }
                        }
                    }
                }
                catch { }
            }
            if (string.IsNullOrWhiteSpace(errMsg))
                errMsg = $"Container cluster training orchestrator rejected start (HTTP {code}).";
            if (string.IsNullOrWhiteSpace(soloReason) && effectiveRequireCluster)
                soloReason = "Silent solo fallback is disabled (requireCluster=true).";

            RecordRecoveryError("ContainerClusterTrainStartFailed", null, errMsg);
            current.State = "failed";
            current.Stage = "cluster_error";
            current.StageDetail = errMsg;
            current.LastResult = errMsg;
            current.ContainerEngine = true;
            current.TrainerBackend = ClusterTrainerBackendCatalog.Normalize(planReq.TrainerBackend);
            current.ClusterError = errMsg;
            current.DegradedSoloReason = soloReason;
            current.Pid = 0;
            current.UpdatedUtc = UtcNow().ToString("o");
            WriteTrainingStatusFile(current);

            string statusLine = code switch
            {
                400 => "400 Bad Request",
                401 => "401 Unauthorized",
                403 => "403 Forbidden",
                404 => "404 Not Found",
                409 => "409 Conflict",
                412 => "412 Precondition Failed",
                503 => "503 Service Unavailable",
                _ => "500 Internal Server Error"
            };
            return (true, statusLine, JsonSerializer.Serialize(new
            {
                ok = false,
                error = errMsg,
                clusterError = errMsg,
                degradedSoloReason = soloReason,
                containerEngine = true,
                requireCluster = effectiveRequireCluster
            }));
    }

    private (bool Handled, string HttpStatus, string JsonBody) HandleContainerClusterTrainStartExceptionLocked(
        Exception ex,
        string baseUrl,
        ClusterTrainingPlanRequest planReq,
        TrainingStatus current,
        bool effectiveRequireCluster)
    {
        if (effectiveRequireCluster)
        {
            string errMsg = $"Container cluster orchestrator ({baseUrl}) unreachable: {ex.Message}";
            const string soloReason = "Silent solo fallback disabled because paired cluster peers require strict cluster execution (requireCluster=true).";
            RecordRecoveryError("ContainerClusterTrainUnreachable", ex, errMsg);
            current.State = "failed";
            current.Stage = "cluster_error";
            current.StageDetail = errMsg;
            current.LastResult = errMsg;
            current.ContainerEngine = true;
            current.TrainerBackend = ClusterTrainerBackendCatalog.Normalize(planReq.TrainerBackend);
            current.ClusterError = errMsg;
            current.DegradedSoloReason = soloReason;
            current.Pid = 0;
            current.UpdatedUtc = UtcNow().ToString("o");
            WriteTrainingStatusFile(current);
            return (true, "503 Service Unavailable", JsonSerializer.Serialize(new
            {
                ok = false,
                error = errMsg,
                clusterError = errMsg,
                degradedSoloReason = soloReason,
                containerEngine = true,
                requireCluster = true
            }));
        }
        // Orchestrator offline & not strict-cluster -> allow legacy script fallback when present.
        return (false, "", "");
    }

    internal async Task<(bool Reached, bool Ok, string Error)> TryDispatchContainerClusterTrainStopAsync(
        bool force,
        CancellationToken ct = default)
    {
        string baseUrl = (ClusterDaemonBaseUrlOverride ?? "http://127.0.0.1:11438").TrimEnd('/');
        string? token = ResolveExpectedHostToken();
        if (string.IsNullOrWhiteSpace(token))
            token = OfloConfigStore?.EnsureHostAuthToken();
        try
        {
            using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            cts.CancelAfter(TimeSpan.FromSeconds(15));
            using var req = new HttpRequestMessage(HttpMethod.Post, $"{baseUrl}/oflo/cluster/train/stop")
            {
                Content = new StringContent(JsonSerializer.Serialize(new { force }), Encoding.UTF8, "application/json")
            };
            if (!string.IsNullOrWhiteSpace(token))
                req.Headers.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", token.Trim());
            using var resp = await _clusterTrainHttp.SendAsync(req, cts.Token).ConfigureAwait(false);
            if (resp.IsSuccessStatusCode)
                return (true, true, "");
            string body = await resp.Content.ReadAsStringAsync(cts.Token).ConfigureAwait(false);
            return (true, false, $"HTTP {(int)resp.StatusCode}: {body}");
        }
        catch (Exception ex)
        {
            return (false, false, ex.Message);
        }
    }

    internal (bool Reached, bool Ok, string Error) TryDispatchContainerClusterTrainStopSync(bool force)
    {
        string baseUrl = (ClusterDaemonBaseUrlOverride ?? "http://127.0.0.1:11438").TrimEnd('/');
        string? token = ResolveExpectedHostToken();
        if (string.IsNullOrWhiteSpace(token))
            token = OfloConfigStore?.EnsureHostAuthToken();
        try
        {
            using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(15));
            using var req = new HttpRequestMessage(HttpMethod.Post, $"{baseUrl}/oflo/cluster/train/stop")
            {
                Content = new StringContent(JsonSerializer.Serialize(new { force }), Encoding.UTF8, "application/json")
            };
            if (!string.IsNullOrWhiteSpace(token))
                req.Headers.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", token.Trim());
            using var resp = _clusterTrainHttp.SendAsync(req, cts.Token).GetAwaiter().GetResult();
            if (resp.IsSuccessStatusCode)
                return (true, true, "");
            string body = resp.Content.ReadAsStringAsync(cts.Token).GetAwaiter().GetResult();
            return (true, false, $"HTTP {(int)resp.StatusCode}: {body}");
        }
        catch (Exception ex)
        {
            return (false, false, ex.Message);
        }
    }

    internal async Task NotifyRustClusterTrainSessionEndAsync(CancellationToken ct = default)
    {
        try
        {
            string baseUrl = (ClusterDaemonBaseUrlOverride ?? "http://127.0.0.1:11438").TrimEnd('/');
            using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            timeoutCts.CancelAfter(TimeSpan.FromSeconds(2));
            using var req = new HttpRequestMessage(HttpMethod.Post, $"{baseUrl}/oflo/cluster/train/session/end")
            {
                Content = new StringContent("{}", Encoding.UTF8, "application/json")
            };
            string? token = ResolveExpectedHostToken();
            if (string.IsNullOrWhiteSpace(token))
                token = OfloConfigStore?.EnsureHostAuthToken();
            if (!string.IsNullOrWhiteSpace(token))
                req.Headers.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", token.Trim());
            using var resp = await _http.SendAsync(req, timeoutCts.Token).ConfigureAwait(false);
        }
        catch
        {
            // Best-effort notification: never block or fail /train/stop if Rust :11438 is offline.
        }
    }

    internal async Task<(string HttpStatus, string JsonBody)> HandleTrainStopAsync(bool force = false, CancellationToken ct = default)
    {
        _ = NotifyRustClusterTrainSessionEndAsync(ct);
        bool needsContainerStop;
        lock (_trainLock)
        {
            WriteContinuousModeEnabled(false);
            DeletePauseForQueryState();
            var pre = ReadTrainingStatus();
            needsContainerStop = pre.ContainerEngine || pre.ClusterTrainingActive;
        }

        (bool Reached, bool Ok, string Error)? containerStopResult = null;
        if (needsContainerStop)
        {
            containerStopResult = await TryDispatchContainerClusterTrainStopAsync(force, ct).ConfigureAwait(false);
        }

        return HandleTrainStopCore(force, containerStopResult, skipPreCleanup: true);
    }

    internal (string HttpStatus, string JsonBody) HandleTrainStop(bool force = false)
    {
        _ = NotifyRustClusterTrainSessionEndAsync();
        bool needsContainerStop;
        lock (_trainLock)
        {
            WriteContinuousModeEnabled(false);
            DeletePauseForQueryState();
            var pre = ReadTrainingStatus();
            needsContainerStop = pre.ContainerEngine || pre.ClusterTrainingActive;
        }

        (bool Reached, bool Ok, string Error)? containerStopResult = needsContainerStop
            ? TryDispatchContainerClusterTrainStopSync(force)
            : null;
        return HandleTrainStopCore(force, containerStopResult, skipPreCleanup: true);
    }

    private (string HttpStatus, string JsonBody) HandleTrainStopCore(
        bool force,
        (bool Reached, bool Ok, string Error)? containerStopResult,
        bool skipPreCleanup)
    {
        lock (_trainLock)
        {
            if (!skipPreCleanup)
            {
                WriteContinuousModeEnabled(false);
                DeletePauseForQueryState();
            }

            var current = ReadTrainingStatus();
            if (containerStopResult.HasValue)
            {
                var (reached, stopOk, stopErr) = containerStopResult.Value;
                if (reached && !stopOk && !string.IsNullOrWhiteSpace(stopErr))
                {
                    RecordRecoveryError("ContainerClusterTrainStop", null, stopErr);
                    current.ClusterError = $"Stop container cluster training warning: {stopErr}";
                }
            }
            else if (!skipPreCleanup && (current.ContainerEngine || current.ClusterTrainingActive))
            {
                var (reached, stopOk, stopErr) = TryDispatchContainerClusterTrainStopSync(force);
                if (reached && !stopOk && !string.IsNullOrWhiteSpace(stopErr))
                {
                    RecordRecoveryError("ContainerClusterTrainStop", null, stopErr);
                    current.ClusterError = $"Stop container cluster training warning: {stopErr}";
                }
            }
            var lockState = EvaluateTrainingLockState();
            int pid = lockState.LivePid;

            bool wasActiveState = string.Equals(current.State, "running", StringComparison.OrdinalIgnoreCase)
                || string.Equals(current.State, "evaluating", StringComparison.OrdinalIgnoreCase)
                || string.Equals(current.State, "preflight", StringComparison.OrdinalIgnoreCase)
                || string.Equals(current.State, "calibrating", StringComparison.OrdinalIgnoreCase)
                || string.Equals(current.State, "starting", StringComparison.OrdinalIgnoreCase)
                || string.Equals(current.State, "stopping", StringComparison.OrdinalIgnoreCase);

            if (!force && pid > 0 && CheckProcessAlive(pid))
            {
                try
                {
                    var stopPath = EffectiveStopFlagPath;
                    var dir = Path.GetDirectoryName(stopPath);
                    if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
                    File.WriteAllText(stopPath, UtcNow().ToString("o"), Utf8NoBom);
                }
                catch (Exception ex)
                {
                    RecordRecoveryErrorThrottled("WriteStopFlag", ex);
                }

                current.ContinuousEnabled = false;
                current.StopRequested = true;
                current.Stage = "stopping";
                current.StageDetail = "Stopping after current step & finalizing best adapter...";
                current.UpdatedUtc = UtcNow().ToString("o");
                WriteTrainingStatusFile(current);
                return ("200 OK", JsonSerializer.Serialize(new { ok = true, graceful = true, state = "stopping", pid }));
            }

            if (pid <= 0 && !wasActiveState)
            {
                _launchedTrainPid = 0;
                try { if (File.Exists(EffectiveStopFlagPath)) File.Delete(EffectiveStopFlagPath); } catch { }
                current.State = "stopped";
                current.ContinuousEnabled = false;
                current.StopRequested = false;
                current.ClusterTrainingActive = false;
                current.LoopHealth = "stopped";
                WriteTrainingStatusFile(current);
                return ("200 OK", "{\"ok\":true,\"state\":\"stopped\",\"disarmed\":true}");
            }

            if (pid > 0)
            {
                try
                {
                    using var proc = Process.GetProcessById(pid);
                    proc.Kill(entireProcessTree: true);
                }
                catch (ArgumentException) { }
                catch (InvalidOperationException) { }
                catch (Exception ex)
                {
                    SweepLingeringTrainingPython();
                    return ("500 Internal Server Error", JsonSerializer.Serialize(new { ok = false, error = ex.Message }));
                }
            }

            SweepLingeringTrainingPython();
            try { if (File.Exists(EffectiveStopFlagPath)) File.Delete(EffectiveStopFlagPath); } catch { }

            _launchedTrainPid = 0;
            int finalElapsed = current.ElapsedSec;
            if (!string.IsNullOrWhiteSpace(current.StartedUtc) &&
                DateTimeOffset.TryParse(
                    current.StartedUtc,
                    CultureInfo.InvariantCulture,
                    DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal,
                    out var startedDto))
            {
                finalElapsed = Math.Max(finalElapsed, Math.Max(0, (int)(UtcNow() - startedDto).TotalSeconds));
            }

            var updated = new TrainingStatus
            {
                State = "stopped",
                Stage = "stopped",
                StageDetail = force ? "Force stopped by user" : "Stopped by user",
                StageIndex = current.StageIndex,
                StageTotal = current.StageTotal > 0 ? current.StageTotal : 5,
                StartedUtc = current.StartedUtc ?? "",
                UpdatedUtc = UtcNow().ToString("o"),
                ElapsedSec = finalElapsed,
                EtaSec = null,
                Step = current.Step,
                TotalSteps = current.TotalSteps,
                Epoch = current.Epoch,
                TotalEpochs = current.TotalEpochs,
                ProgressPct = current.ProgressPct,
                Loss = current.Loss,
                StartLoss = current.StartLoss,
                BestLoss = current.BestLoss,
                EvalLoss = current.EvalLoss,
                TestingLoss = current.TestingLoss,
                BaseTestingLoss = current.BaseTestingLoss,
                BestTestingLoss = current.BestTestingLoss,
                LiveTestingLoss = current.LiveTestingLoss,
                FreshTestingLoss = current.FreshTestingLoss,
                MicroTestingLoss = current.MicroTestingLoss,
                TestingLossCi95 = current.TestingLossCi95,
                TestingLossPairedSe = current.TestingLossPairedSe,
                TestingLossPairedZ = current.TestingLossPairedZ,
                AnchorFreshDrift = current.AnchorFreshDrift,
                AnchorFreshDriftEma = current.AnchorFreshDriftEma,
                TestingLossCategories = current.TestingLossCategories ?? new Dictionary<string, TestingLossCategoryModel>(),
                AuditTestingLoss = current.AuditTestingLoss,
                LiveAuditTestingLoss = current.LiveAuditTestingLoss,
                AuditPairedSe = current.AuditPairedSe,
                AuditPairedZ = current.AuditPairedZ,
                EvalSchemaVersion = current.EvalSchemaVersion,
                TestingLossHistory = current.TestingLossHistory ?? new List<double>(),
                TestingLossStepIndices = current.TestingLossStepIndices ?? new List<int>(),
                TestRows = current.TestRows,
                Round = current.Round,
                PromotedCount = current.PromotedCount,
                ImprovedSincePromote = current.ImprovedSincePromote,
                DiskFreedGb = current.DiskFreedGb,
                OllamaQwenTags = current.OllamaQwenTags,
                ActiveModelDigest = current.ActiveModelDigest ?? "",
                ContinuousEnabled = false,
                StopRequested = false,
                ClusterTrainingActive = false,
                LoopHealth = "stopped",
                LearningRate = current.LearningRate,
                WeightDecay = current.WeightDecay,
                RoundSteps = current.RoundSteps,
                ReuseFraction = current.ReuseFraction,
                Fit = current.Fit,
                FitTimeline = current.FitTimeline ?? new List<FitTimelinePointModel>(),
                GradNorm = current.GradNorm,
                TrainTokensPerSec = current.TrainTokensPerSec,
                SamplesPerSec = current.SamplesPerSec,
                LossHistory = current.LossHistory ?? new List<double>(),
                EvalLossHistory = current.EvalLossHistory ?? new List<double>(),
                DatasetRows = current.DatasetRows,
                HoldoutRows = current.HoldoutRows,
                AdapterVersion = current.AdapterVersion ?? "",
                BaseModelLabel = current.BaseModelLabel ?? "",
                LoraConfigSummary = current.LoraConfigSummary ?? "",
                DownloadGb = current.DownloadGb,
                DownloadTotalGb = current.DownloadTotalGb,
                BaselineScore = current.BaselineScore,
                BaseIntelligenceScore = current.BaseIntelligenceScore,
                CurrentIntelligenceScore = current.CurrentIntelligenceScore,
                IntelligenceBreakdown = current.IntelligenceBreakdown,
                LogTail = current.LogTail ?? new List<string>(),
                LastResult = force ? "Force stopped by user" : "Stopped by user",
                LastScore = current.LastScore,
                ActiveVersion = string.IsNullOrWhiteSpace(current.ActiveVersion) ? "base" : current.ActiveVersion,
                Pid = 0,
                Method = current.Method ?? "",
                Datasets = current.Datasets ?? new List<string>(),
                BaseModelTag = current.BaseModelTag ?? "",
                BaseModelDigest = current.BaseModelDigest ?? "",
                GrpoMeanReward = current.GrpoMeanReward,
                GrpoPassRate = current.GrpoPassRate,
                GrpoKlDivergence = current.GrpoKlDivergence,
                DpoRewardMargin = current.DpoRewardMargin,
                DpoWinAccuracy = current.DpoWinAccuracy,
                ContainerEngine = current.ContainerEngine,
                TrainerBackend = current.TrainerBackend ?? "",
                HardwareBackend = current.HardwareBackend ?? "",
                RuntimeMode = current.RuntimeMode ?? "",
                ActiveLinkClass = current.ActiveLinkClass ?? "",
                RttMs = current.RttMs,
                GoodputMbps = current.GoodputMbps,
                TelemetryUrl = current.TelemetryUrl,
                ParallelismMode = current.ParallelismMode ?? "",
                ClusterError = current.ClusterError ?? "",
                DegradedSoloReason = current.DegradedSoloReason ?? ""
            };
            WriteTrainingStatusFile(updated);

            if (_enableBackgroundServices)
                _ = Task.Run(() => RecoverOllamaAfterStopAsync(_cts.Token));

            return ("200 OK", JsonSerializer.Serialize(new { ok = true, stoppedPid = pid, state = "stopped" }));
        }
    }

    internal (string HttpStatus, string JsonBody) HandleTrainPauseForQuery(string body)
    {
        string reason = "query";
        int idleResumeSecs = 120;
        if (!string.IsNullOrWhiteSpace(body))
        {
            try
            {
                using var doc = JsonDocument.Parse(body);
                if (doc.RootElement.ValueKind == JsonValueKind.Object)
                {
                    if (doc.RootElement.TryGetProperty("reason", out var rEl) && rEl.ValueKind == JsonValueKind.String)
                    {
                        var r = (rEl.GetString() ?? "").Trim();
                        if (!string.IsNullOrWhiteSpace(r)) reason = r;
                    }
                    if (doc.RootElement.TryGetProperty("idleResumeSecs", out var iEl))
                    {
                        if (iEl.ValueKind == JsonValueKind.Number && iEl.TryGetInt32(out var iv) && iv > 0)
                            idleResumeSecs = Math.Clamp(iv, 1, 3600);
                    }
                }
            }
            catch { }
        }

        lock (_trainLock)
        {
            var now = UtcNow();
            var nowIso = now.ToString("o");
            SetLastInferenceActivityUtc(now);

            var current = ReadTrainingStatus();
            var lockState = EvaluateTrainingLockState();
            var existingPause = ReadPauseForQueryState();

            if (!lockState.PidAlive && existingPause == null)
            {
                return ("200 OK", JsonSerializer.Serialize(new
                {
                    ok = true,
                    alreadyUnlocked = true,
                    pausedForQuery = false,
                    activeLocked = false,
                    pidAlive = false,
                    state = current.State
                }));
            }

            bool wasContinuous = existingPause?.WasContinuous ?? ReadContinuousModeEnabled();
            bool wasInNightlyWindow = existingPause?.WasInNightlyWindow ?? IsInNightlyTrainingWindow(now);
            string pausedAtUtc = !string.IsNullOrWhiteSpace(existingPause?.PausedAtUtc) ? existingPause!.PausedAtUtc : nowIso;

            var pauseState = new PauseForQueryState
            {
                PausedAtUtc = pausedAtUtc,
                LastTouchUtc = nowIso,
                Reason = reason,
                IdleResumeSecs = idleResumeSecs,
                WasContinuous = wasContinuous,
                WasInNightlyWindow = wasInNightlyWindow
            };
            WritePauseForQueryState(pauseState);

            if (lockState.PidAlive)
            {
                // Preserve continuousEnabled (NEVER flip continuous-mode.json to false!)
                // Write graceful stop-requested.flag so run-training.ps1 checkpoints cleanly and enters paused_for_query.
                try
                {
                    var stopPath = EffectiveStopFlagPath;
                    var dir = Path.GetDirectoryName(stopPath);
                    if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
                    File.WriteAllText(stopPath, nowIso, Utf8NoBom);
                }
                catch (Exception ex)
                {
                    RecordRecoveryErrorThrottled("WritePauseStopFlag", ex);
                }

                current.StopRequested = true;
                current.Stage = "pausing_for_query";
                current.StageDetail = "Pausing LoRA training cleanly for query (will auto-resume)...";
                current.UpdatedUtc = nowIso;
                WriteTrainingStatusFile(current);

                return ("200 OK", JsonSerializer.Serialize(new
                {
                    ok = true,
                    pausing = true,
                    pausedForQuery = false,
                    activeLocked = true,
                    pidAlive = true,
                    pid = lockState.LivePid,
                    idleResumeSecs,
                    wasContinuous,
                    wasInNightlyWindow,
                    lastTouchUtc = nowIso
                }));
            }

            return ("200 OK", JsonSerializer.Serialize(new
            {
                ok = true,
                alreadyPaused = true,
                pausedForQuery = true,
                activeLocked = false,
                pidAlive = false,
                idleResumeSecs,
                wasContinuous,
                wasInNightlyWindow,
                lastTouchUtc = nowIso
            }));
        }
    }

    internal (string HttpStatus, string JsonBody) HandleTrainTouchQuery(string body)
    {
        int? updatedIdleSecs = null;
        string? updatedReason = null;
        if (!string.IsNullOrWhiteSpace(body))
        {
            try
            {
                using var doc = JsonDocument.Parse(body);
                if (doc.RootElement.ValueKind == JsonValueKind.Object)
                {
                    if (doc.RootElement.TryGetProperty("idleResumeSecs", out var iEl)
                        && iEl.ValueKind == JsonValueKind.Number
                        && iEl.TryGetInt32(out var iv) && iv > 0)
                    {
                        updatedIdleSecs = Math.Clamp(iv, 1, 3600);
                    }
                    if (doc.RootElement.TryGetProperty("reason", out var rEl) && rEl.ValueKind == JsonValueKind.String)
                    {
                        var r = (rEl.GetString() ?? "").Trim();
                        if (!string.IsNullOrWhiteSpace(r)) updatedReason = r;
                    }
                }
            }
            catch { }
        }

        lock (_trainLock)
        {
            var now = UtcNow();
            var nowIso = now.ToString("o");
            SetLastInferenceActivityUtc(now);

            var existing = ReadPauseForQueryState();
            if (existing != null)
            {
                existing.LastTouchUtc = nowIso;
                if (updatedIdleSecs.HasValue) existing.IdleResumeSecs = updatedIdleSecs.Value;
                if (!string.IsNullOrWhiteSpace(updatedReason)) existing.Reason = updatedReason!;
                WritePauseForQueryState(existing);
                return ("200 OK", JsonSerializer.Serialize(new
                {
                    ok = true,
                    pausedForQuery = !EvaluateTrainingLockState().PidAlive,
                    lastTouchUtc = nowIso,
                    idleResumeSecs = existing.IdleResumeSecs
                }));
            }

            return ("200 OK", JsonSerializer.Serialize(new
            {
                ok = true,
                pausedForQuery = false,
                lastTouchUtc = nowIso
            }));
        }
    }

    internal (string HttpStatus, string JsonBody) HandleTrainResume()
    {
        lock (_trainLock)
        {
            var (_, pauseReason) = ReadContinuousModeState();
            var current = ReadTrainingStatus();
            if (string.Equals(pauseReason, "max_consecutive_rejections", StringComparison.OrdinalIgnoreCase)
                || string.Equals(current.State, "paused_rejections", StringComparison.OrdinalIgnoreCase)
                || string.Equals(current.LoopHealth, "paused_rejections", StringComparison.OrdinalIgnoreCase))
            {
                return ("409 Conflict", JsonSerializer.Serialize(new
                {
                    ok = false,
                    error = "Training paused due to consecutive rejections"
                }));
            }

            var pause = ReadPauseForQueryState();
            bool shouldBeContinuous = pause?.WasContinuous ?? true;
            DeletePauseForQueryState();
            try { if (File.Exists(EffectiveStopFlagPath)) File.Delete(EffectiveStopFlagPath); } catch { }
            return HandleTrainStart(autoResume: true, continuousOverride: shouldBeContinuous);
        }
    }

    private async Task<bool> ProbeRouterBusySlotsAsync(CancellationToken ct)
    {
        if (RouterSlotsBusyProbeOverride != null)
            return await RouterSlotsBusyProbeOverride(ct);

        if (_store.ActiveJobCount > 0)
            return true;

        try
        {
            using var resp = await _http.GetAsync(RouterStatusUrlOverride, ct);
            if (!resp.IsSuccessStatusCode) return false;
            var json = await resp.Content.ReadAsStringAsync(ct);
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object) return false;
            if (root.TryGetProperty("queueDepth", out var qd) && qd.TryGetInt32(out var qv) && qv > 0)
                return true;
            if (root.TryGetProperty("slots", out var slots) && slots.ValueKind == JsonValueKind.Array)
            {
                foreach (var s in slots.EnumerateArray())
                {
                    if (s.TryGetProperty("busy", out var b) && b.ValueKind == JsonValueKind.True)
                        return true;
                }
            }
            if (root.TryGetProperty("freeSlots", out var fsEl) && fsEl.TryGetInt32(out var freeSlots)
                && root.TryGetProperty("totalSlots", out var tsEl) && tsEl.TryGetInt32(out var totalSlots)
                && totalSlots > 0 && freeSlots < totalSlots)
            {
                return true;
            }
        }
        catch { }
        return false;
    }

    internal async Task<bool> CheckIdleResumeOnceAsync(CancellationToken ct = default)
    {
        var pause = ReadPauseForQueryState();
        if (pause == null) return false;

        var now = UtcNow();
        var lockState = EvaluateTrainingLockState();
        if (lockState.PidAlive)
        {
            // Still draining/stopping previous training run; start idle countdown only once GPU is handed over.
            SetLastInferenceActivityUtc(now);
            return false;
        }

        var (_, pauseReason) = ReadContinuousModeState();
        var current = ReadTrainingStatus();
        if (string.Equals(pauseReason, "max_consecutive_rejections", StringComparison.OrdinalIgnoreCase)
            || string.Equals(current.State, "paused_rejections", StringComparison.OrdinalIgnoreCase)
            || string.Equals(current.LoopHealth, "paused_rejections", StringComparison.OrdinalIgnoreCase))
        {
            DeletePauseForQueryState();
            return false;
        }

        bool eligibleWindow = pause.WasContinuous
            || (pause.WasInNightlyWindow && IsBeforeNightlyWindowEnd(now))
            || (!pause.WasInNightlyWindow && IsBeforeNightlyWindowEnd(now) && IsInNightlyTrainingWindow(now));
        if (!eligibleWindow)
        {
            if (!pause.WasContinuous && !IsBeforeNightlyWindowEnd(now))
            {
                DeletePauseForQueryState();
            }
            return false;
        }

        bool inferenceBusy = await ProbeRouterBusySlotsAsync(ct);
        if (inferenceBusy)
        {
            SetLastInferenceActivityUtc(now);
            return false;
        }

        int thresholdSecs = Math.Max(1, pause.IdleResumeSecs > 0 ? pause.IdleResumeSecs : 120);

        lock (_trainLock)
        {
            // Re-read inside lock in case /train/touch-query or /train/stop raced during async probe.
            var freshPause = ReadPauseForQueryState();
            if (freshPause == null) return false;

            DateTimeOffset lastActivity = GetLastInferenceActivityUtc();
            if (DateTimeOffset.TryParse(
                    freshPause.LastTouchUtc,
                    CultureInfo.InvariantCulture,
                    DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal,
                    out var touchDto) && touchDto > lastActivity)
            {
                lastActivity = touchDto;
            }
            if (DateTimeOffset.TryParse(
                    freshPause.PausedAtUtc,
                    CultureInfo.InvariantCulture,
                    DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal,
                    out var pausedDto) && pausedDto > lastActivity)
            {
                lastActivity = pausedDto;
            }

            if (lastActivity == DateTimeOffset.MinValue)
                lastActivity = now;

            double idleSecs = (now - lastActivity).TotalSeconds;
            if (idleSecs < thresholdSecs)
                return false;

            DeletePauseForQueryState();
            try { if (File.Exists(EffectiveStopFlagPath)) File.Delete(EffectiveStopFlagPath); } catch { }
            var (status, _) = HandleTrainStart(autoResume: true, continuousOverride: freshPause.WasContinuous);
            return status.StartsWith("200", StringComparison.Ordinal);
        }
    }

    private async Task IdleResumeWatchdogLoopAsync(CancellationToken ct)
    {
        while (!ct.IsCancellationRequested)
        {
            try
            {
                await Task.Delay(TimeSpan.FromSeconds(10), ct);
                if (ct.IsCancellationRequested) break;
                await CheckIdleResumeOnceAsync(ct);
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                break;
            }
            catch { }
        }
    }

    private int _ollamaRecoveryInFlight = 0;
    private int _prewarmInFlight = 0;
    private DateTime _lastRecoveryAttemptUtc = DateTime.MinValue;
    private DateTime _lastPrewarmAttemptUtc = DateTime.MinValue;
    private readonly HttpClient _prewarmHttp = new() { Timeout = TimeSpan.FromSeconds(90) };

    internal static string ResolvePrewarmModelName(string? configPath = null)
    {
        try
        {
            var path = configPath ?? Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                "local-aide", "config.json");
            if (File.Exists(path))
            {
                using var doc = JsonDocument.Parse(File.ReadAllText(path, Encoding.UTF8));
                if (doc.RootElement.ValueKind == JsonValueKind.Object &&
                    doc.RootElement.TryGetProperty("model", out var m) &&
                    m.ValueKind == JsonValueKind.String)
                {
                    var val = (m.GetString() ?? "").Trim();
                    if (!string.IsNullOrWhiteSpace(val)) return val;
                }
            }
        }
        catch { }
        return "";
    }

    private string ResolveActivePrewarmModelName()
    {
        var cfgTag = OfloConfigStore?.Load().ActiveModel.Tag;
        if (!string.IsNullOrWhiteSpace(cfgTag)) return cfgTag.Trim();

        string fromLocalCfg = ResolvePrewarmModelName();
        if (!string.IsNullOrWhiteSpace(fromLocalCfg)) return fromLocalCfg;

        try
        {
            var catalog = OllamaCatalog ?? (OfloConfigStore != null ? new OllamaCatalogService(OfloConfigStore) : null);
            if (catalog != null)
            {
                var firstNonEmbed = catalog.ScanInstalledModels(_latestGpu.VramTotalMb)
                    .FirstOrDefault(m => !m.Tag.Contains("embed", StringComparison.OrdinalIgnoreCase)
                                         && !m.Family.Contains("bert", StringComparison.OrdinalIgnoreCase));
                if (firstNonEmbed != null && !string.IsNullOrWhiteSpace(firstNonEmbed.Tag))
                    return firstNonEmbed.Tag;
            }
        }
        catch { }
        return "";
    }

    private bool IsTrainingLocked() => EvaluateTrainingLockState().ActiveLocked;

    private async Task PrewarmActiveModelAsync(CancellationToken ct)
    {
        if (ct.IsCancellationRequested || IsTrainingLocked()) return;
        string modelName = ResolveActivePrewarmModelName();
        if (string.IsNullOrWhiteSpace(modelName)) return;
        if ((DateTime.UtcNow - _lastPrewarmAttemptUtc).TotalSeconds < 90) return;
        if (Interlocked.CompareExchange(ref _prewarmInFlight, 1, 0) != 0) return;
        _lastPrewarmAttemptUtc = DateTime.UtcNow;
        try
        {
            var bodyJson = JsonSerializer.Serialize(new
            {
                model = modelName,
                prompt = "",
                keep_alive = "60m"
            });
            using var content = new StringContent(bodyJson, Encoding.UTF8, "application/json");
            using var resp = await _prewarmHttp.PostAsync("http://127.0.0.1:11434/api/generate", content, ct);
        }
        catch { }
        finally
        {
            Interlocked.Exchange(ref _prewarmInFlight, 0);
        }
    }

    private string _cachedEngineMode = "ollama";
    private DateTimeOffset _engineModeReadUtc = DateTimeOffset.MinValue;
    private int _loraDrainDoneForWindow = 0;

    private string ResolveEngineConfigPath()
    {
        if (OfloConfigStore != null)
        {
            var fromStore = Path.Combine(OfloConfigStore.ResolveEngineDir(), "engine-config.json");
            if (File.Exists(fromStore)) return fromStore;
        }
        return Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
            "local-aide", "engine", "engine-config.json");
    }

    public string? ResolveRustMcpExe()
    {
        if (RustMcpExeResolverOverride != null)
            return RustMcpExeResolverOverride();
        return EngineOrchestratorService.ResolveRustMcpExe(OfloConfigStore);
    }

    private (string ModelTag, SlotConfig Slots, string EngineDir, string? ModelsDir) ResolveRustSwitchTarget()
    {
        var cfg = OfloConfigStore?.Load();
        string modelTag = (cfg?.ActiveModel.Tag ?? "").Trim();
        var slots = cfg?.Slots ?? SlotConfig.DefaultAuto;
        string engineDir = OfloConfigStore?.ResolveEngineDir()
            ?? Path.GetDirectoryName(ResolveEngineConfigPath())
            ?? "";
        string? modelsDir = cfg != null ? OfloConfigStore?.ResolveDefaultOllamaModelsDir(cfg) : null;

        if (string.IsNullOrWhiteSpace(modelTag))
        {
            try
            {
                string cfgPath = ResolveEngineConfigPath();
                if (File.Exists(cfgPath))
                {
                    using var doc = JsonDocument.Parse(TelemetryStore.StripUtf8Bom(File.ReadAllText(cfgPath, Encoding.UTF8)));
                    if (doc.RootElement.TryGetProperty("modelTag", out var tagEl) && tagEl.ValueKind == JsonValueKind.String)
                        modelTag = (tagEl.GetString() ?? "").Trim();
                    if (doc.RootElement.TryGetProperty("nParallel", out var npEl) && npEl.TryGetInt32(out int np) && np is >= 1 and <= 8)
                        slots = slots with { Mode = SlotAllocationMode.Manual, ManualCount = np, ResolvedCount = np };
                }
            }
            catch { }
        }

        return (modelTag, slots, engineDir, modelsDir);
    }

    private string GetConfiguredEngineMode()
    {
        if (EngineModeOverride != null)
        {
            var overridden = (EngineModeOverride() ?? "ollama").Trim().ToLowerInvariant();
            if (overridden is "ollama" or "llama-server" or "canary")
                return overridden;
            return "ollama";
        }

        var now = UtcNow();
        if ((now - _engineModeReadUtc).TotalSeconds < 5)
            return _cachedEngineMode;
        _engineModeReadUtc = now;
        try
        {
            var cfgPath = ResolveEngineConfigPath();
            if (File.Exists(cfgPath))
            {
                using var doc = JsonDocument.Parse(TelemetryStore.StripUtf8Bom(File.ReadAllText(cfgPath, Encoding.UTF8)));
                if (doc.RootElement.TryGetProperty("mode", out var mProp) && mProp.ValueKind == JsonValueKind.String)
                {
                    var m = (mProp.GetString() ?? "ollama").Trim().ToLowerInvariant();
                    if (m is "ollama" or "llama-server" or "canary")
                    {
                        _cachedEngineMode = m;
                        return _cachedEngineMode;
                    }
                }
            }
        }
        catch { }
        _cachedEngineMode = "ollama";
        return _cachedEngineMode;
    }

    private static void StopLocalInferenceProcesses(bool includeOllama)
    {
        string[] names = includeOllama
            ? new[] { "llama-server", "jstack-router", "ollama", "ollama app" }
            : new[] { "llama-server", "jstack-router" };
        foreach (string procName in names)
        {
            try
            {
                foreach (var p in Process.GetProcessesByName(procName))
                {
                    try
                    {
                        if (!p.HasExited) p.Kill(entireProcessTree: true);
                    }
                    catch { }
                    finally
                    {
                        try { p.Dispose(); } catch { }
                    }
                }
            }
            catch { }
        }
    }

    private async Task<bool> InvokeSwitchEngineAsync(string switchArgs, CancellationToken ct)
    {
        if (EngineEnsureRunnerOverride != null)
        {
            try
            {
                return await EngineEnsureRunnerOverride(switchArgs, ct);
            }
            catch (Exception ex)
            {
                RecordRecoveryError($"EngineEnsureRunnerOverride({switchArgs})", ex);
                return false;
            }
        }

        // Native Rust/C# engine lifecycle (zero Node.js switch-engine.mjs / llama-router.mjs dependency).
        if (switchArgs.Contains("drain-for-lora", StringComparison.OrdinalIgnoreCase))
        {
            StopLocalInferenceProcesses(includeOllama: true);
            try { await Task.Delay(500, ct); } catch { }
            return true;
        }

        if (switchArgs.Contains("ollama", StringComparison.OrdinalIgnoreCase))
        {
            StopLocalInferenceProcesses(includeOllama: false);
            return await RecoverOllamaProcessDirectAsync(ct);
        }

        string? rustMcpExe = ResolveRustMcpExe();
        var (rustModelTag, rustSlots, rustEngineDir, rustModelsDir) = !string.IsNullOrWhiteSpace(rustMcpExe)
            ? ResolveRustSwitchTarget()
            : ("", SlotConfig.DefaultAuto, "", null);

        if (string.IsNullOrWhiteSpace(rustMcpExe) || string.IsNullOrWhiteSpace(rustModelTag))
        {
            RecordRecoveryError(
                "InvokeSwitchEngineAsync",
                null,
                string.IsNullOrWhiteSpace(rustMcpExe)
                    ? "Compiled Rust binary oflo-mcp.exe not found for switch-engine."
                    : "No active model tag configured for oflo-mcp.exe switch-engine.");
            return false;
        }

        string[] rustArgs = EngineOrchestratorService.BuildRustSwitchEngineArgs(
            rustModelTag, rustSlots, rustEngineDir, rustModelsDir);
        var psi = new ProcessStartInfo
        {
            FileName = rustMcpExe,
            UseShellExecute = false,
            CreateNoWindow = true,
            WindowStyle = ProcessWindowStyle.Hidden,
            RedirectStandardOutput = true,
            RedirectStandardError = true
        };
        foreach (var a in rustArgs) psi.ArgumentList.Add(a);
        string runnerLabel = $"oflo-mcp.exe {string.Join(" ", rustArgs)}";

        try
        {
            using var proc = Process.Start(psi);
            if (proc == null)
            {
                RecordRecoveryError("InvokeSwitchEngineAsync", null, $"Process.Start returned null for: {runnerLabel}");
                return false;
            }

            var stdoutTask = proc.StandardOutput.ReadToEndAsync();
            var stderrTask = proc.StandardError.ReadToEndAsync();
            using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            timeoutCts.CancelAfter(TimeSpan.FromSeconds(110));
            try
            {
                await proc.WaitForExitAsync(timeoutCts.Token);
            }
            catch (OperationCanceledException) when (!ct.IsCancellationRequested)
            {
                try { proc.Kill(entireProcessTree: true); } catch { }
                RecordRecoveryError("InvokeSwitchEngineAsync", null, $"Timed out after 110s running {runnerLabel}");
                return false;
            }

            string stderr = "";
            string stdout = "";
            try
            {
                var finished = await Task.WhenAny(Task.WhenAll(stdoutTask, stderrTask), Task.Delay(500, ct));
                if (finished != null && stdoutTask.IsCompleted && stderrTask.IsCompleted)
                {
                    stdout = (await stdoutTask).Trim();
                    stderr = (await stderrTask).Trim();
                }
            }
            catch { }

            if (proc.ExitCode != 0)
            {
                string detail = string.IsNullOrEmpty(stderr) ? stdout : stderr;
                string trimmedErr = detail.Length > 300 ? detail[..300] : detail;
                RecordRecoveryError(
                    "InvokeSwitchEngineAsync",
                    null,
                    $"{runnerLabel} exited with code {proc.ExitCode}{(string.IsNullOrEmpty(trimmedErr) ? "" : $": {trimmedErr}")}");
                return false;
            }
            return true;
        }
        catch (Exception ex)
        {
            RecordRecoveryError($"InvokeSwitchEngineAsync({runnerLabel})", ex);
            return false;
        }
    }

    internal static TimeSpan ComputeRecoveryBackoff(int completedAttempt) => completedAttempt switch
    {
        <= 1 => TimeSpan.FromSeconds(10),
        2 => TimeSpan.FromSeconds(30),
        _ => TimeSpan.FromSeconds(60)
    };

    private void PruneLlamaFailureWindowLocked(DateTimeOffset now)
    {
        while (_llamaFailureTimestamps.Count > 0 && (now - _llamaFailureTimestamps.Peek()) > LlamaCrashLoopWindow)
        {
            _llamaFailureTimestamps.Dequeue();
        }
    }

    private void RecordHealthyInferenceProbe()
    {
        Interlocked.Exchange(ref _consecutiveInferenceFailures, 0);
        lock (_watchdogLock)
        {
            _inferenceRecoveryAttempt = 0;
            _nextInferenceRecoveryAllowedUtc = DateTimeOffset.MinValue;
        }
    }

    private int RecordFailedInferenceProbe()
    {
        return Interlocked.Increment(ref _consecutiveInferenceFailures);
    }

    private bool IsInferenceRecoveryBackoffElapsed(DateTimeOffset now)
    {
        lock (_watchdogLock)
        {
            return now >= _nextInferenceRecoveryAllowedUtc;
        }
    }

    private async Task<bool> ProbeInferenceHealthAsync(string engineMode, CancellationToken ct)
    {
        if (InferenceHealthProbeOverride != null)
        {
            try { return await InferenceHealthProbeOverride(ct); }
            catch { return false; }
        }

        if (engineMode == "llama-server")
        {
            try
            {
                return await ProbeLlamaServerHealthAsync(_livenessHttp, RouterHealthUrlOverride, EngineHealthUrlOverride, ct);
            }
            catch
            {
                return false;
            }
        }

        return _ollamaOnline;
    }

    internal async Task<bool> RunInferenceWatchdogTickAsync(bool probeHealthy, CancellationToken ct = default)
    {
        if (ct.IsCancellationRequested || !IsHostOrStandaloneRole() || IsTrainingLocked())
        {
            Interlocked.Exchange(ref _consecutiveInferenceFailures, 0);
            return false;
        }

        var engineMode = GetConfiguredEngineMode();
        if (engineMode == "canary")
            return false;

        if (probeHealthy)
        {
            RecordHealthyInferenceProbe();
            return false;
        }

        int consecutive = RecordFailedInferenceProbe();
        if (consecutive >= 2)
        {
            return await TryAutoRecoverInferenceAsync(ct);
        }
        return false;
    }

    internal async Task<bool> TryAutoRecoverInferenceAsync(
        CancellationToken ct,
        bool bypassBackoff = false,
        bool fromStaleLockReap = false)
    {
        if (ct.IsCancellationRequested || !IsHostOrStandaloneRole() || IsTrainingLocked())
            return false;

        // In Cluster Server Mode with active orchestration, Rust oflo-mcp (InferenceOrchestratorActor)
        // is the sole owner of llama-server and jstack-router. Never kill llama-server mid-load or
        // force-failover engine-config.json back to Ollama.
        if (IsClusterOrchestratedInference())
            return false;

        var mode = GetConfiguredEngineMode();
        if (mode == "canary")
            return false;

        if (!bypassBackoff && !IsInferenceRecoveryBackoffElapsed(UtcNow()))
            return false;

        if (Interlocked.CompareExchange(ref _inferenceRecoveryInFlight, 1, 0) != 0)
            return false;

        int attemptNumber = 1;
        string switchArgs = "--ensure";
        bool isFailoverToOllama = false;
        try
        {
            lock (_watchdogLock)
            {
                var now = UtcNow();
                if (!bypassBackoff && now < _nextInferenceRecoveryAllowedUtc)
                    return false;

                _inferenceRecoveryAttempt++;
                attemptNumber = _inferenceRecoveryAttempt;

                if (!fromStaleLockReap && mode == "llama-server")
                {
                    PruneLlamaFailureWindowLocked(now);
                    _llamaFailureTimestamps.Enqueue(now);
                    if (_llamaFailureTimestamps.Count >= LlamaCrashLoopThreshold)
                    {
                        switchArgs = "--engine ollama";
                        isFailoverToOllama = true;
                    }
                }
            }

            _lastRecoveryAttemptUtc = DateTime.UtcNow;
            bool ok = await InvokeSwitchEngineAsync(switchArgs, ct);
            if (!ok && EngineEnsureRunnerOverride == null && mode == "ollama" && !isFailoverToOllama)
            {
                ok = await RecoverOllamaProcessDirectAsync(ct);
            }

            var doneNow = UtcNow();
            lock (_watchdogLock)
            {
                if (isFailoverToOllama && ok)
                {
                    _llamaFailureTimestamps.Clear();
                    _cachedEngineMode = "ollama";
                    _engineModeReadUtc = doneNow;
                    Interlocked.Exchange(ref _consecutiveInferenceFailures, 0);
                }
                _nextInferenceRecoveryAllowedUtc = doneNow + ComputeRecoveryBackoff(attemptNumber);
            }

            return ok;
        }
        catch (Exception ex)
        {
            RecordRecoveryError("TryAutoRecoverInferenceAsync", ex);
            return false;
        }
        finally
        {
            Interlocked.Exchange(ref _inferenceRecoveryInFlight, 0);
        }
    }

    private async Task<bool> RecoverOllamaProcessDirectAsync(CancellationToken ct)
    {
        bool alreadyUp = false;
        try
        {
            using var resp = await _http.GetAsync("http://127.0.0.1:11434/api/tags", ct);
            alreadyUp = resp.IsSuccessStatusCode;
        }
        catch { }

        if (!alreadyUp && !ct.IsCancellationRequested)
        {
            var localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            var ollamaCliExe = Path.Combine(localAppData, "Programs", "Ollama", "ollama.exe");
            var ollamaAppExe = Path.Combine(localAppData, "Programs", "Ollama", "ollama app.exe");

            static ProcessStartInfo MakeServePsi(string fileName)
            {
                var psi = new ProcessStartInfo
                {
                    FileName = fileName,
                    Arguments = "serve",
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    WindowStyle = ProcessWindowStyle.Hidden
                };
                psi.Environment["OLLAMA_HOST"] = "0.0.0.0:11434";
                return psi;
            }

            try
            {
                string exeToStart = File.Exists(ollamaCliExe) ? ollamaCliExe : "ollama";
                using var started = Process.Start(MakeServePsi(exeToStart));
                if (started == null)
                    RecordRecoveryError("RecoverOllamaProcessDirectAsync", null, $"Process.Start returned null for {exeToStart} serve");
            }
            catch (Exception ex)
            {
                RecordRecoveryError("RecoverOllamaProcessDirectAsync(ollama serve)", ex);
            }

            for (int i = 0; i < 10 && !ct.IsCancellationRequested; i++)
            {
                await Task.Delay(1000, ct);
                try
                {
                    using var verifyResp = await _http.GetAsync("http://127.0.0.1:11434/api/tags", ct);
                    if (verifyResp.IsSuccessStatusCode) { alreadyUp = true; break; }
                }
                catch { }
            }

            if (!alreadyUp && !ct.IsCancellationRequested && File.Exists(ollamaAppExe))
            {
                try
                {
                    using var startedApp = Process.Start(new ProcessStartInfo
                    {
                        FileName = ollamaAppExe,
                        WorkingDirectory = Path.GetDirectoryName(ollamaAppExe) ?? "",
                        UseShellExecute = true
                    });
                    if (startedApp == null)
                        RecordRecoveryError("RecoverOllamaProcessDirectAsync", null, $"Process.Start returned null for {ollamaAppExe}");
                    for (int i = 0; i < 8 && !ct.IsCancellationRequested; i++)
                    {
                        await Task.Delay(1000, ct);
                        try
                        {
                            using var verifyResp = await _http.GetAsync("http://127.0.0.1:11434/api/tags", ct);
                            if (verifyResp.IsSuccessStatusCode) { alreadyUp = true; break; }
                        }
                        catch { }
                    }
                }
                catch (Exception ex)
                {
                    RecordRecoveryError("RecoverOllamaProcessDirectAsync(ollama app)", ex);
                }
            }
        }

        if (alreadyUp && !ct.IsCancellationRequested && !IsTrainingLocked())
        {
            _ = Task.Run(() => PrewarmActiveModelAsync(ct), ct);
        }
        return alreadyUp;
    }

    private async Task<bool> AnyLlamaSlotProcessingAsync(CancellationToken ct)
    {
        try
        {
            using var resp = await _livenessHttp.GetAsync("http://127.0.0.1:11436/slots", ct);
            if (!resp.IsSuccessStatusCode) return false;
            var json = await resp.Content.ReadAsStringAsync(ct);
            using var doc = JsonDocument.Parse(json);
            if (doc.RootElement.ValueKind != JsonValueKind.Array) return false;
            foreach (var slot in doc.RootElement.EnumerateArray())
            {
                if (slot.TryGetProperty("is_processing", out var ip) && ip.ValueKind == JsonValueKind.True)
                    return true;
                if (slot.TryGetProperty("state", out var st) && st.ValueKind == JsonValueKind.Number && st.GetInt32() != 0)
                    return true;
            }
        }
        catch { }
        return false;
    }

    private async Task RecoverOllamaAfterStopAsync(CancellationToken ct)
    {
        if (ct.IsCancellationRequested || !IsHostOrStandaloneRole() || IsTrainingLocked()) return;
        var mode = GetConfiguredEngineMode();
        if (mode == "canary") return;
        if (Interlocked.CompareExchange(ref _ollamaRecoveryInFlight, 1, 0) != 0) return;
        try
        {
            await TryAutoRecoverInferenceAsync(ct, bypassBackoff: true, fromStaleLockReap: true);
        }
        catch (Exception ex)
        {
            RecordRecoveryError("RecoverOllamaAfterStopAsync", ex);
        }
        finally
        {
            Interlocked.Exchange(ref _ollamaRecoveryInFlight, 0);
        }
    }

    private GpuInfo _lastValidGpu = new();
    private int _gpuMissStreak = 0;

    private int _livenessInFlight = 0;
    private int _livenessFailStreak = 0;
    private DateTime _lastLivenessProbeUtc = DateTime.UtcNow;
    private readonly HttpClient _livenessHttp = new() { Timeout = TimeSpan.FromSeconds(10) };

    internal static async Task<bool> ProbeLlamaServerHealthAsync(
        HttpClient http,
        string routerHealthUrl,
        string engineHealthUrl,
        CancellationToken ct)
    {
        using var routerResp = await http.GetAsync(routerHealthUrl, ct);
        if (!routerResp.IsSuccessStatusCode) return false;
        using var engineResp = await http.GetAsync(engineHealthUrl, ct);
        return engineResp.IsSuccessStatusCode;
    }

    private async Task CheckInferenceLivenessAsync(CancellationToken ct)
    {
        if (ct.IsCancellationRequested || IsTrainingLocked() || IsClusterOrchestratedInference() || _llamaLoading) return;
        var mode = GetConfiguredEngineMode();
        if (mode == "canary") return;
        if (!_ollamaOnline || _latestModels.Count == 0 || _latestGpu.UtilizationPct >= 5) return;
        if (Interlocked.CompareExchange(ref _livenessInFlight, 1, 0) != 0) return;
        _lastLivenessProbeUtc = DateTime.UtcNow;
        try
        {
            if (mode == "llama-server")
            {
                // Zero-token health probe: NEVER POST /api/chat in llama-server mode (prevents Slot 0 KV-cache eviction).
                if (await ProbeLlamaServerHealthAsync(_livenessHttp, RouterHealthUrlOverride, EngineHealthUrlOverride, ct))
                {
                    _livenessFailStreak = 0;
                    return;
                }
                _livenessFailStreak++;
            }
            else
            {
                var bodyJson = JsonSerializer.Serialize(new
                {
                    model = ResolvePrewarmModelName(),
                    messages = new[] { new { role = "user", content = "1" } },
                    stream = false,
                    think = false,
                    keep_alive = "60m",
                    options = new { num_predict = 1, temperature = 0 }
                });
                using var content = new StringContent(bodyJson, Encoding.UTF8, "application/json");
                using var resp = await _livenessHttp.PostAsync("http://127.0.0.1:11434/api/chat", content, ct);
                if (resp.IsSuccessStatusCode)
                {
                    _livenessFailStreak = 0;
                    return;
                }
                _livenessFailStreak++;
            }
        }
        catch
        {
            if (ct.IsCancellationRequested || IsTrainingLocked()) return;
            if (_latestGpu.UtilizationPct < 5)
                _livenessFailStreak++;
        }
        finally
        {
            Interlocked.Exchange(ref _livenessInFlight, 0);
        }

        if (_livenessFailStreak >= 2 && !IsTrainingLocked() && _latestGpu.UtilizationPct < 5 &&
            (DateTime.UtcNow - _lastRecoveryAttemptUtc).TotalSeconds >= 60)
        {
            _livenessFailStreak = 0;
            if (mode == "llama-server")
            {
                await TryAutoRecoverInferenceAsync(ct);
                return;
            }
            try
            {
                foreach (var pname in new[] { "llama-server", "ollama" })
                {
                    foreach (var p in Process.GetProcessesByName(pname))
                    {
                        try { p.Kill(entireProcessTree: true); } catch { }
                        finally { p.Dispose(); }
                    }
                }
            }
            catch (Exception ex)
            {
                RecordRecoveryError("CheckInferenceLivenessAsync(kill)", ex);
            }
            await Task.Delay(1500, ct);
            await TryAutoRecoverInferenceAsync(ct, bypassBackoff: true);
        }
    }

    private async Task ProbeLlamaMetricsTpsAsync(CancellationToken ct)
    {
        try
        {
            string? body = null;
            foreach (var url in new[] { "http://127.0.0.1:11436/metrics", "http://127.0.0.1:11434/metrics" })
            {
                try
                {
                    using var resp = await LlamaMetricsHttp.GetAsync(url, ct).ConfigureAwait(false);
                    if (resp.IsSuccessStatusCode)
                    {
                        string text = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
                        if (text.Contains("llamacpp:tokens_predicted_total", StringComparison.Ordinal))
                        {
                            body = text;
                            break;
                        }
                    }
                }
                catch { }
            }
            if (string.IsNullOrEmpty(body)) return;

            double predTokens = -1;
            double predSec = -1;
            int activeReqs = 0;
            foreach (var rawLine in body.Split('\n'))
            {
                string line = rawLine.Trim();
                if (line.Length == 0 || line[0] == '#') continue;
                int sp = line.LastIndexOf(' ');
                if (sp <= 0) continue;
                string numStr = line[(sp + 1)..].Trim();
                if (!double.TryParse(numStr, NumberStyles.Float, CultureInfo.InvariantCulture, out double val))
                    continue;
                if (line.StartsWith("llamacpp:tokens_predicted_total", StringComparison.Ordinal))
                    predTokens = val;
                else if (line.StartsWith("llamacpp:tokens_predicted_seconds_total", StringComparison.Ordinal))
                    predSec = val;
                else if (line.StartsWith("llamacpp:requests_processing", StringComparison.Ordinal))
                    activeReqs = (int)Math.Max(0, Math.Round(val));
            }
            if (predTokens < 0) return;

            var now = DateTimeOffset.UtcNow;
            double liveTps = 0;
            if (_prevLlamaPredTokens >= 0 && predTokens > _prevLlamaPredTokens)
            {
                double dt = predTokens - _prevLlamaPredTokens;
                double dSec = (_prevLlamaPredSec >= 0 && predSec > _prevLlamaPredSec + 0.01)
                    ? (predSec - _prevLlamaPredSec)
                    : Math.Max(0.1, (now - _prevLlamaMetricsUtc).TotalSeconds);
                if (dSec > 0.01)
                    liveTps = Math.Clamp(dt / dSec, 0.0, 5000.0);
            }
            _prevLlamaPredTokens = predTokens;
            _prevLlamaPredSec = predSec;
            _prevLlamaMetricsUtc = now;

            _store.RecordExternalLiveTps(liveTps, activeReqs);
        }
        catch { }
    }

    private async Task HardwarePollLoopAsync(CancellationToken ct)
    {
        while (!ct.IsCancellationRequested)
        {
            try
            {
                var cfgNow = OfloConfigStore?.Load();
                if (OfloConfigStore.IsClusterServer(cfgNow))
                {
                    var now = UtcNow();
                    if ((now - _lastClusterPeerRefreshUtc).TotalSeconds >= 2.5)
                    {
                        _lastClusterPeerRefreshUtc = now;
                        await RefreshClusterPeersCacheAsync(ct);
                    }
                }

                await RefreshHardwareOnceAsync(ct);
                await ProbeLlamaMetricsTpsAsync(ct);

                if (OfloConfigStore.IsClusterServer(cfgNow))
                {
                    var nodes = BuildClusterContributingNodes(cfgNow);
                    _store.SampleTick(nodes.Count > 0 ? AggregatePooledGpu(nodes, _latestGpu) : _latestGpu);
                }
                else
                {
                    _store.SampleTick(_latestGpu);
                }

                if (IsHostOrStandaloneRole())
                {
                    ReapStaleTrainingLockIfDead();

                    var engineMode = GetConfiguredEngineMode();
                    if (IsClusterOrchestratedInference())
                    {
                        // Rust InferenceOrchestratorActor owns llama-server + jstack-router in Cluster Mode.
                        Interlocked.Exchange(ref _consecutiveInferenceFailures, 0);
                        _livenessFailStreak = 0;
                    }
                    else if (!IsTrainingLocked())
                    {
                        Interlocked.Exchange(ref _loraDrainDoneForWindow, 0);
                        if (engineMode != "canary")
                        {
                            bool inferenceHealthy = _llamaLoading || await ProbeInferenceHealthAsync(engineMode, ct);
                            if (inferenceHealthy)
                            {
                                RecordHealthyInferenceProbe();
                                if (engineMode == "ollama" && _latestModels.Count == 0 && _latestGpu.Available && _latestGpu.VramTotalMb >= 20000 &&
                                    (DateTime.UtcNow - _lastPrewarmAttemptUtc).TotalSeconds >= 90)
                                {
                                    _ = Task.Run(() => PrewarmActiveModelAsync(ct), ct);
                                }
                                else if (!_llamaLoading && _latestModels.Count > 0 && _latestGpu.UtilizationPct < 5 &&
                                    (DateTime.UtcNow - _lastLivenessProbeUtc).TotalSeconds >= 60 &&
                                    GetSnapshot().ActiveSlots == 0)
                                {
                                    _ = Task.Run(() => CheckInferenceLivenessAsync(ct), ct);
                                }
                            }
                            else
                            {
                                _livenessFailStreak = 0;
                                int consecutiveFails = RecordFailedInferenceProbe();
                                if (consecutiveFails >= 2
                                    && Volatile.Read(ref _inferenceRecoveryInFlight) == 0
                                    && IsInferenceRecoveryBackoffElapsed(UtcNow()))
                                {
                                    Volatile.Write(
                                        ref _lastAutoRecoveryTask,
                                        Task.Run(() => TryAutoRecoverInferenceAsync(ct), ct));
                                }
                            }
                        }
                    }
                    else
                    {
                        Interlocked.Exchange(ref _consecutiveInferenceFailures, 0);
                        _livenessFailStreak = 0;
                        if (engineMode == "llama-server"
                            && !File.Exists(EffectiveStopFlagPath)
                            && !File.Exists(EffectivePauseForQueryPath)
                            && Interlocked.CompareExchange(ref _loraDrainDoneForWindow, 1, 0) == 0)
                        {
                            _ = Task.Run(() => InvokeSwitchEngineAsync("--drain-for-lora", ct), ct);
                        }
                    }
                }
            }
            catch (Exception ex)
            {
                RecordRecoveryError("HardwarePollLoopAsync", ex);
            }
            try { await Task.Delay(1000, ct); } catch { break; }
        }
    }

    public Task RefreshHardwareOnceAsync() => RefreshHardwareOnceAsync(CancellationToken.None);

    public async Task RefreshHardwareOnceAsync(CancellationToken ct)
    {
        bool onlineNow = false;
        bool loadingNow = false;
        List<OllamaModelInfo>? discoveredModels = null;

        // 1. Check jstack-router first (authoritative when running llama-server or cluster pipeline)
        try
        {
            using var routerCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            routerCts.CancelAfter(TimeSpan.FromMilliseconds(2000));
            using var routerResp = await _http.GetAsync("http://127.0.0.1:11434/router/status", routerCts.Token);
            if (routerResp.IsSuccessStatusCode)
            {
                onlineNow = true;
                var routerJson = await routerResp.Content.ReadAsStringAsync(routerCts.Token);
                string routerEngine = "";
                try
                {
                    using var doc = JsonDocument.Parse(routerJson);
                    if (doc.RootElement.TryGetProperty("engine", out var engEl) && engEl.ValueKind == JsonValueKind.String)
                        routerEngine = engEl.GetString() ?? "";
                }
                catch { }

                // Check llama-server (:11436) OR oflo-verifyd (:11441) directly for loaded model + loading state.
                // Never claim online when jstack-router is alive but both local GPU backends are dead.
                if (!string.Equals(routerEngine, "ollama", StringComparison.OrdinalIgnoreCase))
                {
                    bool engineAlive = false;
                    bool verifydActive = false;
                    if (string.Equals(routerEngine, "oflo-netcode-cluster", StringComparison.OrdinalIgnoreCase))
                    {
                        verifydActive = await TryProbeVerifydHealthAsync(ct);
                        if (verifydActive)
                        {
                            engineAlive = true;
                            loadingNow = false;
                        }
                    }
                    if (!engineAlive)
                    {
                        try
                        {
                            using var healthCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                            healthCts.CancelAfter(TimeSpan.FromMilliseconds(1500));
                            using var healthResp = await _http.GetAsync("http://127.0.0.1:11436/health", healthCts.Token);
                            int code = (int)healthResp.StatusCode;
                            if (healthResp.IsSuccessStatusCode)
                            {
                                engineAlive = true;
                                loadingNow = false;
                            }
                            else if (code == 503)
                            {
                                engineAlive = true;
                                loadingNow = true;
                            }
                        }
                        catch { }
                    }
                    if (!engineAlive)
                    {
                        verifydActive = await TryProbeVerifydHealthAsync(ct);
                        if (verifydActive)
                        {
                            engineAlive = true;
                            loadingNow = false;
                        }
                    }

                    onlineNow = engineAlive;
                    if (engineAlive && !loadingNow)
                    {
                        discoveredModels = verifydActive
                            ? BuildVerifydConfiguredModelList()
                            : await TryReadLlamaServerModelsAsync(ct);
                    }
                }
            }
        }
        catch { }

        // 2. Check Ollama /api/ps (standalone Ollama or router proxying Ollama)
        if (!onlineNow || discoveredModels == null)
        {
            try
            {
                using var psCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                psCts.CancelAfter(TimeSpan.FromMilliseconds(2000));
                using var psResp = await _http.GetAsync("http://127.0.0.1:11434/api/ps", psCts.Token);
                if (psResp.IsSuccessStatusCode)
                {
                    onlineNow = true;
                    var resp = await psResp.Content.ReadAsStringAsync(psCts.Token);
                    var parsed = ParseOllamaPs(resp);
                    if (parsed.Count > 0 || discoveredModels == null)
                        discoveredModels = parsed;
                }
            }
            catch { }
        }

        // 3. Fallback: probe llama-server :11436/health OR oflo-verifyd :11441/health directly
        if (!onlineNow)
        {
            if (await TryProbeVerifydHealthAsync(ct))
            {
                onlineNow = true;
                loadingNow = false;
                discoveredModels = BuildVerifydConfiguredModelList();
            }
        }
        if (!onlineNow)
        {
            try
            {
                using var llamaCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                llamaCts.CancelAfter(TimeSpan.FromMilliseconds(2000));
                using var llamaResp = await _http.GetAsync("http://127.0.0.1:11436/health", llamaCts.Token);
                int code = (int)llamaResp.StatusCode;
                if (llamaResp.IsSuccessStatusCode)
                {
                    onlineNow = true;
                    loadingNow = false;
                    discoveredModels = await TryReadLlamaServerModelsAsync(ct);
                }
                else if (code == 503)
                {
                    onlineNow = true;
                    loadingNow = true;
                }
            }
            catch { }
        }

        _llamaLoading = loadingNow;
        if (onlineNow)
        {
            _inferenceOnlineMissStreak = 0;
            _ollamaOnline = true;
            if (discoveredModels != null && discoveredModels.Count > 0)
                _latestModels = discoveredModels;
            else if (!loadingNow && discoveredModels != null && _latestModels.Count == 0)
                _latestModels = discoveredModels;
        }
        else if (IsClusterReconfiguringNow())
        {
            // Keep online state stable while Rust orchestrator restarts llama-server
            _inferenceOnlineMissStreak = 0;
        }
        else
        {
            _inferenceOnlineMissStreak++;
            if (_inferenceOnlineMissStreak >= 3)
            {
                _ollamaOnline = false;
                _latestModels = new();
            }
        }

        var queried = QueryNvidiaSmi();
        if (queried.Available)
        {
            _lastValidGpu = queried;
            _gpuMissStreak = 0;
            _latestGpu = queried;
        }
        else
        {
            _gpuMissStreak++;
            _latestGpu = (_lastValidGpu.Available && _gpuMissStreak <= 3) ? _lastValidGpu : queried;
        }
    }

    private async Task<bool> TryProbeVerifydHealthAsync(CancellationToken ct)
    {
        try
        {
            using var vCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            vCts.CancelAfter(TimeSpan.FromMilliseconds(1200));
            using var resp = await _http.GetAsync("http://127.0.0.1:11441/health", vCts.Token);
            if (!resp.IsSuccessStatusCode) return false;
            var json = await resp.Content.ReadAsStringAsync(vCts.Token);
            using var doc = JsonDocument.Parse(json);
            return doc.RootElement.TryGetProperty("available", out var av)
                && av.ValueKind == JsonValueKind.True;
        }
        catch
        {
            return false;
        }
    }

    private List<OllamaModelInfo> BuildVerifydConfiguredModelList()
    {
        string activeAlias = (OfloConfigStore?.Load()?.ActiveModel?.Tag ?? "").Trim();
        if (string.IsNullOrEmpty(activeAlias) && _latestModels.Count > 0)
            activeAlias = _latestModels[0].Name;
        if (string.IsNullOrEmpty(activeAlias))
            activeAlias = "local-speculative-model";
        return new List<OllamaModelInfo>
        {
            new OllamaModelInfo
            {
                Name = activeAlias,
                SizeVramMb = Math.Max(0L, _latestGpu.VramUsedMb),
                ContextLength = 32768
            }
        };
    }

    private async Task<List<OllamaModelInfo>?> TryReadLlamaServerModelsAsync(CancellationToken ct)
    {
        try
        {
            using var modelCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            modelCts.CancelAfter(TimeSpan.FromMilliseconds(1500));
            using var resp = await _http.GetAsync("http://127.0.0.1:11436/v1/models", modelCts.Token);
            if (!resp.IsSuccessStatusCode) return null;
            var json = await resp.Content.ReadAsStringAsync(modelCts.Token);
            using var doc = JsonDocument.Parse(json);
            if (doc.RootElement.TryGetProperty("data", out var data) && data.ValueKind == JsonValueKind.Array)
            {
                var list = new List<OllamaModelInfo>();
                foreach (var item in data.EnumerateArray())
                {
                    string id = item.TryGetProperty("id", out var idEl) && idEl.ValueKind == JsonValueKind.String
                        ? (idEl.GetString() ?? "").Trim()
                        : "";
                    if (string.IsNullOrEmpty(id)) continue;
                    string activeAlias = (OfloConfigStore?.Load()?.ActiveModel?.Tag ?? "").Trim();
                    string displayName = !string.IsNullOrEmpty(activeAlias) ? activeAlias : Path.GetFileNameWithoutExtension(id);
                    list.Add(new OllamaModelInfo
                    {
                        Name = displayName,
                        SizeVramMb = Math.Max(0L, _latestGpu.VramUsedMb),
                        ContextLength = 32768
                    });
                }
                return list;
            }
        }
        catch { }
        return null;
    }

    public static List<OllamaModelInfo> ParseOllamaPs(string json)
    {
        var list = new List<OllamaModelInfo>();
        try
        {
            using var doc = JsonDocument.Parse(json);
            if (doc.RootElement.TryGetProperty("models", out var models) && models.ValueKind == JsonValueKind.Array)
            {
                foreach (var m in models.EnumerateArray())
                {
                    var name = m.TryGetProperty("name", out var n) ? n.GetString() ?? "" : "";
                    long vramBytes = m.TryGetProperty("size_vram", out var sv) && sv.TryGetInt64(out var svVal) ? svVal : 0;
                    int ctx = m.TryGetProperty("context_length", out var cl) && cl.TryGetInt32(out var clVal) ? clVal : 0;
                    list.Add(new OllamaModelInfo { Name = name, SizeVramMb = vramBytes / (1024 * 1024), ContextLength = ctx });
                }
            }
        }
        catch { }
        return list;
    }

    private static class NvmlNative
    {
        private const int NVML_SUCCESS = 0;
        private const uint NVML_TEMPERATURE_GPU = 0;

        [StructLayout(LayoutKind.Sequential)]
        private struct NvmlUtilization
        {
            public uint Gpu;
            public uint Memory;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct NvmlMemory
        {
            public ulong Total;
            public ulong Free;
            public ulong Used;
        }

        [DllImport("nvml.dll", CallingConvention = CallingConvention.Cdecl)]
        private static extern int nvmlInit_v2();

        [DllImport("nvml.dll", CallingConvention = CallingConvention.Cdecl)]
        private static extern int nvmlDeviceGetHandleByIndex_v2(uint index, out IntPtr device);

        [DllImport("nvml.dll", CallingConvention = CallingConvention.Cdecl)]
        private static extern int nvmlDeviceGetName(IntPtr device, byte[] name, uint length);

        [DllImport("nvml.dll", CallingConvention = CallingConvention.Cdecl)]
        private static extern int nvmlDeviceGetUtilizationRates(IntPtr device, out NvmlUtilization utilization);

        [DllImport("nvml.dll", CallingConvention = CallingConvention.Cdecl)]
        private static extern int nvmlDeviceGetMemoryInfo(IntPtr device, out NvmlMemory memory);

        [DllImport("nvml.dll", CallingConvention = CallingConvention.Cdecl)]
        private static extern int nvmlDeviceGetTemperature(IntPtr device, uint sensorType, out uint temp);

        private static readonly object _initLock = new();
        private static int _state; // 0 = uninit, 1 = ready, -1 = unavailable
        private static IntPtr _device0;
        private static string _deviceName = "";

        private static bool EnsureInitialized()
        {
            int cur = Volatile.Read(ref _state);
            if (cur != 0) return cur == 1;
            lock (_initLock)
            {
                if (_state != 0) return _state == 1;
                try
                {
                    if (nvmlInit_v2() != NVML_SUCCESS || nvmlDeviceGetHandleByIndex_v2(0, out var dev) != NVML_SUCCESS || dev == IntPtr.Zero)
                    {
                        Volatile.Write(ref _state, -1);
                        return false;
                    }
                    _device0 = dev;
                    var nameBuf = new byte[128];
                    if (nvmlDeviceGetName(dev, nameBuf, (uint)nameBuf.Length) == NVML_SUCCESS)
                    {
                        int nul = Array.IndexOf(nameBuf, (byte)0);
                        _deviceName = Encoding.ASCII.GetString(nameBuf, 0, nul >= 0 ? nul : nameBuf.Length).Trim();
                    }
                    Volatile.Write(ref _state, 1);
                    return true;
                }
                catch
                {
                    Volatile.Write(ref _state, -1);
                    return false;
                }
            }
        }

        public static bool TryQueryGpu(out GpuInfo info)
        {
            info = new GpuInfo();
            if (!EnsureInitialized()) return false;
            try
            {
                if (nvmlDeviceGetMemoryInfo(_device0, out var mem) != NVML_SUCCESS || mem.Total == 0)
                    return false;
                int smiUtil = nvmlDeviceGetUtilizationRates(_device0, out var util) == NVML_SUCCESS
                    ? (int)util.Gpu
                    : 0;
                double tempC = nvmlDeviceGetTemperature(_device0, NVML_TEMPERATURE_GPU, out var temp) == NVML_SUCCESS
                    ? temp
                    : 0.0;
                int pdhUtil = WindowsGpuEngineMonitor.SampleMaxEngineUtilizationPct();
                int effectiveUtil = Math.Clamp(pdhUtil >= 0 ? Math.Max(smiUtil, pdhUtil) : smiUtil, 0, 100);
                info = new GpuInfo
                {
                    Available = true,
                    Name = _deviceName,
                    UtilizationPct = effectiveUtil,
                    VramUsedMb = (int)Math.Round(mem.Used / (1024.0 * 1024.0)),
                    VramTotalMb = (int)Math.Round(mem.Total / (1024.0 * 1024.0)),
                    TempC = Math.Round(tempC, 1)
                };
                return true;
            }
            catch
            {
                return false;
            }
        }
    }

    internal static GpuInfo QueryNvidiaSmi()
    {
        if (NvmlNative.TryQueryGpu(out var nvmlInfo))
            return nvmlInfo;

        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = "nvidia-smi",
                Arguments = "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits",
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            using var proc = Process.Start(psi);
            if (proc == null) return new GpuInfo();
            var stdoutTask = proc.StandardOutput.ReadToEndAsync();
            var stderrTask = proc.StandardError.ReadToEndAsync();
            if (!proc.WaitForExit(2500))
            {
                try { proc.Kill(entireProcessTree: true); } catch { try { proc.Kill(); } catch { } }
                return new GpuInfo();
            }
            var output = stdoutTask.Wait(500) ? stdoutTask.Result : "";
            try { stderrTask.Wait(200); } catch { }
            var line = output
                .Split(new[] { "\r\n", "\n" }, StringSplitOptions.RemoveEmptyEntries)
                .FirstOrDefault()?.Trim();
            if (string.IsNullOrWhiteSpace(line)) return new GpuInfo();
            var parts = line.Split(',');
            if (parts.Length < 5) return new GpuInfo();
            int smiUtil = double.TryParse(parts[1].Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out var u) ? (int)Math.Round(u) : 0;
            // On Windows WDDM Blackwell/RTX GPUs, nvidia-smi utilization.gpu can stall on the 3D ring (e.g. 6%)
            // while CUDA/Compute engines are running at 99-100%. Merge with Task Manager PDH GPU Engine counters.
            int pdhUtil = WindowsGpuEngineMonitor.SampleMaxEngineUtilizationPct();
            int effectiveUtil = Math.Clamp(pdhUtil >= 0 ? Math.Max(smiUtil, pdhUtil) : smiUtil, 0, 100);
            return new GpuInfo
            {
                Available = true,
                Name = parts[0].Trim(),
                UtilizationPct = effectiveUtil,
                VramUsedMb = double.TryParse(parts[2].Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out var vu) ? (int)Math.Round(vu) : 0,
                VramTotalMb = double.TryParse(parts[3].Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out var vt) ? (int)Math.Round(vt) : 0,
                TempC = double.TryParse(parts[4].Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out var t) ? Math.Round(t, 1) : 0.0
            };
        }
        catch
        {
            return new GpuInfo();
        }
    }

    private int _listenerRecoveryRunning;

    private void ScheduleListenerSelfHeal(TcpListener? brokenListener)
    {
        if (_cts.IsCancellationRequested) return;
        if (brokenListener != null)
        {
            Interlocked.CompareExchange(ref _listener, null, brokenListener);
            try { brokenListener.Stop(); } catch { }
        }
        if (Interlocked.CompareExchange(ref _listenerRecoveryRunning, 1, 0) == 0)
        {
            _ = Task.Run(async () =>
            {
                try
                {
                    await EnsureListenerBoundLoopAsync(_cts.Token).ConfigureAwait(false);
                }
                finally
                {
                    Interlocked.Exchange(ref _listenerRecoveryRunning, 0);
                }
            });
        }
    }

    private async Task AcceptLoopAsync(CancellationToken ct)
    {
        int consecutiveAcceptErrors = 0;
        while (!ct.IsCancellationRequested)
        {
            var listener = Volatile.Read(ref _listener);
            if (listener == null) break;

            bool permitAcquired = false;
            TcpClient? client = null;
            bool handedOff = false;
            try
            {
                await _clientConcurrencyGate.WaitAsync(ct).ConfigureAwait(false);
                permitAcquired = true;

                client = await listener.AcceptTcpClientAsync(ct).ConfigureAwait(false);
                if (ct.IsCancellationRequested)
                {
                    break;
                }
                consecutiveAcceptErrors = 0;

                try { client.NoDelay = true; } catch { }
                var accepted = client;
                handedOff = true;
                _ = Task.Run(async () =>
                {
                    try
                    {
                        await HandleClientAsync(accepted).ConfigureAwait(false);
                    }
                    finally
                    {
                        try { _clientConcurrencyGate.Release(); } catch (ObjectDisposedException) { }
                    }
                }, CancellationToken.None);
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                break;
            }
            catch (ObjectDisposedException)
            {
                if (!ct.IsCancellationRequested)
                    ScheduleListenerSelfHeal(listener);
                break;
            }
            catch (SocketException ex) when (ct.IsCancellationRequested || Volatile.Read(ref _listener) == null)
            {
                _ = ex;
                break;
            }
            catch (Exception ex)
            {
                RecordRecoveryErrorThrottled("AcceptLoopAsync", ex);
                if (Volatile.Read(ref _listener) == null || ct.IsCancellationRequested) break;
                if (++consecutiveAcceptErrors >= 5)
                {
                    // Self-heal broken TcpListener (e.g. post-sleep or NIC reset) by tearing down and rebinding.
                    ScheduleListenerSelfHeal(listener);
                    break;
                }
                try { await Task.Delay(Math.Min(1000, 100 * consecutiveAcceptErrors), ct); } catch { break; }
            }
            finally
            {
                if (!handedOff)
                {
                    if (client != null)
                    {
                        try { client.Dispose(); } catch { }
                    }
                    if (permitAcquired)
                    {
                        try { _clientConcurrencyGate.Release(); } catch (ObjectDisposedException) { }
                    }
                }
            }
        }
    }

    internal enum HttpReadOutcome
    {
        Ok,
        Empty,
        PayloadTooLarge,
        TimedOut
    }

    internal sealed record HttpReadResult(
        HttpReadOutcome Outcome,
        string Method,
        string Path,
        Dictionary<string, string> Headers,
        string Body);

    internal static bool IsLoopbackIp(IPAddress? ip)
    {
        if (ip == null) return false;
        if (ip.IsIPv4MappedToIPv6) ip = ip.MapToIPv4();
        return IPAddress.IsLoopback(ip);
    }

    internal static bool IsTrustedLanOrLoopback(IPAddress? ip)
        => Domain.LanAddressPolicy.IsTrustedLanOrLoopback(ip);

    private static string? ReadGatewayToken(string? stateDirOverride = null)
    {
        try
        {
            var baseDir = !string.IsNullOrWhiteSpace(stateDirOverride)
                ? stateDirOverride
                : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "local-aide", "state");
            var tokPath = Path.Combine(baseDir, "gateway-token.txt");
            if (!File.Exists(tokPath)) return null;
            var tok = File.ReadAllText(tokPath, Encoding.UTF8).Trim();
            return tok.Length >= 24 ? tok : null;
        }
        catch
        {
            return null;
        }
    }

    private string? ResolveExpectedHostToken()
    {
        if (PairingManager != null)
            return PairingManager.GetExpectedHostToken();

        if (OfloConfigStore != null)
        {
            string fromStore = (OfloConfigStore.LoadSecrets().HostAuthToken ?? "").Trim();
            if (fromStore.Length >= 24) return fromStore;
            return ReadGatewayToken(OfloConfigStore.StateDir);
        }

        return ReadGatewayToken();
    }

    internal static (bool Allowed, string HttpStatus, string ErrorJson) AuthorizeLoopbackOnly(IPAddress? remoteIp)
    {
        if (!IsLoopbackIp(remoteIp))
            return (false, "403 Forbidden", "{\"ok\":false,\"error\":\"loopback_only\"}");
        return (true, "200 OK", "");
    }

    internal static (bool Allowed, string HttpStatus, string ErrorJson) AuthorizeClusterProxyRequest(
        IPAddress? remoteIp,
        IReadOnlyDictionary<string, string> headers,
        string? expectedToken,
        bool allowEthernetDirectLinkLocal,
        bool peerOnPhysicalWiredNic)
    {
        if (!LanAddressPolicy.IsTrustedClusterLanOrLoopback(remoteIp, allowEthernetDirectLinkLocal, peerOnPhysicalWiredNic))
            return (false, "403 Forbidden", "{\"ok\":false,\"error\":\"cluster_lan_forbidden\"}");
        if (IsLoopbackIp(remoteIp))
            return (true, "200 OK", "");

        string? providedToken = null;
        if (headers.TryGetValue("Authorization", out var authHeader) &&
            authHeader.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase))
        {
            providedToken = authHeader["Bearer ".Length..].Trim();
        }
        else if (headers.TryGetValue("X-Local-Aide-Token", out var customToken))
        {
            providedToken = customToken.Trim();
        }

        bool hasExpectedToken = !string.IsNullOrWhiteSpace(expectedToken) && expectedToken.Length >= 24;
        if (!hasExpectedToken)
            return (false, "401 Unauthorized", "{\"ok\":false,\"error\":\"host_token_not_configured\"}");
        if (string.IsNullOrWhiteSpace(providedToken))
            return (false, "401 Unauthorized", "{\"ok\":false,\"error\":\"bearer_token_required\"}");
        if (!ConstantTimeEquals(providedToken, expectedToken!))
            return (false, "401 Unauthorized", "{\"ok\":false,\"error\":\"invalid_bearer_token\"}");

        return (true, "200 OK", "");
    }

    private static readonly string[] PassthroughRequestHeaders =
    {
        "Range",
        "If-Range",
        "If-None-Match",
        "X-Oflo-Sha256",
        "Accept"
    };

    private static readonly string[] PassthroughResponseHeaders =
    {
        "Content-Range",
        "Accept-Ranges",
        "X-Oflo-Sha256",
        "ETag",
        "Content-Disposition"
    };

    private static async Task WriteStreamJsonErrorAsync(Stream clientStream, string status, string json, CancellationToken ct)
    {
        var bodyBytes = Encoding.UTF8.GetBytes(json);
        var sb = new StringBuilder(160);
        sb.Append("HTTP/1.1 ").Append(status).Append("\r\n");
        sb.Append("Content-Type: application/json; charset=utf-8\r\n");
        sb.Append("Content-Length: ").Append(bodyBytes.Length).Append("\r\n");
        sb.Append("Connection: close\r\n\r\n");
        var headerBytes = Encoding.ASCII.GetBytes(sb.ToString());
        int totalLen = headerBytes.Length + bodyBytes.Length;
        byte[] pooled = ArrayPool<byte>.Shared.Rent(totalLen);
        try
        {
            Buffer.BlockCopy(headerBytes, 0, pooled, 0, headerBytes.Length);
            Buffer.BlockCopy(bodyBytes, 0, pooled, headerBytes.Length, bodyBytes.Length);
            await clientStream.WriteAsync(pooled.AsMemory(0, totalLen), ct).ConfigureAwait(false);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(pooled);
        }
    }

    private static bool TryGetHeaderValues(HttpResponseMessage resp, string name, out string joined)
    {
        if (resp.Headers.TryGetValues(name, out var hVals))
        {
            joined = string.Join(", ", hVals);
            return !string.IsNullOrWhiteSpace(joined);
        }
        if (resp.Content != null && resp.Content.Headers.TryGetValues(name, out var cVals))
        {
            joined = string.Join(", ", cVals);
            return !string.IsNullOrWhiteSpace(joined);
        }
        joined = "";
        return false;
    }

    /// <summary>
    /// True zero-buffer chunked/streaming reverse-proxy for <c>/oflo/cluster/*</c> -> <c>127.0.0.1:11438</c>.
    /// Uses <see cref="HttpCompletionOption.ResponseHeadersRead"/> and passes through HTTP <c>Range</c>,
    /// <c>Content-Range</c>, <c>Accept-Ranges</c>, <c>X-Oflo-Sha256</c>, and <c>Content-Length</c> headers
    /// so multi-GB GGUF/safetensors model relays stream in constant ~80 KB RAM.
    /// </summary>
    internal async Task ProxyClusterStreamAsync(
        Stream clientStream,
        string method,
        string pathWithQuery,
        string bodyPart,
        IReadOnlyDictionary<string, string> headers,
        CancellationToken ct)
    {
        string baseUrl = (ClusterDaemonBaseUrlOverride ?? "http://127.0.0.1:11438").TrimEnd('/');
        if (!Uri.TryCreate(baseUrl + pathWithQuery, UriKind.Absolute, out var targetUri)
            || !IPAddress.TryParse(targetUri.Host, out var targetIp)
            || !IsLoopbackIp(targetIp))
        {
            await WriteStreamJsonErrorAsync(clientStream, "502 Bad Gateway", "{\"ok\":false,\"error\":\"invalid_cluster_daemon_upstream\"}", ct).ConfigureAwait(false);
            return;
        }

        try
        {
            using var req = new HttpRequestMessage(new HttpMethod(method), targetUri);
            if (ResolveExpectedHostToken() is { Length: >= 24 } hostTok)
                req.Headers.TryAddWithoutValidation("Authorization", "Bearer " + hostTok);
            else if (headers.TryGetValue("Authorization", out var authVal) && !string.IsNullOrWhiteSpace(authVal))
                req.Headers.TryAddWithoutValidation("Authorization", authVal);

            foreach (string hdr in PassthroughRequestHeaders)
            {
                if (headers.TryGetValue(hdr, out var hv) && !string.IsNullOrWhiteSpace(hv))
                    req.Headers.TryAddWithoutValidation(hdr, hv);
            }

            if (!method.Equals("GET", StringComparison.OrdinalIgnoreCase)
                && !method.Equals("HEAD", StringComparison.OrdinalIgnoreCase))
            {
                string mediaType = "application/json";
                if (headers.TryGetValue("Content-Type", out var ctHeader) && !string.IsNullOrWhiteSpace(ctHeader))
                {
                    int semi = ctHeader.IndexOf(';');
                    mediaType = (semi > 0 ? ctHeader[..semi] : ctHeader).Trim();
                }
                req.Content = new StringContent(bodyPart ?? "", Encoding.UTF8, mediaType);
            }

            using var resp = await _clusterProxyHttp.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
            int code = (int)resp.StatusCode;
            string reason = string.IsNullOrWhiteSpace(resp.ReasonPhrase) ? "OK" : resp.ReasonPhrase;

            var sb = new StringBuilder(256);
            sb.Append("HTTP/1.1 ").Append(code).Append(' ').Append(reason).Append("\r\n");

            string contentType = resp.Content.Headers.ContentType?.ToString() ?? "";
            if (string.IsNullOrWhiteSpace(contentType))
            {
                contentType = code == 206 ? "application/octet-stream" : "application/json; charset=utf-8";
            }
            sb.Append("Content-Type: ").Append(contentType).Append("\r\n");

            foreach (string hdr in PassthroughResponseHeaders)
            {
                if (TryGetHeaderValues(resp, hdr, out var val))
                    sb.Append(hdr).Append(": ").Append(val).Append("\r\n");
            }

            long? contentLength = resp.Content.Headers.ContentLength;
            bool isHead = method.Equals("HEAD", StringComparison.OrdinalIgnoreCase);
            bool useChunked = !contentLength.HasValue && !isHead && code != 204 && code != 304;
            if (contentLength.HasValue)
            {
                sb.Append("Content-Length: ").Append(contentLength.Value).Append("\r\n");
            }
            else if (useChunked)
            {
                sb.Append("Transfer-Encoding: chunked\r\n");
            }
            sb.Append("Connection: close\r\n\r\n");

            byte[] headerBytes = Encoding.ASCII.GetBytes(sb.ToString());
            await clientStream.WriteAsync(headerBytes, ct).ConfigureAwait(false);

            if (isHead || code == 204 || code == 304)
            {
                await clientStream.FlushAsync(ct).ConfigureAwait(false);
                return;
            }

            await using var upstreamStream = await resp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
            byte[] buffer = ArrayPool<byte>.Shared.Rent(81920);
            try
            {
                if (useChunked)
                {
                    while (true)
                    {
                        int read = await upstreamStream.ReadAsync(buffer.AsMemory(0, buffer.Length), ct).ConfigureAwait(false);
                        if (read <= 0) break;
                        byte[] sizeLine = Encoding.ASCII.GetBytes(read.ToString("X") + "\r\n");
                        await clientStream.WriteAsync(sizeLine, ct).ConfigureAwait(false);
                        await clientStream.WriteAsync(buffer.AsMemory(0, read), ct).ConfigureAwait(false);
                        await clientStream.WriteAsync(ChunkedCrlf, ct).ConfigureAwait(false);
                    }
                    await clientStream.WriteAsync(ChunkedFinal, ct).ConfigureAwait(false);
                }
                else
                {
                    while (true)
                    {
                        int read = await upstreamStream.ReadAsync(buffer.AsMemory(0, buffer.Length), ct).ConfigureAwait(false);
                        if (read <= 0) break;
                        await clientStream.WriteAsync(buffer.AsMemory(0, read), ct).ConfigureAwait(false);
                    }
                }
            }
            finally
            {
                ArrayPool<byte>.Shared.Return(buffer);
            }
            await clientStream.FlushAsync(ct).ConfigureAwait(false);
        }
        catch (TaskCanceledException) when (!ct.IsCancellationRequested)
        {
            await WriteStreamJsonErrorAsync(clientStream, "504 Gateway Timeout", "{\"ok\":false,\"error\":\"cluster_daemon_timeout\"}", CancellationToken.None).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            string errJson = JsonSerializer.Serialize(new
            {
                ok = false,
                error = "cluster_daemon_unavailable",
                detail = ex.Message,
                upstream = baseUrl
            });
            await WriteStreamJsonErrorAsync(clientStream, "503 Service Unavailable", errJson, CancellationToken.None).ConfigureAwait(false);
        }
    }

    private async Task<(string HttpStatus, string JsonBody)> ProxyClusterRequestAsync(
        string method,
        string pathWithQuery,
        string bodyPart,
        IReadOnlyDictionary<string, string> headers,
        CancellationToken ct)
    {
        using var ms = new MemoryStream();
        await ProxyClusterStreamAsync(ms, method, pathWithQuery, bodyPart, headers, ct).ConfigureAwait(false);
        string raw = Encoding.UTF8.GetString(ms.ToArray());
        int split = raw.IndexOf("\r\n\r\n", StringComparison.Ordinal);
        if (split < 0) return ("502 Bad Gateway", "{\"ok\":false,\"error\":\"malformed_proxy_response\"}");
        string head = raw[..split];
        string body = raw[(split + 4)..];
        int firstCrlf = head.IndexOf("\r\n", StringComparison.Ordinal);
        string statusLine = firstCrlf > 0 ? head[..firstCrlf] : head;
        string status = statusLine.StartsWith("HTTP/1.1 ", StringComparison.OrdinalIgnoreCase)
            ? statusLine["HTTP/1.1 ".Length..].Trim()
            : "200 OK";
        return (status, string.IsNullOrWhiteSpace(body) ? "{\"ok\":true}" : body);
    }

    internal static (bool Allowed, string HttpStatus, string ErrorJson) AuthorizeStrictOfloRequest(
        IPAddress? remoteIp,
        IReadOnlyDictionary<string, string> headers,
        string? expectedToken,
        bool allowEthernetDirectLinkLocal = false,
        bool peerOnPhysicalWiredNic = false)
    {
        bool lanAllowed = allowEthernetDirectLinkLocal
            ? LanAddressPolicy.IsTrustedClusterLanOrLoopback(remoteIp, allowEthernetDirectLinkLocal: true, peerOnPhysicalWiredNic: peerOnPhysicalWiredNic)
            : IsTrustedLanOrLoopback(remoteIp);
        if (!lanAllowed)
            return (false, "403 Forbidden", "{\"ok\":false,\"error\":\"forbidden\"}");
        if (IsLoopbackIp(remoteIp))
            return (true, "200 OK", "");

        string? providedToken = null;
        if (headers.TryGetValue("Authorization", out var authHeader) &&
            authHeader.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase))
        {
            providedToken = authHeader["Bearer ".Length..].Trim();
        }
        else if (headers.TryGetValue("X-Local-Aide-Token", out var customToken))
        {
            providedToken = customToken.Trim();
        }

        bool hasExpectedToken = !string.IsNullOrWhiteSpace(expectedToken) && expectedToken.Length >= 24;
        if (!hasExpectedToken)
            return (false, "401 Unauthorized", "{\"ok\":false,\"error\":\"host_token_not_configured\"}");
        if (string.IsNullOrWhiteSpace(providedToken))
            return (false, "401 Unauthorized", "{\"ok\":false,\"error\":\"bearer_token_required\"}");
        if (!ConstantTimeEquals(providedToken, expectedToken!))
            return (false, "401 Unauthorized", "{\"ok\":false,\"error\":\"invalid_bearer_token\"}");

        return (true, "200 OK", "");
    }

    internal OfloHostInfo BuildOfloHostInfo()
    {
        var cfg = OfloConfigStore?.Load();
        bool ethOnly = OfloConfigStore.IsEthernetOnlyMode(cfg);
        bool allowLl = OfloConfigStore.AllowsWiredLinkLocal(cfg);
        string[] lanIps = LanAddressPolicy.GetDiscoveryInterfaces(ethOnly, allowLl)
            .Select(x => x.Address.ToString())
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .ToArray();
        string activeModel = !string.IsNullOrWhiteSpace(cfg?.ActiveModel.Tag)
            ? cfg!.ActiveModel.Tag
            : (_latestModels.FirstOrDefault()?.Name ?? "");
        int slots = cfg != null ? Math.Clamp(cfg.Slots.ResolvedCount, 1, 8) : 5;

        return new OfloHostInfo(
            App: "Oflo",
            HostName: string.IsNullOrWhiteSpace(cfg?.MachineName) ? Environment.MachineName : cfg!.MachineName,
            Role: cfg?.Role ?? OfloRole.Host,
            LanIps: lanIps,
            RouterPort: 11434,
            MonitorPort: BoundPort,
            GpuName: _latestGpu.Available ? _latestGpu.Name : "Unavailable",
            VramTotalMb: _latestGpu.VramTotalMb,
            ActiveModel: activeModel,
            Slots: slots,
            PairingOpen: PairingManager?.IsPairingOpen ?? false,
            ConfigVersion: cfg?.ConfigVersion ?? 0,
            AppVersion: AutoUpdateService?.CurrentVersion ?? AutoUpdateService.ResolveCurrentAssemblyVersion());
    }

    private (bool AllowDirectLinkLocal, bool PeerOnPhysicalWiredNic) ResolveClusterDirectEthernetContext(IPAddress? remoteIp)
    {
        var cfg = OfloConfigStore?.Load();
        bool allowDirect = OfloConfigStore.AllowsWiredLinkLocal(cfg);
        bool wired = !LanAddressPolicy.IsApipaLinkLocal(remoteIp)
            || (PhysicalWiredNicCheckOverride != null
                ? PhysicalWiredNicCheckOverride(remoteIp)
                : LanAddressPolicy.HasLocalPhysicalWiredLinkLocalNic());
        return (allowDirect, wired);
    }

    private (string HttpStatus, string JsonBody, Dictionary<string, string>? ExtraHeaders) HandlePairClaimBody(
        IPAddress? remoteIp,
        string body,
        bool allowEthernetDirectLinkLocal = false,
        bool peerOnPhysicalWiredNic = true)
    {
        if (PairingManager == null)
            return ("503 Service Unavailable", "{\"ok\":false,\"error\":\"pairing_unavailable\"}", null);

        PairClaimRequest? reqObj = null;
        try
        {
            if (!string.IsNullOrWhiteSpace(body))
                reqObj = JsonSerializer.Deserialize<PairClaimRequest>(body, _jsonOpts);
        }
        catch
        {
            return ("400 Bad Request", "{\"ok\":false,\"error\":\"invalid_pair_claim_json\"}", null);
        }

        var claim = PairingManager.ClaimPin(
            remoteIp,
            reqObj?.Pin,
            reqObj?.ClientName,
            routerPort: 11434,
            monitorPort: BoundPort,
            allowEthernetDirectLinkLocal: allowEthernetDirectLinkLocal,
            peerOnPhysicalWiredNic: peerOnPhysicalWiredNic);

        if (claim.Outcome == PairClaimOutcome.Success && claim.Response != null)
        {
            return ("200 OK", JsonSerializer.Serialize(claim.Response), null);
        }

        Dictionary<string, string>? extra = null;
        if (claim.RetryAfterSeconds.HasValue)
        {
            extra = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
            {
                ["Retry-After"] = claim.RetryAfterSeconds.Value.ToString(CultureInfo.InvariantCulture)
            };
        }
        string errJson = JsonSerializer.Serialize(new
        {
            ok = false,
            error = claim.Error,
            outcome = claim.Outcome.ToString(),
            retryAfterSeconds = claim.RetryAfterSeconds
        });
        return (claim.HttpStatusText, errJson, extra);
    }

    internal async Task<(string HttpStatus, string JsonBody)> HandleStrictOfloRouteAsync(
        string method,
        string cleanPath,
        string bodyPart,
        CancellationToken ct,
        string rawQuery = "")
    {
        if (method.Equals("GET", StringComparison.OrdinalIgnoreCase) && cleanPath == "/oflo/config")
        {
            if (OfloConfigStore == null)
                return ("503 Service Unavailable", "{\"ok\":false,\"error\":\"config_store_unavailable\"}");
            return ("200 OK", JsonSerializer.Serialize(OfloConfigStore.Load()));
        }

        if (method.Equals("GET", StringComparison.OrdinalIgnoreCase) && cleanPath == "/oflo/models")
        {
            var catalog = OllamaCatalog ?? (OfloConfigStore != null ? new OllamaCatalogService(OfloConfigStore) : null);
            if (catalog == null)
                return ("503 Service Unavailable", "{\"ok\":false,\"error\":\"ollama_catalog_unavailable\"}");
            bool forceRefresh = rawQuery.Contains("refresh=1", StringComparison.OrdinalIgnoreCase)
                || rawQuery.Contains("refresh=true", StringComparison.OrdinalIgnoreCase);
            var cfg = OfloConfigStore?.Load();
            long vramMb = ResolveEffectiveContributingVramMb(cfg);
            var models = catalog.ScanInstalledModels(vramMb, modelsDirOverride: null, forceRefresh: forceRefresh).ToList();
            string activeTag = cfg?.ActiveModel.Tag ?? "";
            return ("200 OK", JsonSerializer.Serialize(new OfloModelsResponse(models, activeTag, vramMb)));
        }

        if (method.Equals("POST", StringComparison.OrdinalIgnoreCase) && cleanPath == "/oflo/models/pull")
        {
            var catalog = OllamaCatalog;
            if (catalog == null)
                return ("503 Service Unavailable", "{\"ok\":false,\"error\":\"ollama_catalog_unavailable\"}");

            OfloModelPullRequest? pullReq = null;
            try { pullReq = JsonSerializer.Deserialize<OfloModelPullRequest>(bodyPart, _jsonOpts); }
            catch { }
            if (pullReq == null || string.IsNullOrWhiteSpace(pullReq.Tag))
                return ("400 Bad Request", "{\"ok\":false,\"error\":\"model_tag_required\"}");

            bool started = catalog.TryStartPullModel(pullReq.Tag, out var pullErr);
            var pullState = catalog.GetPullState();
            if (!started)
            {
                string st = pullErr.StartsWith("Already pulling", StringComparison.OrdinalIgnoreCase)
                    ? "409 Conflict"
                    : "400 Bad Request";
                return (st, JsonSerializer.Serialize(new OfloModelPullStartResponse(false, pullReq.Tag, pullErr, pullState)));
            }
            return ("200 OK", JsonSerializer.Serialize(new OfloModelPullStartResponse(true, pullReq.Tag, $"Started pull for {pullReq.Tag}.", pullState)));
        }

        if (method.Equals("GET", StringComparison.OrdinalIgnoreCase) && cleanPath == "/oflo/models/pull-status")
        {
            var state = OllamaCatalog?.GetPullState()
                ?? new ModelPullState(false, "", "Idle", null, null, UtcNow());
            return ("200 OK", JsonSerializer.Serialize(state));
        }

        if (method.Equals("POST", StringComparison.OrdinalIgnoreCase) && cleanPath == "/oflo/models/delete")
        {
            var catalog = OllamaCatalog ?? (OfloConfigStore != null ? new OllamaCatalogService(OfloConfigStore) : null);
            if (catalog == null)
                return ("503 Service Unavailable", "{\"ok\":false,\"error\":\"ollama_catalog_unavailable\"}");

            OfloModelPullRequest? delReq = null;
            try { delReq = JsonSerializer.Deserialize<OfloModelPullRequest>(bodyPart, _jsonOpts); }
            catch { }
            if (delReq == null || string.IsNullOrWhiteSpace(delReq.Tag))
                return ("400 Bad Request", "{\"ok\":false,\"error\":\"model_tag_required\"}");

            bool ok = catalog.DeleteModel(delReq.Tag, out var delMsg);
            string status = ok ? "200 OK" : (delMsg.Contains("not found", StringComparison.OrdinalIgnoreCase) ? "404 Not Found" : "409 Conflict");
            return (status, JsonSerializer.Serialize(new { ok, tag = delReq.Tag, message = delMsg }));
        }

        if (method.Equals("POST", StringComparison.OrdinalIgnoreCase) && cleanPath == "/oflo/model")
        {
            if (EngineOrchestrator == null)
                return ("503 Service Unavailable", "{\"ok\":false,\"error\":\"engine_orchestrator_unavailable\"}");

            OfloApplyModelRequest? modelReq = null;
            try { modelReq = JsonSerializer.Deserialize<OfloApplyModelRequest>(bodyPart, _jsonOpts); }
            catch { }
            if (modelReq == null || string.IsNullOrWhiteSpace(modelReq.Tag))
                return ("400 Bad Request", "{\"ok\":false,\"error\":\"model_tag_required\"}");

            var res = await EngineOrchestrator.ApplyModelAndSlotsAsync(
                modelTag: modelReq.Tag,
                slotMode: modelReq.SlotMode,
                manualSlots: modelReq.ManualSlots,
                kvCacheType: modelReq.KvCacheType,
                allowOllamaFallback: modelReq.AllowOllamaFallback,
                restartEngine: modelReq.RestartEngine,
                ct: ct,
                contextMode: modelReq.ContextMode,
                manualContextTokens: modelReq.ManualContextTokens);

            string st = res.Ok
                ? "200 OK"
                : (string.Equals(res.ErrorDetail, "model_not_found", StringComparison.OrdinalIgnoreCase)
                    ? "404 Not Found"
                    : "500 Internal Server Error");
            return (st, JsonSerializer.Serialize(res));
        }

        if (method.Equals("POST", StringComparison.OrdinalIgnoreCase) && cleanPath == "/oflo/slots")
        {
            if (EngineOrchestrator == null)
                return ("503 Service Unavailable", "{\"ok\":false,\"error\":\"engine_orchestrator_unavailable\"}");

            OfloApplySlotsRequest? slotsReq = null;
            try { slotsReq = JsonSerializer.Deserialize<OfloApplySlotsRequest>(bodyPart, _jsonOpts); }
            catch { }
            if (slotsReq == null)
                return ("400 Bad Request", "{\"ok\":false,\"error\":\"invalid_slots_request\"}");

            var res = await EngineOrchestrator.ApplyModelAndSlotsAsync(
                modelTag: null,
                slotMode: slotsReq.Mode,
                manualSlots: slotsReq.ManualCount,
                kvCacheType: slotsReq.KvCacheType,
                allowOllamaFallback: true,
                restartEngine: slotsReq.RestartEngine,
                ct: ct,
                contextMode: slotsReq.ContextMode,
                manualContextTokens: slotsReq.ManualContextTokens);

            return (res.Ok ? "200 OK" : "500 Internal Server Error", JsonSerializer.Serialize(res));
        }

        if (method.Equals("GET", StringComparison.OrdinalIgnoreCase) && cleanPath == "/oflo/routing")
        {
            if (OfloConfigStore == null)
                return ("503 Service Unavailable", "{\"ok\":false,\"error\":\"config_store_unavailable\"}");
            var routing = OfloConfigStore.Load().Routing ?? new RoutingPolicyConfig();
            return ("200 OK", JsonSerializer.Serialize(routing));
        }

        if (method.Equals("POST", StringComparison.OrdinalIgnoreCase) && cleanPath == "/oflo/routing")
        {
            if (OfloConfigStore == null)
                return ("503 Service Unavailable", "{\"ok\":false,\"error\":\"config_store_unavailable\"}");
            if (string.IsNullOrWhiteSpace(bodyPart))
                return ("400 Bad Request", "{\"ok\":false,\"error\":\"invalid_routing_config\"}");

            try
            {
                using var doc = JsonDocument.Parse(bodyPart);
                if (doc.RootElement.ValueKind != JsonValueKind.Object)
                    return ("400 Bad Request", "{\"ok\":false,\"error\":\"invalid_routing_config\"}");

                var root = doc.RootElement;
                var currentCfg = OfloConfigStore.Load();
                var curRouting = currentCfg.Routing ?? new RoutingPolicyConfig();

                string nextMode = curRouting.Mode;
                bool nextAutoEscalate = curRouting.AutoEscalateOnFailure;
                int nextMaxRetries = curRouting.MaxLocalRetries;
                bool nextZeroLlm = curRouting.ZeroLlmAlwaysOn;

                foreach (var prop in root.EnumerateObject())
                {
                    if (prop.Name.Equals("mode", StringComparison.OrdinalIgnoreCase))
                    {
                        if (prop.Value.ValueKind != JsonValueKind.String
                            || !RoutingPolicyConfig.TryParseMode(prop.Value.GetString(), out string normMode))
                        {
                            return ("400 Bad Request", "{\"ok\":false,\"error\":\"invalid_routing_mode\"}");
                        }
                        nextMode = normMode;
                    }
                    else if (prop.Name.Equals("autoEscalateOnFailure", StringComparison.OrdinalIgnoreCase))
                    {
                        if (prop.Value.ValueKind is JsonValueKind.True or JsonValueKind.False)
                            nextAutoEscalate = prop.Value.GetBoolean();
                    }
                    else if (prop.Name.Equals("maxLocalRetries", StringComparison.OrdinalIgnoreCase))
                    {
                        if (prop.Value.ValueKind == JsonValueKind.Number && prop.Value.TryGetInt32(out int mr))
                            nextMaxRetries = Math.Clamp(mr, 0, 5);
                    }
                    else if (prop.Name.Equals("zeroLlmAlwaysOn", StringComparison.OrdinalIgnoreCase))
                    {
                        if (prop.Value.ValueKind is JsonValueKind.True or JsonValueKind.False)
                            nextZeroLlm = prop.Value.GetBoolean();
                    }
                }

                var updatedRouting = new RoutingPolicyConfig
                {
                    Mode = nextMode,
                    AutoEscalateOnFailure = nextAutoEscalate,
                    MaxLocalRetries = nextMaxRetries,
                    ZeroLlmAlwaysOn = nextZeroLlm
                };
                var (savedCfg, changed) = OfloConfigStore.SaveConfig(
                    currentCfg with { Routing = updatedRouting },
                    projectCompatFiles: true);
                string msg = changed
                    ? $"Routing policy updated ({savedCfg.Routing.Mode})."
                    : $"Routing policy unchanged ({savedCfg.Routing.Mode}).";
                return ("200 OK", JsonSerializer.Serialize(
                    new OfloRoutingConfigResponse(true, msg, savedCfg.Routing, savedCfg)));
            }
            catch (JsonException)
            {
                return ("400 Bad Request", "{\"ok\":false,\"error\":\"invalid_routing_config\"}");
            }
        }

        if (method.Equals("GET", StringComparison.OrdinalIgnoreCase) && cleanPath == "/oflo/training/advisor")
        {
            if (TrainingAdvisorOverride == null)
                return ("501 Not Implemented", "{\"ok\":false,\"error\":\"training_advisor_not_configured\"}");
            var cfg = OfloConfigStore?.Load() ?? OfloConfig.Default;
            var rec = TrainingAdvisorOverride(cfg);
            return ("200 OK", JsonSerializer.Serialize(rec));
        }

        if (method.Equals("POST", StringComparison.OrdinalIgnoreCase) && cleanPath == "/oflo/training/config")
        {
            TrainingSelectionConfig? trReq = null;
            try { trReq = JsonSerializer.Deserialize<TrainingSelectionConfig>(bodyPart, _jsonOpts); }
            catch { }
            if (trReq == null)
                return ("400 Bad Request", "{\"ok\":false,\"error\":\"invalid_training_config\"}");

            if (TrainingApplyOverride != null)
            {
                var (ok, message, updatedCfg) = TrainingApplyOverride(trReq);
                return (ok ? "200 OK" : "400 Bad Request",
                    JsonSerializer.Serialize(new OfloTrainingConfigResponse(ok, message, updatedCfg)));
            }

            if (OfloConfigStore == null)
                return ("503 Service Unavailable", "{\"ok\":false,\"error\":\"config_store_unavailable\"}");

            var currentCfg = OfloConfigStore.Load();
            var savedCfg = OfloConfigStore.Save(currentCfg with { Training = trReq }, projectCompatFiles: true);
            return ("200 OK", JsonSerializer.Serialize(new OfloTrainingConfigResponse(true, "Training configuration saved.", savedCfg)));
        }

        if (method.Equals("POST", StringComparison.OrdinalIgnoreCase) && cleanPath == "/oflo/cluster/training/config")
        {
            ClusterTrainingConfigDto? ctrReq = null;
            try { ctrReq = JsonSerializer.Deserialize<ClusterTrainingConfigDto>(bodyPart, _jsonOpts); }
            catch { }
            if (ctrReq == null)
                return ("400 Bad Request", "{\"ok\":false,\"error\":\"invalid_cluster_training_config\"}");

            if (OfloConfigStore == null)
                return ("503 Service Unavailable", "{\"ok\":false,\"error\":\"config_store_unavailable\"}");

            var currentCfg = OfloConfigStore.Load();
            var updatedCluster = (currentCfg.Cluster ?? ClusterConfigDto.Default) with { Training = ctrReq };
            var (savedCfg, _) = OfloConfigStore.SaveConfig(currentCfg with { Cluster = updatedCluster }, projectCompatFiles: true);

            // Best-effort push updated cluster config to local Rust :11438 daemon when running
            if (_enableBackgroundServices
                || !string.Equals(ClusterDaemonBaseUrlOverride, "http://127.0.0.1:11438", StringComparison.OrdinalIgnoreCase))
            {
                try
                {
                    string baseUrl = (ClusterDaemonBaseUrlOverride ?? "http://127.0.0.1:11438").TrimEnd('/');
                    string? hostToken = ResolveExpectedHostToken();
                    if (string.IsNullOrWhiteSpace(hostToken))
                        hostToken = OfloConfigStore.EnsureHostAuthToken();
                    using var pushCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                    pushCts.CancelAfter(TimeSpan.FromSeconds(2));
                    using var pushReq = new HttpRequestMessage(HttpMethod.Post, $"{baseUrl}/oflo/cluster/config")
                    {
                        Content = new StringContent(JsonSerializer.Serialize(savedCfg.Cluster), Encoding.UTF8, "application/json")
                    };
                    if (!string.IsNullOrWhiteSpace(hostToken))
                        pushReq.Headers.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", hostToken.Trim());
                    using var _ = await _http.SendAsync(pushReq, pushCts.Token).ConfigureAwait(false);
                }
                catch { }
            }

            return ("200 OK", JsonSerializer.Serialize(new OfloTrainingConfigResponse(true, "Cluster training configuration saved.", savedCfg)));
        }

        if (method.Equals("GET", StringComparison.OrdinalIgnoreCase) && cleanPath == "/oflo/update/status")
        {
            var upd = AutoUpdateService;
            var status = new OfloUpdateStatusResponse(
                Ok: true,
                AppVersion: upd?.CurrentVersion ?? AutoUpdateService.ResolveCurrentAssemblyVersion(),
                ExeSha256: upd?.RunningExeSha256 ?? "",
                Updating: upd?.IsUpdating ?? false,
                Deferred: upd?.IsBusyDeferring ?? false,
                AutoUpdateEnabled: upd?.IsAutoUpdateEnabled ?? true,
                LastStatus: upd?.LastStatusMessage ?? "",
                LastCheckedUtc: upd?.LastCheckedUtc,
                SupportsLanPush: upd != null);
            return ("200 OK", JsonSerializer.Serialize(status));
        }

        if (method.Equals("POST", StringComparison.OrdinalIgnoreCase) && cleanPath == "/oflo/update/trigger")
        {
            var upd = AutoUpdateService;
            if (upd == null)
                return ("503 Service Unavailable", JsonSerializer.Serialize(new OfloUpdateApplyResponse(false, false, Message: "Auto-update service is unavailable on this Server PC.", Error: "auto_update_unavailable")));

            bool force = true;
            if (!string.IsNullOrWhiteSpace(bodyPart))
            {
                try
                {
                    using var doc = JsonDocument.Parse(bodyPart);
                    if (doc.RootElement.ValueKind == JsonValueKind.Object
                        && doc.RootElement.TryGetProperty("force", out var fEl)
                        && (fEl.ValueKind == JsonValueKind.True || fEl.ValueKind == JsonValueKind.False))
                    {
                        force = fEl.GetBoolean();
                    }
                }
                catch { }
            }

            var res = await upd.CheckAndApplyUpdateAsync(forceManual: force, ct: ct, delayShutdownForHttpReply: true).ConfigureAwait(false);
            var dto = new OfloUpdateApplyResponse(
                Ok: res.Ok,
                RestartInitiated: res.RestartInitiated,
                Deferred: res.Deferred,
                TargetVersion: res.TargetVersion,
                Message: res.Message,
                Error: res.Ok ? "" : res.Message);
            return (res.Ok ? "200 OK" : "500 Internal Server Error", JsonSerializer.Serialize(dto));
        }

        return ("404 Not Found", "{\"ok\":false,\"error\":\"not found\"}");
    }

    private static bool ConstantTimeEquals(string a, string b)
    {
        var aBytes = Encoding.UTF8.GetBytes(a);
        var bBytes = Encoding.UTF8.GetBytes(b);
        return aBytes.Length == bBytes.Length && CryptographicOperations.FixedTimeEquals(aBytes, bBytes);
    }

    internal static (bool Allowed, string HttpStatus, string ErrorJson) AuthorizeMutatingRequest(
        IPAddress? remoteIp,
        IReadOnlyDictionary<string, string> headers,
        string? expectedToken,
        bool requireLanToken,
        bool allowEthernetDirectLinkLocal = true,
        bool peerOnPhysicalWiredNic = true)
    {
        if (!LanAddressPolicy.IsTrustedClusterLanOrLoopback(remoteIp, allowEthernetDirectLinkLocal, peerOnPhysicalWiredNic))
            return (false, "403 Forbidden", "{\"error\":\"forbidden\"}");

        if (IsLoopbackIp(remoteIp))
            return (true, "200 OK", "");

        string? providedToken = null;
        if (headers.TryGetValue("Authorization", out var authHeader) &&
            authHeader.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase))
        {
            providedToken = authHeader["Bearer ".Length..].Trim();
        }
        else if (headers.TryGetValue("X-Local-Aide-Token", out var customToken))
        {
            providedToken = customToken.Trim();
        }

        bool hasExpectedToken = !string.IsNullOrWhiteSpace(expectedToken) && expectedToken.Length >= 24;
        if (!string.IsNullOrEmpty(providedToken))
        {
            if (hasExpectedToken && !ConstantTimeEquals(providedToken, expectedToken!))
                return (false, "401 Unauthorized", "{\"error\":\"unauthorized\"}");
            return (true, "200 OK", "");
        }

        if (requireLanToken && hasExpectedToken)
            return (false, "401 Unauthorized", "{\"error\":\"token required\"}");

        return (true, "200 OK", "");
    }

    internal static (bool Allowed, string HttpStatus, string ErrorJson) AuthorizeServerModeMutation(
        IPAddress? remoteIp,
        IReadOnlyDictionary<string, string> headers,
        string? expectedToken,
        bool allowEthernetDirectLinkLocal = true,
        bool peerOnPhysicalWiredNic = true)
    {
        if (!LanAddressPolicy.IsTrustedClusterLanOrLoopback(remoteIp, allowEthernetDirectLinkLocal, peerOnPhysicalWiredNic))
            return (false, "403 Forbidden", "{\"error\":\"forbidden\"}");
        if (IsLoopbackIp(remoteIp))
            return (true, "200 OK", "");
        bool hasExpectedToken = !string.IsNullOrWhiteSpace(expectedToken) && expectedToken.Length >= 24;
        if (!hasExpectedToken)
            return (false, "401 Unauthorized", "{\"error\":\"lan token required for remote server-mode\"}");
        return AuthorizeMutatingRequest(remoteIp, headers, expectedToken, requireLanToken: true, allowEthernetDirectLinkLocal, peerOnPhysicalWiredNic);
    }

    internal (string HttpStatus, string JsonBody) HandleTrainLossHistoryReset()
    {
        lock (_trainLock)
        {
            var snap = _lossHistory.Reset();
            var statusPath = EffectiveTrainingStatusPath;
            try
            {
                if (AtomicFileStore.TryReadTextWithRecovery(statusPath, AtomicFileStore.IsValidJson, out string? raw, out _, out _)
                    && !string.IsNullOrWhiteSpace(raw))
                {
                    var node = System.Text.Json.Nodes.JsonNode.Parse(raw) as System.Text.Json.Nodes.JsonObject;
                    if (node != null)
                    {
                        var st = (node["state"]?.GetValue<string>() ?? "idle").Trim().ToLowerInvariant();
                        if (st != "running" && st != "evaluating")
                        {
                            node["lossHistory"] = new System.Text.Json.Nodes.JsonArray();
                            node["evalLossHistory"] = new System.Text.Json.Nodes.JsonArray();
                            node["testingLossHistory"] = new System.Text.Json.Nodes.JsonArray();
                            node["testingLossStepIndices"] = new System.Text.Json.Nodes.JsonArray();
                            node["lossStepIndices"] = new System.Text.Json.Nodes.JsonArray();
                            node["fitTimeline"] = new System.Text.Json.Nodes.JsonArray();
                            node["loss"] = null;
                            node["startLoss"] = null;
                            node["bestLoss"] = null;
                            node["evalLoss"] = null;
                            node["updatedUtc"] = snap.ResetUtc;
                            AtomicFileStore.WriteTextAtomic(statusPath, node.ToJsonString(IndentedJsonOpts), AtomicFileStore.IsValidJson);
                        }
                    }
                }
            }
            catch (Exception ex)
            {
                RecordRecoveryErrorThrottled("HandleTrainLossHistoryReset", ex);
            }

            return ("200 OK", JsonSerializer.Serialize(new { ok = true, resetUtc = snap.ResetUtc }));
        }
    }

    internal async Task<(string HttpStatus, string JsonBody)> HandleServerModeActionBodyAsync(string body, CancellationToken ct)
    {
        ServerModeActionRequest? reqObj = null;
        try
        {
            reqObj = JsonSerializer.Deserialize<ServerModeActionRequest>(body, _jsonOpts);
        }
        catch { }

        if (reqObj == null || !ServerModeController.TryParseAction(reqObj.Action, out var actionKind))
            return ("400 Bad Request", "{\"ok\":false,\"error\":\"invalid server-mode action\"}");

        var result = await _serverModeController.ExecuteActionAsync(actionKind, ct);
        string status = result.ExitCode == 409 ? "409 Conflict" : (result.Ok ? "200 OK" : "500 Internal Server Error");
        return (status, JsonSerializer.Serialize(result));
    }

    internal ServerModeSnapshot ReadServerModeStatusWithMetrics()
    {
        var snap = _serverModeController.ReadStatus();
        if (_latestGpu.VramTotalMb > 0)
        {
            snap.GpuVramTotalMb = _latestGpu.VramTotalMb;
            snap.GpuVramUsedMb = _latestGpu.VramUsedMb;
            snap.GpuVramFreeMb = Math.Max(0, _latestGpu.VramTotalMb - _latestGpu.VramUsedMb);
            snap.GpuTempC = _latestGpu.TempC;
            snap.GpuUtilPct = _latestGpu.UtilizationPct;
        }
        if (PairingManager != null)
        {
            try { snap.PairedClientCount = PairingManager.GetPairedClients().Count; }
            catch { }
        }
        if (string.IsNullOrWhiteSpace(snap.ActiveLevel))
        {
            snap.ActiveLevel = snap.Enabled
                ? (OfloConfigStore?.Load().ServerMode.Level ?? "medium")
                : "desktop";
        }
        return snap;
    }

    internal async Task<(string HttpStatus, string JsonBody)> HandleServerModeApplyBodyAsync(string body, CancellationToken ct)
    {
        var actionKind = ServerModeActionKind.ApplyMedium;
        ServerModeLevel? explicitLevel = null;
        if (!string.IsNullOrWhiteSpace(body))
        {
            try
            {
                var reqObj = JsonSerializer.Deserialize<ServerModeActionRequest>(body, _jsonOpts);
                if (reqObj != null)
                {
                    if (!string.IsNullOrWhiteSpace(reqObj.Level))
                    {
                        if (!ServerModeConfig.TryParseLevel(reqObj.Level, out var parsedLevel))
                            return ("400 Bad Request", "{\"ok\":false,\"error\":\"invalid server-mode level (expected low, medium, or aggressive)\"}");
                        explicitLevel = parsedLevel;
                        actionKind = ServerModeController.ToLevelAction(parsedLevel);
                    }
                    else if (!string.IsNullOrWhiteSpace(reqObj.Action)
                        && ServerModeController.TryParseAction(reqObj.Action, out var parsedAct)
                        && parsedAct is ServerModeActionKind.ApplyLow
                            or ServerModeActionKind.ApplyMedium
                            or ServerModeActionKind.ApplyAggressive
                            or ServerModeActionKind.ApplySafe
                            or ServerModeActionKind.ApplyDedicatedAI)
                    {
                        actionKind = parsedAct;
                        explicitLevel = ServerModeController.TryMapActionToLevel(parsedAct);
                    }
                    else if (!string.IsNullOrWhiteSpace(reqObj.Profile))
                    {
                        if (reqObj.Profile.Trim().Equals("DedicatedAI", StringComparison.OrdinalIgnoreCase))
                        {
                            explicitLevel = ServerModeLevel.Aggressive;
                            actionKind = ServerModeActionKind.ApplyDedicatedAI;
                        }
                        else if (reqObj.Profile.Trim().Equals("Safe", StringComparison.OrdinalIgnoreCase))
                        {
                            explicitLevel = ServerModeLevel.Medium;
                            actionKind = ServerModeActionKind.ApplySafe;
                        }
                        else if (ServerModeConfig.TryParseLevel(reqObj.Profile, out var pLvl))
                        {
                            explicitLevel = pLvl;
                            actionKind = ServerModeController.ToLevelAction(pLvl);
                        }
                    }
                }
            }
            catch { }
        }

        var result = await _serverModeController.ExecuteActionAsync(actionKind, ct);
        if (result.Ok && explicitLevel.HasValue && OfloConfigStore != null)
        {
            try
            {
                var cfg = OfloConfigStore.Load();
                OfloConfigStore.Save(cfg with
                {
                    ServerMode = (cfg.ServerMode ?? ServerModeConfig.Default) with
                    {
                        Level = ServerModeConfig.ToLevelString(explicitLevel.Value)
                    }
                }, projectCompatFiles: false);
            }
            catch { }
        }
        string status = result.ExitCode == 409 ? "409 Conflict" : (result.Ok ? "200 OK" : "500 Internal Server Error");
        return (status, JsonSerializer.Serialize(result));
    }

    internal async Task<(string HttpStatus, string JsonBody)> HandleServerModeRestoreBodyAsync(string body, CancellationToken ct)
    {
        var actionKind = ServerModeActionKind.RestoreLive;
        if (!string.IsNullOrWhiteSpace(body))
        {
            try
            {
                var reqObj = JsonSerializer.Deserialize<ServerModeActionRequest>(body, _jsonOpts);
                if (reqObj != null)
                {
                    if (reqObj.RevertBootTier)
                    {
                        actionKind = ServerModeActionKind.RestoreFull;
                    }
                    else if (!string.IsNullOrWhiteSpace(reqObj.Action)
                        && ServerModeController.TryParseAction(reqObj.Action, out var parsedAct)
                        && (parsedAct == ServerModeActionKind.RestoreLive || parsedAct == ServerModeActionKind.RestoreFull))
                    {
                        actionKind = parsedAct;
                    }
                }
            }
            catch { }
        }

        var result = await _serverModeController.ExecuteActionAsync(actionKind, ct);
        string status = result.ExitCode == 409 ? "409 Conflict" : (result.Ok ? "200 OK" : "500 Internal Server Error");
        return (status, JsonSerializer.Serialize(result));
    }

    internal Task<ServerModeOperationResult> HandleServerModeActionAsync(ServerModeActionKind action, CancellationToken ct)
        => _serverModeController.ExecuteActionAsync(action, ct);

    internal static (bool Ok, string HttpStatus, string ErrorJson, string? CompactLine) ValidateAndCompactSampleJson(string body)
    {
        if (Encoding.UTF8.GetByteCount(body) > MaxSampleBodyBytes)
            return (false, "413 Payload Too Large", "{\"error\":\"sample exceeds 64KB limit\"}", null);

        if (string.IsNullOrWhiteSpace(body))
            return (false, "400 Bad Request", "{\"error\":\"empty sample body\"}", null);

        try
        {
            using var doc = JsonDocument.Parse(body);
            if (doc.RootElement.ValueKind != JsonValueKind.Object)
                return (false, "400 Bad Request", "{\"error\":\"sample must be a JSON object\"}", null);

            var compact = JsonSerializer.Serialize(doc.RootElement);
            if (compact.IndexOf('\n') >= 0 || compact.IndexOf('\r') >= 0)
                return (false, "400 Bad Request", "{\"error\":\"invalid sample serialization\"}", null);

            return (true, "200 OK", "", compact);
        }
        catch (JsonException)
        {
            return (false, "400 Bad Request", "{\"error\":\"invalid JSON object\"}", null);
        }
    }

    private async Task HandleClientAsync(TcpClient client)
    {
        using (client)
        {
            client.ReceiveTimeout = 5000;
            client.SendTimeout = 2000;
            try
            {
                using var stream = client.GetStream();
                var headerRead = await ReadHttpHeadersAsync(stream, _cts.Token);
                if (headerRead.Outcome == HttpReadOutcome.PayloadTooLarge)
                {
                    await WriteResponseAsync(stream, "413 Payload Too Large", "{\"error\":\"payload too large\"}");
                    return;
                }
                if (headerRead.Outcome != HttpReadOutcome.Ok || string.IsNullOrEmpty(headerRead.Method) || string.IsNullOrEmpty(headerRead.Path))
                    return;

                var method = headerRead.Method;
                var path = headerRead.Path;
                var rawRemoteIp = (client.Client.RemoteEndPoint as IPEndPoint)?.Address;
                var remoteIp = RemoteIpResolverOverride != null ? RemoteIpResolverOverride(rawRemoteIp) : rawRemoteIp;

                int queryIdx = path.IndexOf('?');
                string cleanPath = queryIdx >= 0 ? path[..queryIdx] : path;

                // Streamed authenticated LAN/Ethernet binary update push (Host PC -> Server PC).
                // Authorizes BEFORE reading body bytes so unauthenticated or non-LAN peers cause zero disk I/O.
                if (method.Equals("POST", StringComparison.OrdinalIgnoreCase)
                    && cleanPath.Equals("/oflo/update/push", StringComparison.OrdinalIgnoreCase))
                {
                    await HandleUpdatePushStreamAsync(client, stream, remoteIp, headerRead);
                    return;
                }

                var req = await ReadRemainingRequestBodyAsync(stream, headerRead, _cts.Token);
                if (req.Outcome == HttpReadOutcome.PayloadTooLarge)
                {
                    await WriteResponseAsync(stream, "413 Payload Too Large", "{\"error\":\"payload too large\"}");
                    return;
                }
                if (req.Outcome != HttpReadOutcome.Ok)
                    return;

                var bodyPart = req.Body;

                // Authenticated LAN Rust control-plane & backend reverse-proxy
                // (/oflo/cluster/* and /oflo/backend/* -> 127.0.0.1:11438).
                // Supports RFC1918 + loopback plus physical wired-NIC RFC 3927 169.254.0.0/16 when
                // ClusterTransportMode allows Ethernet Direct; strictly rejects Tailscale 100.64.0.0/10 & public IPs.
                if (cleanPath.StartsWith("/oflo/cluster/", StringComparison.OrdinalIgnoreCase)
                    || cleanPath.StartsWith("/oflo/backend/", StringComparison.OrdinalIgnoreCase))
                {
                    var clusterCfg = OfloConfigStore?.Load().Cluster ?? ClusterConfigDto.Default;
                    bool allowEthernetDirect = clusterCfg.TransportMode.AllowsWiredLinkLocal();
                    bool onPhysicalWiredNic = !LanAddressPolicy.IsApipaLinkLocal(remoteIp)
                        || (PhysicalWiredNicCheckOverride != null
                            ? PhysicalWiredNicCheckOverride(remoteIp)
                            : LanAddressPolicy.HasLocalPhysicalWiredLinkLocalNic());

                    var (clusterAllowed, clusterErrStatus, clusterErrJson) = AuthorizeClusterProxyRequest(
                        remoteIp,
                        req.Headers,
                        ResolveExpectedHostToken(),
                        allowEthernetDirect,
                        onPhysicalWiredNic);
                    if (!clusterAllowed)
                    {
                        await WriteResponseAsync(stream, clusterErrStatus, clusterErrJson);
                        return;
                    }
                    if (!IsLoopbackIp(remoteIp) && PairingManager != null && PairingManager.IsRemoteIpRevoked(remoteIp))
                    {
                        await WriteResponseAsync(stream, "401 Unauthorized", "{\"ok\":false,\"error\":\"client_unpaired\"}");
                        return;
                    }
                    if (!IsLoopbackIp(remoteIp))
                    {
                        PairingManager?.TouchClientLastSeen(remoteIp);
                    }
                    if (method.Equals("POST", StringComparison.OrdinalIgnoreCase)
                        && cleanPath.Equals("/oflo/cluster/peers/contribute", StringComparison.OrdinalIgnoreCase))
                    {
                        var (contribStatus, contribJson) = HandleHostContributionBody(remoteIp, bodyPart, req.Headers);
                        await WriteResponseAsync(stream, contribStatus, contribJson);
                        return;
                    }
                    if (method.Equals("POST", StringComparison.OrdinalIgnoreCase)
                        && cleanPath.Equals("/oflo/cluster/training/config", StringComparison.OrdinalIgnoreCase))
                    {
                        var (ctStatus, ctJson) = await HandleStrictOfloRouteAsync(method, cleanPath, bodyPart, _cts.Token);
                        await WriteResponseAsync(stream, ctStatus, ctJson);
                        return;
                    }
                    await ProxyClusterStreamAsync(stream, method, path, bodyPart, req.Headers, _cts.Token);
                    return;
                }

                // Allow physical wired-NIC RFC 3927 169.254.0.0/16 on Cluster Server routes
                // (/oflo/info, /pair/claim, /oflo/*, /stats, /train/*, /ingest/*) exclusively when
                // Server PC is in LAN Cluster mode with wired Ethernet Direct enabled.
                bool isClusterDirectRoute =
                    (method.Equals("GET", StringComparison.OrdinalIgnoreCase) && (cleanPath == "/oflo/info" || cleanPath == "/stats" || cleanPath == "/"))
                    || (method.Equals("POST", StringComparison.OrdinalIgnoreCase) && cleanPath == "/pair/claim")
                    || cleanPath.StartsWith("/oflo/", StringComparison.OrdinalIgnoreCase)
                    || cleanPath.StartsWith("/train/", StringComparison.OrdinalIgnoreCase)
                    || cleanPath.StartsWith("/training/", StringComparison.OrdinalIgnoreCase)
                    || cleanPath.StartsWith("/ingest/", StringComparison.OrdinalIgnoreCase)
                    || cleanPath.StartsWith("/server-mode/", StringComparison.OrdinalIgnoreCase);
                var (allowDirectCluster, onPhysicalWiredNicForCluster) = isClusterDirectRoute
                    ? ResolveClusterDirectEthernetContext(remoteIp)
                    : (false, false);

                bool boundaryAllowed = isClusterDirectRoute
                    ? LanAddressPolicy.IsTrustedClusterLanOrLoopback(remoteIp, allowDirectCluster, onPhysicalWiredNicForCluster)
                    : IsTrustedLanOrLoopback(remoteIp);

                // Enforce strict LAN-only boundary on all other routes (rejects Tailscale 100.64.0.0/10 & public IPs)
                if (!boundaryAllowed)
                {
                    await WriteResponseAsync(stream, "403 Forbidden", "{\"ok\":false,\"error\":\"forbidden\"}");
                    return;
                }

                // Oflo discovery & pairing routes
                if (method.Equals("GET", StringComparison.OrdinalIgnoreCase) && cleanPath == "/oflo/info")
                {
                    var json = JsonSerializer.Serialize(BuildOfloHostInfo());
                    await WriteResponseAsync(stream, "200 OK", json);
                    return;
                }
                if (method.Equals("POST", StringComparison.OrdinalIgnoreCase) && cleanPath == "/pair/start")
                {
                    var (loopAllowed, errStatus, errJson) = AuthorizeLoopbackOnly(remoteIp);
                    if (!loopAllowed)
                    {
                        await WriteResponseAsync(stream, errStatus, errJson);
                        return;
                    }
                    if (PairingManager == null)
                    {
                        await WriteResponseAsync(stream, "503 Service Unavailable", "{\"ok\":false,\"error\":\"pairing_unavailable\"}");
                        return;
                    }
                    var started = PairingManager.StartPairing(routerPort: 11434, monitorPort: BoundPort);
                    await WriteResponseAsync(stream, "200 OK", JsonSerializer.Serialize(started));
                    return;
                }
                if (method.Equals("POST", StringComparison.OrdinalIgnoreCase) && cleanPath == "/pair/claim")
                {
                    var (claimStatus, claimJson, extraHeaders) = HandlePairClaimBody(
                        remoteIp,
                        bodyPart,
                        allowEthernetDirectLinkLocal: allowDirectCluster,
                        peerOnPhysicalWiredNic: onPhysicalWiredNicForCluster);
                    await WriteResponseAsync(stream, claimStatus, claimJson, extraHeaders);
                    return;
                }
                if (method.Equals("POST", StringComparison.OrdinalIgnoreCase) && cleanPath == "/oflo/pair/revoke")
                {
                    var (loopAllowed, errStatus, errJson) = AuthorizeLoopbackOnly(remoteIp);
                    if (!loopAllowed)
                    {
                        await WriteResponseAsync(stream, errStatus, errJson);
                        return;
                    }
                    if (PairingManager != null)
                    {
                        int revoked = PairingManager.RevokeAllClients();
                        ClearAllHostContributions();
                        await WriteResponseAsync(stream, "200 OK", JsonSerializer.Serialize(new OfloRevokeResponse(true, revoked, true)));
                        return;
                    }
                    if (OfloConfigStore != null)
                    {
                        OfloConfigStore.RotateHostAuthToken();
                        ClearAllHostContributions();
                        await WriteResponseAsync(stream, "200 OK", JsonSerializer.Serialize(new OfloRevokeResponse(true, 0, true)));
                        return;
                    }
                    await WriteResponseAsync(stream, "503 Service Unavailable", "{\"ok\":false,\"error\":\"pairing_unavailable\"}");
                    return;
                }
                if (method.Equals("POST", StringComparison.OrdinalIgnoreCase) && cleanPath == "/oflo/pair/remove-client")
                {
                    var (loopAllowed, errStatus, errJson) = AuthorizeLoopbackOnly(remoteIp);
                    if (!loopAllowed)
                    {
                        await WriteResponseAsync(stream, errStatus, errJson);
                        return;
                    }
                    var (remStatus, remJson) = HandlePairUnpairBody(remoteIp, bodyPart, markIpRevoked: true);
                    await WriteResponseAsync(stream, remStatus, remJson);
                    return;
                }

                // Strict Bearer-authenticated (or loopback) /oflo/* control-plane routes
                if (cleanPath.StartsWith("/oflo/", StringComparison.OrdinalIgnoreCase))
                {
                    var (ofloAllowed, errStatus, errJson) = AuthorizeStrictOfloRequest(
                        remoteIp,
                        req.Headers,
                        ResolveExpectedHostToken(),
                        allowEthernetDirectLinkLocal: allowDirectCluster,
                        peerOnPhysicalWiredNic: onPhysicalWiredNicForCluster);
                    if (!ofloAllowed)
                    {
                        await WriteResponseAsync(stream, errStatus, errJson);
                        return;
                    }
                    if (!IsLoopbackIp(remoteIp) && PairingManager != null && PairingManager.IsRemoteIpRevoked(remoteIp))
                    {
                        await WriteResponseAsync(stream, "401 Unauthorized", "{\"ok\":false,\"error\":\"client_unpaired\"}");
                        return;
                    }
                    if (method.Equals("POST", StringComparison.OrdinalIgnoreCase) && cleanPath == "/oflo/pair/unpair")
                    {
                        var (unpairStatus, unpairJson) = HandlePairUnpairBody(remoteIp, bodyPart, markIpRevoked: false);
                        await WriteResponseAsync(stream, unpairStatus, unpairJson);
                        return;
                    }
                    if (method.Equals("GET", StringComparison.OrdinalIgnoreCase) && cleanPath == "/oflo/pair/status")
                    {
                        if (!IsLoopbackIp(remoteIp))
                            PairingManager?.TouchClientLastSeen(remoteIp);
                        var curCfg = OfloConfigStore?.Load();
                        string hostName = !string.IsNullOrWhiteSpace(curCfg?.MachineName)
                            ? curCfg!.MachineName
                            : Environment.MachineName;
                        int count = PairingManager?.GetPairedClients().Count ?? 0;
                        string[]? activeLanIps = null;
                        try
                        {
                            bool ethOnly = OfloConfigStore.IsEthernetOnlyMode(curCfg);
                            bool allowLl = OfloConfigStore.AllowsWiredLinkLocal(curCfg);
                            var ips = LanAddressPolicy.GetDiscoveryInterfaces(ethOnly, allowLl)
                                .Select(i => i.Address.ToString())
                                .Distinct(StringComparer.OrdinalIgnoreCase)
                                .ToArray();
                            if (ips.Length > 0)
                                activeLanIps = ips;
                        }
                        catch { }
                        await WriteResponseAsync(stream, "200 OK", JsonSerializer.Serialize(new PairStatusResponse(true, true, hostName, count, activeLanIps)));
                        return;
                    }
                    if (!IsLoopbackIp(remoteIp))
                    {
                        PairingManager?.TouchClientLastSeen(remoteIp);
                    }
                    int qIdx = path.IndexOf('?');
                    string rawQuery = qIdx >= 0 ? path[(qIdx + 1)..] : "";
                    var (ofloStatus, ofloJson) = await HandleStrictOfloRouteAsync(method, cleanPath, bodyPart, _cts.Token, rawQuery);
                    await WriteResponseAsync(stream, ofloStatus, ofloJson);
                    return;
                }

                bool isServerModeEndpoint = path.StartsWith("/server-mode/", StringComparison.OrdinalIgnoreCase);
                bool isMutating = method.Equals("POST", StringComparison.OrdinalIgnoreCase) &&
                                  (path.StartsWith("/ingest/", StringComparison.OrdinalIgnoreCase) ||
                                   path.StartsWith("/train/", StringComparison.OrdinalIgnoreCase) ||
                                   path.StartsWith("/training/", StringComparison.OrdinalIgnoreCase));
                if (isServerModeEndpoint)
                {
                    var (allowed, errStatus, errJson) = AuthorizeServerModeMutation(
                        remoteIp,
                        req.Headers,
                        ResolveExpectedHostToken(),
                        allowDirectCluster,
                        onPhysicalWiredNicForCluster);
                    if (!allowed)
                    {
                        await WriteResponseAsync(stream, errStatus, errJson);
                        return;
                    }
                }
                else if (isMutating)
                {
                    var requireTok = string.Equals(Environment.GetEnvironmentVariable("LOCAL_AIDE_REQUIRE_LAN_TOKEN"), "1", StringComparison.Ordinal);
                    var (allowed, errStatus, errJson) = AuthorizeMutatingRequest(
                        remoteIp,
                        req.Headers,
                        ResolveExpectedHostToken(),
                        requireTok,
                        allowDirectCluster,
                        onPhysicalWiredNicForCluster);
                    if (!allowed)
                    {
                        await WriteResponseAsync(stream, errStatus, errJson);
                        return;
                    }
                }

                if (method == "GET" && (path == "/stats" || path == "/"))
                {
                    var bodyBytes = SerializeStatsSnapshotUtf8(GetSnapshot());
                    await WriteResponseUtf8Async(stream, "200 OK", bodyBytes);
                }
                else if (method == "GET" && path == "/train/loss-history")
                {
                    var json = JsonSerializer.Serialize(_lossHistory.GetSnapshot());
                    await WriteResponseAsync(stream, "200 OK", json);
                }
                else if (method == "POST" && path == "/train/loss-history/reset")
                {
                    var (status, json) = HandleTrainLossHistoryReset();
                    await WriteResponseAsync(stream, status, json);
                }
                else if (method == "POST" && path == "/ingest/start")
                {
                    var ev = JsonSerializer.Deserialize<TelemetryEvent>(bodyPart);
                    if (ev != null) _store.RecordStart(ev);
                    await WriteResponseAsync(stream, "200 OK", "{\"ok\":true}");
                }
                else if (method == "POST" && path == "/ingest/sample")
                {
                    var (ok, errStatus, errJson, compactLine) = ValidateAndCompactSampleJson(bodyPart);
                    if (!ok || compactLine == null)
                    {
                        await WriteResponseAsync(stream, errStatus, errJson);
                        return;
                    }
                    try
                    {
                        var inboxPath = SampleInboxPathOverride ?? Path.Combine(
                            Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                            "local-aide", "state", "training-inbox.jsonl");
                        var dir = Path.GetDirectoryName(inboxPath);
                        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
                        lock (_sampleWriteLock)
                        {
                            File.AppendAllText(inboxPath, compactLine + "\n", Utf8NoBom);
                        }
                    }
                    catch (Exception ex)
                    {
                        RecordRecoveryErrorThrottled("IngestSampleWrite", ex);
                        await WriteResponseAsync(stream, "500 Internal Server Error", "{\"error\":\"failed to persist sample\"}");
                        return;
                    }
                    await WriteResponseAsync(stream, "200 OK", "{\"ok\":true}");
                }
                else if (method == "POST" && path == "/ingest/tick")
                {
                    var ev = JsonSerializer.Deserialize<TelemetryEvent>(bodyPart);
                    if (ev != null) _store.RecordTick(ev);
                    await WriteResponseAsync(stream, "200 OK", "{\"ok\":true}");
                }
                else if (method == "POST" && path == "/ingest/finish")
                {
                    var ev = JsonSerializer.Deserialize<TelemetryEvent>(bodyPart);
                    if (ev != null) _store.RecordFinish(ev, persistToDisk: true);
                    await WriteResponseAsync(stream, "200 OK", "{\"ok\":true}");
                }
                else if (method == "GET" && path == "/server-mode/status")
                {
                    var json = JsonSerializer.Serialize(ReadServerModeStatusWithMetrics());
                    await WriteResponseAsync(stream, "200 OK", json);
                }
                else if (method == "POST" && path == "/server-mode/apply")
                {
                    var (status, json) = await HandleServerModeApplyBodyAsync(bodyPart, _cts.Token);
                    await WriteResponseAsync(stream, status, json);
                }
                else if (method == "POST" && path == "/server-mode/restore")
                {
                    var (status, json) = await HandleServerModeRestoreBodyAsync(bodyPart, _cts.Token);
                    await WriteResponseAsync(stream, status, json);
                }
                else if (method == "POST" && path == "/server-mode/action")
                {
                    var (status, json) = await HandleServerModeActionBodyAsync(bodyPart, _cts.Token);
                    await WriteResponseAsync(stream, status, json);
                }
                else if (method == "POST" && (cleanPath == "/train/start" || cleanPath == "/training/start"))
                {
                    bool? freshOverride = null;
                    if (path.Contains("fresh=1", StringComparison.OrdinalIgnoreCase)
                        || path.Contains("fresh=true", StringComparison.OrdinalIgnoreCase))
                        freshOverride = true;
                    else if (path.Contains("fresh=0", StringComparison.OrdinalIgnoreCase)
                        || path.Contains("fresh=false", StringComparison.OrdinalIgnoreCase))
                        freshOverride = false;
                    string? parallelismOverride = null;
                    string? trainerBackendOverride = null;
                    bool? containerEngineOverride = null;
                    bool? requireClusterOverride = null;
                    int qIdx = path.IndexOf('?');
                    if (qIdx >= 0 && qIdx + 1 < path.Length)
                    {
                        foreach (var kv in path[(qIdx + 1)..].Split('&', StringSplitOptions.RemoveEmptyEntries))
                        {
                            var eq = kv.IndexOf('=');
                            if (eq <= 0) continue;
                            var k = Uri.UnescapeDataString(kv[..eq]).Trim();
                            var v = Uri.UnescapeDataString(kv[(eq + 1)..]).Trim();
                            if (k.Equals("parallelismMode", StringComparison.OrdinalIgnoreCase)
                                || k.Equals("parallelism_mode", StringComparison.OrdinalIgnoreCase))
                            {
                                parallelismOverride = v;
                            }
                            else if (k.Equals("trainerBackend", StringComparison.OrdinalIgnoreCase)
                                || k.Equals("trainer_backend", StringComparison.OrdinalIgnoreCase))
                            {
                                trainerBackendOverride = v;
                            }
                            else if ((k.Equals("containerEngine", StringComparison.OrdinalIgnoreCase)
                                || k.Equals("container_engine", StringComparison.OrdinalIgnoreCase))
                                && bool.TryParse(v, out var ceVal))
                            {
                                containerEngineOverride = ceVal;
                            }
                            else if ((k.Equals("requireCluster", StringComparison.OrdinalIgnoreCase)
                                || k.Equals("require_cluster", StringComparison.OrdinalIgnoreCase))
                                && bool.TryParse(v, out var rcVal))
                            {
                                requireClusterOverride = rcVal;
                            }
                        }
                    }
                    if (!string.IsNullOrWhiteSpace(bodyPart))
                    {
                        try
                        {
                            using var startDoc = JsonDocument.Parse(bodyPart);
                            if (freshOverride == null
                                && startDoc.RootElement.TryGetProperty("freshSession", out var fsEl)
                                && (fsEl.ValueKind == JsonValueKind.True || fsEl.ValueKind == JsonValueKind.False))
                            {
                                freshOverride = fsEl.GetBoolean();
                            }
                            if (string.IsNullOrWhiteSpace(parallelismOverride)
                                && startDoc.RootElement.TryGetProperty("parallelismMode", out var pmEl)
                                && pmEl.ValueKind == JsonValueKind.String)
                            {
                                parallelismOverride = pmEl.GetString();
                            }
                            if (string.IsNullOrWhiteSpace(trainerBackendOverride)
                                && (startDoc.RootElement.TryGetProperty("trainerBackend", out var tbEl)
                                    || startDoc.RootElement.TryGetProperty("trainer_backend", out tbEl))
                                && tbEl.ValueKind == JsonValueKind.String)
                            {
                                trainerBackendOverride = tbEl.GetString();
                            }
                            if (containerEngineOverride == null
                                && (startDoc.RootElement.TryGetProperty("containerEngine", out var ceEl)
                                    || startDoc.RootElement.TryGetProperty("container_engine", out ceEl))
                                && (ceEl.ValueKind == JsonValueKind.True || ceEl.ValueKind == JsonValueKind.False))
                            {
                                containerEngineOverride = ceEl.GetBoolean();
                            }
                            if (requireClusterOverride == null
                                && (startDoc.RootElement.TryGetProperty("requireCluster", out var rcEl)
                                    || startDoc.RootElement.TryGetProperty("require_cluster", out rcEl))
                                && (rcEl.ValueKind == JsonValueKind.True || rcEl.ValueKind == JsonValueKind.False))
                            {
                                requireClusterOverride = rcEl.GetBoolean();
                            }
                        }
                        catch { }
                    }
                    var (status, json) = await HandleTrainStartAsync(
                        freshSessionOverride: freshOverride,
                        parallelismModeOverride: parallelismOverride,
                        trainerBackendOverride: trainerBackendOverride,
                        containerEngineOverride: containerEngineOverride,
                        requireClusterOverride: requireClusterOverride,
                        ct: _cts.Token);
                    await WriteResponseAsync(stream, status, json);
                }
                else if (method == "POST" && path == "/train/pause-for-query")
                {
                    var (status, json) = HandleTrainPauseForQuery(bodyPart);
                    await WriteResponseAsync(stream, status, json);
                }
                else if (method == "POST" && path == "/train/touch-query")
                {
                    var (status, json) = HandleTrainTouchQuery(bodyPart);
                    await WriteResponseAsync(stream, status, json);
                }
                else if (method == "POST" && path == "/train/resume")
                {
                    var (status, json) = HandleTrainResume();
                    await WriteResponseAsync(stream, status, json);
                }
                else if (method == "POST" && (cleanPath == "/train/stop" || cleanPath == "/training/stop"))
                {
                    bool force = path.Contains("force=1", StringComparison.OrdinalIgnoreCase)
                                 || path.Contains("force=true", StringComparison.OrdinalIgnoreCase);
                    var (status, json) = await HandleTrainStopAsync(force, _cts.Token);
                    await WriteResponseAsync(stream, status, json);
                }
                else
                {
                    await WriteResponseAsync(stream, "404 Not Found", "{\"error\":\"not found\"}");
                }
            }
            catch (OperationCanceledException) when (_cts.IsCancellationRequested) { }
            catch (ObjectDisposedException) when (_cts.IsCancellationRequested) { }
            catch (Exception ex)
            {
                RecordRecoveryErrorThrottled("HandleClientAsync", ex);
            }
        }
    }

    private static readonly byte[] HeaderTerminator = { (byte)'\r', (byte)'\n', (byte)'\r', (byte)'\n' };

    private static int FindHeaderTerminator(byte[] buffer, int length)
        => new ReadOnlySpan<byte>(buffer, 0, length).IndexOf(HeaderTerminator);

    internal sealed record HttpHeaderReadResult(
        HttpReadOutcome Outcome,
        string Method,
        string Path,
        Dictionary<string, string> Headers,
        long ContentLength,
        byte[] LeftoverBodyBytes);

    internal static async Task<HttpHeaderReadResult> ReadHttpHeadersAsync(
        Stream stream,
        CancellationToken serverCt,
        TimeSpan? readTimeout = null)
    {
        using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(serverCt);
        timeoutCts.CancelAfter(readTimeout ?? TimeSpan.FromSeconds(5));

        using var ms = new MemoryStream();
        var buf = new byte[4096];
        var headers = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);

        while (true)
        {
            int n;
            try
            {
                n = await stream.ReadAsync(buf.AsMemory(0, buf.Length), timeoutCts.Token);
            }
            catch (OperationCanceledException) when (!serverCt.IsCancellationRequested)
            {
                return new HttpHeaderReadResult(HttpReadOutcome.TimedOut, "", "", headers, 0, Array.Empty<byte>());
            }

            if (n <= 0) break;

            ms.Write(buf, 0, n);
            int headerEndByte = FindHeaderTerminator(ms.GetBuffer(), (int)ms.Length);
            if (headerEndByte >= 0)
            {
                if (headerEndByte > MaxHeaderBytes)
                    return new HttpHeaderReadResult(HttpReadOutcome.PayloadTooLarge, "", "", headers, 0, Array.Empty<byte>());

                string method = "";
                string path = "";
                var headerText = Encoding.UTF8.GetString(ms.GetBuffer(), 0, headerEndByte);
                var lines = headerText.Split("\r\n");
                if (lines.Length > 0)
                {
                    var firstParts = lines[0].Split(' ', StringSplitOptions.RemoveEmptyEntries);
                    if (firstParts.Length >= 2)
                    {
                        method = firstParts[0];
                        path = firstParts[1];
                    }
                }
                for (int i = 1; i < lines.Length; i++)
                {
                    int colon = lines[i].IndexOf(':');
                    if (colon > 0)
                    {
                        var k = lines[i][..colon].Trim();
                        var v = lines[i][(colon + 1)..].Trim();
                        headers[k] = v;
                    }
                }

                long contentLength = 0;
                if (headers.TryGetValue("Content-Length", out var clStr) && long.TryParse(clStr, NumberStyles.Integer, CultureInfo.InvariantCulture, out var cl) && cl > 0)
                {
                    contentLength = cl;
                }

                int bodyStart = headerEndByte + 4;
                int leftoverLen = Math.Max(0, (int)ms.Length - bodyStart);
                byte[] leftover = leftoverLen > 0 ? new byte[leftoverLen] : Array.Empty<byte>();
                if (leftoverLen > 0)
                    Buffer.BlockCopy(ms.GetBuffer(), bodyStart, leftover, 0, leftoverLen);

                return new HttpHeaderReadResult(HttpReadOutcome.Ok, method, path, headers, contentLength, leftover);
            }

            if (ms.Length > MaxHeaderBytes)
                return new HttpHeaderReadResult(HttpReadOutcome.PayloadTooLarge, "", "", headers, 0, Array.Empty<byte>());
        }

        return new HttpHeaderReadResult(HttpReadOutcome.Empty, "", "", headers, 0, Array.Empty<byte>());
    }

    internal static async Task<HttpReadResult> ReadRemainingRequestBodyAsync(
        Stream stream,
        HttpHeaderReadResult headerRead,
        CancellationToken serverCt,
        TimeSpan? readTimeout = null)
    {
        if (headerRead.ContentLength > MaxRequestBytes || headerRead.LeftoverBodyBytes.Length > MaxRequestBytes)
            return new HttpReadResult(HttpReadOutcome.PayloadTooLarge, headerRead.Method, headerRead.Path, headerRead.Headers, "");

        int expectedLen = (int)headerRead.ContentLength;
        if (expectedLen <= 0)
        {
            return new HttpReadResult(HttpReadOutcome.Ok, headerRead.Method, headerRead.Path, headerRead.Headers, "");
        }

        using var ms = new MemoryStream(Math.Min(expectedLen, MaxRequestBytes));
        if (headerRead.LeftoverBodyBytes.Length > 0)
        {
            int copyLen = Math.Min(expectedLen, headerRead.LeftoverBodyBytes.Length);
            ms.Write(headerRead.LeftoverBodyBytes, 0, copyLen);
        }

        if (ms.Length < expectedLen)
        {
            using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(serverCt);
            timeoutCts.CancelAfter(readTimeout ?? TimeSpan.FromSeconds(5));
            var buf = new byte[4096];
            while (ms.Length < expectedLen)
            {
                int remaining = expectedLen - (int)ms.Length;
                int n;
                try
                {
                    n = await stream.ReadAsync(buf.AsMemory(0, Math.Min(buf.Length, remaining)), timeoutCts.Token);
                }
                catch (OperationCanceledException) when (!serverCt.IsCancellationRequested)
                {
                    return new HttpReadResult(HttpReadOutcome.TimedOut, headerRead.Method, headerRead.Path, headerRead.Headers, "");
                }
                if (n <= 0) break;
                if (ms.Length + n > MaxRequestBytes)
                    return new HttpReadResult(HttpReadOutcome.PayloadTooLarge, headerRead.Method, headerRead.Path, headerRead.Headers, "");
                ms.Write(buf, 0, n);
            }
        }

        string body = ms.Length > 0 ? Encoding.UTF8.GetString(ms.GetBuffer(), 0, (int)ms.Length) : "";
        return new HttpReadResult(HttpReadOutcome.Ok, headerRead.Method, headerRead.Path, headerRead.Headers, body);
    }

    private async Task HandleUpdatePushStreamAsync(
        TcpClient client,
        NetworkStream stream,
        IPAddress? remoteIp,
        HttpHeaderReadResult headerRead)
    {
        var (allowDirectCluster, onPhysicalWiredNicForCluster) = ResolveClusterDirectEthernetContext(remoteIp);
        if (!LanAddressPolicy.IsTrustedClusterLanOrLoopback(remoteIp, allowDirectCluster, onPhysicalWiredNicForCluster))
        {
            await WriteResponseAsync(stream, "403 Forbidden", "{\"ok\":false,\"error\":\"forbidden\"}");
            return;
        }

        var (ofloAllowed, errStatus, errJson) = AuthorizeStrictOfloRequest(
            remoteIp,
            headerRead.Headers,
            ResolveExpectedHostToken(),
            allowEthernetDirectLinkLocal: allowDirectCluster,
            peerOnPhysicalWiredNic: onPhysicalWiredNicForCluster);
        if (!ofloAllowed)
        {
            await WriteResponseAsync(stream, errStatus, errJson);
            return;
        }

        if (!IsLoopbackIp(remoteIp) && PairingManager != null && PairingManager.IsRemoteIpRevoked(remoteIp))
        {
            await WriteResponseAsync(stream, "401 Unauthorized", "{\"ok\":false,\"error\":\"client_unpaired\"}");
            return;
        }

        var updater = AutoUpdateService;
        if (updater == null)
        {
            await WriteResponseAsync(stream, "503 Service Unavailable",
                JsonSerializer.Serialize(new OfloUpdateApplyResponse(false, false, Message: "Auto-update service is unavailable on this Server PC.", Error: "auto_update_unavailable")));
            return;
        }

        bool force = headerRead.Headers.TryGetValue("X-Oflo-Update-Force", out var forceRaw)
            && (forceRaw.Equals("1", StringComparison.OrdinalIgnoreCase)
                || forceRaw.Equals("true", StringComparison.OrdinalIgnoreCase));
        if (!force && !updater.IsAutoUpdateEnabled)
        {
            await WriteResponseAsync(stream, "403 Forbidden",
                JsonSerializer.Serialize(new OfloUpdateApplyResponse(false, false, Message: "Auto-update is disabled on this Server PC.", Error: "auto_update_disabled")));
            return;
        }

        long contentLength = headerRead.ContentLength;
        if (contentLength <= 0)
        {
            await WriteResponseAsync(stream, "400 Bad Request",
                JsonSerializer.Serialize(new OfloUpdateApplyResponse(false, false, Message: "Empty update archive payload.", Error: "empty_update_archive")));
            return;
        }
        if (contentLength > MaxUpdatePushBytes)
        {
            await WriteResponseAsync(stream, "413 Payload Too Large",
                JsonSerializer.Serialize(new OfloUpdateApplyResponse(false, false, Message: "Update archive exceeds 350 MB limit.", Error: "update_archive_too_large")));
            return;
        }

        if (!IsLoopbackIp(remoteIp))
            PairingManager?.TouchClientLastSeen(remoteIp);

        string targetVersion = headerRead.Headers.TryGetValue("X-Oflo-Update-Version", out var verRaw) ? verRaw.Trim() : "";
        string expectedSha256 = headerRead.Headers.TryGetValue("X-Oflo-Update-Sha256", out var shaRaw) ? shaRaw.Trim().ToLowerInvariant() : "";
        string remoteExeSha256 = headerRead.Headers.TryGetValue("X-Oflo-Update-Exe-Sha256", out var exeShaRaw) ? exeShaRaw.Trim().ToLowerInvariant() : "";

        string workDir = Path.Combine(Path.GetTempPath(), $"oflo-lan-push-{Guid.NewGuid():N}");
        string zipPath = Path.Combine(workDir, AutoUpdateService.DefaultAssetName);
        Directory.CreateDirectory(workDir);

        try
        {
            client.ReceiveTimeout = 180_000;
            client.SendTimeout = 15_000;
            using var transferCts = CancellationTokenSource.CreateLinkedTokenSource(_cts.Token);
            transferCts.CancelAfter(TimeSpan.FromSeconds(180));

            using var hasher = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            long totalRead = 0;

            await using (var fs = new FileStream(zipPath, FileMode.Create, FileAccess.Write, FileShare.None, 65536, useAsync: true))
            {
                if (headerRead.LeftoverBodyBytes.Length > 0)
                {
                    int take = (int)Math.Min(contentLength, headerRead.LeftoverBodyBytes.Length);
                    await fs.WriteAsync(headerRead.LeftoverBodyBytes.AsMemory(0, take), transferCts.Token);
                    hasher.AppendData(headerRead.LeftoverBodyBytes, 0, take);
                    totalRead += take;
                }

                var buf = new byte[65536];
                while (totalRead < contentLength)
                {
                    int toRead = (int)Math.Min(buf.Length, contentLength - totalRead);
                    int n = await stream.ReadAsync(buf.AsMemory(0, toRead), transferCts.Token);
                    if (n <= 0) break;
                    await fs.WriteAsync(buf.AsMemory(0, n), transferCts.Token);
                    hasher.AppendData(buf, 0, n);
                    totalRead += n;
                }
                await fs.FlushAsync(transferCts.Token);
            }

            if (totalRead != contentLength)
            {
                try { Directory.Delete(workDir, recursive: true); } catch { }
                await WriteResponseAsync(stream, "400 Bad Request",
                    JsonSerializer.Serialize(new OfloUpdateApplyResponse(false, false, Message: $"Incomplete upload ({totalRead}/{contentLength} bytes).", Error: "incomplete_upload")));
                return;
            }

            string actualSha256 = Convert.ToHexString(hasher.GetHashAndReset()).ToLowerInvariant();
            if (!string.IsNullOrWhiteSpace(expectedSha256)
                && !string.Equals(actualSha256, expectedSha256, StringComparison.OrdinalIgnoreCase))
            {
                try { Directory.Delete(workDir, recursive: true); } catch { }
                await WriteResponseAsync(stream, "400 Bad Request",
                    JsonSerializer.Serialize(new OfloUpdateApplyResponse(false, false, Message: "Uploaded update archive SHA-256 checksum mismatch.", Error: "sha256_mismatch")));
                return;
            }

            string sourceLabel = remoteIp != null ? $"Host PC ({remoteIp})" : "Host PC";
            var applyRes = await updater.ApplyLocalArchiveAsync(
                zipPath: zipPath,
                targetVersion: targetVersion,
                forceManual: force,
                sourceLabel: sourceLabel,
                delayShutdownForHttpReply: true,
                ct: _cts.Token,
                remoteExeSha256: remoteExeSha256);

            var dto = new OfloUpdateApplyResponse(
                Ok: applyRes.Ok,
                RestartInitiated: applyRes.RestartInitiated,
                Deferred: applyRes.Deferred,
                TargetVersion: applyRes.TargetVersion,
                Message: applyRes.Message,
                Error: applyRes.Ok ? "" : applyRes.Message);
            string httpStatus = applyRes.Ok ? "200 OK" : "400 Bad Request";
            await WriteResponseAsync(stream, httpStatus, JsonSerializer.Serialize(dto));
            await stream.FlushAsync(_cts.Token);
        }
        catch (OperationCanceledException)
        {
            try { if (Directory.Exists(workDir)) Directory.Delete(workDir, recursive: true); } catch { }
            await WriteResponseAsync(stream, "408 Request Timeout",
                JsonSerializer.Serialize(new OfloUpdateApplyResponse(false, false, Message: "Update archive upload timed out.", Error: "upload_timeout")));
        }
        catch (Exception ex)
        {
            try { if (Directory.Exists(workDir)) Directory.Delete(workDir, recursive: true); } catch { }
            await WriteResponseAsync(stream, "500 Internal Server Error",
                JsonSerializer.Serialize(new OfloUpdateApplyResponse(false, false, Message: ex.Message, Error: "update_push_failed")));
        }
    }

    internal static async Task<HttpReadResult> ReadHttpRequestAsync(
        Stream stream,
        CancellationToken serverCt,
        TimeSpan? readTimeout = null)
    {
        using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(serverCt);
        timeoutCts.CancelAfter(readTimeout ?? TimeSpan.FromSeconds(5));

        using var ms = new MemoryStream();
        var buf = new byte[4096];
        int headerEndByte = -1;
        int contentLength = 0;
        string method = "";
        string path = "";
        var headers = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);

        while (true)
        {
            int n;
            try
            {
                n = await stream.ReadAsync(buf.AsMemory(0, buf.Length), timeoutCts.Token);
            }
            catch (OperationCanceledException) when (!serverCt.IsCancellationRequested)
            {
                return new HttpReadResult(HttpReadOutcome.TimedOut, "", "", headers, "");
            }

            if (n <= 0) break;

            if (ms.Length + n > MaxRequestBytes)
                return new HttpReadResult(HttpReadOutcome.PayloadTooLarge, method, path, headers, "");

            ms.Write(buf, 0, n);

            if (headerEndByte < 0)
            {
                headerEndByte = FindHeaderTerminator(ms.GetBuffer(), (int)ms.Length);
                if (headerEndByte >= 0)
                {
                    var headerText = Encoding.UTF8.GetString(ms.GetBuffer(), 0, headerEndByte);
                    var lines = headerText.Split("\r\n");
                    if (lines.Length > 0)
                    {
                        var firstParts = lines[0].Split(' ', StringSplitOptions.RemoveEmptyEntries);
                        if (firstParts.Length >= 2)
                        {
                            method = firstParts[0];
                            path = firstParts[1];
                        }
                    }
                    for (int i = 1; i < lines.Length; i++)
                    {
                        int colon = lines[i].IndexOf(':');
                        if (colon > 0)
                        {
                            var k = lines[i][..colon].Trim();
                            var v = lines[i][(colon + 1)..].Trim();
                            headers[k] = v;
                        }
                    }
                    if (headers.TryGetValue("Content-Length", out var clStr) && int.TryParse(clStr, out var cl) && cl > 0)
                    {
                        contentLength = cl;
                    }
                    if ((long)headerEndByte + 4L + contentLength > MaxRequestBytes)
                        return new HttpReadResult(HttpReadOutcome.PayloadTooLarge, method, path, headers, "");
                }
            }

            if (headerEndByte >= 0)
            {
                int bodyStart = headerEndByte + 4;
                int receivedBodyBytes = (int)ms.Length - bodyStart;
                if (receivedBodyBytes >= contentLength)
                {
                    int decodeLen = contentLength > 0 ? Math.Min(contentLength, receivedBodyBytes) : 0;
                    var body = decodeLen > 0
                        ? Encoding.UTF8.GetString(ms.GetBuffer(), bodyStart, decodeLen)
                        : "";
                    return new HttpReadResult(HttpReadOutcome.Ok, method, path, headers, body);
                }
            }
        }

        if (ms.Length == 0 || headerEndByte < 0)
            return new HttpReadResult(HttpReadOutcome.Empty, method, path, headers, "");

        int finalBodyStart = headerEndByte + 4;
        int finalBodyLen = Math.Max(0, (int)ms.Length - finalBodyStart);
        if (contentLength > 0 && finalBodyLen > contentLength)
            finalBodyLen = contentLength;
        var finalBody = finalBodyLen > 0
            ? Encoding.UTF8.GetString(ms.GetBuffer(), finalBodyStart, finalBodyLen)
            : "";
        return new HttpReadResult(HttpReadOutcome.Ok, method, path, headers, finalBody);
    }

    private Task WriteResponseAsync(
        NetworkStream stream,
        string status,
        string json,
        IReadOnlyDictionary<string, string>? extraHeaders = null,
        CancellationToken ct = default)
    {
        var bodyBytes = Utf8NoBom.GetBytes(json);
        return WriteResponseUtf8Async(stream, status, bodyBytes, extraHeaders, ct);
    }

    private async Task WriteResponseUtf8Async(
        NetworkStream stream,
        string status,
        ReadOnlyMemory<byte> bodyBytes,
        IReadOnlyDictionary<string, string>? extraHeaders = null,
        CancellationToken ct = default)
    {
        var sb = new StringBuilder(256);
        sb.Append("HTTP/1.1 ").Append(status).Append("\r\n");
        sb.Append("Content-Type: application/json; charset=utf-8\r\n");
        sb.Append("Content-Length: ").Append(bodyBytes.Length).Append("\r\n");
        if (extraHeaders != null)
        {
            foreach (var kv in extraHeaders)
            {
                if (!string.IsNullOrWhiteSpace(kv.Key) && !string.IsNullOrWhiteSpace(kv.Value))
                    sb.Append(kv.Key).Append(": ").Append(kv.Value).Append("\r\n");
            }
        }
        sb.Append("Connection: close\r\n\r\n");
        var headerBytes = Encoding.ASCII.GetBytes(sb.ToString());
        int totalLen = headerBytes.Length + bodyBytes.Length;
        byte[] pooled = ArrayPool<byte>.Shared.Rent(totalLen);
        using var writeCts = ct.CanBeCanceled
            ? CancellationTokenSource.CreateLinkedTokenSource(_cts.Token, ct)
            : CancellationTokenSource.CreateLinkedTokenSource(_cts.Token);
        writeCts.CancelAfter(ResponseWriteTimeout);
        try
        {
            Buffer.BlockCopy(headerBytes, 0, pooled, 0, headerBytes.Length);
            bodyBytes.Span.CopyTo(pooled.AsSpan(headerBytes.Length, bodyBytes.Length));
            await stream.WriteAsync(pooled.AsMemory(0, totalLen), writeCts.Token).ConfigureAwait(false);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(pooled);
        }
    }

    public void Dispose()
    {
        _cts.Cancel();
        var listener = Interlocked.Exchange(ref _listener, null);
        try { listener?.Stop(); } catch { }
        _http.Dispose();
        _prewarmHttp.Dispose();
        _livenessHttp.Dispose();
        _clusterProxyHttp.Dispose();
        _clusterTrainHttp.Dispose();
        _clientConcurrencyGate.Dispose();
        _cts.Dispose();
    }
}
