using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

public sealed class JStackWorkflowCoordinator : IDisposable
{
    private sealed class RepoGraphSlot : IDisposable
    {
        public readonly SafeGraphHandle Handle;
        public readonly SemaphoreSlim Gate = new(1, 1);

        public RepoGraphSlot(SafeGraphHandle handle) => Handle = handle;

        public void Dispose()
        {
            Gate.Dispose();
            Handle.Dispose();
        }
    }

    private static readonly ConcurrentDictionary<string, (long Ticks, long Len, int Nodes, int Edges)> GraphCountsCache =
        new(StringComparer.OrdinalIgnoreCase);

    private const long TouchedPathRepoCacheTtlMs = 10_000;
    private static readonly ConcurrentDictionary<string, (long ExpiresTickMs, string GraphRepo, string GitRepo)> TouchedPathRepoCache =
        new(StringComparer.OrdinalIgnoreCase);

    private static readonly string[] UnsafeAutoGraphFragments =
    {
        @"\windows",
        @"\program files",
        @"\programdata",
        @"\appdata\",
        @"\.gemini",
        @"\.claude",
        @"\.codex",
        @"\.cursor",
        @"\.graphify",
        @"\local-aide\state",
        @"\node_modules"
    };

    private readonly StatsPoller _poller;
    private readonly SettingsStore _settingsStore;
    private readonly OfloConfigStore _ofloConfigStore;
    private readonly LocalAgentStopService _agentStopper;
    private readonly NativeTelemetryConfigDto _telemetryConfig;
    private readonly SemaphoreSlim _telemetryGate = new(1, 1);
    private readonly SemaphoreSlim _graphBuildConcurrencyGate = new(1, 1);
    private readonly ConcurrentDictionary<string, Lazy<RepoGraphSlot?>> _repoGraphs = new(StringComparer.OrdinalIgnoreCase);
    private readonly ConcurrentDictionary<string, byte> _autoGraphAttemptedRepos = new(StringComparer.OrdinalIgnoreCase);
    private readonly ConcurrentDictionary<string, byte> _graphBuildsInFlight = new(StringComparer.OrdinalIgnoreCase);
    private readonly CancellationTokenSource _cts = new();

    private SafeTelemetryHandle? _telemetryHandle;
    private Task? _loopTask;
    private long _revision;
    private volatile bool _isVisible = true;
    private int _pollInFlight;
    private int _started;
    private int _disposed;

    public event Action<WorkflowFleetSnapshot>? SnapshotUpdated;
    public WorkflowFleetSnapshot Latest { get; private set; } = WorkflowFleetSnapshot.Empty;

    public JStackWorkflowCoordinator(
        StatsPoller poller,
        SettingsStore settingsStore,
        NativeTelemetryConfigDto? telemetryConfig = null,
        OfloConfigStore? ofloConfigStore = null)
    {
        _poller = poller;
        _settingsStore = settingsStore;
        _ofloConfigStore = ofloConfigStore ?? new OfloConfigStore(settingsStore.StateDir);
        _agentStopper = new LocalAgentStopService();
        string userHome = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        _telemetryConfig = telemetryConfig ?? new NativeTelemetryConfigDto
        {
            LocalAideStateDir = Path.Combine(userHome, "local-aide", "state"),
            GraphifyHomeDir = Path.Combine(userHome, ".graphify"),
            AntigravityBrainDir = Path.Combine(userHome, ".gemini", "antigravity", "brain"),
            MaxLogLines = 120,
            WindowMinutes = 1440
        };
    }

    private volatile IReadOnlyList<ChatTabDescriptor>? _lastDiscoveredTabs;

    private static IReadOnlyList<ChatTabDescriptor> DiscoverActiveAntigravityChats(string? brainDir)
    {
        if (string.IsNullOrWhiteSpace(brainDir) || !Directory.Exists(brainDir))
            return Array.Empty<ChatTabDescriptor>();

        var nowUtc = DateTimeOffset.UtcNow;
        var cutoff = nowUtc.AddHours(-24);
        var activeCutoff = nowUtc.AddSeconds(-180);
        var candidates = new List<(string Id, string TranscriptPath, DateTimeOffset Mtime)>();

        try
        {
            foreach (string convDir in Directory.EnumerateDirectories(brainDir))
            {
                string id = Path.GetFileName(convDir);
                if (string.IsNullOrWhiteSpace(id)) continue;
                string transcript = Path.Combine(convDir, ".system_generated", "logs", "transcript.jsonl");
                if (!File.Exists(transcript)) continue;
                try
                {
                    var fi = new FileInfo(transcript);
                    if (fi.Length < 64) continue;
                    var mtime = new DateTimeOffset(fi.LastWriteTimeUtc, TimeSpan.Zero);
                    if (mtime < cutoff) continue;
                    candidates.Add((id, transcript, mtime));
                }
                catch { }
            }
        }
        catch { }

        if (candidates.Count == 0)
            return Array.Empty<ChatTabDescriptor>();

        candidates.Sort((a, b) => b.Mtime.CompareTo(a.Mtime));
        int limit = Math.Min(8, candidates.Count);
        var result = new List<ChatTabDescriptor>(limit);
        for (int i = 0; i < limit; i++)
        {
            var c = candidates[i];
            string shortId = c.Id.Length > 8 ? c.Id[..8] : c.Id;
            bool isActive = c.Mtime >= activeCutoff;
            result.Add(new ChatTabDescriptor(
                ChatId: c.Id,
                Host: ChatHostKind.Antigravity,
                HostBadge: "AGY",
                Title: $"Antigravity {shortId}",
                Preview: "",
                WorkspaceRoot: "",
                TranscriptPath: c.TranscriptPath,
                ParentConversationId: "",
                NestingDepth: 0,
                StepCount: 0,
                IsActive: isActive,
                IsOpenPresence: isActive,
                IsPinned: false,
                LastModifiedUtc: c.Mtime,
                AgentName: "Antigravity",
                ChildSubagents: Array.Empty<ChildSubagentNode>(),
                HarnessId: "antigravity"));
        }
        return result;
    }

    public void SetWindowVisibility(bool visible) => _isVisible = visible;

    public bool IsGraphifyBuildInFlight(string? repoRoot = null)
    {
        if (string.IsNullOrWhiteSpace(repoRoot))
            return !_graphBuildsInFlight.IsEmpty;
        return _graphBuildsInFlight.ContainsKey(WorkspacePathUtils.NormalizePath(repoRoot));
    }

    public async Task<LocalAgentStopResult> StopLocalAgentAsync(string? jobId, int? slotNumber, CancellationToken ct = default)
    {
        var res = await _agentStopper.StopSlotOrJobAsync(jobId, slotNumber, _poller, ct);
        SchedulePostStopPoll();
        return res;
    }

    public async Task<LocalAgentStopResult> StopAllLocalAgentsAsync(CancellationToken ct = default)
    {
        var res = await _agentStopper.StopAllAsync(_poller, ct);
        SchedulePostStopPoll();
        return res;
    }

    private void SchedulePostStopPoll()
    {
        if (Volatile.Read(ref _disposed) != 0) return;
        CancellationToken stopToken;
        try { stopToken = _cts.Token; }
        catch (ObjectDisposedException) { return; }

        _ = Task.Run(async () =>
        {
            if (stopToken.IsCancellationRequested || Volatile.Read(ref _disposed) != 0) return;
            try { await _poller.PollOnceAsync(); } catch { }
            if (stopToken.IsCancellationRequested || Volatile.Read(ref _disposed) != 0) return;
            try { await PollOnceAsync(stopToken); } catch { }
        }, stopToken);
    }

    public void Start()
    {
        if (Volatile.Read(ref _disposed) != 0) return;
        if (Interlocked.CompareExchange(ref _started, 1, 0) != 0) return;
        _loopTask = Task.Run(() => LoopAsync(_cts.Token));
    }

    public async Task<WorkflowFleetSnapshot> PollOnceAsync(CancellationToken ct = default)
    {
        if (Volatile.Read(ref _disposed) != 0)
            return Latest;
        if (Interlocked.CompareExchange(ref _pollInFlight, 1, 0) != 0)
            return Latest;
        try
        {
            var settings = _settingsStore.LoadSettings();
            var ofloConfig = _ofloConfigStore.Load();
            var stats = _poller.Latest;
            NativeGraphEngine.EnsureInitialized();

            NativeTelemetryRollupDto? rollup = null;
            await _telemetryGate.WaitAsync(ct);
            try
            {
                if (Volatile.Read(ref _disposed) != 0)
                    return Latest;

                if (NativeGraphEngine.IsAvailable)
                {
                    _telemetryHandle ??= NativeGraphEngine.OpenTelemetry(_telemetryConfig);
                }

                if (_telemetryHandle != null && !_telemetryHandle.IsInvalid)
                {
                    var discoveredChats = DiscoverActiveAntigravityChats(
                        !string.IsNullOrWhiteSpace(settings.AntigravityBrainPath)
                            ? settings.AntigravityBrainPath
                            : _telemetryConfig.AntigravityBrainDir);
                    var req = new NativeTelemetryPollRequestDto
                    {
                        NowUnixMs = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds(),
                        Chats = discoveredChats.Select(c => new NativeActiveChatInputDto
                        {
                            ChatId = c.ChatId,
                            Host = "antigravity",
                            Title = c.Title,
                            WorkspaceRoot = c.WorkspaceRoot,
                            TranscriptPath = c.TranscriptPath,
                            IsActive = c.IsActive,
                            LastModifiedMs = c.LastModifiedUtc.ToUnixTimeMilliseconds()
                        }).ToList()
                    };
                    rollup = NativeGraphEngine.PollTelemetry(_telemetryHandle, req);
                    _lastDiscoveredTabs = discoveredChats;
                }
            }
            finally
            {
                try { _telemetryGate.Release(); } catch (ObjectDisposedException) { }
            }

            // Graphify stays active in the backend stack: auto-index active workspace repos reported by Rust sessions.
            if (settings.GraphifyAutoIndexByDefault && rollup?.GraphifySessions is { Count: > 0 })
            {
                ScheduleAutoGraphifyBuildsForSessions(rollup.GraphifySessions);
            }

            var liveTabs = _lastDiscoveredTabs ?? Array.Empty<ChatTabDescriptor>();
            bool anyActiveChat = stats.ActiveSlots > 0 || liveTabs.Any(t => t.IsActive);
            var fleetTab = new ChatTabDescriptor(
                ChatTabDescriptor.FleetChatId,
                ChatHostKind.Fleet,
                "ALL",
                "FLEET",
                "",
                "",
                "",
                "",
                0,
                0,
                IsActive: anyActiveChat,
                IsOpenPresence: true,
                IsPinned: true,
                LastModifiedUtc: DateTimeOffset.UtcNow,
                AgentName: "",
                ChildSubagents: Array.Empty<ChildSubagentNode>());

            var allTabs = new List<ChatTabDescriptor>(1 + liveTabs.Count) { fleetTab };
            allTabs.AddRange(liveTabs);

            int connHarnessCount = ofloConfig.ConnectedHarnesses?.Count ?? 0;
            if (connHarnessCount == 0 && liveTabs.Count > 0)
                connHarnessCount = 1;

            var snap = BuildFleetSnapshot(
                Interlocked.Increment(ref _revision),
                stats,
                allTabs,
                rollup,
                NativeGraphEngine.IsAvailable,
                NativeGraphEngine.LastLoadError,
                settings: settings,
                ofloConfig: ofloConfig,
                graphifyBuilding: IsGraphifyBuildInFlight(),
                discoveredTelemetry: null,
                connectedHarnessesCount: connHarnessCount);

            Latest = snap;
            SnapshotUpdated?.Invoke(snap);
            return snap;
        }
        catch (Exception ex)
        {
            Debug.WriteLine($"[JStackWorkflowCoordinator] Poll error: {ex.Message}");
            return Latest;
        }
        finally
        {
            Interlocked.Exchange(ref _pollInFlight, 0);
        }
    }

    private void ScheduleAutoGraphifyBuildsForSessions(IReadOnlyList<GraphifySessionDto> sessions)
    {
        foreach (var sess in sessions)
        {
            if (sess == null || string.IsNullOrWhiteSpace(sess.RepoRoot))
                continue;

            string norm = WorkspacePathUtils.NormalizePath(sess.RepoRoot);
            if (HasGraphifyIndex(norm) || !IsSafeRepoForAutoGraphify(norm))
                continue;

            if (_autoGraphAttemptedRepos.ContainsKey(norm))
                continue;

            _ = Task.Run(() => TriggerGraphifyBuildAsync(norm, _cts.Token));
        }
    }

    /// <summary>
    /// Automatically builds <c>graphify-out/graph.json</c> for an active workspace repo once per repo per session.
    /// Throttled (single concurrent build), non-blocking when invoked in background, and a safe no-op if
    /// Graphify Python is unavailable or <paramref name="repoRoot"/> is a temp/system/home directory.
    /// </summary>
    public async Task<bool> TriggerGraphifyBuildAsync(string repoRoot, CancellationToken ct = default)
    {
        if (Volatile.Read(ref _disposed) != 0)
            return false;

        string norm = WorkspacePathUtils.NormalizePath(repoRoot);
        if (!IsSafeRepoForAutoGraphify(norm))
            return false;

        if (HasGraphifyIndex(norm))
            return false;

        if (!_autoGraphAttemptedRepos.TryAdd(norm, 1))
            return false;

        string? pyExe = ResolveVerifiedGraphifyPythonPath();
        if (string.IsNullOrWhiteSpace(pyExe))
            return false;

        if (!_graphBuildsInFlight.TryAdd(norm, 1))
            return false;

        try
        {
            using var gateCts = CancellationTokenSource.CreateLinkedTokenSource(ct, _cts.Token);
            await _graphBuildConcurrencyGate.WaitAsync(gateCts.Token);
            try
            {
                if (Volatile.Read(ref _disposed) != 0)
                    return false;
                if (HasGraphifyIndex(norm))
                    return true;

                using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(ct, _cts.Token);
                linkedCts.CancelAfter(TimeSpan.FromMinutes(3));

                var psi = new ProcessStartInfo
                {
                    FileName = pyExe,
                    Arguments = "-m graphify auto refresh",
                    WorkingDirectory = norm,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true
                };

                string ofloRepo = _ofloConfigStore.ResolveRepoRoot();
                string vendoredGraphifyDir = Path.Combine(ofloRepo, "graphify");
                if (File.Exists(Path.Combine(vendoredGraphifyDir, "graphify", "__init__.py")))
                {
                    string existingPyPath = Environment.GetEnvironmentVariable("PYTHONPATH") ?? "";
                    psi.Environment["PYTHONPATH"] = string.IsNullOrWhiteSpace(existingPyPath)
                        ? vendoredGraphifyDir
                        : vendoredGraphifyDir + Path.PathSeparator + existingPyPath;
                }

                using var proc = Process.Start(psi);
                if (proc == null) return false;

                var stdoutTask = proc.StandardOutput.ReadToEndAsync();
                var stderrTask = proc.StandardError.ReadToEndAsync();
                try
                {
                    await proc.WaitForExitAsync(linkedCts.Token);
                }
                catch (OperationCanceledException)
                {
                    try { if (!proc.HasExited) proc.Kill(entireProcessTree: true); } catch { }
                    await ObserveProcessPipesAsync(stdoutTask, stderrTask, 500);
                    return false;
                }

                await ObserveProcessPipesAsync(stdoutTask, stderrTask, 2000);
                bool built = proc.ExitCode == 0 && HasGraphifyIndex(norm);
                if (built)
                    TouchedPathRepoCache.Clear();
                return built;
            }
            finally
            {
                try { _graphBuildConcurrencyGate.Release(); } catch (ObjectDisposedException) { }
            }
        }
        catch
        {
            return false;
        }
        finally
        {
            _graphBuildsInFlight.TryRemove(norm, out _);
        }
    }

    public static bool IsSafeRepoForAutoGraphify(string? repoRoot)
    {
        if (string.IsNullOrWhiteSpace(repoRoot)) return false;
        string norm = WorkspacePathUtils.NormalizePath(repoRoot);
        if (norm.Length <= 3 || !Directory.Exists(norm)) return false;

        string userHome = WorkspacePathUtils.NormalizePath(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile));
        if (string.Equals(norm, userHome, StringComparison.OrdinalIgnoreCase))
            return false;

        string tempRoot = WorkspacePathUtils.NormalizePath(Path.GetTempPath());
        if (!string.IsNullOrWhiteSpace(tempRoot)
            && (string.Equals(norm, tempRoot, StringComparison.OrdinalIgnoreCase)
                || norm.StartsWith(tempRoot + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase)))
        {
            return false;
        }

        string lower = norm.ToLowerInvariant();
        foreach (string frag in UnsafeAutoGraphFragments)
        {
            if (lower.Contains(frag, StringComparison.Ordinal))
                return false;
        }

        try
        {
            if (Directory.Exists(Path.Combine(norm, ".git")) || File.Exists(Path.Combine(norm, ".git")))
                return true;
            // Allow non-empty project workspaces with real files/subdirectories
            return Directory.EnumerateFileSystemEntries(norm).Take(1).Any();
        }
        catch
        {
            return false;
        }
    }

    internal static bool HasGraphifyPackage(string? pyExePath)
    {
        try
        {
            if (string.IsNullOrWhiteSpace(pyExePath) || !File.Exists(pyExePath)) return false;
            string? pyDir = Path.GetDirectoryName(pyExePath);
            if (string.IsNullOrWhiteSpace(pyDir)) return false;
            string[] siteDirs =
            {
                Path.Combine(pyDir, "Lib", "site-packages"),
                Path.Combine(Directory.GetParent(pyDir)?.FullName ?? "", "Lib", "site-packages")
            };
            foreach (string site in siteDirs)
            {
                if (string.IsNullOrWhiteSpace(site) || !Directory.Exists(site)) continue;
                if (Directory.Exists(Path.Combine(site, "graphify"))) return true;
                if (Directory.EnumerateFileSystemEntries(site, "*graphify*").Any()) return true;
            }
        }
        catch { }
        return false;
    }

    public string? ResolveVerifiedGraphifyPythonPath()
    {
        var settings = _settingsStore.LoadSettings();
        string repoRoot = _ofloConfigStore.ResolveRepoRoot();
        var (path, verified) = PythonLocator.ResolveGraphifyPython(settings.GraphifyPythonPath, repoRoot);
        return verified ? path : null;
    }

    public async Task<GraphProjectionDto> ProjectGraphAsync(
        string repoRoot,
        GraphProjectionRequestDto request,
        CancellationToken ct = default)
    {
        if (Volatile.Read(ref _disposed) != 0)
            return GraphProjectionDto.Empty("disposed", "Workflow coordinator disposed.", repoRoot);

        if (string.IsNullOrWhiteSpace(repoRoot))
            return GraphProjectionDto.Empty("no_repo");

        NativeGraphEngine.EnsureInitialized();
        if (!NativeGraphEngine.IsAvailable)
            return GraphProjectionDto.Empty("error", $"Rust engine unavailable: {NativeGraphEngine.LastLoadError}", repoRoot);

        string norm = WorkspacePathUtils.NormalizePath(repoRoot);
        var lazySlot = _repoGraphs.GetOrAdd(norm, static key => new Lazy<RepoGraphSlot?>(() =>
        {
            var h = NativeGraphEngine.OpenGraph(key);
            return h != null ? new RepoGraphSlot(h) : null;
        }, LazyThreadSafetyMode.ExecutionAndPublication));

        RepoGraphSlot? slot = lazySlot.Value;
        if (slot == null)
        {
            _repoGraphs.TryRemove(new KeyValuePair<string, Lazy<RepoGraphSlot?>>(norm, lazySlot));
            return GraphProjectionDto.Empty("error", "Failed to open Rust graph handle", norm);
        }

        try
        {
            await slot.Gate.WaitAsync(ct);
        }
        catch (ObjectDisposedException)
        {
            return GraphProjectionDto.Empty("disposed", "Graph handle disposed.", norm);
        }

        try
        {
            if (Volatile.Read(ref _disposed) != 0)
                return GraphProjectionDto.Empty("disposed", "Workflow coordinator disposed.", norm);
            return await Task.Run(() => NativeGraphEngine.ProjectGraph(slot.Handle, request), ct);
        }
        finally
        {
            try { slot.Gate.Release(); } catch (ObjectDisposedException) { }
        }
    }

    public string ResolveGraphifyPythonPath()
    {
        string? verified = ResolveVerifiedGraphifyPythonPath();
        if (!string.IsNullOrWhiteSpace(verified))
            return verified;

        var settings = _settingsStore.LoadSettings();
        if (!string.IsNullOrWhiteSpace(settings.GraphifyPythonPath) && File.Exists(settings.GraphifyPythonPath))
            return settings.GraphifyPythonPath;

        return "python";
    }

    public async Task<(bool Ok, string Message)> RefreshGraphifyAstAsync(string repoRoot, CancellationToken ct = default)
    {
        if (Volatile.Read(ref _disposed) != 0)
            return (false, "Workflow coordinator disposed.");
        if (string.IsNullOrWhiteSpace(repoRoot) || !Directory.Exists(repoRoot))
            return (false, "Workspace directory does not exist.");

        string pyExe = ResolveGraphifyPythonPath();
        try
        {
            using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(ct, _cts.Token);
            linkedCts.CancelAfter(TimeSpan.FromMinutes(3));

            var psi = new ProcessStartInfo
            {
                FileName = pyExe,
                Arguments = "-m graphify auto refresh",
                WorkingDirectory = repoRoot,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            };
            using var proc = Process.Start(psi);
            if (proc == null) return (false, "Failed to start python process.");
            var stdoutTask = proc.StandardOutput.ReadToEndAsync();
            var stderrTask = proc.StandardError.ReadToEndAsync();
            try
            {
                await proc.WaitForExitAsync(linkedCts.Token);
            }
            catch (OperationCanceledException)
            {
                try { if (!proc.HasExited) proc.Kill(entireProcessTree: true); } catch { }
                await ObserveProcessPipesAsync(stdoutTask, stderrTask, 500);
                return (false, ct.IsCancellationRequested ? "Graphify AST refresh canceled." : "Graphify AST refresh timed out.");
            }

            await ObserveProcessPipesAsync(stdoutTask, stderrTask, 2000);
            string stderr = stderrTask.IsCompletedSuccessfully ? stderrTask.Result : "";
            if (proc.ExitCode == 0)
            {
                TouchedPathRepoCache.Clear();
                return (true, "Graphify AST refreshed.");
            }
            return (false, string.IsNullOrWhiteSpace(stderr) ? $"Exit {proc.ExitCode}" : stderr.Trim());
        }
        catch (Exception ex)
        {
            return (false, ex.Message);
        }
    }

    private static async Task ObserveProcessPipesAsync(Task<string> stdoutTask, Task<string> stderrTask, int drainTimeoutMs)
    {
        try
        {
            await Task.WhenAny(Task.WhenAll(stdoutTask, stderrTask), Task.Delay(drainTimeoutMs));
        }
        catch { }

        ObservePipeTask(stdoutTask);
        ObservePipeTask(stderrTask);
    }

    private static void ObservePipeTask(Task<string> task)
    {
        if (task.IsFaulted)
        {
            _ = task.Exception;
        }
        else if (!task.IsCompleted)
        {
            _ = task.ContinueWith(
                static t => _ = t.Exception,
                CancellationToken.None,
                TaskContinuationOptions.OnlyOnFaulted | TaskContinuationOptions.ExecuteSynchronously,
                TaskScheduler.Default);
        }
    }

    public static bool OpenGraphHtml(string htmlPath)
    {
        if (string.IsNullOrWhiteSpace(htmlPath) || !File.Exists(htmlPath))
            return false;
        try
        {
            using var _ = Process.Start(new ProcessStartInfo(htmlPath) { UseShellExecute = true });
            return true;
        }
        catch
        {
            return false;
        }
    }

    internal static WorkflowFleetSnapshot BuildFleetSnapshot(
        long revision,
        StatsSnapshot stats,
        IReadOnlyList<ChatTabDescriptor> tabs,
        NativeTelemetryRollupDto? rollup,
        bool engineAvailable,
        string engineError,
        AppSettings? settings = null,
        OfloConfig? ofloConfig = null,
        bool graphifyBuilding = false,
        IReadOnlyDictionary<string, PerChatTelemetryDto>? discoveredTelemetry = null,
        int? connectedHarnessesCount = null,
        ControlPlaneSnapshot? controlSnapshot = null)
    {
        var effectiveSettings = settings ?? AppSettings.Default;
        var supDto = rollup?.Supervisor ?? new SupervisorRollupDto();
        var train = stats.TrainingStatus;
        string trainState = (train?.State ?? "idle").Trim().ToLowerInvariant();
        bool trainingLockout = stats.ServerOnline
            && (stats.ActiveLocked
                || stats.PidAlive
                || (train?.ClusterTrainingActive == true && (trainState == "running" || trainState == "evaluating"))
                || (stats.RouterStatus?.Locked == true && (stats.RouterStatus.LockReason ?? "").Contains("train", StringComparison.OrdinalIgnoreCase)));
        bool quietLockout = false;

        string loraVer = !string.IsNullOrWhiteSpace(train?.ActiveVersion)
            ? train!.ActiveVersion
            : (!string.IsNullOrWhiteSpace(supDto.ActiveModelVersion) ? supDto.ActiveModelVersion : "base");
        string rejStreak = $"{train?.ConsecutiveRejections ?? 0}/{Math.Max(1, train?.MaxConsecutiveRejections ?? 3)}";
        double vramPct = (stats.Gpu.Available && stats.Gpu.VramTotalMb > 0)
            ? (stats.Gpu.VramUsedMb * 100.0 / stats.Gpu.VramTotalMb)
            : 0.0;
        string gpuSummary = stats.Gpu.Available
            ? (stats.Gpu.UtilizationPct == 0 && vramPct >= 40
                ? $"GPU 0% compute (idle in VRAM {vramPct:0}%) · {stats.Gpu.TempC:0.#}°C · {stats.Gpu.VramUsedMb / 1024.0:0.0}/{stats.Gpu.VramTotalMb / 1024.0:0.0}GB"
                : $"GPU {stats.Gpu.UtilizationPct}% compute · VRAM {vramPct:0}% ({stats.Gpu.VramUsedMb / 1024.0:0.0}/{stats.Gpu.VramTotalMb / 1024.0:0.0}GB) · {stats.Gpu.TempC:0.#}°C")
            : "GPU unavailable";

        bool isClientUnpaired = ofloConfig != null
            && OfloConfigStore.ResolveEngineTargetMode(ofloConfig) == EngineTargetMode.ClientUnpaired;
        var effectiveCtrlSnap = controlSnapshot ?? App.Instance?.StatsPoller?.LatestControlSnapshot;
        bool ownsLocalForAlert = Domain.ControlPlaneRoleExtensions.FromOfloConfig(ofloConfig).OwnsLocalInference();
        bool isStartingEngineForAlert = ownsLocalForAlert && (effectiveCtrlSnap?.IsStartingEngine == true);
        string remoteHostForAlert = ofloConfig?.LanHost?.HostName ?? ofloConfig?.LanHost?.Ip ?? stats.ServerHost ?? "";
        SupervisorAlertTrigger? alert = ComputeSupervisorAlert(
            supDto, trainingLockout, quietLockout, trainState, stats.ServerOnline,
            isClientUnpaired: isClientUnpaired,
            ownsLocalInference: ownsLocalForAlert,
            isStartingEngine: isStartingEngineForAlert,
            remoteHostLabel: remoteHostForAlert,
            connectionState: App.Instance?.StatsPoller?.LatestConnectionHealth?.State);

        var perChatMap = (rollup?.PerChat ?? new List<PerChatTelemetryDto>())
            .GroupBy(c => c.ChatId, StringComparer.OrdinalIgnoreCase)
            .ToDictionary(g => g.Key, g => g.First(), StringComparer.OrdinalIgnoreCase);

        if (discoveredTelemetry != null)
        {
            foreach (var kv in discoveredTelemetry)
            {
                if (!perChatMap.ContainsKey(kv.Key))
                    perChatMap[kv.Key] = kv.Value;
            }
        }

        // Compute relevant live Supervisor Rail telemetry fields
        var (offloadedCallsToday, savedTokensToday, avoidedCloudUsdToday) = ComputeTodayOffloadTotals(stats, effectiveSettings);
        string activeModelDisplay = ResolveActiveModelDisplay(stats, ofloConfig, supDto);
        bool ownsLocal = Domain.ControlPlaneRoleExtensions.FromOfloConfig(ofloConfig).OwnsLocalInference();
        bool startingEngine = ownsLocal && effectiveCtrlSnap?.IsStartingEngine == true;
        string routerStatusLabel = isClientUnpaired
            ? "UNPAIRED"
            : (startingEngine ? "STARTING ENGINE..." : (stats.ServerOnline ? "ONLINE" : (ownsLocal ? "ENGINE STOPPED" : "OFFLINE")));
        string activeSlotsSummary = BuildActiveSlotsSummary(stats, ofloConfig, isClientUnpaired);

        string primaryRepo = ResolvePrimaryRepoForFleet(tabs, perChatMap);
        bool graphifyAutoEnabled = effectiveSettings.GraphifyAutoIndexByDefault;
        var (graphifyStatusLabel, graphifySummary) = BuildGraphifySupervisorStatus(primaryRepo, graphifyAutoEnabled, graphifyBuilding);

        int activeHarnesses = tabs
            .Where(t => !t.IsFleet && t.IsActive)
            .Select(ResolveTabHarnessId)
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .Count();
        int connCount = connectedHarnessesCount ?? (ofloConfig?.ConnectedHarnesses?.Count ?? 0);
        string connectedHarnessesSummary = $"{connCount} connected · {activeHarnesses} active";

        string mtpSummary = "";
        var mtp = stats.RouterStatus?.Mtp;
        if (mtp != null && mtp.Active)
        {
            string modeLabel = string.Equals(mtp.SpecType, "draft-mtp", StringComparison.OrdinalIgnoreCase)
                ? "MTP"
                : (string.IsNullOrWhiteSpace(mtp.SpecType) ? "MTP" : mtp.SpecType);
            mtpSummary = mtp.DraftStepsTotal > 0
                ? $"{modeLabel} · {mtp.TokensPerStep:0.0} tok/step ({mtp.Pos0AcceptPct:0}% pos-0)"
                : $"{modeLabel} ready";
        }
        else if (ofloConfig?.ActiveModel?.Capabilities?.SupportsDraftMtp == true && stats.ServerOnline)
        {
            mtpSummary = "MTP ready";
        }

        var supervisor = new SupervisorRailState(
            TotalHookBlocks: supDto.TotalHookBlocks,
            BlocksByHook: new Dictionary<string, long>(supDto.BlocksByHook),
            LastHookBlock: supDto.LastHookBlock,
            LastHookAgeSec: supDto.LastHookAgeSec,
            LocalAideCircuit: supDto.LocalAideCircuit,
            TrainingLockout: trainingLockout,
            QuietHoursLockout: quietLockout,
            ServerOnline: stats.ServerOnline,
            ServerHost: stats.ServerHost ?? "",
            ActiveLoraVersion: loraVer,
            TrainingState: trainState,
            RejectionStreak: rejStreak,
            GpuSummary: gpuSummary,
            RouterQueueDepth: stats.RouterStatus?.QueueDepth ?? 0,
            ToolCacheFiles: supDto.ToolCacheFiles,
            ActiveAlert: alert,
            OffloadedCallsToday: offloadedCallsToday,
            SavedTokensToday: savedTokensToday,
            AvoidedCloudUsdToday: avoidedCloudUsdToday,
            ActiveModelDisplay: activeModelDisplay,
            ActiveSlotsSummary: activeSlotsSummary,
            RouterStatusLabel: routerStatusLabel,
            GraphifyAutoEnabled: graphifyAutoEnabled,
            GraphifyStatusLabel: graphifyStatusLabel,
            GraphifySummary: graphifySummary,
            ConnectedHarnessesSummary: connectedHarnessesSummary,
            MtpSummary: mtpSummary);

        var activeRepoCounts = tabs
            .Where(t => !t.IsFleet && t.IsActive && !string.IsNullOrWhiteSpace(t.WorkspaceRoot))
            .GroupBy(t => NormalizeComparablePath(t.WorkspaceRoot), StringComparer.OrdinalIgnoreCase)
            .ToDictionary(g => g.Key, g => g.Count(), StringComparer.OrdinalIgnoreCase);

        var byChat = new Dictionary<string, WorkflowChatSnapshot>(StringComparer.OrdinalIgnoreCase);
        var zeroLlmDto = rollup?.ZeroLlm ?? new ZeroLlmRollupDto();
        var zeroLlm = new ZeroLlmToolsState(
            zeroLlmDto.ParserCalls,
            zeroLlmDto.ParserTokensSaved,
            zeroLlmDto.SkeletonCalls,
            zeroLlmDto.RepomapCalls,
            zeroLlmDto.ReadSmartZeroLlmCalls,
            zeroLlmDto.FastDirectCalls,
            zeroLlmDto.TriageDirectCalls,
            zeroLlmDto.PostCompressCalls,
            supDto.ToolCacheFiles,
            zeroLlmDto.CacheHits,
            zeroLlmDto.TotalLocalCalls > 0 ? (zeroLlmDto.CacheHits * 100.0 / zeroLlmDto.TotalLocalCalls) : stats.CacheHitRatePct,
            zeroLlmDto.GraphifyQueriedSessions,
            zeroLlmDto.GraphifyFullReads,
            supDto.TotalHookBlocks);

        foreach (var tab in tabs)
        {
            perChatMap.TryGetValue(tab.ChatId, out var chatTel);
            var cloudLead = BuildCloudLead(tab, tabs, chatTel, perChatMap);
            var localSlots = BuildFiveSlots(tab, stats, rollup?.LocalAgents, supDto.SlotLocksActive, chatTel, activeRepoCounts, trainingLockout, quietLockout, ofloConfig, isClientUnpaired);
            var activeLeads = BuildActiveCloudLeads(tab, tabs, stats, rollup?.LocalAgents, localSlots, perChatMap);
            var touchedFiles = BuildTouchedFiles(tab, chatTel, rollup?.LocalAgents);
            var logs = BuildChatLogs(tab, chatTel, rollup?.FleetLogs);

            string resolvedRepo = ResolveRepoRoot(tab, tabs, chatTel, touchedFiles);
            bool hasGraph = HasGraphifyIndex(resolvedRepo);
            var verifyFooter = new ReturnVerifyState(
                tab.IsActive ? "ACTIVE" : (stats.ServerOnline ? "STANDBY" : "OFFLINE"),
                touchedFiles.Count,
                stats.TotalTokensSaved,
                resolvedRepo,
                hasGraph);

            string repoShort = string.IsNullOrWhiteSpace(resolvedRepo) ? "~" : Path.GetFileName(resolvedRepo);
            string cmdLine = $"~/{repoShort} $ oflo --fleet --model {activeModelDisplay}";

            int busySlots = localSlots.Count(s => s.IsActive);
            string statusLine = $"local-aide [{busySlots}/{Math.Max(1, localSlots.Count)} active · {stats.CurrentTps:0.0} t/s]   " +
                                $"0-llm [{zeroLlm.ParserCalls + zeroLlm.FastDirectCalls + zeroLlm.TriageDirectCalls}]   " +
                                $"gpu [{(stats.Gpu.Available ? $"{stats.Gpu.UtilizationPct}%" : "n/a")}]";

            byChat[tab.ChatId] = new WorkflowChatSnapshot(
                tab,
                supervisor,
                cloudLead,
                localSlots,
                zeroLlm,
                verifyFooter,
                touchedFiles,
                logs,
                cmdLine,
                statusLine,
                activeLeads);
        }

        return new WorkflowFleetSnapshot(
            revision,
            DateTimeOffset.UtcNow,
            engineAvailable,
            engineError,
            supervisor,
            tabs,
            byChat);
    }

    private static (int CallsToday, long SavedTokensToday, decimal AvoidedCloudUsdToday) ComputeTodayOffloadTotals(
        StatsSnapshot stats,
        AppSettings settings)
    {
        var todayLocal = DateOnly.FromDateTime(DateTimeOffset.UtcNow.ToLocalTime().Date);
        int todayCalls = 0;
        long todaySavedFromRecent = 0;
        decimal todayAvoidedExact = 0m;
        bool hasExactStamp = false;

        foreach (var ev in stats.RecentJobs ?? new List<TelemetryEvent>())
        {
            if (!TelemetryStore.IsCountableForSavings(ev)) continue;

            bool isToday = string.IsNullOrWhiteSpace(ev.Ts)
                || (DateTimeOffset.TryParse(ev.Ts, CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal, out var evTs)
                    && DateOnly.FromDateTime(evTs.ToLocalTime().Date) == todayLocal);
            if (!isToday) continue;

            todayCalls++;
            todaySavedFromRecent += TelemetryStore.ComputeNetCloudTokensSaved(ev);
            if (ev.AvoidedCloudUsd.HasValue && ev.AvoidedCloudUsd.Value > 0m)
            {
                todayAvoidedExact += ev.AvoidedCloudUsd.Value;
                hasExactStamp = true;
            }
        }

        int callsToday = todayCalls > 0
            ? todayCalls
            : (stats.TodayTokensSaved > 0 ? Math.Max(stats.ActiveJobs?.Count ?? 0, stats.TotalCalls) : 0);
        long savedToday = Math.Max(stats.TodayTokensSaved, todaySavedFromRecent);

        decimal avoidedUsd = hasExactStamp
            ? Math.Round(todayAvoidedExact, 4, MidpointRounding.AwayFromZero)
            : (savedToday > 0
                ? Math.Round(PricingTable.ComputeLocalAvoidedCloudCostUsd(
                    savedToday, 0, 0,
                    settings.LocalSavingsInputRatePer1M,
                    settings.LocalSavingsOutputRatePer1M), 4, MidpointRounding.AwayFromZero)
                : 0m);

        return (callsToday, savedToday, avoidedUsd);
    }

    private static string ResolveActiveModelDisplay(StatsSnapshot stats, OfloConfig? ofloConfig, SupervisorRollupDto supDto)
    {
        var loaded = stats.LoadedModels?.FirstOrDefault(m => !string.IsNullOrWhiteSpace(m.Name))?.Name;
        if (!string.IsNullOrWhiteSpace(loaded)) return loaded.Trim();

        if (!string.IsNullOrWhiteSpace(ofloConfig?.ActiveModel?.Tag))
            return ofloConfig!.ActiveModel.Tag.Trim();

        if (!string.IsNullOrWhiteSpace(stats.TrainingStatus?.BaseModelTag))
            return stats.TrainingStatus.BaseModelTag.Trim();

        if (!string.IsNullOrWhiteSpace(supDto.ActiveModelName))
            return supDto.ActiveModelName.Trim();

        return "none";
    }

    internal static int ResolveDisplaySlotCount(StatsSnapshot stats, OfloConfig? ofloConfig)
    {
        // When the user explicitly chose Manual slots (e.g. 4 slots), honor that selection immediately
        // on the Workflow Graph instead of letting a stale router heartbeat clamp the display back to 1.
        if (ofloConfig?.Slots?.Mode == SlotAllocationMode.Manual
            && ofloConfig.Slots.ManualCount is >= 1 and <= 8)
        {
            return ofloConfig.Slots.ManualCount;
        }
        if (stats.MaxSlots is > 0 and <= 8)
            return stats.MaxSlots;
        if (ofloConfig?.Slots?.ResolvedCount is > 0 and <= 8)
            return ofloConfig.Slots.ResolvedCount;
        if (stats.RouterStatus?.MaxSlots is > 0 and <= 8)
            return stats.RouterStatus.MaxSlots;
        return 4;
    }

    private static string BuildActiveSlotsSummary(StatsSnapshot stats, OfloConfig? ofloConfig, bool isClientUnpaired)
    {
        if (isClientUnpaired) return "unpaired";

        int maxSlots = ResolveDisplaySlotCount(stats, ofloConfig);

        int routerBusy = stats.RouterStatus?.Slots?.Count(s => s.Busy) ?? 0;
        int busySlots = Math.Clamp(
            Math.Max(Math.Max(stats.ActiveSlots, stats.ActiveJobs?.Count ?? 0), routerBusy),
            0, maxSlots);

        if (!stats.ServerOnline && busySlots == 0)
            return $"0/{maxSlots} offline";

        if (busySlots > 0)
        {
            double tps = stats.CurrentTps > 0.05
                ? stats.CurrentTps
                : (stats.ActiveJobs?.Where(j => j.LiveTps > 0.05).Sum(j => j.LiveTps) ?? 0.0);
            return tps > 0.05
                ? $"{busySlots}/{maxSlots} busy · {tps.ToString("0.0", CultureInfo.InvariantCulture)} t/s"
                : $"{busySlots}/{maxSlots} busy";
        }

        return $"0/{maxSlots} idle";
    }

    private static string ResolvePrimaryRepoForFleet(
        IReadOnlyList<ChatTabDescriptor> tabs,
        Dictionary<string, PerChatTelemetryDto> perChatMap)
    {
        var activeWithGraph = tabs.FirstOrDefault(t => !t.IsFleet && t.IsActive && HasGraphifyIndex(t.WorkspaceRoot));
        if (activeWithGraph != null) return WorkspacePathUtils.NormalizePath(activeWithGraph.WorkspaceRoot);

        var activeWithRepo = tabs.FirstOrDefault(t => !t.IsFleet && t.IsActive && !string.IsNullOrWhiteSpace(t.WorkspaceRoot));
        if (activeWithRepo != null) return WorkspacePathUtils.NormalizePath(activeWithRepo.WorkspaceRoot);

        var anyWithGraph = tabs.FirstOrDefault(t => !t.IsFleet && HasGraphifyIndex(t.WorkspaceRoot));
        if (anyWithGraph != null) return WorkspacePathUtils.NormalizePath(anyWithGraph.WorkspaceRoot);

        var anyWithRepo = tabs.FirstOrDefault(t => !t.IsFleet && !string.IsNullOrWhiteSpace(t.WorkspaceRoot));
        if (anyWithRepo != null) return WorkspacePathUtils.NormalizePath(anyWithRepo.WorkspaceRoot);

        foreach (var tel in perChatMap.Values)
        {
            if (!string.IsNullOrWhiteSpace(tel.GraphifySession?.RepoRoot))
                return WorkspacePathUtils.NormalizePath(tel.GraphifySession!.RepoRoot);
        }

        return "";
    }

    private static (string StatusLabel, string Summary) BuildGraphifySupervisorStatus(
        string primaryRepo,
        bool autoEnabled,
        bool building)
    {
        if (building)
            return ("BUILDING", "indexing AST graph...");

        if (!string.IsNullOrWhiteSpace(primaryRepo) && HasGraphifyIndex(primaryRepo))
        {
            var counts = TryReadGraphifyCounts(primaryRepo);
            string summary = counts.HasValue
                ? $"{counts.Value.Nodes.ToString("N0", CultureInfo.InvariantCulture)} nodes · {counts.Value.Edges.ToString("N0", CultureInfo.InvariantCulture)} edges"
                : "graph indexed";
            return ("INDEXED", summary);
        }

        if (autoEnabled)
            return (!string.IsNullOrWhiteSpace(primaryRepo) ? "READY" : "STANDBY", "auto-index ready");

        return ("STANDBY", "auto-index off");
    }

    internal static (int Nodes, int Edges)? TryReadGraphifyCounts(string? repoRoot)
    {
        if (string.IsNullOrWhiteSpace(repoRoot)) return null;
        string norm = WorkspacePathUtils.NormalizePath(repoRoot);

        // 1. Fast path: read tiny graphify-out/auto_state.json
        string statePath = Path.Combine(norm, "graphify-out", "auto_state.json");
        if (File.Exists(statePath))
        {
            try
            {
                var fi = new FileInfo(statePath);
                if (GraphCountsCache.TryGetValue(statePath, out var cached)
                    && cached.Ticks == fi.LastWriteTimeUtc.Ticks && cached.Len == fi.Length)
                {
                    return (cached.Nodes, cached.Edges);
                }
                using var doc = JsonDocument.Parse(File.ReadAllText(statePath, Encoding.UTF8));
                if (doc.RootElement.TryGetProperty("stats", out var statsEl) && statsEl.ValueKind == JsonValueKind.Object)
                {
                    int nodes = statsEl.TryGetProperty("nodes", out var nEl) && nEl.TryGetInt32(out int n) ? n : 0;
                    int edges = statsEl.TryGetProperty("edges", out var eEl) && eEl.TryGetInt32(out int e) ? e : 0;
                    if (nodes > 0 || edges > 0)
                    {
                        GraphCountsCache[statePath] = (fi.LastWriteTimeUtc.Ticks, fi.Length, nodes, edges);
                        return (nodes, edges);
                    }
                }
            }
            catch { }
        }

        // 2. Fallback: read graphify-out/graph.json (bounded size & cached by mtime+len)
        string graphPath = Path.Combine(norm, "graphify-out", "graph.json");
        if (File.Exists(graphPath))
        {
            try
            {
                var fi = new FileInfo(graphPath);
                if (GraphCountsCache.TryGetValue(graphPath, out var cached)
                    && cached.Ticks == fi.LastWriteTimeUtc.Ticks && cached.Len == fi.Length)
                {
                    return (cached.Nodes, cached.Edges);
                }
                if (fi.Length <= 20L * 1024 * 1024)
                {
                    using var doc = JsonDocument.Parse(File.ReadAllText(graphPath, Encoding.UTF8));
                    var root = doc.RootElement;
                    int nodes = root.TryGetProperty("nodes", out var nArr) && nArr.ValueKind == JsonValueKind.Array ? nArr.GetArrayLength() : 0;
                    int edges = root.TryGetProperty("links", out var lArr) && lArr.ValueKind == JsonValueKind.Array
                        ? lArr.GetArrayLength()
                        : (root.TryGetProperty("edges", out var eArr) && eArr.ValueKind == JsonValueKind.Array ? eArr.GetArrayLength() : 0);
                    GraphCountsCache[graphPath] = (fi.LastWriteTimeUtc.Ticks, fi.Length, nodes, edges);
                    return (nodes, edges);
                }
            }
            catch { }
        }

        return null;
    }

    internal static SupervisorAlertTrigger? ComputeSupervisorAlert(
        SupervisorRollupDto sup,
        bool trainingLockout,
        bool quietLockout,
        string trainState,
        bool serverOnline,
        bool isClientUnpaired = false,
        bool ownsLocalInference = false,
        bool isStartingEngine = false,
        string remoteHostLabel = "",
        ClusterConnectionState? connectionState = null)
    {
        if (string.Equals(trainState, "paused_rejections", StringComparison.OrdinalIgnoreCase))
            return new SupervisorAlertTrigger("REJECTION PAUSE", "Continuous LoRA paused after max rejections", "danger", 3);
        if (trainingLockout)
            return new SupervisorAlertTrigger("TRAINING LOCKOUT", "Local AI paused while GPU training runs", "warning", 3);
        if (quietLockout)
            return new SupervisorAlertTrigger("SCHEDULE LOCKOUT", "Scheduled training window active", "warning", 3);
        if (string.Equals(sup.LocalAideCircuit.State, "open", StringComparison.OrdinalIgnoreCase))
            return new SupervisorAlertTrigger("LOCAL CB OPEN", $"Cooldown {sup.LocalAideCircuit.RemainingSec}s ({sup.LocalAideCircuit.LastError})", "danger", 3);
        if (isStartingEngine)
            return new SupervisorAlertTrigger("STARTING ENGINE", "Starting local inference engine...", "warning", 2);
        if (!ownsLocalInference && connectionState == ClusterConnectionState.Reconnecting)
        {
            string reconnectTarget = string.IsNullOrWhiteSpace(remoteHostLabel) ? "Main Server" : remoteHostLabel.Trim();
            return new SupervisorAlertTrigger("RECONNECTING", $"Reconnecting to {reconnectTarget} · trying backup routes...", "warning", 2);
        }
        if (!ownsLocalInference && connectionState == ClusterConnectionState.AuthRejected)
        {
            string authTarget = string.IsNullOrWhiteSpace(remoteHostLabel) ? "Main Server" : remoteHostLabel.Trim();
            return new SupervisorAlertTrigger("RE-PAIR REQUIRED", $"Pairing token rejected by {authTarget} · re-pair in Settings → Network & Cluster", "danger", 3);
        }
        if (!serverOnline && !isClientUnpaired)
        {
            if (ownsLocalInference)
                return new SupervisorAlertTrigger("ENGINE STOPPED", "Local inference engine stopped · Click Self-Heal or apply a model in Settings → Models", "warning", 3);
            string target = string.IsNullOrWhiteSpace(remoteHostLabel) ? "Main Server" : remoteHostLabel.Trim();
            return new SupervisorAlertTrigger("SERVER UNREACHABLE", $"Paired host ({target}) unreachable · Verify Oflo is running on {target}", "danger", 3);
        }
        if (sup.LastHookBlock != null && sup.LastHookAgeSec >= 0 && sup.LastHookAgeSec <= 120)
            return new SupervisorAlertTrigger($"GUARD: {sup.LastHookBlock.Hook.ToUpperInvariant()}", sup.LastHookBlock.Reason, "warning", 4);
        return null;
    }

    private static CloudLeadState BuildCloudLead(
        ChatTabDescriptor tab,
        IReadOnlyList<ChatTabDescriptor> allTabs,
        PerChatTelemetryDto? chatTel,
        Dictionary<string, PerChatTelemetryDto> perChatMap)
    {
        if (tab.IsFleet)
        {
            var realTabs = allTabs.Where(t => !t.IsFleet).ToList();
            var activeTabs = realTabs.Where(t => t.IsActive).ToList();
            var primary = activeTabs.FirstOrDefault() ?? realTabs.FirstOrDefault();
            PerChatTelemetryDto? primaryTel = primary != null && perChatMap.TryGetValue(primary.ChatId, out var pt) ? pt : null;
            string rawModel = primaryTel?.ModelId ?? "";
            AiTool primaryTool = primary != null ? ModelNormalizer.HarnessIdToAiTool(ResolveTabHarnessId(primary)) : AiTool.ClaudeCode;
            string dispModel = string.IsNullOrWhiteSpace(rawModel)
                ? (primary != null ? $"{ModelNormalizer.HarnessDisplayName(ResolveTabHarnessId(primary))} session" : "No active cloud model")
                : ModelNormalizer.Normalize(rawModel, primaryTool).CanonicalName;
            string focus = !string.IsNullOrWhiteSpace(primaryTel?.CurrentFocus)
                ? primaryTel!.CurrentFocus
                : (primary != null ? primary.Title : "Idle — waiting for chat activity");

            var allSubs = realTabs.SelectMany(t => t.ChildSubagents).Take(8).ToList();
            return new CloudLeadState(
                dispModel,
                rawModel,
                focus,
                primaryTel?.CurrentStepTitle ?? "",
                primaryTel?.StepsDone ?? 0,
                primaryTel?.StepsTotal ?? 0,
                perChatMap.Values.Sum(v => v.InputTokens),
                perChatMap.Values.Sum(v => v.CacheReadTokens),
                perChatMap.Values.Sum(v => v.OutputTokens),
                perChatMap.Values.Sum(v => v.Turns),
                activeTabs.Count,
                $"FLEET · {activeTabs.Count} active / {realTabs.Count} chats",
                primary != null && !string.IsNullOrWhiteSpace(primary.WorkspaceRoot) ? Path.GetFileName(primary.WorkspaceRoot) : "multi-repo",
                activeTabs.Count > 0,
                allSubs);
        }

        string harnessId = ResolveTabHarnessId(tab);
        AiTool tabTool = ModelNormalizer.HarnessIdToAiTool(harnessId);
        string modelRaw = chatTel?.ModelId ?? "";
        string modelDisp = string.IsNullOrWhiteSpace(modelRaw)
            ? $"{ModelNormalizer.HarnessDisplayName(harnessId, tabTool)} session"
            : ModelNormalizer.Normalize(modelRaw, tabTool).CanonicalName;
        string chatFocus = !string.IsNullOrWhiteSpace(chatTel?.CurrentFocus)
            ? chatTel!.CurrentFocus
            : (!string.IsNullOrWhiteSpace(tab.Preview) ? tab.Preview : tab.Title);

        return new CloudLeadState(
            modelDisp,
            modelRaw,
            chatFocus,
            chatTel?.CurrentStepTitle ?? "",
            chatTel?.StepsDone ?? 0,
            chatTel?.StepsTotal ?? 0,
            chatTel?.InputTokens ?? 0,
            chatTel?.CacheReadTokens ?? 0,
            chatTel?.OutputTokens ?? 0,
            chatTel?.Turns ?? tab.StepCount,
            tab.IsActive ? 1 : 0,
            $"--host {HostKindToSlug(tab.Host)} · {chatTel?.Turns ?? tab.StepCount} steps",
            string.IsNullOrWhiteSpace(tab.WorkspaceRoot) ? "no workspace" : Path.GetFileName(tab.WorkspaceRoot),
            tab.IsActive,
            tab.ChildSubagents);
    }

    /// <summary>
    /// Builds 1..4 concurrent split Tier-1 Cloud Lead cards for the Workflow diagram,
    /// correlating local GPU slots to leads by:
    /// 1) Exact ActiveJob.CallerChatId
    /// 2) (HarnessId, WorkspaceRoot) match against ActiveJob.Caller &amp; LocalAgentFileDto.Workspace
    /// 3) Shared bus fallback for the active tab/primary lead.
    /// </summary>
    internal static IReadOnlyList<ActiveCloudLeadCard> BuildActiveCloudLeads(
        ChatTabDescriptor selectedTab,
        IReadOnlyList<ChatTabDescriptor> allTabs,
        StatsSnapshot stats,
        List<LocalAgentFileDto>? agents,
        IReadOnlyList<LocalSlotCardState> localSlots,
        Dictionary<string, PerChatTelemetryDto> perChatMap)
    {
        var realTabs = allTabs.Where(t => !t.IsFleet).ToList();
        List<ChatTabDescriptor> candidateTabs;
        if (selectedTab.IsFleet)
        {
            var running = realTabs.Where(t => t.IsActive).Take(4).ToList();
            candidateTabs = running.Count > 0 ? running : realTabs.Take(1).ToList();
        }
        else
        {
            candidateTabs = new List<ChatTabDescriptor> { selectedTab };
        }

        if (candidateTabs.Count == 0)
        {
            return Array.Empty<ActiveCloudLeadCard>();
        }

        // Correlate each active slot to one lead card: CallerChatId -> (HarnessId, WorkspaceRoot) -> shared bus
        var assignedByChatId = candidateTabs.ToDictionary(t => t.ChatId, _ => new List<int>(), StringComparer.OrdinalIgnoreCase);
        var activeJobsBySlot = (stats.ActiveJobs ?? new List<ActiveJob>())
            .Where(j => j.Slot > 0)
            .GroupBy(j => j.Slot)
            .ToDictionary(g => g.Key, g => g.First());
        var agentsBySlot = (agents ?? new List<LocalAgentFileDto>())
            .Where(a => a.Slot > 0)
            .GroupBy(a => a.Slot)
            .ToDictionary(g => g.Key, g => g.First());

        foreach (var slot in localSlots.Where(s => s.IsActive))
        {
            activeJobsBySlot.TryGetValue(slot.SlotNumber, out var activeJob);
            agentsBySlot.TryGetValue(slot.SlotNumber, out var agentFile);

            ChatTabDescriptor? matched = null;

            // 1. Exact CallerChatId match
            if (activeJob != null && !string.IsNullOrWhiteSpace(activeJob.CallerChatId))
            {
                matched = candidateTabs.FirstOrDefault(t =>
                    string.Equals(t.ChatId, activeJob.CallerChatId, StringComparison.OrdinalIgnoreCase));
            }

            // 2. (HarnessId, WorkspaceRoot) match
            if (matched == null)
            {
                string callerHarness = activeJob != null && !string.IsNullOrWhiteSpace(activeJob.Caller)
                    ? WorkspacePathUtils.HostToHarnessId(WorkspacePathUtils.ParseHostKind(activeJob.Caller))
                    : "";
                string jobWorkspace = NormalizeComparablePath(agentFile?.Workspace);

                if (!string.IsNullOrEmpty(callerHarness) && !string.IsNullOrEmpty(jobWorkspace))
                {
                    matched = candidateTabs.FirstOrDefault(t =>
                        string.Equals(ResolveTabHarnessId(t), callerHarness, StringComparison.OrdinalIgnoreCase)
                        && string.Equals(NormalizeComparablePath(t.WorkspaceRoot), jobWorkspace, StringComparison.OrdinalIgnoreCase));
                }
                if (matched == null && !string.IsNullOrEmpty(callerHarness))
                {
                    matched = candidateTabs.FirstOrDefault(t =>
                        string.Equals(ResolveTabHarnessId(t), callerHarness, StringComparison.OrdinalIgnoreCase));
                }
                if (matched == null && !string.IsNullOrEmpty(jobWorkspace))
                {
                    matched = candidateTabs.FirstOrDefault(t =>
                        string.Equals(NormalizeComparablePath(t.WorkspaceRoot), jobWorkspace, StringComparison.OrdinalIgnoreCase));
                }
            }

            // 3. Shared bus fallback -> primary active lead
            matched ??= candidateTabs[0];
            assignedByChatId[matched.ChatId].Add(slot.SlotNumber);
        }

        var cards = new List<ActiveCloudLeadCard>(candidateTabs.Count);
        foreach (var t in candidateTabs)
        {
            perChatMap.TryGetValue(t.ChatId, out var tel);
            string harnessId = ResolveTabHarnessId(t);
            AiTool tool = ModelNormalizer.HarnessIdToAiTool(harnessId);
            var (defDark, defLight) = WorkspacePathUtils.HostToAccents(t.Host);
            string dark = string.IsNullOrWhiteSpace(t.AccentColorDark) ? defDark : t.AccentColorDark;
            string light = string.IsNullOrWhiteSpace(t.AccentColorLight) ? defLight : t.AccentColorLight;
            string badge = string.IsNullOrWhiteSpace(t.HostBadge) ? WorkspacePathUtils.HostToBadge(t.Host) : t.HostBadge;

            // Check if an active job reported a live CallerModel for this chat
            string rawModel = tel?.ModelId ?? "";
            if (string.IsNullOrWhiteSpace(rawModel))
            {
                var jobForTab = (stats.ActiveJobs ?? new List<ActiveJob>()).FirstOrDefault(j =>
                    string.Equals(j.CallerChatId, t.ChatId, StringComparison.OrdinalIgnoreCase) && !string.IsNullOrWhiteSpace(j.CallerModel));
                if (jobForTab != null) rawModel = jobForTab.CallerModel;
            }
            string modelDisp = string.IsNullOrWhiteSpace(rawModel)
                ? $"{ModelNormalizer.HarnessDisplayName(harnessId, tool)} Lead"
                : ModelNormalizer.Normalize(rawModel, tool).CanonicalName;
            string focus = !string.IsNullOrWhiteSpace(tel?.CurrentFocus)
                ? tel!.CurrentFocus
                : (!string.IsNullOrWhiteSpace(t.Preview) ? t.Preview : t.Title);
            string repoLabel = string.IsNullOrWhiteSpace(t.WorkspaceRoot) ? "workspace" : Path.GetFileName(t.WorkspaceRoot);

            cards.Add(new ActiveCloudLeadCard(
                ChatId: t.ChatId,
                HarnessId: harnessId,
                HarnessDisplayName: ModelNormalizer.HarnessDisplayName(harnessId, tool),
                ShortBadge: badge,
                AccentColorDark: dark,
                AccentColorLight: light,
                ModelDisplay: modelDisp,
                RawModelId: rawModel,
                CurrentFocus: focus,
                CurrentStepTitle: tel?.CurrentStepTitle ?? "",
                StepsDone: tel?.StepsDone ?? 0,
                StepsTotal: tel?.StepsTotal ?? 0,
                InputTokens: tel?.InputTokens ?? 0,
                CacheReadTokens: tel?.CacheReadTokens ?? 0,
                OutputTokens: tel?.OutputTokens ?? 0,
                Turns: tel?.Turns ?? t.StepCount,
                WorkspaceRoot: t.WorkspaceRoot,
                RepoLabel: repoLabel,
                IsRunning: t.IsActive || assignedByChatId[t.ChatId].Count > 0,
                AssignedSlotNumbers: assignedByChatId[t.ChatId].OrderBy(n => n).ToList(),
                ChildSubagents: t.ChildSubagents));
        }

        return cards;
    }

    private static string ResolveTabHarnessId(ChatTabDescriptor t)
        => !string.IsNullOrWhiteSpace(t.HarnessId)
            ? t.HarnessId.Trim().ToLowerInvariant()
            : WorkspacePathUtils.HostToHarnessId(t.Host);

    internal static IReadOnlyList<LocalSlotCardState> BuildFiveSlots(
        ChatTabDescriptor tab,
        StatsSnapshot stats,
        List<LocalAgentFileDto>? agents,
        List<int>? slotLocks,
        PerChatTelemetryDto? chatTel,
        Dictionary<string, int> activeRepoCounts,
        bool trainingLockout,
        bool quietLockout,
        OfloConfig? ofloConfig = null,
        bool isClientUnpaired = false)
    {
        int slotCount = Math.Clamp(ResolveDisplaySlotCount(stats, ofloConfig), 1, 8);

        // Normalize llama-router 0-indexed slots (0..slotCount-1) -> 1-indexed (1..slotCount)
        var routerBySlot = new Dictionary<int, RouterSlotInfo>();
        if (stats.RouterStatus?.Slots != null)
        {
            foreach (var rs in stats.RouterStatus.Slots)
            {
                int slot1 = rs.Id + 1;
                if (slot1 >= 1 && slot1 <= slotCount)
                    routerBySlot[slot1] = rs;
            }
        }

        var jobBySlot = new Dictionary<int, ActiveJob>();
        foreach (var j in stats.ActiveJobs ?? new List<ActiveJob>())
        {
            if (j.Slot >= 1 && j.Slot <= slotCount && !jobBySlot.ContainsKey(j.Slot))
                jobBySlot[j.Slot] = j;
        }

        var runningAgentBySlot = new Dictionary<int, LocalAgentFileDto>();
        foreach (var a in agents ?? new List<LocalAgentFileDto>())
        {
            if (a.Slot >= 1 && a.Slot <= slotCount &&
                string.Equals(a.Status, "running", StringComparison.OrdinalIgnoreCase) &&
                !runningAgentBySlot.ContainsKey(a.Slot))
            {
                runningAgentBySlot[a.Slot] = a;
            }
        }

        var lockSet = new HashSet<int>(slotLocks ?? new List<int>());
        var referencedIds = new HashSet<string>(chatTel?.ReferencedJobIds ?? new List<string>(), StringComparer.OrdinalIgnoreCase);
        string tabRepo = NormalizeComparablePath(tab.WorkspaceRoot);
        bool locked = trainingLockout || quietLockout || (stats.RouterStatus?.Locked == true);
        string lockReason = trainingLockout ? "LOCAL TRAINING" : (quietLockout ? "SCHEDULE LOCKOUT" : (stats.RouterStatus?.LockReason ?? ""));

        var result = new List<LocalSlotCardState>(slotCount);
        for (int s = 1; s <= slotCount; s++)
        {
            routerBySlot.TryGetValue(s, out var rSlot);
            jobBySlot.TryGetValue(s, out var job);
            runningAgentBySlot.TryGetValue(s, out var agent);

            bool busy = (rSlot?.Busy == true) || job != null || agent != null || lockSet.Contains(s);
            string status = isClientUnpaired && !busy ? "unpaired"
                          : !stats.ServerOnline && !busy ? "offline"
                          : locked && !busy ? "locked"
                          : busy ? "running"
                          : "idle";

            string agentName = agent != null && !string.IsNullOrWhiteSpace(agent.Name)
                ? agent.Name
                : (job != null && !string.IsNullOrWhiteSpace(job.Mode) ? job.Mode : (rSlot?.Lane ?? "idle"));

            string action = agent != null && !string.IsNullOrWhiteSpace(agent.LastAction)
                ? agent.LastAction
                : (job != null && !string.IsNullOrWhiteSpace(job.Summary) ? job.Summary
                : (locked ? $"LOCKED: {lockReason}" : (stats.ServerOnline ? "ready on :11434" : "offline")));

            int step = agent?.Step ?? 0;
            int maxSteps = agent?.MaxSteps ?? 0;
            double progress = maxSteps > 0 ? Math.Clamp(step * 100.0 / maxSteps, 0.0, 100.0) : (busy ? 100.0 : 0.0);
            double tps = job != null && job.LiveTps > 0 ? job.LiveTps : (agent?.TokensPerSec ?? 0.0);
            int elapsed = job != null ? (int)Math.Max(0, (DateTime.UtcNow - job.StartedUtc).TotalSeconds) : 0;

            var (conf, badge) = ClassifySlotConfidence(tab, tabRepo, agent, referencedIds, activeRepoCounts);

            string resolvedJobId = agent != null && !string.IsNullOrWhiteSpace(agent.JobId)
                ? agent.JobId
                : (job?.JobId ?? "");

            result.Add(new LocalSlotCardState(
                s,
                $"S{s}",
                status,
                busy,
                locked && !busy,
                lockReason,
                rSlot?.Lane ?? "",
                rSlot?.HasPrefix == true,
                agentName,
                action,
                step,
                maxSteps,
                progress,
                tps,
                elapsed,
                conf,
                badge,
                agent?.RecentActions ?? (IReadOnlyList<string>)Array.Empty<string>(),
                agent?.FilesChanged ?? (IReadOnlyList<string>)Array.Empty<string>(),
                resolvedJobId));
        }
        return result;
    }

    private static (CorrelationConfidence Confidence, string Badge) ClassifySlotConfidence(
        ChatTabDescriptor tab,
        string tabRepo,
        LocalAgentFileDto? agent,
        HashSet<string> referencedIds,
        Dictionary<string, int> activeRepoCounts)
    {
        if (tab.IsFleet)
            return (CorrelationConfidence.FleetOnly, "FLEET");
        if (agent != null && !string.IsNullOrWhiteSpace(agent.JobId) && referencedIds.Contains(agent.JobId))
            return (CorrelationConfidence.ExactId, "CHAT");
        if (agent != null && !string.IsNullOrWhiteSpace(tabRepo) &&
            string.Equals(NormalizeComparablePath(agent.Workspace), tabRepo, StringComparison.OrdinalIgnoreCase))
        {
            bool shared = activeRepoCounts.TryGetValue(tabRepo, out int cnt) && cnt > 1;
            return shared
                ? (CorrelationConfidence.RepoShared, "SHARED REPO")
                : (CorrelationConfidence.RepoWindow, "REPO");
        }
        return (CorrelationConfidence.FleetOnly, "FLEET");
    }

    private static IReadOnlyList<TouchedFileInputDto> BuildTouchedFiles(
        ChatTabDescriptor tab,
        PerChatTelemetryDto? chatTel,
        List<LocalAgentFileDto>? agents)
    {
        var map = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        if (chatTel?.TouchedFiles != null)
        {
            foreach (var tf in chatTel.TouchedFiles)
                map[tf.Path] = tf.Kind;
        }
        if (agents != null && !string.IsNullOrWhiteSpace(tab.WorkspaceRoot))
        {
            string tabRepo = NormalizeComparablePath(tab.WorkspaceRoot);
            foreach (var a in agents)
            {
                if (!string.Equals(NormalizeComparablePath(a.Workspace), tabRepo, StringComparison.OrdinalIgnoreCase))
                    continue;
                foreach (var fc in a.FilesChanged)
                    map[fc] = "edit";
            }
        }
        return map.Select(kv => new TouchedFileInputDto { Path = kv.Key, Kind = kv.Value }).ToList();
    }

    private static readonly object FailureInboxGate = new();
    private static (long Ticks, long Len) _lastFailureInboxSig;
    private static List<TerminalLogDto> _cachedFailureLogs = new();

    private static IReadOnlyList<TerminalLogDto> ReadJStackFailureInboxLogs()
    {
        try
        {
            string userHome = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            string path = Path.Combine(userHome, ".jstack", "state", "failure-inbox.jsonl");
            if (!File.Exists(path)) return Array.Empty<TerminalLogDto>();

            var fi = new FileInfo(path);
            var sig = (fi.LastWriteTimeUtc.Ticks, fi.Length);
            lock (FailureInboxGate)
            {
                if (sig == _lastFailureInboxSig) return _cachedFailureLogs;
            }

            var parsed = new List<TerminalLogDto>();
            using (var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
            using (var sr = new StreamReader(fs))
            {
                var tail = new Queue<string>(48);
                string? line;
                while ((line = sr.ReadLine()) != null)
                {
                    if (string.IsNullOrWhiteSpace(line)) continue;
                    if (tail.Count >= 40) tail.Dequeue();
                    tail.Enqueue(line);
                }

                foreach (var raw in tail)
                {
                    try
                    {
                        using var doc = JsonDocument.Parse(raw);
                        var r = doc.RootElement;
                        string ts = r.TryGetProperty("ts", out var tsEl) ? (tsEl.GetString() ?? "") : "";
                        string source = r.TryGetProperty("source", out var sEl) ? (sEl.GetString() ?? "jstack") : "jstack";
                        string cat = r.TryGetProperty("category", out var cEl) ? (cEl.GetString() ?? "failure") : "failure";
                        string code = r.TryGetProperty("code", out var cdEl) ? (cdEl.GetString() ?? "error") : "error";
                        string reason = r.TryGetProperty("reason", out var rsEl) ? (rsEl.GetString() ?? "") : "";
                        string editor = r.TryGetProperty("editor", out var edEl) ? (edEl.GetString() ?? "") : "";
                        string originTitle = r.TryGetProperty("originChatTitle", out var otEl) ? (otEl.GetString() ?? "") : "";
                        string originId = r.TryGetProperty("originChatId", out var oiEl) ? (oiEl.GetString() ?? "") : "";

                        string hhmmss = ts.Length >= 19 ? ts.Substring(11, 8) : "--:--:--";
                        string tier = cat switch
                        {
                            "lockout" => "LOCKOUT",
                            "fallback" => "FALLBACK",
                            _ => "LOCAL"
                        };
                        string originTag = !string.IsNullOrWhiteSpace(originTitle)
                            ? originTitle
                            : (!string.IsNullOrWhiteSpace(originId) ? originId[..Math.Min(8, originId.Length)] : editor);
                        string detail = string.IsNullOrWhiteSpace(originTag) ? reason : $"[{originTag}] {reason}";
                        if (detail.Length > 120) detail = detail[..117] + "...";

                        parsed.Add(new TerminalLogDto
                        {
                            TsUtc = ts,
                            Hhmmss = hhmmss,
                            Tier = tier,
                            Actor = source,
                            Action = code,
                            Target = string.IsNullOrWhiteSpace(originTag) ? "jstack" : originTag,
                            Detail = detail,
                            Severity = cat == "lockout" ? "warning" : "danger",
                            Host = editor,
                            ChatId = originId
                        });
                    }
                    catch { }
                }
            }

            lock (FailureInboxGate)
            {
                _lastFailureInboxSig = sig;
                _cachedFailureLogs = parsed;
                return _cachedFailureLogs;
            }
        }
        catch
        {
            return Array.Empty<TerminalLogDto>();
        }
    }

    private static bool IsJStackDedicatedTab(ChatTabDescriptor tab)
    {
        if (tab.IsFleet) return false;
        string t = (tab.Title ?? "").Trim();
        return string.Equals(t, "Jstack", StringComparison.OrdinalIgnoreCase);
    }

    private static IReadOnlyList<TerminalLogDto> BuildChatLogs(
        ChatTabDescriptor tab,
        PerChatTelemetryDto? chatTel,
        List<TerminalLogDto>? fleetLogs)
    {
        var merged = new List<TerminalLogDto>();
        if (chatTel?.SessionLogs != null) merged.AddRange(chatTel.SessionLogs);
        if (fleetLogs != null)
        {
            if (tab.IsFleet)
            {
                merged.AddRange(fleetLogs);
            }
            else
            {
                string slug = HostKindToSlug(tab.Host);
                merged.AddRange(fleetLogs.Where(l =>
                    string.IsNullOrWhiteSpace(l.Host) ||
                    string.Equals(l.Host, slug, StringComparison.OrdinalIgnoreCase)));
            }
        }

        if (tab.IsFleet || IsJStackDedicatedTab(tab))
        {
            var forwarded = ReadJStackFailureInboxLogs();
            if (forwarded.Count > 0)
                merged.AddRange(forwarded);
        }

        return merged
            .OrderByDescending(l => l.TsUtc, StringComparer.Ordinal)
            .Take(100)
            .ToList();
    }

    private static string ResolveRepoRoot(
        ChatTabDescriptor tab,
        IReadOnlyList<ChatTabDescriptor> allTabs,
        PerChatTelemetryDto? chatTel,
        IReadOnlyList<TouchedFileInputDto> touchedFiles)
    {
        if (!string.IsNullOrWhiteSpace(tab.WorkspaceRoot))
            return WorkspacePathUtils.NormalizePath(tab.WorkspaceRoot);

        if (!string.IsNullOrWhiteSpace(chatTel?.GraphifySession?.RepoRoot))
            return WorkspacePathUtils.NormalizePath(chatTel!.GraphifySession!.RepoRoot);

        string inferred = InferRepoFromTouchedFiles(touchedFiles);
        if (!string.IsNullOrWhiteSpace(inferred))
            return inferred;

        if (tab.IsFleet)
        {
            var activeWithGraph = allTabs.FirstOrDefault(t => !t.IsFleet && t.IsActive && HasGraphifyIndex(t.WorkspaceRoot));
            if (activeWithGraph != null) return WorkspacePathUtils.NormalizePath(activeWithGraph.WorkspaceRoot);

            var activeWithRepo = allTabs.FirstOrDefault(t => !t.IsFleet && t.IsActive && !string.IsNullOrWhiteSpace(t.WorkspaceRoot));
            if (activeWithRepo != null) return WorkspacePathUtils.NormalizePath(activeWithRepo.WorkspaceRoot);

            var anyWithGraph = allTabs.FirstOrDefault(t => !t.IsFleet && HasGraphifyIndex(t.WorkspaceRoot));
            if (anyWithGraph != null) return WorkspacePathUtils.NormalizePath(anyWithGraph.WorkspaceRoot);

            var firstWithRepo = allTabs.FirstOrDefault(t => !t.IsFleet && !string.IsNullOrWhiteSpace(t.WorkspaceRoot));
            if (firstWithRepo != null) return WorkspacePathUtils.NormalizePath(firstWithRepo.WorkspaceRoot);
        }
        return "";
    }

    internal static bool HasGraphifyIndex(string? repoRoot)
    {
        if (string.IsNullOrWhiteSpace(repoRoot)) return false;
        string norm = WorkspacePathUtils.NormalizePath(repoRoot);
        return File.Exists(Path.Combine(norm, "graphify-out", "graph.json"));
    }

    private static string InferRepoFromTouchedFiles(IReadOnlyList<TouchedFileInputDto> touchedFiles)
    {
        if (touchedFiles == null || touchedFiles.Count == 0) return "";
        long nowTickMs = Environment.TickCount64;
        string? gitFallback = null;

        foreach (var tf in touchedFiles.Take(24))
        {
            if (string.IsNullOrWhiteSpace(tf.Path)) continue;
            string p = WorkspacePathUtils.NormalizePath(tf.Path);
            if (p.Length < 3 || p[1] != ':') continue;

            if (TouchedPathRepoCache.TryGetValue(p, out var cached) && cached.ExpiresTickMs > nowTickMs)
            {
                if (!string.IsNullOrEmpty(cached.GraphRepo))
                    return cached.GraphRepo;
                if (gitFallback == null && !string.IsNullOrEmpty(cached.GitRepo))
                    gitFallback = cached.GitRepo;
                continue;
            }

            string foundGraph = "";
            string foundGit = "";
            try
            {
                string? dir = Directory.Exists(p) ? p : Path.GetDirectoryName(p);
                int hops = 0;
                while (!string.IsNullOrWhiteSpace(dir) && hops++ < 10)
                {
                    if (File.Exists(Path.Combine(dir, "graphify-out", "graph.json")))
                    {
                        foundGraph = WorkspacePathUtils.NormalizePath(dir);
                        break;
                    }
                    if (string.IsNullOrEmpty(foundGit)
                        && (Directory.Exists(Path.Combine(dir, ".git")) || File.Exists(Path.Combine(dir, ".git"))))
                    {
                        foundGit = WorkspacePathUtils.NormalizePath(dir);
                    }
                    dir = Path.GetDirectoryName(dir);
                }
            }
            catch { }

            if (TouchedPathRepoCache.Count > 4096)
                TouchedPathRepoCache.Clear();
            TouchedPathRepoCache[p] = (nowTickMs + TouchedPathRepoCacheTtlMs, foundGraph, foundGit);

            if (!string.IsNullOrEmpty(foundGraph))
                return foundGraph;
            if (gitFallback == null && !string.IsNullOrEmpty(foundGit))
                gitFallback = foundGit;
        }
        return gitFallback ?? "";
    }

    private static string NormalizeComparablePath(string? p)
        => string.IsNullOrWhiteSpace(p) ? "" : p.Trim().Replace('/', '\\').TrimEnd('\\').ToLowerInvariant();

    private static string HostKindToSlug(ChatHostKind kind)
        => WorkspacePathUtils.HostToHarnessId(kind);

    private async Task LoopAsync(CancellationToken ct)
    {
        while (!ct.IsCancellationRequested)
        {
            try { await PollOnceAsync(ct); } catch { }
            int delayMs = _isVisible ? 1500 : 5000;
            try { await Task.Delay(delayMs, ct); } catch { break; }
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        try { _cts.Cancel(); } catch { }

        var loopTask = _loopTask;
        if (loopTask != null)
        {
            try { loopTask.Wait(TimeSpan.FromSeconds(2)); } catch { }
        }

        bool telemetryGateHeld = false;
        try { telemetryGateHeld = _telemetryGate.Wait(TimeSpan.FromSeconds(2)); } catch { }
        try
        {
            _telemetryHandle?.Dispose();
            _telemetryHandle = null;
        }
        catch { }
        finally
        {
            if (telemetryGateHeld)
            {
                try { _telemetryGate.Release(); } catch { }
            }
        }

        foreach (var kv in _repoGraphs)
        {
            try
            {
                if (!kv.Value.IsValueCreated) continue;
                var slot = kv.Value.Value;
                if (slot == null) continue;
                try { slot.Gate.Wait(TimeSpan.FromSeconds(1)); } catch { }
                try { slot.Dispose(); } catch { }
            }
            catch { }
        }
        _repoGraphs.Clear();

        try { _telemetryGate.Dispose(); } catch { }
        try { _graphBuildConcurrencyGate.Dispose(); } catch { }
        try { _cts.Dispose(); } catch { }
    }
}
