using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

public sealed partial class LanStatsServer
{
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
        // so paired workstations are ALWAYS pooled with the cluster coordinator even when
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
                LinkClass = lanIp.StartsWith("169.254.", StringComparison.Ordinal)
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
            string preTrainingWorkDir = Path.GetDirectoryName(trainingScriptPath) ?? "";
            if (!string.IsNullOrWhiteSpace(preTrainingWorkDir))
            {
                try { Directory.CreateDirectory(preTrainingWorkDir); } catch { }
                SyncBundledTrainingScriptsBeforeLaunch(preTrainingWorkDir);
            }
            if (!File.Exists(trainingScriptPath))
            {
                return ("404 Not Found", JsonSerializer.Serialize(new { ok = false, error = $"Training script not found: {trainingScriptPath}" }));
            }

            try
            {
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
                string? resolvedTrainPy = PythonLocator.ResolveTrainingPython(
                    trainingDir: trainingWorkDir,
                    repoRoot: OfloConfigStore?.ResolveRepoRoot());
                if (!string.IsNullOrWhiteSpace(resolvedTrainPy))
                {
                    psi.Environment["OFLO_TRAIN_PYTHON"] = resolvedTrainPy;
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
                if (enableContinuous) WriteContinuousModeEnabled(true);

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
                    string trainName = (proc.ProcessName ?? "").Trim();
                    if (!trainName.Equals("python", StringComparison.OrdinalIgnoreCase)
                        && !trainName.Equals("pythonw", StringComparison.OrdinalIgnoreCase)
                        && !trainName.Equals("pwsh", StringComparison.OrdinalIgnoreCase)
                        && !trainName.Equals("powershell", StringComparison.OrdinalIgnoreCase))
                    {
                        SweepLingeringTrainingPython();
                        return ("409 Conflict", JsonSerializer.Serialize(new { ok = false, error = $"Refusing to kill PID {pid} ({trainName}); not a training process." }));
                    }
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

        var (contEnabled, pauseReason) = ReadContinuousModeState();
        var current = ReadTrainingStatus();
        if (string.Equals(pauseReason, "max_consecutive_rejections", StringComparison.OrdinalIgnoreCase)
            || string.Equals(current.State, "paused_rejections", StringComparison.OrdinalIgnoreCase)
            || string.Equals(current.LoopHealth, "paused_rejections", StringComparison.OrdinalIgnoreCase)
            || string.Equals(current.State, "failed", StringComparison.OrdinalIgnoreCase)
            || string.Equals(current.State, "stopped", StringComparison.OrdinalIgnoreCase)
            || (pause.WasContinuous && !contEnabled))
        {
            DeletePauseForQueryState();
            return false;
        }

        // Expire stale pause-for-query.json files older than 2 hours (e.g. left over from a prior boot/session).
        DateTimeOffset pauseStamp = DateTimeOffset.MinValue;
        if (DateTimeOffset.TryParse(pause.LastTouchUtc, CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal, out var parsedTouch)
            && parsedTouch > pauseStamp)
            pauseStamp = parsedTouch;
        if (DateTimeOffset.TryParse(pause.PausedAtUtc, CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal, out var parsedPaused)
            && parsedPaused > pauseStamp)
            pauseStamp = parsedPaused;
        if (pauseStamp != DateTimeOffset.MinValue && (now - pauseStamp) > TimeSpan.FromHours(2))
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

}
