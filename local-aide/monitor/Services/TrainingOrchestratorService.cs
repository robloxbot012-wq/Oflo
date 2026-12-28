using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

/// <summary>
/// Orchestrates multi-method training configuration (SFT, GRPO, DPO), dataset pack selection,
/// live deterministic TrainingMethodAdvisor evaluation, digest-scoped training history lookup,
/// and Host/Standalone local save vs. Client PC remote forwarding to :11435/oflo/training/config.
/// </summary>
public sealed class TrainingOrchestratorService
{
    private const long TelemetryTailBytes = 128 * 1024;
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNameCaseInsensitive = true
    };

    private readonly object _telemetryGate = new();
    private readonly OfloConfigStore _configStore;
    private readonly TrainingScheduleSupervisor _scheduleSupervisor = new();
    private TrainingPacksCatalog _catalog;

    private double _observedGpuVramGb;
    private string _observedLoadedModelTag = "";
    private TrainingStatus? _observedTrainingStatus;
    private int _scheduleTickInFlight;

    public TrainingOrchestratorService(
        OfloConfigStore configStore,
        Func<double>? gpuVramGbProvider = null,
        Func<string?, TrainingAdvisorHistorySummary>? historySummaryProvider = null)
    {
        _configStore = configStore ?? throw new ArgumentNullException(nameof(configStore));
        GpuVramGbProvider = gpuVramGbProvider;
        HistorySummaryProvider = historySummaryProvider;
        _catalog = TrainingMethodAdvisor.LoadCatalog(_configStore.ResolveRepoRoot());
    }

    public OfloConfigStore ConfigStore => _configStore;
    public TrainingPacksCatalog Catalog => _catalog;

    /// <summary>
    /// Optional callback used when Oflo runs in Client PC mode to forward training config updates
    /// to the paired Host PC (:11435/oflo/training/config).
    /// </summary>
    public Func<TrainingSelectionConfig, CancellationToken, Task<(bool Ok, string Message)>>? RemoteApplyDelegate { get; set; }

    /// <summary>
    /// Optional callback returning the authoritative Server PC <see cref="OfloConfig"/> alongside status
    /// so local mirroring preserves Server PC's <c>ConfigVersion</c> instead of bumping independently.
    /// </summary>
    public Func<TrainingSelectionConfig, CancellationToken, Task<(bool Ok, string Message, OfloConfig? Config)>>? RemoteApplyWithConfigDelegate { get; set; }

    /// <summary>
    /// Optional provider returning total GPU VRAM in GB (overrides observed telemetry when > 0).
    /// </summary>
    public Func<double>? GpuVramGbProvider { get; set; }

    /// <summary>
    /// Optional provider returning digest-scoped training history for a given base model digest.
    /// </summary>
    public Func<string?, TrainingAdvisorHistorySummary>? HistorySummaryProvider { get; set; }

    /// <summary>
    /// Optional callbacks invoked by <see cref="EvaluateScheduleSupervisorTickAsync"/> to drive
    /// automatic window start/stop and pause-on-active-query yield/resume.
    /// </summary>
    public Func<CancellationToken, Task<bool>>? StartTrainingCallback { get; set; }
    public Func<bool, CancellationToken, Task<bool>>? StopTrainingCallback { get; set; }
    public Func<CancellationToken, Task<bool>>? PauseForQueryCallback { get; set; }
    public Func<CancellationToken, Task<bool>>? ResumeFromQueryCallback { get; set; }

    public TrainingScheduleStatus GetScheduleStatus(DateTime? localNow = null, OfloConfig? configOverride = null)
    {
        var cfg = configOverride ?? _configStore.Load();
        return TrainingScheduleEvaluator.EvaluateStatus(cfg.Training.EffectiveSchedule, localNow ?? DateTime.Now);
    }

    public AutoPackResolution ResolveAutoPacks(
        IEnumerable<TelemetryEvent>? telemetryEvents = null,
        string? workspaceRoot = null,
        int? inboxSampleCountOverride = null)
    {
        var cfg = _configStore.Load();
        var events = telemetryEvents ?? ReadRecentTelemetryEventsForAutoPacks();
        var extensions = !string.IsNullOrWhiteSpace(workspaceRoot)
            ? AutoDatasetPackResolver.ScanWorkspaceExtensions(workspaceRoot)
            : AutoDatasetPackResolver.ScanWorkspaceExtensions(_configStore.ResolveRepoRoot());
        int inboxCount = inboxSampleCountOverride ?? AutoDatasetPackResolver.CountInboxSamples(_configStore.ResolveTrainingDir(cfg));
        return AutoDatasetPackResolver.ResolveAutoPacks(events, extensions, inboxCount);
    }

    public async Task<ScheduleSupervisorAction> EvaluateScheduleSupervisorTickAsync(
        bool hasActiveInferenceQuery,
        bool trainingCurrentlyRunning,
        DateTime? localNow = null,
        OfloConfig? configOverride = null,
        CancellationToken ct = default)
    {
        if (Interlocked.CompareExchange(ref _scheduleTickInFlight, 1, 0) != 0)
            return ScheduleSupervisorAction.Noop;

        try
        {
            var cfg = configOverride ?? _configStore.Load();
            if (OfloConfigStore.UsesRemoteServerEngine(cfg))
                return ScheduleSupervisorAction.Noop;

            var action = _scheduleSupervisor.EvaluateTick(
                cfg.Training.EffectiveSchedule,
                localNow ?? DateTime.Now,
                trainingCurrentlyRunning,
                hasActiveInferenceQuery);

            switch (action)
            {
                case ScheduleSupervisorAction.StartTraining:
                    if (StartTrainingCallback != null)
                        await StartTrainingCallback(ct).ConfigureAwait(false);
                    break;
                case ScheduleSupervisorAction.StopTrainingAndRestoreInference:
                    if (StopTrainingCallback != null)
                        await StopTrainingCallback(false, ct).ConfigureAwait(false);
                    break;
                case ScheduleSupervisorAction.PauseForQuery:
                    if (PauseForQueryCallback != null)
                        await PauseForQueryCallback(ct).ConfigureAwait(false);
                    break;
                case ScheduleSupervisorAction.ResumeFromQuery:
                    if (ResumeFromQueryCallback != null)
                        await ResumeFromQueryCallback(ct).ConfigureAwait(false);
                    break;
            }

            return action;
        }
        finally
        {
            Interlocked.Exchange(ref _scheduleTickInFlight, 0);
        }
    }

    private IReadOnlyList<TelemetryEvent> ReadRecentTelemetryEventsForAutoPacks()
    {
        var list = new List<TelemetryEvent>();
        try
        {
            string path = Path.Combine(_configStore.StateDir, "telemetry.jsonl");
            if (!File.Exists(path)) return list;

            using var fs = new FileStream(
                path,
                FileMode.Open,
                FileAccess.Read,
                FileShare.ReadWrite | FileShare.Delete);
            bool seekedMidFile = false;
            if (fs.Length > TelemetryTailBytes)
            {
                fs.Seek(-TelemetryTailBytes, SeekOrigin.End);
                seekedMidFile = true;
            }

            using var sr = new StreamReader(fs, Encoding.UTF8, detectEncodingFromByteOrderMarks: !seekedMidFile);
            if (seekedMidFile)
            {
                // Discard partial leading line after seeking into the middle of the file.
                sr.ReadLine();
            }

            var recentLines = new Queue<string>(256);
            string? raw;
            while ((raw = sr.ReadLine()) != null)
            {
                if (recentLines.Count >= 250)
                    recentLines.Dequeue();
                recentLines.Enqueue(raw);
            }

            foreach (var rawLine in recentLines)
            {
                string line = rawLine.TrimStart('\uFEFF').Trim();
                if (string.IsNullOrEmpty(line)) continue;
                try
                {
                    var ev = JsonSerializer.Deserialize<TelemetryEvent>(line, JsonOpts);
                    if (ev != null) list.Add(ev);
                }
                catch { }
            }
        }
        catch { }
        return list;
    }

    public TrainingPacksCatalog ReloadCatalog()
    {
        _catalog = TrainingMethodAdvisor.LoadCatalog(_configStore.ResolveRepoRoot());
        return _catalog;
    }

    /// <summary>
    /// Feeds live telemetry snapshots from StatsPoller into the orchestrator so advisor
    /// evaluations automatically reflect live GPU VRAM and digest-scoped fit history.
    /// </summary>
    public void UpdateObservedTelemetry(StatsSnapshot? snapshot)
    {
        if (snapshot == null) return;
        lock (_telemetryGate)
        {
            if (snapshot.Gpu != null && snapshot.Gpu.Available && snapshot.Gpu.VramTotalMb > 0)
            {
                _observedGpuVramGb = Math.Round(snapshot.Gpu.VramTotalMb / 1024.0, 2);
            }

            if (snapshot.LoadedModels != null && snapshot.LoadedModels.Count > 0 && !string.IsNullOrWhiteSpace(snapshot.LoadedModels[0].Name))
            {
                _observedLoadedModelTag = snapshot.LoadedModels[0].Name.Trim();
            }

            if (snapshot.TrainingStatus != null)
            {
                _observedTrainingStatus = snapshot.TrainingStatus;
            }
        }
    }

    /// <summary>
    /// Signature-compatible helper for LanStatsServer's TrainingAdvisorOverride delegate.
    /// </summary>
    public TrainingAdvisorRecommendation ComputeRecommendationForConfig(OfloConfig config)
        => ComputeRecommendation(configOverride: config);

    /// <summary>
    /// Computes a deterministic TrainingMethodAdvisor recommendation for the active model,
    /// selected dataset packs, GPU VRAM, and digest-scoped history summary.
    /// </summary>
    public TrainingAdvisorRecommendation ComputeRecommendation(
        OfloConfig? configOverride = null,
        IReadOnlyList<DatasetPackSelection>? datasetsOverride = null,
        double? gpuVramGbOverride = null,
        TrainingAdvisorHistorySummary? historyOverride = null)
    {
        var cfg = configOverride ?? _configStore.Load();
        string fallbackTag = ResolveFallbackModelTag(cfg);
        string trainingTag = (cfg.Training?.BaseModelTag ?? "").Trim();
        bool matchesActive = !string.IsNullOrWhiteSpace(cfg.ActiveModel?.Tag)
            && (string.IsNullOrWhiteSpace(trainingTag)
                || string.Equals(cfg.ActiveModel!.Tag.Trim(), trainingTag, StringComparison.OrdinalIgnoreCase));
        var modelInfo = matchesActive
            ? TrainingAdvisorModelInfo.FromActiveModel(cfg.ActiveModel, fallbackTag)
            : TrainingAdvisorModelInfo.FromActiveModel(null, string.IsNullOrWhiteSpace(trainingTag) ? fallbackTag : trainingTag);

        var datasets = NormalizeDatasets(datasetsOverride ?? cfg.Training?.Datasets);
        double gpuVramGb = ResolveGpuVramGb(gpuVramGbOverride);

        string digest = ResolveActiveDigest(cfg);
        var history = historyOverride
            ?? HistorySummaryProvider?.Invoke(digest)
            ?? ResolveDigestScopedHistory(cfg, digest);

        var input = new TrainingAdvisorInput(
            Model: modelInfo,
            Datasets: datasets,
            GpuVramGb: gpuVramGb,
            History: history);

        return TrainingMethodAdvisor.Recommend(input, _catalog);
    }

    /// <summary>
    /// Normalizes a training selection (deduplicating packs, normalizing weights to 1.0,
    /// auto-detecting local JSONL custom schemas, and filling active base model metadata).
    /// </summary>
    public TrainingSelectionConfig NormalizeSelection(
        TrainingSelectionConfig selection,
        OfloConfig? currentConfig = null,
        TrainingAdvisorRecommendation? advisorSnapshot = null)
    {
        var cfg = currentConfig ?? _configStore.Load();
        List<DatasetPackSelection> datasets;
        string rationale = selection.AutoPackRationale ?? "";

        if (selection.AutoDatasetPacks)
        {
            var resolved = ResolveAutoPacks();
            datasets = resolved.Packs.ToList();
            rationale = resolved.Rationale;
        }
        else
        {
            datasets = NormalizeDatasets(selection.Datasets);
        }

        string baseTag = !string.IsNullOrWhiteSpace(selection.BaseModelTag)
            ? selection.BaseModelTag.Trim()
            : (!string.IsNullOrWhiteSpace(cfg.Training.BaseModelTag)
                ? cfg.Training.BaseModelTag.Trim()
                : (!string.IsNullOrWhiteSpace(cfg.ActiveModel.Tag) ? cfg.ActiveModel.Tag : ResolveFallbackModelTag(cfg)));

        bool tagMatchesActive = string.Equals(baseTag, cfg.ActiveModel.Tag?.Trim(), StringComparison.OrdinalIgnoreCase);
        string baseDigest = !string.IsNullOrWhiteSpace(selection.BaseModelDigest)
            ? selection.BaseModelDigest.Trim()
            : (string.Equals(baseTag, cfg.Training.BaseModelTag?.Trim(), StringComparison.OrdinalIgnoreCase)
                && !string.IsNullOrWhiteSpace(cfg.Training.BaseModelDigest)
                ? cfg.Training.BaseModelDigest.Trim()
                : (tagMatchesActive ? (cfg.ActiveModel.Digest ?? "").Trim() : ""));

        var rawSched = selection.Schedule ?? cfg.Training.EffectiveSchedule;
        var cleanSched = rawSched with
        {
            StartTimeLocal = TrainingScheduleEvaluator.TryParseHhmm(rawSched.StartTimeLocal, out int sh, out int sm)
                ? $"{sh:00}:{sm:00}" : "08:00",
            EndTimeLocal = TrainingScheduleEvaluator.TryParseHhmm(rawSched.EndTimeLocal, out int eh, out int em)
                ? $"{eh:00}:{em:00}" : "12:00",
            DaysOfWeek = TrainingScheduleEvaluator.NormalizeDaysList(rawSched.DaysOfWeek)
        };

        return new TrainingSelectionConfig(
            Method: selection.Method,
            Datasets: datasets,
            BaseModelTag: baseTag,
            BaseModelDigest: baseDigest,
            LastAdvisorSnapshot: advisorSnapshot ?? selection.LastAdvisorSnapshot,
            Schedule: cleanSched,
            AutoDatasetPacks: selection.AutoDatasetPacks,
            AutoPackRationale: rationale);
    }

    private TrainingSelectionConfig PrepareFinalSelection(TrainingSelectionConfig selection, OfloConfig current)
    {
        var preNormalized = NormalizeSelection(selection, current, advisorSnapshot: null);
        var recommendation = ComputeRecommendation(
            configOverride: current,
            datasetsOverride: preNormalized.Datasets);
        return preNormalized with { LastAdvisorSnapshot = recommendation };
    }

    private (bool Ok, string Message, OfloConfig Config) PersistSelectionLocal(
        OfloConfig current,
        TrainingSelectionConfig finalSelection)
    {
        var saved = _configStore.Save(current with { Training = finalSelection }, projectCompatFiles: true);
        string methodLabel = TrainingMethodAdvisor.ToMethodKey(finalSelection.Method).ToUpperInvariant();
        string packsLabel = string.Join("+", finalSelection.Datasets.Select(d => d.PackId));
        return (true, $"Saved {methodLabel} ({packsLabel}) · config v{saved.ConfigVersion}.", saved);
    }

    /// <summary>
    /// Validates, snapshots advisor output, and persists TrainingSelectionConfig locally via OfloConfigStore
    /// (which bumps ConfigVersion and projects &lt;trainingDir&gt;\config.json automatically).
    /// Signature matches LanStatsServer's TrainingApplyOverride delegate.
    /// </summary>
    public (bool Ok, string Message, OfloConfig Config) ApplySelectionLocal(TrainingSelectionConfig selection)
    {
        var current = _configStore.Load();
        if (!TryValidateSelection(selection, out string validationError))
        {
            return (false, validationError, current);
        }

        var finalSelection = PrepareFinalSelection(selection, current);
        return PersistSelectionLocal(current, finalSelection);
    }

    /// <summary>
    /// Saves training selection in Host/Standalone mode locally, or forwards to paired Host PC via
    /// RemoteApplyDelegate when running in Client mode (mirroring the confirmed selection locally).
    /// </summary>
    public async Task<(bool Ok, string Message, OfloConfig Config)> SaveTrainingConfigAsync(
        TrainingSelectionConfig selection,
        CancellationToken ct = default)
    {
        var current = _configStore.Load();
        if (!TryValidateSelection(selection, out string validationError))
        {
            return (false, validationError, current);
        }

        var finalSelection = PrepareFinalSelection(selection, current);

        if (OfloConfigStore.UsesRemoteServerEngine(current))
        {
            if (RemoteApplyWithConfigDelegate != null)
            {
                try
                {
                    var (ok, remoteMsg, remoteCfg) = await RemoteApplyWithConfigDelegate(finalSelection, ct).ConfigureAwait(false);
                    if (!ok)
                    {
                        string err = string.IsNullOrWhiteSpace(remoteMsg)
                            ? "Server PC rejected training config update."
                            : remoteMsg;
                        return (false, err, current);
                    }

                    var mirroredInput = remoteCfg != null
                        ? OfloConfigStore.MergeRemoteHostConfig(current, remoteCfg)
                        : (current with { Training = finalSelection });
                    var mirrored = _configStore.Save(mirroredInput, projectCompatFiles: true);
                    string okMsg = string.IsNullOrWhiteSpace(remoteMsg)
                        ? $"Synced {TrainingMethodAdvisor.ToMethodKey(finalSelection.Method).ToUpperInvariant()} config to Server PC."
                        : remoteMsg;
                    return (true, okMsg, mirrored);
                }
                catch (Exception ex)
                {
                    return (false, $"Remote Server sync failed: {ex.Message}", current);
                }
            }

            if (RemoteApplyDelegate != null)
            {
                try
                {
                    var (ok, remoteMsg) = await RemoteApplyDelegate(finalSelection, ct).ConfigureAwait(false);
                    if (!ok)
                    {
                        string err = string.IsNullOrWhiteSpace(remoteMsg)
                            ? "Server PC rejected training config update."
                            : remoteMsg;
                        return (false, err, current);
                    }

                    var mirrored = _configStore.Save(current with { Training = finalSelection }, projectCompatFiles: true);
                    string okMsg = string.IsNullOrWhiteSpace(remoteMsg)
                        ? $"Synced {TrainingMethodAdvisor.ToMethodKey(finalSelection.Method).ToUpperInvariant()} config to Server PC."
                        : remoteMsg;
                    return (true, okMsg, mirrored);
                }
                catch (Exception ex)
                {
                    return (false, $"Remote Server sync failed: {ex.Message}", current);
                }
            }

            var localClientSave = _configStore.Save(current with { Training = finalSelection }, projectCompatFiles: true);
            string unpairedMsg = OfloConfigStore.IsClusterConsumerHost(current)
                ? "Saved locally (Cluster Host — pair Main Server PC to sync)."
                : "Saved locally (Client mode — pair Host PC to sync).";
            return (true, unpairedMsg, localClientSave);
        }

        return PersistSelectionLocal(current, finalSelection);
    }

    public static bool TryValidateSelection(TrainingSelectionConfig? selection, out string error)
    {
        error = "";
        if (selection == null)
        {
            error = "Training selection cannot be null.";
            return false;
        }

        if (selection.Datasets == null || selection.Datasets.Count == 0)
        {
            error = "Select at least one dataset pack before saving.";
            return false;
        }

        foreach (var ds in selection.Datasets)
        {
            if (ds == null || string.IsNullOrWhiteSpace(ds.PackId))
            {
                error = "Dataset pack id cannot be empty.";
                return false;
            }
            if (string.Equals(ds.PackId.Trim(), "custom", StringComparison.OrdinalIgnoreCase)
                && string.IsNullOrWhiteSpace(ds.CustomPath)
                && string.IsNullOrWhiteSpace(ds.CustomHfRepo))
            {
                error = "Custom pack requires a local .jsonl file path or HuggingFace repo ID.";
                return false;
            }
        }

        return true;
    }

    private double ResolveGpuVramGb(double? explicitOverride)
    {
        if (explicitOverride.HasValue && double.IsFinite(explicitOverride.Value) && explicitOverride.Value >= 0.0)
            return explicitOverride.Value;

        if (GpuVramGbProvider != null)
        {
            try
            {
                double provided = GpuVramGbProvider();
                if (double.IsFinite(provided) && provided > 0.0)
                    return provided;
            }
            catch { }
        }

        lock (_telemetryGate)
        {
            return _observedGpuVramGb;
        }
    }

    private string ResolveFallbackModelTag(OfloConfig cfg)
    {
        if (!string.IsNullOrWhiteSpace(cfg.ActiveModel.Tag)) return cfg.ActiveModel.Tag.Trim();
        if (!string.IsNullOrWhiteSpace(cfg.Training.BaseModelTag)) return cfg.Training.BaseModelTag.Trim();
        lock (_telemetryGate)
        {
            if (!string.IsNullOrWhiteSpace(_observedLoadedModelTag)) return _observedLoadedModelTag;
            if (!string.IsNullOrWhiteSpace(_observedTrainingStatus?.BaseModelTag)) return _observedTrainingStatus!.BaseModelTag.Trim();
            if (!string.IsNullOrWhiteSpace(_observedTrainingStatus?.BaseModelLabel)) return _observedTrainingStatus!.BaseModelLabel.Trim();
        }
        return "";
    }

    private string ResolveActiveDigest(OfloConfig cfg)
    {
        if (!string.IsNullOrWhiteSpace(cfg.ActiveModel.Digest))
            return cfg.ActiveModel.Digest.Trim();
        if (!string.IsNullOrWhiteSpace(cfg.Training.BaseModelDigest))
            return cfg.Training.BaseModelDigest.Trim();
        return "";
    }

    private TrainingAdvisorHistorySummary ResolveDigestScopedHistory(OfloConfig cfg, string targetDigest)
    {
        // 1. Check live observed telemetry first (only when digest matches or unscoped)
        TrainingStatus? live;
        lock (_telemetryGate)
        {
            live = _observedTrainingStatus;
        }
        if (live != null && DigestMatches(targetDigest, live.BaseModelDigest, live.ActiveModelDigest))
        {
            int rounds = live.CompletedRounds > 0 ? live.CompletedRounds : Math.Max(0, live.Round > 0 ? live.Round - 1 : 0);
            string fitState = (live.Fit?.State ?? "none").Trim().ToLowerInvariant();
            if (string.IsNullOrWhiteSpace(fitState)) fitState = "none";
            if (rounds > 0 || fitState != "none" || live.ConsecutiveRejections > 0)
            {
                return new TrainingAdvisorHistorySummary(
                    PriorSftRounds: rounds,
                    FitState: fitState,
                    ConsecutiveRejections: Math.Max(0, live.ConsecutiveRejections));
            }
        }

        // 2. Fallback to disk status/history in resolved training directory (digest-scoped)
        try
        {
            string trainingDir = _configStore.ResolveTrainingDir(cfg);
            if (!string.IsNullOrWhiteSpace(trainingDir) && Directory.Exists(trainingDir))
            {
                string shortDigest = ShortDigestKey(targetDigest);
                var candidatePaths = new List<string>();
                if (!string.IsNullOrEmpty(shortDigest))
                {
                    candidatePaths.Add(Path.Combine(trainingDir, "state", $"history-{shortDigest}.json"));
                    candidatePaths.Add(Path.Combine(trainingDir, "state", shortDigest, "training-status.json"));
                }
                candidatePaths.Add(Path.Combine(trainingDir, "state", "training-status.json"));
                candidatePaths.Add(Path.Combine(trainingDir, "training-status.json"));

                foreach (string path in candidatePaths)
                {
                    if (!File.Exists(path)) continue;
                    var parsed = JsonSerializer.Deserialize<TrainingStatus>(File.ReadAllText(path), JsonOpts);
                    if (parsed == null) continue;
                    if (!DigestMatches(targetDigest, parsed.BaseModelDigest, parsed.ActiveModelDigest))
                        continue;

                    int rounds = parsed.CompletedRounds > 0 ? parsed.CompletedRounds : Math.Max(0, parsed.Round > 0 ? parsed.Round - 1 : 0);
                    string fitState = string.IsNullOrWhiteSpace(parsed.Fit?.State) ? "none" : parsed.Fit!.State.Trim().ToLowerInvariant();
                    return new TrainingAdvisorHistorySummary(
                        PriorSftRounds: rounds,
                        FitState: fitState,
                        ConsecutiveRejections: Math.Max(0, parsed.ConsecutiveRejections));
                }
            }
        }
        catch { }

        return TrainingAdvisorHistorySummary.Empty;
    }

    private static bool DigestMatches(string targetDigest, string? statusBaseDigest, string? statusActiveDigest)
    {
        if (string.IsNullOrWhiteSpace(targetDigest)) return true;
        string normTarget = NormalizeDigest(targetDigest);
        string normBase = NormalizeDigest(statusBaseDigest);
        string normActive = NormalizeDigest(statusActiveDigest);

        if (!string.IsNullOrEmpty(normBase))
            return string.Equals(normTarget, normBase, StringComparison.OrdinalIgnoreCase);
        if (!string.IsNullOrEmpty(normActive))
            return string.Equals(normTarget, normActive, StringComparison.OrdinalIgnoreCase);

        // Status predates digest tracking: do not carry unrelated history across an explicit digest switch
        return false;
    }

    private static string NormalizeDigest(string? digest)
    {
        if (string.IsNullOrWhiteSpace(digest)) return "";
        string d = digest.Trim();
        if (d.StartsWith("sha256:", StringComparison.OrdinalIgnoreCase))
            d = d.Substring(7);
        return d.Trim().ToLowerInvariant();
    }

    private static string ShortDigestKey(string? digest)
    {
        string norm = NormalizeDigest(digest);
        if (string.IsNullOrEmpty(norm)) return "";
        return norm.Length > 12 ? norm.Substring(0, 12) : norm;
    }

    private static List<DatasetPackSelection> NormalizeDatasets(IReadOnlyList<DatasetPackSelection>? raw)
    {
        if (raw == null || raw.Count == 0)
        {
            return new List<DatasetPackSelection>(TrainingSelectionConfig.Default.Datasets);
        }

        var merged = new Dictionary<string, DatasetPackSelection>(StringComparer.OrdinalIgnoreCase);
        var order = new List<string>();

        foreach (var item in raw)
        {
            if (item == null || string.IsNullOrWhiteSpace(item.PackId)) continue;
            string pid = item.PackId.Trim().ToLowerInvariant();
            double w = (double.IsFinite(item.Weight) && item.Weight > 0.0) ? item.Weight : 1.0;

            string? customPath = string.IsNullOrWhiteSpace(item.CustomPath) ? null : item.CustomPath.Trim();
            string? customRepo = string.IsNullOrWhiteSpace(item.CustomHfRepo) ? null : item.CustomHfRepo.Trim();
            string? customFmt = string.IsNullOrWhiteSpace(item.CustomFormat) ? null : item.CustomFormat.Trim().ToLowerInvariant();

            if (pid == "custom" && string.IsNullOrEmpty(customFmt) && !string.IsNullOrEmpty(customPath) && File.Exists(customPath))
            {
                string detected = TrainingMethodAdvisor.DetectCustomJsonlSchema(customPath);
                if (detected != "unknown")
                    customFmt = detected;
            }

            if (merged.TryGetValue(pid, out var existing))
            {
                merged[pid] = existing with
                {
                    Weight = existing.Weight + w,
                    CustomPath = customPath ?? existing.CustomPath,
                    CustomHfRepo = customRepo ?? existing.CustomHfRepo,
                    CustomFormat = customFmt ?? existing.CustomFormat
                };
            }
            else
            {
                order.Add(pid);
                merged[pid] = new DatasetPackSelection(pid, w, customPath, customRepo, customFmt);
            }
        }

        if (order.Count == 0)
            return new List<DatasetPackSelection>(TrainingSelectionConfig.Default.Datasets);

        double sum = order.Sum(k => merged[k].Weight);
        if (sum <= 0.0) sum = order.Count;

        var result = new List<DatasetPackSelection>(order.Count);
        foreach (string key in order)
        {
            var entry = merged[key];
            result.Add(entry with { Weight = Math.Round(entry.Weight / sum, 4) });
        }

        return result;
    }
}
