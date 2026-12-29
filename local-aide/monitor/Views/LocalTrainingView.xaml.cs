using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Documents;
using System.Windows.Media;
using System.Windows.Shapes;
using LocalAideMonitor.Controls;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Motion;
using LocalAideMonitor.Services;
using LocalAideMonitor.Theming;

namespace LocalAideMonitor.Views;

public partial class LocalTrainingView : UserControl
{
    private readonly SpringChannel _progressWidthSpring;
    private StatsSnapshot _lastSnap = new();
    private double _lastProgressPct;
    private string _lastProgressState = "idle";
    private string _lastLogFingerprint = "";
    private string _lastRunDetailsFingerprint = "";
    private string _lastAdvisorTelemetryFingerprint = "";
    private string _cachedTestSessionKey = "";
    private List<double> _cachedTestLosses = new();
    private List<int> _cachedTestStepIndices = new();
    private string _highestObservedVersion = "";
    private string _lastVersionBaseModel = "";

    private OfloConfigStore? _configStore;
    private TrainingOrchestratorService? _orchestrator;
    private TrainingMethod _selectedMethod = TrainingMethod.Sft;
    private readonly Dictionary<string, double> _packWeights = new(StringComparer.OrdinalIgnoreCase)
    {
        ["coding"] = 0.6,
        ["general"] = 0.4
    };
    private string _detectedCustomSchema = "";
    private bool _autoDatasetPacks;
    private string _autoPackRationale = "";
    private TrainingAdvisorRecommendation? _lastRecommendation;
    private ClusterParallelismMode _selectedParallelismMode = ClusterParallelismMode.Auto;
    private bool _containerEngine = true;
    private string _selectedTrainerBackend = "native";
    private bool _requireCluster;
    private bool? _allowDegradedSolo;
    private bool _freshSession;
    private bool _suppressSelectionEvents;
    private bool _saveInFlight;

    public event Action? PopOutLossGraphRequested;
    public event Action? ResetLossGraphRequested;
    public event Action<OfloConfig>? TrainingConfigSaved;

    public LocalTrainingView()
    {
        InitializeComponent();
        _progressWidthSpring = new SpringChannel(0.0, w => TrainProgressFill.Width = Math.Max(0.0, w), SpringSpec.UiDefault, 0.2, 0.5);
        Loaded += (_, _) =>
        {
            ThemeManager.Instance.ThemeChanged -= OnThemeChanged;
            ThemeManager.Instance.ThemeChanged += OnThemeChanged;
            var store = ResolveConfigStore();
            if (store != null)
            {
                store.ConfigChanged -= OnOfloConfigChanged;
                store.ConfigChanged += OnOfloConfigChanged;
            }
            UpdateScheduleStatusDisplay();
            RefreshAdvisorBanner();
        };
        Unloaded += (_, _) =>
        {
            ThemeManager.Instance.ThemeChanged -= OnThemeChanged;
            var store = ResolveConfigStore();
            if (store != null)
                store.ConfigChanged -= OnOfloConfigChanged;
        };
        IsVisibleChanged += (_, _) =>
        {
            if (IsVisible)
                DrawCharts(_lastSnap, includeGpuCharts: true);
        };

        UpdateMethodSegmentStyles();
        UpdatePackMixSummary();
        UpdateScheduleStatusDisplay();
        UpdateClusterTrainingPoolPill(ResolveConfigStore()?.Load(), _lastSnap.TrainingStatus);
        RefreshAdvisorBanner();
    }

    /// <summary>
    /// Wires OfloConfigStore + TrainingOrchestratorService from MainWindow while preserving
    /// parameterless new LocalTrainingView() support for XAML designer and isolated tests.
    /// </summary>
    public void ConfigureOflo(OfloConfigStore configStore, TrainingOrchestratorService orchestrator)
    {
        if (configStore == null) throw new ArgumentNullException(nameof(configStore));
        if (orchestrator == null) throw new ArgumentNullException(nameof(orchestrator));

        if (_configStore != null)
            _configStore.ConfigChanged -= OnOfloConfigChanged;

        _configStore = configStore;
        _orchestrator = orchestrator;
        _configStore.ConfigChanged += OnOfloConfigChanged;

        _orchestrator.UpdateObservedTelemetry(_lastSnap);
        ApplyConfigToControls(_configStore.Load());
    }

    private void OnOfloConfigChanged(OfloConfig updated)
    {
        if (!Dispatcher.CheckAccess())
        {
            Dispatcher.BeginInvoke(new Action(() => ApplyConfigToControls(updated)));
            return;
        }
        ApplyConfigToControls(updated);
    }

    private void ApplyConfigToControls(OfloConfig cfg)
    {
        _suppressSelectionEvents = true;
        try
        {
            var tr = cfg.Training ?? TrainingSelectionConfig.Default;
            _selectedMethod = tr.Method;

            _packWeights.Clear();
            var activePacks = (tr.Datasets != null && tr.Datasets.Count > 0)
                ? tr.Datasets
                : TrainingSelectionConfig.Default.Datasets;

            string customText = "";
            string customSchema = "";
            foreach (var ds in activePacks)
            {
                if (ds == null || string.IsNullOrWhiteSpace(ds.PackId)) continue;
                string pid = ds.PackId.Trim().ToLowerInvariant();
                _packWeights[pid] = ds.Weight > 0 ? ds.Weight : 1.0;
                if (pid == "custom")
                {
                    customText = !string.IsNullOrWhiteSpace(ds.CustomPath)
                        ? ds.CustomPath!
                        : (ds.CustomHfRepo ?? "");
                    customSchema = ds.CustomFormat ?? "";
                }
            }

            PackCodingChip.IsChecked = _packWeights.ContainsKey("coding");
            PackLiteratureChip.IsChecked = _packWeights.ContainsKey("literature");
            PackMathChip.IsChecked = _packWeights.ContainsKey("math");
            PackGeneralChip.IsChecked = _packWeights.ContainsKey("general");
            bool hasCustom = _packWeights.ContainsKey("custom");
            PackCustomChip.IsChecked = hasCustom;
            CustomDatasetRow.Visibility = hasCustom ? Visibility.Visible : Visibility.Collapsed;

            _autoDatasetPacks = tr.AutoDatasetPacks;
            _autoPackRationale = tr.AutoPackRationale ?? "";
            PackAutoChip.IsChecked = _autoDatasetPacks;
            if (_autoDatasetPacks && string.IsNullOrWhiteSpace(_autoPackRationale))
            {
                var orch = ResolveOrchestrator();
                var autoRes = orch != null
                    ? orch.ResolveAutoPacks()
                    : AutoDatasetPackResolver.ResolveAutoPacks(null, null, 0);
                _autoPackRationale = autoRes.Rationale;
            }
            UpdateAutoPackRationaleDisplay();

            var sched = tr.EffectiveSchedule;
            ScheduleEnabledToggle.IsChecked = sched.Enabled;
            ScheduleEnabledToggle.Content = sched.Enabled ? "AUTO-SCHEDULE: ON" : "AUTO-SCHEDULE: OFF";
            if (!string.Equals(ScheduleStartInput.Text, sched.StartTimeLocal, StringComparison.Ordinal))
                ScheduleStartInput.Text = sched.StartTimeLocal;
            if (!string.Equals(ScheduleEndInput.Text, sched.EndTimeLocal, StringComparison.Ordinal))
                ScheduleEndInput.Text = sched.EndTimeLocal;

            var enabledDays = new HashSet<string>(
                TrainingScheduleEvaluator.NormalizeDaysList(sched.DaysOfWeek),
                StringComparer.OrdinalIgnoreCase);
            DayMonChip.IsChecked = enabledDays.Contains("Mon");
            DayTueChip.IsChecked = enabledDays.Contains("Tue");
            DayWedChip.IsChecked = enabledDays.Contains("Wed");
            DayThuChip.IsChecked = enabledDays.Contains("Thu");
            DayFriChip.IsChecked = enabledDays.Contains("Fri");
            DaySatChip.IsChecked = enabledDays.Contains("Sat");
            DaySunChip.IsChecked = enabledDays.Contains("Sun");
            PauseOnActiveQueryCheck.IsChecked = sched.PauseOnActiveQuery;

            if (!string.Equals(CustomDatasetInput.Text, customText, StringComparison.Ordinal))
                CustomDatasetInput.Text = customText;
            _detectedCustomSchema = customSchema;
            UpdateCustomSchemaHint(customText);

            string modelTag = !string.IsNullOrWhiteSpace(tr.BaseModelTag)
                ? tr.BaseModelTag
                : (!string.IsNullOrWhiteSpace(cfg.ActiveModel.Tag) ? cfg.ActiveModel.Tag : "");
            UpdateActiveTrainingModelBadge(modelTag);

            var ct = cfg.Cluster?.Training ?? ClusterTrainingConfigDto.Default;
            bool hasPairedPeers = HasPairedClusterPeers(cfg, _lastSnap);
            _selectedParallelismMode = ct.ParallelismMode;
            _containerEngine = ct.ContainerEngine;
            _selectedTrainerBackend = ClusterTrainerBackendCatalog.Normalize(ct.TrainerBackend);
            _allowDegradedSolo = ct.AllowDegradedSolo;
            _requireCluster = ct.EffectiveRequireCluster(hasPairedPeers);
            _freshSession = ct.FreshSession;
            SyncClusterTrainingControlVisuals();
        }
        finally
        {
            _suppressSelectionEvents = false;
        }

        UpdateMethodSegmentStyles();
        UpdatePackMixSummary();
        UpdateScheduleStatusDisplay();
        UpdateClusterTrainingPoolPill(cfg, _lastSnap.TrainingStatus);
        RefreshAdvisorBanner();
    }

    public static bool HasPairedClusterPeers(OfloConfig? cfg, StatsSnapshot? snap = null)
    {
        if (cfg != null)
        {
            if (cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip))
                return true;
            if (cfg.Cluster?.ManualPeerIps is { Count: > 0 })
                return true;
            if (cfg.Cluster?.PeerOverrides is { Count: > 0 })
                return true;
        }
        if (snap?.ContributingNodes != null && snap.ContributingNodes.Count >= 2)
            return true;
        if (snap?.ConfiguredPendingNodes != null && snap.ConfiguredPendingNodes.Count > 0)
            return true;
        var liveCluster = App.Instance?.StatsPoller?.LatestClusterStatus;
        if (liveCluster != null && ((liveCluster.Peers?.Count ?? 0) >= 2 || (liveCluster.Leases?.Count ?? 0) >= 2))
            return true;
        return false;
    }

    private void SyncClusterTrainingControlVisuals()
    {
        if (ContainerEngineToggle != null)
        {
            ContainerEngineToggle.IsChecked = _containerEngine;
            ContainerEngineToggle.Content = _containerEngine ? "CONTAINER: ON" : "CONTAINER: OFF";
        }
        if (TrainerBackendCombo != null)
        {
            string wantBackend = ClusterTrainerBackendCatalog.Normalize(_selectedTrainerBackend);
            for (int i = 0; i < TrainerBackendCombo.Items.Count; i++)
            {
                if (TrainerBackendCombo.Items[i] is ComboBoxItem cbi
                    && string.Equals(cbi.Tag as string, wantBackend, StringComparison.OrdinalIgnoreCase))
                {
                    TrainerBackendCombo.SelectedIndex = i;
                    break;
                }
            }
        }
        if (ParallelismModeCombo != null)
        {
            string wantTag = _selectedParallelismMode.ToCliArg();
            for (int i = 0; i < ParallelismModeCombo.Items.Count; i++)
            {
                if (ParallelismModeCombo.Items[i] is ComboBoxItem cbi
                    && string.Equals(cbi.Tag as string, wantTag, StringComparison.OrdinalIgnoreCase))
                {
                    ParallelismModeCombo.SelectedIndex = i;
                    break;
                }
            }
        }
        if (StrictClusterToggle != null)
        {
            StrictClusterToggle.IsChecked = _requireCluster;
            StrictClusterToggle.Content = _requireCluster ? "STRICT CLUSTER: ON" : "STRICT CLUSTER: OFF";
        }
        if (RunOriginNewChip != null) RunOriginNewChip.IsChecked = _freshSession;
        if (RunOriginResumeChip != null) RunOriginResumeChip.IsChecked = !_freshSession;
        UpdateCompactSummaryStrip();
    }

    private void PersistClusterTrainingControls()
    {
        var cfgStore = ResolveConfigStore();
        if (cfgStore == null) return;
        try
        {
            var cur = cfgStore.Load();
            var curCluster = cur.Cluster ?? ClusterConfigDto.Default;
            var curTrain = curCluster.Training ?? ClusterTrainingConfigDto.Default;
            var nextTrain = curTrain with
            {
                ParallelismMode = _selectedParallelismMode,
                ContainerEngine = _containerEngine,
                TrainerBackend = ClusterTrainerBackendCatalog.Normalize(_selectedTrainerBackend),
                RequireCluster = _requireCluster,
                AllowDegradedSolo = _allowDegradedSolo,
                FreshSession = _freshSession
            };
            var (saved, changed) = cfgStore.SaveConfig(cur with { Cluster = curCluster with { Training = nextTrain } }, projectCompatFiles: true);
            if (changed)
            {
                TrainingConfigSaved?.Invoke(saved);
                UpdateClusterTrainingPoolPill(saved, _lastSnap.TrainingStatus);
                UpdateCompactSummaryStrip();
                _ = App.Instance?.StatsPoller?.PushLocalClusterConfigAsync(saved);

                if (OfloConfigStore.UsesRemoteServerEngine(cur)
                    && OfloConfigStore.ResolveEngineTargetMode(cur) == EngineTargetMode.ClientPaired)
                {
                    var trainToPush = nextTrain;
                    _ = Task.Run(async () =>
                    {
                        OfloControlClient? owned = null;
                        try
                        {
                            var client = App.Instance?.OfloControlClient ?? (owned = new OfloControlClient(cfgStore));
                            var remoteCfg = await client.ApplyClusterTrainingConfigAsync(trainToPush, CancellationToken.None).ConfigureAwait(false);
                            if (remoteCfg != null)
                            {
                                var merged = OfloConfigStore.MergeRemoteHostConfig(cfgStore.Load(), remoteCfg);
                                cfgStore.SaveConfig(merged, projectCompatFiles: true);
                            }
                        }
                        catch { }
                        finally { owned?.Dispose(); }
                    });
                }
            }
        }
        catch { }
    }

    private void ContainerEngineToggle_Click(object sender, RoutedEventArgs e)
    {
        if (_suppressSelectionEvents || ContainerEngineToggle == null) return;
        _containerEngine = ContainerEngineToggle.IsChecked == true;
        ContainerEngineToggle.Content = _containerEngine ? "CONTAINER: ON" : "CONTAINER: OFF";
        PersistClusterTrainingControls();
    }

    private void TrainerBackendCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_suppressSelectionEvents || TrainerBackendCombo?.SelectedItem is not ComboBoxItem cbi) return;
        _selectedTrainerBackend = ClusterTrainerBackendCatalog.Normalize(cbi.Tag as string);
        PersistClusterTrainingControls();
    }

    private void ParallelismModeCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_suppressSelectionEvents || ParallelismModeCombo?.SelectedItem is not ComboBoxItem cbi) return;
        _selectedParallelismMode = ClusterEnumExtensions.ParseParallelismMode(cbi.Tag as string);
        PersistClusterTrainingControls();
    }

    private void StrictClusterToggle_Click(object sender, RoutedEventArgs e)
    {
        if (_suppressSelectionEvents || StrictClusterToggle == null) return;
        _requireCluster = StrictClusterToggle.IsChecked == true;
        _allowDegradedSolo = _requireCluster ? false : true;
        StrictClusterToggle.Content = _requireCluster ? "STRICT CLUSTER: ON" : "STRICT CLUSTER: OFF";
        PersistClusterTrainingControls();
    }

    private void RunOriginNewChip_Click(object sender, RoutedEventArgs e)
    {
        if (_suppressSelectionEvents) return;
        _freshSession = true;
        _suppressSelectionEvents = true;
        try { SyncClusterTrainingControlVisuals(); }
        finally { _suppressSelectionEvents = false; }
        PersistClusterTrainingControls();
    }

    private void RunOriginResumeChip_Click(object sender, RoutedEventArgs e)
    {
        if (_suppressSelectionEvents) return;
        _freshSession = false;
        _suppressSelectionEvents = true;
        try { SyncClusterTrainingControlVisuals(); }
        finally { _suppressSelectionEvents = false; }
        PersistClusterTrainingControls();
    }

    public static string BuildClusterFaultAlertText(
        TrainingStatus? ts,
        ClusterStatusSnapshot? clusterStatus = null,
        string? daemonError = null)
    {
        var errParts = new List<string>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        void AddErr(string? raw)
        {
            string s = (raw ?? "").Trim();
            if (!string.IsNullOrEmpty(s) && seen.Add(s))
                errParts.Add(s);
        }

        AddErr(ts?.ClusterError);
        if (ts?.Devices is { Count: > 0 })
        {
            foreach (var d in ts.Devices)
            {
                if (d == null) continue;
                if (!string.IsNullOrWhiteSpace(d.Error) || !d.Healthy)
                {
                    string host = !string.IsNullOrWhiteSpace(d.Hostname) ? d.Hostname.Trim() : d.NodeId.Trim();
                    string reason = !string.IsNullOrWhiteSpace(d.Error) ? d.Error!.Trim() : "device unhealthy";
                    AddErr($"{host}: {reason}");
                }
            }
        }
        AddErr(clusterStatus?.ClusterError);
        AddErr(clusterStatus?.Training?.ClusterError);
        AddErr(clusterStatus?.Training?.LastError);
        if (clusterStatus?.ClusterErrors is { Count: > 0 })
        {
            foreach (var ce in clusterStatus.ClusterErrors) AddErr(ce);
        }
        AddErr(daemonError);

        string err = string.Join("  |  ", errParts);
        string solo = !string.IsNullOrWhiteSpace(ts?.DegradedSoloReason)
            ? ts!.DegradedSoloReason.Trim()
            : (!string.IsNullOrWhiteSpace(clusterStatus?.Training?.DegradedSoloReason)
                ? clusterStatus!.Training!.DegradedSoloReason!.Trim()
                : (clusterStatus?.DegradedSoloReason ?? "").Trim());

        if (string.IsNullOrEmpty(err) && string.IsNullOrEmpty(solo)) return "";
        if (!string.IsNullOrEmpty(err) && !string.IsNullOrEmpty(solo))
            return $"CLUSTER FAULT: {err}  |  DEGRADED SOLO: {solo}";
        if (!string.IsNullOrEmpty(err))
            return $"CLUSTER FAULT: {err}";
        return $"DEGRADED SOLO MODE: {solo}";
    }

    public static string FormatHardwareAndLinkBadge(TrainingStatus? ts, GpuInfo? fallbackGpu = null)
    {
        var parts = new List<string>(4);
        string hw = HardwareBackendFormatter.FormatBadge(ts?.HardwareBackend ?? fallbackGpu?.Backend, null, fallbackGpu?.Name);
        if (string.IsNullOrEmpty(hw) && ts?.Devices is { Count: > 0 })
        {
            var backends = ts.Devices
                .Select(d => HardwareBackendFormatter.FormatBadge(d?.DeviceBackend, null, d?.DeviceName))
                .Where(b => !string.IsNullOrEmpty(b))
                .Distinct(StringComparer.OrdinalIgnoreCase)
                .ToList();
            if (backends.Count > 0)
                hw = string.Join("+", backends);
        }
        if (!string.IsNullOrEmpty(hw))
            parts.Add(hw);

        string link = ClusterTelemetryFormatter.FormatLinkClassBadge(ts?.ActiveLinkClass);
        if (!string.IsNullOrEmpty(link))
            parts.Add(link);
        if (ts?.RttMs is double rtt && double.IsFinite(rtt) && rtt >= 0)
            parts.Add(string.Create(CultureInfo.InvariantCulture, $"{rtt:0.#}ms"));
        if (ts?.GoodputMbps is double gp && double.IsFinite(gp) && gp > 0.05)
            parts.Add(string.Create(CultureInfo.InvariantCulture, $"{gp:0.#} Mbps"));

        return string.Join(" · ", parts);
    }

    public static string FormatClusterTrainingPoolSummary(
        OfloConfig? cfg,
        TrainingStatus? ts = null,
        IReadOnlyList<ClusterTrainParticipantDto>? liveParticipants = null,
        string? localGpuName = null,
        long localVramTotalMb = 0,
        ClusterTrainingTelemetrySnapshot? telemetryOverride = null)
    {
        var cluster = cfg?.Cluster ?? ClusterConfigDto.Default;
        var trainCfg = cluster.Training ?? ClusterTrainingConfigDto.Default;
        var tel = telemetryOverride ?? ClusterTrainingTelemetryStore.Get(ts);

        string rawMode = !string.IsNullOrWhiteSpace(ts?.ParallelismMode)
            ? ts!.ParallelismMode.Trim()
            : (!string.IsNullOrWhiteSpace(tel?.ParallelismMode)
                ? tel!.ParallelismMode!.Trim()
                : (trainCfg.ParallelismMode != ClusterParallelismMode.Auto ? trainCfg.ParallelismMode.ToCliArg() : ""));

        bool isHybridMode = rawMode.Equals("hybrid", StringComparison.OrdinalIgnoreCase)
            || tel?.AsyncReplica == true
            || ClusterTelemetryFormatter.IsAsyncCoupling(tel?.SyncCoupling, tel?.AsyncReplica)
            || tel?.AsyncAcceptedCount.HasValue == true
            || tel?.AsyncRejectedStaleCount.HasValue == true
            || tel?.AsyncRejectedCosineCount.HasValue == true
            || tel?.AsyncPendingCount.HasValue == true;

        string strat;
        if (isHybridMode)
        {
            strat = "Hybrid (Wired 1F1B + Wi-Fi Async τ≤2)";
        }
        else
        {
            strat = !string.IsNullOrWhiteSpace(ts?.SyncStrategy)
                ? ts!.SyncStrategy
                : (trainCfg.SyncStrategy == ClusterTrainSyncStrategy.SyncDdpGloo ? "DDP" : "DiLoCo");
            if (strat.Equals("SyncDdpGloo", StringComparison.OrdinalIgnoreCase) || strat.Equals("syncDdpGloo", StringComparison.OrdinalIgnoreCase))
                strat = "DDP";
            else if (strat.Equals("diLoCo", StringComparison.OrdinalIgnoreCase) || strat.Equals("DiLoCo", StringComparison.OrdinalIgnoreCase))
                strat = "DiLoCo";
        }

        int round = ts != null && ts.ClusterSyncRound > 0 ? ts.ClusterSyncRound : (ts?.Round ?? 0);
        string roundLabel = round > 0 ? $"Round {round}" : (ts?.ClusterTrainingActive == true ? "Syncing" : "Ready");

        var extraParts = new List<string>(4);
        if (tel?.EffectiveMonotonicSpeedupPct is double speedupPct && double.IsFinite(speedupPct))
        {
            extraParts.Add(string.Create(CultureInfo.InvariantCulture, $"{(speedupPct >= 0 ? "+" : "")}{speedupPct:0.#}% vs prior stack"));
        }
        if (tel != null && (tel.AsyncAcceptedCount.HasValue || tel.AsyncRejectedStaleCount.HasValue
            || tel.AsyncRejectedCosineCount.HasValue || tel.AsyncPendingCount.HasValue))
        {
            int acc = tel.AsyncAcceptedCount ?? 0;
            int stale = tel.AsyncRejectedStaleCount ?? 0;
            int cos = tel.AsyncRejectedCosineCount ?? 0;
            int pend = tel.AsyncPendingCount ?? 0;
            string pendPart = pend > 0 ? $" / {pend} pending" : "";
            extraParts.Add($"async {acc} ok / {stale} stale / {cos} cos{pendPart}");
        }
        if (tel?.DeltaCompressionRatio is double zstd && double.IsFinite(zstd) && zstd > 1.005)
        {
            extraParts.Add(string.Create(CultureInfo.InvariantCulture, $"zstd {zstd:0.0}x"));
        }
        if (!string.IsNullOrWhiteSpace(tel?.AutoReroutedReason))
        {
            extraParts.Add($"rerouted: {tel!.AutoReroutedReason!.Trim()}");
        }
        string extraSuffix = extraParts.Count > 0 ? " · " + string.Join(" · ", extraParts) : "";

        if (liveParticipants != null && liveParticipants.Count > 0)
        {
            var included = liveParticipants.Where(p => p.Included).ToList();
            var excluded = liveParticipants.Where(p => !p.Included).ToList();
            long totalMb = included.Sum(p => Math.Max(0, p.VramTotalMb));
            string gpuNames = included.Count > 0
                ? string.Join(" + ", included.Select(p => $"{p.HostName} ({p.GpuName})"))
                : "0 active GPUs";
            string exclNote = excluded.Count > 0 ? $" · Host excluded ({excluded.Count})" : "";
            string vramNote = totalMb > 0 ? $" · {totalMb / 1024.0:0.#} GB VRAM" : "";
            return $"{included.Count} GPU(s): {gpuNames}{vramNote}{exclNote} · {strat} ({roundLabel}){extraSuffix}";
        }

        if (ts?.ParticipatingNodes is { Count: > 0 } statusNodes)
        {
            string vramNote = ts.CombinedVramMb > 0 ? $" · {ts.CombinedVramMb / 1024.0:0.#} GB VRAM" : "";
            return $"{statusNodes.Count} GPU(s): {string.Join(" + ", statusNodes)}{vramNote} · {strat} ({roundLabel}){extraSuffix}";
        }

        if (cfg != null)
        {
            var pool = ClusterTrainingParticipantPlanner.EvaluateParticipants(cfg, localGpuName, localVramTotalMb);
            string names = pool.IncludedParticipants.Count > 0
                ? string.Join(" + ", pool.IncludedParticipants.Select(p => $"{p.HostName} ({p.GpuName})"))
                : "0 active GPUs";
            string exclNote = pool.ExcludedParticipants.Count > 0 ? " · Host excluded (contribution OFF)" : "";
            string vramNote = pool.CombinedVramMb > 0 ? $" · {pool.CombinedVramMb / 1024.0:0.#} GB VRAM" : "";
            return $"{pool.IncludedParticipants.Count} GPU(s): {names}{vramNote}{exclNote} · {strat} ({roundLabel}){extraSuffix}";
        }

        return $"Cluster Pool · {strat} ({roundLabel}){extraSuffix}";
    }

    public static string FormatTrainingWorkerCardLine(ContributingGpuNodeDto node)
    {
        string slotSuffix = !string.IsNullOrWhiteSpace(node.DeviceSlotId) ? $" ({node.DeviceSlotId.Trim()})" : "";
        string badge = ClusterTelemetryFormatter.FormatPipelineStageOrTierBadge(node);
        if (node.IsPendingLease || string.Equals(node.LeaseState, "pending", StringComparison.OrdinalIgnoreCase))
        {
            string pendVram = node.VramTotalMb > 0
                ? string.Create(CultureInfo.InvariantCulture, $" · {node.VramTotalMb / 1024.0:0.0}G")
                : "";
            return $"{node.MachineName}{slotSuffix} [{badge}]{pendVram}";
        }
        string phaseTag = ClusterTelemetryFormatter.FormatWorkerPhase(node.WorkerPhase);
        string hwTag = HardwareBackendFormatter.FormatBadge(node.DeviceBackend, null, node.GpuName);
        string hwPart = string.IsNullOrEmpty(hwTag) ? "" : $" · {hwTag}";
        string linkTag = ClusterTelemetryFormatter.FormatLinkClassBadge(node.LinkClass, node.EstimatedBandwidthMbps);
        string linkPart = string.IsNullOrEmpty(linkTag) ? "" : $" · {linkTag}";
        string rttPart = node.LastRttMs is double rtt && double.IsFinite(rtt) && rtt >= 0
            ? string.Create(CultureInfo.InvariantCulture, $" · {rtt:0.#}ms")
            : "";
        string goodputPart = node.GoodputMbps is double gp && double.IsFinite(gp) && gp > 0.05
            ? string.Create(CultureInfo.InvariantCulture, $" · {gp:0.#} Mbps")
            : "";
        string couplingBadge = ClusterTelemetryFormatter.FormatSyncCouplingBadge(node.SyncCoupling, node.AsyncReplica, node.LastStalenessTau);
        string couplingPart = !string.IsNullOrEmpty(couplingBadge)
            && !(couplingBadge == "TIER-3 OFFLOAD" && badge.Contains("EVAL OFFLOAD", StringComparison.OrdinalIgnoreCase))
            ? $" · {couplingBadge}"
            : "";
        string ttlPart = node.LeaseTtlSec is int ttl && ttl > 0
            ? $" · {ttl}s TTL"
            : "";
        string zstdPart = node.DeltaCompressionRatio is double zstd && double.IsFinite(zstd) && zstd > 1.005
            ? string.Create(CultureInfo.InvariantCulture, $" · zstd {zstd:0.0}x")
            : "";
        string vram = node.VramTotalMb > 0
            ? string.Create(CultureInfo.InvariantCulture, $"{node.VramUsedMb / 1024.0:0.0}/{node.VramTotalMb / 1024.0:0.0}G")
            : "0G";
        string speed = node.ThroughputMetric > 0.005
            ? string.Create(CultureInfo.InvariantCulture, $" · {node.ThroughputMetric:0.00} samp/s")
            : "";
        string speedupPart = node.MonotonicSpeedupPct is double sp && double.IsFinite(sp)
            ? string.Create(CultureInfo.InvariantCulture, $" · {(sp >= 0 ? "+" : "")}{sp:0.#}% vs prior stack")
            : "";
        string reroutePart = !string.IsNullOrWhiteSpace(node.AutoReroutedReason)
            ? $" · rerouted: {node.AutoReroutedReason.Trim()}"
            : "";
        return $"{node.MachineName}{slotSuffix} [{badge}]{hwPart} · {phaseTag}{linkPart}{rttPart}{goodputPart}{couplingPart}{ttlPart}{zstdPart} · GPU {node.UtilPct}% · VRAM {vram}{speed}{speedupPart}{reroutePart}";
    }

    private void RenderClusterTrainingWorkerCards(
        IReadOnlyList<ContributingGpuNodeDto>? nodes,
        IReadOnlyList<ContributingGpuNodeDto>? pendingNodes = null,
        TrainingStatus? ts = null)
    {
        var activeList = nodes ?? Array.Empty<ContributingGpuNodeDto>();
        var pendingList = pendingNodes ?? Array.Empty<ContributingGpuNodeDto>();
        var list = activeList.Concat(pendingList.Select(p => p with { IsPendingLease = true, LeaseState = "pending" })).ToList();

        if (ClusterFaultAlertBanner != null && ClusterFaultAlertText != null)
        {
            string faultMsg = BuildClusterFaultAlertText(
                ts,
                App.Instance?.StatsPoller?.LatestClusterStatus,
                App.Instance?.ClusterDaemonService?.LastError);
            if (!string.IsNullOrEmpty(faultMsg))
            {
                ClusterFaultAlertText.Text = faultMsg;
                ClusterFaultAlertBanner.Visibility = Visibility.Visible;
            }
            else
            {
                ClusterFaultAlertText.Text = "";
                ClusterFaultAlertBanner.Visibility = Visibility.Collapsed;
            }
        }

        if (ClusterTrainWorkerCardsPanel != null)
        {
            ClusterTrainWorkerCardsPanel.Children.Clear();
            bool showCards = pendingList.Count > 0 || activeList.Count > 1 || activeList.Any(n =>
                !string.IsNullOrWhiteSpace(n.WorkerPhase)
                || !string.IsNullOrWhiteSpace(n.AssignedTrainingTier)
                || !string.IsNullOrWhiteSpace(n.WorkerError)
                || n.PipelineStageIndex.HasValue);
            if (showCards && list.Count > 0)
            {
                ClusterTrainWorkerCardsPanel.Visibility = Visibility.Visible;
                foreach (var n in list)
                {
                    bool isPending = n.IsPendingLease || string.Equals(n.LeaseState, "pending", StringComparison.OrdinalIgnoreCase);
                    bool isErr = !isPending && (!string.IsNullOrWhiteSpace(n.WorkerError)
                        || string.Equals(n.WorkerPhase, "error", StringComparison.OrdinalIgnoreCase));
                    string conciseErr = !string.IsNullOrWhiteSpace(n.WorkerError)
                        ? n.WorkerError!.Trim()
                        : "Worker reported error phase";
                    var card = new Border
                    {
                        BorderThickness = new Thickness(1),
                        CornerRadius = new CornerRadius(10),
                        Padding = new Thickness(9, 5, 9, 5),
                        Margin = new Thickness(0, 0, 6, 4),
                        ToolTip = isErr
                            ? $"{n.MachineName} · {n.GpuName}\nERROR: {conciseErr}"
                            : (isPending
                                ? $"{n.MachineName} · {n.GpuName}\nWaiting for active :11438 lease heartbeat"
                                : $"{n.MachineName} · {n.GpuName}")
                    };
                    card.SetResourceReference(Border.BackgroundProperty, isPending ? "TintWarningBg" : "SurfaceWindow");
                    card.SetResourceReference(Border.BorderBrushProperty, isErr ? "SignalDanger" : (isPending ? "SignalWarning" : (n.IsLocalMachine ? "SignalLocal" : "BorderHairline")));

                    var stack = new StackPanel();
                    var line = new TextBlock
                    {
                        Text = FormatTrainingWorkerCardLine(n),
                        FontFamily = (FontFamily)FindResource("MonoFontFamily"),
                        FontSize = 9.5
                    };
                    line.SetResourceReference(TextBlock.ForegroundProperty, isErr ? "SignalDanger" : (isPending ? "SignalWarning" : "TextPrimary"));
                    stack.Children.Add(line);

                    if (!isPending)
                    {
                        double vramPct = n.VramTotalMb > 0 ? Math.Clamp(n.VramUsedMb * 100.0 / n.VramTotalMb, 0, 100) : 0;
                        var bar = new ProgressBar
                        {
                            Minimum = 0,
                            Maximum = 100,
                            Value = vramPct,
                            Height = 3,
                            Margin = new Thickness(0, 2, 0, 0),
                            BorderThickness = new Thickness(0)
                        };
                        bar.SetResourceReference(ProgressBar.BackgroundProperty, "SurfaceControl");
                        bar.SetResourceReference(ProgressBar.ForegroundProperty, isErr ? "SignalDanger" : "SignalLocal");
                        stack.Children.Add(bar);
                    }

                    if (isErr)
                    {
                        var errLine = new TextBlock
                        {
                            Text = $"ERR: {conciseErr}",
                            FontFamily = (FontFamily)FindResource("MonoFontFamily"),
                            FontSize = 9,
                            MaxWidth = 360,
                            TextTrimming = TextTrimming.CharacterEllipsis,
                            ToolTip = conciseErr,
                            Margin = new Thickness(0, 2, 0, 0)
                        };
                        errLine.SetResourceReference(TextBlock.ForegroundProperty, "SignalDanger");
                        stack.Children.Add(errLine);
                    }

                    card.Child = stack;
                    ClusterTrainWorkerCardsPanel.Children.Add(card);
                }
            }
            else
            {
                ClusterTrainWorkerCardsPanel.Visibility = Visibility.Collapsed;
            }
        }

        if (ClusterTrainWorkerErrorBanner != null && ClusterTrainWorkerErrorText != null)
        {
            string errMsg = ClusterTelemetryFormatter.FormatWorkerErrorBanner(
                activeList,
                daemonLastError: App.Instance?.ClusterDaemonService?.LastError);
            if (!string.IsNullOrEmpty(errMsg))
            {
                ClusterTrainWorkerErrorText.Text = $"CLUSTER WORKER ERROR: {errMsg}";
                ClusterTrainWorkerErrorBanner.Visibility = Visibility.Visible;
            }
            else
            {
                ClusterTrainWorkerErrorText.Text = "";
                ClusterTrainWorkerErrorBanner.Visibility = Visibility.Collapsed;
            }
        }
    }

    private void UpdateStrataTrainingTelemetryPill(TrainingStatus? ts)
    {
        if (!IsInitialized || StrataTrainingTelemetryPill == null || StrataTelemetrySummaryText == null)
            return;

        var clusterTelemetry = ClusterTrainingTelemetryStore.Get(ts);
        var st = ts?.StrataTraining ?? clusterTelemetry?.StrataTraining;
        if (st == null || !st.Active)
        {
            StrataTrainingTelemetryPill.Visibility = Visibility.Collapsed;
            return;
        }

        StrataTrainingTelemetryPill.Visibility = Visibility.Visible;
        StrataTelemetrySummaryText.Text = st.FormatSummaryLine();
        StrataTrainingTelemetryPill.ToolTip = string.Create(
            CultureInfo.InvariantCulture,
            $"VRAM pool {st.VramCacheUsedMb:0.#}/{st.VramCacheBudgetMb:0.#} MiB · RAM pool {st.RamCacheUsedMb:0.#}/{st.RamCacheBudgetMb:0.#} MiB · NVMe cache {st.NvmeCacheUsedMb:0.#} MiB · OOM evictions: {st.CacheOomEvictions}");

        string? loraPath = !string.IsNullOrWhiteSpace(ts?.ExportedGgufLoraPath)
            ? ts!.ExportedGgufLoraPath
            : (!string.IsNullOrWhiteSpace(st.ExportedGgufLoraPath)
                ? st.ExportedGgufLoraPath
                : clusterTelemetry?.ExportedGgufLoraPath);
        if (StrataGgufLoraBadge != null && StrataGgufLoraBadgeText != null)
        {
            bool hasLora = !string.IsNullOrWhiteSpace(loraPath);
            StrataGgufLoraBadge.Visibility = hasLora ? Visibility.Visible : Visibility.Collapsed;
            if (hasLora)
            {
                StrataGgufLoraBadgeText.Text = "GGUF LoRA READY";
                StrataGgufLoraBadge.ToolTip = loraPath;
            }
        }
    }

    private void UpdateClusterTrainingPoolPill(OfloConfig? cfg, TrainingStatus? ts)
    {
        RenderClusterTrainingWorkerCards(_lastSnap.ContributingNodes, _lastSnap.ConfiguredPendingNodes, ts);
        UpdateStrataTrainingTelemetryPill(ts);
        if (!IsInitialized || ClusterTrainingPoolPill == null || ClusterPoolSummaryText == null || ClusterPoolStrategyText == null)
            return;

        var cluster = cfg?.Cluster ?? ClusterConfigDto.Default;
        var trainCfg = cluster.Training ?? ClusterTrainingConfigDto.Default;
        var tState = (ts?.State ?? "idle").Trim().ToLowerInvariant();
        bool clusterTrainingLive = App.Instance?.StatsPoller?.LatestClusterStatus?.Training?.Active == true;
        bool isTrainingActive = (tState == "running" || tState == "evaluating")
            && (_lastSnap.PidAlive || _lastSnap.ActiveLocked || clusterTrainingLive);
        bool showPill = (isTrainingActive && ts?.ClusterTrainingActive == true)
            || (cfg != null && (cfg.Role == OfloRole.Cluster || cluster.Enabled) && trainCfg.Enabled);

        ClusterTrainingPoolPill.Visibility = showPill ? Visibility.Visible : Visibility.Collapsed;
        if (!showPill) return;

        string localGpuName = _lastSnap.Gpu?.Available == true ? _lastSnap.Gpu.Name : "";
        long localVramMb = _lastSnap.Gpu?.Available == true ? _lastSnap.Gpu.VramTotalMb : 0;
        ClusterPoolSummaryText.Text = FormatClusterTrainingPoolSummary(cfg, ts, null, localGpuName, localVramMb);

        var clusterTelemetry = ClusterTrainingTelemetryStore.Get(ts);
        string rawParMode = !string.IsNullOrWhiteSpace(ts?.ParallelismMode)
            ? ts!.ParallelismMode
            : (!string.IsNullOrWhiteSpace(clusterTelemetry?.ParallelismMode) ? clusterTelemetry!.ParallelismMode! : "");
        string strat = rawParMode.Equals("hybrid", StringComparison.OrdinalIgnoreCase)
            ? "Wired 1F1B + Wi-Fi Async τ≤2"
            : (!string.IsNullOrWhiteSpace(rawParMode)
                ? rawParMode
                : (trainCfg.ParallelismMode == ClusterParallelismMode.Hybrid
                    ? "Wired 1F1B + Wi-Fi Async τ≤2"
                    : (trainCfg.ParallelismMode != ClusterParallelismMode.Auto
                        ? trainCfg.ParallelismMode.ToDisplayLabel()
                        : (!string.IsNullOrWhiteSpace(ts?.SyncStrategy)
                            ? (ts!.SyncStrategy.Contains("ddp", StringComparison.OrdinalIgnoreCase) ? "DDP" : "DiLoCo")
                            : (trainCfg.SyncStrategy == ClusterTrainSyncStrategy.SyncDdpGloo ? "DDP" : "DiLoCo")))));
        int round = ts != null && ts.ClusterSyncRound > 0 ? ts.ClusterSyncRound : (ts?.Round ?? 0);
        string roundTag = round > 0 ? $"R{round}" : (ts?.ClusterTrainingActive == true ? "ACTIVE" : "READY");
        string strictTag = trainCfg.RequireCluster ? " · STRICT" : "";
        ClusterPoolStrategyText.Text = $"{strat} · {trainCfg.SyncEverySteps}st{strictTag} · {roundTag}";

        if (ClusterPoolSpeedupBadge != null && ClusterPoolSpeedupText != null)
        {
            int activeNodes = _lastSnap.ContributingNodes?.Count(n => n != null && n.Online) ?? 0;
            string speedupLabel = ClusterTrainingTelemetryStore.FormatSpeedupBadge(ts, clusterTelemetry, activeNodes);
            if (!string.IsNullOrEmpty(speedupLabel))
            {
                ClusterPoolSpeedupText.Text = speedupLabel;
                ClusterPoolSpeedupBadge.Visibility = Visibility.Visible;
                var tipParts = new List<string>();
                if (clusterTelemetry?.BaselineStackSps is > 0 && clusterTelemetry?.CurrentStackSps is > 0)
                    tipParts.Add($"Stack throughput: {clusterTelemetry.BaselineStackSps.Value:0.00} -> {clusterTelemetry.CurrentStackSps.Value:0.00} samp/s");
                if (clusterTelemetry?.EffectiveMonotonicSpeedupPct is double pct && double.IsFinite(pct))
                    tipParts.Add($"Monotonic gain: {(pct >= 0 ? "+" : "")}{pct:0.#}% vs prior stack");
                if (clusterTelemetry?.ClusterSamplesPerSec is > 0)
                    tipParts.Add($"Cluster samples/s: {clusterTelemetry.ClusterSamplesPerSec.Value:0.00}");
                if (clusterTelemetry?.ClusterTokensPerSec is > 0)
                    tipParts.Add($"Cluster tok/s: {clusterTelemetry.ClusterTokensPerSec.Value:0.0}");
                if (clusterTelemetry?.ClusterSpeedupRatio is > 0)
                    tipParts.Add($"Speedup: {clusterTelemetry.ClusterSpeedupRatio.Value:0.00}x");
                if (clusterTelemetry?.AsyncAcceptedCount.HasValue == true
                    || clusterTelemetry?.AsyncRejectedStaleCount.HasValue == true
                    || clusterTelemetry?.AsyncRejectedCosineCount.HasValue == true)
                {
                    tipParts.Add($"Async merges: {clusterTelemetry.AsyncAcceptedCount ?? 0} ok / {clusterTelemetry.AsyncRejectedStaleCount ?? 0} stale / {clusterTelemetry.AsyncRejectedCosineCount ?? 0} cos");
                }
                if (clusterTelemetry?.DeltaCompressionRatio is > 1.005)
                    tipParts.Add($"Lossless wire compression: zstd {clusterTelemetry.DeltaCompressionRatio.Value:0.0}x");
                ClusterPoolSpeedupBadge.ToolTip = tipParts.Count > 0 ? string.Join(" · ", tipParts) : speedupLabel;
            }
            else
            {
                ClusterPoolSpeedupText.Text = "";
                ClusterPoolSpeedupBadge.Visibility = Visibility.Collapsed;
            }
        }

        bool hostExcluded = cluster.NodeMode == ClusterMachineRole.Host && !cluster.ContributeHostHardware;
        string toneKey = hostExcluded ? "SignalWarning" : "SignalLocal";
        string tintKey = hostExcluded ? "TintWarningBg" : "TintLocalBg";
        ClusterTrainingPoolPill.Background = TryFindBrush(tintKey, Brushes.Transparent);
        ClusterTrainingPoolPill.BorderBrush = TryFindBrush(toneKey, Brushes.LightGreen);
        ClusterPoolDot.Fill = TryFindBrush(toneKey, Brushes.LightGreen);
        ClusterPoolStrategyBadge.BorderBrush = TryFindBrush(toneKey, Brushes.LightGreen);
        ClusterPoolStrategyText.Foreground = TryFindBrush(toneKey, Brushes.LightGreen);
    }

    private void OnThemeChanged(AppAppearance _)
    {
        _lastLogFingerprint = "";
        _lastRunDetailsFingerprint = "";
        UpdateMethodSegmentStyles();
        UpdateScheduleStatusDisplay();
        UpdateClusterTrainingPoolPill(ResolveConfigStore()?.Load(), _lastSnap.TrainingStatus);
        RefreshAdvisorBanner();
        Render(_lastSnap);
    }

    private void OpenSavedLossGraphButton_Click(object sender, RoutedEventArgs e) => PopOutLossGraphRequested?.Invoke();
    private void ResetLossGraphButton_Click(object sender, RoutedEventArgs e)
    {
        _cachedTestSessionKey = "";
        _cachedTestLosses.Clear();
        _cachedTestStepIndices.Clear();
        ResetLossGraphRequested?.Invoke();
    }
    private void Charts_SizeChanged(object sender, SizeChangedEventArgs e) => DrawCharts(_lastSnap);
    private void TrainProgressTrack_SizeChanged(object sender, SizeChangedEventArgs e) => UpdateTrainingProgressBar(_lastProgressPct, _lastProgressState, animate: false);

    private void TrainingConfigToggleButton_Click(object sender, RoutedEventArgs e)
    {
        bool expand = TrainingConfigDrawer.Visibility != Visibility.Visible;
        SetConfigDrawerExpanded(expand);
    }

    public void SetConfigDrawerExpanded(bool expanded)
    {
        if (TrainingConfigDrawer == null || TrainingConfigToggleButton == null) return;
        TrainingConfigDrawer.Visibility = expanded ? Visibility.Visible : Visibility.Collapsed;
        TrainingConfigToggleButton.Content = expanded ? "Hide Config ▴" : "Configure ▾";
    }

    private void QuickApplyAdvisorButton_Click(object sender, RoutedEventArgs e) => ApplyRecommendedButton_Click(sender, e);

    private void MethodSftButton_Click(object sender, RoutedEventArgs e) => SelectTrainingMethod(TrainingMethod.Sft);
    private void MethodGrpoButton_Click(object sender, RoutedEventArgs e) => SelectTrainingMethod(TrainingMethod.Grpo);
    private void MethodDpoButton_Click(object sender, RoutedEventArgs e) => SelectTrainingMethod(TrainingMethod.Dpo);

    private void SelectTrainingMethod(TrainingMethod method)
    {
        _selectedMethod = method;
        UpdateMethodSegmentStyles();
        ShowSaveStatus("", isError: false);
        RefreshAdvisorBanner();
    }

    private void PackAutoChip_Click(object sender, RoutedEventArgs e)
    {
        if (!IsInitialized || _suppressSelectionEvents) return;

        bool enableAuto = PackAutoChip.IsChecked == true;
        _autoDatasetPacks = enableAuto;

        if (enableAuto)
        {
            var orch = ResolveOrchestrator();
            var resolved = orch != null
                ? orch.ResolveAutoPacks()
                : AutoDatasetPackResolver.ResolveAutoPacks(null, null, 0);

            _autoPackRationale = resolved.Rationale;
            _packWeights.Clear();
            foreach (var p in resolved.Packs)
            {
                if (!string.IsNullOrWhiteSpace(p.PackId))
                    _packWeights[p.PackId.Trim().ToLowerInvariant()] = p.Weight > 0 ? p.Weight : 0.25;
            }

            _suppressSelectionEvents = true;
            try
            {
                PackCodingChip.IsChecked = _packWeights.ContainsKey("coding");
                PackLiteratureChip.IsChecked = _packWeights.ContainsKey("literature");
                PackMathChip.IsChecked = _packWeights.ContainsKey("math");
                PackGeneralChip.IsChecked = _packWeights.ContainsKey("general");
                bool hasCustom = _packWeights.ContainsKey("custom");
                PackCustomChip.IsChecked = hasCustom;
                CustomDatasetRow.Visibility = hasCustom ? Visibility.Visible : Visibility.Collapsed;
            }
            finally
            {
                _suppressSelectionEvents = false;
            }
        }
        else
        {
            _autoPackRationale = "";
        }

        UpdateAutoPackRationaleDisplay();
        ShowSaveStatus("", isError: false);
        UpdatePackMixSummary();
        RefreshAdvisorBanner();
    }

    private void UpdateAutoPackRationaleDisplay()
    {
        if (_autoDatasetPacks && !string.IsNullOrWhiteSpace(_autoPackRationale))
        {
            AutoPackRationaleText.Text = _autoPackRationale;
            AutoPackRationaleText.Visibility = Visibility.Visible;
        }
        else
        {
            AutoPackRationaleText.Text = "";
            AutoPackRationaleText.Visibility = Visibility.Collapsed;
        }
    }

    private void PackChip_Click(object sender, RoutedEventArgs e)
    {
        if (!IsInitialized || _suppressSelectionEvents) return;

        if (_autoDatasetPacks)
        {
            _autoDatasetPacks = false;
            _autoPackRationale = "";
            _suppressSelectionEvents = true;
            PackAutoChip.IsChecked = false;
            _suppressSelectionEvents = false;
            UpdateAutoPackRationaleDisplay();
        }

        var checkedIds = GetCheckedPackIds();
        if (checkedIds.Count == 0 && sender is ToggleButton tb)
        {
            _suppressSelectionEvents = true;
            tb.IsChecked = true;
            _suppressSelectionEvents = false;
            ShowSaveStatus("At least one dataset pack must remain selected.", isError: true);
            return;
        }

        CustomDatasetRow.Visibility = PackCustomChip.IsChecked == true ? Visibility.Visible : Visibility.Collapsed;

        // Reconcile pack weights: preserve existing weights for remaining checked packs and assign fair share to newly added packs
        var removed = _packWeights.Keys.Where(k => !checkedIds.Contains(k, StringComparer.OrdinalIgnoreCase)).ToList();
        foreach (string key in removed) _packWeights.Remove(key);

        double defaultNewWeight = 1.0 / Math.Max(1, checkedIds.Count);
        foreach (string id in checkedIds)
        {
            if (!_packWeights.ContainsKey(id))
                _packWeights[id] = defaultNewWeight;
        }

        if (PackCustomChip.IsChecked == true)
            UpdateCustomSchemaHint(CustomDatasetInput.Text);

        ShowSaveStatus("", isError: false);
        UpdatePackMixSummary();
        RefreshAdvisorBanner();
    }

    private void CustomDatasetInput_TextChanged(object sender, TextChangedEventArgs e)
    {
        if (!IsInitialized || _suppressSelectionEvents) return;
        UpdateCustomSchemaHint(CustomDatasetInput.Text);
        RefreshAdvisorBanner();
    }

    private void BrowseCustomJsonlButton_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new Microsoft.Win32.OpenFileDialog
        {
            Title = "Select Custom Training Dataset (.jsonl)",
            Filter = "JSONL datasets (*.jsonl;*.json)|*.jsonl;*.json|All files (*.*)|*.*",
            CheckFileExists = true
        };
        if (dlg.ShowDialog() == true && !string.IsNullOrWhiteSpace(dlg.FileName))
        {
            CustomDatasetInput.Text = dlg.FileName;
            UpdateCustomSchemaHint(dlg.FileName);
            RefreshAdvisorBanner();
        }
    }

    private void ScheduleEnabledToggle_Click(object sender, RoutedEventArgs e)
    {
        if (!IsInitialized || _suppressSelectionEvents) return;
        bool on = ScheduleEnabledToggle.IsChecked == true;
        ScheduleEnabledToggle.Content = on ? "AUTO-SCHEDULE: ON" : "AUTO-SCHEDULE: OFF";
        ShowSaveStatus("", isError: false);
        UpdateScheduleStatusDisplay();
    }

    private void ScheduleInput_Changed(object sender, TextChangedEventArgs e)
    {
        if (!IsInitialized || _suppressSelectionEvents) return;
        ShowSaveStatus("", isError: false);
        UpdateScheduleStatusDisplay();
    }

    private void ScheduleDayChip_Click(object sender, RoutedEventArgs e)
    {
        if (!IsInitialized || _suppressSelectionEvents) return;
        ShowSaveStatus("", isError: false);
        UpdateScheduleStatusDisplay();
    }

    private void SchedulePauseCheck_Click(object sender, RoutedEventArgs e)
    {
        if (!IsInitialized || _suppressSelectionEvents) return;
        ShowSaveStatus("", isError: false);
        UpdateScheduleStatusDisplay();
    }

    private void SchedulePresetButton_Click(object sender, RoutedEventArgs e)
    {
        if (!IsInitialized || _suppressSelectionEvents) return;
        if (sender is not FrameworkElement fe || fe.Tag is not string raw) return;
        var parts = raw.Split('|');
        if (parts.Length != 2) return;

        _suppressSelectionEvents = true;
        try
        {
            ScheduleStartInput.Text = parts[0].Trim();
            ScheduleEndInput.Text = parts[1].Trim();
            ScheduleEnabledToggle.IsChecked = true;
            ScheduleEnabledToggle.Content = "AUTO-SCHEDULE: ON";

            if (DayMonChip.IsChecked != true && DayTueChip.IsChecked != true && DayWedChip.IsChecked != true
                && DayThuChip.IsChecked != true && DayFriChip.IsChecked != true && DaySatChip.IsChecked != true
                && DaySunChip.IsChecked != true)
            {
                DayMonChip.IsChecked = true;
                DayTueChip.IsChecked = true;
                DayWedChip.IsChecked = true;
                DayThuChip.IsChecked = true;
                DayFriChip.IsChecked = true;
                DaySatChip.IsChecked = true;
                DaySunChip.IsChecked = true;
            }
        }
        finally
        {
            _suppressSelectionEvents = false;
        }

        ShowSaveStatus("", isError: false);
        UpdateScheduleStatusDisplay();
    }

    private TrainingScheduleConfig BuildCurrentScheduleConfig()
    {
        var days = new List<string>(7);
        if (DayMonChip.IsChecked == true) days.Add("Mon");
        if (DayTueChip.IsChecked == true) days.Add("Tue");
        if (DayWedChip.IsChecked == true) days.Add("Wed");
        if (DayThuChip.IsChecked == true) days.Add("Thu");
        if (DayFriChip.IsChecked == true) days.Add("Fri");
        if (DaySatChip.IsChecked == true) days.Add("Sat");
        if (DaySunChip.IsChecked == true) days.Add("Sun");

        return new TrainingScheduleConfig
        {
            Enabled = ScheduleEnabledToggle.IsChecked == true,
            StartTimeLocal = (ScheduleStartInput.Text ?? "08:00").Trim(),
            EndTimeLocal = (ScheduleEndInput.Text ?? "12:00").Trim(),
            DaysOfWeek = days,
            PauseOnActiveQuery = PauseOnActiveQueryCheck.IsChecked == true
        };
    }

    private void UpdateScheduleStatusDisplay()
    {
        if (!IsInitialized || ScheduleStatusText == null || ScheduleStartInput == null || ScheduleEndInput == null || ScheduleEnabledToggle == null) return;

        var sched = BuildCurrentScheduleConfig();
        bool startValid = TrainingScheduleEvaluator.TryParseHhmm(sched.StartTimeLocal, out int sh, out int sm);
        bool endValid = TrainingScheduleEvaluator.TryParseHhmm(sched.EndTimeLocal, out int eh, out int em);

        ScheduleStartInput.BorderBrush = TryFindBrush(startValid ? "BorderStrong" : "SignalDanger", Brushes.Gray);
        ScheduleEndInput.BorderBrush = TryFindBrush(endValid ? "BorderStrong" : "SignalDanger", Brushes.Gray);
        ScheduleEnabledToggle.Content = sched.Enabled ? "AUTO-SCHEDULE: ON" : "AUTO-SCHEDULE: OFF";

        string normStart = startValid ? $"{sh:00}:{sm:00}" : sched.StartTimeLocal;
        string normEnd = endValid ? $"{eh:00}:{em:00}" : sched.EndTimeLocal;
        UpdateSchedulePresetHighlights(normStart, normEnd);

        var orch = ResolveOrchestrator();
        var cfgStore = ResolveConfigStore();
        TrainingScheduleStatus status;
        if (orch != null)
        {
            var baseCfg = cfgStore?.Load() ?? OfloConfig.Default;
            var previewCfg = baseCfg with { Training = baseCfg.Training with { Schedule = sched } };
            status = orch.GetScheduleStatus(DateTime.Now, previewCfg);
        }
        else
        {
            status = TrainingScheduleEvaluator.EvaluateStatus(sched, DateTime.Now);
        }

        if (!status.Enabled)
        {
            ScheduleStatusText.Text = "Schedule off";
            ScheduleStatusText.Foreground = TryFindBrush("TextTertiary", Brushes.Gray);
            if (ScheduleStatusBadge != null)
            {
                ScheduleStatusBadge.Background = TryFindBrush("SurfaceCardElevated", Brushes.Transparent);
                ScheduleStatusBadge.BorderBrush = TryFindBrush("BorderHairline", Brushes.DimGray);
            }
            if (ScheduleRowBorder != null)
                ScheduleRowBorder.BorderBrush = TryFindBrush("BorderStrong", Brushes.Gray);
        }
        else if (!startValid || !endValid)
        {
            ScheduleStatusText.Text = "Invalid HH:mm";
            ScheduleStatusText.Foreground = TryFindBrush("SignalDanger", Brushes.Red);
            if (ScheduleStatusBadge != null)
            {
                ScheduleStatusBadge.Background = TryFindBrush("TintDangerBg", Brushes.Transparent);
                ScheduleStatusBadge.BorderBrush = TryFindBrush("SignalDanger", Brushes.Red);
            }
            if (ScheduleRowBorder != null)
                ScheduleRowBorder.BorderBrush = TryFindBrush("SignalDanger", Brushes.Red);
        }
        else if (status.Active)
        {
            int remH = status.RemainingSeconds / 3600;
            int remM = (status.RemainingSeconds % 3600) / 60;
            ScheduleStatusText.Text = $"ACTIVE NOW · {remH:00}h {remM:00}m left";
            ScheduleStatusText.Foreground = TryFindBrush("SignalLocal", Brushes.LightGreen);
            if (ScheduleStatusBadge != null)
            {
                ScheduleStatusBadge.Background = TryFindBrush("TintLocalBg", Brushes.Transparent);
                ScheduleStatusBadge.BorderBrush = TryFindBrush("SignalLocal", Brushes.LightGreen);
            }
            if (ScheduleRowBorder != null)
                ScheduleRowBorder.BorderBrush = TryFindBrush("SignalLocal", Brushes.LightGreen);
        }
        else
        {
            ScheduleStatusText.Text = status.NextStartLabel;
            bool warn = status.NextStartLabel.Contains("No days", StringComparison.OrdinalIgnoreCase)
                || status.NextStartLabel.Contains("Invalid", StringComparison.OrdinalIgnoreCase);
            ScheduleStatusText.Foreground = TryFindBrush(warn ? "SignalWarning" : "SignalLocal", Brushes.Gray);
            if (ScheduleStatusBadge != null)
            {
                ScheduleStatusBadge.Background = TryFindBrush(warn ? "TintWarningBg" : "SurfaceCardElevated", Brushes.Transparent);
                ScheduleStatusBadge.BorderBrush = TryFindBrush(warn ? "SignalWarning" : "BorderStrong", Brushes.DimGray);
            }
            if (ScheduleRowBorder != null)
                ScheduleRowBorder.BorderBrush = TryFindBrush(warn ? "SignalWarning" : "BorderActive", Brushes.White);
        }

        UpdateCompactSummaryStrip();
    }

    private void UpdateSchedulePresetHighlights(string normStart, string normEnd)
    {
        var presets = new[] { SchedulePresetMorningBtn, SchedulePresetOvernightBtn, SchedulePresetLateNightBtn };
        string pair = $"{normStart}|{normEnd}";

        var activeBg = TryFindBrush("TintLocalBg", Brushes.Transparent);
        var activeBorder = TryFindBrush("SignalLocal", Brushes.LightGreen);
        var activeFg = TryFindBrush("SignalLocal", Brushes.LightGreen);
        var idleBg = TryFindBrush("SurfaceControl", Brushes.Transparent);
        var idleBorder = TryFindBrush("BorderStrong", Brushes.Gray);
        var idleFg = TryFindBrush("TextPrimary", Brushes.White);

        foreach (var btn in presets)
        {
            if (btn == null) continue;
            bool match = string.Equals(btn.Tag as string, pair, StringComparison.OrdinalIgnoreCase);
            btn.Background = match ? activeBg : idleBg;
            btn.BorderBrush = match ? activeBorder : idleBorder;
            btn.Foreground = match ? activeFg : idleFg;
        }
    }

    private OfloConfigStore? ResolveConfigStore() => _configStore ?? App.Instance?.OfloConfigStore;
    private TrainingOrchestratorService? ResolveOrchestrator() => _orchestrator ?? App.Instance?.TrainingOrchestrator;

    private async void ApplyRecommendedButton_Click(object sender, RoutedEventArgs e)
    {
        if (_lastRecommendation == null)
            RefreshAdvisorBanner();
        if (_lastRecommendation == null) return;

        _selectedMethod = _lastRecommendation.RecommendedMethod;
        UpdateMethodSegmentStyles();

        if (ResolveOrchestrator() != null || ResolveConfigStore() != null)
        {
            await SaveCurrentTrainingSelectionAsync();
        }
        else
        {
            string m = TrainingMethodAdvisor.ToMethodKey(_selectedMethod).ToUpperInvariant();
            ShowSaveStatus($"Applied {m} — click Save Training Config once connected.", isError: false);
        }
    }

    private async void SaveTrainingConfigButton_Click(object sender, RoutedEventArgs e)
    {
        await SaveCurrentTrainingSelectionAsync();
    }

    private async Task SaveCurrentTrainingSelectionAsync()
    {
        if (_saveInFlight) return;

        var sched = BuildCurrentScheduleConfig();
        if (sched.Enabled)
        {
            if (!TrainingScheduleEvaluator.TryParseHhmm(sched.StartTimeLocal, out _, out _)
                || !TrainingScheduleEvaluator.TryParseHhmm(sched.EndTimeLocal, out _, out _))
            {
                ShowSaveStatus("Invalid schedule time — enter 24h HH:mm (e.g. 08:00 and 12:00).", isError: true);
                return;
            }
            if (sched.DaysOfWeek.Count == 0)
            {
                ShowSaveStatus("Select at least one weekday when Auto-Schedule is ON.", isError: true);
                return;
            }
        }

        var selection = BuildCurrentSelection();
        if (!TrainingOrchestratorService.TryValidateSelection(selection, out string validationErr))
        {
            ShowSaveStatus(validationErr, isError: true);
            return;
        }

        var cfgStore = ResolveConfigStore();
        var orch = ResolveOrchestrator();
        if (cfgStore == null)
        {
            ShowSaveStatus("Training config preview updated (config store not attached).", isError: false);
            return;
        }

        _saveInFlight = true;
        ApplyRecommendedButton.IsEnabled = false;
        SaveTrainingConfigButton.IsEnabled = false;
        try
        {
            var currentCfg = cfgStore.Load();
            TrainingSelectionConfig finalSelection;
            if (orch != null)
            {
                var preNormalized = orch.NormalizeSelection(selection, currentCfg, advisorSnapshot: null);
                var recommendation = orch.ComputeRecommendation(configOverride: currentCfg, datasetsOverride: preNormalized.Datasets);
                finalSelection = preNormalized with { LastAdvisorSnapshot = recommendation };
            }
            else
            {
                finalSelection = selection with { LastAdvisorSnapshot = _lastRecommendation };
            }

            var candidate = currentCfg with { Training = finalSelection };
            bool hasSemanticChange = OfloConfigCanonicalizer.HasSemanticChanges(currentCfg, candidate);

            if (!hasSemanticChange)
            {
                var (unchangedCfg, changedCheck) = cfgStore.SaveConfig(candidate, projectCompatFiles: true);
                ShowSaveStatus(
                    changedCheck ? "Training config saved" : "No changes — training config unchanged",
                    isError: false);
                if (changedCheck)
                {
                    TrainingConfigSaved?.Invoke(unchangedCfg);
                }
                UpdateScheduleStatusDisplay();
                RefreshAdvisorBanner();
                return;
            }

            if (OfloConfigStore.UsesRemoteServerEngine(currentCfg)
                && OfloConfigStore.ResolveEngineTargetMode(currentCfg) == EngineTargetMode.ClientPaired)
            {
                bool remoteOk = false;
                string remoteMsg = "";
                if (orch?.RemoteApplyDelegate != null)
                {
                    (remoteOk, remoteMsg) = await orch.RemoteApplyDelegate(finalSelection, CancellationToken.None);
                }
                else
                {
                    var client = App.Instance?.OfloControlClient;
                    if (client != null)
                    {
                        var res = await client.ApplyTrainingConfigAsync(finalSelection, ct: CancellationToken.None);
                        remoteOk = res.Ok && (res.Data?.Ok ?? true);
                        remoteMsg = res.Data?.Message ?? res.Error;
                    }
                }

                if (!remoteOk)
                {
                    ShowSaveStatus(
                        string.IsNullOrWhiteSpace(remoteMsg) ? "ERROR: GPU Server rejected training config update." : $"ERROR: {remoteMsg}",
                        isError: true);
                    return;
                }

                var (mirroredCfg, changed) = cfgStore.SaveConfig(candidate, projectCompatFiles: true);
                ShowSaveStatus(
                    changed ? "Training config saved & synced to GPU Server" : "No changes — training config unchanged",
                    isError: false);
                if (changed)
                {
                    TrainingConfigSaved?.Invoke(mirroredCfg);
                }
            }
            else
            {
                var (savedCfg, changed) = cfgStore.SaveConfig(candidate, projectCompatFiles: true);
                if (!changed)
                {
                    ShowSaveStatus("No changes — training config unchanged", isError: false);
                }
                else
                {
                    string msg = OfloConfigStore.UsesRemoteServerEngine(currentCfg)
                        ? "Training config saved locally (pair GPU Server to sync)"
                        : "Training config saved";
                    ShowSaveStatus(msg, isError: false);
                    TrainingConfigSaved?.Invoke(savedCfg);
                }
            }

            UpdateScheduleStatusDisplay();
            RefreshAdvisorBanner();
            RenderRunDetails(_lastSnap.TrainingStatus ?? new TrainingStatus(), (_lastSnap.TrainingStatus?.State ?? "idle").Trim().ToLowerInvariant(), TrainingMethodAdvisor.ToMethodKey(_selectedMethod));
        }
        catch (Exception ex)
        {
            ShowSaveStatus($"ERROR: {ex.Message}", isError: true);
        }
        finally
        {
            _saveInFlight = false;
            ApplyRecommendedButton.IsEnabled = true;
            SaveTrainingConfigButton.IsEnabled = true;
        }
    }

    private List<string> GetCheckedPackIds()
    {
        var list = new List<string>(5);
        if (PackCodingChip.IsChecked == true) list.Add("coding");
        if (PackLiteratureChip.IsChecked == true) list.Add("literature");
        if (PackMathChip.IsChecked == true) list.Add("math");
        if (PackGeneralChip.IsChecked == true) list.Add("general");
        if (PackCustomChip.IsChecked == true) list.Add("custom");
        return list;
    }

    private List<DatasetPackSelection> BuildCurrentDatasetSelections()
    {
        var checkedIds = GetCheckedPackIds();
        if (checkedIds.Count == 0)
            checkedIds.Add("general");

        double sum = 0.0;
        foreach (string id in checkedIds)
        {
            double w = _packWeights.TryGetValue(id, out double existing) && existing > 0 ? existing : 1.0;
            sum += w;
        }
        if (sum <= 0.0) sum = checkedIds.Count;

        var result = new List<DatasetPackSelection>(checkedIds.Count);
        foreach (string id in checkedIds)
        {
            double w = _packWeights.TryGetValue(id, out double existing) && existing > 0 ? existing : 1.0;
            double norm = Math.Round(w / sum, 4);

            if (string.Equals(id, "custom", StringComparison.OrdinalIgnoreCase))
            {
                string raw = (CustomDatasetInput.Text ?? "").Trim();
                bool isLocal = LooksLikeLocalPath(raw);
                string? customPath = isLocal ? raw : null;
                string? customHf = (!isLocal && !string.IsNullOrWhiteSpace(raw)) ? raw : null;
                string? customFmt = string.IsNullOrWhiteSpace(_detectedCustomSchema) || _detectedCustomSchema == "unknown"
                    ? null
                    : _detectedCustomSchema;
                result.Add(new DatasetPackSelection("custom", norm, customPath, customHf, customFmt));
            }
            else
            {
                result.Add(new DatasetPackSelection(id, norm));
            }
        }
        return result;
    }

    private void UpdateActiveTrainingModelBadge(string? tag)
    {
        if (ActiveTrainingModelText == null) return;
        string clean = (tag ?? "").Trim();
        string display = string.IsNullOrWhiteSpace(clean) ? "auto" : clean;
        ActiveTrainingModelText.Text = display;
        if (SummaryModelText != null) SummaryModelText.Text = display;
    }

    private TrainingSelectionConfig BuildCurrentSelection()
    {
        var cfg = ResolveConfigStore()?.Load();
        string baseTag = cfg != null && !string.IsNullOrWhiteSpace(cfg.Training?.BaseModelTag)
            ? cfg.Training!.BaseModelTag
            : (cfg != null && !string.IsNullOrWhiteSpace(cfg.ActiveModel.Tag)
                ? cfg.ActiveModel.Tag
                : (_lastSnap.TrainingStatus?.BaseModelTag ?? ""));
        string baseDigest = cfg != null && !string.IsNullOrWhiteSpace(cfg.Training?.BaseModelDigest)
            ? cfg.Training!.BaseModelDigest
            : (cfg != null && !string.IsNullOrWhiteSpace(cfg.ActiveModel.Digest)
                ? cfg.ActiveModel.Digest
                : (_lastSnap.TrainingStatus?.BaseModelDigest ?? ""));

        return new TrainingSelectionConfig(
            Method: _selectedMethod,
            Datasets: BuildCurrentDatasetSelections(),
            BaseModelTag: baseTag,
            BaseModelDigest: baseDigest,
            LastAdvisorSnapshot: _lastRecommendation,
            Schedule: BuildCurrentScheduleConfig(),
            AutoDatasetPacks: _autoDatasetPacks,
            AutoPackRationale: _autoDatasetPacks ? _autoPackRationale : "");
    }

    private void UpdateCustomSchemaHint(string? rawInput)
    {
        string text = (rawInput ?? "").Trim();
        if (string.IsNullOrEmpty(text))
        {
            _detectedCustomSchema = "";
            CustomSchemaHintText.Text = "SCHEMA: enter .jsonl or org/repo";
            CustomSchemaHintText.Foreground = TryFindBrush("TextSecondary", Brushes.Gray);
            CustomSchemaBadge.BorderBrush = TryFindBrush("BorderHairline", Brushes.DimGray);
            CustomSchemaBadge.Background = TryFindBrush("SurfaceCardElevated", Brushes.Transparent);
            return;
        }

        if (LooksLikeLocalPath(text))
        {
            if (File.Exists(text))
            {
                string detected = TrainingMethodAdvisor.DetectCustomJsonlSchema(text);
                _detectedCustomSchema = detected;
                CustomSchemaHintText.Text = $"SCHEMA: {detected}";
                bool recognized = detected != "unknown";
                string fgKey = recognized ? "SignalLocal" : "SignalWarning";
                string bgKey = recognized ? "TintLocalBg" : "TintWarningBg";
                CustomSchemaHintText.Foreground = TryFindBrush(fgKey, Brushes.LightGreen);
                CustomSchemaBadge.BorderBrush = TryFindBrush(fgKey, Brushes.LightGreen);
                CustomSchemaBadge.Background = TryFindBrush(bgKey, Brushes.Transparent);
            }
            else
            {
                _detectedCustomSchema = "";
                CustomSchemaHintText.Text = "SCHEMA: file not found";
                CustomSchemaHintText.Foreground = TryFindBrush("SignalWarning", Brushes.Orange);
                CustomSchemaBadge.BorderBrush = TryFindBrush("SignalWarning", Brushes.Orange);
                CustomSchemaBadge.Background = TryFindBrush("TintWarningBg", Brushes.Transparent);
            }
        }
        else if (text.Contains('/'))
        {
            _detectedCustomSchema = "";
            CustomSchemaHintText.Text = "SCHEMA: hf_repo (auto)";
            CustomSchemaHintText.Foreground = TryFindBrush("SignalCloud", Brushes.DeepSkyBlue);
            CustomSchemaBadge.BorderBrush = TryFindBrush("SignalCloud", Brushes.DeepSkyBlue);
            CustomSchemaBadge.Background = TryFindBrush("TintBlueBg", Brushes.Transparent);
        }
        else
        {
            _detectedCustomSchema = "";
            CustomSchemaHintText.Text = "SCHEMA: auto_detect";
            CustomSchemaHintText.Foreground = TryFindBrush("TextSecondary", Brushes.Gray);
            CustomSchemaBadge.BorderBrush = TryFindBrush("BorderHairline", Brushes.DimGray);
            CustomSchemaBadge.Background = TryFindBrush("SurfaceCardElevated", Brushes.Transparent);
        }
    }

    private static bool LooksLikeLocalPath(string text)
    {
        if (string.IsNullOrWhiteSpace(text)) return false;
        if (File.Exists(text)) return true;
        if (text.Contains('\\') || text.Contains(':')) return true;
        if (text.EndsWith(".jsonl", StringComparison.OrdinalIgnoreCase)
            || text.EndsWith(".json", StringComparison.OrdinalIgnoreCase))
            return true;
        return false;
    }

    private void UpdatePackMixSummary()
    {
        var datasets = BuildCurrentDatasetSelections();
        string mixText = string.Join(" · ",
            datasets.Select(d => $"{Math.Round(d.Weight * 100.0):0}% {d.PackId}"));
        PackMixSummaryText.Text = mixText;
        UpdateCompactSummaryStrip();
    }

    private void UpdateMethodSegmentStyles()
    {
        var activeBg = TryFindBrush("SurfaceCard", Brushes.Black);
        var activeBorder = TryFindBrush("BorderActive", Brushes.White);
        var activeFg = TryFindBrush("TextPrimary", Brushes.White);
        var idleFg = TryFindBrush("TextSecondary", Brushes.Gray);

        ApplySegmentVisual(MethodSftButton, MethodSftLabel, _selectedMethod == TrainingMethod.Sft, activeBg, activeBorder, activeFg, idleFg);
        ApplySegmentVisual(MethodGrpoButton, MethodGrpoLabel, _selectedMethod == TrainingMethod.Grpo, activeBg, activeBorder, activeFg, idleFg);
        ApplySegmentVisual(MethodDpoButton, MethodDpoLabel, _selectedMethod == TrainingMethod.Dpo, activeBg, activeBorder, activeFg, idleFg);
        UpdateCompactSummaryStrip();
    }

    private void UpdateCompactSummaryStrip()
    {
        if (SummaryMethodText != null)
        {
            SummaryMethodText.Text = _selectedMethod switch
            {
                TrainingMethod.Grpo => "RL (GRPO)",
                TrainingMethod.Dpo => "PREFERENCE (DPO)",
                _ => "SFT (rsLoRA)"
            };
        }

        if (SummaryBackendText != null)
        {
            var ts = _lastSnap.TrainingStatus;
            bool isCont = ts?.ContainerEngine == true || _containerEngine;
            string backendRaw = !string.IsNullOrWhiteSpace(ts?.TrainerBackend)
                ? ts!.TrainerBackend
                : _selectedTrainerBackend;
            string backendLabel = ClusterTrainerBackendCatalog.ToDisplayLabel(backendRaw);
            string rtLabel = HardwareBackendFormatter.FormatRuntimeMode(ts?.RuntimeMode, isCont);
            if (string.IsNullOrEmpty(rtLabel)) rtLabel = isCont ? "Container" : "Native";
            SummaryBackendText.Text = $"{rtLabel} · {backendLabel}";
        }

        if (SummaryHardwareLinkBadge != null && SummaryHardwareLinkText != null)
        {
            string hwLink = FormatHardwareAndLinkBadge(_lastSnap.TrainingStatus, _lastSnap.Gpu);
            if (!string.IsNullOrEmpty(hwLink))
            {
                SummaryHardwareLinkText.Text = hwLink;
                SummaryHardwareLinkBadge.Visibility = Visibility.Visible;
            }
            else
            {
                SummaryHardwareLinkText.Text = "";
                SummaryHardwareLinkBadge.Visibility = Visibility.Collapsed;
            }
        }

        if (SummaryPacksText != null && PackMixSummaryText != null)
        {
            string prefix = _autoDatasetPacks ? "AUTO · " : "";
            SummaryPacksText.Text = prefix + PackMixSummaryText.Text;
        }

        if (SummaryScheduleText != null && ScheduleStatusText != null)
        {
            string schedText = ScheduleStatusText.Text ?? "";
            SummaryScheduleText.Text = string.Equals(schedText, "Schedule off", StringComparison.OrdinalIgnoreCase)
                ? "Manual"
                : schedText;
            SummaryScheduleText.Foreground = ScheduleStatusText.Foreground;
        }

        if (QuickApplyAdvisorButton != null)
        {
            if (_lastRecommendation != null && _selectedMethod != _lastRecommendation.RecommendedMethod)
            {
                string recKey = TrainingMethodAdvisor.ToMethodKey(_lastRecommendation.RecommendedMethod).ToUpperInvariant();
                QuickApplyAdvisorButton.Content = $"Apply {recKey}";
                QuickApplyAdvisorButton.Visibility = Visibility.Visible;
            }
            else
            {
                QuickApplyAdvisorButton.Visibility = Visibility.Collapsed;
            }
        }
    }

    private static void ApplySegmentVisual(
        Button btn,
        TextBlock label,
        bool isSelected,
        Brush activeBg,
        Brush activeBorder,
        Brush activeFg,
        Brush idleFg)
    {
        btn.Background = isSelected ? activeBg : Brushes.Transparent;
        btn.BorderBrush = isSelected ? activeBorder : Brushes.Transparent;
        label.Foreground = isSelected ? activeFg : idleFg;
        label.FontWeight = isSelected ? FontWeights.Bold : FontWeights.SemiBold;
    }

    private void RefreshAdvisorBanner()
    {
        var datasets = BuildCurrentDatasetSelections();
        TrainingAdvisorRecommendation rec;
        string modelLabel;

        if (_orchestrator != null)
        {
            var cfg = _configStore?.Load();
            rec = _orchestrator.ComputeRecommendation(configOverride: cfg, datasetsOverride: datasets);
            modelLabel = !string.IsNullOrWhiteSpace(cfg?.Training.BaseModelTag)
                ? cfg!.Training.BaseModelTag
                : (!string.IsNullOrWhiteSpace(cfg?.ActiveModel.Tag)
                    ? cfg!.ActiveModel.Tag
                    : (!string.IsNullOrWhiteSpace(_lastSnap.TrainingStatus?.BaseModelTag)
                        ? _lastSnap.TrainingStatus!.BaseModelTag
                        : (_lastSnap.LoadedModels != null && _lastSnap.LoadedModels.Count > 0 ? _lastSnap.LoadedModels[0].Name : "auto")));
        }
        else
        {
            double vramGb = (_lastSnap.Gpu != null && _lastSnap.Gpu.Available && _lastSnap.Gpu.VramTotalMb > 0)
                ? Math.Round(_lastSnap.Gpu.VramTotalMb / 1024.0, 2)
                : 0.0;
            modelLabel = !string.IsNullOrWhiteSpace(_lastSnap.TrainingStatus?.BaseModelTag)
                ? _lastSnap.TrainingStatus!.BaseModelTag
                : (_lastSnap.LoadedModels != null && _lastSnap.LoadedModels.Count > 0 ? _lastSnap.LoadedModels[0].Name : "auto");
            var modelInfo = TrainingAdvisorModelInfo.FromActiveModel(null, modelLabel == "auto" ? null : modelLabel);
            var ts = _lastSnap.TrainingStatus;
            var hist = ts != null
                ? new TrainingAdvisorHistorySummary(
                    PriorSftRounds: ts.CompletedRounds > 0 ? ts.CompletedRounds : Math.Max(0, ts.Round > 0 ? ts.Round - 1 : 0),
                    FitState: string.IsNullOrWhiteSpace(ts.Fit?.State) ? "none" : ts.Fit!.State,
                    ConsecutiveRejections: Math.Max(0, ts.ConsecutiveRejections))
                : TrainingAdvisorHistorySummary.Empty;
            rec = TrainingMethodAdvisor.Recommend(new TrainingAdvisorInput(modelInfo, datasets, vramGb, hist));
        }

        _lastRecommendation = rec;
        UpdateActiveTrainingModelBadge(string.Equals(modelLabel, "auto", StringComparison.OrdinalIgnoreCase) ? "" : modelLabel);

        // Update per-method feasibility pills
        UpdateMethodPill(MethodSftPillBorder, MethodSftPillText, rec.MethodMatrix.TryGetValue("sft", out var sftF) ? sftF : null, MethodSftButton);
        UpdateMethodPill(MethodGrpoPillBorder, MethodGrpoPillText, rec.MethodMatrix.TryGetValue("grpo", out var grpoF) ? grpoF : null, MethodGrpoButton);
        UpdateMethodPill(MethodDpoPillBorder, MethodDpoPillText, rec.MethodMatrix.TryGetValue("dpo", out var dpoF) ? dpoF : null, MethodDpoButton);

        // Update Advisor recommendation banner
        string recKey = TrainingMethodAdvisor.ToMethodKey(rec.RecommendedMethod).ToUpperInvariant();
        int confPct = (int)Math.Round(Math.Clamp(rec.Confidence, 0.0, 1.0) * 100.0);
        AdvisorMethodBadgeText.Text = $"ADVISOR: {recKey} · {confPct}%";

        (string fgKey, string bgKey) = rec.RecommendedMethod switch
        {
            TrainingMethod.Grpo => ("SignalLocal", "TintLocalBg"),
            TrainingMethod.Dpo => ("SignalCloud", "TintBlueBg"),
            _ => ("SignalGitHub", "TintPurpleBg")
        };
        if (rec.Warnings != null && rec.Warnings.Length > 0 && !rec.MethodMatrix[TrainingMethodAdvisor.ToMethodKey(rec.RecommendedMethod)].FitsVram)
        {
            fgKey = "SignalWarning";
            bgKey = "TintWarningBg";
        }
        var badgeFg = TryFindBrush(fgKey, Brushes.LightGreen);
        AdvisorMethodBadge.Background = TryFindBrush(bgKey, Brushes.Transparent);
        AdvisorMethodBadge.BorderBrush = badgeFg;
        AdvisorMethodDot.Fill = badgeFg;
        AdvisorMethodBadgeText.Foreground = badgeFg;

        AdvisorHeadlineText.Text = rec.Headline;
        AdvisorRationaleText.Text = rec.Rationale;

        if (rec.Warnings != null && rec.Warnings.Length > 0)
        {
            AdvisorWarningText.Text = "WARN: " + string.Join(" | ", rec.Warnings);
            AdvisorWarningText.Visibility = Visibility.Visible;
        }
        else
        {
            AdvisorWarningText.Text = "";
            AdvisorWarningText.Visibility = Visibility.Collapsed;
        }

        bool alreadyMatched = _selectedMethod == rec.RecommendedMethod;
        ApplyRecommendedButton.Content = alreadyMatched
            ? $"Apply {recKey}"
            : $"Apply Recommended ({recKey})";
        UpdateCompactSummaryStrip();
    }

    private void UpdateMethodPill(Border pillBorder, TextBlock pillText, MethodFeasibility? feas, Button hostButton)
    {
        if (feas == null)
        {
            pillText.Text = "—";
            pillText.Foreground = TryFindBrush("TextSecondary", Brushes.Gray);
            pillBorder.BorderBrush = TryFindBrush("BorderHairline", Brushes.DimGray);
            pillBorder.Background = TryFindBrush("SurfaceCardElevated", Brushes.Transparent);
            return;
        }

        string estStr = string.Format(CultureInfo.InvariantCulture, "{0:0.0}G", feas.EstimatedVramGb);
        string status;
        string fgKey;
        string bgKey;

        if (!feas.FitsVram)
        {
            status = feas.Note.Contains("No GPU", StringComparison.OrdinalIgnoreCase) ? "NO GPU" : $"{estStr} OOM";
            fgKey = "SignalDanger";
            bgKey = "TintDangerBg";
        }
        else if (!feas.SupportedByPacks)
        {
            status = "NO PACK";
            fgKey = "SignalWarning";
            bgKey = "TintWarningBg";
        }
        else if (feas.Note.Contains("tight", StringComparison.OrdinalIgnoreCase))
        {
            status = $"{estStr} TIGHT";
            fgKey = "SignalWarning";
            bgKey = "TintWarningBg";
        }
        else
        {
            status = $"{estStr} OK";
            fgKey = "SignalLocal";
            bgKey = "TintLocalBg";
        }

        pillText.Text = status;
        pillText.Foreground = TryFindBrush(fgKey, Brushes.LightGreen);
        pillBorder.BorderBrush = TryFindBrush(fgKey, Brushes.LightGreen);
        pillBorder.Background = TryFindBrush(bgKey, Brushes.Transparent);
        hostButton.ToolTip = feas.Note;
    }

    private void ShowSaveStatus(string message, bool isError)
    {
        if (AdvisorSaveStatusText == null) return;
        if (string.IsNullOrWhiteSpace(message))
        {
            AdvisorSaveStatusText.Text = "";
            AdvisorSaveStatusText.Visibility = Visibility.Collapsed;
            return;
        }
        AdvisorSaveStatusText.Text = message;
        AdvisorSaveStatusText.Foreground = TryFindBrush(isError ? "SignalDanger" : "SignalLocal", isError ? Brushes.Red : Brushes.LightGreen);
        AdvisorSaveStatusText.Visibility = Visibility.Visible;
    }

    private Brush TryFindBrush(string key, Brush fallback)
    {
        try
        {
            if (TryFindResource(key) is Brush b) return b;
        }
        catch { }
        return fallback;
    }

    public void Render(StatsSnapshot s)
    {
        _lastSnap = s;
        _orchestrator?.UpdateObservedTelemetry(s);

        var ts = s.TrainingStatus ?? new TrainingStatus();
        var tState = (ts.State ?? "idle").Trim().ToLowerInvariant();
        bool clusterTrainingLive = App.Instance?.StatsPoller?.LatestClusterStatus?.Training?.Active == true;
        bool isActive = (tState == "running" || tState == "evaluating")
            && (s.PidAlive || s.ActiveLocked || clusterTrainingLive);
        bool clusterMetricsActive = isActive && ts.ClusterTrainingActive;
        var lossHist = ts.LossHistory ?? new List<double>();

        // Refresh advisor banner only when relevant GPU/model/fit telemetry changes
        string advisorFp = $"{s.Gpu.Available}|{s.Gpu.VramTotalMb}|{ts.BaseModelTag}|{ts.BaseModelDigest}|{ts.CompletedRounds}|{ts.Round}|{ts.ConsecutiveRejections}|{ts.Fit?.State}|{(s.LoadedModels.Count > 0 ? s.LoadedModels[0].Name : "")}";
        if (advisorFp != _lastAdvisorTelemetryFingerprint)
        {
            _lastAdvisorTelemetryFingerprint = advisorFp;
            RefreshAdvisorBanner();
        }

        string activeMethodKey = (ts.Method ?? "").Trim().ToLowerInvariant();
        if (string.IsNullOrEmpty(activeMethodKey))
            activeMethodKey = TrainingMethodAdvisor.ToMethodKey(_selectedMethod);

        double? curLoss = ts.Loss ?? (lossHist.Count > 0 ? lossHist[^1] : null);
        double? startLoss = ts.StartLoss ?? (lossHist.Count > 0 ? lossHist[0] : null);
        double? bestLoss = ts.BestLoss ?? (lossHist.Count > 0 ? lossHist.Min() : null);

        var (testHist, _) = ResolveEffectiveTestingLossSeriesWithCache(ts);
        double? curTestLoss = ResolveCurrentTestingLoss(ts)
            ?? (testHist.Count > 0 ? testHist[^1] : null);
        double? refBaseTest = ValidLossScalar(ts.BaseTestingLoss)
            ?? ValidLossScalar(ts.LiveTestingLoss)
            ?? (testHist.Count > 0 ? testHist[0] : null);
        double? bestTestLoss = ValidLossScalar(ts.BestTestingLoss)
            ?? (testHist.Count > 0 ? testHist.Min() : curTestLoss);

        string startLossStr = startLoss.HasValue ? $"{startLoss.Value:0.000}" : "—";
        string bestLossStr = bestLoss.HasValue ? $"{bestLoss.Value:0.000}" : "—";
        string baseTestStr = refBaseTest.HasValue ? $"{refBaseTest.Value:0.000}" : "—";
        string bestTestStr = bestTestLoss.HasValue ? $"{bestTestLoss.Value:0.000}" : "—";

        bool showGrpoMetrics = activeMethodKey == "grpo"
            && (ts.GrpoMeanReward.HasValue || ts.GrpoPassRate.HasValue || ts.GrpoKlDivergence.HasValue);
        bool showDpoMetrics = activeMethodKey == "dpo"
            && (ts.DpoRewardMargin.HasValue || ts.DpoWinAccuracy.HasValue);

        if (showGrpoMetrics)
        {
            TrainKpiPrimaryLabel.Text = "GRPO MEAN REWARD";
            TrainKpiLoss.Text = ts.GrpoMeanReward.HasValue ? $"{ts.GrpoMeanReward.Value:0.000}" : "—";
            TrainKpiLoss.Foreground = (Brush)FindResource(ts.GrpoMeanReward.HasValue ? "SignalLocal" : "TextSecondary");
            TrainKpiLossDelta.Text = ts.GrpoKlDivergence.HasValue ? $"KL {ts.GrpoKlDivergence.Value:0.000}" : "";
            TrainKpiLossDelta.Foreground = (Brush)FindResource("SignalCloud");
            string passPart = ts.GrpoPassRate.HasValue ? $"{ts.GrpoPassRate.Value * 100.0:0.#}%" : "—";
            string klPart = ts.GrpoKlDivergence.HasValue ? $"{ts.GrpoKlDivergence.Value:0.000}" : "—";
            TrainKpiLossSub.Text = $"Pass {passPart} • KL {klPart}";

            TrainKpiSecondaryLabel.Text = "VERIFIER PASS RATE";
            TrainKpiTestLoss.Text = ts.GrpoPassRate.HasValue ? $"{ts.GrpoPassRate.Value * 100.0:0.0}%" : (curTestLoss.HasValue ? $"{curTestLoss.Value:0.000}" : "—");
            TrainKpiTestLoss.Foreground = (Brush)FindResource(ts.GrpoPassRate.HasValue ? "SignalLocal" : (curTestLoss.HasValue ? "SignalCursor" : "TextSecondary"));
            TrainKpiTestLossDelta.Text = ts.GrpoKlDivergence.HasValue ? $"KL {ts.GrpoKlDivergence.Value:0.00}" : "";
            TrainKpiTestLossDelta.Foreground = (Brush)FindResource("TextSecondary");
            TrainKpiTestLossSub.Text = $"Eval {(curTestLoss.HasValue ? $"{curTestLoss.Value:0.000}" : "—")} • Best {bestTestStr}";
        }
        else if (showDpoMetrics)
        {
            TrainKpiPrimaryLabel.Text = "DPO REWARD MARGIN";
            TrainKpiLoss.Text = ts.DpoRewardMargin.HasValue ? $"{ts.DpoRewardMargin.Value:+0.000;-0.000}" : "—";
            TrainKpiLoss.Foreground = (Brush)FindResource(
                ts.DpoRewardMargin.HasValue
                    ? (ts.DpoRewardMargin.Value >= 0 ? "SignalLocal" : "SignalWarning")
                    : "TextSecondary");
            TrainKpiLossDelta.Text = ts.DpoWinAccuracy.HasValue ? $"{ts.DpoWinAccuracy.Value * 100.0:0.#}% win" : "";
            TrainKpiLossDelta.Foreground = (Brush)FindResource("SignalCloud");
            TrainKpiLossSub.Text = $"Loss {(curLoss.HasValue ? $"{curLoss.Value:0.000}" : "—")} • Win {(ts.DpoWinAccuracy.HasValue ? $"{ts.DpoWinAccuracy.Value * 100.0:0.#}%" : "—")}";

            TrainKpiSecondaryLabel.Text = "DPO WIN ACCURACY";
            TrainKpiTestLoss.Text = ts.DpoWinAccuracy.HasValue ? $"{ts.DpoWinAccuracy.Value * 100.0:0.0}%" : (curTestLoss.HasValue ? $"{curTestLoss.Value:0.000}" : "—");
            TrainKpiTestLoss.Foreground = (Brush)FindResource(ts.DpoWinAccuracy.HasValue ? "SignalCloud" : (curTestLoss.HasValue ? "SignalCursor" : "TextSecondary"));
            TrainKpiTestLossDelta.Text = ts.DpoRewardMargin.HasValue ? $"Δ {ts.DpoRewardMargin.Value:+0.00;-0.00}" : "";
            TrainKpiTestLossDelta.Foreground = (Brush)FindResource(ts.DpoRewardMargin.HasValue && ts.DpoRewardMargin.Value >= 0 ? "SignalLocal" : "SignalWarning");
            TrainKpiTestLossSub.Text = $"Eval {(curTestLoss.HasValue ? $"{curTestLoss.Value:0.000}" : "—")} • Best {bestTestStr}";
        }
        else
        {
            TrainKpiPrimaryLabel.Text = "TRAINING LOSS";
            TrainKpiLoss.Text = curLoss.HasValue ? $"{curLoss.Value:0.000}" : "—";
            TrainKpiLoss.Foreground = (Brush)FindResource(curLoss.HasValue ? "SignalGitHub" : "TextSecondary");

            if (curLoss.HasValue && startLoss.HasValue && startLoss.Value > 0.0001 && lossHist.Count >= 2)
            {
                double pctChange = (curLoss.Value - startLoss.Value) / startLoss.Value * 100.0;
                if (pctChange <= -0.1)
                {
                    TrainKpiLossDelta.Text = $"↓ {Math.Abs(pctChange):0.#}%";
                    TrainKpiLossDelta.Foreground = (Brush)FindResource("SignalLocal");
                }
                else if (pctChange >= 0.1)
                {
                    TrainKpiLossDelta.Text = $"↑ {pctChange:0.#}%";
                    TrainKpiLossDelta.Foreground = (Brush)FindResource("SignalWarning");
                }
                else TrainKpiLossDelta.Text = "";
            }
            else TrainKpiLossDelta.Text = "";

            TrainKpiLossSub.Text = $"Start {startLossStr} → Best {bestLossStr}";

            TrainKpiSecondaryLabel.Text = "TESTING LOSS";
            TrainKpiTestLoss.Text = curTestLoss.HasValue ? $"{curTestLoss.Value:0.000}" : "—";
            TrainKpiTestLoss.Foreground = (Brush)FindResource(curTestLoss.HasValue ? "SignalCursor" : "TextSecondary");

            if (curTestLoss.HasValue && refBaseTest.HasValue && Math.Abs(curTestLoss.Value - refBaseTest.Value) >= 0.0005)
            {
                double diffTest = curTestLoss.Value - refBaseTest.Value;
                TrainKpiTestLossDelta.Text = diffTest < 0 ? $"↓ {Math.Abs(diffTest):0.000}" : $"↑ +{diffTest:0.000}";
                TrainKpiTestLossDelta.Foreground = (Brush)FindResource(diffTest < 0 ? "SignalLocal" : "SignalDanger");
            }
            else TrainKpiTestLossDelta.Text = "";

            string ciStr = ts.TestingLossCi95.HasValue ? $" ±{ts.TestingLossCi95.Value:0.000}" : "";
            string testRowsStr = ts.TestRows > 0 ? $"{ts.TestRows} tests" : "frozen test";
            TrainKpiTestLossSub.Text = ts.FreshTestingLoss.HasValue
                ? $"Best {bestTestStr}{ciStr} • Fresh {ts.FreshTestingLoss.Value:0.000}"
                : $"Base {baseTestStr} → Best {bestTestStr}{ciStr} • {testRowsStr}";
        }

        StageText3.Text = activeMethodKey switch
        {
            "grpo" => "3. GRPO RL",
            "dpo" => "3. DPO Train",
            _ => "3. SFT LoRA"
        };

        double pct = Math.Clamp(ts.ProgressPct, 0, 100);
        if (pct <= 0.01 && ts.DownloadTotalGb > 0 && ts.Step == 0)
            pct = Math.Clamp(ts.DownloadGb / ts.DownloadTotalGb * 100.0, 0, 100);
        else if (pct <= 0.01 && ts.TotalSteps > 0 && ts.Step > 0)
            pct = Math.Clamp(ts.Step * 100.0 / ts.TotalSteps, 0, 100);
        else if (pct <= 0.01 && (tState == "promoted" || tState == "completed" || tState == "done"))
            pct = 100.0;

        if (ts.DownloadTotalGb > 0 && ts.Step == 0)
        {
            TrainKpiStep.Text = $"{ts.DownloadGb:0.0} / {ts.DownloadTotalGb:0.0} GB";
            TrainKpiStep.Foreground = (Brush)FindResource("AccentPrimary");
        }
        else if (ts.Round > 0 && ts.TotalSteps > 0)
        {
            TrainKpiStep.Text = $"R{ts.Round} • {ts.Step}/{ts.TotalSteps}";
            TrainKpiStep.Foreground = (Brush)FindResource("AccentPrimary");
        }
        else if (ts.TotalSteps > 0)
        {
            TrainKpiStep.Text = $"Step {ts.Step} / {ts.TotalSteps}";
            TrainKpiStep.Foreground = (Brush)FindResource("AccentPrimary");
        }
        else if (ts.Step > 0)
        {
            TrainKpiStep.Text = $"Step {ts.Step}";
            TrainKpiStep.Foreground = (Brush)FindResource("AccentPrimary");
        }
        else
        {
            TrainKpiStep.Text = ts.Round > 0 ? $"Round {ts.Round}" : "—";
            TrainKpiStep.Foreground = (Brush)FindResource(ts.Round > 0 ? "AccentPrimary" : "TextSecondary");
        }

        string etaStr = Formatters.FormatDuration(ts.EtaSec);
        TrainKpiStepSub.Text = $"Promoted {ts.PromotedCount} • {pct:0.#}% • ETA {etaStr}";

        var clusterSpeedTel = ClusterTrainingTelemetryStore.Get(ts);
        double effectiveTokPerSec = (clusterMetricsActive && clusterSpeedTel?.ClusterTokensPerSec is > 0.05)
            ? clusterSpeedTel.ClusterTokensPerSec.Value
            : ts.TrainTokensPerSec;
        double effectiveSampPerSec = (clusterMetricsActive && clusterSpeedTel?.ClusterSamplesPerSec is > 0.001)
            ? clusterSpeedTel.ClusterSamplesPerSec.Value
            : ts.SamplesPerSec;

        if (effectiveTokPerSec > 0.05)
        {
            TrainKpiSpeed.Text = $"{effectiveTokPerSec:0.0}";
            TrainKpiSpeedUnit.Text = " tok/s";
            TrainKpiSpeed.Foreground = (Brush)FindResource("SignalLocal");
        }
        else if (effectiveSampPerSec > 0.001)
        {
            TrainKpiSpeed.Text = $"{effectiveSampPerSec:0.00}";
            TrainKpiSpeedUnit.Text = clusterMetricsActive && clusterSpeedTel?.ClusterSamplesPerSec is > 0.001 ? " samp/s" : " it/s";
            TrainKpiSpeed.Foreground = (Brush)FindResource("SignalLocal");
        }
        else
        {
            TrainKpiSpeed.Text = "—";
            TrainKpiSpeedUnit.Text = "";
            TrainKpiSpeed.Foreground = (Brush)FindResource("TextSecondary");
        }

        if (ts.CurrentIntelligenceScore.HasValue)
        {
            double curI = ts.CurrentIntelligenceScore.Value;
            TrainKpiIntel.Text = $"{curI:0.0}";
            TrainKpiIntel.Foreground = (Brush)FindResource(curI >= 75 ? "SignalLocal" : "AccentPrimary");
            if (ts.BaseIntelligenceScore.HasValue)
            {
                double deltaI = curI - ts.BaseIntelligenceScore.Value;
                string sign = deltaI >= 0 ? "+" : "";
                TrainKpiIntelDelta.Text = $"{sign}{deltaI:0.0}";
                TrainKpiIntelDelta.Foreground = (Brush)FindResource(deltaI > 0.05 ? "SignalLocal" : (deltaI < -0.05 ? "SignalWarning" : "TextSecondary"));
            }
            else TrainKpiIntelDelta.Text = "";
        }
        else
        {
            TrainKpiIntel.Text = "—";
            TrainKpiIntel.Foreground = (Brush)FindResource("TextSecondary");
            TrainKpiIntelDelta.Text = "";
        }

        string baseIntelStr = ts.BaseIntelligenceScore.HasValue ? $"{ts.BaseIntelligenceScore.Value:0.0}" : "—";
        string probePart = ts.LastScore.HasValue ? $" • Probe {ts.LastScore.Value:0}%" : "";
        string pillarStr = ts.IntelligenceBreakdown != null
            ? $"C:{ts.IntelligenceBreakdown.Coding:0} W:{ts.IntelligenceBreakdown.KnowledgeWork:0} S:{ts.IntelligenceBreakdown.Science:0} G:{ts.IntelligenceBreakdown.General:0}"
            : "88-probe AA";
        TrainKpiIntelSub.Text = $"AA Base {baseIntelStr}{probePart} • {pillarStr}";

        string lrStr = FormatLearningRate(ts.LearningRate);
        string gradStr = ts.GradNorm.HasValue ? $"{ts.GradNorm.Value:0.00}" : "—";
        string speedupPrefix = "";
        if (clusterMetricsActive && clusterSpeedTel?.EffectiveMonotonicSpeedupPct is double mPct && double.IsFinite(mPct))
            speedupPrefix = string.Create(CultureInfo.InvariantCulture, $"{(mPct >= 0 ? "+" : "")}{mPct:0.#}% vs prior • ");
        else if (clusterMetricsActive && clusterSpeedTel?.ClusterSpeedupRatio is double sr && sr > 0.05)
            speedupPrefix = string.Create(CultureInfo.InvariantCulture, $"{sr:0.0}x • ");
        TrainKpiSpeedSub.Text = $"{speedupPrefix}LR {lrStr} • Grad {gradStr}";

        double vramPct = (s.Gpu.Available && s.Gpu.VramTotalMb > 0) ? (s.Gpu.VramUsedMb * 100.0 / s.Gpu.VramTotalMb) : 0;
        TrainKpiGpu.Text = s.Gpu.Available ? $"{s.Gpu.UtilizationPct}%" : "—";
        TrainKpiTemp.Text = (s.Gpu.Available && s.Gpu.TempC > 0.1) ? $"{s.Gpu.TempC:0.0}°C" : "";
        TrainKpiGpuSub.Text = s.Gpu.Available
            ? $"VRAM {s.Gpu.VramUsedMb / 1024.0:0.0}/{s.Gpu.VramTotalMb / 1024.0:0.0}GB • {vramPct:0.0}%"
            : "GPU telemetry unavailable";

        string nowLossStr = curLoss.HasValue ? $"{curLoss.Value:0.000}" : "—";
        string nowTestStr = curTestLoss.HasValue ? $"{curTestLoss.Value:0.000}" : "—";
        TrainLossChartLabel.Text = $"Train {nowLossStr} • Test {nowTestStr} (Best {bestTestStr})";
        var (_, gpuLayoutMode) = TrainClusterGpuCharts.UpdateSnapshot(s);
        ApplyChartsLayoutMode(gpuLayoutMode);

        int stageTotal = ts.StageTotal > 0 ? ts.StageTotal : 5;
        int stageIdx = ResolveStageIndex(ts);

        (TrainPipelineBadge.Text, string badgeColorKey) = tState switch
        {
            "running" => ($"Stage {Math.Max(1, stageIdx)} / {stageTotal} • RUNNING ({activeMethodKey.ToUpperInvariant()})", "AccentPrimary"),
            "evaluating" => ($"Stage {Math.Max(1, stageIdx)} / {stageTotal} • EVALUATING", "SignalGitHub"),
            "promoted" => ("PROMOTED • 100%", "SignalLocal"),
            "completed" => ("COMPLETED • 100%", "SignalLocal"),
            "failed" => (stageIdx > 0 ? $"FAILED AT STAGE {stageIdx} / {stageTotal}" : "FAILED", "SignalDanger"),
            "stopped" => (stageIdx > 0 ? $"STOPPED AT STAGE {stageIdx} / {stageTotal}" : "STOPPED", "SignalWarning"),
            _ => ("Idle", "TextSecondary")
        };
        TrainPipelineBadge.Foreground = (Brush)FindResource(badgeColorKey);

        UpdateStageBadges(stageIdx, tState);
        UpdateTrainingProgressBar(pct, tState, animate: Visibility == Visibility.Visible);

        string detailText = !string.IsNullOrWhiteSpace(ts.StageDetail)
            ? ts.StageDetail
            : (isActive
                ? FormatTrainingStage(ts.Stage ?? "", tState)
                : (!string.IsNullOrWhiteSpace(ts.LastResult)
                    ? ts.LastResult
                    : "Idle — click Train Now to start a training run."));
        TrainStageDetailText.Text = detailText;
        TrainStageDetailText.ToolTip = detailText;

        int elapsedSec = ts.ElapsedSec;
        if (isActive && elapsedSec <= 0 && !string.IsNullOrWhiteSpace(ts.StartedUtc) &&
            DateTimeOffset.TryParse(ts.StartedUtc, CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal, out var startedDto))
        {
            elapsedSec = Math.Max(0, (int)(DateTimeOffset.UtcNow - startedDto).TotalSeconds);
        }
        string elapsedStr = elapsedSec > 0 ? Formatters.FormatDuration(elapsedSec) : "0s";
        TrainTimingText.Text = $"Elapsed {elapsedStr} • ETA {etaStr} • {pct:0.#}%";

        RenderFitCard(ts);
        UpdateScheduleStatusDisplay();
        UpdateClusterTrainingPoolPill(ResolveConfigStore()?.Load(), ts);
        RenderRunDetails(ts, tState, activeMethodKey);
        RenderTrainingLogs(ts);
        DrawCharts(s, includeGpuCharts: false);
    }

    private static double? ValidLossScalar(double? value) =>
        value.HasValue && double.IsFinite(value.Value) && value.Value > 0 && value.Value < 1000
            ? value.Value
            : null;

    private static double? LastFinitePositive(IReadOnlyList<double>? values)
    {
        if (values == null || values.Count == 0) return null;
        for (int i = values.Count - 1; i >= 0; i--)
        {
            double v = values[i];
            if (double.IsFinite(v) && v > 0 && v < 1000)
                return v;
        }
        return null;
    }

    public static double? ResolveCurrentTestingLoss(TrainingStatus? ts)
    {
        if (ts == null) return null;
        return ValidLossScalar(ts.TestingLoss)
            ?? ValidLossScalar(ts.EvalLoss)
            ?? LastFinitePositive(ts.TestingLossHistory)
            ?? LastFinitePositive(ts.EvalLossHistory)
            ?? ValidLossScalar(ts.LiveTestingLoss);
    }

    public static List<double> ResolveEffectiveTestingLossSeries(TrainingStatus? ts)
    {
        var result = new List<double>();
        if (ts == null) return result;

        void AddSanitized(IReadOnlyList<double>? src)
        {
            if (src == null) return;
            foreach (double v in src)
            {
                if (double.IsFinite(v) && v > 0 && v < 1000)
                    result.Add(v);
            }
        }

        AddSanitized(ts.TestingLossHistory);
        if (result.Count == 0)
            AddSanitized(ts.EvalLossHistory);
        if (result.Count == 0)
        {
            double? scalar = ValidLossScalar(ts.EvalLoss)
                ?? ValidLossScalar(ts.TestingLoss)
                ?? ValidLossScalar(ts.LiveTestingLoss);
            if (scalar.HasValue)
                result.Add(scalar.Value);
        }
        return result;
    }

    public static string ResolveMonotonicDisplayVersion(TrainingStatus? ts, string? previouslyObservedVersion = null)
    {
        string best = (previouslyObservedVersion ?? "").Trim();
        if (string.Equals(best, "—", StringComparison.Ordinal))
            best = "";

        if (ts != null)
        {
            void Consider(string? raw)
            {
                if (string.IsNullOrWhiteSpace(raw)) return;
                string trimmed = raw.Trim();
                if (string.Equals(trimmed, "—", StringComparison.Ordinal)) return;
                best = string.IsNullOrEmpty(best)
                    ? trimmed
                    : LossHistoryStore.ChooseMonotonicVersion(best, trimmed);
            }

            Consider(ts.CandidateVersion);
            Consider(ts.AdapterVersion);
            if (ts.HighestVersionNum > 0)
                Consider($"v{ts.HighestVersionNum}");
            Consider(ts.ActiveVersion);
        }

        return string.IsNullOrWhiteSpace(best) ? "—" : best;
    }

    private (List<double> Losses, List<int>? StepIndices) ResolveEffectiveTestingLossSeriesWithCache(TrainingStatus ts)
    {
        var live = ResolveEffectiveTestingLossSeries(ts);
        var liveSteps = (ts.TestingLossStepIndices != null && ts.TestingLossStepIndices.Count == live.Count)
            ? new List<int>(ts.TestingLossStepIndices)
            : null;
        string sessionKey = (ts.StartedUtc ?? "").Trim();

        if (!string.IsNullOrEmpty(sessionKey))
        {
            if (!string.Equals(sessionKey, _cachedTestSessionKey, StringComparison.OrdinalIgnoreCase))
            {
                _cachedTestSessionKey = sessionKey;
                _cachedTestLosses.Clear();
                _cachedTestStepIndices.Clear();
            }

            if (live.Count == 0 && _cachedTestLosses.Count > 0)
            {
                return (
                    new List<double>(_cachedTestLosses),
                    _cachedTestStepIndices.Count == _cachedTestLosses.Count ? new List<int>(_cachedTestStepIndices) : null
                );
            }

            if (live.Count > 0 && live.Count >= _cachedTestLosses.Count)
            {
                _cachedTestLosses = new List<double>(live);
                _cachedTestStepIndices = liveSteps != null ? new List<int>(liveSteps) : new List<int>();
            }
            else if (live.Count > 0 && live.Count < _cachedTestLosses.Count)
            {
                return (
                    new List<double>(_cachedTestLosses),
                    _cachedTestStepIndices.Count == _cachedTestLosses.Count ? new List<int>(_cachedTestStepIndices) : null
                );
            }
        }

        return (live, liveSteps);
    }

    /// <summary>
    /// Draws the testing/eval loss curve onto the loss canvas with guaranteed visibility:
    /// - 1 point: draws BOTH a full-width dashed horizontal reference Line and a prominent marker Ellipse
    ///   (since WPF Polyline renders nothing for a single point).
    /// - 2+ points: draws a dashed Polyline connecting every eval point AND visible marker Ellipses at every point.
    /// </summary>
    public static void DrawTestingLossSeries(
        Canvas canvas,
        IReadOnlyList<double>? testLosses,
        IReadOnlyList<int>? stepIndices,
        int trainPointCount,
        double yMax,
        Color testColor)
    {
        if (canvas == null || testLosses == null || testLosses.Count == 0) return;

        double totalW = canvas.ActualWidth > 0 ? canvas.ActualWidth : (double.IsFinite(canvas.Width) ? canvas.Width : 0);
        double totalH = canvas.ActualHeight > 0 ? canvas.ActualHeight : (double.IsFinite(canvas.Height) ? canvas.Height : 0);
        if (totalW < 60 || totalH < 40) return;

        const double padL = 38, padR = 8, padT = 8, padB = 18;
        double plotW = totalW - padL - padR;
        double plotH = totalH - padT - padB;
        if (plotW < 20 || plotH < 20) return;

        var valid = new List<(double Value, int? Step)>(testLosses.Count);
        bool alignedSteps = stepIndices != null && stepIndices.Count == testLosses.Count;
        for (int i = 0; i < testLosses.Count; i++)
        {
            double v = testLosses[i];
            if (double.IsFinite(v) && v >= 0 && v < 1000)
                valid.Add((v, alignedSteps ? stepIndices![i] : null));
        }
        if (valid.Count == 0) return;

        bool useStepMap = alignedSteps && trainPointCount >= 2;
        if (useStepMap && valid.Count >= 2)
        {
            int minStep = valid.Min(p => p.Step!.Value);
            int maxStep = valid.Max(p => p.Step!.Value);
            if (minStep == maxStep)
                useStepMap = false;
        }

        var pts = new List<Point>(valid.Count);
        for (int i = 0; i < valid.Count; i++)
        {
            double fracX = useStepMap
                ? Math.Clamp(valid[i].Step!.Value / Math.Max(1.0, trainPointCount - 1.0), 0.0, 1.0)
                : (valid.Count == 1
                    ? (trainPointCount >= 2 ? 1.0 : 0.5)
                    : (double)i / (valid.Count - 1));
            double normY = yMax > 0 ? Math.Clamp(valid[i].Value / yMax, 0.0, 1.0) : 0.0;
            pts.Add(new Point(padL + fracX * plotW, padT + (1.0 - normY) * plotH));
        }

        var lineBrush = new SolidColorBrush(Color.FromArgb(225, testColor.R, testColor.G, testColor.B));
        var fillBrush = new SolidColorBrush(testColor);
        var ringBrush = new SolidColorBrush(Color.FromArgb(220, 15, 23, 42));

        if (pts.Count == 1)
        {
            double y = pts[0].Y;
            canvas.Children.Add(new Line
            {
                X1 = padL,
                X2 = padL + plotW,
                Y1 = y,
                Y2 = y,
                Stroke = lineBrush,
                StrokeThickness = 1.75,
                StrokeDashArray = new DoubleCollection { 5, 3 },
                Tag = "TestLossRefLine"
            });
        }
        else
        {
            canvas.Children.Add(new Polyline
            {
                Points = new PointCollection(pts),
                Stroke = lineBrush,
                StrokeThickness = 2.0,
                StrokeDashArray = new DoubleCollection { 5, 3 },
                StrokeLineJoin = PenLineJoin.Round,
                Tag = "TestLossLine"
            });
        }

        double markerDiameter = pts.Count == 1 ? 8.0 : 7.0;
        double radius = markerDiameter / 2.0;
        foreach (var pt in pts)
        {
            var marker = new Ellipse
            {
                Width = markerDiameter,
                Height = markerDiameter,
                Fill = fillBrush,
                Stroke = ringBrush,
                StrokeThickness = 1.25,
                Tag = "TestLossMarker"
            };
            Canvas.SetLeft(marker, Math.Round(pt.X - radius));
            Canvas.SetTop(marker, Math.Round(pt.Y - radius));
            canvas.Children.Add(marker);
        }
    }

    private ClusterGpuLayoutMode? _lastChartsLayoutMode;

    public void DrawCharts(StatsSnapshot s, bool includeGpuCharts = true)
    {
        if (Visibility != Visibility.Visible || !IsVisible) return;

        var ts = s.TrainingStatus ?? new TrainingStatus();
        var lossHist = ts.LossHistory ?? new List<double>();
        var (testHist, testSteps) = ResolveEffectiveTestingLossSeriesWithCache(ts);
        List<double> plotLoss = lossHist.Count == 1 ? new List<double> { lossHist[0], lossHist[0] } : lossHist;

        double maxTrain = plotLoss.Count > 0 ? plotLoss.Max() : 0.0;
        double maxTest = testHist.Count > 0 ? testHist.Max() : 0.0;
        double lossMax = Math.Max(0.2, Math.Max(maxTrain, maxTest) * 1.15);
        if (plotLoss.Count == 0 && testHist.Count == 0) lossMax = 2.5;

        (double frac, string text)[] lossXTicks = lossHist.Count >= 2
            ? new[]
            {
                (0.0, "step 1"),
                (0.5, $"step {Math.Max(1, lossHist.Count / 2)}"),
                (1.0, ts.Round > 0 ? $"R{ts.Round} • {lossHist.Count} pts" : $"step {lossHist.Count}")
            }
            : (ts.Step > 0
                ? new[] { (0.0, "step 1"), (0.5, $"step {Math.Max(1, ts.Step / 2)}"), (1.0, $"step {ts.Step}") }
                : new[] { (0.0, "start"), (0.5, "mid"), (1.0, "now") });

        var purple = LocalChartRenderer.GetBrushColor(this, "SignalGitHub", Color.FromRgb(192, 132, 252));
        var cyan = LocalChartRenderer.GetBrushColor(this, "SignalCursor", Color.FromRgb(56, 189, 248));

        LocalChartRenderer.DrawHighFidelityChart(
            this, TrainLossCanvas, plotLoss, null, lossMax, purple, cyan, "loss",
            fitToWidth: true, customXTicks: lossXTicks,
            emptyMessage: testHist.Count > 0 ? "" : "Waiting for training & testing loss steps...");

        DrawTestingLossSeries(TrainLossCanvas, testHist, testSteps, lossHist.Count, lossMax, cyan);
        if (includeGpuCharts)
            TrainClusterGpuCharts.RedrawCharts();
    }

    private void ApplyChartsLayoutMode(ClusterGpuLayoutMode mode)
    {
        if (_lastChartsLayoutMode == mode) return;
        _lastChartsLayoutMode = mode;
        switch (mode)
        {
            case ClusterGpuLayoutMode.ExpandedSideScroll:
                TrainLossCol.Width = new GridLength(0.40, GridUnitType.Star);
                TrainGpuCol.Width = new GridLength(0.60, GridUnitType.Star);
                TrainChartsRow.Height = new GridLength(330);
                TrainChartsRow.MinHeight = 310;
                break;
            case ClusterGpuLayoutMode.Grid2To4:
                TrainLossCol.Width = new GridLength(0.45, GridUnitType.Star);
                TrainGpuCol.Width = new GridLength(0.55, GridUnitType.Star);
                TrainChartsRow.Height = new GridLength(300);
                TrainChartsRow.MinHeight = 280;
                break;
            default:
                TrainLossCol.Width = new GridLength(1, GridUnitType.Star);
                TrainGpuCol.Width = new GridLength(1, GridUnitType.Star);
                TrainChartsRow.Height = new GridLength(188);
                TrainChartsRow.MinHeight = 175;
                break;
        }
    }

    private void UpdateStageBadges(int stageIdx, string tState)
    {
        var badges = new[] { StageBadge1, StageBadge2, StageBadge3, StageBadge4, StageBadge5 };
        var dots = new[] { StageDot1, StageDot2, StageDot3, StageDot4, StageDot5 };
        var texts = new[] { StageText1, StageText2, StageText3, StageText4, StageText5 };

        var bgPending = (Brush)FindResource("SurfaceCardElevated");
        var borderPending = (Brush)FindResource("BorderHairline");
        var textPending = (Brush)FindResource("TextSecondary");

        var green = (Brush)FindResource("SignalLocal");
        var blue = (Brush)FindResource("AccentPrimary");
        var purple = (Brush)FindResource("SignalGitHub");
        var red = (Brush)FindResource("SignalDanger");
        var amber = (Brush)FindResource("SignalWarning");

        var doneBg = (Brush)FindResource("TintLocalBg");
        var activeBlueBg = (Brush)FindResource("TintBlueBg");
        var activePurpleBg = (Brush)FindResource("TintPurpleBg");
        var failBg = (Brush)FindResource("TintDangerBg");
        var stopBg = (Brush)FindResource("TintWarningBg");

        for (int i = 0; i < 5; i++)
        {
            int num = i + 1;
            Brush bg = bgPending, border = borderPending, fg = textPending;

            if (tState == "promoted" || tState == "completed")
            {
                if (stageIdx <= 0 || num <= stageIdx || stageIdx >= 5) { bg = doneBg; border = green; fg = green; }
            }
            else if (tState == "running" || tState == "evaluating")
            {
                int activeNum = Math.Max(1, stageIdx);
                if (num < activeNum) { bg = doneBg; border = green; fg = green; }
                else if (num == activeNum)
                {
                    bool usePurple = tState == "evaluating" || activeNum == 5;
                    bg = usePurple ? activePurpleBg : activeBlueBg;
                    border = usePurple ? purple : blue;
                    fg = usePurple ? purple : blue;
                }
            }
            else if (tState == "failed")
            {
                int failNum = Math.Max(1, stageIdx);
                if (num < failNum) { bg = doneBg; border = green; fg = green; }
                else if (num == failNum) { bg = failBg; border = red; fg = red; }
            }
            else if (tState == "stopped" && stageIdx > 0)
            {
                if (num < stageIdx) { bg = doneBg; border = green; fg = green; }
                else if (num == stageIdx) { bg = stopBg; border = amber; fg = amber; }
            }

            badges[i].Background = bg;
            badges[i].BorderBrush = border;
            dots[i].Fill = fg;
            texts[i].Foreground = fg;
        }
    }

    private void UpdateTrainingProgressBar(double pct, string tState, bool animate)
    {
        _lastProgressPct = Math.Clamp(pct, 0, 100);
        _lastProgressState = tState;

        TrainProgressFill.Background = tState switch
        {
            "promoted" or "completed" => (Brush)FindResource("SignalLocal"),
            "failed" => (Brush)FindResource("SignalDanger"),
            "stopped" => (Brush)FindResource("SignalWarning"),
            "running" or "evaluating" => CreateTrainBarGradient(),
            _ => (Brush)FindResource("BorderHairline")
        };

        double innerW = Math.Max(0, TrainProgressTrack.ActualWidth - 2);
        double targetW = innerW * (_lastProgressPct / 100.0);
        if (_lastProgressPct > 0.1 && targetW < 6 && innerW >= 6) targetW = 6;

        if (animate && innerW > 0) _progressWidthSpring.SetTarget(targetW, SpringSpec.UiDefault);
        else _progressWidthSpring.SetImmediate(targetW);
    }

    private Brush CreateTrainBarGradient()
    {
        var c1 = LocalChartRenderer.GetBrushColor(this, "AccentPrimary", Color.FromRgb(71, 163, 255));
        var c2 = LocalChartRenderer.GetBrushColor(this, "SignalGitHub", Color.FromRgb(192, 132, 252));
        return new LinearGradientBrush(c1, c2, new Point(0, 0.5), new Point(1, 0.5));
    }

    private void RenderFitCard(TrainingStatus ts)
    {
        var fit = ts.Fit;
        if (fit == null)
        {
            var warmBrush = (Brush)FindResource("TextTertiary");
            FitVerdictBadge.Background = Brushes.Transparent;
            FitVerdictBadge.BorderBrush = Brushes.Transparent;
            FitVerdictDot.Fill = warmBrush;
            FitVerdictText.Foreground = (Brush)FindResource("TextPrimary");
            FitVerdictText.Text = "Waiting for fit data";
            FitConfidenceText.Text = "—";
            FitSignalsText.Text = "Gap Δ — • Test Slope — • Train Slope — • Gen Ratio —";
            FitExplanationText.Text = "Run continuous training to collect authoritative host fit verdicts.";
            FitLeversText.Text = $"LR {FormatLearningRate(ts.LearningRate)} • WD {(ts.WeightDecay.HasValue ? ts.WeightDecay.Value.ToString("0.###", CultureInfo.InvariantCulture) : "—")} • Steps {(ts.RoundSteps.HasValue ? ts.RoundSteps.Value.ToString(CultureInfo.InvariantCulture) : "—")} • Reuse {(ts.ReuseFraction.HasValue ? $"{ts.ReuseFraction.Value * 100:0}%" : "—")}";
            FitLastCorrectionText.Text = "Auto-controller: standby";
            return;
        }

        string st = (fit.State ?? "warming_up").Trim().ToLowerInvariant();
        bool pausedRej = string.Equals(ts.LoopHealth, "paused_rejections", StringComparison.OrdinalIgnoreCase)
            || string.Equals(ts.State, "paused_rejections", StringComparison.OrdinalIgnoreCase);
        bool rejStreak = !pausedRej && ts.ConsecutiveRejections > 0 && st == "healthy";
        (string fgKey, string bgKey) = pausedRej
            ? ("FitOverfit", "TintDangerBg")
            : (rejStreak
                ? ("FitUnderfit", "TintWarningBg")
                : st switch
                {
                    "healthy" => ("FitHealthy", "TintLocalBg"),
                    "overfitting" => ("FitOverfit", "TintDangerBg"),
                    "underfitting" => ("FitUnderfit", "TintWarningBg"),
                    "plateau" => ("FitPlateau", "TintBlueBg"),
                    _ => ("FitWarming", "TintPurpleBg")
                });
        var fg = (Brush)FindResource(fgKey);
        FitVerdictBadge.Background = Brushes.Transparent;
        FitVerdictBadge.BorderBrush = Brushes.Transparent;
        FitVerdictDot.Fill = fg;
        FitVerdictText.Foreground = (Brush)FindResource("TextPrimary");
        string lbl = pausedRej
            ? $"PAUSED • REJECTIONS ({ts.ConsecutiveRejections}/{Math.Max(1, ts.MaxConsecutiveRejections)})"
            : LossHistoryStore.FormatFitLabel(fit.State, fit.Subtype).ToUpperInvariant();
        if (!pausedRej && rejStreak) lbl += $" • {ts.ConsecutiveRejections}/{Math.Max(1, ts.MaxConsecutiveRejections)} REJ";
        if (!pausedRej && st == "warming_up") lbl = $"WARMING UP ({fit.NValid}/{Math.Max(1, fit.WarmupTarget)})";
        if (!pausedRej && fit.IsPartial) lbl += " • PARTIAL";
        FitVerdictText.Text = lbl;
        FitConfidenceText.Text = $"{(int)Math.Round(Math.Clamp(fit.Confidence, 0.0, 1.0) * 100)}%";

        var sig = fit.Signals;
        string gapDeltaStr = sig?.GapDelta.HasValue == true ? $"{sig.GapDelta.Value:+0.000;-0.000}" : "—";
        string testSlopeStr = sig?.TestSlope.HasValue == true
            ? $"{sig.TestSlope.Value:+0.0000;-0.0000}/rd{(sig.TestZ.HasValue ? $" (z {sig.TestZ.Value:+0.0;-0.0})" : "")}"
            : "—";
        string trainSlopeStr = sig?.TrainSlope.HasValue == true ? $"{sig.TrainSlope.Value:+0.0000;-0.0000}/rd" : "—";
        string genRatioStr = sig?.GeneralizationRatio.HasValue == true ? $"{sig.GeneralizationRatio.Value:0.00}x" : "—";
        FitSignalsText.Text = $"Gap Δ {gapDeltaStr} • Test {testSlopeStr} • Train {trainSlopeStr} • Ratio {genRatioStr}";
        FitExplanationText.Text = string.IsNullOrWhiteSpace(fit.Explanation) ? "Monitoring fit signals." : fit.Explanation;

        var ctrl = fit.Controller;
        var lev = ctrl?.Levers;
        string lrStr = FormatLearningRate(lev?.Lr ?? ts.LearningRate);
        string wdStr = (lev?.Wd ?? ts.WeightDecay) is double wd ? wd.ToString("0.###", CultureInfo.InvariantCulture) : "—";
        string stepsStr = (lev?.RoundSteps ?? ts.RoundSteps) is int rs ? rs.ToString(CultureInfo.InvariantCulture) : "—";
        string reuseStr = (lev?.ReuseFraction ?? ts.ReuseFraction) is double rf ? $"{rf * 100:0}%" : "—";
        string modeStr = string.IsNullOrWhiteSpace(ctrl?.Mode) ? "act" : ctrl!.Mode;
        string phaseStr = ctrl == null ? "idle" : ctrl.Phase switch
        {
            "trial" => $"trial {ctrl.TrialProgress ?? ""}".Trim(),
            "cooldown" => $"cooldown ({ctrl.CooldownLeft} rd)",
            _ => "idle"
        };
        FitLeversText.Text = $"LR {lrStr} • WD {wdStr} • Steps {stepsStr} • Reuse {reuseStr} • {modeStr}/{phaseStr}";

        if (ctrl?.LastEvent != null && !string.IsNullOrWhiteSpace(ctrl.LastEvent.Label))
        {
            FitLastCorrectionText.Text = $"Last action: {ctrl.LastEvent.Label}";
            FitLastCorrectionText.Foreground = string.Equals(ctrl.LastEvent.Kind, "revert", StringComparison.OrdinalIgnoreCase)
                ? (Brush)FindResource("FitOverfit")
                : (Brush)FindResource("TextPrimary");
        }
        else
        {
            FitLastCorrectionText.Text = $"Auto-controller ({phaseStr}) — no corrections triggered yet.";
            FitLastCorrectionText.Foreground = (Brush)FindResource("TextSecondary");
        }
    }

    private void RenderRunDetails(TrainingStatus ts, string tState, string activeMethodKey)
    {
        string methodDisplay = activeMethodKey switch
        {
            "grpo" => "RL (GRPO)",
            "dpo" => "Preference RL (DPO)",
            _ => "SFT (rsLoRA)"
        };
        string datasetsDisplay = (ts.Datasets != null && ts.Datasets.Count > 0)
            ? string.Join(", ", ts.Datasets)
            : string.Join(", ", GetCheckedPackIds());
        if (string.IsNullOrWhiteSpace(datasetsDisplay)) datasetsDisplay = "—";
        if (_autoDatasetPacks && datasetsDisplay != "—")
            datasetsDisplay = $"AUTO · {datasetsDisplay}";

        var currentSched = BuildCurrentScheduleConfig();
        var schedDays = TrainingScheduleEvaluator.NormalizeDaysList(currentSched.DaysOfWeek);
        string schedSummary = currentSched.Enabled
            ? $"{currentSched.StartTimeLocal} -> {currentSched.EndTimeLocal} ({schedDays.Count}d)"
            : "Off";

        string rawBaseModel = !string.IsNullOrWhiteSpace(ts.BaseModelTag)
            ? ts.BaseModelTag
            : ts.BaseModelLabel;
        string baseDigestShort = !string.IsNullOrWhiteSpace(ts.BaseModelDigest)
            ? " @" + (ts.BaseModelDigest.Replace("sha256:", "") is { Length: > 10 } bd ? bd[..10] : ts.BaseModelDigest)
            : "";
        string baseModel = string.IsNullOrWhiteSpace(rawBaseModel) ? "—" : $"{rawBaseModel}{baseDigestShort}";

        string grpoDetail = (ts.GrpoMeanReward.HasValue || ts.GrpoPassRate.HasValue || ts.GrpoKlDivergence.HasValue)
            ? $"Reward {(ts.GrpoMeanReward.HasValue ? $"{ts.GrpoMeanReward.Value:0.000}" : "—")} • Pass {(ts.GrpoPassRate.HasValue ? $"{ts.GrpoPassRate.Value * 100.0:0.#}%" : "—")} • KL {(ts.GrpoKlDivergence.HasValue ? $"{ts.GrpoKlDivergence.Value:0.000}" : "—")}"
            : "";
        string dpoDetail = (ts.DpoRewardMargin.HasValue || ts.DpoWinAccuracy.HasValue)
            ? $"Margin {(ts.DpoRewardMargin.HasValue ? $"{ts.DpoRewardMargin.Value:+0.000;-0.000}" : "—")} • Win Acc {(ts.DpoWinAccuracy.HasValue ? $"{ts.DpoWinAccuracy.Value * 100.0:0.#}%" : "—")}"
            : "";

        string loraCfg = string.IsNullOrWhiteSpace(ts.LoraConfigSummary) ? "—" : ts.LoraConfigSummary;
        string datasetStr = (ts.DatasetRows > 0 || ts.HoldoutRows > 0) ? $"{ts.DatasetRows:N0} train / {ts.HoldoutRows:N0} holdout" : "—";
        string activeVer = string.IsNullOrWhiteSpace(ts.ActiveVersion) ? "base" : ts.ActiveVersion.Trim();
        if (!string.IsNullOrWhiteSpace(rawBaseModel) &&
            !string.IsNullOrWhiteSpace(_lastVersionBaseModel) &&
            !string.Equals(rawBaseModel.Trim(), _lastVersionBaseModel, StringComparison.OrdinalIgnoreCase))
        {
            _highestObservedVersion = "";
        }
        if (!string.IsNullOrWhiteSpace(rawBaseModel))
            _lastVersionBaseModel = rawBaseModel.Trim();

        string candidateVer = ResolveMonotonicDisplayVersion(ts, _highestObservedVersion);
        if (LossHistoryStore.ParseVersionNumber(candidateVer) >= 0)
            _highestObservedVersion = candidateVer;
        int roundsDone = ts.CompletedRounds > 0 ? ts.CompletedRounds : Math.Max(0, ts.Round > 0 ? ts.Round - 1 : 0);
        string batchesDetail = ts.GlobalStep > 0
            ? $"{roundsDone} rounds • {ts.GlobalStep:N0} batches/steps"
            : (roundsDone > 0 ? $"{roundsDone} rounds" : "—");
        string baseScoreStr = ts.BaselineScore.HasValue ? $"{ts.BaselineScore.Value:0.##}" : "—";
        string lastScoreStr = ts.LastScore.HasValue ? $"{ts.LastScore.Value:0.##}" : "—";
        string baseIntelVal = ts.BaseIntelligenceScore.HasValue ? $"{ts.BaseIntelligenceScore.Value:0.0}" : "—";
        string curIntelVal = ts.CurrentIntelligenceScore.HasValue ? $"{ts.CurrentIntelligenceScore.Value:0.0}" : "—";
        string intelPillars = ts.IntelligenceBreakdown != null
            ? $"Code {ts.IntelligenceBreakdown.Coding:0} • Work {ts.IntelligenceBreakdown.KnowledgeWork:0} • Sci {ts.IntelligenceBreakdown.Science:0} • Gen {ts.IntelligenceBreakdown.General:0}"
            : "—";
        string lastResult = string.IsNullOrWhiteSpace(ts.LastResult) ? "—" : ts.LastResult.Replace("\r", " ").Replace("\n", " ");
        string contModeStr = ts.StopRequested ? "Stopping & Finalizing Best..." : (ts.ContinuousEnabled ? $"Armed Across Reboots (Round {ts.Round})" : "Off (Manual)");
        var (cachedDetailTestSeries, _) = ResolveEffectiveTestingLossSeriesWithCache(ts);
        double? effDetailTestLoss = ResolveCurrentTestingLoss(ts)
            ?? (cachedDetailTestSeries.Count > 0 ? cachedDetailTestSeries[^1] : null);
        double? effDetailBestTest = ValidLossScalar(ts.BestTestingLoss)
            ?? (cachedDetailTestSeries.Count > 0 ? cachedDetailTestSeries.Min() : effDetailTestLoss);
        string testLossDetail = effDetailTestLoss.HasValue
            ? $"{effDetailTestLoss.Value:0.000} • Best {(effDetailBestTest ?? effDetailTestLoss.Value):0.000} • Live {(ValidLossScalar(ts.LiveTestingLoss) ?? ValidLossScalar(ts.BaseTestingLoss) ?? effDetailTestLoss.Value):0.000}"
            : (ts.LiveTestingLoss.HasValue ? $"Live {ts.LiveTestingLoss.Value:0.000}" : "—");
        string tagsStr = ts.OllamaQwenTags > 0 ? ts.OllamaQwenTags.ToString(CultureInfo.InvariantCulture) : "—";
        string storageDetail = $"Freed {ts.DiskFreedGb:0.00} GB • Ollama model tags: {tagsStr}";
        string shortDigest = string.IsNullOrWhiteSpace(ts.ActiveModelDigest)
            ? ""
            : " @" + (ts.ActiveModelDigest.Replace("sha256:", "") is { Length: > 10 } ds ? ds[..10] : ts.ActiveModelDigest);
        string syncDetail = $"{activeVer}{shortDigest}";

        string fitSummary = ts.Fit != null
            ? $"{LossHistoryStore.FormatFitLabel(ts.Fit.State, ts.Fit.Subtype)} ({(int)Math.Round(ts.Fit.Confidence * 100)}%)"
            : "—";
        string ctrlSummary = ts.Fit?.Controller?.LastEvent?.Label
            ?? (ts.Fit?.Controller != null ? $"{ts.Fit.Controller.Mode} • {ts.Fit.Controller.Phase}" : "—");
        var cfgForCluster = ResolveConfigStore()?.Load();
        bool showClusterRow = ts.ClusterTrainingActive
            || (cfgForCluster != null && (cfgForCluster.Role == OfloRole.Cluster || cfgForCluster.Cluster.Enabled) && cfgForCluster.Cluster.Training.Enabled);
        string clusterPoolRow = showClusterRow
            ? FormatClusterTrainingPoolSummary(
                cfgForCluster,
                ts,
                null,
                _lastSnap.Gpu?.Available == true ? _lastSnap.Gpu.Name : null,
                _lastSnap.Gpu?.Available == true ? _lastSnap.Gpu.VramTotalMb : 0)
            : "";

        string runtimeDisplay = HardwareBackendFormatter.FormatRuntimeMode(
            ts.RuntimeMode,
            ts.ContainerEngine || _containerEngine);
        if (string.IsNullOrEmpty(runtimeDisplay))
            runtimeDisplay = _containerEngine ? "Container" : "Legacy Native";
        string trainerBackendDisplay = ClusterTrainerBackendCatalog.ToDisplayLabel(
            !string.IsNullOrWhiteSpace(ts.TrainerBackend) ? ts.TrainerBackend : _selectedTrainerBackend);
        string hwLinkDisplay = FormatHardwareAndLinkBadge(ts, _lastSnap.Gpu);

        string fp = $"{tState}|{methodDisplay}|{runtimeDisplay}|{trainerBackendDisplay}|{hwLinkDisplay}|{datasetsDisplay}|{schedSummary}|{clusterPoolRow}|{grpoDetail}|{dpoDetail}|{baseModel}|{loraCfg}|{datasetStr}|{batchesDetail}|{candidateVer}|{syncDetail}|{contModeStr}|{testLossDetail}|{storageDetail}|{baseScoreStr}|{lastScoreStr}|{baseIntelVal}|{curIntelVal}|{intelPillars}|{fitSummary}|{ctrlSummary}|{lastResult}|{ts.ConsecutiveRejections}|{ts.LoopHealth}";
        if (fp == _lastRunDetailsFingerprint && RunDetailsPanel.Children.Count > 0) return;
        _lastRunDetailsFingerprint = fp;

        RunDetailsPanel.Children.Clear();

        var textPrimary = (Brush)FindResource("TextPrimary");
        var textSecondary = (Brush)FindResource("TextSecondary");
        var accentBlue = (Brush)FindResource("AccentPrimary");
        var accentPurple = (Brush)FindResource("SignalGitHub");
        var accentGreen = (Brush)FindResource("SignalLocal");
        var accentAmber = (Brush)FindResource("SignalWarning");
        var accentRed = (Brush)FindResource("SignalDanger");
        var accentCyan = (Brush)FindResource("SignalCursor");

        string scoreDisplay;
        Brush scoreBrush;
        if (ts.BaselineScore.HasValue && ts.LastScore.HasValue)
        {
            double delta = ts.LastScore.Value - ts.BaselineScore.Value;
            scoreDisplay = $"{baseScoreStr} → {lastScoreStr} ({(delta >= 0 ? "+" : "")}{delta:0.##})";
            scoreBrush = delta > 0.001 ? accentGreen : (delta < -0.001 ? accentAmber : textPrimary);
        }
        else if (ts.BaselineScore.HasValue || ts.LastScore.HasValue)
        {
            scoreDisplay = $"{baseScoreStr} → {lastScoreStr}";
            scoreBrush = textPrimary;
        }
        else { scoreDisplay = "— → —"; scoreBrush = textSecondary; }

        Brush resultBrush = tState switch
        {
            "promoted" or "completed" or "done" => accentGreen,
            "failed" => accentRed,
            "stopped" => accentAmber,
            _ => lastResult == "—" ? textSecondary : textPrimary
        };

        string intelDisplay = (ts.BaseIntelligenceScore.HasValue && ts.CurrentIntelligenceScore.HasValue)
            ? $"{baseIntelVal} → {curIntelVal} / 100 ({(ts.CurrentIntelligenceScore.Value - ts.BaseIntelligenceScore.Value >= 0 ? "+" : "")}{ts.CurrentIntelligenceScore.Value - ts.BaseIntelligenceScore.Value:0.0})"
            : $"{baseIntelVal} → {curIntelVal} / 100";
        Brush intelBrush = (ts.BaseIntelligenceScore.HasValue && ts.CurrentIntelligenceScore.HasValue)
            ? ((ts.CurrentIntelligenceScore.Value - ts.BaseIntelligenceScore.Value) > 0.05 ? accentGreen
                : ((ts.CurrentIntelligenceScore.Value - ts.BaseIntelligenceScore.Value) < -0.05 ? accentAmber : accentBlue))
            : textSecondary;

        string freshDetail = "—";
        Brush freshBrush = textSecondary;
        if (ts.FreshTestingLoss.HasValue)
        {
            string driftPart = ts.AnchorFreshDrift.HasValue
                ? $" (drift {(ts.AnchorFreshDrift.Value >= 0 ? "+" : "")}{ts.AnchorFreshDrift.Value:0.000})"
                : "";
            freshDetail = $"{ts.FreshTestingLoss.Value:0.000}{driftPart}";
            freshBrush = ts.AnchorFreshDrift.HasValue && ts.AnchorFreshDrift.Value > 0.035
                ? accentAmber
                : accentCyan;
        }

        string catDetail = FormatTestingLossCategories(ts.TestingLossCategories);
        Brush catBrush = catDetail == "—" ? textSecondary : textPrimary;

        string auditDetail = "—";
        Brush auditBrush = textSecondary;
        if (ts.LiveAuditTestingLoss.HasValue || ts.AuditTestingLoss.HasValue)
        {
            string liveAud = ts.LiveAuditTestingLoss.HasValue ? $"{ts.LiveAuditTestingLoss.Value:0.000}" : "—";
            string candAud = ts.AuditTestingLoss.HasValue ? $"{ts.AuditTestingLoss.Value:0.000}" : "—";
            if (ts.LiveAuditTestingLoss.HasValue && ts.AuditTestingLoss.HasValue && Math.Abs(ts.AuditTestingLoss.Value - ts.LiveAuditTestingLoss.Value) > 1e-6)
            {
                string sePart = ts.AuditPairedSe.HasValue ? $"±{ts.AuditPairedSe.Value * 1.96:0.000}" : "";
                string zPart = ts.AuditPairedZ.HasValue ? $"z={ts.AuditPairedZ.Value:+0.0;-0.0}" : "";
                string paren = string.Join(", ", new[] { sePart, zPart }.Where(x => !string.IsNullOrEmpty(x)));
                auditDetail = string.IsNullOrEmpty(paren)
                    ? $"Live {liveAud} → Cand {candAud}"
                    : $"Live {liveAud} → Cand {candAud} ({paren})";
                double deltaAud = ts.AuditTestingLoss.Value - ts.LiveAuditTestingLoss.Value;
                auditBrush = deltaAud < -0.002 ? accentGreen : (deltaAud > 0.005 ? accentAmber : textPrimary);
            }
            else
            {
                auditDetail = $"Live {liveAud} (sealed)";
                auditBrush = accentBlue;
            }
        }

        Brush methodBrush = activeMethodKey switch
        {
            "grpo" => accentGreen,
            "dpo" => accentCyan,
            _ => accentPurple
        };

        AddDetailRow("Training Method", methodDisplay, methodBrush, true);
        AddDetailRow("Trainer Engine", $"{runtimeDisplay} · {trainerBackendDisplay}", ts.ContainerEngine || _containerEngine ? accentGreen : textPrimary, true);
        if (!string.IsNullOrEmpty(hwLinkDisplay))
            AddDetailRow("Hardware & Link", hwLinkDisplay, accentCyan, true);
        AddDetailRow("Dataset Packs", datasetsDisplay, datasetsDisplay == "—" ? textSecondary : textPrimary, true);
        if (!string.IsNullOrEmpty(clusterPoolRow))
            AddDetailRow("Cluster Train Pool", clusterPoolRow, accentGreen, true);
        if (!string.IsNullOrEmpty(grpoDetail))
            AddDetailRow("GRPO Rewards", grpoDetail, accentGreen, true);
        if (!string.IsNullOrEmpty(dpoDetail))
            AddDetailRow("DPO Preference", dpoDetail, accentCyan, true);
        AddDetailRow("Continuous Mode", contModeStr, ts.ContinuousEnabled ? accentGreen : (ts.StopRequested ? accentAmber : textSecondary), true);
        AddDetailRow("Schedule Window", schedSummary, currentSched.Enabled ? accentGreen : textSecondary, true);
        AddDetailRow("Base Model", baseModel, baseModel == "—" ? textSecondary : textPrimary, true);
        AddDetailRow("LoRA Config", loraCfg, loraCfg == "—" ? textSecondary : textPrimary, true);
        AddDetailRow("Streaming & Test", ts.TestRows > 0 ? $"{datasetStr} • {ts.TestRows} frozen test" : datasetStr, datasetStr == "—" && ts.TestRows == 0 ? textSecondary : textPrimary, true);
        AddDetailRow("Testing Loss", testLossDetail, effDetailTestLoss.HasValue ? accentCyan : textSecondary, true);
        AddDetailRow("Fresh Unseen (32)", freshDetail, freshBrush, true);
        AddDetailRow("Test Categories", catDetail, catBrush, true);
        AddDetailRow("Blind Audit (128)", auditDetail, auditBrush, true);
        AddDetailRow("Fit Verdict", fitSummary, ts.Fit != null ? (Brush)FindResource(ts.Fit.State.ToLowerInvariant() switch { "healthy" => "FitHealthy", "overfitting" => "FitOverfit", "underfitting" => "FitUnderfit", "plateau" => "FitPlateau", _ => "FitWarming" }) : textSecondary, true);
        AddDetailRow("Auto-Controller", ctrlSummary, ctrlSummary == "—" ? textSecondary : textPrimary, true);
        AddDetailRow("Training Batches", batchesDetail, ts.GlobalStep > 0 ? accentCyan : textSecondary, true);
        AddDetailRow("Current Version", syncDetail, activeVer == "base" ? accentBlue : accentGreen, true);
        AddDetailRow("Latest Version", candidateVer == "—" ? activeVer : $"{candidateVer}{(string.Equals(candidateVer, activeVer, StringComparison.OrdinalIgnoreCase) ? " (live)" : " (candidate)")}", candidateVer == "—" ? textSecondary : accentPurple, true);
        AddDetailRow("Storage & Ollama", storageDetail, accentBlue, true);
        AddDetailRow("Intelligence (AA)", intelDisplay, intelBrush, true);
        AddDetailRow("AA Pillars (25% ea)", intelPillars, intelPillars == "—" ? textSecondary : textPrimary, true);
        AddDetailRow("Probe Score", scoreDisplay, scoreBrush, true);
        if (ts.AaProbeDelta != null)
        {
            var ad = ts.AaProbeDelta;
            string aaDeltaStr = $"+{ad.Wins}/-{ad.Losses}/={ad.Ties} (raw Δ {ad.RawDelta:+0.000;-0.000})";
            AddDetailRow("AA Probe Delta", aaDeltaStr, ad.RawDelta >= 0 ? accentGreen : accentAmber, true);
        }
        if (ts.ConsecutiveRejections > 0 || string.Equals(ts.LoopHealth, "paused_rejections", StringComparison.OrdinalIgnoreCase))
        {
            string streakStr = $"{ts.ConsecutiveRejections}/{Math.Max(1, ts.MaxConsecutiveRejections)} ({(string.IsNullOrWhiteSpace(ts.LoopHealth) ? "rejection_streak" : ts.LoopHealth)})";
            AddDetailRow("Rejection Streak", streakStr, accentAmber, true);
        }
        if (ts.DiskWarnings != null && ts.DiskWarnings.Count > 0)
        {
            AddDetailRow("Disk Warning", string.Join(" | ", ts.DiskWarnings), accentAmber, true);
        }
        AddDetailRow("Last Result", lastResult, resultBrush, false);
    }

    private void AddDetailRow(string label, string value, Brush valueBrush, bool showDivider)
    {
        var rowGrid = new Grid();
        rowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        rowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

        var keyTb = LocalChartRenderer.CreateSelectableBox(this, label, (Brush)FindResource("TextSecondary"), 11.5, margin: new Thickness(0, 0, 10, 0));
        Grid.SetColumn(keyTb, 0);

        var valTb = LocalChartRenderer.CreateSelectableBox(this, value, valueBrush, 11.5, fontFamily: (FontFamily)FindResource("UiFontFamily"), hAlign: HorizontalAlignment.Right, tooltip: value);
        Grid.SetColumn(valTb, 1);

        rowGrid.Children.Add(keyTb);
        rowGrid.Children.Add(valTb);

        RunDetailsPanel.Children.Add(new Border
        {
            BorderBrush = showDivider ? (Brush)FindResource("BorderHairline") : Brushes.Transparent,
            BorderThickness = showDivider ? new Thickness(0, 0, 0, 1) : new Thickness(0),
            Padding = new Thickness(0, 5, 0, 5),
            Child = rowGrid
        });
    }

    private void RenderTrainingLogs(TrainingStatus ts)
    {
        var lines = ts.LogTail ?? new List<string>();
        string updatedHint = "";
        if (!string.IsNullOrWhiteSpace(ts.UpdatedUtc) &&
            DateTimeOffset.TryParse(ts.UpdatedUtc, CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal, out var dto))
            updatedHint = $" • {dto.ToLocalTime():HH:mm:ss}";
        TrainLogMetaText.Text = $"{lines.Count} line{(lines.Count == 1 ? "" : "s")}{updatedHint}";

        string fingerprint = string.Join("\n", lines);
        if (fingerprint == _lastLogFingerprint && TrainLogBox.Document.Blocks.Count > 0) return;
        _lastLogFingerprint = fingerprint;

        bool stickToBottom = TrainLogBox.ExtentHeight <= TrainLogBox.ViewportHeight + 1
            || (TrainLogBox.ExtentHeight - TrainLogBox.ViewportHeight - TrainLogBox.VerticalOffset) < 28;

        var doc = new FlowDocument { PagePadding = new Thickness(2), FontFamily = new FontFamily("Cascadia Mono, Consolas"), FontSize = 11.5 };
        if (lines.Count == 0)
        {
            doc.Blocks.Add(new Paragraph(new Run("No training logs yet. Start a run to stream live output.") { Foreground = (Brush)FindResource("TextSecondary") }) { Margin = new Thickness(0) });
            TrainLogBox.Document = doc;
            return;
        }

        var textPrimary = (Brush)FindResource("TextPrimary");
        var accentRed = (Brush)FindResource("SignalDanger");
        var accentBlue = (Brush)FindResource("AccentPrimary");
        var accentGreen = (Brush)FindResource("SignalLocal");

        foreach (var rawLine in lines)
        {
            var line = rawLine ?? "";
            Brush lineBrush = ClassifyLogLineBrush(line, accentRed, accentGreen, accentBlue, textPrimary);
            doc.Blocks.Add(new Paragraph(new Run(line) { Foreground = lineBrush }) { Margin = new Thickness(0, 0, 0, 2), LineHeight = 16 });
        }

        TrainLogBox.Document = doc;
        if (stickToBottom) TrainLogBox.ScrollToEnd();
    }

    private static Brush ClassifyLogLineBrush(string line, Brush red, Brush green, Brush blue, Brush fallback)
    {
        if (line.Contains("ERROR", StringComparison.Ordinal) || line.Contains("FAIL", StringComparison.Ordinal) ||
            line.Contains("Traceback", StringComparison.OrdinalIgnoreCase) || line.Contains("error:", StringComparison.OrdinalIgnoreCase))
            return red;
        if (line.Contains("loss=", StringComparison.OrdinalIgnoreCase) || line.Contains("reward=", StringComparison.OrdinalIgnoreCase) ||
            line.Contains("Promoted", StringComparison.OrdinalIgnoreCase) || line.Contains("Saved", StringComparison.OrdinalIgnoreCase) ||
            line.Contains("completed", StringComparison.OrdinalIgnoreCase))
            return green;
        if (line.Contains("[prepare_dataset]", StringComparison.OrdinalIgnoreCase) || line.Contains("[train_lora]", StringComparison.OrdinalIgnoreCase) ||
            line.Contains("[grpo]", StringComparison.OrdinalIgnoreCase) || line.Contains("[dpo]", StringComparison.OrdinalIgnoreCase) ||
            line.Contains("[export_adapter]", StringComparison.OrdinalIgnoreCase) || line.Contains("[eval_and_promote]", StringComparison.OrdinalIgnoreCase) ||
            line.Contains("Stage", StringComparison.OrdinalIgnoreCase))
            return blue;
        return fallback;
    }

    public static string FormatTrainingStage(string stage, string state) => stage.ToLowerInvariant() switch
    {
        "starting" => "Starting...",
        "init" => "Initializing",
        "freeing_vram" or "free_vram" => "Freeing VRAM",
        "prepare_dataset" or "dataset" => "Preparing Data",
        "downloading_model" or "download_model" => "Downloading Base Model",
        "train_lora" or "training" => "Training Adapter",
        "train_grpo" => "Training GRPO RL",
        "train_dpo" => "Training DPO",
        "export_adapter" or "merge_gguf" or "merge" => "Exporting GGUF",
        "eval_and_promote" or "evaluating" => "Evaluating",
        "finalize" => "Finalizing",
        "" => state == "evaluating" ? "Evaluating" : "Training",
        _ => stage
    };

    private static int ResolveStageIndex(TrainingStatus ts)
    {
        if (ts.StageIndex >= 1 && ts.StageIndex <= 5) return ts.StageIndex;
        return (ts.Stage ?? "").Trim().ToLowerInvariant() switch
        {
            "starting" or "init" or "freeing_vram" or "free_vram" => 1,
            "prepare_dataset" or "dataset" => 2,
            "downloading_model" or "download_model" or "train_lora" or "train_grpo" or "train_dpo" or "training" => 3,
            "export_adapter" or "merge_gguf" or "merge" or "export" => 4,
            "eval_and_promote" or "evaluating" or "finalize" or "promote" => 5,
            _ => 0
        };
    }

    private static string FormatTestingLossCategories(Dictionary<string, TestingLossCategoryModel>? categories)
    {
        if (categories == null || categories.Count == 0) return "—";
        var order = new (string Key, string Label)[]
        {
            ("coding", "Code"),
            ("reasoning", "Reason"),
            ("science", "Sci"),
            ("general", "Gen"),
            ("local_aide", "Local"),
        };
        var parts = new List<string>();
        foreach (var (key, label) in order)
        {
            if (categories.TryGetValue(key, out var st) && st != null && st.Count > 0)
            {
                parts.Add($"{label} {st.MacroLoss:0.00}");
            }
        }
        return parts.Count > 0 ? string.Join(" • ", parts) : "—";
    }

    public void ShowActionError(string message)
    {
        if (!IsInitialized || string.IsNullOrWhiteSpace(message)) return;
        TrainStageDetailText.Text = message;
        if (TryFindResource("SignalDanger") is Brush dangerBrush)
            TrainStageDetailText.Foreground = dangerBrush;
        else if (TryFindResource("SignalError") is Brush errBrush)
            TrainStageDetailText.Foreground = errBrush;

        if (ClusterFaultAlertBanner != null && ClusterFaultAlertText != null)
        {
            ClusterFaultAlertText.Text = $"CLUSTER FAULT: {message.Trim()}";
            ClusterFaultAlertBanner.Visibility = Visibility.Visible;
        }
    }

    private static string FormatLearningRate(double? lr)
    {
        if (!lr.HasValue || lr.Value <= 0) return "—";
        return lr.Value < 0.01 ? lr.Value.ToString("0.0e-0", CultureInfo.InvariantCulture) : lr.Value.ToString("0.####", CultureInfo.InvariantCulture);
    }
}
