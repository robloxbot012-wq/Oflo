using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Threading;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Theming;

namespace LocalAideMonitor.Views.Settings;

public partial class TrainingSettingsPanel : UserControl
{
    private sealed class BaseModelOption
    {
        public string Tag { get; }
        public string Digest { get; }
        public string DisplayLabel { get; }

        public BaseModelOption(string tag, string digest, string displayLabel)
        {
            Tag = tag;
            Digest = digest;
            DisplayLabel = displayLabel;
        }

        public override string ToString() => DisplayLabel;
    }

    private OfloConfigStore? _configStore;
    private TrainingOrchestratorService? _orchestrator;
    private OfloControlClient? _controlClient;
    private readonly DispatcherTimer _statusTimer;

    private TrainingMethod _selectedMethod = TrainingMethod.Sft;
    private List<DatasetPackSelection> _currentDatasets = new(TrainingSelectionConfig.Default.Datasets);
    private bool _autoDatasetPacks;
    private string _autoPackRationale = "";
    private TrainingAdvisorRecommendation? _lastRecommendation;
    private bool _suppressEvents;
    private bool _saveInFlight;
    private bool _hasUnsavedEdits;
    private bool _modelsLoadedOnce;
    private bool _clusterTrainEnabled;
    private ClusterTrainSyncStrategy _clusterSyncStrategy = ClusterTrainSyncStrategy.DiLoCo;
    private int _clusterSyncEverySteps = 8;
    private string _strataOffload = "auto";
    private int _strataVramCacheMb;
    private int _strataRamCacheMb;
    private string _strataNvmeCacheDir = "";
    private bool _strataRoutedExpertLora;
    private List<ClusterPeerDto>? _liveClusterPeers;

    public event Action<OfloConfig>? ConfigUpdated;
    public event Action? OpenFullDashboardRequested;

    private static readonly (string Start, string End, string Label)[] PresetWindows =
    {
        ("08:00", "12:00", "08:00–12:00"),
        ("13:00", "17:00", "13:00–17:00"),
        ("22:00", "06:00", "22:00–06:00"),
        ("00:00", "06:00", "00:00–06:00")
    };

    public TrainingSettingsPanel()
    {
        InitializeComponent();

        PresetsSegmented.SetItems("08:00–12:00", "13:00–17:00", "22:00–06:00", "00:00–06:00");
        TrainingMethodSegmented.SetItems("SFT (rsLoRA)", "RL (GRPO)", "DPO");
        ClusterStrategySegmented.SetItems("DiLoCo Async", "Sync DDP");

        PresetsSegmented.SelectionChanged += idx =>
        {
            if (!IsInitialized || _suppressEvents || idx < 0 || idx >= PresetWindows.Length) return;
            ApplyPresetWindow(PresetWindows[idx].Start, PresetWindows[idx].End);
        };

        TrainingMethodSegmented.SelectionChanged += idx =>
        {
            if (!IsInitialized || _suppressEvents) return;
            var method = idx switch
            {
                1 => TrainingMethod.Grpo,
                2 => TrainingMethod.Dpo,
                _ => TrainingMethod.Sft
            };
            SelectMethod(method);
        };

        ClusterStrategySegmented.SelectionChanged += idx =>
        {
            if (!IsInitialized || _suppressEvents) return;
            _clusterSyncStrategy = idx == 1 ? ClusterTrainSyncStrategy.SyncDdpGloo : ClusterTrainSyncStrategy.DiLoCo;
            PersistClusterTrainingSettingsImmediate();
        };

        _statusTimer = new DispatcherTimer { Interval = TimeSpan.FromSeconds(15) };
        _statusTimer.Tick += (_, _) => UpdateLiveScheduleStatus();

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
            UpdateLiveScheduleStatus();
            UpdateMethodVisuals();
            RefreshAdvisorSummary();
            if (!_statusTimer.IsEnabled)
                _statusTimer.Start();
        };

        Unloaded += (_, _) =>
        {
            StopTimers();
            ThemeManager.Instance.ThemeChanged -= OnThemeChanged;
            var store = ResolveConfigStore();
            if (store != null)
                store.ConfigChanged -= OnOfloConfigChanged;
        };

        UpdateLiveScheduleStatus();
        UpdateMethodVisuals();
        UpdatePackMixDisplay();
        RefreshAdvisorSummary();
    }

    public void Configure(
        OfloConfigStore configStore,
        TrainingOrchestratorService? orchestrator = null,
        OfloControlClient? controlClient = null)
    {
        if (_configStore != null)
            _configStore.ConfigChanged -= OnOfloConfigChanged;

        _configStore = configStore ?? throw new ArgumentNullException(nameof(configStore));
        _orchestrator = orchestrator ?? App.Instance?.TrainingOrchestrator ?? new TrainingOrchestratorService(_configStore);
        _controlClient = controlClient ?? App.Instance?.OfloControlClient;

        _configStore.ConfigChanged += OnOfloConfigChanged;
        RefreshFromConfig();
    }

    public void StopTimers()
    {
        if (_statusTimer.IsEnabled)
            _statusTimer.Stop();
    }

    public void RefreshFromConfig()
    {
        if (!IsInitialized) return;
        var store = ResolveConfigStore();
        var cfg = store?.Load() ?? OfloConfig.Default;
        ApplyConfigToControls(cfg, clearFeedback: true);
        _ = RefreshBaseModelsAsync(forceRefresh: false);
        _ = RefreshLiveClusterPeersAsync(cfg);
        if (IsLoaded && !_statusTimer.IsEnabled)
            _statusTimer.Start();
    }

    /// <summary>
    /// Commits valid pending local-mode edits if the user clicks [ DONE ] on SettingsSheet without
    /// first clicking [ SAVE SCHEDULE ]. Never blocks UI on remote Client-mode HTTP calls.
    /// </summary>
    public void TryCommitPendingLocalChanges()
    {
        if (!IsInitialized || !_hasUnsavedEdits || _saveInFlight) return;
        var store = ResolveConfigStore();
        if (store == null) return;

        var currentCfg = store.Load();
        bool isPairedRemote = OfloConfigStore.UsesRemoteServerEngine(currentCfg)
            && OfloConfigStore.ResolveEngineTargetMode(currentCfg) == EngineTargetMode.ClientPaired;

        var sched = BuildCurrentScheduleConfig();
        if (!ValidateSchedule(sched, out _))
            return;

        var selection = BuildCurrentSelection(currentCfg);
        if (!TrainingOrchestratorService.TryValidateSelection(selection, out _))
            return;

        var orch = ResolveOrchestrator();
        TrainingSelectionConfig finalSelection;
        if (orch != null)
        {
            var preNorm = orch.NormalizeSelection(selection, currentCfg, advisorSnapshot: null);
            var rec = orch.ComputeRecommendation(configOverride: currentCfg, datasetsOverride: preNorm.Datasets);
            finalSelection = preNorm with { LastAdvisorSnapshot = rec };
        }
        else
        {
            finalSelection = selection with { LastAdvisorSnapshot = _lastRecommendation };
        }

        var candidate = BuildCandidateConfig(currentCfg, finalSelection);
        if (OfloConfigCanonicalizer.HasSemanticChanges(currentCfg, candidate))
        {
            OfloConfig savedCfg;
            bool changed;
            _suppressConfigEcho = true;
            try
            {
                (savedCfg, changed) = store.SaveConfig(candidate, projectCompatFiles: true);
            }
            finally
            {
                _suppressConfigEcho = false;
            }
            _hasUnsavedEdits = false;
            if (changed)
                ConfigUpdated?.Invoke(savedCfg);
            if (isPairedRemote)
            {
                _ = Task.Run(async () =>
                {
                    OfloControlClient? owned = null;
                    try
                    {
                        var client = ResolveControlClient() ?? (owned = new OfloControlClient(store));
                        await client.ApplyTrainingConfigAsync(finalSelection, ct: CancellationToken.None).ConfigureAwait(false);
                    }
                    catch { }
                    finally { owned?.Dispose(); }
                });
            }
        }
        else
        {
            _hasUnsavedEdits = false;
        }
    }

    private OfloConfigStore? ResolveConfigStore() => _configStore ?? App.Instance?.OfloConfigStore;
    private TrainingOrchestratorService? ResolveOrchestrator() => _orchestrator ?? App.Instance?.TrainingOrchestrator;
    private OfloControlClient? ResolveControlClient() => _controlClient ?? App.Instance?.OfloControlClient;

    private void OnThemeChanged(AppAppearance _)
    {
        if (!IsInitialized) return;
        var cfg = ResolveConfigStore()?.Load() ?? OfloConfig.Default;
        UpdateTargetBadge(cfg);
        UpdateLiveScheduleStatus();
        UpdateMethodVisuals();
        UpdateClusterTrainingVisuals(cfg);
        RefreshAdvisorSummary();
    }

    private bool _suppressConfigEcho;

    private void OnOfloConfigChanged(OfloConfig updated)
    {
        if (_suppressConfigEcho) return;
        if (!Dispatcher.CheckAccess())
        {
            Dispatcher.BeginInvoke(new Action(() =>
            {
                if (!_suppressConfigEcho) ApplyConfigToControls(updated, clearFeedback: false);
            }));
            return;
        }
        ApplyConfigToControls(updated, clearFeedback: false);
    }

    private void ApplyConfigToControls(OfloConfig cfg, bool clearFeedback)
    {
        if (!IsInitialized) return;

        _suppressEvents = true;
        try
        {
            var tr = cfg.Training ?? TrainingSelectionConfig.Default;
            var sched = tr.EffectiveSchedule;

            ScheduleEnableToggle.IsChecked = sched.Enabled;
            ScheduleEnableToggle.Content = sched.Enabled
                ? "Auto-Train on Schedule: On"
                : "Auto-Train on Schedule: Off";

            if (!string.Equals(StartTimeBox.Text, sched.StartTimeLocal, StringComparison.Ordinal))
                StartTimeBox.Text = sched.StartTimeLocal;
            if (!string.Equals(EndTimeBox.Text, sched.EndTimeLocal, StringComparison.Ordinal))
                EndTimeBox.Text = sched.EndTimeLocal;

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

            PauseOnActiveQueryBox.IsChecked = sched.PauseOnActiveQuery;

            _selectedMethod = tr.Method;
            _currentDatasets = (tr.Datasets != null && tr.Datasets.Count > 0)
                ? new List<DatasetPackSelection>(tr.Datasets)
                : new List<DatasetPackSelection>(TrainingSelectionConfig.Default.Datasets);

            _autoDatasetPacks = tr.AutoDatasetPacks;
            _autoPackRationale = tr.AutoPackRationale ?? "";
            AutoPacksToggle.IsChecked = _autoDatasetPacks;
            AutoPacksToggle.Content = _autoDatasetPacks ? "Auto Dataset Packs: On" : "Auto Dataset Packs: Off";

            if (_autoDatasetPacks && string.IsNullOrWhiteSpace(_autoPackRationale))
            {
                var orch = ResolveOrchestrator();
                var autoRes = orch != null
                    ? orch.ResolveAutoPacks()
                    : AutoDatasetPackResolver.ResolveAutoPacks(null, null, 0);
                _autoPackRationale = autoRes.Rationale;
            }

            string modelTag = !string.IsNullOrWhiteSpace(tr.BaseModelTag)
                ? tr.BaseModelTag
                : (!string.IsNullOrWhiteSpace(cfg.ActiveModel.Tag) ? cfg.ActiveModel.Tag : "");
            SyncBaseModelComboSelection(modelTag, tr.BaseModelDigest ?? cfg.ActiveModel.Digest ?? "");
            if (!_modelsLoadedOnce)
                _ = RefreshBaseModelsAsync(forceRefresh: false);

            var clusterCfg = cfg.Cluster ?? ClusterConfigDto.Default;
            var clusterTrain = clusterCfg.Training ?? ClusterTrainingConfigDto.Default;
            _clusterTrainEnabled = clusterTrain.Enabled;
            _clusterSyncStrategy = clusterTrain.SyncStrategy;
            _clusterSyncEverySteps = Math.Clamp(clusterTrain.SyncEverySteps > 0 ? clusterTrain.SyncEverySteps : 8, 1, 256);
            SelectSyncCadenceInCombo(_clusterSyncEverySteps);
            ApplyStrataTrainingFieldsToUi(clusterTrain);

            _hasUnsavedEdits = false;
            if (clearFeedback && ScheduleSaveFeedbackText != null)
                ScheduleSaveFeedbackText.Text = "";
        }
        finally
        {
            _suppressEvents = false;
        }

        UpdateTargetBadge(cfg);
        UpdateLiveScheduleStatus();
        UpdateMethodVisuals();
        UpdatePackMixDisplay();
        UpdateClusterTrainingVisuals(cfg);
        RefreshAdvisorSummary();
    }

    private OfloConfig BuildCandidateConfig(OfloConfig currentCfg, TrainingSelectionConfig finalSelection)
    {
        var curCluster = currentCfg.Cluster ?? ClusterConfigDto.Default;
        var curClusterTrain = curCluster.Training ?? ClusterTrainingConfigDto.Default;
        var nextClusterTrain = curClusterTrain with
        {
            Enabled = _clusterTrainEnabled,
            SyncStrategy = _clusterSyncStrategy,
            SyncEverySteps = Math.Clamp(_clusterSyncEverySteps > 0 ? _clusterSyncEverySteps : 8, 1, 256),
            IncludeContributingHost = curCluster.ContributeHostHardware,
            StrataOffload = _strataOffload,
            StrataVramCacheMb = Math.Max(0, _strataVramCacheMb),
            StrataRamCacheMb = Math.Max(0, _strataRamCacheMb),
            StrataNvmeCacheDir = _strataNvmeCacheDir.Trim(),
            RoutedExpertLora = _strataRoutedExpertLora
        };
        return currentCfg with
        {
            Training = finalSelection,
            Cluster = curCluster with { Training = nextClusterTrain }
        };
    }

    private void SelectSyncCadenceInCombo(int steps)
    {
        if (ClusterSyncCadenceCombo == null) return;
        string target = steps.ToString(CultureInfo.InvariantCulture);
        for (int i = 0; i < ClusterSyncCadenceCombo.Items.Count; i++)
        {
            if (ClusterSyncCadenceCombo.Items[i] is ComboBoxItem item
                && string.Equals(item.Tag?.ToString(), target, StringComparison.OrdinalIgnoreCase))
            {
                ClusterSyncCadenceCombo.SelectedIndex = i;
                return;
            }
        }
        if (ClusterSyncCadenceCombo.Items.Count > 0)
            ClusterSyncCadenceCombo.SelectedIndex = 0;
    }

    private async Task RefreshLiveClusterPeersAsync(OfloConfig cfg)
    {
        if (cfg.Role != OfloRole.Cluster && !cfg.Cluster.Enabled) return;
        var store = ResolveConfigStore();
        if (store == null) return;
        OfloControlClient? owned = null;
        try
        {
            var client = ResolveControlClient() ?? (owned = new OfloControlClient(store));
            var res = await client.GetClusterStatusAsync(ct: CancellationToken.None);
            if (res.Ok && res.Data?.Peers != null)
            {
                _liveClusterPeers = res.Data.Peers;
                if (IsInitialized)
                {
                    await Dispatcher.InvokeAsync(() =>
                    {
                        var latest = ResolveConfigStore()?.Load() ?? cfg;
                        UpdateClusterTrainingVisuals(latest);
                    });
                }
            }
        }
        catch { }
        finally
        {
            owned?.Dispose();
        }
    }

    private void ClusterTrainingEnableToggle_Click(object sender, RoutedEventArgs e)
    {
        if (!IsInitialized || _suppressEvents || ClusterTrainingEnableToggle == null) return;
        _clusterTrainEnabled = ClusterTrainingEnableToggle.IsChecked == true;
        PersistClusterTrainingSettingsImmediate();
    }

    private void ClusterSyncCadenceCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!IsInitialized || _suppressEvents || ClusterSyncCadenceCombo == null) return;
        if (ClusterSyncCadenceCombo.SelectedItem is ComboBoxItem item
            && int.TryParse(item.Tag?.ToString(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int steps)
            && steps > 0)
        {
            _clusterSyncEverySteps = steps;
            PersistClusterTrainingSettingsImmediate();
        }
    }

    private void ApplyStrataTrainingFieldsToUi(ClusterTrainingConfigDto trainCfg)
    {
        _strataOffload = ClusterTrainingConfigDto.NormalizeStrataOffload(trainCfg.StrataOffload);
        _strataVramCacheMb = Math.Max(0, trainCfg.StrataVramCacheMb);
        _strataRamCacheMb = Math.Max(0, trainCfg.StrataRamCacheMb);
        _strataNvmeCacheDir = (trainCfg.StrataNvmeCacheDir ?? "").Trim();
        _strataRoutedExpertLora = trainCfg.RoutedExpertLora;

        if (StrataOffloadCombo != null)
        {
            int targetIdx = string.Equals(_strataOffload, "off", StringComparison.OrdinalIgnoreCase) ? 1 : 0;
            if (targetIdx < StrataOffloadCombo.Items.Count)
                StrataOffloadCombo.SelectedIndex = targetIdx;
        }
        if (StrataVramCacheMbBox != null)
            StrataVramCacheMbBox.Text = _strataVramCacheMb.ToString(CultureInfo.InvariantCulture);
        if (StrataRamCacheMbBox != null)
            StrataRamCacheMbBox.Text = _strataRamCacheMb.ToString(CultureInfo.InvariantCulture);
        if (StrataNvmeCacheDirBox != null)
            StrataNvmeCacheDirBox.Text = _strataNvmeCacheDir;
        if (StrataRoutedLoraToggle != null)
            StrataRoutedLoraToggle.IsChecked = _strataRoutedExpertLora;
    }

    private void ReadStrataAdvancedInputs()
    {
        if (StrataVramCacheMbBox != null)
        {
            if (int.TryParse(StrataVramCacheMbBox.Text?.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int vram) && vram >= 0)
                _strataVramCacheMb = vram;
            else
                StrataVramCacheMbBox.Text = _strataVramCacheMb.ToString(CultureInfo.InvariantCulture);
        }
        if (StrataRamCacheMbBox != null)
        {
            if (int.TryParse(StrataRamCacheMbBox.Text?.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int ram) && ram >= 0)
                _strataRamCacheMb = ram;
            else
                StrataRamCacheMbBox.Text = _strataRamCacheMb.ToString(CultureInfo.InvariantCulture);
        }
        if (StrataNvmeCacheDirBox != null)
            _strataNvmeCacheDir = (StrataNvmeCacheDirBox.Text ?? "").Trim();
    }

    private void StrataOffloadCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!IsInitialized || _suppressEvents || StrataOffloadCombo == null) return;
        if (StrataOffloadCombo.SelectedItem is ComboBoxItem item)
        {
            _strataOffload = ClusterTrainingConfigDto.NormalizeStrataOffload(item.Tag?.ToString());
            PersistClusterTrainingSettingsImmediate();
        }
    }

    private void StrataAdvancedField_LostFocus(object sender, RoutedEventArgs e)
    {
        if (!IsInitialized || _suppressEvents) return;
        ReadStrataAdvancedInputs();
        PersistClusterTrainingSettingsImmediate();
    }

    private void StrataRoutedLoraToggle_Click(object sender, RoutedEventArgs e)
    {
        if (!IsInitialized || _suppressEvents || StrataRoutedLoraToggle == null) return;
        _strataRoutedExpertLora = StrataRoutedLoraToggle.IsChecked == true;
        PersistClusterTrainingSettingsImmediate();
    }

    private void PersistClusterTrainingSettingsImmediate()
    {
        _ = PersistClusterTrainingSettingsImmediateAsync();
    }

    private async Task PersistClusterTrainingSettingsImmediateAsync()
    {
        var store = ResolveConfigStore();
        var cur = store?.Load() ?? OfloConfig.Default;
        var prevTrain = cur.Cluster?.Training ?? ClusterTrainingConfigDto.Default;
        ReadStrataAdvancedInputs();
        var nextTrain = prevTrain with
        {
            Enabled = _clusterTrainEnabled,
            SyncStrategy = _clusterSyncStrategy,
            SyncEverySteps = _clusterSyncEverySteps,
            IncludeContributingHost = cur.Cluster?.ContributeHostHardware ?? true,
            StrataOffload = _strataOffload,
            StrataVramCacheMb = Math.Max(0, _strataVramCacheMb),
            StrataRamCacheMb = Math.Max(0, _strataRamCacheMb),
            StrataNvmeCacheDir = _strataNvmeCacheDir.Trim(),
            RoutedExpertLora = _strataRoutedExpertLora
        };
        var previewCluster = (cur.Cluster ?? ClusterConfigDto.Default) with { Training = nextTrain };
        var previewCfg = cur with { Cluster = previewCluster };
        UpdateClusterTrainingVisuals(previewCfg);

        if (store == null) return;

        bool isPairedRemote = OfloConfigStore.UsesRemoteServerEngine(cur)
            && OfloConfigStore.ResolveEngineTargetMode(cur) == EngineTargetMode.ClientPaired;

        if (isPairedRemote)
        {
            SetFeedback("Syncing cluster training settings to Main Server PC...", "TextSecondary");
            OfloControlClient? owned = null;
            try
            {
                var client = ResolveControlClient() ?? (owned = new OfloControlClient(store));
                var remoteCfg = await client.ApplyClusterTrainingConfigAsync(nextTrain, CancellationToken.None);
                if (remoteCfg == null)
                {
                    RevertClusterTrainingToggle(cur, prevTrain, "ERROR: Main Server PC rejected cluster training update — reverted.");
                    return;
                }

                var merged = OfloConfigStore.MergeRemoteHostConfig(store.Load(), remoteCfg);
                var (saved, _) = store.SaveConfig(merged, projectCompatFiles: true);
                ConfigUpdated?.Invoke(saved);
                _ = App.Instance?.StatsPoller?.PushLocalClusterConfigAsync(saved);

                string stratName = (saved.Cluster?.Training?.SyncStrategy ?? _clusterSyncStrategy).ToDisplayLabel();
                int syncSteps = saved.Cluster?.Training?.SyncEverySteps ?? _clusterSyncEverySteps;
                bool effEnabled = saved.Cluster?.Training?.Enabled ?? _clusterTrainEnabled;
                SetFeedback(
                    effEnabled
                        ? $"Cluster multi-GPU training ON ({stratName}, every {syncSteps} steps) · synced to Main Server PC"
                        : "Cluster multi-GPU training OFF (single-GPU local training) · synced to Main Server PC",
                    effEnabled ? "SignalLocal" : "TextSecondary");
            }
            catch (Exception ex)
            {
                RevertClusterTrainingToggle(cur, prevTrain, $"ERROR: Could not sync cluster training to Main Server PC ({ex.Message}) — reverted.");
            }
            finally
            {
                owned?.Dispose();
            }
            return;
        }

        var (localSaved, changed) = store.SaveConfig(previewCfg, projectCompatFiles: true);
        if (changed)
        {
            ConfigUpdated?.Invoke(localSaved);
            _ = App.Instance?.StatsPoller?.PushLocalClusterConfigAsync(localSaved);
            string stratName = _clusterSyncStrategy.ToDisplayLabel();
            SetFeedback(
                _clusterTrainEnabled
                    ? $"Cluster multi-GPU training ON ({stratName}, every {_clusterSyncEverySteps} steps)"
                    : "Cluster multi-GPU training OFF (single-GPU local training)",
                _clusterTrainEnabled ? "SignalLocal" : "TextSecondary");
        }
    }

    private void RevertClusterTrainingToggle(OfloConfig fallbackCfg, ClusterTrainingConfigDto prevTrain, string errorMessage)
    {
        _suppressEvents = true;
        try
        {
            _clusterTrainEnabled = prevTrain.Enabled;
            _clusterSyncStrategy = prevTrain.SyncStrategy;
            _clusterSyncEverySteps = Math.Clamp(prevTrain.SyncEverySteps > 0 ? prevTrain.SyncEverySteps : 8, 1, 256);
            SelectSyncCadenceInCombo(_clusterSyncEverySteps);
            ApplyStrataTrainingFieldsToUi(prevTrain);
        }
        finally
        {
            _suppressEvents = false;
        }
        UpdateClusterTrainingVisuals(fallbackCfg);
        SetFeedback(errorMessage, "SignalDanger");
    }

    private void UpdateClusterTrainingVisuals(OfloConfig cfg)
    {
        if (!IsInitialized || ClusterTrainingEnableToggle == null || ClusterTrainParticipantsHeadline == null)
            return;

        var cluster = cfg.Cluster ?? ClusterConfigDto.Default;
        bool inClusterMode = cfg.Role == OfloRole.Cluster;

        ClusterTrainingEnableToggle.IsEnabled = inClusterMode;
        ClusterTrainingEnableToggle.IsChecked = inClusterMode && _clusterTrainEnabled;
        ClusterTrainingEnableToggle.Content = (inClusterMode && _clusterTrainEnabled)
            ? "Pool Cluster GPUs for Training: On"
            : "Pool Cluster GPUs for Training";

        if (ClusterStrategySegmented != null)
        {
            ClusterStrategySegmented.IsEnabled = inClusterMode;
            if (ClusterSyncCadenceCombo != null)
                ClusterSyncCadenceCombo.IsEnabled = inClusterMode;

            bool prevSup = _suppressEvents;
            _suppressEvents = true;
            ClusterStrategySegmented.SelectIndex(_clusterSyncStrategy == ClusterTrainSyncStrategy.SyncDdpGloo ? 1 : 0, raiseEvent: false);
            _suppressEvents = prevSup;
        }

        if (!inClusterMode)
        {
            if (ClusterTrainPoolBadge != null && ClusterTrainPoolBadgeText != null)
            {
                ClusterTrainPoolBadgeText.Text = "Cluster Mode Required";
                ClusterTrainPoolBadge.Background = TryFindBrush("SurfaceControl", Brushes.Transparent);
                ClusterTrainPoolBadgeText.Foreground = TryFindBrush("TextSecondary", Brushes.Gray);
            }
            ClusterTrainParticipantsHeadline.Text = "Switch to LAN Cluster in Network & Cluster to pool multiple GPUs.";
            ClusterTrainParticipantsDetail.Text = "When Cluster Mode is active, Server GPU + contributing Workstation Host GPU + paired OfloNode GPUs train the single selected model together.";
            if (ClusterTrainExcludedHostNotice != null)
                ClusterTrainExcludedHostNotice.Visibility = Visibility.Collapsed;
            return;
        }

        var localGpu = App.Instance?.StatsPoller?.Latest?.Gpu;
        var evalCfg = cfg with
        {
            Cluster = cluster with
            {
                Training = (cluster.Training ?? ClusterTrainingConfigDto.Default) with
                {
                    Enabled = _clusterTrainEnabled,
                    SyncStrategy = _clusterSyncStrategy,
                    SyncEverySteps = _clusterSyncEverySteps,
                    IncludeContributingHost = cluster.ContributeHostHardware
                }
            }
        };
        var pool = ClusterTrainingParticipantPlanner.EvaluateParticipants(
            evalCfg,
            localGpuName: localGpu?.Available == true ? localGpu.Name : null,
            localVramTotalMb: localGpu?.Available == true ? localGpu.VramTotalMb : 0,
            livePeers: _liveClusterPeers);

        int activeCount = pool.IncludedParticipants.Count;
        double totalVramGb = pool.CombinedVramMb / 1024.0;
        string stratLabel = _clusterSyncStrategy == ClusterTrainSyncStrategy.SyncDdpGloo ? "Sync DDP (Gloo)" : "DiLoCo";

        if (ClusterTrainPoolBadge != null && ClusterTrainPoolBadgeText != null)
        {
            ClusterTrainPoolBadgeText.Text = _clusterTrainEnabled
                ? $"{activeCount} GPU{(activeCount == 1 ? "" : "S")} · {totalVramGb:0.#} GB · {stratLabel.ToUpperInvariant()}"
                : "POOL OFF";
            ClusterTrainPoolBadge.Background = TryFindBrush(_clusterTrainEnabled ? "TintLocalBg" : "SurfaceControl", Brushes.Transparent);
            ClusterTrainPoolBadge.BorderBrush = TryFindBrush(_clusterTrainEnabled ? "SignalLocal" : "BorderHairline", Brushes.DimGray);
            ClusterTrainPoolBadgeText.Foreground = TryFindBrush(_clusterTrainEnabled ? "SignalLocal" : "TextSecondary", Brushes.Gray);
        }

        string gpuListText = activeCount > 0
            ? string.Join(" + ", pool.IncludedParticipants.Select(p =>
            {
                string roleTag = p.NodeMode.Equals("server", StringComparison.OrdinalIgnoreCase)
                    ? "Server"
                    : (p.NodeMode.Equals("host", StringComparison.OrdinalIgnoreCase) ? "Host" : "OfloNode");
                string vramTag = p.VramTotalMb > 0 ? $" {p.VramTotalMb / 1024.0:0.#}GB" : "";
                return $"{roleTag}: {p.HostName} ({p.GpuName}{vramTag}, {p.ShardPct:0.#}%)";
            }))
            : "No active contributing GPUs detected.";

        ClusterTrainParticipantsHeadline.Text = _clusterTrainEnabled
            ? $"ACTIVE TRAINING POOL ({activeCount} GPU{(activeCount == 1 ? "" : "s")} · {totalVramGb:0.#} GB VRAM) · {stratLabel} / {_clusterSyncEverySteps} steps"
            : $"CLUSTER POOL READY ({activeCount} GPU{(activeCount == 1 ? "" : "s")}) — Toggle ON above to train with pooled GPUs";
        ClusterTrainParticipantsDetail.Text = gpuListText;

        if (ClusterTrainExcludedHostNotice != null)
        {
            if (pool.ExcludedParticipants.Count > 0)
            {
                string exclText = string.Join("; ", pool.ExcludedParticipants.Select(e =>
                    $"{e.HostName} [HOST EXCLUDED — {e.ExcludeReason ?? "Contribute Host GPU & RAM is OFF in Cluster Settings"}]"));
                ClusterTrainExcludedHostNotice.Text = $"EXCLUDED: {exclText}";
                ClusterTrainExcludedHostNotice.Visibility = Visibility.Visible;
            }
            else if (OfloConfigStore.IsClusterConsumerHost(cfg) && !cluster.ContributeHostHardware)
            {
                ClusterTrainExcludedHostNotice.Text = "EXCLUDED: This Workstation Host GPU is excluded because 'Contribute this PC's GPU & RAM to Cluster' is OFF in CLUSTER settings.";
                ClusterTrainExcludedHostNotice.Visibility = Visibility.Visible;
            }
            else
            {
                ClusterTrainExcludedHostNotice.Text = "";
                ClusterTrainExcludedHostNotice.Visibility = Visibility.Collapsed;
            }
        }
    }

    private void UpdateTargetBadge(OfloConfig cfg)
    {
        if (!IsInitialized || ScheduleTargetBadge == null || ScheduleTargetBadgeText == null) return;

        ScheduleTargetBadge.Background = Brushes.Transparent;
        ScheduleTargetBadge.BorderBrush = Brushes.Transparent;
        ScheduleTargetBadge.BorderThickness = new Thickness(0);

        var mode = OfloConfigStore.ResolveEngineTargetMode(cfg);
        if (OfloConfigStore.IsClusterConsumerHost(cfg))
        {
            if (mode == EngineTargetMode.ClientPaired && cfg.LanHost != null)
            {
                ScheduleTargetBadgeText.Text = $"Server PC ({cfg.LanHost.Ip})";
                ScheduleTargetBadgeText.Foreground = TryFindBrush("SignalLocal", Brushes.LightGreen);
            }
            else
            {
                ScheduleTargetBadgeText.Text = "Cluster Host · Unpaired";
                ScheduleTargetBadgeText.Foreground = TryFindBrush("SignalWarning", Brushes.Orange);
            }
        }
        else if (mode == EngineTargetMode.ClientPaired && cfg.LanHost != null)
        {
            ScheduleTargetBadgeText.Text = $"Paired Server ({cfg.LanHost.Ip})";
            ScheduleTargetBadgeText.Foreground = TryFindBrush("SignalLocal", Brushes.LightGreen);
        }
        else if (mode == EngineTargetMode.ClientUnpaired)
        {
            ScheduleTargetBadgeText.Text = "Client · Unpaired";
            ScheduleTargetBadgeText.Foreground = TryFindBrush("SignalWarning", Brushes.Orange);
        }
        else if (OfloConfigStore.IsClusterServer(cfg))
        {
            ScheduleTargetBadgeText.Text = "Cluster Server · Multi-GPU";
            ScheduleTargetBadgeText.Foreground = TryFindBrush("SignalLocal", Brushes.LightGreen);
        }
        else if (cfg.Role == OfloRole.Host)
        {
            ScheduleTargetBadgeText.Text = "GPU Server · Local";
            ScheduleTargetBadgeText.Foreground = TryFindBrush("SignalLocal", Brushes.LightGreen);
        }
        else
        {
            ScheduleTargetBadgeText.Text = "This PC";
            ScheduleTargetBadgeText.Foreground = TryFindBrush("TextSecondary", Brushes.Gray);
        }
    }

    // ── Schedule Event Handlers (all strictly guarded against InitializeComponent) ──

    private void ScheduleEnableToggle_Click(object sender, RoutedEventArgs e)
    {
        if (!IsInitialized || _suppressEvents) return;
        bool on = ScheduleEnableToggle.IsChecked == true;
        ScheduleEnableToggle.Content = on
            ? "Auto-Train on Schedule: On"
            : "Auto-Train on Schedule: Off";
        MarkDirtyAndRefresh();
    }

    private void ScheduleTime_TextChanged(object sender, TextChangedEventArgs e)
    {
        if (!IsInitialized || _suppressEvents) return;
        MarkDirtyAndRefresh();
    }

    private void ApplyPresetWindow(string start, string end)
    {
        _suppressEvents = true;
        try
        {
            StartTimeBox.Text = start;
            EndTimeBox.Text = end;
            ScheduleEnableToggle.IsChecked = true;
            ScheduleEnableToggle.Content = "Auto-Train on Schedule: On";

            if (CollectCheckedDays().Count == 0)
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
            _suppressEvents = false;
        }

        MarkDirtyAndRefresh();
    }

    private void DayChip_Click(object sender, RoutedEventArgs e)
    {
        if (!IsInitialized || _suppressEvents) return;
        MarkDirtyAndRefresh();
    }

    private void PauseOnActiveQueryBox_Click(object sender, RoutedEventArgs e)
    {
        if (!IsInitialized || _suppressEvents) return;
        MarkDirtyAndRefresh();
    }

    private void MarkDirtyAndRefresh()
    {
        _hasUnsavedEdits = true;
        UpdateLiveScheduleStatus();
        SetFeedback("Unsaved changes — click Save Schedule to apply.", "SignalWarning");
    }

    // ── Method & Auto-Pack Event Handlers ────────────────────────────────────

    private void SelectMethod(TrainingMethod method)
    {
        _selectedMethod = method;
        _hasUnsavedEdits = true;
        UpdateMethodVisuals();
        RefreshAdvisorSummary();
        SetFeedback("Unsaved training method change — click Save Method to persist.", "SignalWarning");
    }

    private void AutoPacksToggle_Click(object sender, RoutedEventArgs e)
    {
        if (!IsInitialized || _suppressEvents) return;
        bool enableAuto = AutoPacksToggle.IsChecked == true;
        _autoDatasetPacks = enableAuto;
        AutoPacksToggle.Content = enableAuto ? "Auto Dataset Packs: On" : "Auto Dataset Packs";

        if (enableAuto)
        {
            var orch = ResolveOrchestrator();
            var resolved = orch != null
                ? orch.ResolveAutoPacks()
                : AutoDatasetPackResolver.ResolveAutoPacks(null, null, 0);
            _currentDatasets = resolved.Packs.ToList();
            _autoPackRationale = resolved.Rationale;
        }
        else
        {
            _autoPackRationale = "";
        }

        _hasUnsavedEdits = true;
        UpdatePackMixDisplay();
        RefreshAdvisorSummary();
        SetFeedback("Unsaved dataset pack change — click Save Method to persist.", "SignalWarning");
    }

    private void OpenDashboardBtn_Click(object sender, RoutedEventArgs e)
    {
        if (!IsInitialized || _suppressEvents) return;
        TryCommitPendingLocalChanges();
        OpenFullDashboardRequested?.Invoke();
    }

    private async void SaveScheduleBtn_Click(object sender, RoutedEventArgs e)
    {
        if (!IsInitialized || _suppressEvents) return;
        await SaveTrainingAsync(labelKind: "schedule");
    }

    private async void SaveMethodBtn_Click(object sender, RoutedEventArgs e)
    {
        if (!IsInitialized || _suppressEvents) return;
        await SaveTrainingAsync(labelKind: "config");
    }

    // ── Schedule & Config Persistence (Idempotent, Zero config vN strings) ──

    private async Task SaveTrainingAsync(string labelKind)
    {
        if (_saveInFlight) return;

        var sched = BuildCurrentScheduleConfig();
        if (!ValidateSchedule(sched, out string schedErr))
        {
            SetFeedback(schedErr, "SignalDanger");
            return;
        }

        var cfgStore = ResolveConfigStore();
        if (cfgStore == null)
        {
            SetFeedback("Training schedule preview updated (config store not attached).", "TextSecondary");
            return;
        }

        var currentCfg = cfgStore.Load();
        var selection = BuildCurrentSelection(currentCfg);
        if (!TrainingOrchestratorService.TryValidateSelection(selection, out string valErr))
        {
            SetFeedback(valErr, "SignalDanger");
            return;
        }

        string noun = labelKind == "schedule" ? "training schedule" : "training config";
        string nounTitle = labelKind == "schedule" ? "Training schedule" : "Training config";

        _saveInFlight = true;
        SaveScheduleBtn.IsEnabled = false;
        SaveMethodBtn.IsEnabled = false;
        try
        {
            var orch = ResolveOrchestrator();
            TrainingSelectionConfig finalSelection;
            if (orch != null)
            {
                var preNorm = orch.NormalizeSelection(selection, currentCfg, advisorSnapshot: null);
                var rec = orch.ComputeRecommendation(configOverride: currentCfg, datasetsOverride: preNorm.Datasets);
                finalSelection = preNorm with { LastAdvisorSnapshot = rec };
            }
            else
            {
                finalSelection = selection with { LastAdvisorSnapshot = _lastRecommendation };
            }

            var candidate = BuildCandidateConfig(currentCfg, finalSelection);
            bool hasSemanticChange = OfloConfigCanonicalizer.HasSemanticChanges(currentCfg, candidate);

            if (!hasSemanticChange)
            {
                var (unchangedCfg, changedCheck) = cfgStore.SaveConfig(candidate, projectCompatFiles: true);
                _hasUnsavedEdits = false;
                SetFeedback(
                    changedCheck ? $"{nounTitle} saved" : $"No changes — {noun} unchanged",
                    changedCheck ? "SignalLocal" : "TextSecondary");
                if (changedCheck)
                    ConfigUpdated?.Invoke(unchangedCfg);
                UpdateLiveScheduleStatus();
                RefreshAdvisorSummary();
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
                    var client = ResolveControlClient();
                    if (client != null)
                    {
                        var res = await client.ApplyTrainingConfigAsync(finalSelection, ct: CancellationToken.None);
                        remoteOk = res.Ok && (res.Data?.Ok ?? true);
                        remoteMsg = res.Data?.Message ?? res.Error;
                    }
                }

                string remoteTargetName = OfloConfigStore.IsClusterConsumerHost(currentCfg) ? "Main Server PC" : "GPU Server";
                if (!remoteOk)
                {
                    SetFeedback(
                        string.IsNullOrWhiteSpace(remoteMsg)
                            ? $"ERROR: {remoteTargetName} rejected training schedule update."
                            : $"ERROR: {remoteMsg}",
                        "SignalDanger");
                    return;
                }

                var (mirroredCfg, changed) = cfgStore.SaveConfig(candidate, projectCompatFiles: true);
                _hasUnsavedEdits = false;
                SetFeedback(
                    changed ? $"{nounTitle} saved & synced to {remoteTargetName}" : $"No changes — {noun} unchanged",
                    changed ? "SignalLocal" : "TextSecondary");
                if (changed)
                    ConfigUpdated?.Invoke(mirroredCfg);
            }
            else
            {
                var (savedCfg, changed) = cfgStore.SaveConfig(candidate, projectCompatFiles: true);
                _hasUnsavedEdits = false;
                if (!changed)
                {
                    SetFeedback($"No changes — {noun} unchanged", "TextSecondary");
                }
                else
                {
                    string msg = OfloConfigStore.UsesRemoteServerEngine(currentCfg)
                        ? $"{nounTitle} saved locally (pair {(OfloConfigStore.IsClusterConsumerHost(currentCfg) ? "Main Server PC" : "GPU Server")} to sync)"
                        : $"{nounTitle} saved";
                    SetFeedback(msg, "SignalLocal");
                    ConfigUpdated?.Invoke(savedCfg);
                }
            }

            UpdateLiveScheduleStatus();
            RefreshAdvisorSummary();
        }
        catch (Exception ex)
        {
            SetFeedback($"ERROR: {ex.Message}", "SignalDanger");
        }
        finally
        {
            _saveInFlight = false;
            SaveScheduleBtn.IsEnabled = true;
            SaveMethodBtn.IsEnabled = true;
        }
    }

    private List<string> CollectCheckedDays()
    {
        var days = new List<string>(7);
        if (DayMonChip?.IsChecked == true) days.Add("Mon");
        if (DayTueChip?.IsChecked == true) days.Add("Tue");
        if (DayWedChip?.IsChecked == true) days.Add("Wed");
        if (DayThuChip?.IsChecked == true) days.Add("Thu");
        if (DayFriChip?.IsChecked == true) days.Add("Fri");
        if (DaySatChip?.IsChecked == true) days.Add("Sat");
        if (DaySunChip?.IsChecked == true) days.Add("Sun");
        return days;
    }

    private TrainingScheduleConfig BuildCurrentScheduleConfig()
    {
        return new TrainingScheduleConfig
        {
            Enabled = ScheduleEnableToggle?.IsChecked == true,
            StartTimeLocal = (StartTimeBox?.Text ?? "08:00").Trim(),
            EndTimeLocal = (EndTimeBox?.Text ?? "12:00").Trim(),
            DaysOfWeek = CollectCheckedDays(),
            PauseOnActiveQuery = PauseOnActiveQueryBox?.IsChecked == true
        };
    }

    private static bool ValidateSchedule(TrainingScheduleConfig sched, out string error)
    {
        error = "";
        if (!TrainingScheduleEvaluator.TryParseHhmm(sched.StartTimeLocal, out _, out _)
            || !TrainingScheduleEvaluator.TryParseHhmm(sched.EndTimeLocal, out _, out _))
        {
            error = "Invalid schedule time — enter 24h HH:mm (e.g. 08:00 and 12:00, or 22:00 and 06:00).";
            return false;
        }
        if (sched.Enabled && sched.DaysOfWeek.Count == 0)
        {
            error = "Select at least one weekday (MON–SUN) when Auto-Train on Schedule is ON.";
            return false;
        }
        return true;
    }

    private async Task RefreshBaseModelsAsync(bool forceRefresh)
    {
        var store = ResolveConfigStore();
        if (store == null || BaseModelComboBox == null) return;
        _modelsLoadedOnce = true;

        try
        {
            var cfg = store.Load();
            var targetMode = OfloConfigStore.ResolveEngineTargetMode(cfg);
            var options = new List<BaseModelOption>();

            if (targetMode == EngineTargetMode.ClientPaired)
            {
                OfloControlClient? owned = null;
                try
                {
                    var client = ResolveControlClient() ?? (owned = new OfloControlClient(store));
                    var res = await client.GetModelsAsync(ct: CancellationToken.None);
                    if (res.Ok && res.Data?.Models != null)
                    {
                        foreach (var m in res.Data.Models)
                        {
                            double gb = m.SizeBytes / (1024.0 * 1024.0 * 1024.0);
                            options.Add(new BaseModelOption(m.Tag, m.Digest ?? "", $"{m.Tag} ({gb:0.0} GB)"));
                        }
                    }
                }
                finally
                {
                    owned?.Dispose();
                }
            }
            else if (targetMode == EngineTargetMode.LocalEngine)
            {
                var catalog = new OllamaCatalogService(store);
                long vramMb = App.Instance?.StatsPoller?.Latest?.Gpu?.Available == true
                    ? App.Instance!.StatsPoller!.Latest.Gpu.VramTotalMb : 0;
                var scanned = await Task.Run(() => catalog.ScanInstalledModels(vramMb, forceRefresh: forceRefresh));
                foreach (var m in scanned)
                {
                    double gb = m.SizeBytes / (1024.0 * 1024.0 * 1024.0);
                    options.Add(new BaseModelOption(m.Tag, m.Digest ?? "", $"{m.Tag} ({gb:0.0} GB)"));
                }
            }

            string preferredTag = !string.IsNullOrWhiteSpace(cfg.Training?.BaseModelTag)
                ? cfg.Training!.BaseModelTag
                : (cfg.ActiveModel?.Tag ?? "");
            string preferredDigest = !string.IsNullOrWhiteSpace(cfg.Training?.BaseModelDigest)
                ? cfg.Training!.BaseModelDigest
                : (cfg.ActiveModel?.Digest ?? "");

            if (!string.IsNullOrWhiteSpace(preferredTag)
                && !options.Any(o => o.Tag.Equals(preferredTag, StringComparison.OrdinalIgnoreCase)))
            {
                options.Insert(0, new BaseModelOption(preferredTag, preferredDigest, preferredTag));
            }

            if (options.Count == 0)
            {
                options.Add(new BaseModelOption("", "", "no models detected"));
            }

            _suppressEvents = true;
            try
            {
                BaseModelComboBox.Items.Clear();
                int selIdx = 0;
                for (int i = 0; i < options.Count; i++)
                {
                    BaseModelComboBox.Items.Add(options[i]);
                    if (!string.IsNullOrWhiteSpace(preferredTag)
                        && options[i].Tag.Equals(preferredTag, StringComparison.OrdinalIgnoreCase))
                    {
                        selIdx = i;
                    }
                }
                BaseModelComboBox.SelectedIndex = selIdx;
            }
            finally
            {
                _suppressEvents = false;
            }
        }
        catch { }
    }

    private void SyncBaseModelComboSelection(string tag, string digest)
    {
        if (BaseModelComboBox == null) return;
        string cleanTag = (tag ?? "").Trim();
        bool prevSuppress = _suppressEvents;
        _suppressEvents = true;
        try
        {
            for (int i = 0; i < BaseModelComboBox.Items.Count; i++)
            {
                if (BaseModelComboBox.Items[i] is BaseModelOption opt
                    && opt.Tag.Equals(cleanTag, StringComparison.OrdinalIgnoreCase))
                {
                    if (BaseModelComboBox.SelectedIndex != i)
                        BaseModelComboBox.SelectedIndex = i;
                    return;
                }
            }

            if (!string.IsNullOrWhiteSpace(cleanTag))
            {
                var added = new BaseModelOption(cleanTag, digest ?? "", cleanTag);
                BaseModelComboBox.Items.Insert(0, added);
                BaseModelComboBox.SelectedIndex = 0;
            }
            else if (BaseModelComboBox.Items.Count == 0)
            {
                BaseModelComboBox.Items.Add(new BaseModelOption("", "", "no models detected"));
                BaseModelComboBox.SelectedIndex = 0;
            }
        }
        finally
        {
            _suppressEvents = prevSuppress;
        }
    }

    private async void BaseModelComboBox_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!IsInitialized || _suppressEvents) return;
        if (BaseModelComboBox.SelectedItem is not BaseModelOption opt || string.IsNullOrWhiteSpace(opt.Tag)) return;

        var store = ResolveConfigStore();
        if (store == null) return;

        var currentCfg = store.Load();
        var updatedTraining = (currentCfg.Training ?? TrainingSelectionConfig.Default) with
        {
            BaseModelTag = opt.Tag,
            BaseModelDigest = opt.Digest ?? ""
        };
        var candidate = currentCfg with { Training = updatedTraining };
        var (saved, changed) = store.SaveConfig(candidate, projectCompatFiles: true);
        SetFeedback($"Base model set to {opt.Tag}", "SignalLocal");
        if (changed) ConfigUpdated?.Invoke(saved);
        RefreshAdvisorSummary();

        if (OfloConfigStore.UsesRemoteServerEngine(saved)
            && OfloConfigStore.ResolveEngineTargetMode(saved) == EngineTargetMode.ClientPaired)
        {
            var client = ResolveControlClient();
            if (client != null)
            {
                try
                {
                    var remoteRes = await client.ApplyTrainingConfigAsync(updatedTraining, ct: CancellationToken.None);
                    if (!remoteRes.Ok)
                        SetFeedback($"Saved locally (Server sync failed: {remoteRes.Error})", "SignalWarning");
                }
                catch (Exception ex)
                {
                    SetFeedback($"Saved locally (Server sync error: {ex.Message})", "SignalWarning");
                }
            }
        }
    }

    private TrainingSelectionConfig BuildCurrentSelection(OfloConfig currentCfg)
    {
        var datasets = (_currentDatasets != null && _currentDatasets.Count > 0)
            ? new List<DatasetPackSelection>(_currentDatasets)
            : new List<DatasetPackSelection>(TrainingSelectionConfig.Default.Datasets);

        var selectedOpt = BaseModelComboBox?.SelectedItem as BaseModelOption;
        string baseTag = !string.IsNullOrWhiteSpace(selectedOpt?.Tag)
            ? selectedOpt!.Tag
            : (!string.IsNullOrWhiteSpace(currentCfg.Training?.BaseModelTag)
                ? currentCfg.Training!.BaseModelTag
                : (currentCfg.ActiveModel.Tag ?? ""));
        string baseDigest = !string.IsNullOrWhiteSpace(selectedOpt?.Tag)
            ? (selectedOpt!.Digest ?? "")
            : (!string.IsNullOrWhiteSpace(currentCfg.Training?.BaseModelDigest)
                ? currentCfg.Training!.BaseModelDigest
                : (currentCfg.ActiveModel.Digest ?? ""));

        return new TrainingSelectionConfig(
            Method: _selectedMethod,
            Datasets: datasets,
            BaseModelTag: baseTag,
            BaseModelDigest: baseDigest,
            LastAdvisorSnapshot: _lastRecommendation,
            Schedule: BuildCurrentScheduleConfig(),
            AutoDatasetPacks: _autoDatasetPacks,
            AutoPackRationale: _autoDatasetPacks ? _autoPackRationale : "");
    }

    // ── Live Visual & Status Updates ─────────────────────────────────────────

    private void UpdateLiveScheduleStatus()
    {
        if (!IsInitialized
            || StartTimeBox == null
            || EndTimeBox == null
            || ScheduleEnableToggle == null
            || ScheduleLiveStatusCard == null
            || ScheduleLiveDot == null
            || ScheduleLiveHeadline == null
            || ScheduleLiveDetail == null
            || WindowDurationText == null)
        {
            return;
        }

        var sched = BuildCurrentScheduleConfig();
        bool startValid = TrainingScheduleEvaluator.TryParseHhmm(sched.StartTimeLocal, out int sh, out int sm);
        bool endValid = TrainingScheduleEvaluator.TryParseHhmm(sched.EndTimeLocal, out int eh, out int em);

        StartTimeBox.BorderBrush = TryFindBrush(startValid ? "BorderStrong" : "SignalDanger", Brushes.Gray);
        EndTimeBox.BorderBrush = TryFindBrush(endValid ? "BorderStrong" : "SignalDanger", Brushes.Gray);
        ScheduleEnableToggle.Content = sched.Enabled
            ? "Auto-Train on Schedule: On"
            : "Auto-Train on Schedule: Off";

        string normStart = startValid ? $"{sh:00}:{sm:00}" : sched.StartTimeLocal;
        string normEnd = endValid ? $"{eh:00}:{em:00}" : sched.EndTimeLocal;

        if (startValid && endValid)
        {
            int startMin = sh * 60 + sm;
            int endMin = eh * 60 + em;
            int durMin = startMin == endMin
                ? 24 * 60
                : (startMin < endMin ? (endMin - startMin) : ((24 * 60 - startMin) + endMin));
            int dh = durMin / 60;
            int dm = durMin % 60;
            string spanKind = startMin == endMin ? "24h window" : (startMin < endMin ? "same-day" : "overnight");
            WindowDurationText.Text = $"{dh}h {dm:00}m · {spanKind}";
            WindowDurationText.Foreground = TryFindBrush("TextPrimary", Brushes.White);
        }
        else
        {
            WindowDurationText.Text = "Invalid HH:mm";
            WindowDurationText.Foreground = TryFindBrush("SignalDanger", Brushes.Red);
        }

        UpdatePresetHighlights(normStart, normEnd);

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

        int dayCount = sched.DaysOfWeek.Count;
        string daysShort = $"{dayCount} {(dayCount == 1 ? "day" : "days")}/wk";
        string pauseNote = sched.PauseOnActiveQuery
            ? "Auto-pauses on active harness query"
            : "Runs uninterrupted during window";

        if (!status.Enabled)
        {
            ScheduleLiveStatusCard.Background = TryFindBrush("SurfaceWindow", Brushes.Transparent);
            ScheduleLiveDot.Fill = TryFindBrush("TextTertiary", Brushes.Gray);
            ScheduleLiveHeadline.Foreground = TryFindBrush("TextSecondary", Brushes.Gray);
            ScheduleLiveHeadline.Text = "Schedule Off";
            ScheduleLiveDetail.Text = startValid && endValid
                ? $"Window {normStart}–{normEnd} ({daysShort}) · Enable above to arm automatic runs."
                : "Enable above and enter valid 24h start and end times.";
        }
        else if (!startValid || !endValid)
        {
            ScheduleLiveStatusCard.Background = TryFindBrush("TintDangerBg", Brushes.Transparent);
            ScheduleLiveDot.Fill = TryFindBrush("SignalDanger", Brushes.Red);
            ScheduleLiveHeadline.Foreground = TryFindBrush("SignalDanger", Brushes.Red);
            ScheduleLiveHeadline.Text = "Invalid time format — use 24h HH:mm";
            ScheduleLiveDetail.Text = "Enter valid 24-hour local times (00:00–23:59), e.g. 08:00 to 12:00 or 22:00 to 06:00.";
        }
        else if (status.Active)
        {
            int remH = status.RemainingSeconds / 3600;
            int remM = (status.RemainingSeconds % 3600) / 60;
            ScheduleLiveStatusCard.Background = TryFindBrush("TintLocalBg", Brushes.Transparent);
            ScheduleLiveDot.Fill = TryFindBrush("SignalLocal", Brushes.LightGreen);
            ScheduleLiveHeadline.Foreground = TryFindBrush("SignalLocal", Brushes.LightGreen);
            ScheduleLiveHeadline.Text = $"Active Now · {remH:00}h {remM:00}m remaining";
            ScheduleLiveDetail.Text = $"Window {normStart}–{normEnd} · {daysShort} · {pauseNote}";
        }
        else if (dayCount == 0 || status.NextStartLabel.Contains("No days", StringComparison.OrdinalIgnoreCase))
        {
            ScheduleLiveStatusCard.Background = TryFindBrush("TintWarningBg", Brushes.Transparent);
            ScheduleLiveDot.Fill = TryFindBrush("SignalWarning", Brushes.Orange);
            ScheduleLiveHeadline.Foreground = TryFindBrush("SignalWarning", Brushes.Orange);
            ScheduleLiveHeadline.Text = "No Weekdays Selected";
            ScheduleLiveDetail.Text = "Select at least one weekday above to schedule runs.";
        }
        else
        {
            string rawNext = status.NextStartLabel ?? "";
            string core = rawNext.StartsWith("Next:", StringComparison.OrdinalIgnoreCase)
                ? rawNext.Substring(5).Trim()
                : rawNext.Trim();
            int parenIdx = core.IndexOf(" (", StringComparison.Ordinal);
            string whenPart = parenIdx > 0 ? core.Substring(0, parenIdx).Trim() : core;

            ScheduleLiveStatusCard.Background = TryFindBrush("SurfaceWindow", Brushes.Transparent);
            ScheduleLiveDot.Fill = TryFindBrush("SignalLocal", Brushes.LightGreen);
            ScheduleLiveHeadline.Foreground = TryFindBrush("TextPrimary", Brushes.White);
            ScheduleLiveHeadline.Text = $"Next Run · {whenPart} ({normStart}–{normEnd} · {daysShort})";
            ScheduleLiveDetail.Text = $"{status.NextStartLabel} · {pauseNote}";
        }
    }

    private void UpdatePresetHighlights(string normStart, string normEnd)
    {
        if (PresetsSegmented == null) return;

        int matchIdx = -1;
        for (int i = 0; i < PresetWindows.Length; i++)
        {
            if (string.Equals(PresetWindows[i].Start, normStart, StringComparison.OrdinalIgnoreCase)
                && string.Equals(PresetWindows[i].End, normEnd, StringComparison.OrdinalIgnoreCase))
            {
                matchIdx = i;
                break;
            }
        }

        bool prevSup = _suppressEvents;
        _suppressEvents = true;
        try
        {
            if (matchIdx >= 0)
                PresetsSegmented.SelectIndex(matchIdx, raiseEvent: false);
            else
                PresetsSegmented.ClearSelection();
        }
        finally
        {
            _suppressEvents = prevSup;
        }
    }

    private void UpdateMethodVisuals()
    {
        if (!IsInitialized || TrainingMethodSegmented == null) return;

        int methodIdx = _selectedMethod switch
        {
            TrainingMethod.Grpo => 1,
            TrainingMethod.Dpo => 2,
            _ => 0
        };

        bool prevSup = _suppressEvents;
        _suppressEvents = true;
        TrainingMethodSegmented.SelectIndex(methodIdx, raiseEvent: false);
        _suppressEvents = prevSup;

        if (TrainingMethodTradeoffBanner != null && _lastRecommendation != null)
        {
            TrainingMethodTradeoffBanner.Content = OptionTradeoffCatalog.ForTrainingMethod(
                matchesRecommendation: _selectedMethod == _lastRecommendation.RecommendedMethod,
                selected: _selectedMethod,
                recommended: _lastRecommendation.RecommendedMethod,
                advisorReason: _lastRecommendation.Rationale);
        }
    }

    private void UpdatePackMixDisplay()
    {
        if (!IsInitialized || PackMixSummaryText == null || AutoPackRationaleText == null) return;

        var datasets = (_currentDatasets != null && _currentDatasets.Count > 0)
            ? _currentDatasets
            : TrainingSelectionConfig.Default.Datasets;
        double sum = datasets.Sum(d => d.Weight > 0 ? d.Weight : 1.0);
        if (sum <= 0) sum = 1.0;

        PackMixSummaryText.Text = string.Join(" · ",
            datasets.Select(d => $"{Math.Round(((d.Weight > 0 ? d.Weight : 1.0) / sum) * 100.0):0}% {d.PackId}"));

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

    private void RefreshAdvisorSummary()
    {
        if (!IsInitialized || AdvisorBadgeText == null || AdvisorHeadlineText == null || AdvisorRationaleText == null)
            return;

        var datasets = (_currentDatasets != null && _currentDatasets.Count > 0)
            ? _currentDatasets
            : TrainingSelectionConfig.Default.Datasets;

        TrainingAdvisorRecommendation rec;
        var orch = ResolveOrchestrator();
        var cfg = ResolveConfigStore()?.Load();
        if (orch != null)
        {
            rec = orch.ComputeRecommendation(configOverride: cfg, datasetsOverride: datasets);
        }
        else
        {
            var modelInfo = TrainingAdvisorModelInfo.FromActiveModel(cfg?.ActiveModel, null);
            rec = TrainingMethodAdvisor.Recommend(new TrainingAdvisorInput(modelInfo, datasets, 0.0, TrainingAdvisorHistorySummary.Empty));
        }

        _lastRecommendation = rec;

        UpdateMethodStatus(MethodSftStatusText, rec.MethodMatrix.TryGetValue("sft", out var sftF) ? sftF : null);
        UpdateMethodStatus(MethodGrpoStatusText, rec.MethodMatrix.TryGetValue("grpo", out var grpoF) ? grpoF : null);
        UpdateMethodStatus(MethodDpoStatusText, rec.MethodMatrix.TryGetValue("dpo", out var dpoF) ? dpoF : null);

        string recKey = TrainingMethodAdvisor.ToMethodKey(rec.RecommendedMethod).ToUpperInvariant();
        int confPct = (int)Math.Round(Math.Clamp(rec.Confidence, 0.0, 1.0) * 100.0);
        AdvisorBadgeText.Text = $"Advisor · {recKey} {confPct}%";

        (string fgKey, string bgKey) = rec.RecommendedMethod switch
        {
            TrainingMethod.Grpo => ("SignalLocal", "TintLocalBg"),
            TrainingMethod.Dpo => ("SignalCloud", "TintBlueBg"),
            _ => ("SignalGitHub", "TintPurpleBg")
        };

        var fg = TryFindBrush(fgKey, Brushes.LightGreen);
        AdvisorBadgeBorder.Background = TryFindBrush(bgKey, Brushes.Transparent);
        AdvisorBadgeDot.Fill = fg;
        AdvisorBadgeText.Foreground = fg;

        AdvisorHeadlineText.Text = rec.Headline;
        AdvisorRationaleText.Text = rec.Rationale;
    }

    private void UpdateMethodStatus(TextBlock? statusText, MethodFeasibility? feas)
    {
        if (statusText == null) return;

        if (feas == null)
        {
            statusText.Text = "—";
            statusText.Foreground = TryFindBrush("TextSecondary", Brushes.Gray);
            statusText.ToolTip = null;
            return;
        }

        string estStr = string.Format(CultureInfo.InvariantCulture, "{0:0.0} GB", feas.EstimatedVramGb);
        string status;
        string fgKey;

        if (!feas.FitsVram)
        {
            status = feas.Note.Contains("No GPU", StringComparison.OrdinalIgnoreCase) ? "No GPU" : $"{estStr} · OOM";
            fgKey = "SignalDanger";
        }
        else if (!feas.SupportedByPacks)
        {
            status = "Needs Pack";
            fgKey = "SignalWarning";
        }
        else if (feas.Note.Contains("tight", StringComparison.OrdinalIgnoreCase))
        {
            status = $"{estStr} · Tight";
            fgKey = "SignalWarning";
        }
        else
        {
            status = $"{estStr} · Ready";
            fgKey = "SignalLocal";
        }

        statusText.Text = status;
        statusText.Foreground = TryFindBrush(fgKey, Brushes.LightGreen);
        statusText.ToolTip = feas.Note;
    }

    private void SetFeedback(string text, string brushKey)
    {
        if (ScheduleSaveFeedbackText == null) return;
        ScheduleSaveFeedbackText.Text = text;
        ScheduleSaveFeedbackText.Foreground = TryFindBrush(brushKey, Brushes.LightGreen);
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
}
