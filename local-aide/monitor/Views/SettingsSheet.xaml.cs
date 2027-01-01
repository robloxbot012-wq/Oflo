using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Animation;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Motion;
using LocalAideMonitor.Services;
using LocalAideMonitor.Theming;
using LocalAideMonitor.Views.Settings;

namespace LocalAideMonitor.Views;

public partial class SettingsSheet : UserControl
{
    private sealed record SectionSpec(string Key, string Label, int Index);

    private static readonly SectionSpec[] Sections =
    {
        new("general", "General", 0),
        new("models", "Models", 1),
        new("network", "Network & Cluster", 2),
        new("harnesses", "Harnesses", 3),
        new("training", "Training", 4),
        new("server", "Server", 5),
        new("quick-test", "Quick Test", 6)
    };

    private const double SidebarRowPitch = 40.0; // 36px button height + 4px margin

    private readonly SpringChannel _slideY;
    private readonly FluidGlassLensController _sectionLens;
    private readonly Dictionary<string, Button> _sectionButtons = new(StringComparer.OrdinalIgnoreCase);

    private SettingsStore? _settingsStore;
    private CloudTelemetryCoordinator? _cloudCoord;
    private OfloConfigStore? _ofloConfigStore;
    private LanDiscoveryService? _discoveryService;
    private LanPairingManager? _pairingManager;
    private OfloControlClient? _controlClient;
    private HarnessRegistryService? _harnessRegistry;
    private GgufModelCatalog? _modelCatalog;
    private EngineOrchestratorService? _engineOrchestrator;
    private TrainingOrchestratorService? _trainingOrchestrator;
    private EnvironmentDiscoveryService? _envDiscovery;
    private ModelPricingService? _pricingService;
    private LiteLlmPricingCatalogService? _pricingCatalog;
    private ServerModeController? _serverModeController;
    private ClusterDaemonService? _clusterDaemonService;
    private Func<long>? _gpuVramMbProvider;
    private Func<AppSettings?, EnvironmentDiscoveryReport>? _discoveryOverride;
    private bool _ofloPanelsWired;
    private bool _suppressUiEvents;

    private AppSettings _working = AppSettings.Default;
    private string _selectedThemePref = "dark";
    private string _originalThemePref = "dark";
    private bool _originalReduceTransparency;
    private bool _originalAdvancedMode;
    private bool _isAdvancedMode;
    private string _activeTabKey = "general";

    public event Action? Closed;
    public event Action<AppSettings>? SettingsSaved;
    public event Action<OfloConfig>? OfloConfigChanged;
    public event Action? OpenTrainingDashboardRequested;

    public NetworkClusterSettingsPanel NetworkClusterPanel => NetworkClusterTabPanel;
    public HarnessesSettingsPanel HarnessesPanel => HarnessesTabPanel;
    public EngineSettingsPanel EnginePanel => EngineTabPanel;
    public TrainingSettingsPanel TrainingPanel => TrainingTabPanel;
    public ServerSettingsPanel ServerPanel => ServerTabPanel;
    public QuickTestSettingsPanel QuickTestPanel => QuickTestTabPanel;

    public bool IsAdvancedMode => _isAdvancedMode;
    public IReadOnlyList<string> SectionKeys => Sections.Select(s => s.Key).ToArray();
    public string ActiveTabKey => _activeTabKey;
    public string ActiveTabName => Sections.FirstOrDefault(t => string.Equals(t.Key, _activeTabKey, StringComparison.OrdinalIgnoreCase))?.Label ?? "General";

    public SettingsSheet()
    {
        InitializeComponent();
        _slideY = new SpringChannel(20.0, y => SheetTranslate.Y = y, SpringSpec.UiDefault, 0.05, 0.05);
        _sectionLens = new FluidGlassLensController(ActiveSectionPill, FluidLensAxis.Vertical, animateWidth: false, glareElement: ActiveSectionPillGlare);

        _sectionButtons["general"] = NavGeneralBtn;
        _sectionButtons["models"] = NavModelsBtn;
        _sectionButtons["network"] = NavNetworkBtn;
        _sectionButtons["harnesses"] = NavHarnessesBtn;
        _sectionButtons["training"] = NavTrainingBtn;
        _sectionButtons["server"] = NavServerBtn;
        _sectionButtons["quick-test"] = NavQuickTestBtn;

        ApplyTabKey("general", immediate: true);

        ThemeSegmented.SetItems("Dark", "Light", "System");
        ThemeSegmented.SelectionChanged += idx =>
        {
            if (_suppressUiEvents) return;
            _selectedThemePref = idx switch
            {
                1 => "light",
                2 => "system",
                _ => "dark"
            };
            ThemeManager.Instance.SetUserPreference(_selectedThemePref);
            if (_settingsStore != null)
            {
                _working = _settingsStore.LoadSettings() with { ThemePreference = _selectedThemePref };
                _settingsStore.SaveSettings(_working);
                SettingsSaved?.Invoke(_working);
            }
        };

        HarnessesTabPanel.HarnessesChanged += () =>
        {
            if (_cloudCoord != null)
            {
                _cloudCoord.ClearCache();
                _ = _cloudCoord.RefreshAsync();
            }
            if (string.Equals(_activeTabKey, "general", StringComparison.OrdinalIgnoreCase))
                RefreshEnvironmentDiscovery();
        };

        EngineTabPanel.ConfigUpdated += cfg =>
        {
            HarnessesTabPanel.RefreshView();
            TrainingTabPanel.RefreshFromConfig();
            NetworkClusterTabPanel.RefreshView();
            OfloConfigChanged?.Invoke(cfg);
        };

        TrainingTabPanel.ConfigUpdated += cfg =>
        {
            NetworkClusterTabPanel.RefreshView();
            OfloConfigChanged?.Invoke(cfg);
        };

        ServerTabPanel.ConfigUpdated += cfg =>
        {
            NetworkClusterTabPanel.RefreshView();
            TrainingTabPanel.RefreshFromConfig();
            OfloConfigChanged?.Invoke(cfg);
        };

        NetworkClusterTabPanel.ConfigUpdated += cfg =>
        {
            HarnessesTabPanel.RefreshView();
            EngineTabPanel.RefreshView();
            TrainingTabPanel.RefreshFromConfig();
            ServerTabPanel.RefreshView();
            UpdateConditionalServerTabVisibility(cfg);
            RefreshAutoUpdateStatus();
            OfloConfigChanged?.Invoke(cfg);
        };

        TrainingTabPanel.OpenFullDashboardRequested += () =>
        {
            TrainingTabPanel.TryCommitPendingLocalChanges();
            Dismiss();
            OpenTrainingDashboardRequested?.Invoke();
        };

        EngineTabPanel.GoToConnectRequested += () => SelectTab("network");
        EngineTabPanel.ReconnectLastHostRequested += _ =>
        {
            SelectTab("network");
            NetworkClusterTabPanel.TriggerReconnectLastHost();
        };

        Visibility = Visibility.Collapsed;
    }

    public static bool ShouldShowServerTab(OfloConfig cfg)
    {
        if (cfg == null) return false;
        bool hasPaired = cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip);
        return ControlPlaneRoleExtensions.FromOfloConfig(cfg).ShouldShowServerTab(hasPaired);
    }

    public static bool ShouldShowClusterTab(OfloConfig cfg)
    {
        return cfg.Role == OfloRole.Cluster;
    }

    public void SetAdvancedMode(bool isAdvanced, bool persist = false)
    {
        _isAdvancedMode = isAdvanced;
        _suppressUiEvents = true;
        try
        {
            if (AdvancedModeToggle != null && AdvancedModeToggle.IsChecked != isAdvanced)
                AdvancedModeToggle.IsChecked = isAdvanced;
        }
        finally { _suppressUiEvents = false; }

        if (SheetContentHost != null)
            SettingsDisclosure.SetShowAdvanced(SheetContentHost, isAdvanced);
        NetworkClusterTabPanel.SetAdvancedMode(isAdvanced);
        HarnessesTabPanel.SetAdvancedMode(isAdvanced);
        RefreshAutoUpdateStatus();

        if (persist && _settingsStore != null)
        {
            var latest = _settingsStore.LoadSettings();
            _working = latest with { SettingsAdvancedMode = isAdvanced };
            _settingsStore.SaveSettings(_working);
            SettingsSaved?.Invoke(_working);
        }
    }

    private void AdvancedModeToggle_Click(object sender, RoutedEventArgs e)
    {
        if (_suppressUiEvents || AdvancedModeToggle == null) return;
        SetAdvancedMode(AdvancedModeToggle.IsChecked == true, persist: true);
    }

    private void ReduceTransparencyBox_Changed(object sender, RoutedEventArgs e)
    {
        if (_suppressUiEvents || ReduceTransparencyBox == null) return;
        bool reduced = ReduceTransparencyBox.IsChecked == true;
        ThemeManager.Instance.SetReduceTransparency(reduced);
        if (_settingsStore != null)
        {
            _working = _settingsStore.LoadSettings() with { ReduceTransparency = reduced };
            _settingsStore.SaveSettings(_working);
            SettingsSaved?.Invoke(_working);
        }
    }

    private void SectionNavBtn_Click(object sender, RoutedEventArgs e)
    {
        if (sender is FrameworkElement fe && fe.Tag is string key)
            ApplyTabKey(key, immediate: false);
    }

    private void UpdateSectionButtonStyles()
    {
        foreach (var spec in Sections)
        {
            if (!_sectionButtons.TryGetValue(spec.Key, out var btn)) continue;
            bool active = string.Equals(spec.Key, _activeTabKey, StringComparison.OrdinalIgnoreCase);
            btn.SetResourceReference(Control.ForegroundProperty, active ? "TextPrimary" : "TextSecondary");
            btn.FontWeight = active ? FontWeights.Bold : FontWeights.Medium;
        }
    }

    public void ConfigureOflo(
        OfloConfigStore configStore,
        LanDiscoveryService? discoveryService = null,
        LanPairingManager? pairingManager = null,
        OfloControlClient? controlClient = null,
        HarnessRegistryService? harnessRegistry = null,
        GgufModelCatalog? modelCatalog = null,
        EngineOrchestratorService? engineOrchestrator = null,
        Func<long>? gpuVramMbProvider = null,
        EnvironmentDiscoveryService? envDiscovery = null,
        ModelPricingService? pricingService = null,
        LiteLlmPricingCatalogService? pricingCatalog = null,
        ServerModeController? serverModeController = null,
        TrainingOrchestratorService? trainingOrchestrator = null,
        ClusterDaemonService? clusterDaemonService = null)
    {
        _ofloConfigStore = configStore;
        _discoveryService = discoveryService;
        _pairingManager = pairingManager;
        _controlClient = controlClient;
        _harnessRegistry = harnessRegistry ?? new HarnessRegistryService(configStore);
        _modelCatalog = modelCatalog ?? new GgufModelCatalog(configStore);
        _engineOrchestrator = engineOrchestrator ?? new EngineOrchestratorService(configStore, _modelCatalog);
        _trainingOrchestrator = trainingOrchestrator ?? App.Instance?.TrainingOrchestrator ?? new TrainingOrchestratorService(configStore);
        _gpuVramMbProvider = gpuVramMbProvider;
        _envDiscovery = envDiscovery ?? App.Instance?.EnvironmentDiscovery ?? new EnvironmentDiscoveryService(configStore, _harnessRegistry);
        _pricingService = pricingService ?? App.Instance?.PricingService ?? new ModelPricingService(configStore.StateDir);
        _pricingCatalog = pricingCatalog ?? App.Instance?.PricingCatalog ?? new LiteLlmPricingCatalogService(_pricingService);
        _serverModeController = serverModeController ?? App.Instance?.ServerModeController ?? new ServerModeController();
        _clusterDaemonService = clusterDaemonService ?? App.Instance?.ClusterDaemonService;

        HarnessesTabPanel.Configure(_ofloConfigStore, _harnessRegistry);
        EngineTabPanel.Configure(
            configStore: _ofloConfigStore,
            catalog: _modelCatalog,
            orchestrator: _engineOrchestrator,
            controlClient: _controlClient,
            gpuVramMbProvider: _gpuVramMbProvider);
        TrainingTabPanel.Configure(
            configStore: _ofloConfigStore,
            orchestrator: _trainingOrchestrator,
            controlClient: _controlClient);
        ServerTabPanel.Configure(
            configStore: _ofloConfigStore,
            controlClient: _controlClient,
            serverModeController: _serverModeController);
        QuickTestTabPanel.Configure(_ofloConfigStore);
        NetworkClusterTabPanel.Configure(
            configStore: _ofloConfigStore,
            controlClient: _controlClient,
            daemonService: _clusterDaemonService,
            discoveryService: _discoveryService,
            pairingManager: _pairingManager,
            engineOrchestrator: _engineOrchestrator);
        NetworkClusterTabPanel.SetAdvancedMode(_isAdvancedMode);
        _ofloPanelsWired = true;
        UpdateConditionalServerTabVisibility(_ofloConfigStore.Load());
    }

    public void SetCaptureDiscoveryOverride(Func<AppSettings?, EnvironmentDiscoveryReport>? discoveryOverride)
    {
        _discoveryOverride = discoveryOverride;
    }

    /// <summary>
    /// Selects one of the 5 fixed settings sections ("general", "models", "network", "harnesses", "training-server"),
    /// mapping legacy keys ("connect", "cluster", "training", "server", "engine") transparently.
    /// </summary>
    public void SelectTab(string tabName)
    {
        string key = (tabName ?? "").Trim().ToLowerInvariant();
        string resolved = key switch
        {
            "general" or "preferences" or "0" => "general",
            "models & slots" or "models" or "slots" or "engine" or "models-slots" or "models_slots" or "1" => "models",
            "network" or "network & cluster" or "connect" or "lan" or "pairing" or "cluster" or "lan-cluster" or "lan_cluster" or "mesh" or "2" => "network",
            "harnesses" or "harness" or "mcp" or "3" => "harnesses",
            "training-server" or "training & server" or "training" or "schedule" or "train" or "window" or "4" => "training",
            "server" or "server-mode" or "server_mode" or "server mode" or "5" => "server",
            "quick-test" or "quick_test" or "quick test" or "quicktest" or "test" or "6" => "quick-test",
            _ => "general"
        };
        ApplyTabKey(resolved, immediate: false);
    }

    public void Open(SettingsStore store, CloudTelemetryCoordinator cloudCoord)
    {
        _settingsStore = store;
        _cloudCoord = cloudCoord;
        _working = store.LoadSettings();

        if (!_ofloPanelsWired)
        {
            ConfigureOflo(new OfloConfigStore(store.StateDir));
        }

        _originalThemePref = string.IsNullOrWhiteSpace(_working.ThemePreference) ? "dark" : _working.ThemePreference;
        _selectedThemePref = _originalThemePref;
        _originalReduceTransparency = _working.ReduceTransparency;
        _originalAdvancedMode = _working.SettingsAdvancedMode;

        _suppressUiEvents = true;
        try
        {
            int themeIdx = _selectedThemePref.ToLowerInvariant() switch
            {
                "light" or "paper" => 1,
                "system" or "auto" => 2,
                _ => 0
            };
            ThemeSegmented.SelectIndex(themeIdx, raiseEvent: false);
            ReduceTransparencyBox.IsChecked = _working.ReduceTransparency;
            ExpandIdleSlotsBox.IsChecked = _working.ExpandIdleSlots;
            AutoUpdateEnabledBox.IsChecked = _working.AutoUpdateEnabled;
            if (IncludePrereleaseUpdatesBox != null)
            {
                string curVer = App.Instance?.AutoUpdateService?.CurrentVersion ?? AutoUpdateService.ResolveCurrentAssemblyVersion();
                IncludePrereleaseUpdatesBox.IsChecked = _working.IncludePrereleaseUpdates ?? AutoUpdateService.IsPrereleaseVersion(curVer);
            }
            GraphifyAutoIndexBox.IsChecked = _working.GraphifyAutoIndexByDefault;
        }
        finally { _suppressUiEvents = false; }

        SetAdvancedMode(_working.SettingsAdvancedMode, persist: false);
        RefreshAutoUpdateStatus();
        GraphifyPythonBox.Text = _working.GraphifyPythonPath ?? "";
        AntigravityBrainPathBox.Text = _working.AntigravityBrainPath ?? "";
        ServerModeToolkitPathBox.Text = _working.ServerModeToolkitPath ?? "";

        if (_ofloConfigStore != null)
        {
            var ofloCfg = _ofloConfigStore.Load();
            GgufModelDirsList.Text = string.Join(Environment.NewLine, BuildGgufModelDirDisplayList(ofloCfg));
            TrainingDirBox.Text = ofloCfg.TrainingDir ?? "";
        }

        RefreshEnvironmentDiscovery();
        RefreshPricingCatalogStatus();

        CloudIntervalBox.Text = _working.CloudRefreshIntervalSeconds.ToString(CultureInfo.InvariantCulture);
        GhIntervalBox.Text = _working.GitHubRefreshIntervalSeconds.ToString(CultureInfo.InvariantCulture);
        FeedbackText.Text = "";

        HarnessesTabPanel.RefreshView();
        EngineTabPanel.RefreshView();
        TrainingTabPanel.RefreshFromConfig();
        ServerTabPanel.RefreshView();
        NetworkClusterTabPanel.RefreshView();
        QuickTestTabPanel.RefreshView();
        UpdateConditionalServerTabVisibility(_ofloConfigStore?.Load());

        Visibility = Visibility.Visible;
        SheetScrollViewer.ScrollToHome();
        _slideY.SetImmediate(24.0);
        _slideY.SetTarget(0.0, SpringSpec.UiDefault);
    }

    public void Dismiss()
    {
        EngineTabPanel.StopTimers();
        TrainingTabPanel.StopTimers();
        NetworkClusterTabPanel.StopTimers();
        QuickTestTabPanel.CancelActive();
        Visibility = Visibility.Collapsed;
        Closed?.Invoke();
    }

    private int GetVisibleSectionIndex(string key)
    {
        bool showServer = NavServerBtn == null || NavServerBtn.Visibility == Visibility.Visible;
        int idx = 0;
        foreach (var s in Sections)
        {
            if (s.Key == "server" && !showServer) continue;
            if (string.Equals(s.Key, key, StringComparison.OrdinalIgnoreCase))
                return idx;
            idx++;
        }
        return 0;
    }

    internal void UpdateConditionalServerTabVisibility(OfloConfig? cfg = null)
    {
        if (NavServerBtn == null) return;
        bool showServer = cfg != null ? ShouldShowServerTab(cfg) : (_ofloConfigStore != null && ShouldShowServerTab(_ofloConfigStore.Load()));
        NavServerBtn.Visibility = showServer ? Visibility.Visible : Visibility.Collapsed;
        if (!showServer && string.Equals(_activeTabKey, "server", StringComparison.OrdinalIgnoreCase))
        {
            ApplyTabKey("network", immediate: true);
            return;
        }
        AnimateSectionPill(GetVisibleSectionIndex(_activeTabKey) * SidebarRowPitch, immediate: true);
    }

    public void SnapAnimationsImmediate()
    {
        _slideY.SetImmediate(0.0);
        AnimateSectionPill(GetVisibleSectionIndex(_activeTabKey) * SidebarRowPitch, immediate: true);
    }

    private void AnimateSectionPill(double targetY, bool immediate)
    {
        if (immediate)
            _sectionLens.SnapImmediate(targetY);
        else
            _sectionLens.GlideTo(targetY);
    }

    private void ApplyTabKey(string key, bool immediate = false)
    {
        bool showServer = NavServerBtn == null || NavServerBtn.Visibility == Visibility.Visible;
        if (!showServer && string.Equals(key, "server", StringComparison.OrdinalIgnoreCase))
            key = "network";
        var spec = Sections.FirstOrDefault(t => string.Equals(t.Key, key, StringComparison.OrdinalIgnoreCase)) ?? Sections[0];
        _activeTabKey = spec.Key;

        // Fire pill motion FIRST before toggling heavy tab trees so transitions feel immediate and connected
        double targetY = GetVisibleSectionIndex(spec.Key) * SidebarRowPitch;
        AnimateSectionPill(targetY, immediate);
        UpdateSectionButtonStyles();

        string tabKey = _activeTabKey;
        void SwapSettingsTabPanel()
        {
            if (!string.Equals(_activeTabKey, tabKey, StringComparison.OrdinalIgnoreCase)) return;
            GeneralTabPanel.Visibility = _activeTabKey == "general" ? Visibility.Visible : Visibility.Collapsed;
            EngineTabPanel.Visibility = _activeTabKey == "models" ? Visibility.Visible : Visibility.Collapsed;
            NetworkClusterTabPanel.Visibility = _activeTabKey == "network" ? Visibility.Visible : Visibility.Collapsed;
            HarnessesTabPanel.Visibility = _activeTabKey == "harnesses" ? Visibility.Visible : Visibility.Collapsed;
            TrainingTabPanel.Visibility = _activeTabKey == "training" ? Visibility.Visible : Visibility.Collapsed;
            ServerTabPanel.Visibility = _activeTabKey == "server" ? Visibility.Visible : Visibility.Collapsed;
            QuickTestTabPanel.Visibility = _activeTabKey == "quick-test" ? Visibility.Visible : Visibility.Collapsed;
            SheetScrollViewer?.ScrollToHome();
        }

        if (immediate || ThemeManager.Instance.IsHeadlessCapture)
            SwapSettingsTabPanel();
        else
            Dispatcher.BeginInvoke(new Action(SwapSettingsTabPanel), System.Windows.Threading.DispatcherPriority.Loaded);

        if (_ofloPanelsWired)
        {
            string tabToRefresh = _activeTabKey;
            void RunTabRefresh()
            {
                if (!string.Equals(_activeTabKey, tabToRefresh, StringComparison.OrdinalIgnoreCase)) return;
                if (tabToRefresh == "general")
                {
                    RefreshEnvironmentDiscovery();
                    RefreshPricingCatalogStatus();
                    RefreshAutoUpdateStatus();
                }
                else if (tabToRefresh == "models")
                {
                    EngineTabPanel.RefreshView();
                }
                else if (tabToRefresh == "network")
                {
                    NetworkClusterTabPanel.RefreshView();
                }
                else if (tabToRefresh == "harnesses")
                {
                    HarnessesTabPanel.RefreshView();
                }
                else if (tabToRefresh == "training")
                {
                    TrainingTabPanel.RefreshFromConfig();
                }
                else if (tabToRefresh == "server")
                {
                    ServerTabPanel.RefreshView();
                }
                else if (tabToRefresh == "quick-test")
                {
                    QuickTestTabPanel.RefreshView();
                }
            }

            if (immediate)
                RunTabRefresh();
            else
                Dispatcher.BeginInvoke(new Action(RunTabRefresh), System.Windows.Threading.DispatcherPriority.Background);
        }
    }

    // ── Environment Auto-Discovery (6 runtime paths — offloaded off UI thread) ───

    private int _envDiscoverySeq;

    private void RefreshEnvironmentDiscovery()
    {
        var effectiveSettings = BuildDraftSettingsFromInputs();
        if (_discoveryOverride != null)
        {
            EnvironmentDiscoveryReport? syncReport = null;
            try { syncReport = _discoveryOverride(effectiveSettings); } catch { }
            RenderEnvironmentDiscoveryReport(syncReport);
            return;
        }

        var svc = _envDiscovery ?? App.Instance?.EnvironmentDiscovery;
        if (svc == null)
        {
            RenderEnvironmentDiscoveryReport(null);
            return;
        }

        int seq = Interlocked.Increment(ref _envDiscoverySeq);
        _ = Task.Run(() =>
        {
            EnvironmentDiscoveryReport? report = null;
            try { report = svc.Discover(effectiveSettings); } catch { }
            Dispatcher.BeginInvoke(new Action(() =>
            {
                if (seq != _envDiscoverySeq) return;
                RenderEnvironmentDiscoveryReport(report);
            }));
        });
    }

    private void RenderEnvironmentDiscoveryReport(EnvironmentDiscoveryReport? report)
    {
        EnvDiscoveryPanel.Children.Clear();
        if (report == null)
        {
            var fallback = new TextBlock { Text = "Environment discovery unavailable." };
            fallback.SetResourceReference(StyleProperty, "TypeCallout");
            EnvDiscoveryPanel.Children.Add(fallback);
            return;
        }

        int verified = report.Items.Count(i => i.Status == DiscoveryStatus.Verified);
        int autoDet = report.Items.Count(i => i.Status == DiscoveryStatus.AutoDetected);
        EnvDiscoverySummaryText.Text =
            $"{verified} verified · {autoDet} auto-detected · {report.DetectedHarnessesCount} harnesses found ({report.ConnectedHarnessesCount} connected)";

        for (int i = 0; i < report.Items.Count; i++)
        {
            var item = report.Items[i];
            var rowHost = new Border
            {
                Padding = new Thickness(14, 10, 14, 10),
                BorderThickness = new Thickness(0, i == 0 ? 0 : 1, 0, 0)
            };
            rowHost.SetResourceReference(Border.BorderBrushProperty, "BorderHairline");

            var row = new DockPanel();

            (string badgeText, string fgKey) = item.Status switch
            {
                DiscoveryStatus.Verified => ("Verified", "SignalLocal"),
                DiscoveryStatus.AutoDetected => ("Auto-Detected", "SignalCloud"),
                _ => ("Not Found", "TextTertiary")
            };

            var badgeTb = new TextBlock
            {
                Text = badgeText,
                FontSize = 11.5,
                FontWeight = FontWeights.SemiBold,
                VerticalAlignment = VerticalAlignment.Center,
                Margin = new Thickness(12, 0, 0, 0)
            };
            badgeTb.SetResourceReference(StyleProperty, "TypeCaption");
            badgeTb.SetResourceReference(TextBlock.ForegroundProperty, fgKey);
            DockPanel.SetDock(badgeTb, Dock.Right);
            row.Children.Add(badgeTb);

            var left = new StackPanel { VerticalAlignment = VerticalAlignment.Center };
            var lbl = new TextBlock
            {
                Text = item.Label,
                FontSize = 12.5,
                FontWeight = FontWeights.Medium
            };
            lbl.SetResourceReference(StyleProperty, "TypeBody");
            left.Children.Add(lbl);

            // Verbose file paths & diagnostic details belong strictly in Advanced mode
            string sub = string.IsNullOrWhiteSpace(item.Path) ? item.Detail : $"{item.Path}  ·  {item.Detail}";
            var pathTb = new TextBlock
            {
                Text = sub,
                ToolTip = string.IsNullOrWhiteSpace(item.Path) ? item.Detail : $"{item.Path}\n{item.Detail}",
                FontSize = 11,
                Margin = new Thickness(0, 2, 0, 0),
                TextTrimming = TextTrimming.CharacterEllipsis,
                Visibility = _isAdvancedMode ? Visibility.Visible : Visibility.Collapsed
            };
            pathTb.SetResourceReference(StyleProperty, "TypeCaption");
            left.Children.Add(pathTb);

            row.Children.Add(left);
            rowHost.Child = row;
            EnvDiscoveryPanel.Children.Add(rowHost);
            SettingsDisclosure.SetIsAdvanced(pathTb, true);
        }
    }

    private void AutoDetectAll_Click(object sender, RoutedEventArgs e)
    {
        // Clear manual override boxes so zero-config auto-discovery runs cleanly across all 6 paths
        AntigravityBrainPathBox.Text = "";
        GraphifyPythonBox.Text = "";
        GgufModelDirsList.Text = "";
        TrainingDirBox.Text = "";
        ServerModeToolkitPathBox.Text = "";

        RefreshEnvironmentDiscovery();
        FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
        FeedbackText.Text = "Auto-detected all 6 runtime paths (click Done to save cleared overrides).";
    }

    // ── LiteLLM 24h Pricing Catalog ──────────────────────────────────────────

    private void RefreshPricingCatalogStatus()
    {
        var pricing = _pricingService ?? App.Instance?.PricingService;
        if (pricing == null)
        {
            PricingCatalogStatusText.Text = "Pricing catalog service not initialized.";
            return;
        }

        int liteCount = pricing.LiteLlmModelCount;
        int baseCount = pricing.BaselineModelCount;
        var lastUtc = pricing.LiteLlmLastFetchedUtc;
        if (liteCount > 0 && lastUtc.HasValue)
        {
            string age = Formatters.FormatTimeAgo(lastUtc.Value, DateTimeOffset.UtcNow);
            PricingCatalogStatusText.Text = $"{liteCount:N0} LiteLLM models cached ({baseCount} baseline) · Updated {age}";
            PricingCatalogStatusText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
        }
        else
        {
            PricingCatalogStatusText.Text = $"{baseCount} embedded baseline models active · LiteLLM 24h cache not fetched yet";
            PricingCatalogStatusText.SetResourceReference(TextBlock.ForegroundProperty, "TextPrimary");
        }
    }

    private async void RefreshPricing_Click(object sender, RoutedEventArgs e)
    {
        var catalog = _pricingCatalog ?? App.Instance?.PricingCatalog;
        if (catalog == null)
        {
            FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "SignalWarning");
            FeedbackText.Text = "Pricing catalog service is unavailable.";
            return;
        }

        RefreshPricingBtn.IsEnabled = false;
        FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
        FeedbackText.Text = "Fetching latest LiteLLM model pricing catalog...";
        try
        {
            var res = await catalog.RefreshIfStaleAsync(force: true, CancellationToken.None);
            RefreshPricingCatalogStatus();
            FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, res.Ok ? "SignalLocal" : "SignalWarning");
            FeedbackText.Text = res.Message;
            if (res.Ok && _cloudCoord != null)
            {
                _cloudCoord.ClearCache();
                _ = _cloudCoord.RefreshAsync();
            }
        }
        catch (Exception ex)
        {
            FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "SignalDanger");
            FeedbackText.Text = $"Pricing refresh error: {ex.Message}";
        }
        finally
        {
            RefreshPricingBtn.IsEnabled = true;
        }
    }

    private bool HasPairedServer()
    {
        var cfg = _ofloConfigStore?.Load();
        return cfg != null
            && (cfg.Role == OfloRole.Client || (cfg.Role == OfloRole.Cluster && !OfloConfigStore.IsClusterServer(cfg)))
            && cfg.LanHost != null
            && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip);
    }

    private void RefreshAutoUpdateStatus()
    {
        var updater = App.Instance?.AutoUpdateService;
        string ver = updater?.CurrentVersion ?? AutoUpdateService.ResolveCurrentAssemblyVersion();
        if (AppVersionBadgeText != null)
            AppVersionBadgeText.Text = $"v{ver}";
        if (AutoUpdateStatusText != null)
            AutoUpdateStatusText.Text = updater?.LastStatusMessage
                ?? $"Running Oflo v{ver} · Auto-updates taskbar-pinned app & paired Server PC automatically.";

        var cfg = _ofloConfigStore?.Load();
        bool hasPairedServer = HasPairedServer();

        if (SyncServerUpdateBtn != null)
            SyncServerUpdateBtn.Visibility = (hasPairedServer && _isAdvancedMode) ? Visibility.Visible : Visibility.Collapsed;

        if (ServerUpdateSyncStatusText != null)
        {
            if (hasPairedServer)
            {
                string serverLabel = string.IsNullOrWhiteSpace(cfg!.LanHost!.HostName)
                    ? cfg.LanHost.Ip
                    : $"{cfg.LanHost.HostName} ({cfg.LanHost.Ip})";
                string peerMsg = !string.IsNullOrWhiteSpace(updater?.PeerSyncStatusMessage)
                    ? updater!.PeerSyncStatusMessage
                    : $"Paired Server PC: {serverLabel} · automatically synced over LAN/Ethernet whenever this PC updates.";
                ServerUpdateSyncStatusText.Text = $"Server PC: {peerMsg}";
                ServerUpdateSyncStatusText.Visibility = Visibility.Visible;
            }
            else
            {
                ServerUpdateSyncStatusText.Text = "";
                ServerUpdateSyncStatusText.Visibility = Visibility.Collapsed;
            }
        }
    }

    private void RunInstallWizard_Click(object sender, RoutedEventArgs e)
    {
        var (started, msg) = DependencySetupService.LaunchInstallWizard();
        FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, started ? "SignalLocal" : "SignalWarning");
        FeedbackText.Text = msg;
    }

    private async void CheckUpdateNow_Click(object sender, RoutedEventArgs e)
    {
        var updater = App.Instance?.AutoUpdateService;
        if (updater == null)
        {
            FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "SignalWarning");
            FeedbackText.Text = "Auto-update service is unavailable in this session.";
            return;
        }

        CheckUpdateNowBtn.IsEnabled = false;
        if (SyncServerUpdateBtn != null) SyncServerUpdateBtn.IsEnabled = false;
        if (AutoUpdateStatusText != null)
            AutoUpdateStatusText.Text = $"Checking GitHub Releases (current v{updater.CurrentVersion})...";
        FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
        FeedbackText.Text = "Checking for latest Oflo release...";
        try
        {
            bool? includePreOverride = IncludePrereleaseUpdatesBox?.IsChecked;
            var res = await updater.CheckAndApplyUpdateAsync(
                forceManual: true,
                ct: CancellationToken.None,
                includePrereleasesOverride: includePreOverride);
            string feedback = res.Message;
            bool ok = res.Ok;
            if (!res.RestartInitiated && HasPairedServer())
            {
                var peerRes = await updater.SyncPairedServerUpdateAsync(forcePush: false, CancellationToken.None);
                if (!string.IsNullOrWhiteSpace(peerRes.Message) && !peerRes.Message.Contains("No paired", StringComparison.OrdinalIgnoreCase))
                {
                    feedback = $"{res.Message} · {peerRes.Message}";
                    ok = res.Ok && peerRes.Ok;
                }
            }
            RefreshAutoUpdateStatus();
            FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, ok ? "SignalLocal" : "SignalWarning");
            FeedbackText.Text = feedback;
        }
        catch (Exception ex)
        {
            FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "SignalDanger");
            FeedbackText.Text = $"Update check failed: {ex.Message}";
        }
        finally
        {
            CheckUpdateNowBtn.IsEnabled = true;
            if (SyncServerUpdateBtn != null) SyncServerUpdateBtn.IsEnabled = true;
        }
    }

    private async void SyncServerUpdate_Click(object sender, RoutedEventArgs e)
    {
        var updater = App.Instance?.AutoUpdateService;
        if (updater == null)
        {
            FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "SignalWarning");
            FeedbackText.Text = "Auto-update service is unavailable in this session.";
            return;
        }

        if (SyncServerUpdateBtn != null) SyncServerUpdateBtn.IsEnabled = false;
        CheckUpdateNowBtn.IsEnabled = false;
        if (ServerUpdateSyncStatusText != null)
        {
            ServerUpdateSyncStatusText.Text = $"Server PC: Packaging and pushing Oflo v{updater.CurrentVersion} over LAN/Ethernet...";
            ServerUpdateSyncStatusText.Visibility = Visibility.Visible;
        }
        FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
        FeedbackText.Text = $"Pushing Oflo v{updater.CurrentVersion} to paired Server PC over LAN/Ethernet...";
        try
        {
            var res = await updater.SyncPairedServerUpdateAsync(forcePush: true, CancellationToken.None);
            RefreshAutoUpdateStatus();
            FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, res.Ok ? "SignalLocal" : "SignalWarning");
            FeedbackText.Text = res.Message;
        }
        catch (Exception ex)
        {
            FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "SignalDanger");
            FeedbackText.Text = $"Server PC update sync failed: {ex.Message}";
        }
        finally
        {
            if (SyncServerUpdateBtn != null) SyncServerUpdateBtn.IsEnabled = true;
            CheckUpdateNowBtn.IsEnabled = true;
        }
    }

    private void RebuildCache_Click(object sender, RoutedEventArgs e)
    {
        if (_cloudCoord == null) return;
        _cloudCoord.ClearCache();
        _ = _cloudCoord.RefreshAsync();
        FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
        FeedbackText.Text = "Rebuilding cloud cache in background...";
    }

    internal static List<string> ParseGgufModelDirLines(string? text)
        => (text ?? "")
            .Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries)
            .Select(s => s.Trim())
            .Where(s => !string.IsNullOrWhiteSpace(s))
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .ToList();

    internal static List<string> BuildGgufModelDirDisplayList(OfloConfig cfg)
    {
        var dirs = new List<string>();
        if (cfg.GgufModelDirs != null)
        {
            foreach (var d in cfg.GgufModelDirs)
            {
                if (!string.IsNullOrWhiteSpace(d)) dirs.Add(d.Trim());
            }
        }
        if (!string.IsNullOrWhiteSpace(cfg.OllamaModelsDir)
            && !dirs.Contains(cfg.OllamaModelsDir.Trim(), StringComparer.OrdinalIgnoreCase))
        {
            dirs.Add(cfg.OllamaModelsDir.Trim());
        }
        return dirs;
    }

    internal static string ResolveOllamaModelsDirAfterGgufEdit(OfloConfig current, IReadOnlyList<string> nextDisplayDirs)
    {
        string currentOllama = (current.OllamaModelsDir ?? "").Trim();
        if (string.IsNullOrWhiteSpace(currentOllama))
            return "";
        if (nextDisplayDirs.Any(d => string.Equals(d, currentOllama, StringComparison.OrdinalIgnoreCase)))
            return currentOllama;
        return "";
    }

    private AppSettings BuildDraftSettingsFromInputs()
    {
        int.TryParse(CloudIntervalBox.Text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int cInt);
        int.TryParse(GhIntervalBox.Text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int gInt);
        var baseline = _settingsStore?.LoadSettings() ?? _working;
        return baseline with
        {
            ThemePreference = _selectedThemePref,
            ReduceTransparency = ReduceTransparencyBox.IsChecked == true,
            SettingsAdvancedMode = _isAdvancedMode,
            ExpandIdleSlots = ExpandIdleSlotsBox.IsChecked == true,
            AutoUpdateEnabled = AutoUpdateEnabledBox.IsChecked != false,
            IncludePrereleaseUpdates = IncludePrereleaseUpdatesBox?.IsChecked,
            GraphifyAutoIndexByDefault = GraphifyAutoIndexBox.IsChecked == true,
            GraphifyPythonPath = (GraphifyPythonBox.Text ?? "").Trim(),
            AntigravityBrainPath = (AntigravityBrainPathBox.Text ?? "").Trim(),
            ServerModeToolkitPath = (ServerModeToolkitPathBox.Text ?? "").Trim(),
            CloudRefreshIntervalSeconds = Math.Clamp(cInt > 0 ? cInt : _working.CloudRefreshIntervalSeconds, 15, 3600),
            GitHubRefreshIntervalSeconds = Math.Clamp(gInt > 0 ? gInt : _working.GitHubRefreshIntervalSeconds, 60, 7200)
        };
    }

    private void SaveAndClose_Click(object sender, RoutedEventArgs e)
    {
        TrainingTabPanel.TryCommitPendingLocalChanges();
        // EngineTabPanel uses an explicit Apply / Discard bar instead of silent close-to-save.
        ServerTabPanel.TryCommitPendingLocalChanges();
        NetworkClusterTabPanel.TryCommitPendingLocalChanges();

        if (_settingsStore != null)
        {
            _working = BuildDraftSettingsFromInputs();
            _settingsStore.SaveSettings(_working);

            if (_ofloConfigStore != null)
            {
                var nextGgufDirs = ParseGgufModelDirLines(GgufModelDirsList.Text);
                string nextTrainDir = (TrainingDirBox.Text ?? "").Trim();
                var curOflo = _ofloConfigStore.Load();
                var curDisplayDirs = BuildGgufModelDirDisplayList(curOflo);
                bool dirsChanged = curDisplayDirs.Count != nextGgufDirs.Count
                    || !curDisplayDirs.SequenceEqual(nextGgufDirs, StringComparer.OrdinalIgnoreCase);
                if (dirsChanged
                    || !string.Equals(curOflo.TrainingDir ?? "", nextTrainDir, StringComparison.Ordinal))
                {
                    string nextOllamaDir = ResolveOllamaModelsDirAfterGgufEdit(curOflo, nextGgufDirs);
                    var nextStoredGgufDirs = nextGgufDirs
                        .Where(d => string.IsNullOrWhiteSpace(nextOllamaDir)
                            || !string.Equals(d, nextOllamaDir, StringComparison.OrdinalIgnoreCase)
                            || (curOflo.GgufModelDirs ?? new List<string>()).Any(existing =>
                                string.Equals(existing, d, StringComparison.OrdinalIgnoreCase)))
                        .ToList();
                    var savedOflo = _ofloConfigStore.Save(curOflo with
                    {
                        GgufModelDirs = nextStoredGgufDirs,
                        OllamaModelsDir = nextOllamaDir,
                        TrainingDir = nextTrainDir
                    });
                    OfloConfigChanged?.Invoke(savedOflo);
                }
            }

            ThemeManager.Instance.SetUserPreference(_working.ThemePreference);
            ThemeManager.Instance.SetReduceTransparency(_working.ReduceTransparency);
            SettingsSaved?.Invoke(_working);
            if (_cloudCoord != null) _ = _cloudCoord.RefreshAsync();
        }
        Dismiss();
    }

    private void Cancel_Click(object sender, RoutedEventArgs e)
    {
        ThemeManager.Instance.SetUserPreference(_originalThemePref);
        ThemeManager.Instance.SetReduceTransparency(_originalReduceTransparency);
        SetAdvancedMode(_originalAdvancedMode, persist: false);
        if (_settingsStore != null
            && (!string.Equals(_working.ThemePreference, _originalThemePref, StringComparison.OrdinalIgnoreCase)
                || _working.ReduceTransparency != _originalReduceTransparency
                || _working.SettingsAdvancedMode != _originalAdvancedMode))
        {
            _working = _settingsStore.LoadSettings() with
            {
                ThemePreference = _originalThemePref,
                ReduceTransparency = _originalReduceTransparency,
                SettingsAdvancedMode = _originalAdvancedMode
            };
            _settingsStore.SaveSettings(_working);
            SettingsSaved?.Invoke(_working);
        }
        Dismiss();
    }

    private void Scrim_MouseLeftButtonDown(object sender, MouseButtonEventArgs e) => SaveAndClose_Click(sender, e);
    private void SheetCard_MouseLeftButtonDown(object sender, MouseButtonEventArgs e) => e.Handled = true;
}
