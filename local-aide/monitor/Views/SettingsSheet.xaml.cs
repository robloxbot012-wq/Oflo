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
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Motion;
using LocalAideMonitor.Services;
using LocalAideMonitor.Theming;
using LocalAideMonitor.Views.Settings;

namespace LocalAideMonitor.Views;

public partial class SettingsSheet : UserControl
{
    private sealed record TabSpec(string Key, string Label);

    private readonly SpringChannel _slideY;
    private readonly List<TabSpec> _tabs = new();
    private readonly Dictionary<string, Button> _tabButtons = new(StringComparer.OrdinalIgnoreCase);
    private static readonly SpringSpec TabScrollSpring = new(DampingRatio: 1.0, ResponseSeconds: 0.12);
    private double _tabScrollPos;
    private double _tabScrollVel;
    private double _tabScrollTarget;
    private bool _tabScrollAnimating;
    private double _lastLeftFade = -1.0;
    private double _lastRightFade = -1.0;
    private long _lastRenderTicks;

    private SettingsStore? _settingsStore;
    private CloudTelemetryCoordinator? _cloudCoord;
    private OfloConfigStore? _ofloConfigStore;
    private LanDiscoveryService? _discoveryService;
    private LanPairingManager? _pairingManager;
    private OfloControlClient? _controlClient;
    private HarnessRegistryService? _harnessRegistry;
    private OllamaCatalogService? _ollamaCatalog;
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

    private AppSettings _working = AppSettings.Default;
    private string _selectedThemePref = "dark";
    private string _originalThemePref = "dark";
    private string _activeTabKey = "connect";
    private bool _serverTabVisible;
    private bool _clusterTabVisible;

    public event Action? Closed;
    public event Action<AppSettings>? SettingsSaved;
    public event Action<OfloConfig>? OfloConfigChanged;
    public event Action? OpenTrainingDashboardRequested;

    public ConnectSettingsPanel ConnectPanel => ConnectTabPanel;
    public HarnessesSettingsPanel HarnessesPanel => HarnessesTabPanel;
    public EngineSettingsPanel EnginePanel => EngineTabPanel;
    public TrainingSettingsPanel TrainingPanel => TrainingTabPanel;
    public ServerSettingsPanel ServerPanel => ServerTabPanel;
    public ClusterSettingsPanel ClusterPanel => ClusterTabPanel;
    public LocalAiTestSettingsPanel TestPanel => TestTabPanel;

    public string ActiveTabName => _tabs.FirstOrDefault(t => string.Equals(t.Key, _activeTabKey, StringComparison.OrdinalIgnoreCase))?.Label ?? "CONNECT";

    public SettingsSheet()
    {
        InitializeComponent();
        _slideY = new SpringChannel(20.0, y => SheetTranslate.Y = y, SpringSpec.UiDefault, 0.05, 0.05);

        RebuildTabStrip(OfloConfig.Default, force: true);
        ApplyTabKey("connect");

        ThemeSegmented.SetItems("DARK", "PAPER", "SYS");
        ThemeSegmented.SelectionChanged += idx =>
        {
            _selectedThemePref = idx switch
            {
                1 => "light",
                2 => "system",
                _ => "dark"
            };
            ThemeManager.Instance.SetUserPreference(_selectedThemePref);
            if (_settingsStore != null)
            {
                _working = _working with { ThemePreference = _selectedThemePref };
                _settingsStore.SaveSettings(_working);
                SettingsSaved?.Invoke(_working);
            }
        };

        ConnectTabPanel.ConfigUpdated += cfg =>
        {
            RebuildTabStrip(cfg, force: false);
            HarnessesTabPanel.RefreshView();
            EngineTabPanel.RefreshView();
            TrainingTabPanel.RefreshFromConfig();
            ServerTabPanel.RefreshView();
            ClusterTabPanel.RefreshView();
            TriggerImmediatePollerRefresh(cfg);
            OfloConfigChanged?.Invoke(cfg);
        };

        ConnectTabPanel.GoToServerTabRequested += () => SelectTab("server");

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
            OfloConfigChanged?.Invoke(cfg);
        };

        TrainingTabPanel.ConfigUpdated += cfg =>
        {
            ClusterTabPanel.RefreshView();
            OfloConfigChanged?.Invoke(cfg);
        };

        ServerTabPanel.ConfigUpdated += cfg =>
        {
            RebuildTabStrip(cfg, force: false);
            ConnectTabPanel.RefreshFromConfig();
            ClusterTabPanel.RefreshView();
            TrainingTabPanel.RefreshFromConfig();
            OfloConfigChanged?.Invoke(cfg);
        };

        ClusterTabPanel.ConfigUpdated += cfg =>
        {
            RebuildTabStrip(cfg, force: false);
            ConnectTabPanel.RefreshFromConfig();
            EngineTabPanel.RefreshView();
            TrainingTabPanel.RefreshFromConfig();
            ServerTabPanel.RefreshView();
            ClusterTabPanel.RefreshView();
            TriggerImmediatePollerRefresh(cfg);
            OfloConfigChanged?.Invoke(cfg);
        };

        TrainingTabPanel.OpenFullDashboardRequested += () =>
        {
            TrainingTabPanel.TryCommitPendingLocalChanges();
            Dismiss();
            OpenTrainingDashboardRequested?.Invoke();
        };

        EngineTabPanel.GoToConnectRequested += () => SelectTab("connect");
        EngineTabPanel.ReconnectLastHostRequested += _ =>
        {
            if (_ofloConfigStore != null && _ofloConfigStore.Load().Role == OfloRole.Cluster)
            {
                SelectTab("cluster");
                ClusterTabPanel.TriggerReconnectLastHost();
            }
            else
            {
                SelectTab("connect");
                ConnectTabPanel.TriggerReconnectLastHost();
            }
        };

        Loaded += (_, _) =>
        {
            ThemeManager.Instance.ThemeChanged -= OnThemeChanged;
            ThemeManager.Instance.ThemeChanged += OnThemeChanged;
            RefreshTabFadeBrushes();
            UpdateTabOverflowIndicators();
        };
        Unloaded += (_, _) =>
        {
            ThemeManager.Instance.ThemeChanged -= OnThemeChanged;
            StopTabScrollAnimation();
        };
        Visibility = Visibility.Collapsed;
    }

    private void OnThemeChanged(AppAppearance _) => RefreshTabFadeBrushes();

    private void RefreshTabFadeBrushes()
    {
        var baseColor = Colors.Black;
        if (TryFindResource("SurfaceWindow") is SolidColorBrush sb)
            baseColor = sb.Color;
        var solid = Color.FromArgb(242, baseColor.R, baseColor.G, baseColor.B);
        var clear = Color.FromArgb(0, baseColor.R, baseColor.G, baseColor.B);

        if (TabOverflowLeftFadeEdge != null)
        {
            var leftBrush = new LinearGradientBrush(solid, clear, new Point(0, 0), new Point(1, 0));
            leftBrush.Freeze();
            TabOverflowLeftFadeEdge.Background = leftBrush;
        }
        if (TabOverflowRightFadeEdge != null)
        {
            var rightBrush = new LinearGradientBrush(clear, solid, new Point(0, 0), new Point(1, 0));
            rightBrush.Freeze();
            TabOverflowRightFadeEdge.Background = rightBrush;
        }
    }

    public static bool ShouldShowServerTab(OfloConfig cfg)
    {
        return cfg.Role == OfloRole.Standalone
            || cfg.Role == OfloRole.Host
            || cfg.Role == OfloRole.Cluster;
    }

    public static bool ShouldShowClusterTab(OfloConfig cfg)
    {
        return cfg.Role == OfloRole.Cluster;
    }

    private static void TriggerImmediatePollerRefresh(OfloConfig cfg)
    {
        var poller = App.Instance?.StatsPoller;
        if (poller == null) return;
        poller.ReloadOfloConfig();
        _ = Task.Run(async () =>
        {
            try
            {
                if (OfloConfigStore.IsClusterConsumerHost(cfg))
                    await poller.NotifyHostContributionChangedAsync(cfg).ConfigureAwait(false);
            }
            catch { }
            try
            {
                poller.RequestSync(forceRefresh: true);
            }
            catch { }
        });
    }

    private void RebuildTabStrip(OfloConfig cfg, bool force)
    {
        bool showServer = ShouldShowServerTab(cfg);
        bool showCluster = ShouldShowClusterTab(cfg);
        if (!force && showServer == _serverTabVisible && showCluster == _clusterTabVisible && _tabs.Count > 0)
            return;

        _serverTabVisible = showServer;
        _clusterTabVisible = showCluster;
        _tabs.Clear();
        _tabs.Add(new TabSpec("connect", "CONNECT"));
        _tabs.Add(new TabSpec("harnesses", "HARNESSES"));
        _tabs.Add(new TabSpec("models", "MODELS & SLOTS"));
        _tabs.Add(new TabSpec("training", "TRAINING"));
        if (showServer)
            _tabs.Add(new TabSpec("server", "SERVER"));
        if (showCluster)
            _tabs.Add(new TabSpec("cluster", "CLUSTER"));
        _tabs.Add(new TabSpec("test", "TEST"));
        _tabs.Add(new TabSpec("general", "GENERAL"));

        _tabButtons.Clear();
        SettingsTabsStack.Children.Clear();

        var monoFont = TryFindResource("MonoFontFamily") as FontFamily ?? new FontFamily("Cascadia Mono, Consolas");
        for (int i = 0; i < _tabs.Count; i++)
        {
            var spec = _tabs[i];
            string capturedKey = spec.Key;
            var btn = new Button
            {
                Content = spec.Label,
                FontFamily = monoFont,
                FontSize = 11,
                FontWeight = FontWeights.SemiBold,
                Padding = new Thickness(16, 6, 16, 6),
                MinWidth = showServer ? 116 : 110,
                MinHeight = 30,
                Margin = new Thickness(0, 0, i == _tabs.Count - 1 ? 0 : 2, 0),
                BorderThickness = new Thickness(1),
                Cursor = Cursors.Hand,
                SnapsToDevicePixels = true,
                Tag = spec.Key
            };
            btn.SetResourceReference(Control.FocusVisualStyleProperty, "AppleFocusVisual");

            var tpl = new ControlTemplate(typeof(Button));
            var bd = new FrameworkElementFactory(typeof(Border));
            bd.SetValue(Border.BackgroundProperty, new TemplateBindingExtension(Control.BackgroundProperty));
            bd.SetValue(Border.BorderBrushProperty, new TemplateBindingExtension(Control.BorderBrushProperty));
            bd.SetValue(Border.BorderThicknessProperty, new TemplateBindingExtension(Control.BorderThicknessProperty));
            bd.SetValue(Border.PaddingProperty, new TemplateBindingExtension(Control.PaddingProperty));
            bd.SetValue(Border.CornerRadiusProperty, new CornerRadius(0));
            bd.SetValue(UIElement.SnapsToDevicePixelsProperty, true);
            var cp = new FrameworkElementFactory(typeof(ContentPresenter));
            cp.SetValue(HorizontalAlignmentProperty, HorizontalAlignment.Center);
            cp.SetValue(VerticalAlignmentProperty, VerticalAlignment.Center);
            bd.AppendChild(cp);
            tpl.VisualTree = bd;
            btn.Template = tpl;

            btn.Click += (_, _) => ApplyTabKey(capturedKey);
            _tabButtons[spec.Key] = btn;
            SettingsTabsStack.Children.Add(btn);
        }

        if (!_tabs.Any(t => string.Equals(t.Key, _activeTabKey, StringComparison.OrdinalIgnoreCase)))
        {
            _activeTabKey = "connect";
            if (ConnectTabPanel != null && ClusterTabPanel != null)
            {
                ConnectTabPanel.Visibility = Visibility.Visible;
                HarnessesTabPanel.Visibility = Visibility.Collapsed;
                EngineTabPanel.Visibility = Visibility.Collapsed;
                TrainingTabPanel.Visibility = Visibility.Collapsed;
                ServerTabPanel.Visibility = Visibility.Collapsed;
                ClusterTabPanel.Visibility = Visibility.Collapsed;
                TestTabPanel.Visibility = Visibility.Collapsed;
                GeneralTabPanel.Visibility = Visibility.Collapsed;
            }
        }

        UpdateTabButtonStyles();
        Dispatcher.BeginInvoke(new Action(UpdateTabOverflowIndicators), System.Windows.Threading.DispatcherPriority.Loaded);
    }

    private void UpdateTabButtonStyles()
    {
        foreach (var spec in _tabs)
        {
            if (!_tabButtons.TryGetValue(spec.Key, out var btn)) continue;
            bool active = string.Equals(spec.Key, _activeTabKey, StringComparison.OrdinalIgnoreCase);
            btn.SetResourceReference(Control.BackgroundProperty, active ? "TerminalInvertBg" : "SurfaceWindow");
            btn.SetResourceReference(Control.BorderBrushProperty, active ? "BorderActive" : "BorderHairline");
            btn.SetResourceReference(Control.ForegroundProperty, active ? "TerminalInvertFg" : "TextSecondary");
            btn.FontWeight = active ? FontWeights.Bold : FontWeights.SemiBold;
        }
    }

    private void SettingsTabsScroller_PreviewMouseWheel(object sender, MouseWheelEventArgs e)
    {
        if (SettingsTabsScroller == null) return;
        e.Handled = true;
        double max = SettingsTabsScroller.ScrollableWidth;
        if (max <= 0.5) return;

        // Immediate low-latency response on wheel input with snappy glide tail
        double current = _tabScrollAnimating ? _tabScrollPos : SettingsTabsScroller.HorizontalOffset;
        double step = -e.Delta * 0.85;
        _tabScrollTarget = Math.Clamp((_tabScrollAnimating ? _tabScrollTarget : current) + step, 0.0, max);
        _tabScrollPos = Math.Clamp(current + step * 0.45, 0.0, max);
        SettingsTabsScroller.ScrollToHorizontalOffset(_tabScrollPos);
        UpdateTabOverflowIndicators(_tabScrollPos);
        StartTabScrollAnimation();
    }

    private void TabOverflowLeft_Click(object sender, RoutedEventArgs e)
    {
        if (SettingsTabsScroller == null) return;
        double max = SettingsTabsScroller.ScrollableWidth;
        if (!_tabScrollAnimating) _tabScrollPos = SettingsTabsScroller.HorizontalOffset;
        _tabScrollTarget = Math.Clamp(_tabScrollTarget - Math.Max(160.0, SettingsTabsScroller.ViewportWidth * 0.55), 0.0, max);
        StartTabScrollAnimation();
    }

    private void TabOverflowRight_Click(object sender, RoutedEventArgs e)
    {
        if (SettingsTabsScroller == null) return;
        double max = SettingsTabsScroller.ScrollableWidth;
        if (!_tabScrollAnimating) _tabScrollPos = SettingsTabsScroller.HorizontalOffset;
        _tabScrollTarget = Math.Clamp(_tabScrollTarget + Math.Max(160.0, SettingsTabsScroller.ViewportWidth * 0.55), 0.0, max);
        StartTabScrollAnimation();
    }

    private void SettingsTabsScroller_ScrollChanged(object sender, ScrollChangedEventArgs e)
    {
        if (_tabScrollAnimating)
            return;

        _tabScrollPos = SettingsTabsScroller.HorizontalOffset;
        _tabScrollTarget = _tabScrollPos;
        UpdateTabOverflowIndicators(_tabScrollPos);
    }

    private void SettingsTabsScroller_SizeChanged(object sender, SizeChangedEventArgs e)
    {
        _lastLeftFade = -1.0;
        _lastRightFade = -1.0;
        UpdateTabOverflowIndicators();
    }

    internal static double ComputeTabOverflowFade(double remainingPx, double fadeRangePx = 48.0)
    {
        if (remainingPx <= 0.5 || fadeRangePx <= 0.0) return 0.0;
        double t = Math.Clamp(remainingPx / fadeRangePx, 0.0, 1.0);
        return t * t * (3.0 - 2.0 * t); // smoothstep cubic fade
    }

    private void UpdateTabOverflowIndicators() => UpdateTabOverflowIndicators(null);

    private void UpdateTabOverflowIndicators(double? explicitOffset)
    {
        if (SettingsTabsScroller == null || TabOverflowLeftOverlay == null || TabOverflowRightOverlay == null)
            return;

        double scrollable = SettingsTabsScroller.ScrollableWidth;
        double offset = Math.Clamp(explicitOffset ?? SettingsTabsScroller.HorizontalOffset, 0.0, Math.Max(0.0, scrollable));

        double leftFade = scrollable > 1.0 ? ComputeTabOverflowFade(offset) : 0.0;
        double rightFade = scrollable > 1.0 ? ComputeTabOverflowFade(scrollable - offset) : 0.0;

        if (Math.Abs(leftFade - _lastLeftFade) >= 0.004)
        {
            _lastLeftFade = leftFade;
            TabOverflowLeftOverlay.Visibility = leftFade > 0.005 ? Visibility.Visible : Visibility.Collapsed;
            TabOverflowLeftOverlay.Opacity = leftFade;
            TabOverflowLeftOverlay.IsHitTestVisible = leftFade > 0.12;
            if (TabOverflowLeftSlide != null)
                TabOverflowLeftSlide.X = (1.0 - leftFade) * -4.0;
        }

        if (Math.Abs(rightFade - _lastRightFade) >= 0.004)
        {
            _lastRightFade = rightFade;
            TabOverflowRightOverlay.Visibility = rightFade > 0.005 ? Visibility.Visible : Visibility.Collapsed;
            TabOverflowRightOverlay.Opacity = rightFade;
            TabOverflowRightOverlay.IsHitTestVisible = rightFade > 0.12;
            if (TabOverflowRightSlide != null)
                TabOverflowRightSlide.X = (1.0 - rightFade) * 4.0;
        }
    }

    private void StartTabScrollAnimation()
    {
        if (_tabScrollAnimating) return;
        _tabScrollAnimating = true;
        _lastRenderTicks = DateTime.UtcNow.Ticks;
        CompositionTarget.Rendering += OnTabScrollRendering;
    }

    private void StopTabScrollAnimation()
    {
        if (!_tabScrollAnimating) return;
        _tabScrollAnimating = false;
        CompositionTarget.Rendering -= OnTabScrollRendering;
    }

    private void OnTabScrollRendering(object? sender, EventArgs e)
    {
        if (SettingsTabsScroller == null)
        {
            StopTabScrollAnimation();
            return;
        }

        long now = DateTime.UtcNow.Ticks;
        double dt = Math.Clamp((now - _lastRenderTicks) / (double)TimeSpan.TicksPerSecond, 1.0 / 240.0, 1.0 / 20.0);
        _lastRenderTicks = now;

        double max = SettingsTabsScroller.ScrollableWidth;
        _tabScrollTarget = Math.Clamp(_tabScrollTarget, 0.0, max);

        var st = SpringSolver.Step(_tabScrollPos, _tabScrollVel, _tabScrollTarget, dt, TabScrollSpring, 0.4, 0.6);
        _tabScrollPos = Math.Clamp(st.Position, 0.0, max);
        _tabScrollVel = st.Velocity;
        SettingsTabsScroller.ScrollToHorizontalOffset(_tabScrollPos);

        if (st.IsSettled || Math.Abs(_tabScrollTarget - _tabScrollPos) < 0.5)
        {
            _tabScrollPos = _tabScrollTarget;
            _tabScrollVel = 0.0;
            SettingsTabsScroller.ScrollToHorizontalOffset(_tabScrollTarget);
            StopTabScrollAnimation();
        }
        UpdateTabOverflowIndicators(_tabScrollPos);
    }

    private void EnsureActiveTabVisible(bool immediate = false)
    {
        if (SettingsTabsScroller == null || !_tabButtons.TryGetValue(_activeTabKey, out var btn))
            return;

        SettingsTabsScroller.UpdateLayout();
        if (SettingsTabsScroller.ScrollableWidth <= 0.5)
        {
            UpdateTabOverflowIndicators();
            return;
        }

        try
        {
            var pt = btn.TransformToAncestor(SettingsTabsStack).Transform(new Point(0, 0));
            double btnLeft = pt.X;
            double btnRight = btnLeft + btn.ActualWidth;
            double viewLeft = SettingsTabsScroller.HorizontalOffset;
            double viewRight = viewLeft + SettingsTabsScroller.ViewportWidth;
            double target = viewLeft;

            if (btnLeft < viewLeft)
                target = Math.Max(0, btnLeft - 8);
            else if (btnRight > viewRight)
                target = Math.Min(SettingsTabsScroller.ScrollableWidth, btnRight - SettingsTabsScroller.ViewportWidth + 8);

            if (Math.Abs(target - viewLeft) > 0.5)
            {
                if (immediate)
                {
                    StopTabScrollAnimation();
                    _tabScrollPos = target;
                    _tabScrollTarget = target;
                    _tabScrollVel = 0;
                    SettingsTabsScroller.ScrollToHorizontalOffset(target);
                    UpdateTabOverflowIndicators();
                }
                else
                {
                    _tabScrollPos = viewLeft;
                    _tabScrollTarget = target;
                    StartTabScrollAnimation();
                }
            }
        }
        catch { }
    }

    public void ConfigureOflo(
        OfloConfigStore configStore,
        LanDiscoveryService? discoveryService = null,
        LanPairingManager? pairingManager = null,
        OfloControlClient? controlClient = null,
        HarnessRegistryService? harnessRegistry = null,
        OllamaCatalogService? ollamaCatalog = null,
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
        _ollamaCatalog = ollamaCatalog ?? new OllamaCatalogService(configStore);
        _engineOrchestrator = engineOrchestrator ?? new EngineOrchestratorService(configStore, _ollamaCatalog);
        _trainingOrchestrator = trainingOrchestrator ?? App.Instance?.TrainingOrchestrator ?? new TrainingOrchestratorService(configStore);
        _gpuVramMbProvider = gpuVramMbProvider;
        _envDiscovery = envDiscovery ?? App.Instance?.EnvironmentDiscovery ?? new EnvironmentDiscoveryService(configStore, _harnessRegistry);
        _pricingService = pricingService ?? App.Instance?.PricingService ?? new ModelPricingService(configStore.StateDir);
        _pricingCatalog = pricingCatalog ?? App.Instance?.PricingCatalog ?? new LiteLlmPricingCatalogService(_pricingService);
        _serverModeController = serverModeController ?? App.Instance?.ServerModeController ?? new ServerModeController();
        _clusterDaemonService = clusterDaemonService ?? App.Instance?.ClusterDaemonService;

        ConnectTabPanel.Configure(
            configStore: _ofloConfigStore,
            discoveryService: _discoveryService,
            pairingManager: _pairingManager,
            controlClient: _controlClient,
            serverModeController: _serverModeController);
        HarnessesTabPanel.Configure(_ofloConfigStore, _harnessRegistry);
        EngineTabPanel.Configure(
            configStore: _ofloConfigStore,
            catalog: _ollamaCatalog,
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
        ClusterTabPanel.Configure(
            configStore: _ofloConfigStore,
            controlClient: _controlClient,
            daemonService: _clusterDaemonService,
            discoveryService: _discoveryService,
            pairingManager: _pairingManager);
        TestTabPanel.Configure(
            configStore: _ofloConfigStore,
            controlClient: _controlClient,
            clusterDaemonService: _clusterDaemonService);
        RebuildTabStrip(_ofloConfigStore.Load(), force: true);
        _ofloPanelsWired = true;
    }

    public void SetCaptureDiscoveryOverride(Func<AppSettings?, EnvironmentDiscoveryReport>? discoveryOverride)
    {
        _discoveryOverride = discoveryOverride;
    }

    /// <summary>
    /// Selects one of the settings tabs ("connect", "harnesses", "models", "training", "server", or "general").
    /// Used by interactive navigation and --capture-ui screenshot verification.
    /// </summary>
    public void SelectTab(string tabName)
    {
        if (_ofloConfigStore != null)
            RebuildTabStrip(_ofloConfigStore.Load(), force: false);

        string key = (tabName ?? "").Trim().ToLowerInvariant();
        string resolved = key switch
        {
            "connect" or "lan" or "pairing" or "0" => "connect",
            "harnesses" or "harness" or "mcp" or "1" => "harnesses",
            "models & slots" or "models" or "slots" or "engine" or "models-slots" or "models_slots" or "2" => "models",
            "training" or "schedule" or "train" or "window" or "3" => "training",
            "server" or "server-mode" or "server_mode" or "server mode" => _serverTabVisible ? "server" : "connect",
            "cluster" or "lan-cluster" or "lan_cluster" or "mesh" => _clusterTabVisible ? "cluster" : "connect",
            "test" or "prompt" or "prompt-test" or "ai-test" or "playground" => "test",
            "general" or "preferences" or "4" or "5" or "6" => "general",
            _ => "connect"
        };
        ApplyTabKey(resolved);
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
        int themeIdx = _selectedThemePref.ToLowerInvariant() switch
        {
            "light" or "paper" => 1,
            "system" or "auto" => 2,
            _ => 0
        };
        ThemeSegmented.SelectIndex(themeIdx, raiseEvent: false);
        ExpandIdleSlotsBox.IsChecked = _working.ExpandIdleSlots;
        AutoUpdateEnabledBox.IsChecked = _working.AutoUpdateEnabled;
        GraphifyAutoIndexBox.IsChecked = _working.GraphifyAutoIndexByDefault;
        RefreshAutoUpdateStatus();
        GraphifyPythonBox.Text = _working.GraphifyPythonPath ?? "";
        AntigravityBrainPathBox.Text = _working.AntigravityBrainPath ?? "";
        ServerModeToolkitPathBox.Text = _working.ServerModeToolkitPath ?? "";

        if (_ofloConfigStore != null)
        {
            var ofloCfg = _ofloConfigStore.Load();
            RebuildTabStrip(ofloCfg, force: false);
            OllamaModelsDirBox.Text = ofloCfg.OllamaModelsDir ?? "";
            TrainingDirBox.Text = ofloCfg.TrainingDir ?? "";
        }

        ClearAllApiKeyInputs();
        RefreshProviderKeyPreviews();
        RefreshEnvironmentDiscovery();
        RefreshPricingCatalogStatus();

        CloudIntervalBox.Text = _working.CloudRefreshIntervalSeconds.ToString(CultureInfo.InvariantCulture);
        GhIntervalBox.Text = _working.GitHubRefreshIntervalSeconds.ToString(CultureInfo.InvariantCulture);
        FeedbackText.Text = "";

        ConnectTabPanel.RefreshFromConfig();
        HarnessesTabPanel.RefreshView();
        EngineTabPanel.RefreshView();
        TrainingTabPanel.RefreshFromConfig();
        ServerTabPanel.RefreshView();
        ClusterTabPanel.RefreshView();

        Visibility = Visibility.Visible;
        SheetScrollViewer.ScrollToHome();
        _slideY.SetImmediate(24.0);
        _slideY.SetTarget(0.0, SpringSpec.UiDefault);
        Dispatcher.BeginInvoke(new Action(() =>
        {
            UpdateTabOverflowIndicators();
            EnsureActiveTabVisible(immediate: true);
        }), System.Windows.Threading.DispatcherPriority.Loaded);
    }

    public void Dismiss()
    {
        StopTabScrollAnimation();
        ConnectTabPanel.StopTimers();
        EngineTabPanel.StopTimers();
        TrainingTabPanel.StopTimers();
        ClusterTabPanel.StopTimers();
        Visibility = Visibility.Collapsed;
        Closed?.Invoke();
    }

    public void SnapAnimationsImmediate()
    {
        _slideY.SetImmediate(0.0);
        UpdateTabOverflowIndicators();
        EnsureActiveTabVisible(immediate: true);
    }

    private void ApplyTabKey(string key)
    {
        if (!_tabs.Any(t => string.Equals(t.Key, key, StringComparison.OrdinalIgnoreCase)))
            key = _tabs.Count > 0 ? _tabs[0].Key : "connect";

        _activeTabKey = key;
        ConnectTabPanel.Visibility = string.Equals(key, "connect", StringComparison.OrdinalIgnoreCase) ? Visibility.Visible : Visibility.Collapsed;
        HarnessesTabPanel.Visibility = string.Equals(key, "harnesses", StringComparison.OrdinalIgnoreCase) ? Visibility.Visible : Visibility.Collapsed;
        EngineTabPanel.Visibility = string.Equals(key, "models", StringComparison.OrdinalIgnoreCase) ? Visibility.Visible : Visibility.Collapsed;
        TrainingTabPanel.Visibility = string.Equals(key, "training", StringComparison.OrdinalIgnoreCase) ? Visibility.Visible : Visibility.Collapsed;
        ServerTabPanel.Visibility = string.Equals(key, "server", StringComparison.OrdinalIgnoreCase) ? Visibility.Visible : Visibility.Collapsed;
        ClusterTabPanel.Visibility = string.Equals(key, "cluster", StringComparison.OrdinalIgnoreCase) ? Visibility.Visible : Visibility.Collapsed;
        TestTabPanel.Visibility = string.Equals(key, "test", StringComparison.OrdinalIgnoreCase) ? Visibility.Visible : Visibility.Collapsed;
        GeneralTabPanel.Visibility = string.Equals(key, "general", StringComparison.OrdinalIgnoreCase) ? Visibility.Visible : Visibility.Collapsed;

        UpdateTabButtonStyles();
        SheetScrollViewer?.ScrollToHome();
        EnsureActiveTabVisible(immediate: false);

        if (_ofloPanelsWired)
        {
            if (string.Equals(key, "connect", StringComparison.OrdinalIgnoreCase)) ConnectTabPanel.RefreshFromConfig();
            else if (string.Equals(key, "harnesses", StringComparison.OrdinalIgnoreCase)) HarnessesTabPanel.RefreshView();
            else if (string.Equals(key, "models", StringComparison.OrdinalIgnoreCase)) EngineTabPanel.RefreshView();
            else if (string.Equals(key, "training", StringComparison.OrdinalIgnoreCase)) TrainingTabPanel.RefreshFromConfig();
            else if (string.Equals(key, "server", StringComparison.OrdinalIgnoreCase)) ServerTabPanel.RefreshView();
            else if (string.Equals(key, "cluster", StringComparison.OrdinalIgnoreCase)) ClusterTabPanel.RefreshView();
            else if (string.Equals(key, "test", StringComparison.OrdinalIgnoreCase)) TestTabPanel.RefreshStatus();
            else if (string.Equals(key, "general", StringComparison.OrdinalIgnoreCase))
            {
                RefreshEnvironmentDiscovery();
                RefreshProviderKeyPreviews();
                RefreshPricingCatalogStatus();
            }
        }
    }

    // ── Environment Auto-Discovery (6 runtime paths) ─────────────────────────

    private void RefreshEnvironmentDiscovery()
    {
        var effectiveSettings = BuildDraftSettingsFromInputs();
        EnvironmentDiscoveryReport? report = null;
        try
        {
            if (_discoveryOverride != null)
            {
                report = _discoveryOverride(effectiveSettings);
            }
            else
            {
                var svc = _envDiscovery ?? App.Instance?.EnvironmentDiscovery;
                if (svc != null)
                    report = svc.Discover(effectiveSettings);
            }
        }
        catch { }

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
            var row = new DockPanel
            {
                Margin = new Thickness(0, i == 0 ? 0 : 4, 0, 0)
            };

            (string badgeText, string bgKey, string borderKey, string fgKey) = item.Status switch
            {
                DiscoveryStatus.Verified => ("[ VERIFIED ]", "TintLocalBg", "SignalLocal", "SignalLocal"),
                DiscoveryStatus.AutoDetected => ("[ AUTO-DETECTED ]", "TintBlueBg", "SignalCloud", "SignalCloud"),
                _ => ("[ NOT FOUND ]", "SurfaceCard", "BorderHairline", "TextTertiary")
            };

            var badge = new Border
            {
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(0),
                Padding = new Thickness(6, 1, 6, 1),
                VerticalAlignment = VerticalAlignment.Center,
                Margin = new Thickness(8, 0, 0, 0)
            };
            badge.SetResourceReference(Border.BackgroundProperty, bgKey);
            badge.SetResourceReference(Border.BorderBrushProperty, borderKey);
            var badgeTb = new TextBlock { Text = badgeText, FontSize = 9.5 };
            badgeTb.SetResourceReference(StyleProperty, "TypeCaption");
            badgeTb.SetResourceReference(TextBlock.ForegroundProperty, fgKey);
            badge.Child = badgeTb;
            DockPanel.SetDock(badge, Dock.Right);
            row.Children.Add(badge);

            var left = new StackPanel { VerticalAlignment = VerticalAlignment.Center };
            var lbl = new TextBlock
            {
                Text = item.Label,
                FontSize = 11,
                FontWeight = FontWeights.SemiBold
            };
            lbl.SetResourceReference(StyleProperty, "TypeBody");
            left.Children.Add(lbl);

            string sub = string.IsNullOrWhiteSpace(item.Path) ? item.Detail : $"{item.Path}  ·  {item.Detail}";
            var pathTb = new TextBlock
            {
                Text = sub,
                ToolTip = string.IsNullOrWhiteSpace(item.Path) ? item.Detail : $"{item.Path}\n{item.Detail}",
                FontSize = 10,
                TextTrimming = TextTrimming.CharacterEllipsis
            };
            pathTb.SetResourceReference(StyleProperty, "TypeCaption");
            left.Children.Add(pathTb);

            row.Children.Add(left);
            EnvDiscoveryPanel.Children.Add(row);
        }
    }

    private void AutoDetectAll_Click(object sender, RoutedEventArgs e)
    {
        // Clear manual override boxes so zero-config auto-discovery runs cleanly across all 6 paths
        AntigravityBrainPathBox.Text = "";
        GraphifyPythonBox.Text = "";
        OllamaModelsDirBox.Text = "";
        TrainingDirBox.Text = "";
        ServerModeToolkitPathBox.Text = "";

        RefreshEnvironmentDiscovery();
        FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
        FeedbackText.Text = "Auto-detected all 6 runtime paths (click [ DONE ] to persist cleared overrides).";
    }

    // ── 6-Provider DPAPI API Keys ────────────────────────────────────────────

    private (PasswordBox Box, TextBlock MaskLabel, string DisplayName) ResolveProviderControls(CloudApiKeyProvider provider) => provider switch
    {
        CloudApiKeyProvider.Anthropic => (AnthropicKeyBox, AnthropicKeyMaskText, "Anthropic"),
        CloudApiKeyProvider.OpenAi => (OpenAiKeyBox, OpenAiKeyMaskText, "OpenAI"),
        CloudApiKeyProvider.Gemini => (GeminiKeyBox, GeminiKeyMaskText, "Gemini"),
        CloudApiKeyProvider.Xai => (XaiKeyBox, XaiKeyMaskText, "xAI"),
        CloudApiKeyProvider.OpenRouter => (OpenRouterKeyBox, OpenRouterKeyMaskText, "OpenRouter"),
        CloudApiKeyProvider.DeepSeek => (DeepSeekKeyBox, DeepSeekKeyMaskText, "DeepSeek"),
        _ => (AnthropicKeyBox, AnthropicKeyMaskText, provider.ToString())
    };

    private void ClearAllApiKeyInputs()
    {
        AnthropicKeyBox.Password = "";
        OpenAiKeyBox.Password = "";
        GeminiKeyBox.Password = "";
        XaiKeyBox.Password = "";
        OpenRouterKeyBox.Password = "";
        DeepSeekKeyBox.Password = "";
    }

    private void RefreshProviderKeyPreviews()
    {
        var store = _settingsStore ?? App.Instance?.SettingsStore;
        foreach (CloudApiKeyProvider provider in Enum.GetValues(typeof(CloudApiKeyProvider)))
        {
            var (_, maskLabel, _) = ResolveProviderControls(provider);
            string masked = store?.GetMaskedProviderKey(provider) ?? "";
            if (!string.IsNullOrWhiteSpace(masked))
            {
                maskLabel.Text = $"[ SAVED: {masked} ]";
                maskLabel.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
            }
            else
            {
                maskLabel.Text = "[ NOT SET ]";
                maskLabel.SetResourceReference(TextBlock.ForegroundProperty, "TextTertiary");
            }
        }
    }

    private void SaveProviderKey_Click(object sender, RoutedEventArgs e)
    {
        var store = _settingsStore ?? App.Instance?.SettingsStore;
        if (store == null || sender is not FrameworkElement fe || fe.Tag is not string tag) return;
        if (!Enum.TryParse<CloudApiKeyProvider>(tag, ignoreCase: true, out var provider)) return;

        var (box, _, displayName) = ResolveProviderControls(provider);
        string raw = (box.Password ?? "").Trim();
        if (string.IsNullOrWhiteSpace(raw))
        {
            FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "SignalWarning");
            FeedbackText.Text = $"Enter a {displayName} API key first, or click [ CLEAR ] to remove an existing key.";
            return;
        }

        store.SetProviderApiKey(provider, raw);
        box.Password = "";
        RefreshProviderKeyPreviews();
        FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
        FeedbackText.Text = $"Saved {displayName} API key (Windows DPAPI encrypted).";
    }

    private void ClearProviderKey_Click(object sender, RoutedEventArgs e)
    {
        var store = _settingsStore ?? App.Instance?.SettingsStore;
        if (store == null || sender is not FrameworkElement fe || fe.Tag is not string tag) return;
        if (!Enum.TryParse<CloudApiKeyProvider>(tag, ignoreCase: true, out var provider)) return;

        var (box, _, displayName) = ResolveProviderControls(provider);
        store.ClearProviderApiKey(provider);
        box.Password = "";
        RefreshProviderKeyPreviews();
        FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
        FeedbackText.Text = $"Cleared {displayName} API key from DPAPI store.";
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
        bool hasPairedServer = cfg != null
            && (cfg.Role == OfloRole.Client || (cfg.Role == OfloRole.Cluster && !OfloConfigStore.IsClusterServer(cfg)))
            && cfg.LanHost != null
            && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip);

        if (SyncServerUpdateBtn != null)
            SyncServerUpdateBtn.Visibility = hasPairedServer ? Visibility.Visible : Visibility.Collapsed;

        if (ServerUpdateSyncStatusText != null)
        {
            if (hasPairedServer)
            {
                string serverLabel = string.IsNullOrWhiteSpace(cfg!.LanHost!.HostName)
                    ? cfg.LanHost.Ip
                    : $"{cfg.LanHost.HostName} ({cfg.LanHost.Ip})";
                string peerMsg = !string.IsNullOrWhiteSpace(updater?.PeerSyncStatusMessage)
                    ? updater!.PeerSyncStatusMessage
                    : $"Paired Server PC: {serverLabel} — automatically synced over LAN/Ethernet whenever Host PC updates.";
                ServerUpdateSyncStatusText.Text = $"[SERVER PC] {peerMsg}";
                ServerUpdateSyncStatusText.Visibility = Visibility.Visible;
            }
            else
            {
                ServerUpdateSyncStatusText.Text = "";
                ServerUpdateSyncStatusText.Visibility = Visibility.Collapsed;
            }
        }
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
            var res = await updater.CheckAndApplyUpdateAsync(forceManual: true, CancellationToken.None);
            string feedback = res.Message;
            bool ok = res.Ok;
            if (!res.RestartInitiated && SyncServerUpdateBtn?.Visibility == Visibility.Visible)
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
            ServerUpdateSyncStatusText.Text = $"[SERVER PC] Packaging and pushing Oflo v{updater.CurrentVersion} over LAN/Ethernet...";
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

    private AppSettings BuildDraftSettingsFromInputs()
    {
        int.TryParse(CloudIntervalBox.Text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int cInt);
        int.TryParse(GhIntervalBox.Text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int gInt);
        return _working with
        {
            ThemePreference = _selectedThemePref,
            ExpandIdleSlots = ExpandIdleSlotsBox.IsChecked == true,
            AutoUpdateEnabled = AutoUpdateEnabledBox.IsChecked != false,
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
        EngineTabPanel.TryCommitPendingLocalChanges();
        ServerTabPanel.TryCommitPendingLocalChanges();
        ClusterTabPanel.TryCommitPendingLocalChanges();

        if (_settingsStore != null)
        {
            _working = BuildDraftSettingsFromInputs();
            _settingsStore.SaveSettings(_working);

            // Persist any newly typed provider API keys before dismissing
            foreach (CloudApiKeyProvider provider in Enum.GetValues(typeof(CloudApiKeyProvider)))
            {
                var (box, _, _) = ResolveProviderControls(provider);
                string typed = (box.Password ?? "").Trim();
                if (!string.IsNullOrWhiteSpace(typed))
                {
                    _settingsStore.SetProviderApiKey(provider, typed);
                    box.Password = "";
                }
            }

            if (_ofloConfigStore != null)
            {
                string nextOllamaDir = (OllamaModelsDirBox.Text ?? "").Trim();
                string nextTrainDir = (TrainingDirBox.Text ?? "").Trim();
                var curOflo = _ofloConfigStore.Load();
                if (!string.Equals(curOflo.OllamaModelsDir ?? "", nextOllamaDir, StringComparison.Ordinal)
                    || !string.Equals(curOflo.TrainingDir ?? "", nextTrainDir, StringComparison.Ordinal))
                {
                    var savedOflo = _ofloConfigStore.Save(curOflo with
                    {
                        OllamaModelsDir = nextOllamaDir,
                        TrainingDir = nextTrainDir
                    });
                    OfloConfigChanged?.Invoke(savedOflo);
                }
            }

            ThemeManager.Instance.SetUserPreference(_working.ThemePreference);
            SettingsSaved?.Invoke(_working);
            if (_cloudCoord != null) _ = _cloudCoord.RefreshAsync();
        }
        Dismiss();
    }

    private void Cancel_Click(object sender, RoutedEventArgs e)
    {
        ThemeManager.Instance.SetUserPreference(_originalThemePref);
        if (_settingsStore != null && !string.Equals(_working.ThemePreference, _originalThemePref, StringComparison.OrdinalIgnoreCase))
        {
            _working = _working with { ThemePreference = _originalThemePref };
            _settingsStore.SaveSettings(_working);
        }
        Dismiss();
    }

    private void Scrim_MouseLeftButtonDown(object sender, MouseButtonEventArgs e) => SaveAndClose_Click(sender, e);
    private void SheetCard_MouseLeftButtonDown(object sender, MouseButtonEventArgs e) => e.Handled = true;
}
