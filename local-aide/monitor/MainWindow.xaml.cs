using System;
using System.ComponentModel;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Shapes;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Motion;
using LocalAideMonitor.Services;
using LocalAideMonitor.Services.Collectors;
using LocalAideMonitor.Theming;

namespace LocalAideMonitor;

public partial class MainWindow : Window
{
    public static readonly RoutedCommand NavCommand = new();
    public static readonly RoutedCommand ToggleSidebarCommand = new();
    public static readonly RoutedCommand OpenSettingsCommand = new();
    public static readonly RoutedCommand RefreshCommand = new();
    public static readonly RoutedCommand ToggleMiniBarCommand = new();
    public static readonly RoutedCommand EscapeCommand = new();

    private readonly StatsPoller _poller;
    private readonly SettingsStore? _settingsStore;
    private readonly CloudTelemetryCoordinator? _cloudCoord;
    private readonly GitHubCollector? _githubCollector;
    private readonly JStackWorkflowCoordinator? _workflowCoord;
    private OfloConfigStore? _ofloConfigStore;

    private readonly SpringChannel _navPillY;
    private readonly SpringChannel _sidebarWidthSpring;

    private NavSection _activeSection = NavSection.Workflow;
    private TimeWindow _activeWindow = TimeWindow.Days7;
    private bool _sidebarCollapsed;
    private bool _manualSidebarOverride;
    private bool _allowRealClose;

    private CloudDashboardSnapshot _lastCloudSnap = CloudDashboardSnapshot.Empty;
    private GitHubSnapshot _lastGitHubSnap = GitHubSnapshot.Empty;

    public MainWindow(
        StatsPoller poller,
        SettingsStore? settingsStore = null,
        CloudTelemetryCoordinator? cloudCoord = null,
        GitHubCollector? githubCollector = null,
        JStackWorkflowCoordinator? workflowCoord = null)
    {
        InitializeComponent();
        _poller = poller;
        _settingsStore = settingsStore;
        _cloudCoord = cloudCoord;
        _githubCollector = githubCollector;
        _workflowCoord = workflowCoord;

        ThemeManager.Instance.RegisterWindow(this, BackdropKind.None);
        ThemeManager.Instance.ThemeChanged += _ => Dispatcher.BeginInvoke(new Action(UpdateThemeToggleLabel));
        UpdateThemeToggleLabel();
        BrandVersionText.Text = FormatBrandVersionLabel(AutoUpdateService.ResolveCurrentAssemblyVersion());

        _navPillY = new SpringChannel(0.0, y => ActiveNavPillTransform.Y = y, SpringSpec.Indicator, 0.05, 0.05);
        _sidebarWidthSpring = new SpringChannel(206.0, w => SidebarColumn.Width = new GridLength(Math.Max(58.0, w)), SpringSpec.UiDefault, 0.2, 0.5);

        LocalPanel.AttachPoller(_poller);
        LocalPanel.OpenTrainingScheduleSettingsRequested += () => OpenSettings("training");
        if (_workflowCoord != null)
        {
            WorkflowPanel.AttachCoordinator(_workflowCoord);
            _workflowCoord.SnapshotUpdated += snap => Dispatcher.BeginInvoke(new Action(() => WorkflowPanel.RenderFleet(snap)));
            WorkflowPanel.RenderFleet(_workflowCoord.Latest);
        }

        if (_settingsStore != null)
        {
            var initSettings = _settingsStore.LoadSettings();
            WorkflowPanel.SetExpandIdleSlots(initSettings.ExpandIdleSlots);
        }

        WorkflowPanel.PopOutRequested += tab => (System.Windows.Application.Current as App)?.OpenChatVisualizerWindow(tab);
        WorkflowPanel.OpenTrainingScheduleRequested += () => OpenSettings("training");
        SettingsOverlay.SettingsSaved += s =>
        {
            WorkflowPanel.SetExpandIdleSlots(s.ExpandIdleSlots);
            UpdateThemeToggleLabel();
        };
        SettingsOverlay.OfloConfigChanged += cfg =>
        {
            UpdateSidebarRoleBadge(cfg);
        };
        SettingsOverlay.OpenTrainingDashboardRequested += () =>
        {
            NavigateTo(NavSection.Local);
            LocalPanel.SetSubView(LocalSubView.Training, userInitiated: true);
        };

        TimeWindowSegmented.SetItems("Today", "7d", "30d", "All");
        TimeWindowSegmented.SelectIndex(1, raiseEvent: false);
        TimeWindowSegmented.SelectionChanged += idx =>
        {
            _activeWindow = idx switch
            {
                0 => TimeWindow.Today,
                1 => TimeWindow.Days7,
                2 => TimeWindow.Days30,
                _ => TimeWindow.AllTime
            };
            RenderCloudAndGitHub();
        };

        OverviewPanel.NavigateRequested += sec => NavigateTo(sec);
        OverviewPanel.TimeWindowSelected += win =>
        {
            _activeWindow = win;
            int idx = win switch
            {
                TimeWindow.Today => 0,
                TimeWindow.Days7 => 1,
                TimeWindow.Days30 => 2,
                _ => 3
            };
            TimeWindowSegmented.SelectIndex(idx, raiseEvent: false);
            RenderCloudAndGitHub();
        };
        GitHubPanel.RefreshRequested += async () =>
        {
            if (_githubCollector != null)
                await _githubCollector.RefreshAsync();
        };

        WireCommands();

        _poller.SnapshotUpdated += snap => Dispatcher.BeginInvoke(new Action(() => OnLocalSnapshot(snap)));
        if (_cloudCoord != null)
        {
            _lastCloudSnap = _cloudCoord.Latest;
            _cloudCoord.SnapshotUpdated += snap => Dispatcher.BeginInvoke(new Action(() =>
            {
                _lastCloudSnap = snap;
                RenderCloudAndGitHub();
            }));
        }
        if (_githubCollector != null)
        {
            _lastGitHubSnap = _githubCollector.Latest;
            _githubCollector.SnapshotUpdated += snap => Dispatcher.BeginInvoke(new Action(() =>
            {
                _lastGitHubSnap = snap;
                RenderCloudAndGitHub();
            }));
        }

        IsVisibleChanged += (_, _) => _workflowCoord?.SetWindowVisibility(IsVisible);
        Closed += (_, _) =>
        {
            if (_ofloConfigStore != null)
                _ofloConfigStore.ConfigChanged -= OnOfloStoreConfigChanged;
        };

        UpdateSidebarRoleBadge(OfloConfig.Default);
        ApplySection(animate: false);
        RenderCloudAndGitHub();
    }

    public static string FormatCount(long n) => Formatters.FormatCount(n);

    public void NavigateTo(NavSection section)
    {
        _activeSection = section;
        ApplySection(animate: true);
    }

    public void ConfigureOflo(
        OfloConfigStore configStore,
        LanDiscoveryService? discoveryService = null,
        LanPairingManager? pairingManager = null,
        OfloControlClient? controlClient = null,
        HarnessRegistryService? harnessRegistry = null,
        OllamaCatalogService? ollamaCatalog = null,
        EngineOrchestratorService? engineOrchestrator = null,
        TrainingOrchestratorService? trainingOrchestrator = null,
        Func<long>? gpuVramMbProvider = null,
        EnvironmentDiscoveryService? envDiscovery = null,
        ModelPricingService? pricingService = null,
        LiteLlmPricingCatalogService? pricingCatalog = null,
        ServerModeController? serverModeController = null,
        GitHubAuthService? githubAuth = null,
        ClusterDaemonService? clusterDaemonService = null)
    {
        if (configStore == null) throw new ArgumentNullException(nameof(configStore));

        Func<long> vramProvider = gpuVramMbProvider ?? (() =>
        {
            long observed = _poller.Latest?.Gpu?.Available == true ? _poller.Latest.Gpu.VramTotalMb : 0;
            return observed > 0 ? observed : OllamaCatalogService.ProbeLocalGpuTotalVramMb();
        });

        SettingsOverlay.ConfigureOflo(
            configStore: configStore,
            discoveryService: discoveryService,
            pairingManager: pairingManager,
            controlClient: controlClient,
            harnessRegistry: harnessRegistry,
            ollamaCatalog: ollamaCatalog,
            engineOrchestrator: engineOrchestrator,
            gpuVramMbProvider: vramProvider,
            envDiscovery: envDiscovery,
            pricingService: pricingService,
            pricingCatalog: pricingCatalog,
            serverModeController: serverModeController,
            trainingOrchestrator: trainingOrchestrator,
            clusterDaemonService: clusterDaemonService);

        if (_ofloConfigStore != null)
            _ofloConfigStore.ConfigChanged -= OnOfloStoreConfigChanged;
        _ofloConfigStore = configStore;
        _ofloConfigStore.ConfigChanged += OnOfloStoreConfigChanged;

        var loadedCfg = configStore.Load();
        UpdateSidebarRoleBadge(loadedCfg);

        CloudPanel.ConfigureOflo(configStore);
        if (githubAuth != null)
        {
            GitHubPanel.ConfigureAuth(githubAuth);
        }

        if (trainingOrchestrator != null)
        {
            LocalPanel.ConfigureOflo(configStore, trainingOrchestrator);
        }
    }

    public void SetLocalSubView(LocalSubView subView) => LocalPanel.SetSubView(subView);

    public void SelectSettingsTab(string tabName) => SettingsOverlay.SelectTab(tabName);

    public void DismissSettings() => SettingsOverlay.Dismiss();

    public void SnapSettingsAnimationsImmediate() => SettingsOverlay.SnapAnimationsImmediate();

    public void ApplySnapshotForRender(StatsSnapshot snap) => OnLocalSnapshot(snap);

    public void RenderWorkflowForCapture(WorkflowFleetSnapshot fleet) => WorkflowPanel.RenderFleet(fleet);

    public void RenderCloudAndGitHubForCapture(CloudDashboardSnapshot cloudSnap, GitHubSnapshot ghSnap)
    {
        _lastCloudSnap = cloudSnap;
        _lastGitHubSnap = ghSnap;
        RenderCloudAndGitHub();
    }

    public void SetGitHubAuthPreviewForCapture(GitHubAuthState? state) => GitHubPanel.SetAuthStateForPreview(state);

    public Views.SettingsSheet SettingsModal => SettingsOverlay;

    public void SetWorkflowViewMode(WorkflowViewMode mode) => WorkflowPanel.SetViewMode(mode);

    public void OpenSettings(string? initialTab = null)
    {
        if (_settingsStore != null && _cloudCoord != null)
        {
            SettingsOverlay.Open(_settingsStore, _cloudCoord);
            if (!string.IsNullOrWhiteSpace(initialTab))
                SettingsOverlay.SelectTab(initialTab);
        }
    }

    internal void AllowRealClose() => _allowRealClose = true;

    protected override void OnClosing(CancelEventArgs e)
    {
        if (_allowRealClose)
        {
            base.OnClosing(e);
            return;
        }
        e.Cancel = true;
        Hide();
    }

    private void WireCommands()
    {
        CommandBindings.Add(new CommandBinding(NavCommand, (_, args) =>
        {
            if (args.Parameter is string s && Enum.TryParse<NavSection>(s, out var sec))
                NavigateTo(sec);
        }));
        CommandBindings.Add(new CommandBinding(ToggleSidebarCommand, (_, _) =>
        {
            _manualSidebarOverride = true;
            SetSidebarCollapsed(!_sidebarCollapsed, animate: true);
        }));
        CommandBindings.Add(new CommandBinding(OpenSettingsCommand, (_, _) => OpenSettings()));
        CommandBindings.Add(new CommandBinding(RefreshCommand, async (_, _) => await RefreshAllAsync()));
        CommandBindings.Add(new CommandBinding(ToggleMiniBarCommand, (_, _) => (System.Windows.Application.Current as App)?.ToggleMiniBar()));
        CommandBindings.Add(new CommandBinding(EscapeCommand, (_, _) =>
        {
            if (SettingsOverlay.Visibility == Visibility.Visible)
                SettingsOverlay.Dismiss();
        }));
    }

    private void NavWorkflow_Click(object sender, RoutedEventArgs e) => NavigateTo(NavSection.Workflow);
    private void NavOverview_Click(object sender, RoutedEventArgs e) => NavigateTo(NavSection.Overview);
    private void NavLocal_Click(object sender, RoutedEventArgs e) => NavigateTo(NavSection.Local);
    private void NavCloud_Click(object sender, RoutedEventArgs e) => NavigateTo(NavSection.Cloud);
    private void NavGitHub_Click(object sender, RoutedEventArgs e) => NavigateTo(NavSection.GitHub);
    private void SettingsButton_Click(object sender, RoutedEventArgs e) => OpenSettings();
    private void SidebarRoleButton_Click(object sender, RoutedEventArgs e) => OpenSettings("connect");
    private void MiniBarButton_Click(object sender, RoutedEventArgs e) => (System.Windows.Application.Current as App)?.ToggleMiniBar();

    private void OnOfloStoreConfigChanged(OfloConfig cfg)
    {
        Dispatcher.BeginInvoke(new Action(() => UpdateSidebarRoleBadge(cfg)));
    }

    private void UpdateSidebarRoleBadge(OfloConfig cfg)
    {
        if (cfg.Role == OfloRole.Cluster)
        {
            bool isServer = OfloConfigStore.IsClusterServer(cfg);
            if (isServer)
            {
                SidebarRoleText.Text = "ROLE: CLUSTER SERVER";
                SidebarRoleBtn.SetResourceReference(Control.BorderBrushProperty, "SignalLocal");
                SidebarRoleBtn.SetResourceReference(Control.ForegroundProperty, "SignalLocal");
                SidebarRoleBtn.ToolTip = "This PC is the Main Server PC for LAN Cluster (:11438). Dictates unified models & coordinates the cluster pool.";
            }
            else
            {
                bool paired = OfloConfigStore.ResolveEngineTargetMode(cfg) == EngineTargetMode.ClientPaired;
                bool contrib = cfg.Cluster?.ContributeHostHardware == true;
                SidebarRoleText.Text = contrib ? "ROLE: CLUSTER HOST (POOL)" : "ROLE: CLUSTER HOST";
                SidebarRoleBtn.SetResourceReference(Control.BorderBrushProperty, paired ? "SignalLocal" : "SignalWarning");
                SidebarRoleBtn.SetResourceReference(Control.ForegroundProperty, paired ? "SignalLocal" : "SignalWarning");
                string serverNote = paired && cfg.LanHost != null
                    ? $"Connected to Main Server PC {cfg.LanHost.Ip}"
                    : "Not paired to Main Server PC yet";
                string contribNote = contrib
                    ? "Contributing local GPU & RAM to cluster pool."
                    : "Consume-only (showing Server PC + cluster-only GPUs only).";
                SidebarRoleBtn.ToolTip = $"Cluster Workstation Host — {serverNote}. {contribNote}";
            }
        }
        else if (cfg.Role == OfloRole.Host)
        {
            SidebarRoleText.Text = "ROLE: GPU SERVER";
            SidebarRoleBtn.SetResourceReference(Control.BorderBrushProperty, "SignalLocal");
            SidebarRoleBtn.SetResourceReference(Control.ForegroundProperty, "SignalLocal");
            SidebarRoleBtn.ToolTip = "This PC is GPU SERVER (:11435). Click to open Connect settings & pairing PIN.";
        }
        else if (cfg.Role == OfloRole.Client)
        {
            bool paired = cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip);
            SidebarRoleText.Text = "ROLE: CLIENT PC";
            SidebarRoleBtn.SetResourceReference(Control.BorderBrushProperty, paired ? "SignalLocal" : "SignalWarning");
            SidebarRoleBtn.SetResourceReference(Control.ForegroundProperty, paired ? "SignalLocal" : "SignalWarning");
            SidebarRoleBtn.ToolTip = paired
                ? $"This PC is CLIENT PC connected to GPU Server {cfg.LanHost!.Ip}. Click to manage connection."
                : "This PC is CLIENT PC (unpaired). Click to scan LAN & connect to your GPU Server.";
        }
        else
        {
            SidebarRoleText.Text = "ROLE: THIS PC ONLY";
            SidebarRoleBtn.SetResourceReference(Control.BorderBrushProperty, "BorderStrong");
            SidebarRoleBtn.SetResourceReference(Control.ForegroundProperty, "TextPrimary");
            SidebarRoleBtn.ToolTip = "This PC is THIS PC ONLY on 127.0.0.1. Click to switch to GPU SERVER or CLIENT PC.";
        }
    }

    private void ThemeQuickToggle_Click(object sender, RoutedEventArgs e)
    {
        string next = ThemeManager.Instance.IsDark ? "light" : "dark";
        ThemeManager.Instance.SetUserPreference(next);
        if (_settingsStore != null)
        {
            var cur = _settingsStore.LoadSettings();
            _settingsStore.SaveSettings(cur with { ThemePreference = next });
        }
        UpdateThemeToggleLabel();
    }

    private void UpdateThemeToggleLabel()
    {
        ThemeQuickToggleBtn.Content = ThemeManager.Instance.IsDark ? "[DARK]" : "[PAPER]";
    }

    public static string FormatBrandVersionLabel(string? rawVersion)
    {
        string normalized = AutoUpdateService.NormalizeSemVer(rawVersion);
        if (normalized == "0.0.0")
            normalized = AutoUpdateService.ResolveCurrentAssemblyVersion();
        return $"[v{normalized}]";
    }

    private async void RefreshButton_Click(object sender, RoutedEventArgs e) => await RefreshAllAsync();

    private async Task RefreshAllAsync()
    {
        // Bug 5 fix: use coalesced RequestSyncAsync(forceRefresh: true) so repeated clicks never drop
        var t1 = _poller.RequestSyncAsync(forceRefresh: true);
        var t2 = _cloudCoord != null ? _cloudCoord.RefreshAsync() : Task.CompletedTask;
        var t3 = _githubCollector != null ? _githubCollector.RefreshAsync() : Task.CompletedTask;
        var t4 = _workflowCoord != null ? _workflowCoord.PollOnceAsync() : Task.CompletedTask;
        await Task.WhenAll(t1, t2, t3, t4);
    }

    private void SidebarToggle_Click(object sender, RoutedEventArgs e)
    {
        _manualSidebarOverride = true;
        SetSidebarCollapsed(!_sidebarCollapsed, animate: true);
    }

    private void MainWindow_SizeChanged(object sender, SizeChangedEventArgs e)
    {
        if (_manualSidebarOverride) return;
        bool shouldCollapse = ActualWidth < 960;
        if (shouldCollapse != _sidebarCollapsed)
            SetSidebarCollapsed(shouldCollapse, animate: true);
    }

    private void SetSidebarCollapsed(bool collapsed, bool animate)
    {
        _sidebarCollapsed = collapsed;
        double targetW = collapsed ? 62.0 : 206.0;
        if (animate) _sidebarWidthSpring.SetTarget(targetW, SpringSpec.UiDefault);
        else _sidebarWidthSpring.SetImmediate(targetW);

        var vis = collapsed ? Visibility.Collapsed : Visibility.Visible;
        BrandTitleGroup.Visibility = vis;
        NavWorkflowLabel.Visibility = vis;
        NavOverviewLabel.Visibility = vis;
        NavLocalLabel.Visibility = vis;
        NavCloudLabel.Visibility = vis;
        NavGitHubLabel.Visibility = vis;
        SidebarStatusCard.Visibility = vis;
    }

    private void ApplySection(bool animate)
    {
        WorkflowPanel.Visibility = _activeSection == NavSection.Workflow ? Visibility.Visible : Visibility.Collapsed;
        OverviewPanel.Visibility = _activeSection == NavSection.Overview ? Visibility.Visible : Visibility.Collapsed;
        LocalPanel.Visibility = _activeSection == NavSection.Local ? Visibility.Visible : Visibility.Collapsed;
        CloudPanel.Visibility = _activeSection == NavSection.Cloud ? Visibility.Visible : Visibility.Collapsed;
        GitHubPanel.Visibility = _activeSection == NavSection.GitHub ? Visibility.Visible : Visibility.Collapsed;

        // TimeWindow segmented picker applies to Overview, Cloud, and GitHub (Workflow & Local are real-time)
        TimeWindowSegmented.Visibility = (_activeSection == NavSection.Local || _activeSection == NavSection.Workflow)
            ? Visibility.Collapsed
            : Visibility.Visible;

        (PageTitleText.Text, PageSubtitleText.Text) = _activeSection switch
        {
            NavSection.Workflow => ("OFLO WORKFLOW", "Live cloud lead, dynamic local-aide slots, 0-LLM tools & per-chat Graphify"),
            NavSection.Local => ("LOCAL LLMS & TRAINING", "Local GPU inference slots, scheduled multi-method training (SFT / GRPO / DPO) & saved loss history"),
            NavSection.Cloud => ("CLOUD AI USAGE", "Connected AI harnesses — per-harness token breakdown & real API value"),
            NavSection.GitHub => ("GITHUB ACTIVITY", "Pushes, commits & pull requests across repositories"),
            _ => ("OVERVIEW", "Unified Local vs. Cloud token share, streaks & GitHub pulse")
        };

        var buttons = new[] { NavWorkflowButton, NavOverviewButton, NavLocalButton, NavCloudButton, NavGitHubButton };
        int idx = (int)_activeSection;
        for (int i = 0; i < buttons.Length; i++)
        {
            bool active = i == idx;
            buttons[i].FontWeight = active ? FontWeights.Bold : FontWeights.SemiBold;
            buttons[i].SetResourceReference(Control.ForegroundProperty, active ? "TextPrimary" : "TextSecondary");
        }

        double pillTargetY = idx * 40.0;
        if (animate) _navPillY.SetTarget(pillTargetY, SpringSpec.Indicator);
        else _navPillY.SetImmediate(pillTargetY);
    }

    private void OnLocalSnapshot(StatsSnapshot s)
    {
        LocalPanel.RenderSnapshot(s);
        OverviewPanel.UpdateLocalSnapshot(s);
        WorkflowPanel.UpdateClusterStatus(
            _poller.LatestClusterStatus ?? _poller.LatestLocalClusterStatus,
            s.Gpu,
            _ofloConfigStore?.Load().MachineName,
            s.ActiveSlots,
            s.MaxSlots);

        if (s.ActiveSlots > 0)
        {
            SidebarLocalBadge.Visibility = Visibility.Visible;
            SidebarLocalBadgeText.Text = $"{s.ActiveSlots}/{s.MaxSlots}";
        }
        else
        {
            SidebarLocalBadge.Visibility = Visibility.Collapsed;
        }

        var trainState = (s.TrainingStatus?.State ?? "idle").Trim().ToLowerInvariant();
        bool isTraining = trainState == "running" || trainState == "evaluating";
        bool hostReachable = StatsPoller.IsRemoteHostSnapshot(s)
            || (s.Source ?? "").StartsWith("serverpc", StringComparison.OrdinalIgnoreCase);

        if (isTraining || s.ActiveLocked)
        {
            SideDot.SetResourceReference(Shape.FillProperty, "SignalCloud");
            SideServerText.Text = "GPU Training";
        }
        else if (s.PausedForQuery && s.ServerOnline)
        {
            SideDot.SetResourceReference(Shape.FillProperty, "SignalWarning");
            SideServerText.Text = "Training Paused (Query)";
        }
        else if (s.ServerOnline)
        {
            SideDot.SetResourceReference(Shape.FillProperty, "SignalLocal");
            SideServerText.Text = "GPU Online";
        }
        else if (hostReachable)
        {
            SideDot.SetResourceReference(Shape.FillProperty, "SignalWarning");
            SideServerText.Text = "Engine Paused";
        }
        else
        {
            SideDot.SetResourceReference(Shape.FillProperty, "SignalDanger");
            SideServerText.Text = "GPU Offline";
        }

        SideLiveMetrics.Text = $"{s.ActiveSlots}/{s.MaxSlots} slots · {s.CurrentTps:0.0} t/s";
        var contribNodes = s.ContributingNodes;
        if (contribNodes != null && contribNodes.Count > 1 && s.Gpu.Available)
        {
            SideGpuMetrics.Text = $"Pool {contribNodes.Count} GPUs · {s.Gpu.UtilizationPct}% · {s.Gpu.VramTotalMb / 1024.0:0.#}GB";
            SideGpuMetrics.ToolTip = Views.LocalInferenceView.FormatContributingNodesSummary(contribNodes, s.Gpu);
        }
        else if (contribNodes != null && contribNodes.Count == 1 && s.Gpu.Available)
        {
            SideGpuMetrics.Text = $"GPU {s.Gpu.UtilizationPct}% · {s.Gpu.VramTotalMb / 1024.0:0.#}GB";
            SideGpuMetrics.ToolTip = Views.LocalInferenceView.FormatContributingNodesSummary(contribNodes, s.Gpu);
        }
        else if (!s.Gpu.Available
                 && !string.IsNullOrWhiteSpace(s.Gpu.Name)
                 && !string.Equals(s.Gpu.Name, "Unavailable", StringComparison.OrdinalIgnoreCase))
        {
            SideGpuMetrics.Text = s.Gpu.Name;
            SideGpuMetrics.ToolTip = s.Gpu.Name;
        }
        else
        {
            SideGpuMetrics.Text = s.Gpu.Available ? $"GPU {s.Gpu.UtilizationPct}% · {s.Gpu.TempC:0.#}°C" : "GPU unavailable";
            SideGpuMetrics.ToolTip = null;
        }
    }

    private void RenderCloudAndGitHub()
    {
        OverviewPanel.Render(_lastCloudSnap, _lastGitHubSnap, _activeWindow);
        CloudPanel.Render(_lastCloudSnap, _activeWindow);
        GitHubPanel.Render(_lastGitHubSnap, _activeWindow, _lastCloudSnap);
    }
}
