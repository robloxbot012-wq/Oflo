using System;
using System.ComponentModel;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Animation;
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
    private OfloControlClient? _controlClient;

    private readonly SpringChannel _sidebarWidthSpring;
    private readonly FluidGlassLensController _navLens;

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

        ThemeManager.Instance.RegisterWindow(this, BackdropKind.Tabbed);
        ThemeManager.Instance.ThemeChanged += _ => Dispatcher.BeginInvoke(new Action(UpdateThemeToggleLabel));
        UpdateThemeToggleLabel();
        BrandVersionText.Text = FormatBrandVersionLabel(AutoUpdateService.ResolveCurrentAssemblyVersion());

        _navLens = new FluidGlassLensController(ActiveNavPill, FluidLensAxis.Vertical, animateWidth: false, glareElement: ActiveNavPillGlare);
        _sidebarWidthSpring = new SpringChannel(232.0, w => SidebarColumn.Width = new GridLength(Math.Max(74.0, w)), SpringSpec.UiDefault, 0.2, 0.5);
        AddHandler(UIElement.PreviewMouseWheelEvent, new MouseWheelEventHandler(OnGlobalPreviewMouseWheel), handledEventsToo: false);
        SettingsOverlay.IsVisibleChanged += (_, _) =>
        {
            if (SettingsOverlay.Visibility != Visibility.Visible)
                MoveNavPillToButton(GetActiveSectionButton(), animate: true);
        };

        LocalPanel.AttachPoller(_poller);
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
            if (ThemeManager.Instance.IsHeadlessCapture)
                RenderCloudAndGitHub();
            else
                Dispatcher.BeginInvoke(new Action(RenderCloudAndGitHub), System.Windows.Threading.DispatcherPriority.Loaded);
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
        GgufModelCatalog? modelCatalog = null,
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
        _controlClient = controlClient;

        Func<long> vramProvider = gpuVramMbProvider ?? (() =>
        {
            long observed = _poller.Latest?.Gpu?.Available == true ? _poller.Latest.Gpu.VramTotalMb : 0;
            return observed > 0 ? observed : GgufModelCatalog.ProbeLocalGpuTotalVramMb();
        });

        SettingsOverlay.ConfigureOflo(
            configStore: configStore,
            discoveryService: discoveryService,
            pairingManager: pairingManager,
            controlClient: controlClient,
            harnessRegistry: harnessRegistry,
            modelCatalog: modelCatalog,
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

    public void OpenSettings(string? initialTab = null)
    {
        if (_settingsStore != null && _cloudCoord != null)
        {
            MoveNavPillToButton(SettingsBtn, animate: true);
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
    private void SidebarRoleButton_Click(object sender, RoutedEventArgs e) => OpenSettings("network");

    private void OnOfloStoreConfigChanged(OfloConfig cfg)
    {
        Dispatcher.BeginInvoke(new Action(() => UpdateSidebarRoleBadge(cfg)));
    }

    private void UpdateSidebarRoleBadge(OfloConfig cfg)
    {
        SidebarRoleBtn.SetResourceReference(Control.BorderBrushProperty, "BorderHairline");
        if (cfg.Role == OfloRole.Cluster)
        {
            bool isServer = OfloConfigStore.IsClusterServer(cfg);
            if (isServer)
            {
                SidebarRoleText.Text = "Cluster Server";
                SidebarRoleBtn.SetResourceReference(Control.ForegroundProperty, "SignalLocal");
                SidebarRoleBtn.ToolTip = "Main Server for Multi-Node GPU Pool (:11438).";
            }
            else
            {
                bool paired = OfloConfigStore.ResolveEngineTargetMode(cfg) == EngineTargetMode.ClientPaired;
                bool contrib = cfg.Cluster?.ContributeHostHardware == true;
                var health = App.Instance?.StatsPoller?.LatestConnectionHealth;
                string activeIp = !string.IsNullOrWhiteSpace(health?.ActiveServerIp)
                    ? health!.ActiveServerIp
                    : (cfg.LanHost?.Ip ?? "");
                var connState = !paired
                    ? ClusterConnectionState.Unpaired
                    : (health?.State ?? ClusterConnectionState.Connecting);
                string tone = connState switch
                {
                    ClusterConnectionState.Connected => "SignalLocal",
                    ClusterConnectionState.Degraded or ClusterConnectionState.Reconnecting or ClusterConnectionState.Connecting => "SignalWarning",
                    ClusterConnectionState.Disconnected or ClusterConnectionState.AuthRejected => "SignalDanger",
                    _ => "SignalWarning"
                };
                string baseLabel = contrib ? "Cluster Host (Pool)" : "Cluster Host";
                SidebarRoleText.Text = connState switch
                {
                    ClusterConnectionState.Connected => baseLabel,
                    ClusterConnectionState.Degraded when health?.RouterReachable == false => $"{baseLabel} · :{health.ActiveRouterPort} Unreachable",
                    ClusterConnectionState.Degraded => $"{baseLabel} · Syncing",
                    ClusterConnectionState.Reconnecting => $"{baseLabel} · Reconnecting",
                    ClusterConnectionState.Disconnected => $"{baseLabel} · Offline",
                    ClusterConnectionState.AuthRejected => $"{baseLabel} · Re-pair",
                    _ => baseLabel
                };
                SidebarRoleBtn.SetResourceReference(Control.ForegroundProperty, tone);
                SidebarRoleBtn.ToolTip = connState switch
                {
                    ClusterConnectionState.Connected => $"Connected to Main Server {activeIp} ({health?.ActiveLinkClass ?? "LAN"})",
                    ClusterConnectionState.Degraded when health?.RouterReachable == false =>
                        !string.IsNullOrWhiteSpace(health.LastError)
                            ? health.LastError
                            : $"Control reachable, inference port :{health.ActiveRouterPort} unreachable — check firewall or router",
                    ClusterConnectionState.Degraded => !string.IsNullOrWhiteSpace(health?.LastError)
                        ? health!.LastError
                        : $"Monitor connected ({activeIp}) — syncing cluster worker lease...",
                    ClusterConnectionState.Reconnecting => !string.IsNullOrWhiteSpace(health?.LastError)
                        ? health!.LastError
                        : $"Reconnecting to Main Server {activeIp}...",
                    ClusterConnectionState.Disconnected => !string.IsNullOrWhiteSpace(health?.LastError)
                        ? health!.LastError
                        : $"Main Server {activeIp} unreachable — auto-reconnecting",
                    ClusterConnectionState.AuthRejected => $"Pairing token rejected by {activeIp} — re-pair required",
                    _ => paired ? $"Connecting to Main Server {activeIp}..." : "Not paired to Main Server"
                };
            }
        }
        else if (cfg.Role == OfloRole.Host)
        {
            SidebarRoleText.Text = "Main Server";
            SidebarRoleBtn.SetResourceReference(Control.ForegroundProperty, "SignalLocal");
            SidebarRoleBtn.ToolTip = "Main Server (:11435). Click to manage network & pairing.";
        }
        else if (cfg.Role == OfloRole.Client)
        {
            bool paired = cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip);
            var health = App.Instance?.StatsPoller?.LatestConnectionHealth;
            string activeIp = !string.IsNullOrWhiteSpace(health?.ActiveServerIp)
                ? health!.ActiveServerIp
                : (cfg.LanHost?.Ip ?? "");
            var connState = !paired
                ? ClusterConnectionState.Unpaired
                : (health?.State ?? ClusterConnectionState.Connecting);
            string tone = connState switch
            {
                ClusterConnectionState.Connected => "SignalLocal",
                ClusterConnectionState.Degraded or ClusterConnectionState.Reconnecting or ClusterConnectionState.Connecting => "SignalWarning",
                ClusterConnectionState.Disconnected or ClusterConnectionState.AuthRejected => "SignalDanger",
                _ => "SignalWarning"
            };
            SidebarRoleText.Text = connState switch
            {
                ClusterConnectionState.Disconnected => "Client PC · Offline",
                ClusterConnectionState.Reconnecting => "Client PC · Reconnecting",
                ClusterConnectionState.Degraded when health?.RouterReachable == false => $"Client PC · :{health.ActiveRouterPort} Unreachable",
                ClusterConnectionState.Degraded => "Client PC · Degraded",
                _ => "Client PC"
            };
            SidebarRoleBtn.SetResourceReference(Control.ForegroundProperty, tone);
            SidebarRoleBtn.ToolTip = connState switch
            {
                ClusterConnectionState.Connected => $"Client PC connected to {activeIp}",
                ClusterConnectionState.Degraded when health?.RouterReachable == false =>
                    !string.IsNullOrWhiteSpace(health.LastError)
                        ? health.LastError
                        : $"Control reachable, inference port :{health.ActiveRouterPort} unreachable — check firewall or router",
                ClusterConnectionState.Degraded => !string.IsNullOrWhiteSpace(health?.LastError) ? health!.LastError : $"Client PC degraded ({activeIp})",
                ClusterConnectionState.Reconnecting => !string.IsNullOrWhiteSpace(health?.LastError)
                    ? health!.LastError
                    : $"Client PC reconnecting to {activeIp}...",
                ClusterConnectionState.Disconnected => !string.IsNullOrWhiteSpace(health?.LastError)
                    ? health!.LastError
                    : $"Client PC offline — {activeIp} unreachable",
                ClusterConnectionState.AuthRejected => $"Pairing revoked by {activeIp} — re-pair required",
                _ => paired ? $"Client PC connecting to {activeIp}..." : "Client PC (unpaired)"
            };
        }
        else
        {
            SidebarRoleText.Text = "Standalone";
            SidebarRoleBtn.SetResourceReference(Control.ForegroundProperty, "TextSecondary");
            SidebarRoleBtn.ToolTip = "Standalone on 127.0.0.1. Click to configure network mode.";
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
        bool isDark = ThemeManager.Instance.IsDark;
        if (ThemeToggleLabel != null)
            ThemeToggleLabel.Text = isDark ? "Dark" : "Light";
        if (ThemeToggleIcon != null && TryFindResource(isDark ? "IconThemeDark" : "IconThemeLight") is System.Windows.Media.Geometry geo)
            ThemeToggleIcon.Data = geo;
    }

    public static string FormatBrandVersionLabel(string? rawVersion)
    {
        string normalized = AutoUpdateService.NormalizeSemVer(rawVersion);
        if (normalized == "0.0.0")
            normalized = AutoUpdateService.ResolveCurrentAssemblyVersion();
        return $"v{normalized}";
    }

    private async void RefreshButton_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            await RefreshAllAsync();
        }
        catch (Exception ex)
        {
            System.Diagnostics.Trace.WriteLine($"[MainWindow] RefreshButton_Click error: {ex.Message}");
        }
    }

    private async Task RefreshAllAsync()
    {
        static async Task SafeRunAsync(Task task, string label)
        {
            try { await task; }
            catch (Exception ex) { System.Diagnostics.Trace.WriteLine($"[MainWindow] RefreshAllAsync({label}) error: {ex.Message}"); }
        }

        // Trigger authoritative :11438 model rescan + fresh snapshot alongside telemetry/cloud/workflow polls
        var ctrl = _controlClient ?? App.Instance?.OfloControlClient;
        var t0 = ctrl != null
            ? SafeRunAsync(Task.WhenAll(ctrl.RescanModelsAsync(), ctrl.GetControlSnapshotAsync()), "control-plane")
            : Task.CompletedTask;
        var t1 = SafeRunAsync(_poller.RequestSyncAsync(forceRefresh: true), "poller");
        var t2 = _cloudCoord != null ? SafeRunAsync(_cloudCoord.RefreshAsync(), "cloud") : Task.CompletedTask;
        var t3 = _githubCollector != null ? SafeRunAsync(_githubCollector.RefreshAsync(), "github") : Task.CompletedTask;
        var t4 = _workflowCoord != null ? SafeRunAsync(_workflowCoord.PollOnceAsync(), "workflow") : Task.CompletedTask;
        await Task.WhenAll(t0, t1, t2, t3, t4);

        // Refresh active panels & open settings overlay cleanly
        LocalPanel?.RefreshPromptNow();
        WorkflowPanel?.RefreshPromptNow();
        if (SettingsOverlay.Visibility == Visibility.Visible)
        {
            switch (SettingsOverlay.ActiveTabKey)
            {
                case "models": SettingsOverlay.EnginePanel.RefreshView(); break;
                case "network": SettingsOverlay.NetworkClusterPanel.RefreshView(); break;
                case "harnesses": SettingsOverlay.HarnessesPanel.RefreshView(); break;
                case "training": SettingsOverlay.TrainingPanel.RefreshFromConfig(); break;
                case "server": SettingsOverlay.ServerPanel.RefreshView(); break;
                case "quick-test": SettingsOverlay.QuickTestPanel.RefreshView(); break;
            }
        }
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

    public void SetSidebarCollapsedForCapture(bool collapsed) => SetSidebarCollapsed(collapsed, animate: false);

    private void SetSidebarCollapsed(bool collapsed, bool animate)
    {
        _sidebarCollapsed = collapsed;
        double targetW = collapsed ? 76.0 : 232.0;
        if (animate) _sidebarWidthSpring.SetTarget(targetW, SpringSpec.UiDefault);
        else _sidebarWidthSpring.SetImmediate(targetW);

        var vis = collapsed ? Visibility.Collapsed : Visibility.Visible;
        BrandTitleGroup.Visibility = vis;
        NavWorkflowLabel.Visibility = vis;
        NavOverviewLabel.Visibility = vis;
        NavLocalLabel.Visibility = vis;
        NavCloudLabel.Visibility = vis;
        NavGitHubLabel.Visibility = vis;
        NavSettingsLabel.Visibility = vis;
        SidebarUtilityPanel.Visibility = vis;
        SidebarStatusCard.Visibility = vis;
    }

    private void ApplySection(bool animate)
    {
        var buttons = new[] { NavWorkflowButton, NavOverviewButton, NavLocalButton, NavCloudButton, NavGitHubButton };
        int idx = (int)_activeSection;
        for (int i = 0; i < buttons.Length; i++)
        {
            bool active = i == idx;
            buttons[i].FontWeight = active ? FontWeights.Bold : FontWeights.Medium;
            buttons[i].SetResourceReference(Control.ForegroundProperty, active ? "TextPrimary" : "TextSecondary");
        }
        SettingsBtn.FontWeight = FontWeights.Medium;
        SettingsBtn.SetResourceReference(Control.ForegroundProperty, "TextSecondary");

        // Launch GPU slide BEFORE toggling heavy page subtrees for zero perceived input latency
        MoveNavPillToButton(buttons[idx], animate);

        var targetSection = _activeSection;
        void SwapSectionContent()
        {
            if (_activeSection != targetSection) return;
            WorkflowPanel.Visibility = _activeSection == NavSection.Workflow ? Visibility.Visible : Visibility.Collapsed;
            OverviewPanel.Visibility = _activeSection == NavSection.Overview ? Visibility.Visible : Visibility.Collapsed;
            LocalPanel.Visibility = _activeSection == NavSection.Local ? Visibility.Visible : Visibility.Collapsed;
            CloudPanel.Visibility = _activeSection == NavSection.Cloud ? Visibility.Visible : Visibility.Collapsed;
            GitHubPanel.Visibility = _activeSection == NavSection.GitHub ? Visibility.Visible : Visibility.Collapsed;

            // TimeWindow segmented picker applies to Overview, Cloud, and GitHub (Workflow & Local are real-time)
            TimeWindowSegmented.Visibility = (_activeSection == NavSection.Local || _activeSection == NavSection.Workflow)
                ? Visibility.Collapsed
                : Visibility.Visible;

            if (_lastLocalSnap != null)
            {
                if (_activeSection == NavSection.Local)
                    LocalPanel.RenderSnapshot(_lastLocalSnap);
                else if (_activeSection == NavSection.Overview)
                    OverviewPanel.UpdateLocalSnapshot(_lastLocalSnap);
                else if (_activeSection == NavSection.Workflow)
                {
                    WorkflowPanel.UpdateLiveStats(_lastLocalSnap);
                    WorkflowPanel.UpdateClusterStatus(
                        _poller.LatestClusterStatus ?? _poller.LatestLocalClusterStatus,
                        _lastLocalSnap.Gpu,
                        _ofloConfigStore?.Load().MachineName,
                        _lastLocalSnap.ActiveSlots,
                        _lastLocalSnap.MaxSlots,
                        contributingNodes: _lastLocalSnap.ContributingNodes);
                }
            }
        }

        if (animate && !ThemeManager.Instance.IsHeadlessCapture)
            Dispatcher.BeginInvoke(new Action(SwapSectionContent), System.Windows.Threading.DispatcherPriority.Loaded);
        else
            SwapSectionContent();

        PageTitleText.Text = _activeSection switch
        {
            NavSection.Workflow => "Workflow",
            NavSection.Local => "Local",
            NavSection.Cloud => "Cloud",
            NavSection.GitHub => "GitHub",
            _ => "Overview"
        };
        PageSubtitleText.Text = "";
        PageSubtitleText.Visibility = Visibility.Collapsed;
    }

    private Button GetActiveSectionButton() => _activeSection switch
    {
        NavSection.Workflow => NavWorkflowButton,
        NavSection.Local => NavLocalButton,
        NavSection.Cloud => NavCloudButton,
        NavSection.GitHub => NavGitHubButton,
        _ => NavOverviewButton
    };

    private void MoveNavPillToButton(Button targetBtn, bool animate)
    {
        double pillTargetY = ResolveNavButtonOffsetY(targetBtn);
        bool isSettings = ReferenceEquals(targetBtn, SettingsBtn);
        SettingsBtn.FontWeight = isSettings ? FontWeights.Bold : FontWeights.Medium;
        SettingsBtn.SetResourceReference(Control.ForegroundProperty, isSettings ? "TextPrimary" : "TextSecondary");

        if (animate)
            _navLens.GlideTo(pillTargetY);
        else
            _navLens.SnapImmediate(pillTargetY);
    }

    private void OnGlobalPreviewMouseWheel(object sender, MouseWheelEventArgs e)
    {
        if (e.Handled || e.Delta == 0) return;

        // Normalize ContentElement (e.g., Run/Span inside TextBlock) up to its hosting Visual so tree walks never break
        DependencyObject? src = e.OriginalSource as DependencyObject;
        while (src != null && src is not Visual && src is not System.Windows.Media.Media3D.Visual3D)
            src = LogicalTreeHelper.GetParent(src);

        // If a ComboBox dropdown popup is open, let WPF scroll the dropdown natively
        if (Mouse.Captured is ComboBox || (src != null && FindAncestor<ComboBoxItem>(src) != null))
            return;

        // Only allow a dedicated inner scrollable control (ListBox / RichTextBox, e.g. Activity feed or Training log)
        // to consume wheel when it actually has vertical overflow AND can still scroll in this direction.
        var listOrLog = src != null
            ? (DependencyObject?)FindAncestor<ListBox>(src) ?? FindAncestor<RichTextBox>(src)
            : null;
        if (listOrLog != null)
        {
            var innerSv = FindFirstScrollableDescendant(listOrLog, e.Delta);
            if (innerSv != null)
            {
                double innerNext = Math.Clamp(innerSv.VerticalOffset - e.Delta * 0.55, 0.0, innerSv.ScrollableHeight);
                innerSv.ScrollToVerticalOffset(innerNext);
                e.Handled = true;
                return;
            }
        }

        // Otherwise, unconditionally drive the active page's primary ScrollViewer from ANYWHERE in the window
        // (left rail, top header, charts, cards, horizontal pills, read-only text boxes, or empty gutters).
        DependencyObject activeRoot = SettingsOverlay.Visibility == Visibility.Visible
            ? SettingsOverlay
            : _activeSection switch
            {
                NavSection.Workflow => WorkflowPanel,
                NavSection.Local => LocalPanel,
                NavSection.Cloud => CloudPanel,
                NavSection.GitHub => GitHubPanel,
                _ => OverviewPanel
            };

        var primarySv = FindPrimaryScrollViewer(activeRoot);
        if (primarySv != null && primarySv.ScrollableHeight > 0.5)
        {
            double next = Math.Clamp(primarySv.VerticalOffset - e.Delta * 0.72, 0.0, primarySv.ScrollableHeight);
            primarySv.ScrollToVerticalOffset(next);
            e.Handled = true;
        }
    }

    private static bool CanScrollVertically(ScrollViewer sv, int delta)
    {
        if (sv.Visibility != Visibility.Visible || !sv.IsVisible)
            return false;
        if (sv.VerticalScrollBarVisibility == ScrollBarVisibility.Disabled || sv.ScrollableHeight <= 0.5)
            return false;
        return delta > 0
            ? sv.VerticalOffset > 0.5
            : sv.VerticalOffset < sv.ScrollableHeight - 0.5;
    }

    private static ScrollViewer? FindPrimaryScrollViewer(DependencyObject? root)
    {
        if (root == null) return null;
        int count = VisualTreeHelper.GetChildrenCount(root);
        for (int i = 0; i < count; i++)
        {
            var child = VisualTreeHelper.GetChild(root, i);
            if (child is UIElement ue && !ue.IsVisible) continue;
            if (child is ScrollViewer sv && sv.VerticalScrollBarVisibility != ScrollBarVisibility.Disabled && sv.ScrollableHeight > 0.5)
                return sv;
            var found = FindPrimaryScrollViewer(child);
            if (found != null) return found;
        }
        return null;
    }

    private static T? FindAncestor<T>(DependencyObject? current) where T : DependencyObject
    {
        while (current != null)
        {
            if (current is T match) return match;
            current = current is Visual || current is System.Windows.Media.Media3D.Visual3D
                ? VisualTreeHelper.GetParent(current)
                : LogicalTreeHelper.GetParent(current);
        }
        return null;
    }

    private static ScrollViewer? FindFirstScrollableDescendant(DependencyObject? root, int delta)
    {
        if (root == null) return null;
        int count = VisualTreeHelper.GetChildrenCount(root);
        for (int i = 0; i < count; i++)
        {
            var child = VisualTreeHelper.GetChild(root, i);
            if (child is UIElement ue && !ue.IsVisible) continue;
            if (child is ScrollViewer sv && CanScrollVertically(sv, delta))
                return sv;
            var found = FindFirstScrollableDescendant(child, delta);
            if (found != null) return found;
        }
        return null;
    }

    private double ResolveNavButtonOffsetY(Button btn)
    {
        if (NavStack.IsLoaded && btn.ActualHeight > 0)
        {
            try
            {
                return btn.TranslatePoint(new Point(0, 0), NavStack).Y;
            }
            catch { }
        }
        if (ReferenceEquals(btn, NavWorkflowButton)) return 0.0;
        if (ReferenceEquals(btn, NavOverviewButton)) return 40.0;
        if (ReferenceEquals(btn, NavLocalButton)) return 80.0;
        if (ReferenceEquals(btn, NavCloudButton)) return 120.0;
        if (ReferenceEquals(btn, NavGitHubButton)) return 160.0;
        return 213.0; // Settings below 1px hairline + 16px divider margins
    }

    private StatsSnapshot? _lastLocalSnap;

    private void OnLocalSnapshot(StatsSnapshot s)
    {
        _lastLocalSnap = s;
        if (_activeSection == NavSection.Local || ThemeManager.Instance.IsHeadlessCapture)
            LocalPanel.RenderSnapshot(s);
        if (_activeSection == NavSection.Overview || ThemeManager.Instance.IsHeadlessCapture)
            OverviewPanel.UpdateLocalSnapshot(s);
        if (_activeSection == NavSection.Workflow || ThemeManager.Instance.IsHeadlessCapture)
        {
            WorkflowPanel.UpdateLiveStats(s);
            WorkflowPanel.UpdateClusterStatus(
                _poller.LatestClusterStatus ?? _poller.LatestLocalClusterStatus,
                s.Gpu,
                _ofloConfigStore?.Load().MachineName,
                s.ActiveSlots,
                s.MaxSlots,
                contributingNodes: s.ContributingNodes);
        }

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
        bool hostReachable = StatsPoller.IsRemoteHostSnapshot(s);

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
        else if (s.Gpu.Available && (s.Source ?? "").StartsWith("cluster-server-offline", StringComparison.OrdinalIgnoreCase))
        {
            SideDot.SetResourceReference(Shape.FillProperty, "SignalWarning");
            SideServerText.Text = "Cluster Reconnecting";
        }
        else
        {
            SideDot.SetResourceReference(Shape.FillProperty, "SignalDanger");
            SideServerText.Text = "GPU Offline";
        }

        if (_ofloConfigStore != null)
        {
            UpdateSidebarRoleBadge(_ofloConfigStore.Load());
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
