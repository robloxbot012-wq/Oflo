using System;
using System.Globalization;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;

namespace LocalAideMonitor.Views.Settings;

public partial class ServerSettingsPanel : UserControl
{
    private OfloConfigStore? _configStore;
    private OfloControlClient? _controlClient;
    private ServerModeController? _serverModeController;
    private Func<CancellationToken, Task<ServerModeSnapshot?>>? _statusOverrideAsync;

    private ServerModeLevel _selectedLevel = ServerModeLevel.Medium;
    private bool _hasPendingLocalEdits;
    private ServerModeSnapshot? _lastSnap;
    private ServerModeSnapshot? _lastMetricsSnap;
    private GpuInfo? _lastLocalGpu;
    private string _gpuNameOverride = "";
    private bool _busy;

    /// <summary>
    /// Returns true when the SERVER tab should display THIS PC's local hardware telemetry:
    /// always true for Standalone, GPU Server, and Cluster Server, and true for a Cluster Host
    /// strictly when the user has opted IN (<c>ContributeHostHardware == true</c>).
    /// When a Cluster Host has opted OUT (<c>ContributeHostHardware == false</c>), returns false so
    /// local Host GPU/RAM telemetry is never leaked into the SERVER metrics card.
    /// </summary>
    public static bool ShouldShowLocalHostTelemetry(OfloConfig? cfg)
    {
        if (cfg == null) return true;
        if (cfg.Role == OfloRole.Client) return false;
        if (OfloConfigStore.IsClusterConsumerHost(cfg))
            return (cfg.Cluster ?? ClusterConfigDto.Default).ContributeHostHardware;
        return true;
    }

    public event Action<OfloConfig>? ConfigUpdated;

    public ServerSettingsPanel()
    {
        InitializeComponent();
        UpdateLevelCardVisuals();
    }

    public void Configure(
        OfloConfigStore configStore,
        OfloControlClient? controlClient = null,
        ServerModeController? serverModeController = null,
        Func<CancellationToken, Task<ServerModeSnapshot?>>? statusOverrideAsync = null)
    {
        _configStore = configStore ?? throw new ArgumentNullException(nameof(configStore));
        _controlClient = controlClient;
        _serverModeController = serverModeController ?? App.Instance?.ServerModeController ?? new ServerModeController();
        _statusOverrideAsync = statusOverrideAsync;

        var cfg = _configStore.Load();
        SyncStateFromConfig(cfg);
    }

    public void RefreshView()
    {
        if (!IsInitialized) return;
        var store = _configStore ?? App.Instance?.OfloConfigStore;
        if (store == null) return;
        var cfg = store.Load();
        SyncStateFromConfig(cfg);
        _ = RefreshStatusAsync(cfg);
    }

    /// <summary>
    /// Flushes any pending local Windows Server Mode level edits when SettingsSheet closes.
    /// </summary>
    public bool TryCommitPendingLocalChanges()
    {
        if (!IsInitialized) return false;
        var store = _configStore ?? App.Instance?.OfloConfigStore;
        if (store == null) return false;

        var cur = store.Load();
        var nextCfg = BuildUpdatedConfig(cur);
        if (!_hasPendingLocalEdits && !OfloConfigCanonicalizer.HasSemanticChanges(cur, nextCfg))
            return false;

        var (saved, changed) = store.SaveConfig(nextCfg, projectCompatFiles: true);
        _hasPendingLocalEdits = false;
        if (changed)
        {
            ConfigUpdated?.Invoke(saved);
            return true;
        }
        return false;
    }

    private void SyncStateFromConfig(OfloConfig cfg)
    {
        _selectedLevel = (cfg.ServerMode ?? ServerModeConfig.Default).ParsedLevel;
        _hasPendingLocalEdits = false;
        UpdateLevelCardVisuals();
    }

    private OfloConfig BuildUpdatedConfig(OfloConfig cur)
    {
        return cur with
        {
            ServerMode = (cur.ServerMode ?? ServerModeConfig.Default) with
            {
                Level = ServerModeConfig.ToLevelString(_selectedLevel)
            }
        };
    }

    private static bool ShouldRunServerModeLocally(OfloConfig cfg)
    {
        // Windows Server Mode runs locally on Standalone, GPU Server (Host), and LAN Cluster
        // (including Cluster Workstation Host PCs, which run their own local Windows Server Mode).
        return cfg.Role == OfloRole.Standalone
            || cfg.Role == OfloRole.Host
            || cfg.Role == OfloRole.Cluster;
    }

    private void PersistServerSettingsImmediate(bool projectCompatFiles = true)
    {
        var store = _configStore ?? App.Instance?.OfloConfigStore;
        if (store == null) return;
        var cur = store.Load();
        var nextCfg = BuildUpdatedConfig(cur);
        var (saved, changed) = store.SaveConfig(nextCfg, projectCompatFiles: projectCompatFiles);
        _hasPendingLocalEdits = false;
        if (changed)
            ConfigUpdated?.Invoke(saved);
    }

    public void ApplyCaptureSnapshot(
        ServerModeSnapshot snapshot,
        string gpuName = "NVIDIA GeForce RTX 4090 (24 GB)",
        int pairedClients = -1)
    {
        if (snapshot == null) return;
        _lastSnap = snapshot;
        _gpuNameOverride = gpuName;
        if (ServerModeConfig.TryParseLevel(snapshot.ActiveLevel, out var lvl))
            _selectedLevel = lvl;
        if (pairedClients >= 0)
            snapshot.PairedClientCount = pairedClients;

        var cfg = (_configStore ?? App.Instance?.OfloConfigStore)?.Load() ?? OfloConfig.Default;
        UpdateLevelCardVisuals();
        RenderSnapshot(cfg, snapshot);
    }

    private void LevelCard_Click(object sender, RoutedEventArgs e)
    {
        if (!IsInitialized || _busy || sender is not FrameworkElement fe || fe.Tag is not string raw)
            return;

        if (!ServerModeConfig.TryParseLevel(raw, out var nextLevel))
            return;

        _selectedLevel = nextLevel;
        _hasPendingLocalEdits = true;
        UpdateLevelCardVisuals();
        UpdatePrimaryActionButtonLabel();
        PersistServerSettingsImmediate(projectCompatFiles: false);

        string label = nextLevel.ToString().ToUpperInvariant();
        SetFeedback($"Selected {label} level — click [ {(IsCurrentlyActive() ? "APPLY LEVEL" : "ENABLE SERVER MODE")} ] to apply.", "TextSecondary");
    }

    private bool IsCurrentlyActive()
    {
        if (_lastSnap == null) return false;
        var p = _lastSnap.ParsedPhase;
        return _lastSnap.Enabled
            || p == ServerModePhase.ServerModeSafe
            || p == ServerModePhase.ServerModeDedicatedAI_Active
            || p == ServerModePhase.ServerModeDedicatedAI_RebootPending;
    }

    private void UpdateLevelCardVisuals()
    {
        if (!IsInitialized || LevelLowCardBtn == null) return;

        StyleLevelCard(LevelLowCardBtn, LevelLowBadge, LevelLowBadgeText, LevelLowTitle, LevelLowTagline,
            selected: _selectedLevel == ServerModeLevel.Low,
            isActiveLive: IsLevelCurrentlyLive(ServerModeLevel.Low),
            activeKey: "SignalCloud", activeTint: "TintBlueBg");
        StyleLevelCard(LevelMediumCardBtn, LevelMediumBadge, LevelMediumBadgeText, LevelMediumTitle, LevelMediumTagline,
            selected: _selectedLevel == ServerModeLevel.Medium,
            isActiveLive: IsLevelCurrentlyLive(ServerModeLevel.Medium),
            activeKey: "SignalLocal", activeTint: "TintLocalBg");
        StyleLevelCard(LevelAggressiveCardBtn, LevelAggressiveBadge, LevelAggressiveBadgeText, LevelAggressiveTitle, LevelAggressiveTagline,
            selected: _selectedLevel == ServerModeLevel.Aggressive,
            isActiveLive: IsLevelCurrentlyLive(ServerModeLevel.Aggressive),
            activeKey: "SignalWarning", activeTint: "TintWarningBg");

        UpdatePrimaryActionButtonLabel();
    }

    private bool IsLevelCurrentlyLive(ServerModeLevel level)
    {
        if (!IsCurrentlyActive() || _lastSnap == null) return false;
        if (ServerModeConfig.TryParseLevel(_lastSnap.ActiveLevel, out var parsed))
            return parsed == level;
        if (!string.IsNullOrWhiteSpace(_lastSnap.ActiveProfile)
            && ServerModeConfig.TryParseLevel(_lastSnap.ActiveProfile, out var profParsed))
            return profParsed == level;
        return level == ServerModeLevel.Medium;
    }

    private static void StyleLevelCard(
        Button cardBtn,
        Border badge,
        TextBlock badgeText,
        TextBlock title,
        TextBlock tagline,
        bool selected,
        bool isActiveLive,
        string activeKey,
        string activeTint)
    {
        if (isActiveLive)
        {
            cardBtn.SetResourceReference(Control.BackgroundProperty, activeTint);
            cardBtn.SetResourceReference(Control.BorderBrushProperty, activeKey);
            cardBtn.BorderThickness = new Thickness(2);
            cardBtn.Padding = new Thickness(9, 7, 9, 7);
            badge.SetResourceReference(Border.BackgroundProperty, activeTint);
            badge.SetResourceReference(Border.BorderBrushProperty, activeKey);
            badgeText.Text = "[ ACTIVE ]";
            badgeText.SetResourceReference(TextBlock.ForegroundProperty, activeKey);
            title.SetResourceReference(TextBlock.ForegroundProperty, "TextPrimary");
            tagline.SetResourceReference(TextBlock.ForegroundProperty, activeKey);
        }
        else if (selected)
        {
            cardBtn.SetResourceReference(Control.BackgroundProperty, "SurfaceControl");
            cardBtn.SetResourceReference(Control.BorderBrushProperty, "BorderActive");
            cardBtn.BorderThickness = new Thickness(2);
            cardBtn.Padding = new Thickness(9, 7, 9, 7);
            badge.SetResourceReference(Border.BackgroundProperty, "TerminalInvertBg");
            badge.SetResourceReference(Border.BorderBrushProperty, "BorderActive");
            badgeText.Text = "[ SELECTED ]";
            badgeText.SetResourceReference(TextBlock.ForegroundProperty, "TerminalInvertFg");
            title.SetResourceReference(TextBlock.ForegroundProperty, "TextPrimary");
            tagline.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
        }
        else
        {
            cardBtn.SetResourceReference(Control.BackgroundProperty, "SurfaceWindow");
            cardBtn.SetResourceReference(Control.BorderBrushProperty, "BorderHairline");
            cardBtn.BorderThickness = new Thickness(1);
            cardBtn.Padding = new Thickness(10, 8, 10, 8);
            badge.SetResourceReference(Border.BackgroundProperty, "SurfaceCard");
            badge.SetResourceReference(Border.BorderBrushProperty, "BorderHairline");
            badgeText.Text = "[ SELECT ]";
            badgeText.SetResourceReference(TextBlock.ForegroundProperty, "TextTertiary");
            title.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
            tagline.SetResourceReference(TextBlock.ForegroundProperty, "TextTertiary");
        }
    }

    private void UpdatePrimaryActionButtonLabel()
    {
        if (ApplyServerModeBtn == null) return;
        ApplyServerModeBtn.Content = IsCurrentlyActive() ? "[ APPLY LEVEL ]" : "[ ENABLE SERVER MODE ]";
    }

    private async void RefreshStatus_Click(object sender, RoutedEventArgs e)
    {
        var store = _configStore ?? App.Instance?.OfloConfigStore;
        if (store == null) return;
        await RefreshStatusAsync(store.Load());
    }

    private async void ApplyServerMode_Click(object sender, RoutedEventArgs e)
    {
        await ExecuteActionAsync(isRestore: false);
    }

    private async void RestoreDesktop_Click(object sender, RoutedEventArgs e)
    {
        await ExecuteActionAsync(isRestore: true);
    }

    private async Task RefreshStatusAsync(OfloConfig cfg)
    {
        bool runLocally = ShouldRunServerModeLocally(cfg);
        var targetMode = runLocally ? EngineTargetMode.LocalEngine : OfloConfigStore.ResolveEngineTargetMode(cfg);
        if (!runLocally && targetMode == EngineTargetMode.ClientUnpaired)
        {
            _lastSnap = null;
            RenderUnpaired();
            return;
        }

        try
        {
            ServerModeSnapshot? snap = null;
            ServerModeSnapshot? metricsSnap = null;
            GpuInfo? localGpu = null;
            bool isClusterHost = OfloConfigStore.IsClusterConsumerHost(cfg);
            bool showLocalTelemetry = ShouldShowLocalHostTelemetry(cfg);

            if (_statusOverrideAsync != null)
            {
                snap = await _statusOverrideAsync(CancellationToken.None);
                metricsSnap = snap;
            }
            else if (!runLocally && targetMode == EngineTargetMode.ClientPaired)
            {
                OfloControlClient? owned = null;
                try
                {
                    var store = _configStore ?? App.Instance?.OfloConfigStore;
                    var client = _controlClient ?? App.Instance?.OfloControlClient ?? (store != null ? (owned = new OfloControlClient(store)) : null);
                    if (client != null && cfg.LanHost != null)
                    {
                        var res = await client.GetServerModeStatusAsync(cfg.LanHost.Ip, cfg.LanHost.MonitorPort, ct: CancellationToken.None);
                        if (res.Ok) snap = res.Data;
                    }
                }
                finally
                {
                    owned?.Dispose();
                }
                metricsSnap = snap;
            }
            else
            {
                var ctrl = _serverModeController ?? App.Instance?.ServerModeController ?? new ServerModeController();
                snap = await Task.Run(() => ctrl.ReadStatus());

                if (isClusterHost && showLocalTelemetry)
                {
                    // Cluster Host opted IN to Contribute -> show THIS PC's live GPU & RAM telemetry!
                    localGpu = await Task.Run(() => LanStatsServer.QueryNvidiaSmi());
                    metricsSnap = snap;
                }
                else if (isClusterHost && !showLocalTelemetry)
                {
                    // Cluster Host opted OUT of Contribute -> NEVER display this PC's local telemetry;
                    // fetch the paired Main Server PC's remote telemetry instead (if paired).
                    if (cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip))
                    {
                        OfloControlClient? owned = null;
                        try
                        {
                            var store = _configStore ?? App.Instance?.OfloConfigStore;
                            var client = _controlClient ?? App.Instance?.OfloControlClient ?? (store != null ? (owned = new OfloControlClient(store)) : null);
                            if (client != null)
                            {
                                var res = await client.GetServerModeStatusAsync(cfg.LanHost.Ip, cfg.LanHost.MonitorPort, ct: CancellationToken.None);
                                if (res.Ok) metricsSnap = res.Data;
                            }
                        }
                        finally
                        {
                            owned?.Dispose();
                        }
                    }
                }
                else
                {
                    metricsSnap = snap;
                }
            }

            _lastSnap = snap;
            _lastMetricsSnap = metricsSnap;
            _lastLocalGpu = localGpu;
            RenderSnapshot(cfg, snap);
        }
        catch (Exception ex)
        {
            SetFeedback($"Status probe error: {ex.Message}", "SignalWarning");
        }
    }

    private void RenderUnpaired()
    {
        StatusPillText.Text = "UNPAIRED";
        StatusPillBorder.SetResourceReference(Border.BackgroundProperty, "TintWarningBg");
        StatusPillBorder.SetResourceReference(Border.BorderBrushProperty, "SignalWarning");
        StatusPillDot.SetResourceReference(System.Windows.Shapes.Shape.FillProperty, "SignalWarning");
        StatusPillText.SetResourceReference(TextBlock.ForegroundProperty, "SignalWarning");
        ServerTargetSubtitleText.Text = "Pair this Client PC with your GPU Server on CONNECT to manage Server Mode remotely.";
        ApplyServerModeBtn.IsEnabled = false;
        RestoreDesktopBtn.IsEnabled = false;
        UpdateLevelCardVisuals();
    }

    private void RenderSnapshot(OfloConfig cfg, ServerModeSnapshot? snap)
    {
        bool runLocally = ShouldRunServerModeLocally(cfg);
        var targetMode = runLocally ? EngineTargetMode.LocalEngine : OfloConfigStore.ResolveEngineTargetMode(cfg);
        string hostName = !string.IsNullOrWhiteSpace(cfg.LanHost?.HostName) ? cfg.LanHost!.HostName : (cfg.LanHost?.Ip ?? "ServerPC");
        string targetLabel = !runLocally && targetMode == EngineTargetMode.ClientPaired
            ? $"Remote GPU Server: {hostName} ({cfg.LanHost!.Ip}:11435)"
            : cfg.Role switch
            {
                OfloRole.Host => $"Local GPU Server: {cfg.MachineName}",
                OfloRole.Cluster => (OfloConfigStore.IsClusterConsumerHost(cfg)
                    ? $"Cluster Workstation Host (Local Windows Server Mode): {cfg.MachineName}"
                    : $"Cluster Main AI Server: {cfg.MachineName}"),
                _ => $"This PC Only (Local): {cfg.MachineName}"
            };

        bool isClusterHost = OfloConfigStore.IsClusterConsumerHost(cfg);
        bool showLocalTelemetry = ShouldShowLocalHostTelemetry(cfg);
        var metricsSnap = isClusterHost && !showLocalTelemetry ? _lastMetricsSnap : (_lastMetricsSnap ?? snap);

        // Resolve GPU telemetry strictly according to Contribute opt-in rules:
        // - Cluster Host + Contribute ON: show THIS PC's live local GPU (probed via nvidia-smi) + local RAM.
        // - Cluster Host + Contribute OFF: NEVER show local Host GPU; show ONLY remote Main Server PC / cluster-only pool GPU.
        // - Standalone / GPU Server / Cluster Server: show local GPU from ServerModeController or StatsPoller.
        GpuInfo? pollerGpu = null;
        if (isClusterHost && showLocalTelemetry)
        {
            pollerGpu = _lastLocalGpu;
        }
        else if (isClusterHost && !showLocalTelemetry)
        {
            var latest = App.Instance?.StatsPoller?.Latest;
            bool isPaired = cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip);
            if (isPaired && latest != null && latest.Gpu.Available)
                pollerGpu = latest.Gpu;
        }
        else
        {
            pollerGpu = App.Instance?.StatsPoller?.Latest?.Gpu;
        }

        if (ServerMetricsTitleText != null && ServerMetricsScopeText != null)
        {
            if (isClusterHost && showLocalTelemetry)
            {
                ServerMetricsTitleText.Text = $"[ SERVER METRICS & GPU CAPACITY — THIS PC ({cfg.MachineName} · CONTRIBUTING) ]";
                var latest = App.Instance?.StatsPoller?.Latest;
                string poolNote = cfg.LanHost != null && latest != null && latest.ContributingNodes.Count > 1
                    ? $" · Pooled Cluster Total: {latest.ContributingNodes.Count} nodes ({latest.Gpu.VramTotalMb / 1024.0:0.#} GB combined VRAM)"
                    : "";
                ServerMetricsScopeText.Text = $"Opted IN to Contribute — showing this PC's live GPU & system telemetry{poolNote}.";
                ServerMetricsScopeText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
                ServerMetricsScopeText.Visibility = Visibility.Visible;
            }
            else if (isClusterHost && !showLocalTelemetry)
            {
                bool isPaired = cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip);
                ServerMetricsTitleText.Text = isPaired
                    ? $"[ MAIN SERVER PC METRICS & GPU CAPACITY ({hostName} · THIS PC OPTED OUT) ]"
                    : "[ SERVER METRICS & GPU CAPACITY — THIS PC OPTED OUT ]";
                ServerMetricsScopeText.Text = isPaired
                    ? $"Contribute is OFF — local Host PC telemetry hidden; showing only Main Server PC ({cfg.LanHost!.Ip}) + cluster-only nodes."
                    : "Contribute is OFF — local Host PC telemetry is hidden. Pair with your Main Server PC in CLUSTER, or enable Contribute to view this PC's telemetry.";
                ServerMetricsScopeText.SetResourceReference(TextBlock.ForegroundProperty, "SignalWarning");
                ServerMetricsScopeText.Visibility = Visibility.Visible;
            }
            else
            {
                ServerMetricsTitleText.Text = "[ SERVER METRICS & GPU CAPACITY ]";
                ServerMetricsScopeText.Visibility = Visibility.Collapsed;
            }
        }
        if (snap == null)
        {
            StatusPillText.Text = "UNREACHABLE";
            StatusPillBorder.SetResourceReference(Border.BackgroundProperty, "SurfaceControl");
            StatusPillBorder.SetResourceReference(Border.BorderBrushProperty, "BorderStrong");
            StatusPillDot.SetResourceReference(System.Windows.Shapes.Shape.FillProperty, "TextTertiary");
            StatusPillText.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
            ServerTargetSubtitleText.Text = $"{targetLabel} — Server Mode status unavailable.";
            ApplyServerModeBtn.IsEnabled = false;
            RestoreDesktopBtn.IsEnabled = false;
            UpdateLevelCardVisuals();
            return;
        }

        bool isActive = IsCurrentlyActive();
        bool notInstalled = snap.ParsedPhase == ServerModePhase.NotInstalled;

        string activeLvlLabel = "";
        if (ServerModeConfig.TryParseLevel(snap.ActiveLevel, out var parsedLvl))
            activeLvlLabel = parsedLvl.ToString().ToUpperInvariant();
        else if (!string.IsNullOrWhiteSpace(snap.ActiveProfile) && ServerModeConfig.TryParseLevel(snap.ActiveProfile, out var profLvl))
            activeLvlLabel = profLvl.ToString().ToUpperInvariant();
        else
            activeLvlLabel = "MEDIUM";

        if (isActive)
        {
            StatusPillText.Text = $"SERVER · {activeLvlLabel}";
            StatusPillBorder.SetResourceReference(Border.BackgroundProperty, "TintLocalBg");
            StatusPillBorder.SetResourceReference(Border.BorderBrushProperty, "SignalLocal");
            StatusPillDot.SetResourceReference(System.Windows.Shapes.Shape.FillProperty, "SignalLocal");
            StatusPillText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
        }
        else if (notInstalled)
        {
            StatusPillText.Text = "NOT INSTALLED";
            StatusPillBorder.SetResourceReference(Border.BackgroundProperty, "SurfaceControl");
            StatusPillBorder.SetResourceReference(Border.BorderBrushProperty, "BorderHairline");
            StatusPillDot.SetResourceReference(System.Windows.Shapes.Shape.FillProperty, "TextTertiary");
            StatusPillText.SetResourceReference(TextBlock.ForegroundProperty, "TextTertiary");
        }
        else
        {
            StatusPillText.Text = "DESKTOP";
            StatusPillBorder.SetResourceReference(Border.BackgroundProperty, "SurfaceControl");
            StatusPillBorder.SetResourceReference(Border.BorderBrushProperty, "BorderStrong");
            StatusPillDot.SetResourceReference(System.Windows.Shapes.Shape.FillProperty, "TextTertiary");
            StatusPillText.SetResourceReference(TextBlock.ForegroundProperty, "TextPrimary");
        }

        ServerTargetSubtitleText.Text = notInstalled
            ? $"{targetLabel} — Server Mode helper not installed on target machine."
            : $"{targetLabel} · 3-level reversible RAM/CPU/VRAM reclaim";

        // GPU capacity & fit recommendation (honors metricsSnap so Cluster Host Contribute OFF never leaks local GPU)
        double vramTotalMb = (metricsSnap?.GpuVramTotalMb ?? 0) > 0 ? metricsSnap!.GpuVramTotalMb : (pollerGpu?.Available == true ? pollerGpu.VramTotalMb : 0);
        double vramUsedMb = (metricsSnap?.GpuVramUsedMb ?? 0) > 0 ? metricsSnap!.GpuVramUsedMb : (pollerGpu?.Available == true ? pollerGpu.VramUsedMb : 0);
        double vramFreeMb = (metricsSnap?.GpuVramFreeMb ?? 0) > 0 ? metricsSnap!.GpuVramFreeMb : Math.Max(0, vramTotalMb - vramUsedMb);
        double gpuUtil = (metricsSnap?.GpuUtilPct ?? 0) > 0 ? metricsSnap!.GpuUtilPct : (pollerGpu?.Available == true ? pollerGpu.UtilizationPct : 0);
        double gpuTemp = (metricsSnap?.GpuTempC ?? 0) > 0 ? metricsSnap!.GpuTempC : (pollerGpu?.Available == true ? pollerGpu.TempC : 0);

        string gpuName = !string.IsNullOrWhiteSpace(_gpuNameOverride)
            ? _gpuNameOverride
            : (pollerGpu?.Available == true && !string.IsNullOrWhiteSpace(pollerGpu.Name)
                ? pollerGpu.Name
                : (isClusterHost && !showLocalTelemetry
                    ? "Local Host GPU Excluded (Contribute OFF)"
                    : "GPU Telemetry"));
        GpuNameText.Text = gpuName;
        GpuUtilText.Text = vramTotalMb > 0 ? $"UTIL {gpuUtil:0}%" : "UTIL —%";
        GpuTempText.Text = gpuTemp > 0.1 ? $"{gpuTemp:0.#} °C" : "— °C";

        if (vramTotalMb > 0)
        {
            double usedPct = Math.Clamp((vramUsedMb * 100.0) / vramTotalMb, 0.0, 100.0);
            GpuVramBar.Value = usedPct;
            GpuVramBar.SetResourceReference(ProgressBar.ForegroundProperty, usedPct >= 90 ? "SignalWarning" : "SignalLocal");
            GpuVramUsedText.Text = $"VRAM Used: {vramUsedMb:N0} / {vramTotalMb:N0} MiB ({usedPct:0}%)";
            GpuVramFreeText.Text = $"Free: {vramFreeMb:N0} MiB";

            double totalGb = vramTotalMb / 1024.0;
            string fitText = ResolveRecommendedModelFit(totalGb);
            GpuMaxModelText.Text = $"{totalGb:0.0} GB -> {fitText}";
            GpuFitSummaryBadge.Text = fitText.ToUpperInvariant();
        }
        else
        {
            GpuVramBar.Value = 0;
            GpuVramUsedText.Text = "VRAM Used: — / — MiB";
            GpuVramFreeText.Text = "Free: — MiB";
            GpuMaxModelText.Text = "Max fit: —";
            GpuFitSummaryBadge.Text = isClusterHost && !showLocalTelemetry ? "HOST OPTED OUT" : "GPU PENDING";
        }

        // System resource recovery grid (strictly scoped to metricsSnap so Contribute OFF never leaks local Host RAM/CPU)
        var sysSnap = metricsSnap;
        if (sysSnap != null && sysSnap.RamTotalGb > 0.1)
            SysRamText.Text = $"{sysSnap.RamFreeGb:0.0} / {sysSnap.RamTotalGb:0.0} GB free";
        else if (isClusterHost && showLocalTelemetry)
        {
            long localRamMb = LanStatsServer.GetLocalTotalRamMb();
            SysRamText.Text = localRamMb > 0 ? $"{localRamMb / 1024.0:0.0} GB total" : "— / — GB";
        }
        else
            SysRamText.Text = "— / — GB";

        double ramReclaimed = sysSnap != null
            ? (sysSnap.RamReclaimedMb > 0 ? sysSnap.RamReclaimedMb : (sysSnap.Metrics?.RamReclaimedMb ?? sysSnap.Summary?.RamReclaimedMb ?? sysSnap.Summary?.RamFreedMb ?? 0))
            : 0;
        RamReclaimedText.Text = ramReclaimed > 0.1
            ? (ramReclaimed >= 1024 ? $"{ramReclaimed / 1024.0:0.00} GB" : $"{ramReclaimed:0} MB")
            : "0 MB";
        RamReclaimedText.SetResourceReference(TextBlock.ForegroundProperty, ramReclaimed > 0.1 ? "SignalLocal" : "TextSecondary");

        double cpuDelta = sysSnap != null
            ? (Math.Abs(sysSnap.CpuDeltaPct) > 0.001 ? sysSnap.CpuDeltaPct : (sysSnap.Metrics?.CpuDeltaPct ?? sysSnap.Summary?.CpuDeltaPct ?? 0))
            : 0;
        CpuDeltaText.Text = sysSnap == null ? "—" : (Math.Abs(cpuDelta) > 0.05
            ? string.Format(CultureInfo.InvariantCulture, "{0:+0.0;-0.0}%", cpuDelta)
            : "0.0%");
        CpuDeltaText.SetResourceReference(TextBlock.ForegroundProperty, cpuDelta < -0.05 ? "SignalLocal" : "TextSecondary");

        int procs = sysSnap == null ? 0 : (sysSnap.TrimmedProcessCount > 0 ? sysSnap.TrimmedProcessCount
            : (sysSnap.ProcessesTrimmedCount > 0 ? sysSnap.ProcessesTrimmedCount : (sysSnap.Summary?.ProcessesTrimmedCount ?? 0)));
        int svcs = sysSnap == null ? 0 : (sysSnap.StoppedServiceCount > 0 ? sysSnap.StoppedServiceCount
            : (sysSnap.ServicesSuspendedCount > 0 ? sysSnap.ServicesSuspendedCount : (sysSnap.Summary?.ServicesSuspendedCount ?? sysSnap.Summary?.ServicesModified ?? 0)));
        TrimmedCountsText.Text = sysSnap == null ? "—" : $"{procs} procs · {svcs} svcs";

        string powerPlan = sysSnap == null ? "—" : (!string.IsNullOrWhiteSpace(sysSnap.ActivePowerPlan) ? sysSnap.ActivePowerPlan
            : (!string.IsNullOrWhiteSpace(sysSnap.Metrics?.ActivePowerPlan) ? sysSnap.Metrics!.ActivePowerPlan : (sysSnap.Summary?.ActivePowerPlan ?? "—")));
        PowerPlanText.Text = string.IsNullOrWhiteSpace(powerPlan) ? "—" : powerPlan;

        LanPortsText.Text = "11434 / 11435 / 11437";
        PairedClientsText.Text = $"{Math.Max(0, snap.PairedClientCount)} connected";

        bool canControl = !notInstalled && !_busy;
        ApplyServerModeBtn.IsEnabled = canControl;
        RestoreDesktopBtn.IsEnabled = canControl && (isActive || snap.BootTierApplied);
        UpdateLevelCardVisuals();
    }

    private static string ResolveRecommendedModelFit(double totalVramGb)
    {
        if (totalVramGb >= 46.0) return "fits up to 70B Q4";
        if (totalVramGb >= 22.0) return "fits up to 32B Q4";
        if (totalVramGb >= 15.0) return "fits up to 22B Q4";
        if (totalVramGb >= 11.0) return "fits up to 14B Q4";
        if (totalVramGb >= 7.0) return "fits up to 8B Q4";
        return "fits up to 3B–4B Q4";
    }

    private async Task ExecuteActionAsync(bool isRestore)
    {
        var store = _configStore ?? App.Instance?.OfloConfigStore;
        if (store == null || _busy) return;

        var cfg = store.Load();
        bool runLocally = ShouldRunServerModeLocally(cfg);
        var targetMode = runLocally ? EngineTargetMode.LocalEngine : OfloConfigStore.ResolveEngineTargetMode(cfg);
        if (!runLocally && targetMode == EngineTargetMode.ClientUnpaired)
        {
            SetFeedback("Pair a GPU Server before changing Server Mode.", "SignalDanger");
            return;
        }

        _busy = true;
        ApplyServerModeBtn.IsEnabled = false;
        RestoreDesktopBtn.IsEnabled = false;
        RefreshStatusBtn.IsEnabled = false;
        SetFeedback(isRestore ? "Restoring clean Desktop mode..." : $"Applying Server Mode ({_selectedLevel})...", "SignalCloud");

        try
        {
            ServerModeOperationResult res;
            if (!runLocally && targetMode == EngineTargetMode.ClientPaired && cfg.LanHost != null)
            {
                OfloControlClient? owned = null;
                try
                {
                    var client = _controlClient ?? App.Instance?.OfloControlClient ?? (owned = new OfloControlClient(store));
                    OfloApiResult<ServerModeOperationResult> apiRes = isRestore
                        ? await client.RestoreServerModeAsync(revertBootTier: false, cfg.LanHost.Ip, cfg.LanHost.MonitorPort, ct: CancellationToken.None)
                        : await client.ApplyServerModeAsync(_selectedLevel, cfg.LanHost.Ip, cfg.LanHost.MonitorPort, ct: CancellationToken.None);
                    res = apiRes.Ok && apiRes.Data != null
                        ? apiRes.Data
                        : new ServerModeOperationResult
                        {
                            Ok = false,
                            Action = isRestore ? "RestoreLive" : ServerModeController.ToLevelAction(_selectedLevel).ToString(),
                            ExitCode = apiRes.StatusCode,
                            Summary = apiRes.Error
                        };
                }
                finally
                {
                    owned?.Dispose();
                }
            }
            else
            {
                var ctrl = _serverModeController ?? App.Instance?.ServerModeController ?? new ServerModeController();
                res = isRestore
                    ? await ctrl.ExecuteActionAsync(ServerModeActionKind.RestoreLive, CancellationToken.None)
                    : await ctrl.ExecuteApplyLevelAsync(_selectedLevel, CancellationToken.None);
            }

            string summary = string.IsNullOrWhiteSpace(res.Summary)
                ? (res.Ok ? (isRestore ? "Desktop restored cleanly." : $"Server Mode {_selectedLevel} active.") : $"Action failed (exit {res.ExitCode}).")
                : res.Summary;
            SetFeedback(summary, res.Ok ? "SignalLocal" : "SignalDanger");
            App.Instance?.StatsPoller?.RequestSync(forceRefresh: true);
        }
        catch (Exception ex)
        {
            SetFeedback($"Server Mode error: {ex.Message}", "SignalDanger");
        }
        finally
        {
            _busy = false;
            RefreshStatusBtn.IsEnabled = true;
            await RefreshStatusAsync(cfg);
        }
    }

    private void SetFeedback(string message, string brushKey)
    {
        if (ActionFeedbackText == null) return;
        ActionFeedbackText.Text = message;
        ActionFeedbackText.SetResourceReference(TextBlock.ForegroundProperty, brushKey);
    }
}
