using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Net.Http;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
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
    private StatsPoller? _subscribedPoller;
    private OfloConfigStore? _subscribedStore;
    private DateTime _lastLiveSnapshotRenderUtc = DateTime.MinValue;

    private ServerModeLevel _selectedLevel = ServerModeLevel.Medium;
    private bool _targetPairedMainServer;
    private bool _hasPendingLocalEdits;
    private ServerModeSnapshot? _lastSnap;
    private ServerModeSnapshot? _lastMetricsSnap;
    private GpuInfo? _lastLocalGpu;
    private StatsSnapshot? _lastClusterStats;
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

    /// <summary>
    /// Resolves the exact list of contributing cluster PCs and combined pooled GPU capacity to
    /// display on the SERVER tab.
    /// - Cluster Host + Contribute ON: includes BOTH the Main Server PC (plus any OfloNodes) AND this local Host PC.
    /// - Cluster Host + Contribute OFF: strictly excludes this local Host PC (Main Server PC + cluster-only nodes only).
    /// - Cluster Server: includes this Main Server PC PLUS every opted-in contributing Host PC / OfloNode.
    /// </summary>
    public static (IReadOnlyList<ContributingGpuNodeDto> Nodes, GpuInfo? PooledGpu) ResolveClusterNodesForDisplay(
        OfloConfig? cfg,
        StatsSnapshot? latestStats,
        GpuInfo? localGpu)
    {
        if (cfg == null || cfg.Role != OfloRole.Cluster)
            return (Array.Empty<ContributingGpuNodeDto>(), null);

        bool isClusterHost = OfloConfigStore.IsClusterConsumerHost(cfg);
        bool showLocal = ShouldShowLocalHostTelemetry(cfg);
        string localMachine = !string.IsNullOrWhiteSpace(cfg.MachineName)
            ? cfg.MachineName.Trim()
            : Environment.MachineName;
        string localHostNodeId = $"host-{localMachine.ToLowerInvariant()}";
        string localServerNodeId = $"server-{localMachine.ToLowerInvariant()}";

        static bool IsThisLocalHost(ContributingGpuNodeDto n, string hostNodeId, string machine)
        {
            if (string.Equals(n.NodeId, hostNodeId, StringComparison.OrdinalIgnoreCase)) return true;
            return string.Equals(n.Role, "host", StringComparison.OrdinalIgnoreCase)
                && (n.IsLocalMachine
                    || (!string.IsNullOrWhiteSpace(n.MachineName)
                        && string.Equals(n.MachineName.Trim(), machine, StringComparison.OrdinalIgnoreCase)));
        }

        var rawNodes = latestStats?.ContributingNodes ?? new List<ContributingGpuNodeDto>();
        var result = new List<ContributingGpuNodeDto>();

        if (isClusterHost && !showLocal)
        {
            foreach (var n in rawNodes)
            {
                if (IsThisLocalHost(n, localHostNodeId, localMachine)) continue;
                result.Add(n with { IsLocalMachine = false });
            }

            if (result.Count == 0
                && cfg.LanHost != null
                && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip)
                && latestStats?.Gpu != null
                && latestStats.Gpu.Available
                && latestStats.Gpu.VramTotalMb > 0
                && latestStats.SourceKind == SnapshotSourceKind.RemoteLanHost)
            {
                string srvName = !string.IsNullOrWhiteSpace(latestStats.ServerHost)
                    ? latestStats.ServerHost.Trim()
                    : (!string.IsNullOrWhiteSpace(cfg.LanHost.HostName) ? cfg.LanHost.HostName.Trim() : cfg.LanHost.Ip);
                result.Add(new ContributingGpuNodeDto
                {
                    NodeId = $"server-{srvName.ToLowerInvariant()}",
                    MachineName = srvName,
                    Role = "server",
                    GpuName = latestStats.Gpu.Name,
                    VramTotalMb = latestStats.Gpu.VramTotalMb,
                    VramUsedMb = latestStats.Gpu.VramUsedMb,
                    UtilPct = Math.Clamp(latestStats.Gpu.UtilizationPct, 0, 100),
                    Online = true,
                    IsLocalMachine = false
                });
            }

            GpuInfo? pooledOff = result.Count > 0
                ? LanStatsServer.AggregatePooledGpu(result, new GpuInfo { Available = false })
                : null;
            return (result, pooledOff);
        }

        if (isClusterHost && showLocal)
        {
            bool hasServerNode = false;
            bool hasLocalHostNode = false;

            foreach (var n in rawNodes)
            {
                bool isLocal = IsThisLocalHost(n, localHostNodeId, localMachine);
                if (string.Equals(n.Role, "server", StringComparison.OrdinalIgnoreCase))
                    hasServerNode = true;
                if (isLocal)
                {
                    hasLocalHostNode = true;
                    if (localGpu?.Available == true && localGpu.VramTotalMb > 0)
                    {
                        result.Add(n with
                        {
                            MachineName = localMachine,
                            GpuName = string.IsNullOrWhiteSpace(localGpu.Name) ? n.GpuName : localGpu.Name,
                            VramTotalMb = Math.Max(0L, localGpu.VramTotalMb),
                            VramUsedMb = Math.Clamp(localGpu.VramUsedMb, 0, Math.Max(0, localGpu.VramTotalMb)),
                            UtilPct = Math.Clamp(localGpu.UtilizationPct, 0, 100),
                            Online = true,
                            IsLocalMachine = true
                        });
                    }
                    else
                    {
                        result.Add(n with { IsLocalMachine = true });
                    }
                }
                else
                {
                    result.Add(n with { IsLocalMachine = false });
                }
            }

            if (!hasServerNode
                && cfg.LanHost != null
                && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip)
                && latestStats?.Gpu != null
                && latestStats.Gpu.Available
                && latestStats.Gpu.VramTotalMb > 0
                && latestStats.SourceKind == SnapshotSourceKind.RemoteLanHost)
            {
                string srvName = !string.IsNullOrWhiteSpace(latestStats.ServerHost)
                    ? latestStats.ServerHost.Trim()
                    : (!string.IsNullOrWhiteSpace(cfg.LanHost.HostName) ? cfg.LanHost.HostName.Trim() : cfg.LanHost.Ip);
                result.Insert(0, new ContributingGpuNodeDto
                {
                    NodeId = $"server-{srvName.ToLowerInvariant()}",
                    MachineName = srvName,
                    Role = "server",
                    GpuName = latestStats.Gpu.Name,
                    VramTotalMb = latestStats.Gpu.VramTotalMb,
                    VramUsedMb = latestStats.Gpu.VramUsedMb,
                    UtilPct = Math.Clamp(latestStats.Gpu.UtilizationPct, 0, 100),
                    Online = true,
                    IsLocalMachine = false
                });
            }

            if (!hasLocalHostNode && localGpu?.Available == true && localGpu.VramTotalMb > 0)
            {
                result.Add(new ContributingGpuNodeDto
                {
                    NodeId = localHostNodeId,
                    MachineName = localMachine,
                    Role = "host",
                    GpuName = string.IsNullOrWhiteSpace(localGpu.Name) ? "Host GPU" : localGpu.Name.Trim(),
                    VramTotalMb = Math.Max(0L, localGpu.VramTotalMb),
                    VramUsedMb = Math.Clamp(localGpu.VramUsedMb, 0, Math.Max(0, localGpu.VramTotalMb)),
                    UtilPct = Math.Clamp(localGpu.UtilizationPct, 0, 100),
                    Online = true,
                    IsLocalMachine = true
                });
            }

            GpuInfo? pooledOn = result.Count > 0
                ? LanStatsServer.AggregatePooledGpu(result, localGpu ?? new GpuInfo { Available = false })
                : localGpu;
            return (result, pooledOn);
        }

        // Cluster Main Server PC: show THIS Main Server PC + every contributing Host / OfloNode peer
        bool serverPresent = false;
        foreach (var n in rawNodes)
        {
            bool isThisServer = string.Equals(n.NodeId, localServerNodeId, StringComparison.OrdinalIgnoreCase)
                || (string.Equals(n.Role, "server", StringComparison.OrdinalIgnoreCase) && n.IsLocalMachine);
            if (isThisServer) serverPresent = true;
            result.Add(n with { IsLocalMachine = isThisServer });
        }

        if (!serverPresent && localGpu?.Available == true && localGpu.VramTotalMb > 0)
        {
            result.Insert(0, new ContributingGpuNodeDto
            {
                NodeId = localServerNodeId,
                MachineName = localMachine,
                Role = "server",
                GpuName = string.IsNullOrWhiteSpace(localGpu.Name) ? "Server GPU" : localGpu.Name.Trim(),
                VramTotalMb = Math.Max(0L, localGpu.VramTotalMb),
                VramUsedMb = Math.Clamp(localGpu.VramUsedMb, 0, Math.Max(0, localGpu.VramTotalMb)),
                UtilPct = Math.Clamp(localGpu.UtilizationPct, 0, 100),
                Online = true,
                IsLocalMachine = true
            });
        }

        GpuInfo? pooledSrv = result.Count > 0
            ? LanStatsServer.AggregatePooledGpu(result, localGpu ?? new GpuInfo { Available = false })
            : localGpu;
        return (result, pooledSrv);
    }

    public event Action<OfloConfig>? ConfigUpdated;

    public ServerSettingsPanel()
    {
        InitializeComponent();
        ServerTargetSegmented.SetItems("This PC", "Main Server");
        ServerTargetSegmented.SelectIndex(0, raiseEvent: false);
        ServerTargetSegmented.SelectionChanged += idx =>
        {
            _targetPairedMainServer = idx == 1;
            var store = _configStore ?? App.Instance?.OfloConfigStore;
            if (store != null)
            {
                var cfg = store.Load();
                _ = RefreshStatusAsync(cfg);
            }
        };
        UpdateLevelCardVisuals();
        Unloaded += (_, _) => UnsubscribeLiveEvents();
    }

    public void Configure(
        OfloConfigStore configStore,
        OfloControlClient? controlClient = null,
        ServerModeController? serverModeController = null,
        Func<CancellationToken, Task<ServerModeSnapshot?>>? statusOverrideAsync = null)
    {
        UnsubscribeLiveEvents();
        _configStore = configStore ?? throw new ArgumentNullException(nameof(configStore));
        _controlClient = controlClient;
        _serverModeController = serverModeController ?? App.Instance?.ServerModeController ?? new ServerModeController();
        _statusOverrideAsync = statusOverrideAsync;
        SubscribeLiveEvents();

        var cfg = _configStore.Load();
        SyncStateFromConfig(cfg);
    }

    private void SubscribeLiveEvents()
    {
        if (_configStore != null)
        {
            _subscribedStore = _configStore;
            _subscribedStore.ConfigChanged += OnExternalConfigChanged;
        }
        var poller = App.Instance?.StatsPoller;
        if (poller != null)
        {
            _subscribedPoller = poller;
            _subscribedPoller.SnapshotUpdated += OnPollerSnapshotUpdated;
        }
    }

    private void UnsubscribeLiveEvents()
    {
        if (_subscribedStore != null)
        {
            _subscribedStore.ConfigChanged -= OnExternalConfigChanged;
            _subscribedStore = null;
        }
        if (_subscribedPoller != null)
        {
            _subscribedPoller.SnapshotUpdated -= OnPollerSnapshotUpdated;
            _subscribedPoller = null;
        }
    }

    private void OnExternalConfigChanged(OfloConfig cfg)
    {
        Dispatcher.BeginInvoke(() =>
        {
            if (!IsLoaded) return;
            _ = RefreshStatusAsync(cfg);
        });
    }

    private void OnPollerSnapshotUpdated(StatsSnapshot snap)
    {
        if ((DateTime.UtcNow - _lastLiveSnapshotRenderUtc).TotalSeconds < 1.5) return;
        _lastLiveSnapshotRenderUtc = DateTime.UtcNow;
        Dispatcher.BeginInvoke(() =>
        {
            if (!IsLoaded || _configStore == null || _lastSnap == null) return;
            _lastClusterStats = snap;
            RenderSnapshot(_configStore.Load(), _lastSnap);
        });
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
        bool hasPairedServer = cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip);
        bool isClusterHost = OfloConfigStore.IsClusterConsumerHost(cfg);
        bool canShowTargetToggle = isClusterHost && hasPairedServer;
        if (ServerTargetSegmented != null)
        {
            ServerTargetSegmented.Visibility = canShowTargetToggle ? Visibility.Visible : Visibility.Collapsed;
            if (!canShowTargetToggle)
                _targetPairedMainServer = cfg.Role == OfloRole.Client && hasPairedServer;
            else
                ServerTargetSegmented.SelectIndex(_targetPairedMainServer ? 1 : 0, raiseEvent: false);
        }

        bool runsLocally = ShouldRunServerModeLocally(cfg) && !_targetPairedMainServer;
        bool canManage = runsLocally || hasPairedServer;
        if (ClientManagedCard != null)
            ClientManagedCard.Visibility = canManage ? Visibility.Collapsed : Visibility.Visible;
        if (ServerLocalHostPanel != null)
            ServerLocalHostPanel.Visibility = canManage ? Visibility.Visible : Visibility.Collapsed;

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

        if (ServerModeTradeoffBanner != null)
            ServerModeTradeoffBanner.Content = LocalAideMonitor.Domain.OptionTradeoffCatalog.ForServerModeLevel(_selectedLevel, isDesktop: false);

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
        _ = activeKey;
        _ = activeTint;
        badge.Visibility = Visibility.Collapsed;
        if (isActiveLive || selected)
        {
            cardBtn.SetResourceReference(Control.BackgroundProperty, "SurfaceControlHover");
            cardBtn.SetResourceReference(Control.BorderBrushProperty, "BorderActive");
            cardBtn.BorderThickness = new Thickness(1.5);
            cardBtn.Padding = new Thickness(11.5, 9.5, 11.5, 9.5);
            title.SetResourceReference(TextBlock.ForegroundProperty, "TextPrimary");
            tagline.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
        }
        else
        {
            cardBtn.SetResourceReference(Control.BackgroundProperty, "SurfaceControl");
            cardBtn.SetResourceReference(Control.BorderBrushProperty, "GlassCardBorder");
            cardBtn.BorderThickness = new Thickness(1);
            cardBtn.Padding = new Thickness(12, 10, 12, 10);
            title.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
            tagline.SetResourceReference(TextBlock.ForegroundProperty, "TextTertiary");
        }
    }

    private void UpdatePrimaryActionButtonLabel()
    {
        if (ApplyServerModeBtn == null) return;
        ApplyServerModeBtn.Content = IsCurrentlyActive() ? "Apply Level" : "Enable Server Mode";
    }

    private async void RefreshStatus_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            var store = _configStore ?? App.Instance?.OfloConfigStore;
            if (store == null) return;
            await RefreshStatusAsync(store.Load());
        }
        catch (Exception ex)
        {
            System.Diagnostics.Trace.WriteLine($"[ServerSettingsPanel] RefreshStatus_Click error: {ex.Message}");
        }
    }

    private async void ApplyServerMode_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            await ExecuteActionAsync(isRestore: false);
        }
        catch (Exception ex)
        {
            System.Diagnostics.Trace.WriteLine($"[ServerSettingsPanel] ApplyServerMode_Click error: {ex.Message}");
        }
    }

    private async void RestoreDesktop_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            await ExecuteActionAsync(isRestore: true);
        }
        catch (Exception ex)
        {
            System.Diagnostics.Trace.WriteLine($"[ServerSettingsPanel] RestoreDesktop_Click error: {ex.Message}");
        }
    }

    private async Task RefreshStatusAsync(OfloConfig cfg)
    {
        bool hasPairedServer = cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip);
        bool runLocally = ShouldRunServerModeLocally(cfg) && !(_targetPairedMainServer && hasPairedServer);
        var targetMode = runLocally ? EngineTargetMode.LocalEngine : (hasPairedServer ? EngineTargetMode.ClientPaired : EngineTargetMode.ClientUnpaired);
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
                    // Cluster Host opted IN to Contribute -> probe THIS PC's live GPU AND pull
                    // the paired Main Server PC's live cluster snapshot so BOTH PCs show up in SERVER!
                    localGpu = await Task.Run(() => LanStatsServer.QueryNvidiaSmi());
                    metricsSnap = snap;
                    _lastClusterStats = await FetchClusterStatsSnapshotAsync(cfg);
                }
                else if (isClusterHost && !showLocalTelemetry)
                {
                    // Cluster Host opted OUT of Contribute -> NEVER display this PC's local telemetry;
                    // fetch the paired Main Server PC's remote telemetry instead (if paired).
                    _lastClusterStats = await FetchClusterStatsSnapshotAsync(cfg);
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
                    if (OfloConfigStore.IsClusterServer(cfg))
                    {
                        _lastClusterStats = App.Instance?.StatsPoller?.HostServer?.GetSnapshot()
                            ?? App.Instance?.StatsPoller?.Latest;
                        if (snap.GpuVramTotalMb <= 0)
                            localGpu = await Task.Run(() => LanStatsServer.QueryNvidiaSmi());
                    }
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

    private static async Task<StatsSnapshot?> FetchClusterStatsSnapshotAsync(OfloConfig cfg)
    {
        var poller = App.Instance?.StatsPoller;
        if (cfg.LanHost == null || string.IsNullOrWhiteSpace(cfg.LanHost.Ip))
            return poller?.Latest;

        var latest = poller?.Latest;
        if (latest != null && latest.SourceKind == SnapshotSourceKind.RemoteLanHost && latest.ContributingNodes.Count > 0)
            return latest;

        if (poller != null)
        {
            try { await poller.RequestSyncAsync(forceRefresh: true); } catch { }
            latest = poller.Latest;
            if (latest != null && latest.SourceKind == SnapshotSourceKind.RemoteLanHost && (latest.ContributingNodes.Count > 0 || latest.Gpu.Available))
                return latest;
        }

        // Direct lightweight /stats fallback if StatsPoller hasn't polled the paired Main Server PC yet
        try
        {
            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(2.5) };
            int port = cfg.LanHost.MonitorPort is >= 1 and <= 65535 ? cfg.LanHost.MonitorPort : LanStatsServer.DefaultPort;
            using var resp = await http.GetAsync($"http://{cfg.LanHost.Ip}:{port}/stats");
            if (resp.IsSuccessStatusCode)
            {
                string json = await resp.Content.ReadAsStringAsync();
                var parsed = JsonSerializer.Deserialize<StatsSnapshot>(json);
                if (parsed != null)
                {
                    parsed.SourceKind = SnapshotSourceKind.RemoteLanHost;
                    return parsed;
                }
            }
        }
        catch { }

        return poller?.Latest;
    }

    private void RenderUnpaired()
    {
        StatusPillText.Text = "Unpaired";
        StatusPillBorder.Background = Brushes.Transparent;
        StatusPillBorder.BorderBrush = Brushes.Transparent;
        StatusPillDot.SetResourceReference(System.Windows.Shapes.Shape.FillProperty, "SignalWarning");
        StatusPillText.SetResourceReference(TextBlock.ForegroundProperty, "SignalWarning");
        ServerTargetSubtitleText.Text = "Pair this Client PC with your GPU Server to manage Server Mode remotely.";
        ApplyServerModeBtn.IsEnabled = false;
        RestoreDesktopBtn.IsEnabled = false;
        UpdateLevelCardVisuals();
    }

    private void RenderSnapshot(OfloConfig cfg, ServerModeSnapshot? snap)
    {
        bool hasPairedServer = cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip);
        bool runLocally = ShouldRunServerModeLocally(cfg) && !(_targetPairedMainServer && hasPairedServer);
        var targetMode = runLocally ? EngineTargetMode.LocalEngine : (hasPairedServer ? EngineTargetMode.ClientPaired : EngineTargetMode.ClientUnpaired);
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
        bool isClusterServer = OfloConfigStore.IsClusterServer(cfg);
        bool showLocalTelemetry = ShouldShowLocalHostTelemetry(cfg);
        var metricsSnap = isClusterHost && !showLocalTelemetry ? _lastMetricsSnap : (_lastMetricsSnap ?? snap);

        StatsSnapshot? clusterStats = _lastClusterStats
            ?? (isClusterServer ? App.Instance?.StatsPoller?.HostServer?.GetSnapshot() : null)
            ?? App.Instance?.StatsPoller?.Latest;

        GpuInfo? localGpuForCluster = _lastLocalGpu;
        if (localGpuForCluster == null && isClusterServer && metricsSnap != null && metricsSnap.GpuVramTotalMb > 0)
        {
            localGpuForCluster = new GpuInfo
            {
                Available = true,
                Name = !string.IsNullOrWhiteSpace(_gpuNameOverride) ? _gpuNameOverride : (clusterStats?.Gpu.Name ?? "Server GPU"),
                VramTotalMb = (int)Math.Round(metricsSnap.GpuVramTotalMb),
                VramUsedMb = (int)Math.Round(metricsSnap.GpuVramUsedMb),
                UtilizationPct = (int)Math.Round(metricsSnap.GpuUtilPct),
                TempC = (int)Math.Round(metricsSnap.GpuTempC)
            };
        }

        var (clusterNodes, pooledClusterGpu) = ResolveClusterNodesForDisplay(cfg, clusterStats, localGpuForCluster);

        // Resolve GPU telemetry strictly according to Contribute opt-in rules:
        // - Cluster Host + Contribute ON: show POOLED GPU capacity (Main Server PC + this PC) + individual node cards.
        // - Cluster Host + Contribute OFF: NEVER show local Host GPU; show ONLY remote Main Server PC / cluster-only pool GPU.
        // - Cluster Server: show POOLED GPU capacity (this Main Server PC + contributing Host/OfloNode peers).
        // - Standalone / GPU Server: show local GPU from ServerModeController or StatsPoller.
        GpuInfo? pollerGpu = null;
        if (cfg.Role == OfloRole.Cluster)
        {
            pollerGpu = pooledClusterGpu;
        }
        else
        {
            pollerGpu = App.Instance?.StatsPoller?.Latest?.Gpu;
        }

        if (ServerMetricsTitleText != null && ServerMetricsScopeText != null)
        {
            if (isClusterHost && showLocalTelemetry)
            {
                bool hasMultiNodes = clusterNodes.Count > 1;
                double pooledGb = pooledClusterGpu != null && pooledClusterGpu.VramTotalMb > 0
                    ? pooledClusterGpu.VramTotalMb / 1024.0
                    : 0;
                ServerMetricsTitleText.Text = hasMultiNodes
                    ? $"Cluster Pool Metrics & GPU Capacity ({clusterNodes.Count} PCs · Contributing)"
                    : $"Server Metrics & GPU Capacity · {cfg.MachineName}";
                ServerMetricsScopeText.Text = hasMultiNodes
                    ? $"Contributing to cluster pool · combining Main Server ({hostName}) and {cfg.MachineName} for {pooledGb:0.0} GB VRAM."
                    : (cfg.LanHost != null
                        ? $"Contributing to cluster pool · showing live GPU & system telemetry (waiting for Main Server {hostName} stats)."
                        : "Contributing enabled · pair with your Main Server in Network & Cluster to pool GPUs.");
                ServerMetricsScopeText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
                ServerMetricsScopeText.Visibility = Visibility.Visible;
            }
            else if (isClusterHost && !showLocalTelemetry)
            {
                bool isPaired = cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip);
                ServerMetricsTitleText.Text = isPaired
                    ? $"Main Server Metrics & GPU Capacity ({hostName})"
                    : "Server Metrics & GPU Capacity (Opted Out)";
                ServerMetricsScopeText.Text = isPaired
                    ? $"Contribute is off · local GPU telemetry hidden; showing Main Server ({cfg.LanHost!.Ip}) and cluster nodes."
                    : "Contribute is off · pair with your Main Server in Network & Cluster, or enable Contribute to view local telemetry.";
                ServerMetricsScopeText.SetResourceReference(TextBlock.ForegroundProperty, "SignalWarning");
                ServerMetricsScopeText.Visibility = Visibility.Visible;
            }
            else if (isClusterServer && clusterNodes.Count > 1)
            {
                double pooledGb = pooledClusterGpu != null && pooledClusterGpu.VramTotalMb > 0
                    ? pooledClusterGpu.VramTotalMb / 1024.0
                    : 0;
                ServerMetricsTitleText.Text = $"Cluster Pool Metrics & GPU Capacity ({clusterNodes.Count} PCs)";
                ServerMetricsScopeText.Text = $"Main Server ({cfg.MachineName}) plus {clusterNodes.Count - 1} contributing peer(s) ({pooledGb:0.0} GB combined VRAM).";
                ServerMetricsScopeText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
                ServerMetricsScopeText.Visibility = Visibility.Visible;
            }
            else
            {
                ServerMetricsTitleText.Text = "Server Metrics & GPU Capacity";
                ServerMetricsScopeText.Visibility = Visibility.Collapsed;
            }
        }
        if (snap == null)
        {
            StatusPillText.Text = "Offline";
            StatusPillBorder.Background = Brushes.Transparent;
            StatusPillBorder.BorderBrush = Brushes.Transparent;
            StatusPillDot.SetResourceReference(System.Windows.Shapes.Shape.FillProperty, "TextTertiary");
            StatusPillText.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
            ServerTargetSubtitleText.Text = $"{targetLabel} · Server Mode unavailable";
            ApplyServerModeBtn.IsEnabled = false;
            RestoreDesktopBtn.IsEnabled = false;
            UpdateLevelCardVisuals();
            return;
        }

        bool isActive = IsCurrentlyActive();
        bool notInstalled = snap.ParsedPhase == ServerModePhase.NotInstalled;

        string activeLvlLabel = "";
        if (ServerModeConfig.TryParseLevel(snap.ActiveLevel, out var parsedLvl))
            activeLvlLabel = parsedLvl.ToString();
        else if (!string.IsNullOrWhiteSpace(snap.ActiveProfile) && ServerModeConfig.TryParseLevel(snap.ActiveProfile, out var profLvl))
            activeLvlLabel = profLvl.ToString();
        else
            activeLvlLabel = "Medium";

        StatusPillBorder.Background = Brushes.Transparent;
        StatusPillBorder.BorderBrush = Brushes.Transparent;
        if (isActive)
        {
            StatusPillText.Text = $"Server · {activeLvlLabel}";
            StatusPillDot.SetResourceReference(System.Windows.Shapes.Shape.FillProperty, "SignalLocal");
            StatusPillText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
        }
        else if (notInstalled)
        {
            StatusPillText.Text = "Not Installed";
            StatusPillDot.SetResourceReference(System.Windows.Shapes.Shape.FillProperty, "TextTertiary");
            StatusPillText.SetResourceReference(TextBlock.ForegroundProperty, "TextTertiary");
        }
        else
        {
            StatusPillText.Text = "Desktop";
            StatusPillDot.SetResourceReference(System.Windows.Shapes.Shape.FillProperty, "TextTertiary");
            StatusPillText.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
        }

        ServerTargetSubtitleText.Text = notInstalled
            ? $"{targetLabel} · Helper not installed"
            : $"{targetLabel} · Reversible RAM/CPU/VRAM reclaim";

        // GPU capacity & fit recommendation:
        // When in Cluster mode with pooled GPUs (multiple PCs or Cluster Host), prefer pooledClusterGpu
        // so the top capacity bar reflects ALL contributing GPUs rather than only the local GPU.
        bool usePooledClusterGpu = cfg.Role == OfloRole.Cluster
            && pollerGpu != null
            && pollerGpu.Available
            && pollerGpu.VramTotalMb > 0
            && (clusterNodes.Count > 1 || isClusterHost);

        double vramTotalMb = usePooledClusterGpu
            ? pollerGpu!.VramTotalMb
            : ((metricsSnap?.GpuVramTotalMb ?? 0) > 0 ? metricsSnap!.GpuVramTotalMb : (pollerGpu?.Available == true ? pollerGpu.VramTotalMb : 0));
        double vramUsedMb = usePooledClusterGpu
            ? pollerGpu!.VramUsedMb
            : ((metricsSnap?.GpuVramUsedMb ?? 0) > 0 ? metricsSnap!.GpuVramUsedMb : (pollerGpu?.Available == true ? pollerGpu.VramUsedMb : 0));
        double vramFreeMb = usePooledClusterGpu
            ? Math.Max(0, vramTotalMb - vramUsedMb)
            : ((metricsSnap?.GpuVramFreeMb ?? 0) > 0 ? metricsSnap!.GpuVramFreeMb : Math.Max(0, vramTotalMb - vramUsedMb));
        double gpuUtil = usePooledClusterGpu
            ? pollerGpu!.UtilizationPct
            : ((metricsSnap?.GpuUtilPct ?? 0) > 0 ? metricsSnap!.GpuUtilPct : (pollerGpu?.Available == true ? pollerGpu.UtilizationPct : 0));
        double gpuTemp = (metricsSnap?.GpuTempC ?? 0) > 0 ? metricsSnap!.GpuTempC : (pollerGpu?.Available == true ? pollerGpu.TempC : 0);

        string gpuName = usePooledClusterGpu && !string.IsNullOrWhiteSpace(pollerGpu!.Name)
            ? pollerGpu.Name
            : (!string.IsNullOrWhiteSpace(_gpuNameOverride)
                ? _gpuNameOverride
                : (pollerGpu?.Available == true && !string.IsNullOrWhiteSpace(pollerGpu.Name)
                    ? pollerGpu.Name
                    : (isClusterHost && !showLocalTelemetry
                        ? "Local Host GPU Excluded (Contribute OFF)"
                        : "GPU Telemetry")));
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

        RenderClusterNodesBreakdown(cfg, clusterNodes, pooledClusterGpu);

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
        if (isClusterHost)
        {
            PairedClientsText.Text = cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip)
                ? $"Paired -> {hostName}"
                : "Not paired";
        }
        else
        {
            int livePairedCount = (App.Instance?.PairingManager ?? App.Instance?.StatsPoller?.PairingManager)?.GetPairedClients().Count ?? 0;
            int totalPaired = Math.Max(Math.Max(0, snap.PairedClientCount), livePairedCount);
            PairedClientsText.Text = $"{totalPaired} connected";
        }

        bool canControl = !notInstalled && !_busy;
        ApplyServerModeBtn.IsEnabled = canControl;
        RestoreDesktopBtn.IsEnabled = canControl && (isActive || snap.BootTierApplied);
        UpdateLevelCardVisuals();
    }

    private void RenderClusterNodesBreakdown(
        OfloConfig cfg,
        IReadOnlyList<ContributingGpuNodeDto> nodes,
        GpuInfo? pooledGpu)
    {
        if (ClusterNodesBreakdownBorder == null || ClusterNodesBreakdownPanel == null) return;
        ClusterNodesBreakdownPanel.Children.Clear();

        if (cfg.Role != OfloRole.Cluster)
        {
            ClusterNodesBreakdownBorder.Visibility = Visibility.Collapsed;
            return;
        }

        ClusterNodesBreakdownBorder.Visibility = Visibility.Visible;
        long totalVramMb = nodes.Sum(n => Math.Max(0L, n.VramTotalMb));
        if (totalVramMb <= 0 && pooledGpu != null && pooledGpu.VramTotalMb > 0)
            totalVramMb = pooledGpu.VramTotalMb;

        if (ClusterNodesHeaderText != null)
            ClusterNodesHeaderText.Text = $"CONTRIBUTING CLUSTER PCS ({nodes.Count} {(nodes.Count == 1 ? "GPU" : "GPUS")})";
        if (ClusterNodesTotalBadge != null)
            ClusterNodesTotalBadge.Text = totalVramMb > 0 ? $"{totalVramMb / 1024.0:0.0} GB POOLED" : "AWAITING PEERS";

        if (nodes.Count == 0)
        {
            var empty = new TextBlock
            {
                Text = OfloConfigStore.IsClusterConsumerHost(cfg)
                    ? "No contributing cluster GPUs detected yet. Pair with your Main Server PC in CLUSTER."
                    : "No contributing peer PCs connected yet. Pair a Host PC or OfloNode in CLUSTER to pool GPUs.",
                FontSize = 10.5,
                TextWrapping = TextWrapping.Wrap
            };
            empty.SetResourceReference(StyleProperty, "TypeCallout");
            ClusterNodesBreakdownPanel.Children.Add(empty);
            return;
        }

        foreach (var n in nodes)
        {
            string roleBadge = n.Role.ToLowerInvariant() switch
            {
                "server" => n.IsLocalMachine ? "MAIN SERVER · THIS PC" : "MAIN SERVER",
                "node" => "CLUSTER NODE",
                _ => n.IsLocalMachine ? "HOST · THIS PC" : "HOST PEER"
            };

            var rowBorder = new Border
            {
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(10),
                Padding = new Thickness(10, 7, 10, 7),
                Margin = new Thickness(0, 0, 0, 5)
            };
            rowBorder.SetResourceReference(Border.BackgroundProperty, "SurfaceCard");
            rowBorder.SetResourceReference(Border.BorderBrushProperty, n.IsLocalMachine ? "SignalLocal" : "BorderHairline");

            var dock = new DockPanel();
            var rightStats = new StackPanel
            {
                Orientation = Orientation.Horizontal,
                VerticalAlignment = VerticalAlignment.Center
            };
            var vramTxt = new TextBlock
            {
                Text = FormatNodeVramSummary(n.VramUsedMb, n.VramTotalMb),
                FontSize = 10.5,
                FontWeight = FontWeights.SemiBold,
                Margin = new Thickness(0, 0, 10, 0),
                VerticalAlignment = VerticalAlignment.Center
            };
            vramTxt.SetResourceReference(StyleProperty, "TypeCaption");
            vramTxt.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
            rightStats.Children.Add(vramTxt);

            var utilTxt = new TextBlock
            {
                Text = $"UTIL {Math.Clamp(n.UtilPct, 0, 100)}%",
                FontSize = 10,
                VerticalAlignment = VerticalAlignment.Center
            };
            utilTxt.SetResourceReference(StyleProperty, "TypeCaption");
            utilTxt.SetResourceReference(TextBlock.ForegroundProperty, "AccentPrimary");
            rightStats.Children.Add(utilTxt);

            DockPanel.SetDock(rightStats, Dock.Right);
            dock.Children.Add(rightStats);

            var leftInfo = new StackPanel();
            var titleLine = new TextBlock
            {
                Text = $"{n.MachineName}  ·  [{roleBadge}]",
                FontSize = 11,
                TextTrimming = TextTrimming.CharacterEllipsis
            };
            titleLine.SetResourceReference(StyleProperty, "TypeHeadline");
            leftInfo.Children.Add(titleLine);

            var gpuLine = new TextBlock
            {
                Text = string.IsNullOrWhiteSpace(n.GpuName) ? "GPU telemetry pending" : n.GpuName,
                FontSize = 10,
                TextTrimming = TextTrimming.CharacterEllipsis
            };
            gpuLine.SetResourceReference(StyleProperty, "TypeCaption");
            leftInfo.Children.Add(gpuLine);

            dock.Children.Add(leftInfo);
            rowBorder.Child = dock;
            ClusterNodesBreakdownPanel.Children.Add(rowBorder);
        }
    }

    public static string FormatNodeVramSummary(long usedMb, long totalMb)
    {
        double usedGb = Math.Max(0, usedMb) / 1024.0;
        double totalGb = Math.Max(0, totalMb) / 1024.0;
        return string.Create(CultureInfo.InvariantCulture, $"{usedGb:0.0} / {totalGb:0.0} GB");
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
        bool hasPairedServer = cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip);
        bool runLocally = ShouldRunServerModeLocally(cfg) && !(_targetPairedMainServer && hasPairedServer);
        var targetMode = runLocally ? EngineTargetMode.LocalEngine : (hasPairedServer ? EngineTargetMode.ClientPaired : EngineTargetMode.ClientUnpaired);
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
