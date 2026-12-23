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
    private ClusterNetworkLinkMode _selectedNetworkLinkMode = ClusterNetworkLinkMode.Lan;
    private ClusterTransportMode _syncedTransportMode = ClusterTransportMode.Auto;
    private ClusterMachineRole _selectedClusterRole = ClusterMachineRole.Server;
    private bool _contributeHostHardware = true;
    private bool _suppressUiEvents;
    private bool _hasPendingLocalEdits;
    private ServerModeSnapshot? _lastSnap;
    private string _gpuNameOverride = "";
    private bool _busy;

    public event Action<OfloConfig>? ConfigUpdated;

    public ServerSettingsPanel()
    {
        _suppressUiEvents = true;
        InitializeComponent();
        UpdateLevelCardVisuals();
        UpdateNetworkLinkVisuals();
        UpdateClusterRoleVisuals(OfloConfig.Default);
        _suppressUiEvents = false;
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
    /// Flushes any pending local Server Settings edits (ServerMode level, LAN/Ethernet link mode,
    /// Cluster Server/Host switch, and Host GPU &amp; RAM contribution toggle) when SettingsSheet closes.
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
        _suppressUiEvents = true;
        try
        {
            _selectedLevel = (cfg.ServerMode ?? ServerModeConfig.Default).ParsedLevel;
            var cluster = cfg.Cluster ?? ClusterConfigDto.Default;
            _syncedTransportMode = cluster.TransportMode;
            _selectedNetworkLinkMode = cluster.NetworkLinkMode;
            _selectedClusterRole = cluster.NodeMode;
            _contributeHostHardware = cluster.ContributeHostHardware;

            if (ServerContributeHostToggle != null)
                ServerContributeHostToggle.IsChecked = _contributeHostHardware;

            _hasPendingLocalEdits = false;
            UpdateLevelCardVisuals();
            UpdateNetworkLinkVisuals();
            UpdateClusterRoleVisuals(cfg);
        }
        finally
        {
            _suppressUiEvents = false;
        }
    }

    private OfloConfig BuildUpdatedConfig(OfloConfig cur)
    {
        var curCluster = cur.Cluster ?? ClusterConfigDto.Default;
        var resolvedTransport = _selectedNetworkLinkMode.ToTransportMode(_syncedTransportMode);
        var nextCluster = curCluster with
        {
            NetworkLinkMode = _selectedNetworkLinkMode,
            TransportMode = resolvedTransport,
            NodeMode = cur.Role == OfloRole.Cluster ? _selectedClusterRole : curCluster.NodeMode,
            ContributeHostHardware = cur.Role == OfloRole.Cluster ? _contributeHostHardware : curCluster.ContributeHostHardware
        };
        return cur with
        {
            ServerMode = (cur.ServerMode ?? ServerModeConfig.Default) with
            {
                Level = ServerModeConfig.ToLevelString(_selectedLevel)
            },
            Cluster = nextCluster
        };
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

    private void NetworkLinkMode_Click(object sender, RoutedEventArgs e)
    {
        if (!IsInitialized || _suppressUiEvents || sender is not FrameworkElement fe || fe.Tag is not string raw)
            return;

        var nextMode = string.Equals(raw, "Ethernet", StringComparison.OrdinalIgnoreCase)
            ? ClusterNetworkLinkMode.Ethernet
            : ClusterNetworkLinkMode.Lan;

        _selectedNetworkLinkMode = nextMode;
        _syncedTransportMode = nextMode.ToTransportMode(_syncedTransportMode);
        _hasPendingLocalEdits = true;
        UpdateNetworkLinkVisuals();
        PersistServerSettingsImmediate(projectCompatFiles: true);

        SetFeedback($"Network link mode set to {nextMode.ToDisplayLabel()}.", "SignalLocal");
    }

    private void ClusterRoleSwitch_Click(object sender, RoutedEventArgs e)
    {
        if (!IsInitialized || _suppressUiEvents || sender is not FrameworkElement fe || fe.Tag is not string raw)
            return;

        var nextRole = string.Equals(raw, "Host", StringComparison.OrdinalIgnoreCase)
            ? ClusterMachineRole.Host
            : ClusterMachineRole.Server;

        _selectedClusterRole = nextRole;
        _hasPendingLocalEdits = true;
        var cur = (_configStore ?? App.Instance?.OfloConfigStore)?.Load() ?? OfloConfig.Default;
        UpdateClusterRoleVisuals(cur with
        {
            Cluster = (cur.Cluster ?? ClusterConfigDto.Default) with
            {
                NodeMode = nextRole,
                ContributeHostHardware = _contributeHostHardware
            }
        });
        PersistServerSettingsImmediate(projectCompatFiles: true);

        SetFeedback(
            nextRole == ClusterMachineRole.Server
                ? "Cluster role set to SERVER (Main AI Server)."
                : "Cluster role set to HOST (Workstation Host).",
            "SignalLocal");
    }

    private void ContributeHostToggle_Changed(object sender, RoutedEventArgs e)
    {
        if (!IsInitialized || _suppressUiEvents || ServerContributeHostToggle == null)
            return;

        _contributeHostHardware = ServerContributeHostToggle.IsChecked != false;
        _hasPendingLocalEdits = true;
        var cur = (_configStore ?? App.Instance?.OfloConfigStore)?.Load() ?? OfloConfig.Default;
        UpdateClusterRoleVisuals(cur with
        {
            Cluster = (cur.Cluster ?? ClusterConfigDto.Default) with
            {
                NodeMode = _selectedClusterRole,
                ContributeHostHardware = _contributeHostHardware
            }
        });
        PersistServerSettingsImmediate(projectCompatFiles: true);

        SetFeedback(
            _contributeHostHardware
                ? "Host GPU & RAM contribution ON (inference + multi-GPU cluster training)."
                : "Host GPU & RAM contribution OFF (Host consumes cluster without lending local GPU/RAM).",
            _contributeHostHardware ? "SignalLocal" : "SignalWarning");
    }

    private void UpdateNetworkLinkVisuals()
    {
        if (!IsInitialized || NetworkLanCardBtn == null || NetworkEthernetCardBtn == null) return;

        bool isEth = _selectedNetworkLinkMode == ClusterNetworkLinkMode.Ethernet;
        StyleLevelCard(NetworkLanCardBtn, NetworkLanBadge, NetworkLanBadgeText, NetworkLanTitle, NetworkLanTagline,
            selected: !isEth, isActiveLive: false, activeKey: "SignalLocal", activeTint: "TintLocalBg");
        StyleLevelCard(NetworkEthernetCardBtn, NetworkEthernetBadge, NetworkEthernetBadgeText, NetworkEthernetTitle, NetworkEthernetTagline,
            selected: isEth, isActiveLive: false, activeKey: "SignalLocal", activeTint: "TintLocalBg");

        if (NetworkTransportSyncText != null)
        {
            var resolved = _selectedNetworkLinkMode.ToTransportMode(_syncedTransportMode);
            NetworkTransportSyncText.Text = $"Synced Cluster Transport: {resolved.ToDisplayLabel()}";
        }

        if (ServerNetworkNicBadgeText != null)
        {
            var ifaces = LanAddressPolicy.GetLocalClusterInterfaces();
            if (ifaces.Count == 0)
            {
                ServerNetworkNicBadgeText.Text = "LOOPBACK (127.0.0.1)";
                ServerNetworkNicBadgeText.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
            }
            else
            {
                var pref = ifaces[0];
                string kind = pref.LinkClass == ClusterLinkClass.WiredEthernet
                    ? (pref.IsLinkLocal ? "DIRECT ETH" : "WIRED ETH")
                    : "WI-FI";
                string spd = pref.SpeedMbps >= 1000 ? $"{pref.SpeedMbps / 1000.0:0.#}G" : $"{pref.SpeedMbps}M";
                ServerNetworkNicBadgeText.Text = $"{kind} · {pref.Address} ({spd})";
                ServerNetworkNicBadgeText.SetResourceReference(
                    TextBlock.ForegroundProperty,
                    pref.LinkClass == ClusterLinkClass.WiredEthernet ? "SignalLocal" : "SignalWarning");
            }
        }
    }

    private void UpdateClusterRoleVisuals(OfloConfig cfg)
    {
        if (!IsInitialized || ClusterRoleCard == null) return;

        bool isCluster = cfg.Role == OfloRole.Cluster;
        ClusterRoleCard.Visibility = isCluster ? Visibility.Visible : Visibility.Collapsed;
        if (!isCluster) return;

        bool isServer = _selectedClusterRole == ClusterMachineRole.Server;
        StyleLevelCard(ServerClusterServerBtn, ServerClusterServerBadge, ServerClusterServerBadgeText, ServerClusterServerTitle, ServerClusterServerTagline,
            selected: isServer, isActiveLive: false, activeKey: "SignalLocal", activeTint: "TintLocalBg");
        StyleLevelCard(ServerClusterHostBtn, ServerClusterHostBadge, ServerClusterHostBadgeText, ServerClusterHostTitle, ServerClusterHostTagline,
            selected: !isServer, isActiveLive: false, activeKey: "SignalLocal", activeTint: "TintLocalBg");

        if (ServerContributeHostPanel != null)
            ServerContributeHostPanel.Visibility = isServer ? Visibility.Collapsed : Visibility.Visible;
        if (ServerPrimaryContribNote != null)
            ServerPrimaryContribNote.Visibility = isServer ? Visibility.Visible : Visibility.Collapsed;

        if (ServerClusterRolePill != null && ServerClusterRolePillText != null)
        {
            ServerClusterRolePillText.Text = isServer
                ? "SERVER"
                : (_contributeHostHardware ? "HOST · POOL ON" : "HOST · CONSUME ONLY");
            string tone = isServer || _contributeHostHardware ? "SignalLocal" : "SignalWarning";
            string tint = isServer || _contributeHostHardware ? "TintLocalBg" : "TintWarningBg";
            ServerClusterRolePill.SetResourceReference(Border.BackgroundProperty, tint);
            ServerClusterRolePill.SetResourceReference(Border.BorderBrushProperty, tone);
            ServerClusterRolePillText.SetResourceReference(TextBlock.ForegroundProperty, tone);
        }

        if (ServerContributeStatusBadge != null && ServerContributeStatusText != null)
        {
            ServerContributeStatusText.Text = _contributeHostHardware ? "POOL ON" : "EXCLUDED";
            ServerContributeStatusBadge.SetResourceReference(Border.BackgroundProperty, _contributeHostHardware ? "TintLocalBg" : "TintWarningBg");
            ServerContributeStatusBadge.SetResourceReference(Border.BorderBrushProperty, _contributeHostHardware ? "SignalLocal" : "SignalWarning");
            ServerContributeStatusText.SetResourceReference(TextBlock.ForegroundProperty, _contributeHostHardware ? "SignalLocal" : "SignalWarning");
        }

        if (ServerContributeHintText != null)
        {
            ServerContributeHintText.Text = _contributeHostHardware
                ? "ON — This Host contributes its GPU & RAM to both cluster inference (Halda Backbone/Helpers) AND multi-GPU cluster training."
                : "OFF — This Host consumes the cluster only; its local GPU & RAM are excluded from cluster inference AND cluster training.";
        }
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
        var targetMode = OfloConfigStore.ResolveEngineTargetMode(cfg);
        if (targetMode == EngineTargetMode.ClientUnpaired)
        {
            _lastSnap = null;
            RenderUnpaired();
            return;
        }

        try
        {
            ServerModeSnapshot? snap = null;
            if (_statusOverrideAsync != null)
            {
                snap = await _statusOverrideAsync(CancellationToken.None);
            }
            else if (targetMode == EngineTargetMode.ClientPaired)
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
            }
            else
            {
                var ctrl = _serverModeController ?? App.Instance?.ServerModeController ?? new ServerModeController();
                snap = await Task.Run(() => ctrl.ReadStatus());
            }

            _lastSnap = snap;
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
        var targetMode = OfloConfigStore.ResolveEngineTargetMode(cfg);
        string hostName = !string.IsNullOrWhiteSpace(cfg.LanHost?.HostName) ? cfg.LanHost!.HostName : (cfg.LanHost?.Ip ?? "ServerPC");
        string targetLabel = targetMode == EngineTargetMode.ClientPaired
            ? $"Remote GPU Server: {hostName} ({cfg.LanHost!.Ip}:11435)"
            : cfg.Role switch
            {
                OfloRole.Host => $"Local GPU Server: {cfg.MachineName}",
                OfloRole.Cluster => (cfg.Cluster?.NodeMode == ClusterMachineRole.Host
                    ? $"Cluster Workstation Host: {cfg.MachineName}"
                    : $"Cluster Main AI Server: {cfg.MachineName}"),
                _ => $"This PC Only (Local): {cfg.MachineName}"
            };

        var pollerGpu = App.Instance?.StatsPoller?.Latest?.Gpu;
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

        // GPU capacity & fit recommendation
        double vramTotalMb = snap.GpuVramTotalMb > 0 ? snap.GpuVramTotalMb : (pollerGpu?.Available == true ? pollerGpu.VramTotalMb : 0);
        double vramUsedMb = snap.GpuVramUsedMb > 0 ? snap.GpuVramUsedMb : (pollerGpu?.Available == true ? pollerGpu.VramUsedMb : 0);
        double vramFreeMb = snap.GpuVramFreeMb > 0 ? snap.GpuVramFreeMb : Math.Max(0, vramTotalMb - vramUsedMb);
        double gpuUtil = snap.GpuUtilPct > 0 ? snap.GpuUtilPct : (pollerGpu?.Available == true ? pollerGpu.UtilizationPct : 0);
        double gpuTemp = snap.GpuTempC > 0 ? snap.GpuTempC : (pollerGpu?.Available == true ? pollerGpu.TempC : 0);

        string gpuName = !string.IsNullOrWhiteSpace(_gpuNameOverride)
            ? _gpuNameOverride
            : (pollerGpu?.Available == true && !string.IsNullOrWhiteSpace(pollerGpu.Name) ? pollerGpu.Name : "GPU Telemetry");
        GpuNameText.Text = gpuName;
        GpuUtilText.Text = $"UTIL {gpuUtil:0}%";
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
            GpuFitSummaryBadge.Text = "GPU PENDING";
        }

        // System resource recovery grid
        if (snap.RamTotalGb > 0.1)
            SysRamText.Text = $"{snap.RamFreeGb:0.0} / {snap.RamTotalGb:0.0} GB free";
        else
            SysRamText.Text = "— / — GB";

        double ramReclaimed = snap.RamReclaimedMb > 0 ? snap.RamReclaimedMb : (snap.Metrics?.RamReclaimedMb ?? snap.Summary?.RamReclaimedMb ?? snap.Summary?.RamFreedMb ?? 0);
        RamReclaimedText.Text = ramReclaimed > 0.1
            ? (ramReclaimed >= 1024 ? $"{ramReclaimed / 1024.0:0.00} GB" : $"{ramReclaimed:0} MB")
            : "0 MB";
        RamReclaimedText.SetResourceReference(TextBlock.ForegroundProperty, ramReclaimed > 0.1 ? "SignalLocal" : "TextSecondary");

        double cpuDelta = Math.Abs(snap.CpuDeltaPct) > 0.001 ? snap.CpuDeltaPct : (snap.Metrics?.CpuDeltaPct ?? snap.Summary?.CpuDeltaPct ?? 0);
        CpuDeltaText.Text = Math.Abs(cpuDelta) > 0.05
            ? string.Format(CultureInfo.InvariantCulture, "{0:+0.0;-0.0}%", cpuDelta)
            : "0.0%";
        CpuDeltaText.SetResourceReference(TextBlock.ForegroundProperty, cpuDelta < -0.05 ? "SignalLocal" : "TextSecondary");

        int procs = snap.TrimmedProcessCount > 0 ? snap.TrimmedProcessCount
            : (snap.ProcessesTrimmedCount > 0 ? snap.ProcessesTrimmedCount : (snap.Summary?.ProcessesTrimmedCount ?? 0));
        int svcs = snap.StoppedServiceCount > 0 ? snap.StoppedServiceCount
            : (snap.ServicesSuspendedCount > 0 ? snap.ServicesSuspendedCount : (snap.Summary?.ServicesSuspendedCount ?? snap.Summary?.ServicesModified ?? 0));
        TrimmedCountsText.Text = $"{procs} procs · {svcs} svcs";

        string powerPlan = !string.IsNullOrWhiteSpace(snap.ActivePowerPlan) ? snap.ActivePowerPlan
            : (!string.IsNullOrWhiteSpace(snap.Metrics?.ActivePowerPlan) ? snap.Metrics!.ActivePowerPlan : (snap.Summary?.ActivePowerPlan ?? "—"));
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
        var targetMode = OfloConfigStore.ResolveEngineTargetMode(cfg);
        if (targetMode == EngineTargetMode.ClientUnpaired)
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
            if (targetMode == EngineTargetMode.ClientPaired && cfg.LanHost != null)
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
