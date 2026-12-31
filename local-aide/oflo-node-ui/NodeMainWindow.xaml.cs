using System.ComponentModel;
using System.Globalization;
using System.Text;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Threading;
using OfloNode.Models;
using OfloNode.Services;

namespace OfloNode;

public partial class NodeMainWindow : Window
{
    private const int MaxSweepLogChars = 32 * 1024;

    private readonly NodeSupervisorClient _client;
    private readonly NodeSelfHealSupervisor? _selfHealSupervisor;
    private readonly DispatcherTimer? _pollTimer;
    private readonly CancellationTokenSource _lifetimeCts = new();
    private volatile NodeApplianceStatus _latestStatus;
    private string _lastAutoPopulatedCoordinatorIp = string.Empty;
    private bool _allowRealClose;
    private bool _isClosed;
    private bool _busy;
    private int _refreshInFlight;

    public NodeApplianceStatus LatestStatus => _latestStatus;

    public event Action? MinimizeToTrayRequested;
    public event Action<NodeApplianceStatus>? StatusRefreshed;

    public NodeMainWindow(NodeSupervisorClient client, bool autoPoll = true, NodeSelfHealSupervisor? selfHealSupervisor = null)
    {
        InitializeComponent();
        string resolvedVersion = NodeAutoUpdateService.ResolveCurrentVersion();
        NodeBrandVersionText.Text = $"[v{resolvedVersion}]";
        FooterVersionText.Text = $"OfloNode v{resolvedVersion} · Zero Harness Bloat";
        _client = client ?? throw new ArgumentNullException(nameof(client));
        _selfHealSupervisor = selfHealSupervisor;
        _latestStatus = NodeApplianceStatus.CreateDefaultStandby(_client.BaseUrl);
        ApplyStatusSnapshot(_latestStatus);

        if (autoPoll)
        {
            _pollTimer = new DispatcherTimer { Interval = TimeSpan.FromSeconds(3) };
            _pollTimer.Tick += async (_, _) =>
            {
                try { await RefreshStatusAsync(); }
                catch (Exception ex) { System.Diagnostics.Trace.WriteLine($"[NodeMainWindow] Poll tick error: {ex.Message}"); }
            };
            _pollTimer.Start();
            StateChanged += (_, _) => UpdatePollCadence();
            IsVisibleChanged += (_, _) => UpdatePollCadence();
            Loaded += async (_, _) =>
            {
                try
                {
                    UpdatePollCadence();
                    await RefreshStatusAsync();
                }
                catch (Exception ex)
                {
                    System.Diagnostics.Trace.WriteLine($"[NodeMainWindow] Initial load refresh error: {ex.Message}");
                }
            };
        }
    }

    internal void ReportNonFatalError(string summary)
    {
        if (string.IsNullOrWhiteSpace(summary) || _isClosed) return;
        try
        {
            if (Dispatcher.HasShutdownStarted) return;
            if (Dispatcher.CheckAccess())
                AppendLog(summary);
            else
                Dispatcher.BeginInvoke(new Action(() =>
                {
                    if (!_isClosed) AppendLog(summary);
                }));
        }
        catch { }
    }

    private void UpdatePollCadence()
    {
        if (_pollTimer == null || _isClosed) return;
        bool minimizedOrHidden = WindowState == WindowState.Minimized || !IsVisible;
        var desired = minimizedOrHidden ? TimeSpan.FromSeconds(15) : TimeSpan.FromSeconds(3);
        if (_pollTimer.Interval != desired)
            _pollTimer.Interval = desired;
    }

    internal void AllowRealClose() => _allowRealClose = true;

    internal void ForceCloseForSelfTest()
    {
        _pollTimer?.Stop();
        _allowRealClose = true;
        Close();
    }

    protected override void OnClosing(CancelEventArgs e)
    {
        if (!_allowRealClose)
        {
            e.Cancel = true;
            MinimizeToTrayRequested?.Invoke();
            return;
        }
        _pollTimer?.Stop();
        try { _lifetimeCts.Cancel(); } catch { }
        base.OnClosing(e);
    }

    protected override void OnClosed(EventArgs e)
    {
        _isClosed = true;
        _pollTimer?.Stop();
        try { _lifetimeCts.Cancel(); } catch { }
        try { _lifetimeCts.Dispose(); } catch { }
        base.OnClosed(e);
    }

    public async Task RefreshStatusAsync()
    {
        if (_isClosed) return;
        if (Interlocked.CompareExchange(ref _refreshInFlight, 1, 0) != 0)
            return;
        try
        {
            var snap = await _client.GetEnrichedStatusAsync(_lifetimeCts.Token);
            if (_isClosed || Dispatcher.HasShutdownStarted) return;
            ApplyStatusSnapshot(snap);
            StatusRefreshed?.Invoke(snap);
        }
        catch (OperationCanceledException) when (_isClosed)
        {
            // Window closing; ignore canceled poll.
        }
        finally
        {
            Interlocked.Exchange(ref _refreshInFlight, 0);
        }
    }

    public void ApplyStatusSnapshot(NodeApplianceStatus? status)
    {
        if (_isClosed || Dispatcher.HasShutdownStarted) return;
        if (!Dispatcher.CheckAccess())
        {
            Dispatcher.BeginInvoke(new Action(() => ApplyStatusSnapshot(status)));
            return;
        }

        status ??= NodeApplianceStatus.CreateDefaultStandby(_client.BaseUrl);
        NodeApplianceFormatting.NormalizeParsedStatus(status, _client.BaseUrl);
        _latestStatus = status;

        string workerErr = NodeApplianceFormatting.FormatWorkerErrorText(status);
        bool hasWorkerErr = !string.IsNullOrEmpty(workerErr);
        string selfHealAlert = _selfHealSupervisor?.FormatActiveAlertBanner() ?? string.Empty;
        string mixedHeaderStrip = NodeApplianceFormatting.FormatMixedLinkHeaderStrip(status);
        var roleInfo = NodeApplianceFormatting.ResolveClusterRole(status);

        HeaderBannerText.Text = NodeApplianceFormatting.FormatHeaderBanner(status);
        HeaderSubText.Text = hasWorkerErr
            ? $"{status.MachineName} · {workerErr}"
            : (!string.IsNullOrEmpty(selfHealAlert)
                ? $"{status.MachineName} · {selfHealAlert}"
                : (!string.IsNullOrEmpty(mixedHeaderStrip)
                    ? $"{status.MachineName} · {mixedHeaderStrip} · {status.StatusMessage}"
                    : $"{status.MachineName} · {status.StatusMessage}"));

        // Cluster role badge & Ethernet/Wi-Fi + 12s/25s lease badge
        ClusterRoleBadgeText.Text = roleInfo.BadgeText;
        ClusterRoleBadgeBorder.ToolTip = roleInfo.DetailText;
        ApplyRoleBadgeVisual(roleInfo);

        LinkLeaseBadgeText.Text = roleInfo.LinkLeaseBadgeText;
        bool isWifiLink = status.Network.LinkClass == NodeLinkClass.Wifi
            || status.Network.TransportMode == ClusterTransportMode.WifiLan;
        ApplyBadgeColors(
            LinkLeaseBadgeBorder,
            LinkLeaseBadgeText,
            isWifiLink ? "TintWarningBg" : "TintBlueBg",
            isWifiLink ? "SignalWarning" : "SignalBlue");

        string connState = (status.ConnectionState ?? string.Empty).Trim().ToLowerInvariant();
        bool connDisconnected = (!status.DaemonOnline && status.Coordinator.Paired)
            || (status.Coordinator.Paired && connState is "disconnected" or "auth_rejected");
        bool connReconnecting = status.Coordinator.Paired && connState is "reconnecting" or "connecting";
        bool isActive = status.DaemonOnline && !connDisconnected && !connReconnecting && !hasWorkerErr &&
            (roleInfo.IsHealthyActive || status.OperatingState is NodeOperatingState.Ready or NodeOperatingState.ActiveBackbone or NodeOperatingState.ElasticHelper);

        StatusDot.Background = (hasWorkerErr || connDisconnected || roleInfo.Kind == NodeClusterRoleKind.Error)
            ? (Brush)FindResource("SignalDanger")
            : (connReconnecting || roleInfo.Kind == NodeClusterRoleKind.Offline)
                ? (Brush)FindResource("SignalWarning")
                : isActive
                    ? (Brush)FindResource("SignalLocal")
                    : status.OperatingState == NodeOperatingState.Paused
                        ? (Brush)FindResource("SignalBlue")
                        : (Brush)FindResource("SignalWarning");

        // Transport mode & NIC details (Direct Ethernet 169.254/16 + wired RFC1918 + Wi-Fi 25s)
        TransportBadgeText.Text = NodeApplianceFormatting.FormatTransportBadge(status.Network.TransportMode, status.Network);
        HighlightActiveTransportButton(status.Network.TransportMode);
        NetworkDetailsText.Text = NodeApplianceFormatting.FormatNetworkDetailsLine(status);

        // Pairing & live bidirectional connection state (avoid stale IP when switching links, never clobber user edit)
        PairedHostText.Text = NodeApplianceFormatting.FormatPairedCoordinatorLine(status);
        if (status.Coordinator.Paired && !string.IsNullOrWhiteSpace(status.Coordinator.Ip))
        {
            string currentText = (CoordinatorIpInput.Text ?? string.Empty).Trim();
            if (!CoordinatorIpInput.IsKeyboardFocused
                && (string.IsNullOrEmpty(currentText)
                    || currentText.Equals(_lastAutoPopulatedCoordinatorIp, StringComparison.OrdinalIgnoreCase)))
            {
                CoordinatorIpInput.Text = status.Coordinator.Ip;
                _lastAutoPopulatedCoordinatorIp = status.Coordinator.Ip;
            }
        }
        else if (!status.Coordinator.Paired)
        {
            _lastAutoPopulatedCoordinatorIp = string.Empty;
        }
        PairingPinText.Text = NodeApplianceFormatting.FormatPinDisplay(status.Coordinator.PairingPin);
        AutoRejoinCheck.IsChecked = status.Coordinator.AutoRejoin;

        // GPU SM track badge & OFRP v2 badge
        var gpuTrack = NodeApplianceFormatting.ResolveGpuTrack(status);
        GpuTrackBadgeText.Text = gpuTrack.BadgeText;
        GpuTrackBadgeBorder.ToolTip = gpuTrack.DetailText;
        if (gpuTrack.IsCuda)
            ApplyBadgeColors(GpuTrackBadgeBorder, GpuTrackBadgeText, "TintLocalBg", "SignalLocal");
        else if (!gpuTrack.IsCpuFallback && !gpuTrack.IsStandbyProbe)
            ApplyBadgeColors(GpuTrackBadgeBorder, GpuTrackBadgeText, "TintBlueBg", "SignalBlue");
        else
            ApplyBadgeColors(GpuTrackBadgeBorder, GpuTrackBadgeText, "TintWarningBg", "SignalWarning");

        OfrpBadgeBorder.Visibility = status.OfrpV2?.Supported == true ? Visibility.Visible : Visibility.Collapsed;

        // GPU & RAM meters
        if (status.Gpu.Available && status.Gpu.VramTotalMb > 0)
        {
            string gpuLabel = string.IsNullOrWhiteSpace(status.Gpu.Name)
                ? (string.IsNullOrWhiteSpace(status.GpuCapabilities?.DeviceName) ? "GPU" : status.GpuCapabilities!.DeviceName)
                : status.Gpu.Name;
            string tempSuffix = status.Gpu.TempC is double tc && double.IsFinite(tc)
                ? string.Create(CultureInfo.InvariantCulture, $" · {tc:0}°C")
                : string.Empty;
            string utilSuffix = status.Gpu.UtilPct is double up && double.IsFinite(up)
                ? string.Create(CultureInfo.InvariantCulture, $" · {up:0}%")
                : string.Empty;
            GpuNameText.Text = $"{gpuLabel}{utilSuffix}{tempSuffix}";
            GpuNameText.ToolTip = gpuTrack.DetailText;
            VramValueText.Text = string.Create(CultureInfo.InvariantCulture, $"{status.Gpu.VramUsedMb:0} / {status.Gpu.VramTotalMb:0} MB");
            VramProgressBar.Value = Math.Clamp((status.Gpu.VramUsedMb / status.Gpu.VramTotalMb) * 100.0, 0, 100);
        }
        else
        {
            GpuNameText.Text = status.DaemonOnline ? "GPU: CPU/RAM-only node" : "GPU: awaiting daemon probe";
            GpuNameText.ToolTip = gpuTrack.DetailText;
            VramValueText.Text = "-- / -- MB";
            VramProgressBar.Value = 0;
        }

        if (status.RamTotalMb > 0)
        {
            double usedGb = status.RamUsedMb / 1024.0;
            double totalGb = status.RamTotalMb / 1024.0;
            RamValueText.Text = string.Create(CultureInfo.InvariantCulture, $"{usedGb:0.0} / {totalGb:0.0} GB");
            RamProgressBar.Value = Math.Clamp((status.RamUsedMb / status.RamTotalMb) * 100.0, 0, 100);
        }
        else
        {
            RamValueText.Text = "-- / -- GB";
            RamProgressBar.Value = 0;
        }

        // Active Model Telemetry (reconciles standalone gguf/..., loaded state, VRAM, tok/s, oflo-engine)
        var modelInfo = NodeApplianceFormatting.ResolveActiveModelTelemetry(status);
        ActiveModelTagText.Text = string.IsNullOrEmpty(modelInfo.ModelTag)
            ? "MODEL: -- (awaiting assignment)"
            : $"MODEL: {modelInfo.ModelTag}";
        ActiveModelTagText.ToolTip = string.IsNullOrEmpty(modelInfo.ModelTag) ? null : modelInfo.ModelTag;
        ActiveModelMetaText.Text = modelInfo.SummaryLine;
        ActiveModelStateBadgeText.Text = modelInfo.LoadStateBadge;
        switch (modelInfo.LoadState)
        {
            case NodeModelLoadState.Loaded:
                ApplyBadgeColors(ActiveModelStateBadgeBorder, ActiveModelStateBadgeText, "TintLocalBg", "SignalLocal");
                break;
            case NodeModelLoadState.Loading:
                ApplyBadgeColors(ActiveModelStateBadgeBorder, ActiveModelStateBadgeText, "TintWarningBg", "SignalWarning");
                break;
            case NodeModelLoadState.Standby:
                ApplyBadgeColors(ActiveModelStateBadgeBorder, ActiveModelStateBadgeText, "TintBlueBg", "SignalBlue");
                break;
            default:
                ApplyBadgeColors(ActiveModelStateBadgeBorder, ActiveModelStateBadgeText, "SurfaceControl", "TextSecondary", borderKey: "BorderStrong");
                break;
        }

        // Lease & worker phase summary
        string leaseLine = NodeApplianceFormatting.FormatLeaseSummary(status.ActiveLease);
        string workerTelemetry = NodeApplianceFormatting.FormatWorkerTelemetryLine(status);
        bool showTelemetryPrefix = !string.IsNullOrWhiteSpace(status.WorkerPhase)
            && !status.WorkerPhase.Equals("idle", StringComparison.OrdinalIgnoreCase);
        ActiveLeaseText.Text = hasWorkerErr
            ? $"{workerErr}  |  {leaseLine}"
            : (showTelemetryPrefix
                ? $"{workerTelemetry}  ·  {leaseLine}"
                : leaseLine);
        StrataStreamingBadgeText.Text = NodeApplianceFormatting.FormatStrataBadge(status);

        // Proprietary Server Mode status
        ServerModeHeaderText.Text = NodeApplianceFormatting.FormatServerModeHeader(status.ServerMode);
        ReclaimedSummaryText.Text = NodeApplianceFormatting.FormatReclaimedSummary(status.ServerMode);
        if (status.ServerMode.Enabled)
        {
            ApplyBadgeColors(ServerModeBadge, ServerModeHeaderText, "TintLocalBg", "SignalLocal");
        }
        else
        {
            ApplyBadgeColors(ServerModeBadge, ServerModeHeaderText, "TintWarningBg", "SignalWarning");
        }

        if (status.ServerMode.RecentSweptProcesses != null && status.ServerMode.RecentSweptProcesses.Count > 0)
        {
            var sb = new StringBuilder();
            foreach (var p in status.ServerMode.RecentSweptProcesses)
            {
                sb.AppendLine($"[{p.SweptAtUtc ?? "recent"}] swept {p.Name} (PID {p.Pid}) · RAM {p.RamMb:0.#} MB · VRAM {p.VramMb:0.#} MB");
            }
            SweepLogBox.Text = sb.ToString().TrimEnd();
        }
    }

    private void ApplyRoleBadgeVisual(NodeClusterRoleInfo role)
    {
        switch (role.Kind)
        {
            case NodeClusterRoleKind.Error:
                ApplyBadgeColors(ClusterRoleBadgeBorder, ClusterRoleBadgeText, "TintDangerBg", "SignalDanger");
                break;
            case NodeClusterRoleKind.Offline:
                ApplyBadgeColors(ClusterRoleBadgeBorder, ClusterRoleBadgeText, "TintWarningBg", "SignalWarning");
                break;
            case NodeClusterRoleKind.RpcWorker:
            case NodeClusterRoleKind.SlotWorker:
            case NodeClusterRoleKind.DraftHelper:
            case NodeClusterRoleKind.Backbone:
            case NodeClusterRoleKind.TrainingWorker:
                ApplyBadgeColors(ClusterRoleBadgeBorder, ClusterRoleBadgeText, "TintLocalBg", "SignalLocal");
                break;
            default:
                ApplyBadgeColors(ClusterRoleBadgeBorder, ClusterRoleBadgeText, "TintBlueBg", "SignalBlue");
                break;
        }
    }

    private void ApplyBadgeColors(Border border, TextBlock label, string bgKey, string fgKey, string? borderKey = null)
    {
        border.Background = (Brush)FindResource(bgKey);
        border.BorderBrush = (Brush)FindResource(borderKey ?? fgKey);
        label.Foreground = (Brush)FindResource(fgKey);
    }

    private void HighlightActiveTransportButton(ClusterTransportMode active)
    {
        var primary = (Style)FindResource("TerminalPrimaryButton");
        var secondary = (Style)FindResource("TerminalButton");

        TransportAutoBtn.Style = active == ClusterTransportMode.Auto ? primary : secondary;
        TransportEthDirectBtn.Style = active == ClusterTransportMode.EthernetDirect ? primary : secondary;
        TransportEthSwitchBtn.Style = active == ClusterTransportMode.EthernetSwitch ? primary : secondary;
        TransportMixedBtn.Style = active == ClusterTransportMode.MixedLan ? primary : secondary;
        TransportWifiBtn.Style = active == ClusterTransportMode.WifiLan ? primary : secondary;
    }

    private void AppendLog(string line)
    {
        if (_isClosed) return;
        string stamp = DateTime.Now.ToString("HH:mm:ss");
        string combined = $"[{stamp}] {line}\n{SweepLogBox.Text}";
        if (combined.Length > MaxSweepLogChars)
            combined = combined[..MaxSweepLogChars];
        SweepLogBox.Text = combined;
    }

    private async Task RunBusyActionAsync(string label, Func<Task<NodeCommandResult>> action)
    {
        if (_busy || _isClosed) return;
        _busy = true;
        SetActionsEnabled(false);
        try
        {
            AppendLog($"{label}...");
            var res = await action();
            if (_isClosed) return;
            string prefix = res.Ok ? "[OK]" : "[WARN]";
            AppendLog($"{prefix} {res.Message}");

            if (res.SweptProcesses != null && res.SweptProcesses.Count > 0)
            {
                string verb = res.DryRun ? "would-sweep" : "swept";
                foreach (var p in res.SweptProcesses.Take(12))
                {
                    AppendLog($"  {verb} {p.Name} (PID {p.Pid}, RAM {p.RamMb:0.#} MB, VRAM {p.VramMb:0.#} MB)");
                }
                if (res.SweptProcesses.Count > 12)
                {
                    AppendLog($"  ... +{res.SweptProcesses.Count - 12} more process(es), est. reclaim {res.EstimatedReclaimedMb:0.#} MB");
                }
            }

            if (res.UpdatedStatus != null)
            {
                ApplyStatusSnapshot(res.UpdatedStatus);
                StatusRefreshed?.Invoke(res.UpdatedStatus);
            }
            else
            {
                await RefreshStatusAsync();
            }
        }
        catch (Exception ex)
        {
            if (!_isClosed) AppendLog($"[ERROR] {label}: {ex.Message}");
        }
        finally
        {
            _busy = false;
            if (!_isClosed) SetActionsEnabled(true);
        }
    }

    private void SetActionsEnabled(bool enabled)
    {
        ApplyAggressiveBtn.IsEnabled = enabled;
        SweepDryRunBtn.IsEnabled = enabled;
        SweepNowBtn.IsEnabled = enabled;
        RestoreBaselineBtn.IsEnabled = enabled;
        JoinCoordinatorBtn.IsEnabled = enabled;
        RefreshBtn.IsEnabled = enabled;
        TransportAutoBtn.IsEnabled = enabled;
        TransportEthDirectBtn.IsEnabled = enabled;
        TransportEthSwitchBtn.IsEnabled = enabled;
        TransportMixedBtn.IsEnabled = enabled;
        TransportWifiBtn.IsEnabled = enabled;
    }

    internal Task TriggerApplyAggressiveFromTrayAsync() =>
        RunBusyActionAsync("Applying Proprietary Server Mode (Aggressive + ClusterAppliance)", () => _client.ApplyAggressiveServerModeAsync(dryRun: false, _lifetimeCts.Token));

    internal Task TriggerSweepFromTrayAsync(bool dryRun) =>
        RunBusyActionAsync(dryRun ? "Running ClusterAppliance Sweep Preview (DryRun)" : "Sweeping background bloat", () => _client.SweepBackgroundProcessesAsync(dryRun: dryRun, _lifetimeCts.Token));

    internal Task TriggerRestoreFromTrayAsync(bool revertBootTier) =>
        RunBusyActionAsync("Restoring Normal Desktop Baseline", () => _client.RestoreDesktopBaselineAsync(revertBootTier: revertBootTier, dryRun: false, _lifetimeCts.Token));

    private async void RefreshBtn_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            await RefreshStatusAsync();
            AppendLog("Refreshed node status.");
        }
        catch (Exception ex)
        {
            AppendLog($"[ERROR] Refresh failed: {ex.Message}");
        }
    }

    private void MinimizeTrayBtn_Click(object sender, RoutedEventArgs e)
    {
        MinimizeToTrayRequested?.Invoke();
    }

    private async void TransportModeBtn_Click(object sender, RoutedEventArgs e)
    {
        if (sender is not Button btn || btn.Tag is not string raw) return;
        if (!Enum.TryParse<ClusterTransportMode>(raw, ignoreCase: true, out var mode)) return;
        await RunBusyActionAsync($"Switching transport mode -> {mode}", () => _client.SetTransportModeAsync(mode, _lifetimeCts.Token));
    }

    private async void JoinCoordinatorBtn_Click(object sender, RoutedEventArgs e)
    {
        string ip = (CoordinatorIpInput.Text ?? string.Empty).Trim();
        string pin = (PairingPinInput.Text ?? string.Empty).Trim();
        bool autoRejoin = AutoRejoinCheck.IsChecked == true;
        var mode = _latestStatus?.Network?.TransportMode ?? ClusterTransportMode.Auto;
        await RunBusyActionAsync($"Joining Main Server PC {ip}", () =>
            _client.JoinCoordinatorAsync(ip, pin, mode, autoRejoin, _lifetimeCts.Token));
    }

    private async void ApplyAggressiveBtn_Click(object sender, RoutedEventArgs e)
    {
        await TriggerApplyAggressiveFromTrayAsync();
    }

    private async void SweepDryRunBtn_Click(object sender, RoutedEventArgs e)
    {
        await TriggerSweepFromTrayAsync(dryRun: true);
    }

    private async void SweepNowBtn_Click(object sender, RoutedEventArgs e)
    {
        await TriggerSweepFromTrayAsync(dryRun: false);
    }

    private async void RestoreBaselineBtn_Click(object sender, RoutedEventArgs e)
    {
        await TriggerRestoreFromTrayAsync(revertBootTier: false);
    }
}
