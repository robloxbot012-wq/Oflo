using System.ComponentModel;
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
    private readonly NodeSupervisorClient _client;
    private readonly NodeSelfHealSupervisor? _selfHealSupervisor;
    private readonly DispatcherTimer? _pollTimer;
    private NodeApplianceStatus _latestStatus;
    private bool _allowRealClose;
    private bool _busy;
    private int _refreshInFlight;

    public NodeApplianceStatus LatestStatus => _latestStatus;

    public event Action? MinimizeToTrayRequested;
    public event Action<NodeApplianceStatus>? StatusRefreshed;

    public NodeMainWindow(NodeSupervisorClient client, bool autoPoll = true, NodeSelfHealSupervisor? selfHealSupervisor = null)
    {
        InitializeComponent();
        NodeBrandVersionText.Text = $"[v{NodeAutoUpdateService.ResolveCurrentVersion()}]";
        _client = client;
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
        if (string.IsNullOrWhiteSpace(summary)) return;
        try
        {
            if (Dispatcher.CheckAccess())
                AppendLog(summary);
            else
                Dispatcher.BeginInvoke(new Action(() => AppendLog(summary)));
        }
        catch { }
    }

    private void UpdatePollCadence()
    {
        if (_pollTimer == null) return;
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
        base.OnClosing(e);
    }

    public async Task RefreshStatusAsync()
    {
        if (Interlocked.CompareExchange(ref _refreshInFlight, 1, 0) != 0)
            return;
        try
        {
            var snap = await _client.GetStatusAsync();
            ApplyStatusSnapshot(snap);
            StatusRefreshed?.Invoke(snap);
        }
        finally
        {
            Interlocked.Exchange(ref _refreshInFlight, 0);
        }
    }

    public void ApplyStatusSnapshot(NodeApplianceStatus status)
    {
        _latestStatus = status;

        string workerErr = NodeApplianceFormatting.FormatWorkerErrorText(status);
        bool hasWorkerErr = !string.IsNullOrEmpty(workerErr);
        string selfHealAlert = _selfHealSupervisor?.FormatActiveAlertBanner() ?? string.Empty;
        string mixedHeaderStrip = NodeApplianceFormatting.FormatMixedLinkHeaderStrip(status);
        HeaderBannerText.Text = NodeApplianceFormatting.FormatHeaderBanner(status);
        HeaderSubText.Text = hasWorkerErr
            ? $"{status.MachineName} · {workerErr}"
            : (!string.IsNullOrEmpty(selfHealAlert)
                ? $"{status.MachineName} · {selfHealAlert}"
                : (!string.IsNullOrEmpty(mixedHeaderStrip)
                    ? $"{status.MachineName} · {mixedHeaderStrip} · {status.StatusMessage}"
                    : $"{status.MachineName} · {status.StatusMessage}"));

        string connState = (status.ConnectionState ?? string.Empty).Trim().ToLowerInvariant();
        bool connDisconnected = (!status.DaemonOnline && status.Coordinator.Paired)
            || (status.Coordinator.Paired && connState is "disconnected" or "auth_rejected");
        bool connReconnecting = status.Coordinator.Paired && connState is "reconnecting" or "connecting";
        bool isActive = status.DaemonOnline && !connDisconnected && !connReconnecting &&
            status.OperatingState is NodeOperatingState.Ready or NodeOperatingState.ActiveBackbone or NodeOperatingState.ElasticHelper;
        StatusDot.Background = (hasWorkerErr || connDisconnected)
            ? (Brush)FindResource("SignalDanger")
            : connReconnecting
                ? (Brush)FindResource("SignalWarning")
                : isActive
                    ? (Brush)FindResource("SignalLocal")
                    : status.OperatingState == NodeOperatingState.Paused
                        ? (Brush)FindResource("SignalBlue")
                        : (Brush)FindResource("SignalWarning");

        // Transport mode & NIC details
        TransportBadgeText.Text = NodeApplianceFormatting.FormatTransportBadge(status.Network.TransportMode, status.Network);
        HighlightActiveTransportButton(status.Network.TransportMode);
        string ipText = string.IsNullOrWhiteSpace(status.Network.LocalIp) ? "--" : status.Network.LocalIp;
        double? effRtt = status.LastRttMs ?? status.ActiveLease?.LastRttMs ?? status.Network.RttMs;
        string rttText = effRtt.HasValue ? $"{effRtt.Value:0.0} ms" : "--";
        string speedText = status.Network.LinkSpeedMbps > 0 ? $"{status.Network.LinkSpeedMbps:0.#} Mbps" : "detecting";
        string routeSuffix = !string.IsNullOrWhiteSpace(status.CoordinatorRouteIp)
            ? $" | Route: {status.CoordinatorRouteIp}"
            : (!string.IsNullOrWhiteSpace(status.ActiveLease?.CoordinatorRouteIp)
                ? $" | Route: {status.ActiveLease!.CoordinatorRouteIp}"
                : string.Empty);
        int effTtl = status.ActiveLease?.LeaseTtlSec is int lttl && lttl > 0
            ? lttl
            : (status.Network.LinkClass == NodeLinkClass.Wifi && status.LeaseTtlSec <= 12 ? 25 : status.LeaseTtlSec);
        string linkNote = status.Network.LinkClass == NodeLinkClass.Wifi
            ? $"Lease TTL: {effTtl}s (Wi-Fi bounded-async)"
            : $"Lease TTL: {effTtl}s | Direct Ethernet cable supports 169.254.0.0/16";
        NetworkDetailsText.Text =
            $"NIC: {status.Network.AdapterName} ({status.Network.LinkClass}) | IP: {ipText} | Link: {speedText} | RTT: {rttText}{routeSuffix} | {linkNote}";

        // Pairing & live bidirectional connection state
        PairedHostText.Text = NodeApplianceFormatting.FormatPairedCoordinatorLine(status);
        if (status.Coordinator.Paired && !string.IsNullOrWhiteSpace(status.Coordinator.Ip))
        {
            if (string.IsNullOrWhiteSpace(CoordinatorIpInput.Text))
            {
                CoordinatorIpInput.Text = status.Coordinator.Ip;
            }
        }
        PairingPinText.Text = NodeApplianceFormatting.FormatPinDisplay(status.Coordinator.PairingPin);
        AutoRejoinCheck.IsChecked = status.Coordinator.AutoRejoin;

        // GPU & RAM meters
        if (status.Gpu.Available && status.Gpu.VramTotalMb > 0)
        {
            string tempSuffix = status.Gpu.TempC.HasValue ? $" · {status.Gpu.TempC.Value:0}°C" : string.Empty;
            GpuNameText.Text = $"{status.Gpu.Name}{tempSuffix}";
            VramValueText.Text = $"{status.Gpu.VramUsedMb:0} / {status.Gpu.VramTotalMb:0} MB";
            VramProgressBar.Value = Math.Clamp((status.Gpu.VramUsedMb / status.Gpu.VramTotalMb) * 100.0, 0, 100);
        }
        else
        {
            GpuNameText.Text = status.DaemonOnline ? "GPU: CPU/RAM-only node" : "GPU: awaiting daemon probe";
            VramValueText.Text = "-- / -- MB";
            VramProgressBar.Value = 0;
        }

        if (status.RamTotalMb > 0)
        {
            double usedGb = status.RamUsedMb / 1024.0;
            double totalGb = status.RamTotalMb / 1024.0;
            RamValueText.Text = $"{usedGb:0.1} / {totalGb:0.1} GB";
            RamProgressBar.Value = Math.Clamp((status.RamUsedMb / status.RamTotalMb) * 100.0, 0, 100);
        }
        else
        {
            RamValueText.Text = "-- / -- GB";
            RamProgressBar.Value = 0;
        }

        string leaseLine = NodeApplianceFormatting.FormatLeaseSummary(status.ActiveLease);
        string workerTelemetry = NodeApplianceFormatting.FormatWorkerTelemetryLine(status);
        ActiveLeaseText.Text = hasWorkerErr
            ? $"{workerErr}  |  {leaseLine}"
            : (!string.IsNullOrWhiteSpace(status.WorkerPhase) && !status.WorkerPhase.Equals("idle", StringComparison.OrdinalIgnoreCase)
                ? $"{workerTelemetry}  ·  {leaseLine}"
                : leaseLine);
        StrataStreamingBadgeText.Text = NodeApplianceFormatting.FormatStrataBadge(status);

        // Proprietary Server Mode status
        ServerModeHeaderText.Text = NodeApplianceFormatting.FormatServerModeHeader(status.ServerMode);
        ReclaimedSummaryText.Text = NodeApplianceFormatting.FormatReclaimedSummary(status.ServerMode);
        if (status.ServerMode.Enabled)
        {
            ServerModeBadge.Background = (Brush)FindResource("TintLocalBg");
            ServerModeBadge.BorderBrush = (Brush)FindResource("SignalLocal");
            ServerModeHeaderText.Foreground = (Brush)FindResource("SignalLocal");
        }
        else
        {
            ServerModeBadge.Background = (Brush)FindResource("TintWarningBg");
            ServerModeBadge.BorderBrush = (Brush)FindResource("SignalWarning");
            ServerModeHeaderText.Foreground = (Brush)FindResource("SignalWarning");
        }

        if (status.ServerMode.RecentSweptProcesses.Count > 0)
        {
            var sb = new StringBuilder();
            foreach (var p in status.ServerMode.RecentSweptProcesses)
            {
                sb.AppendLine($"[{p.SweptAtUtc ?? "recent"}] swept {p.Name} (PID {p.Pid}) · RAM {p.RamMb:0.#} MB · VRAM {p.VramMb:0.#} MB");
            }
            SweepLogBox.Text = sb.ToString().TrimEnd();
        }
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
        string stamp = DateTime.Now.ToString("HH:mm:ss");
        SweepLogBox.Text = $"[{stamp}] {line}\n{SweepLogBox.Text}";
    }

    private async Task RunBusyActionAsync(string label, Func<Task<NodeCommandResult>> action)
    {
        if (_busy) return;
        _busy = true;
        SetActionsEnabled(false);
        try
        {
            AppendLog($"{label}...");
            var res = await action();
            string prefix = res.Ok ? "[OK]" : "[WARN]";
            AppendLog($"{prefix} {res.Message}");

            if (res.SweptProcesses.Count > 0)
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
            AppendLog($"[ERROR] {label}: {ex.Message}");
        }
        finally
        {
            _busy = false;
            SetActionsEnabled(true);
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
    }

    internal Task TriggerApplyAggressiveFromTrayAsync() =>
        RunBusyActionAsync("Applying Proprietary Server Mode (Aggressive + ClusterAppliance)", () => _client.ApplyAggressiveServerModeAsync(dryRun: false));

    internal Task TriggerSweepFromTrayAsync(bool dryRun) =>
        RunBusyActionAsync(dryRun ? "Running ClusterAppliance Sweep Preview (DryRun)" : "Sweeping background bloat", () => _client.SweepBackgroundProcessesAsync(dryRun: dryRun));

    internal Task TriggerRestoreFromTrayAsync(bool revertBootTier) =>
        RunBusyActionAsync("Restoring Normal Desktop Baseline", () => _client.RestoreDesktopBaselineAsync(revertBootTier: revertBootTier, dryRun: false));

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
        await RunBusyActionAsync($"Switching transport mode -> {mode}", () => _client.SetTransportModeAsync(mode));
    }

    private async void JoinCoordinatorBtn_Click(object sender, RoutedEventArgs e)
    {
        string ip = CoordinatorIpInput.Text.Trim();
        string pin = PairingPinInput.Text.Trim();
        bool autoRejoin = AutoRejoinCheck.IsChecked == true;
        await RunBusyActionAsync($"Joining Main Server PC {ip}", () =>
            _client.JoinCoordinatorAsync(ip, pin, _latestStatus.Network.TransportMode, autoRejoin));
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
