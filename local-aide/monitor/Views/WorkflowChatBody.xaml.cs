using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.Linq;
using System.Net.Http;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Shapes;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Theming;
using LocalAideMonitor.Views.Settings;

namespace LocalAideMonitor.Views;

public partial class WorkflowChatBody : UserControl
{
    private JStackWorkflowCoordinator? _coordinator;
    private StatsSnapshot? _lastStats;
    private bool _hasExplicitClusterGpus;
    private OfloConfigStore? _promptConfigStore;
    private OfloPromptDiagnostic? _lastPromptError;

    public event Action? OpenTrainingScheduleRequested;

    public WorkflowChatBody()
    {
        InitializeComponent();

        ClusterPromptControl.PromptErrorChanged += diag =>
        {
            _lastPromptError = diag;
            if (diag != null)
            {
                EngineWarningBanner.Visibility = Visibility.Visible;
                EngineWarningText.Text = diag.FormatSingleLine();
            }
        };
        ClusterPromptControl.LiveThroughputObserved += tps =>
        {
            if (tps > 0.05 && (_lastStats?.CurrentTps ?? 0.0) <= 0.05)
                ThroughputReadoutText.Text = string.Create(CultureInfo.InvariantCulture, $"{tps:0.0} tok/s");
        };

        SupervisorRail.OpenTrainingScheduleRequested += () => OpenTrainingScheduleRequested?.Invoke();
        WorkflowTree.StopSlotRequested += (jobId, slot) =>
        {
            if (_coordinator != null)
                _ = _coordinator.StopLocalAgentAsync(jobId, slot);
        };
        WorkflowTree.StopAllSlotsRequested += () =>
        {
            if (_coordinator != null)
                _ = _coordinator.StopAllLocalAgentsAsync();
        };
        Loaded += (_, _) =>
        {
            ThemeManager.Instance.ThemeChanged += OnThemeChanged;
            RedrawThroughputSparkline();
        };
        Unloaded += (_, _) =>
        {
            ThemeManager.Instance.ThemeChanged -= OnThemeChanged;
            CancelActivePrompt();
        };
    }

    private void OnThemeChanged(AppAppearance _) => RedrawThroughputSparkline();

    public void AttachCoordinator(JStackWorkflowCoordinator coordinator)
    {
        _coordinator = coordinator;
    }

    public void ConfigurePromptServices(OfloConfigStore? configStore, HttpClient? httpOverride = null)
    {
        _promptConfigStore = configStore;
        ClusterPromptControl?.Configure(configStore, httpOverride);
    }

    public ClusterPromptEndpoint ResolveClusterPromptEndpoint()
    {
        var store = _promptConfigStore ?? App.Instance?.OfloConfigStore;
        return ClusterPromptRouter.ResolveLiveEndpoint(store);
    }

    public void CancelActivePrompt()
        => ClusterPromptControl?.CancelActive();

    public void RefreshPromptNow()
        => ClusterPromptControl?.RefreshView();

    public void SetExpandIdleSlots(bool expand) => WorkflowTree.SetExpandIdleSlots(expand);

    public void UpdateClusterGpus(
        IReadOnlyList<WorkflowClusterGpuCard> nodes,
        string? modeBadge = null,
        string? summaryText = null)
    {
        _hasExplicitClusterGpus = nodes is { Count: > 0 };
        SupervisorRail.UpdateClusterGpus(nodes, modeBadge, summaryText);
    }

    public void UpdateLiveStats(StatsSnapshot snap)
    {
        _lastStats = snap;
        double curTps = snap.CurrentTps;
        double peakTps = Math.Max(snap.PeakTps, snap.TpsHistory.Count > 0 ? snap.TpsHistory.Max() : 0.0);

        ThroughputReadoutText.Text = string.Create(CultureInfo.InvariantCulture, $"{curTps:0.0} tok/s");
        ThroughputPeakText.Text = string.Create(CultureInfo.InvariantCulture, $"Peak {peakTps:0.0} tok/s");
        ThroughputGpuSubText.Text = "";

        RedrawThroughputSparkline();
    }

    public static string FormatInferenceBannerMessage(
        bool engineAvailable,
        string? engineError,
        ConnectionHealthSnapshot? connHealth,
        ClusterPromptEndpoint? endpoint,
        OfloPromptDiagnostic? lastPromptError)
    {
        var messages = new List<string>(2);
        if (!engineAvailable && !string.IsNullOrWhiteSpace(engineError))
            messages.Add($"Rust graph engine unavailable ({engineError}) · Host PC stats remain live.");

        if (lastPromptError != null)
        {
            messages.Add(lastPromptError.FormatSingleLine());
        }
        else if (endpoint?.BlockDiagnostic != null)
        {
            messages.Add(endpoint.BlockDiagnostic.FormatSingleLine());
        }
        else if (connHealth != null)
        {
            if (connHealth.State == ClusterConnectionState.AuthRejected)
                messages.Add("[OFLO_ERR_AUTH_INVALID] Pairing token rejected by Main Server — re-pair in Settings → Network & Cluster.");
            else if (connHealth.State == ClusterConnectionState.Degraded && !connHealth.RouterReachable)
                messages.Add($"[OFLO_ERR_ENGINE_UNAVAILABLE] Control reachable ({connHealth.ActiveServerIp}), but inference port :{connHealth.ActiveRouterPort} is unreachable — check firewall or click Self-Heal.");
            else if (connHealth.State == ClusterConnectionState.Reconnecting && !string.IsNullOrWhiteSpace(connHealth.ActiveServerIp))
                messages.Add(string.IsNullOrWhiteSpace(connHealth.LastError)
                    ? $"[OFLO_ERR_RPC_DISCONNECTED] Reconnecting to Main Server {connHealth.ActiveServerIp} — trying backup routes..."
                    : $"[OFLO_ERR_RPC_DISCONNECTED] Reconnecting to Main Server {connHealth.ActiveServerIp}: {connHealth.LastError}");
            else if (connHealth.State == ClusterConnectionState.Disconnected && !string.IsNullOrWhiteSpace(connHealth.ActiveServerIp))
                messages.Add($"[OFLO_ERR_RPC_DISCONNECTED] Main Server {connHealth.ActiveServerIp} unreachable — check Ethernet/LAN link.");
        }

        return string.Join("  |  ", messages);
    }

    public void Render(WorkflowChatSnapshot snap, bool engineAvailable, string engineError)
    {
        var connHealth = App.Instance?.StatsPoller?.LatestConnectionHealth;
        string bannerMsg = FormatInferenceBannerMessage(
            engineAvailable,
            engineError,
            connHealth,
            ClusterPromptControl?.ResolvedEndpoint,
            _lastPromptError ?? ClusterPromptControl?.LastPromptError);

        if (!string.IsNullOrWhiteSpace(bannerMsg))
        {
            EngineWarningBanner.Visibility = Visibility.Visible;
            EngineWarningText.Text = bannerMsg;
        }
        else
        {
            EngineWarningBanner.Visibility = Visibility.Collapsed;
        }

        SupervisorRail.Render(snap.Supervisor);
        if (snap.GpuNodes.Count > 0 && !_hasExplicitClusterGpus)
            SupervisorRail.UpdateClusterGpus(snap.GpuNodes);
        WorkflowTree.Render(snap);
        LogStream.Render(snap.SessionLogs);
        PromptCmdText.Text = snap.PromptBarCommand;
        PromptStatusText.Text = snap.PromptBarStatus ?? "";
    }

    // ── Interactive Prompt Delegation (Shared UnifiedPromptControl) ──────────

    public Task<ClusterModelProbeResult?> RefreshClusterModelsAsync(CancellationToken ct = default)
        => ClusterPromptControl != null
            ? ClusterPromptControl.ProbeEndpointAsync(ct)
            : Task.FromResult<ClusterModelProbeResult?>(null);

    public async Task<ClusterPromptStreamResult> ExecuteClusterPromptAsync(
        string prompt,
        string? modelOverride = null,
        int maxTokens = 512,
        Action<string>? onToken = null,
        CancellationToken ct = default)
    {
        if (ClusterPromptControl != null)
        {
            var res = await ClusterPromptControl.ExecutePromptDirectAsync(prompt, modelOverride, maxTokens, onToken, ct).ConfigureAwait(false);
            return new ClusterPromptStreamResult(
                res.AnswerText,
                res.ThinkingText,
                ClusterPromptMetrics.FromExecutionMetrics(res.Metrics),
                res.Error,
                res.Canceled);
        }

        var store = _promptConfigStore ?? App.Instance?.OfloConfigStore;
        var endpoint = ClusterPromptRouter.ResolveLiveEndpoint(store);
        string model = !string.IsNullOrWhiteSpace(modelOverride)
            ? modelOverride.Trim()
            : (_lastStats != null
                ? LocalInferenceView.ResolveDisplayedActiveModel(_lastStats, store?.Load())
                : (store?.Load().ActiveModel.Tag?.Trim() ?? "default"));
        if (string.IsNullOrWhiteSpace(model) || model.Equals("No model in VRAM", StringComparison.OrdinalIgnoreCase))
            model = "default";

        var msgs = new List<Dictionary<string, string>>
        {
            new() { ["role"] = "user", ["content"] = (prompt ?? "").Trim() }
        };
        return await ClusterPromptStreamingClient.StreamChatAsync(
            endpoint: endpoint,
            model: model,
            messages: msgs,
            maxTokens: maxTokens,
            prefixHash: Guid.NewGuid().ToString("N")[..16],
            http: LocalInferenceClient.CreateStreamingHttpClient(),
            onToken: (piece, _) => onToken?.Invoke(piece),
            ct: ct).ConfigureAwait(false);
    }

    private void ThroughputSparkCanvas_SizeChanged(object sender, SizeChangedEventArgs e)
        => RedrawThroughputSparkline();

    private void RedrawThroughputSparkline()
    {
        if (ThroughputSparkCanvas == null) return;
        ThroughputSparkCanvas.Children.Clear();
        RenderOptions.SetEdgeMode(ThroughputSparkCanvas, EdgeMode.Unspecified);

        double w = ThroughputSparkCanvas.ActualWidth;
        double h = ThroughputSparkCanvas.ActualHeight;
        if (w < 60 || h < 28) return;

        const double padL = 2, padR = 8, padT = 6, padB = 4;
        double plotW = w - padL - padR;
        double plotH = h - padT - padB;
        if (plotW < 20 || plotH < 16) return;

        var gridBrush = TryFindResource("ChartGridStroke") as Brush
            ?? new SolidColorBrush(Color.FromArgb(32, 245, 245, 247));
        var labelBrush = TryFindResource("TextTertiary") as Brush
            ?? new SolidColorBrush(Color.FromRgb(169, 169, 180));

        foreach (double f in new[] { 0.0, 0.5 })
        {
            double y = padT + plotH * (1.0 - f);
            ThroughputSparkCanvas.Children.Add(new Line
            {
                X1 = padL,
                X2 = padL + plotW,
                Y1 = y,
                Y2 = y,
                Stroke = gridBrush,
                StrokeThickness = 1,
                Opacity = f == 0.0 ? 0.55 : 0.25
            });
        }

        var tps = _lastStats?.TpsHistory;
        if (tps == null || tps.Count < 2)
        {
            var waitLbl = new TextBlock
            {
                Text = "Waiting for live throughput samples...",
                FontSize = 11,
                Foreground = labelBrush
            };
            Canvas.SetLeft(waitLbl, padL + 2);
            Canvas.SetTop(waitLbl, padT + plotH / 2.0 - 8);
            ThroughputSparkCanvas.Children.Add(waitLbl);
            return;
        }

        var localColor = LocalChartRenderer.GetBrushColor(this, "SignalLocal", Color.FromRgb(110, 196, 136));

        {
            double yMax = Math.Max(20.0, Math.Ceiling((tps.Max() * 1.18) / 10.0) * 10.0);
            var tPts = MapSparkPoints(tps, padL, padT, plotW, plotH, yMax);

            var areaGeo = LocalChartRenderer.BuildMonotoneBezierPath(tPts, true, padT + plotH);
            var grad = new LinearGradientBrush { StartPoint = new Point(0, 0), EndPoint = new Point(0, 1) };
            grad.GradientStops.Add(new GradientStop(Color.FromArgb(72, localColor.R, localColor.G, localColor.B), 0.0));
            grad.GradientStops.Add(new GradientStop(Color.FromArgb(18, localColor.R, localColor.G, localColor.B), 0.72));
            grad.GradientStops.Add(new GradientStop(Color.FromArgb(0, localColor.R, localColor.G, localColor.B), 1.0));
            ThroughputSparkCanvas.Children.Add(new Path { Data = areaGeo, Fill = grad });

            var lineGeo = LocalChartRenderer.BuildMonotoneBezierPath(tPts, false, 0);
            ThroughputSparkCanvas.Children.Add(new Path
            {
                Data = lineGeo,
                Stroke = new SolidColorBrush(localColor),
                StrokeThickness = 2.1,
                StrokeLineJoin = PenLineJoin.Round,
                StrokeStartLineCap = PenLineCap.Round,
                StrokeEndLineCap = PenLineCap.Round
            });

            var lastPt = tPts[^1];
            var halo = new Ellipse
            {
                Width = 11,
                Height = 11,
                Fill = new SolidColorBrush(Color.FromArgb(62, localColor.R, localColor.G, localColor.B))
            };
            Canvas.SetLeft(halo, lastPt.X - 5.5);
            Canvas.SetTop(halo, lastPt.Y - 5.5);
            ThroughputSparkCanvas.Children.Add(halo);

            var dot = new Ellipse
            {
                Width = 6,
                Height = 6,
                Fill = new SolidColorBrush(localColor)
            };
            Canvas.SetLeft(dot, lastPt.X - 3);
            Canvas.SetTop(dot, lastPt.Y - 3);
            ThroughputSparkCanvas.Children.Add(dot);
        }
    }

    private static List<Point> MapSparkPoints(List<double> values, double padL, double padT, double plotW, double plotH, double yMax)
    {
        var pts = new List<Point>(values.Count);
        double denom = Math.Max(1, values.Count - 1);
        for (int i = 0; i < values.Count; i++)
        {
            double x = padL + i * (plotW / denom);
            double clamped = Math.Clamp(values[i], 0.0, yMax);
            double y = padT + plotH - (clamped / yMax) * plotH;
            pts.Add(new Point(x, y));
        }
        return pts;
    }
}
