using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using LocalAideMonitor.Controls;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Theming;

namespace LocalAideMonitor.Views;

public partial class LocalInferenceView : UserControl
{
    private StatsSnapshot _lastSnap = new();
    private string _lastActiveTasksFingerprint = "";
    private string _lastRecentJobsFingerprint = "";

    public event Action<string, int>? StopJobRequested;
    public event Action? StopAllJobsRequested;

    public LocalInferenceView()
    {
        InitializeComponent();
        Loaded += (_, _) => ThemeManager.Instance.ThemeChanged += OnThemeChanged;
        Unloaded += (_, _) => ThemeManager.Instance.ThemeChanged -= OnThemeChanged;
    }

    private void OnThemeChanged(AppAppearance _)
    {
        _lastActiveTasksFingerprint = "";
        _lastRecentJobsFingerprint = "";
        Render(_lastSnap);
    }

    public void Render(StatsSnapshot s)
    {
        _lastSnap = s;

        SetText(KpiTps, $"{s.CurrentTps:0.0}");
        double lastJobTps = s.RecentJobs.FirstOrDefault(r => r.TokensPerSec > 0.1)?.TokensPerSec ?? 0;
        SetText(KpiTpsSub, $"Last {lastJobTps:0.0} • Avg {s.AvgTps:0.0} • Peak {s.PeakTps:0.0}");
        SetText(KpiSlots, $"{s.ActiveSlots} / {s.MaxSlots}");
        SetText(KpiModelSub, s.LoadedModels.FirstOrDefault()?.Name ?? "No model in VRAM");
        SetText(KpiSaved, Formatters.FormatCount(s.TotalTokensSaved));
        SetText(KpiSavedSub, $"Today: {Formatters.FormatCount(s.TodayTokensSaved)} • {s.TotalCalls} calls");

        double vramPct = (s.Gpu.Available && s.Gpu.VramTotalMb > 0) ? (s.Gpu.VramUsedMb * 100.0 / s.Gpu.VramTotalMb) : 0;
        var contribNodes = s.ContributingNodes ?? new List<ContributingGpuNodeDto>();
        if (KpiGpuTitle != null)
        {
            KpiGpuTitle.Text = contribNodes.Count > 1
                ? "CLUSTER GPU POOL"
                : (contribNodes.Count == 1
                   && string.Equals(contribNodes[0].Role, "server", StringComparison.OrdinalIgnoreCase)
                   && !contribNodes[0].IsLocalMachine
                    ? "SERVER GPU"
                    : "HOST GPU");
        }
        SetText(KpiGpu, s.Gpu.Available ? $"{s.Gpu.UtilizationPct}%" : "—");
        SetText(KpiTemp, (s.Gpu.Available && s.Gpu.TempC > 0.1) ? $"{s.Gpu.TempC:0.0}°C" : "");
        string gpuStateTag = (s.Gpu.Available && s.Gpu.UtilizationPct == 0 && vramPct >= 40) ? " (VRAM idle)" : "";
        string contribSummary = FormatContributingNodesSummary(contribNodes, s.Gpu);
        if (s.Gpu.Available)
        {
            string nodeCountTag = contribNodes.Count > 1 ? $" • {contribNodes.Count} GPUs" : "";
            SetText(KpiGpuSub, $"VRAM {s.Gpu.VramUsedMb / 1024.0:0.0}/{s.Gpu.VramTotalMb / 1024.0:0.0}GB ({vramPct:0}%){nodeCountTag}{gpuStateTag}");
            KpiGpuSub.ToolTip = string.IsNullOrWhiteSpace(contribSummary) ? null : contribSummary;
        }
        else if (!string.IsNullOrWhiteSpace(s.Gpu.Name) && !string.Equals(s.Gpu.Name, "Unavailable", StringComparison.OrdinalIgnoreCase))
        {
            SetText(KpiGpuSub, s.Gpu.Name);
            KpiGpuSub.ToolTip = s.Gpu.Name;
        }
        else
        {
            SetText(KpiGpuSub, $"Cache hit: {s.CacheHitRatePct:0.0}%");
            KpiGpuSub.ToolTip = null;
        }

        TpsChartLabel.Text = $"Now {s.CurrentTps:0.0} • Peak {s.PeakTps:0.0} tok/s";
        var (_, gpuLayoutMode) = ClusterGpuCharts.UpdateSnapshot(s);
        ApplyChartsLayoutMode(gpuLayoutMode);

        RenderClusterTelemetryStrip(s);
        DrawCharts(s);
        RenderActiveTasks(s);
        RenderModeBreakdown(s.ModeBreakdown);
        RenderRecentJobs(s.RecentJobs);
    }

    private void ApplyChartsLayoutMode(ClusterGpuLayoutMode mode)
    {
        switch (mode)
        {
            case ClusterGpuLayoutMode.ExpandedSideScroll:
                TpsChartCol.Width = new GridLength(0.36, GridUnitType.Star);
                GpuChartCol.Width = new GridLength(0.64, GridUnitType.Star);
                ChartsRow.Height = new GridLength(0.56, GridUnitType.Star);
                ChartsRow.MinHeight = 230;
                break;
            case ClusterGpuLayoutMode.Grid2To4:
                TpsChartCol.Width = new GridLength(0.42, GridUnitType.Star);
                GpuChartCol.Width = new GridLength(0.58, GridUnitType.Star);
                ChartsRow.Height = new GridLength(0.48, GridUnitType.Star);
                ChartsRow.MinHeight = 190;
                break;
            default:
                TpsChartCol.Width = new GridLength(1, GridUnitType.Star);
                GpuChartCol.Width = new GridLength(1, GridUnitType.Star);
                ChartsRow.Height = new GridLength(0.44, GridUnitType.Star);
                ChartsRow.MinHeight = 170;
                break;
        }
    }

    public static string FormatClusterTelemetrySummary(NetcodeTelemetryDto t)
    {
        return string.Create(
            CultureInfo.InvariantCulture,
            $"Live {t.LiveTps:0.0} / Pred {t.PredictedTps:0.0} tok/s • α {t.EmaAcceptanceAlpha * 100:0}% • Saguaro {t.PrespecHitRate * 100:0}% • k*={t.CurrentK} • {t.Rollbacks} rollbacks • {t.ActiveBackboneNodes} Backbone / {t.ActiveHelperNodes} Helpers");
    }

    public static string FormatContributingNodesSummary(
        IReadOnlyList<ContributingGpuNodeDto>? nodes,
        GpuInfo? gpu = null)
    {
        if (nodes != null && nodes.Count > 0)
        {
            var active = nodes.Where(n => n != null && n.Online).ToList();
            if (active.Count == 0)
                active = nodes.Where(n => n != null).ToList();

            var parts = new List<string>(active.Count);
            long totalVramMb = 0;
            foreach (var n in active)
            {
                string roleTag = (n.Role ?? "server").Trim().ToLowerInvariant() switch
                {
                    "host" => "[HOST]",
                    "node" => "[NODE]",
                    _ => "[SERVER]"
                };
                string label = !string.IsNullOrWhiteSpace(n.GpuName)
                    ? n.GpuName.Trim()
                    : (!string.IsNullOrWhiteSpace(n.MachineName) ? n.MachineName.Trim() : "GPU");
                string vram = n.VramTotalMb > 0
                    ? string.Create(CultureInfo.InvariantCulture, $" {n.VramTotalMb / 1024.0:0.#}GB")
                    : "";
                parts.Add($"{roleTag} {label}{vram}");
                totalVramMb += Math.Max(0L, n.VramTotalMb);
            }

            string joined = string.Join(" + ", parts);
            if (active.Count > 1 && totalVramMb > 0)
            {
                return string.Create(
                    CultureInfo.InvariantCulture,
                    $"{joined} ({totalVramMb / 1024.0:0.0} GB pooled)");
            }
            return joined;
        }

        if (gpu != null && !gpu.Available && !string.IsNullOrWhiteSpace(gpu.Name)
            && !string.Equals(gpu.Name, "Unavailable", StringComparison.OrdinalIgnoreCase))
        {
            return gpu.Name.Trim();
        }

        return "";
    }

    public static string FormatInferenceWorkerCardLine(ContributingGpuNodeDto node)
    {
        string roleTag = string.IsNullOrWhiteSpace(node.AssignedInferenceRole)
            ? node.Role.ToUpperInvariant()
            : ClusterTelemetryFormatter.FormatInferenceRoleBadge(node.AssignedInferenceRole);
        string phaseTag = ClusterTelemetryFormatter.FormatWorkerPhase(node.WorkerPhase);
        string linkTag = ClusterTelemetryFormatter.FormatLinkClassBadge(node.LinkClass, node.EstimatedBandwidthMbps);
        string vram = node.VramTotalMb > 0
            ? string.Create(CultureInfo.InvariantCulture, $"{node.VramUsedMb / 1024.0:0.0}/{node.VramTotalMb / 1024.0:0.0}G")
            : "0G";
        string tps = node.ThroughputMetric > 0.05
            ? string.Create(CultureInfo.InvariantCulture, $" · {node.ThroughputMetric:0.0} tok/s")
            : "";
        string linkPart = string.IsNullOrEmpty(linkTag) ? "" : $" · {linkTag}";
        return $"{node.MachineName} [{roleTag}] · {phaseTag}{linkPart} · GPU {node.UtilPct}% · VRAM {vram}{tps}";
    }

    private void RenderInferenceWorkerCardsAndErrors(IReadOnlyList<ContributingGpuNodeDto> contribNodes, NetcodeTelemetryDto? cluster)
    {
        if (ClusterInferenceWorkerCards != null)
        {
            ClusterInferenceWorkerCards.Children.Clear();
            bool hasTelemetryNodes = contribNodes.Any(n =>
                !string.IsNullOrWhiteSpace(n.WorkerPhase)
                || !string.IsNullOrWhiteSpace(n.AssignedInferenceRole)
                || !string.IsNullOrWhiteSpace(n.LinkClass)
                || !string.IsNullOrWhiteSpace(n.WorkerError));
            if (hasTelemetryNodes && contribNodes.Count > 0)
            {
                ClusterInferenceWorkerCards.Visibility = Visibility.Visible;
                foreach (var n in contribNodes)
                {
                    bool isErr = !string.IsNullOrWhiteSpace(n.WorkerError)
                        || string.Equals(n.WorkerPhase, "error", StringComparison.OrdinalIgnoreCase);
                    var card = new Border
                    {
                        BorderThickness = new Thickness(1),
                        CornerRadius = new CornerRadius(0),
                        Padding = new Thickness(6, 2, 6, 2),
                        Margin = new Thickness(0, 0, 6, 3)
                    };
                    card.SetResourceReference(Border.BackgroundProperty, "SurfaceWindow");
                    card.SetResourceReference(Border.BorderBrushProperty, isErr ? "SignalDanger" : (n.IsLocalMachine ? "SignalLocal" : "BorderHairline"));

                    var stack = new StackPanel();
                    var line = new TextBlock
                    {
                        Text = FormatInferenceWorkerCardLine(n),
                        FontFamily = (FontFamily)FindResource("MonoFontFamily"),
                        FontSize = 9.5
                    };
                    line.SetResourceReference(TextBlock.ForegroundProperty, isErr ? "SignalDanger" : "TextPrimary");
                    stack.Children.Add(line);

                    double vramPct = n.VramTotalMb > 0 ? Math.Clamp(n.VramUsedMb * 100.0 / n.VramTotalMb, 0, 100) : 0;
                    var bar = new ProgressBar
                    {
                        Minimum = 0,
                        Maximum = 100,
                        Value = vramPct,
                        Height = 3,
                        Margin = new Thickness(0, 2, 0, 0),
                        BorderThickness = new Thickness(0)
                    };
                    bar.SetResourceReference(ProgressBar.BackgroundProperty, "SurfaceControl");
                    bar.SetResourceReference(ProgressBar.ForegroundProperty, isErr ? "SignalDanger" : "SignalLocal");
                    stack.Children.Add(bar);

                    card.Child = stack;
                    ClusterInferenceWorkerCards.Children.Add(card);
                }
            }
            else
            {
                ClusterInferenceWorkerCards.Visibility = Visibility.Collapsed;
            }
        }

        if (ClusterInferenceErrorBanner != null && ClusterInferenceErrorText != null)
        {
            string errBanner = ClusterTelemetryFormatter.FormatWorkerErrorBanner(
                contribNodes,
                !string.IsNullOrWhiteSpace(cluster?.DegradedReason) ? new[] { cluster!.DegradedReason! } : null);
            if (!string.IsNullOrEmpty(errBanner))
            {
                SetText(ClusterInferenceErrorText, $"CLUSTER WORKER ERROR: {errBanner}");
                ClusterInferenceErrorBanner.Visibility = Visibility.Visible;
            }
            else
            {
                SetText(ClusterInferenceErrorText, "");
                ClusterInferenceErrorBanner.Visibility = Visibility.Collapsed;
            }
        }
    }

    private void RenderClusterTelemetryStrip(StatsSnapshot s)
    {
        if (ClusterTelemetryStrip == null) return;
        var cluster = s.Cluster;
        var contribNodes = s.ContributingNodes ?? new List<ContributingGpuNodeDto>();
        bool meshActive = cluster != null && cluster.Active;
        bool hasContrib = contribNodes.Count > 0;
        bool hasNodeErrors = !string.IsNullOrEmpty(ClusterTelemetryFormatter.FormatWorkerErrorBanner(contribNodes));
        bool isClusterWaiting = !s.Gpu.Available
            && (s.Source ?? "").StartsWith("cluster-", StringComparison.OrdinalIgnoreCase);

        if (!meshActive && !hasContrib && !isClusterWaiting && !hasNodeErrors)
        {
            ClusterTelemetryStrip.Visibility = Visibility.Collapsed;
            return;
        }

        ClusterTelemetryStrip.Visibility = Visibility.Visible;
        RenderInferenceWorkerCardsAndErrors(contribNodes, cluster);
        if (meshActive && cluster != null)
        {
            bool degraded = !string.IsNullOrWhiteSpace(cluster.DegradedReason);
            ClusterTelemetryStrip.SetResourceReference(Border.BorderBrushProperty, degraded ? "SignalDanger" : "SignalLocal");
            ClusterMeshHeadlineText.Text = degraded
                ? $"[ LAN CLUSTER MESH · EPOCH {cluster.ClusterEpoch} · DEGRADED ]"
                : $"[ LAN CLUSTER MESH · EPOCH {cluster.ClusterEpoch} · {cluster.Phase.ToString().ToUpperInvariant()} ]";
            ClusterMeshHeadlineText.SetResourceReference(TextBlock.ForegroundProperty, degraded ? "SignalDanger" : "SignalLocal");
            ClusterVerifyBadgeText.Text = string.IsNullOrWhiteSpace(cluster.VerifyBackend) ? "oflo-verifyd" : cluster.VerifyBackend;
            string contribSuffix = hasContrib ? $" • {FormatContributingNodesSummary(contribNodes, s.Gpu)}" : "";
            SetText(ClusterMeshMetricsText, FormatClusterTelemetrySummary(cluster) + contribSuffix);

            if (degraded)
            {
                ClusterMeshDegradedText.Text = cluster.DegradedReason!;
                ClusterMeshDegradedText.Visibility = Visibility.Visible;
            }
            else
            {
                ClusterMeshDegradedText.Text = "";
                ClusterMeshDegradedText.Visibility = Visibility.Collapsed;
            }
            return;
        }

        if (hasContrib)
        {
            ClusterTelemetryStrip.SetResourceReference(Border.BorderBrushProperty, "SignalLocal");
            ClusterMeshHeadlineText.Text = contribNodes.Count > 1
                ? $"[ CLUSTER CONTRIBUTING GPU POOL · {contribNodes.Count} GPUS POOLED ]"
                : (contribNodes[0].IsLocalMachine
                    ? "[ CLUSTER GPU POOL · 1 ACTIVE GPU ]"
                    : "[ CLUSTER SERVER GPU · SERVER + NODES ONLY ]");
            ClusterMeshHeadlineText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
            long sumVramMb = contribNodes.Sum(n => Math.Max(0L, n.VramTotalMb));
            ClusterVerifyBadgeText.Text = sumVramMb > 0
                ? string.Create(CultureInfo.InvariantCulture, $"{sumVramMb / 1024.0:0.0} GB VRAM")
                : $"{contribNodes.Count} GPU";
            SetText(ClusterMeshMetricsText, FormatContributingNodesSummary(contribNodes, s.Gpu));
            ClusterMeshDegradedText.Text = "";
            ClusterMeshDegradedText.Visibility = Visibility.Collapsed;
            return;
        }

        // Unpaired / offline Cluster Host waiting for Main Server PC (zero local PC GPU leak)
        ClusterTelemetryStrip.SetResourceReference(Border.BorderBrushProperty, "SignalWarning");
        ClusterMeshHeadlineText.Text = "[ CLUSTER HOST · WAITING FOR MAIN SERVER PC ]";
        ClusterMeshHeadlineText.SetResourceReference(TextBlock.ForegroundProperty, "SignalWarning");
        ClusterVerifyBadgeText.Text = "OFFLINE";
        SetText(ClusterMeshMetricsText, FormatContributingNodesSummary(contribNodes, s.Gpu));
        ClusterMeshDegradedText.Text = "";
        ClusterMeshDegradedText.Visibility = Visibility.Collapsed;
    }

    public void DrawCharts(StatsSnapshot s)
    {
        if (Visibility != Visibility.Visible) return;

        double tpsMax = Math.Max(20, (s.TpsHistory.Count > 0 ? s.TpsHistory.Max() : 0) * 1.18);
        var green = LocalChartRenderer.GetBrushColor(this, "SignalLocal", Color.FromRgb(52, 208, 88));
        var blue = LocalChartRenderer.GetBrushColor(this, "AccentPrimary", Color.FromRgb(71, 163, 255));

        LocalChartRenderer.DrawHighFidelityChart(this, TpsCanvas, s.TpsHistory, null, tpsMax, green, blue, "t/s");
        ClusterGpuCharts.RedrawCharts();
    }

    private void Charts_SizeChanged(object sender, SizeChangedEventArgs e) => DrawCharts(_lastSnap);

    private void StopAllTasks_Click(object sender, RoutedEventArgs e)
    {
        StopAllTasksBtn.IsEnabled = false;
        StopAllJobsRequested?.Invoke();
    }

    private void RenderActiveTasks(StatsSnapshot s)
    {
        var jobs = s.ActiveJobs ?? new List<ActiveJob>();
        var ts = s.TrainingStatus;
        var trainState = (ts?.State ?? "idle").Trim().ToLowerInvariant();
        bool isTraining = trainState == "running" || trainState == "evaluating";

        int taskCount = jobs.Count + (isTraining ? 1 : 0);
        StopAllTasksBtn.Visibility = jobs.Count > 0 ? Visibility.Visible : Visibility.Collapsed;
        StopAllTasksBtn.IsEnabled = jobs.Count > 0;
        if (taskCount > 0)
        {
            CurrentTasksBadge.Text = isTraining && jobs.Count == 0 ? "Training active" : $"{taskCount} running";
            CurrentTasksBadge.SetResourceReference(TextBlock.ForegroundProperty, isTraining ? "AccentPrimary" : "SignalLocal");
        }
        else
        {
            CurrentTasksBadge.Text = "Idle";
            CurrentTasksBadge.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
        }

        string activeFp = $"{trainState}|{ts?.Stage}|{ts?.ElapsedSec}|{(isTraining ? s.Gpu.UtilizationPct : 0)}|" +
            string.Join(";", jobs.Select(j => $"{j.JobId}:{j.LiveTps:0.0}:{j.ElapsedSec}:{j.Summary}"));
        if (activeFp == _lastActiveTasksFingerprint && ActiveTasksPanel.Children.Count > 0) return;
        _lastActiveTasksFingerprint = activeFp;

        ActiveTasksPanel.Children.Clear();
        var textSecondary = (Brush)FindResource("TextSecondary");
        var textPrimary = (Brush)FindResource("TextPrimary");
        var accentBlue = (Brush)FindResource("AccentPrimary");
        var accentGreen = (Brush)FindResource("SignalLocal");

        if (taskCount == 0)
        {
            ActiveTasksPanel.Children.Add(LocalChartRenderer.CreateSelectableBox(
                this, $"All {Math.Max(1, s.MaxSlots)} local worker slots are idle.", textSecondary, 12, margin: new Thickness(0, 6, 0, 0)));
            return;
        }

        if (isTraining && ts != null)
        {
            int elapsed = ts.ElapsedSec;
            if (elapsed <= 0 && DateTimeOffset.TryParse(ts.StartedUtc, out var dto))
                elapsed = Math.Max(0, (int)(DateTimeOffset.UtcNow - dto).TotalSeconds);
            string stageText = LocalTrainingView.FormatTrainingStage(ts.Stage ?? "", trainState);

            var tCard = new Border
            {
                Background = (Brush)FindResource("TintBlueBg"),
                BorderBrush = accentBlue,
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(0),
                Padding = new Thickness(10, 6, 10, 6),
                Margin = new Thickness(0, 0, 0, 5)
            };
            var tTop = new DockPanel();
            var tRight = LocalChartRenderer.CreateSelectableBox(
                this, $"GPU {s.Gpu.UtilizationPct}% • {Formatters.FormatDuration(elapsed)}", accentBlue, 11,
                fontFamily: new FontFamily("Cascadia Mono, Consolas"), hAlign: HorizontalAlignment.Right, margin: new Thickness(10, 0, 0, 0));
            DockPanel.SetDock(tRight, Dock.Right);
            tTop.Children.Add(tRight);
            tTop.Children.Add(LocalChartRenderer.CreateSelectableBox(
                this, $"TRAINING • Local Model — {stageText}", accentBlue, 12, fontWeight: FontWeights.SemiBold));
            tCard.Child = tTop;
            ActiveTasksPanel.Children.Add(tCard);
        }

        foreach (var j in jobs)
        {
            var card = new Border
            {
                Background = (Brush)FindResource("SurfaceCardElevated"),
                BorderBrush = (Brush)FindResource("BorderHairline"),
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(0),
                Padding = new Thickness(10, 6, 10, 6),
                Margin = new Thickness(0, 0, 0, 5)
            };
            var top = new DockPanel();
            string capturedJobId = j.JobId ?? "";
            int capturedSlot = j.Slot;
            var stopBtn = new Button
            {
                Content = "STOP",
                Padding = new Thickness(7, 1, 7, 1),
                MinHeight = 20,
                FontSize = 10,
                FontWeight = FontWeights.Bold,
                Margin = new Thickness(8, 0, 0, 0),
                VerticalAlignment = VerticalAlignment.Center,
                ToolTip = $"Stop local job on Slot {j.Slot}"
            };
            stopBtn.SetResourceReference(Button.StyleProperty, "AppleSecondaryButton");
            stopBtn.SetResourceReference(Button.BorderBrushProperty, "SignalDanger");
            stopBtn.SetResourceReference(Button.ForegroundProperty, "SignalDanger");
            stopBtn.Click += (_, _) =>
            {
                stopBtn.IsEnabled = false;
                stopBtn.Content = "...";
                StopJobRequested?.Invoke(capturedJobId, capturedSlot);
            };
            DockPanel.SetDock(stopBtn, Dock.Right);
            top.Children.Add(stopBtn);

            var right = LocalChartRenderer.CreateSelectableBox(
                this, j.LiveTps > 0.1 ? $"{j.LiveTps:0.0} t/s • {j.ElapsedSec}s" : $"prefill • {j.ElapsedSec}s",
                j.LiveTps > 0.1 ? accentGreen : accentBlue, 11,
                fontFamily: new FontFamily("Cascadia Mono, Consolas"), hAlign: HorizontalAlignment.Right, margin: new Thickness(10, 0, 0, 0));
            DockPanel.SetDock(right, Dock.Right);
            top.Children.Add(right);

            bool isLocalAgent = string.Equals(j.Mode, "local-agent", StringComparison.OrdinalIgnoreCase);
            string labelText = isLocalAgent
                ? $"Slot {j.Slot} • LOCAL AGENT • {j.Summary}"
                : $"Slot {j.Slot} • {j.Mode.ToUpperInvariant()} • {j.SourceHost} — {j.Summary}";
            top.Children.Add(LocalChartRenderer.CreateSelectableBox(
                this, labelText, isLocalAgent ? accentGreen : textPrimary, 12, tooltip: labelText));
            card.Child = top;
            ActiveTasksPanel.Children.Add(card);
        }
    }

    private void RenderModeBreakdown(List<ModeStat> modes)
    {
        ModeBreakdownPanel.Children.Clear();
        var textSecondary = (Brush)FindResource("TextSecondary");
        var textPrimary = (Brush)FindResource("TextPrimary");

        if (modes.Count == 0)
        {
            ModeBreakdownPanel.Children.Add(new TextBlock { Text = "No tool usage recorded yet.", Foreground = textSecondary, FontSize = 12 });
            return;
        }
        int maxCount = Math.Max(1, modes.Max(m => m.Count));
        foreach (var m in modes)
        {
            var block = new StackPanel { Margin = new Thickness(0, 0, 0, 9) };
            var header = new DockPanel();
            header.Children.Add(new TextBlock { Text = m.Mode, FontSize = 12, FontWeight = FontWeights.Medium, Foreground = textPrimary });
            var right = new TextBlock
            {
                Text = $"{m.Count} ({Formatters.FormatCount(m.TokensSaved)} tok)",
                FontFamily = new FontFamily("Cascadia Mono, Consolas"),
                FontSize = 11,
                Foreground = textSecondary,
                HorizontalAlignment = HorizontalAlignment.Right
            };
            DockPanel.SetDock(right, Dock.Right);
            header.Children.Add(right);
            block.Children.Add(header);

            var barBg = new Border { Background = (Brush)FindResource("SurfaceControl"), Height = 6, CornerRadius = new CornerRadius(0), Margin = new Thickness(0, 4, 0, 0) };
            var barFill = new Border
            {
                Background = (Brush)FindResource("AccentPrimary"),
                Height = 6,
                CornerRadius = new CornerRadius(0),
                HorizontalAlignment = HorizontalAlignment.Left,
                Width = Math.Max(8, 220.0 * m.Count / maxCount)
            };
            barBg.Child = barFill;
            block.Children.Add(barBg);
            ModeBreakdownPanel.Children.Add(block);
        }
    }

    private void RenderRecentJobs(List<TelemetryEvent> jobs)
    {
        var top25 = jobs.Take(25).ToList();
        var nowUtc = DateTimeOffset.UtcNow;
        var ages = top25.Select(ev => Formatters.FormatTimeAgo(ev.Ts, nowUtc)).ToList();
        string fp = string.Join(";", top25.Select((ev, i) => $"{ev.JobId}:{ev.Ts}:{ev.Status}:{ev.Caller}:{ev.Summary}:{ev.TokensPerSec:0.0}:{ages[i]}"));
        if (fp == _lastRecentJobsFingerprint && RecentJobsPanel.Children.Count > 0) return;
        _lastRecentJobsFingerprint = fp;

        RecentJobsPanel.Children.Clear();
        var textSecondary = (Brush)FindResource("TextSecondary");
        var textPrimary = (Brush)FindResource("TextPrimary");

        if (top25.Count == 0)
        {
            RecentJobsPanel.Children.Add(LocalChartRenderer.CreateSelectableBox(this, "No completed jobs yet.", textSecondary, 12));
            return;
        }

        var mono = new FontFamily("Cascadia Mono, Consolas");
        var redBrush = (Brush)FindResource("SignalDanger");
        var redBadgeBg = (Brush)FindResource("TintDangerBg");
        var warnBg = (Brush)FindResource("TintWarningBg");
        var blueBg = (Brush)FindResource("TintBlueBg");
        var cardAlt = (Brush)FindResource("SurfaceControl");
        var accentBrush = (Brush)FindResource("AccentPrimary");
        var cursorBrush = (Brush)FindResource("SignalCursor");
        var warnBrush = (Brush)FindResource("SignalWarning");

        for (int i = 0; i < top25.Count; i++)
        {
            var ev = top25[i];
            bool failed = IsFailedJobStatus(ev.Status);
            string ageText = ages[i];
            string exactLocal = DateTimeOffset.TryParse(ev.Ts, CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind, out var dto)
                ? dto.ToLocalTime().ToString("yyyy-MM-dd HH:mm:ss")
                : ev.Ts;

            var (callerLabel, callerBg, callerFg) = ResolveCallerBadge(ev.Caller, blueBg, accentBrush, warnBg, warnBrush, cardAlt, cursorBrush, textSecondary);

            var row = new Grid { Margin = new Thickness(0, 0, 0, 6) };
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(66) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(68) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(88) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(68) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(62) });

            var badge = new Border
            {
                Background = failed ? redBadgeBg : (ev.CacheHit ? warnBg : cardAlt),
                CornerRadius = new CornerRadius(0),
                Padding = new Thickness(6, 2, 6, 2),
                HorizontalAlignment = HorizontalAlignment.Left
            };
            badge.Child = new TextBlock
            {
                Text = failed ? "failed" : (ev.CacheHit ? "cache" : ev.Mode),
                FontFamily = mono,
                FontSize = 10.5,
                Foreground = failed ? redBrush : (ev.CacheHit ? warnBrush : accentBrush)
            };
            Grid.SetColumn(badge, 0);

            var callerBadge = new Border
            {
                Background = callerBg,
                CornerRadius = new CornerRadius(0),
                Padding = new Thickness(6, 2, 6, 2),
                Margin = new Thickness(4, 0, 0, 0),
                HorizontalAlignment = HorizontalAlignment.Left,
                ToolTip = $"Requested by: {callerLabel}"
            };
            callerBadge.Child = new TextBlock
            {
                Text = callerLabel,
                FontFamily = mono,
                FontSize = 10.0,
                FontWeight = FontWeights.SemiBold,
                Foreground = callerFg
            };
            Grid.SetColumn(callerBadge, 1);

            string rawSum = string.IsNullOrWhiteSpace(ev.Summary) ? $"{ev.Mode} ({ev.SourceHost})" : ev.Summary;
            string sumText = failed && !rawSum.StartsWith("[FAILED]", StringComparison.OrdinalIgnoreCase) ? $"[FAILED] {rawSum}" : rawSum;
            string tipText = failed
                ? $"Caller: {callerLabel}\nStatus: {ev.Status}\n{sumText}"
                : $"Caller: {callerLabel}\n{sumText}";
            var sum = LocalChartRenderer.CreateSelectableBox(this, sumText, failed ? redBrush : textPrimary, 12, margin: new Thickness(6, 0, 8, 0), tooltip: tipText);
            Grid.SetColumn(sum, 2);

            long savedTok = Math.Max(0, ev.PromptTokens + ev.CompletionTokens);
            string savedText = savedTok > 0 ? $"+{Formatters.FormatCount(savedTok)} saved" : "0 saved";
            var toks = LocalChartRenderer.CreateSelectableBox(this, savedText, failed ? redBrush : (savedTok > 0 ? (Brush)FindResource("SignalGitHub") : textSecondary), 11, fontFamily: mono, hAlign: HorizontalAlignment.Right);
            Grid.SetColumn(toks, 3);

            var spd = LocalChartRenderer.CreateSelectableBox(this, ev.TokensPerSec > 0.1 ? $"{ev.TokensPerSec:0.0} t/s" : $"{ev.DurationMs}ms", failed ? redBrush : (ev.TokensPerSec > 0.1 ? (Brush)FindResource("SignalLocal") : textSecondary), 11, fontFamily: mono, hAlign: HorizontalAlignment.Right);
            Grid.SetColumn(spd, 4);

            var ago = LocalChartRenderer.CreateSelectableBox(this, ageText, failed ? redBrush : textSecondary, 11, fontFamily: mono, hAlign: HorizontalAlignment.Right, tooltip: exactLocal);
            Grid.SetColumn(ago, 5);

            row.Children.Add(badge);
            row.Children.Add(callerBadge);
            row.Children.Add(sum);
            row.Children.Add(toks);
            row.Children.Add(spd);
            row.Children.Add(ago);
            RecentJobsPanel.Children.Add(row);
        }
    }

    private static (string Label, Brush Bg, Brush Fg) ResolveCallerBadge(
        string? caller,
        Brush blueBg, Brush accentBrush,
        Brush warnBg, Brush warnBrush,
        Brush cardAlt, Brush cursorBrush, Brush textSecondary)
    {
        var c = (caller ?? "").Trim().ToLowerInvariant();
        if (c == "gemini" || c == "antigravity" || c == "agy" || c.Contains("gemini") || c.Contains("antigravity"))
            return ("Gemini", blueBg, accentBrush);
        if (c == "grok" || c == "grok-build" || c == "grok_build" || c.Contains("grok") || c.Contains("xai"))
            return ("Grok", warnBg, warnBrush);
        if (c == "cursor" || c.Contains("cursor"))
        {
            Brush cyanBg = cursorBrush is SolidColorBrush scb
                ? new SolidColorBrush(Color.FromArgb(38, scb.Color.R, scb.Color.G, scb.Color.B))
                : cardAlt;
            return ("Cursor", cyanBg, cursorBrush);
        }
        if (c.Contains("claude"))
            return ("Claude", warnBg, warnBrush);
        if (c.Contains("codex"))
            return ("Codex", blueBg, accentBrush);
        if (c.Contains("vscode") || c.Contains("code"))
            return ("VS Code", blueBg, accentBrush);
        if (c.Contains("windsurf"))
            return ("Windsurf", cardAlt, cursorBrush);
        if (c.Contains("cline") || c.Contains("roo") || c.Contains("kilo") || c.Contains("opencode") || c.Contains("continue") || c.Contains("aider") || c.Contains("zed"))
            return (ModelNormalizer.HarnessDisplayName(c), cardAlt, accentBrush);
        return ("CLI", cardAlt, textSecondary);
    }

    private static bool IsFailedJobStatus(string? status)
    {
        if (string.IsNullOrWhiteSpace(status)) return false;
        var s = status.Trim().ToLowerInvariant();
        return s != "done" && s != "ok" && s != "success" && s != "completed";
    }

    private static void SetText(TextBox tb, string value)
    {
        if (!string.Equals(tb.Text, value, StringComparison.Ordinal)) tb.Text = value;
    }
}
