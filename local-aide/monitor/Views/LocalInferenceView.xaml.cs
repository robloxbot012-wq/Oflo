using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Theming;

namespace LocalAideMonitor.Views;

public partial class LocalInferenceView : UserControl
{
    private StatsSnapshot _lastSnap = new();
    private ServerModeSnapshot? _lastServerMode;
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
        SetText(KpiGpu, s.Gpu.Available ? $"{s.Gpu.UtilizationPct}%" : "—");
        SetText(KpiTemp, (s.Gpu.Available && s.Gpu.TempC > 0.1) ? $"{s.Gpu.TempC:0.0}°C" : "");
        string gpuStateTag = (s.Gpu.Available && s.Gpu.UtilizationPct == 0 && vramPct >= 40) ? " (VRAM idle)" : "";
        SetText(KpiGpuSub, s.Gpu.Available
            ? $"VRAM {s.Gpu.VramUsedMb / 1024.0:0.0}/{s.Gpu.VramTotalMb / 1024.0:0.0}GB ({vramPct:0}%){gpuStateTag}"
            : $"Cache hit: {s.CacheHitRatePct:0.0}%");

        TpsChartLabel.Text = $"Now {s.CurrentTps:0.0} • Peak {s.PeakTps:0.0} tok/s";
        GpuChartLabel.Text = $"GPU {(s.Gpu.Available ? s.Gpu.UtilizationPct : 0)}% • VRAM {vramPct:0.0}%";

        if (s.ServerMode != null)
            _lastServerMode = s.ServerMode;
        UpdateServerModeSnapshot(_lastServerMode);

        DrawCharts(s);
        RenderActiveTasks(s);
        RenderModeBreakdown(s.ModeBreakdown);
        RenderRecentJobs(s.RecentJobs);
    }

    public void UpdateServerModeSnapshot(ServerModeSnapshot? sm)
    {
        _lastServerMode = sm;
        if (ServerModeStatusText == null) return;

        var green = (Brush)FindResource("SignalLocal");
        var amber = (Brush)FindResource("SignalWarning");
        var secondary = (Brush)FindResource("TextSecondary");
        var tertiary = (Brush)FindResource("TextTertiary");

        if (sm == null || sm.ParsedPhase == ServerModePhase.NotInstalled)
        {
            ServerModeStatusPill.Background = (Brush)FindResource("SurfaceControl");
            ServerModeStatusPill.BorderBrush = (Brush)FindResource("BorderHairline");
            ServerModeStatusDot.Fill = tertiary;
            ServerModeStatusText.Foreground = tertiary;
            SetText(ServerModeStatusText, sm?.ParsedPhase == ServerModePhase.NotInstalled ? "NOT INSTALLED" : "DESKTOP");
            SetText(ServerModeRamText, "0 MB");
            ServerModeRamText.Foreground = secondary;
            SetText(ServerModeCpuText, "0.0%");
            ServerModeCpuText.Foreground = secondary;
            SetText(ServerModeVramText, "0 MB");
            ServerModeVramText.Foreground = secondary;
            SetText(ServerModeProcsText, "0 procs · 0 svcs");
            ServerModeProcsText.Foreground = secondary;
            SetText(ServerModePowerText, "—");
            ServerModePowerText.Foreground = secondary;
            return;
        }

        double ramReclaimed = sm.RamReclaimedMb > 0 ? sm.RamReclaimedMb : (sm.Metrics?.RamReclaimedMb ?? sm.Summary?.RamReclaimedMb ?? sm.Summary?.RamFreedMb ?? 0);
        double beforeRam = sm.BeforeRamUsedMb > 0 ? sm.BeforeRamUsedMb : (sm.Metrics?.BeforeRamUsedMb ?? sm.Summary?.BeforeRamUsedMb ?? 0);
        double afterRam = sm.AfterRamUsedMb > 0 ? sm.AfterRamUsedMb : (sm.Metrics?.AfterRamUsedMb ?? sm.Summary?.AfterRamUsedMb ?? 0);
        double cpuDelta = Math.Abs(sm.CpuDeltaPct) > 0.001 ? sm.CpuDeltaPct : (sm.Metrics?.CpuDeltaPct ?? sm.Summary?.CpuDeltaPct ?? 0);
        double vramFreed = sm.GpuVramFreedMb > 0 ? sm.GpuVramFreedMb : (sm.Metrics?.GpuVramFreedMb ?? sm.Summary?.GpuVramFreedMb ?? 0);
        int procsTrimmed = sm.ProcessesTrimmedCount > 0 ? sm.ProcessesTrimmedCount : (sm.Metrics?.ProcessesTrimmedCount ?? sm.Summary?.ProcessesTrimmedCount ?? 0);
        int svcsSuspended = sm.ServicesSuspendedCount > 0 ? sm.ServicesSuspendedCount : (sm.Metrics?.ServicesSuspendedCount ?? sm.Summary?.ServicesSuspendedCount ?? sm.Summary?.ServicesModified ?? 0);
        string powerPlan = !string.IsNullOrWhiteSpace(sm.ActivePowerPlan) ? sm.ActivePowerPlan : (!string.IsNullOrWhiteSpace(sm.Metrics?.ActivePowerPlan) ? sm.Metrics!.ActivePowerPlan : (sm.Summary?.ActivePowerPlan ?? ""));

        if (sm.Enabled)
        {
            string prof = string.IsNullOrWhiteSpace(sm.ActiveProfile) ? "ACTIVE" : sm.ActiveProfile!.ToUpperInvariant();
            string label = sm.RebootPending ? $"ACTIVE · {prof} (REBOOT)" : $"ACTIVE · {prof}";
            ServerModeStatusPill.Background = (Brush)FindResource(sm.RebootPending ? "TintWarningBg" : "TintLocalBg");
            ServerModeStatusPill.BorderBrush = sm.RebootPending ? amber : green;
            ServerModeStatusDot.Fill = sm.RebootPending ? amber : green;
            ServerModeStatusText.Foreground = sm.RebootPending ? amber : green;
            SetText(ServerModeStatusText, label);
        }
        else if (sm.ParsedPhase == ServerModePhase.Applying || sm.ParsedPhase == ServerModePhase.Restoring)
        {
            ServerModeStatusPill.Background = (Brush)FindResource("TintWarningBg");
            ServerModeStatusPill.BorderBrush = amber;
            ServerModeStatusDot.Fill = amber;
            ServerModeStatusText.Foreground = amber;
            SetText(ServerModeStatusText, sm.Phase.ToUpperInvariant());
        }
        else
        {
            ServerModeStatusPill.Background = (Brush)FindResource("SurfaceControl");
            ServerModeStatusPill.BorderBrush = (Brush)FindResource("BorderHairline");
            ServerModeStatusDot.Fill = tertiary;
            ServerModeStatusText.Foreground = secondary;
            SetText(ServerModeStatusText, sm.RebootPending ? "DESKTOP (REBOOT)" : "DESKTOP");
        }

        SetText(ServerModeRamText, ramReclaimed > 0.5 ? $"-{Math.Round(ramReclaimed):N0} MB" : "0 MB");
        ServerModeRamText.Foreground = ramReclaimed > 0.5 ? green : secondary;
        ServerModeRamText.ToolTip = (beforeRam > 0 && afterRam > 0)
            ? $"RAM Used: {Math.Round(beforeRam):N0} MB -> {Math.Round(afterRam):N0} MB (reclaimed {Math.Round(ramReclaimed):N0} MB)"
            : $"RAM Reclaimed: {Math.Round(ramReclaimed):N0} MB";

        string cpuStr = Math.Abs(cpuDelta) > 0.05
            ? string.Format(CultureInfo.InvariantCulture, "{0:+0.0;-0.0;0.0}%", cpuDelta)
            : "0.0%";
        SetText(ServerModeCpuText, cpuStr);
        ServerModeCpuText.Foreground = cpuDelta < -0.5 ? green : (cpuDelta > 2.0 ? amber : secondary);

        SetText(ServerModeVramText, vramFreed > 0.5 ? $"+{Math.Round(vramFreed):N0} MB" : "0 MB");
        ServerModeVramText.Foreground = vramFreed > 0.5 ? green : secondary;

        SetText(ServerModeProcsText, $"{procsTrimmed} procs · {svcsSuspended} svcs");
        ServerModeProcsText.Foreground = (procsTrimmed > 0 || svcsSuspended > 0) ? (Brush)FindResource("TextPrimary") : secondary;

        SetText(ServerModePowerText, string.IsNullOrWhiteSpace(powerPlan) ? "—" : powerPlan);
        ServerModePowerText.Foreground = string.IsNullOrWhiteSpace(powerPlan) ? secondary : (Brush)FindResource("TextPrimary");
    }

    public void DrawCharts(StatsSnapshot s)
    {
        if (Visibility != Visibility.Visible) return;

        double tpsMax = Math.Max(20, (s.TpsHistory.Count > 0 ? s.TpsHistory.Max() : 0) * 1.18);
        var green = LocalChartRenderer.GetBrushColor(this, "SignalLocal", Color.FromRgb(52, 208, 88));
        var blue = LocalChartRenderer.GetBrushColor(this, "AccentPrimary", Color.FromRgb(71, 163, 255));
        var purple = LocalChartRenderer.GetBrushColor(this, "SignalGitHub", Color.FromRgb(192, 132, 252));

        LocalChartRenderer.DrawHighFidelityChart(this, TpsCanvas, s.TpsHistory, null, tpsMax, green, blue, "t/s");
        LocalChartRenderer.DrawHighFidelityChart(this, GpuCanvas, s.GpuHistory, s.VramHistory, 100.0, blue, purple, "%");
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
