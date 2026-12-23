using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using LocalAideMonitor.Controls;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Theming;

namespace LocalAideMonitor.Views;

public partial class OverviewView : UserControl
{
    private static readonly JsonSerializerOptions TelemetryJsonOpts = new()
    {
        PropertyNameCaseInsensitive = true
    };

    private CloudDashboardSnapshot _lastCloudSnap = CloudDashboardSnapshot.Empty;
    private GitHubSnapshot _lastGhSnap = GitHubSnapshot.Empty;
    private TimeWindow _lastWindow = TimeWindow.Days7;
    private StatsSnapshot? _lastStatsSnap;
    private ModelPricingService? _fallbackPricing;

    private string _cachedTelemetryPath = "";
    private long _cachedTelemetryTicks = -1;
    private long _cachedTelemetryLen = -1;
    private List<(DateOnly LocalDate, decimal AvoidedUsd)> _cachedAvoidedEvents = new();

    public event Action<NavSection>? NavigateRequested;
    public event Action<TimeWindow>? TimeWindowSelected;

    public OverviewView()
    {
        InitializeComponent();
        OverviewWindowSegmented.SetItems("Today", "7d", "30d", "All");
        OverviewWindowSegmented.SelectIndex(1, raiseEvent: false);
        OverviewWindowSegmented.SelectionChanged += idx =>
        {
            var win = idx switch
            {
                0 => TimeWindow.Today,
                1 => TimeWindow.Days7,
                2 => TimeWindow.Days30,
                _ => TimeWindow.AllTime
            };
            TimeWindowSelected?.Invoke(win);
        };
        Loaded += (_, _) =>
        {
            ThemeManager.Instance.ThemeChanged -= OnThemeChanged;
            ThemeManager.Instance.ThemeChanged += OnThemeChanged;
        };
        Unloaded += (_, _) => ThemeManager.Instance.ThemeChanged -= OnThemeChanged;
    }

    private void OnThemeChanged(AppAppearance _)
    {
        Render(_lastCloudSnap, _lastGhSnap, _lastWindow);
        if (_lastStatsSnap != null)
            RenderClusterGpuPoolBanner(_lastStatsSnap);
    }

    public static string FormatOverviewClusterSummary(StatsSnapshot? snap)
    {
        if (snap == null) return "";
        if (snap.ContributingNodes is { Count: > 0 })
            return LocalInferenceView.FormatContributingNodesSummary(snap.ContributingNodes, snap.Gpu);
        if (!snap.Gpu.Available
            && (snap.Source ?? "").StartsWith("cluster-", StringComparison.OrdinalIgnoreCase)
            && !string.IsNullOrWhiteSpace(snap.Gpu.Name))
        {
            return snap.Gpu.Name.Trim();
        }
        return "";
    }

    public void UpdateLocalSnapshot(StatsSnapshot snap)
    {
        _lastStatsSnap = snap;
        RenderClusterGpuPoolBanner(snap);
    }

    private void RenderClusterGpuPoolBanner(StatsSnapshot snap)
    {
        if (ClusterGpuPoolBanner == null || ClusterGpuPoolHeadline == null || ClusterGpuPoolDetail == null)
            return;

        var nodes = snap.ContributingNodes ?? new List<ContributingGpuNodeDto>();
        bool isClusterOffline = !snap.Gpu.Available
            && (snap.Source ?? "").StartsWith("cluster-", StringComparison.OrdinalIgnoreCase);

        if (nodes.Count == 0 && !isClusterOffline)
        {
            ClusterGpuPoolBanner.Visibility = Visibility.Collapsed;
            return;
        }

        ClusterGpuPoolBanner.Visibility = Visibility.Visible;
        if (nodes.Count > 0)
        {
            bool multi = nodes.Count > 1;
            ClusterGpuPoolBanner.SetResourceReference(Border.BorderBrushProperty, "SignalLocal");
            ClusterGpuPoolHeadline.Text = multi
                ? $"[ CLUSTER CONTRIBUTING GPU POOL · {nodes.Count} GPUS POOLED ]"
                : (nodes[0].IsLocalMachine
                    ? "[ CLUSTER GPU POOL · 1 ACTIVE GPU ]"
                    : "[ CLUSTER SERVER GPU · SERVER + NODES ONLY ]");
            ClusterGpuPoolHeadline.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");

            string summary = FormatOverviewClusterSummary(snap);
            string utilPart = snap.Gpu.Available
                ? string.Create(CultureInfo.InvariantCulture, $"  ·  UTIL {snap.Gpu.UtilizationPct}% ({snap.Gpu.VramUsedMb / 1024.0:0.0}/{snap.Gpu.VramTotalMb / 1024.0:0.0} GB)")
                : "";
            ClusterGpuPoolDetail.Text = summary + utilPart;

            long totalVramMb = nodes.Sum(n => Math.Max(0L, n.VramTotalMb));
            if (totalVramMb <= 0 && snap.Gpu.Available) totalVramMb = snap.Gpu.VramTotalMb;
            ClusterGpuPoolVramBadgeText.Text = totalVramMb > 0
                ? string.Create(CultureInfo.InvariantCulture, $"{totalVramMb / 1024.0:0.0} GB VRAM")
                : $"{nodes.Count} GPU";
            ClusterGpuPoolVramBadge.SetResourceReference(Border.BackgroundProperty, "TintLocalBg");
            ClusterGpuPoolVramBadge.SetResourceReference(Border.BorderBrushProperty, "SignalLocal");
            ClusterGpuPoolVramBadgeText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
        }
        else
        {
            ClusterGpuPoolBanner.SetResourceReference(Border.BorderBrushProperty, "SignalWarning");
            ClusterGpuPoolHeadline.Text = "[ CLUSTER HOST · WAITING FOR MAIN SERVER PC ]";
            ClusterGpuPoolHeadline.SetResourceReference(TextBlock.ForegroundProperty, "SignalWarning");
            ClusterGpuPoolDetail.Text = FormatOverviewClusterSummary(snap);
            ClusterGpuPoolVramBadgeText.Text = "WAITING";
            ClusterGpuPoolVramBadge.SetResourceReference(Border.BackgroundProperty, "TintWarningBg");
            ClusterGpuPoolVramBadge.SetResourceReference(Border.BorderBrushProperty, "SignalWarning");
            ClusterGpuPoolVramBadgeText.SetResourceReference(TextBlock.ForegroundProperty, "SignalWarning");
        }
    }

    private void OpenCloud_Click(object sender, RoutedEventArgs e) => NavigateRequested?.Invoke(NavSection.Cloud);

    public void Render(CloudDashboardSnapshot cloudSnap, GitHubSnapshot ghSnap, TimeWindow window)
    {
        _lastCloudSnap = cloudSnap;
        _lastGhSnap = ghSnap;
        _lastWindow = window;

        var rawAgg = cloudSnap.ByWindow[window];
        var (avoidedUsd, avoidedIsExact) = ComputeDelegatedAvoidedCloudUsd(window, rawAgg.EstimatedCloudSavingsUsd);
        var agg = rawAgg with { EstimatedCloudSavingsUsd = avoidedUsd };

        string winLabel = window switch
        {
            TimeWindow.Today => "Today",
            TimeWindow.Days7 => "7d",
            TimeWindow.Days30 => "30d",
            _ => "All-Time"
        };
        int winIdx = window switch
        {
            TimeWindow.Today => 0,
            TimeWindow.Days7 => 1,
            TimeWindow.Days30 => 2,
            _ => 3
        };
        OverviewWindowSegmented.SelectIndex(winIdx, raiseEvent: false);

        BalanceBar.Update(agg, winLabel);

        long totalIn = agg.LocalTotals.UncachedInputTokens + agg.CloudTotals.UncachedInputTokens;
        long totalCache = agg.LocalTotals.CacheReadTokens + agg.CloudTotals.CacheReadTokens;
        long totalOut = agg.LocalTotals.OutputTokens + agg.CloudTotals.OutputTokens;
        long mainGrand = totalIn + totalOut;
        long grand = totalIn + totalCache + totalOut;

        KpiTotalTokens.Text = Formatters.FormatCount(grand);
        KpiTotalSplit.Text = $"In {Formatters.FormatCount(totalIn)} · Cache {Formatters.FormatCount(totalCache)} · Out {Formatters.FormatCount(totalOut)}";

        KpiCloudCost.Text = Formatters.FormatCost(agg.CloudTotals.EffectiveCostUsd, agg.CloudTotals.HasEstimatedCost);
        KpiSavedCost.Text = avoidedIsExact
            ? $"Avoided {Formatters.FormatCost(avoidedUsd)} equiv. locally"
            : $"Avoided ~{Formatters.FormatCost(avoidedUsd)} equiv. locally";

        KpiStreak.Text = $"{agg.CurrentStreakDays} day{(agg.CurrentStreakDays == 1 ? "" : "s")}";
        KpiPeakHour.Text = $"Best: {agg.LongestStreakDays}d · Peak: {agg.PeakHourLocal:00}:00";

        var ghWin = ghSnap.ByWindow[window];
        KpiGitHubCommits.Text = $"{ghWin.Commits:N0} commit{(ghWin.Commits == 1 ? "" : "s")}";
        KpiGitHubPrs.Text = $"{ghWin.Pushes} pushes · {ghWin.PrsMerged}/{ghWin.PrsOpened} PRs merged";

        double inPct = grand > 0 ? Math.Clamp(totalIn * 100.0 / grand, 0.0, 100.0) : 0.0;
        double cachePct = grand > 0 ? Math.Clamp(totalCache * 100.0 / grand, 0.0, 100.0) : 0.0;
        double outPct = grand > 0 ? Math.Clamp(totalOut * 100.0 / grand, 0.0, 100.0) : 0.0;

        KpiUncachedTokens.Text = Formatters.FormatCount(totalIn);
        KpiUncachedShare.Text = inPct.ToString("0.0", CultureInfo.InvariantCulture) + "%";
        KpiCacheTokens.Text = Formatters.FormatCount(totalCache);
        KpiCacheShare.Text = cachePct.ToString("0.0", CultureInfo.InvariantCulture) + "%";
        KpiOutputTokens.Text = Formatters.FormatCount(totalOut);
        KpiOutputShare.Text = outPct.ToString("0.0", CultureInfo.InvariantCulture) + "%";

        RenderFavoriteModels(agg, cloudSnap, window);
        PeakHoursChart.SetPeakSeries(agg.PeakTitle, agg.PeakSeries, agg.PeakSummary);
        RenderToolsAndProjects(agg, ghWin);

        // Bottom Efficiency & Volume Strip
        int locReqs = agg.LocalTotals.RequestCount;
        int cldReqs = agg.CloudTotals.RequestCount;
        int totalReqs = locReqs + cldReqs;
        KpiTotalRequests.Text = totalReqs.ToString("N0");
        KpiRequestSplit.Text = $"{locReqs:N0} local · {cldReqs:N0} cloud";

        long avgMainPerReq = totalReqs > 0 ? mainGrand / totalReqs : 0;
        KpiAvgTokPerReq.Text = Formatters.FormatCount(avgMainPerReq);

        long totalInputAll = totalIn + totalCache;
        double cacheHitRate = totalInputAll > 0 ? Math.Clamp(totalCache * 100.0 / totalInputAll, 0.0, 100.0) : 0.0;
        KpiCacheHitRate.Text = cacheHitRate.ToString("0.0", CultureInfo.InvariantCulture) + "%";

        int projCount = agg.TopProjects.Count;
        int repoCount = ghWin.TopRepos.Count;
        KpiActiveProjects.Text = (projCount + repoCount).ToString("N0");
        KpiActiveProjectsSub.Text = $"{projCount} AI project{(projCount == 1 ? "" : "s")} · {repoCount} GH repo{(repoCount == 1 ? "" : "s")}";

        OverviewDailyChart.SetCacheEfficiencySeries(
            $"DAILY PROMPT CACHE EFFICIENCY ({winLabel.ToUpperInvariant()})",
            agg.DailySeries,
            $"{agg.DailySeries.Count}d trend · hover bars for cache hit % & daily API value");

        RenderTokenAccountingLedger(agg, avoidedUsd, avoidedIsExact);
    }

    private static HashSet<string> GetOptedOutHarnessSet()
    {
        var set = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        try
        {
            var list = App.Instance?.OfloConfigStore?.Load().OptedOutHarnesses;
            if (list != null)
            {
                foreach (var h in list)
                {
                    string norm = (h ?? "").Trim().ToLowerInvariant();
                    if (!string.IsNullOrEmpty(norm))
                        set.Add(norm);
                }
            }
        }
        catch { }
        return set;
    }

    private void RenderTokenAccountingLedger(WindowAggregate agg, decimal avoidedUsd, bool avoidedIsExact)
    {
        TokenAccountingPanel.Children.Clear();
        var optedOut = GetOptedOutHarnessSet();

        void AddRow(string label, string value, string brushKey)
        {
            var dp = new DockPanel { Margin = new Thickness(0, 0, 0, 5) };
            var right = new TextBlock
            {
                Text = value,
                Style = (Style)FindResource("TypeBody"),
                FontWeight = FontWeights.SemiBold,
                Foreground = (Brush)FindResource(brushKey),
                VerticalAlignment = VerticalAlignment.Center
            };
            DockPanel.SetDock(right, Dock.Right);
            dp.Children.Add(right);
            dp.Children.Add(new TextBlock
            {
                Text = label,
                Style = (Style)FindResource("TypeCallout"),
                TextTrimming = TextTrimming.CharacterEllipsis,
                VerticalAlignment = VerticalAlignment.Center,
                Margin = new Thickness(0, 0, 8, 0)
            });
            TokenAccountingPanel.Children.Add(dp);
        }

        long locTot = agg.LocalTotals.TotalTokens;
        long cldTot = agg.CloudTotals.TotalTokens;
        long allTot = locTot + cldTot;
        long allOut = agg.LocalTotals.OutputTokens + agg.CloudTotals.OutputTokens;
        double locOutShare = allOut > 0 ? Math.Clamp(agg.LocalTotals.OutputTokens * 100.0 / allOut, 0.0, 100.0) : 0.0;
        double locAllShare = allTot > 0 ? Math.Clamp(locTot * 100.0 / allTot, 0.0, 100.0) : 0.0;
        int activeHarnesses = agg.ToolSummaries
            .Count(t => t.Tool != AiTool.LocalAide
                && !string.Equals(t.HarnessId, "local-aide", StringComparison.OrdinalIgnoreCase)
                && !optedOut.Contains((t.HarnessId ?? "").Trim().ToLowerInvariant())
                && (t.IsAvailable || t.Totals.TotalTokens > 0 || t.Totals.RequestCount > 0));

        AddRow("Cloud All-In (In + Cache + Out)", $"{Formatters.FormatCount(cldTot)}", "SignalCloud");
        AddRow("Cloud Generated Output", $"{Formatters.FormatCount(agg.CloudTotals.OutputTokens)}", "TextPrimary");
        AddRow("Local-Aide Prompt (incl. agent replay)", $"{Formatters.FormatCount(agg.LocalTotals.UncachedInputTokens + agg.LocalTotals.CacheReadTokens)}", "SignalLocal");
        AddRow("Local-Aide Generated Output", $"{Formatters.FormatCount(agg.LocalTotals.OutputTokens)} ({locOutShare.ToString("0.0", CultureInfo.InvariantCulture)}%)", "SignalLocal");
        AddRow("Local All-In Token Share", $"{locAllShare.ToString("0.0", CultureInfo.InvariantCulture)}% ({agg.LocalTotals.RequestCount:N0} calls)", "TextPrimary");
        AddRow(
            avoidedIsExact ? "Local Spend / Avoided API Value" : "Local Spend / Est. Avoided Value",
            $"$0 / {Formatters.FormatCost(avoidedUsd, !avoidedIsExact)}",
            "SignalLocal");
        AddRow("Equivalent API Value (All Harnesses)", Formatters.FormatCost(agg.CloudTotals.EffectiveCostUsd, agg.CloudTotals.HasEstimatedCost), "SignalWarning");
        if (activeHarnesses > 0)
            AddRow("All Connected Harnesses", $"{activeHarnesses} active (14 supported)", "AccentPrimary");
    }

    private void RenderFavoriteModels(WindowAggregate agg, CloudDashboardSnapshot cloudSnap, TimeWindow window)
    {
        FavoriteModelsPanel.Children.Clear();
        if (agg.TopModels.Count == 0)
        {
            FavoriteModelsPanel.Children.Add(new TextBlock
            {
                Text = "No AI token activity recorded in this time window yet.",
                Style = (Style)FindResource("TypeCallout")
            });
            return;
        }

        var todayLocal = DateOnly.FromDateTime(DateTime.Now.Date);
        var rawModelLookup = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        var harnessLookup = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (var r in cloudSnap.FilteredRecordsSample)
        {
            if (!UsageAggregator.IsInWindow(DateOnly.FromDateTime(r.TimestampUtc.ToLocalTime().Date), todayLocal, window))
                continue;
            if (!string.IsNullOrWhiteSpace(r.CanonicalModelName))
            {
                if (!string.IsNullOrWhiteSpace(r.RawModelId) && !rawModelLookup.ContainsKey(r.CanonicalModelName))
                    rawModelLookup[r.CanonicalModelName] = r.RawModelId;
                if (!r.IsLocal && !string.IsNullOrWhiteSpace(r.EffectiveHarnessId) && !harnessLookup.ContainsKey(r.CanonicalModelName))
                    harnessLookup[r.CanonicalModelName] = ModelNormalizer.HarnessDisplayName(r.EffectiveHarnessId, r.Tool);
            }
        }

        var pricing = ResolvePricingService();
        var optedOut = GetOptedOutHarnessSet();
        var visibleModels = agg.TopModels
            .Where(m => !optedOut.Contains((m.HarnessId ?? "").Trim().ToLowerInvariant()))
            .OrderByDescending(m => m.TotalTokens > 0 ? m.TotalTokens : m.MainTokens)
            .ThenByDescending(m => m.RequestCount)
            .ToList();
        long visibleGrandTotal = visibleModels.Sum(x => x.TotalTokens > 0 ? x.TotalTokens : x.MainTokens);
        long maxTotal = Math.Max(1L, visibleModels.Count > 0 ? visibleModels.Max(x => x.TotalTokens > 0 ? x.TotalTokens : x.MainTokens) : 1L);
        foreach (var m in visibleModels.Take(8))
        {
            var row = new StackPanel { Margin = new Thickness(0, 0, 0, 10) };
            var header = new Grid();
            header.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            header.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            header.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            string cacheNote = m.CacheReadTokens > 0 ? $" · Cache {Formatters.FormatCount(m.CacheReadTokens)}" : "";
            string subtitle = m.Subtitle;
            if (harnessLookup.TryGetValue(m.DisplayName, out var trueHarness)
                && !string.IsNullOrWhiteSpace(trueHarness)
                && !subtitle.Contains(trueHarness, StringComparison.OrdinalIgnoreCase))
            {
                subtitle = $"{trueHarness} · {ModelNormalizer.FamilyDisplayName(m.Family)}";
            }

            var left = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
            left.Children.Add(new TextBlock { Text = m.DisplayName, Style = (Style)FindResource("TypeBody"), FontWeight = FontWeights.SemiBold });
            left.Children.Add(new TextBlock { Text = $"  ·  {subtitle}{cacheNote}", Style = (Style)FindResource("TypeCallout"), VerticalAlignment = VerticalAlignment.Center, TextTrimming = TextTrimming.CharacterEllipsis });
            Grid.SetColumn(left, 0);

            bool isLocal = m.Family == ModelFamily.QwenLocal || m.PrimaryTool == AiTool.LocalAide;
            string rawId = rawModelLookup.TryGetValue(m.DisplayName, out var foundRaw) ? foundRaw : m.DisplayName;
            var badge = BuildModelPricingBadge(isLocal, pricing.Resolve(rawId), m.Provenance);
            badge.Margin = new Thickness(8, 0, 10, 0);
            Grid.SetColumn(badge, 1);

            long displayedTokens = m.TotalTokens > 0 ? m.TotalTokens : m.MainTokens;
            double sharePct = visibleGrandTotal > 0
                ? Math.Clamp(displayedTokens * 100.0 / visibleGrandTotal, 0.0, 100.0)
                : Math.Clamp(m.SharePct, 0.0, 100.0);
            string metricText = displayedTokens > 0
                ? $"{Formatters.FormatCount(displayedTokens)} ({sharePct.ToString("0.0", CultureInfo.InvariantCulture)}%)"
                : $"{m.RequestCount:N0} ops";
            var val = new TextBlock
            {
                Text = metricText,
                Style = (Style)FindResource("TypeBody"),
                FontWeight = FontWeights.SemiBold,
                VerticalAlignment = VerticalAlignment.Center,
                ToolTip = $"All-in {Formatters.FormatCount(m.TotalTokens)} · In {Formatters.FormatCount(m.InputTokens)} · Cache {Formatters.FormatCount(m.CacheReadTokens)} · Out {Formatters.FormatCount(m.OutputTokens)}"
            };
            Grid.SetColumn(val, 2);

            header.Children.Add(left);
            header.Children.Add(badge);
            header.Children.Add(val);
            row.Children.Add(header);

            var track = new Border
            {
                Height = 6,
                CornerRadius = new CornerRadius(0),
                Background = (Brush)FindResource("SurfaceControl"),
                Margin = new Thickness(0, 5, 0, 0),
                ClipToBounds = true
            };
            string fillKey = m.Family switch
            {
                ModelFamily.QwenLocal => "SignalLocal",
                ModelFamily.Gemini => "SignalGemini",
                ModelFamily.Grok => "SignalGrok",
                ModelFamily.Claude => "SignalWarning",
                ModelFamily.OpenAi => "SignalCloud",
                ModelFamily.DeepSeek => "SignalCursor",
                _ => "SignalCursor"
            };
            track.Child = new Border
            {
                Height = 6,
                CornerRadius = new CornerRadius(0),
                HorizontalAlignment = HorizontalAlignment.Left,
                Background = (Brush)FindResource(fillKey),
                Width = displayedTokens > 0 ? Math.Max(10, 320.0 * displayedTokens / maxTotal) : 10
            };
            row.Children.Add(track);
            FavoriteModelsPanel.Children.Add(row);
        }
    }

    private Border BuildModelPricingBadge(bool isLocal, PricingResolution pr, DataProvenance dataProv)
    {
        string text;
        string fgKey;
        string bgKey;
        string tip;

        if (isLocal)
        {
            text = "✓ Exact";
            fgKey = "SignalLocal";
            bgKey = "TintLocalBg";
            tip = "Exact local inference telemetry ($0 cloud API cost).";
        }
        else if (dataProv == DataProvenance.Unavailable || pr.Source == PricingSource.Unavailable || pr.MatchKind == PricingMatchKind.Unavailable)
        {
            text = "UNAVAILABLE";
            fgKey = "TextTertiary";
            bgKey = "SurfaceControl";
            tip = "Pricing or token telemetry unavailable — never fabricated.";
        }
        else if (pr.MatchKind == PricingMatchKind.FamilyLatest)
        {
            text = "FAMILY";
            fgKey = "SignalWarning";
            bgKey = "TintWarningBg";
            tip = $"Family-tier rate matched via {pr.MatchedModel} ({pr.Source}).";
        }
        else
        {
            text = "✓ Exact";
            fgKey = "SignalLocal";
            bgKey = "TintLocalBg";
            tip = $"Exact model pricing ({pr.MatchedModel}, {pr.Source}).";
        }

        var border = new Border
        {
            CornerRadius = new CornerRadius(0),
            BorderThickness = new Thickness(1),
            Padding = new Thickness(6, 1, 6, 1),
            VerticalAlignment = VerticalAlignment.Center,
            ToolTip = tip,
            Background = (Brush)FindResource(bgKey),
            BorderBrush = (Brush)FindResource("BorderHairline")
        };
        border.Child = new TextBlock
        {
            Text = text,
            FontFamily = TryFindResource("MonoFontFamily") as FontFamily ?? new FontFamily("Cascadia Mono, Consolas"),
            FontSize = 9.5,
            FontWeight = FontWeights.Bold,
            Foreground = (Brush)FindResource(fgKey)
        };
        return border;
    }

    private void RenderToolsAndProjects(WindowAggregate agg, GitHubWindowStats gh)
    {
        TopToolsAndProjectsPanel.Children.Clear();

        void AddRow(string label, string right, string colorKey)
        {
            var g = new DockPanel { Margin = new Thickness(0, 0, 0, 6) };
            var r = new TextBlock { Text = right, Style = (Style)FindResource("TypeBody"), FontWeight = FontWeights.SemiBold, Foreground = (Brush)FindResource(colorKey) };
            DockPanel.SetDock(r, Dock.Right);
            g.Children.Add(r);
            g.Children.Add(new TextBlock { Text = label, Style = (Style)FindResource("TypeCallout"), TextTrimming = TextTrimming.CharacterEllipsis });
            TopToolsAndProjectsPanel.Children.Add(g);
        }

        var optedOut = GetOptedOutHarnessSet();
        var allTools = agg.TopTools
            .Where(t => !optedOut.Contains((t.HarnessId ?? "").Trim().ToLowerInvariant()))
            .ToList();
        if (allTools.Count == 0 && agg.ToolSummaries.Count > 0)
        {
            allTools = agg.ToolSummaries
                .Where(s => !optedOut.Contains((s.HarnessId ?? "").Trim().ToLowerInvariant())
                            && (s.IsAvailable || s.Totals.MainTokens > 0 || s.Totals.RequestCount > 0))
                .Select(s => new LeaderboardEntry(
                    Key: !string.IsNullOrWhiteSpace(s.HarnessId) ? s.HarnessId : s.Tool.ToString(),
                    DisplayName: !string.IsNullOrWhiteSpace(s.DisplayName) ? s.DisplayName : ModelNormalizer.HarnessDisplayName(s.HarnessId, s.Tool),
                    Subtitle: s.ProvenanceNote,
                    Family: ModelFamily.Other,
                    PrimaryTool: s.Tool,
                    TotalTokens: s.Totals.TotalTokens,
                    InputTokens: s.Totals.UncachedInputTokens,
                    CacheReadTokens: s.Totals.CacheReadTokens,
                    OutputTokens: s.Totals.OutputTokens,
                    RequestCount: s.Totals.RequestCount,
                    EffectiveCostUsd: s.Totals.EffectiveCostUsd,
                    SharePct: 0.0,
                    Provenance: s.Provenance,
                    HarnessId: s.HarnessId))
                .OrderByDescending(e => e.MainTokens)
                .ThenByDescending(e => e.RequestCount)
                .ToList();
        }

        int shownTools = 0;
        foreach (var t in allTools.Take(5))
        {
            string name = !string.IsNullOrWhiteSpace(t.DisplayName)
                ? t.DisplayName
                : ModelNormalizer.HarnessDisplayName(t.HarnessId, t.PrimaryTool);
            string rightText = t.MainTokens > 0
                ? $"{Formatters.FormatCount(t.MainTokens)} ({Math.Clamp(t.SharePct, 0.0, 100.0).ToString("0.0", CultureInfo.InvariantCulture)}%)"
                : $"{t.RequestCount:N0} ops";
            AddRow($"Tool: {name}", rightText, "TextPrimary");
            shownTools++;
        }

        if (allTools.Count > shownTools)
        {
            AddRow($"+{allTools.Count - shownTools} more active harnesses", $"{allTools.Count} total", "TextSecondary");
        }

        foreach (var p in agg.TopProjects.Take(2))
        {
            var matchedRepo = gh.TopRepos.FirstOrDefault(r => GitHubView.NamesMatchProject(r.NameWithOwner, p.DisplayName));
            string suffix = matchedRepo != null ? $" · GH {matchedRepo.Commits}c" : "";
            string val = p.MainTokens > 0 ? Formatters.FormatCount(p.MainTokens) : $"{p.RequestCount:N0} ops";
            AddRow($"Project: {p.DisplayName}{suffix}", val, "AccentPrimary");
        }

        if (gh.TopRepos.Count > 0)
            AddRow($"Top Repo: {gh.TopRepos[0].NameWithOwner}", $"{gh.TopRepos[0].Commits} commits", "SignalGitHub");
    }

    private (decimal Usd, bool IsExact) ComputeDelegatedAvoidedCloudUsd(TimeWindow window, decimal fallbackUsd)
    {
        try
        {
            string stateDir = App.Instance?.OfloConfigStore?.StateDir
                ?? System.IO.Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "local-aide", "state");
            string path = System.IO.Path.Combine(stateDir, "telemetry.jsonl");
            if (File.Exists(path))
            {
                var fi = new FileInfo(path);
                if (!string.Equals(path, _cachedTelemetryPath, StringComparison.OrdinalIgnoreCase)
                    || fi.LastWriteTimeUtc.Ticks != _cachedTelemetryTicks
                    || fi.Length != _cachedTelemetryLen)
                {
                    var list = new List<(DateOnly LocalDate, decimal AvoidedUsd)>();
                    using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
                    using var sr = new StreamReader(fs, Encoding.UTF8);
                    string? raw;
                    while ((raw = sr.ReadLine()) != null)
                    {
                        string line = raw.TrimStart('\uFEFF').Trim();
                        if (string.IsNullOrEmpty(line) || !line.Contains("avoidedCloudUsd", StringComparison.OrdinalIgnoreCase))
                            continue;
                        try
                        {
                            var ev = JsonSerializer.Deserialize<TelemetryEvent>(line, TelemetryJsonOpts);
                            if (ev == null || ev.Synthetic || !ev.AvoidedCloudUsd.HasValue || ev.AvoidedCloudUsd.Value <= 0m)
                                continue;
                            if (DateTimeOffset.TryParse(ev.Ts, CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal, out var dto))
                            {
                                list.Add((DateOnly.FromDateTime(dto.ToLocalTime().Date), ev.AvoidedCloudUsd.Value));
                            }
                        }
                        catch { }
                    }
                    _cachedTelemetryPath = path;
                    _cachedTelemetryTicks = fi.LastWriteTimeUtc.Ticks;
                    _cachedTelemetryLen = fi.Length;
                    _cachedAvoidedEvents = list;
                }

                if (_cachedAvoidedEvents.Count > 0)
                {
                    var today = DateOnly.FromDateTime(DateTime.Now.Date);
                    decimal sum = 0m;
                    bool any = false;
                    foreach (var (d, usd) in _cachedAvoidedEvents)
                    {
                        if (UsageAggregator.IsInWindow(d, today, window))
                        {
                            sum += usd;
                            any = true;
                        }
                    }
                    if (any && sum > 0m)
                        return (sum, true);
                }
            }
        }
        catch { }

        return (fallbackUsd, false);
    }

    private ModelPricingService ResolvePricingService()
    {
        var appPricing = App.Instance?.PricingService;
        if (appPricing != null) return appPricing;
        return _fallbackPricing ??= new ModelPricingService();
    }
}
