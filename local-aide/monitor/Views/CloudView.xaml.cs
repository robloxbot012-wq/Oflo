using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Shapes;
using LocalAideMonitor.Controls;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Theming;

namespace LocalAideMonitor.Views;

public partial class CloudView : UserControl
{
    public static readonly string[] ProviderFilterLabels = { "All Connected Harnesses", "Anthropic", "OpenAI", "Google" };

    private static readonly string[] CanonicalHarnessOrder =
    {
        "claude", "codex", "cursor", "antigravity", "vscode", "windsurf",
        "cline", "opencode", "roocode", "continue", "aider", "zed", "gemini-cli", "kilocode"
    };

    private static readonly JsonSerializerOptions TelemetryJsonOpts = new()
    {
        PropertyNameCaseInsensitive = true
    };

    private readonly ProvenanceBadge _overallBadge = new();
    private ModelPricingService? _fallbackPricing;
    private OfloConfigStore? _configStore;
    private CloudDashboardSnapshot _lastSnap = CloudDashboardSnapshot.Empty;
    private TimeWindow _lastWindow = TimeWindow.Days7;
    private string _selectedHarnessId = "all";
    private string _lastTabsFingerprint = "";
    private bool _showProjectsInsteadOfTools;

    private string _cachedTelemetryPath = "";
    private long _cachedTelemetryTicks = -1;
    private long _cachedTelemetryLen = -1;
    private List<(DateOnly LocalDate, decimal AvoidedUsd)> _cachedAvoidedEvents = new();

    public CloudView()
    {
        InitializeComponent();
        OverallProvenanceSlot.Content = _overallBadge;

        RightListToggle.SetItems("Tools", "Projects");
        RightListToggle.SelectionChanged += idx =>
        {
            _showProjectsInsteadOfTools = idx == 1;
            Render(_lastSnap, _lastWindow);
        };

        Loaded += (_, _) =>
        {
            ThemeManager.Instance.ThemeChanged -= OnThemeChanged;
            ThemeManager.Instance.ThemeChanged += OnThemeChanged;
            RebuildHarnessTabs(new List<(string Id, string Label, bool HasData)> { ("all", "All Connected Harnesses", true) }, force: true);
            Render(_lastSnap, _lastWindow);
        };
        Unloaded += (_, _) => ThemeManager.Instance.ThemeChanged -= OnThemeChanged;

        RebuildHarnessTabs(new List<(string Id, string Label, bool HasData)> { ("all", "All Connected Harnesses", true) }, force: true);
    }

    public void ConfigureOflo(OfloConfigStore configStore)
    {
        _configStore = configStore ?? throw new ArgumentNullException(nameof(configStore));
        _lastTabsFingerprint = "";
    }

    private void OnThemeChanged(AppAppearance _)
    {
        _lastTabsFingerprint = "";
        Render(_lastSnap, _lastWindow);
    }

    public void Render(CloudDashboardSnapshot snap, TimeWindow window)
    {
        _lastSnap = snap;
        _lastWindow = window;
        var agg = snap.ByWindow[window];

        var optedOut = GetOptedOutHarnessSet();
        var cloudTools = agg.ToolSummaries
            .Where(t => !IsLocalSummary(t) && !optedOut.Contains(ResolveSummaryHarnessId(t)))
            .ToList();

        var tabSpecs = BuildDynamicHarnessTabs(cloudTools, snap, optedOut);
        if (!tabSpecs.Any(t => string.Equals(t.Id, _selectedHarnessId, StringComparison.OrdinalIgnoreCase)))
            _selectedHarnessId = "all";
        RebuildHarnessTabs(tabSpecs, force: false);

        var todayLocal = DateOnly.FromDateTime(DateTime.Now.Date);
        var windowSampleRecords = snap.FilteredRecordsSample
            .Where(r => !r.IsLocal
                        && !optedOut.Contains(NormalizeHarnessId(r.EffectiveHarnessId))
                        && UsageAggregator.IsInWindow(DateOnly.FromDateTime(r.TimestampUtc.ToLocalTime().Date), todayLocal, window))
            .ToList();

        var rawModelLookup = BuildRawModelLookup(windowSampleRecords);
        var pricing = ResolvePricingService();

        bool isAll = string.Equals(_selectedHarnessId, "all", StringComparison.OrdinalIgnoreCase);
        List<LeaderboardEntry> filteredModels;
        long inTok, cacheTok, outTok, mainTok, allInTok;
        int reqs;
        decimal cost;
        bool hasEstimatedCost;
        DataProvenance prov;
        IReadOnlyList<DailyUsagePoint> dailySeries;
        List<ProviderSummary> displayedCards;

        if (isAll)
        {
            filteredModels = agg.TopModels
                .Where(m => !IsLocalModelEntry(m) && !optedOut.Contains(NormalizeHarnessId(m.HarnessId)))
                .ToList();

            inTok = agg.CloudTotals.UncachedInputTokens;
            cacheTok = agg.CloudTotals.CacheReadTokens;
            outTok = agg.CloudTotals.OutputTokens;
            mainTok = inTok + outTok;
            allInTok = inTok + cacheTok + outTok;
            reqs = agg.CloudTotals.RequestCount;
            cost = agg.CloudTotals.EffectiveCostUsd;
            hasEstimatedCost = agg.CloudTotals.HasEstimatedCost;
            prov = filteredModels.Count == 0
                ? DataProvenance.Unavailable
                : (filteredModels.All(m => m.Provenance == DataProvenance.Exact) ? DataProvenance.Exact
                    : filteredModels.All(m => m.Provenance == DataProvenance.Estimated) ? DataProvenance.Estimated
                    : DataProvenance.Hybrid);

            dailySeries = agg.DailySeries;
            displayedCards = ResolveAllCloudCards(cloudTools, tabSpecs);
            int harnessCount = Math.Max(0, tabSpecs.Count - 1);
            FilterCaptionText.Text = harnessCount > 0
                ? $"{harnessCount} connected · equiv. API value (plans & keys)"
                : "Equivalent API value across all connected harnesses.";
        }
        else
        {
            string selId = _selectedHarnessId;
            string selDisplay = ModelNormalizer.HarnessDisplayName(selId);
            var harnessRecords = windowSampleRecords
                .Where(r => string.Equals(NormalizeHarnessId(r.EffectiveHarnessId), selId, StringComparison.OrdinalIgnoreCase))
                .ToList();

            var selectedSummary = cloudTools.FirstOrDefault(t =>
                string.Equals(ResolveSummaryHarnessId(t), selId, StringComparison.OrdinalIgnoreCase));

            if (harnessRecords.Count > 0)
            {
                filteredModels = BuildModelsFromRecords(harnessRecords, selId, pricing);
                foreach (var r in harnessRecords)
                {
                    if (!string.IsNullOrWhiteSpace(r.RawModelId) && !rawModelLookup.ContainsKey(r.CanonicalModelName))
                        rawModelLookup[r.CanonicalModelName] = r.RawModelId;
                }
            }
            else
            {
                filteredModels = FilterModelsFallback(agg.TopModels, selId).ToList();
            }

            if (selectedSummary != null && (selectedSummary.Totals.TotalTokens > 0 || selectedSummary.Totals.RequestCount > 0))
            {
                inTok = selectedSummary.Totals.UncachedInputTokens;
                cacheTok = selectedSummary.Totals.CacheReadTokens;
                outTok = selectedSummary.Totals.OutputTokens;
                reqs = selectedSummary.Totals.RequestCount;
                cost = selectedSummary.Totals.EffectiveCostUsd;
                hasEstimatedCost = selectedSummary.Totals.HasEstimatedCost;
                prov = selectedSummary.Provenance;
            }
            else if (harnessRecords.Count > 0)
            {
                inTok = harnessRecords.Sum(r => r.UncachedInputTokens);
                cacheTok = harnessRecords.Sum(r => r.CacheReadTokens);
                outTok = harnessRecords.Sum(r => r.OutputTokens);
                reqs = harnessRecords.Sum(r => r.RequestCount);
                cost = harnessRecords.Sum(r => r.EffectiveCostUsd);
                hasEstimatedCost = harnessRecords.Any(r => r.ExactCostUsd == null && r.TotalTokens > 0);
                prov = UsageAggregator.RollupProvenance(harnessRecords);
            }
            else
            {
                inTok = cacheTok = outTok = 0;
                reqs = 0;
                cost = 0m;
                hasEstimatedCost = false;
                prov = DataProvenance.Unavailable;
            }

            mainTok = inTok + outTok;
            allInTok = inTok + cacheTok + outTok;

            dailySeries = BuildFilteredDailySeries(agg.DailySeries, harnessRecords, selectedSummary, cloudTools);

            var cardSummary = selectedSummary ?? BuildPlaceholderSummary(selId, selDisplay);
            displayedCards = new List<ProviderSummary> { cardSummary };
            FilterCaptionText.Text = !string.IsNullOrWhiteSpace(cardSummary.ProvenanceNote)
                ? $"{selDisplay} — {cardSummary.ProvenanceNote}"
                : $"Showing cloud telemetry filtered strictly to {selDisplay}.";
        }

        KpiCloudTotal.Text = Formatters.FormatCount(allInTok);
        KpiCloudReqs.Text = $"{reqs:N0} req{(reqs == 1 ? "" : "s")} · Main {Formatters.FormatCount(mainTok)} (In+Out)";
        KpiInOut.Text = $"{Formatters.FormatCount(inTok)} / {Formatters.FormatCount(outTok)}";
        double outRatio = mainTok > 0 ? Math.Clamp(outTok * 100.0 / mainTok, 0.0, 100.0) : 0.0;
        KpiOutRatio.Text = $"{outRatio.ToString("0.0", CultureInfo.InvariantCulture)}% output share of main";
        KpiCacheRead.Text = Formatters.FormatCount(cacheTok);
        long totalIn = inTok + cacheTok;
        double cacheHit = totalIn > 0 ? Math.Clamp(cacheTok * 100.0 / totalIn, 0.0, 100.0) : 0.0;
        KpiCacheHitShare.Text = totalIn > 0 ? $"{cacheHit.ToString("0.0", CultureInfo.InvariantCulture)}% of total input cached" : "0.0% cached";

        KpiCloudCost.Text = Formatters.FormatCost(cost, hasEstimatedCost);
        _overallBadge.SetProvenance(prov);

        var (avoidedUsd, avoidedIsExact) = ComputeDelegatedAvoidedCloudUsd(window, agg.EstimatedCloudSavingsUsd);
        if (avoidedUsd > 0m)
        {
            KpiAvoidedCloudSub.Text = $"· Avoided {Formatters.FormatCost(avoidedUsd, !avoidedIsExact)}";
            KpiAvoidedCloudSub.ToolTip = avoidedIsExact
                ? "Equivalent cloud API value avoided by local GPU offload (computed from delegated caller models via ModelPricingService)."
                : "Estimated equivalent cloud API value avoided by local GPU offload.";
        }
        else
        {
            KpiAvoidedCloudSub.Text = "";
            KpiAvoidedCloudSub.ToolTip = null;
        }

        RenderProviderCards(displayedCards);
        string chartTitle = isAll
            ? "DAILY MAIN TOKENS (CLOUD VS. LOCAL)"
            : $"DAILY MAIN TOKENS ({ModelNormalizer.HarnessDisplayName(_selectedHarnessId).ToUpperInvariant()})";
        DailyCloudChart.SetDailyTokenSeries(
            chartTitle,
            dailySeries,
            $"{dailySeries.Count}d trend · hover bars for cache & details");

        RenderModelLeaderboard(filteredModels, Math.Max(1L, allInTok), rawModelLookup, pricing);
        RenderRightLeaderboard(agg, isAll ? null : _selectedHarnessId, windowSampleRecords, displayedCards);

        // Bottom Cloud Efficiency Strip
        KpiCloudAvgTok.Text = reqs > 0 ? Formatters.FormatCount(allInTok / reqs) : "0";
        KpiCloudAvgTokSub.Text = reqs > 0 ? $"Main {Formatters.FormatCount(mainTok / reqs)} (In+Out) per call" : "In + Cache + Out per call";
        decimal costPer1M = allInTok > 0 ? (cost / (allInTok / 1_000_000m)) : 0m;
        KpiCloudCostPer1M.Text = Formatters.FormatCost(costPer1M, hasEstimatedCost);
        var topM = filteredModels.FirstOrDefault();
        KpiTopCloudModel.Text = topM?.DisplayName ?? "—";
        KpiTopCloudModelSub.Text = topM != null
            ? (topM.TotalTokens > 0 ? $"{Formatters.FormatCount(topM.TotalTokens)} all-in · {topM.RequestCount:N0} req" : $"{topM.RequestCount:N0} ops")
            : "No cloud usage in window";

        int cloudProjects = isAll
            ? agg.TopProjects.Count(p => p.PrimaryTool != AiTool.LocalAide)
            : windowSampleRecords
                .Where(r => string.Equals(NormalizeHarnessId(r.EffectiveHarnessId), _selectedHarnessId, StringComparison.OrdinalIgnoreCase))
                .Select(r => string.IsNullOrWhiteSpace(r.ProjectName) ? "Workspace" : r.ProjectName.Trim())
                .Distinct(StringComparer.OrdinalIgnoreCase)
                .Count();
        KpiCloudProjects.Text = cloudProjects.ToString("N0");
    }

    private HashSet<string> GetOptedOutHarnessSet()
    {
        var set = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        try
        {
            var cfgStore = _configStore ?? App.Instance?.OfloConfigStore;
            var list = cfgStore?.Load().OptedOutHarnesses;
            if (list != null)
            {
                foreach (var h in list)
                {
                    string norm = NormalizeHarnessId(h);
                    if (!string.IsNullOrEmpty(norm))
                        set.Add(norm);
                }
            }
        }
        catch { }
        return set;
    }

    private List<(string Id, string Label, bool HasData)> BuildDynamicHarnessTabs(
        List<ProviderSummary> cloudTools,
        CloudDashboardSnapshot snap,
        HashSet<string> optedOut)
    {
        var tabs = new List<(string Id, string Label, bool HasData)>
        {
            ("all", "All Connected Harnesses", true)
        };

        var discovered = new Dictionary<string, bool>(StringComparer.OrdinalIgnoreCase);

        // 1. Connected harnesses from OfloConfig.ConnectedHarnesses
        try
        {
            var cfgStore = _configStore ?? App.Instance?.OfloConfigStore;
            var connected = cfgStore?.Load().ConnectedHarnesses;
            if (connected != null)
            {
                foreach (var rawId in connected)
                {
                    string id = NormalizeHarnessId(rawId);
                    if (string.IsNullOrEmpty(id) || id == "local-aide" || optedOut.Contains(id)) continue;
                    if (!discovered.ContainsKey(id))
                        discovered[id] = false;
                }
            }
        }
        catch { }

        // 2. Observed cloud harnesses from WindowAggregate.ToolSummaries
        foreach (var summary in cloudTools)
        {
            string id = ResolveSummaryHarnessId(summary);
            if (string.IsNullOrEmpty(id) || id == "local-aide" || optedOut.Contains(id)) continue;
            bool hasData = summary.IsAvailable || summary.Totals.TotalTokens > 0 || summary.Totals.RequestCount > 0;
            if (!hasData) continue;
            discovered[id] = true;
        }

        // 3. Observed cloud harnesses from FilteredRecordsSample
        foreach (var rec in snap.FilteredRecordsSample)
        {
            if (rec.IsLocal) continue;
            string id = NormalizeHarnessId(rec.EffectiveHarnessId);
            if (string.IsNullOrEmpty(id) || id == "local-aide" || optedOut.Contains(id)) continue;
            discovered[id] = true;
        }

        // Order deterministically by canonical 14-harness order, then alphabetically
        var orderedIds = discovered.Keys
            .OrderBy(id =>
            {
                int idx = Array.FindIndex(CanonicalHarnessOrder, c => string.Equals(c, id, StringComparison.OrdinalIgnoreCase));
                return idx >= 0 ? idx : 1000;
            })
            .ThenBy(id => id, StringComparer.OrdinalIgnoreCase)
            .ToList();

        foreach (string id in orderedIds)
        {
            tabs.Add((id, ModelNormalizer.HarnessDisplayName(id), discovered[id]));
        }

        return tabs;
    }

    private void RebuildHarnessTabs(List<(string Id, string Label, bool HasData)> tabs, bool force)
    {
        string fp = _selectedHarnessId + "|" + string.Join(";", tabs.Select(t => $"{t.Id}:{t.Label}:{t.HasData}"));
        if (!force && fp == _lastTabsFingerprint && HarnessTabStrip.Children.Count == tabs.Count)
            return;
        _lastTabsFingerprint = fp;

        HarnessTabStrip.Children.Clear();
        var invertBg = TryFindBrush("TerminalInvertBg", Brushes.White);
        var invertFg = TryFindBrush("TerminalInvertFg", Brushes.Black);
        var borderActive = TryFindBrush("BorderActive", Brushes.White);
        var textPrimary = TryFindBrush("TextPrimary", Brushes.White);
        var textSecondary = TryFindBrush("TextSecondary", Brushes.Gray);
        var textTertiary = TryFindBrush("TextTertiary", Brushes.DimGray);
        var cloudAccent = TryFindBrush("SignalCloud", Brushes.DeepSkyBlue);
        var monoFont = TryFindResource("MonoFontFamily") as FontFamily ?? new FontFamily("Cascadia Mono, Consolas");

        foreach (var (id, label, hasData) in tabs)
        {
            bool selected = string.Equals(id, _selectedHarnessId, StringComparison.OrdinalIgnoreCase);
            string capturedId = id;

            var contentStack = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
            if (!string.Equals(id, "all", StringComparison.OrdinalIgnoreCase))
            {
                contentStack.Children.Add(new Rectangle
                {
                    Width = 5,
                    Height = 5,
                    Fill = selected ? invertFg : (hasData ? cloudAccent : textTertiary),
                    Margin = new Thickness(0, 0, 5, 0),
                    VerticalAlignment = VerticalAlignment.Center
                });
            }
            contentStack.Children.Add(new TextBlock
            {
                Text = label,
                FontFamily = monoFont,
                FontSize = 11.5,
                FontWeight = selected ? FontWeights.Bold : FontWeights.Medium,
                Foreground = selected ? invertFg : (hasData ? textPrimary : textSecondary),
                VerticalAlignment = VerticalAlignment.Center
            });

            var btn = new Button
            {
                Content = contentStack,
                Background = selected ? invertBg : Brushes.Transparent,
                BorderBrush = selected ? borderActive : Brushes.Transparent,
                BorderThickness = new Thickness(1),
                Padding = new Thickness(10, 4, 10, 4),
                MinHeight = 26,
                Margin = new Thickness(0, 0, 2, 0),
                Cursor = Cursors.Hand,
                ToolTip = string.Equals(id, "all", StringComparison.OrdinalIgnoreCase)
                    ? "Show aggregated usage & equivalent API value across all connected harnesses"
                    : (hasData ? $"Filter telemetry to {label}" : $"{label} (connected — no cloud tokens in selected window)")
            };
            btn.SetResourceReference(Control.FocusVisualStyleProperty, "AppleFocusVisual");

            var tpl = new ControlTemplate(typeof(Button));
            var bd = new FrameworkElementFactory(typeof(Border));
            bd.SetValue(Border.BackgroundProperty, new TemplateBindingExtension(Control.BackgroundProperty));
            bd.SetValue(Border.BorderBrushProperty, new TemplateBindingExtension(Control.BorderBrushProperty));
            bd.SetValue(Border.BorderThicknessProperty, new TemplateBindingExtension(Control.BorderThicknessProperty));
            bd.SetValue(Border.PaddingProperty, new TemplateBindingExtension(Control.PaddingProperty));
            bd.SetValue(Border.CornerRadiusProperty, new CornerRadius(0));
            var cp = new FrameworkElementFactory(typeof(ContentPresenter));
            cp.SetValue(HorizontalAlignmentProperty, HorizontalAlignment.Center);
            cp.SetValue(VerticalAlignmentProperty, VerticalAlignment.Center);
            bd.AppendChild(cp);
            tpl.VisualTree = bd;
            btn.Template = tpl;

            btn.Click += (_, _) =>
            {
                if (!string.Equals(_selectedHarnessId, capturedId, StringComparison.OrdinalIgnoreCase))
                {
                    _selectedHarnessId = capturedId;
                    _lastTabsFingerprint = "";
                    Render(_lastSnap, _lastWindow);
                }
            };

            HarnessTabStrip.Children.Add(btn);
        }
    }

    private static List<ProviderSummary> ResolveAllCloudCards(
        List<ProviderSummary> cloudTools,
        List<(string Id, string Label, bool HasData)> tabSpecs)
    {
        var active = cloudTools
            .Where(t => t.IsAvailable || t.Totals.TotalTokens > 0 || t.Totals.RequestCount > 0)
            .OrderByDescending(t => t.Totals.MainTokens)
            .ThenByDescending(t => t.Totals.RequestCount)
            .ToList();

        if (active.Count > 0) return active;

        var connected = tabSpecs
            .Where(t => !string.Equals(t.Id, "all", StringComparison.OrdinalIgnoreCase))
            .Take(3)
            .Select(t => cloudTools.FirstOrDefault(s => string.Equals(ResolveSummaryHarnessId(s), t.Id, StringComparison.OrdinalIgnoreCase))
                         ?? BuildPlaceholderSummary(t.Id, t.Label))
            .ToList();

        if (connected.Count > 0) return connected;

        var firstAny = cloudTools.FirstOrDefault();
        return firstAny != null
            ? new List<ProviderSummary> { firstAny }
            : new List<ProviderSummary> { BuildPlaceholderSummary("all", "All Connected Harnesses") };
    }

    private static ProviderSummary BuildPlaceholderSummary(string harnessId, string displayName)
    {
        string note = string.Equals(harnessId, "windsurf", StringComparison.OrdinalIgnoreCase)
            ? "Encrypted Cascade .pb files — cloud tokens unavailable; local offload tracked via Oflo."
            : (string.Equals(harnessId, "all", StringComparison.OrdinalIgnoreCase)
                ? "Connect Claude Code, Codex CLI, Cursor, Antigravity, or any MCP harness in Settings -> HARNESSES."
                : "Connected harness — no cloud token activity recorded in this window.");
        return new ProviderSummary(
            Tool: ModelNormalizer.HarnessIdToAiTool(harnessId),
            DisplayName: displayName,
            Totals: TokenTotals.Empty,
            Provenance: DataProvenance.Unavailable,
            ProvenanceNote: note,
            IsAvailable: false,
            LastActivityUtc: null,
            HarnessId: harnessId);
    }

    private static List<DailyUsagePoint> BuildFilteredDailySeries(
        IReadOnlyList<DailyUsagePoint> baseSeries,
        List<UsageRecord> harnessRecords,
        ProviderSummary? selectedSummary,
        List<ProviderSummary> allCloudTools)
    {
        if (harnessRecords.Count == 0)
        {
            bool soleActiveCloud = selectedSummary != null
                && selectedSummary.Totals.MainTokens > 0
                && allCloudTools.Count(t => t.Totals.MainTokens > 0) == 1;
            if (soleActiveCloud)
            {
                return baseSeries
                    .Select(p => p with { LocalTokens = 0 })
                    .ToList();
            }
            return baseSeries
                .Select(p => new DailyUsagePoint(p.LocalDate, 0, 0, 0, 0, 0, 0m))
                .ToList();
        }

        var byDate = harnessRecords
            .GroupBy(r => DateOnly.FromDateTime(r.TimestampUtc.ToLocalTime().Date))
            .ToDictionary(g => g.Key, g => g.ToList());

        var filtered = new List<DailyUsagePoint>(baseSeries.Count);
        foreach (var pt in baseSeries)
        {
            if (byDate.TryGetValue(pt.LocalDate, out var recs))
            {
                long dIn = recs.Sum(r => r.UncachedInputTokens);
                long dCache = recs.Sum(r => r.CacheReadTokens);
                long dOut = recs.Sum(r => r.OutputTokens);
                decimal dCost = recs.Sum(r => r.EffectiveCostUsd);
                filtered.Add(new DailyUsagePoint(pt.LocalDate, 0, dIn + dOut, dIn, dCache, dOut, dCost));
            }
            else
            {
                filtered.Add(new DailyUsagePoint(pt.LocalDate, 0, 0, 0, 0, 0, 0m));
            }
        }
        return filtered;
    }

    private static List<LeaderboardEntry> BuildModelsFromRecords(
        List<UsageRecord> records,
        string harnessId,
        ModelPricingService pricing)
    {
        long grandAllIn = Math.Max(1L, records.Sum(r => r.TotalTokens));
        string harnessName = ModelNormalizer.HarnessDisplayName(harnessId);

        return records
            .GroupBy(r => $"{r.Family}:{r.CanonicalModelName}", StringComparer.Ordinal)
            .Select(g =>
            {
                var first = g.First();
                long inTok = g.Sum(x => x.UncachedInputTokens);
                long cacheTok = g.Sum(x => x.CacheReadTokens);
                long outTok = g.Sum(x => x.OutputTokens);
                int reqs = g.Sum(x => x.RequestCount);
                decimal cost = g.Sum(x => x.EffectiveCostUsd);
                if (cost <= 0m && (inTok + cacheTok + outTok) > 0)
                {
                    var pr = pricing.Resolve(first.RawModelId);
                    if (pr.Source != PricingSource.Unavailable)
                        cost = ModelPricingService.EstimateCostUsd(pr.Rate, inTok, cacheTok, outTok);
                }
                long allIn = inTok + cacheTok + outTok;
                return new LeaderboardEntry(
                    Key: g.Key,
                    DisplayName: first.CanonicalModelName,
                    Subtitle: $"{harnessName} · {ModelNormalizer.FamilyDisplayName(first.Family)}",
                    Family: first.Family,
                    PrimaryTool: first.Tool,
                    TotalTokens: allIn,
                    InputTokens: inTok,
                    CacheReadTokens: cacheTok,
                    OutputTokens: outTok,
                    RequestCount: reqs,
                    EffectiveCostUsd: cost,
                    SharePct: Math.Clamp(allIn * 100.0 / grandAllIn, 0.0, 100.0),
                    Provenance: UsageAggregator.RollupProvenance(g.ToList()),
                    HarnessId: harnessId);
            })
            .OrderByDescending(e => e.TotalTokens)
            .ThenByDescending(e => e.RequestCount)
            .ToList();
    }

    private static IEnumerable<LeaderboardEntry> FilterModelsFallback(IReadOnlyList<LeaderboardEntry> models, string harnessId)
    {
        string display = ModelNormalizer.HarnessDisplayName(harnessId);
        return models.Where(m =>
        {
            if (IsLocalModelEntry(m)) return false;
            if (!string.IsNullOrWhiteSpace(m.HarnessId))
                return string.Equals(NormalizeHarnessId(m.HarnessId), harnessId, StringComparison.OrdinalIgnoreCase);
            var targetTool = ModelNormalizer.HarnessIdToAiTool(harnessId);
            if (targetTool != AiTool.Antigravity && m.PrimaryTool == targetTool)
                return true;
            if (string.Equals(harnessId, "antigravity", StringComparison.OrdinalIgnoreCase))
                return m.PrimaryTool == AiTool.Antigravity && m.Subtitle.Contains("Antigravity", StringComparison.OrdinalIgnoreCase);
            return m.Subtitle.Contains(display, StringComparison.OrdinalIgnoreCase);
        });
    }

    private void RenderProviderCards(List<ProviderSummary> cards)
    {
        ProviderCardsGrid.Children.Clear();
        if (cards.Count == 0) return;

        ProviderCardsGrid.Columns = Math.Max(1, Math.Min(4, cards.Count));
        for (int i = 0; i < cards.Count; i++)
        {
            var summary = cards[i];
            int col = i % ProviderCardsGrid.Columns;
            bool hasLeft = col > 0;
            bool hasRight = col < ProviderCardsGrid.Columns - 1 && i < cards.Count - 1;
            bool hasTop = i >= ProviderCardsGrid.Columns;

            var card = new Border
            {
                Style = (Style)FindResource("AppleCardStyle"),
                Padding = new Thickness(14, 12, 14, 12),
                Margin = new Thickness(hasLeft ? 5 : 0, hasTop ? 8 : 0, hasRight ? 5 : 0, 0)
            };
            var sp = new StackPanel();
            var top = new DockPanel();
            var badge = new ProvenanceBadge();
            badge.SetProvenance(summary.Provenance, summary.ProvenanceNote);
            DockPanel.SetDock(badge, Dock.Right);
            top.Children.Add(badge);

            string title = !string.IsNullOrWhiteSpace(summary.DisplayName)
                ? summary.DisplayName
                : ModelNormalizer.HarnessDisplayName(summary.HarnessId, summary.Tool);
            top.Children.Add(new TextBlock
            {
                Text = title,
                Style = (Style)FindResource("TypeTitle2"),
                VerticalAlignment = VerticalAlignment.Center,
                TextTrimming = TextTrimming.CharacterEllipsis
            });
            sp.Children.Add(top);

            long allTok = summary.Totals.TotalTokens;
            long mainTok = summary.Totals.MainTokens;
            int reqCount = summary.Totals.RequestCount;
            decimal cost = summary.Totals.EffectiveCostUsd;
            string kpiLine = allTok == 0 && reqCount > 0
                ? $"{reqCount:N0} ops  ·  Metadata only"
                : $"{Formatters.FormatCount(allTok)} all-in  ·  {Formatters.FormatCount(mainTok)} main  ·  {Formatters.FormatCost(cost, summary.Totals.HasEstimatedCost)}";
            sp.Children.Add(new TextBlock
            {
                Text = kpiLine,
                Style = (Style)FindResource("TypeKpiValue"),
                Margin = new Thickness(0, 6, 0, 2),
                TextTrimming = TextTrimming.CharacterEllipsis
            });
            sp.Children.Add(new TextBlock
            {
                Text = string.IsNullOrWhiteSpace(summary.ProvenanceNote) ? "No data detected" : summary.ProvenanceNote,
                Style = (Style)FindResource("TypeCallout"),
                TextTrimming = TextTrimming.CharacterEllipsis
            });
            card.Child = sp;
            ProviderCardsGrid.Children.Add(card);
        }
    }

    private void RenderModelLeaderboard(
        List<LeaderboardEntry> models,
        long totalWindowTokens,
        Dictionary<string, string> rawModelLookup,
        ModelPricingService pricing)
    {
        ModelsLeaderboardPanel.Children.Clear();
        if (models.Count == 0)
        {
            ModelsLeaderboardPanel.Children.Add(new TextBlock
            {
                Text = "No cloud model usage matches this harness filter in the selected window.",
                Style = (Style)FindResource("TypeCallout")
            });
            return;
        }

        foreach (var m in models.Take(12))
        {
            var row = new Grid { Margin = new Thickness(0, 0, 0, 9) };
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto, MinWidth = 116 });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto, MinWidth = 68 });

            var left = new StackPanel();
            left.Children.Add(new TextBlock
            {
                Text = m.DisplayName,
                Style = (Style)FindResource("TypeBody"),
                FontWeight = FontWeights.SemiBold,
                TextTrimming = TextTrimming.CharacterEllipsis
            });
            left.Children.Add(new TextBlock
            {
                Text = $"{m.Subtitle} · {m.RequestCount:N0} req · In {Formatters.FormatCount(m.InputTokens)} · Cache {Formatters.FormatCount(m.CacheReadTokens)} · Out {Formatters.FormatCount(m.OutputTokens)}",
                Style = (Style)FindResource("TypeCaption"),
                TextTrimming = TextTrimming.CharacterEllipsis
            });
            Grid.SetColumn(left, 0);

            string rawId = rawModelLookup.TryGetValue(m.DisplayName, out var foundRaw) ? foundRaw : m.DisplayName;
            var pr = pricing.Resolve(rawId);
            var badge = BuildPricingProvenanceBadge(pr, m.Provenance);
            badge.Margin = new Thickness(8, 0, 12, 0);
            Grid.SetColumn(badge, 1);

            long displayedTokens = m.TotalTokens > 0 ? m.TotalTokens : m.MainTokens;
            double pct = totalWindowTokens > 0 ? Math.Clamp(displayedTokens * 100.0 / totalWindowTokens, 0.0, 100.0) : 0.0;
            var tokTb = new TextBlock
            {
                Text = displayedTokens > 0
                    ? $"{Formatters.FormatCount(displayedTokens)} ({pct.ToString("0.0", CultureInfo.InvariantCulture)}%)"
                    : $"{m.RequestCount:N0} ops",
                Style = (Style)FindResource("TypeBody"),
                FontWeight = FontWeights.SemiBold,
                HorizontalAlignment = HorizontalAlignment.Right,
                VerticalAlignment = VerticalAlignment.Center,
                Margin = new Thickness(0, 0, 8, 0)
            };
            Grid.SetColumn(tokTb, 2);

            bool estCost = pr.MatchKind == PricingMatchKind.FamilyLatest || m.Provenance == DataProvenance.Estimated;
            var costTb = new TextBlock
            {
                Text = m.EffectiveCostUsd > 0m ? Formatters.FormatCost(m.EffectiveCostUsd, estCost) : "—",
                Style = (Style)FindResource("TypeCallout"),
                HorizontalAlignment = HorizontalAlignment.Right,
                VerticalAlignment = VerticalAlignment.Center
            };
            Grid.SetColumn(costTb, 3);

            row.Children.Add(left);
            row.Children.Add(badge);
            row.Children.Add(tokTb);
            row.Children.Add(costTb);
            ModelsLeaderboardPanel.Children.Add(row);
        }
    }

    private Border BuildPricingProvenanceBadge(PricingResolution pr, DataProvenance dataProv)
    {
        string label;
        string fgKey;
        string bgKey;
        string tip;

        if (dataProv == DataProvenance.Unavailable || pr.Source == PricingSource.Unavailable || pr.MatchKind == PricingMatchKind.Unavailable)
        {
            label = "UNAVAILABLE";
            fgKey = "TextTertiary";
            bgKey = "SurfaceControl";
            tip = "Model rate or token telemetry unavailable — never fabricated.";
        }
        else if (pr.MatchKind == PricingMatchKind.FamilyLatest)
        {
            label = "FAMILY";
            fgKey = "SignalWarning";
            bgKey = "TintWarningBg";
            tip = $"Family-tier pricing matched via {pr.MatchedModel} ({pr.Source}).";
        }
        else
        {
            label = "EXACT";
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
            Background = TryFindBrush(bgKey, Brushes.Transparent),
            BorderBrush = TryFindBrush("BorderHairline", Brushes.DimGray)
        };
        border.Child = new TextBlock
        {
            Text = label,
            FontFamily = TryFindResource("MonoFontFamily") as FontFamily ?? new FontFamily("Cascadia Mono, Consolas"),
            FontSize = 9.5,
            FontWeight = FontWeights.Bold,
            Foreground = TryFindBrush(fgKey, Brushes.Gray)
        };
        return border;
    }

    private void RenderRightLeaderboard(
        WindowAggregate agg,
        string? selectedHarnessId,
        List<UsageRecord> windowSampleRecords,
        List<ProviderSummary> displayedCards)
    {
        RightLeaderboardPanel.Children.Clear();
        List<LeaderboardEntry> items;

        if (string.IsNullOrWhiteSpace(selectedHarnessId))
        {
            var optedOut = GetOptedOutHarnessSet();
            items = (_showProjectsInsteadOfTools ? agg.TopProjects : agg.TopTools)
                .Where(e => _showProjectsInsteadOfTools || (!IsLocalEntry(e) && !optedOut.Contains(NormalizeHarnessId(e.HarnessId))))
                .Take(14)
                .ToList();
        }
        else if (_showProjectsInsteadOfTools)
        {
            var recs = windowSampleRecords
                .Where(r => string.Equals(NormalizeHarnessId(r.EffectiveHarnessId), selectedHarnessId, StringComparison.OrdinalIgnoreCase))
                .ToList();
            if (recs.Count > 0)
            {
                long totalMain = Math.Max(1L, recs.Sum(r => r.MainTokens));
                items = recs
                    .GroupBy(r => string.IsNullOrWhiteSpace(r.ProjectName) ? "Workspace" : r.ProjectName.Trim(), StringComparer.OrdinalIgnoreCase)
                    .Select(g =>
                    {
                        long inT = g.Sum(x => x.UncachedInputTokens);
                        long cacheT = g.Sum(x => x.CacheReadTokens);
                        long outT = g.Sum(x => x.OutputTokens);
                        int reqs = g.Sum(x => x.RequestCount);
                        long main = inT + outT;
                        return new LeaderboardEntry(
                            Key: g.Key,
                            DisplayName: g.Key,
                            Subtitle: $"{ModelNormalizer.HarnessDisplayName(selectedHarnessId)} · {reqs:N0} req",
                            Family: g.First().Family,
                            PrimaryTool: g.First().Tool,
                            TotalTokens: inT + cacheT + outT,
                            InputTokens: inT,
                            CacheReadTokens: cacheT,
                            OutputTokens: outT,
                            RequestCount: reqs,
                            EffectiveCostUsd: g.Sum(x => x.EffectiveCostUsd),
                            SharePct: Math.Clamp(main * 100.0 / totalMain, 0.0, 100.0),
                            Provenance: UsageAggregator.RollupProvenance(g.ToList()),
                            HarnessId: selectedHarnessId);
                    })
                    .OrderByDescending(x => x.MainTokens)
                    .ThenByDescending(x => x.RequestCount)
                    .Take(10)
                    .ToList();
            }
            else
            {
                items = FilterModelsFallback(agg.TopProjects, selectedHarnessId).Take(10).ToList();
            }
        }
        else
        {
            items = agg.TopTools
                .Where(e => !IsLocalEntry(e) && string.Equals(NormalizeHarnessId(!string.IsNullOrWhiteSpace(e.HarnessId) ? e.HarnessId : e.Key), selectedHarnessId, StringComparison.OrdinalIgnoreCase))
                .ToList();
            if (items.Count == 0 && displayedCards.Count > 0)
            {
                var c = displayedCards[0];
                items.Add(new LeaderboardEntry(
                    Key: c.HarnessId,
                    DisplayName: c.DisplayName,
                    Subtitle: c.ProvenanceNote,
                    Family: ModelFamily.Other,
                    PrimaryTool: c.Tool,
                    TotalTokens: c.Totals.TotalTokens,
                    InputTokens: c.Totals.UncachedInputTokens,
                    CacheReadTokens: c.Totals.CacheReadTokens,
                    OutputTokens: c.Totals.OutputTokens,
                    RequestCount: c.Totals.RequestCount,
                    EffectiveCostUsd: c.Totals.EffectiveCostUsd,
                    SharePct: c.Totals.MainTokens > 0 ? 100.0 : 0.0,
                    Provenance: c.Provenance,
                    HarnessId: c.HarnessId));
            }
        }

        if (items.Count == 0)
        {
            RightLeaderboardPanel.Children.Add(new TextBlock { Text = "No entries in this window.", Style = (Style)FindResource("TypeCallout") });
            return;
        }

        long maxTok = Math.Max(1L, items.Max(x => x.MainTokens));
        foreach (var item in items)
        {
            var sp = new StackPanel { Margin = new Thickness(0, 0, 0, 9) };
            var dp = new DockPanel();
            var right = new TextBlock
            {
                Text = item.MainTokens > 0
                    ? $"{Formatters.FormatCount(item.MainTokens)} · {Math.Clamp(item.SharePct, 0.0, 100.0).ToString("0.0", CultureInfo.InvariantCulture)}%"
                    : $"{item.RequestCount:N0} ops",
                Style = (Style)FindResource("TypeBody"),
                FontWeight = FontWeights.SemiBold
            };
            DockPanel.SetDock(right, Dock.Right);
            dp.Children.Add(right);
            dp.Children.Add(new TextBlock { Text = item.DisplayName, Style = (Style)FindResource("TypeBody"), TextTrimming = TextTrimming.CharacterEllipsis });
            sp.Children.Add(dp);

            var track = new Border
            {
                Height = 5,
                CornerRadius = new CornerRadius(0),
                Background = (Brush)FindResource("SurfaceControl"),
                Margin = new Thickness(0, 4, 0, 0),
                ClipToBounds = true
            };
            double ratio = maxTok > 0 ? Math.Clamp((double)item.MainTokens / maxTok, 0.0, 1.0) : 0.0;
            track.Child = new Border
            {
                Height = 5,
                CornerRadius = new CornerRadius(0),
                HorizontalAlignment = HorizontalAlignment.Left,
                Background = (Brush)FindResource("AccentPrimary"),
                Width = Math.Max(8, 220.0 * ratio)
            };
            sp.Children.Add(track);
            RightLeaderboardPanel.Children.Add(sp);
        }
    }

    private (decimal Usd, bool IsExact) ComputeDelegatedAvoidedCloudUsd(TimeWindow window, decimal fallbackUsd)
    {
        try
        {
            string stateDir = (_configStore ?? App.Instance?.OfloConfigStore)?.StateDir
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

    private static Dictionary<string, string> BuildRawModelLookup(IEnumerable<UsageRecord> records)
    {
        var map = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (var r in records)
        {
            if (string.IsNullOrWhiteSpace(r.CanonicalModelName) || string.IsNullOrWhiteSpace(r.RawModelId))
                continue;
            if (!map.ContainsKey(r.CanonicalModelName))
                map[r.CanonicalModelName] = r.RawModelId;
        }
        return map;
    }

    private static bool IsLocalSummary(ProviderSummary s)
        => s.Tool == AiTool.LocalAide || string.Equals(NormalizeHarnessId(s.HarnessId), "local-aide", StringComparison.OrdinalIgnoreCase);

    private static bool IsLocalModelEntry(LeaderboardEntry m)
        => m.Family == ModelFamily.QwenLocal || m.PrimaryTool == AiTool.LocalAide || string.Equals(NormalizeHarnessId(m.HarnessId), "local-aide", StringComparison.OrdinalIgnoreCase);

    private static bool IsLocalEntry(LeaderboardEntry e)
        => e.PrimaryTool == AiTool.LocalAide || string.Equals(NormalizeHarnessId(!string.IsNullOrWhiteSpace(e.HarnessId) ? e.HarnessId : e.Key), "local-aide", StringComparison.OrdinalIgnoreCase);

    private static string ResolveSummaryHarnessId(ProviderSummary s)
    {
        if (!string.IsNullOrWhiteSpace(s.HarnessId))
            return NormalizeHarnessId(s.HarnessId);
        return NormalizeHarnessId(ModelNormalizer.AiToolToHarnessId(s.Tool));
    }

    private static string NormalizeHarnessId(string? raw)
    {
        string s = (raw ?? "").Trim().ToLowerInvariant();
        return s == "claude-code" ? "claude" : s;
    }

    private Brush TryFindBrush(string key, Brush fallback)
    {
        try
        {
            if (TryFindResource(key) is Brush b) return b;
        }
        catch { }
        return fallback;
    }
}
