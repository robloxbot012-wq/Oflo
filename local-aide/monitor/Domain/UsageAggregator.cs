using System;
using System.Collections.Generic;
using System.Linq;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Domain;

public static class UsageAggregator
{
    public static CloudDashboardSnapshot Aggregate(
        IEnumerable<UsageRecord> rawRecords,
        AppSettings settings,
        DateTimeOffset nowUtc,
        IReadOnlyList<string>? warnings = null,
        long scanDurationMs = 0)
    {
        var deduped = DeduplicateAndSuppressCursorOverrides(rawRecords);
        var localNow = nowUtc.ToLocalTime();
        var today = DateOnly.FromDateTime(localNow.Date);

        var byWindow = new Dictionary<TimeWindow, WindowAggregate>();
        foreach (TimeWindow window in Enum.GetValues(typeof(TimeWindow)))
        {
            byWindow[window] = BuildWindowAggregate(deduped, window, today, settings);
        }

        return new CloudDashboardSnapshot(
            GeneratedUtc: nowUtc,
            ByWindow: byWindow,
            FilteredRecordsSample: deduped.OrderByDescending(r => r.TimestampUtc).Take(200).ToList(),
            Warnings: warnings ?? Array.Empty<string>(),
            LastScanDurationMs: scanDurationMs);
    }

    public static List<UsageRecord> DeduplicateAndSuppressCursorOverrides(IEnumerable<UsageRecord> rawRecords)
    {
        var seen = new HashSet<string>(StringComparer.Ordinal);
        var list = new List<UsageRecord>();

        foreach (var r in rawRecords)
        {
            if (!string.IsNullOrEmpty(r.SourceId) && !seen.Add(r.SourceId))
                continue;
            list.Add(r);
        }

        return list;
    }

    public static bool IsInWindow(DateOnly recordLocalDate, DateOnly todayLocal, TimeWindow window) => window switch
    {
        TimeWindow.Today => recordLocalDate == todayLocal,
        TimeWindow.Days7 => recordLocalDate >= todayLocal.AddDays(-6) && recordLocalDate <= todayLocal,
        TimeWindow.Days30 => recordLocalDate >= todayLocal.AddDays(-29) && recordLocalDate <= todayLocal,
        TimeWindow.AllTime => true,
        _ => true
    };

    private static WindowAggregate BuildWindowAggregate(
        List<UsageRecord> allRecords,
        TimeWindow window,
        DateOnly todayLocal,
        AppSettings settings)
    {
        var inWindow = allRecords
            .Where(r => IsInWindow(DateOnly.FromDateTime(r.TimestampUtc.ToLocalTime().Date), todayLocal, window))
            .ToList();

        long locIn = 0, locCache = 0, locOut = 0;
        int locReq = 0;

        long cldIn = 0, cldCache = 0, cldOut = 0;
        int cldReq = 0;
        decimal cldCost = 0m;
        bool cldHasEstimatedCost = false;

        var hourly24 = new long[24];
        var activeDates = new HashSet<DateOnly>();

        var byHarness = new Dictionary<string, List<UsageRecord>>(StringComparer.OrdinalIgnoreCase);
        var byModel = new Dictionary<string, List<UsageRecord>>(StringComparer.Ordinal);
        var byProject = new Dictionary<string, List<UsageRecord>>(StringComparer.OrdinalIgnoreCase);
        var byDate = new Dictionary<DateOnly, List<UsageRecord>>();

        foreach (var r in inWindow)
        {
            var localDt = r.TimestampUtc.ToLocalTime();
            var localDate = DateOnly.FromDateTime(localDt.Date);
            activeDates.Add(localDate);
            hourly24[localDt.Hour] += r.TotalTokens;

            if (r.IsLocal)
            {
                locIn += r.UncachedInputTokens;
                locCache += r.CacheReadTokens;
                locOut += r.OutputTokens;
                locReq += r.RequestCount;
            }
            else
            {
                cldIn += r.UncachedInputTokens;
                cldCache += r.CacheReadTokens;
                cldOut += r.OutputTokens;
                cldReq += r.RequestCount;
                cldCost += r.EffectiveCostUsd;
                if (r.ExactCostUsd == null && r.TotalTokens > 0)
                    cldHasEstimatedCost = true;
            }

            AddToGroup(byHarness, r.EffectiveHarnessId, r);

            string modelKey = $"{r.Family}:{r.CanonicalModelName}";
            AddToGroup(byModel, modelKey, r);

            string projKey = string.IsNullOrWhiteSpace(r.ProjectName) ? "Workspace" : r.ProjectName.Trim();
            AddToGroup(byProject, projKey, r);

            AddToGroup(byDate, localDate, r);
        }

        var localTotals = new TokenTotals(locIn, locCache, locOut, locReq, 0m, false);
        var cloudTotals = new TokenTotals(cldIn, cldCache, cldOut, cldReq, cldCost, cldHasEstimatedCost);
        decimal avoidedUsd = PricingTable.ComputeLocalAvoidedCloudCostUsd(
            locIn, locCache, locOut,
            settings.LocalSavingsInputRatePer1M,
            settings.LocalSavingsOutputRatePer1M);

        var toolSummaries = new List<ProviderSummary>();
        var emittedHarnesses = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        // Emit baseline tool rows first (mapping each AiTool to its canonical HarnessId)
        foreach (AiTool tool in Enum.GetValues(typeof(AiTool)))
        {
            string harnessId = ModelNormalizer.AiToolToHarnessId(tool);
            emittedHarnesses.Add(harnessId);
            byHarness.TryGetValue(harnessId, out var recs);
            var totals = SumTotals(recs);
            var prov = RollupProvenance(recs);
            DateTimeOffset? lastAct = recs is { Count: > 0 } ? recs.Max(x => x.TimestampUtc) : null;
            string note = BuildProvenanceNote(tool, recs, prov);
            toolSummaries.Add(new ProviderSummary(
                tool,
                ModelNormalizer.ToolDisplayName(tool),
                totals,
                prov,
                note,
                recs is { Count: > 0 },
                lastAct,
                harnessId));
        }

        // Dynamically append all additional open harnesses (Claude Code, Codex, VS Code, Cline, Roo, Kilo, OpenCode, Continue, Aider, Zed, Windsurf, etc.)
        foreach (var kv in byHarness.OrderBy(k => k.Key, StringComparer.OrdinalIgnoreCase))
        {
            if (!emittedHarnesses.Add(kv.Key)) continue;
            var recs = kv.Value;
            var totals = SumTotals(recs);
            var prov = RollupProvenance(recs);
            DateTimeOffset? lastAct = recs.Count > 0 ? recs.Max(x => x.TimestampUtc) : null;
            string displayName = ModelNormalizer.HarnessDisplayName(kv.Key);
            string note = prov switch
            {
                DataProvenance.Exact => $"{displayName} exact telemetry ({recs.Count} events)",
                DataProvenance.Estimated => $"{displayName} estimated usage ({recs.Count} events)",
                DataProvenance.Hybrid => $"{displayName} hybrid telemetry ({recs.Count} events)",
                _ => $"{displayName} metadata"
            };
            toolSummaries.Add(new ProviderSummary(
                recs[0].Tool,
                displayName,
                totals,
                prov,
                note,
                recs.Count > 0,
                lastAct,
                kv.Key));
        }

        long grandMain = localTotals.MainTokens + cloudTotals.MainTokens;
        long grandAllIn = localTotals.TotalTokens + cloudTotals.TotalTokens;

        var topModels = byModel
            .Select(kv =>
            {
                var t = SumTotals(kv.Value);
                var first = kv.Value[0];
                var primaryTool = kv.Value
                    .GroupBy(x => x.Tool)
                    .OrderByDescending(g => g.Sum(x => x.TotalTokens))
                    .ThenByDescending(g => g.Sum(x => x.RequestCount))
                    .First().Key;
                var primaryHarnessId = kv.Value
                    .GroupBy(x => x.EffectiveHarnessId, StringComparer.OrdinalIgnoreCase)
                    .OrderByDescending(g => g.Sum(x => x.TotalTokens))
                    .ThenByDescending(g => g.Sum(x => x.RequestCount))
                    .First().Key;
                double share = grandAllIn > 0
                    ? Math.Clamp((t.TotalTokens * 100.0) / grandAllIn, 0.0, 100.0)
                    : (grandMain > 0 ? Math.Clamp((t.MainTokens * 100.0) / grandMain, 0.0, 100.0) : 0.0);
                return new LeaderboardEntry(
                    Key: kv.Key,
                    DisplayName: first.CanonicalModelName,
                    Subtitle: $"{ModelNormalizer.HarnessDisplayName(primaryHarnessId, primaryTool)} · {ModelNormalizer.FamilyDisplayName(first.Family)}",
                    Family: first.Family,
                    PrimaryTool: primaryTool,
                    TotalTokens: t.TotalTokens,
                    InputTokens: t.UncachedInputTokens,
                    CacheReadTokens: t.CacheReadTokens,
                    OutputTokens: t.OutputTokens,
                    RequestCount: t.RequestCount,
                    EffectiveCostUsd: t.EffectiveCostUsd,
                    SharePct: share,
                    Provenance: RollupProvenance(kv.Value),
                    HarnessId: primaryHarnessId);
            })
            .OrderByDescending(e => e.TotalTokens)
            .ThenByDescending(e => e.RequestCount)
            .ToList();

        var topTools = toolSummaries
            .Where(s => s.Totals.MainTokens > 0 || s.Totals.RequestCount > 0)
            .Select(s => new LeaderboardEntry(
                Key: !string.IsNullOrWhiteSpace(s.HarnessId) ? s.HarnessId : s.Tool.ToString(),
                DisplayName: s.DisplayName,
                Subtitle: s.ProvenanceNote,
                Family: ModelFamily.Other,
                PrimaryTool: s.Tool,
                TotalTokens: s.Totals.TotalTokens,
                InputTokens: s.Totals.UncachedInputTokens,
                CacheReadTokens: s.Totals.CacheReadTokens,
                OutputTokens: s.Totals.OutputTokens,
                RequestCount: s.Totals.RequestCount,
                EffectiveCostUsd: s.Totals.EffectiveCostUsd,
                SharePct: grandMain > 0 ? Math.Clamp((s.Totals.MainTokens * 100.0) / grandMain, 0.0, 100.0) : 0.0,
                Provenance: s.Provenance,
                HarnessId: s.HarnessId))
            .OrderByDescending(e => e.MainTokens)
            .ThenByDescending(e => e.RequestCount)
            .ToList();

        var topProjects = byProject
            .Select(kv =>
            {
                var t = SumTotals(kv.Value);
                var primaryTool = kv.Value
                    .GroupBy(x => x.Tool)
                    .OrderByDescending(g => g.Sum(x => x.MainTokens))
                    .ThenByDescending(g => g.Sum(x => x.RequestCount))
                    .First().Key;
                var primaryFamily = kv.Value
                    .GroupBy(x => x.Family)
                    .OrderByDescending(g => g.Sum(x => x.MainTokens))
                    .ThenByDescending(g => g.Sum(x => x.RequestCount))
                    .First().Key;
                var primaryHarnessId = kv.Value
                    .GroupBy(x => x.EffectiveHarnessId, StringComparer.OrdinalIgnoreCase)
                    .OrderByDescending(g => g.Sum(x => x.MainTokens))
                    .ThenByDescending(g => g.Sum(x => x.RequestCount))
                    .First().Key;
                return new LeaderboardEntry(
                    Key: kv.Key,
                    DisplayName: kv.Key,
                    Subtitle: $"{ModelNormalizer.HarnessDisplayName(primaryHarnessId, primaryTool)} · {t.RequestCount} req",
                    Family: primaryFamily,
                    PrimaryTool: primaryTool,
                    TotalTokens: t.TotalTokens,
                    InputTokens: t.UncachedInputTokens,
                    CacheReadTokens: t.CacheReadTokens,
                    OutputTokens: t.OutputTokens,
                    RequestCount: t.RequestCount,
                    EffectiveCostUsd: t.EffectiveCostUsd,
                    SharePct: grandMain > 0 ? Math.Clamp((t.MainTokens * 100.0) / grandMain, 0.0, 100.0) : 0.0,
                    Provenance: RollupProvenance(kv.Value),
                    HarnessId: primaryHarnessId);
            })
            .OrderByDescending(e => e.MainTokens)
            .ThenByDescending(e => e.RequestCount)
            .Take(20)
            .ToList();

        int seriesDays;
        if (window == TimeWindow.Today) seriesDays = 1;
        else if (window == TimeWindow.Days7) seriesDays = 7;
        else if (window == TimeWindow.Days30) seriesDays = 30;
        else
        {
            if (activeDates.Count > 0)
            {
                var earliest = activeDates.Min();
                int span = (todayLocal.DayNumber - earliest.DayNumber) + 1;
                seriesDays = Math.Clamp(span, 7, 90);
            }
            else
            {
                seriesDays = 30;
            }
        }
        var dailySeries = new List<DailyUsagePoint>(seriesDays);
        for (int i = seriesDays - 1; i >= 0; i--)
        {
            var d = todayLocal.AddDays(-i);
            byDate.TryGetValue(d, out var dayRecs);
            long dLoc = 0, dCld = 0, dIn = 0, dCache = 0, dOut = 0;
            decimal dCost = 0m;
            if (dayRecs != null)
            {
                foreach (var r in dayRecs)
                {
                    if (r.IsLocal) dLoc += r.MainTokens;
                    else
                    {
                        dCld += r.MainTokens;
                        dCost += r.EffectiveCostUsd;
                    }
                    dIn += r.UncachedInputTokens;
                    dCache += r.CacheReadTokens;
                    dOut += r.OutputTokens;
                }
            }
            dailySeries.Add(new DailyUsagePoint(d, dLoc, dCld, dIn, dCache, dOut, dCost));
        }

        int peakHour = 0;
        long peakVal = -1;
        for (int h = 0; h < 24; h++)
        {
            if (hourly24[h] > peakVal)
            {
                peakVal = hourly24[h];
                peakHour = h;
            }
        }

        var (peakSeries, peakTitle, peakSummary) = BuildAdaptivePeakSeries(window, todayLocal, inWindow);

        var (curStreak, bestStreak) = ComputeStreaks(
            allRecords.Select(r => DateOnly.FromDateTime(r.TimestampUtc.ToLocalTime().Date)),
            todayLocal);

        var cloudSummaries = toolSummaries.Where(s => s.Tool != AiTool.LocalAide && s.IsAvailable).ToList();
        var overallCloudProv = RollupProvenances(cloudSummaries.Select(s => s.Provenance));

        return new WindowAggregate(
            Window: window,
            LocalTotals: localTotals,
            CloudTotals: cloudTotals,
            EstimatedCloudSavingsUsd: avoidedUsd,
            ToolSummaries: toolSummaries,
            TopModels: topModels,
            TopTools: topTools,
            TopProjects: topProjects,
            DailySeries: dailySeries,
            HourlyActivity24: hourly24,
            PeakHourLocal: peakHour,
            CurrentStreakDays: curStreak,
            LongestStreakDays: bestStreak,
            OverallCloudProvenance: overallCloudProv,
            PeakSeries: peakSeries,
            PeakTitle: peakTitle,
            PeakSummary: peakSummary);
    }

    private static (IReadOnlyList<PeakBucket> Series, string Title, string Summary) BuildAdaptivePeakSeries(
        TimeWindow window,
        DateOnly todayLocal,
        List<UsageRecord> inWindow)
    {
        var buckets = new List<PeakBucket>();
        string title;

        if (window == TimeWindow.Today)
        {
            title = "PEAK HOURS (TODAY)";
            var mainByHr = new long[24];
            var cacheByHr = new long[24];
            var reqByHr = new int[24];
            foreach (var r in inWindow)
            {
                int h = r.TimestampUtc.ToLocalTime().Hour;
                mainByHr[h] += r.MainTokens;
                cacheByHr[h] += r.CacheReadTokens;
                reqByHr[h] += r.RequestCount;
            }
            for (int h = 0; h < 24; h++)
            {
                buckets.Add(new PeakBucket($"{h:00}h", $"{h:00}:00–{h:00}:59", mainByHr[h], cacheByHr[h], reqByHr[h]));
            }
        }
        else if (window == TimeWindow.Days7)
        {
            title = "PEAK DAY (7D)";
            for (int i = 6; i >= 0; i--)
            {
                var d = todayLocal.AddDays(-i);
                long m = 0, c = 0;
                int req = 0;
                foreach (var r in inWindow)
                {
                    if (DateOnly.FromDateTime(r.TimestampUtc.ToLocalTime().Date) == d)
                    {
                        m += r.MainTokens;
                        c += r.CacheReadTokens;
                        req += r.RequestCount;
                    }
                }
                buckets.Add(new PeakBucket(d.ToString("ddd"), d.ToString("ddd MMM dd"), m, c, req));
            }
        }
        else if (window == TimeWindow.Days30)
        {
            title = "PEAK WEEK (30D)";
            var start30 = todayLocal.AddDays(-29);
            for (int w = 0; w < 5; w++)
            {
                var ws = start30.AddDays(w * 6);
                var we = w == 4 ? todayLocal : start30.AddDays(w * 6 + 5);
                long m = 0, c = 0;
                int req = 0;
                foreach (var r in inWindow)
                {
                    var d = DateOnly.FromDateTime(r.TimestampUtc.ToLocalTime().Date);
                    if (d >= ws && d <= we)
                    {
                        m += r.MainTokens;
                        c += r.CacheReadTokens;
                        req += r.RequestCount;
                    }
                }
                string shortLbl = $"{ws:MM/dd}";
                string detailLbl = $"{ws:MMM dd}–{we:MMM dd}";
                buckets.Add(new PeakBucket(shortLbl, detailLbl, m, c, req));
            }
        }
        else
        {
            title = "PEAK MONTH (ALL-TIME)";
            var byMonth = new Dictionary<(int Year, int Month), (long Main, long Cache, int Req)>();
            foreach (var r in inWindow)
            {
                var dt = r.TimestampUtc.ToLocalTime();
                var key = (dt.Year, dt.Month);
                if (byMonth.TryGetValue(key, out var prev))
                    byMonth[key] = (prev.Main + r.MainTokens, prev.Cache + r.CacheReadTokens, prev.Req + r.RequestCount);
                else
                    byMonth[key] = (r.MainTokens, r.CacheReadTokens, r.RequestCount);
            }
            if (byMonth.Count == 0)
            {
                var dt = new DateTime(todayLocal.Year, todayLocal.Month, 1);
                buckets.Add(new PeakBucket(dt.ToString("MMM"), dt.ToString("MMM yyyy"), 0, 0, 0));
            }
            else
            {
                foreach (var kv in byMonth.OrderBy(k => k.Key.Year).ThenBy(k => k.Key.Month))
                {
                    var dt = new DateTime(kv.Key.Year, kv.Key.Month, 1);
                    buckets.Add(new PeakBucket(dt.ToString("MMM"), dt.ToString("MMM yyyy"), kv.Value.Main, kv.Value.Cache, kv.Value.Req));
                }
            }
        }

        var peak = buckets.OrderByDescending(b => b.MainTokens).ThenByDescending(b => b.Requests).FirstOrDefault();
        string summary = peak != null && peak.MainTokens > 0
            ? $"Peak: {peak.DetailLabel} ({Formatters.FormatCount(peak.MainTokens)})"
            : "No activity in window";
        return (buckets, title, summary);
    }

    public static (int CurrentStreak, int LongestStreak) ComputeStreaks(IEnumerable<DateOnly> dates, DateOnly todayLocal)
    {
        var sorted = dates.Distinct().OrderBy(d => d).ToList();
        if (sorted.Count == 0) return (0, 0);

        int longest = 1;
        int run = 1;
        for (int i = 1; i < sorted.Count; i++)
        {
            if (sorted[i].DayNumber == sorted[i - 1].DayNumber + 1)
            {
                run++;
                if (run > longest) longest = run;
            }
            else
            {
                run = 1;
            }
        }

        var dateSet = new HashSet<DateOnly>(sorted);
        DateOnly cursor = dateSet.Contains(todayLocal) ? todayLocal : todayLocal.AddDays(-1);
        int current = 0;
        while (dateSet.Contains(cursor))
        {
            current++;
            cursor = cursor.AddDays(-1);
        }

        return (current, longest);
    }

    private static TokenTotals SumTotals(List<UsageRecord>? records)
    {
        if (records == null || records.Count == 0) return TokenTotals.Empty;
        long uIn = 0, cRead = 0, outTok = 0;
        int reqs = 0;
        decimal cost = 0m;
        bool est = false;
        foreach (var r in records)
        {
            uIn += r.UncachedInputTokens;
            cRead += r.CacheReadTokens;
            outTok += r.OutputTokens;
            reqs += r.RequestCount;
            cost += r.EffectiveCostUsd;
            if (!r.IsLocal && r.ExactCostUsd == null && r.TotalTokens > 0)
                est = true;
        }
        return new TokenTotals(uIn, cRead, outTok, reqs, cost, est);
    }

    public static DataProvenance RollupProvenance(IReadOnlyList<UsageRecord>? records)
    {
        if (records == null || records.Count == 0) return DataProvenance.Unavailable;
        bool hasExact = false, hasEst = false;
        foreach (var r in records)
        {
            if (r.Provenance == DataProvenance.Exact) hasExact = true;
            else if (r.Provenance == DataProvenance.Estimated) hasEst = true;
            else if (r.Provenance == DataProvenance.Hybrid) { hasExact = true; hasEst = true; }
        }
        if (hasExact && hasEst) return DataProvenance.Hybrid;
        if (hasExact) return DataProvenance.Exact;
        if (hasEst) return DataProvenance.Estimated;
        return DataProvenance.Unavailable;
    }

    private static DataProvenance RollupProvenances(IEnumerable<DataProvenance> items)
    {
        bool hasExact = false, hasEst = false;
        foreach (var p in items)
        {
            if (p == DataProvenance.Exact) hasExact = true;
            else if (p == DataProvenance.Estimated) hasEst = true;
            else if (p == DataProvenance.Hybrid) { hasExact = true; hasEst = true; }
        }
        if (hasExact && hasEst) return DataProvenance.Hybrid;
        if (hasExact) return DataProvenance.Exact;
        if (hasEst) return DataProvenance.Estimated;
        return DataProvenance.Unavailable;
    }

    private static string BuildProvenanceNote(AiTool tool, List<UsageRecord>? recs, DataProvenance prov)
    {
        if (recs == null || recs.Count == 0)
            return "No activity in window";

        int reqs = recs.Sum(r => r.RequestCount);
        string name = ModelNormalizer.ToolDisplayName(tool);
        return (tool, prov) switch
        {
            (AiTool.LocalAide, _) => $"Exact from {reqs:N0} local runs",
            (AiTool.ClaudeCode, _) => $"Exact from {reqs:N0} Claude Code turns",
            (AiTool.CodexCli, _) => $"Exact from {reqs:N0} Codex CLI turns",
            (AiTool.Antigravity, _) => $"Exact from {reqs:N0} Antigravity turns",
            (AiTool.Cursor, _) => $"Exact from {reqs:N0} Cursor turns",
            (AiTool.GeminiCli, _) => $"Exact from {reqs:N0} Gemini CLI turns",
            (AiTool.GrokCli, _) => $"Exact from {reqs:N0} Grok usage turns",
            (_, DataProvenance.Exact) => $"{name} exact telemetry ({reqs:N0} turns)",
            (_, DataProvenance.Estimated) => $"{name} estimated usage ({reqs:N0} turns)",
            (_, DataProvenance.Hybrid) => $"{name} hybrid telemetry ({reqs:N0} turns)",
            _ => $"{reqs:N0} requests"
        };
    }

    private static void AddToGroup<TKey>(Dictionary<TKey, List<UsageRecord>> map, TKey key, UsageRecord r) where TKey : notnull
    {
        if (!map.TryGetValue(key, out var list))
        {
            list = new List<UsageRecord>();
            map[key] = list;
        }
        list.Add(r);
    }
}
