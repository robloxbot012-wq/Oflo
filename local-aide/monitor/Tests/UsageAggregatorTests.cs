using System;
using System.Collections.Generic;
using System.Linq;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Views;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class UsageAggregatorTests
{
    [Fact]
    public void Aggregate_PreventsDoubleCounting_BetweenToolsAndModelFamilies()
    {
        var now = new DateTimeOffset(2026, 12, 16, 12, 0, 0, TimeSpan.Zero);
        var records = new[]
        {
            new UsageRecord(now.AddHours(-1), AiTool.Antigravity, ModelFamily.Gemini, "gemini-4-neon-xhigh", "Gemini 4 Neon (xHigh)", "Token monitor", 1000, 9000, 500, 1, null, 0.01m, DataProvenance.Exact, "ag:1"),
            new UsageRecord(now.AddHours(-2), AiTool.GrokCli, ModelFamily.Grok, "grok-4.7-build", "Grok 4.7 Build", "Token monitor", 2000, 8000, 400, 1, 0.02m, 0.02m, DataProvenance.Exact, "gk:1"),
            new UsageRecord(now.AddHours(-3), AiTool.LocalAide, ModelFamily.QwenLocal, "qwen4-35b-a3b:iq4xs", "Qwen4 35B-A3B (Local)", "Token monitor", 3000, 0, 600, 1, 0m, 0m, DataProvenance.Exact, "la:1"),
        };

        var snap = UsageAggregator.Aggregate(records, AppSettings.Default, now);
        var w = snap.ByWindow[TimeWindow.Today];

        long sumTools = w.ToolSummaries.Sum(t => t.Totals.TotalTokens);
        long grandTotal = w.LocalTotals.TotalTokens + w.CloudTotals.TotalTokens;
        long sumModels = w.TopModels.Sum(m => m.TotalTokens);

        Assert.Equal(24500L, grandTotal);
        Assert.Equal(grandTotal, sumTools);
        Assert.Equal(grandTotal, sumModels);
        Assert.Equal(3600L, w.LocalTotals.TotalTokens);
        Assert.Equal(20900L, w.CloudTotals.TotalTokens);
        Assert.Equal(3600L, w.LocalTotals.MainTokens);
        Assert.Equal(3900L, w.CloudTotals.MainTokens);
        Assert.Equal(w.LocalTotals.MainTokens + w.CloudTotals.MainTokens, w.TopModels.Sum(m => m.MainTokens));
        Assert.Equal("PEAK HOURS (TODAY)", snap.ByWindow[TimeWindow.Today].PeakTitle);
        Assert.Equal(24, snap.ByWindow[TimeWindow.Today].PeakSeries.Count);
        Assert.Equal("PEAK DAY (7D)", snap.ByWindow[TimeWindow.Days7].PeakTitle);
        Assert.Equal(7, snap.ByWindow[TimeWindow.Days7].PeakSeries.Count);
        Assert.Equal("PEAK WEEK (30D)", snap.ByWindow[TimeWindow.Days30].PeakTitle);
        Assert.Equal(5, snap.ByWindow[TimeWindow.Days30].PeakSeries.Count);
        Assert.Equal("PEAK MONTH (ALL-TIME)", snap.ByWindow[TimeWindow.AllTime].PeakTitle);
        Assert.Equal(0.03m, w.CloudTotals.EffectiveCostUsd);
        Assert.True(w.CloudTotals.HasEstimatedCost);
        Assert.All(w.TopModels, m => Assert.InRange(m.SharePct, 0.0, 100.0));
        Assert.All(w.TopTools, t => Assert.InRange(t.SharePct, 0.0, 100.0));
        Assert.All(w.TopProjects, p => Assert.InRange(p.SharePct, 0.0, 100.0));
    }

    [Fact]
    public void Deduplicate_RemovesDuplicateSourceIds()
    {
        var now = new DateTimeOffset(2026, 12, 16, 12, 0, 0, TimeSpan.Zero);
        var records = new[]
        {
            new UsageRecord(now, AiTool.Antigravity, ModelFamily.Gemini, "gemini-4-neon", "Gemini 4 Neon", "proj", 100, 0, 50, 1, null, 0.01m, DataProvenance.Exact, "ag:dup"),
            new UsageRecord(now, AiTool.Antigravity, ModelFamily.Gemini, "gemini-4-neon", "Gemini 4 Neon", "proj", 100, 0, 50, 1, null, 0.01m, DataProvenance.Exact, "ag:dup"),
            new UsageRecord(now, AiTool.Antigravity, ModelFamily.Gemini, "gemini-4-neon", "Gemini 4 Neon", "proj", 200, 0, 50, 1, null, 0.02m, DataProvenance.Exact, "ag:unique")
        };

        var deduped = UsageAggregator.DeduplicateAndSuppressCursorOverrides(records);
        Assert.Equal(2, deduped.Count);
        Assert.Contains(deduped, r => r.SourceId == "ag:dup");
        Assert.Contains(deduped, r => r.SourceId == "ag:unique");
    }

    [Fact]
    public void DefaultCollectors_AndFilterLabels_ExcludeGrokAndCursor()
    {
        var collectors = CloudTelemetryCoordinator.CreateDefaultCollectors(new SettingsStore(System.IO.Path.GetTempPath()));
        Assert.DoesNotContain(collectors, c => c.GetType().Name == "GrokCollector" || c.Name == "Grok CLI");
        Assert.DoesNotContain(collectors, c => c.GetType().Name == "CursorCollector" || c.Name == "Cursor");
        Assert.DoesNotContain(CloudView.ProviderFilterLabels, label => label == "Grok" || label == "Cursor");
    }

    [Fact]
    public void StreaksAndPeakHours_ComputeCorrectly()
    {
        var today = new DateOnly(2026, 12, 16);
        var dates = new[]
        {
            today.AddDays(-10), today.AddDays(-9), today.AddDays(-8), today.AddDays(-7),
            today.AddDays(-2), today.AddDays(-1), today
        };
        var (current, longest) = UsageAggregator.ComputeStreaks(dates, today);
        Assert.Equal(3, current);
        Assert.Equal(4, longest);
    }

    [Fact]
    public void FavoriteModels_SharePctAndOrdering_MatchAllInHeadlineTokenTotal()
    {
        // Regression test: headline KPI shows 430M all-in tokens (Input + CacheRead + Output);
        // TopModels must order by TotalTokens and compute SharePct against all-in total so model shares sum to 100%.
        var now = new DateTimeOffset(2026, 12, 23, 12, 0, 0, TimeSpan.Zero);
        var records = new[]
        {
            // Model A: 11M main + 390M cache = 401M total (~93.3%)
            new UsageRecord(now.AddHours(-1), AiTool.Antigravity, ModelFamily.Gemini, "gemini-3-pro", "Gemini 3 Pro", "Offload", 9_000_000, 390_000_000, 2_000_000, 120, null, 12.0m, DataProvenance.Exact, "m:a"),
            // Model B: 14M main + 15M cache = 29M total (~6.7%)
            new UsageRecord(now.AddHours(-2), AiTool.ClaudeCode, ModelFamily.Claude, "claude-opus-4-6", "Claude Opus 4.6", "Offload", 10_000_000, 15_000_000, 4_000_000, 80, null, 8.0m, DataProvenance.Exact, "m:b")
        };

        var snap = UsageAggregator.Aggregate(records, AppSettings.Default, now);
        var w = snap.ByWindow[TimeWindow.Today];

        long headlineTotal = w.LocalTotals.TotalTokens + w.CloudTotals.TotalTokens;
        Assert.Equal(430_000_000L, headlineTotal);
        Assert.Equal(2, w.TopModels.Count);
        Assert.Equal("Gemini 3 Pro", w.TopModels[0].DisplayName);
        Assert.Equal(401_000_000L, w.TopModels[0].TotalTokens);
        Assert.Equal(29_000_000L, w.TopModels[1].TotalTokens);
        Assert.Equal(headlineTotal, w.TopModels.Sum(m => m.TotalTokens));
        Assert.InRange(w.TopModels.Sum(m => m.SharePct), 99.9, 100.1);
    }
}
