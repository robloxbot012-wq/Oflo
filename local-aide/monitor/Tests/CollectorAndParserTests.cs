using System;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Services.Collectors;
using Microsoft.Data.Sqlite;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class CollectorAndParserTests
{
    [Fact]
    public void AntigravityParser_AddsUncachedInputAndCacheRead_WithoutDoubleCounting()
    {
        string tmp = Path.Combine(Path.GetTempPath(), $"ag-test-{Guid.NewGuid():N}.jsonl");
        try
        {
            File.WriteAllText(tmp,
                "{\"type\":\"USER_INPUT\",\"content\":\"Active Workspaces:\\n- c:\\\\Users\\\\Dev\\\\Token monitor\"}\n" +
                "{\"type\":\"PLANNER_RESPONSE\",\"created_at\":\"2026-12-16T10:00:00Z\",\"model\":\"gemini-4-neon-xhigh\",\"input_tokens\":2185,\"cache_read_tokens\":49142,\"output_tokens\":800}\n");

            var buckets = AntigravityCollector.ParseTranscriptFile(tmp, null, CancellationToken.None);
            var b = Assert.Single(buckets);
            Assert.Equal(AiTool.Antigravity, b.Tool);
            Assert.Equal(ModelFamily.Gemini, b.Family);
            Assert.Equal("Token monitor", b.ProjectName);
            Assert.Equal(2185L, b.UncachedInputTokens);
            Assert.Equal(49142L, b.CacheReadTokens);
            Assert.Equal(800L, b.OutputTokens);
            Assert.Equal(DataProvenance.Exact, b.Provenance);
        }
        finally
        {
            if (File.Exists(tmp)) File.Delete(tmp);
        }
    }

    [Fact]
    public async Task AntigravityCollector_PreservesParallelConversationsInSameHour_AndCapturesCheckpoints()
    {
        string root = Path.Combine(Path.GetTempPath(), $"ag-multi-{Guid.NewGuid():N}");
        string brainDir = Path.Combine(root, "brain");
        string stateDir = Path.Combine(root, "state");
        string convA = Path.Combine(brainDir, "conv-aaa-111", ".system_generated", "logs");
        string convB = Path.Combine(brainDir, "conv-bbb-222", ".system_generated", "logs");
        Directory.CreateDirectory(convA);
        Directory.CreateDirectory(convB);
        Directory.CreateDirectory(stateDir);
        try
        {
            // Both conversations run in the EXACT same UTC hour on the SAME model with no workspace ("Antigravity")
            File.WriteAllText(Path.Combine(convA, "transcript.jsonl"),
                "{\"type\":\"PLANNER_RESPONSE\",\"created_at\":\"2026-12-19T10:15:00Z\",\"model\":\"gemini-4-neon-high\",\"input_tokens\":1000,\"cache_read_tokens\":50000,\"output_tokens\":200}\n" +
                "{\"type\":\"CHECKPOINT\",\"created_at\":\"2026-12-19T10:45:00Z\",\"model\":null,\"input_tokens\":500,\"cache_read_tokens\":25000,\"output_tokens\":300}\n");
            File.WriteAllText(Path.Combine(convB, "transcript.jsonl"),
                "{\"type\":\"PLANNER_RESPONSE\",\"created_at\":\"2026-12-19T10:20:00Z\",\"model\":\"gemini-4-neon-high\",\"input_tokens\":2000,\"cache_read_tokens\":80000,\"output_tokens\":400}\n");

            var cache = new IncrementalCacheStore(stateDir);
            var collector = new AntigravityCollector(brainDir, Path.Combine(root, "none.db"));

            // Cold scan
            var coldRes = await collector.CollectAsync(AppSettings.Default, cache, CancellationToken.None);
            cache.Save();
            var coldSnap = UsageAggregator.Aggregate(coldRes.Records, AppSettings.Default, new DateTimeOffset(2026, 12, 19, 12, 0, 0, TimeSpan.Zero));
            var coldAll = coldSnap.ByWindow[TimeWindow.AllTime];
            Assert.Equal(3500L, coldAll.CloudTotals.UncachedInputTokens);
            Assert.Equal(155000L, coldAll.CloudTotals.CacheReadTokens);
            Assert.Equal(900L, coldAll.CloudTotals.OutputTokens);
            Assert.Equal(3, coldAll.CloudTotals.RequestCount);

            // Warm cache scan must ALSO keep every conversation distinct (zero SourceId collisions)
            var warmRes = await collector.CollectAsync(AppSettings.Default, cache, CancellationToken.None);
            var warmSnap = UsageAggregator.Aggregate(warmRes.Records, AppSettings.Default, new DateTimeOffset(2026, 12, 19, 12, 0, 0, TimeSpan.Zero));
            var warmAll = warmSnap.ByWindow[TimeWindow.AllTime];
            Assert.Equal(3500L, warmAll.CloudTotals.UncachedInputTokens);
            Assert.Equal(155000L, warmAll.CloudTotals.CacheReadTokens);
            Assert.Equal(900L, warmAll.CloudTotals.OutputTokens);
            Assert.Equal(3, warmAll.CloudTotals.RequestCount);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    [Fact]
    public void ChatDiscovery_InfersRepoWithGraphify_WhenWorkspaceUriMissing()
    {
        string root = Path.Combine(Path.GetTempPath(), $"gf-infer-{Guid.NewGuid():N}");
        string repo = Path.Combine(root, "MyJStackRepo");
        string gfDir = Path.Combine(repo, "graphify-out");
        string srcDir = Path.Combine(repo, "src");
        Directory.CreateDirectory(gfDir);
        Directory.CreateDirectory(srcDir);
        string transcript = Path.Combine(root, "transcript.jsonl");
        try
        {
            File.WriteAllText(Path.Combine(gfDir, "graph.json"), "{\"nodes\":[],\"links\":[]}");
            string sampleFile = Path.Combine(srcDir, "app.cs");
            File.WriteAllText(sampleFile, "// test");
            string escaped = sampleFile.Replace("\\", "\\\\");
            File.WriteAllText(transcript,
                $"{{\"type\":\"USER_INPUT\",\"content\":\"Check {escaped} please\"}}\n" +
                $"{{\"type\":\"PLANNER_RESPONSE\",\"content\":\"Reading {escaped}\"}}\n");

            string inferred = WorkspacePathUtils.InferWorkspaceFromTranscript(transcript);
            Assert.Equal(WorkspacePathUtils.NormalizePath(repo), inferred);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    [Fact]
    public async Task LocalAideAdapter_NeverDoubleCountsCacheHits()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"la-test-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        string tel = Path.Combine(dir, "telemetry.jsonl");
        try
        {
            File.WriteAllText(tel,
                "{\"ts\":\"2026-12-16T08:00:00Z\",\"model\":\"qwen4-35b-a3b:iq4xs\",\"promptTokens\":1200,\"completionTokens\":300,\"cacheHit\":true,\"status\":\"done\"}\n" +
                "{\"ts\":\"2026-12-16T08:10:00Z\",\"model\":\"qwen4-35b-a3b:iq4xs\",\"promptTokens\":800,\"completionTokens\":200,\"cacheHit\":false,\"status\":\"done\"}\n");

            var cache = new IncrementalCacheStore(dir);
            var adapter = new LocalAideUsageAdapter(tel);
            var res = await adapter.CollectAsync(AppSettings.Default, cache, CancellationToken.None);

            long total = res.Records.Sum(r => r.TotalTokens);
            long cacheRead = res.Records.Sum(r => r.CacheReadTokens);
            long uncached = res.Records.Sum(r => r.UncachedInputTokens);
            long output = res.Records.Sum(r => r.OutputTokens);

            Assert.Equal(1200L, cacheRead);
            Assert.Equal(800L, uncached);
            Assert.Equal(500L, output);
            Assert.Equal(2500L, total);
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void SafeSqliteReader_ReadsWalDatabaseWithoutLocking()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"sql-test-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        string dbPath = Path.Combine(dir, "test.db");
        try
        {
            using (var conn = new SqliteConnection($"Data Source={dbPath}"))
            {
                conn.Open();
                using var cmd = conn.CreateCommand();
                cmd.CommandText = "PRAGMA journal_mode=WAL; CREATE TABLE ai_code_hashes (hash TEXT, source TEXT, fileName TEXT, requestId TEXT, conversationId TEXT, model TEXT, timestamp INTEGER, createdAt INTEGER); INSERT INTO ai_code_hashes VALUES ('h1','composer','C:/Users/Dev/Token monitor/a.cs','req1','conv1','grok-4.7',1797000000000,1797000000000);";
                cmd.ExecuteNonQuery();
            }

            // Hold open write connection while reading via SafeSqliteReader
            using var openWriter = new SqliteConnection($"Data Source={dbPath}");
            openWriter.Open();

            var count = SafeSqliteReader.ReadWithSnapshot(dbPath, conn =>
            {
                using var q = conn.CreateCommand();
                q.CommandText = "SELECT COUNT(*) FROM ai_code_hashes;";
                return Convert.ToInt32(q.ExecuteScalar());
            });
            Assert.Equal(1, count);
        }
        finally
        {
            SqliteConnection.ClearAllPools();
            if (Directory.Exists(dir)) Directory.Delete(dir, true);
        }
    }

    [Fact]
    public async Task LiveLocalDiscovery_WarmCacheRefreshIsSub200Ms()
    {
        string stateDir = Path.Combine(Path.GetTempPath(), $"coord-test-{Guid.NewGuid():N}");
        Directory.CreateDirectory(stateDir);
        try
        {
            var settingsStore = new SettingsStore(stateDir);
            using var coord = new CloudTelemetryCoordinator(settingsStore);

            var cold = await coord.RefreshAsync(CancellationToken.None);
            var warm = await coord.RefreshAsync(CancellationToken.None);

            var allTime = warm.ByWindow[TimeWindow.AllTime];
            bool isCi = !string.IsNullOrEmpty(Environment.GetEnvironmentVariable("CI"))
                || !string.IsNullOrEmpty(Environment.GetEnvironmentVariable("GITHUB_ACTIONS"));
            if (!isCi)
            {
                Assert.True(allTime.CloudTotals.TotalTokens > 0 || allTime.LocalTotals.TotalTokens > 0, "Expected non-empty usage on this workstation");
                Assert.True(warm.LastScanDurationMs < 200, $"Expected warm incremental refresh < 200ms, got {warm.LastScanDurationMs}ms");
            }
            else
            {
                Assert.True(warm.LastScanDurationMs < 2000, $"Expected warm incremental refresh < 2000ms on CI, got {warm.LastScanDurationMs}ms");
            }

            long sumTools = allTime.ToolSummaries.Sum(t => t.Totals.TotalTokens);
            long grand = allTime.LocalTotals.TotalTokens + allTime.CloudTotals.TotalTokens;
            Assert.Equal(grand, sumTools);
        }
        finally
        {
            if (Directory.Exists(stateDir)) Directory.Delete(stateDir, true);
        }
    }
}
