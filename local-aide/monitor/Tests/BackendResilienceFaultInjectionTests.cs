using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Services.Collectors;
using Microsoft.Data.Sqlite;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class BackendResilienceFaultInjectionTests
{
    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

    private static string CreateTempDir(string prefix)
    {
        var dir = Path.Combine(Path.GetTempPath(), $"{prefix}-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        return dir;
    }

    private static void TryDeleteDir(string dir)
    {
        try
        {
            if (Directory.Exists(dir))
                Directory.Delete(dir, recursive: true);
        }
        catch { }
    }

    // ── 1. PeerCircuitBreaker ────────────────────────────────────────────────

    [Fact]
    public void PeerCircuitBreaker_ClosedToOpenToHalfOpen_EnforcesSingleProbeGate_AndEscalatesBackoff()
    {
        var fakeNow = new DateTimeOffset(2026, 12, 27, 12, 0, 0, TimeSpan.Zero);
        // jitterSample = 0.5 => factor = 0.85 + 0.30 * 0.5 = 1.00 (exact 2s -> 4s -> 8s -> 16s -> 30s cap)
        var breaker = new PeerCircuitBreaker(
            failureThreshold: 2,
            utcNowOverride: () => fakeNow,
            jitterSampleOverride: () => 0.5);

        const string host = "192.168.1.50";
        const int port = 11438;

        Assert.Equal(PeerCircuitState.Closed, breaker.GetState(host, port));
        Assert.False(breaker.IsOpen(host, port));
        Assert.True(breaker.TryEnter(host, port, out bool isProbe));
        Assert.False(isProbe);

        // 1st failure stays Closed (below threshold=2)
        breaker.RecordFailure(host, port, httpStatusCode: 503);
        Assert.Equal(PeerCircuitState.Closed, breaker.GetState(host, port));
        Assert.True(breaker.TryEnter(host, port, out isProbe));
        Assert.False(isProbe);

        // 2nd consecutive failure trips Closed -> Open with 2s backoff
        breaker.RecordFailure(host, port, httpStatusCode: null);
        Assert.Equal(PeerCircuitState.Open, breaker.GetState(host, port));
        Assert.True(breaker.IsOpen(host, port));
        Assert.Equal(fakeNow.AddSeconds(2), breaker.GetOpenUntilUtc(host, port));
        Assert.False(breaker.TryEnter(host, port, out isProbe));
        Assert.False(isProbe);

        // Isolated per-(host, port): different port on same host remains Closed
        Assert.Equal(PeerCircuitState.Closed, breaker.GetState(host, port + 1));
        Assert.True(breaker.TryEnter(host, port + 1, out bool otherProbe));
        Assert.False(otherProbe);

        // Before backoff elapses, still Open
        fakeNow = fakeNow.AddSeconds(1.5);
        Assert.Equal(PeerCircuitState.Open, breaker.GetState(host, port));
        Assert.False(breaker.TryEnter(host, port, out _));

        // Once backoff elapses, transitions to HalfOpen with strict single-probe gate
        fakeNow = fakeNow.AddSeconds(0.5);
        Assert.Equal(PeerCircuitState.HalfOpen, breaker.GetState(host, port));
        Assert.False(breaker.IsOpen(host, port));

        // First caller wins the single HalfOpen probe slot
        Assert.True(breaker.TryEnter("  192.168.1.50  ", port, out isProbe));
        Assert.True(isProbe);
        Assert.True(breaker.IsOpen(host, port));

        // Second concurrent caller is blocked while probe is in flight
        Assert.False(breaker.TryEnter(host, port, out bool secondProbe));
        Assert.False(secondProbe);

        // Releasing probe (e.g., local cancellation) allows another single probe without reopening
        breaker.ReleaseHalfOpenProbe(host, port);
        Assert.Equal(PeerCircuitState.HalfOpen, breaker.GetState(host, port));
        Assert.False(breaker.IsOpen(host, port));
        Assert.True(breaker.TryEnter(host, port, out bool reacquiredProbe));
        Assert.True(reacquiredProbe);
        Assert.False(breaker.TryEnter(host, port, out _));

        // Probe failure re-opens with escalated exponential backoff: 4s -> 8s -> 16s -> 30s cap
        int[] expectedEscalationSec = { 4, 8, 16, 30, 30 };
        foreach (int expectedSec in expectedEscalationSec)
        {
            breaker.RecordFailure(host, port, httpStatusCode: 502);
            Assert.Equal(PeerCircuitState.Open, breaker.GetState(host, port));
            Assert.Equal(fakeNow.AddSeconds(expectedSec), breaker.GetOpenUntilUtc(host, port));

            fakeNow = fakeNow.AddSeconds(expectedSec);
            Assert.True(breaker.TryEnter(host, port, out bool nextProbe));
            Assert.True(nextProbe);
        }
    }

    [Fact]
    public void PeerCircuitBreaker_AuthAnd4xxBypass_ZeroTrips_AndResetsHalfOpen()
    {
        var fakeNow = new DateTimeOffset(2026, 12, 27, 13, 0, 0, TimeSpan.Zero);
        var breaker = new PeerCircuitBreaker(
            failureThreshold: 2,
            utcNowOverride: () => fakeNow,
            jitterSampleOverride: () => 0.5);

        const string host = "Peer-Node.LOCAL";
        const int port = 11438;

        int[] bypassCodes = { 400, 401, 403, 404, 405, 422, 429 };
        foreach (int code in bypassCodes)
        {
            Assert.True(PeerCircuitBreaker.IsAuthOrClientError(code));
            breaker.RecordFailure(host, port, httpStatusCode: code);
            breaker.RecordFailure(host, port, httpStatusCode: code);
            breaker.RecordFailure(host, port, httpStatusCode: code);
            Assert.Equal(PeerCircuitState.Closed, breaker.GetState(host, port));
            Assert.False(breaker.IsOpen(host, port));
        }

        // 408 Request Timeout is NOT a 4xx bypass — it must trip the breaker
        Assert.False(PeerCircuitBreaker.IsAuthOrClientError(408));
        breaker.RecordFailure(host, port, httpStatusCode: 408);
        breaker.RecordFailure(host, port, httpStatusCode: 408);
        Assert.Equal(PeerCircuitState.Open, breaker.GetState(host, port));

        // Advance to HalfOpen and acquire probe; receiving 401 proves peer is reachable over HTTP -> closes breaker
        fakeNow = fakeNow.AddSeconds(2);
        Assert.True(breaker.TryEnter(host.ToLowerInvariant(), port, out bool isProbe));
        Assert.True(isProbe);

        breaker.RecordFailure(host, port, httpStatusCode: 401);
        Assert.Equal(PeerCircuitState.Closed, breaker.GetState(host, port));
        Assert.False(breaker.IsOpen(host, port));
        Assert.Equal(DateTimeOffset.MinValue, breaker.GetOpenUntilUtc(host, port));
    }

    [Fact]
    public void PeerCircuitBreaker_RecordSuccess_ClosesCircuit_AndResetsBackoffToBase()
    {
        var fakeNow = new DateTimeOffset(2026, 12, 27, 14, 0, 0, TimeSpan.Zero);
        var breaker = new PeerCircuitBreaker(
            failureThreshold: 2,
            utcNowOverride: () => fakeNow,
            jitterSampleOverride: () => 0.5);

        const string host = "10.0.0.42";
        const int port = 11438;

        // Escalate through 2s -> 4s -> 8s open windows
        breaker.RecordFailure(host, port, 500);
        breaker.RecordFailure(host, port, 500);
        Assert.Equal(fakeNow.AddSeconds(2), breaker.GetOpenUntilUtc(host, port));

        fakeNow = fakeNow.AddSeconds(2);
        Assert.True(breaker.TryEnter(host, port, out _));
        breaker.RecordFailure(host, port, 503);
        Assert.Equal(fakeNow.AddSeconds(4), breaker.GetOpenUntilUtc(host, port));

        fakeNow = fakeNow.AddSeconds(4);
        Assert.True(breaker.TryEnter(host, port, out _));
        breaker.RecordFailure(host, port, 504);
        Assert.Equal(fakeNow.AddSeconds(8), breaker.GetOpenUntilUtc(host, port));

        // HalfOpen probe succeeds -> resets state and backoff counter
        fakeNow = fakeNow.AddSeconds(8);
        Assert.True(breaker.TryEnter(host, port, out bool probe));
        Assert.True(probe);
        breaker.RecordSuccess(host, port);

        Assert.Equal(PeerCircuitState.Closed, breaker.GetState(host, port));
        Assert.False(breaker.IsOpen(host, port));
        Assert.Equal(DateTimeOffset.MinValue, breaker.GetOpenUntilUtc(host, port));

        // Subsequent failure threshold trip must restart at base 2s (not 16s)
        breaker.RecordFailure(host, port, null);
        Assert.Equal(PeerCircuitState.Closed, breaker.GetState(host, port));
        breaker.RecordFailure(host, port, null);
        Assert.Equal(PeerCircuitState.Open, breaker.GetState(host, port));
        Assert.Equal(fakeNow.AddSeconds(2), breaker.GetOpenUntilUtc(host, port));
    }

    // ── 2. AtomicFileStore ───────────────────────────────────────────────────

    [Fact]
    public async Task AtomicFileStore_ValidatedBakRotation_NeverClobbersValidBakWithCorruptPrimary()
    {
        string dir = CreateTempDir("oflo-atomic-rot");
        try
        {
            string primary = Path.Combine(dir, "state.json");
            string bak = AtomicFileStore.GetBackupPath(primary);

            const string v1 = "{\"version\":1,\"label\":\"known-good-v1\"}";
            const string v2 = "{\"version\":2,\"label\":\"known-good-v2\"}";
            const string v3 = "{\"version\":3,\"label\":\"known-good-v3\"}";

            // First write creates primary (no .bak yet)
            AtomicFileStore.WriteTextAtomic(primary, v1, existingPrimaryValidator: AtomicFileStore.IsValidJson);
            Assert.Equal(v1, File.ReadAllText(primary, Encoding.UTF8));
            Assert.False(File.Exists(bak));

            // Second write validates primary (v1) and rotates it into .bak
            await AtomicFileStore.WriteTextAtomicAsync(primary, v2, existingPrimaryValidator: AtomicFileStore.IsValidJson);
            Assert.Equal(v2, File.ReadAllText(primary, Encoding.UTF8));
            Assert.True(File.Exists(bak));
            Assert.Equal(v1, File.ReadAllText(bak, Encoding.UTF8));

            // Inject corruption into primary on disk
            File.WriteAllText(primary, "{\"version\":2,\"corrupt\":", Utf8NoBom);

            // Third write MUST NOT rotate corrupt primary into .bak — .bak must preserve valid v1
            AtomicFileStore.WriteTextAtomic(primary, v3, existingPrimaryValidator: AtomicFileStore.IsValidJson);
            Assert.Equal(v3, File.ReadAllText(primary, Encoding.UTF8));
            Assert.Equal(v1, File.ReadAllText(bak, Encoding.UTF8));

            // No orphaned temp files left behind
            Assert.Empty(Directory.GetFiles(dir, "*.tmp.*"));
        }
        finally
        {
            TryDeleteDir(dir);
        }
    }

    [Fact]
    public void AtomicFileStore_CorruptJsonPrimary_RecoversFromBak_HealsPrimary_AndCapsQuarantineAtThree()
    {
        string dir = CreateTempDir("oflo-atomic-qcap");
        try
        {
            string primary = Path.Combine(dir, "config.json");
            string bak = AtomicFileStore.GetBackupPath(primary);
            const string v1 = "{\"generation\":1,\"token\":\"alpha-backup\"}";
            const string v2 = "{\"generation\":2,\"token\":\"beta-primary\"}";

            AtomicFileStore.WriteTextAtomic(primary, v1, AtomicFileStore.IsValidJson);
            AtomicFileStore.WriteTextAtomic(primary, v2, AtomicFileStore.IsValidJson);
            Assert.Equal(v1, File.ReadAllText(bak, Encoding.UTF8));

            // Repeat corruption + recovery 6 times and assert quarantine files never exceed MaxQuarantineFiles (3)
            for (int i = 1; i <= 6; i++)
            {
                File.WriteAllText(primary, $"{{\"corrupt_iteration\":{i}", Utf8NoBom);

                bool ok = AtomicFileStore.TryReadJsonDocumentWithRecovery(
                    primary,
                    out JsonDocument? doc,
                    out bool recoveredFromBackup,
                    out string? error);

                Assert.True(ok, $"Expected backup recovery on iteration {i}, error={error}");
                Assert.True(recoveredFromBackup);
                Assert.NotNull(doc);
                using (doc!)
                {
                    Assert.Equal(1, doc.RootElement.GetProperty("generation").GetInt32());
                    Assert.Equal("alpha-backup", doc.RootElement.GetProperty("token").GetString());
                }

                // Primary self-healed to valid JSON matching .bak, and .bak preserved
                Assert.Equal(v1, File.ReadAllText(primary, Encoding.UTF8));
                Assert.Equal(v1, File.ReadAllText(bak, Encoding.UTF8));

                string[] quarantined = Directory.GetFiles(dir, "config.json.corrupt.*");
                Assert.InRange(quarantined.Length, 1, AtomicFileStore.MaxQuarantineFiles);
            }

            string[] finalQuarantined = Directory.GetFiles(dir, "config.json.corrupt.*");
            Assert.Equal(AtomicFileStore.MaxQuarantineFiles, finalQuarantined.Length);
        }
        finally
        {
            TryDeleteDir(dir);
        }
    }

    // ── 3. Store Corrupt Primary -> .bak Self-Healing Recovery ───────────────

    [Fact]
    public void IncrementalCacheStore_CorruptPrimary_SelfHealsFromBackup_AndQuarantinesCorrupt()
    {
        string dir = CreateTempDir("oflo-inc-cache-heal");
        try
        {
            const string trackedPath = @"C:\workspace\session-alpha.jsonl";
            const long mtime1 = 639000000000000000L;
            const long len1 = 4096L;

            var bucketV1 = new CachedFileBucket(
                HourBucketUnixSec: 1766800000L,
                Tool: AiTool.ClaudeCode,
                Family: ModelFamily.Claude,
                RawModelId: "claude-sonnet-4-5",
                CanonicalModelName: "Claude Sonnet 4.5",
                ProjectName: "Offload",
                UncachedInputTokens: 1200,
                CacheReadTokens: 8400,
                OutputTokens: 650,
                RequestCount: 3,
                ExactCostUsd: 0.042m,
                EstimatedCostUsd: 0.042m,
                Provenance: DataProvenance.Exact);

            var store = new IncrementalCacheStore(dir);
            store.Put(trackedPath, mtime1, len1, new[] { bucketV1 });
            store.Save(); // 1st save creates cloud-cache.json

            // 2nd save rotates validated v1 primary into cloud-cache.json.bak
            store.Put(@"C:\workspace\session-beta.jsonl", mtime1 + 100, 1024, new[] { bucketV1 });
            store.Save();

            string cachePath = Path.Combine(dir, "cloud-cache.json");
            string bakPath = cachePath + ".bak";
            Assert.True(File.Exists(cachePath));
            Assert.True(File.Exists(bakPath));

            // Corrupt primary cache file
            File.WriteAllText(cachePath, "{ \"version\": 4, \"entries\": [ BROKEN", Utf8NoBom);

            // Reloading must recover from .bak, heal primary on disk, and quarantine corrupt primary
            var recovered = new IncrementalCacheStore(dir);
            Assert.True(recovered.TryGetFresh(trackedPath, mtime1, len1, out var buckets));
            Assert.Single(buckets);
            Assert.Equal("Offload", buckets[0].ProjectName);
            Assert.Equal(8400, buckets[0].CacheReadTokens);

            Assert.True(AtomicFileStore.IsValidJson(File.ReadAllText(cachePath, Encoding.UTF8)));
            Assert.NotEmpty(Directory.GetFiles(dir, "cloud-cache.json.corrupt.*"));
        }
        finally
        {
            TryDeleteDir(dir);
        }
    }

    [Fact]
    public void SettingsStore_CorruptOrEmptyPrimary_SelfHealsFromBackup_AndQuarantinesCorrupt()
    {
        string dir = CreateTempDir("oflo-settings-heal");
        try
        {
            var writer = new SettingsStore(dir);
            var expected = AppSettings.Default with
            {
                ReduceTransparency = true,
                SettingsAdvancedMode = true
            };
            writer.SaveSettings(expected);

            string settingsPath = Path.Combine(dir, "monitor-settings.json");
            Assert.True(File.Exists(settingsPath));
            Assert.True(File.Exists(settingsPath + ".bak"));

            // Case A: truncated/corrupt JSON primary
            File.WriteAllText(settingsPath, "{\"reduceTransparency\": true, \"broken", Utf8NoBom);

            var readerA = new SettingsStore(dir);
            var recoveredA = readerA.LoadSettings();
            Assert.True(recoveredA.ReduceTransparency);
            Assert.True(recoveredA.SettingsAdvancedMode);
            Assert.True(AtomicFileStore.IsValidJson(File.ReadAllText(settingsPath, Encoding.UTF8)));

            // Case B: zero-byte primary (power-loss truncation)
            File.WriteAllBytes(settingsPath, Array.Empty<byte>());

            var readerB = new SettingsStore(dir);
            var recoveredB = readerB.LoadSettings();
            Assert.True(recoveredB.ReduceTransparency);
            Assert.True(recoveredB.SettingsAdvancedMode);
            Assert.True(AtomicFileStore.IsValidJson(File.ReadAllText(settingsPath, Encoding.UTF8)));

            string[] quarantined = Directory.GetFiles(dir, "monitor-settings.json.corrupt.*");
            Assert.Equal(2, quarantined.Length);
        }
        finally
        {
            TryDeleteDir(dir);
        }
    }

    [Fact]
    public void LossHistoryStore_CorruptPrimary_SelfHealsFromBackup_AndQuarantinesCorrupt()
    {
        string dir = CreateTempDir("oflo-loss-heal");
        try
        {
            string storagePath = Path.Combine(dir, "loss-history.json");
            var writer = new LossHistoryStore(storagePath);
            bool ingested = writer.IngestTrainingStatus(new TrainingStatus
            {
                TrainingSessionId = "sess-resilience-01",
                State = "promoted",
                ActiveVersion = "v7",
                Round = 4,
                ElapsedSec = 315,
                StartedUtc = "2026-12-27T08:00:00Z",
                UpdatedUtc = "2026-12-27T08:05:15Z",
                LossHistory = new List<double> { 1.92, 1.54, 1.28, 1.09 },
                TestingLossHistory = new List<double> { 1.61, 1.18 },
                TestingLossStepIndices = new List<int> { 1, 3 }
            });
            Assert.True(ingested);
            Assert.True(File.Exists(storagePath));
            Assert.True(File.Exists(storagePath + ".bak"));

            // Corrupt primary loss-history.json
            File.WriteAllText(storagePath, "{\"schemaVersion\":1,\"sessions\":[{\"sessionId\":", Utf8NoBom);

            var recovered = new LossHistoryStore(storagePath);
            var snap = recovered.GetSnapshot();
            Assert.Single(snap.Sessions);
            Assert.Equal("sess-resilience-01", snap.Sessions[0].SessionId);
            Assert.Equal(4, snap.Sessions[0].Round);
            Assert.Equal("v7", snap.Sessions[0].Version);
            Assert.Equal(new[] { 1.92, 1.54, 1.28, 1.09 }, snap.Sessions[0].TrainLosses);
            Assert.Equal(new[] { 1.61, 1.18 }, snap.Sessions[0].TestLosses);

            Assert.True(AtomicFileStore.IsValidJson(File.ReadAllText(storagePath, Encoding.UTF8)));
            Assert.NotEmpty(Directory.GetFiles(dir, "loss-history.json.corrupt.*"));
        }
        finally
        {
            TryDeleteDir(dir);
        }
    }

    [Fact]
    public void OfloConfigStore_CorruptPrimary_SelfHealsFromBackup_AndQuarantinesCorrupt()
    {
        string dir = CreateTempDir("oflo-config-heal");
        try
        {
            var writer = new OfloConfigStore(dir, repoRootOverride: dir);
            var desired = OfloConfig.Default with
            {
                Role = OfloRole.Host,
                MachineName = "RESILIENCE-RIG",
                OllamaModelsDir = Path.Combine(dir, "ollama-models"),
                ServerMode = ServerModeConfig.Default with { Level = "aggressive" }
            };
            writer.Save(desired, projectCompatFiles: false);

            string configPath = writer.ConfigPath;
            Assert.True(File.Exists(configPath));
            Assert.True(File.Exists(configPath + ".bak"));

            // Corrupt primary oflo-config.json
            File.WriteAllText(configPath, "{ \"schemaVersion\": 2, \"role\": \"CORRUPT_TRUNCATED", Utf8NoBom);

            var reader = new OfloConfigStore(dir, repoRootOverride: dir);
            var loaded = reader.Load();
            Assert.Equal(OfloRole.Host, loaded.Role);
            Assert.Equal("RESILIENCE-RIG", loaded.MachineName);
            Assert.Equal("aggressive", loaded.ServerMode.Level);

            // Primary file on disk was atomically restored to valid JSON and corrupt copy quarantined
            Assert.True(AtomicFileStore.IsValidJson(File.ReadAllText(configPath, Encoding.UTF8)));
            Assert.NotEmpty(Directory.GetFiles(dir, "oflo-config.json.corrupt.*"));
        }
        finally
        {
            TryDeleteDir(dir);
        }
    }

    // ── 4. TelemetryStore O(1) Incremental Aggregate Parity Over 2,000 Events ─

    [Fact]
    public void TelemetryStore_IncrementalAggregates_MatchFullScanParityOver2000Events_WithSampleTickAndRecentSnapshot()
    {
        string dir = CreateTempDir("oflo-telemetry-parity");
        try
        {
            var store = new TelemetryStore(dir);
            var modes = new[]
            {
                "prompt", "files", "code_review", "investigate",
                "search", "skeleton", "repomap", "diff", "compact", "edit_file"
            };

            // Anchor timestamps strictly inside today (UTC+8) and yesterday (UTC+8) to avoid midnight flake.
            var nowUtc = DateTime.UtcNow;
            var todayUtc8 = DateTime.SpecifyKind(nowUtc.AddHours(8).Date, DateTimeKind.Unspecified);
            var todayAnchorUtc = new DateTimeOffset(todayUtc8.AddMinutes(5), TimeSpan.FromHours(8)).ToUniversalTime();
            var yesterdayAnchorUtc = new DateTimeOffset(todayUtc8.AddDays(-1).AddHours(12), TimeSpan.FromHours(8)).ToUniversalTime();

            var groundTruthUnique = new List<TelemetryEvent>(2000);
            var seenKeys = new HashSet<string>(StringComparer.Ordinal);

            for (int i = 0; i < 2000; i++)
            {
                bool isSynthetic = (i % 19 == 0);
                bool isErrorStatus = !isSynthetic && (i % 17 == 0);
                bool isToday = (i % 3 != 0);
                bool hasHighTps = (i % 11 != 0);
                double tps = hasHighTps ? Math.Round(12.5 + (i % 97) * 0.73, 2) : 0.05;
                string mode = (i % 23 == 0) ? "" : modes[i % modes.Length];

                var tsDto = isToday
                    ? todayAnchorUtc.AddMilliseconds(i * 17)
                    : yesterdayAnchorUtc.AddSeconds(i);

                var ev = new TelemetryEvent
                {
                    Ts = tsDto.ToString("o"),
                    JobId = $"job-{i:D4}",
                    Mode = mode,
                    Status = isErrorStatus ? (i % 2 == 0 ? "error" : "timeout") : "done",
                    Synthetic = isSynthetic,
                    CacheHit = (i % 5 == 0),
                    TokensPerSec = tps,
                    PromptTokens = 1000 + (i % 500) * 10,
                    CompletionTokens = 120 + (i % 80),
                    SchemaVersion = (i % 3 == 0) ? 2 : 1,
                    UniqueContextTokens = (i % 3 == 0) ? (2000 + (i % 400) * 5) : null,
                    ReturnedCloudTokens = (i % 3 == 0) ? (150 + (i % 60)) : null,
                    NetCloudTokensSaved = (i % 7 == 0) ? (900 + (i % 300)) : null
                };

                store.RecordFinish(ev, persistToDisk: false);
                string key = $"{ev.JobId}|{ev.Ts}|{ev.Mode}";
                if (seenKeys.Add(key))
                    groundTruthUnique.Add(ev);

                // Inject duplicate every 50 events to verify dedup does not skew O(1) counters
                if (i % 50 == 0)
                    store.RecordFinish(ev, persistToDisk: false);
            }

            // Drive SampleTick > 120 times to verify ring-buffer capping (SeriesCapacity = 120) and live TPS tracking
            store.RecordTick(new TelemetryEvent { JobId = "live-job-1", Slot = 1, TokensPerSec = 41.2, Mode = "prompt" });
            store.RecordTick(new TelemetryEvent { JobId = "live-job-2", Slot = 2, TokensPerSec = 23.4, Mode = "files" });

            var gpu = new GpuInfo { Available = true, UtilizationPct = 78, VramUsedMb = 12288, VramTotalMb = 24576 };
            for (int t = 0; t < 135; t++)
            {
                store.SampleTick(gpu);
            }

            // GetRecentEventsSnapshot parity (bounded + full reverse chronological)
            var recent250 = store.GetRecentEventsSnapshot(250);
            Assert.Equal(250, recent250.Count);
            Assert.Equal(groundTruthUnique[^1].JobId, recent250[0].JobId);
            Assert.Equal(groundTruthUnique[^250].JobId, recent250[^1].JobId);

            var allRecent = store.GetRecentEventsSnapshot(2500);
            Assert.Equal(2000, allRecent.Count);
            Assert.Equal(groundTruthUnique[0].JobId, allRecent[^1].JobId);

            // BuildSnapshot O(1) vs independent O(N) full-scan reference
            var snap = store.BuildSnapshot("local", "localhost", true, gpu, new List<OllamaModelInfo>());

            var realEvents = groundTruthUnique.Where(e => !e.Synthetic).ToList();
            int expectedTotalCalls = realEvents.Count;
            int expectedCacheHits = realEvents.Count(e => e.CacheHit && TelemetryStore.IsCountableForSavings(e));
            double expectedHitRate = expectedTotalCalls > 0
                ? Math.Round((expectedCacheHits * 100.0) / expectedTotalCalls, 1)
                : 0;

            var realTpsEvents = realEvents.Where(e => e.TokensPerSec > 0.1).ToList();
            double expectedWeightedTokens = 0;
            double expectedWeightedSec = 0;
            foreach (var ev in realEvents)
            {
                if (ev.TokensPerSec > 0.1 && ev.CompletionTokens > 0)
                {
                    expectedWeightedTokens += ev.CompletionTokens;
                    expectedWeightedSec += ev.CompletionTokens / ev.TokensPerSec;
                }
                else if (ev.TokensPerSec <= 0.1 && ev.CompletionTokens > 0 && ev.DurationMs > 0)
                {
                    double sec = ev.DurationMs / 1000.0;
                    if (sec > 0.001)
                    {
                        expectedWeightedTokens += ev.CompletionTokens;
                        expectedWeightedSec += sec;
                    }
                }
            }
            double expectedAvgTps = expectedWeightedSec > 0.001
                ? Math.Round(expectedWeightedTokens / expectedWeightedSec, 1)
                : (realTpsEvents.Count > 0 ? Math.Round(realTpsEvents.Average(e => e.TokensPerSec), 1) : 0);
            double expectedPeakTps = Math.Max(
                realTpsEvents.Count > 0 ? Math.Round(realTpsEvents.Max(e => e.TokensPerSec), 1) : 0,
                snap.TpsHistory.Count > 0 ? snap.TpsHistory.Max() : 0);

            long expectedTotalSaved = realEvents.Sum(TelemetryStore.ComputeNetCloudTokensSaved);
            var localToday = TimeZoneInfo.ConvertTime(DateTimeOffset.UtcNow, TimeZoneInfo.Local).Date;
            long expectedTodaySaved = realEvents
                .Where(e => DateTimeOffset.TryParse(e.Ts, out var dto)
                            && TimeZoneInfo.ConvertTime(dto, TimeZoneInfo.Local).Date == localToday)
                .Sum(TelemetryStore.ComputeNetCloudTokensSaved);

            var expectedModes = realEvents
                .GroupBy(e => string.IsNullOrWhiteSpace(e.Mode) ? "prompt" : e.Mode, StringComparer.OrdinalIgnoreCase)
                .Select(g => new
                {
                    Mode = g.Key,
                    Count = g.Count(),
                    Saved = g.Sum(TelemetryStore.ComputeNetCloudTokensSaved)
                })
                .OrderByDescending(x => x.Count)
                .Take(8)
                .ToList();

            var expectedRecentJobs = realEvents.AsEnumerable().Reverse().Take(40).Select(e => e.JobId).ToList();

            Assert.Equal(120, snap.TpsHistory.Count);
            Assert.Equal(120, snap.GpuHistory.Count);
            Assert.Equal(120, snap.VramHistory.Count);
            Assert.All(snap.TpsHistory, v => Assert.Equal(64.6, v));
            Assert.All(snap.GpuHistory, v => Assert.Equal(78.0, v));
            Assert.All(snap.VramHistory, v => Assert.Equal(50.0, v));

            Assert.Equal(64.6, snap.CurrentTps);
            Assert.Equal(expectedTotalCalls, snap.TotalCalls);
            Assert.Equal(expectedCacheHits, snap.CacheHits);
            Assert.Equal(expectedHitRate, snap.CacheHitRatePct);
            Assert.Equal(expectedAvgTps, snap.AvgTps);
            Assert.Equal(expectedPeakTps, snap.PeakTps);
            Assert.Equal(expectedTotalSaved, snap.TotalTokensSaved);
            Assert.Equal(expectedTodaySaved, snap.TodayTokensSaved);

            Assert.Equal(expectedModes.Count, snap.ModeBreakdown.Count);
            for (int m = 0; m < expectedModes.Count; m++)
            {
                Assert.Equal(expectedModes[m].Mode, snap.ModeBreakdown[m].Mode, ignoreCase: true);
                Assert.Equal(expectedModes[m].Count, snap.ModeBreakdown[m].Count);
                Assert.Equal(expectedModes[m].Saved, snap.ModeBreakdown[m].TokensSaved);
            }

            Assert.Equal(expectedRecentJobs, snap.RecentJobs.Select(e => e.JobId).ToList());

            // Also verify ReloadFromDisk incremental append + truncation reset parity
            string diskDir = CreateTempDir("oflo-telemetry-disk");
            try
            {
                string jsonlPath = Path.Combine(diskDir, "telemetry.jsonl");
                var batch1 = groundTruthUnique.Take(250).ToList();
                var batch2 = groundTruthUnique.Skip(250).Take(150).ToList();

                File.WriteAllLines(jsonlPath, batch1.Select(e => JsonSerializer.Serialize(e)), Utf8NoBom);
                var diskStore = new TelemetryStore(diskDir);
                var snap1 = diskStore.BuildSnapshot("local", "localhost", true, gpu, new List<OllamaModelInfo>());
                Assert.Equal(batch1.Count(e => !e.Synthetic), snap1.TotalCalls);
                Assert.Equal(batch1.Where(e => !e.Synthetic).Sum(TelemetryStore.ComputeNetCloudTokensSaved), snap1.TotalTokensSaved);

                // Incremental append
                File.AppendAllLines(jsonlPath, batch2.Select(e => JsonSerializer.Serialize(e)), Utf8NoBom);
                var snap2 = diskStore.BuildSnapshot("local", "localhost", true, gpu, new List<OllamaModelInfo>());
                var combined = batch1.Concat(batch2).ToList();
                Assert.Equal(combined.Count(e => !e.Synthetic), snap2.TotalCalls);
                Assert.Equal(combined.Where(e => !e.Synthetic).Sum(TelemetryStore.ComputeNetCloudTokensSaved), snap2.TotalTokensSaved);

                // Truncation (file shorter than previous length) triggers ResetAggregatesLocked
                var truncated = groundTruthUnique.Take(40).ToList();
                File.WriteAllLines(jsonlPath, truncated.Select(e => JsonSerializer.Serialize(e)), Utf8NoBom);
                var snap3 = diskStore.BuildSnapshot("local", "localhost", true, gpu, new List<OllamaModelInfo>());
                Assert.Equal(truncated.Count(e => !e.Synthetic), snap3.TotalCalls);
                Assert.Equal(truncated.Where(e => !e.Synthetic).Sum(TelemetryStore.ComputeNetCloudTokensSaved), snap3.TotalTokensSaved);
            }
            finally
            {
                TryDeleteDir(diskDir);
            }
        }
        finally
        {
            TryDeleteDir(dir);
        }
    }

    // ── 5. SafeSqliteReader Direct Read-Only Fast Path & Temp Cleanup ────────

    [Fact]
    public void SafeSqliteReader_DirectReadOnlyFastPath_EnforcesQueryOnly_AndCleansUpFallbackTempDirs()
    {
        string dir = CreateTempDir("oflo-sqlite-safe");
        string snapRoot = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "LocalAideMonitor",
            "db-snap");

        try
        {
            string dbPath = Path.Combine(dir, "usage.db");
            var writerCsb = new SqliteConnectionStringBuilder
            {
                DataSource = dbPath,
                Mode = SqliteOpenMode.ReadWriteCreate,
                Pooling = false
            };

            using (var setup = new SqliteConnection(writerCsb.ToString()))
            {
                setup.Open();
                using var cmd = setup.CreateCommand();
                cmd.CommandText = @"
                    PRAGMA journal_mode = DELETE;
                    CREATE TABLE metrics (id INTEGER PRIMARY KEY, label TEXT NOT NULL, tokens INTEGER NOT NULL);
                    INSERT INTO metrics (id, label, tokens) VALUES (1, 'alpha', 1200), (2, 'beta', 2800);";
                cmd.ExecuteNonQuery();
            }

            HashSet<string> snapDirsBefore = Directory.Exists(snapRoot)
                ? new HashSet<string>(Directory.GetDirectories(snapRoot), StringComparer.OrdinalIgnoreCase)
                : new HashSet<string>(StringComparer.OrdinalIgnoreCase);

            // 1. Direct read-only fast path: succeeds with zero snapshot directories created
            long? totalTokens = SafeSqliteReader.ReadWithSnapshot<long?>(dbPath, conn =>
            {
                using var cmd = conn.CreateCommand();
                cmd.CommandText = "SELECT SUM(tokens) FROM metrics;";
                return Convert.ToInt64(cmd.ExecuteScalar());
            });
            Assert.Equal(4000L, totalTokens);

            // 2. Direct connection enforces PRAGMA query_only = ON (writes fail with SqliteException)
            SafeSqliteReader.WithSnapshotConnection(dbPath, conn =>
            {
                using var writeCmd = conn.CreateCommand();
                writeCmd.CommandText = "INSERT INTO metrics (id, label, tokens) VALUES (3, 'illegal', 10);";
                Assert.Throws<SqliteException>(() => writeCmd.ExecuteNonQuery());
            });

            // 3. Guards: missing file or file exceeding maxBytes returns default without throwing
            Assert.Null(SafeSqliteReader.ReadWithSnapshot<long?>(Path.Combine(dir, "missing.db"), _ => 99L));
            Assert.Null(SafeSqliteReader.ReadWithSnapshot<long?>(dbPath, _ => 99L, maxBytes: 16));

            // 4. Busy/exclusive lock triggers snapshot copy fallback AND cleans up temp snapshot dir in finally
            using (var locker = new SqliteConnection(writerCsb.ToString()))
            {
                locker.Open();
                using var lockCmd = locker.CreateCommand();
                lockCmd.CommandText = "BEGIN EXCLUSIVE; INSERT INTO metrics (id, label, tokens) VALUES (3, 'uncommitted', 500);";
                lockCmd.ExecuteNonQuery();

                // Direct read hits SQLITE_BUSY (5) after 150ms -> falls back to shared snapshot copy -> succeeds
                int rowCount = SafeSqliteReader.ReadWithSnapshot(dbPath, conn =>
                {
                    using var q = conn.CreateCommand();
                    q.CommandText = "SELECT COUNT(*) FROM metrics;";
                    return Convert.ToInt32(q.ExecuteScalar());
                });
                Assert.Equal(2, rowCount);

                using var rollback = locker.CreateCommand();
                rollback.CommandText = "ROLLBACK;";
                rollback.ExecuteNonQuery();
            }

            // Verify zero leftover snapshot directories were leaked in LocalAppData\LocalAideMonitor\db-snap
            HashSet<string> snapDirsAfter = Directory.Exists(snapRoot)
                ? new HashSet<string>(Directory.GetDirectories(snapRoot), StringComparer.OrdinalIgnoreCase)
                : new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            snapDirsAfter.ExceptWith(snapDirsBefore);
            Assert.Empty(snapDirsAfter);

            // 5. GetSignatureWithWal returns non-zero signature and reflects WAL file presence
            var sig1 = SafeSqliteReader.GetSignatureWithWal(dbPath);
            Assert.True(sig1.LengthBytes > 0);
            File.WriteAllBytes(dbPath + "-wal", new byte[128]);
            var sig2 = SafeSqliteReader.GetSignatureWithWal(dbPath);
            Assert.Equal(sig1.LengthBytes + 128, sig2.LengthBytes);
        }
        finally
        {
            SqliteConnection.ClearAllPools();
            TryDeleteDir(dir);
        }
    }
}
