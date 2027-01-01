using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Services.Collectors;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class MonitorOverhaulTests
{
    private static string CreateTempDir(string prefix)
    {
        var dir = Path.Combine(Path.GetTempPath(), $"{prefix}-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        return dir;
    }

    // ── 1. Honest Telemetry v2 & BOM handling tests ─────────────────────────

    [Fact]
    public void TelemetryStore_HonestNetCloudTokensSaved_ExcludesErrorsFallbacksSyntheticAndBypass()
    {
        var dir = CreateTempDir("tel-v2-honest");
        try
        {
            var store = new TelemetryStore(dir);
            var nowIso = DateTimeOffset.UtcNow.ToString("o");

            // Valid v2 with explicit netCloudTokensSaved (e.g. 0-LLM deterministic repomap)
            store.RecordFinish(new TelemetryEvent
            {
                Ts = nowIso,
                JobId = "j1",
                Mode = "repomap",
                Status = "done",
                SchemaVersion = 2,
                Tier = "zero-llm",
                UniqueContextTokens = 6000,
                ReturnedCloudTokens = 500,
                NetCloudTokensSaved = 5500
            }, persistToDisk: true);

            // Valid v2 computed from rawPromptTokens - cachedKvTokens - returnedCloudTokens
            store.RecordFinish(new TelemetryEvent
            {
                Ts = nowIso,
                JobId = "j2",
                Mode = "investigate",
                Status = "done",
                SchemaVersion = 2,
                Tier = "local-llm",
                RawPromptTokens = 10000,
                CachedKvTokens = 4000,
                ReturnedCloudTokens = 1000
            }, persistToDisk: true);

            // Excluded: error status
            store.RecordFinish(new TelemetryEvent
            {
                Ts = nowIso,
                JobId = "j3",
                Mode = "investigate",
                Status = "error",
                SchemaVersion = 2,
                NetCloudTokensSaved = 9000
            }, persistToDisk: true);

            // Excluded: fallback status
            store.RecordFinish(new TelemetryEvent
            {
                Ts = nowIso,
                JobId = "j4",
                Mode = "investigate",
                Status = "fallback",
                SchemaVersion = 2,
                NetCloudTokensSaved = 8000
            }, persistToDisk: true);

            // Excluded: bypass status
            store.RecordFinish(new TelemetryEvent
            {
                Ts = nowIso,
                JobId = "j5",
                Mode = "investigate",
                Status = "bypass",
                SchemaVersion = 2,
                NetCloudTokensSaved = 7000
            }, persistToDisk: true);

            // Excluded: synthetic benchmark/test event
            store.RecordFinish(new TelemetryEvent
            {
                Ts = nowIso,
                JobId = "j6",
                Mode = "investigate",
                Status = "done",
                SchemaVersion = 2,
                NetCloudTokensSaved = 50000,
                Synthetic = true
            }, persistToDisk: true);

            var snap = store.BuildSnapshot("test", "localhost", true, new GpuInfo(), new List<OllamaModelInfo>());

            // 5500 + (10000 - 4000 - 1000 = 5000) = 10500
            Assert.Equal(10500L, snap.TotalTokensSaved);
            Assert.Equal(10500L, snap.TodayTokensSaved);
            // Synthetic excluded from TotalCalls (j1..j5 = 5 real events)
            Assert.Equal(5, snap.TotalCalls);
            Assert.False(snap.QuietHours);

            // File written by RecordFinish must be UTF-8 without BOM
            var rawBytes = File.ReadAllBytes(Path.Combine(dir, "telemetry.jsonl"));
            Assert.True(rawBytes.Length > 3);
            Assert.False(rawBytes[0] == 0xEF && rawBytes[1] == 0xBB && rawBytes[2] == 0xBF,
                "telemetry.jsonl must be written as UTF-8 without BOM");
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }

    [Fact]
    public async Task TelemetryStore_And_UsageAdapter_StripUtf8Bom_AndHandleConcurrentReadWrite()
    {
        var dir = CreateTempDir("tel-bom");
        try
        {
            var telPath = Path.Combine(dir, "telemetry.jsonl");
            var bomPrefix = new byte[] { 0xEF, 0xBB, 0xBF };
            var line1 = "{\"ts\":\"2026-12-20T10:00:00Z\",\"jobId\":\"b1\",\"mode\":\"repomap\",\"status\":\"done\",\"schemaVersion\":2,\"uniqueContextTokens\":4000,\"returnedCloudTokens\":400,\"netCloudTokensSaved\":3600}\n";
            var line2 = "\uFEFF{\"ts\":\"2026-12-20T10:05:00Z\",\"jobId\":\"b2\",\"mode\":\"investigate\",\"status\":\"bypass\",\"schemaVersion\":2,\"netCloudTokensSaved\":9999}\n";
            var line3 = "{\"ts\":\"2026-12-20T10:06:00Z\",\"jobId\":\"b3\",\"mode\":\"investigate\",\"status\":\"done\",\"schemaVersion\":2,\"netCloudTokensSaved\":1234,\"synthetic\":true}\n";
            var line4 = "{\"ts\":\"2026-12-20T10:07:00Z\",\"jobId\":\"b4\",\"mode\":\"investigate\",\"status\":\"fallback\",\"schemaVersion\":2,\"netCloudTokensSaved\":2222}\n";

            var bodyBytes = new UTF8Encoding(false).GetBytes(line1 + line2 + line3 + line4);
            using (var fs = new FileStream(telPath, FileMode.Create, FileAccess.Write))
            {
                fs.Write(bomPrefix, 0, bomPrefix.Length);
                fs.Write(bodyBytes, 0, bodyBytes.Length);
            }

            // Hold an open FileShare.ReadWrite handle while appending a new line
            using (var readerHold = new FileStream(telPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
            {
                var store = new TelemetryStore(dir);
                store.RecordFinish(new TelemetryEvent
                {
                    Ts = "2026-12-20T10:10:00Z",
                    JobId = "b5",
                    Mode = "skeleton",
                    Status = "done",
                    SchemaVersion = 2,
                    NetCloudTokensSaved = 1400
                }, persistToDisk: true);

                var snap = store.BuildSnapshot("test", "localhost", true, new GpuInfo(), new List<OllamaModelInfo>());
                Assert.Equal(5000L, snap.TotalTokensSaved); // 3600 (BOM line1) + 1400 (b5)
            }

            // LocalAideUsageAdapter must also strip BOM and exclude bypass, synthetic, fallback
            var cache = new IncrementalCacheStore(dir);
            var adapter = new LocalAideUsageAdapter(telPath);
            var res = await adapter.CollectAsync(AppSettings.Default, cache, CancellationToken.None);
            Assert.Equal(5000L, res.Records.Sum(r => r.TotalTokens));
            Assert.Equal(2, res.Records.Sum(r => r.RequestCount)); // b1 + b5 only
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }

    [Fact]
    public void TelemetryStore_ExcludesPluginOverheadAndHonorsCallerHarness()
    {
        var dir = CreateTempDir("tel-overhead-caller");
        try
        {
            var store = new TelemetryStore(dir);
            store.RecordStart(new TelemetryEvent
            {
                JobId = "live-1",
                Slot = 0,
                Caller = "",
                CallerHarness = "cursor",
                CallerChatId = "chat-1",
                Mode = "files"
            });
            var live = store.BuildSnapshot("test", "localhost", true, new GpuInfo(), new List<OllamaModelInfo>());
            var job = Assert.Single(live.ActiveJobs);
            Assert.Equal("cursor", job.Caller);
            Assert.Equal(1, job.Slot);

            store.RecordFinish(new TelemetryEvent
            {
                Ts = DateTimeOffset.UtcNow.ToString("o"),
                JobId = "real-1",
                Mode = "files",
                Status = "done",
                SchemaVersion = 3,
                NetCloudTokensSaved = 1200,
                CacheHit = true
            }, persistToDisk: true);
            store.RecordFinish(new TelemetryEvent
            {
                Ts = DateTimeOffset.UtcNow.ToString("o"),
                JobId = "overhead-1",
                Mode = "project_guide",
                Status = "done",
                SchemaVersion = 3,
                PluginOverhead = true,
                NetCloudTokensSaved = 9999,
                CacheHit = true
            }, persistToDisk: true);

            var snap = store.BuildSnapshot("test", "localhost", true, new GpuInfo(), new List<OllamaModelInfo>());
            Assert.Equal(1200L, snap.TotalTokensSaved);
            Assert.Equal(1, snap.CacheHits);
            Assert.False(TelemetryStore.IsCountableForSavings(new TelemetryEvent
            {
                Mode = "routing",
                Status = "done",
                NetCloudTokensSaved = 500
            }));
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }

    [Fact]
    public void TelemetryStore_ReloadFromDisk_RetriesIncompleteTrailingLineAndConcurrentAppends()
    {
        var dir = CreateTempDir("tel-partial-line");
        try
        {
            string telPath = Path.Combine(dir, "telemetry.jsonl");
            var store = new TelemetryStore(dir);
            File.WriteAllText(telPath, "{\"ts\":\"2026-12-20T10:00:00Z\",\"jobId\":\"p1\",\"mode\":\"files\",\"status\":\"done\",\"schemaVersion\":2,\"netCloudTokensSaved\":100}\n{\"ts\":\"2026-12-20T10:01:00Z\",\"jobId\":\"p2\"");
            var snap1 = store.BuildSnapshot("test", "localhost", true, new GpuInfo(), new List<OllamaModelInfo>());
            Assert.Equal(1, snap1.TotalCalls);
            Assert.Equal(100L, snap1.TotalTokensSaved);

            File.AppendAllText(telPath, ",\"mode\":\"files\",\"status\":\"done\",\"schemaVersion\":2,\"netCloudTokensSaved\":50}\n");
            var snap2 = store.BuildSnapshot("test", "localhost", true, new GpuInfo(), new List<OllamaModelInfo>());
            Assert.Equal(2, snap2.TotalCalls);
            Assert.Equal(150L, snap2.TotalTokensSaved);

            File.AppendAllText(telPath, "{\"ts\":\"2026-12-20T10:02:00Z\",\"jobId\":\"p3\",\"mode\":\"files\",\"status\":\"done\",\"schemaVersion\":2,\"netCloudTokensSaved\":25}\n");
            store.RecordFinish(new TelemetryEvent
            {
                Ts = "2026-12-20T10:03:00Z",
                JobId = "p4",
                Mode = "files",
                Status = "done",
                SchemaVersion = 2,
                NetCloudTokensSaved = 10
            }, persistToDisk: true);
            var snap3 = store.BuildSnapshot("test", "localhost", true, new GpuInfo(), new List<OllamaModelInfo>());
            Assert.Equal(4, snap3.TotalCalls);
            Assert.Equal(185L, snap3.TotalTokensSaved);
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }

    [Fact]
    public void RouterHealthBodyLooksHealthy_RejectsOkFalseAndLoadingStatus()
    {
        Assert.True(LanStatsServer.RouterHealthBodyLooksHealthy("{\"ok\":true,\"status\":\"ok\"}"));
        Assert.False(LanStatsServer.RouterHealthBodyLooksHealthy("{\"ok\":false,\"status\":\"ok\"}"));
        Assert.False(LanStatsServer.RouterHealthBodyLooksHealthy("{\"status\":\"loading\"}"));
        Assert.True(LanStatsServer.RouterHealthBodyLooksHealthy("not-json"));
    }

    // ── 2. Main PC Host-Mode pin & Tailscale fallback tests ─────────────────

    [Fact]
    public async Task StatsPoller_DoesNotPromoteOnBareOllama11434_PromotesOnRouterHealthOrLoraDir()
    {
        // Simulate Main PC local Ollama returning 404 on /router/health
        using var ollamaMock = new TinyHttpServer(reqPath => ("404 Not Found", "404 page not found"));
        using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(2) };

        bool mainPcPromote = await StatsPoller.ShouldPromoteToHostModeAsync(
            http,
            $"{ollamaMock.BaseUrl}/router/health",
            hasLoraStateDir: () => false);
        Assert.False(mainPcPromote, "Main PC with local Ollama on :11434 must stay pinned in Client Mode");

        // Simulate ServerPC jstack-router returning {"ok":true,"router":"rust"}
        using var routerMock = new TinyHttpServer(reqPath =>
            reqPath == "/router/health"
                ? ("200 OK", "{\"ok\":true,\"router\":\"rust\",\"role\":\"serverpc\"}")
                : ("404 Not Found", "{}"));

        bool serverPcRouterPromote = await StatsPoller.ShouldPromoteToHostModeAsync(
            http,
            $"{routerMock.BaseUrl}/router/health",
            hasLoraStateDir: () => false);
        Assert.True(serverPcRouterPromote);

        // Simulate ServerPC where A:\qwen4-lora\state exists even before router boots
        bool serverPcDirPromote = await StatsPoller.ShouldPromoteToHostModeAsync(
            http,
            $"{ollamaMock.BaseUrl}/router/health",
            hasLoraStateDir: () => true);
        Assert.True(serverPcDirPromote);
    }

    [Fact]
    public void StatsPoller_ParseConfiguredHosts_RejectsTailscaleAndKeepsRfc1918Lan()
    {
        using var doc = JsonDocument.Parse("{\"hosts\":[\"192.168.1.50\",\"100.68.207.44\",\"8.8.8.8\"],\"tailscaleHost\":\"100.68.207.44\"}");
        var hosts = StatsPoller.ParseConfiguredHosts(doc.RootElement);
        Assert.Equal(new[] { "192.168.1.50" }, hosts);
    }

    // ── 3. Zero-token Slot-0 liveness health probe test ─────────────────────

    [Fact]
    public async Task OfloControlClient_RouterHealthProbe_UsesOnlyGetHealthEndpoints_ZeroPostChatOrApiTags()
    {
        var seenRequests = new List<string>();
        using var mock = new TinyHttpServer((method, path) =>
        {
            lock (seenRequests) seenRequests.Add($"{method} {path}");
            if (method == "GET" && path == "/v1/health")
                return ("200 OK", "{\"ok\":true,\"engine\":\"oflo-engine\"}");
            return ("500 Internal Server Error", "{\"error\":\"unexpected\"}");
        });

        int port = new Uri(mock.BaseUrl).Port;
        bool ok = await OfloControlClient.ProbeInferenceRouterHealthAsync("127.0.0.1", port, CancellationToken.None);

        Assert.True(ok);
        Assert.Contains("GET /v1/health", seenRequests);
        Assert.DoesNotContain(seenRequests, r => r.Contains("/api/chat", StringComparison.OrdinalIgnoreCase));
        Assert.DoesNotContain(seenRequests, r => r.Contains("/api/tags", StringComparison.OrdinalIgnoreCase));

        // Returns false if both /v1/health and /router/health return 503
        using var unhealthyMock = new TinyHttpServer((method, path) =>
            ("503 Service Unavailable", "{\"status\":\"loading\"}"));

        int badPort = new Uri(unhealthyMock.BaseUrl).Port;
        bool notOk = await OfloControlClient.ProbeInferenceRouterHealthAsync("127.0.0.1", badPort, CancellationToken.None);
        Assert.False(notOk);
    }

    // ── 4. OS-verified PID lock & /stats fields tests ───────────────────────

    [Fact]
    public void LanStatsServer_PidVerifiedLock_ChecksOsProcessAndRunLock_NeverStaticQuietHours()
    {
        var dir = CreateTempDir("pid-lock");
        var loraState = Path.Combine(dir, "lora-state");
        Directory.CreateDirectory(loraState);
        try
        {
            var store = new TelemetryStore(dir);
            using var srv = new LanStatsServer(store, port: 0, enableBackgroundServices: false)
            {
                LoraStateDirOverride = loraState
            };

            // Dead PID in training-status.json -> NOT locked (even if state says "running")
            File.WriteAllText(
                Path.Combine(loraState, "training-status.json"),
                "{\"state\":\"running\",\"pid\":99999999}",
                new UTF8Encoding(false));

            var deadSnap = srv.GetSnapshot();
            Assert.False(deadSnap.ActiveLocked);
            Assert.False(deadSnap.PidAlive);
            Assert.False(deadSnap.PausedForQuery);
            Assert.False(deadSnap.QuietHours);

            // Real OS-live PID (current test process) in training-status.json -> LOCKED
            File.WriteAllText(
                Path.Combine(loraState, "training-status.json"),
                $"{{\"state\":\"running\",\"pid\":{Environment.ProcessId}}}",
                new UTF8Encoding(false));

            var liveSnap = srv.GetSnapshot();
            Assert.True(liveSnap.ActiveLocked);
            Assert.True(liveSnap.PidAlive);
            Assert.False(liveSnap.PausedForQuery);

            // Clear training-status.json to idle, write real OS-live PID into run-lock.json -> STILL LOCKED
            File.WriteAllText(
                Path.Combine(loraState, "training-status.json"),
                "{\"state\":\"idle\",\"pid\":0}",
                new UTF8Encoding(false));
            File.WriteAllText(
                Path.Combine(loraState, "run-lock.json"),
                $"{{\"pid\":{Environment.ProcessId}}}",
                new UTF8Encoding(false));

            var runLockSnap = srv.GetSnapshot();
            Assert.True(runLockSnap.ActiveLocked);
            Assert.True(runLockSnap.PidAlive);

            // Verify serialized /stats JSON exposes activeLocked, pidAlive, pausedForQuery
            var json = JsonSerializer.Serialize(runLockSnap);
            using var doc = JsonDocument.Parse(json);
            Assert.True(doc.RootElement.GetProperty("activeLocked").GetBoolean());
            Assert.True(doc.RootElement.GetProperty("pidAlive").GetBoolean());
            Assert.False(doc.RootElement.GetProperty("pausedForQuery").GetBoolean());
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }

    // ── 5. Pause-for-query, touch-query, resume & idle watchdog tests ───────

    [Fact]
    public async Task LanStatsServer_PauseTouchAndIdleAutoResumeWatchdog_LifecycleWorksCleanly()
    {
        var dir = CreateTempDir("pause-watchdog");
        var loraState = Path.Combine(dir, "lora-state");
        Directory.CreateDirectory(loraState);
        try
        {
            var fakeNow = new DateTimeOffset(2026, 12, 20, 18, 0, 0, TimeSpan.Zero); // 02:00 Asia/Shanghai
            bool trainerPidAlive = true;
            bool routerBusy = false;
            var autoResumeCalls = new List<(bool AutoResume, bool Continuous)>();

            File.WriteAllText(
                Path.Combine(loraState, "continuous-mode.json"),
                "{\"continuousEnabled\":true}",
                new UTF8Encoding(false));
            File.WriteAllText(
                Path.Combine(loraState, "training-status.json"),
                "{\"state\":\"running\",\"stage\":\"train_lora\",\"pid\":4242,\"continuousEnabled\":true}",
                new UTF8Encoding(false));

            var store = new TelemetryStore(dir);
            using var srv = new LanStatsServer(store, port: 0, enableBackgroundServices: false)
            {
                LoraStateDirOverride = loraState,
                UtcNowOverride = () => fakeNow,
                ProcessAliveCheckOverride = pid => pid == 4242 && trainerPidAlive,
                RouterSlotsBusyProbeOverride = _ => Task.FromResult(routerBusy),
                TrainStartHandlerOverride = (autoResume, continuous) =>
                {
                    autoResumeCalls.Add((autoResume, continuous));
                    return ("200 OK", "{\"ok\":true,\"state\":\"running\"}");
                }
            };
            srv.Start();

            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(5) };
            var baseUrl = $"http://127.0.0.1:{srv.BoundPort}";

            // 1. POST /train/pause-for-query writes pause-for-query.json + stop-requested.flag WITHOUT disabling continuousEnabled
            using var pauseResp = await http.PostAsync(
                $"{baseUrl}/train/pause-for-query",
                new StringContent("{\"reason\":\"pluto-chat\",\"idleResumeSecs\":120}", Encoding.UTF8, "application/json"));
            Assert.Equal(HttpStatusCode.OK, pauseResp.StatusCode);

            Assert.True(File.Exists(Path.Combine(loraState, "pause-for-query.json")));
            Assert.True(File.Exists(Path.Combine(loraState, "stop-requested.flag")));
            using (var contDoc = JsonDocument.Parse(File.ReadAllText(Path.Combine(loraState, "continuous-mode.json"))))
            {
                Assert.True(contDoc.RootElement.GetProperty("continuousEnabled").GetBoolean());
            }

            // While trainer is still finishing its checkpoint (pid alive), watchdog must NOT resume yet
            fakeNow = fakeNow.AddSeconds(200);
            Assert.False(await srv.CheckIdleResumeOnceAsync());
            Assert.Empty(autoResumeCalls);

            // 2. Trainer finishes checkpoint and releases VRAM -> state paused_for_query, unlocked!
            trainerPidAlive = false;
            File.WriteAllText(
                Path.Combine(loraState, "training-status.json"),
                "{\"state\":\"paused_for_query\",\"pid\":0,\"continuousEnabled\":true}",
                new UTF8Encoding(false));

            var statsJson = await http.GetStringAsync($"{baseUrl}/stats");
            using (var statsDoc = JsonDocument.Parse(statsJson))
            {
                Assert.False(statsDoc.RootElement.GetProperty("activeLocked").GetBoolean());
                Assert.False(statsDoc.RootElement.GetProperty("pidAlive").GetBoolean());
                Assert.True(statsDoc.RootElement.GetProperty("pausedForQuery").GetBoolean());
            }

            // 3. POST /train/touch-query updates lastTouchUtc atomically
            fakeNow = fakeNow.AddSeconds(10);
            using var touchResp = await http.PostAsync(
                $"{baseUrl}/train/touch-query",
                new StringContent("{\"reason\":\"pluto-turn\"}", Encoding.UTF8, "application/json"));
            Assert.Equal(HttpStatusCode.OK, touchResp.StatusCode);
            var pauseStateAfterTouch = srv.ReadPauseForQueryState();
            Assert.NotNull(pauseStateAfterTouch);
            Assert.Equal(fakeNow.ToString("o"), pauseStateAfterTouch!.LastTouchUtc);

            // 4. Advance 110s (< 120s) -> watchdog stays idle
            fakeNow = fakeNow.AddSeconds(110);
            Assert.False(await srv.CheckIdleResumeOnceAsync());
            Assert.Empty(autoResumeCalls);

            // 5. Advance past 120s, but router slot is busy -> watchdog tracks activity and waits
            fakeNow = fakeNow.AddSeconds(20);
            routerBusy = true;
            Assert.False(await srv.CheckIdleResumeOnceAsync());
            Assert.Empty(autoResumeCalls);

            // 6. Router becomes idle, advance 119s -> still waiting; then +2s (121s >= 120s) -> auto-resumes!
            routerBusy = false;
            fakeNow = fakeNow.AddSeconds(119);
            Assert.False(await srv.CheckIdleResumeOnceAsync());
            Assert.Empty(autoResumeCalls);

            fakeNow = fakeNow.AddSeconds(2);
            Assert.True(await srv.CheckIdleResumeOnceAsync());
            Assert.Single(autoResumeCalls);
            Assert.Equal((true, true), autoResumeCalls[0]);
            Assert.False(File.Exists(Path.Combine(loraState, "pause-for-query.json")));
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }

    [Fact]
    public async Task LanStatsServer_WatchdogAndResume_HonorNightlyCutoffAndPausedRejectionsSafety()
    {
        var dir = CreateTempDir("pause-safety");
        var loraState = Path.Combine(dir, "lora-state");
        Directory.CreateDirectory(loraState);
        try
        {
            // 05:55 Asia/Shanghai = 21:55 UTC (past 05:50 nightly window end)
            var fakeNow = new DateTimeOffset(2026, 12, 20, 21, 55, 0, TimeSpan.Zero);
            var autoResumeCalls = new List<(bool AutoResume, bool Continuous)>();

            File.WriteAllText(
                Path.Combine(loraState, "pause-for-query.json"),
                JsonSerializer.Serialize(new PauseForQueryState
                {
                    PausedAtUtc = fakeNow.AddMinutes(-5).ToString("o"),
                    LastTouchUtc = fakeNow.AddMinutes(-5).ToString("o"),
                    Reason = "pluto",
                    IdleResumeSecs = 120,
                    WasContinuous = false,
                    WasInNightlyWindow = true
                }),
                new UTF8Encoding(false));
            File.WriteAllText(
                Path.Combine(loraState, "training-status.json"),
                "{\"state\":\"paused_for_query\",\"pid\":0}",
                new UTF8Encoding(false));

            var store = new TelemetryStore(dir);
            using var srv = new LanStatsServer(store, port: 0, enableBackgroundServices: false)
            {
                LoraStateDirOverride = loraState,
                UtcNowOverride = () => fakeNow,
                ProcessAliveCheckOverride = _ => false,
                RouterSlotsBusyProbeOverride = _ => Task.FromResult(false),
                TrainStartHandlerOverride = (autoResume, continuous) =>
                {
                    autoResumeCalls.Add((autoResume, continuous));
                    return ("200 OK", "{\"ok\":true}");
                }
            };

            // Past 05:50 local window end with wasContinuous=false -> disarms, does NOT resume
            Assert.False(await srv.CheckIdleResumeOnceAsync());
            Assert.Empty(autoResumeCalls);
            Assert.False(File.Exists(Path.Combine(loraState, "pause-for-query.json")));

            // paused_rejections must block both watchdog and manual /train/resume
            File.WriteAllText(
                Path.Combine(loraState, "training-status.json"),
                "{\"state\":\"paused_rejections\",\"loopHealth\":\"paused_rejections\",\"pid\":0}",
                new UTF8Encoding(false));
            File.WriteAllText(
                Path.Combine(loraState, "pause-for-query.json"),
                JsonSerializer.Serialize(new PauseForQueryState
                {
                    PausedAtUtc = fakeNow.AddMinutes(-5).ToString("o"),
                    LastTouchUtc = fakeNow.AddMinutes(-5).ToString("o"),
                    IdleResumeSecs = 60,
                    WasContinuous = true,
                    WasInNightlyWindow = false
                }),
                new UTF8Encoding(false));

            Assert.False(await srv.CheckIdleResumeOnceAsync());
            Assert.Empty(autoResumeCalls);

            var (resumeStatus, _) = srv.HandleTrainResume();
            Assert.StartsWith("409", resumeStatus);
            Assert.Empty(autoResumeCalls);

            // Clear paused_rejections and test explicit /train/resume
            File.WriteAllText(
                Path.Combine(loraState, "training-status.json"),
                "{\"state\":\"paused_for_query\",\"pid\":0}",
                new UTF8Encoding(false));
            var (okStatus, _) = srv.HandleTrainResume();
            Assert.StartsWith("200", okStatus);
            Assert.Single(autoResumeCalls);
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }

    // ── Minimal loopback HTTP mock for deterministic unit tests ─────────────

    private sealed class TinyHttpServer : IDisposable
    {
        private readonly TcpListener _listener;
        private readonly CancellationTokenSource _cts = new();
        private readonly Func<string, string, (string Status, string Body)> _handler;

        public string BaseUrl { get; }

        public TinyHttpServer(Func<string, (string Status, string Body)> pathHandler)
            : this((_, path) => pathHandler(path))
        {
        }

        public TinyHttpServer(Func<string, string, (string Status, string Body)> handler)
        {
            _handler = handler;
            _listener = new TcpListener(IPAddress.Loopback, 0);
            _listener.Start();
            int port = ((IPEndPoint)_listener.LocalEndpoint).Port;
            BaseUrl = $"http://127.0.0.1:{port}";
            _ = Task.Run(() => LoopAsync(_cts.Token));
        }

        private async Task LoopAsync(CancellationToken ct)
        {
            while (!ct.IsCancellationRequested)
            {
                try
                {
                    var client = await _listener.AcceptTcpClientAsync(ct);
                    _ = Task.Run(() => ServeAsync(client, ct), ct);
                }
                catch
                {
                    break;
                }
            }
        }

        private async Task ServeAsync(TcpClient client, CancellationToken ct)
        {
            using (client)
            {
                try
                {
                    using var stream = client.GetStream();
                    var req = await LanStatsServer.ReadHttpRequestAsync(stream, ct, TimeSpan.FromSeconds(2));
                    if (req.Outcome != LanStatsServer.HttpReadOutcome.Ok) return;
                    var (status, body) = _handler(req.Method, req.Path);
                    var bodyBytes = Encoding.UTF8.GetBytes(body);
                    var hdr = $"HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {bodyBytes.Length}\r\nConnection: close\r\n\r\n";
                    var hdrBytes = Encoding.ASCII.GetBytes(hdr);
                    await stream.WriteAsync(hdrBytes, 0, hdrBytes.Length, ct);
                    await stream.WriteAsync(bodyBytes, 0, bodyBytes.Length, ct);
                }
                catch { }
            }
        }

        public void Dispose()
        {
            _cts.Cancel();
            try { _listener.Stop(); } catch { }
            _cts.Dispose();
        }
    }
}
