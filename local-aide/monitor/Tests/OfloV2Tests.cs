using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Services.Collectors;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class OfloV2Tests : IDisposable
{
    private readonly string _root;

    public OfloV2Tests()
    {
        _root = Path.Combine(Path.GetTempPath(), $"oflo-v2-tests-{Guid.NewGuid():N}");
        Directory.CreateDirectory(_root);
    }

    public void Dispose()
    {
        try { if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true); } catch { }
    }

    private string MakeSubdir(string name)
    {
        string d = Path.Combine(_root, name);
        Directory.CreateDirectory(d);
        return d;
    }

    // -------------------------------------------------------------------------
    // BUG 1: LanRouteGuard preserves RFC1918 LAN hosts & resolved-endpoint.json
    //        when Role == Client && LanHost == null; Unpair preserves LastKnownLanHost
    // -------------------------------------------------------------------------

    [Fact]
    public void Bug1_LanRouteGuard_PreservesExistingRfc1918HostsAndEndpointCacheWhenClientUnpaired()
    {
        string baseDir = MakeSubdir("bug1");
        string localAideDir = Path.Combine(baseDir, "local-aide");
        string stateDir = Path.Combine(localAideDir, "state");
        string repoDir = Path.Combine(baseDir, "repo");
        Directory.CreateDirectory(stateDir);
        Directory.CreateDirectory(repoDir);

        string localCfgPath = Path.Combine(localAideDir, "config.json");
        string jstackLocalPath = Path.Combine(repoDir, "jstack.local.json");
        string resolvedEndpointPath = Path.Combine(stateDir, "resolved-endpoint.json");

        File.WriteAllText(localCfgPath, "{\"hosts\":[\"192.168.50.10\",\"127.0.0.1\"],\"model\":\"qwen4-35b-a3b:iq4xs\"}");
        File.WriteAllText(jstackLocalPath, "{\"localAide\":{\"lanHosts\":[\"192.168.50.10\",\"127.0.0.1\"],\"model\":\"qwen4-35b-a3b:iq4xs\"}}");
        File.WriteAllText(resolvedEndpointPath, "{\"host\":\"192.168.50.10\",\"port\":11434}");

        var store = new OfloConfigStore(stateDir, repoDir);
        var unpairedClient = OfloConfig.Default with
        {
            Role = OfloRole.Client,
            LanHost = null
        };
        store.SaveConfig(unpairedClient, projectCompatFiles: true);

        // resolved-endpoint.json MUST survive when unpaired client saves
        Assert.True(File.Exists(resolvedEndpointPath), "LanRouteGuard must NOT delete resolved-endpoint.json when Client is unpaired.");

        var cfgObj = JsonNode.Parse(File.ReadAllText(localCfgPath)) as JsonObject;
        var hosts = cfgObj!["hosts"]!.AsArray().Select(n => n!.GetValue<string>()).ToList();
        Assert.Contains("192.168.50.10", hosts);

        var jLocal = JsonNode.Parse(File.ReadAllText(jstackLocalPath)) as JsonObject;
        var lanHosts = jLocal!["localAide"]!["lanHosts"]!.AsArray().Select(n => n!.GetValue<string>()).ToList();
        Assert.Contains("192.168.50.10", lanHosts);

        // Pair -> Unpair preserves LastKnownLanHost
        var paired = unpairedClient with
        {
            LanHost = new LanHostBinding("192.168.50.10", "GPU-SERVER", 11434, 11435, DateTimeOffset.UtcNow)
        };
        store.SaveConfig(paired, projectCompatFiles: true);
        var afterUnpair = store.UnpairClient(projectCompatFiles: true);
        Assert.Null(afterUnpair.LanHost);
        Assert.NotNull(afterUnpair.LastKnownLanHost);
        Assert.Equal("192.168.50.10", afterUnpair.LastKnownLanHost!.Ip);
    }

    // -------------------------------------------------------------------------
    // BUG 2: ResolveEngineTargetMode & ClientUnpaired gate
    // -------------------------------------------------------------------------

    [Fact]
    public async Task Bug2_ClientUnpairedGate_ResolvesTargetModesAndBlocksLocalEngineApply()
    {
        string stateDir = MakeSubdir("bug2");
        var store = new OfloConfigStore(stateDir);

        var localCfg = OfloConfig.Default with { Role = OfloRole.Standalone };
        var hostCfg = OfloConfig.Default with { Role = OfloRole.Host };
        var unpairedCfg = OfloConfig.Default with { Role = OfloRole.Client, LanHost = null };
        var pairedCfg = OfloConfig.Default with
        {
            Role = OfloRole.Client,
            LanHost = new LanHostBinding("10.0.0.5", "GPU-HOST", 11434, 11435, DateTimeOffset.UtcNow)
        };

        Assert.Equal(EngineTargetMode.LocalEngine, OfloConfigStore.ResolveEngineTargetMode(localCfg));
        Assert.Equal(EngineTargetMode.LocalEngine, OfloConfigStore.ResolveEngineTargetMode(hostCfg));
        Assert.Equal(EngineTargetMode.ClientUnpaired, OfloConfigStore.ResolveEngineTargetMode(unpairedCfg));
        Assert.Equal(EngineTargetMode.ClientPaired, OfloConfigStore.ResolveEngineTargetMode(pairedCfg));

        store.SaveConfig(unpairedCfg, projectCompatFiles: false);
        var catalog = new OllamaCatalogService(store);
        var orch = new EngineOrchestratorService(store, catalog);
        var res = await orch.ApplyModelAndSlotsAsync("qwen2.5-coder:14b", SlotAllocationMode.Auto, 4);

        Assert.False(res.Ok);
        Assert.Equal("client_unpaired", res.ErrorDetail);
    }

    // -------------------------------------------------------------------------
    // BUG 3: OllamaCatalogService upfront check, HTTP /api/pull NDJSON streaming,
    //        and >64 KB stdout/stderr pipe draining without deadlock
    // -------------------------------------------------------------------------

    [Fact]
    public void Bug3_OllamaPull_FailsFastWhenOllamaExecutableMissing()
    {
        var store = new OfloConfigStore(MakeSubdir("bug3-missing"));
        var catalog = new OllamaCatalogService(store)
        {
            OllamaExeResolverOverride = () => null
        };

        bool started = catalog.TryStartPullModel("qwen2.5-coder:7b", out string err);
        Assert.False(started);
        Assert.Contains("ollama.exe", err, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(false, catalog.GetPullState().Succeeded);
    }

    [Fact]
    public async Task Bug3_OllamaPull_StreamsHttpNdjsonProgressAndUpdatesPullState()
    {
        var store = new OfloConfigStore(MakeSubdir("bug3-ndjson"));
        var catalog = new OllamaCatalogService(store);

        var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        try
        {
            int port = ((IPEndPoint)listener.LocalEndpoint).Port;

            var serverTask = Task.Run(async () =>
            {
                using var client = await listener.AcceptTcpClientAsync();
                using var stream = client.GetStream();
                var buf = new byte[4096];
                _ = await stream.ReadAsync(buf);

                string ndjson =
                    "{\"status\":\"pulling manifest\"}\n" +
                    "{\"status\":\"pulling sha256:abc\",\"total\":10000000,\"completed\":2500000}\n" +
                    "{\"status\":\"pulling sha256:abc\",\"total\":10000000,\"completed\":7500000}\n" +
                    "{\"status\":\"verifying sha256 digest\"}\n" +
                    "{\"status\":\"success\"}\n";

                byte[] bodyBytes = Encoding.UTF8.GetBytes(ndjson);
                string headers =
                    "HTTP/1.1 200 OK\r\n" +
                    "Content-Type: application/x-ndjson\r\n" +
                    $"Content-Length: {bodyBytes.Length}\r\n" +
                    "Connection: close\r\n\r\n";
                byte[] headerBytes = Encoding.ASCII.GetBytes(headers);
                await stream.WriteAsync(headerBytes);
                await stream.WriteAsync(bodyBytes);
                await stream.FlushAsync();
            });

            catalog.PullApiBaseUrlOverride = $"http://127.0.0.1:{port}";
            await catalog.RunIsolatedPullAsync("qwen2.5-coder:7b", null, CancellationToken.None);
            await serverTask;
        }
        finally
        {
            listener.Stop();
        }

        var state = catalog.GetPullState();
        Assert.False(state.InProgress);
        Assert.Equal(true, state.Succeeded);
        Assert.Equal(10_000_000L, state.TotalBytes);
        Assert.Equal(10_000_000L, state.CompletedBytes);
        Assert.Equal(100.0, state.ProgressPct);
        Assert.Equal("success", state.Phase);
    }

    [Fact]
    public async Task Bug3_OllamaDaemonPipeDrain_HandlesOver64KbOutputWithoutDeadlock()
    {
        var store = new OfloConfigStore(MakeSubdir("bug3-pipe"));
        var catalog = new OllamaCatalogService(store);

        // Emit >128 KB across stdout & stderr via cmd/powershell to verify zero 64 KB pipe deadlock
        var psi = new ProcessStartInfo
        {
            FileName = "powershell.exe",
            Arguments = "-NoProfile -NonInteractive -Command \"$line = 'X' * 500; for ($i=0; $i -lt 160; $i++) { Write-Output $line; [Console]::Error.WriteLine($line) }\"",
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true
        };

        using var proc = Process.Start(psi)!;
        catalog.AttachDaemonPipeDrain(proc);

        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(10));
        await proc.WaitForExitAsync(cts.Token);

        Assert.True(proc.HasExited);
        Assert.Equal(0, proc.ExitCode);
        Assert.NotEmpty(catalog.GetRecentDaemonLogs());
        Assert.True(catalog.GetRecentDaemonLogs().Count <= 80);
    }

    // -------------------------------------------------------------------------
    // BUG 4: Canonical SHA-256 idempotent ConfigVersion & Remote Host Merge
    // -------------------------------------------------------------------------

    [Fact]
    public void Bug4_CanonicalHashAndSaveConfig_IdempotentWhenOnlyVolatileFieldsDiffer()
    {
        var store = new OfloConfigStore(MakeSubdir("bug4"));
        var baseCfg = OfloConfig.Default with
        {
            Role = OfloRole.Host,
            ActiveModel = ActiveModelSelection.Empty with { Tag = "qwen2.5-coder:14b" },
            Training = TrainingSelectionConfig.Default with
            {
                LastAdvisorSnapshot = new TrainingAdvisorRecommendation(
                    TrainingMethod.Sft, 0.9, "SFT", "Good fit", Array.Empty<string>(),
                    new Dictionary<string, MethodFeasibility>(), DateTimeOffset.UtcNow.AddMinutes(-10))
            }
        };

        var (saved1, changed1) = store.SaveConfig(baseCfg, projectCompatFiles: false);
        Assert.True(changed1);
        long v1 = saved1.ConfigVersion;

        // Mutate ONLY volatile fields (ConfigVersion, UpdatedUtc, EvaluatedUtc)
        var volatileOnly = saved1 with
        {
            UpdatedUtc = DateTimeOffset.UtcNow.AddHours(2),
            Training = saved1.Training with
            {
                LastAdvisorSnapshot = saved1.Training.LastAdvisorSnapshot! with
                {
                    EvaluatedUtc = DateTimeOffset.UtcNow.AddHours(2)
                }
            }
        };

        Assert.Equal(
            OfloConfigCanonicalizer.ComputeCanonicalHash(saved1),
            OfloConfigCanonicalizer.ComputeCanonicalHash(volatileOnly));

        var (saved2, changed2) = store.SaveConfig(volatileOnly, projectCompatFiles: false);
        Assert.False(changed2);
        Assert.Equal(v1, saved2.ConfigVersion);

        // Real semantic change bumps ConfigVersion by 1
        var semantic = saved2 with { ActiveModel = saved2.ActiveModel with { Tag = "qwen4-35b-a3b:iq4xs" } };
        var (saved3, changed3) = store.SaveConfig(semantic, projectCompatFiles: false);
        Assert.True(changed3);
        Assert.Equal(v1 + 1, saved3.ConfigVersion);

        // MergeRemoteHostConfig preserves Client-local Role, LanHost, LastKnownLanHost, ConnectedHarnesses
        var clientLocal = OfloConfig.Default with
        {
            ConfigVersion = 2,
            Role = OfloRole.Client,
            LanHost = new LanHostBinding("192.168.1.25", "GPU-BOX", 11434, 11435, DateTimeOffset.UtcNow),
            LastKnownLanHost = new LanHostBinding("192.168.1.25", "GPU-BOX", 11434, 11435, DateTimeOffset.UtcNow),
            ConnectedHarnesses = new List<string> { "vscode", "cursor" }
        };
        var remoteHost = saved3 with { Role = OfloRole.Host, ConfigVersion = 9, ConnectedHarnesses = new List<string> { "antigravity" } };
        var merged = OfloConfigStore.MergeRemoteHostConfig(clientLocal, remoteHost);

        Assert.Equal(OfloRole.Client, merged.Role);
        Assert.Equal("192.168.1.25", merged.LanHost!.Ip);
        Assert.Equal("192.168.1.25", merged.LastKnownLanHost!.Ip);
        Assert.Equal(new[] { "cursor", "vscode" }, merged.ConnectedHarnesses);
        Assert.Equal("qwen4-35b-a3b:iq4xs", merged.ActiveModel.Tag);
        Assert.Equal(9, merged.ConfigVersion);
    }

    // -------------------------------------------------------------------------
    // BUG 5: Coalesced StatsPoller.RequestSync queues single follow-up pass
    // -------------------------------------------------------------------------

    [Fact]
    public async Task Bug5_StatsPoller_RequestSyncCoalescesConcurrentClicksIntoSingleFollowUpPass()
    {
        string stateDir = MakeSubdir("bug5");
        var store = new TelemetryStore(stateDir);
        var cfgStore = new OfloConfigStore(stateDir);
        using var poller = new StatsPoller(store, cfgStore);

        int pollCount = 0;
        int forceRefreshCount = 0;
        var firstEntered = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var releaseFirst = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);

        poller.ForceRefreshRequested += () => Interlocked.Increment(ref forceRefreshCount);
        poller.PollOverrideAsync = async ct =>
        {
            int n = Interlocked.Increment(ref pollCount);
            if (n == 1)
            {
                firstEntered.TrySetResult(true);
                await releaseFirst.Task;
            }
            return new StatsSnapshot { SourceKind = SnapshotSourceKind.Local, Source = $"pass-{n}" };
        };

        var p1 = poller.PollOnceAsync();
        await firstEntered.Task;

        // Fire 3 rapid manual refresh clicks while pass 1 is still running
        var s1 = poller.RequestSyncAsync(forceRefresh: true);
        var s2 = poller.RequestSyncAsync(forceRefresh: true);
        var s3 = poller.RequestSyncAsync(forceRefresh: true);

        releaseFirst.TrySetResult(true);
        await Task.WhenAll(p1, s1, s2, s3);

        Assert.Equal(2, pollCount); // Pass 1 + exactly 1 coalesced follow-up pass
        Assert.Equal(1, forceRefreshCount);
        Assert.Equal("pass-2", poller.Latest.Source);
    }

    // -------------------------------------------------------------------------
    // BUG 6: ActiveJob Caller/CallerModel/CallerChatId propagation, SourceKind,
    //        and /server-mode/{status,apply,restore} + ServerMode metrics parsing
    // -------------------------------------------------------------------------

    [Fact]
    public async Task Bug6_ActiveJobPropagation_SourceKind_AndServerModeMetrics()
    {
        string stateDir = MakeSubdir("bug6");
        var pricing = new ModelPricingService(stateDir);
        var store = new TelemetryStore(stateDir, pricing);

        store.RecordStart(new TelemetryEvent
        {
            JobId = "job-42",
            Slot = 2,
            SourceHost = "DEV-LAPTOP",
            Caller = "claude",
            CallerModel = "claude-opus-4-6",
            CallerChatId = "chat-xyz-99",
            Mode = "investigate",
            Summary = "Analyzing router"
        });
        store.RecordTick(new TelemetryEvent
        {
            JobId = "job-42",
            TokensPerSec = 94.5
        });

        var snap = store.BuildSnapshot("lan-host", "192.168.1.9", true, new GpuInfo(), new List<OllamaModelInfo>());
        var job = Assert.Single(snap.ActiveJobs);
        Assert.Equal("claude", job.Caller);
        Assert.Equal("claude-opus-4-6", job.CallerModel);
        Assert.Equal("chat-xyz-99", job.CallerChatId);
        Assert.Equal(94.5, job.LiveTps);

        // SourceKind replaces hardcoded "serverpc" prefix check
        Assert.True(StatsPoller.IsRemoteHostSnapshot(new StatsSnapshot { Source = "any-custom-name", SourceKind = SnapshotSourceKind.RemoteLanHost }));
        Assert.False(StatsPoller.IsRemoteHostSnapshot(new StatsSnapshot { Source = "any-custom-name", SourceKind = SnapshotSourceKind.Local }));

        // Finish propagates caller metadata & stamps Telemetry v3 pricing immutably
        store.RecordFinish(new TelemetryEvent
        {
            JobId = "job-42",
            Slot = 2,
            Mode = "investigate",
            PromptTokens = 10_000,
            CompletionTokens = 1_000,
            NetCloudTokensSaved = 9_000,
            Status = "done"
        }, persistToDisk: true);

        var finished = store.GetRecentEventsSnapshot(5).First(e => e.JobId == "job-42");
        Assert.Equal("claude", finished.Caller);
        Assert.Equal("claude-opus-4-6", finished.CallerModel);
        Assert.Equal("chat-xyz-99", finished.CallerChatId);
        Assert.Equal(3, finished.SchemaVersion);
        Assert.Equal(15.0m, finished.ResolvedInputPer1M);
        Assert.Equal(75.0m, finished.ResolvedOutputPer1M);
        Assert.Equal(1.5m, finished.ResolvedCacheReadPer1M);
        Assert.True(finished.AvoidedCloudUsd > 0m);

        // ServerModeController parses V2 real before/after reclaimed metrics
        string stateJson = @"{
            ""schemaVersion"": 2,
            ""phase"": ""ServerModeSafe"",
            ""enabled"": true,
            ""activeProfile"": ""Safe"",
            ""metrics"": {
                ""beforeRamUsedMb"": 16200,
                ""afterRamUsedMb"": 12800,
                ""ramReclaimedMb"": 3400,
                ""cpuDeltaPct"": -11.4,
                ""gpuVramFreedMb"": 1250,
                ""processesTrimmedCount"": 14,
                ""servicesSuspendedCount"": 7,
                ""activePowerPlan"": ""Ultimate Performance""
            }
        }";
        var smSnap = ServerModeController.ParseStateJson(stateJson);
        Assert.Equal(ServerModePhase.ServerModeSafe, smSnap.ParsedPhase);
        Assert.Equal(3400, smSnap.RamReclaimedMb);
        Assert.Equal(-11.4, smSnap.CpuDeltaPct);
        Assert.Equal(1250, smSnap.GpuVramFreedMb);
        Assert.Equal(14, smSnap.ProcessesTrimmedCount);
        Assert.Equal(7, smSnap.ServicesSuspendedCount);
        Assert.Equal("Ultimate Performance", smSnap.ActivePowerPlan);

        // LanStatsServer exposes /server-mode/apply and /server-mode/restore cleanly
        var fakeExec = new FakeServerModeExecutor();
        var smCtrl = new ServerModeController(fakeExec, stateDirOverride: stateDir);
        using var lanSrv = new LanStatsServer(store, port: 0, enableBackgroundServices: false)
        {
            ServerModeController = smCtrl
        };
        var (stApply, _) = await lanSrv.HandleServerModeApplyBodyAsync("{\"profile\":\"DedicatedAI\"}", CancellationToken.None);
        Assert.StartsWith("200", stApply);
        Assert.Equal(ServerModeActionKind.ApplyDedicatedAI, fakeExec.LastAction);

        var (stRestore, _) = await lanSrv.HandleServerModeRestoreBodyAsync("{\"revertBootTier\":true}", CancellationToken.None);
        Assert.StartsWith("200", stRestore);
        Assert.Equal(ServerModeActionKind.RestoreFull, fakeExec.LastAction);
    }

    private sealed class FakeServerModeExecutor : IServerModeExecutor
    {
        public ServerModeActionKind LastAction { get; private set; }
        public Task<ServerModeOperationResult> ExecuteAsync(
            ServerModeActionKind action, string? toolkitRoot, string stateDir, bool helperInstalled, CancellationToken ct)
        {
            LastAction = action;
            return Task.FromResult(new ServerModeOperationResult
            {
                Ok = true,
                Action = action.ToString(),
                ExitCode = 0,
                Summary = $"Executed {action}"
            });
        }
    }

    // -------------------------------------------------------------------------
    // Configurable Training Schedule Window (same-day, overnight, weekdays, pause)
    // -------------------------------------------------------------------------

    [Fact]
    public async Task TrainingSchedule_SameDayOvernightWeekdayAndPauseOnQuery()
    {
        var sameDay = new TrainingScheduleConfig
        {
            Enabled = true,
            StartTimeLocal = "08:00",
            EndTimeLocal = "12:00",
            DaysOfWeek = new List<string> { "Mon", "Tue", "Wed", "Thu", "Fri" },
            PauseOnActiveQuery = true
        };

        // Monday 2026-12-21
        Assert.False(TrainingScheduleEvaluator.IsWithinWindow(sameDay, new DateTime(2026, 12, 21, 7, 59, 0)));
        Assert.True(TrainingScheduleEvaluator.IsWithinWindow(sameDay, new DateTime(2026, 12, 21, 8, 0, 0)));   // inclusive start
        Assert.True(TrainingScheduleEvaluator.IsWithinWindow(sameDay, new DateTime(2026, 12, 21, 11, 59, 0)));
        Assert.False(TrainingScheduleEvaluator.IsWithinWindow(sameDay, new DateTime(2026, 12, 21, 12, 0, 0))); // exclusive end
        // Saturday 2026-12-26 excluded
        Assert.False(TrainingScheduleEvaluator.IsWithinWindow(sameDay, new DateTime(2026, 12, 26, 10, 0, 0)));

        // Overnight midnight-wrapping 22:00-06:00 on Friday ONLY -> runs Friday 22:00 through Saturday 05:59!
        var overnight = new TrainingScheduleConfig
        {
            Enabled = true,
            StartTimeLocal = "22:00",
            EndTimeLocal = "06:00",
            DaysOfWeek = new List<string> { "Fri" },
            PauseOnActiveQuery = true
        };
        Assert.False(TrainingScheduleEvaluator.IsWithinWindow(overnight, new DateTime(2026, 12, 25, 21, 59, 0))); // Fri 21:59
        Assert.True(TrainingScheduleEvaluator.IsWithinWindow(overnight, new DateTime(2026, 12, 25, 22, 0, 0)));   // Fri 22:00
        Assert.True(TrainingScheduleEvaluator.IsWithinWindow(overnight, new DateTime(2026, 12, 26, 2, 30, 0)));   // Sat 02:30 (prev day = Fri!)
        Assert.False(TrainingScheduleEvaluator.IsWithinWindow(overnight, new DateTime(2026, 12, 26, 6, 0, 0)));   // Sat 06:00 exclusive
        Assert.False(TrainingScheduleEvaluator.IsWithinWindow(overnight, new DateTime(2026, 12, 26, 23, 0, 0)));  // Sat 23:00 not enabled

        // Status string check
        var activeStatus = TrainingScheduleEvaluator.EvaluateStatus(overnight, new DateTime(2026, 12, 26, 2, 0, 0));
        Assert.True(activeStatus.Active);
        Assert.Equal(4 * 3600, activeStatus.RemainingSeconds);
        Assert.Contains("Active now", activeStatus.NextStartLabel);

        // Supervisor transitions via TrainingOrchestratorService
        string stateDir = MakeSubdir("sched-orch");
        string trainDir = MakeSubdir("sched-train");
        File.WriteAllText(Path.Combine(trainDir, "config.json"), "{}");

        var store = new OfloConfigStore(stateDir);
        store.SaveConfig(OfloConfig.Default with
        {
            Role = OfloRole.Host,
            TrainingDir = trainDir,
            Training = TrainingSelectionConfig.Default with
            {
                Schedule = sameDay,
                AutoDatasetPacks = true,
                AutoPackRationale = "AUTO selected 60% Coding / 40% General"
            }
        }, projectCompatFiles: true);

        // Verify training config.json projection matches Python continuous_trainer.py keys!
        var projJson = JsonNode.Parse(File.ReadAllText(Path.Combine(trainDir, "config.json"))) as JsonObject;
        Assert.True(projJson!["schedule_enabled"]!.GetValue<bool>());
        Assert.Equal("08:00", projJson["window_start_local"]!.GetValue<string>());
        Assert.Equal("12:00", projJson["window_end_local"]!.GetValue<string>());
        Assert.True(projJson["pause_on_active_query"]!.GetValue<bool>());
        Assert.True(projJson["auto_dataset_packs"]!.GetValue<bool>());
        Assert.Equal("08:00", projJson["schedule"]!["startTimeLocal"]!.GetValue<string>());

        var orch = new TrainingOrchestratorService(store);
        int starts = 0, pauses = 0, resumes = 0, stops = 0;
        orch.StartTrainingCallback = _ => { starts++; return Task.FromResult(true); };
        orch.PauseForQueryCallback = _ => { pauses++; return Task.FromResult(true); };
        orch.ResumeFromQueryCallback = _ => { resumes++; return Task.FromResult(true); };
        orch.StopTrainingCallback = (_, _) => { stops++; return Task.FromResult(true); };

        var a1 = await orch.EvaluateScheduleSupervisorTickAsync(false, false, new DateTime(2026, 12, 21, 9, 0, 0));
        var a2 = await orch.EvaluateScheduleSupervisorTickAsync(true, true, new DateTime(2026, 12, 21, 9, 5, 0));
        var a3 = await orch.EvaluateScheduleSupervisorTickAsync(false, false, new DateTime(2026, 12, 21, 9, 10, 0));
        var a4 = await orch.EvaluateScheduleSupervisorTickAsync(false, true, new DateTime(2026, 12, 21, 12, 1, 0));

        Assert.Equal(ScheduleSupervisorAction.StartTraining, a1);
        Assert.Equal(ScheduleSupervisorAction.PauseForQuery, a2);
        Assert.Equal(ScheduleSupervisorAction.ResumeFromQuery, a3);
        Assert.Equal(ScheduleSupervisorAction.StopTrainingAndRestoreInference, a4);
        Assert.Equal(1, starts);
        Assert.Equal(1, pauses);
        Assert.Equal(1, resumes);
        Assert.Equal(1, stops);
    }

    // -------------------------------------------------------------------------
    // 14 Embedded Harnesses, WCAG >= 4.5:1 Contrast, Path Expansion, JSON/JSONC/TOML/YAML
    // -------------------------------------------------------------------------

    [Fact]
    public async Task EmbeddedHarnessesV2_LoadsAll14_PassesWcagContrast_AndConnectsAllFormats()
    {
        string baseDir = MakeSubdir("harnesses14");
        string stateDir = Path.Combine(baseDir, "state");
        string emptyRepo = Path.Combine(baseDir, "empty-repo"); // NO harnesses.json on disk -> proves embedded resource loads!
        string home = Path.Combine(baseDir, "home");
        string appData = Path.Combine(baseDir, "roaming");
        string localAppData = Path.Combine(baseDir, "local");
        Directory.CreateDirectory(stateDir);
        Directory.CreateDirectory(emptyRepo);
        Directory.CreateDirectory(Path.Combine(home, ".codex"));
        Directory.CreateDirectory(Path.Combine(home, ".continue"));
        Directory.CreateDirectory(Path.Combine(appData, "Zed"));
        Directory.CreateDirectory(Path.Combine(appData, "Code", "User", "globalStorage", "kilocode.kilo-code"));

        var store = new OfloConfigStore(stateDir, emptyRepo);
        var env = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            ["USERPROFILE"] = home,
            ["APPDATA"] = appData,
            ["LOCALAPPDATA"] = localAppData,
            ["PATH"] = ""
        };
        var reg = new HarnessRegistryService(store)
        {
            EnvVarOverride = k => env.TryGetValue(k, out var v) ? v : null
        };

        var doc = reg.LoadRegistry();
        Assert.Equal(2, doc.SchemaVersion);
        Assert.Equal(14, doc.Harnesses.Count);

        string[] expectedIds =
        {
            "antigravity", "cursor", "claude", "codex", "vscode", "windsurf",
            "cline", "opencode", "roocode", "continue", "aider", "zed", "gemini-cli", "kilocode"
        };
        foreach (string id in expectedIds)
            Assert.Contains(doc.Harnesses, h => h.Id == id);

        // Verify WCAG 2.1 AA contrast >= 4.5:1 for EVERY harness on dark (#111318) and light (#FFFFFF) surfaces!
        foreach (var h in doc.Harnesses)
        {
            double darkRatio = OrthogonalConnectorRouter.ComputeContrastRatio(h.AccentColorDark, "#111318");
            double lightRatio = OrthogonalConnectorRouter.ComputeContrastRatio(h.AccentColorLight, "#FFFFFF");
            Assert.True(darkRatio >= 4.5, $"Harness '{h.Id}' dark accent {h.AccentColorDark} contrast {darkRatio:0.00} < 4.5");
            Assert.True(lightRatio >= 4.5, $"Harness '{h.Id}' light accent {h.AccentColorLight} contrast {lightRatio:0.00} < 4.5");
        }

        // Verify path template expansion
        Assert.Equal(Path.Combine(home, ".continue"), reg.ExpandPathTemplate("{home}/.continue", ""));
        Assert.Equal(Path.Combine(appData, "Zed", "settings.json"), reg.ExpandPathTemplate("{appData}/Zed/settings.json", ""));
        Assert.Equal(Path.Combine(localAppData, "Zed", "threads"), reg.ExpandPathTemplate("%LOCALAPPDATA%/Zed/threads", ""));

        // Connect TOML (codex - direct since emptyRepo has no install.mjs), YAML (continue), JSONC (zed), JSON (kilocode)
        File.WriteAllText(Path.Combine(appData, "Zed", "settings.json"), "{\n  // Zed user comment\n  \"theme\": \"One Dark\",\n}\n");
        foreach (string id in new[] { "codex", "continue", "zed", "kilocode" })
        {
            var r = await reg.ConnectHarnessAsync(id);
            Assert.True(r.Ok, $"{id}: {r.Message}");
            var ver = await reg.VerifyHarnessAsync(id);
            Assert.True(ver.Ok, $"{id} verify: {ver.Message}");
        }

        var cfgAfter = store.Load();
        Assert.Contains("codex", cfgAfter.ConnectedHarnesses);
        Assert.Contains("continue", cfgAfter.ConnectedHarnesses);
        Assert.Contains("zed", cfgAfter.ConnectedHarnesses);
        Assert.Contains("kilocode", cfgAfter.ConnectedHarnesses);

        // Surgical disconnect preserves user theme in Zed & updates ConnectedHarnesses
        var discZed = await reg.DisconnectHarnessAsync("zed");
        Assert.True(discZed.Ok);
        string zedAfter = File.ReadAllText(Path.Combine(appData, "Zed", "settings.json"));
        Assert.Contains("\"One Dark\"", zedAfter);
        Assert.DoesNotContain("local-aide", zedAfter);
        Assert.DoesNotContain("zed", store.Load().ConnectedHarnesses);
    }

    // -------------------------------------------------------------------------
    // 4-tier Future-Proof ModelPricingService
    // -------------------------------------------------------------------------

    [Fact]
    public void ModelPricingService_FourTierFutureProofResolutionAndImmutableStamping()
    {
        string stateDir = MakeSubdir("pricing");
        var svc = new ModelPricingService(stateDir);
        Assert.True(svc.BaselineModelCount >= 30);

        // Tier 3 structured future (family, tier) matcher -> claude-opus-5-5, gpt-6-mini, gemini-3.5-pro, deepseek-r2
        var opus55 = svc.Resolve("claude-opus-5-5");
        Assert.Equal(PricingSource.EmbeddedBaseline, opus55.Source);
        Assert.Equal(PricingMatchKind.FamilyLatest, opus55.MatchKind);
        Assert.Equal(15.0m, opus55.Rate.UncachedInputPer1M);
        Assert.Equal(75.0m, opus55.Rate.OutputPer1M);
        Assert.Equal(1.5m, opus55.Rate.CacheReadPer1M);

        var gpt6Mini = svc.Resolve("gpt-6-mini-2027-01-15");
        Assert.Equal(PricingMatchKind.FamilyLatest, gpt6Mini.MatchKind);
        Assert.Equal(0.25m, gpt6Mini.Rate.UncachedInputPer1M);
        Assert.Equal(0.025m, gpt6Mini.Rate.CacheReadPer1M);

        var gem35 = svc.Resolve("google/gemini-3.5-pro-preview");
        Assert.Equal(PricingMatchKind.FamilyLatest, gem35.MatchKind);
        Assert.Equal(2.0m, gem35.Rate.UncachedInputPer1M);
        Assert.Equal(0.2m, gem35.Rate.CacheReadPer1M);

        // Tier 2 LiteLLM JSON cache overrides baseline & supports cache_read_input_token_cost
        int count = svc.IngestLiteLlmJson(
            "{\"claude-opus-5-5\":{\"input_cost_per_token\":0.000018,\"output_cost_per_token\":0.000090,\"cache_read_input_token_cost\":0.0000018}}",
            etag: "\"v1\"");
        Assert.Equal(1, count);
        var fromLiteLlm = svc.Resolve("claude-opus-5-5");
        Assert.Equal(PricingSource.LiteLlmCache, fromLiteLlm.Source);
        Assert.Equal(18.0m, fromLiteLlm.Rate.UncachedInputPer1M);
        Assert.Equal(1.8m, fromLiteLlm.Rate.CacheReadPer1M);

        // Tier 1 User override wins over everything
        svc.SetUserOverride("claude-opus-5-5", new ModelRate(12.0m, 1.2m, 60.0m));
        var fromOverride = svc.Resolve("claude-opus-5-5");
        Assert.Equal(PricingSource.UserOverride, fromOverride.Source);
        Assert.Equal(12.0m, fromOverride.Rate.UncachedInputPer1M);

        // Unknown proprietary model -> honest Unavailable ($0)
        var unknown = svc.Resolve("totally-unknown-custom-llm-v9");
        Assert.Equal(PricingSource.Unavailable, unknown.Source);
        Assert.Equal(PricingMatchKind.Unavailable, unknown.MatchKind);
        Assert.Equal(0m, unknown.Rate.UncachedInputPer1M);

        // Immutable Telemetry v3 stamping
        var ev = new TelemetryEvent { CallerModel = "claude-opus-5-5", NetCloudTokensSaved = 1_000_000, CompletionTokens = 0 };
        svc.StampTelemetryEvent(ev);
        Assert.Equal(3, ev.SchemaVersion);
        Assert.Equal(12.0m, ev.AvoidedCloudUsd);

        // Changing override later MUST NOT mutate already-stamped event
        svc.SetUserOverride("claude-opus-5-5", new ModelRate(99.0m, 9.9m, 199.0m));
        svc.StampTelemetryEvent(ev);
        Assert.Equal(12.0m, ev.AvoidedCloudUsd);
    }

    // -------------------------------------------------------------------------
    // AutoDatasetPackResolver deterministic fixtures
    // -------------------------------------------------------------------------

    [Fact]
    public void AutoDatasetPackResolver_ColdStartAndWeightedSignalDeterminism()
    {
        // Cold start -> 0.60 coding / 0.40 general
        var cold = AutoDatasetPackResolver.ResolveAutoPacks(Array.Empty<TelemetryEvent>(), new Dictionary<string, int>(), 0);
        Assert.True(cold.UsedColdStart);
        Assert.Equal(0.60, cold.Packs.Single(p => p.PackId == "coding").Weight);
        Assert.Equal(0.40, cold.Packs.Single(p => p.PackId == "general").Weight);

        // Synthetic events MUST be ignored (still cold start if only synthetic events exist)
        var synthOnly = AutoDatasetPackResolver.ResolveAutoPacks(
            new[] { new TelemetryEvent { Mode = "math_proof", Synthetic = true } },
            new Dictionary<string, int>(), 0);
        Assert.True(synthOnly.UsedColdStart);

        // Coding telemetry + C#/Rust workspace -> coding dominant + 15% general floor, sum == 1.00
        var tel = Enumerable.Range(0, 10)
            .Select(_ => new TelemetryEvent { Mode = "code_review", Synthetic = false })
            .ToList();
        var ws = new Dictionary<string, int> { ["cs"] = 40, ["rs"] = 30, ["md"] = 10 };
        var res = AutoDatasetPackResolver.ResolveAutoPacks(tel, ws, inboxSampleCount: 12);
        Assert.False(res.UsedColdStart);
        Assert.Equal(1.00, Math.Round(res.Packs.Sum(p => p.Weight), 2));
        Assert.True(res.Packs.Single(p => p.PackId == "coding").Weight >= 0.70);
        Assert.True(res.Packs.Single(p => p.PackId == "general").Weight >= 0.14);
        Assert.Contains("12 inbox sample(s)", res.Rationale);
    }

    // -------------------------------------------------------------------------
    // OrthogonalConnectorRouter non-overlapping bus lanes (1..4 leads x 1..8 slots)
    // -------------------------------------------------------------------------

    [Theory]
    [InlineData(1, 4)]
    [InlineData(2, 5)]
    [InlineData(3, 6)]
    [InlineData(4, 8)]
    public void OrthogonalConnectorRouter_NonOverlappingLanesAndStrictAxisAlignment(int leadCount, int slotCount)
    {
        var leads = Enumerable.Range(0, leadCount).Select(i => new LeadAnchor(
            ChatId: $"chat-{i}",
            HarnessId: i % 2 == 0 ? "antigravity" : "claude",
            AccentDark: "#4DA6FF",
            AccentLight: "#0057B8",
            Rect: new Rect2D(10 + i * 190, 10, 175, 72),
            AssignedSlots: new[] { (i % slotCount) + 1 }
        )).ToList();

        var slots = Enumerable.Range(1, slotCount).Select(s => new SlotAnchor(
            SlotNumber: s,
            Rect: new Rect2D(10 + (s - 1) * 95, 160, 84, 60),
            Active: s <= leadCount
        )).ToList();

        var tier3 = new Rect2D(10, 260, 760, 56);
        var tier4 = new Rect2D(10, 350, 760, 44);

        var plan = OrthogonalConnectorRouter.RouteWorkflowConnectors(leads, slots, tier3, tier4);
        Assert.Equal(14.0 + 6.0 * leadCount, plan.Tier1ToTier2GapPx);
        Assert.NotEmpty(plan.Polylines);

        // Every segment in every polyline MUST be strictly axis-aligned (dx == 0 || dy == 0)
        foreach (var poly in plan.Polylines)
        {
            Assert.True(poly.Points.Count >= 2);
            for (int i = 1; i < poly.Points.Count; i++)
            {
                double dx = Math.Abs(poly.Points[i].X - poly.Points[i - 1].X);
                double dy = Math.Abs(poly.Points[i].Y - poly.Points[i - 1].Y);
                Assert.True(dx < 0.01 || dy < 0.01, $"Diagonal segment in {poly.Id}: dx={dx}, dy={dy}");
            }
        }

        // Every lead's horizontal bus lane Y MUST be distinct (zero horizontal overlap!)
        var leadBusYs = plan.Polylines
            .Where(p => p.Id.StartsWith("lead-", StringComparison.Ordinal))
            .GroupBy(p => p.FromId)
            .Select(g => Math.Round(g.First().BusLaneY, 3))
            .ToList();
        Assert.Equal(leadCount, leadBusYs.Distinct().Count());
    }

    // -------------------------------------------------------------------------
    // Split Tier-1 ActiveCloudLeads correlation, 6 DPAPI Keys, EnvDiscovery,
    // GitHubAuthService PAT, Declarative 14-Harness Collector & Zero Translator
    // -------------------------------------------------------------------------

    [Fact]
    public async Task V2Services_Dpapi6Keys_EnvDiscovery_GitHubPat_DeclarativeCollector_AndZeroTranslator()
    {
        // 1. Zero prompt-translator / TranslationLayerEnabled on Core Models + backward JSON compatibility
        Assert.Null(typeof(OfloConfig).GetProperty("TranslationLayerEnabled"));
        Assert.Null(typeof(AppSettings).GetProperty("TranslationLayerEnabled"));
        Assert.Null(typeof(WorkflowChatSnapshot).GetProperty("Translator"));
        var legacyDeser = JsonSerializer.Deserialize<OfloConfig>("{\"schemaVersion\":1,\"translationLayerEnabled\":true,\"role\":\"Host\"}");
        Assert.NotNull(legacyDeser);
        Assert.Equal(OfloRole.Host, legacyDeser!.Role);

        // 2. 6 DPAPI API keys round-trip cleanly
        string stateDir = MakeSubdir("v2-services");
        var settingsStore = new SettingsStore(stateDir);
        foreach (CloudApiKeyProvider p in Enum.GetValues(typeof(CloudApiKeyProvider)))
        {
            settingsStore.SetProviderApiKey(p, $"sk-test-{p.ToString().ToLowerInvariant()}-123456");
            Assert.True(settingsStore.HasProviderApiKey(p));
            Assert.Contains("...", settingsStore.GetMaskedProviderKey(p));
        }
        var reloadedSecrets = settingsStore.LoadSecrets();
        Assert.Equal("sk-test-anthropic-123456", reloadedSecrets.AnthropicApiKey);
        Assert.Equal("sk-test-openai-123456", reloadedSecrets.OpenAiApiKey);
        Assert.Equal("sk-test-gemini-123456", reloadedSecrets.GeminiApiKey);
        Assert.Equal("sk-test-xai-123456", reloadedSecrets.XaiApiKey);
        Assert.Equal("sk-test-openrouter-123456", reloadedSecrets.OpenRouterApiKey);
        Assert.Equal("sk-test-deepseek-123456", reloadedSecrets.DeepSeekApiKey);
        settingsStore.ClearProviderApiKey(CloudApiKeyProvider.DeepSeek);
        Assert.False(settingsStore.HasProviderApiKey(CloudApiKeyProvider.DeepSeek));

        // 3. EnvironmentDiscoveryService reports all 9 provider-neutral items cleanly
        var cfgStore = new OfloConfigStore(stateDir);
        var discovery = new EnvironmentDiscoveryService(cfgStore);
        var report = discovery.Discover(AppSettings.Default);
        Assert.Equal(9, report.Items.Count);
        Assert.Contains(report.Items, i => i.Label == "Claude Code (~/.claude)");
        Assert.Contains(report.Items, i => i.Label == "Codex CLI (~/.codex)");
        Assert.Contains(report.Items, i => i.Label == "Cursor");
        Assert.Contains(report.Items, i => i.Label == "Antigravity (~/.gemini)");
        Assert.Contains(report.Items, i => i.Label == "Graphify AST Engine (Default ON)");

        // 4. GitHubAuthService PAT sign-in & SignOutAsync over mock HTTPS/HTTP endpoint (ZERO gh.exe!)
        using var mockGhHandler = new MockHttpHandler(req =>
        {
            if (req.RequestUri!.AbsolutePath == "/user")
                return new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent("{\"login\":\"octo-oflo\"}", Encoding.UTF8, "application/json")
                };
            return new HttpResponseMessage(HttpStatusCode.NotFound);
        });
        using var mockGhHttp = new HttpClient(mockGhHandler);
        using var ghAuth = new GitHubAuthService(settingsStore, mockGhHttp, oauthBaseUrl: "http://mock.local", apiBaseUrl: "http://mock.local")
        {
            ProcessRunnerOverride = (_, _, _) => Task.FromResult((1, "", "gh not installed"))
        };
        var (patOk, login, _) = await ghAuth.SignInWithPatAsync("ghp_mocktoken12345");
        Assert.True(patOk);
        Assert.Equal("octo-oflo", login);
        Assert.True(ghAuth.GetAuthState().IsAuthenticated);
        Assert.Equal(GitHubAuthMode.PersonalAccessToken, ghAuth.GetAuthState().Mode);
        await ghAuth.SignOutAsync();
        Assert.False(ghAuth.GetAuthState().IsAuthenticated);

        // 5. DeclarativeHarnessUsageCollector collects Claude + Cline + OpenCode and aggregates dynamically without double-counting
        string colRoot = MakeSubdir("decl-collector");
        string home = Path.Combine(colRoot, "home");
        string appData = Path.Combine(colRoot, "roaming");
        string localAppData = Path.Combine(colRoot, "local");
        Directory.CreateDirectory(Path.Combine(home, ".claude", "projects", "demo-repo"));
        string clineTask = Path.Combine(appData, "Code", "User", "globalStorage", "saoudrizwan.claude-dev", "tasks", "t1");
        Directory.CreateDirectory(clineTask);

        string nowIso = DateTimeOffset.UtcNow.ToString("o");
        File.WriteAllText(
            Path.Combine(home, ".claude", "projects", "demo-repo", "sess1.jsonl"),
            $"{{\"uuid\":\"u1\",\"timestamp\":\"{nowIso}\",\"message\":{{\"model\":\"claude-sonnet-4-6\",\"usage\":{{\"input_tokens\":2000,\"cache_read_input_tokens\":4000,\"output_tokens\":500}}}}}}\n");
        File.WriteAllText(
            Path.Combine(clineTask, "ui_messages.json"),
            $"[ {{\"ts\":{DateTimeOffset.UtcNow.ToUnixTimeMilliseconds()},\"say\":\"api_req_started\",\"text\":\"{{\\\"tokensIn\\\":1500,\\\"tokensOut\\\":300,\\\"cacheReads\\\":1000,\\\"cost\\\":0.015,\\\"model\\\":\\\"claude-sonnet-4-6\\\"}}\"}} ]");

        var env = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            ["USERPROFILE"] = home,
            ["APPDATA"] = appData,
            ["LOCALAPPDATA"] = localAppData,
            ["PATH"] = ""
        };
        var hReg = new HarnessRegistryService(cfgStore) { EnvVarOverride = k => env.TryGetValue(k, out var v) ? v : null };
        var collector = new DeclarativeHarnessUsageCollector(hReg, new ModelPricingService(stateDir));
        var colRes = await collector.CollectAsync(AppSettings.Default, new IncrementalCacheStore(stateDir), CancellationToken.None);

        Assert.Contains(colRes.Records, r => r.EffectiveHarnessId == "claude" && r.Tool == AiTool.ClaudeCode && r.UncachedInputTokens == 2000 && r.CacheReadTokens == 4000);
        Assert.Contains(colRes.Records, r => r.EffectiveHarnessId == "cline" && r.Tool == AiTool.Cline && r.UncachedInputTokens == 1500 && r.ExactCostUsd == 0.015m);

        var agg = UsageAggregator.Aggregate(colRes.Records, AppSettings.Default, DateTimeOffset.UtcNow);
        var todayWin = agg.ByWindow[TimeWindow.Today];
        Assert.Equal(
            todayWin.LocalTotals.TotalTokens + todayWin.CloudTotals.TotalTokens,
            todayWin.ToolSummaries.Sum(s => s.Totals.TotalTokens));
        Assert.Contains(todayWin.ToolSummaries, s => s.HarnessId == "claude" && s.Totals.TotalTokens == 6500);
        Assert.Contains(todayWin.ToolSummaries, s => s.HarnessId == "cline" && s.Totals.TotalTokens == 2800);

        // 6. Split Tier-1 ActiveCloudLeads correlates CallerChatId -> slots accurately
        var tabs = new List<ChatTabDescriptor>
        {
            new(ChatTabDescriptor.FleetChatId, ChatHostKind.Fleet, "ALL", "ALL", "", "", "", "", 0, 0, true, false, true, DateTimeOffset.UtcNow, "", Array.Empty<ChildSubagentNode>()),
            new("chat-ag", ChatHostKind.Antigravity, "AG", "AG Session", "", @"C:\repoA", "", "", 0, 3, true, true, false, DateTimeOffset.UtcNow, "", Array.Empty<ChildSubagentNode>(), "antigravity", "#4DA6FF", "#0057B8"),
            new("chat-cc", ChatHostKind.ClaudeCode, "CC", "Claude Session", "", @"C:\repoB", "", "", 0, 2, true, true, false, DateTimeOffset.UtcNow, "", Array.Empty<ChildSubagentNode>(), "claude", "#FF9E5E", "#B34700")
        };
        var stats = new StatsSnapshot
        {
            ServerOnline = true,
            MaxSlots = 4,
            ActiveJobs = new List<ActiveJob>
            {
                new() { JobId = "j1", Slot = 1, Caller = "antigravity", CallerModel = "gemini-3-pro", CallerChatId = "chat-ag", Mode = "investigate", Summary = "s1" },
                new() { JobId = "j2", Slot = 3, Caller = "claude", CallerModel = "claude-opus-4-6", CallerChatId = "chat-cc", Mode = "code_review", Summary = "s2" }
            }
        };
        var fleetSnap = JStackWorkflowCoordinator.BuildFleetSnapshot(1, stats, tabs, null, true, "");
        var fleetChat = fleetSnap.ByChatId[ChatTabDescriptor.FleetChatId];
        Assert.Equal(2, fleetChat.Leads.Count);
        Assert.Equal(new[] { 1 }, fleetChat.Leads.Single(l => l.ChatId == "chat-ag").AssignedSlotNumbers);
        Assert.Equal(new[] { 3 }, fleetChat.Leads.Single(l => l.ChatId == "chat-cc").AssignedSlotNumbers);
        Assert.Equal("#FF9E5E", fleetChat.Leads.Single(l => l.ChatId == "chat-cc").AccentColorDark);
    }

    // -------------------------------------------------------------------------
    // Provider-Agnostic Support: Claude Code JSONL dedup + 1.25x cache write pricing
    // + mangled project path decoding + AiTool.ClaudeCode/CodexCli
    // -------------------------------------------------------------------------

    [Fact]
    public async Task ClaudeCodeCollector_DeduplicatesStreamingChunks_AppliesCacheWritePricing_AndDecodesProjectPaths()
    {
        string baseDir = MakeSubdir("claude-hardened");
        string stateDir = Path.Combine(baseDir, "state");
        string home = Path.Combine(baseDir, "home");
        string appData = Path.Combine(baseDir, "roaming");
        string localAppData = Path.Combine(baseDir, "local");
        string encodedProjDir = Path.Combine(home, ".claude", "projects", "C--Users-dev-projects-myrepo");
        string codexDir = Path.Combine(home, ".codex", "sessions", "2026", "12", "22");
        Directory.CreateDirectory(stateDir);
        Directory.CreateDirectory(encodedProjDir);
        Directory.CreateDirectory(codexDir);

        string nowIso = DateTimeOffset.UtcNow.ToString("o");
        // Session A: two streaming chunks with identical message.id (no explicit cwd -> decodes C--Users-dev-projects-myrepo -> myrepo)
        string claudeStreamJsonl =
            $"{{\"type\":\"assistant\",\"uuid\":\"u-chunk-1\",\"timestamp\":\"{nowIso}\",\"message\":{{\"id\":\"msg_01StreamXYZ\",\"role\":\"assistant\",\"model\":\"claude-sonnet-4-6\",\"stop_reason\":null,\"usage\":{{\"input_tokens\":1000,\"cache_creation_input_tokens\":2000,\"cache_read_input_tokens\":5000,\"output_tokens\":45}}}}}}\n" +
            $"{{\"type\":\"assistant\",\"uuid\":\"u-chunk-2\",\"timestamp\":\"{nowIso}\",\"message\":{{\"id\":\"msg_01StreamXYZ\",\"role\":\"assistant\",\"model\":\"claude-sonnet-4-6\",\"stop_reason\":\"end_turn\",\"usage\":{{\"input_tokens\":1000,\"cache_creation_input_tokens\":2000,\"cache_read_input_tokens\":5000,\"output_tokens\":400}}}}}}\n";
        File.WriteAllText(Path.Combine(encodedProjDir, "session-a.jsonl"), claudeStreamJsonl, new UTF8Encoding(false));

        // Session B: explicit cwd on user turn flows forward to assistant entry + explicit costUSD
        string claudeExactJsonl =
            $"{{\"type\":\"user\",\"cwd\":\"C:\\\\Users\\\\dev\\\\projects\\\\override-repo\",\"timestamp\":\"{nowIso}\",\"message\":{{\"role\":\"user\",\"content\":\"Audit auth\"}}}}\n" +
            $"{{\"type\":\"assistant\",\"uuid\":\"u-exact-3\",\"costUSD\":0.0425,\"timestamp\":\"{nowIso}\",\"message\":{{\"id\":\"msg_01CostExact\",\"role\":\"assistant\",\"model\":\"claude-opus-4-6\",\"usage\":{{\"input_tokens\":500,\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":1000,\"output_tokens\":200}}}}}}\n";
        File.WriteAllText(Path.Combine(encodedProjDir, "session-b.jsonl"), claudeExactJsonl, new UTF8Encoding(false));

        // Codex CLI session with duplicated status token_count lines (identical total_token_usage) -> count ONCE
        string codexJsonl =
            $"{{\"timestamp\":\"{nowIso}\",\"type\":\"session_meta\",\"payload\":{{\"id\":\"cx-sess-1\",\"cwd\":\"C:\\\\Users\\\\dev\\\\projects\\\\codex-app\"}}}}\n" +
            $"{{\"timestamp\":\"{nowIso}\",\"type\":\"turn_context\",\"payload\":{{\"model\":\"gpt-5.3-codex\",\"cwd\":\"C:\\\\Users\\\\dev\\\\projects\\\\codex-app\"}}}}\n" +
            $"{{\"timestamp\":\"{nowIso}\",\"type\":\"event_msg\",\"payload\":{{\"type\":\"token_count\",\"info\":{{\"total_token_usage\":{{\"input_tokens\":3000,\"cached_input_tokens\":1000,\"output_tokens\":500,\"reasoning_output_tokens\":100}},\"last_token_usage\":{{\"input_tokens\":3000,\"cached_input_tokens\":1000,\"output_tokens\":500,\"reasoning_output_tokens\":100}}}}}}}}\n" +
            $"{{\"timestamp\":\"{nowIso}\",\"type\":\"event_msg\",\"payload\":{{\"type\":\"token_count\",\"info\":{{\"total_token_usage\":{{\"input_tokens\":3000,\"cached_input_tokens\":1000,\"output_tokens\":500,\"reasoning_output_tokens\":100}},\"last_token_usage\":{{\"input_tokens\":3000,\"cached_input_tokens\":1000,\"output_tokens\":500,\"reasoning_output_tokens\":100}}}}}}}}\n";
        File.WriteAllText(Path.Combine(codexDir, "rollout-1.jsonl"), codexJsonl, new UTF8Encoding(false));

        var cfgStore = new OfloConfigStore(stateDir);
        var env = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            ["USERPROFILE"] = home,
            ["APPDATA"] = appData,
            ["LOCALAPPDATA"] = localAppData,
            ["PATH"] = ""
        };
        var reg = new HarnessRegistryService(cfgStore) { EnvVarOverride = k => env.TryGetValue(k, out var v) ? v : null };
        var pricing = new ModelPricingService(stateDir);
        var collector = new DeclarativeHarnessUsageCollector(reg, pricing);

        var colRes = await collector.CollectAsync(AppSettings.Default, new IncrementalCacheStore(stateDir), CancellationToken.None);
        var claudeRecs = colRes.Records.Where(r => r.EffectiveHarnessId == "claude").ToList();
        Assert.Equal(2, claudeRecs.Count); // 2 distinct message.ids (NOT 3!)

        var streamed = Assert.Single(claudeRecs, r => r.SourceId == "claude:msg_01StreamXYZ");
        Assert.Equal(AiTool.ClaudeCode, streamed.Tool);
        Assert.NotEqual(AiTool.Antigravity, streamed.Tool);
        Assert.Equal(ModelFamily.Claude, streamed.Family);
        Assert.Equal("Claude Sonnet 4.6", streamed.CanonicalModelName);
        Assert.Equal("myrepo", streamed.ProjectName);
        Assert.Equal(3000L, streamed.UncachedInputTokens); // 1000 input + 2000 cache_creation
        Assert.Equal(5000L, streamed.CacheReadTokens);
        Assert.Equal(400L, streamed.OutputTokens); // final max output_tokens (NOT 445!)
        Assert.Equal(1, streamed.RequestCount);
        // Anthropic 1.25x cache write pricing on claude-sonnet-4-6 ($3 in, $3.75 cache write, $0.30 cache read, $15 out):
        // 1000*3/1e6 (0.003) + 2000*3.75/1e6 (0.0075) + 5000*0.3/1e6 (0.0015) + 400*15/1e6 (0.006) = $0.0180
        Assert.Null(streamed.ExactCostUsd);
        Assert.Equal(0.018m, streamed.EstimatedCostUsd);

        var exactCostRec = Assert.Single(claudeRecs, r => r.SourceId == "claude:msg_01CostExact");
        Assert.Equal(AiTool.ClaudeCode, exactCostRec.Tool);
        Assert.Equal("Claude Opus 4.6", exactCostRec.CanonicalModelName);
        Assert.Equal("override-repo", exactCostRec.ProjectName);
        Assert.Equal(0.0425m, exactCostRec.ExactCostUsd);
        Assert.Equal(0.0425m, exactCostRec.EffectiveCostUsd);

        // Codex CLI dedup + AiTool.CodexCli
        var codexRec = Assert.Single(colRes.Records, r => r.EffectiveHarnessId == "codex");
        Assert.Equal(AiTool.CodexCli, codexRec.Tool);
        Assert.Equal(ModelFamily.OpenAi, codexRec.Family);
        Assert.Equal("GPT-5.3 Codex", codexRec.CanonicalModelName);
        Assert.Equal("codex-app", codexRec.ProjectName);
        Assert.Equal(2000L, codexRec.UncachedInputTokens); // 3000 - 1000 cached
        Assert.Equal(1000L, codexRec.CacheReadTokens);
        Assert.Equal(600L, codexRec.OutputTokens); // 500 + 100 reasoning

        // Helper verification: project path decoding & model normalizer across all providers
        Assert.Equal("myrepo", DeclarativeHarnessUsageCollector.DecodeClaudeProjectName("C--Users-dev-projects-myrepo", null));
        Assert.Equal("billing-api", DeclarativeHarnessUsageCollector.DecodeClaudeProjectName("-Users-alice-code-billing-api", null));
        Assert.Equal("explicit-ws", DeclarativeHarnessUsageCollector.DecodeClaudeProjectName("C--Users-dev-projects-ignored", @"C:\work\explicit-ws"));
        Assert.Equal(AiTool.ClaudeCode, ModelNormalizer.HarnessIdToAiTool("claude"));
        Assert.Equal(AiTool.CodexCli, ModelNormalizer.HarnessIdToAiTool("codex"));
        Assert.Equal(AiTool.KiloCode, ModelNormalizer.HarnessIdToAiTool("kilocode"));
        Assert.Equal((ModelFamily.Claude, "Claude Haiku 4.5"), ModelNormalizer.Normalize("claude-haiku-4-5-20251001", AiTool.ClaudeCode));
        Assert.Equal((ModelFamily.Claude, "Claude Opus 5.5"), ModelNormalizer.Normalize("claude-opus-5-5", AiTool.ClaudeCode));
        Assert.Equal((ModelFamily.OpenAi, "o4 Mini"), ModelNormalizer.Normalize("o4-mini", AiTool.CodexCli));
    }

    // -------------------------------------------------------------------------
    // Anthropic-Only Developer Scenario: ZERO Antigravity installed -> live Claude Code
    // chat discovered cleanly in Workflow tabs + live [01] CLOUD LEAD · Claude Code
    // -------------------------------------------------------------------------

    [Fact]
    public async Task AnthropicOnlyUser_ChatDiscoveryAndWorkflow_DiscoversLiveClaudeChatWithZeroAntigravity()
    {
        string baseDir = MakeSubdir("anthropic-only");
        string claudeProjectsDir = Path.Combine(baseDir, "claude-projects", "C--Users-dev-projects-billing-api");
        string fakeRepoDir = Path.Combine(baseDir, "repos", "billing-api");
        Directory.CreateDirectory(claudeProjectsDir);
        Directory.CreateDirectory(fakeRepoDir);

        string nowIso = DateTimeOffset.UtcNow.ToString("o");
        string escapedRepo = fakeRepoDir.Replace("\\", "\\\\");
        string sessFile = Path.Combine(claudeProjectsDir, "sess-file.jsonl");
        File.WriteAllText(sessFile,
            $"{{\"type\":\"user\",\"sessionId\":\"claude-live-99\",\"cwd\":\"{escapedRepo}\",\"timestamp\":\"{nowIso}\",\"message\":{{\"role\":\"user\",\"content\":\"Refactor Stripe webhook retries\"}}}}\n" +
            $"{{\"type\":\"assistant\",\"sessionId\":\"claude-live-99\",\"cwd\":\"{escapedRepo}\",\"timestamp\":\"{nowIso}\",\"message\":{{\"id\":\"msg_live_1\",\"role\":\"assistant\",\"model\":\"claude-opus-4-6\",\"usage\":{{\"input_tokens\":1200,\"cache_creation_input_tokens\":800,\"cache_read_input_tokens\":12000,\"output_tokens\":90}}}}}}\n" +
            $"{{\"type\":\"assistant\",\"sessionId\":\"claude-live-99\",\"cwd\":\"{escapedRepo}\",\"timestamp\":\"{nowIso}\",\"message\":{{\"id\":\"msg_live_1\",\"role\":\"assistant\",\"model\":\"claude-opus-4-6\",\"usage\":{{\"input_tokens\":1200,\"cache_creation_input_tokens\":800,\"cache_read_input_tokens\":12000,\"output_tokens\":350}}}}}}\n",
            new UTF8Encoding(false));

        // Point Antigravity/Cursor/Codex to completely nonexistent paths (ZERO Antigravity installed!)
        string nonexistent = Path.Combine(baseDir, "does-not-exist");
        using var discovery = new ChatDiscoveryService(new ChatDiscoveryPaths
        {
            AntigravityRoot = nonexistent,
            AntigravityBrainDir = Path.Combine(nonexistent, "brain"),
            AntigravitySummariesDb = Path.Combine(nonexistent, "conversation_summaries.db"),
            AntigravityAnnotationsDir = Path.Combine(nonexistent, "annotations"),
            CursorGlobalStorageDir = Path.Combine(nonexistent, "cursor"),
            ClaudeProjectsDir = Path.Combine(baseDir, "claude-projects"),
            CodexSessionsDir = Path.Combine(nonexistent, "codex"),
            GraphifySessionsDir = Path.Combine(nonexistent, "graphify"),
            LocalAideSessionsDir = Path.Combine(nonexistent, "local-aide")
        }, enableHubRpc: false);

        var tabs = await discovery.DiscoverAsync(Array.Empty<string>(), Array.Empty<GraphifySessionDto>());
        Assert.Equal(ChatTabDescriptor.FleetChatId, tabs[0].ChatId);
        Assert.DoesNotContain(tabs, t => t.Host == ChatHostKind.Antigravity);

        var claudeTab = Assert.Single(tabs, t => t.ChatId == "claude-live-99");
        Assert.Equal(ChatHostKind.ClaudeCode, claudeTab.Host);
        Assert.Equal("CC", claudeTab.HostBadge);
        Assert.Equal("claude", claudeTab.HarnessId);
        Assert.Equal("Refactor Stripe webhook retries", claudeTab.Title);
        Assert.True(claudeTab.IsActive);
        Assert.Equal(ChatDiscoveryService.NormalizePath(fakeRepoDir), claudeTab.WorkspaceRoot);

        // WorkflowFleetSnapshot hydrates [01] CLOUD LEAD · Claude Code with live model & deduplicated tokens
        var fleetSnap = JStackWorkflowCoordinator.BuildFleetSnapshot(
            revision: 1,
            stats: new StatsSnapshot { ServerOnline = true, MaxSlots = 4 },
            tabs: tabs,
            rollup: null,
            engineAvailable: true,
            engineError: "",
            settings: AppSettings.Default,
            discoveredTelemetry: discovery.GetAllDiscoveredChatTelemetry());

        var fleetView = fleetSnap.ByChatId[ChatTabDescriptor.FleetChatId];
        var lead = Assert.Single(fleetView.Leads);
        Assert.Equal("claude", lead.HarnessId);
        Assert.Equal("Claude Code", lead.HarnessDisplayName);
        Assert.Equal("Claude Opus 4.6", lead.ModelDisplay);
        Assert.Equal(2000L, lead.InputTokens); // 1200 + 800
        Assert.Equal(12000L, lead.CacheReadTokens);
        Assert.Equal(350L, lead.OutputTokens); // deduplicated (NOT 440!)
        Assert.Equal("billing-api", lead.RepoLabel);
        Assert.True(lead.IsRunning);
    }

    // -------------------------------------------------------------------------
    // Graphify Owned & Enabled by Default + Relevant Rewritten SupervisorRailState
    // -------------------------------------------------------------------------

    [Fact]
    public void GraphifyAutoIndexDefaultsTrue_AndSupervisorRailStateCarriesRealLiveTelemetry()
    {
        // 1. AppSettings.GraphifyAutoIndexByDefault defaults to true (new, Default, and legacy JSON)
        Assert.True(AppSettings.Default.GraphifyAutoIndexByDefault);
        Assert.True(new AppSettings().GraphifyAutoIndexByDefault);
        var legacySettings = JsonSerializer.Deserialize<AppSettings>("{\"themePreference\":\"dark\"}");
        Assert.NotNull(legacySettings);
        Assert.True(legacySettings!.GraphifyAutoIndexByDefault);

        // Safety guard blocks temp & drive roots from background auto-indexing
        Assert.False(JStackWorkflowCoordinator.IsSafeRepoForAutoGraphify(Path.GetTempPath()));
        Assert.False(JStackWorkflowCoordinator.IsSafeRepoForAutoGraphify(@"C:\"));

        // 2. Build a repo with graphify-out/graph.json + auto_state.json for real node/edge readout
        string repoDir = MakeSubdir("indexed-repo");
        string gfOut = Path.Combine(repoDir, "graphify-out");
        Directory.CreateDirectory(gfOut);
        File.WriteAllText(Path.Combine(gfOut, "graph.json"), "{\"nodes\":[{\"id\":\"n1\"}],\"links\":[]}");
        File.WriteAllText(Path.Combine(gfOut, "auto_state.json"), "{\"revision\":4,\"stats\":{\"nodes\":412,\"edges\":1204}}");

        string nowIso = DateTimeOffset.UtcNow.ToString("o");
        var stats = new StatsSnapshot
        {
            ServerOnline = true,
            ServerHost = "OFLO-GPU-01",
            MaxSlots = 4,
            ActiveSlots = 2,
            CurrentTps = 52.4,
            TodayTokensSaved = 45_000,
            TotalCalls = 12,
            LoadedModels = new List<OllamaModelInfo> { new() { Name = "qwen2.5-coder:14b", SizeVramMb = 9200 } },
            RecentJobs = new List<TelemetryEvent>
            {
                new() { Ts = nowIso, JobId = "j-1", Status = "done", NetCloudTokensSaved = 25_000, AvoidedCloudUsd = 0.375m },
                new() { Ts = nowIso, JobId = "j-2", Status = "done", NetCloudTokensSaved = 20_000, AvoidedCloudUsd = 0.250m },
                new() { Ts = nowIso, JobId = "j-err", Status = "error", NetCloudTokensSaved = 9_999, AvoidedCloudUsd = 9.99m },
                new() { Ts = nowIso, JobId = "j-syn", Status = "done", Synthetic = true, NetCloudTokensSaved = 9_999, AvoidedCloudUsd = 9.99m }
            }
        };

        var ofloCfg = OfloConfig.Default with
        {
            Role = OfloRole.Standalone,
            ActiveModel = ActiveModelSelection.Empty with { Tag = "qwen2.5-coder:14b" },
            ConnectedHarnesses = new List<string> { "claude", "codex", "cursor", "vscode", "cline" }
        };

        var tabs = new List<ChatTabDescriptor>
        {
            new(ChatTabDescriptor.FleetChatId, ChatHostKind.Fleet, "ALL", "ALL CHATS (2)", "", "", "", "", 0, 0, true, false, true, DateTimeOffset.UtcNow, "", Array.Empty<ChildSubagentNode>()),
            new("cc-1", ChatHostKind.ClaudeCode, "CC", "Claude Task", "", repoDir, "", "", 0, 3, true, true, false, DateTimeOffset.UtcNow, "claude", Array.Empty<ChildSubagentNode>(), "claude", "#FF9E5E", "#B34700"),
            new("cx-1", ChatHostKind.Codex, "CX", "Codex Task", "", repoDir, "", "", 0, 2, true, true, false, DateTimeOffset.UtcNow, "codex", Array.Empty<ChildSubagentNode>(), "codex", "#74E365", "#1D7A1F")
        };

        var snap = JStackWorkflowCoordinator.BuildFleetSnapshot(
            revision: 7,
            stats: stats,
            tabs: tabs,
            rollup: null,
            engineAvailable: true,
            engineError: "",
            settings: AppSettings.Default,
            ofloConfig: ofloCfg,
            graphifyBuilding: false);

        var sup = snap.Supervisor;
        Assert.Equal(2, sup.OffloadedCallsToday);
        Assert.Equal(45_000L, sup.SavedTokensToday);
        Assert.Equal(0.625m, sup.AvoidedCloudUsdToday);
        Assert.Equal("qwen2.5-coder:14b", sup.ActiveModelDisplay);
        Assert.Equal("2/4 busy · 52.4 t/s", sup.ActiveSlotsSummary);
        Assert.Equal("ONLINE", sup.RouterStatusLabel);
        Assert.True(sup.GraphifyAutoEnabled);
        Assert.Equal("INDEXED", sup.GraphifyStatusLabel);
        Assert.Equal("412 nodes · 1,204 edges", sup.GraphifySummary);
        Assert.Equal("5 connected · 2 active", sup.ConnectedHarnessesSummary);

        // Verify BUILDING & UNPAIRED states
        var unpairedCfg = OfloConfig.Default with { Role = OfloRole.Client, LanHost = null };
        var buildingSnap = JStackWorkflowCoordinator.BuildFleetSnapshot(
            revision: 8,
            stats: new StatsSnapshot { ServerOnline = false, MaxSlots = 4 },
            tabs: tabs,
            rollup: null,
            engineAvailable: true,
            engineError: "",
            settings: AppSettings.Default,
            ofloConfig: unpairedCfg,
            graphifyBuilding: true);

        Assert.Equal("BUILDING", buildingSnap.Supervisor.GraphifyStatusLabel);
        Assert.Equal("UNPAIRED", buildingSnap.Supervisor.RouterStatusLabel);
    }

    // -------------------------------------------------------------------------
    // 3-Mode Local LLM Routing Policy (Low / Medium / Aggressive), LAN API,
    // OfloControlClient sync & Native Rust oflo-mcp.exe resolution
    // -------------------------------------------------------------------------

    [Fact]
    public void RoutingPolicy_DefaultsPersistsCanonicalHashAndRemoteHostMerge()
    {
        // 1. Default values & lowercase OffloadRoutingMode JSON wire contract matching Rust oflo-core
        var def = OfloConfig.Default;
        Assert.NotNull(def.Routing);
        Assert.Equal("medium", def.Routing.Mode);
        Assert.Equal(OffloadRoutingMode.Medium, def.Routing.ParsedMode);
        Assert.True(def.Routing.AutoEscalateOnFailure);
        Assert.Equal(1, def.Routing.MaxLocalRetries);
        Assert.True(def.Routing.ZeroLlmAlwaysOn);

        Assert.Equal("\"low\"", JsonSerializer.Serialize(OffloadRoutingMode.Low));
        Assert.Equal("\"medium\"", JsonSerializer.Serialize(OffloadRoutingMode.Medium));
        Assert.Equal("\"aggressive\"", JsonSerializer.Serialize(OffloadRoutingMode.Aggressive));
        Assert.Equal(OffloadRoutingMode.Low, JsonSerializer.Deserialize<OffloadRoutingMode>("\"low\""));
        Assert.Equal(OffloadRoutingMode.Aggressive, JsonSerializer.Deserialize<OffloadRoutingMode>("\"aggressive\""));

        // Legacy v1/v2 JSON missing "routing" deserializes seamlessly with default "medium"
        var legacyCfg = JsonSerializer.Deserialize<OfloConfig>("{\"schemaVersion\":2,\"role\":\"Host\"}");
        Assert.NotNull(legacyCfg);
        Assert.Equal("medium", legacyCfg!.Routing.Mode);
        Assert.True(legacyCfg.Routing.AutoEscalateOnFailure);

        // 2. Persistence across low / medium / aggressive + canonical SHA-256 hash idempotency
        string stateDir = MakeSubdir("routing-store");
        var store = new OfloConfigStore(stateDir);
        var (s0, ch0) = store.SaveConfig(OfloConfig.Default, projectCompatFiles: false);
        Assert.True(ch0);
        Assert.Equal("medium", s0.Routing.Mode);

        // Idempotent re-save with only volatile timestamp changes must NOT bump ConfigVersion
        var (s0Again, ch0Again) = store.SaveConfig(
            s0 with { UpdatedUtc = DateTimeOffset.UtcNow.AddMinutes(30) },
            projectCompatFiles: false);
        Assert.False(ch0Again);
        Assert.Equal(s0.ConfigVersion, s0Again.ConfigVersion);

        string medHash = OfloConfigCanonicalizer.ComputeCanonicalHash(s0Again);

        // Switch to "low" -> changes canonical hash & bumps ConfigVersion
        var (sLow, chLow) = store.SaveConfig(
            s0Again with { Routing = new RoutingPolicyConfig { Mode = "low", AutoEscalateOnFailure = false } },
            projectCompatFiles: false);
        Assert.True(chLow);
        Assert.Equal(s0Again.ConfigVersion + 1, sLow.ConfigVersion);
        Assert.Equal("low", store.Load().Routing.Mode);
        Assert.False(store.Load().Routing.AutoEscalateOnFailure);
        Assert.NotEqual(medHash, OfloConfigCanonicalizer.ComputeCanonicalHash(sLow));

        // Switch to "aggressive" -> persists cleanly
        var (sAgg, chAgg) = store.SaveConfig(
            sLow with { Routing = new RoutingPolicyConfig { Mode = "aggressive", AutoEscalateOnFailure = true } },
            projectCompatFiles: false);
        Assert.True(chAgg);
        Assert.Equal("aggressive", store.Load().Routing.Mode);
        Assert.True(store.Load().Routing.AutoEscalateOnFailure);

        // Switch back to "medium"
        var (sMed, chMed) = store.SaveConfig(
            sAgg with { Routing = new RoutingPolicyConfig { Mode = "medium", AutoEscalateOnFailure = true } },
            projectCompatFiles: false);
        Assert.True(chMed);
        Assert.Equal("medium", store.Load().Routing.Mode);
        Assert.Equal(medHash, OfloConfigCanonicalizer.ComputeCanonicalHash(sMed));

        // 3. Survives OfloConfigStore.MergeRemoteHostConfig without clobbering Client-local fields
        var clientLocal = OfloConfig.Default with
        {
            ConfigVersion = 2,
            Role = OfloRole.Client,
            LanHost = new LanHostBinding("192.168.10.20", "GPU-HOST", 11434, 11435, DateTimeOffset.UtcNow),
            LastKnownLanHost = new LanHostBinding("192.168.10.20", "GPU-HOST", 11434, 11435, DateTimeOffset.UtcNow),
            ConnectedHarnesses = new List<string> { "claude", "cursor" },
            Routing = new RoutingPolicyConfig { Mode = "low", AutoEscalateOnFailure = true }
        };
        var remoteHost = OfloConfig.Default with
        {
            ConfigVersion = 7,
            Role = OfloRole.Host,
            Routing = new RoutingPolicyConfig { Mode = "aggressive", AutoEscalateOnFailure = false, MaxLocalRetries = 2, ZeroLlmAlwaysOn = true }
        };

        var merged = OfloConfigStore.MergeRemoteHostConfig(clientLocal, remoteHost);
        Assert.Equal(OfloRole.Client, merged.Role);
        Assert.Equal("192.168.10.20", merged.LanHost!.Ip);
        Assert.Equal(new[] { "claude", "cursor" }, merged.ConnectedHarnesses);
        Assert.Equal("aggressive", merged.Routing.Mode);
        Assert.False(merged.Routing.AutoEscalateOnFailure);
        Assert.Equal(2, merged.Routing.MaxLocalRetries);
    }

    [Fact]
    public async Task RoutingLanApi_EnforcesAuthAndSyncsViaOfloControlClient()
    {
        string stateDir = MakeSubdir("routing-lan-api");
        var cfgStore = new OfloConfigStore(stateDir);
        cfgStore.SaveConfig(OfloConfig.Default with { Role = OfloRole.Host }, projectCompatFiles: false);
        string hostToken = cfgStore.EnsureHostAuthToken();
        var pairing = new LanPairingManager(cfgStore);
        var telStore = new TelemetryStore(stateDir);
        IPAddress simulatedRemoteIp = IPAddress.Parse("192.168.50.30");

        using var srv = new LanStatsServer(
            telStore,
            port: 0,
            enableBackgroundServices: false,
            ofloConfigStore: cfgStore,
            pairingManager: pairing)
        {
            RemoteIpResolverOverride = _ => simulatedRemoteIp
        };
        srv.Start();

        using var client = new OfloControlClient(cfgStore);

        // 1. Unauthenticated RFC1918 LAN call -> 401 Unauthorized
        var unauthGet = await client.GetRoutingConfigAsync("127.0.0.1", srv.BoundPort, bearerToken: null);
        Assert.False(unauthGet.Ok);
        Assert.Equal(401, unauthGet.StatusCode);

        // 2. Tailscale CGNAT IP -> 403 Forbidden (rejected before sending)
        var tailscalePost = await client.SetRoutingModeAsync(new RoutingPolicyConfig { Mode = "aggressive" }, "100.64.0.10", srv.BoundPort, hostToken);
        Assert.False(tailscalePost.Ok);
        Assert.Equal(403, tailscalePost.StatusCode);

        // 3. Authenticated RFC1918 GET /oflo/routing -> returns default "medium"
        var authGet = await client.GetRoutingConfigAsync("127.0.0.1", srv.BoundPort, bearerToken: hostToken);
        Assert.True(authGet.Ok, authGet.Error);
        Assert.Equal("medium", authGet.Data!.Mode);
        Assert.True(authGet.Data.AutoEscalateOnFailure);

        // 4. Authenticated RFC1918 POST /oflo/routing -> updates OfloConfig.Routing cleanly
        var postRes = await client.SetRoutingModeAsync(
            new RoutingPolicyConfig { Mode = "aggressive", AutoEscalateOnFailure = false, MaxLocalRetries = 2, ZeroLlmAlwaysOn = true },
            "127.0.0.1",
            srv.BoundPort,
            bearerToken: hostToken);
        Assert.True(postRes.Ok, postRes.Error);
        Assert.Equal("aggressive", postRes.Data!.Routing.Mode);
        Assert.False(postRes.Data.Routing.AutoEscalateOnFailure);
        Assert.Equal("aggressive", cfgStore.Load().Routing.Mode);
        Assert.False(cfgStore.Load().Routing.AutoEscalateOnFailure);

        // 5. Invalid mode rejected cleanly with 400 Bad Request
        using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(5) };
        using var badReq = new HttpRequestMessage(HttpMethod.Post, $"http://127.0.0.1:{srv.BoundPort}/oflo/routing");
        badReq.Headers.Authorization = new AuthenticationHeaderValue("Bearer", hostToken);
        badReq.Content = new StringContent("{\"mode\":\"turbo-invalid\"}", Encoding.UTF8, "application/json");
        using var badResp = await http.SendAsync(badReq);
        Assert.Equal(HttpStatusCode.BadRequest, badResp.StatusCode);
    }

    [Fact]
    public void ResolveRustMcpExe_ResolvesRepoAndUserLocalAideBinAndBuildsSwitchEngineArgs()
    {
        string prevEnv = Environment.GetEnvironmentVariable("OFLO_MCP_EXE") ?? "";
        try
        {
            Environment.SetEnvironmentVariable("OFLO_MCP_EXE", null);

            // 1. Resolves <repoRoot>/rust/bin/oflo-mcp.exe cleanly
            string repoCase = MakeSubdir("rust-mcp-repo");
            string repoBinDir = Path.Combine(repoCase, "rust", "bin");
            Directory.CreateDirectory(repoBinDir);
            string repoExe = Path.Combine(repoBinDir, "oflo-mcp.exe");
            File.WriteAllText(repoExe, "stub");

            string? resolvedRepo = EngineOrchestratorService.ResolveRustMcpExe(
                configStore: null,
                repoRootOverride: repoCase,
                userProfileOverride: MakeSubdir("empty-profile-1"));
            Assert.Equal(Path.GetFullPath(repoExe), resolvedRepo);

            // 2. Resolves ~/local-aide/bin/oflo-mcp.exe when repo bin is absent
            string fakeProfile = MakeSubdir("rust-mcp-profile");
            string userBinDir = Path.Combine(fakeProfile, "local-aide", "bin");
            Directory.CreateDirectory(userBinDir);
            string userExe = Path.Combine(userBinDir, "oflo-mcp.exe");
            File.WriteAllText(userExe, "stub");

            string? resolvedUser = EngineOrchestratorService.ResolveRustMcpExe(
                configStore: null,
                repoRootOverride: MakeSubdir("empty-repo"),
                userProfileOverride: fakeProfile);
            Assert.Equal(Path.GetFullPath(userExe), resolvedUser);

            // 2b. LanStatsServer.ResolveRustMcpExe() resolves cleanly via OfloConfigStore
            string srvStateDir = MakeSubdir("rust-mcp-srv-state");
            var srvStore = new OfloConfigStore(srvStateDir, repoRootOverride: repoCase);
            using var srv = new LanStatsServer(new TelemetryStore(srvStateDir), port: 0, enableBackgroundServices: false, ofloConfigStore: srvStore);
            Assert.Equal(Path.GetFullPath(repoExe), srv.ResolveRustMcpExe());

            // 3. BuildRustSwitchEngineArgs emits pure Rust CLI flags for auto & manual slots
            var autoArgs = EngineOrchestratorService.BuildRustSwitchEngineArgs("qwen2.5-coder:14b", SlotConfig.DefaultAuto);
            Assert.Equal("switch-engine", autoArgs[0]);
            Assert.Equal("--model", autoArgs[1]);
            Assert.Equal("qwen2.5-coder:14b", autoArgs[2]);
            Assert.Equal("--slots", autoArgs[3]);
            Assert.Equal("auto", autoArgs[4]);

            var manualSlots = SlotConfig.DefaultAuto with { Mode = SlotAllocationMode.Manual, ManualCount = 3, ResolvedCount = 3 };
            var manualArgs = EngineOrchestratorService.BuildRustSwitchEngineArgs("qwen2.5-coder:14b", manualSlots);
            Assert.Equal("switch-engine", manualArgs[0]);
            Assert.Equal("--model", manualArgs[1]);
            Assert.Equal("qwen2.5-coder:14b", manualArgs[2]);
            Assert.Equal("--slots", manualArgs[3]);
            Assert.Equal("3", manualArgs[4]);
        }
        finally
        {
            Environment.SetEnvironmentVariable("OFLO_MCP_EXE", string.IsNullOrEmpty(prevEnv) ? null : prevEnv);
        }
    }

    private sealed class MockHttpHandler : HttpMessageHandler
    {
        private readonly Func<HttpRequestMessage, HttpResponseMessage> _responder;
        public MockHttpHandler(Func<HttpRequestMessage, HttpResponseMessage> responder) => _responder = responder;
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
            => Task.FromResult(_responder(request));
    }
}
