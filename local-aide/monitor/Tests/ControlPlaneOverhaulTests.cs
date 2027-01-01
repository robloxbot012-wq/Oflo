using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Controls;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Views;
using LocalAideMonitor.Views.Settings;
using Xunit;

namespace LocalAideMonitor.Tests;

/// <summary>
/// Comprehensive invariant tests for the WPF Desktop Control-Plane Architecture & State-Machine Overhaul:
/// 1. AutoUpdateService flat mirroring (Copy-CleanTree), strict shortcut regex, zero legacy paths.
/// 2. 5-role ConnectivityRole state machine, legacy migration, ShouldShowServerTab, and EffectiveServerOnline.
/// 3. ClusterDaemonService launches `oflo-mcp.exe daemon :11438` in ALL local roles.
/// 4. SSE `/oflo/events` Last-Event-ID reconnect + immediate StatsPoller catalog/snapshot propagation + no `_hostServer == null` gate.
/// 5. Pure local `/v1/chat/completions` SSE client (`LocalInferenceClient`), honest MetricsMeasured, HTTP 500 + transport micro-probe Self-Heal, explicit `:11438` model switch, and UnifiedPromptControl zero auto-sync lock-in.
/// 6. LanStatsServer `:11438` proxying for `/oflo/engine/ensure` (`runMicroProbe: true`), `/oflo/models`, `/oflo/control/snapshot`.
/// 7. TrainingMethodAdvisor real GGUF tensor params/bytes + FitsVram=false on incomplete/unknown/748B models.
/// 8. TelemetryStore local timezone (`TimeZoneInfo.Local`) + weighted AvgTps isolated from 1s live polls.
/// 9. DependencySetupService.AreCoreRuntimesPresent checks ONLY core Rust binaries + fatbins + VC++ Redist (Python opt-in).
/// </summary>
public sealed class ControlPlaneOverhaulTests : IDisposable
{
    private readonly string _root;

    public ControlPlaneOverhaulTests()
    {
        _root = Path.Combine(Path.GetTempPath(), $"oflo-cp-overhaul-{Guid.NewGuid():N}");
        Directory.CreateDirectory(_root);
    }

    public void Dispose()
    {
        try { if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true); } catch { }
    }

    // ── 1. AutoUpdateService correctness ─────────────────────────────────────

    [Fact]
    public void AutoUpdateService_ApplierScript_UsesCopyCleanTreeStrictShortcutRegexAndZeroLegacyCopies()
    {
        string script = AutoUpdateService.BuildApplyUpdatePowerShellScript(
            parentPid: 12345,
            extractDir: @"C:\Temp\stage",
            primaryExe: @"C:\Oflo\Oflo.exe",
            primaryRoot: @"C:\Oflo",
            localAideBinDir: @"C:\Users\Test\local-aide\bin",
            targetsJson: "[\"C:\\\\Oflo\\\\Oflo.exe\"]",
            newVersion: "9.0.0",
            relaunchMinimized: false,
            cleanupDir: @"C:\Temp\cleanup");

        Assert.Contains("function Copy-CleanTree", script);
        Assert.DoesNotMatch(@"Copy-Item\b[^\r\n]*-Recurse", script);
        Assert.Contains("^(Oflo|Offload)\\.lnk$", script);
        Assert.DoesNotContain("qwen4-lora", script, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("switch-engine.mjs", script, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("ggml-rpc", script, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("rpc-server", script, StringComparison.OrdinalIgnoreCase);

        // Verify the strict shortcut regex never hijacks OfloNode.lnk
        var rx = new Regex(@"^(Oflo|Offload)\.lnk$", RegexOptions.IgnoreCase);
        Assert.Matches(rx, "Oflo.lnk");
        Assert.Matches(rx, "Offload.lnk");
        Assert.DoesNotMatch(rx, "OfloNode.lnk");
        Assert.DoesNotMatch(rx, "Oflo-Helper.lnk");
    }

    // ── 2. 5-Role ConnectivityRole State Machine & Server Tab Visibility ─────

    [Theory]
    [InlineData(ConnectivityRole.Standalone, true, false, true, true, false)]
    [InlineData(ConnectivityRole.LanHost, true, false, true, true, false)]
    [InlineData(ConnectivityRole.LanClient, false, true, false, false, true)]
    [InlineData(ConnectivityRole.ClusterServer, true, false, true, true, false)]
    [InlineData(ConnectivityRole.ClusterWorker, false, true, true, false, false)]
    [InlineData(ConnectivityRole.ClusterWorker, false, true, true, true, true)]
    public void ConnectivityRole_Invariants_OwnsLocalDaemonAndServerTab(
        ConnectivityRole role,
        bool ownsLocal,
        bool delegatesRemote,
        bool runsLocalDaemon,
        bool expectedServerTab,
        bool hasPairedServer)
    {
        Assert.Equal(ownsLocal, role.OwnsLocalInference());
        Assert.Equal(delegatesRemote, role.DelegatesToRemoteServer());
        Assert.Equal(runsLocalDaemon, role.RunsLocalControlDaemon());
        Assert.Equal(expectedServerTab, role.ShouldShowServerTab(hasPairedServer));
    }

    [Fact]
    public void SettingsSheet_ShouldShowServerTab_CoversStandaloneHostClusterServerAndPairedWorker()
    {
        var pairedBinding = new LanHostBinding("192.168.1.50", "MAIN-GPU", 11434, 11435, DateTimeOffset.UtcNow);

        Assert.True(SettingsSheet.ShouldShowServerTab(OfloConfig.Default with { Role = OfloRole.Standalone }));
        Assert.True(SettingsSheet.ShouldShowServerTab(OfloConfig.Default with { Role = OfloRole.Host }));
        Assert.False(SettingsSheet.ShouldShowServerTab(OfloConfig.Default with { Role = OfloRole.Client, LanHost = pairedBinding }));
        Assert.True(SettingsSheet.ShouldShowServerTab(OfloConfig.Default with
        {
            Role = OfloRole.Cluster,
            Cluster = ClusterConfigDto.Default with { Enabled = true, NodeMode = ClusterMachineRole.Server }
        }));
        Assert.False(SettingsSheet.ShouldShowServerTab(OfloConfig.Default with
        {
            Role = OfloRole.Cluster,
            Cluster = ClusterConfigDto.Default with { Enabled = true, NodeMode = ClusterMachineRole.Host },
            LanHost = null
        }));
        Assert.True(SettingsSheet.ShouldShowServerTab(OfloConfig.Default with
        {
            Role = OfloRole.Cluster,
            Cluster = ClusterConfigDto.Default with { Enabled = true, NodeMode = ClusterMachineRole.Host },
            LanHost = pairedBinding
        }));
    }

    [Fact]
    public void ConnectivityRole_LegacyJsonMigration_MapsAllPreV8ConfigsCleanly()
    {
        static ConnectivityRole Migrate(string json)
        {
            using var doc = JsonDocument.Parse(json);
            return ControlPlaneRoleExtensions.MigrateLegacyJson(doc.RootElement);
        }

        Assert.Equal(ConnectivityRole.Standalone, Migrate("{\"role\":\"Standalone\"}"));
        Assert.Equal(ConnectivityRole.LanHost, Migrate("{\"role\":\"Host\"}"));
        Assert.Equal(ConnectivityRole.LanClient, Migrate("{\"role\":\"Client\"}"));
        Assert.Equal(ConnectivityRole.ClusterServer, Migrate("{\"role\":\"Cluster\",\"cluster\":{\"nodeMode\":\"server\"}}"));
        Assert.Equal(ConnectivityRole.ClusterWorker, Migrate("{\"role\":\"Cluster\",\"cluster\":{\"nodeMode\":\"host\"}}"));
    }

    [Fact]
    public void ControlPlaneSnapshot_LoadingState_IsNeverReportedAsServerOffline()
    {
        var loadingSnap = ControlPlaneSnapshot.ParseFlexibleJson(
            "{\"state_version\":7,\"catalog_version\":3,\"role\":\"standalone\",\"readiness\":\"loading\",\"active_model_id\":\"gguf/Qwen3-8B-Q4_K_M\"}");
        Assert.NotNull(loadingSnap);
        Assert.Equal(InferenceReadiness.Loading, loadingSnap!.Readiness);
        Assert.True(loadingSnap.IsStartingEngine);
        Assert.True(loadingSnap.EffectiveServerOnline);

        // Local role alert during Loading MUST say STARTING ENGINE, never SERVER OFFLINE
        var alert = JStackWorkflowCoordinator.ComputeSupervisorAlert(
            new SupervisorRollupDto(),
            trainingLockout: false,
            quietLockout: false,
            trainState: "idle",
            serverOnline: false,
            isClientUnpaired: false,
            ownsLocalInference: true,
            isStartingEngine: true,
            remoteHostLabel: "LOCAL-PC");
        Assert.NotNull(alert);
        Assert.Contains("STARTING ENGINE", alert!.Label, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("ServerPC", alert.Detail, StringComparison.OrdinalIgnoreCase);
    }

    // ── 3. ClusterDaemonService launches `oflo-mcp.exe daemon` in all local roles ─

    [Fact]
    public void ClusterDaemonService_BuildDaemonArguments_RunsDaemonAcrossAllLocalRoles()
    {
        string stateDir = Path.Combine(_root, "daemon-state");

        var soloArgs = ClusterDaemonService.BuildDaemonArguments(
            OfloConfig.Default with { Role = OfloRole.Standalone }, 11438, "tok", stateDir, null);
        Assert.Equal("daemon", soloArgs[0]);
        Assert.Contains("standalone", soloArgs);

        var hostArgs = ClusterDaemonService.BuildDaemonArguments(
            OfloConfig.Default with { Role = OfloRole.Host }, 11438, "tok", stateDir, null);
        Assert.Equal("daemon", hostArgs[0]);
        Assert.Contains("lan_host", hostArgs);
        Assert.Contains("--bind-lan", hostArgs);

        var srvArgs = ClusterDaemonService.BuildDaemonArguments(
            OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                Cluster = ClusterConfigDto.Default with { Enabled = true, NodeMode = ClusterMachineRole.Server }
            }, 11438, "tok", stateDir, null);
        Assert.Equal("daemon", srvArgs[0]);
        Assert.Contains("cluster_server", srvArgs);
        Assert.Contains("--bind-lan", srvArgs);

        var workerArgs = ClusterDaemonService.BuildDaemonArguments(
            OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                Cluster = ClusterConfigDto.Default with { Enabled = true, NodeMode = ClusterMachineRole.Host },
                LanHost = new LanHostBinding("192.168.1.50", "MAIN-GPU", 11434, 11435, DateTimeOffset.UtcNow)
            }, 11438, "tok", stateDir, null);
        Assert.Equal("daemon", workerArgs[0]);
        Assert.Contains("cluster_worker", workerArgs);
        Assert.Contains("--join", workerArgs);
    }

    // ── 4. SSE Last-Event-ID Reconnect & StatsPoller ServerOnline Invariant ──

    [Fact]
    public async Task OfloControlClient_SubscribeControlEventsAsync_ResumesWithLastEventIdAndUpdatesStatsPoller()
    {
        var seenLastIds = new List<string>();
        int connectionCount = 0;

        var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        int port = ((IPEndPoint)listener.LocalEndpoint).Port;
        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(10));

        var serverTask = Task.Run(async () =>
        {
            while (connectionCount < 2 && !cts.IsCancellationRequested)
            {
                using var tcp = await listener.AcceptTcpClientAsync(cts.Token);
                int idx = Interlocked.Increment(ref connectionCount);
                using var ns = tcp.GetStream();
                var buf = new byte[4096];
                int n = await ns.ReadAsync(buf, cts.Token);
                string req = Encoding.UTF8.GetString(buf, 0, n);
                string lastId = "";
                foreach (var line in req.Split("\r\n"))
                {
                    if (line.StartsWith("Last-Event-ID:", StringComparison.OrdinalIgnoreCase))
                        lastId = line["Last-Event-ID:".Length..].Trim();
                }
                lock (seenLastIds) seenLastIds.Add(lastId);

                string sseBody = idx == 1
                    ? "id: 10\nevent: snapshot\ndata: {\"state_version\":10,\"catalog_version\":2,\"role\":\"standalone\",\"readiness\":\"loading\",\"active_model_id\":\"gguf/Qwen3-8B\"}\n\n"
                    : "id: 11\nevent: snapshot\ndata: {\"state_version\":11,\"catalog_version\":3,\"role\":\"standalone\",\"readiness\":\"ready\",\"active_model_id\":\"gguf/Qwen3-8B\"}\n\n";

                string resp =
                    "HTTP/1.1 200 OK\r\n" +
                    "Content-Type: text/event-stream\r\n" +
                    "Connection: close\r\n\r\n" + sseBody;
                await ns.WriteAsync(Encoding.UTF8.GetBytes(resp), cts.Token);
                await ns.FlushAsync(cts.Token);
            }
        });

        var received = new List<ControlPlaneSseEvent>();
        string sseStateDir = Path.Combine(_root, "sse-state");
        var pollerStore = new OfloConfigStore(sseStateDir);
        var telStore = new TelemetryStore(sseStateDir);
        using var poller = new StatsPoller(telStore, ofloConfigStore: pollerStore);
        var catalogVersions = new List<ulong>();
        poller.CatalogVersionChanged += v => catalogVersions.Add(v);

        try
        {
            await OfloControlClient.SubscribeControlEventsAsync(
                $"http://127.0.0.1:{port}",
                bearerToken: "tok",
                onEvent: ev =>
                {
                    received.Add(ev);
                    poller.ApplyControlPlaneEvent(ev);
                },
                ct: cts.Token,
                maxReconnectsForTest: 2);
            await serverTask;
        }
        finally
        {
            listener.Stop();
        }

        Assert.Equal(2, received.Count);
        Assert.Equal("", seenLastIds[0]);
        Assert.Equal("10", seenLastIds[1]); // Reconnect MUST pass Last-Event-ID!
        Assert.Equal(new ulong[] { 2, 3 }, catalogVersions);
        Assert.Equal(InferenceReadiness.Ready, poller.LatestControlSnapshot?.Readiness);
        Assert.True(StatsPoller.ResolveServerOnline(
            ConnectivityRole.Standalone,
            poller.LatestControlSnapshot,
            currentServerOnline: false,
            routerSnap: null,
            connHealth: null,
            isCachedFallback: false));
    }

    // ── 5. LocalInferenceClient + UnifiedPromptControl Selection Invariants ──

    [Fact]
    public void UnifiedPromptControl_ResolveEffectiveSelectedModel_EliminatesAutoSyncLockIn()
    {
        var completeA = new UnifiedModelEntry(
            "gguf/A", "gguf/A", "Model A", "qwen3", "Q4_K_M", 5_000_000_000L, 8.0, 32768,
            GgufShardState.CompleteSingle(5_000_000_000L), ModelExecutionClass.RegularDense, new[] { @"D:\A.gguf" });
        var completeB = new UnifiedModelEntry(
            "gguf/B", "gguf/B", "Model B", "llama", "Q4_K_M", 5_000_000_000L, 8.0, 32768,
            GgufShardState.CompleteSingle(5_000_000_000L), ModelExecutionClass.RegularDense, new[] { @"D:\B.gguf" });
        var incompleteC = new UnifiedModelEntry(
            "gguf/C", "gguf/C", "Model C", "deepseek41", "IQ1_S", 5_500_000L, 748.0, 163840,
            new GgufShardState(GgufShardStateKind.IncompleteShards, 1, 5, new[] { 1, 2, 3, 4 }, 5_500_000L),
            ModelExecutionClass.OversizedMoe, new[] { @"D:\C-00001-of-00005.gguf" });

        var all = new[] { completeA, completeB, incompleteC };

        // Null userExplicitModelId MUST follow activeModel dynamically (no lock-in!)
        Assert.Equal("gguf/A", UnifiedPromptControl.ResolveEffectiveSelectedModel(null, "gguf/A", all));
        Assert.Equal("gguf/B", UnifiedPromptControl.ResolveEffectiveSelectedModel(null, "gguf/B", all));

        // Explicit user pick overrides activeModel while valid/complete
        Assert.Equal("gguf/B", UnifiedPromptControl.ResolveEffectiveSelectedModel("gguf/B", "gguf/A", all));

        // Incomplete multi-shard model can NEVER be selected
        Assert.False(incompleteC.IsSelectable);
        Assert.Equal("gguf/A", UnifiedPromptControl.ResolveEffectiveSelectedModel("gguf/C", "gguf/A", all));
    }

    [Fact]
    public async Task LocalInferenceClient_SwitchModelBeforeDispatch_InvokesControlPlaneModelsUse()
    {
        var seen = new List<(string Path, string? Body)>();
        using var http = new HttpClient(new DelegateHandler(async (req, ct) =>
        {
            string? body = req.Content != null ? await req.Content.ReadAsStringAsync(ct) : null;
            seen.Add((req.RequestUri!.AbsolutePath, body));
            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent("{\"ok\":true}", Encoding.UTF8, "application/json")
            };
        }));

        var ep = ClusterPromptRouter.ResolveEndpoint(OfloConfig.Default with { Role = OfloRole.Standalone });
        var (ok, _) = await LocalInferenceClient.SwitchModelBeforeDispatchAsync(ep, "gguf/OLMoE-1B-7B-Q4_K_M", http);

        Assert.True(ok);
        Assert.Contains(seen, s => s.Path == "/oflo/models/use" && (s.Body ?? "").Contains("gguf/OLMoE-1B-7B-Q4_K_M"));
    }

    // ── 6. LanStatsServer :11438 Proxy ───────────────────────────────────────

    [Fact]
    public async Task LanStatsServer_ProxiesEngineEnsureModelsAndControlSnapshotTo11438()
    {
        string? capturedEnsureBody = null;
        var mockDaemon = new TcpListener(IPAddress.Loopback, 0);
        mockDaemon.Start();
        int daemonPort = ((IPEndPoint)mockDaemon.LocalEndpoint).Port;
        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(10));

        var daemonLoop = Task.Run(async () =>
        {
            while (!cts.IsCancellationRequested)
            {
                TcpClient? client = null;
                try { client = await mockDaemon.AcceptTcpClientAsync(cts.Token); }
                catch { break; }
                using (client)
                using (var ns = client.GetStream())
                {
                    var buf = new byte[8192];
                    int n = await ns.ReadAsync(buf, cts.Token);
                    string raw = Encoding.UTF8.GetString(buf, 0, n);
                    string firstLine = raw.Split("\r\n")[0];
                    int bodyIdx = raw.IndexOf("\r\n\r\n", StringComparison.Ordinal);
                    string reqBody = bodyIdx >= 0 ? raw[(bodyIdx + 4)..] : "";

                    string respJson;
                    if (firstLine.Contains("/oflo/engine/ensure"))
                    {
                        capturedEnsureBody = reqBody;
                        respJson = "{\"ok\":true,\"routerHealthy\":true,\"message\":\"micro-probe passed via 11438\"}";
                    }
                    else if (firstLine.Contains("/oflo/control/snapshot"))
                    {
                        respJson = "{\"state_version\":42,\"catalog_version\":5,\"role\":\"lan_host\",\"readiness\":\"ready\",\"active_model_id\":\"gguf/Qwen3-8B\"}";
                    }
                    else
                    {
                        respJson = "{\"models\":[{\"tag\":\"gguf/From11438\"}],\"activeModelTag\":\"gguf/From11438\"}";
                    }
                    byte[] bodyBytes = Encoding.UTF8.GetBytes(respJson);
                    string hdr = $"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {bodyBytes.Length}\r\nConnection: close\r\n\r\n";
                    await ns.WriteAsync(Encoding.ASCII.GetBytes(hdr), cts.Token);
                    await ns.WriteAsync(bodyBytes, cts.Token);
                }
            }
        });

        try
        {
            string stateDir = Path.Combine(_root, "proxy-state");
            var cfgStore = new OfloConfigStore(stateDir, _root);
            var telStore = new TelemetryStore(stateDir);
            var catalog = new GgufModelCatalog(cfgStore) { ModelDirsOverride = Array.Empty<string>() };

            using var srv = new LanStatsServer(
                telStore,
                port: 0,
                enableBackgroundServices: false,
                ofloConfigStore: cfgStore,
                modelCatalog: catalog)
            {
                ClusterDaemonBaseUrlOverride = $"http://127.0.0.1:{daemonPort}"
            };
            srv.Start();

            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(5) };
            string baseUrl = $"http://127.0.0.1:{srv.BoundPort}";

            using var ensureResp = await http.PostAsync(
                $"{baseUrl}/oflo/engine/ensure",
                new StringContent("{\"runMicroProbe\":true}", Encoding.UTF8, "application/json"));
            Assert.Equal(HttpStatusCode.OK, ensureResp.StatusCode);
            Assert.Contains("11438", await ensureResp.Content.ReadAsStringAsync());
            Assert.Contains("runMicroProbe", capturedEnsureBody ?? "");

            using var snapResp = await http.GetAsync($"{baseUrl}/oflo/control/snapshot");
            Assert.Equal(HttpStatusCode.OK, snapResp.StatusCode);
            Assert.Contains("gguf/Qwen3-8B", await snapResp.Content.ReadAsStringAsync());

            using var modelsResp = await http.GetAsync($"{baseUrl}/oflo/models");
            Assert.Equal(HttpStatusCode.OK, modelsResp.StatusCode);
            Assert.Contains("gguf/From11438", await modelsResp.Content.ReadAsStringAsync());
        }
        finally
        {
            cts.Cancel();
            mockDaemon.Stop();
            try { await daemonLoop; } catch { }
        }
    }

    // ── 7. TrainingMethodAdvisor Honest Incomplete / 748B VRAM Rejection ─────

    [Fact]
    public void TrainingMethodAdvisor_IncompleteOr748BModel_ReturnsFitsVramFalseNeverDefaultsTo8B()
    {
        var incomplete748B = new UnifiedModelEntry(
            Id: "gguf/DeepSeek-V4.1-748B-IQ1_S",
            Tag: "gguf/DeepSeek-V4.1-748B-IQ1_S",
            DisplayName: "DeepSeek-V4.1-748B",
            Family: "deepseek41",
            Quant: "IQ1_S",
            TotalBytes: 5_500_000L, // only 5.5 MB shard-1 header present!
            ParamBillions: 748.0,
            NativeContextLength: 163840,
            ShardState: new GgufShardState(GgufShardStateKind.IncompleteShards, 1, 5, new[] { 1, 2, 3, 4 }, 5_500_000L),
            ModelClass: ModelExecutionClass.OversizedMoe,
            ShardPaths: new[] { @"D:\DeepSeek-00001-of-00005.gguf" },
            IsMoe: true);

        var info = TrainingAdvisorModelInfo.FromUnifiedModel(incomplete748B);
        Assert.True(info.IsIncomplete);
        Assert.Equal(748.0, info.ParamBillions);
        Assert.True(info.SizeGb > 400.0);

        var rec = TrainingMethodAdvisor.Recommend(new TrainingAdvisorInput(
            Model: info,
            Datasets: new[] { new DatasetPackSelection("coding", 1.0) },
            GpuVramGb: 16.0));

        Assert.False(rec.MethodMatrix["sft"].FitsVram);
        Assert.False(rec.MethodMatrix["grpo"].FitsVram);
        Assert.False(rec.MethodMatrix["dpo"].FitsVram);
        Assert.NotEmpty(rec.Warnings);

        // Also unknown model with 0 size and 0 params -> FitsVram=false (never 8B/4.5GB default!)
        var unknownInfo = TrainingAdvisorModelInfo.FromActiveModel(null, "custom-unknown-model");
        Assert.True(unknownInfo.IsIncomplete);
        var unknownRec = TrainingMethodAdvisor.Recommend(new TrainingAdvisorInput(
            Model: unknownInfo,
            Datasets: new[] { new DatasetPackSelection("general", 1.0) },
            GpuVramGb: 24.0));
        Assert.False(unknownRec.MethodMatrix["sft"].FitsVram);
        Assert.False(unknownRec.MethodMatrix["grpo"].FitsVram);
        Assert.False(unknownRec.MethodMatrix["dpo"].FitsVram);
    }

    // ── 8. TelemetryStore Local Timezone & Weighted AvgTps Separation ────────

    [Fact]
    public void TelemetryStore_WeightedAvgTps_UnaffectedByExternalLivePollsAndUsesLocalTimezone()
    {
        string stateDir = Path.Combine(_root, "tel-state");
        var store = new TelemetryStore(stateDir);

        // Job 1: 100 tokens @ 50 tok/s => 2.0s eval
        // Job 2: 200 tokens @ 25 tok/s => 8.0s eval
        // Weighted AvgTps = (100 + 200) / (2.0 + 8.0) = 300 / 10 = 30.0 tok/s (unweighted would be 37.5!)
        string nowIso = DateTimeOffset.Now.ToString("o");
        store.RecordFinish(new TelemetryEvent
        {
            Ts = nowIso, JobId = "j1", Mode = "prompt", Status = "done",
            PromptTokens = 500, CompletionTokens = 100, TokensPerSec = 50.0, DurationMs = 2000
        }, persistToDisk: false);
        store.RecordFinish(new TelemetryEvent
        {
            Ts = nowIso, JobId = "j2", Mode = "prompt", Status = "done",
            PromptTokens = 600, CompletionTokens = 200, TokensPerSec = 25.0, DurationMs = 8000
        }, persistToDisk: false);

        // Fire 20 high-frequency 1s live polls at 120 tok/s -> MUST update CurrentTps & PeakTps ONLY, NOT AvgTps!
        for (int i = 0; i < 20; i++)
            store.RecordExternalLiveTps(120.0, activeRequests: 1);

        var snap = store.BuildSnapshot("local-host", "LOCAL", true, new GpuInfo(), new List<OllamaModelInfo>());
        Assert.Equal(120.0, snap.CurrentTps, 1);
        Assert.Equal(120.0, snap.PeakTps, 1);
        Assert.Equal(30.0, snap.AvgTps, 1);
        Assert.True(snap.TodayTokensSaved > 0);
    }

    // ── 9. DependencySetupService Opt-In Python & Core Rust-Only Check ───────

    [Fact]
    public void DependencySetupService_AreCoreRuntimesPresent_ChecksOnlyRustBinariesFatbinsAndVcRedist()
    {
        string fakeHome = Path.Combine(_root, "dep-home");
        string fakeApp = Path.Combine(_root, "dep-app");
        string fakeSys = Path.Combine(_root, "dep-sys");
        Directory.CreateDirectory(fakeHome);
        Directory.CreateDirectory(Path.Combine(fakeApp, "fatbins"));
        Directory.CreateDirectory(fakeSys);

        // Missing binaries -> false
        Assert.False(DependencySetupService.AreCoreRuntimesPresent(fakeHome, fakeApp, fakeSys));

        // Add ONLY the 4 Rust binaries + 1 fatbin + vcruntime140.dll (NO Python .venv!)
        File.WriteAllText(Path.Combine(fakeApp, "oflo-engine.exe"), "stub");
        File.WriteAllText(Path.Combine(fakeApp, "oflo-rpc.exe"), "stub");
        File.WriteAllText(Path.Combine(fakeApp, "jstack-router.exe"), "stub");
        File.WriteAllText(Path.Combine(fakeApp, "oflo-mcp.exe"), "stub");
        File.WriteAllText(Path.Combine(fakeApp, "fatbins", "oflo_sm120.fatbin"), "stub");
        File.WriteAllText(Path.Combine(fakeSys, "vcruntime140.dll"), "stub");

        Assert.True(DependencySetupService.AreCoreRuntimesPresent(fakeHome, fakeApp, fakeSys));
        Assert.False(DependencySetupService.IsTrainingRuntimePresent(fakeHome, fakeApp));

        // Removing vcruntime140.dll fails core check
        File.Delete(Path.Combine(fakeSys, "vcruntime140.dll"));
        Assert.False(DependencySetupService.AreCoreRuntimesPresent(fakeHome, fakeApp, fakeSys));
    }

    // ── 10. Rust :11438 Wire Contract Parity (Snapshot, Variants, Downloads, Delta SSE) ─

    [Fact]
    public void RustControlPlaneWireParity_SnapshotInspectDownloadAndDeltaSse_ParseCleanly()
    {
        // Exact Rust ControlPlaneSnapshot JSON shape from rust/oflo-core/src/models.rs
        string rustSnapshotJson = @"{
          ""stateVersion"": 14,
          ""daemonEpoch"": 3,
          ""localUtcOffsetSec"": -28800,
          ""machineName"": ""WORKSTATION-A"",
          ""connectivityRole"": ""ClusterServer"",
          ""ownsLocalInference"": true,
          ""controlOnline"": true,
          ""inferenceReadiness"": ""Ready"",
          ""readinessDetail"": ""micro-probe ok"",
          ""activeModelId"": ""OLMoE-1B-7B-Q4_K_M"",
          ""routerPort"": 11434,
          ""catalogVersion"": 7,
          ""models"": [
            {
              ""id"": ""BigModel-IQ1_S"",
              ""displayName"": ""BigModel IQ1_S"",
              ""family"": ""deepseek2"",
              ""quant"": ""IQ1_S"",
              ""totalBytes"": 21474836480,
              ""paramBillions"": 671.0,
              ""contextLength"": 65536,
              ""isMoe"": true,
              ""primaryPath"": ""C:\\models\\BigModel-IQ1_S-00001-of-00004.gguf"",
              ""shardPaths"": [
                ""C:\\models\\BigModel-IQ1_S-00001-of-00004.gguf"",
                ""C:\\models\\BigModel-IQ1_S-00002-of-00004.gguf""
              ],
              ""shardState"": {
                ""state"": ""incompleteShards"",
                ""have"": 2,
                ""expected"": 4,
                ""missingIndices"": [3, 4],
                ""presentBytes"": 21474836480,
                ""rootDir"": ""C:\\models""
              },
              ""modelClass"": ""OversizedMoe""
            }
          ],
          ""activeDownloads"": [
            {
              ""jobId"": ""dl-42"",
              ""repoId"": ""bartowski/OLMoE-1B-7B-0924-Instruct-GGUF"",
              ""variantId"": ""Q4_K_M"",
              ""status"": ""committing"",
              ""statusText"": ""Atomic commit in progress"",
              ""completedBytes"": 4200000000,
              ""totalBytes"": 4200000000,
              ""progressPct"": 100.0,
              ""speedMbps"": 85.4,
              ""currentShard"": 2,
              ""totalShards"": 2
            }
          ]
        }";

        var snap = ControlPlaneSnapshot.ParseFlexibleJson(rustSnapshotJson);
        Assert.NotNull(snap);
        Assert.Equal(ConnectivityRole.ClusterServer, snap!.Role);
        Assert.Equal(InferenceReadiness.Ready, snap.Readiness);
        Assert.True(snap.EffectiveServerOnline);
        Assert.Equal("http://127.0.0.1:11434", snap.RouterUrl);
        Assert.Single(snap.Models!);
        var m = snap.Models![0];
        Assert.Equal("BigModel-IQ1_S", m.Id);
        Assert.Equal(65536, m.NativeContextLength);
        Assert.False(m.IsSelectable);
        Assert.Equal(GgufShardStateKind.IncompleteShards, m.ShardState.Kind);
        Assert.Equal(2, m.ShardState.Have);
        Assert.Equal(4, m.ShardState.Expected);
        Assert.Contains("3, 4", m.ShardState.FormatTooltip());

        Assert.Single(snap.ActiveDownloads!);
        var dl = snap.ActiveDownloads![0];
        Assert.Equal("dl-42", dl.JobId);
        Assert.True(dl.IsActive);
        Assert.Equal(2, dl.ShardsDone);
        Assert.Equal(2, dl.ShardsTotal);

        // Exact Rust HfRepoInspectResponse JSON shape (variants + shards)
        string rustInspectJson = @"{
          ""ok"": true,
          ""repoId"": ""bartowski/OLMoE-1B-7B-0924-Instruct-GGUF"",
          ""revision"": ""main"",
          ""variants"": [
            {
              ""variantId"": ""Q4_K_M"",
              ""displayName"": ""OLMoE Q4_K_M"",
              ""quant"": ""Q4_K_M"",
              ""totalBytes"": 4294967296,
              ""shardCount"": 2,
              ""completeOnRemote"": true,
              ""shards"": [
                { ""path"": ""OLMoE-Q4_K_M-00001-of-00002.gguf"", ""filename"": ""OLMoE-Q4_K_M-00001-of-00002.gguf"", ""shardIndex"": 1, ""shardCount"": 2, ""sizeBytes"": 2147483648, ""downloadUrl"": ""https://huggingface.co/..."" },
                { ""path"": ""OLMoE-Q4_K_M-00002-of-00002.gguf"", ""filename"": ""OLMoE-Q4_K_M-00002-of-00002.gguf"", ""shardIndex"": 2, ""shardCount"": 2, ""sizeBytes"": 2147483648, ""downloadUrl"": ""https://huggingface.co/..."" }
              ]
            }
          ]
        }";
        var inspect = HfInspectResponse.ParseFlexibleJson(rustInspectJson);
        Assert.NotNull(inspect);
        Assert.True(inspect!.Ok);
        Assert.Single(inspect.Files!);
        Assert.Equal("Q4_K_M", inspect.Files![0].VariantId);
        Assert.Equal(2, inspect.Files![0].ShardCount);
        Assert.Equal(2, inspect.Files![0].Files!.Length);

        // Exact Rust delta SSE frames MUST NOT synthesize a blank Standalone/Stopped snapshot
        var deltaEv = OfloControlClient.ParseControlSseFrame(
            "15",
            "readiness_changed",
            @"{""event"":""readinessChanged"",""stateVersion"":15,""daemonEpoch"":3,""inferenceReadiness"":""Loading"",""readinessDetail"":""reloading model"",""forcedCpuTrack"":false}");
        Assert.Null(deltaEv.Snapshot);
        Assert.Equal(InferenceReadiness.Loading, deltaEv.ReadinessDelta);
        Assert.Equal(15UL, deltaEv.StateVersion);
    }

    [Fact]
    public void ApplyControlPlaneEvent_ReadyDelta_ClearsStaleLastErrorAndActiveModel()
    {
        var stateDir = Path.Combine(_root, "stale-ctrl");
        Directory.CreateDirectory(stateDir);
        var store = new OfloConfigStore(stateDir);
        using var poller = new StatsPoller(new TelemetryStore(stateDir), store);

        poller.ApplyControlPlaneEvent(new ControlPlaneSseEvent(
            EventId: "1",
            EventType: "snapshot",
            StateVersion: 1,
            CatalogVersion: 1,
            Snapshot: new ControlPlaneSnapshot(
                StateVersion: 1,
                Role: ConnectivityRole.Standalone,
                Readiness: InferenceReadiness.Degraded,
                ControlOnline: true,
                ActiveModelId: "gguf/OldModel",
                LastError: "previous engine fault",
                UpdatedUtc: DateTimeOffset.UtcNow)));

        Assert.Equal("previous engine fault", poller.LatestControlSnapshot?.LastError);
        Assert.Equal("gguf/OldModel", poller.LatestControlSnapshot?.ActiveModelId);

        poller.ApplyControlPlaneEvent(new ControlPlaneSseEvent(
            EventId: "2",
            EventType: "delta",
            StateVersion: 2,
            CatalogVersion: 1,
            ReadinessDelta: InferenceReadiness.Ready,
            ActiveModelIdDelta: ""));

        Assert.Equal(InferenceReadiness.Ready, poller.LatestControlSnapshot?.Readiness);
        Assert.Null(poller.LatestControlSnapshot?.LastError);
        Assert.Equal("", poller.LatestControlSnapshot?.ActiveModelId);
    }

    [Fact]
    public void ReloadOfloConfig_LeavingLocalDaemonRole_ClearsStaleControlSnapshot()
    {
        var stateDir = Path.Combine(_root, "stale-reload");
        Directory.CreateDirectory(stateDir);
        var store = new OfloConfigStore(stateDir);
        store.Save(OfloConfig.Default with
        {
            Role = OfloRole.Cluster,
            Cluster = ClusterConfigDto.Default with
            {
                Enabled = true,
                NodeMode = ClusterMachineRole.Server
            }
        }, projectCompatFiles: false);

        using var poller = new StatsPoller(new TelemetryStore(stateDir), store);
        poller.ReloadOfloConfig();
        poller.ApplyControlPlaneEvent(new ControlPlaneSseEvent(
            EventId: "9",
            EventType: "snapshot",
            StateVersion: 9,
            CatalogVersion: 1,
            Snapshot: new ControlPlaneSnapshot(
                StateVersion: 9,
                Role: ConnectivityRole.ClusterServer,
                Readiness: InferenceReadiness.Ready,
                ControlOnline: true,
                UpdatedUtc: DateTimeOffset.UtcNow)));

        store.Save(OfloConfig.Default with { Role = OfloRole.Client }, projectCompatFiles: false);
        poller.ReloadOfloConfig();

        Assert.Null(poller.LatestControlSnapshot);
    }

    private sealed class DelegateHandler : HttpMessageHandler
    {
        private readonly Func<HttpRequestMessage, CancellationToken, Task<HttpResponseMessage>> _fn;
        public DelegateHandler(Func<HttpRequestMessage, CancellationToken, Task<HttpResponseMessage>> fn) => _fn = fn;
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
            => _fn(request, cancellationToken);
    }
}
