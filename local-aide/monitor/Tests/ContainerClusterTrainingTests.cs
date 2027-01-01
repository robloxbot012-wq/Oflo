using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Views;
using LocalAideMonitor.Views.Settings;
using Xunit;

namespace Oflo.Tests;

public sealed class ContainerClusterTrainingTests
{
    private static string CreateTempDir(string prefix)
    {
        string path = Path.Combine(Path.GetTempPath(), $"oflo-ctrain-{prefix}-{Guid.NewGuid():N}");
        Directory.CreateDirectory(path);
        return path;
    }

    [Fact]
    public void ClusterTrainingConfigDto_SupportsContainerEngine_AllSixFreeTrainerBackends_AndFailLoudDefault()
    {
        var def = ClusterTrainingConfigDto.Default;
        Assert.True(def.ContainerEngine);
        Assert.Equal("native", def.TrainerBackend);
        Assert.False(def.RequireCluster);

        // Fail-loud requireCluster defaults ON whenever peers are paired unless AllowDegradedSolo is explicitly true
        Assert.False(def.EffectiveRequireCluster(hasPairedPeers: false));
        Assert.True(def.EffectiveRequireCluster(hasPairedPeers: true));
        Assert.False((def with { AllowDegradedSolo = true }).EffectiveRequireCluster(hasPairedPeers: true));
        Assert.True((def with { RequireCluster = true, AllowDegradedSolo = true }).EffectiveRequireCluster(hasPairedPeers: false));

        // All 6 free trainer backends normalize cleanly
        Assert.Equal(6, ClusterTrainerBackendCatalog.AllOptions.Count);
        Assert.Equal("native", ClusterTrainerBackendCatalog.Normalize("Native"));
        Assert.Equal("trl", ClusterTrainerBackendCatalog.Normalize("HF TRL"));
        Assert.Equal("unsloth", ClusterTrainerBackendCatalog.Normalize("Unsloth"));
        Assert.Equal("llama_factory", ClusterTrainerBackendCatalog.Normalize("LLaMA-Factory"));
        Assert.Equal("axolotl", ClusterTrainerBackendCatalog.Normalize("Axolotl"));
        Assert.Equal("torchtune", ClusterTrainerBackendCatalog.Normalize("TorchTune"));

        Assert.Equal("HF TRL", ClusterTrainerBackendCatalog.ToDisplayLabel("trl"));
        Assert.Equal("LLaMA-Factory", ClusterTrainerBackendCatalog.ToDisplayLabel("llama_factory"));
        Assert.Equal("TorchTune", ClusterTrainerBackendCatalog.ToDisplayLabel("torchtune"));

        var cfg = def with { ContainerEngine = true, TrainerBackend = "LLaMA-Factory", RequireCluster = true };
        string json = JsonSerializer.Serialize(cfg);
        Assert.Contains("\"containerEngine\":true", json);
        Assert.Contains("\"trainerBackend\":\"llama_factory\"", json);
        Assert.Contains("\"requireCluster\":true", json);

        var roundTrip = JsonSerializer.Deserialize<ClusterTrainingConfigDto>(json);
        Assert.NotNull(roundTrip);
        Assert.True(roundTrip!.ContainerEngine);
        Assert.Equal("llama_factory", roundTrip.TrainerBackend);
        Assert.True(roundTrip.RequireCluster);
    }

    [Fact]
    public void HardwareAndLinkFormatters_CoverAllFiveVendorsAndContainerLinkClasses()
    {
        Assert.Equal("CUDA", HardwareBackendFormatter.FormatBadge("cuda"));
        Assert.Equal("ROCm", HardwareBackendFormatter.FormatBadge("rocm"));
        Assert.Equal("XPU", HardwareBackendFormatter.FormatBadge("xpu"));
        Assert.Equal("MPS", HardwareBackendFormatter.FormatBadge("mps"));
        Assert.Equal("CPU", HardwareBackendFormatter.FormatBadge("cpu"));

        // Fallback inference from GPU name/vendor
        Assert.Equal("CUDA", HardwareBackendFormatter.FormatBadge(null, "NVIDIA", "RTX 5080"));
        Assert.Equal("ROCm", HardwareBackendFormatter.FormatBadge(null, "AMD", "Radeon RX 7900 XTX"));
        Assert.Equal("XPU", HardwareBackendFormatter.FormatBadge(null, "Intel", "Arc A770"));
        Assert.Equal("MPS", HardwareBackendFormatter.FormatBadge(null, "Apple", "M4 Max"));

        // Container engine link classes (direct_ethernet / lan_ethernet / wifi)
        Assert.Equal("ETH DIRECT", ClusterTelemetryFormatter.FormatLinkClassBadge("direct_ethernet"));
        Assert.Equal("ETH SWITCH", ClusterTelemetryFormatter.FormatLinkClassBadge("lan_ethernet"));
        Assert.Equal("LAN WI-FI", ClusterTelemetryFormatter.FormatLinkClassBadge("wifi"));
        Assert.Equal("ETH DIRECT 2.5G", ClusterTelemetryFormatter.FormatLinkClassBadge("direct_ethernet", 2500));
    }

    [Fact]
    public void ClusterTrainingStatusAndPlan_RoundTripExactRustAndPythonTelemetrySchemas()
    {
        // Rust #12 camelCase /oflo/cluster/train/status payload
        const string rustStatusJson = @"{
          ""active"": true,
          ""runId"": ""run-2026-01"",
          ""state"": ""running"",
          ""baseModel"": ""Qwen/Qwen2.5-14B-Instruct"",
          ""method"": ""grpo"",
          ""containerEngine"": true,
          ""trainerBackend"": ""trl"",
          ""hardwareBackend"": ""cuda"",
          ""runtimeMode"": ""docker_nat"",
          ""activeLinkClass"": ""direct_ethernet"",
          ""rttMs"": 0.35,
          ""goodputMbps"": 2410.5,
          ""telemetryUrl"": ""http://127.0.0.1:29520"",
          ""parallelismMode"": ""pipeline_1f1b"",
          ""step"": 42,
          ""totalSteps"": 200,
          ""loss"": 0.842,
          ""evalLoss"": 0.915,
          ""tokensPerSec"": 1840.2,
          ""clusterError"": """",
          ""devices"": [
            {
              ""nodeId"": ""coord-0"",
              ""hostname"": ""ServerPC"",
              ""role"": ""coordinator"",
              ""deviceBackend"": ""cuda"",
              ""deviceName"": ""NVIDIA RTX PRO 4000"",
              ""utilizationPct"": 96.5,
              ""memUsedMb"": 18100,
              ""memTotalMb"": 20480,
              ""tempC"": 67.0,
              ""linkClass"": ""direct_ethernet"",
              ""rttMs"": 0.35,
              ""goodputMbps"": 2410.5,
              ""stageIndex"": 0,
              ""layerRange"": ""0-19"",
              ""tokensPerSec"": 940.0,
              ""healthy"": true
            },
            {
              ""nodeId"": ""worker-1"",
              ""hostname"": ""AMD-Box"",
              ""role"": ""worker"",
              ""deviceBackend"": ""rocm"",
              ""deviceName"": ""AMD Radeon RX 7900 XTX"",
              ""utilizationPct"": 94.0,
              ""memUsedMb"": 21200,
              ""memTotalMb"": 24576,
              ""linkClass"": ""direct_ethernet"",
              ""rttMs"": 0.4,
              ""goodputMbps"": 2395.0,
              ""stageIndex"": 1,
              ""layerRange"": [20, 47],
              ""tokensPerSec"": 900.2,
              ""healthy"": true
            }
          ]
        }";

        var st = JsonSerializer.Deserialize<ClusterTrainingStatusSnapshot>(rustStatusJson);
        Assert.NotNull(st);
        Assert.True(st!.Active);
        Assert.Equal("run-2026-01", st.RunId);
        Assert.Equal("running", st.State);
        Assert.True(st.ContainerEngine);
        Assert.Equal("trl", st.TrainerBackend);
        Assert.Equal("cuda", st.HardwareBackend);
        Assert.Equal("docker_nat", st.RuntimeMode);
        Assert.Equal("direct_ethernet", st.ActiveLinkClass);
        Assert.Equal(0.35, st.RttMs);
        Assert.Equal(2410.5, st.GoodputMbps);
        Assert.Equal("http://127.0.0.1:29520", st.TelemetryUrl);
        Assert.Equal(42, st.Step);
        Assert.Equal(200, st.TotalSteps);
        Assert.NotNull(st.Devices);
        Assert.Equal(2, st.Devices!.Count);
        Assert.Equal("rocm", st.Devices[1].DeviceBackend);
        Assert.Equal("20-47", st.Devices[1].LayerRange);

        // Python :29520 snake_case TelemetrySnapshot parsed by ParseTrainingStatusTolerant without swallowing worker crash
        const string pySnapshotJson = @"{
          ""state"": ""failed"",
          ""parallelism_mode"": ""weighted_diloco"",
          ""container_engine"": true,
          ""trainer_backend"": ""axolotl"",
          ""hardware_backend"": ""mps"",
          ""runtime_mode"": ""native"",
          ""active_link_class"": ""wifi"",
          ""rtt_ms"": 14.2,
          ""goodput_mbps"": 185.0,
          ""step"": 12,
          ""total_steps"": 100,
          ""tokens_per_sec"": 320.5,
          ""host_pid"": 7777,
          ""workload_metrics"": {
            ""dpo_reward_margin"": 1.42,
            ""dpo_win_accuracy"": 0.87,
            ""grpo_mean_reward"": 0.74,
            ""grpo_pass_rate"": 0.65,
            ""grpo_kl_divergence"": 0.018
          },
          ""nodes"": [
            {
              ""node_id"": ""mac-1"",
              ""hostname"": ""MacStudio"",
              ""role"": ""worker"",
              ""backend"": ""mps"",
              ""device_name"": ""Apple M3 Ultra"",
              ""utilization_pct"": 88,
              ""mem_used_mb"": 48000,
              ""mem_total_mb"": 65536,
              ""link_class"": ""wifi"",
              ""rtt_ms"": 14.2,
              ""goodput_mbps"": 185.0,
              ""healthy"": false,
              ""error"": ""Preflight port 29510 bind address not allowlisted""
            }
          ]
        }";

        var parsed = LanStatsServer.ParseTrainingStatusTolerant(pySnapshotJson);
        Assert.True(parsed.ContainerEngine);
        Assert.Equal("axolotl", parsed.TrainerBackend);
        Assert.Equal("mps", parsed.HardwareBackend);
        Assert.Equal("native", parsed.RuntimeMode);
        Assert.Equal("wifi", parsed.ActiveLinkClass);
        Assert.Equal(14.2, parsed.RttMs);
        Assert.Equal(185.0, parsed.GoodputMbps);
        Assert.Equal(7777, parsed.Pid);
        Assert.Equal(320.5, parsed.TrainTokensPerSec);
        Assert.Equal(1.42, parsed.DpoRewardMargin);
        Assert.Equal(0.87, parsed.DpoWinAccuracy);
        Assert.Equal(0.018, parsed.GrpoKlDivergence);
        Assert.Single(parsed.Devices);
        Assert.Contains("MacStudio: Preflight port 29510 bind address not allowlisted", parsed.ClusterError);
    }

    [Fact]
    public async Task LanStatsServer_WiresStartAndStopToContainerOrchestrator_AndFailsLoudOnCrashOrUnreachable()
    {
        string tempDir = CreateTempDir("lan-dispatch");
        TcpListener? mockDaemon = null;
        using var cts = new CancellationTokenSource();

        try
        {
            string? capturedStartBody = null;
            string? capturedStopBody = null;
            int startStatusToReturn = 200;
            string startBodyToReturn = JsonSerializer.Serialize(new ClusterTrainingActionResponse
            {
                Ok = true,
                Message = "Container cluster training launched (2 nodes)",
                Status = new ClusterTrainingStatusSnapshot
                {
                    Active = true,
                    RunId = "run-live-1",
                    State = "preflight",
                    ContainerEngine = true,
                    TrainerBackend = "trl",
                    HardwareBackend = "cuda",
                    RuntimeMode = "docker_nat",
                    ActiveLinkClass = "direct_ethernet",
                    RttMs = 0.4,
                    GoodputMbps = 2400.0,
                    TelemetryUrl = "http://127.0.0.1:29520",
                    ParallelismMode = "pipeline_1f1b",
                    CombinedVramMb = 36864
                },
                Plan = new ClusterTrainingPlanResponse
                {
                    PlanId = "plan-1",
                    ContainerEngine = true,
                    TrainerBackend = "trl",
                    ParallelismMode = "pipeline_1f1b",
                    ControlPort = 29500,
                    TensorPort = 29510,
                    TelemetryPort = 29520
                }
            });

            mockDaemon = new TcpListener(IPAddress.Loopback, 0);
            mockDaemon.Start();
            int daemonPort = ((IPEndPoint)mockDaemon.LocalEndpoint).Port;

            var daemonTask = Task.Run(async () =>
            {
                while (!cts.IsCancellationRequested)
                {
                    TcpClient? cli = null;
                    try { cli = await mockDaemon.AcceptTcpClientAsync(cts.Token); }
                    catch { break; }
                    _ = Task.Run(async () =>
                    {
                        using (cli)
                        using (var ns = cli.GetStream())
                        {
                            var req = await LanStatsServer.ReadHttpRequestAsync(ns, cts.Token);
                            int code = 200;
                            string payload = "{\"ok\":true}";
                            if (req.Path.StartsWith("/oflo/cluster/train/start", StringComparison.OrdinalIgnoreCase))
                            {
                                capturedStartBody = req.Body;
                                code = startStatusToReturn;
                                payload = startBodyToReturn;
                            }
                            else if (req.Path.StartsWith("/oflo/cluster/train/stop", StringComparison.OrdinalIgnoreCase))
                            {
                                capturedStopBody = req.Body;
                                code = 200;
                                payload = "{\"ok\":true,\"message\":\"stopped\"}";
                            }
                            string reason = code == 200 ? "OK" : "Precondition Failed";
                            byte[] bytes = Encoding.UTF8.GetBytes(payload);
                            string hdr = $"HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {bytes.Length}\r\nConnection: close\r\n\r\n";
                            await ns.WriteAsync(Encoding.ASCII.GetBytes(hdr));
                            await ns.WriteAsync(bytes);
                        }
                    });
                }
            });

            var ofloStore = new OfloConfigStore(tempDir);
            ofloStore.EnsureHostAuthToken();
            ofloStore.Save(OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                LanHost = new LanHostBinding("192.168.137.2", "WorkerPC", 11434, 11435, DateTimeOffset.UtcNow),
                Cluster = ClusterConfigDto.Default with
                {
                    Enabled = true,
                    NodeMode = ClusterMachineRole.Server,
                    Training = ClusterTrainingConfigDto.Default with
                    {
                        Enabled = true,
                        ContainerEngine = true,
                        TrainerBackend = "trl",
                        ParallelismMode = ClusterParallelismMode.PipelineModelParallel
                    }
                }
            }, projectCompatFiles: false);

            string trainStateDir = Path.Combine(tempDir, "train-state");
            Directory.CreateDirectory(trainStateDir);

            using var server = new LanStatsServer(
                new TelemetryStore(tempDir),
                port: 0,
                enableBackgroundServices: false,
                ofloConfigStore: ofloStore)
            {
                LoraStateDirOverride = trainStateDir,
                ClusterDaemonBaseUrlOverride = $"http://127.0.0.1:{daemonPort}"
            };

            // 1. Start dispatches cleanly to :11438 /oflo/cluster/train/start with fail-loud requireCluster=true
            var (startStatus, startJson) = server.HandleTrainStart();
            Assert.StartsWith("200", startStatus);
            Assert.Contains("\"containerEngine\":true", startJson);
            Assert.Contains("\"trainerBackend\":\"trl\"", startJson);
            Assert.Contains("\"requireCluster\":true", startJson);
            Assert.NotNull(capturedStartBody);
            Assert.Contains("\"containerEngine\":true", capturedStartBody!);
            Assert.Contains("\"trainerBackend\":\"trl\"", capturedStartBody!);
            Assert.Contains("\"requireCluster\":true", capturedStartBody!);

            // 2. Stop dispatches to :11438 /oflo/cluster/train/stop
            var (stopStatus, _) = server.HandleTrainStop(force: true);
            Assert.StartsWith("200", stopStatus);
            Assert.NotNull(capturedStopBody);
            Assert.Contains("\"force\":true", capturedStopBody!);

            // 3. Orchestrator preflight failure fails LOUD and writes clusterError to training-status.json (no silent solo!)
            startStatusToReturn = 412;
            startBodyToReturn = JsonSerializer.Serialize(new
            {
                ok = false,
                clusterError = "Preflight failed: WorkerPC VRAM occupied by rpc-server (PID 9102)",
                degradedSoloReason = "Silent solo fallback refused (requireCluster=true)"
            });
            var (failStatus, failJson) = server.HandleTrainStart();
            Assert.StartsWith("412", failStatus);
            Assert.Contains("PID 9102", failJson);
            string persistedStatus = File.ReadAllText(Path.Combine(trainStateDir, "training-status.json"));
            var persisted = LanStatsServer.ParseTrainingStatusTolerant(persistedStatus);
            Assert.Equal("failed", persisted.State);
            Assert.Contains("PID 9102", persisted.ClusterError);
            Assert.Contains("Silent solo fallback refused", persisted.DegradedSoloReason);

            // 4. Orchestrator unreachable with paired peer fails LOUD (503) instead of silent legacy solo
            cts.Cancel();
            mockDaemon.Stop();
            await Task.WhenAny(daemonTask, Task.Delay(500));

            var (offlineStatus, offlineJson) = server.HandleTrainStart();
            Assert.StartsWith("503", offlineStatus);
            Assert.Contains("unreachable", offlineJson, StringComparison.OrdinalIgnoreCase);
            Assert.Contains("requireCluster", offlineJson, StringComparison.OrdinalIgnoreCase);
        }
        finally
        {
            cts.Cancel();
            try { mockDaemon?.Stop(); } catch { }
            try { Directory.Delete(tempDir, true); } catch { }
        }
    }

    [Fact]
    public void StatsPoller_EnrichesContainerPerDeviceTelemetry_AndPropagatesLoudClusterErrors()
    {
        var snap = new StatsSnapshot
        {
            TrainingStatus = new TrainingStatus { State = "running" },
            ContributingNodes = new List<ContributingGpuNodeDto>()
        };
        var clusterStatus = new ClusterStatusSnapshot
        {
            Active = true,
            DaemonOnline = true,
            Training = new ClusterTrainingStatusSnapshot
            {
                Active = true,
                State = "running",
                ContainerEngine = true,
                TrainerBackend = "unsloth",
                HardwareBackend = "cuda",
                RuntimeMode = "docker_nat",
                ActiveLinkClass = "direct_ethernet",
                RttMs = 0.3,
                GoodputMbps = 2480.0,
                ClusterError = "Worker-2 dropped socket on port 29510",
                DegradedSoloReason = "Paused pending worker reconnect",
                Devices = new List<ClusterTrainingDeviceTelemetryDto>
                {
                    new()
                    {
                        NodeId = "coord-0",
                        Hostname = "ServerPC",
                        Role = "coordinator",
                        DeviceBackend = "cuda",
                        DeviceName = "RTX 5080",
                        UtilizationPct = 97,
                        MemUsedMb = 14800,
                        MemTotalMb = 16384,
                        LinkClass = "direct_ethernet",
                        RttMs = 0.3,
                        GoodputMbps = 2480.0,
                        StageIndex = 0,
                        LayerRange = "0-15",
                        TokensPerSec = 1120.0,
                        Healthy = true
                    },
                    new()
                    {
                        NodeId = "worker-1",
                        Hostname = "LinuxROCm",
                        Role = "worker",
                        DeviceBackend = "rocm",
                        DeviceName = "Radeon RX 7900 XTX",
                        UtilizationPct = 0,
                        MemUsedMb = 512,
                        MemTotalMb = 24576,
                        LinkClass = "lan_ethernet",
                        RttMs = 1.1,
                        GoodputMbps = 940.0,
                        Healthy = false,
                        Error = "NCCL/TCP socket reset"
                    }
                }
            }
        };

        StatsPoller.EnrichContributingNodesFromStatus(snap, clusterStatus, OfloConfig.Default);

        Assert.True(snap.TrainingStatus.ContainerEngine);
        Assert.Equal("unsloth", snap.TrainingStatus.TrainerBackend);
        Assert.Equal("cuda", snap.TrainingStatus.HardwareBackend);
        Assert.Equal("direct_ethernet", snap.TrainingStatus.ActiveLinkClass);
        Assert.Equal(0.3, snap.TrainingStatus.RttMs);
        Assert.Equal(2480.0, snap.TrainingStatus.GoodputMbps);
        Assert.Contains("Worker-2 dropped socket", snap.TrainingStatus.ClusterError);
        Assert.Contains("Paused pending worker reconnect", snap.TrainingStatus.DegradedSoloReason);
        Assert.Equal(2, snap.ContributingNodes.Count);

        var rocmNode = snap.ContributingNodes.First(n => n.MachineName == "LinuxROCm");
        Assert.Equal("rocm", rocmNode.DeviceBackend);
        Assert.Equal("NCCL/TCP socket reset", rocmNode.WorkerError);
        Assert.Equal("lan_ethernet", rocmNode.LinkClass);

        string workerCardLine = LocalTrainingView.FormatTrainingWorkerCardLine(rocmNode);
        Assert.Contains("ROCm", workerCardLine);
        Assert.Contains("ETH SWITCH", workerCardLine);
        Assert.Contains("1.1ms", workerCardLine);
        Assert.Contains("940 Mbps", workerCardLine);

        string faultText = LocalTrainingView.BuildClusterFaultAlertText(snap.TrainingStatus, clusterStatus);
        Assert.Contains("CLUSTER FAULT:", faultText);
        Assert.Contains("Worker-2 dropped socket", faultText);
        Assert.Contains("LinuxROCm: NCCL/TCP socket reset", faultText);
        Assert.Contains("DEGRADED SOLO:", faultText);

        string peerHeadline = NetworkClusterSettingsPanel.FormatPeerCardHeadline(new ClusterPeerDto
        {
            HostName = "MacBox",
            LanIp = "192.168.1.55",
            LinkClass = ClusterLinkClass.Wifi,
            DeviceBackend = "mps",
            NodeMode = "node"
        });
        Assert.Contains("[LAN WI-FI]", peerHeadline);
        Assert.Contains("[MPS]", peerHeadline);
    }

    [Fact]
    public void WpfViews_ContainContainerEngine_AllSixFreeBackends_AndStrictClusterControls()
    {
        Exception? failure = null;
        var thread = new Thread(() =>
        {
            try
            {
                if (Application.Current == null)
                {
                    var app = new Application { ShutdownMode = ShutdownMode.OnExplicitShutdown };
                    foreach (string rel in new[] { "Themes/Colors.Dark.xaml", "Themes/Icons.xaml", "Themes/Typography.xaml", "Themes/Controls.xaml" })
                    {
                        app.Resources.MergedDictionaries.Add(new ResourceDictionary
                        {
                            Source = new Uri($"pack://application:,,,/Oflo;component/{rel}", UriKind.Absolute)
                        });
                    }
                }

                var trainView = new LocalTrainingView();
                var backendCombo = (ComboBox)trainView.FindName("TrainerBackendCombo");
                Assert.NotNull(backendCombo);
                Assert.Equal(6, backendCombo.Items.Count);
                var tags = backendCombo.Items.Cast<ComboBoxItem>().Select(i => i.Tag?.ToString()).ToArray();
                Assert.Equal(new[] { "native", "trl", "unsloth", "llama_factory", "axolotl", "torchtune" }, tags);
                Assert.NotNull(trainView.FindName("ContainerEngineToggle"));
                Assert.NotNull(trainView.FindName("ClusterFaultAlertBanner"));
                Assert.NotNull(trainView.FindName("SummaryBackendText"));

                var clusterPanel = new NetworkClusterSettingsPanel();
                var clusterBackendCombo = (ComboBox)clusterPanel.FindName("ClusterTrainerBackendCombo");
                Assert.NotNull(clusterBackendCombo);
                Assert.Equal(6, clusterBackendCombo.Items.Count);
                Assert.NotNull(clusterPanel.FindName("ContainerTrainingEngineBox"));
                Assert.NotNull(clusterPanel.FindName("ClusterRequireClusterBox"));
                Assert.NotNull(clusterPanel.FindName("ContainerEngineStatusText"));
            }
            catch (Exception ex) { failure = ex; }
        });
        thread.SetApartmentState(ApartmentState.STA);
        thread.Start();
        thread.Join();
        Assert.Null(failure);
    }

    [Fact]
    public async Task OfloControlClient_BuildsPlanRequestWithFailLoudDefault_AndSurfacesActionableClusterError()
    {
        var cfg = OfloConfig.Default with
        {
            ActiveModel = ActiveModelSelection.Empty with { Tag = "qwen2.5:14b" },
            Training = TrainingSelectionConfig.Default with { Method = TrainingMethod.Dpo },
            Cluster = ClusterConfigDto.Default with
            {
                Enabled = true,
                Training = ClusterTrainingConfigDto.Default with
                {
                    Enabled = true,
                    ContainerEngine = true,
                    TrainerBackend = "HF TRL",
                    ParallelismMode = ClusterParallelismMode.DataParallel
                }
            }
        };

        var reqPaired = OfloControlClient.BuildClusterTrainingPlanRequest(cfg, hasPairedPeers: true);
        Assert.Equal("qwen2.5:14b", reqPaired.BaseModel);
        Assert.Equal("dpo", reqPaired.Method);
        Assert.Equal("trl", reqPaired.TrainerBackend);
        Assert.Equal("data_parallel", reqPaired.ParallelismMode);
        Assert.True(reqPaired.ContainerEngine);
        Assert.True(reqPaired.RequireCluster);
        Assert.False(reqPaired.AllowDegraded);

        var reqSolo = OfloControlClient.BuildClusterTrainingPlanRequest(cfg, hasPairedPeers: false);
        Assert.False(reqSolo.RequireCluster);

        // Verify live HTTP error extraction preserves full clusterError diagnostic
        using var cts = new CancellationTokenSource();
        var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        int port = ((IPEndPoint)listener.LocalEndpoint).Port;
        var serveTask = Task.Run(async () =>
        {
            using var cli = await listener.AcceptTcpClientAsync(cts.Token);
            using var ns = cli.GetStream();
            await LanStatsServer.ReadHttpRequestAsync(ns, cts.Token);
            string body = "{\"ok\":false,\"clusterError\":\"Preflight Stage 3 failed: blocking PID 4412 holds 9400 MB VRAM\"}";
            byte[] b = Encoding.UTF8.GetBytes(body);
            string hdr = $"HTTP/1.1 412 Precondition Failed\r\nContent-Type: application/json\r\nContent-Length: {b.Length}\r\nConnection: close\r\n\r\n";
            await ns.WriteAsync(Encoding.ASCII.GetBytes(hdr));
            await ns.WriteAsync(b);
        });
        try
        {
            using var client = new OfloControlClient();
            var res = await client.StartClusterTrainingAsync(reqPaired, hostIp: "127.0.0.1", monitorPort: port, bearerToken: "tok");
            Assert.False(res.Ok);
            Assert.Equal(412, res.StatusCode);
            Assert.Contains("blocking PID 4412", res.Error);
        }
        finally
        {
            cts.Cancel();
            listener.Stop();
            await Task.WhenAny(serveTask, Task.Delay(300));
        }
    }

    [Fact]
    public void StrataTrainingPolicy_AndTelemetryDto_RoundTripCamelAndSnakeCaseWithMixedLanParity()
    {
        var def = ClusterTrainingConfigDto.Default;
        Assert.Equal("auto", def.StrataOffload);
        Assert.Equal(0, def.StrataVramCacheMb);
        Assert.Equal(0, def.StrataRamCacheMb);
        Assert.Equal("", def.StrataNvmeCacheDir);
        Assert.Equal(96, def.StrataNvmeCacheCapGb);
        Assert.False(def.RoutedExpertLora);
        Assert.True(def.AutoExportGgufLora);
        Assert.True(def.HotReloadStrataInference);

        var custom = def with
        {
            StrataOffload = "OFF",
            StrataVramCacheMb = 14336,
            StrataRamCacheMb = 10240,
            StrataNvmeCacheDir = @"E:\Oflo\strata-train-cache",
            RoutedExpertLora = true
        };
        string cfgJson = JsonSerializer.Serialize(custom);
        Assert.Contains("\"strataOffload\":\"off\"", cfgJson);
        Assert.Contains("\"strataVramCacheMb\":14336", cfgJson);
        Assert.Contains("\"routedExpertLora\":true", cfgJson);
        var cfgRoundTrip = JsonSerializer.Deserialize<ClusterTrainingConfigDto>(cfgJson);
        Assert.NotNull(cfgRoundTrip);
        Assert.Equal("off", cfgRoundTrip!.StrataOffload);
        Assert.Equal(14336, cfgRoundTrip.StrataVramCacheMb);
        Assert.Equal(10240, cfgRoundTrip.StrataRamCacheMb);
        Assert.Equal(@"E:\Oflo\strata-train-cache", cfgRoundTrip.StrataNvmeCacheDir);
        Assert.True(cfgRoundTrip.RoutedExpertLora);

        // Mixed-LAN link class enum & badge parity
        var nodeFromMixed = JsonSerializer.Deserialize<ClusterNodeCapabilityDto>(@"{""nodeId"":""n1"",""linkClass"":""mixed_lan""}");
        Assert.NotNull(nodeFromMixed);
        Assert.Equal(ClusterCapabilityLinkClass.LanWifi, nodeFromMixed!.LinkClass);
        Assert.Equal("MIXED LAN", ClusterTelemetryFormatter.FormatLinkClassBadge("mixed_lan"));

        // Both Python snake_case and Rust camelCase strataTraining payloads parse cleanly
        const string snakeStatus = @"{
          ""state"": ""running"",
          ""strata_training"": {
            ""active"": true,
            ""fit_tier"": ""cluster_strata_1f1b"",
            ""vram_hit_rate"": 0.64,
            ""ram_hit_rate"": 0.21,
            ""nvme_hit_rate"": 0.15,
            ""nvme_read_mbps"": 5840.5,
            ""h2d_overlap_pct"": 89.2,
            ""vram_cache_used_mb"": 14100.0,
            ""vram_cache_budget_mb"": 15000.0,
            ""ram_cache_used_mb"": 9800.0,
            ""ram_cache_budget_mb"": 12288.0,
            ""nvme_cache_used_mb"": 42000.0,
            ""cache_oom_evictions"": 1,
            ""routed_expert_lora"": true,
            ""exported_gguf_lora_path"": ""E:\\Oflo\\adapter-lora-f16.gguf""
          }
        }";
        var parsed = LanStatsServer.ParseTrainingStatusTolerant(snakeStatus);
        Assert.NotNull(parsed.StrataTraining);
        Assert.True(parsed.StrataTraining!.Active);
        Assert.Equal("cluster_strata_1f1b", parsed.StrataTraining.FitTier);
        Assert.Equal(0.64, parsed.StrataTraining.VramHitRate, 3);
        Assert.Equal(5840.5, parsed.StrataTraining.NvmeReadMbps, 1);
        Assert.True(parsed.StrataTraining.RoutedExpertLora);
        Assert.Equal(@"E:\Oflo\adapter-lora-f16.gguf", parsed.ExportedGgufLoraPath);
        Assert.Contains("VRAM 64%", parsed.StrataTraining.FormatSummaryLine());
        Assert.Contains("5840.5 MB/s", parsed.StrataTraining.FormatSummaryLine());
    }
}
