using System.Net;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using OfloNode;
using OfloNode.Models;
using OfloNode.Services;
using Xunit;

namespace OfloNode.Tests;

public sealed class NodeApplianceTests
{
    private sealed class StubHttpHandler : HttpMessageHandler
    {
        private readonly Func<HttpRequestMessage, HttpResponseMessage> _responder;
        public List<(HttpMethod Method, string Path, string Body)> Recorded { get; } = new();

        public StubHttpHandler(Func<HttpRequestMessage, HttpResponseMessage> responder)
        {
            _responder = responder;
        }

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            string body = request.Content != null
                ? await request.Content.ReadAsStringAsync(cancellationToken)
                : string.Empty;
            Recorded.Add((request.Method, request.RequestUri?.AbsolutePath ?? string.Empty, body));
            return _responder(request);
        }
    }

    [Fact]
    public void DefaultApplianceStatus_EnablesAggressiveServerModeAndClusterApplianceByDefault()
    {
        var status = NodeApplianceStatus.CreateDefaultStandby();

        Assert.Equal("Aggressive", status.ServerMode.Level);
        Assert.Equal("DedicatedAI", status.ServerMode.Profile);
        Assert.True(status.ServerMode.Enabled);
        Assert.True(status.ServerMode.ClusterAppliance);
        Assert.True(status.ServerMode.BaselineCaptured);
        Assert.True(status.ServerMode.RollbackAvailable);
        Assert.Equal(ClusterTransportMode.Auto, status.Network.TransportMode);
        Assert.True(status.Coordinator.AutoRejoin);
        Assert.Equal(
            "PROPRIETARY SERVER MODE: AGGRESSIVE (ON) + CLUSTER APPLIANCE",
            NodeApplianceFormatting.FormatServerModeHeader(status.ServerMode));
    }

    [Fact]
    public void JsonDtoParity_DeserializesRustCamelCasePayloadCleanly()
    {
        const string rustWireJson = @"{
          ""schemaVersion"": 1,
          ""nodeId"": ""node-rtx-4000"",
          ""machineName"": ""CLUSTER-PC-02"",
          ""daemonOnline"": true,
          ""daemonVersion"": ""2.1.0"",
          ""operatingState"": ""ActiveBackbone"",
          ""ramTotalMb"": 65536,
          ""ramUsedMb"": 14336,
          ""ramFreeMb"": 51200,
          ""coordinator"": {
            ""paired"": true,
            ""hostName"": ""MAIN-SERVER"",
            ""ip"": ""169.254.42.10"",
            ""port"": 11438,
            ""pairingPin"": ""482915"",
            ""autoRejoin"": true,
            ""lastSeenUtc"": ""2026-12-23T14:00:00Z""
          },
          ""network"": {
            ""transportMode"": ""EthernetDirect"",
            ""linkClass"": ""WiredEthernet"",
            ""adapterName"": ""Ethernet 2.5GbE"",
            ""localIp"": ""169.254.42.11"",
            ""linkSpeedMbps"": 2500,
            ""rttMs"": 0.42
          },
          ""gpu"": {
            ""available"": true,
            ""name"": ""NVIDIA RTX PRO 4000 Blackwell"",
            ""vramTotalMb"": 24576,
            ""vramUsedMb"": 18432,
            ""vramFreeMb"": 6144,
            ""tempC"": 51.0,
            ""utilPct"": 86.5
          },
          ""activeLease"": {
            ""leaseId"": ""lease-001"",
            ""clusterEpoch"": 7,
            ""role"": ""Backbone"",
            ""modelTag"": ""glm-4.5-air:iq4xs"",
            ""layerStart"": 16,
            ""layerEnd"": 31,
            ""rpcPort"": 50052,
            ""draftPort"": 11440
          },
          ""serverMode"": {
            ""enabled"": true,
            ""level"": ""Aggressive"",
            ""profile"": ""DedicatedAI"",
            ""clusterAppliance"": true,
            ""phase"": ""ServerModeAggressive"",
            ""baselineCaptured"": true,
            ""rollbackAvailable"": true,
            ""sweptProcessCount"": 14,
            ""reclaimedRamMb"": 4120.5,
            ""reclaimedVramMb"": 640.0,
            ""recentSweptProcesses"": [
              { ""pid"": 9001, ""name"": ""chrome"", ""ramMb"": 1200.0, ""vramMb"": 320.0 }
            ]
          }
        }";

        var parsed = JsonSerializer.Deserialize<NodeApplianceStatus>(rustWireJson, NodeJson.Options);
        Assert.NotNull(parsed);
        Assert.Equal("CLUSTER-PC-02", parsed!.MachineName);
        Assert.Equal(NodeOperatingState.ActiveBackbone, parsed.OperatingState);
        Assert.Equal(ClusterTransportMode.EthernetDirect, parsed.Network.TransportMode);
        Assert.Equal(NodeLinkClass.WiredEthernet, parsed.Network.LinkClass);
        Assert.True(parsed.Network.IsEthernetDirectLinkLocal);
        Assert.Equal("482 915", NodeApplianceFormatting.FormatPinDisplay(parsed.Coordinator.PairingPin));
        Assert.Equal("ACTIVE BACKBONE", NodeApplianceFormatting.FormatHeaderBanner(parsed));
        Assert.Equal("ETHERNET DIRECT · 169.254/16 · 2.5GbE",
            NodeApplianceFormatting.FormatTransportBadge(parsed.Network.TransportMode, parsed.Network));
        Assert.Equal(14, parsed.ServerMode.SweptProcessCount);
        Assert.Single(parsed.ServerMode.RecentSweptProcesses);
        Assert.Equal("chrome", parsed.ServerMode.RecentSweptProcesses[0].Name);
        Assert.Contains("LAYERS 16..31", NodeApplianceFormatting.FormatLeaseSummary(parsed.ActiveLease));
    }

    [Theory]
    [InlineData("169.254.10.2", NodeLinkClass.WiredEthernet, true)]
    [InlineData("169.254.10.2", NodeLinkClass.Wifi, false)]
    [InlineData("192.168.1.50", NodeLinkClass.WiredEthernet, true)]
    [InlineData("192.168.1.50", NodeLinkClass.Wifi, true)]
    [InlineData("10.0.0.5", NodeLinkClass.WiredEthernet, true)]
    [InlineData("172.16.4.9", NodeLinkClass.WiredEthernet, true)]
    [InlineData("100.64.0.1", NodeLinkClass.WiredEthernet, false)]
    [InlineData("100.100.100.100", NodeLinkClass.WiredEthernet, false)]
    [InlineData("8.8.8.8", NodeLinkClass.WiredEthernet, false)]
    [InlineData("not-an-ip", NodeLinkClass.WiredEthernet, false)]
    public void TrustedClusterLanIp_EnforcesEthernetDirectLinkLocalAndRejectsCgnatAndPublic(
        string ip,
        NodeLinkClass linkClass,
        bool expected)
    {
        Assert.Equal(expected, NodeApplianceFormatting.IsTrustedClusterLanIp(ip, linkClass));
    }

    [Fact]
    public void TransportBadges_FormatAutoEthernetDirectSwitchAndMixedLanCleanly()
    {
        var wiredDirect = new NodeNetworkInfo
        {
            TransportMode = ClusterTransportMode.Auto,
            LinkClass = NodeLinkClass.WiredEthernet,
            LocalIp = "169.254.1.2",
            LinkSpeedMbps = 2500
        };
        Assert.Equal("AUTO · ETHERNET DIRECT (169.254/16) · 2.5GbE",
            NodeApplianceFormatting.FormatTransportBadge(ClusterTransportMode.Auto, wiredDirect));

        var wiredSwitch = new NodeNetworkInfo
        {
            TransportMode = ClusterTransportMode.EthernetSwitch,
            LinkClass = NodeLinkClass.WiredEthernet,
            LocalIp = "192.168.1.12",
            LinkSpeedMbps = 1000
        };
        Assert.Equal("ETHERNET SWITCH · 1GbE",
            NodeApplianceFormatting.FormatTransportBadge(ClusterTransportMode.EthernetSwitch, wiredSwitch));

        var wifiMixed = new NodeNetworkInfo
        {
            TransportMode = ClusterTransportMode.MixedLan,
            LinkClass = NodeLinkClass.Wifi,
            LocalIp = "192.168.1.88",
            LinkSpeedMbps = 866
        };
        Assert.Equal("MIXED LAN · WI-FI · 866Mbps",
            NodeApplianceFormatting.FormatTransportBadge(ClusterTransportMode.MixedLan, wifiMixed));
    }

    [Fact]
    public async Task SupervisorClient_PollsStatusAndEnforcesJoinValidation()
    {
        var expected = new NodeApplianceStatus
        {
            MachineName = "NODE-A",
            DaemonOnline = true,
            OperatingState = NodeOperatingState.Ready,
            Network = new NodeNetworkInfo
            {
                TransportMode = ClusterTransportMode.EthernetSwitch,
                LinkClass = NodeLinkClass.WiredEthernet,
                LocalIp = "192.168.50.21",
                LinkSpeedMbps = 2500
            }
        };

        var handler = new StubHttpHandler(req =>
        {
            string path = req.RequestUri?.AbsolutePath ?? "";
            if (path == "/oflo/node/status")
            {
                return new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent(JsonSerializer.Serialize(expected, NodeJson.Options), Encoding.UTF8, "application/json")
                };
            }
            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent("{\"ok\":true,\"message\":\"accepted\"}", Encoding.UTF8, "application/json")
            };
        });

        using var client = new NodeSupervisorClient("http://127.0.0.1:11438", handler);

        var status = await client.GetStatusAsync();
        Assert.True(status.DaemonOnline);
        Assert.Equal("NODE-A", status.MachineName);
        Assert.Equal("CLUSTER NODE READY", NodeApplianceFormatting.FormatHeaderBanner(status));

        // Reject public / CGNAT IP before ever sending HTTP
        var badIp = await client.JoinCoordinatorAsync("100.64.10.1", "123456", ClusterTransportMode.Auto);
        Assert.False(badIp.Ok);
        Assert.Equal(403, badIp.ExitCode);

        // Reject invalid PIN length
        var badPin = await client.JoinCoordinatorAsync("192.168.50.10", "123", ClusterTransportMode.Auto);
        Assert.False(badPin.Ok);
        Assert.Equal(400, badPin.ExitCode);

        // Valid EthernetDirect 169.254.x.x + 6-digit PIN succeeds
        var okJoin = await client.JoinCoordinatorAsync("169.254.50.10", "654321", ClusterTransportMode.EthernetDirect);
        Assert.True(okJoin.Ok);
        Assert.Contains(handler.Recorded, r => r.Path == "/oflo/node/join" && r.Body.Contains("169.254.50.10"));
    }

    [Fact]
    public async Task SupervisorClient_ReturnsCleanStandbySnapshotWhenDaemonIsOffline()
    {
        var handler = new StubHttpHandler(_ => throw new HttpRequestException("connection refused"));
        using var client = new NodeSupervisorClient("http://127.0.0.1:11438", handler);

        var status = await client.GetStatusAsync();
        Assert.False(status.DaemonOnline);
        Assert.Equal(NodeOperatingState.Standby, status.OperatingState);
        Assert.Equal("Aggressive", status.ServerMode.Level);
        Assert.True(status.ServerMode.ClusterAppliance);
    }

    [Fact]
    public void ParseServerModeScriptOutput_ParsesDryRunSweepJsonCleanly()
    {
        const string sampleJson = @"{
          ""ok"": true,
          ""action"": ""SweepProcesses"",
          ""dryRun"": true,
          ""wouldKillCount"": 2,
          ""estimatedReclaimedMb"": 1450.5,
          ""wouldKill"": [
            { ""pid"": 1111, ""name"": ""chrome"", ""ramMb"": 900.5, ""vramMb"": 150.0 },
            { ""pid"": 2222, ""name"": ""discord"", ""ramMb"": 300.0, ""vramMb"": 100.0 }
          ],
          ""summary"": ""[DryRun] ClusterAppliance sweep preview: 2 would-kill, est. 1450.5 MB reclaim""
        }";

        var parsed = NodeSupervisorClient.ParseServerModeScriptOutput(sampleJson, string.Empty, 0, dryRun: true);
        Assert.True(parsed.Ok);
        Assert.True(parsed.DryRun);
        Assert.Equal(2, parsed.WouldKillCount);
        Assert.Equal(1450.5, parsed.EstimatedReclaimedMb);
        Assert.Equal(2, parsed.SweptProcesses.Count);
        Assert.Equal("chrome", parsed.SweptProcesses[0].Name);
        Assert.Equal(150.0, parsed.SweptProcesses[0].VramMb);
    }

    [Fact]
    public void SelfTestRunner_ReportsOkWithAggressiveClusterApplianceDefaults()
    {
        var report = NodeSelfTestRunner.Run(includeWindowSmoke: false);

        Assert.True(report.Ok);
        Assert.Equal("OfloNode", report.App);
        Assert.Equal("Aggressive", report.ServerModeDefault);
        Assert.True(report.ClusterApplianceDefault);
        Assert.Equal("Auto", report.TransportDefault);
        Assert.True(report.DtoParityVerified);
        Assert.Contains("EthernetDirect", report.SupportedTransports);
        Assert.Contains("EthernetSwitch", report.SupportedTransports);
        Assert.Contains("MixedLan", report.SupportedTransports);
        Assert.Equal("http://127.0.0.1:11438/oflo/node/status", report.StatusEndpoint);
    }

    [Fact]
    public void WorkerTelemetryAndErrorBanner_FormatsLivePhaseTierRoleAndErrorWithoutSwallowing()
    {
        const string rustPayload = @"{
            ""schemaVersion"": 1,
            ""nodeId"": ""node-rtx5080"",
            ""machineName"": ""OFLO-NODE-02"",
            ""daemonOnline"": true,
            ""operatingState"": ""ActiveBackbone"",
            ""workerPhase"": ""training"",
            ""assignedTrainingTier"": ""cpu_offload"",
            ""assignedInferenceRole"": ""slot_worker"",
            ""throughputMetric"": 2.8,
            ""estimatedBandwidthMbps"": 2500.0,
            ""modelCacheCapGb"": 80.0,
            ""leaseTtlSec"": 12,
            ""gpu"": { ""available"": true, ""name"": ""RTX 5080"", ""vramTotalMb"": 16303, ""vramUsedMb"": 14800, ""vramFreeMb"": 1503, ""utilPct"": 96 }
        }";

        var active = JsonSerializer.Deserialize<NodeApplianceStatus>(rustPayload, NodeJson.Options);
        Assert.NotNull(active);
        Assert.Equal("training", active!.WorkerPhase);
        Assert.Equal("cpu_offload", active.AssignedTrainingTier);
        Assert.Equal("slot_worker", active.AssignedInferenceRole);
        Assert.Equal(80.0, active.ModelCacheCapGb);
        Assert.Equal(12, active.LeaseTtlSec);
        Assert.Equal("TRAINING", NodeApplianceFormatting.FormatHeaderBanner(active));
        Assert.Equal(string.Empty, NodeApplianceFormatting.FormatWorkerErrorText(active));

        string telemetryLine = NodeApplianceFormatting.FormatWorkerTelemetryLine(active);
        Assert.Contains("TRAINING", telemetryLine);
        Assert.Contains("TRAIN:CPU OFFLOAD", telemetryLine);
        Assert.DoesNotContain("INF:SLOT WORKER", telemetryLine);
        Assert.Contains("GPU 96%", telemetryLine);
        Assert.Contains("2.8/s", telemetryLine);

        active.WorkerPhase = "slot_serving";
        string servingLine = NodeApplianceFormatting.FormatWorkerTelemetryLine(active);
        Assert.Contains("SLOT SERVING", servingLine);
        Assert.Contains("INF:SLOT WORKER", servingLine);

        active.WorkerPhase = "error";
        active.WorkerError = "SHA-256 mismatch while syncing base model";
        Assert.Equal("WORKER ERROR", NodeApplianceFormatting.FormatHeaderBanner(active));
        Assert.Equal("ERROR: SHA-256 mismatch while syncing base model", NodeApplianceFormatting.FormatWorkerErrorText(active));
    }

    [Fact]
    public void PipelineStageAndRouteTelemetry_DeserializesAndFormatsCleanly()
    {
        const string json = @"{
            ""schemaVersion"": 1,
            ""nodeId"": ""node-rig-gpu1"",
            ""machineName"": ""OFLO-NODE-02"",
            ""daemonOnline"": true,
            ""operatingState"": ""ActiveBackbone"",
            ""workerPhase"": ""training"",
            ""deviceSlotId"": ""gpu1"",
            ""observedPeerIp"": ""169.254.42.11"",
            ""coordinatorRouteIp"": ""169.254.42.10"",
            ""lastRttMs"": 0.6,
            ""throughputMetric"": 2.4,
            ""activeLease"": {
                ""leaseId"": ""lease-pp-2"",
                ""clusterEpoch"": 9,
                ""role"": ""Backbone"",
                ""modelTag"": ""qwen-14b"",
                ""pipelineStageIndex"": 2,
                ""pipelineTotalStages"": 2,
                ""layerStart"": 20,
                ""layerEnd"": 39,
                ""lastRttMs"": 0.6,
                ""deviceSlotId"": ""gpu1""
            },
            ""gpu"": { ""available"": true, ""name"": ""RTX 4060"", ""vramTotalMb"": 8192, ""vramUsedMb"": 6144, ""vramFreeMb"": 2048, ""utilPct"": 91 }
        }";

        var parsed = JsonSerializer.Deserialize<NodeApplianceStatus>(json, NodeJson.Options);
        Assert.NotNull(parsed);
        Assert.Equal("gpu1", parsed!.DeviceSlotId);
        Assert.Equal("169.254.42.11", parsed.ObservedPeerIp);
        Assert.Equal("169.254.42.10", parsed.CoordinatorRouteIp);
        Assert.Equal(0.6, parsed.LastRttMs);

        string telemetry = NodeApplianceFormatting.FormatWorkerTelemetryLine(parsed);
        Assert.Contains("0.6 ms", telemetry);
        Assert.Contains("gpu1", telemetry);

        string leaseLine = NodeApplianceFormatting.FormatLeaseSummary(parsed.ActiveLease);
        Assert.Contains("PIPELINE STAGE 2/2 (LAYERS 20-39)", leaseLine);
        Assert.Equal(string.Empty, NodeApplianceFormatting.FormatMixedLinkHeaderStrip(parsed));
    }

    [Fact]
    public void MixedLinkWifiAsyncTelemetry_DeserializesCamelAndSnakeCase_AndPreservesWiredFormatting()
    {
        const string wifiCamelJson = @"{
            ""schemaVersion"": 1,
            ""nodeId"": ""node-wifi-laptop"",
            ""machineName"": ""WIFI-LAPTOP"",
            ""daemonOnline"": true,
            ""daemonVersion"": ""5.0.0"",
            ""operatingState"": ""ElasticHelper"",
            ""workerPhase"": ""training"",
            ""assignedTrainingTier"": ""full_gpu"",
            ""leaseTtlSec"": 25,
            ""syncCoupling"": ""bounded_async_wifi"",
            ""asyncReplica"": true,
            ""lastStalenessTau"": 1,
            ""deltaCompressionRatio"": 1.8,
            ""monotonicSpeedupPct"": 48.5,
            ""goodputMbps"": 315.0,
            ""coordinatorRouteIp"": ""192.168.1.50"",
            ""lastRttMs"": 42.0,
            ""throughputMetric"": 1.2,
            ""network"": {
                ""transportMode"": ""Auto"",
                ""linkClass"": ""Wifi"",
                ""adapterName"": ""Wi-Fi 6E"",
                ""localIp"": ""192.168.1.88"",
                ""linkSpeedMbps"": 866,
                ""rttMs"": 42.0
            },
            ""gpu"": { ""available"": true, ""name"": ""RTX 4070 Laptop"", ""vramTotalMb"": 12288, ""vramUsedMb"": 9216, ""vramFreeMb"": 3072, ""utilPct"": 92 }
        }";

        var wifi = JsonSerializer.Deserialize<NodeApplianceStatus>(wifiCamelJson, NodeJson.Options);
        Assert.NotNull(wifi);
        Assert.Equal("bounded_async_wifi", wifi!.SyncCoupling);
        Assert.True(wifi.AsyncReplica);
        Assert.Equal(25, wifi.LeaseTtlSec);
        Assert.Equal(1, wifi.LastStalenessTau);
        Assert.Equal(1.8, wifi.DeltaCompressionRatio);
        Assert.Equal(48.5, wifi.MonotonicSpeedupPct);

        string headerStrip = NodeApplianceFormatting.FormatMixedLinkHeaderStrip(wifi);
        Assert.Equal("WI-FI 25s · ASYNC τ=1 · zstd 1.8x · +48.5% vs prior", headerStrip);

        string telemetryLine = NodeApplianceFormatting.FormatWorkerTelemetryLine(wifi);
        Assert.Contains("WI-FI 25s · ASYNC τ=1 · zstd 1.8x", telemetryLine);
        Assert.Contains("42 ms", telemetryLine);
        Assert.Contains("GPU 92%", telemetryLine);

        // Snake-case wire parity + exact WI-FI 25s · ASYNC τ=1 · zstd 1.8x without speedup
        const string wifiSnakeJson = @"{
            ""nodeId"": ""node-wifi-snake"",
            ""machineName"": ""WIFI-SNAKE"",
            ""daemonOnline"": true,
            ""workerPhase"": ""uploading_delta"",
            ""lease_ttl_sec"": 25,
            ""sync_coupling"": ""bounded_async_wifi"",
            ""async_replica"": true,
            ""last_staleness_tau"": 1,
            ""delta_compression_ratio"": 1.8,
            ""network"": { ""linkClass"": ""Wifi"", ""localIp"": ""192.168.1.91"" }
        }";

        var snake = JsonSerializer.Deserialize<NodeApplianceStatus>(wifiSnakeJson, NodeJson.Options);
        Assert.NotNull(snake);
        Assert.Equal(25, snake!.LeaseTtlSec);
        Assert.Equal("bounded_async_wifi", snake.SyncCoupling);
        Assert.True(snake.AsyncReplica);
        Assert.Equal(1, snake.LastStalenessTau);
        Assert.Equal(1.8, snake.DeltaCompressionRatio);
        Assert.Equal("WI-FI 25s · ASYNC τ=1 · zstd 1.8x", NodeApplianceFormatting.FormatMixedLinkHeaderStrip(snake));

        // Pure wired node preserves original formatting with zero Wi-Fi/async noise
        var wiredOnly = new NodeApplianceStatus
        {
            MachineName = "WIRED-BOX",
            DaemonOnline = true,
            WorkerPhase = "training",
            AssignedTrainingTier = "full_gpu",
            LeaseTtlSec = 12,
            ThroughputMetric = 3.2,
            LastRttMs = 0.5,
            Network = new NodeNetworkInfo
            {
                TransportMode = ClusterTransportMode.EthernetDirect,
                LinkClass = NodeLinkClass.WiredEthernet,
                LocalIp = "169.254.10.2",
                LinkSpeedMbps = 2500
            },
            Gpu = new NodeGpuMetrics { Available = true, Name = "RTX 5080", UtilPct = 95 }
        };
        Assert.Equal(string.Empty, NodeApplianceFormatting.FormatMixedLinkHeaderStrip(wiredOnly));
        string wiredLine = NodeApplianceFormatting.FormatWorkerTelemetryLine(wiredOnly);
        Assert.DoesNotContain("WI-FI", wiredLine);
        Assert.DoesNotContain("ASYNC", wiredLine);
        Assert.DoesNotContain("zstd", wiredLine);
        Assert.Contains("TRAINING · TRAIN:FULL GPU · GPU 95% · 3.2/s · 0.5 ms", wiredLine);

        // Version 8.2.0 metadata check
        var report = NodeSelfTestRunner.Run(includeWindowSmoke: false);
        Assert.Equal("8.2.0", report.Version);
        Assert.Equal("8.2.0", NodeApplianceStatus.CreateDefaultStandby().DaemonVersion);
    }

    [Fact]
    public void NodeAutoUpdate_ParsesSha256SumsAndDetectsSemVerAndSameVersionHotfix()
    {
        string sums =
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa  offload-win-x64.zip\n" +
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb  oflo-node-win-x64.zip\n";
        Assert.Equal(
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            NodeAutoUpdateService.ParseSha256ForAsset(sums, "oflo-node-win-x64.zip"));
        Assert.Equal("", NodeAutoUpdateService.ParseSha256ForAsset(sums, "missing.zip"));

        var now = DateTimeOffset.UtcNow;
        var baseState = new NodeAutoUpdateState(
            InstalledVersion: "5.0.0",
            InstalledSha256: "1111111111111111111111111111111111111111111111111111111111111111");

        // Newer SemVer triggers update
        Assert.True(NodeAutoUpdateService.ShouldApplyRelease("v5.0.1", "5.0.0", "2222222222222222222222222222222222222222222222222222222222222222", baseState, now));

        // Same-version hotfix with new SHA-256 triggers update
        Assert.True(NodeAutoUpdateService.ShouldApplyRelease("v5.0.0", "5.0.0", "2222222222222222222222222222222222222222222222222222222222222222", baseState, now));

        // Same-version with identical SHA-256 is skipped
        Assert.False(NodeAutoUpdateService.ShouldApplyRelease("v5.0.0", "5.0.0", baseState.InstalledSha256, baseState, now));

        // Older version is rejected even with different SHA-256
        Assert.False(NodeAutoUpdateService.ShouldApplyRelease("v4.9.9", "5.0.0", "2222222222222222222222222222222222222222222222222222222222222222", baseState, now));

        // Recently failed SHA-256 respects 30-min cooldown
        var failedState = baseState with
        {
            LastFailedSha256 = "2222222222222222222222222222222222222222222222222222222222222222",
            LastFailedUtc = now.AddMinutes(-5)
        };
        Assert.False(NodeAutoUpdateService.ShouldApplyRelease("v5.0.0", "5.0.0", failedState.LastFailedSha256, failedState, now));
        Assert.True(NodeAutoUpdateService.ShouldApplyRelease("v5.0.0", "5.0.0", failedState.LastFailedSha256, failedState, now.AddMinutes(35)));

        // Full SemVer 2.0 prerelease ordering & Atom feed fallback
        Assert.True(NodeAutoUpdateService.IsNewerVersion("v5.1.0-test.2", "5.1.0-test.1"));
        Assert.True(NodeAutoUpdateService.IsNewerVersion("v5.1.0-test.10", "5.1.0-test.2"));
        Assert.True(NodeAutoUpdateService.IsNewerVersion("v5.1.0", "5.1.0-test.10"));
        Assert.False(NodeAutoUpdateService.IsNewerVersion("v5.1.0-test.1", "5.1.0-test.2"));
        Assert.False(NodeAutoUpdateService.IsNewerVersion("v5.1.0-test.3", "5.1.0"));
        Assert.Equal("5.1.0-test.3", NodeAutoUpdateService.NormalizeSemVer("v5.1.0-test.3+deadbeef"));
        Assert.True(NodeAutoUpdateService.ShouldApplyRelease("v5.1.0-test.3", "5.1.0-test.2", "3333333333333333333333333333333333333333333333333333333333333333", baseState, now));

        const string atomXml = "<feed><entry><link href=\"https://github.com/robloxbot012-wq/Oflo/releases/tag/v5.0.0\"/></entry><entry><link href=\"https://github.com/robloxbot012-wq/Oflo/releases/tag/v5.1.0-test.4\"/></entry></feed>";
        var atomPre = NodeAutoUpdateService.ParseReleaseFromAtomFeed(atomXml, "https://github.com/robloxbot012-wq/Oflo", includePrereleases: true);
        Assert.NotNull(atomPre);
        Assert.Equal("5.1.0-test.4", atomPre!.NormalizedVersion);
        var atomStable = NodeAutoUpdateService.ParseReleaseFromAtomFeed(atomXml, "https://github.com/robloxbot012-wq/Oflo", includePrereleases: false);
        Assert.NotNull(atomStable);
        Assert.Equal("5.0.0", atomStable!.NormalizedVersion);
    }

    [Fact]
    public void NodeApplianceStatus_DeserializesStrataTrainingAndFormatsLiveBadge()
    {
        const string json = @"{
          ""machineName"": ""SERVER-PC"",
          ""operatingState"": ""ActiveBackbone"",
          ""strata_training"": {
            ""active"": true,
            ""fit_tier"": ""cluster_strata_1f1b"",
            ""vram_hit_rate"": 0.61,
            ""ram_hit_rate"": 0.24,
            ""nvme_hit_rate"": 0.15,
            ""nvme_read_mbps"": 6200.0,
            ""h2d_overlap_pct"": 91.5,
            ""routed_expert_lora"": true,
            ""exported_gguf_lora_path"": ""E:\\Oflo\\adapter-lora-f16.gguf""
          }
        }";
        var parsed = JsonSerializer.Deserialize<NodeApplianceStatus>(json, NodeJson.Options);
        Assert.NotNull(parsed);
        Assert.NotNull(parsed!.StrataTraining);
        Assert.True(parsed.StrataTraining!.Active);
        Assert.Equal("cluster_strata_1f1b", parsed.StrataTraining.FitTier);
        string badge = NodeApplianceFormatting.FormatStrataBadge(parsed);
        Assert.Contains("STRATA TRAIN (CLUSTER_STRATA_1F1B)", badge);
        Assert.Contains("VRAM 61%", badge);
        Assert.Contains("6200 MB/s", badge);
        Assert.Contains("GGUF LORA READY", badge);

        // Falls back cleanly to inference badge when Strata training is inactive
        parsed.StrataTraining.Active = false;
        string fallback = NodeApplianceFormatting.FormatStrataBadge(parsed);
        Assert.Contains("STRATA: CLUSTER RPC CONTRIBUTOR", fallback);
    }

    [Fact]
    public void NodeApplianceFormatting_ConnectionStates_DisplayHonestConnectedReconnectingOfflineAndAuthRejected()
    {
        var baseStatus = new NodeApplianceStatus
        {
            DaemonOnline = true,
            OperatingState = NodeOperatingState.Ready,
            Coordinator = new NodeCoordinatorInfo { Paired = true, HostName = "MAIN-SERVER", Ip = "192.168.137.1" },
            KnownCoordinatorEndpoints = new List<string> { "http://192.168.137.1:11438", "http://192.168.1.50:11438" }
        };

        baseStatus.ConnectionState = "connected";
        Assert.Equal("CLUSTER NODE READY", NodeApplianceFormatting.FormatHeaderBanner(baseStatus));
        Assert.Equal("CONNECTED: MAIN-SERVER (192.168.137.1) · 2 links", NodeApplianceFormatting.FormatPairedCoordinatorLine(baseStatus));

        baseStatus.ConnectionState = "reconnecting";
        Assert.Equal("RECONNECTING TO SERVER", NodeApplianceFormatting.FormatHeaderBanner(baseStatus));
        Assert.StartsWith("RECONNECTING: MAIN-SERVER", NodeApplianceFormatting.FormatPairedCoordinatorLine(baseStatus));

        baseStatus.ConnectionState = "disconnected";
        Assert.Equal("OFFLINE — RECONNECTING", NodeApplianceFormatting.FormatHeaderBanner(baseStatus));
        Assert.Contains("OFFLINE: MAIN-SERVER", NodeApplianceFormatting.FormatPairedCoordinatorLine(baseStatus));

        baseStatus.ConnectionState = "auth_rejected";
        Assert.Equal("PAIRING REJECTED — RE-PAIR", NodeApplianceFormatting.FormatHeaderBanner(baseStatus));
        Assert.Contains("TOKEN REJECTED", NodeApplianceFormatting.FormatPairedCoordinatorLine(baseStatus));
    }

    [Fact]
    public void NodeApplianceStatus_DeserializesAdditiveGpuCapabilitiesAndOfrpV2Cleanly()
    {
        string camelJson = @"{
          ""daemonOnline"": true,
          ""daemonVersion"": ""8.1.0"",
          ""gpuCapabilities"": {
            ""deviceName"": ""NVIDIA GeForce RTX 5080"",
            ""smMajor"": 12,
            ""smMinor"": 0,
            ""smArch"": ""sm_120a"",
            ""executionTrack"": ""sm120"",
            ""totalVramMib"": 16303,
            ""freeVramMib"": 15200,
            ""dxgiHeadroomMib"": 14800,
            ""supportsNvfp4"": true,
            ""supportsFp8"": true,
            ""supportsBf16"": true,
            ""supportsL2Persist"": true,
            ""futureField"": 42
          },
          ""ofrpV2"": {
            ""supported"": true,
            ""protocolVersion"": 2,
            ""pipelinedTransport"": true,
            ""epochFencing"": true,
            ""wireDtypes"": [""f32"", ""bf16_exact"", ""scaled_fp8_e4m3""]
          }
        }";

        var camel = JsonSerializer.Deserialize<NodeApplianceStatus>(camelJson, NodeJson.Options);
        Assert.NotNull(camel);
        Assert.NotNull(camel!.GpuCapabilities);
        Assert.Equal("sm_120a", camel.GpuCapabilities!.SmArch);
        Assert.Equal("sm120", camel.GpuCapabilities.ExecutionTrack);
        Assert.True(camel.GpuCapabilities.SupportsNvfp4);
        Assert.Equal(14800UL, camel.GpuCapabilities.DxgiHeadroomMib);
        Assert.NotNull(camel.OfrpV2);
        Assert.True(camel.OfrpV2!.Supported);
        Assert.Equal(2, camel.OfrpV2.ProtocolVersion);
        Assert.True(camel.OfrpV2.PipelinedTransport);
        Assert.Contains("f32", camel.OfrpV2.WireDtypes);

        string snakeJson = @"{
          ""daemonOnline"": true,
          ""gpu_capabilities"": {
            ""deviceName"": ""RTX 4090"",
            ""smArch"": ""sm_89"",
            ""executionTrack"": ""sm8x""
          },
          ""ofrp_v2"": {
            ""supported"": true,
            ""protocolVersion"": 2,
            ""epochFencing"": true
          }
        }";
        var snake = JsonSerializer.Deserialize<NodeApplianceStatus>(snakeJson, NodeJson.Options);
        Assert.NotNull(snake?.GpuCapabilities);
        Assert.Equal("sm8x", snake!.GpuCapabilities!.ExecutionTrack);
        Assert.NotNull(snake.OfrpV2);
        Assert.True(snake.OfrpV2!.EpochFencing);
    }

    [Fact]
    public void NodeAutoUpdateService_ValidateOfloNodePayload_ValidatesNodeRpcFatbinsWithoutLegacyStrata()
    {
        string tmp = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "oflo-node-val-" + Guid.NewGuid().ToString("N"));
        string fbDir = System.IO.Path.Combine(tmp, "fatbins", "sm8x");
        System.IO.Directory.CreateDirectory(fbDir);
        try
        {
            System.IO.File.WriteAllBytes(System.IO.Path.Combine(tmp, "oflo-node.exe"), new byte[] { 0x4D, 0x5A });
            System.IO.File.WriteAllBytes(System.IO.Path.Combine(tmp, "oflo-rpc.exe"), new byte[] { 0x4D, 0x5A });
            System.IO.File.WriteAllBytes(System.IO.Path.Combine(fbDir, "mla_csa2_sm8x.fatbin"), new byte[] { 0x01, 0x02 });

            Assert.True(NodeAutoUpdateService.ValidateOfloNodePayload(tmp));
            Assert.False(System.IO.File.Exists(System.IO.Path.Combine(tmp, "strata", "ggml-rpc-server.exe")));
        }
        finally
        {
            try { System.IO.Directory.Delete(tmp, true); } catch { }
        }
    }
}
