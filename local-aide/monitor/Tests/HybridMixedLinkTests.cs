using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using IOPath = System.IO.Path;
using LocalAideMonitor.Controls;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Views;
using LocalAideMonitor.Views.Settings;
using Xunit;

namespace Oflo.Tests;

public sealed class HybridMixedLinkTests
{
    private static string CreateTempDir(string prefix)
    {
        string path = IOPath.Combine(IOPath.GetTempPath(), $"oflo-hybrid-{prefix}-{Guid.NewGuid():N}");
        Directory.CreateDirectory(path);
        return path;
    }

    private static string FindRepoRoot()
    {
        string? cur = AppContext.BaseDirectory;
        for (int i = 0; i < 8 && !string.IsNullOrWhiteSpace(cur); i++)
        {
            if (File.Exists(IOPath.Combine(cur, "package.json"))
                && Directory.Exists(IOPath.Combine(cur, "local-aide")))
            {
                return cur;
            }
            cur = Directory.GetParent(cur)?.FullName;
        }
        throw new DirectoryNotFoundException("Could not locate Offload repository root from test base directory.");
    }

    [Fact]
    public void ClusterModels_MixedLinkJsonWireParity_SupportsBothCamelCaseAndSnakeCase_AndSerializesCamelCaseOnly()
    {
        const string camelJson = @"{
          ""active"": true,
          ""daemonOnline"": true,
          ""clusterEpoch"": 12,
          ""parallelismMode"": ""hybrid"",
          ""syncCoupling"": ""bounded_async_wifi"",
          ""asyncReplica"": true,
          ""leaseTtlSec"": 25,
          ""lastStalenessTau"": 1,
          ""deltaCompressionRatio"": 1.85,
          ""asyncAcceptedCount"": 7,
          ""asyncRejectedStaleCount"": 1,
          ""asyncRejectedCosineCount"": 2,
          ""asyncPendingCount"": 1,
          ""baselineStackSps"": 0.72,
          ""currentStackSps"": 1.18,
          ""monotonicSpeedupPct"": 63.9,
          ""autoReroutedReason"": ""wifi RTT 48ms routed to bounded async"",
          ""boundCoordinatorEndpoints"": [
            {
              ""localIp"": ""192.168.137.1"",
              ""port"": 11438,
              ""linkClass"": ""wiredEthernet"",
              ""wireLinkClass"": ""ethernetDirect"",
              ""adapterName"": ""Ethernet 2.5GbE""
            },
            {
              ""localIp"": ""192.168.1.50"",
              ""port"": 11438,
              ""linkClass"": ""wifi"",
              ""wireLinkClass"": ""lanWifi"",
              ""adapterName"": ""Wi-Fi 6E""
            }
          ],
          ""peers"": [
            {
              ""nodeId"": ""node-wifi-laptop"",
              ""hostName"": ""WIFI-LAPTOP"",
              ""lanIp"": ""192.168.1.88"",
              ""linkClass"": ""wifi"",
              ""effectiveLinkClass"": ""lanWifi"",
              ""coordinatorRouteIp"": ""192.168.1.50"",
              ""rttMsP50"": 44.5,
              ""goodputMbps"": 310.0,
              ""vramTotalMb"": 12288,
              ""ramTotalMb"": 32768,
              ""leaseTtlSec"": 25,
              ""leaseRemainingSec"": 22,
              ""syncCoupling"": ""bounded_async_wifi"",
              ""asyncReplica"": true,
              ""lastStalenessTau"": 1,
              ""deltaCompressionRatio"": 1.8
            }
          ],
          ""contributingNodes"": [
            {
              ""nodeId"": ""node-wifi-laptop"",
              ""machineName"": ""WIFI-LAPTOP"",
              ""role"": ""node"",
              ""gpuName"": ""RTX 4070 Laptop"",
              ""vramTotalMb"": 12288,
              ""vramUsedMb"": 9216,
              ""utilPct"": 92,
              ""online"": true,
              ""workerPhase"": ""training"",
              ""assignedTrainingTier"": ""full_gpu"",
              ""linkClass"": ""lanWifi"",
              ""coordinatorRouteIp"": ""192.168.1.50"",
              ""lastRttMs"": 44.5,
              ""goodputMbps"": 310.0,
              ""syncCoupling"": ""bounded_async_wifi"",
              ""asyncReplica"": true,
              ""leaseTtlSec"": 25,
              ""lastStalenessTau"": 1,
              ""deltaCompressionRatio"": 1.8,
              ""monotonicSpeedupPct"": 63.9
            }
          ]
        }";

        var camelStatus = JsonSerializer.Deserialize<ClusterStatusSnapshot>(camelJson);
        Assert.NotNull(camelStatus);
        Assert.Equal("hybrid", camelStatus!.ParallelismMode);
        Assert.Equal("bounded_async_wifi", camelStatus.SyncCoupling);
        Assert.True(camelStatus.AsyncReplica);
        Assert.Equal(25, camelStatus.LeaseTtlSec);
        Assert.Equal(1, camelStatus.LastStalenessTau);
        Assert.Equal(1.85, camelStatus.DeltaCompressionRatio);
        Assert.Equal(7, camelStatus.AsyncAcceptedCount);
        Assert.Equal(1, camelStatus.AsyncRejectedStaleCount);
        Assert.Equal(2, camelStatus.AsyncRejectedCosineCount);
        Assert.Equal(1, camelStatus.AsyncPendingCount);
        Assert.Equal(0.72, camelStatus.BaselineStackSps);
        Assert.Equal(1.18, camelStatus.CurrentStackSps);
        Assert.Equal(63.9, camelStatus.MonotonicSpeedupPct);
        Assert.Equal("wifi RTT 48ms routed to bounded async", camelStatus.AutoReroutedReason);
        Assert.NotNull(camelStatus.BoundCoordinatorEndpoints);
        Assert.Equal(2, camelStatus.BoundCoordinatorEndpoints!.Count);
        Assert.Equal("192.168.137.1", camelStatus.BoundCoordinatorEndpoints[0].LocalIp);
        Assert.Equal("ethernetDirect", camelStatus.BoundCoordinatorEndpoints[0].WireLinkClass);
        Assert.Equal("192.168.1.50", camelStatus.BoundCoordinatorEndpoints[1].LocalIp);
        Assert.Equal("lanWifi", camelStatus.BoundCoordinatorEndpoints[1].WireLinkClass);

        var camelPeer = Assert.Single(camelStatus.Peers);
        Assert.Equal("192.168.1.50", camelPeer.CoordinatorRouteIp);
        Assert.Equal(25, camelPeer.LeaseTtlSec);
        Assert.Equal(1, camelPeer.LastStalenessTau);
        Assert.Equal(1.8, camelPeer.DeltaCompressionRatio);

        var camelNode = Assert.Single(camelStatus.ContributingNodes);
        Assert.Equal(310.0, camelNode.GoodputMbps);
        Assert.Equal(44.5, camelNode.LastRttMs);
        Assert.Equal(25, camelNode.LeaseTtlSec);
        Assert.Equal(1, camelNode.LastStalenessTau);
        Assert.Equal(1.8, camelNode.DeltaCompressionRatio);

        // Strict camelCase re-serialization: zero snake_case leak
        string roundTripJson = JsonSerializer.Serialize(camelStatus);
        Assert.Contains("\"boundCoordinatorEndpoints\":", roundTripJson);
        Assert.Contains("\"monotonicSpeedupPct\":63.9", roundTripJson);
        Assert.Contains("\"deltaCompressionRatio\":1.85", roundTripJson);
        Assert.DoesNotContain("bound_coordinator_endpoints", roundTripJson);
        Assert.DoesNotContain("monotonic_speedup_pct", roundTripJson);
        Assert.DoesNotContain("delta_compression_ratio", roundTripJson);
        Assert.DoesNotContain("sync_coupling", roundTripJson);

        // Snake-case wire payload parity across ClusterStatusSnapshot, ClusterPeerDto, ContributingGpuNodeDto, BoundEndpointDto
        const string snakeJson = @"{
          ""active"": true,
          ""parallelism_mode"": ""hybrid"",
          ""sync_coupling"": ""bounded_async_wifi"",
          ""async_replica"": true,
          ""lease_ttl_sec"": 25,
          ""last_staleness_tau"": 2,
          ""delta_compression_ratio"": 1.92,
          ""async_accepted_count"": 9,
          ""async_rejected_stale_count"": 3,
          ""async_rejected_cosine_count"": 1,
          ""async_pending_count"": 2,
          ""baseline_stack_sps"": 0.80,
          ""current_stack_sps"": 1.32,
          ""monotonic_speedup_pct"": 65.0,
          ""auto_rerouted_reason"": ""straggler decoupled"",
          ""bound_coordinator_endpoints"": [
            {
              ""local_ip"": ""192.168.1.50"",
              ""port"": 11438,
              ""link_class"": ""wifi"",
              ""wire_link_class"": ""lanWifi"",
              ""adapter_name"": ""Wi-Fi""
            }
          ],
          ""peers"": [
            {
              ""nodeId"": ""peer-snake"",
              ""hostName"": ""SNAKE-WIFI"",
              ""lanIp"": ""192.168.1.99"",
              ""coordinator_route_ip"": ""192.168.1.50"",
              ""effective_link_class"": ""lanWifi"",
              ""lease_ttl_sec"": 25,
              ""last_staleness_tau"": 2,
              ""delta_compression_ratio"": 1.92,
              ""sync_coupling"": ""bounded_async_wifi"",
              ""async_replica"": true
            }
          ],
          ""contributingNodes"": [
            {
              ""nodeId"": ""peer-snake"",
              ""machineName"": ""SNAKE-WIFI"",
              ""coordinator_route_ip"": ""192.168.1.50"",
              ""last_rtt_ms"": 52.4,
              ""measured_goodput_mbps"": 240.5,
              ""sync_coupling"": ""bounded_async_wifi"",
              ""async_replica"": true,
              ""lease_ttl_sec"": 25,
              ""last_staleness_tau"": 2,
              ""delta_compression_ratio"": 1.92,
              ""monotonic_speedup_pct"": 65.0
            }
          ]
        }";

        var snakeStatus = JsonSerializer.Deserialize<ClusterStatusSnapshot>(snakeJson);
        Assert.NotNull(snakeStatus);
        Assert.Equal("hybrid", snakeStatus!.ParallelismMode);
        Assert.Equal("bounded_async_wifi", snakeStatus.SyncCoupling);
        Assert.True(snakeStatus.AsyncReplica);
        Assert.Equal(25, snakeStatus.LeaseTtlSec);
        Assert.Equal(2, snakeStatus.LastStalenessTau);
        Assert.Equal(1.92, snakeStatus.DeltaCompressionRatio);
        Assert.Equal(9, snakeStatus.AsyncAcceptedCount);
        Assert.Equal(3, snakeStatus.AsyncRejectedStaleCount);
        Assert.Equal(1, snakeStatus.AsyncRejectedCosineCount);
        Assert.Equal(2, snakeStatus.AsyncPendingCount);
        Assert.Equal(0.80, snakeStatus.BaselineStackSps);
        Assert.Equal(1.32, snakeStatus.CurrentStackSps);
        Assert.Equal(65.0, snakeStatus.MonotonicSpeedupPct);
        Assert.Equal("straggler decoupled", snakeStatus.AutoReroutedReason);
        Assert.Single(snakeStatus.BoundCoordinatorEndpoints!);
        Assert.Equal("192.168.1.50", snakeStatus.BoundCoordinatorEndpoints![0].LocalIp);
        Assert.Equal("Wi-Fi", snakeStatus.BoundCoordinatorEndpoints[0].AdapterName);

        var snakePeer = Assert.Single(snakeStatus.Peers);
        Assert.Equal("192.168.1.50", snakePeer.CoordinatorRouteIp);
        Assert.Equal("lanWifi", snakePeer.EffectiveLinkClass);
        Assert.Equal(25, snakePeer.LeaseTtlSec);
        Assert.Equal(2, snakePeer.LastStalenessTau);

        var snakeNode = Assert.Single(snakeStatus.ContributingNodes);
        Assert.Equal("192.168.1.50", snakeNode.CoordinatorRouteIp);
        Assert.Equal(52.4, snakeNode.LastRttMs);
        Assert.Equal(240.5, snakeNode.GoodputMbps);
        Assert.Equal(25, snakeNode.LeaseTtlSec);
        Assert.Equal(2, snakeNode.LastStalenessTau);
        Assert.Equal(1.92, snakeNode.DeltaCompressionRatio);

        // Backward compatibility: v2.7 minimal payload deserializes cleanly with nulls
        var legacy = JsonSerializer.Deserialize<ClusterStatusSnapshot>(@"{""active"":true,""clusterEpoch"":4}");
        Assert.NotNull(legacy);
        Assert.Null(legacy!.ParallelismMode);
        Assert.Null(legacy.BoundCoordinatorEndpoints);
        Assert.Null(legacy.MonotonicSpeedupPct);
    }

    [Fact]
    public void ClusterTrainingTelemetryStore_AndLanStatsServer_RoundTripSnakeAndCamelMixedLinkTelemetry()
    {
        const string snakeTrainingJson = @"{
          ""state"": ""running"",
          ""clusterTrainingActive"": true,
          ""participatingNodes"": [""ServerPC"", ""DESKTOP-5080"", ""WIFI-LAPTOP""],
          ""parallelism_mode"": ""hybrid"",
          ""cluster_samples_per_sec"": 1.35,
          ""cluster_tokens_per_sec"": 620.4,
          ""baseline_stack_sps"": 0.85,
          ""current_stack_sps"": 1.35,
          ""monotonic_speedup_pct"": 58.8,
          ""sync_coupling"": ""bounded_async_wifi"",
          ""async_replica"": true,
          ""lease_ttl_sec"": 25,
          ""last_staleness_tau"": 1,
          ""delta_compression_ratio"": 1.84,
          ""async_accepted_count"": 6,
          ""async_rejected_stale_count"": 1,
          ""async_rejected_cosine_count"": 0,
          ""async_pending_count"": 1,
          ""auto_rerouted_reason"": ""wifi peer auto-decoupled""
        }";

        var parsedTs = LanStatsServer.ParseTrainingStatusTolerant(snakeTrainingJson);
        var tel = ClusterTrainingTelemetryStore.Get(parsedTs);
        Assert.NotNull(tel);
        Assert.Equal("hybrid", tel!.ParallelismMode);
        Assert.Equal(58.8, tel.MonotonicSpeedupPct);
        Assert.Equal(1.84, tel.DeltaCompressionRatio);
        Assert.Equal(6, tel.AsyncAcceptedCount);
        Assert.Equal(1, tel.AsyncRejectedStaleCount);
        Assert.Equal(0, tel.AsyncRejectedCosineCount);
        Assert.Equal(1, tel.AsyncPendingCount);
        Assert.Equal("wifi peer auto-decoupled", tel.AutoReroutedReason);

        // Serialize StatsSnapshot over /stats and re-parse on a remote Host PC
        var statsSnap = new StatsSnapshot { TrainingStatus = parsedTs };
        string wireStats = LanStatsServer.SerializeStatsSnapshot(statsSnap);
        Assert.Contains("\"monotonicSpeedupPct\":58.8", wireStats);
        Assert.Contains("\"deltaCompressionRatio\":1.84", wireStats);
        Assert.Contains("\"asyncAcceptedCount\":6", wireStats);

        using var doc = JsonDocument.Parse(wireStats);
        var reparsedTel = ClusterTrainingTelemetryStore.TryParseFromJsonElement(doc.RootElement.GetProperty("trainingStatus"));
        Assert.NotNull(reparsedTel);
        Assert.Equal(58.8, reparsedTel!.MonotonicSpeedupPct);
        Assert.Equal(1.84, reparsedTel.DeltaCompressionRatio);
        Assert.Equal(6, reparsedTel.AsyncAcceptedCount);

        string badge = ClusterTrainingTelemetryStore.FormatSpeedupBadge(parsedTs, reparsedTel, activeNodeCount: 3);
        Assert.Contains("3 GPUs", badge);
        Assert.Contains("+58.8% vs prior stack", badge);
        Assert.Contains("620.4 tok/s", badge);
        Assert.Contains("zstd 1.8x", badge);
    }

    [Fact]
    public void FormatNodePhaseAndRoleBadges_AndClusterGpuChartsMetaLine_RenderMixedLinkBadgesCleanly()
    {
        // Wi-Fi bounded-async node
        string wifiBadges = ClusterTelemetryFormatter.FormatNodePhaseAndRoleBadges(
            workerPhase: "training",
            assignedTrainingTier: "full_gpu",
            assignedInferenceRole: "rpc_backend",
            linkClass: "lanWifi",
            estimatedBandwidthMbps: 0,
            throughputMetric: 1.4,
            lastRttMs: 46.2,
            goodputMbps: 295.0,
            syncCoupling: "bounded_async_wifi",
            asyncReplica: true,
            lastStalenessTau: 1,
            leaseTtlSec: 25,
            deltaCompressionRatio: 1.82);

        Assert.Contains("TRAINING", wifiBadges);
        Assert.DoesNotContain("RPC BACKEND", wifiBadges);
        Assert.Contains("LAN WI-FI", wifiBadges);
        Assert.Contains("46.2ms", wifiBadges);
        Assert.Contains("295 Mbps", wifiBadges);
        Assert.Contains("ASYNC τ=1", wifiBadges);
        Assert.Contains("25s TTL", wifiBadges);
        Assert.Contains("zstd 1.8x", wifiBadges);
        Assert.Contains("1.4/s", wifiBadges);

        // Direct Ethernet wired node
        string ethDirectBadges = ClusterTelemetryFormatter.FormatNodePhaseAndRoleBadges(
            workerPhase: "training",
            assignedTrainingTier: "full_gpu",
            assignedInferenceRole: "offline",
            linkClass: "ethernetDirect",
            estimatedBandwidthMbps: 2500,
            throughputMetric: 3.1,
            lastRttMs: 0.6,
            goodputMbps: 2240,
            syncCoupling: "synchronous_wired",
            asyncReplica: false,
            lastStalenessTau: null,
            leaseTtlSec: 12,
            deltaCompressionRatio: null);

        Assert.Contains("ETH DIRECT 2.5G", ethDirectBadges);
        Assert.Contains("0.6ms", ethDirectBadges);
        Assert.Contains("2240 Mbps", ethDirectBadges);
        Assert.Contains("12s TTL", ethDirectBadges);
        Assert.DoesNotContain("ASYNC", ethDirectBadges);
        Assert.DoesNotContain("zstd", ethDirectBadges);

        // Ethernet Switch node via ClusterGpuChartsControl.FormatNodeTelemetryMetaLine
        var cardState = new NodeGpuChartCardState
        {
            WorkerPhase = "uploading_delta",
            AssignedTrainingTier = "full_gpu",
            AssignedInferenceRole = "slot_worker",
            LinkClass = "ethernetSwitch",
            EstimatedBandwidthMbps = 1000,
            ThroughputMetric = 2.2,
            LastRttMs = 1.4,
            GoodputMbps = 910,
            SyncCoupling = "bounded_async_wifi",
            AsyncReplica = true,
            LastStalenessTau = 2,
            LeaseTtlSec = 25,
            DeltaCompressionRatio = 1.9
        };
        string chartMeta = ClusterGpuChartsControl.FormatNodeTelemetryMetaLine(cardState);
        Assert.Contains("UPLOADING DELTA", chartMeta);
        Assert.Contains("ETH SWITCH 1G", chartMeta);
        Assert.Contains("1.4ms", chartMeta);
        Assert.Contains("910 Mbps", chartMeta);
        Assert.Contains("ASYNC τ=2", chartMeta);
        Assert.Contains("25s TTL", chartMeta);
        Assert.Contains("zstd 1.9x", chartMeta);
    }

    [Fact]
    public void LocalTrainingView_HybridPoolSummaryAndWorkerCard_SurfaceMonotonicSpeedupAsyncCountsAndZstd()
    {
        var ts = new TrainingStatus
        {
            ClusterTrainingActive = true,
            ParallelismMode = "hybrid",
            ClusterSyncRound = 5,
            ParticipatingNodes = new List<string> { "ServerPC", "DESKTOP-5080", "WIFI-LAPTOP" },
            CombinedVramMb = 24576 + 16384 + 12288
        };
        var tel = new ClusterTrainingTelemetrySnapshot
        {
            ParallelismMode = "hybrid",
            BaselineStackSps = 0.80,
            CurrentStackSps = 1.296,
            MonotonicSpeedupPct = 62.0,
            AsyncAcceptedCount = 8,
            AsyncRejectedStaleCount = 1,
            AsyncRejectedCosineCount = 2,
            AsyncPendingCount = 1,
            DeltaCompressionRatio = 1.85
        };

        string summary = LocalTrainingView.FormatClusterTrainingPoolSummary(
            OfloConfig.Default,
            ts,
            telemetryOverride: tel);

        Assert.Contains("3 GPU(s)", summary);
        Assert.Contains("Wired 1F1B + Wi-Fi Async τ≤2", summary);
        Assert.Contains("Round 5", summary);
        Assert.Contains("+62% vs prior stack", summary);
        Assert.Contains("async 8 ok / 1 stale / 2 cos / 1 pending", summary);
        Assert.Contains("zstd 1.9x", summary);

        // Computed speedup fallback when MonotonicSpeedupPct is null but Baseline/Current SPS are set
        var computedTel = tel with { MonotonicSpeedupPct = null };
        string computedSummary = LocalTrainingView.FormatClusterTrainingPoolSummary(
            OfloConfig.Default,
            ts,
            telemetryOverride: computedTel);
        Assert.Contains("+62% vs prior stack", computedSummary);

        // Per-worker card line for Wi-Fi async replica
        var wifiWorker = new ContributingGpuNodeDto
        {
            NodeId = "node-wifi-laptop",
            MachineName = "WIFI-LAPTOP",
            Role = "node",
            GpuName = "RTX 4070 Laptop",
            VramTotalMb = 12288,
            VramUsedMb = 10240,
            UtilPct = 94,
            WorkerPhase = "training",
            AssignedTrainingTier = "full_gpu",
            LinkClass = "lanWifi",
            LastRttMs = 45.0,
            GoodputMbps = 280.0,
            SyncCoupling = "bounded_async_wifi",
            AsyncReplica = true,
            LastStalenessTau = 1,
            LeaseTtlSec = 25,
            DeltaCompressionRatio = 1.8,
            ThroughputMetric = 0.95
        };
        string workerLine = LocalTrainingView.FormatTrainingWorkerCardLine(wifiWorker);
        Assert.Contains("WIFI-LAPTOP", workerLine);
        Assert.Contains("LAN WI-FI", workerLine);
        Assert.Contains("45ms", workerLine);
        Assert.Contains("280 Mbps", workerLine);
        Assert.Contains("ASYNC τ=1", workerLine);
        Assert.Contains("25s TTL", workerLine);
        Assert.Contains("zstd 1.8x", workerLine);
    }

    [Fact]
    public void ClusterSettingsPanel_MultiNicBoundEndpoints_AndPerPeerRouteAndLinkClassLeaseTtl()
    {
        var endpoints = new List<BoundEndpointDto>
        {
            new()
            {
                LocalIp = "192.168.137.1",
                Port = 11438,
                LinkClass = "wiredEthernet",
                WireLinkClass = "ethernetDirect",
                AdapterName = "Ethernet 2.5GbE"
            },
            new()
            {
                LocalIp = "192.168.1.50",
                Port = 11438,
                LinkClass = "wifi",
                WireLinkClass = "lanWifi",
                AdapterName = "Wi-Fi 6E"
            }
        };

        string epSummary = NetworkClusterSettingsPanel.FormatBoundCoordinatorEndpoints(endpoints);
        Assert.Contains("ETH DIRECT 192.168.137.1:11438 (Ethernet 2.5GbE)", epSummary);
        Assert.Contains("LAN WI-FI 192.168.1.50:11438 (Wi-Fi 6E)", epSummary);

        // Wi-Fi peer defaults to 25s TTL and displays CoordinatorRouteIp, LAN WI-FI badge, RTT/goodput, ASYNC τ=1
        var wifiPeer = new ClusterPeerDto
        {
            NodeId = "node-wifi-1",
            HostName = "WIFI-BOX",
            LanIp = "192.168.1.88",
            CoordinatorRouteIp = "192.168.1.50",
            LinkClass = ClusterLinkClass.Wifi,
            EffectiveLinkClass = "lanWifi",
            RttMsP50 = 42.3,
            GoodputMbps = 320,
            VramTotalMb = 12288,
            RamTotalMb = 32768,
            LeaseRemainingSec = 23,
            SyncCoupling = "bounded_async_wifi",
            AsyncReplica = true,
            LastStalenessTau = 1,
            DeltaCompressionRatio = 1.8
        };
        string wifiHead = NetworkClusterSettingsPanel.FormatPeerCardHeadline(wifiPeer);
        string wifiDetail = NetworkClusterSettingsPanel.FormatPeerCardDetail(wifiPeer);
        Assert.Contains("[LAN WI-FI]", wifiHead);
        Assert.Contains("[ASYNC τ=1]", wifiHead);
        Assert.Contains("Route 192.168.1.50", wifiDetail);
        Assert.Contains("RTT 42.3 ms", wifiDetail);
        Assert.Contains("320 Mbps", wifiDetail);
        Assert.Contains("Lease TTL 25s (Wi-Fi, 23s rem)", wifiDetail);
        Assert.Contains("zstd 1.8x", wifiDetail);

        // Wired Direct Ethernet peer defaults to 12s TTL
        var wiredPeer = new ClusterPeerDto
        {
            NodeId = "node-eth-1",
            HostName = "DESKTOP-5080",
            LanIp = "192.168.137.2",
            CoordinatorRouteIp = "192.168.137.1",
            LinkClass = ClusterLinkClass.WiredEthernet,
            EffectiveLinkClass = "ethernetDirect",
            RttMsP50 = 0.5,
            GoodputMbps = 2350,
            VramTotalMb = 16384,
            RamTotalMb = 65536,
            LeaseRemainingSec = 11
        };
        string wiredHead = NetworkClusterSettingsPanel.FormatPeerCardHeadline(wiredPeer);
        string wiredDetail = NetworkClusterSettingsPanel.FormatPeerCardDetail(wiredPeer);
        Assert.Contains("[ETH DIRECT]", wiredHead);
        Assert.Contains("Route 192.168.137.1", wiredDetail);
        Assert.Contains("RTT 0.5 ms", wiredDetail);
        Assert.Contains("2350 Mbps", wiredDetail);
        Assert.Contains("Lease TTL 12s (Wired, 11s rem)", wiredDetail);
    }

    [Fact]
    public async Task OtaAndTrainingStaging_CopiesNewHybridPythonModulesCleanly_AndPreservesLocalConfig()
    {
        string tmp = CreateTempDir("ota-staging");
        try
        {
            string fakeInstallRoot = IOPath.Combine(tmp, "install");
            string srcStaging = IOPath.Combine(fakeInstallRoot, "local-aide", "training-staging");
            string dstWorkDir = IOPath.Combine(tmp, "work-training");
            string dstScriptsDir = IOPath.Combine(dstWorkDir, "scripts");
            Directory.CreateDirectory(srcStaging);
            Directory.CreateDirectory(dstScriptsDir);

            // Seed required new v2.8 Python modules + requirements + excluded user state files
            string[] stageableFiles =
            {
                "wire_codec.py",
                "async_diloco_merge.py",
                "background_uploader.py",
                "cluster_trainer.py",
                "cluster_worker_runner.py",
                "continuous_trainer.py",
                "requirements-training.txt",
                "run-training.ps1",
                "training-packs.json"
            };
            foreach (string f in stageableFiles)
                File.WriteAllText(IOPath.Combine(srcStaging, f), $"# {f} v3.0.0\n");

            File.WriteAllText(IOPath.Combine(srcStaging, "config.json"), "{\"source\":true}");
            File.WriteAllText(IOPath.Combine(dstWorkDir, "config.json"), "{\"userLocal\":true}");
            File.WriteAllText(IOPath.Combine(srcStaging, "gold.jsonl"), "{\"src\":1}\n");
            File.WriteAllText(IOPath.Combine(dstWorkDir, "gold.jsonl"), "{\"user\":1}\n");

            int copied = LanStatsServer.SyncTrainingStagingDirectory(srcStaging, dstWorkDir);
            Assert.Equal(stageableFiles.Length, copied);

            foreach (string mod in new[] { "wire_codec.py", "async_diloco_merge.py", "background_uploader.py", "requirements-training.txt" })
            {
                Assert.True(File.Exists(IOPath.Combine(dstWorkDir, mod)), $"Missing in work dir: {mod}");
                Assert.True(File.Exists(IOPath.Combine(dstScriptsDir, mod)), $"Missing in scripts dir: {mod}");
            }

            // run-training.ps1 copied to root, NOT scripts/
            Assert.True(File.Exists(IOPath.Combine(dstWorkDir, "run-training.ps1")));
            Assert.False(File.Exists(IOPath.Combine(dstScriptsDir, "run-training.ps1")));

            // User-local config.json and gold.jsonl MUST NOT be overwritten
            Assert.Contains("userLocal", File.ReadAllText(IOPath.Combine(dstWorkDir, "config.json")));
            Assert.Contains("user", File.ReadAllText(IOPath.Combine(dstWorkDir, "gold.jsonl")));

            // Verify AutoUpdateService.BuildLocalUpdateBundleZipAsync packages all new hybrid Python modules
            string distDir = IOPath.Combine(fakeInstallRoot, "dist");
            Directory.CreateDirectory(distDir);
            string fakeExe = IOPath.Combine(distDir, "Oflo.exe");
            File.WriteAllBytes(fakeExe, new byte[64]);
            string bundleZip = IOPath.Combine(tmp, "bundle.zip");

            using var updater = new AutoUpdateService(tmp);
            var info = await updater.BuildLocalUpdateBundleZipAsync(bundleZip, fakeExe);
            Assert.True(File.Exists(info.ZipPath));
            using var archive = ZipFile.OpenRead(info.ZipPath);
            var entryNames = archive.Entries.Select(e => e.FullName.Replace('\\', '/')).ToHashSet(StringComparer.OrdinalIgnoreCase);
            Assert.Contains("local-aide/training-staging/wire_codec.py", entryNames);
            Assert.Contains("local-aide/training-staging/async_diloco_merge.py", entryNames);
            Assert.Contains("local-aide/training-staging/background_uploader.py", entryNames);
            Assert.Contains("local-aide/training-staging/requirements-training.txt", entryNames);
        }
        finally
        {
            Directory.Delete(tmp, true);
        }
    }

    [Fact]
    public void ReleaseMetadata_AllWpfAndPackageManifestsMatch280()
    {
        string repoRoot = FindRepoRoot();

        string pkgJson = File.ReadAllText(IOPath.Combine(repoRoot, "package.json"));
        Assert.Contains("\"version\": \"8.1.0\"", pkgJson);

        string ofloCsproj = File.ReadAllText(IOPath.Combine(repoRoot, "local-aide", "monitor", "Oflo.csproj"));
        Assert.Contains("<Version>8.1.0</Version>", ofloCsproj);
        Assert.Contains("<InformationalVersion>8.1.0</InformationalVersion>", ofloCsproj);

        string mainXaml = File.ReadAllText(IOPath.Combine(repoRoot, "local-aide", "monitor", "MainWindow.xaml"));
        Assert.Contains("v8.1.0", mainXaml);

        string settingsXaml = File.ReadAllText(IOPath.Combine(repoRoot, "local-aide", "monitor", "Views", "SettingsSheet.xaml"));
        Assert.Contains("v8.1.0", settingsXaml);

        string nodeCsproj = File.ReadAllText(IOPath.Combine(repoRoot, "local-aide", "oflo-node-ui", "OfloNode.csproj"));
        Assert.Contains("<Version>8.1.0</Version>", nodeCsproj);
        Assert.Contains("<InformationalVersion>8.1.0</InformationalVersion>", nodeCsproj);

        string nodeAppCs = File.ReadAllText(IOPath.Combine(repoRoot, "local-aide", "oflo-node-ui", "App.xaml.cs"));
        Assert.Contains("\"8.1.0\"", nodeAppCs);

        string nodeMainXaml = File.ReadAllText(IOPath.Combine(repoRoot, "local-aide", "oflo-node-ui", "NodeMainWindow.xaml"));
        Assert.Contains("[v8.1.0]", nodeMainXaml);
        Assert.Contains("OfloNode v8.1.0", nodeMainXaml);

        // Rust lease.rs parity: legacy <= 12s Wi-Fi TTL requests auto-upgrade to 25s
        Assert.Equal(25, ClusterConfigDto.ResolveLeaseTtlForLink("lanWifi", 12));
        Assert.Equal(25, ClusterConfigDto.ResolveLeaseTtlForLink("wifi", null));
        Assert.Equal(18, ClusterConfigDto.ResolveLeaseTtlForLink("lanWifi", 18));
        Assert.Equal(12, ClusterConfigDto.ResolveLeaseTtlForLink("ethernetDirect", 12));
    }

    [Fact]
    public void WifiLinkMode_RoundTripsAndCompactNicBadgeNeverOverflowsCard2Header()
    {
        Assert.Equal(ClusterNetworkLinkMode.Wifi, ClusterTransportMode.WifiLan.ToNetworkLinkMode());
        Assert.Equal(ClusterTransportMode.WifiLan, ClusterNetworkLinkMode.Wifi.ToTransportMode(ClusterTransportMode.Auto));
        Assert.Equal("Wifi", ClusterNetworkLinkMode.Wifi.ToCliArg());
        Assert.False(ClusterTransportMode.WifiLan.AllowsWiredLinkLocal());

        var endpoints = new List<BoundEndpointDto>
        {
            new() { LocalIp = "192.168.137.1", Port = 11438, LinkClass = "wiredEthernet", WireLinkClass = "ethernetDirect", AdapterName = "Ethernet" },
            new() { LocalIp = "192.168.1.29", Port = 11438, LinkClass = "wifi", WireLinkClass = "lanWifi", AdapterName = "Wi-Fi" },
            new() { LocalIp = "172.25.32.1", Port = 11438, LinkClass = "wifi", WireLinkClass = "lanWifi", AdapterName = "vEthernet (WSL)" },
            new() { LocalIp = "127.0.0.1", Port = 11438, LinkClass = "loopback", WireLinkClass = "ethernetDirect", AdapterName = "loopback" }
        };

        string compact = ClusterTelemetryFormatter.FormatCompactNicBadge(endpoints);
        Assert.Equal("3 NICs · 192.168.137.1", compact);
        Assert.True(compact.Length < 40, $"Compact NIC badge must stay short so Card 2 header never crushes: '{compact}'");

        string singleWifi = ClusterTelemetryFormatter.FormatCompactNicBadge(new[] { endpoints[1], endpoints[3] });
        Assert.Equal("LAN WI-FI · 192.168.1.29", singleWifi);
    }

    [Fact]
    public async Task StatsPoller_FalseGreenRouterGate_ShowsDegradedWarningWhen11435UpAnd11434Unreachable_AndConnectedOnlyWhenBothHealthy()
    {
        string tmp = IOPath.Combine(IOPath.GetTempPath(), "oflo-router-gate-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmp);
        try
        {
            var store = new OfloConfigStore(tmp);
            var cfg = OfloConfig.Default with
            {
                Role = OfloRole.Client,
                MachineName = "DESKTOP-CLIENT",
                LanHost = new LanHostBinding("192.168.1.50", "MAIN-SERVER", 11434, 11435, DateTimeOffset.UtcNow)
            };
            store.Save(cfg, projectCompatFiles: false);
            var sec = store.LoadSecrets();
            sec.PairedHostToken = new string('b', 64);
            store.SaveSecrets(sec);

            bool routerUp = false;
            int ensureCalls = 0;

            using var poller = new StatsPoller(new TelemetryStore(tmp), store)
            {
                RemoteStatsFetcherOverride = (host, port, bearer, ct) => Task.FromResult<StatsSnapshot?>(new StatsSnapshot
                {
                    ServerOnline = true,
                    ServerHost = "MAIN-SERVER",
                    ServerLanIps = new List<string> { "192.168.1.50" },
                    Gpu = new GpuInfo { Available = true, Name = "RTX PRO 4000", VramTotalMb = 24000 }
                }),
                RemoteRouterHealthProbeOverride = (host, routerPort, ct) => Task.FromResult(routerUp),
                RemoteRouterEnsureOverride = (host, monitorPort, bearer, ct) =>
                {
                    ensureCalls++;
                    return Task.FromResult(true);
                },
                RemotePairStatusCheckerOverride = (host, port, bearer, ct) => Task.FromResult<int?>(200)
            };

            // 1. Control :11435 reachable, inference :11434 unreachable -> MUST NOT show false-green Connected!
            await poller.PollOnceAsync();
            Assert.True(poller.LatestConnectionHealth.MonitorReachable);
            Assert.False(poller.LatestConnectionHealth.RouterReachable);
            Assert.Equal(ClusterConnectionState.Degraded, poller.LatestConnectionHealth.State);
            Assert.Contains("inference port :11434 unreachable", poller.LatestConnectionHealth.LastError, StringComparison.OrdinalIgnoreCase);
            Assert.Contains("check firewall or router", poller.LatestConnectionHealth.LastError, StringComparison.OrdinalIgnoreCase);
            Assert.Equal(1, ensureCalls);

            var (bannerText, bannerTone) = LocalAideMonitor.Views.Settings.NetworkClusterSettingsPanel.FormatPairedServerBanner(
                cfg, poller.LatestConnectionHealth);
            Assert.Contains("INFERENCE PORT :11434 UNREACHABLE", bannerText);
            Assert.DoesNotContain("CONNECTED TO MAIN SERVER", bannerText);
            Assert.Equal("SignalWarning", bannerTone);

            // 2. Once :11434 becomes reachable -> transitions cleanly to Connected!
            routerUp = true;
            await poller.PollOnceAsync();
            Assert.True(poller.LatestConnectionHealth.MonitorReachable);
            Assert.True(poller.LatestConnectionHealth.RouterReachable);
            Assert.Equal(ClusterConnectionState.Connected, poller.LatestConnectionHealth.State);
        }
        finally
        {
            try { Directory.Delete(tmp, true); } catch { }
        }
    }

    private sealed class StubPromptHandler : System.Net.Http.HttpMessageHandler
    {
        private readonly Func<System.Net.Http.HttpRequestMessage, System.Net.Http.HttpResponseMessage> _fn;
        public StubPromptHandler(Func<System.Net.Http.HttpRequestMessage, System.Net.Http.HttpResponseMessage> fn) => _fn = fn;
        protected override Task<System.Net.Http.HttpResponseMessage> SendAsync(System.Net.Http.HttpRequestMessage request, System.Threading.CancellationToken cancellationToken)
            => Task.FromResult(_fn(request));
    }

    [Fact]
    public async Task OfloControlClient_DispatchPromptWithSelfHeal_TriggersEnsureAndFallsBackLocallyOnGpuHost()
    {
        int ensureTriggered = 0;
        int remoteAttempts = 0;
        int localAttempts = 0;

        using var http = new System.Net.Http.HttpClient(new StubPromptHandler(req =>
        {
            if (req.RequestUri!.Host == "192.168.1.50")
            {
                remoteAttempts++;
                throw new System.Net.Http.HttpRequestException("Simulated connect timeout to :11434");
            }
            localAttempts++;
            return new System.Net.Http.HttpResponseMessage(System.Net.HttpStatusCode.OK)
            {
                Content = new System.Net.Http.StringContent("{\"ok\":true}", System.Text.Encoding.UTF8, "application/json")
            };
        }));

        using var client = new OfloControlClient(http);
        var res = await client.DispatchPromptWithSelfHealAsync(
            new Uri("http://192.168.1.50:11434/v1/chat/completions"),
            "{\"model\":\"qwen\",\"messages\":[]}",
            controlHostIp: "192.168.1.50",
            allowLocalFallbackOnGpuHost: true,
            promptHttpOverride: http,
            ensureOverride: _ => { ensureTriggered++; return Task.FromResult(true); });

        Assert.True(res.Ok);
        Assert.True(res.TriggeredSelfHeal);
        Assert.True(res.UsedLocalFallback);
        Assert.Equal(1, ensureTriggered);
        Assert.Equal(2, remoteAttempts);
        Assert.Equal(1, localAttempts);
    }

    [Fact]
    public void OfloEngineCutover_DefaultsToOfloEngine_AndValidatesEngineRpcFatbinsWithoutLegacyStrata()
    {
        Assert.Equal("oflo-engine", ActiveModelSelection.Empty.EngineMode);

        string tmp = IOPath.Combine(IOPath.GetTempPath(), "oflo-cutover-val-" + Guid.NewGuid().ToString("N"));
        string binDir = IOPath.Combine(tmp, "local-aide", "bin");
        string fbDir = IOPath.Combine(binDir, "fatbins", "common");
        Directory.CreateDirectory(fbDir);
        try
        {
            File.WriteAllBytes(IOPath.Combine(binDir, "oflo-engine.exe"), new byte[] { 0x4D, 0x5A });
            File.WriteAllBytes(IOPath.Combine(binDir, "oflo-rpc.exe"), new byte[] { 0x4D, 0x5A });
            File.WriteAllBytes(IOPath.Combine(fbDir, "util_dequant_common.fatbin"), new byte[] { 0x01, 0x02 });

            Assert.True(DependencySetupService.ValidateOfloEngineRuntimes(tmp, tmp));
            Assert.True(AutoUpdateService.ValidateOfloEnginePayload(tmp));
            Assert.False(File.Exists(IOPath.Combine(tmp, "local-aide", "engine", "strata", "llama-server.exe")));
        }
        finally
        {
            try { Directory.Delete(tmp, true); } catch { }
        }
    }
}
