using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Net.Sockets;
using System.Reflection;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Controls;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Views;
using LocalAideMonitor.Views.Settings;
using Xunit;

namespace Oflo.Tests;

public sealed class ClusterUiAndProxyTests
{
    private static string CreateTempDir(string prefix)
    {
        string path = Path.Combine(Path.GetTempPath(), $"oflo-{prefix}-{Guid.NewGuid():N}");
        Directory.CreateDirectory(path);
        return path;
    }

    [Fact]
    public void ClusterModels_CamelCaseJsonParityWithRustDtos()
    {
        var drive = new StorageDriveProfileDto
        {
            DriveRoot = @"C:\",
            VolumeLabel = "NVME-OS",
            BusType = StorageBusType.Nvme,
            SeqReadMbps = 6800.0,
            Rand4kIops = 950_000.0,
            TotalBytes = 2_000_000_000_000L,
            FreeBytes = 900_000_000_000L,
            IsSelectedFastest = true,
            Provenance = "measured"
        };
        string dJson = JsonSerializer.Serialize(drive);
        Assert.Contains("\"driveRoot\":", dJson);
        Assert.Contains("\"busType\":\"nvme\"", dJson);
        Assert.Contains("\"seqReadMbps\":6800", dJson);
        Assert.Contains("\"isSelectedFastest\":true", dJson);
        var driveBack = JsonSerializer.Deserialize<StorageDriveProfileDto>(dJson);
        Assert.Equal(drive, driveBack);

        var manualPolicy = FastestDrivePolicyDto.ManualPolicy(@"D:\");
        string pJson = JsonSerializer.Serialize(manualPolicy);
        Assert.Contains("\"mode\":\"manual\"", pJson);
        Assert.Contains("\"driveRoot\":\"D:\\\\\"", pJson);
        Assert.False(manualPolicy.IsAuto);

        string autoJson = JsonSerializer.Serialize(FastestDrivePolicyDto.AutoPolicy);
        Assert.Equal("{\"mode\":\"auto\"}", autoJson);
        var autoBack = JsonSerializer.Deserialize<FastestDrivePolicyDto>(autoJson);
        Assert.NotNull(autoBack);
        Assert.True(autoBack!.IsAuto);

        var telemetry = new NetcodeTelemetryDto
        {
            Active = true,
            ClusterEpoch = 7,
            Phase = ClusterSessionPhase.Verifying,
            VerifyBackend = "oflo-verifyd",
            ActiveBackboneNodes = 3,
            ActiveHelperNodes = 2,
            CurrentK = 5,
            EmaAcceptanceAlpha = 0.84,
            PrespecHitRate = 0.78,
            Rollbacks = 12,
            LiveTps = 138.4,
            PredictedTps = 142.0
        };
        string tJson = JsonSerializer.Serialize(telemetry);
        Assert.Contains("\"clusterEpoch\":7", tJson);
        Assert.Contains("\"phase\":\"verifying\"", tJson);
        Assert.Contains("\"verifyBackend\":\"oflo-verifyd\"", tJson);
        Assert.Contains("\"liveTps\":138.4", tJson);
        var tBack = JsonSerializer.Deserialize<NetcodeTelemetryDto>(tJson);
        Assert.Equal(telemetry, tBack);

        var snap = new StatsSnapshot { Cluster = telemetry };
        string snapJson = JsonSerializer.Serialize(snap);
        Assert.Contains("\"cluster\":{", snapJson);
        var snapBack = JsonSerializer.Deserialize<StatsSnapshot>(snapJson);
        Assert.NotNull(snapBack?.Cluster);
        Assert.True(snapBack!.Cluster!.Active);
        Assert.Equal(5, snapBack.Cluster.CurrentK);
    }

    [Fact]
    public void StatsSnapshot_NullNestedObjectsAndLists_DeserializeToSafeDefaults()
    {
        const string json =
            "{\"source\":null,\"serverHost\":null,\"gpu\":null,\"trainingStatus\":null," +
            "\"loadedModels\":null,\"activeJobs\":null,\"recentJobs\":null,\"contributingNodes\":null," +
            "\"tpsHistory\":null,\"gpuHistory\":null,\"vramHistory\":null,\"routerStatus\":{\"slots\":null}}";
        var snap = JsonSerializer.Deserialize<StatsSnapshot>(json);
        Assert.NotNull(snap);
        Assert.Equal("local", snap!.Source);
        Assert.Equal("", snap.ServerHost);
        Assert.NotNull(snap.Gpu);
        Assert.False(snap.Gpu.Available);
        Assert.Equal("Unavailable", snap.Gpu.Name);
        Assert.NotNull(snap.TrainingStatus);
        Assert.Equal("idle", snap.TrainingStatus.State);
        Assert.Empty(snap.TrainingStatus.LossHistory);
        Assert.Empty(snap.LoadedModels);
        Assert.Empty(snap.ActiveJobs);
        Assert.Empty(snap.RecentJobs);
        Assert.Empty(snap.ContributingNodes);
        Assert.Empty(snap.TpsHistory);
        Assert.NotNull(snap.RouterStatus);
        Assert.Empty(snap.RouterStatus!.Slots);
        _ = snap.Gpu.Available;
        _ = snap.LoadedModels.Count;
        _ = snap.TrainingStatus.LossHistory.Count;
    }

    [Fact]
    public void ClusterConfigDto_AutoFirstDefaultsAllEnabled()
    {
        var cfg = ClusterConfigDto.Default;
        Assert.Equal(ClusterTransportMode.Auto, cfg.TransportMode);
        Assert.True(cfg.IsCoordinator);
        Assert.True(cfg.FastestDriveAuto);
        Assert.True(cfg.RoleAssignmentAuto);
        Assert.True(cfg.HaldaAuto);
        Assert.True(cfg.NetcodeAuto);
        Assert.True(cfg.BinaryRelayAuto);
        Assert.False(cfg.AllowWifiBackboneOverride);
        Assert.Equal(11438, cfg.CoordinatorPort);
        Assert.Equal(50052, cfg.RpcGuardPort);
        Assert.Equal(50053, cfg.RpcBackendPort);
        Assert.Equal(11440, cfg.HelperDraftPort);
        Assert.Equal(11441, cfg.VerifydPort);

        string json = JsonSerializer.Serialize(cfg);
        Assert.Contains("\"transportMode\":\"auto\"", json);
        Assert.Contains("\"rpcGuardPort\":50052", json);
        Assert.Contains("\"verifydPort\":11441", json);
    }

    [Fact]
    public void OfloRole_ClusterSerialization_ConditionalTabVisibility_AndSettingsFlushMerge()
    {
        // Conditional CLUSTER tab visibility logic
        Assert.False(SettingsSheet.ShouldShowClusterTab(OfloConfig.Default));
        Assert.False(SettingsSheet.ShouldShowClusterTab(OfloConfig.Default with { Role = OfloRole.Host }));
        Assert.False(SettingsSheet.ShouldShowClusterTab(OfloConfig.Default with { Role = OfloRole.Client }));

        var clusterCfg = OfloConfig.Default with
        {
            Role = OfloRole.Cluster,
            Cluster = ClusterConfigDto.Default with
            {
                Enabled = true,
                TransportMode = ClusterTransportMode.EthernetDirect
            }
        };
        Assert.True(SettingsSheet.ShouldShowClusterTab(clusterCfg));
        Assert.True(SettingsSheet.ShouldShowServerTab(clusterCfg));

        string dir = CreateTempDir("cluster-cfg");
        try
        {
            var store = new OfloConfigStore(dir);
            var saved = store.Save(clusterCfg, projectCompatFiles: false);
            var reloaded = store.Load();
            Assert.Equal(OfloRole.Cluster, reloaded.Role);
            Assert.True(reloaded.Cluster.Enabled);
            Assert.Equal(ClusterTransportMode.EthernetDirect, reloaded.Cluster.TransportMode);

            // Commit 33cf0e6 guarantee: stale remote sync MUST NOT clobber newer local Cluster settings!
            var staleRemote = OfloConfig.Default with
            {
                ConfigVersion = Math.Max(0, saved.ConfigVersion - 1),
                UpdatedUtc = saved.UpdatedUtc.AddMinutes(-5),
                Cluster = ClusterConfigDto.Default with { TransportMode = ClusterTransportMode.MixedLan }
            };
            var merged = OfloConfigStore.MergeRemoteHostConfig(reloaded, staleRemote);
            Assert.Equal(ClusterTransportMode.EthernetDirect, merged.Cluster.TransportMode);
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }

    [Fact]
    public void FastestDrivePolicy_RanksNvmeFirst_AndSurfacesLowSpaceAdvisory()
    {
        var drives = new List<StorageDriveProfileDto>
        {
            new()
            {
                DriveRoot = @"E:\",
                VolumeLabel = "ARCHIVE-HDD",
                BusType = StorageBusType.Hdd,
                SeqReadMbps = 190,
                TotalBytes = 4_000L * 1024 * 1024 * 1024,
                FreeBytes = 2_000L * 1024 * 1024 * 1024
            },
            new()
            {
                DriveRoot = @"C:\",
                VolumeLabel = "NVME-GEN4",
                BusType = StorageBusType.Nvme,
                SeqReadMbps = 6900,
                TotalBytes = 1_000L * 1024 * 1024 * 1024,
                FreeBytes = 80L * 1024 * 1024 * 1024
            },
            new()
            {
                DriveRoot = @"D:\",
                VolumeLabel = "SATA-GAMES",
                BusType = StorageBusType.SataSsd,
                SeqReadMbps = 540,
                TotalBytes = 2_000L * 1024 * 1024 * 1024,
                FreeBytes = 500L * 1024 * 1024 * 1024
            }
        };

        // 55 GB model fits on fastest NVMe C:\ cleanly with zero advisory.
        var okSel = NetworkClusterSettingsPanel.EvaluateLocalFastestDrive(
            drives,
            FastestDrivePolicyDto.AutoPolicy,
            requiredBytes: 55L * 1024 * 1024 * 1024);
        Assert.Equal(@"C:\", okSel.SelectedDriveRoot);
        Assert.True(okSel.IsFastestDrive);
        Assert.Null(okSel.LowSpaceAdvisory);

        // 135 GB model exceeds fastest NVMe C:\ (80 GB free): MUST surface explicit advisory instead of silent HDD fallback!
        var lowSel = NetworkClusterSettingsPanel.EvaluateLocalFastestDrive(
            drives,
            FastestDrivePolicyDto.AutoPolicy,
            requiredBytes: 135L * 1024 * 1024 * 1024);
        Assert.Equal(@"C:\", lowSel.SelectedDriveRoot);
        Assert.NotNull(lowSel.LowSpaceAdvisory);
        Assert.Contains("Fastest drive", lowSel.LowSpaceAdvisory!);
        Assert.Contains(@"D:\", lowSel.LowSpaceAdvisory!);

        // Manual override to D:\ clears the advisory for 135 GB model.
        var manualSel = NetworkClusterSettingsPanel.EvaluateLocalFastestDrive(
            drives,
            FastestDrivePolicyDto.ManualPolicy(@"D:\"),
            requiredBytes: 135L * 1024 * 1024 * 1024);
        Assert.Equal(@"D:\", manualSel.SelectedDriveRoot);
        Assert.False(manualSel.IsFastestDrive);
        Assert.Null(manualSel.LowSpaceAdvisory);
    }

    [Fact]
    public void WifiBackboneConfirmationGuard_BlocksUnconfirmedWifi_AllowsWiredAndConfirmed()
    {
        var wifiPeer = new ClusterPeerDto
        {
            NodeId = "laptop-1",
            HostName = "RTX5070Ti-Laptop",
            LanIp = "192.168.1.44",
            LinkClass = ClusterLinkClass.Wifi,
            RttMsP50 = 11.4
        };
        var wiredPeer = new ClusterPeerDto
        {
            NodeId = "rig-2",
            HostName = "PRO4000-Box",
            LanIp = "192.168.1.22",
            LinkClass = ClusterLinkClass.WiredEthernet,
            RttMsP50 = 0.5
        };

        // 1. Declining Wi-Fi Backbone confirmation blocks promotion cleanly.
        bool prompted = false;
        var denied = NetworkClusterSettingsPanel.EvaluateWifiBackboneOverride(wifiPeer, "backbone", _ =>
        {
            prompted = true;
            return false;
        });
        Assert.True(prompted);
        Assert.False(denied.Allowed);
        Assert.False(denied.ManualWifiOverride);
        Assert.Contains("Elastic Helper", denied.AdvisoryMessage);

        // 2. Confirming Wi-Fi Backbone enables manualWifiOverride with mandatory advisory.
        var confirmed = NetworkClusterSettingsPanel.EvaluateWifiBackboneOverride(wifiPeer, "backbone", _ => true);
        Assert.True(confirmed.Allowed);
        Assert.True(confirmed.ManualWifiOverride);
        Assert.Contains("Wi-Fi Backbone override", confirmed.AdvisoryMessage);

        // 3. Keeping Wi-Fi as Elastic Helper requires zero confirmation.
        bool helperPrompted = false;
        var helper = NetworkClusterSettingsPanel.EvaluateWifiBackboneOverride(wifiPeer, "helper", _ =>
        {
            helperPrompted = true;
            return false;
        });
        Assert.False(helperPrompted);
        Assert.True(helper.Allowed);
        Assert.False(helper.ManualWifiOverride);

        // 4. Promoting Wired Ethernet peer to Backbone requires zero confirmation.
        bool wiredPrompted = false;
        var wired = NetworkClusterSettingsPanel.EvaluateWifiBackboneOverride(wiredPeer, "backbone", _ =>
        {
            wiredPrompted = true;
            return false;
        });
        Assert.False(wiredPrompted);
        Assert.True(wired.Allowed);
        Assert.False(wired.ManualWifiOverride);
    }

    [Fact]
    public async Task LanStatsServer_ClusterProxy_EnforcesAuthEthernetDirectAndBlocksTailscale()
    {
        string tempDir = CreateTempDir("cluster-proxy");
        TcpListener? mockDaemon = null;
        using var mockCts = new CancellationTokenSource();

        try
        {
            // Spin up a real loopback mock cluster-daemon (simulating :11438).
            mockDaemon = new TcpListener(IPAddress.Loopback, 0);
            mockDaemon.Start();
            int daemonPort = ((IPEndPoint)mockDaemon.LocalEndpoint).Port;

            var daemonTask = Task.Run(async () =>
            {
                while (!mockCts.IsCancellationRequested)
                {
                    TcpClient? cli = null;
                    try
                    {
                        cli = await mockDaemon.AcceptTcpClientAsync(mockCts.Token);
                    }
                    catch
                    {
                        break;
                    }
                    _ = Task.Run(async () =>
                    {
                        using (cli)
                        using (var ns = cli.GetStream())
                        {
                            var req = await LanStatsServer.ReadHttpRequestAsync(ns, mockCts.Token);
                            string payload = req.Path.StartsWith("/oflo/cluster/status", StringComparison.OrdinalIgnoreCase)
                                ? JsonSerializer.Serialize(new ClusterStatusSnapshot
                                {
                                    Active = true,
                                    DaemonOnline = true,
                                    ClusterEpoch = 3,
                                    TransportMode = ClusterTransportMode.EthernetDirect,
                                    ActiveNicName = "Ethernet",
                                    ActiveNicIp = "169.254.10.1",
                                    ActiveLinkSpeedMbps = 2500
                                })
                                : JsonSerializer.Serialize(new ClusterActionResponse
                                {
                                    Ok = true,
                                    Message = $"handled {req.Method} {req.Path}"
                                });
                            byte[] bodyBytes = Encoding.UTF8.GetBytes(payload);
                            string hdr = $"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {bodyBytes.Length}\r\nConnection: close\r\n\r\n";
                            await ns.WriteAsync(Encoding.ASCII.GetBytes(hdr));
                            await ns.WriteAsync(bodyBytes);
                        }
                    });
                }
            });

            var ofloStore = new OfloConfigStore(tempDir);
            string token = ofloStore.EnsureHostAuthToken();
            ofloStore.Save(OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                Cluster = ClusterConfigDto.Default with
                {
                    Enabled = true,
                    TransportMode = ClusterTransportMode.Auto
                }
            }, projectCompatFiles: false);

            var store = new TelemetryStore(tempDir);
            var pairing = new LanPairingManager(ofloStore);
            using var server = new LanStatsServer(
                store,
                port: 0,
                enableBackgroundServices: false,
                ofloConfigStore: ofloStore,
                pairingManager: pairing);
            server.ClusterDaemonBaseUrlOverride = $"http://127.0.0.1:{daemonPort}";

            IPAddress? simulatedPeer = IPAddress.Loopback;
            bool simulatedWiredNic = true;
            server.RemoteIpResolverOverride = _ => simulatedPeer;
            server.PhysicalWiredNicCheckOverride = _ => simulatedWiredNic;
            server.Start();
            await Task.Delay(120);
            int serverPort = server.BoundPort;
            Assert.True(serverPort > 0);

            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(5) };

            async Task<(HttpStatusCode Status, string Body)> CallProxyAsync(string path, string? bearer)
            {
                using var req = new HttpRequestMessage(HttpMethod.Get, $"http://127.0.0.1:{serverPort}{path}");
                if (!string.IsNullOrWhiteSpace(bearer))
                    req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", bearer);
                using var resp = await http.SendAsync(req);
                return (resp.StatusCode, await resp.Content.ReadAsStringAsync());
            }

            // 1. Loopback -> 200 OK proxied to mock :11438 daemon.
            simulatedPeer = IPAddress.Loopback;
            var (stLoop, bodyLoop) = await CallProxyAsync("/oflo/cluster/status", null);
            Assert.Equal(HttpStatusCode.OK, stLoop);
            Assert.Contains("\"clusterEpoch\":3", bodyLoop);
            Assert.Contains("\"activeNicIp\":\"169.254.10.1\"", bodyLoop);

            // 2. RFC1918 without Bearer -> 401 Unauthorized.
            simulatedPeer = IPAddress.Parse("192.168.1.42");
            var (stNoAuth, _) = await CallProxyAsync("/oflo/cluster/status", null);
            Assert.Equal(HttpStatusCode.Unauthorized, stNoAuth);

            // 3. RFC1918 with valid Bearer -> 200 OK proxied.
            var (stRfcOk, bodyRfcOk) = await CallProxyAsync("/oflo/cluster/status", token);
            Assert.Equal(HttpStatusCode.OK, stRfcOk);
            Assert.Contains("\"daemonOnline\":true", bodyRfcOk);

            // 4. Physical wired Ethernet Direct 169.254.12.34 with valid Bearer -> 200 OK.
            simulatedPeer = IPAddress.Parse("169.254.12.34");
            simulatedWiredNic = true;
            var (stDirectOk, _) = await CallProxyAsync("/oflo/cluster/status", token);
            Assert.Equal(HttpStatusCode.OK, stDirectOk);

            // 5. Non-wired 169.254.12.34 -> 403 Forbidden.
            simulatedWiredNic = false;
            var (stNonWired, _) = await CallProxyAsync("/oflo/cluster/status", token);
            Assert.Equal(HttpStatusCode.Forbidden, stNonWired);

            // 6. EthernetSwitch mode rejects 169.254.12.34 even on wired NIC -> 403 Forbidden.
            simulatedWiredNic = true;
            ofloStore.Save(ofloStore.Load() with
            {
                Cluster = ClusterConfigDto.Default with
                {
                    Enabled = true,
                    TransportMode = ClusterTransportMode.EthernetSwitch
                }
            }, projectCompatFiles: false);
            var (stSwitchReject, _) = await CallProxyAsync("/oflo/cluster/status", token);
            Assert.Equal(HttpStatusCode.Forbidden, stSwitchReject);

            // Restore Auto mode and verify Tailscale CGNAT (100.64.0.10) & Public IP (8.8.8.8) -> 403 ALWAYS!
            ofloStore.Save(ofloStore.Load() with
            {
                Cluster = ClusterConfigDto.Default with
                {
                    Enabled = true,
                    TransportMode = ClusterTransportMode.Auto
                }
            }, projectCompatFiles: false);

            simulatedPeer = IPAddress.Parse("100.64.0.10");
            var (stTailscale, _) = await CallProxyAsync("/oflo/cluster/status", token);
            Assert.Equal(HttpStatusCode.Forbidden, stTailscale);

            simulatedPeer = IPAddress.Parse("8.8.8.8");
            var (stPublic, _) = await CallProxyAsync("/oflo/cluster/status", token);
            Assert.Equal(HttpStatusCode.Forbidden, stPublic);

            // 7. Typed OfloControlClient cluster calls succeed over loopback proxy and block Tailscale locally!
            simulatedPeer = IPAddress.Loopback;
            using var ctrl = new OfloControlClient(ofloStore);
            var statusRes = await ctrl.GetClusterStatusAsync("127.0.0.1", serverPort, token);
            Assert.True(statusRes.Ok);
            Assert.Equal(3, statusRes.Data?.ClusterEpoch);

            var startRes = await ctrl.StartClusterAsync(hostIp: "127.0.0.1", monitorPort: serverPort, bearerToken: token);
            Assert.True(startRes.Ok);

            var tailscaleBlocked = await ctrl.GetClusterStatusAsync("100.64.10.5", serverPort, token);
            Assert.False(tailscaleBlocked.Ok);
            Assert.Equal(403, tailscaleBlocked.StatusCode);

            mockCts.Cancel();
            mockDaemon.Stop();
            await Task.WhenAny(daemonTask, Task.Delay(500));
        }
        finally
        {
            mockCts.Cancel();
            try { mockDaemon?.Stop(); } catch { }
            try { Directory.Delete(tempDir, true); } catch { }
        }
    }

    [Fact]
    public void LocalInferenceView_ClusterTelemetrySummaryFormatting()
    {
        var summary = LocalInferenceView.FormatClusterTelemetrySummary(new NetcodeTelemetryDto
        {
            Active = true,
            LiveTps = 138.4,
            PredictedTps = 142.0,
            EmaAcceptanceAlpha = 0.84,
            PrespecHitRate = 0.78,
            CurrentK = 5,
            Rollbacks = 14,
            ActiveBackboneNodes = 3,
            ActiveHelperNodes = 2
        });

        Assert.Contains("138.4", summary);
        Assert.Contains("142.0", summary);
        Assert.Contains("84%", summary);
        Assert.Contains("78%", summary);
        Assert.Contains("k*=5", summary);
        Assert.Contains("14 rollbacks", summary);
        Assert.Contains("3 Backbone / 2 Helpers", summary);
    }

    [Fact]
    public async Task ClusterWorker_ClaimPairOverDirectEthernet169254_PreservesClusterRole_AndBlocksTailscale()
    {
        string coordDir = CreateTempDir("cluster-coord");
        string workerDir = CreateTempDir("cluster-worker");
        try
        {
            var coordStore = new OfloConfigStore(coordDir);
            coordStore.EnsureHostAuthToken();
            coordStore.Save(OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                Cluster = ClusterConfigDto.Default with
                {
                    Enabled = true,
                    IsCoordinator = true,
                    TransportMode = ClusterTransportMode.Auto
                }
            }, projectCompatFiles: false);

            var coordTelemetry = new TelemetryStore(coordDir);
            var coordPairing = new LanPairingManager(coordStore);
            using var coordServer = new LanStatsServer(
                coordTelemetry,
                port: 0,
                enableBackgroundServices: false,
                ofloConfigStore: coordStore,
                pairingManager: coordPairing);

            IPAddress? simulatedPeer = IPAddress.Parse("169.254.12.34");
            bool simulatedWiredNic = true;
            coordServer.RemoteIpResolverOverride = _ => simulatedPeer;
            coordServer.PhysicalWiredNicCheckOverride = _ => simulatedWiredNic;
            coordServer.Start();
            await Task.Delay(120);
            int serverPort = coordServer.BoundPort;
            Assert.True(serverPort > 0);

            var pinResp = coordPairing.StartPairing(routerPort: 11434, monitorPort: serverPort);
            Assert.Equal(6, pinResp.Pin.Length);

            using var rawHttp = new HttpClient { Timeout = TimeSpan.FromSeconds(5) };

            // 1. Direct Ethernet wired 169.254.12.34 peer CAN reach /oflo/info.
            var infoOk = await rawHttp.GetAsync($"http://127.0.0.1:{serverPort}/oflo/info");
            Assert.Equal(HttpStatusCode.OK, infoOk.StatusCode);

            // 2. Non-wired 169.254.12.34 and Tailscale 100.64.10.5 are strictly blocked (403) on /oflo/info & /pair/claim.
            simulatedWiredNic = false;
            var infoNonWired = await rawHttp.GetAsync($"http://127.0.0.1:{serverPort}/oflo/info");
            Assert.Equal(HttpStatusCode.Forbidden, infoNonWired.StatusCode);

            simulatedPeer = IPAddress.Parse("100.64.10.5");
            simulatedWiredNic = true;
            var infoTailscale = await rawHttp.GetAsync($"http://127.0.0.1:{serverPort}/oflo/info");
            Assert.Equal(HttpStatusCode.Forbidden, infoTailscale.StatusCode);

            // 3. Direct Ethernet wired 169.254.12.34 peer CAN claim PIN over /pair/claim!
            simulatedPeer = IPAddress.Parse("169.254.12.34");
            simulatedWiredNic = true;
            var workerStore = new OfloConfigStore(workerDir);
            workerStore.Save(OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                Cluster = ClusterConfigDto.Default with
                {
                    Enabled = true,
                    IsCoordinator = false,
                    TransportMode = ClusterTransportMode.EthernetDirect
                }
            }, projectCompatFiles: false);

            // Use a redirecting HttpMessageHandler so OfloControlClient validates and requests "http://169.254.10.1:<port>/pair/claim"
            // while routing TCP locally to our live bound LanStatsServer!
            using var rerouteHttp = new HttpClient(new LoopbackRerouteHandler(serverPort))
            {
                Timeout = TimeSpan.FromSeconds(5)
            };
            using var workerClient = new OfloControlClient(workerStore, rerouteHttp);

            // Tailscale IP is rejected BEFORE any network call even with allowEthernetDirectLinkLocal: true.
            var tsRes = await workerClient.ClaimPairAsync(
                "100.64.10.5",
                pinResp.Pin,
                "ClusterWorker-1",
                serverPort,
                persistToStore: true,
                allowEthernetDirectLinkLocal: true,
                preserveClusterRole: true);
            Assert.False(tsRes.Ok);
            Assert.Equal(403, tsRes.StatusCode);

            // Direct Ethernet 169.254.10.1 claim succeeds AND preserves OfloRole.Cluster (IsCoordinator == false) + LanHost!
            var claimRes = await workerClient.ClaimPairAsync(
                "169.254.10.1",
                pinResp.Pin,
                "ClusterWorker-1",
                serverPort,
                persistToStore: true,
                allowEthernetDirectLinkLocal: true,
                preserveClusterRole: true);
            Assert.True(claimRes.Ok, claimRes.Error);
            Assert.Equal(200, claimRes.StatusCode);

            var persisted = workerStore.Load();
            Assert.Equal(OfloRole.Cluster, persisted.Role);
            Assert.True(persisted.Cluster.Enabled);
            Assert.False(persisted.Cluster.IsCoordinator);
            Assert.True(SettingsSheet.ShouldShowClusterTab(persisted));
            Assert.NotNull(persisted.LanHost);
            Assert.Equal("169.254.10.1", persisted.LanHost!.Ip);
            Assert.False(string.IsNullOrWhiteSpace(workerStore.LoadSecrets().PairedHostToken));
        }
        finally
        {
            try { Directory.Delete(coordDir, true); } catch { }
            try { Directory.Delete(workerDir, true); } catch { }
        }
    }

    [Fact]
    public void SettingsSheet_ShouldShowServerTab_MatchesVariableRoleRule()
    {
        var standalone = OfloConfig.Default with { Role = OfloRole.Standalone };
        var gpuServer = OfloConfig.Default with { Role = OfloRole.Host };
        var clusterServer = OfloConfig.Default with
        {
            Role = OfloRole.Cluster,
            Cluster = ClusterConfigDto.Default with { Enabled = true, NodeMode = ClusterMachineRole.Server }
        };
        var clusterHostContribOn = OfloConfig.Default with
        {
            Role = OfloRole.Cluster,
            Cluster = ClusterConfigDto.Default with { Enabled = true, NodeMode = ClusterMachineRole.Host, ContributeHostHardware = true }
        };
        var clusterHostContribOff = OfloConfig.Default with
        {
            Role = OfloRole.Cluster,
            Cluster = ClusterConfigDto.Default with { Enabled = true, NodeMode = ClusterMachineRole.Host, ContributeHostHardware = false }
        };
        var clientUnpaired = OfloConfig.Default with { Role = OfloRole.Client, LanHost = null };
        var clientPaired = OfloConfig.Default with
        {
            Role = OfloRole.Client,
            LanHost = new LanHostBinding("192.168.1.50", "ServerPC", 11434, 11435, DateTimeOffset.UtcNow)
        };

        Assert.True(SettingsSheet.ShouldShowServerTab(standalone));
        Assert.True(SettingsSheet.ShouldShowServerTab(gpuServer));
        Assert.True(SettingsSheet.ShouldShowServerTab(clusterServer));
        Assert.False(SettingsSheet.ShouldShowServerTab(clusterHostContribOn)); // unpaired ClusterWorker
        Assert.False(SettingsSheet.ShouldShowServerTab(clusterHostContribOff)); // unpaired ClusterWorker
        Assert.True(SettingsSheet.ShouldShowServerTab(clusterHostContribOn with { LanHost = clientPaired.LanHost })); // paired ClusterWorker
        Assert.False(SettingsSheet.ShouldShowServerTab(clientUnpaired));
        Assert.False(SettingsSheet.ShouldShowServerTab(clientPaired));
    }

    [Fact]
    public void WorkflowClusterGpuCards_FallbackToContributingNodes_AndLiveLlamaTpsTracksMetrics()
    {
        var fallbackNodes = new List<ContributingGpuNodeDto>
        {
            new() { NodeId = "srv", MachineName = "SERVERPC", Role = "server", GpuName = "RTX PRO 4000 Blackwell", VramTotalMb = 24576, VramUsedMb = 18000, UtilPct = 70, Online = true },
            new() { NodeId = "host", MachineName = "DESKTOP-HOST", Role = "host", GpuName = "RTX 5080", VramTotalMb = 16384, VramUsedMb = 10000, UtilPct = 55, Online = true }
        };
        var cards = WorkflowClusterGpuCard.BuildFromClusterStatus(
            status: null,
            fallbackContributingNodes: fallbackNodes);
        Assert.Equal(2, cards.Count);
        Assert.Contains(cards, c => c.ComputerName == "SERVERPC");
        Assert.Contains(cards, c => c.ComputerName == "DESKTOP-HOST");

        // Unified prompt control embedded in QuickTestSettingsPanel uses high-contrast white background with dark text
        string repoRoot = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", ".."));
        string qtXaml = File.ReadAllText(Path.Combine(repoRoot, "local-aide", "monitor", "Views", "Settings", "QuickTestSettingsPanel.xaml"));
        string unifiedXaml = File.ReadAllText(Path.Combine(repoRoot, "local-aide", "monitor", "Controls", "UnifiedPromptControl.xaml"));
        Assert.Contains("UnifiedPromptControl", qtXaml, StringComparison.Ordinal);
        Assert.Contains("Background=\"#FFFFFF\"", unifiedXaml, StringComparison.Ordinal);
        Assert.Contains("Foreground=\"#111827\"", unifiedXaml, StringComparison.Ordinal);

        // Live llama-server /metrics tok/s populates CurrentTps, PeakTps, TpsHistory, and ActiveSlots
        string tmp = CreateTempDir("live-tps");
        try
        {
            var store = new TelemetryStore(tmp, new ModelPricingService(tmp));
            store.RecordExternalLiveTps(24.6, activeRequests: 1);
            var gpu = new GpuInfo { Available = true, Name = "RTX 5080", VramTotalMb = 16384, VramUsedMb = 8192, UtilizationPct = 80 };
            store.SampleTick(gpu);
            var snap = store.BuildSnapshot("local", "HOST", true, gpu, new List<OllamaModelInfo>());
            Assert.Equal(24.6, snap.CurrentTps);
            Assert.Equal(24.6, snap.PeakTps);
            Assert.Equal(1, snap.ActiveSlots);
            Assert.Contains(24.6, snap.TpsHistory);
        }
        finally
        {
            try { if (Directory.Exists(tmp)) Directory.Delete(tmp, recursive: true); } catch { }
        }
    }

    [Fact]
    public void ClusterMachineRole_ContributeHostHardware_AndNetworkLinkMode_PersistAndSyncCleanly()
    {
        // Bidirectional sync between NodeMode <-> IsCoordinator and NetworkLinkMode <-> TransportMode
        var hostCfg = ClusterConfigDto.Default with
        {
            Enabled = true,
            NodeMode = ClusterMachineRole.Host,
            ContributeHostHardware = false,
            NetworkLinkMode = ClusterNetworkLinkMode.Ethernet
        };
        Assert.Equal(ClusterMachineRole.Host, hostCfg.NodeMode);
        Assert.False(hostCfg.IsCoordinator);
        Assert.False(hostCfg.ContributeHostHardware);
        Assert.Equal(ClusterNetworkLinkMode.Ethernet, hostCfg.NetworkLinkMode);
        Assert.Equal(ClusterTransportMode.EthernetDirect, hostCfg.TransportMode);

        // Preserve fine-grained EthernetSwitch when NetworkLinkMode is set to Ethernet
        var switchCfg = ClusterConfigDto.Default with
        {
            TransportMode = ClusterTransportMode.EthernetSwitch
        };
        Assert.Equal(ClusterNetworkLinkMode.Ethernet, switchCfg.NetworkLinkMode);
        var switchReaffirmed = switchCfg with { NetworkLinkMode = ClusterNetworkLinkMode.Ethernet };
        Assert.Equal(ClusterTransportMode.EthernetSwitch, switchReaffirmed.TransportMode);

        // Switching Ethernet -> Lan maps cleanly to Auto while MixedLan stays MixedLan
        var backToLan = switchCfg with { NetworkLinkMode = ClusterNetworkLinkMode.Lan };
        Assert.Equal(ClusterNetworkLinkMode.Lan, backToLan.NetworkLinkMode);
        Assert.Equal(ClusterTransportMode.Auto, backToLan.TransportMode);

        var mixedLan = ClusterConfigDto.Default with { TransportMode = ClusterTransportMode.MixedLan };
        Assert.Equal(ClusterNetworkLinkMode.Lan, mixedLan.NetworkLinkMode);
        Assert.Equal(ClusterTransportMode.MixedLan, (mixedLan with { NetworkLinkMode = ClusterNetworkLinkMode.Lan }).TransportMode);

        // Exact camelCase JSON parity with Rust oflo-core::cluster::models
        string json = JsonSerializer.Serialize(hostCfg);
        Assert.Contains("\"nodeMode\":\"host\"", json);
        Assert.Contains("\"isCoordinator\":false", json);
        Assert.Contains("\"contributeHostHardware\":false", json);
        Assert.Contains("\"networkLinkMode\":\"ethernet\"", json);
        Assert.Contains("\"transportMode\":\"ethernetDirect\"", json);

        // ClusterPeerOverrideDto optional contributeHostHardware round-trip parity
        var peerOv = new ClusterPeerOverrideDto
        {
            NodeId = "host-1",
            LanIp = "192.168.1.25",
            PreferredRole = "helper",
            ManualWifiOverride = false,
            ContributeHostHardware = false
        };
        string ovJson = JsonSerializer.Serialize(peerOv);
        Assert.Contains("\"contributeHostHardware\":false", ovJson);
        Assert.Equal(peerOv, JsonSerializer.Deserialize<ClusterPeerOverrideDto>(ovJson));
        var peerOvNull = new ClusterPeerOverrideDto { NodeId = "n2", LanIp = "192.168.1.26" };
        Assert.DoesNotContain("contributeHostHardware", JsonSerializer.Serialize(peerOvNull));

        // Round-trip through OfloConfigStore persistence + stale remote merge protection
        string dir = CreateTempDir("cluster-role-persist");
        try
        {
            var store = new OfloConfigStore(dir);
            var saved = store.Save(OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                Cluster = hostCfg
            }, projectCompatFiles: false);

            var reloaded = store.Load();
            Assert.Equal(ClusterMachineRole.Host, reloaded.Cluster.NodeMode);
            Assert.False(reloaded.Cluster.IsCoordinator);
            Assert.False(reloaded.Cluster.ContributeHostHardware);
            Assert.Equal(ClusterNetworkLinkMode.Ethernet, reloaded.Cluster.NetworkLinkMode);
            Assert.Equal(ClusterTransportMode.EthernetDirect, reloaded.Cluster.TransportMode);

            var staleRemote = OfloConfig.Default with
            {
                ConfigVersion = Math.Max(0, saved.ConfigVersion - 1),
                UpdatedUtc = saved.UpdatedUtc.AddMinutes(-3),
                Cluster = ClusterConfigDto.Default with
                {
                    NodeMode = ClusterMachineRole.Server,
                    ContributeHostHardware = true,
                    NetworkLinkMode = ClusterNetworkLinkMode.Lan
                }
            };
            var merged = OfloConfigStore.MergeRemoteHostConfig(reloaded, staleRemote);
            Assert.Equal(ClusterMachineRole.Host, merged.Cluster.NodeMode);
            Assert.False(merged.Cluster.ContributeHostHardware);
            Assert.Equal(ClusterNetworkLinkMode.Ethernet, merged.Cluster.NetworkLinkMode);
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }

    [Fact]
    public void ClusterTrainingConfigDto_CamelCaseParity_AndHostContributionFiltering()
    {
        var trainCfg = new ClusterTrainingConfigDto
        {
            Enabled = true,
            SyncStrategy = ClusterTrainSyncStrategy.DiLoCo,
            SyncEverySteps = 8,
            OuterLr = 0.7,
            OuterMomentum = 0.9,
            IncludeContributingHost = true
        };
        string json = JsonSerializer.Serialize(trainCfg);
        Assert.Contains("\"enabled\":true", json);
        Assert.Contains("\"syncStrategy\":\"diLoCo\"", json);
        Assert.Contains("\"syncEverySteps\":8", json);
        Assert.Contains("\"outerLr\":0.7", json);
        Assert.Contains("\"outerMomentum\":0.9", json);
        Assert.Contains("\"includeContributingHost\":true", json);

        var ddpJson = JsonSerializer.Serialize(trainCfg with { SyncStrategy = ClusterTrainSyncStrategy.SyncDdpGloo });
        Assert.Contains("\"syncStrategy\":\"syncDdpGloo\"", ddpJson);
        var ddpBack = JsonSerializer.Deserialize<ClusterTrainingConfigDto>(ddpJson);
        Assert.Equal(ClusterTrainSyncStrategy.SyncDdpGloo, ddpBack!.SyncStrategy);

        var livePeers = new List<ClusterPeerDto>
        {
            new()
            {
                NodeId = "server-main",
                HostName = "MainServerPC",
                LanIp = "192.168.1.10",
                IsCoordinator = true,
                NodeMode = "server",
                ContributeHostHardware = true,
                VramTotalMb = 16384,
                Gpus = new List<GpuDeviceSpecDto> { new() { Name = "RTX 5080", VramTotalMb = 16384, ComputeTflopsFp16 = 112 } },
                LinkClass = ClusterLinkClass.WiredEthernet
            },
            new()
            {
                NodeId = "host-workstation",
                HostName = "WorkstationHost",
                LanIp = "192.168.1.20",
                IsCoordinator = false,
                NodeMode = "host",
                ContributeHostHardware = true,
                VramTotalMb = 16384,
                Gpus = new List<GpuDeviceSpecDto> { new() { Name = "RTX 4080", VramTotalMb = 16384, ComputeTflopsFp16 = 97 } },
                LinkClass = ClusterLinkClass.WiredEthernet
            },
            new()
            {
                NodeId = "oflonode-1",
                HostName = "OfloNode-Rig",
                LanIp = "192.168.1.30",
                IsCoordinator = false,
                NodeMode = "node",
                ContributeHostHardware = true,
                VramTotalMb = 24576,
                Gpus = new List<GpuDeviceSpecDto> { new() { Name = "RTX 3090", VramTotalMb = 24576, ComputeTflopsFp16 = 71 } },
                LinkClass = ClusterLinkClass.WiredEthernet
            }
        };

        // Case 1: Host contributes hardware -> ALL 3 GPUs included, shards sum to ~100%.
        var cfgContribOn = OfloConfig.Default with
        {
            Role = OfloRole.Cluster,
            MachineName = "WorkstationHost",
            Cluster = ClusterConfigDto.Default with
            {
                Enabled = true,
                NodeMode = ClusterMachineRole.Host,
                ContributeHostHardware = true,
                Training = trainCfg
            }
        };
        var poolOn = ClusterTrainingParticipantPlanner.EvaluateParticipants(cfgContribOn, "RTX 4080", 16384, livePeers);
        Assert.Equal(3, poolOn.IncludedParticipants.Count);
        Assert.Empty(poolOn.ExcludedParticipants);
        Assert.Equal(16384 + 16384 + 24576, poolOn.CombinedVramMb);

        // Case 2: Host toggles ContributeHostHardware == false -> Host STRICTLY excluded, Server + OfloNode remain!
        var cfgContribOff = cfgContribOn with
        {
            Cluster = cfgContribOn.Cluster with { ContributeHostHardware = false }
        };
        var poolOff = ClusterTrainingParticipantPlanner.EvaluateParticipants(cfgContribOff, "RTX 4080", 16384, livePeers);
        Assert.Equal(2, poolOff.IncludedParticipants.Count);
        Assert.Single(poolOff.ExcludedParticipants);
        Assert.Equal("WorkstationHost", poolOff.ExcludedParticipants[0].HostName);
        Assert.Contains("Cluster Settings", poolOff.ExcludedParticipants[0].ExcludeReason ?? "");
        Assert.Equal(16384 + 24576, poolOff.CombinedVramMb);
        Assert.DoesNotContain(poolOff.IncludedParticipants, p => p.HostName == "WorkstationHost");

        // Verify LanStatsServer training script CLI arguments omit excluded Host and pass all cluster flags cleanly
        string args = LanStatsServer.BuildTrainingScriptArguments(
            @"C:\oflo\training\run-training.ps1",
            @"C:\oflo\training",
            enableContinuous: true,
            cfgContribOff with { Cluster = cfgContribOff.Cluster with { NetworkLinkMode = ClusterNetworkLinkMode.Ethernet } },
            poolOff.IncludedParticipants);
        Assert.Contains("-ClusterMode", args);
        Assert.Contains("-ClusterRole \"worker\"", args);
        Assert.Contains("-SyncStrategy \"DiLoCo\"", args);
        Assert.Contains("-SyncEverySteps 8", args);
        Assert.Contains("-ClusterNetworkMode \"Ethernet\"", args);
        Assert.Contains("-ClusterNodesJson", args);
        Assert.Contains("MainServerPC", args);
        Assert.Contains("OfloNode-Rig", args);
        Assert.Contains("wiredEthernet", args);
        Assert.DoesNotContain("WorkstationHost", args);

        string activeJson = ClusterTrainingParticipantPlanner.SerializeActiveParticipantsJson(poolOff.IncludedParticipants);
        Assert.Contains("\"linkClass\":\"wiredEthernet\"", activeJson);

        // Verify LocalTrainingView pool summary formats active GPUs, strategy, round & excluded Host cleanly
        string summaryOff = LocalTrainingView.FormatClusterTrainingPoolSummary(
            cfgContribOff,
            new TrainingStatus { ClusterTrainingActive = true, SyncStrategy = "DiLoCo", ClusterSyncRound = 4 },
            poolOff.AllParticipants);
        Assert.Contains("2 GPU(s)", summaryOff);
        Assert.Contains("MainServerPC", summaryOff);
        Assert.Contains("Host excluded", summaryOff);
        Assert.Contains("DiLoCo (Round 4)", summaryOff);

        // Non-cluster config omits -ClusterMode cleanly
        string nonClusterArgs = LanStatsServer.BuildTrainingScriptArguments(
            @"C:\oflo\training\run-training.ps1",
            @"C:\oflo\training",
            enableContinuous: true,
            OfloConfig.Default);
        Assert.DoesNotContain("-ClusterMode", nonClusterArgs);
    }

    [Fact]
    public async Task OfloControlClient_ClusterTrainingEndpoints_ProxyCleanly()
    {
        string tempDir = CreateTempDir("cluster-train-proxy");
        TcpListener? mockDaemon = null;
        using var mockCts = new CancellationTokenSource();
        try
        {
            mockDaemon = new TcpListener(IPAddress.Loopback, 0);
            mockDaemon.Start();
            int daemonPort = ((IPEndPoint)mockDaemon.LocalEndpoint).Port;

            var daemonTask = Task.Run(async () =>
            {
                while (!mockCts.IsCancellationRequested)
                {
                    TcpClient? cli = null;
                    try { cli = await mockDaemon.AcceptTcpClientAsync(mockCts.Token); }
                    catch { break; }
                    _ = Task.Run(async () =>
                    {
                        using (cli)
                        using (var ns = cli.GetStream())
                        {
                            var req = await LanStatsServer.ReadHttpRequestAsync(ns, mockCts.Token);
                            string payload = req.Path switch
                            {
                                "/oflo/cluster/train/status" => JsonSerializer.Serialize(new ClusterTrainingStatusSnapshot
                                {
                                    Active = true,
                                    BaseModel = "qwen3:8b",
                                    Method = "sft",
                                    SyncStrategy = ClusterTrainSyncStrategy.DiLoCo,
                                    CurrentRound = 3,
                                    TotalRounds = 10,
                                    SyncEverySteps = 8,
                                    CombinedVramMb = 32768
                                }),
                                "/oflo/cluster/train/plan" => JsonSerializer.Serialize(new ClusterTrainingPlanResponse
                                {
                                    PlanId = "plan-1",
                                    BaseModel = "qwen3:8b",
                                    Method = "sft",
                                    SyncStrategy = ClusterTrainSyncStrategy.DiLoCo,
                                    SyncEverySteps = 8,
                                    ActiveGpuCount = 2,
                                    CombinedVramMb = 32768
                                }),
                                _ => JsonSerializer.Serialize(new ClusterTrainingActionResponse
                                {
                                    Ok = true,
                                    Message = $"handled {req.Method} {req.Path}"
                                })
                            };
                            byte[] bodyBytes = Encoding.UTF8.GetBytes(payload);
                            string hdr = $"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {bodyBytes.Length}\r\nConnection: close\r\n\r\n";
                            await ns.WriteAsync(Encoding.ASCII.GetBytes(hdr));
                            await ns.WriteAsync(bodyBytes);
                        }
                    });
                }
            });

            var ofloStore = new OfloConfigStore(tempDir);
            string token = ofloStore.EnsureHostAuthToken();
            var telemetry = new TelemetryStore(tempDir);
            using var server = new LanStatsServer(
                telemetry,
                port: 0,
                enableBackgroundServices: false,
                ofloConfigStore: ofloStore,
                pairingManager: new LanPairingManager(ofloStore));
            server.ClusterDaemonBaseUrlOverride = $"http://127.0.0.1:{daemonPort}";
            server.Start();
            await Task.Delay(120);
            int serverPort = server.BoundPort;

            using var client = new OfloControlClient(ofloStore);
            var stRes = await client.GetClusterTrainingStatusAsync("127.0.0.1", serverPort, token);
            Assert.True(stRes.Ok, stRes.Error);
            Assert.True(stRes.Data!.Active);
            Assert.Equal(3, stRes.Data.CurrentRound);
            Assert.Equal(ClusterTrainSyncStrategy.DiLoCo, stRes.Data.SyncStrategy);

            var planRes = await client.ComputeClusterTrainingPlanAsync(
                new ClusterTrainingPlanRequest { BaseModel = "qwen3:8b", SyncStrategy = ClusterTrainSyncStrategy.DiLoCo, SyncEverySteps = 8 },
                "127.0.0.1", serverPort, token);
            Assert.True(planRes.Ok, planRes.Error);
            Assert.Equal(32768, planRes.Data!.CombinedVramMb);

            var startRes = await client.StartClusterTrainingAsync(
                new ClusterTrainingPlanRequest { BaseModel = "qwen3:8b" },
                "127.0.0.1", serverPort, token);
            Assert.True(startRes.Ok, startRes.Error);
            Assert.Contains("/oflo/cluster/train/start", startRes.Data!.Message);

            var stopRes = await client.StopClusterTrainingAsync("127.0.0.1", serverPort, token);
            Assert.True(stopRes.Ok, stopRes.Error);
            Assert.Contains("/oflo/cluster/train/stop", stopRes.Data!.Message);

            mockCts.Cancel();
            mockDaemon.Stop();
            await Task.WhenAny(daemonTask, Task.Delay(500));
        }
        finally
        {
            mockCts.Cancel();
            try { mockDaemon?.Stop(); } catch { }
            try { Directory.Delete(tempDir, true); } catch { }
        }
    }

    [Fact]
    public void SettingsSheet_ShouldShowClusterTab_StrictlyRequiresClusterRole_AndClearsEnabledOnRoleLeave()
    {
        var clusterEnabledTrue = ClusterConfigDto.Default with { Enabled = true };

        // Strictly FALSE for Standalone, Host, and Client EVEN IF stale Cluster.Enabled == true!
        Assert.False(SettingsSheet.ShouldShowClusterTab(OfloConfig.Default with { Role = OfloRole.Standalone, Cluster = clusterEnabledTrue }));
        Assert.False(SettingsSheet.ShouldShowClusterTab(OfloConfig.Default with { Role = OfloRole.Host, Cluster = clusterEnabledTrue }));
        Assert.False(SettingsSheet.ShouldShowClusterTab(OfloConfig.Default with { Role = OfloRole.Client, Cluster = clusterEnabledTrue }));

        // Strictly TRUE ONLY when Role == OfloRole.Cluster (both Server and Host)
        var clusterServer = OfloConfig.Default with
        {
            Role = OfloRole.Cluster,
            Cluster = ClusterConfigDto.Default with { Enabled = true, NodeMode = ClusterMachineRole.Server }
        };
        var clusterHost = OfloConfig.Default with
        {
            Role = OfloRole.Cluster,
            Cluster = ClusterConfigDto.Default with { Enabled = true, NodeMode = ClusterMachineRole.Host, ContributeHostHardware = false }
        };
        Assert.True(SettingsSheet.ShouldShowClusterTab(clusterServer));
        Assert.True(SettingsSheet.ShouldShowClusterTab(clusterHost));

        // Persisting a switch away from OfloRole.Cluster clears Cluster.Enabled = false automatically
        string dir = CreateTempDir("cluster-tab-clear");
        try
        {
            var store = new OfloConfigStore(dir);
            store.Save(clusterHost, projectCompatFiles: false);
            Assert.True(store.Load().Cluster.Enabled);

            var switched = store.Save(store.Load() with { Role = OfloRole.Standalone }, projectCompatFiles: false);
            Assert.Equal(OfloRole.Standalone, switched.Role);
            Assert.False(switched.Cluster.Enabled);
            Assert.False(SettingsSheet.ShouldShowClusterTab(switched));
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }

    [Fact]
    public void ClusterHost_ResolveEngineTargetMode_AndServerDictatesModel_NeverFallsBackToLocalEngine()
    {
        // Cluster Server -> LocalEngine
        var clusterServer = OfloConfig.Default with
        {
            Role = OfloRole.Cluster,
            Cluster = ClusterConfigDto.Default with { Enabled = true, NodeMode = ClusterMachineRole.Server }
        };
        Assert.True(OfloConfigStore.IsClusterServer(clusterServer));
        Assert.False(OfloConfigStore.IsClusterConsumerHost(clusterServer));
        Assert.False(OfloConfigStore.UsesRemoteServerEngine(clusterServer));
        Assert.Equal(EngineTargetMode.LocalEngine, OfloConfigStore.ResolveEngineTargetMode(clusterServer));

        // Cluster Host UNPAIRED -> ClientUnpaired (NEVER LocalEngine!)
        var unpairedHost = OfloConfig.Default with
        {
            Role = OfloRole.Cluster,
            LanHost = null,
            Cluster = ClusterConfigDto.Default with { Enabled = true, NodeMode = ClusterMachineRole.Host, ContributeHostHardware = true }
        };
        Assert.True(OfloConfigStore.IsClusterConsumerHost(unpairedHost));
        Assert.True(OfloConfigStore.UsesRemoteServerEngine(unpairedHost));
        Assert.Equal(EngineTargetMode.ClientUnpaired, OfloConfigStore.ResolveEngineTargetMode(unpairedHost));

        // Cluster Host paired RFC1918 -> ClientPaired
        var pairedRfc1918 = unpairedHost with
        {
            LanHost = new LanHostBinding("192.168.1.50", "MainServerPC", 11434, 11435, DateTimeOffset.UtcNow)
        };
        Assert.Equal(EngineTargetMode.ClientPaired, OfloConfigStore.ResolveEngineTargetMode(pairedRfc1918));

        // Cluster Host paired wired Direct Ethernet 169.254.x.x -> ClientPaired under Auto & EthernetDirect
        var pairedDirect = unpairedHost with
        {
            LanHost = new LanHostBinding("169.254.10.1", "MainServerPC", 11434, 11435, DateTimeOffset.UtcNow),
            Cluster = unpairedHost.Cluster with { TransportMode = ClusterTransportMode.EthernetDirect }
        };
        Assert.Equal(EngineTargetMode.ClientPaired, OfloConfigStore.ResolveEngineTargetMode(pairedDirect));
        Assert.Equal(EngineTargetMode.ClientPaired, OfloConfigStore.ResolveEngineTargetMode(pairedDirect with
        {
            Cluster = pairedDirect.Cluster with { TransportMode = ClusterTransportMode.Auto }
        }));

        // EthernetSwitch disables 169.254 link-local -> ClientUnpaired (still NEVER LocalEngine!)
        Assert.Equal(EngineTargetMode.ClientUnpaired, OfloConfigStore.ResolveEngineTargetMode(pairedDirect with
        {
            Cluster = pairedDirect.Cluster with { TransportMode = ClusterTransportMode.EthernetSwitch }
        }));

        // Tailscale CGNAT 100.64.x.x -> ClientUnpaired (NEVER LocalEngine!)
        Assert.Equal(EngineTargetMode.ClientUnpaired, OfloConfigStore.ResolveEngineTargetMode(unpairedHost with
        {
            LanHost = new LanHostBinding("100.64.10.5", "TailscaleBox", 11434, 11435, DateTimeOffset.UtcNow)
        }));

        // MergeRemoteHostConfig: Main Server PC ALWAYS dictates ActiveModel even when local Host ConfigVersion is higher,
        // while strictly preserving Host's Role, LanHost, Cluster role/contribute/link settings, and local ServerMode!
        var localHostCfg = pairedDirect with
        {
            ConfigVersion = 42,
            UpdatedUtc = DateTimeOffset.UtcNow,
            ActiveModel = ActiveModelSelection.Empty with { Tag = "stale-local-host-model:7b" },
            ServerMode = ServerModeConfig.Default with { Level = "Aggressive" },
            Cluster = pairedDirect.Cluster with
            {
                Enabled = true,
                NodeMode = ClusterMachineRole.Host,
                ContributeHostHardware = false,
                TransportMode = ClusterTransportMode.EthernetDirect
            }
        };
        var remoteServerCfg = OfloConfig.Default with
        {
            ConfigVersion = 5,
            UpdatedUtc = DateTimeOffset.UtcNow.AddMinutes(-10),
            Role = OfloRole.Cluster,
            ActiveModel = ActiveModelSelection.Empty with { Tag = "qwen2.5-coder:32b", Quant = "Q4_K_M" },
            Slots = SlotConfig.DefaultAuto with { ResolvedCount = 4 },
            ServerMode = ServerModeConfig.Default with { Level = "Low" },
            Cluster = ClusterConfigDto.Default with
            {
                Enabled = true,
                NodeMode = ClusterMachineRole.Server,
                ContributeHostHardware = true,
                TransportMode = ClusterTransportMode.MixedLan
            }
        };

        var merged = OfloConfigStore.MergeRemoteHostConfig(localHostCfg, remoteServerCfg);
        Assert.Equal("qwen2.5-coder:32b", merged.ActiveModel.Tag);
        Assert.Equal(OfloRole.Cluster, merged.Role);
        Assert.Equal("169.254.10.1", merged.LanHost!.Ip);
        Assert.Equal(ClusterMachineRole.Host, merged.Cluster.NodeMode);
        Assert.False(merged.Cluster.IsCoordinator);
        Assert.False(merged.Cluster.ContributeHostHardware);
        Assert.Equal(ClusterTransportMode.EthernetDirect, merged.Cluster.TransportMode);
        Assert.Equal("aggressive", merged.ServerMode.Level);
        Assert.Equal(ServerModeLevel.Aggressive, merged.ServerMode.ParsedLevel);
    }

    [Fact]
    public async Task StatsPoller_AndLanStatsServer_ContributingOnlyGpuMetrics_ExcludeOptedOutHost_AndPoolWhenEnabled()
    {
        string serverDir = CreateTempDir("srv-contrib");
        string hostDir = CreateTempDir("host-contrib");
        try
        {
            // 1. Live Cluster Main Server PC (RTX 5080 16GB) + dedicated OfloNode PC (RTX 3090 24GB)
            var srvConfigStore = new OfloConfigStore(serverDir);
            string authToken = srvConfigStore.EnsureHostAuthToken();
            srvConfigStore.Save(OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                MachineName = "MainServerPC",
                Cluster = ClusterConfigDto.Default with
                {
                    Enabled = true,
                    NodeMode = ClusterMachineRole.Server,
                    TransportMode = ClusterTransportMode.Auto
                }
            }, projectCompatFiles: false);

            var srvTelemetry = new TelemetryStore(serverDir);
            using var server = new LanStatsServer(
                srvTelemetry,
                port: 0,
                enableBackgroundServices: false,
                ofloConfigStore: srvConfigStore,
                pairingManager: new LanPairingManager(srvConfigStore));
            server.LocalGpuForTesting = new GpuInfo
            {
                Available = true,
                Name = "RTX 5080",
                VramTotalMb = 16384,
                VramUsedMb = 4096,
                UtilizationPct = 25,
                TempC = 54
            };
            bool includeHostLease = false;
            server.ClusterStatusProviderOverride = () =>
            {
                var leases = new List<ClusterLeaseRecordDto>
                {
                    new()
                    {
                        NodeId = "oflonode-rig1",
                        LeaseId = "lease-rig1",
                        LeaseState = ClusterLeaseState.Active,
                        Capability = new ClusterNodeCapabilityDto
                        {
                            NodeId = "oflonode-rig1",
                            HostName = "OfloNode-Rig",
                            Role = "node",
                            ContributeHardware = true,
                            Online = true,
                            GpuName = "RTX 3090",
                            VramTotalMb = 24576,
                            VramFreeMb = 20480,
                            PreferredIp = "192.168.1.30"
                        }
                    }
                };
                if (includeHostLease)
                {
                    leases.Add(new ClusterLeaseRecordDto
                    {
                        NodeId = "host-workstation",
                        LeaseId = "lease-host1",
                        LeaseState = ClusterLeaseState.Active,
                        Capability = new ClusterNodeCapabilityDto
                        {
                            NodeId = "host-workstation",
                            HostName = "WorkstationHost",
                            Role = "host",
                            ContributeHardware = true,
                            Online = true,
                            GpuName = "HostLocal-RTX5070Ti",
                            VramTotalMb = 12288,
                            VramFreeMb = 10240,
                            GpuUtilPct = 40,
                            PreferredIp = "192.168.1.25"
                        }
                    });
                }
                return new ClusterStatusSnapshot
                {
                    Active = true,
                    IsCoordinator = true,
                    Leases = leases
                };
            };

            IPAddress? simulatedPeer = IPAddress.Parse("192.168.1.25");
            bool simulatedWiredNic = true;
            server.RemoteIpResolverOverride = _ => simulatedPeer;
            server.PhysicalWiredNicCheckOverride = _ => simulatedWiredNic;
            server.Start();
            await Task.Delay(120);
            int serverPort = server.BoundPort;
            Assert.True(serverPort > 0);

            // Verify auth + LAN boundary on POST /oflo/cluster/peers/contribute
            using var rawHttp = new HttpClient { Timeout = TimeSpan.FromSeconds(5) };
            string probePayload = JsonSerializer.Serialize(new HostContributionReportDto
            {
                NodeId = "host-workstation",
                MachineName = "WorkstationHost",
                LanIp = "192.168.1.25",
                ContributeHostHardware = true,
                GpuName = "HostLocal-RTX5070Ti",
                VramTotalMb = 12288,
                VramUsedMb = 2048,
                RamTotalMb = 65536,
                UtilPct = 40
            });

            // 401 without Bearer
            using (var unauthResp = await rawHttp.PostAsync(
                $"http://127.0.0.1:{serverPort}/oflo/cluster/peers/contribute",
                new StringContent(probePayload, Encoding.UTF8, "application/json")))
            {
                Assert.Equal(HttpStatusCode.Unauthorized, unauthResp.StatusCode);
            }

            // 403 from Tailscale 100.64.0.10 even with valid Bearer
            simulatedPeer = IPAddress.Parse("100.64.0.10");
            using (var tsReq = new HttpRequestMessage(HttpMethod.Post, $"http://127.0.0.1:{serverPort}/oflo/cluster/peers/contribute"))
            {
                tsReq.Headers.Authorization = new AuthenticationHeaderValue("Bearer", authToken);
                tsReq.Content = new StringContent(probePayload, Encoding.UTF8, "application/json");
                using var tsResp = await rawHttp.SendAsync(tsReq);
                Assert.Equal(HttpStatusCode.Forbidden, tsResp.StatusCode);
            }

            // Restore RFC1918 peer and verify Tailscale report.LanIp ("100.64.5.5") in JSON body is strictly rejected with 403!
            simulatedPeer = IPAddress.Parse("192.168.1.25");
            string tailscaleBodyPayload = JsonSerializer.Serialize(new HostContributionReportDto
            {
                NodeId = "host-workstation",
                MachineName = "WorkstationHost",
                LanIp = "100.64.5.5",
                ContributeHostHardware = true,
                GpuName = "HostLocal-RTX5070Ti",
                VramTotalMb = 12288,
                VramUsedMb = 2048,
                RamTotalMb = 65536,
                UtilPct = 40
            });
            using (var tsBodyReq = new HttpRequestMessage(HttpMethod.Post, $"http://127.0.0.1:{serverPort}/oflo/cluster/peers/contribute"))
            {
                tsBodyReq.Headers.Authorization = new AuthenticationHeaderValue("Bearer", authToken);
                tsBodyReq.Content = new StringContent(tailscaleBodyPayload, Encoding.UTF8, "application/json");
                using var tsBodyResp = await rawHttp.SendAsync(tsBodyReq);
                Assert.Equal(HttpStatusCode.Forbidden, tsBodyResp.StatusCode);
            }

            // 2. Configure Cluster Workstation Host StatsPoller with distinctive local GPU ("HostLocal-RTX5070Ti", 12288 MiB)
            var hostConfigStore = new OfloConfigStore(hostDir);
            var hostSecrets = hostConfigStore.LoadSecrets();
            hostSecrets.PairedHostToken = authToken;
            hostConfigStore.SaveSecrets(hostSecrets);

            var unpairedHostCfg = OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                MachineName = "WorkstationHost",
                LanHost = null,
                Cluster = ClusterConfigDto.Default with
                {
                    Enabled = true,
                    NodeMode = ClusterMachineRole.Host,
                    ContributeHostHardware = false,
                    TransportMode = ClusterTransportMode.Auto
                }
            };
            hostConfigStore.Save(unpairedHostCfg, projectCompatFiles: false);

            using var rerouteHttp = new HttpClient(new LoopbackRerouteHandler(serverPort)) { Timeout = TimeSpan.FromSeconds(5) };
            using var hostControlClient = new OfloControlClient(hostConfigStore, rerouteHttp);
            var hostTelemetry = new TelemetryStore(hostDir);
            using var poller = new StatsPoller(hostTelemetry, hostConfigStore, hostControlClient)
            {
                LocalGpuProbeOverride = () => new GpuInfo
                {
                    Available = true,
                    Name = "HostLocal-RTX5070Ti",
                    VramTotalMb = 12288,
                    VramUsedMb = 2048,
                    UtilizationPct = 40,
                    TempC = 60
                },
                LocalRamMbProbeOverride = () => 65536,
                RemoteStatsFetcherOverride = async (host, port, bearer, ct) =>
                {
                    using var req = new HttpRequestMessage(HttpMethod.Get, $"http://127.0.0.1:{serverPort}/stats");
                    if (!string.IsNullOrWhiteSpace(bearer))
                        req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", bearer);
                    using var resp = await rawHttp.SendAsync(req, ct);
                    if (!resp.IsSuccessStatusCode) return null;
                    string json = await resp.Content.ReadAsStringAsync(ct);
                    return JsonSerializer.Deserialize<StatsSnapshot>(json);
                }
            };

            // Case A: Unpaired Cluster Host -> NEVER leaks local Host GPU and NEVER promotes to _hostServer!
            var snapUnpaired = await poller.PollOnceAsync();
            Assert.False(poller.IsServerHostMode);
            Assert.False(snapUnpaired.Gpu.Available);
            Assert.Empty(snapUnpaired.ContributingNodes);
            Assert.DoesNotContain("HostLocal-RTX5070Ti", snapUnpaired.Gpu.Name, StringComparison.OrdinalIgnoreCase);

            // Case B: Paired Cluster Host with Contribute = OFF -> shows ONLY Main Server PC + OfloNode (40960 MiB), ZERO local Host GPU!
            var pairedOffCfg = unpairedHostCfg with
            {
                LanHost = new LanHostBinding("192.168.1.50", "MainServerPC", 11434, serverPort, DateTimeOffset.UtcNow),
                Cluster = unpairedHostCfg.Cluster with { ContributeHostHardware = false }
            };
            hostConfigStore.Save(pairedOffCfg, projectCompatFiles: false);
            poller.ReloadOfloConfig();

            var snapOff = await poller.PollOnceAsync();
            Assert.False(poller.IsServerHostMode);
            Assert.True(snapOff.Gpu.Available);
            Assert.Equal(2, snapOff.ContributingNodes.Count);
            Assert.Equal(16384 + 24576, snapOff.Gpu.VramTotalMb);
            Assert.DoesNotContain(snapOff.ContributingNodes, n => n.Role.Equals("host", StringComparison.OrdinalIgnoreCase));
            Assert.DoesNotContain("HostLocal-RTX5070Ti", snapOff.Gpu.Name, StringComparison.OrdinalIgnoreCase);

            string summaryOff = LocalInferenceView.FormatContributingNodesSummary(snapOff.ContributingNodes, snapOff.Gpu);
            Assert.Contains("[SERVER] RTX 5080", summaryOff);
            Assert.Contains("[NODE] RTX 3090", summaryOff);
            Assert.DoesNotContain("HostLocal-RTX5070Ti", summaryOff);

            // Case C1: Passive /peers/contribute WITHOUT an active :11438 lease MUST stay in ConfiguredPendingNodes
            // and MUST NOT inflate active ContributingNodes or pooled VRAM on Server!
            var pairedOnCfg = pairedOffCfg with
            {
                Cluster = pairedOffCfg.Cluster with { ContributeHostHardware = true }
            };
            hostConfigStore.Save(pairedOnCfg, projectCompatFiles: false);
            poller.ReloadOfloConfig();
            Assert.True(await poller.NotifyHostContributionChangedAsync(pairedOnCfg));

            var srvPendingCheck = server.GetSnapshot();
            Assert.Equal(2, srvPendingCheck.ContributingNodes.Count);
            Assert.Equal(16384 + 24576, srvPendingCheck.Gpu.VramTotalMb);
            Assert.Contains(srvPendingCheck.ConfiguredPendingNodes, n => n.MachineName == "WorkstationHost" && n.IsPendingLease);

            // Case C2: Once WorkstationHost holds an active :11438 lease -> pools Server + OfloNode + Host (53248 MiB) with ZERO double-counting!
            includeHostLease = true;
            var snapOn1 = await poller.PollOnceAsync();
            var snapOn2 = await poller.PollOnceAsync(); // Repeat poll verifies zero double-counting!
            Assert.Equal(3, snapOn1.ContributingNodes.Count);
            Assert.Equal(3, snapOn2.ContributingNodes.Count);
            Assert.Equal(16384 + 24576 + 12288, snapOn1.Gpu.VramTotalMb);
            Assert.Equal(16384 + 24576 + 12288, snapOn2.Gpu.VramTotalMb);
            Assert.Single(snapOn2.ContributingNodes, n => n.Role.Equals("host", StringComparison.OrdinalIgnoreCase) && n.IsLocalMachine);

            string summaryOn = OverviewView.FormatOverviewClusterSummary(snapOn2);
            Assert.Contains("[SERVER] RTX 5080", summaryOn);
            Assert.Contains("[NODE] RTX 3090", summaryOn);
            Assert.Contains("[HOST] HostLocal-RTX5070Ti", summaryOn);
            Assert.Contains("52.0 GB pooled", summaryOn);

            // Verify Server PC's /oflo/models exposes pooled contributing VRAM (53248 MiB)
            var modelsRes = await hostControlClient.GetModelsAsync("192.168.1.50", serverPort, authToken);
            Assert.True(modelsRes.Ok, modelsRes.Error);
            Assert.Equal(16384 + 24576 + 12288, modelsRes.Data!.GpuVramTotalMb);

            // Case D: Toggle Contribute ON -> OFF -> IMMEDIATELY removes local Host GPU from both Server and Host!
            includeHostLease = false;
            hostConfigStore.Save(pairedOffCfg, projectCompatFiles: false);
            poller.ReloadOfloConfig();
            Assert.True(await poller.NotifyHostContributionChangedAsync(pairedOffCfg));

            var snapRemoved = await poller.PollOnceAsync();
            Assert.Equal(2, snapRemoved.ContributingNodes.Count);
            Assert.Equal(16384 + 24576, snapRemoved.Gpu.VramTotalMb);
            Assert.DoesNotContain(snapRemoved.ContributingNodes, n => n.Role.Equals("host", StringComparison.OrdinalIgnoreCase));
            Assert.DoesNotContain("HostLocal-RTX5070Ti", snapRemoved.Gpu.Name, StringComparison.OrdinalIgnoreCase);

            var srvSnapAfterRemove = server.GetSnapshot();
            Assert.Equal(2, srvSnapAfterRemove.ContributingNodes.Count);
            Assert.Equal(16384 + 24576, srvSnapAfterRemove.Gpu.VramTotalMb);
        }
        finally
        {
            try { Directory.Delete(serverDir, true); } catch { }
            try { Directory.Delete(hostDir, true); } catch { }
        }
    }

    [Fact]
    public void SettingsPanels_UiOwnership_ConsolidatesNetworkAndClusterControlsInUnifiedPanel()
    {
        const BindingFlags Flags = BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public;

        var serverFields = typeof(ServerSettingsPanel).GetFields(Flags).Select(f => f.Name).ToHashSet(StringComparer.Ordinal);
        var networkClusterFields = typeof(NetworkClusterSettingsPanel).GetFields(Flags).Select(f => f.Name).ToHashSet(StringComparer.Ordinal);
        var asm = typeof(SettingsSheet).Assembly;

        // Obsolete panels are permanently deleted
        Assert.Null(asm.GetType("LocalAideMonitor.Views.Settings.LocalAiTestSettingsPanel"));
        Assert.Null(asm.GetType("LocalAideMonitor.Views.Settings.ConnectSettingsPanel"));
        Assert.Null(asm.GetType("LocalAideMonitor.Views.Settings.ClusterSettingsPanel"));

        // 1. ServerSettingsPanel MUST NOT own Network Link or Cluster Role / Contribute controls
        Assert.DoesNotContain("NetworkLinkCard", serverFields);
        Assert.DoesNotContain("NetworkLanCardBtn", serverFields);
        Assert.DoesNotContain("NetworkEthernetCardBtn", serverFields);
        Assert.DoesNotContain("ClusterRoleCard", serverFields);
        Assert.DoesNotContain("ServerClusterServerBtn", serverFields);
        Assert.DoesNotContain("ServerClusterHostBtn", serverFields);
        Assert.DoesNotContain("ServerContributeHostToggle", serverFields);
        // ServerSettingsPanel stays laser-focused on Windows Server Mode (Low/Medium/Aggressive + Restore)
        Assert.Contains("LevelLowCardBtn", serverFields);
        Assert.Contains("LevelMediumCardBtn", serverFields);
        Assert.Contains("LevelAggressiveCardBtn", serverFields);
        Assert.Contains("ApplyServerModeBtn", serverFields);
        Assert.Contains("RestoreDesktopBtn", serverFields);

        // 2. NetworkClusterSettingsPanel is the single unified home for Machine Role, Link Mode, Pairing,
        //    Synced Context Window, and Advanced Cluster controls (without manual Start/Stop gate buttons)
        Assert.Contains("ModeStandaloneBtn", networkClusterFields);
        Assert.Contains("ClusterRoleServerBtn", networkClusterFields);
        Assert.Contains("ClusterRoleHostBtn", networkClusterFields);
        Assert.Contains("MultiNodePoolToggle", networkClusterFields);
        Assert.Contains("ClusterContributeHostBox", networkClusterFields);
        Assert.Contains("ClusterLinkAutoBtn", networkClusterFields);
        Assert.Contains("ClusterLinkLanBtn", networkClusterFields);
        Assert.Contains("ClusterLinkEthBtn", networkClusterFields);
        Assert.Contains("ClusterLinkWifiBtn", networkClusterFields);
        Assert.Contains("TransportModeCombo", networkClusterFields);
        Assert.Contains("ClusterPairCard", networkClusterFields);
        Assert.Contains("ClusterPairFeedbackBanner", networkClusterFields);
        Assert.Contains("ClusterCoordIpBox", networkClusterFields);
        Assert.Contains("ClusterCoordPinBox", networkClusterFields);
        Assert.Contains("ClusterJoinNowBtn", networkClusterFields);
        Assert.Contains("ClusterScanBtn", networkClusterFields);
        Assert.Contains("ClusterGeneratePinBtn", networkClusterFields);
        Assert.Contains("ClusterContextSegmented", networkClusterFields);
        Assert.Contains("AutoFastestDriveBox", networkClusterFields);
        Assert.Contains("AutoHaldaBox", networkClusterFields);
        Assert.Contains("AutoNetcodeBox", networkClusterFields);
        Assert.Contains("AutoBinaryRelayBox", networkClusterFields);
        Assert.Contains("PeerListPanel", networkClusterFields);
        Assert.Contains("RebalanceClusterBtn", networkClusterFields);
        Assert.DoesNotContain("StartClusterBtn", networkClusterFields);
        Assert.DoesNotContain("StopClusterBtn", networkClusterFields);
    }

    [Fact]
    public void EthernetLinkMode_WorksForHostClientAndClusterDiscoveryAndConfig()
    {
        var tempDir = Path.Combine(Path.GetTempPath(), $"oflo-eth-mode-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            var store = new OfloConfigStore(tempDir);

            // 1. Client PC in Ethernet mode preserves 169.254.x.x LanHost and resolves ClientPaired + Harness endpoint
            var ethBinding = new LanHostBinding("169.254.44.10", "GPU-SERVER-ETH", 11434, 11435, DateTimeOffset.UtcNow);
            var clientEth = store.Save(OfloConfig.Default with
            {
                Role = OfloRole.Client,
                NetworkLinkMode = ClusterNetworkLinkMode.Ethernet,
                LanHost = ethBinding
            }, projectCompatFiles: false);

            Assert.True(OfloConfigStore.AllowsWiredLinkLocal(clientEth));
            Assert.True(OfloConfigStore.IsEthernetOnlyMode(clientEth));
            Assert.NotNull(clientEth.LanHost);
            Assert.Equal("169.254.44.10", clientEth.LanHost!.Ip);
            Assert.Equal(EngineTargetMode.ClientPaired, OfloConfigStore.ResolveEngineTargetMode(clientEth));
            var (epIp, _, _) = HarnessRegistryService.ResolveHostEndpoint(clientEth);
            Assert.Equal("169.254.44.10", epIp);

            // 2. Client PC in LAN (Auto/Mixed) allows wired link-local; Wi-Fi mode strictly rejects 169.254.x.x
            var clientLan = store.Save(OfloConfig.Default with
            {
                Role = OfloRole.Client,
                NetworkLinkMode = ClusterNetworkLinkMode.Lan,
                LanHost = ethBinding
            }, projectCompatFiles: false);
            Assert.True(OfloConfigStore.AllowsWiredLinkLocal(clientLan));
            Assert.NotNull(clientLan.LanHost);

            var clientWifi = store.Save(OfloConfig.Default with
            {
                Role = OfloRole.Client,
                NetworkLinkMode = ClusterNetworkLinkMode.Wifi,
                LanHost = ethBinding
            }, projectCompatFiles: false);
            Assert.False(OfloConfigStore.AllowsWiredLinkLocal(clientWifi));
            Assert.Null(clientWifi.LanHost);

            // 3. GPU Server in Ethernet mode permits wired link-local
            var hostEth = store.Save(OfloConfig.Default with
            {
                Role = OfloRole.Host,
                NetworkLinkMode = ClusterNetworkLinkMode.Ethernet
            }, projectCompatFiles: false);
            Assert.True(OfloConfigStore.AllowsWiredLinkLocal(hostEth));
            Assert.True(OfloConfigStore.IsEthernetOnlyMode(hostEth));

            // 4. LanDiscoveryService parses 169.254.x.x beacons & probes ONLY when allowWiredLinkLocal=true,
            //    and ALWAYS rejects Tailscale CGNAT 100.64.x.x even in Ethernet mode!
            var beaconJson = JsonSerializer.Serialize(new LanBeaconPacket(
                LanDiscoveryService.BeaconProtocol, "SERVER-ETH", "169.254.44.10", 11434, 11435, "RTX 5080", 16384, "qwen", 4, true));
            var beaconBytes = Encoding.UTF8.GetBytes(beaconJson);
            var ethSender = IPAddress.Parse("169.254.44.10");

            Assert.False(LanDiscoveryService.TryParseBeaconDatagram(beaconBytes, ethSender, DateTimeOffset.UtcNow, out _, allowWiredLinkLocal: false));
            Assert.True(LanDiscoveryService.TryParseBeaconDatagram(beaconBytes, ethSender, DateTimeOffset.UtcNow, out var parsedEth, allowWiredLinkLocal: true));
            Assert.Equal("169.254.44.10", parsedEth!.LanIp);

            var probeBytes = Encoding.UTF8.GetBytes("{\"proto\":\"oflo-probe-v1\"}");
            Assert.False(LanDiscoveryService.IsValidProbeDatagram(probeBytes, ethSender, allowWiredLinkLocal: false));
            Assert.True(LanDiscoveryService.IsValidProbeDatagram(probeBytes, ethSender, allowWiredLinkLocal: true));

            var tsSender = IPAddress.Parse("100.64.12.34");
            Assert.False(LanDiscoveryService.TryParseBeaconDatagram(beaconBytes, tsSender, DateTimeOffset.UtcNow, out _, allowWiredLinkLocal: true));
            Assert.False(LanDiscoveryService.IsValidProbeDatagram(probeBytes, tsSender, allowWiredLinkLocal: true));

            // 5. Ethernet-only interface subnet filter accepts wired direct 169.254.x.x & wired switch subnet, rejects Wi-Fi subnet
            var wiredIfaces = new List<LocalClusterInterfaceInfo>
            {
                new(IPAddress.Parse("169.254.44.2"), IPAddress.Parse("169.254.255.255"), "Ethernet", ClusterLinkClass.WiredEthernet, 2500, true, IPAddress.Parse("255.255.0.0")),
                new(IPAddress.Parse("192.168.137.2"), IPAddress.Parse("192.168.137.255"), "Ethernet 2", ClusterLinkClass.WiredEthernet, 2500, false, IPAddress.Parse("255.255.255.0")),
                new(IPAddress.Parse("192.168.50.2"), IPAddress.Parse("192.168.50.255"), "Ethernet 3", ClusterLinkClass.WiredEthernet, 1000, false)
            };
            Assert.True(LanAddressPolicy.IsPeerOnWiredInterfaces(IPAddress.Parse("169.254.44.10"), wiredIfaces));
            Assert.True(LanAddressPolicy.IsPeerOnWiredInterfaces(IPAddress.Parse("192.168.137.1"), wiredIfaces));
            Assert.True(LanAddressPolicy.IsPeerOnWiredInterfaces(IPAddress.Parse("192.168.50.1"), wiredIfaces));
            Assert.True(LanAddressPolicy.IsPeerOnWiredInterfaces(IPAddress.Parse("192.168.50.99"), wiredIfaces));
            Assert.False(LanAddressPolicy.IsPeerOnWiredInterfaces(IPAddress.Parse("192.168.1.50"), wiredIfaces));
            Assert.False(LanAddressPolicy.IsPeerOnWiredInterfaces(IPAddress.Parse("100.64.1.1"), wiredIfaces));
        }
        finally
        {
            try { Directory.Delete(tempDir, true); } catch { }
        }
    }

    [Fact]
    public async Task AutoUpdateService_ParsesSemVer_CollectsAllPinnedTargets_AndDefersDuringTraining()
    {
        Assert.True(AutoUpdateService.IsNewerVersion("v2.3.1", "2.3.0"));
        Assert.True(AutoUpdateService.IsNewerVersion("2.4.0", "v2.3.9"));
        Assert.False(AutoUpdateService.IsNewerVersion("v2.3.0", "2.3.0"));
        Assert.False(AutoUpdateService.IsNewerVersion("v2.2.9", "2.3.0"));
        Assert.False(AutoUpdateService.IsNewerVersion("invalid", "2.3.0"));

        Assert.Equal(
            Path.GetFullPath(@"C:\Users\alice\Offload"),
            AutoUpdateService.DeriveInstallRootFromExe(@"C:\Users\alice\Offload\dist\Oflo.exe"));
        Assert.Equal(
            Path.GetFullPath(@"C:\Users\alice\Offload"),
            AutoUpdateService.DeriveInstallRootFromExe(@"C:\Users\alice\Offload\local-aide\monitor\dist\Oflo.exe"));

        var existingSet = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            Path.GetFullPath(@"C:\Users\alice\Work\Offload\local-aide\monitor\dist\Oflo.exe"),
            Path.GetFullPath(@"C:\Users\alice\Offload\dist\Oflo.exe")
        };

        var targets = AutoUpdateService.CollectTargetExePaths(
            runningExePath: @"C:\Users\alice\Work\Offload\dist\Oflo.exe",
            shortcutTargets: new[]
            {
                @"C:\Users\alice\Work\Offload\dist\Oflo.exe",
                @"C:\Users\alice\Pinned\dist\Oflo.exe",
                @"C:\Windows\notepad.exe"
            },
            defaultHomeExePath: @"C:\Users\alice\Offload\dist\Oflo.exe",
            fileExists: p => existingSet.Contains(Path.GetFullPath(p)));

        Assert.Equal(4, targets.Count);
        Assert.Equal(Path.GetFullPath(@"C:\Users\alice\Work\Offload\dist\Oflo.exe"), targets[0]);
        Assert.Contains(Path.GetFullPath(@"C:\Users\alice\Pinned\dist\Oflo.exe"), targets);
        Assert.Contains(Path.GetFullPath(@"C:\Users\alice\Work\Offload\local-aide\monitor\dist\Oflo.exe"), targets);
        Assert.Contains(Path.GetFullPath(@"C:\Users\alice\Offload\dist\Oflo.exe"), targets);

        // Mock GitHub /releases/latest returning v2.4.0 while LoRA training is active -> defers cleanly without shutdown!
        var tempDir = Path.Combine(Path.GetTempPath(), $"oflo-autoupdate-test-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            using var mockHttp = new HttpClient(new StaticJsonHandler(
                "{\"tag_name\":\"v2.4.0\",\"html_url\":\"https://example.invalid/v2.4.0\",\"assets\":[{\"name\":\"offload-win-x64.zip\",\"size\":75000000,\"browser_download_url\":\"https://example.invalid/offload-win-x64.zip\"}]}"));
            bool shutdownCalled = false;
            using var svc = new AutoUpdateService(
                stateDir: tempDir,
                isAutoUpdateEnabled: () => true,
                isBusyDeferring: () => true,
                requestAppShutdown: () => shutdownCalled = true,
                httpClient: mockHttp,
                releaseApiUrl: "https://example.invalid/releases/latest",
                currentVersionOverride: "2.3.0");

            var check = await svc.CheckLatestReleaseAsync();
            Assert.True(check.Ok);
            Assert.True(check.UpdateAvailable);
            Assert.Equal("2.4.0", check.LatestVersion);

            var apply = await svc.CheckAndApplyUpdateAsync(forceManual: false);
            Assert.True(apply.Ok);
            Assert.False(apply.RestartInitiated);
            Assert.False(shutdownCalled);
            Assert.Contains("deferred", apply.Message, StringComparison.OrdinalIgnoreCase);

            // Verify applier script refreshes TaskBar shortcuts & sets DisplayVersion
            string ps = AutoUpdateService.BuildApplyUpdatePowerShellScript(
                1234, @"C:\Temp\ext", targets[0], @"C:\Users\alice\Work\Offload", @"C:\Users\alice\local-aide\bin",
                JsonSerializer.Serialize(targets), "2.4.0", true, @"C:\Temp\work");
            Assert.Contains("User Pinned\\TaskBar", ps);
            Assert.Contains("DisplayVersion", ps);
            Assert.Contains("--minimized", ps);
        }
        finally
        {
            try { Directory.Delete(tempDir, true); } catch { }
        }
    }

    [Fact]
    public void EthernetIpPortParsing_TabOverflowSmoothFade_AndServerTelemetryContributeRules()
    {
        // 1. Pasted IP:port or full readout line from ServerPC Ethernet box validates cleanly
        LanAddressPolicy.ExtractIpAndOptionalPort("192.168.137.1:11435 (Ethernet · 2.5 Gbps)", out string ip1, out int? port1);
        Assert.Equal("192.168.137.1", ip1);
        Assert.Equal(11435, port1);

        Assert.True(LanAddressPolicy.TryValidateClusterLanIp("192.168.137.1:11435", allowEthernetDirectLinkLocal: true, out string norm1, out _));
        Assert.Equal("192.168.137.1", norm1);
        Assert.True(LanAddressPolicy.TryValidateClusterLanIp("http://169.254.22.10:11435/", allowEthernetDirectLinkLocal: true, out string norm2, out _));
        Assert.Equal("169.254.22.10", norm2);
        Assert.False(LanAddressPolicy.TryValidateClusterLanIp("100.64.10.1:11435", allowEthernetDirectLinkLocal: true, out _, out _));

        // 2. ServerSettingsPanel shows local Host telemetry strictly when Contribute == ON (hidden when OFF)
        var hostOptIn = OfloConfig.Default with
        {
            Role = OfloRole.Cluster,
            Cluster = ClusterConfigDto.Default with { Enabled = true, NodeMode = ClusterMachineRole.Host, ContributeHostHardware = true }
        };
        var hostOptOut = hostOptIn with
        {
            Cluster = hostOptIn.Cluster with { ContributeHostHardware = false }
        };
        var clusterServer = hostOptIn with
        {
            Cluster = hostOptIn.Cluster with { NodeMode = ClusterMachineRole.Server }
        };
        var clientPc = OfloConfig.Default with { Role = OfloRole.Client };

        Assert.True(ServerSettingsPanel.ShouldShowLocalHostTelemetry(hostOptIn));
        Assert.False(ServerSettingsPanel.ShouldShowLocalHostTelemetry(hostOptOut));
        Assert.True(ServerSettingsPanel.ShouldShowLocalHostTelemetry(clusterServer));
        Assert.False(ServerSettingsPanel.ShouldShowLocalHostTelemetry(clientPc));
    }

    [Fact]
    public async Task RebalancePool_LoopbackAlwaysUsesHostAuthToken_EvenWithStalePairedToken()
    {
        string tempDir = CreateTempDir("rebalance-bearer");
        try
        {
            var store = new OfloConfigStore(Path.Combine(tempDir, "state"), repoRootOverride: tempDir);
            string hostToken = store.EnsureHostAuthToken();
            var sec = store.LoadSecrets();
            sec.PairedHostToken = "stale-remote-token-from-another-pc-1234567890";
            store.SaveSecrets(sec);

            // Server PC in LAN mode (allowEthernetDirectLinkLocal == false)
            store.Save(OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                Cluster = ClusterConfigDto.Default with
                {
                    Enabled = true,
                    NodeMode = ClusterMachineRole.Server,
                    NetworkLinkMode = ClusterNetworkLinkMode.Lan,
                    TransportMode = ClusterTransportMode.EthernetSwitch
                }
            }, projectCompatFiles: false);

            string? capturedAuth = null;
            var handler = new CaptureAuthJsonHandler(
                "{\"ok\":true,\"message\":\"Cluster pool rebalanced.\"}",
                auth => capturedAuth = auth);
            using var http = new HttpClient(handler);
            using var client = new OfloControlClient(store, http);

            var res = await client.RebalanceClusterAsync();
            Assert.True(res.Ok, res.Error);
            Assert.Equal($"Bearer {hostToken}", capturedAuth);
        }
        finally
        {
            try { Directory.Delete(tempDir, true); } catch { }
        }
    }

    [Fact]
    public async Task Pairing_RapidPairUnpairRePair_NeverHits429_AndAcceptsFormattedPin()
    {
        string tempDir = CreateTempDir("rapid-repair");
        try
        {
            var stateDir = Path.Combine(tempDir, "state");
            var cfgStore = new OfloConfigStore(stateDir, repoRootOverride: tempDir);
            cfgStore.Save(OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                MachineName = "ServerPC",
                Cluster = ClusterConfigDto.Default with
                {
                    Enabled = true,
                    NodeMode = ClusterMachineRole.Server,
                    NetworkLinkMode = ClusterNetworkLinkMode.Ethernet,
                    TransportMode = ClusterTransportMode.EthernetDirect
                }
            }, projectCompatFiles: false);

            var pairing = new LanPairingManager(cfgStore);
            var telStore = new TelemetryStore(stateDir);
            IPAddress simulatedIp = IPAddress.Parse("192.168.137.2");
            using var srv = new LanStatsServer(
                telStore,
                port: 0,
                enableBackgroundServices: false,
                ofloConfigStore: cfgStore,
                pairingManager: pairing)
            {
                RemoteIpResolverOverride = _ => simulatedIp,
                PhysicalWiredNicCheckOverride = _ => true
            };
            srv.Start();

            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(5) };
            string baseUrl = $"http://127.0.0.1:{srv.BoundPort}";

            // 8 rapid consecutive pair -> unpair -> re-pair cycles from the same IP must all succeed (zero 429)
            for (int i = 0; i < 8; i++)
            {
                var start = pairing.StartPairing(11434, srv.BoundPort);
                string formattedPin = i % 2 == 0
                    ? $"{start.Pin[..3]} {start.Pin[3..]}"
                    : start.Pin;
                var claimBody = JsonSerializer.Serialize(new PairClaimRequest(formattedPin, "DESKTOP-HOST"));
                using var claimResp = await http.PostAsync(
                    $"{baseUrl}/pair/claim",
                    new StringContent(claimBody, Encoding.UTF8, "application/json"));
                Assert.Equal(HttpStatusCode.OK, claimResp.StatusCode);

                var claimed = JsonSerializer.Deserialize<PairClaimResponse>(
                    await claimResp.Content.ReadAsStringAsync(),
                    new JsonSerializerOptions { PropertyNameCaseInsensitive = true })!;
                Assert.Single(pairing.GetPairedClients());

                using var unpairReq = new HttpRequestMessage(HttpMethod.Post, $"{baseUrl}/oflo/pair/unpair")
                {
                    Content = new StringContent(
                        JsonSerializer.Serialize(new PairUnpairRequest("DESKTOP-HOST", "host-desktop-host")),
                        Encoding.UTF8,
                        "application/json")
                };
                unpairReq.Headers.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", claimed.Token);
                using var unpairResp = await http.SendAsync(unpairReq);
                Assert.Equal(HttpStatusCode.OK, unpairResp.StatusCode);
                Assert.Empty(pairing.GetPairedClients());
            }
        }
        finally
        {
            try { Directory.Delete(tempDir, true); } catch { }
        }
    }

    [Fact]
    public async Task BidirectionalInstantUnpair_HostUnpairsServer_AndServerRevokesHostAutomatically()
    {
        string tempDir = CreateTempDir("bidir-unpair");
        try
        {
            string srvState = Path.Combine(tempDir, "srv-state");
            var srvStore = new OfloConfigStore(srvState, repoRootOverride: tempDir);
            srvStore.Save(OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                MachineName = "ServerPC",
                Cluster = ClusterConfigDto.Default with
                {
                    Enabled = true,
                    NodeMode = ClusterMachineRole.Server,
                    NetworkLinkMode = ClusterNetworkLinkMode.Ethernet,
                    TransportMode = ClusterTransportMode.EthernetDirect
                }
            }, projectCompatFiles: false);
            var srvPairing = new LanPairingManager(srvStore);
            var srvTel = new TelemetryStore(srvState);
            IPAddress remoteClientIp = IPAddress.Parse("192.168.137.2");

            using var srv = new LanStatsServer(
                srvTel,
                port: 0,
                enableBackgroundServices: false,
                ofloConfigStore: srvStore,
                pairingManager: srvPairing)
            {
                RemoteIpResolverOverride = _ => remoteClientIp,
                PhysicalWiredNicCheckOverride = _ => true
            };
            srv.Start();

            using var rawHttp = new HttpClient { Timeout = TimeSpan.FromSeconds(5) };
            string baseUrl = $"http://127.0.0.1:{srv.BoundPort}";

            // 1. Pair Host PC -> report Host GPU contribution -> Server sees client + Host GPU
            var start1 = srvPairing.StartPairing(11434, srv.BoundPort);
            using var claim1 = await rawHttp.PostAsync(
                $"{baseUrl}/pair/claim",
                new StringContent(JsonSerializer.Serialize(new PairClaimRequest(start1.Pin, "DESKTOP-HOST")), Encoding.UTF8, "application/json"));
            Assert.Equal(HttpStatusCode.OK, claim1.StatusCode);
            var claimed1 = JsonSerializer.Deserialize<PairClaimResponse>(
                await claim1.Content.ReadAsStringAsync(),
                new JsonSerializerOptions { PropertyNameCaseInsensitive = true })!;

            using (var contribReq = new HttpRequestMessage(HttpMethod.Post, $"{baseUrl}/oflo/cluster/peers/contribute")
            {
                Content = new StringContent(JsonSerializer.Serialize(new HostContributionReportDto
                {
                    NodeId = "host-desktop-host",
                    MachineName = "DESKTOP-HOST",
                    LanIp = "192.168.137.2",
                    ContributeHostHardware = true,
                    GpuName = "NVIDIA GeForce RTX 5080",
                    VramTotalMb = 16303
                }), Encoding.UTF8, "application/json")
            })
            {
                contribReq.Headers.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", claimed1.Token);
                using var contribResp = await rawHttp.SendAsync(contribReq);
                Assert.Equal(HttpStatusCode.OK, contribResp.StatusCode);
            }
            Assert.Single(srvPairing.GetPairedClients());
            // Passive unleased /peers/contribute must appear ONLY in ConfiguredPendingNodes, never active ContributingNodes
            Assert.DoesNotContain(srv.BuildClusterContributingNodes(srvStore.Load()), n => n.MachineName == "DESKTOP-HOST");
            Assert.Contains(srv.BuildConfiguredPendingNodes(srvStore.Load()), n => n.MachineName == "DESKTOP-HOST" && n.IsPendingLease);

            // Direction A: Host calls POST /oflo/pair/unpair -> Server immediately drops client AND pending GPU contribution!
            using (var unpairReq = new HttpRequestMessage(HttpMethod.Post, $"{baseUrl}/oflo/pair/unpair")
            {
                Content = new StringContent(JsonSerializer.Serialize(new PairUnpairRequest("DESKTOP-HOST", "host-desktop-host")), Encoding.UTF8, "application/json")
            })
            {
                unpairReq.Headers.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", claimed1.Token);
                using var unpairResp = await rawHttp.SendAsync(unpairReq);
                Assert.Equal(HttpStatusCode.OK, unpairResp.StatusCode);
            }
            Assert.Empty(srvPairing.GetPairedClients());
            Assert.DoesNotContain(srv.BuildClusterContributingNodes(srvStore.Load()), n => n.MachineName == "DESKTOP-HOST");
            Assert.DoesNotContain(srv.BuildConfiguredPendingNodes(srvStore.Load()), n => n.MachineName == "DESKTOP-HOST");

            // Direction B: Host re-pairs -> Server unpairs/removes that single client -> Host StatsPoller auto-unpairs on 401!
            var start2 = srvPairing.StartPairing(11434, srv.BoundPort);
            using var claim2 = await rawHttp.PostAsync(
                $"{baseUrl}/pair/claim",
                new StringContent(JsonSerializer.Serialize(new PairClaimRequest(start2.Pin, "DESKTOP-HOST")), Encoding.UTF8, "application/json"));
            Assert.Equal(HttpStatusCode.OK, claim2.StatusCode);
            var claimed2 = JsonSerializer.Deserialize<PairClaimResponse>(
                await claim2.Content.ReadAsStringAsync(),
                new JsonSerializerOptions { PropertyNameCaseInsensitive = true })!;

            string hostState = Path.Combine(tempDir, "host-state");
            var hostStore = new OfloConfigStore(hostState, repoRootOverride: tempDir);
            var binding = new LanHostBinding("192.168.137.1", "ServerPC", 11434, srv.BoundPort, DateTimeOffset.UtcNow);
            hostStore.Save(OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                MachineName = "DESKTOP-HOST",
                LanHost = binding,
                LastKnownLanHost = binding,
                Cluster = ClusterConfigDto.Default with
                {
                    Enabled = true,
                    NodeMode = ClusterMachineRole.Host,
                    ContributeHostHardware = true,
                    NetworkLinkMode = ClusterNetworkLinkMode.Ethernet,
                    TransportMode = ClusterTransportMode.EthernetDirect
                }
            }, projectCompatFiles: false);
            var hostSec = hostStore.LoadSecrets();
            hostSec.PairedHostToken = claimed2.Token;
            hostStore.SaveSecrets(hostSec);

            // Server owner removes DESKTOP-HOST -> Server rejects /oflo/pair/status with 401 client_unpaired
            int removedCount = srvPairing.RemovePairedClient("192.168.137.2", "DESKTOP-HOST", markIpRevoked: true);
            Assert.Equal(1, removedCount);
            using (var statusReq = new HttpRequestMessage(HttpMethod.Get, $"{baseUrl}/oflo/pair/status"))
            {
                statusReq.Headers.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", claimed2.Token);
                using var statusResp = await rawHttp.SendAsync(statusReq);
                Assert.Equal(HttpStatusCode.Unauthorized, statusResp.StatusCode);
            }

            // Host's StatsPoller sees 401 on pair status check -> auto-unpairs locally while preserving Cluster role & LastKnownLanHost!
            string? revokedIp = null;
            using var poller = new StatsPoller(new TelemetryStore(hostState), hostStore)
            {
                RemoteStatsFetcherOverride = (_, _, _, _) => Task.FromResult<StatsSnapshot?>(new StatsSnapshot()),
                RemotePairStatusCheckerOverride = (_, _, _, _) => Task.FromResult<int?>(401)
            };
            poller.RemotePairingRevoked += (ip, _) => revokedIp = ip;

            var afterPoll = await poller.PollOnceAsync();
            Assert.Equal("192.168.137.1", revokedIp);
            var updatedHostCfg = hostStore.Load();
            Assert.Equal(OfloRole.Cluster, updatedHostCfg.Role);
            Assert.Null(updatedHostCfg.LanHost);
            Assert.Equal("192.168.137.1", updatedHostCfg.LastKnownLanHost?.Ip);
            Assert.True(string.IsNullOrEmpty(hostStore.LoadSecrets().PairedHostToken));
            Assert.False(afterPoll.Gpu.Available);
        }
        finally
        {
            try { Directory.Delete(tempDir, true); } catch { }
        }
    }

    [Fact]
    public void ServerSettingsPanel_ResolveClusterNodes_ShowsBothPcsWhenContributeOn_AndExcludesHostWhenOff()
    {
        var serverNode = new ContributingGpuNodeDto
        {
            NodeId = "server-serverpc",
            MachineName = "ServerPC",
            Role = "server",
            GpuName = "NVIDIA RTX PRO 4000 Blackwell",
            VramTotalMb = 24467,
            VramUsedMb = 1200,
            UtilPct = 15,
            Online = true,
            IsLocalMachine = false
        };
        var localRtx5080 = new GpuInfo
        {
            Available = true,
            Name = "NVIDIA GeForce RTX 5080",
            VramTotalMb = 16303,
            VramUsedMb = 2100,
            UtilizationPct = 25,
            TempC = 44
        };
        var remoteSnapWithServerOnly = new StatsSnapshot
        {
            SourceKind = SnapshotSourceKind.RemoteLanHost,
            ServerHost = "ServerPC",
            Gpu = new GpuInfo { Available = true, Name = serverNode.GpuName, VramTotalMb = 24467, VramUsedMb = 1200, UtilizationPct = 15 },
            ContributingNodes = new List<ContributingGpuNodeDto> { serverNode }
        };

        var hostOnCfg = OfloConfig.Default with
        {
            Role = OfloRole.Cluster,
            MachineName = "DESKTOP-HOST",
            LanHost = new LanHostBinding("192.168.137.1", "ServerPC", 11434, 11435, DateTimeOffset.UtcNow),
            Cluster = ClusterConfigDto.Default with { Enabled = true, NodeMode = ClusterMachineRole.Host, ContributeHostHardware = true }
        };

        // 1. Cluster Host + Contribute ON -> BOTH ServerPC (24 GB) AND DESKTOP-HOST (16 GB) appear!
        var (nodesOn, pooledOn) = ServerSettingsPanel.ResolveClusterNodesForDisplay(hostOnCfg, remoteSnapWithServerOnly, localRtx5080);
        Assert.Equal(2, nodesOn.Count);
        Assert.Contains(nodesOn, n => n.MachineName == "ServerPC" && n.Role == "server" && !n.IsLocalMachine);
        Assert.Contains(nodesOn, n => n.MachineName == "DESKTOP-HOST" && n.Role == "host" && n.IsLocalMachine);
        Assert.NotNull(pooledOn);
        Assert.Equal(24467 + 16303, pooledOn!.VramTotalMb);

        // 2. Cluster Host + Contribute OFF -> ONLY ServerPC appears (local Host RTX 5080 strictly excluded!)
        var remoteSnapWithBoth = new StatsSnapshot
        {
            SourceKind = SnapshotSourceKind.RemoteLanHost,
            ServerHost = "ServerPC",
            Gpu = pooledOn,
            ContributingNodes = new List<ContributingGpuNodeDto>(nodesOn)
        };
        var hostOffCfg = hostOnCfg with { Cluster = hostOnCfg.Cluster with { ContributeHostHardware = false } };
        var (nodesOff, pooledOff) = ServerSettingsPanel.ResolveClusterNodesForDisplay(hostOffCfg, remoteSnapWithBoth, localRtx5080);
        Assert.Single(nodesOff);
        Assert.Equal("ServerPC", nodesOff[0].MachineName);
        Assert.NotNull(pooledOff);
        Assert.Equal(24467, pooledOff!.VramTotalMb);

        // 3. Cluster Server -> shows BOTH Main Server PC AND contributing Host PC!
        var srvCfg = OfloConfig.Default with
        {
            Role = OfloRole.Cluster,
            MachineName = "ServerPC",
            Cluster = ClusterConfigDto.Default with { Enabled = true, NodeMode = ClusterMachineRole.Server }
        };
        var serverSnapWithBoth = new StatsSnapshot
        {
            ContributingNodes = new List<ContributingGpuNodeDto>
            {
                serverNode with { IsLocalMachine = true },
                new ContributingGpuNodeDto
                {
                    NodeId = "host-desktop-host",
                    MachineName = "DESKTOP-HOST",
                    Role = "host",
                    GpuName = localRtx5080.Name,
                    VramTotalMb = 16303,
                    VramUsedMb = 2100,
                    UtilPct = 25,
                    Online = true,
                    IsLocalMachine = false
                }
            }
        };
        var (nodesSrv, pooledSrv) = ServerSettingsPanel.ResolveClusterNodesForDisplay(srvCfg, serverSnapWithBoth, null);
        Assert.Equal(2, nodesSrv.Count);
        Assert.Contains(nodesSrv, n => n.MachineName == "ServerPC" && n.IsLocalMachine);
        Assert.Contains(nodesSrv, n => n.MachineName == "DESKTOP-HOST" && !n.IsLocalMachine);
        Assert.Equal(24467 + 16303, pooledSrv!.VramTotalMb);
    }

    [Fact]
    public async Task HostToServerLanPushUpdate_EnforcesAuthAndChecksum_StreamsZip_AndFormatsVersionBadge()
    {
        // 1. Top-left brand version badge formats cleanly without brackets
        Assert.Equal("v2.4.0", LocalAideMonitor.MainWindow.FormatBrandVersionLabel("2.4.0"));
        Assert.Equal("v2.4.2", LocalAideMonitor.MainWindow.FormatBrandVersionLabel("v2.4.2"));

        string rootDir = Path.Combine(Path.GetTempPath(), $"oflo-lan-push-test-{Guid.NewGuid():N}");
        string serverStateDir = Path.Combine(rootDir, "server-state");
        string hostStateDir = Path.Combine(rootDir, "host-state");
        string hostDistDir = Path.Combine(rootDir, "host-install", "dist");
        string hostRustDir = Path.Combine(rootDir, "host-install", "rust", "bin");
        string serverDistDir = Path.Combine(rootDir, "server-install", "dist");
        Directory.CreateDirectory(serverStateDir);
        Directory.CreateDirectory(hostStateDir);
        Directory.CreateDirectory(hostDistDir);
        Directory.CreateDirectory(hostRustDir);
        Directory.CreateDirectory(serverDistDir);

        string fakeHostExe = Path.Combine(hostDistDir, "Oflo.exe");
        string fakeServerExe = Path.Combine(serverDistDir, "Oflo.exe");
        await File.WriteAllBytesAsync(fakeHostExe, Encoding.UTF8.GetBytes("FAKE-OFLO-HOST-BINARY-V240"));
        await File.WriteAllBytesAsync(fakeServerExe, Encoding.UTF8.GetBytes("FAKE-OFLO-SERVER-BINARY-V232"));
        await File.WriteAllBytesAsync(Path.Combine(hostRustDir, "oflo-mcp.exe"), Encoding.UTF8.GetBytes("FAKE-MCP"));

        try
        {
            var serverCfgStore = new OfloConfigStore(serverStateDir);
            serverCfgStore.Save(OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                MachineName = "ServerPC",
                Cluster = ClusterConfigDto.Default with { Enabled = true, NodeMode = ClusterMachineRole.Server }
            }, projectCompatFiles: false);
            string serverToken = serverCfgStore.EnsureHostAuthToken();

            bool selfTestCalled = false;
            bool applierLaunched = false;
            string capturedScript = "";
            bool serverShutdownCalled = false;

            using var serverUpdater = new AutoUpdateService(
                stateDir: serverStateDir,
                isAutoUpdateEnabled: () => true,
                isBusyDeferring: () => false,
                requestAppShutdown: () => serverShutdownCalled = true,
                currentVersionOverride: "2.3.2",
                selfTestRunnerOverride: (exe, _) =>
                {
                    selfTestCalled = File.Exists(exe);
                    return Task.FromResult(true);
                },
                applierLauncherOverride: (_, scriptText) =>
                {
                    applierLaunched = true;
                    capturedScript = scriptText;
                },
                runningExePathOverride: fakeServerExe);

            var serverStore = new TelemetryStore(serverStateDir);
            using var lanServer = new LanStatsServer(
                serverStore,
                port: 0,
                enableBackgroundServices: false,
                ofloConfigStore: serverCfgStore)
            {
                AutoUpdateService = serverUpdater,
                RemoteIpResolverOverride = _ => IPAddress.Parse("192.168.137.50")
            };
            lanServer.Start();
            Assert.True(lanServer.IsRunning);
            int port = lanServer.BoundPort;

            // 2. GET /oflo/info reports server AppVersion
            using var rawHttp = new HttpClient();
            var infoJson = await rawHttp.GetStringAsync($"http://127.0.0.1:{port}/oflo/info");
            var info = JsonSerializer.Deserialize<OfloHostInfo>(infoJson, new JsonSerializerOptions { PropertyNameCaseInsensitive = true });
            Assert.NotNull(info);
            Assert.Equal("2.3.2", info!.AppVersion);

            // 3. Unauthenticated GET /oflo/update/status and POST /oflo/update/push are rejected (401)
            using (var unauthStatus = await rawHttp.GetAsync($"http://127.0.0.1:{port}/oflo/update/status"))
            {
                Assert.Equal(HttpStatusCode.Unauthorized, unauthStatus.StatusCode);
            }
            using (var unauthPush = await rawHttp.PostAsync($"http://127.0.0.1:{port}/oflo/update/push", new ByteArrayContent(new byte[] { 1, 2, 3 })))
            {
                Assert.Equal(HttpStatusCode.Unauthorized, unauthPush.StatusCode);
            }

            // 4. SHA-256 mismatch is rejected before extraction (400)
            using (var badShaReq = new HttpRequestMessage(HttpMethod.Post, $"http://127.0.0.1:{port}/oflo/update/push"))
            {
                badShaReq.Headers.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", serverToken);
                badShaReq.Headers.TryAddWithoutValidation("X-Oflo-Update-Version", "2.4.0");
                badShaReq.Headers.TryAddWithoutValidation("X-Oflo-Update-Sha256", "0000000000000000000000000000000000000000000000000000000000000000");
                badShaReq.Content = new ByteArrayContent(Encoding.UTF8.GetBytes("not-matching-zip"));
                using var badShaResp = await rawHttp.SendAsync(badShaReq);
                Assert.Equal(HttpStatusCode.BadRequest, badShaResp.StatusCode);
                string badBody = await badShaResp.Content.ReadAsStringAsync();
                Assert.Contains("sha256_mismatch", badBody, StringComparison.OrdinalIgnoreCase);
            }

            // 5. Zip Slip archive is rejected cleanly
            string slipZipPath = Path.Combine(rootDir, "slip.zip");
            using (var z = System.IO.Compression.ZipFile.Open(slipZipPath, System.IO.Compression.ZipArchiveMode.Create))
            {
                var entry = z.CreateEntry("../escape.txt");
                using var sw = new StreamWriter(entry.Open());
                sw.Write("evil");
            }
            Assert.Throws<InvalidOperationException>(() => AutoUpdateService.ExtractZipSafely(slipZipPath, Path.Combine(rootDir, "slip-out")));

            // 6. End-to-end Host -> Server automatic LAN push (Host v2.4.0 -> Server v2.3.2)
            var hostCfgStore = new OfloConfigStore(hostStateDir);
            hostCfgStore.Save(OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                MachineName = "HostPC",
                LanHost = new LanHostBinding("192.168.137.1", "ServerPC", 11434, port, DateTimeOffset.UtcNow),
                Cluster = ClusterConfigDto.Default with { Enabled = true, NodeMode = ClusterMachineRole.Host }
            }, projectCompatFiles: false);
            var hostSecrets = hostCfgStore.LoadSecrets();
            hostSecrets.PairedHostToken = serverToken;
            hostCfgStore.SaveSecrets(hostSecrets);

            using var rerouteHttp = new HttpClient(new LoopbackRerouteHandler(port));
            using var hostCtrl = new OfloControlClient(hostCfgStore, rerouteHttp);
            using var hostUpdater = new AutoUpdateService(
                stateDir: hostStateDir,
                currentVersionOverride: "2.4.0",
                configStore: hostCfgStore,
                controlClient: hostCtrl,
                runningExePathOverride: fakeHostExe);

            var syncRes = await hostUpdater.SyncPairedServerUpdateAsync(forcePush: false);
            Assert.True(syncRes.Ok, syncRes.Message);
            Assert.True(syncRes.UpdatePushed);
            Assert.True(syncRes.RestartInitiated);
            Assert.False(syncRes.Deferred);
            Assert.True(selfTestCalled);
            Assert.True(applierLaunched);
            Assert.Contains("2.4.0", capturedScript);

            // Delayed shutdown fires cleanly after HTTP reply flushes
            await Task.Delay(700);
            Assert.True(serverShutdownCalled);

            // 7. When Host & Server are on the same version (2.3.2), non-forced sync is a clean no-op
            using var hostUpdaterSameVer = new AutoUpdateService(
                stateDir: hostStateDir,
                currentVersionOverride: "2.3.2",
                configStore: hostCfgStore,
                controlClient: hostCtrl,
                runningExePathOverride: fakeHostExe);
            var noopRes = await hostUpdaterSameVer.SyncPairedServerUpdateAsync(forcePush: false);
            Assert.True(noopRes.Ok, noopRes.Message);
            Assert.False(noopRes.UpdatePushed);
            Assert.Contains("synced on v2.3.2", noopRes.Message, StringComparison.OrdinalIgnoreCase);

            // 8. GitHub API 403 rate-limit automatically falls back to rate-limit-free github.com/releases/latest redirect
            Assert.Equal(
                "https://github.com/robloxbot012-wq/Oflo/releases/latest",
                AutoUpdateService.TryDeriveGitHubWebLatestUrl(AutoUpdateService.DefaultReleaseApiUrl));
            using var rateLimitHttp = new HttpClient(new RateLimitThenRedirectHandler("v2.4.1"));
            using var fallbackUpdater = new AutoUpdateService(
                stateDir: hostStateDir,
                httpClient: rateLimitHttp,
                releaseApiUrl: AutoUpdateService.DefaultReleaseApiUrl,
                currentVersionOverride: "2.3.2");
            var fbCheck = await fallbackUpdater.CheckLatestReleaseAsync();
            Assert.True(fbCheck.Ok, fbCheck.Message);
            Assert.True(fbCheck.UpdateAvailable);
            Assert.Equal("2.4.1", fbCheck.LatestVersion);
            Assert.NotNull(fbCheck.Asset);
            Assert.Equal(
                "https://github.com/robloxbot012-wq/Oflo/releases/download/v2.4.1/offload-win-x64.zip",
                fbCheck.Asset!.DownloadUrl);

            string hardenedPs = AutoUpdateService.BuildApplyUpdatePowerShellScript(
                1234, @"C:\Temp\ext", fakeServerExe, @"C:\Users\alice\Offload", @"C:\Users\alice\local-aide\bin",
                JsonSerializer.Serialize(new[] { fakeServerExe }), "2.4.1", false, @"C:\Temp\work");
            Assert.Contains("autoupdate-apply.log", hardenedPs);
            Assert.Contains("Move-Item", hardenedPs);
            Assert.Contains("Win32_Process", hardenedPs);
        }
        finally
        {
            try { if (Directory.Exists(rootDir)) Directory.Delete(rootDir, recursive: true); } catch { }
        }
    }

    [Fact]
    public void OfloSecrets_SurvivesRustCamelCaseInterop_AndWritesCanonicalCamelCase()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"oflo-secrets-interop-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            var store = new OfloConfigStore(tempDir);
            string hostTok = "aaaa1111bbbb2222cccc3333dddd4444eeee5555ffff6666aaaa1111bbbb2222";
            string pairedTok = "9999888877776666555544443333222211110000aaaabbbbccccddddeeeeffff";

            // 1. C# SaveSecrets writes canonical camelCase JSON (so Rust oflo-mcp never wipes pairedHostToken!)
            store.SaveSecrets(new OfloSecrets { HostAuthToken = hostTok, PairedHostToken = pairedTok });
            string binPath = Path.Combine(tempDir, "oflo-secrets.bin");
            byte[] plainBytes = System.Security.Cryptography.ProtectedData.Unprotect(
                File.ReadAllBytes(binPath), null, System.Security.Cryptography.DataProtectionScope.CurrentUser);
            string rawJson = Encoding.UTF8.GetString(plainBytes);
            Assert.Contains("\"hostAuthToken\"", rawJson);
            Assert.Contains("\"pairedHostToken\"", rawJson);

            // 2. When Rust writes camelCase DPAPI secrets (including extra API key fields), C# LoadSecrets reads BOTH tokens intact
            string rustJson = $"{{\"hostAuthToken\":\"{hostTok}\",\"pairedHostToken\":\"{pairedTok}\",\"openaiApiKey\":\"sk-preserve-me\"}}";
            byte[] rustEnc = System.Security.Cryptography.ProtectedData.Protect(
                Encoding.UTF8.GetBytes(rustJson), null, System.Security.Cryptography.DataProtectionScope.CurrentUser);
            File.WriteAllBytes(binPath, rustEnc);

            var loaded = store.LoadSecrets();
            Assert.Equal(hostTok, loaded.HostAuthToken);
            Assert.Equal(pairedTok, loaded.PairedHostToken);

            // 3. Re-saving from C# preserves unknown Rust secret fields (e.g., openaiApiKey)
            store.SaveSecrets(loaded);
            byte[] resavedPlain = System.Security.Cryptography.ProtectedData.Unprotect(
                File.ReadAllBytes(binPath), null, System.Security.Cryptography.DataProtectionScope.CurrentUser);
            Assert.Contains("sk-preserve-me", Encoding.UTF8.GetString(resavedPlain));
        }
        finally
        {
            try { if (Directory.Exists(tempDir)) Directory.Delete(tempDir, recursive: true); } catch { }
        }
    }

    private sealed class RateLimitThenRedirectHandler : HttpMessageHandler
    {
        private readonly string _tag;
        public RateLimitThenRedirectHandler(string tag) => _tag = tag;

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            string url = request.RequestUri?.ToString() ?? "";
            if (url.Contains("api.github.com", StringComparison.OrdinalIgnoreCase))
            {
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.Forbidden)
                {
                    Content = new StringContent("{\"message\":\"API rate limit exceeded\"}", Encoding.UTF8, "application/json")
                });
            }
            var redirectedReq = new HttpRequestMessage(HttpMethod.Get, $"https://github.com/robloxbot012-wq/Oflo/releases/tag/{_tag}");
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                RequestMessage = redirectedReq,
                Content = new StringContent("<html></html>", Encoding.UTF8, "text/html")
            });
        }
    }

    private sealed class CaptureAuthJsonHandler : HttpMessageHandler
    {
        private readonly string _json;
        private readonly Action<string?> _onAuth;
        public CaptureAuthJsonHandler(string json, Action<string?> onAuth)
        {
            _json = json;
            _onAuth = onAuth;
        }
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            _onAuth(request.Headers.Authorization?.ToString());
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(_json, Encoding.UTF8, "application/json")
            });
        }
    }

    private sealed class StaticJsonHandler : HttpMessageHandler
    {
        private readonly string _json;
        public StaticJsonHandler(string json) => _json = json;
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
            => Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(_json, Encoding.UTF8, "application/json")
            });
    }

    [Fact]
    public void ServerSettingsPanel_FormatNodeVramSummary_FormatsOneDecimalWithoutLiteralOneBug()
    {
        // Regression test for :0.1 typo that turned 23.9 GB into "241 GB" and 15.9 GB into "161 GB".
        string serverVram = ServerSettingsPanel.FormatNodeVramSummary(23627, 24467);
        Assert.Equal("23.1 / 23.9 GB", serverVram);
        Assert.DoesNotContain("241", serverVram);

        string hostVram = ServerSettingsPanel.FormatNodeVramSummary(4444, 16303);
        Assert.Equal("4.3 / 15.9 GB", hostVram);
        Assert.DoesNotContain("161", hostVram);

        Assert.Equal("0.0 / 0.0 GB", ServerSettingsPanel.FormatNodeVramSummary(-100, 0));
    }

    [Fact]
    public void ServerModeController_ToolkitSupportsLevels_DistinguishesV21FromLegacyScript()
    {
        string temp = CreateTempDir("sm-levels");
        try
        {
            string modernDir = Path.Combine(temp, "modern");
            string legacyDir = Path.Combine(temp, "legacy");
            Directory.CreateDirectory(modernDir);
            Directory.CreateDirectory(legacyDir);

            File.WriteAllText(
                Path.Combine(modernDir, "server-mode.ps1"),
                "param([ValidateSet('Apply','Revert')][string]$Action='Status',[ValidateSet('Low','Medium','Aggressive')][string]$Level='Medium')");
            File.WriteAllText(
                Path.Combine(legacyDir, "server-mode.ps1"),
                "param([ValidateSet('Apply','Revert')][string]$Action='Status',[switch]$DryRun)");

            Assert.True(ServerModeController.ToolkitSupportsLevels(modernDir));
            Assert.False(ServerModeController.ToolkitSupportsLevels(legacyDir));
            Assert.False(ServerModeController.ToolkitSupportsLevels(Path.Combine(temp, "missing")));
        }
        finally
        {
            if (Directory.Exists(temp)) Directory.Delete(temp, true);
        }
    }

    [Fact]
    public void ClusterGpuChartsControl_ComputeLayoutMode_ScalesCleanlyPastFourComputers()
    {
        Assert.Equal(ClusterGpuLayoutMode.Single, ClusterGpuChartsControl.ComputeLayoutMode(0));
        Assert.Equal(ClusterGpuLayoutMode.Single, ClusterGpuChartsControl.ComputeLayoutMode(1));
        Assert.Equal(ClusterGpuLayoutMode.Grid2To4, ClusterGpuChartsControl.ComputeLayoutMode(2));
        Assert.Equal(ClusterGpuLayoutMode.Grid2To4, ClusterGpuChartsControl.ComputeLayoutMode(4));
        Assert.Equal(ClusterGpuLayoutMode.ExpandedSideScroll, ClusterGpuChartsControl.ComputeLayoutMode(5));
        Assert.Equal(ClusterGpuLayoutMode.ExpandedSideScroll, ClusterGpuChartsControl.ComputeLayoutMode(8));
    }

    [Fact]
    public void TelemetryCharts_ComputeDailyBarWidth_UsesFatBarForTodayWindow()
    {
        double todayW = TelemetryCharts.ComputeDailyBarWidth(plotW: 600.0, pointCount: 1);
        double weekW = TelemetryCharts.ComputeDailyBarWidth(plotW: 600.0, pointCount: 7);
        double monthW = TelemetryCharts.ComputeDailyBarWidth(plotW: 600.0, pointCount: 30);

        Assert.True(todayW >= 300.0, $"Expected fat Today bar >= 300px on 600px canvas, got {todayW}");
        Assert.True(todayW > weekW * 3.0);
        Assert.True(weekW > monthW);
    }

    [Fact]
    public void LanStatsServer_ClusterTraining_AutoEngagesMultiGpuPoolAndSupportsWorkerOverride()
    {
        // Regression test: when Cluster.Training.Enabled == false, -ClusterMode MUST NOT be
        // forced ON even when >=2 contributing GPUs are online in Cluster Mode.
        var disabledCfg = OfloConfig.Default with
        {
            Role = OfloRole.Cluster,
            Cluster = ClusterConfigDto.Default with
            {
                Enabled = true,
                NodeMode = ClusterMachineRole.Server,
                ContributeHostHardware = true,
                Training = ClusterTrainingConfigDto.Default with { Enabled = false, IncludeContributingHost = true }
            }
        };
        var participants = new List<ClusterTrainParticipantDto>
        {
            new() { NodeId = "serverpc", HostName = "ServerPC", NodeMode = "server", GpuName = "RTX PRO 4000 Blackwell", VramTotalMb = 24467, Included = true },
            new() { NodeId = "host-5080", HostName = "DESKTOP-UG77E1I", NodeMode = "host", GpuName = "RTX 5080", VramTotalMb = 16303, ContributeHostHardware = true, Included = true }
        };

        string disabledArgs = LanStatsServer.BuildTrainingScriptArguments(
            @"C:\oflo\training\run-training.ps1",
            @"C:\oflo\training",
            enableContinuous: true,
            disabledCfg,
            participants);
        Assert.DoesNotContain("-ClusterMode", disabledArgs);

        // When Cluster.Training.Enabled == true, -ClusterMode IS emitted and supports worker overrides.
        var enabledCfg = disabledCfg with
        {
            Cluster = disabledCfg.Cluster with
            {
                Training = disabledCfg.Cluster.Training with { Enabled = true }
            }
        };

        string serverArgs = LanStatsServer.BuildTrainingScriptArguments(
            @"C:\oflo\training\run-training.ps1",
            @"C:\oflo\training",
            enableContinuous: true,
            enabledCfg,
            participants);
        Assert.Contains("-ClusterMode", serverArgs);
        Assert.Contains("-ClusterRole \"server\"", serverArgs);
        Assert.Contains("DESKTOP-UG77E1I", serverArgs);
        Assert.Contains("16303", serverArgs);

        string workerArgs = LanStatsServer.BuildTrainingScriptArguments(
            @"C:\oflo\training\run-training.ps1",
            @"C:\oflo\training",
            enableContinuous: true,
            enabledCfg,
            participants,
            clusterRoleOverride: "worker",
            clusterNodesFilePath: @"C:\oflo\training\state\cluster-training-nodes.json");
        Assert.Contains("-ClusterMode", workerArgs);
        Assert.Contains("-ClusterRole \"worker\"", workerArgs);
        Assert.Contains("-ClusterNodesJson \"@C:\\oflo\\training\\state\\cluster-training-nodes.json\"", workerArgs);
    }

    [Fact]
    public void WindowsGpuEngineMonitor_AggregatesComputeAndCudaPerEngineLikeTaskManager()
    {
        // Regression test for Blackwell/WDDM where 3D ring sits at 6% while CUDA/Compute runs at 99% across processes.
        var samples = new (string InstanceName, double Value)[]
        {
            ("pid_1200_luid_0x00000000_0x000163fa_phys_0_eng_0_engtype_3d", 4.0),
            ("pid_1300_luid_0x00000000_0x000163fa_phys_0_eng_0_engtype_3d", 2.0),
            ("pid_5555_luid_0x00000000_0x000163fa_phys_0_eng_5_engtype_cuda", 61.5),
            ("pid_5556_luid_0x00000000_0x000163fa_phys_0_eng_5_engtype_cuda", 37.8),
            ("pid_9999_luid_0x00000000_0x000163fa_phys_0_eng_2_engtype_videodecode", 40.0)
        };

        int maxPct = WindowsGpuEngineMonitor.AggregateEngineUtilizationPct(samples);
        Assert.Equal(99, maxPct);
    }

    [Fact]
    public void JStackWorkflowCoordinator_ResolveDisplaySlotCount_HonorsManualFourSlotsOverStaleRouterOne()
    {
        var snap = new StatsSnapshot
        {
            MaxSlots = 1,
            RouterStatus = new RouterStatusSnapshot { MaxSlots = 1 }
        };
        var manual4Cfg = OfloConfig.Default with
        {
            Slots = SlotConfig.DefaultAuto with
            {
                Mode = SlotAllocationMode.Manual,
                ManualCount = 4,
                ResolvedCount = 4
            }
        };

        Assert.Equal(4, JStackWorkflowCoordinator.ResolveDisplaySlotCount(snap, manual4Cfg));

        var autoCfg = OfloConfig.Default with
        {
            Slots = SlotConfig.DefaultAuto with
            {
                Mode = SlotAllocationMode.Auto,
                ResolvedCount = 3
            }
        };
        var autoSnap = new StatsSnapshot { MaxSlots = 3, RouterStatus = new RouterStatusSnapshot { MaxSlots = 1 } };
        Assert.Equal(3, JStackWorkflowCoordinator.ResolveDisplaySlotCount(autoSnap, autoCfg));
    }

    [Fact]
    public void ClusterWireContract_RoundTripsLeasesCapabilityPoolModeAndClusterErrors1To1()
    {
        const string rustStatusJson = @"{
            ""active"": true,
            ""daemonOnline"": true,
            ""clusterEpoch"": 7,
            ""isCoordinator"": true,
            ""inferencePoolMode"": ""parallel_slots"",
            ""clusterErrors"": [""DESKTOP-UG77E1I: CUDA driver mismatch""],
            ""leases"": [
                {
                    ""nodeId"": ""host-5080"",
                    ""leaseId"": ""lease-001"",
                    ""clusterEpoch"": 7,
                    ""leaseState"": ""active"",
                    ""leaseTtlSec"": 12,
                    ""issuedUtc"": ""2026-12-23T17:00:00Z"",
                    ""expiresUtc"": ""2026-12-23T17:00:12Z"",
                    ""assignedTrainingTier"": ""cpu_offload"",
                    ""assignedInferenceRole"": ""slot_worker"",
                    ""activeWorkUnitId"": ""wu-42"",
                    ""capability"": {
                        ""nodeId"": ""host-5080"",
                        ""hostName"": ""DESKTOP-UG77E1I"",
                        ""role"": ""host"",
                        ""contributeHardware"": true,
                        ""online"": true,
                        ""gpuVendor"": ""nvidia"",
                        ""gpuName"": ""NVIDIA GeForce RTX 5080"",
                        ""gpuCount"": 1,
                        ""vramTotalMb"": 16303,
                        ""vramFreeMb"": 2303,
                        ""gpuUtilPct"": 97,
                        ""ramTotalMb"": 65536,
                        ""ramFreeMb"": 42000,
                        ""fastestDrivePath"": ""D:\\"",
                        ""freeDiskGb"": 612.5,
                        ""linkClass"": ""ethernetDirect"",
                        ""preferredIp"": ""192.168.137.2"",
                        ""estimatedBandwidthMbps"": 2500.0,
                        ""cachedModelDigests"": [""sha256:abc123""],
                        ""trainingVenvReady"": true,
                        ""llamaCppReady"": true,
                        ""rpcServerPort"": 50052,
                        ""localInferencePort"": 11442,
                        ""workerPhase"": ""syncing_model"",
                        ""workerError"": ""Disk cache 95% full"",
                        ""throughputMetric"": 42.5,
                        ""lastHeartbeatUtc"": ""2026-12-23T17:00:09Z""
                    }
                }
            ]
        }";

        var parsed = JsonSerializer.Deserialize<ClusterStatusSnapshot>(rustStatusJson);
        Assert.NotNull(parsed);
        Assert.Equal(ClusterInferencePoolMode.ParallelSlots, parsed!.InferencePoolMode);
        Assert.Single(parsed.ClusterErrors);
        Assert.Single(parsed.Leases);

        var lease = parsed.Leases[0];
        Assert.Equal("host-5080", lease.NodeId);
        Assert.Equal("lease-001", lease.LeaseId);
        Assert.Equal(7, lease.ClusterEpoch);
        Assert.Equal(ClusterLeaseState.Active, lease.LeaseState);
        Assert.Equal(12, lease.LeaseTtlSec);
        Assert.Equal(ClusterTrainingTier.CpuOffload, lease.AssignedTrainingTier);
        Assert.Equal(ClusterInferenceRole.SlotWorker, lease.AssignedInferenceRole);
        Assert.Equal("wu-42", lease.ActiveWorkUnitId);
        Assert.NotNull(lease.Capability);
        Assert.Equal(ClusterCapabilityLinkClass.EthernetDirect, lease.Capability!.LinkClass);
        Assert.Equal(ClusterWorkerPhase.SyncingModel, lease.Capability.WorkerPhase);
        Assert.Equal("Disk cache 95% full", lease.Capability.WorkerError);
        Assert.Equal(97, lease.Capability.GpuUtilPct);
        Assert.Equal(42.5, lease.Capability.ThroughputMetric);

        string roundTrip = JsonSerializer.Serialize(parsed);
        Assert.Contains("\"inferencePoolMode\":\"parallel_slots\"", roundTrip);
        Assert.Contains("\"leaseState\":\"active\"", roundTrip);
        Assert.Contains("\"assignedTrainingTier\":\"cpu_offload\"", roundTrip);
        Assert.Contains("\"assignedInferenceRole\":\"slot_worker\"", roundTrip);
        Assert.Contains("\"linkClass\":\"ethernetDirect\"", roundTrip);
        Assert.Contains("\"workerPhase\":\"syncing_model\"", roundTrip);
        Assert.Contains("\"clusterErrors\":[\"DESKTOP-UG77E1I: CUDA driver mismatch\"]", roundTrip);
    }

    [Fact]
    public void ClusterConfig_LeaseTtlSecClampsStrictlyTo6Through15_AndPersistsModelCacheCapGb()
    {
        Assert.Equal(6, new ClusterConfigDto { LeaseTtlSec = 1 }.LeaseTtlSec);
        Assert.Equal(12, new ClusterConfigDto { LeaseTtlSec = 0 }.LeaseTtlSec);
        Assert.Equal(12, new ClusterConfigDto { LeaseTtlSec = 12 }.LeaseTtlSec);
        Assert.Equal(15, new ClusterConfigDto { LeaseTtlSec = 99 }.LeaseTtlSec);

        string tmpDir = Path.Combine(Path.GetTempPath(), "oflo-cfg-lease-test-" + Guid.NewGuid().ToString("N")[..8]);
        try
        {
            var store = new OfloConfigStore(tmpDir);
            var cfg = OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                Cluster = ClusterConfigDto.Default with
                {
                    Enabled = true,
                    LeaseTtlSec = 42,
                    ModelCacheCapGb = 85.5
                }
            };
            var (saved, _) = store.SaveConfig(cfg, projectCompatFiles: false);
            Assert.Equal(15, saved.Cluster.LeaseTtlSec);
            Assert.Equal(85.5, saved.Cluster.ModelCacheCapGb);

            var reloaded = store.Load();
            Assert.Equal(15, reloaded.Cluster.LeaseTtlSec);
            Assert.Equal(85.5, reloaded.Cluster.ModelCacheCapGb);

            // Auto/null & lower bound clamp
            var (savedAuto, _) = store.SaveConfig(reloaded with
            {
                Cluster = reloaded.Cluster with { LeaseTtlSec = 2, ModelCacheCapGb = -5 }
            }, projectCompatFiles: false);
            Assert.Equal(6, savedAuto.Cluster.LeaseTtlSec);
            Assert.Null(savedAuto.Cluster.ModelCacheCapGb);
        }
        finally
        {
            try { Directory.Delete(tmpDir, true); } catch { }
        }
    }

    [Fact]
    public async Task ProxyClusterStreamAsync_ForwardsRange206HeadersAndChunkedBodyWithoutBuffering()
    {
        var upstreamListener = new TcpListener(IPAddress.Loopback, 0);
        upstreamListener.Start();
        int upstreamPort = ((IPEndPoint)upstreamListener.LocalEndpoint).Port;
        string tmpDir = Path.Combine(Path.GetTempPath(), "oflo-proxy-stream-" + Guid.NewGuid().ToString("N")[..8]);

        try
        {
            string capturedRangeHeader = "";
            byte[] slicePayload = Encoding.ASCII.GetBytes("0123456789ABCDEF");

            var serverTask = Task.Run(async () =>
            {
                for (int i = 0; i < 2; i++)
                {
                    using var client = await upstreamListener.AcceptTcpClientAsync();
                    using var ns = client.GetStream();
                    byte[] buf = new byte[4096];
                    int n = await ns.ReadAsync(buf, 0, buf.Length);
                    string reqText = Encoding.ASCII.GetString(buf, 0, n);
                    if (reqText.Contains("/models/blob-range", StringComparison.Ordinal))
                    {
                        foreach (var line in reqText.Split("\r\n"))
                        {
                            if (line.StartsWith("Range:", StringComparison.OrdinalIgnoreCase))
                                capturedRangeHeader = line["Range:".Length..].Trim();
                        }
                        string hdr =
                            "HTTP/1.1 206 Partial Content\r\n" +
                            "Content-Type: application/octet-stream\r\n" +
                            "Accept-Ranges: bytes\r\n" +
                            "Content-Range: bytes 10-25/100\r\n" +
                            "X-Oflo-Sha256: deadbeef0123456789\r\n" +
                            $"Content-Length: {slicePayload.Length}\r\n" +
                            "Connection: close\r\n\r\n";
                        byte[] hBytes = Encoding.ASCII.GetBytes(hdr);
                        await ns.WriteAsync(hBytes);
                        await ns.WriteAsync(slicePayload);
                    }
                    else
                    {
                        string hdr =
                            "HTTP/1.1 200 OK\r\n" +
                            "Content-Type: application/octet-stream\r\n" +
                            "X-Oflo-Sha256: cafebabe99\r\n" +
                            "Transfer-Encoding: chunked\r\n" +
                            "Connection: close\r\n\r\n" +
                            "5\r\nhello\r\n6\r\n-chunk\r\n0\r\n\r\n";
                        await ns.WriteAsync(Encoding.ASCII.GetBytes(hdr));
                    }
                }
            });

            using var srv = new LanStatsServer(new TelemetryStore(tmpDir), port: 0, enableBackgroundServices: false)
            {
                ClusterDaemonBaseUrlOverride = $"http://127.0.0.1:{upstreamPort}"
            };

            // 1) Range 206 pass-through
            using (var outMs = new MemoryStream())
            {
                var reqHeaders = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
                {
                    ["Range"] = "bytes=10-25"
                };
                await srv.ProxyClusterStreamAsync(outMs, "GET", "/oflo/cluster/models/blob-range", "", reqHeaders, CancellationToken.None);
                string rawResp = Encoding.ASCII.GetString(outMs.ToArray());
                Assert.Equal("bytes=10-25", capturedRangeHeader);
                Assert.StartsWith("HTTP/1.1 206 Partial Content\r\n", rawResp);
                Assert.Contains("Content-Range: bytes 10-25/100\r\n", rawResp);
                Assert.Contains("Accept-Ranges: bytes\r\n", rawResp);
                Assert.Contains("X-Oflo-Sha256: deadbeef0123456789\r\n", rawResp);
                Assert.Contains("Content-Length: 16\r\n", rawResp);
                Assert.EndsWith("\r\n\r\n0123456789ABCDEF", rawResp);
            }

            // 2) Chunked streaming pass-through when upstream omits Content-Length
            using (var outMs2 = new MemoryStream())
            {
                await srv.ProxyClusterStreamAsync(outMs2, "GET", "/oflo/cluster/models/blob-chunked", "", new Dictionary<string, string>(), CancellationToken.None);
                string rawResp2 = Encoding.ASCII.GetString(outMs2.ToArray());
                Assert.StartsWith("HTTP/1.1 200 OK\r\n", rawResp2);
                Assert.Contains("Transfer-Encoding: chunked\r\n", rawResp2);
                Assert.Contains("X-Oflo-Sha256: cafebabe99\r\n", rawResp2);
                Assert.Contains("hello", rawResp2);
                Assert.Contains("-chunk", rawResp2);
                Assert.EndsWith("0\r\n\r\n", rawResp2);
            }

            await serverTask;
        }
        finally
        {
            upstreamListener.Stop();
            try { Directory.Delete(tmpDir, true); } catch { }
        }
    }

    [Fact]
    public async Task ClusterDaemonService_BuildArgumentsAndPushLocalConfig_SurfacesErrorsWithZeroSwallowing()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "oflo-daemon-test-" + Guid.NewGuid().ToString("N")[..8]);
        var stubListener = new TcpListener(IPAddress.Loopback, 0);
        try
        {
            var store = new OfloConfigStore(tmpDir);
            var serverCfg = OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                Cluster = ClusterConfigDto.Default with { Enabled = true, NodeMode = ClusterMachineRole.Server }
            };
            var srvArgs = ClusterDaemonService.BuildDaemonArguments(serverCfg, 11438, "tok-abc", @"C:\state", @"C:\bundle");
            Assert.Equal("daemon", srvArgs[0]);
            Assert.Contains("cluster_server", srvArgs);
            Assert.Contains("--bind-lan", srvArgs);
            Assert.Contains("--token", srvArgs);
            Assert.Contains("--state-dir", srvArgs);
            Assert.Contains("--bundle-source", srvArgs);

            var hostCfg = OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                LanHost = new LanHostBinding("192.168.137.1", "ServerPC", 11434, 11435, DateTimeOffset.UtcNow),
                Cluster = ClusterConfigDto.Default with
                {
                    Enabled = true,
                    NodeMode = ClusterMachineRole.Host,
                    ContributeHostHardware = true,
                    ModelCacheCapGb = 64.0,
                    LeaseTtlSec = 10,
                    TransportMode = ClusterTransportMode.EthernetDirect
                }
            };
            var hostArgs = ClusterDaemonService.BuildDaemonArguments(hostCfg, 11438, "tok-xyz", @"C:\state", @"C:\bundle");
            Assert.Equal("daemon", hostArgs[0]);
            Assert.Contains("cluster_worker", hostArgs);
            Assert.Contains("--bind-lan", hostArgs);
            Assert.Contains("--join", hostArgs);
            Assert.Contains("192.168.137.1", hostArgs);

            stubListener.Start();
            int stubPort = ((IPEndPoint)stubListener.LocalEndpoint).Port;
            string capturedBody = "";

            var stubTask = Task.Run(async () =>
            {
                for (int i = 0; i < 2; i++)
                {
                    using var c = await stubListener.AcceptTcpClientAsync();
                    using var s = c.GetStream();
                    byte[] buf = new byte[4096];
                    int n = await s.ReadAsync(buf, 0, buf.Length);
                    string req = Encoding.UTF8.GetString(buf, 0, n);
                    int idx = req.IndexOf("\r\n\r\n", StringComparison.Ordinal);
                    if (i == 0 && idx >= 0) capturedBody = req[(idx + 4)..];
                    string resp = i == 0
                        ? "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\nConnection: close\r\n\r\n{\"ok\":true}"
                        : "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: 31\r\nConnection: close\r\n\r\n{\"error\":\"invalid_lease_state\"}";
                    await s.WriteAsync(Encoding.ASCII.GetBytes(resp));
                }
            });

            using var daemon = new ClusterDaemonService(store)
            {
                BaseUrlOverride = $"http://127.0.0.1:{stubPort}"
            };

            var (ok1, _) = await daemon.PushLocalConfigAsync(hostCfg);
            Assert.True(ok1);
            Assert.Equal("", daemon.LastError);
            Assert.Contains("\"contributeHostHardware\":true", capturedBody);
            Assert.Contains("\"modelCacheCapGb\":64", capturedBody);
            Assert.Contains("\"leaseTtlSec\":10", capturedBody);
            Assert.Contains("\"transportMode\":\"ethernetDirect\"", capturedBody);
            Assert.Contains("\"coordinatorIp\":\"192.168.137.1\"", capturedBody);

            var (ok2, err2) = await daemon.PushLocalConfigAsync(hostCfg);
            Assert.False(ok2);
            Assert.Contains("500", err2);
            Assert.Contains("invalid_lease_state", daemon.LastError);

            await stubTask;
        }
        finally
        {
            stubListener.Stop();
            try { Directory.Delete(tmpDir, true); } catch { }
        }
    }

    [Fact]
    public void ZeroSwallowTelemetryFormatting_EnrichesLeasesAndDeletesLegacyStatsPollerMethods()
    {
        // Verify deleted broken methods are completely gone from StatsPoller
        const BindingFlags AnyFlags = BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic;
        Assert.Null(typeof(StatsPoller).GetMethod("SyncLocalClusterTrainingWorker", AnyFlags));
        Assert.Null(typeof(StatsPoller).GetMethod("TryLocalClusterWorkerAction", AnyFlags));

        var status = new ClusterStatusSnapshot
        {
            Active = true,
            DaemonOnline = true,
            InferencePoolMode = ClusterInferencePoolMode.Hybrid,
            ClusterErrors = new List<string> { "Relay checksum retry on worker-1" },
            Leases = new List<ClusterLeaseRecordDto>
            {
                new()
                {
                    NodeId = "host-5080",
                    LeaseId = "l-1",
                    LeaseState = ClusterLeaseState.Active,
                    AssignedTrainingTier = ClusterTrainingTier.FullGpu,
                    AssignedInferenceRole = ClusterInferenceRole.SlotWorker,
                    Capability = new ClusterNodeCapabilityDto
                    {
                        NodeId = "host-5080",
                        HostName = "DESKTOP-UG77E1I",
                        Role = "host",
                        ContributeHardware = true,
                        Online = true,
                        GpuName = "NVIDIA RTX 5080",
                        VramTotalMb = 16303,
                        VramFreeMb = 1303,
                        GpuUtilPct = 98,
                        LinkClass = ClusterCapabilityLinkClass.EthernetDirect,
                        EstimatedBandwidthMbps = 2500,
                        WorkerPhase = ClusterWorkerPhase.Training,
                        WorkerError = "Thermal throttle at 87C",
                        ThroughputMetric = 3.45
                    }
                }
            }
        };

        var snap = new StatsSnapshot();
        StatsPoller.EnrichContributingNodesFromStatus(snap, status, OfloConfig.Default);
        Assert.Single(snap.ContributingNodes);
        var node = snap.ContributingNodes[0];
        Assert.Equal("training", node.WorkerPhase);
        Assert.Equal("Thermal throttle at 87C", node.WorkerError);
        Assert.Equal("full_gpu", node.AssignedTrainingTier);
        Assert.Equal("slot_worker", node.AssignedInferenceRole);
        Assert.Equal("ethernetDirect", node.LinkClass);
        Assert.Equal(98, node.UtilPct);

        string banner = ClusterTelemetryFormatter.FormatWorkerErrorBanner(snap.ContributingNodes, status.ClusterErrors, "Daemon bind warning");
        Assert.Contains("Daemon: Daemon bind warning", banner);
        Assert.Contains("Relay checksum retry on worker-1", banner);
        Assert.Contains("DESKTOP-UG77E1I: Thermal throttle at 87C", banner);

        string trainLine = LocalTrainingView.FormatTrainingWorkerCardLine(node);
        Assert.Contains("FULL GPU", trainLine);
        Assert.Contains("TRAINING", trainLine);
        Assert.Contains("ETH DIRECT 2.5G", trainLine);
        Assert.Contains("GPU 98%", trainLine);

        string infLine = LocalInferenceView.FormatInferenceWorkerCardLine(node);
        Assert.Contains("SLOT WORKER", infLine);
        Assert.Contains("ETH DIRECT 2.5G", infLine);
    }

    [Fact]
    public void FirewallScripts_ContainSubnetScopedDirectEthernetRulesForClusterPorts()
    {
        string repoRoot = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", ".."));
        string[] files =
        {
            Path.Combine(repoRoot, "scripts", "install-dependencies.ps1"),
            Path.Combine(repoRoot, "scripts", "ensure-oflo-firewall.ps1"),
            Path.Combine(repoRoot, "server-mode", "scripts", "configure-firewall.ps1")
        };

        foreach (string path in files)
        {
            Assert.True(File.Exists(path), $"Expected firewall file to exist: {path}");
            string src = File.ReadAllText(path);
            Assert.Contains("11438", src);
            Assert.Contains("11442", src);
            Assert.Contains("50052", src);
            Assert.Contains("10.0.0.0/8", src);
            Assert.Contains("172.16.0.0/12", src);
            Assert.Contains("192.168.0.0/16", src);
            Assert.Contains("169.254.0.0/16", src);
            if (path.EndsWith("ensure-oflo-firewall.ps1", StringComparison.OrdinalIgnoreCase))
            {
                Assert.True(
                    src.Contains("-Profile Private", StringComparison.Ordinal)
                    || src.Contains("-Profile Any", StringComparison.Ordinal),
                    $"Expected -Profile Private or -Profile Any in {path}");
            }
            else
            {
                Assert.Contains("-Profile Private", src);
            }
        }

        string autoUpdateSrc = File.ReadAllText(Path.Combine(repoRoot, "local-aide", "monitor", "Services", "AutoUpdateService.cs"));
        Assert.Contains("ensure-oflo-firewall.ps1", autoUpdateSrc);
        Assert.DoesNotContain("-Verb RunAs -Wait", autoUpdateSrc);

        string fwHelperSrc = File.ReadAllText(Path.Combine(repoRoot, "local-aide", "monitor", "Services", "FirewallHelper.cs"));
        Assert.Contains("ensure-oflo-firewall.ps1", fwHelperSrc);
        Assert.Contains("\"runas\"", fwHelperSrc);

        string ensureFwSrc = File.ReadAllText(Path.Combine(repoRoot, "scripts", "ensure-oflo-firewall.ps1"));
        Assert.Contains("11436", ensureFwSrc);
        Assert.Contains("-Action Block", ensureFwSrc);
    }

    [Fact]
    public void ClusterPipelineParallelism_ForcePipelinePoolPush_SpeculativeModeAndWorkflowGpuCards()
    {
        var cfg = OfloConfig.Default with
        {
            Role = OfloRole.Cluster,
            Cluster = ClusterConfigDto.Default with
            {
                Enabled = true,
                NodeMode = ClusterMachineRole.Host,
                ContributeHostHardware = true,
                ForcePipelinePool = true,
                DraftModelTag = "dflash-2:q4"
            }
        };

        var push = ClusterDaemonService.BuildLocalConfigPushDto(cfg);
        Assert.True(push.ContributeHostHardware);
        Assert.True(push.ForcePipelinePool);
        Assert.Equal("dflash-2:q4", push.DraftModelTag);

        Assert.Equal("PIPELINE PARALLEL (RPC)", ClusterTelemetryFormatter.FormatInferencePoolMode(ClusterInferencePoolMode.WiredRpc));
        Assert.Equal("SPECULATIVE DRAFT", ClusterTelemetryFormatter.FormatInferencePoolMode(ClusterInferencePoolMode.SpeculativeDraft));

        const string statusJson = @"{
            ""active"": true,
            ""daemonOnline"": true,
            ""clusterEpoch"": 9,
            ""inferencePoolMode"": ""wired_rpc"",
            ""forcePipelinePool"": true,
            ""orchestratorPhase"": ""wired_rpc"",
            ""measuredTokPerSec"": 41.6,
            ""deviceOrder"": [""CUDA0"", ""RPC0""],
            ""tensorSplit"": [0.62, 0.38],
            ""pipelineStages"": [
                { ""stageIndex"": 0, ""nodeId"": ""srv-1"", ""deviceLabel"": ""CUDA0"", ""layerStart"": 0, ""layerEnd"": 32, ""allocatedVramMb"": 21504, ""tensorSplitWeight"": 0.62, ""isRpc"": false },
                { ""stageIndex"": 1, ""nodeId"": ""host-wifi"", ""deviceLabel"": ""RPC0"", ""layerStart"": 32, ""layerEnd"": 52, ""allocatedVramMb"": 13312, ""tensorSplitWeight"": 0.38, ""isRpc"": true, ""rpcEndpoint"": ""192.168.1.25:50052"" }
            ],
            ""nodeActivities"": [
                { ""nodeId"": ""srv-1"", ""hostName"": ""SERVERPC"", ""gpuName"": ""GPU-24GB"", ""vramTotalMb"": 24576, ""linkClass"": ""ethernetSwitch"", ""preciseActivity"": ""Pipeline Stage 1/2 · Layers 0-31 (62% split, 21.0 GB) · Primary RPC Host (CUDA0)"", ""expectedVramLoadPct"": 87.5, ""expectedComputeLoadPct"": 85.0, ""allocatedVramMb"": 21504, ""stageIndex"": 0, ""totalStages"": 2 },
                { ""nodeId"": ""host-wifi"", ""hostName"": ""LAPTOP-WIFI"", ""gpuName"": ""GPU-16GB"", ""vramTotalMb"": 16384, ""linkClass"": ""lanWifi"", ""preciseActivity"": ""Pipeline Stage 2/2 · Layers 32-51 (38% split, 13.0 GB) · RPC Worker (RPC0)"", ""expectedVramLoadPct"": 81.3, ""expectedComputeLoadPct"": 70.0, ""allocatedVramMb"": 13312, ""stageIndex"": 1, ""totalStages"": 2 }
            ]
        }";

        var parsed = JsonSerializer.Deserialize<ClusterStatusSnapshot>(statusJson, new JsonSerializerOptions
        {
            PropertyNameCaseInsensitive = true
        });
        Assert.NotNull(parsed);
        Assert.True(parsed!.ForcePipelinePool);
        Assert.Equal("wired_rpc", parsed.OrchestratorPhase);
        Assert.Equal(41.6, parsed.MeasuredTokPerSec);
        Assert.Equal(2, parsed.PipelineStages.Count);
        Assert.Equal(2, parsed.NodeActivities.Count);

        var cards = WorkflowClusterGpuCard.BuildFromClusterStatus(parsed);
        Assert.Equal(2, cards.Count);
        Assert.Equal("SERVERPC", cards[0].ComputerName);
        Assert.Equal("ETH", cards[0].LinkBadge);
        Assert.Contains("Pipeline Stage 1/2", cards[0].PreciseActivity);
        Assert.Equal(87.5, cards[0].ExpectedVramLoadPct);
        Assert.Equal("LAPTOP-WIFI", cards[1].ComputerName);
        Assert.Equal("WIFI", cards[1].LinkBadge);
        Assert.Contains("Pipeline Stage 2/2", cards[1].PreciseActivity);
        Assert.Equal(70.0, cards[1].ExpectedComputeLoadPct);
    }

    [Fact]
    public void SettingsSheet_HasFiveFixedSections_AndNoTestTab()
    {
        string repoRoot = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", ".."));
        string sheetCs = File.ReadAllText(Path.Combine(repoRoot, "local-aide", "monitor", "Views", "SettingsSheet.xaml.cs"));
        string sheetXaml = File.ReadAllText(Path.Combine(repoRoot, "local-aide", "monitor", "Views", "SettingsSheet.xaml"));

        Assert.Contains("new(\"general\", \"General\", 0)", sheetCs, StringComparison.Ordinal);
        Assert.Contains("new(\"models\", \"Models\", 1)", sheetCs, StringComparison.Ordinal);
        Assert.Contains("new(\"network\", \"Network & Cluster\", 2)", sheetCs, StringComparison.Ordinal);
        Assert.Contains("new(\"harnesses\", \"Harnesses\", 3)", sheetCs, StringComparison.Ordinal);
        Assert.Contains("new(\"training\", \"Training\", 4)", sheetCs, StringComparison.Ordinal);
        Assert.Contains("new(\"server\", \"Server\", 5)", sheetCs, StringComparison.Ordinal);
        Assert.Contains("new(\"quick-test\", \"Quick Test\", 6)", sheetCs, StringComparison.Ordinal);
        Assert.DoesNotContain("LocalAiTestSettingsPanel", sheetCs, StringComparison.Ordinal);
        Assert.DoesNotContain("LocalAiTestSettingsPanel", sheetXaml, StringComparison.Ordinal);
        Assert.Contains("QuickTestTabPanel", sheetXaml, StringComparison.Ordinal);
    }

    [Fact]
    public void StatusConsistency_PlainEnglishOfflineAlert_AndLocalGpuFallbackCard()
    {
        // 1. No confusing "fail-open to cloud" wording in workflow alerts
        string repoRoot = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", ".."));
        string coordCs = File.ReadAllText(Path.Combine(repoRoot, "local-aide", "monitor", "Services", "JStackWorkflowCoordinator.cs"));
        string treeCs = File.ReadAllText(Path.Combine(repoRoot, "local-aide", "monitor", "Controls", "WorkflowTreeControl.xaml.cs"));
        Assert.DoesNotContain("Routing fail-open to cloud", coordCs, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("FAIL-OPEN TO CLOUD", treeCs, StringComparison.OrdinalIgnoreCase);

        // 2. When ServerPC is offline, Workflow GPU card still surfaces local Host PC GPU from LatestLocalClusterStatus.Peers
        const string localWorkerJson = @"{
            ""active"": false,
            ""daemonOnline"": true,
            ""isCoordinator"": false,
            ""nodeMode"": ""host"",
            ""contributeHostHardware"": true,
            ""peers"": [{
                ""nodeId"": ""node-desktop-host"",
                ""hostName"": ""DESKTOP-HOST"",
                ""lanIp"": ""192.168.137.2"",
                ""contributeHostHardware"": true,
                ""linkClass"": ""wiredEthernet"",
                ""vramTotalMb"": 16303,
                ""gpus"": [{ ""index"": 0, ""name"": ""NVIDIA GeForce RTX 5080"", ""vramTotalMb"": 16303, ""vramFreeMb"": 14000 }]
            }]
        }";
        var localSnap = JsonSerializer.Deserialize<ClusterStatusSnapshot>(localWorkerJson, new JsonSerializerOptions
        {
            PropertyNameCaseInsensitive = true
        });
        var cards = WorkflowClusterGpuCard.BuildFromClusterStatus(localSnap);
        Assert.Single(cards);
        Assert.Equal("DESKTOP-HOST", cards[0].ComputerName);
        Assert.Equal("NVIDIA GeForce RTX 5080", cards[0].GpuName);
        Assert.Contains("Waiting for Main Server", cards[0].PreciseActivity);
    }

    [Fact]
    public void GgufHeaderInfo_RoundTripsAllStrataFieldsAndExtensionDataLosslessly()
    {
        const string rustJson = @"{
            ""ggufVersion"": 3,
            ""architecture"": ""deepseek4"",
            ""quantization"": ""IQ1_S"",
            ""blockCount"": 40,
            ""kvLayerCount"": 40,
            ""headCount"": 64,
            ""headCountKv"": 64,
            ""headDimK"": 192,
            ""headDimV"": 128,
            ""contextLength"": 131072,
            ""expertCount"": 384,
            ""expertUsedCount"": 6,
            ""embeddingLength"": 4096,
            ""expertSharedCount"": 1,
            ""encoderBlockCount"": 0,
            ""hasEngramTensors"": true,
            ""engramBytes"": 10737418240,
            ""engramTensorNames"": [""blk.0.engram.weight""],
            ""routedExpertBytes"": 214748364800,
            ""nonExpertBytes"": 15032385536,
            ""hasMtpTensors"": true,
            ""hasChatTemplate"": true,
            ""paramBillionsEst"": 219.5,
            ""leadingDenseBlockCount"": 1,
            ""kvLoraRank"": 512,
            ""ropeDim"": 64,
            ""hasSparseAttn"": true,
            ""hasPleTensors"": false,
            ""pleBytes"": 0,
            ""denseFfnBytes"": 1073741824,
            ""embdAndOutputBytes"": 2147483648,
            ""perLayer"": [{ ""layerIndex"": 0, ""nonExpertBytes"": 100 }],
            ""lookupSpans"": [{ ""name"": ""blk.0.engram.weight"", ""byteOffset"": 0, ""byteLen"": 1024 }],
            ""futureStrataField"": 42
        }";

        var parsed = JsonSerializer.Deserialize<GgufHeaderInfo>(rustJson);
        Assert.NotNull(parsed);
        Assert.True(parsed!.HasEngramTensors);
        Assert.Equal(10737418240UL, parsed.EngramBytes);
        Assert.Equal(512, parsed.KvLoraRank);
        Assert.Equal(64, parsed.RopeDim);
        Assert.Equal(214748364800UL, parsed.RoutedExpertBytes);
        Assert.Equal(15032385536UL, parsed.NonExpertBytes);

        string reserialized = JsonSerializer.Serialize(parsed);
        using var doc = JsonDocument.Parse(reserialized);
        Assert.True(doc.RootElement.GetProperty("hasEngramTensors").GetBoolean());
        Assert.Equal(10737418240UL, doc.RootElement.GetProperty("engramBytes").GetUInt64());
        Assert.Equal(512, doc.RootElement.GetProperty("kvLoraRank").GetInt32());
        Assert.Equal(42, doc.RootElement.GetProperty("futureStrataField").GetInt32());
        Assert.Equal(1, doc.RootElement.GetProperty("perLayer").GetArrayLength());
        Assert.Equal(1, doc.RootElement.GetProperty("lookupSpans").GetArrayLength());
    }

    [Fact]
    public void SettingsDisclosure_AndCompactCharts_CollapseAdvancedAndRenderAt44Px()
    {
        Exception? staEx = null;
        var thread = new Thread(() =>
        {
            try
            {
                var root = new System.Windows.Controls.StackPanel();
                var advExpander = new System.Windows.Controls.Expander { IsExpanded = true };
                LocalAideMonitor.Theming.SettingsDisclosure.SetIsAdvanced(advExpander, true);
                var innerPanel = new System.Windows.Controls.Border();
                LocalAideMonitor.Theming.SettingsDisclosure.SetIsAdvanced(innerPanel, true);
                root.Children.Add(advExpander);
                root.Children.Add(innerPanel);

                LocalAideMonitor.Theming.SettingsDisclosure.SetShowAdvanced(root, true);
                Assert.Equal(System.Windows.Visibility.Visible, advExpander.Visibility);
                Assert.Equal(System.Windows.Visibility.Visible, innerPanel.Visibility);

                // Second click off must collapse every advanced element AND close expanders
                LocalAideMonitor.Theming.SettingsDisclosure.SetShowAdvanced(root, false);
                Assert.Equal(System.Windows.Visibility.Collapsed, advExpander.Visibility);
                Assert.False(advExpander.IsExpanded);
                Assert.Equal(System.Windows.Visibility.Collapsed, innerPanel.Visibility);

                // Compact 44px GPU canvas must draw non-blank path geometry instead of bailing out
                var canvas = new System.Windows.Controls.Canvas { Width = 220, Height = 44 };
                canvas.Measure(new System.Windows.Size(220, 44));
                canvas.Arrange(new System.Windows.Rect(0, 0, 220, 44));
                LocalAideMonitor.Views.LocalChartRenderer.DrawHighFidelityChart(
                    root,
                    canvas,
                    new List<double> { 12.0, 48.0, 84.0 },
                    new List<double> { 50.0, 60.0, 72.0 },
                    100.0,
                    System.Windows.Media.Colors.DodgerBlue,
                    System.Windows.Media.Colors.MediumPurple,
                    "%");
                Assert.True(canvas.Children.Count > 6, $"Expected non-blank compact GPU chart elements, got {canvas.Children.Count}");

                // Training-domain venv error must be excluded by Inference GPU card domain filter
                Assert.True(ClusterTelemetryFormatter.IsTrainingDomainError(
                    "training",
                    "ERROR: Python venv not found at C:\\Users\\Jaydon\\oflo\\training\\.venv\\Scripts\\python.exe"));
                Assert.False(ClusterTelemetryFormatter.IsTrainingDomainError(
                    "inference",
                    "rpc-server connection refused on 192.168.0.49:50052"));
            }
            catch (Exception ex)
            {
                staEx = ex;
            }
        });
        thread.SetApartmentState(ApartmentState.STA);
        thread.Start();
        thread.Join();
        if (staEx != null)
            throw new Exception("STA UI regression check failed", staEx);
    }

    private sealed class LoopbackRerouteHandler : HttpMessageHandler
    {
        private readonly int _localPort;
        private readonly HttpClientHandler _inner = new();

        public LoopbackRerouteHandler(int localPort)
        {
            _localPort = localPort;
        }

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            var orig = request.RequestUri!;
            var builder = new UriBuilder(orig)
            {
                Host = "127.0.0.1",
                Port = _localPort
            };
            request.RequestUri = builder.Uri;
            return new HttpMessageInvoker(_inner).SendAsync(request, cancellationToken);
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing) _inner.Dispose();
            base.Dispose(disposing);
        }
    }
}
