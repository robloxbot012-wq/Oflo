using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.NetworkInformation;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Views.Settings;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class ConnectionResilienceOverhaulTests
{
    [Fact]
    public void LanAddressPolicy_ClassifyAdapterLinkClass_ParityWithRust_FiltersVpnsAndVirtuals_AndRecognizesUsbEthernet()
    {
        Assert.Equal((ClusterLinkClass.Unknown, true), LanAddressPolicy.ClassifyAdapterLinkClass(NetworkInterfaceType.Ethernet, "Wintun Userspace Tunnel", "Tailscale"));
        Assert.Equal((ClusterLinkClass.Unknown, true), LanAddressPolicy.ClassifyAdapterLinkClass(NetworkInterfaceType.Ethernet, "TAP-Windows Adapter V9", "OpenVPN"));
        Assert.Equal((ClusterLinkClass.Unknown, true), LanAddressPolicy.ClassifyAdapterLinkClass(NetworkInterfaceType.Ethernet, "NordLynx Tunnel", "NordLynx"));
        Assert.Equal((ClusterLinkClass.Unknown, true), LanAddressPolicy.ClassifyAdapterLinkClass(NetworkInterfaceType.Ethernet, "VirtualBox Host-Only Ethernet Adapter", "VirtualBox"));
        Assert.Equal((ClusterLinkClass.Unknown, true), LanAddressPolicy.ClassifyAdapterLinkClass(NetworkInterfaceType.Ethernet, "VMware Virtual Ethernet Adapter", "VMnet8"));
        Assert.Equal((ClusterLinkClass.Unknown, true), LanAddressPolicy.ClassifyAdapterLinkClass(NetworkInterfaceType.Ethernet, "Hyper-V Virtual Ethernet Adapter", "vEthernet (WSL)"));
        Assert.Equal((ClusterLinkClass.Unknown, true), LanAddressPolicy.ClassifyAdapterLinkClass(NetworkInterfaceType.Ethernet, "Bluetooth Device (Personal Area Network)", "Bluetooth"));

        Assert.Equal((ClusterLinkClass.Wifi, false), LanAddressPolicy.ClassifyAdapterLinkClass(NetworkInterfaceType.Wireless80211, "Intel(R) Wi-Fi 6E AX211 160MHz", "Wi-Fi"));
        Assert.Equal((ClusterLinkClass.WiredEthernet, false), LanAddressPolicy.ClassifyAdapterLinkClass(NetworkInterfaceType.GigabitEthernet, "Realtek Gaming 2.5GbE Family Controller", "Ethernet"));
        // USB-C / Thunderbolt Ethernet adapters sometimes surface as Unknown interface type on Windows.
        Assert.Equal((ClusterLinkClass.WiredEthernet, false), LanAddressPolicy.ClassifyAdapterLinkClass(NetworkInterfaceType.Unknown, "Realtek USB GbE Family Controller", "Ethernet 2"));
        Assert.Equal((ClusterLinkClass.WiredEthernet, false), LanAddressPolicy.ClassifyAdapterLinkClass(NetworkInterfaceType.Unknown, "Thunderbolt Networking", "Thunderbolt"));
    }

    [Fact]
    public void ClusterDaemonService_BuildLocalConfigPushDto_IncludesAllRedundantCoordinatorIps()
    {
        var cfg = OfloConfig.Default with
        {
            Role = OfloRole.Cluster,
            LanHost = new LanHostBinding("192.168.137.1", "MainServer", 11434, 11435, DateTimeOffset.UtcNow),
            Cluster = ClusterConfigDto.Default with
            {
                Enabled = true,
                NodeMode = ClusterMachineRole.Host,
                ManualPeerIps = new List<string> { "192.168.137.1", "192.168.1.50" }
            }
        };

        var dto = ClusterDaemonService.BuildLocalConfigPushDto(cfg, new[] { "169.254.10.1" });
        Assert.Equal("169.254.10.1", dto.CoordinatorIp);
        Assert.NotNull(dto.CoordinatorIps);
        Assert.Equal(new[] { "169.254.10.1", "192.168.137.1", "192.168.1.50" }, dto.CoordinatorIps);
    }

    [Fact]
    public async Task StatsPoller_MultiEndpointFailover_AndSplitBrainSelfHeal_AndHonestTransitions()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"oflo-conn-overhaul-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            var store = new OfloConfigStore(tmp);
            var cfg = OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                MachineName = "HOST-WORKSTATION",
                LanHost = new LanHostBinding("192.168.137.1", "MAIN-SERVER", 11434, 11435, DateTimeOffset.UtcNow),
                Cluster = ClusterConfigDto.Default with
                {
                    Enabled = true,
                    NodeMode = ClusterMachineRole.Host,
                    ContributeHostHardware = true,
                    NetworkLinkMode = ClusterNetworkLinkMode.Ethernet,
                    ManualPeerIps = new List<string> { "192.168.137.1", "192.168.1.50" }
                }
            };
            store.Save(cfg, projectCompatFiles: false);
            var sec = store.LoadSecrets();
            sec.PairedHostToken = new string('a', 64);
            store.SaveSecrets(sec);

            bool primaryUp = false;
            bool backupUp = true;
            var triedHosts = new List<string>();
            int healCount = 0;
            string? healedActiveIp = null;
            IReadOnlyList<string>? healedRoutes = null;

            using var poller = new StatsPoller(new TelemetryStore(tmp), store)
            {
                RemoteStatsFetcherOverride = (host, port, bearer, ct) =>
                {
                    triedHosts.Add(host);
                    if (host == "192.168.137.1" && primaryUp)
                    {
                        return Task.FromResult<StatsSnapshot?>(new StatsSnapshot
                        {
                            ServerOnline = true,
                            ServerHost = "MAIN-SERVER",
                            ServerLanIps = new List<string> { "192.168.137.1", "192.168.1.50" },
                            Gpu = new GpuInfo { Available = true, Name = "RTX PRO 4000", VramTotalMb = 24000 }
                        });
                    }
                    if (host == "192.168.1.50" && backupUp)
                    {
                        return Task.FromResult<StatsSnapshot?>(new StatsSnapshot
                        {
                            ServerOnline = true,
                            ServerHost = "MAIN-SERVER",
                            ServerLanIps = new List<string> { "192.168.137.1", "192.168.1.50" },
                            Gpu = new GpuInfo { Available = true, Name = "RTX PRO 4000", VramTotalMb = 24000 }
                        });
                    }
                    return Task.FromResult<StatsSnapshot?>(null);
                },
                RemotePairStatusCheckerOverride = (host, port, bearer, ct) =>
                    Task.FromResult<int?>(host == "192.168.1.50" && backupUp ? 200 : 0),
                SplitBrainSelfHealOverride = (activeIp, routes, ct) =>
                {
                    healCount++;
                    healedActiveIp = activeIp;
                    healedRoutes = routes;
                    return Task.FromResult(true);
                }
            };

            // 1. Primary Ethernet IP down, Wi-Fi backup IP up -> seamlessly fails over to 192.168.1.50!
            //    Because Server has NOT yet confirmed this PC's active cluster lease (split-brain!),
            //    1st poll enters Connecting, 2nd poll enters Degraded and triggers SplitBrainSelfHeal!
            await poller.PollOnceAsync();
            Assert.Equal("192.168.1.50", poller.ActiveServerHost);
            Assert.Contains("192.168.137.1", triedHosts);
            Assert.Contains("192.168.1.50", triedHosts);
            Assert.True(poller.LatestConnectionHealth.MonitorReachable);
            Assert.False(poller.LatestConnectionHealth.ClusterLeaseConfirmed);
            Assert.Equal(ClusterConnectionState.Connecting, poller.LatestConnectionHealth.State);

            await poller.PollOnceAsync();
            Assert.Equal(ClusterConnectionState.Degraded, poller.LatestConnectionHealth.State);
            Assert.Equal(1, healCount);
            Assert.Equal("192.168.1.50", healedActiveIp);
            Assert.NotNull(healedRoutes);
            Assert.Contains("192.168.1.50", healedRoutes!);
            Assert.Contains("192.168.137.1", healedRoutes!);

            // 2. Once Server confirms this machine's active lease, connection transitions to Connected!
            poller.LatestClusterStatus = new ClusterStatusSnapshot
            {
                DaemonOnline = true,
                Leases = new List<ClusterLeaseRecordDto>
                {
                    new()
                    {
                        NodeId = StatsPoller.BuildLocalHostNodeId(cfg),
                        LeaseState = ClusterLeaseState.Active,
                        Capability = new ClusterNodeCapabilityDto
                        {
                            NodeId = StatsPoller.BuildLocalHostNodeId(cfg),
                            HostName = "HOST-WORKSTATION",
                            Online = true
                        }
                    }
                }
            };
            await poller.PollOnceAsync();
            Assert.True(poller.LatestConnectionHealth.ClusterLeaseConfirmed);
            Assert.Equal(ClusterConnectionState.Connected, poller.LatestConnectionHealth.State);

            // 3. Both endpoints go down -> 1st/2nd miss shows Reconnecting, 3rd miss transitions to Disconnected!
            backupUp = false;
            await poller.PollOnceAsync();
            Assert.Equal(ClusterConnectionState.Reconnecting, poller.LatestConnectionHealth.State);
            await poller.PollOnceAsync();
            Assert.Equal(ClusterConnectionState.Reconnecting, poller.LatestConnectionHealth.State);
            await poller.PollOnceAsync();
            Assert.Equal(ClusterConnectionState.Disconnected, poller.LatestConnectionHealth.State);
            Assert.False(poller.LatestConnectionHealth.MonitorReachable);
        }
        finally
        {
            try { Directory.Delete(tmp, true); } catch { }
        }
    }

    [Fact]
    public void NetworkClusterSettingsPanel_FormatPairedServerBanner_NeverLiesConnectedWhenOfflineOrDegraded()
    {
        var cfg = OfloConfig.Default with
        {
            Role = OfloRole.Cluster,
            LanHost = new LanHostBinding("192.168.137.1", "MAIN-SERVER", 11434, 11435, DateTimeOffset.UtcNow)
        };

        var (connText, connTone) = NetworkClusterSettingsPanel.FormatPairedServerBanner(cfg, new ConnectionHealthSnapshot
        {
            State = ClusterConnectionState.Connected,
            HostName = "MAIN-SERVER",
            ActiveServerIp = "192.168.137.1",
            ActiveMonitorPort = 11435,
            ActiveLinkClass = "Direct Ethernet",
            LastRttMs = 1.4,
            CandidateEndpoints = new[] { "192.168.137.1", "192.168.1.50" }
        });
        Assert.Contains("CONNECTED TO MAIN SERVER PC", connText);
        Assert.Contains("2 redundant links", connText);
        Assert.Equal("SignalLocal", connTone);

        var (degText, degTone) = NetworkClusterSettingsPanel.FormatPairedServerBanner(cfg, new ConnectionHealthSnapshot
        {
            State = ClusterConnectionState.Degraded,
            HostName = "MAIN-SERVER",
            ActiveServerIp = "192.168.1.50",
            ActiveMonitorPort = 11435
        });
        Assert.DoesNotContain("CONNECTED TO MAIN SERVER PC", degText);
        Assert.Contains("SYNCING CLUSTER WORKER", degText);
        Assert.Equal("SignalWarning", degTone);

        var (offText, offTone) = NetworkClusterSettingsPanel.FormatPairedServerBanner(cfg, new ConnectionHealthSnapshot
        {
            State = ClusterConnectionState.Disconnected,
            HostName = "MAIN-SERVER",
            ActiveServerIp = "192.168.137.1",
            ActiveMonitorPort = 11435
        });
        Assert.Contains("OFFLINE", offText);
        Assert.Equal("SignalDanger", offTone);

        var (authText, authTone) = NetworkClusterSettingsPanel.FormatPairedServerBanner(cfg, new ConnectionHealthSnapshot
        {
            State = ClusterConnectionState.AuthRejected,
            HostName = "MAIN-SERVER",
            ActiveServerIp = "192.168.137.1",
            ActiveMonitorPort = 11435
        });
        Assert.Contains("TOKEN REJECTED", authText);
        Assert.Equal("SignalDanger", authTone);
    }

    [Fact]
    public void ClusterStatusSnapshot_DeserializesCoordinatorConnectionErrorKind_CamelAndSnake()
    {
        const string camel = @"{
            ""active"": true,
            ""daemonOnline"": true,
            ""connectionState"": ""disconnected"",
            ""connectionErrorKind"": ""connection_refused"",
            ""activeCoordinatorUrl"": ""http://192.168.1.50:11438"",
            ""clusterErrors"": [
                { ""nodeId"": ""host-1"", ""code"": ""timeout"", ""message"": """" },
                { ""node_id"": ""worker-2"", ""error_kind"": ""network_unreachable"", ""message"": """" }
            ]
        }";
        var camelParsed = JsonSerializer.Deserialize<ClusterStatusSnapshot>(camel);
        Assert.NotNull(camelParsed);
        Assert.Equal(ClusterConnectionState.Disconnected, camelParsed!.ConnectionState);
        Assert.Equal(ClusterConnectionErrorKind.ConnectionRefused, camelParsed.ConnectionErrorKind);
        Assert.Equal(2, camelParsed.ClusterErrors.Count);
        Assert.Contains("heartbeat timed out", camelParsed.ClusterErrors[0], StringComparison.OrdinalIgnoreCase);
        Assert.Contains("unreachable", camelParsed.ClusterErrors[1], StringComparison.OrdinalIgnoreCase);

        const string snake = @"{
            ""active"": true,
            ""connection_state"": ""reconnecting"",
            ""connection_error_kind"": ""timeout""
        }";
        var snakeParsed = JsonSerializer.Deserialize<ClusterStatusSnapshot>(snake);
        Assert.NotNull(snakeParsed);
        Assert.Equal(ClusterConnectionState.Reconnecting, snakeParsed!.ConnectionState);
        Assert.Equal(ClusterConnectionErrorKind.Timeout, snakeParsed.ConnectionErrorKind);

        string? line = ClusterConnectionErrors.FormatFromSnapshot(camelParsed);
        Assert.False(string.IsNullOrWhiteSpace(line));
        Assert.Contains("connection refused", line, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("192.168.1.50", line);
    }

    [Fact]
    public void ClusterConnectionErrors_FormatHealthBanner_DistinguishesTimeoutRefusedAndUnreachable()
    {
        string timeout = ClusterConnectionErrors.FormatHealthBanner(new ConnectionHealthSnapshot
        {
            State = ClusterConnectionState.Reconnecting,
            ErrorKind = ClusterConnectionErrorKind.Timeout,
            ActiveServerIp = "192.168.1.50",
            MonitorReachable = true
        })!;
        Assert.Contains("OFLO_ERR_RPC_TIMEOUT", timeout);
        Assert.Contains("timed out", timeout, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("192.168.1.50", timeout);

        string refused = ClusterConnectionErrors.FormatHealthBanner(new ConnectionHealthSnapshot
        {
            State = ClusterConnectionState.Disconnected,
            ErrorKind = ClusterConnectionErrorKind.ConnectionRefused,
            ActiveServerIp = "192.168.1.50",
            MonitorReachable = true
        })!;
        Assert.Contains("OFLO_ERR_RPC_DISCONNECTED", refused);
        Assert.Contains("refused", refused, StringComparison.OrdinalIgnoreCase);

        string offline = ClusterConnectionErrors.FormatHealthBanner(new ConnectionHealthSnapshot
        {
            State = ClusterConnectionState.Disconnected,
            ActiveServerIp = "192.168.1.50"
        })!;
        Assert.Contains("OFLO_ERR_RPC_DISCONNECTED", offline);
        Assert.Contains("unreachable", offline, StringComparison.OrdinalIgnoreCase);

        var (banner, tone) = NetworkClusterSettingsPanel.FormatPairedServerBanner(
            OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                LanHost = new LanHostBinding("192.168.1.50", "MAIN-SERVER", 11434, 11435, DateTimeOffset.UtcNow)
            },
            new ConnectionHealthSnapshot
            {
                State = ClusterConnectionState.Disconnected,
                ErrorKind = ClusterConnectionErrorKind.Timeout,
                HostName = "MAIN-SERVER",
                ActiveServerIp = "192.168.1.50",
                ActiveMonitorPort = 11435,
                MonitorReachable = true
            });
        Assert.Contains("COORDINATOR CONNECTION FAILED", banner);
        Assert.Contains("timed out", banner, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("CONNECTED TO MAIN SERVER PC", banner);
        Assert.Equal("SignalDanger", tone);
    }

    [Fact]
    public async Task StatsPoller_OverlaysCoordinatorHeartbeatError_OnConnectedMonitor()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"oflo-coord-err-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            var store = new OfloConfigStore(tmp);
            var cfg = OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                MachineName = "HOST-WORKSTATION",
                LanHost = new LanHostBinding("192.168.1.50", "MAIN-SERVER", 11434, 11435, DateTimeOffset.UtcNow),
                Cluster = ClusterConfigDto.Default with
                {
                    Enabled = true,
                    NodeMode = ClusterMachineRole.Host,
                    ContributeHostHardware = true,
                    NetworkLinkMode = ClusterNetworkLinkMode.Ethernet,
                    ManualPeerIps = new List<string> { "192.168.1.50" }
                }
            };
            store.Save(cfg, projectCompatFiles: false);
            var sec = store.LoadSecrets();
            sec.PairedHostToken = new string('a', 64);
            store.SaveSecrets(sec);

            using var poller = new StatsPoller(new TelemetryStore(tmp), store)
            {
                RemoteStatsFetcherOverride = (host, port, bearer, ct) =>
                    Task.FromResult<StatsSnapshot?>(new StatsSnapshot
                    {
                        ServerOnline = true,
                        ServerHost = "MAIN-SERVER",
                        ServerLanIps = new List<string> { "192.168.1.50" },
                        Gpu = new GpuInfo { Available = true, Name = "RTX PRO 4000", VramTotalMb = 24000 }
                    }),
                RemotePairStatusCheckerOverride = (host, port, bearer, ct) => Task.FromResult<int?>(200)
            };

            poller.LatestClusterStatus = new ClusterStatusSnapshot
            {
                Active = true,
                DaemonOnline = true,
                ContributingNodes = new List<ContributingGpuNodeDto>
                {
                    new()
                    {
                        NodeId = StatsPoller.BuildLocalHostNodeId(cfg),
                        MachineName = "HOST-WORKSTATION",
                        Role = "host",
                        Online = true
                    }
                }
            };
            poller.LatestLocalClusterStatus = new ClusterStatusSnapshot
            {
                Active = true,
                DaemonOnline = true,
                IsCoordinator = false,
                ConnectionState = ClusterConnectionState.Disconnected,
                ConnectionErrorKind = ClusterConnectionErrorKind.ConnectionRefused,
                ActiveCoordinatorUrl = "http://192.168.1.50:11438"
            };

            await poller.PollOnceAsync();
            Assert.True(poller.LatestConnectionHealth.MonitorReachable);
            Assert.Equal(ClusterConnectionState.Disconnected, poller.LatestConnectionHealth.State);
            Assert.Equal(ClusterConnectionErrorKind.ConnectionRefused, poller.LatestConnectionHealth.ErrorKind);
            Assert.Contains("refused", poller.LatestConnectionHealth.LastError, StringComparison.OrdinalIgnoreCase);
            Assert.DoesNotContain("CONNECTED", NetworkClusterSettingsPanel.FormatPairedServerBanner(cfg, poller.LatestConnectionHealth).Text);
        }
        finally
        {
            try { Directory.Delete(tmp, true); } catch { }
        }
    }

    [Fact]
    public void LanPairingManager_ClaimPin_IncludesMultiNicLanIps_InResponse()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"oflo-pair-lanips-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            var store = new OfloConfigStore(tmp);
            store.Save(OfloConfig.Default with { Role = OfloRole.Cluster, MachineName = "SERVER-MULTI" }, projectCompatFiles: false);
            var mgr = new LanPairingManager(store);
            var started = mgr.StartPairing(routerPort: 11434, monitorPort: 11435);
            var claim = mgr.ClaimPin(IPAddress.Loopback, started.Pin, "CLIENT-PC");
            Assert.Equal(PairClaimOutcome.Success, claim.Outcome);
            Assert.NotNull(claim.Response);
            Assert.NotNull(claim.Response!.LanIps);
            Assert.Contains(claim.Response.LanIp, claim.Response.LanIps!);
        }
        finally
        {
            try { Directory.Delete(tmp, true); } catch { }
        }
    }

    private sealed class FixedStatusHttpHandler : System.Net.Http.HttpMessageHandler
    {
        public HttpStatusCode StatusCode { get; set; } = HttpStatusCode.Unauthorized;
        public string ResponseBody { get; set; } = "{\"ok\":false,\"error\":\"invalid_bearer_token\"}";

        protected override Task<System.Net.Http.HttpResponseMessage> SendAsync(
            System.Net.Http.HttpRequestMessage request,
            CancellationToken cancellationToken)
        {
            var resp = new System.Net.Http.HttpResponseMessage(StatusCode)
            {
                Content = new System.Net.Http.StringContent(ResponseBody, System.Text.Encoding.UTF8, "application/json")
            };
            return Task.FromResult(resp);
        }
    }

    [Fact]
    public async Task StatsPoller_NotifyHostContribution_Transient401DoesNotUnpair_ExplicitRevokeUnpairsImmediately()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"oflo-401-grace-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            var store = new OfloConfigStore(tmp);
            var cfg = OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                MachineName = "HOST-WORKSTATION",
                LanHost = new LanHostBinding("192.168.0.101", "SERVERPC", 11434, 11435, DateTimeOffset.UtcNow),
                Cluster = ClusterConfigDto.Default with
                {
                    Enabled = true,
                    NodeMode = ClusterMachineRole.Host,
                    ContributeHostHardware = true,
                    NetworkLinkMode = ClusterNetworkLinkMode.Ethernet,
                    ManualPeerIps = new List<string> { "192.168.0.101" }
                }
            };
            store.Save(cfg, projectCompatFiles: false);
            var sec = store.LoadSecrets();
            sec.PairedHostToken = new string('a', 64);
            store.SaveSecrets(sec);

            var handler = new FixedStatusHttpHandler();
            using var http = new System.Net.Http.HttpClient(handler);
            using var ctrl = new OfloControlClient(store, http);
            using var poller = new StatsPoller(new TelemetryStore(tmp), store, ctrl);

            // 1. Server PC initializing (host_token_not_configured) -> MUST stay paired!
            handler.ResponseBody = "{\"ok\":false,\"error\":\"host_token_not_configured\"}";
            await poller.NotifyHostContributionChangedAsync(cfg, CancellationToken.None);
            Assert.NotNull(store.Load().LanHost);

            // 2. Single transient invalid_bearer_token during update restart -> MUST stay paired!
            handler.ResponseBody = "{\"ok\":false,\"error\":\"invalid_bearer_token\"}";
            await poller.NotifyHostContributionChangedAsync(cfg, CancellationToken.None);
            Assert.NotNull(store.Load().LanHost);
            Assert.False(string.IsNullOrEmpty(store.LoadSecrets().PairedHostToken));

            // 3. Explicit revocation (client_unpaired) -> MUST unpair immediately!
            handler.ResponseBody = "{\"ok\":false,\"error\":\"client_unpaired\"}";
            await poller.NotifyHostContributionChangedAsync(cfg, CancellationToken.None);
            Assert.Null(store.Load().LanHost);
            Assert.Equal("", store.LoadSecrets().PairedHostToken);
        }
        finally
        {
            try { Directory.Delete(tmp, true); } catch { }
        }
    }
}
