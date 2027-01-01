using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Views.Settings;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class HostAndEthernetModeTests
{
    private static string CreateTempDir(string tag)
    {
        string dir = Path.Combine(Path.GetTempPath(), $"oflo-host-eth-{tag}-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        return dir;
    }

    private sealed class LoopbackRewriteHandler : HttpMessageHandler
    {
        private readonly string _expectedHost;
        private readonly int _targetLoopbackPort;
        private readonly HttpClient _inner = new();

        public LoopbackRewriteHandler(string expectedHost, int targetLoopbackPort)
        {
            _expectedHost = expectedHost;
            _targetLoopbackPort = targetLoopbackPort;
        }

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            var uri = request.RequestUri!;
            Assert.Equal(_expectedHost, uri.Host);

            var rewritten = new UriBuilder(uri)
            {
                Host = "127.0.0.1",
                Port = _targetLoopbackPort
            }.Uri;

            using var fwd = new HttpRequestMessage(request.Method, rewritten);
            if (request.Content != null)
            {
                byte[] bytes = await request.Content.ReadAsByteArrayAsync(cancellationToken);
                fwd.Content = new ByteArrayContent(bytes);
                if (request.Content.Headers.ContentType != null)
                    fwd.Content.Headers.ContentType = request.Content.Headers.ContentType;
            }
            foreach (var h in request.Headers)
                fwd.Headers.TryAddWithoutValidation(h.Key, h.Value);

            return await _inner.SendAsync(fwd, cancellationToken);
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing) _inner.Dispose();
            base.Dispose(disposing);
        }
    }

    private sealed class StubHttpHandler : HttpMessageHandler
    {
        private readonly Func<HttpRequestMessage, HttpResponseMessage> _fn;
        public StubHttpHandler(Func<HttpRequestMessage, HttpResponseMessage> fn) => _fn = fn;

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
            => Task.FromResult(_fn(request));
    }

    [Fact]
    public void LanDiscoveryService_ResolveLinkPolicy_ConsistentAcrossHostClientClusterAndSwitchWifi()
    {
        // Standalone always disables wired link-local
        var solo = OfloConfig.Default with { Role = OfloRole.Standalone };
        Assert.Equal((false, false, false), LanDiscoveryService.ResolveLinkPolicy(solo));

        // Host, Client, Cluster in Auto and EthernetDirect all allow wired 169.254.0.0/16
        foreach (var role in new[] { OfloRole.Host, OfloRole.Client, OfloRole.Cluster })
        {
            var autoCfg = OfloConfig.Default with
            {
                Role = role,
                NetworkLinkMode = ClusterNetworkLinkMode.Lan,
                Cluster = ClusterConfigDto.Default with { TransportMode = ClusterTransportMode.Auto }
            };
            var (autoLl, autoEth, autoWifi) = LanDiscoveryService.ResolveLinkPolicy(autoCfg);
            Assert.True(autoLl);
            Assert.False(autoEth);
            Assert.False(autoWifi);

            var ethDirectCfg = OfloConfig.Default with
            {
                Role = role,
                NetworkLinkMode = ClusterNetworkLinkMode.Ethernet,
                Cluster = ClusterConfigDto.Default with { TransportMode = ClusterTransportMode.EthernetDirect }
            };
            Assert.Equal((true, true, false), LanDiscoveryService.ResolveLinkPolicy(ethDirectCfg));

            // EthernetSwitch MUST disable 169.254.0.0/16 even when NetworkLinkMode is Ethernet
            var ethSwitchCfg = OfloConfig.Default with
            {
                Role = role,
                NetworkLinkMode = ClusterNetworkLinkMode.Ethernet,
                Cluster = ClusterConfigDto.Default with { TransportMode = ClusterTransportMode.EthernetSwitch }
            };
            Assert.Equal((false, true, false), LanDiscoveryService.ResolveLinkPolicy(ethSwitchCfg));
            Assert.False(OfloConfigStore.AllowsWiredLinkLocal(ethSwitchCfg));

            // WifiLan MUST disable 169.254.0.0/16 and set wifiOnly=true
            var wifiCfg = OfloConfig.Default with
            {
                Role = role,
                NetworkLinkMode = ClusterNetworkLinkMode.Wifi,
                Cluster = ClusterConfigDto.Default with { TransportMode = ClusterTransportMode.WifiLan }
            };
            Assert.Equal((false, false, true), LanDiscoveryService.ResolveLinkPolicy(wifiCfg));
        }

        // SelectMatchingLocalLanIp must reject 169.254.x.x in Wi-Fi-only mode
        Assert.Equal(
            "",
            LanDiscoveryService.SelectMatchingLocalLanIp(
                IPAddress.Parse("169.254.44.10"),
                allowWiredLinkLocal: false,
                ethernetOnly: false,
                wifiOnly: true));

        // Switching a paired 169.254 host onto EthernetSwitch must drop the link-local LanHost.
        string switchDir = CreateTempDir("eth-switch-sanitize");
        try
        {
            var store = new OfloConfigStore(switchDir);
            var savedDirect = store.Save(OfloConfig.Default with
            {
                Role = OfloRole.Client,
                NetworkLinkMode = ClusterNetworkLinkMode.Ethernet,
                LanHost = new LanHostBinding("169.254.44.10", "GPU-SERVER-ETH", 11434, 11435, DateTimeOffset.UtcNow),
                Cluster = ClusterConfigDto.Default with { TransportMode = ClusterTransportMode.EthernetDirect }
            }, projectCompatFiles: false);
            Assert.NotNull(savedDirect.LanHost);

            var savedSwitch = store.Save(savedDirect with
            {
                Cluster = savedDirect.Cluster with { TransportMode = ClusterTransportMode.EthernetSwitch }
            }, projectCompatFiles: false);
            Assert.Equal(ClusterTransportMode.EthernetSwitch, savedSwitch.Cluster.TransportMode);
            Assert.Null(savedSwitch.LanHost);
            Assert.Equal(EngineTargetMode.ClientUnpaired, OfloConfigStore.ResolveEngineTargetMode(savedSwitch));
        }
        finally
        {
            try { Directory.Delete(switchDir, true); } catch { }
        }
    }

    [Fact]
    public async Task HostMode_LanStatsServer_BindsAllInterfaces_ServesModelsAndStatus_EnforcesDirectEthernetAndTriggersFirewall()
    {
        string tempDir = CreateTempDir("host-server");
        try
        {
            var cfgStore = new OfloConfigStore(tempDir, repoRootOverride: tempDir);
            string token = cfgStore.EnsureHostAuthToken();
            cfgStore.Save(OfloConfig.Default with
            {
                Role = OfloRole.Host,
                MachineName = "HOST-RIG-5090",
                NetworkLinkMode = ClusterNetworkLinkMode.Ethernet,
                ActiveModel = OfloConfig.Default.ActiveModel with { Tag = "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S" },
                Cluster = ClusterConfigDto.Default with
                {
                    Enabled = false,
                    TransportMode = ClusterTransportMode.EthernetDirect
                }
            }, projectCompatFiles: false);

            var store = new TelemetryStore(tempDir);
            var pairing = new LanPairingManager(cfgStore);
            var catalog = new GgufModelCatalog(cfgStore) { ModelDirsOverride = Array.Empty<string>() };

            bool probeHealthy = false;
            int firewallCalls = 0;
            var firewallTriggered = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            IPAddress? simulatedPeer = IPAddress.Loopback;
            bool simulatedWiredNic = true;

            using var server = new LanStatsServer(
                store,
                port: 0,
                enableBackgroundServices: false,
                ofloConfigStore: cfgStore,
                pairingManager: pairing,
                modelCatalog: catalog)
            {
                InferenceHealthProbeOverride = _ => Task.FromResult(probeHealthy),
                FirewallEnsureOverride = () =>
                {
                    Interlocked.Increment(ref firewallCalls);
                    firewallTriggered.TrySetResult(true);
                    return Task.CompletedTask;
                },
                RemoteIpResolverOverride = _ => simulatedPeer,
                PhysicalWiredNicCheckOverride = _ => simulatedWiredNic
            };

            server.Start();
            await Task.Delay(120);
            Assert.True(server.IsRunning);
            Assert.True(server.BoundPort > 0);
            Assert.True(await Task.WhenAny(firewallTriggered.Task, Task.Delay(1500)) == firewallTriggered.Task);
            Assert.Equal(1, Volatile.Read(ref firewallCalls));

            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(5) };

            async Task<(HttpStatusCode Status, string Body)> GetAsync(string path, string? bearer = null)
            {
                using var req = new HttpRequestMessage(HttpMethod.Get, $"http://127.0.0.1:{server.BoundPort}{path}");
                if (!string.IsNullOrWhiteSpace(bearer))
                    req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", bearer);
                using var resp = await http.SendAsync(req);
                return (resp.StatusCode, await resp.Content.ReadAsStringAsync());
            }

            // 1. Loopback GET /oflo/status reflects truthful routerHealthy=false when probe fails
            simulatedPeer = IPAddress.Loopback;
            var (st1, body1) = await GetAsync("/oflo/status");
            Assert.Equal(HttpStatusCode.OK, st1);
            var status1 = JsonSerializer.Deserialize<OfloHostStatusResponse>(body1);
            Assert.NotNull(status1);
            Assert.True(status1!.Ok);
            Assert.Equal(OfloRole.Host, status1.Role);
            Assert.Equal("0.0.0.0", status1.BoundAddress);
            Assert.Equal(server.BoundPort, status1.MonitorPort);
            Assert.Equal(11434, status1.RouterPort);
            Assert.Equal("gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S", status1.ActiveModel);
            Assert.False(status1.RouterHealthy);
            Assert.True(status1.AllowWiredLinkLocal);

            // 2. Direct Ethernet 169.254.44.9 without Bearer -> 401; with Bearer -> 200 on /oflo/status & /oflo/models
            probeHealthy = true;
            simulatedPeer = IPAddress.Parse("169.254.44.9");
            simulatedWiredNic = true;

            var (stNoAuth, _) = await GetAsync("/oflo/status", bearer: null);
            Assert.Equal(HttpStatusCode.Unauthorized, stNoAuth);

            var (stEthStatus, bodyEthStatus) = await GetAsync("/oflo/status", bearer: token);
            Assert.Equal(HttpStatusCode.OK, stEthStatus);
            var status2 = JsonSerializer.Deserialize<OfloHostStatusResponse>(bodyEthStatus);
            Assert.NotNull(status2);
            Assert.True(status2!.RouterHealthy);
            Assert.True(status2.ServerOnline);

            var (stEthModels, bodyEthModels) = await GetAsync("/oflo/models", bearer: token);
            Assert.Equal(HttpStatusCode.OK, stEthModels);
            Assert.Contains("gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S", bodyEthModels);

            // 3. Non-wired 169.254.44.9 -> 403 Forbidden
            simulatedWiredNic = false;
            var (stNonWired, _) = await GetAsync("/oflo/status", bearer: token);
            Assert.Equal(HttpStatusCode.Forbidden, stNonWired);

            // 4. EthernetSwitch & WifiLan modes reject 169.254.44.9 even on wired NIC -> 403 Forbidden
            simulatedWiredNic = true;
            cfgStore.Save(cfgStore.Load() with
            {
                Cluster = cfgStore.Load().Cluster with { TransportMode = ClusterTransportMode.EthernetSwitch }
            }, projectCompatFiles: false);
            var (stSwitch, _) = await GetAsync("/oflo/status", bearer: token);
            Assert.Equal(HttpStatusCode.Forbidden, stSwitch);

            cfgStore.Save(cfgStore.Load() with
            {
                NetworkLinkMode = ClusterNetworkLinkMode.Wifi,
                Cluster = cfgStore.Load().Cluster with { TransportMode = ClusterTransportMode.WifiLan }
            }, projectCompatFiles: false);
            var (stWifi, _) = await GetAsync("/oflo/status", bearer: token);
            Assert.Equal(HttpStatusCode.Forbidden, stWifi);

            // 5. Tailscale & Public IPs ALWAYS return 403 Forbidden even in Host EthernetDirect mode
            cfgStore.Save(cfgStore.Load() with
            {
                NetworkLinkMode = ClusterNetworkLinkMode.Ethernet,
                Cluster = cfgStore.Load().Cluster with { TransportMode = ClusterTransportMode.EthernetDirect }
            }, projectCompatFiles: false);

            simulatedPeer = IPAddress.Parse("100.64.5.10");
            Assert.Equal(HttpStatusCode.Forbidden, (await GetAsync("/oflo/status", bearer: token)).Status);
            simulatedPeer = IPAddress.Parse("8.8.8.8");
            Assert.Equal(HttpStatusCode.Forbidden, (await GetAsync("/oflo/status", bearer: token)).Status);
        }
        finally
        {
            try { Directory.Delete(tempDir, true); } catch { }
        }
    }

    [Fact]
    public async Task HostMode_DirectEthernet169254_PinPairingHandshake_UpgradesClientLinkPolicyAndSupportsStatusAndUnpair()
    {
        string serverDir = CreateTempDir("pair-srv");
        string clientDir = CreateTempDir("pair-cli");
        try
        {
            var serverStore = new OfloConfigStore(serverDir, repoRootOverride: serverDir);
            serverStore.Save(OfloConfig.Default with
            {
                Role = OfloRole.Host,
                MachineName = "SERVER-ETH-HOST",
                NetworkLinkMode = ClusterNetworkLinkMode.Ethernet,
                Cluster = ClusterConfigDto.Default with { TransportMode = ClusterTransportMode.EthernetDirect }
            }, projectCompatFiles: false);

            var pairing = new LanPairingManager(serverStore);
            var startResp = pairing.StartPairing(routerPort: 11434, monitorPort: 11435);
            Assert.Equal("SERVER-ETH-HOST", startResp.HostName);
            Assert.Equal(6, startResp.Pin.Length);

            using var server = new LanStatsServer(
                new TelemetryStore(serverDir),
                port: 0,
                enableBackgroundServices: false,
                ofloConfigStore: serverStore,
                pairingManager: pairing)
            {
                InferenceHealthProbeOverride = _ => Task.FromResult(true),
                RemoteIpResolverOverride = _ => IPAddress.Parse("169.254.44.20"),
                PhysicalWiredNicCheckOverride = _ => true
            };
            server.Start();
            await Task.Delay(120);

            // Client starts in WifiLan mode where link-local was disabled — pairing over 169.254.44.10
            // MUST persist EthernetDirect/Ethernet so subsequent Client control-plane calls succeed!
            var clientStore = new OfloConfigStore(clientDir, repoRootOverride: clientDir);
            clientStore.Save(OfloConfig.Default with
            {
                Role = OfloRole.Standalone,
                MachineName = "CLIENT-LAPTOP",
                NetworkLinkMode = ClusterNetworkLinkMode.Wifi,
                Cluster = ClusterConfigDto.Default with { TransportMode = ClusterTransportMode.WifiLan }
            }, projectCompatFiles: false);

            Assert.False(OfloControlClient.TryBuildValidatedBaseUri("169.254.44.10", server.BoundPort, allowEthernetDirectLinkLocal: false, out _, out _));
            Assert.True(OfloControlClient.TryBuildValidatedBaseUri("169.254.44.10", server.BoundPort, allowEthernetDirectLinkLocal: true, out var directUri, out _));
            Assert.Equal($"http://169.254.44.10:{server.BoundPort}/", directUri!.ToString());

            using var handler = new LoopbackRewriteHandler("169.254.44.10", server.BoundPort);
            using var httpClient = new HttpClient(handler);
            using var ctrl = new OfloControlClient(clientStore, httpClient);

            var claimRes = await ctrl.ClaimPairAsync(
                "169.254.44.10",
                startResp.Pin,
                "CLIENT-LAPTOP",
                monitorPort: server.BoundPort,
                persistToStore: true,
                allowEthernetDirectLinkLocal: true,
                preserveClusterRole: false);
            Assert.True(claimRes.Ok, claimRes.Error);

            var savedClient = clientStore.Load();
            Assert.Equal(OfloRole.Client, savedClient.Role);
            Assert.NotNull(savedClient.LanHost);
            Assert.Equal("169.254.44.10", savedClient.LanHost!.Ip);
            Assert.Equal(ClusterNetworkLinkMode.Ethernet, savedClient.NetworkLinkMode);
            Assert.Equal(ClusterTransportMode.EthernetDirect, savedClient.Cluster.TransportMode);
            Assert.Equal(EngineTargetMode.ClientPaired, OfloConfigStore.ResolveEngineTargetMode(savedClient));

            // Subsequent /oflo/status and /oflo/pair/status succeed with zero manual overrides!
            var statusRes = await ctrl.GetStatusAsync();
            Assert.True(statusRes.Ok, statusRes.Error);
            Assert.Equal("SERVER-ETH-HOST", statusRes.Data!.HostName);
            Assert.True(statusRes.Data.RouterHealthy);

            var pairSt = await ctrl.CheckPairStatusAsync("169.254.44.10", server.BoundPort);
            Assert.True(pairSt.Ok, pairSt.Error);
            Assert.True(pairSt.Data!.Paired);

            // Unpair handshake removes client on Host immediately
            var unpairRes = await ctrl.NotifyUnpairAsync("169.254.44.10", server.BoundPort, clientName: "CLIENT-LAPTOP");
            Assert.True(unpairRes.Ok, unpairRes.Error);
            Assert.Empty(pairing.GetPairedClients());
        }
        finally
        {
            try { Directory.Delete(serverDir, true); } catch { }
            try { Directory.Delete(clientDir, true); } catch { }
        }
    }

    [Fact]
    public async Task OfloControlClient_ProbeInferenceRouterHealthAsync_Truthful503RejectsAndNeverProbesOllamaApiTags()
    {
        // 1. 503 on /v1/health MUST return false immediately (never fall through to /health or /api/tags!)
        int calls = 0;
        using (var http = new HttpClient(new StubHttpHandler(req =>
        {
            calls++;
            return req.RequestUri!.AbsolutePath is "/v1/health" or "/router/health"
                ? new HttpResponseMessage(HttpStatusCode.ServiceUnavailable)
                : new HttpResponseMessage(HttpStatusCode.OK);
        })))
        {
            Assert.False(await OfloControlClient.ProbeInferenceRouterHealthAsync("192.168.1.50", 11434, httpOverride: http));
            Assert.Equal(1, calls);
        }

        // 2. 404 on /v1/health & /router/health -> 200 on /health (direct oflo-engine) -> true
        using (var http = new HttpClient(new StubHttpHandler(req =>
            req.RequestUri!.AbsolutePath == "/health"
                ? new HttpResponseMessage(HttpStatusCode.OK)
                : new HttpResponseMessage(HttpStatusCode.NotFound))))
        {
            Assert.True(await OfloControlClient.ProbeInferenceRouterHealthAsync("192.168.1.50", 11434, httpOverride: http));
        }

        // 3. 404 on /v1/health, /router/health & /health with 200 ONLY on /api/tags -> false (zero Ollama /api/tags probe!)
        bool sawApiTags = false;
        using (var http = new HttpClient(new StubHttpHandler(req =>
        {
            if (req.RequestUri!.AbsolutePath == "/api/tags") sawApiTags = true;
            return req.RequestUri.AbsolutePath == "/api/tags"
                ? new HttpResponseMessage(HttpStatusCode.OK)
                : new HttpResponseMessage(HttpStatusCode.NotFound);
        })))
        {
            Assert.False(await OfloControlClient.ProbeInferenceRouterHealthAsync("192.168.1.50", 11434, httpOverride: http));
            Assert.False(sawApiTags);
        }
    }

    [Fact]
    public async Task StatsPoller_Truthful11434Health_DemotesServerOnlineWhenRouterUnhealthy_AndHonorsCandidateLinkPolicy()
    {
        string tmp = CreateTempDir("poller-truth");
        try
        {
            var store = new OfloConfigStore(tmp);
            var cfg = OfloConfig.Default with
            {
                Role = OfloRole.Client,
                MachineName = "CLIENT-PC",
                NetworkLinkMode = ClusterNetworkLinkMode.Ethernet,
                LanHost = new LanHostBinding("169.254.10.1", "MAIN-HOST", 11434, 11435, DateTimeOffset.UtcNow),
                Cluster = ClusterConfigDto.Default with
                {
                    TransportMode = ClusterTransportMode.EthernetDirect,
                    ManualPeerIps = new List<string> { "169.254.10.1", "192.168.1.50", "100.64.1.2" }
                }
            };
            store.Save(cfg, projectCompatFiles: false);
            var sec = store.LoadSecrets();
            sec.PairedHostToken = new string('a', 64);
            store.SaveSecrets(sec);

            bool routerHealthy = false;
            using var poller = new StatsPoller(new TelemetryStore(tmp), store)
            {
                RemoteStatsFetcherOverride = (host, port, bearer, ct) => Task.FromResult<StatsSnapshot?>(new StatsSnapshot
                {
                    ServerOnline = true,
                    ServerHost = "MAIN-HOST",
                    Gpu = new GpuInfo { Available = true, Name = "RTX 5090", VramTotalMb = 32768 }
                }),
                RemoteRouterHealthProbeOverride = (_, _, _) => Task.FromResult(routerHealthy),
                RemoteRouterEnsureOverride = (_, _, _, _) => Task.FromResult(false),
                RemotePairStatusCheckerOverride = (_, _, _, _) => Task.FromResult<int?>(200)
            };

            // Candidate list in EthernetDirect includes 169.254.10.1 + 192.168.1.50, blocks Tailscale 100.64.1.2
            var directCands = poller.ResolveServerCandidateIps(cfg);
            Assert.Contains("169.254.10.1", directCands);
            Assert.Contains("192.168.1.50", directCands);
            Assert.DoesNotContain("100.64.1.2", directCands);

            // Candidate list in EthernetSwitch & WifiLan MUST drop 169.254.10.1
            var switchCfg = cfg with { Cluster = cfg.Cluster with { TransportMode = ClusterTransportMode.EthernetSwitch } };
            Assert.DoesNotContain("169.254.10.1", poller.ResolveServerCandidateIps(switchCfg));

            var wifiCfg = cfg with
            {
                NetworkLinkMode = ClusterNetworkLinkMode.Wifi,
                Cluster = cfg.Cluster with { TransportMode = ClusterTransportMode.WifiLan }
            };
            Assert.DoesNotContain("169.254.10.1", poller.ResolveServerCandidateIps(wifiCfg));

            // Truthful :11434 health: when router probe returns false, ServerOnline MUST be false (no false-green!)
            var snap1 = await poller.PollOnceAsync();
            Assert.False(snap1.ServerOnline);
            Assert.Equal(ClusterConnectionState.Degraded, poller.LatestConnectionHealth.State);

            // Once router probe returns true -> ServerOnline becomes true & state Connected
            routerHealthy = true;
            var snap2 = await poller.PollOnceAsync();
            Assert.True(snap2.ServerOnline);
            Assert.Equal(ClusterConnectionState.Connected, poller.LatestConnectionHealth.State);
        }
        finally
        {
            try { Directory.Delete(tmp, true); } catch { }
        }
    }

    [Fact]
    public void ClusterDaemonService_BuildLocalConfigPushDto_EnforcesWifi25sVsEthernet12sLeaseTtl_AndSanitizesPeers()
    {
        var baseCfg = OfloConfig.Default with
        {
            Role = OfloRole.Cluster,
            NetworkLinkMode = ClusterNetworkLinkMode.Ethernet,
            LanHost = new LanHostBinding("169.254.10.1", "SERVER", 11434, 11435, DateTimeOffset.UtcNow),
            Cluster = ClusterConfigDto.Default with
            {
                Enabled = true,
                NodeMode = ClusterMachineRole.Host,
                LeaseTtlSec = 12,
                TransportMode = ClusterTransportMode.EthernetDirect,
                ManualPeerIps = new List<string> { "169.254.10.1", "192.168.1.50", "100.64.9.9", "8.8.8.8" }
            }
        };

        var ethDto = ClusterDaemonService.BuildLocalConfigPushDto(baseCfg);
        Assert.Equal(12, ethDto.LeaseTtlSec);
        Assert.NotNull(ethDto.CoordinatorIps);
        Assert.Contains("169.254.10.1", ethDto.CoordinatorIps!);
        Assert.Contains("192.168.1.50", ethDto.CoordinatorIps!);
        Assert.DoesNotContain("100.64.9.9", ethDto.CoordinatorIps!);
        Assert.DoesNotContain("8.8.8.8", ethDto.CoordinatorIps!);

        var switchCfg = baseCfg with
        {
            Cluster = baseCfg.Cluster with { TransportMode = ClusterTransportMode.EthernetSwitch }
        };
        var switchDto = ClusterDaemonService.BuildLocalConfigPushDto(switchCfg);
        Assert.Equal(12, switchDto.LeaseTtlSec);
        Assert.DoesNotContain("169.254.10.1", switchDto.CoordinatorIps!);
        Assert.Contains("192.168.1.50", switchDto.CoordinatorIps!);

        var wifiCfg = baseCfg with
        {
            NetworkLinkMode = ClusterNetworkLinkMode.Wifi,
            Cluster = baseCfg.Cluster with { TransportMode = ClusterTransportMode.WifiLan }
        };
        var wifiDto = ClusterDaemonService.BuildLocalConfigPushDto(wifiCfg);
        Assert.Equal(25, wifiDto.LeaseTtlSec);
        Assert.DoesNotContain("169.254.10.1", wifiDto.CoordinatorIps!);
        Assert.Contains("192.168.1.50", wifiDto.CoordinatorIps!);
    }

    [Fact]
    public void NetworkClusterSettingsPanel_NicFiltering_LeaseTtlDisplay_AndManualPeerIpLifecycle()
    {
        var mixedNics = new List<LocalClusterInterfaceInfo>
        {
            new(IPAddress.Parse("169.254.44.2"), IPAddress.Parse("169.254.255.255"), "Ethernet Direct", ClusterLinkClass.WiredEthernet, 2500, true),
            new(IPAddress.Parse("192.168.50.2"), IPAddress.Parse("192.168.50.255"), "Ethernet Switch", ClusterLinkClass.WiredEthernet, 1000, false),
            new(IPAddress.Parse("192.168.1.29"), IPAddress.Parse("192.168.1.255"), "Wi-Fi", ClusterLinkClass.Wifi, 866, false)
        };

        // Ethernet Direct: ONLY wired NICs (never leaks Wi-Fi!)
        var ethDirect = NetworkClusterSettingsPanel.FilterInterfacesForLinkMode(mixedNics, "ethernet", ClusterTransportMode.EthernetDirect);
        Assert.Equal(2, ethDirect.Count);
        Assert.All(ethDirect, i => Assert.Equal(ClusterLinkClass.WiredEthernet, i.LinkClass));

        // Ethernet Switch: ONLY RFC1918 wired NICs (drops both Wi-Fi and 169.254.x.x!)
        var ethSwitch = NetworkClusterSettingsPanel.FilterInterfacesForLinkMode(mixedNics, "ethernet", ClusterTransportMode.EthernetSwitch);
        Assert.Single(ethSwitch);
        Assert.Equal("192.168.50.2", ethSwitch[0].Address.ToString());

        // Wi-Fi: ONLY Wi-Fi NICs (never leaks wired or 169.254.x.x!)
        var wifiOnly = NetworkClusterSettingsPanel.FilterInterfacesForLinkMode(mixedNics, "wifi", ClusterTransportMode.WifiLan);
        Assert.Single(wifiOnly);
        Assert.Equal("192.168.1.29", wifiOnly[0].Address.ToString());

        // Auto: all 3 interfaces
        Assert.Equal(3, NetworkClusterSettingsPanel.FilterInterfacesForLinkMode(mixedNics, "auto", ClusterTransportMode.Auto).Count);

        // Displayed lease TTL: 12s (or custom 10s) for Ethernet vs 25s for Wi-Fi
        var ethCluster = ClusterConfigDto.Default with { TransportMode = ClusterTransportMode.EthernetDirect, LeaseTtlSec = 10 };
        Assert.Equal(10, NetworkClusterSettingsPanel.ResolveDisplayedLeaseTtlSec(ethCluster, ClusterNetworkLinkMode.Ethernet));
        var wifiCluster = ethCluster with { TransportMode = ClusterTransportMode.WifiLan };
        Assert.Equal(25, NetworkClusterSettingsPanel.ResolveDisplayedLeaseTtlSec(wifiCluster, ClusterNetworkLinkMode.Wifi));

        // Manual peer IP lifecycle: add, dedupe, policy enforcement, and remove
        var hostEthCfg = OfloConfig.Default with
        {
            Role = OfloRole.Host,
            NetworkLinkMode = ClusterNetworkLinkMode.Ethernet,
            Cluster = ClusterConfigDto.Default with { TransportMode = ClusterTransportMode.EthernetDirect }
        };
        Assert.True(NetworkClusterSettingsPanel.TryAddManualPeerIp(hostEthCfg, "169.254.10.5", out var afterAdd, out string norm1, out _));
        Assert.Equal("169.254.10.5", norm1);
        Assert.Contains("169.254.10.5", afterAdd.Cluster.ManualPeerIps);

        // Duplicate rejected
        Assert.False(NetworkClusterSettingsPanel.TryAddManualPeerIp(afterAdd, "169.254.10.5", out _, out _, out string dupErr));
        Assert.Contains("already", dupErr, StringComparison.OrdinalIgnoreCase);

        // Tailscale, public, loopback rejected
        Assert.False(NetworkClusterSettingsPanel.TryAddManualPeerIp(afterAdd, "100.64.0.5", out _, out _, out _));
        Assert.False(NetworkClusterSettingsPanel.TryAddManualPeerIp(afterAdd, "8.8.8.8", out _, out _, out _));
        Assert.False(NetworkClusterSettingsPanel.TryAddManualPeerIp(afterAdd, "127.0.0.1", out _, out _, out _));

        // 169.254.x.x rejected in WifiLan & EthernetSwitch
        var hostWifiCfg = hostEthCfg with
        {
            NetworkLinkMode = ClusterNetworkLinkMode.Wifi,
            Cluster = hostEthCfg.Cluster with { TransportMode = ClusterTransportMode.WifiLan }
        };
        Assert.False(NetworkClusterSettingsPanel.TryAddManualPeerIp(hostWifiCfg, "169.254.10.5", out _, out _, out _));

        // Remove cleans cleanly
        var afterRemove = NetworkClusterSettingsPanel.RemoveManualPeerIp(afterAdd, "169.254.10.5");
        Assert.Empty(afterRemove.Cluster.ManualPeerIps);
    }

    [Fact]
    public void NetworkClusterSettingsPanel_ClearStaleTransientUiState_HandlesRoleSwitchCleanly()
    {
        Exception? staEx = null;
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

                string tmp = CreateTempDir("panel-sta");
                try
                {
                    var store = new OfloConfigStore(tmp);
                    store.Save(OfloConfig.Default with
                    {
                        Role = OfloRole.Cluster,
                        Cluster = ClusterConfigDto.Default with
                        {
                            Enabled = true,
                            NodeMode = ClusterMachineRole.Server,
                            TransportMode = ClusterTransportMode.EthernetDirect,
                            LeaseTtlSec = 12
                        }
                    }, projectCompatFiles: false);

                    var panel = new NetworkClusterSettingsPanel();
                    panel.Configure(store);

                    // Verify Manual Peer IP controls & initial Ethernet 12s lease display
                    Assert.NotNull(panel.FindName("ManualPeerIpInputBox"));
                    Assert.NotNull(panel.FindName("AddManualPeerIpBtn"));
                    Assert.NotNull(panel.FindName("ManualPeerIpsPanel"));
                    var leaseBox = (TextBox)panel.FindName("LeaseTtlSecBox");
                    Assert.NotNull(leaseBox);
                    Assert.Equal("12", leaseBox.Text);
                    Assert.False(leaseBox.IsReadOnly);

                    // Switch to Standalone and verify ClearStaleTransientUiState resets cleanly with zero null races
                    var soloCfg = OfloConfig.Default with
                    {
                        Role = OfloRole.Standalone,
                        Cluster = ClusterConfigDto.Default with { Enabled = false }
                    };
                    panel.ClearStaleTransientUiState(soloCfg);

                    // Switch to Wi-Fi Host and verify RefreshView displays 25s lease cleanly
                    store.Save(OfloConfig.Default with
                    {
                        Role = OfloRole.Host,
                        NetworkLinkMode = ClusterNetworkLinkMode.Wifi,
                        Cluster = ClusterConfigDto.Default with
                        {
                            Enabled = false,
                            TransportMode = ClusterTransportMode.WifiLan,
                            LeaseTtlSec = 12
                        }
                    }, projectCompatFiles: false);
                    panel.RefreshView();
                    Assert.Equal("25", leaseBox.Text);
                    Assert.True(leaseBox.IsReadOnly);
                    panel.StopTimers();
                }
                finally
                {
                    try { Directory.Delete(tmp, true); } catch { }
                }
            }
            catch (Exception ex)
            {
                staEx = ex;
            }
        });
        thread.SetApartmentState(ApartmentState.STA);
        thread.Start();
        thread.Join(TimeSpan.FromSeconds(15));
        Assert.Null(staEx);
    }
}
