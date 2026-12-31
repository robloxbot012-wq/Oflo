using System.Net;
using System.Net.Http;
using System.Net.NetworkInformation;
using System.Text;
using System.Text.Json;
using System.Windows;
using OfloNode;
using OfloNode.Models;
using OfloNode.Services;
using Xunit;

namespace OfloNode.Tests;

public sealed class NodeBugHuntRegressionTests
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
    public async Task LiveRustWirePayload_BooleanOfrpV2AndSmTrack_DeserializesCleanlyWithoutStandbyFallback()
    {
        // Exact wire shape emitted by rust/oflo-core/src/cluster/supervisor.rs::build_node_appliance_status
        const string rustLiveJson = @"{
          ""schemaVersion"": 1,
          ""nodeId"": ""node-blackwell-01"",
          ""machineName"": ""NODE-BLACKWELL"",
          ""daemonOnline"": true,
          ""daemonVersion"": ""8.1.1"",
          ""daemonUrl"": ""http://127.0.0.1:11438"",
          ""operatingState"": ""ActiveBackbone"",
          ""ramTotalMb"": 65536.0,
          ""ramUsedMb"": 16384.0,
          ""ramFreeMb"": 49152.0,
          ""coordinator"": {
            ""paired"": true,
            ""hostName"": ""MAIN-SERVER"",
            ""ip"": ""169.254.42.10"",
            ""port"": 11438,
            ""pairingPin"": """",
            ""autoRejoin"": true,
            ""lastSeenUtc"": ""2026-12-31T19:45:00Z""
          },
          ""network"": {
            ""transportMode"": ""ethernetDirect"",
            ""linkClass"": ""wiredEthernet"",
            ""adapterName"": ""Ethernet 2.5GbE"",
            ""localIp"": ""169.254.42.11"",
            ""linkSpeedMbps"": 2500.0,
            ""rttMs"": 0.35
          },
          ""gpu"": {
            ""available"": true,
            ""name"": ""NVIDIA GeForce RTX 5080"",
            ""vramTotalMb"": 16303.0,
            ""vramUsedMb"": 12288.0,
            ""vramFreeMb"": 4015.0,
            ""tempC"": null,
            ""utilPct"": null
          },
          ""drives"": [],
          ""activeLease"": {
            ""leaseId"": ""lease-v8"",
            ""clusterEpoch"": 12,
            ""role"": ""Backbone"",
            ""modelTag"": ""gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S"",
            ""layerStart"": 0,
            ""layerEnd"": 31,
            ""rpcPort"": 50052,
            ""draftPort"": 11440,
            ""expiresAtUtc"": ""2026-12-31T19:45:12Z"",
            ""leaseTtlSec"": 12
          },
          ""serverMode"": {
            ""enabled"": true,
            ""level"": ""Aggressive"",
            ""profile"": ""DedicatedAI"",
            ""clusterAppliance"": true,
            ""phase"": ""ServerModeAggressive"",
            ""baselineCaptured"": true,
            ""rollbackAvailable"": true,
            ""sweptProcessCount"": 4,
            ""reclaimedRamMb"": 1200.0,
            ""reclaimedVramMb"": 256.0,
            ""lastSweepUtc"": null,
            ""recentSweptProcesses"": []
          },
          ""trainingCapable"": true,
          ""trainingActive"": false,
          ""trainingRound"": 0,
          ""workerPhase"": ""rpc_serving"",
          ""coordinatorRouteIp"": ""169.254.42.10"",
          ""leaseTtlSec"": 12,
          ""connectionState"": ""connected"",
          ""connectionErrorKind"": ""none"",
          ""gpuCapabilities"": {
            ""smMajor"": 12,
            ""smMinor"": 0,
            ""smTrack"": ""sm120"",
            ""deviceName"": ""NVIDIA GeForce RTX 5080"",
            ""totalVramMb"": 16303,
            ""freeVramMb"": 4015,
            ""supportsBf16"": true,
            ""supportsFp8"": true,
            ""supportsNvfp4"": true,
            ""cpuFallback"": false
          },
          ""ofrpV2"": true,
          ""statusMessage"": ""Connected to Main Server PC (169.254.42.10)"",
          ""updatedUtc"": ""2026-12-31T19:45:00Z""
        }";

        var handler = new StubHttpHandler(_ => new HttpResponseMessage(HttpStatusCode.OK)
        {
            Content = new StringContent(rustLiveJson, Encoding.UTF8, "application/json")
        });

        using var client = new NodeSupervisorClient("http://127.0.0.1:11438", handler);
        var status = await client.GetStatusAsync();

        Assert.True(status.DaemonOnline);
        Assert.Equal(string.Empty, client.LastError);
        Assert.Equal("NODE-BLACKWELL", status.MachineName);
        Assert.NotNull(status.OfrpV2);
        Assert.True(status.OfrpV2!.Supported);
        Assert.Equal(2, status.OfrpV2.ProtocolVersion);

        Assert.NotNull(status.GpuCapabilities);
        Assert.Equal("sm120", status.GpuCapabilities!.SmTrack);
        Assert.Equal("sm120", status.GpuCapabilities.ExecutionTrack);
        Assert.Equal(16303UL, status.GpuCapabilities.TotalVramMb);
        Assert.Equal(16303UL, status.GpuCapabilities.TotalVramMib);
        Assert.Equal(4015UL, status.GpuCapabilities.FreeVramMb);
        Assert.False(status.GpuCapabilities.CpuFallback);

        var track = NodeApplianceFormatting.ResolveGpuTrack(status);
        Assert.Equal("sm120", track.Track);
        Assert.Equal("Blackwell", track.Architecture);
        Assert.Contains("SM120", track.BadgeText);
        Assert.Contains("BLACKWELL", track.BadgeText);

        var role = NodeApplianceFormatting.ResolveClusterRole(status);
        Assert.Equal(NodeClusterRoleKind.RpcWorker, role.Kind);
        Assert.Equal("RPC WORKER", role.BadgeText);
        Assert.Equal(12, role.EffectiveLeaseTtlSec);

        var model = NodeApplianceFormatting.ResolveActiveModelTelemetry(status);
        Assert.Equal("gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S", model.ModelTag);
        Assert.Equal(NodeModelLoadState.Loaded, model.LoadState);
        Assert.Equal("oflo-engine", model.EngineMode);
    }

    [Fact]
    public void DeserializationResilience_HandlesBooleanOfrpFalse_SnakeCaseEnums_UnknownEnums_AndNullSubObjects()
    {
        const string messyJson = @"{
          ""daemonOnline"": true,
          ""operatingState"": ""future_state_xyz"",
          ""network"": null,
          ""coordinator"": null,
          ""gpu"": null,
          ""serverMode"": null,
          ""ofrpV2"": false,
          ""leaseTtlSec"": 0
        }";

        var parsed = JsonSerializer.Deserialize<NodeApplianceStatus>(messyJson, NodeJson.Options);
        Assert.NotNull(parsed);
        NodeApplianceFormatting.NormalizeParsedStatus(parsed!, "http://127.0.0.1:11438");

        Assert.NotNull(parsed.Network);
        Assert.NotNull(parsed.Coordinator);
        Assert.NotNull(parsed.Gpu);
        Assert.NotNull(parsed.ServerMode);
        Assert.Equal(NodeOperatingState.Standby, parsed.OperatingState);
        Assert.NotNull(parsed.OfrpV2);
        Assert.False(parsed.OfrpV2!.Supported);
        Assert.Equal(12, parsed.LeaseTtlSec);

        const string snakeEnumJson = @"{
          ""operatingState"": ""active_backbone"",
          ""network"": { ""transportMode"": ""ethernet_direct"", ""linkClass"": ""wired_ethernet"", ""localIp"": ""169.254.9.5"" }
        }";
        var snake = JsonSerializer.Deserialize<NodeApplianceStatus>(snakeEnumJson, NodeJson.Options);
        Assert.NotNull(snake);
        Assert.Equal(NodeOperatingState.ActiveBackbone, snake!.OperatingState);
        Assert.Equal(ClusterTransportMode.EthernetDirect, snake.Network.TransportMode);
        Assert.Equal(NodeLinkClass.WiredEthernet, snake.Network.LinkClass);
        Assert.True(snake.Network.IsEthernetDirectLinkLocal);
    }

    [Theory]
    [InlineData("http://127.0.0.1:11438", ClusterTransportMode.Auto, true)]
    [InlineData("http://localhost:11438", ClusterTransportMode.Auto, true)]
    [InlineData("http://192.168.1.50:11438", ClusterTransportMode.Auto, true)]
    [InlineData("http://10.0.0.15:11438", ClusterTransportMode.WifiLan, true)]
    [InlineData("http://169.254.42.10:11438", ClusterTransportMode.Auto, true)]
    [InlineData("http://169.254.42.10:11438", ClusterTransportMode.EthernetDirect, true)]
    [InlineData("http://169.254.42.10:11438", ClusterTransportMode.MixedLan, true)]
    [InlineData("http://169.254.42.10:11438", ClusterTransportMode.WifiLan, false)]
    [InlineData("http://169.254.169.254:11438", ClusterTransportMode.EthernetDirect, false)]
    [InlineData("http://[::ffff:169.254.42.10]:11438", ClusterTransportMode.Auto, true)]
    [InlineData("http://100.64.0.1:11438", ClusterTransportMode.Auto, false)]
    [InlineData("http://100.127.255.254:11438", ClusterTransportMode.EthernetDirect, false)]
    [InlineData("http://[::ffff:100.64.0.1]:11438", ClusterTransportMode.Auto, false)]
    [InlineData("http://8.8.8.8:11438", ClusterTransportMode.Auto, false)]
    [InlineData("http://evil.example.com:11438", ClusterTransportMode.Auto, false)]
    [InlineData("ftp://127.0.0.1:11438", ClusterTransportMode.Auto, false)]
    public void SupervisorEndpointValidation_AllowsLoopbackRfc1918AndWiredLinkLocal_BlocksTailscaleAndPublic(
        string url,
        ClusterTransportMode mode,
        bool expected)
    {
        Assert.Equal(expected, NodeApplianceFormatting.IsTrustedSupervisorEndpoint(url, mode));
    }

    [Fact]
    public void NodeSupervisorClient_Constructor_RejectsTailscaleAndPublicEndpoints_AcceptsDirectEthernet()
    {
        Assert.Throws<ArgumentException>(() => new NodeSupervisorClient("http://100.64.10.2:11438"));
        Assert.Throws<ArgumentException>(() => new NodeSupervisorClient("http://8.8.8.8:11438"));
        Assert.Throws<ArgumentException>(() => new NodeSupervisorClient("http://[::ffff:100.100.100.100]:11438"));

        using var directEth = new NodeSupervisorClient("http://169.254.42.10:11438");
        Assert.Equal("http://169.254.42.10:11438", directEth.BaseUrl);

        using var wiredLan = new NodeSupervisorClient("http://192.168.137.1:11438");
        Assert.Equal("http://192.168.137.1:11438", wiredLan.BaseUrl);
    }

    [Fact]
    public async Task JoinCoordinatorAsync_Accepts169254InAutoAndMixedLan_ParsesPastedPorts_AndBlocksTailscalePublicAndWifiApipa()
    {
        var handler = new StubHttpHandler(_ => new HttpResponseMessage(HttpStatusCode.OK)
        {
            Content = new StringContent("{\"ok\":true,\"message\":\"paired\"}", Encoding.UTF8, "application/json")
        });
        using var client = new NodeSupervisorClient("http://127.0.0.1:11438", handler);

        // Regression: Auto mode must NEVER falsely reject direct Ethernet 169.254.x.x even on Wi-Fi-first PCs
        var autoDirect = await client.JoinCoordinatorAsync("169.254.42.10", "123456", ClusterTransportMode.Auto);
        Assert.True(autoDirect.Ok);

        // MixedLan accepts 169.254.x.x with pasted :11435 display suffix and forwards monitorPort
        var pasted = await client.JoinCoordinatorAsync("169.254.42.10:11435 (Ethernet · 2.5 Gbps)", "654321", ClusterTransportMode.MixedLan);
        Assert.True(pasted.Ok);
        Assert.Contains(handler.Recorded, r => r.Body.Contains("\"ip\": \"169.254.42.10\"") && r.Body.Contains("\"monitorPort\": 11435"));

        // Pasted daemon URL http://169.254.42.10:11438 strips :11438 so Rust defaults /pair/claim to :11435
        handler.Recorded.Clear();
        var pastedDaemonPort = await client.JoinCoordinatorAsync("http://169.254.42.10:11438", "112233", ClusterTransportMode.EthernetDirect);
        Assert.True(pastedDaemonPort.Ok);
        Assert.DoesNotContain(handler.Recorded, r => r.Body.Contains("11438"));

        // WifiLan strictly rejects 169.254.x.x
        var wifiApipa = await client.JoinCoordinatorAsync("169.254.42.10", "123456", ClusterTransportMode.WifiLan);
        Assert.False(wifiApipa.Ok);
        Assert.Equal(403, wifiApipa.ExitCode);

        // Tailscale CGNAT (IPv4 + IPv4-mapped IPv6), loopback, and public IPs are always blocked
        foreach (string blocked in new[] { "100.64.0.1", "100.100.100.100", "::ffff:100.64.5.9", "127.0.0.1", "localhost", "8.8.8.8", "169.254.0.0", "169.254.255.255", "169.254.169.254" })
        {
            var res = await client.JoinCoordinatorAsync(blocked, "123456", ClusterTransportMode.EthernetDirect);
            Assert.False(res.Ok);
            Assert.Equal(403, res.ExitCode);
        }
    }

    [Fact]
    public void NicClassificationAndSelection_PreventsWifiApipaLeakage_FiltersVpns_AndRanksSwitchVsDirectAccurately()
    {
        // NDIS Wi-Fi adapter falsely reporting Ethernet interface type MUST still classify as Wifi
        var (wifiLink, wifiVpn) = NodeSupervisorClient.ClassifyAdapterLinkClass(
            NetworkInterfaceType.Ethernet,
            "Intel(R) Wi-Fi 6E AX211 160MHz",
            "Wi-Fi");
        Assert.Equal(NodeLinkClass.Wifi, wifiLink);
        Assert.False(wifiVpn);

        // USB-C / Thunderbolt 2.5GbE reporting Unknown interface type classifies as WiredEthernet
        var (usbEthLink, usbEthVpn) = NodeSupervisorClient.ClassifyAdapterLinkClass(
            NetworkInterfaceType.Unknown,
            "Realtek USB GbE Family Controller RTL8156",
            "Ethernet 2");
        Assert.Equal(NodeLinkClass.WiredEthernet, usbEthLink);
        Assert.False(usbEthVpn);

        // Tailscale / Cloudflare WARP / Hyper-V are excluded as VPN/virtual
        Assert.True(NodeSupervisorClient.ClassifyAdapterLinkClass(NetworkInterfaceType.Ethernet, "Tailscale Tunnel", "Tailscale").IsVpnOrVirtual);
        Assert.True(NodeSupervisorClient.ClassifyAdapterLinkClass(NetworkInterfaceType.Ethernet, "Cloudflare WARP", "WARP").IsVpnOrVirtual);
        Assert.True(NodeSupervisorClient.ClassifyAdapterLinkClass(NetworkInterfaceType.Ethernet, "Hyper-V Virtual Ethernet Adapter", "vEthernet (WSL)").IsVpnOrVirtual);

        var candidates = new[]
        {
            new LocalNicCandidate(NetworkInterfaceType.Ethernet, "Tailscale", "Tailscale Tunnel", "100.64.12.34", 1000),
            new LocalNicCandidate(NetworkInterfaceType.Wireless80211, "Wi-Fi", "Intel Wi-Fi 6E", "169.254.99.1", 1200), // Wi-Fi APIPA must be rejected
            new LocalNicCandidate(NetworkInterfaceType.Wireless80211, "Wi-Fi", "Intel Wi-Fi 6E", "192.168.1.88", 1200),
            new LocalNicCandidate(NetworkInterfaceType.Ethernet, "Ethernet 1", "Intel I225-V", "192.168.1.40", 2500),
            new LocalNicCandidate(NetworkInterfaceType.Unknown, "Ethernet 2", "Realtek USB GbE RTL8156", "169.254.42.11", 2500)
        };

        var directPick = NodeSupervisorClient.SelectBestLocalNetwork(candidates, ClusterTransportMode.EthernetDirect);
        Assert.Equal(NodeLinkClass.WiredEthernet, directPick.LinkClass);
        Assert.Equal("169.254.42.11", directPick.LocalIp);
        Assert.True(directPick.IsEthernetDirectLinkLocal);

        // Regression: EthernetSwitch must prefer switched RFC1918 (192.168.1.40) over unconnected APIPA 169.254.42.11
        var switchPick = NodeSupervisorClient.SelectBestLocalNetwork(candidates, ClusterTransportMode.EthernetSwitch);
        Assert.Equal(NodeLinkClass.WiredEthernet, switchPick.LinkClass);
        Assert.Equal("192.168.1.40", switchPick.LocalIp);

        var wifiPick = NodeSupervisorClient.SelectBestLocalNetwork(candidates, ClusterTransportMode.WifiLan);
        Assert.Equal(NodeLinkClass.Wifi, wifiPick.LinkClass);
        Assert.Equal("192.168.1.88", wifiPick.LocalIp);
    }

    [Fact]
    public void GpuSmTrackDisplay_ResolvesBlackwellHopperAdaAmpereRocmVulkanAndCpuFallbackWithoutBlankOrBogusValues()
    {
        // sm120 Blackwell via Rust smTrack + smMajor/smMinor
        var sm120 = new NodeApplianceStatus
        {
            DaemonOnline = true,
            Gpu = new NodeGpuMetrics { Available = true, Name = "NVIDIA GeForce RTX 5080", VramTotalMb = 16303 },
            GpuCapabilities = new NodeGpuCapabilities { SmMajor = 12, SmMinor = 0, SmTrack = "sm120", SupportsNvfp4 = true, SupportsFp8 = true, SupportsBf16 = true }
        };
        var t120 = NodeApplianceFormatting.ResolveGpuTrack(sm120);
        Assert.Equal("sm120", t120.Track);
        Assert.Equal("Blackwell", t120.Architecture);
        Assert.Contains("SM120 · BLACKWELL (CC 12.0)", t120.BadgeText);
        Assert.Contains("NVFP4/FP8/BF16", t120.DetailText);

        // sm100 Blackwell Datacenter (B200)
        var sm100 = new NodeApplianceStatus
        {
            DaemonOnline = true,
            Gpu = new NodeGpuMetrics { Available = true, Name = "NVIDIA B200", VramTotalMb = 196608 },
            GpuCapabilities = new NodeGpuCapabilities { SmMajor = 10, SmMinor = 0, SmTrack = "sm100" }
        };
        Assert.Equal("sm100", NodeApplianceFormatting.ResolveGpuTrack(sm100).Track);
        Assert.Contains("SM100 · BLACKWELL", NodeApplianceFormatting.FormatGpuTrackBadge(sm100));

        // sm90 Hopper (even when Rust groups execution track under "sm8x")
        var sm90 = new NodeApplianceStatus
        {
            DaemonOnline = true,
            Gpu = new NodeGpuMetrics { Available = true, Name = "NVIDIA H100 80GB", VramTotalMb = 81920 },
            GpuCapabilities = new NodeGpuCapabilities { SmMajor = 9, SmMinor = 0, SmTrack = "sm8x" }
        };
        var t90 = NodeApplianceFormatting.ResolveGpuTrack(sm90);
        Assert.Equal("sm90", t90.Track);
        Assert.Equal("Hopper", t90.Architecture);
        Assert.Contains("SM90 · HOPPER (CC 9.0)", t90.BadgeText);

        // sm89 Ada (even when Rust groups execution track under "sm8x")
        var sm89 = new NodeApplianceStatus
        {
            DaemonOnline = true,
            Gpu = new NodeGpuMetrics { Available = true, Name = "NVIDIA GeForce RTX 4090", VramTotalMb = 24576 },
            GpuCapabilities = new NodeGpuCapabilities { SmMajor = 8, SmMinor = 9, SmTrack = "sm8x" }
        };
        var t89 = NodeApplianceFormatting.ResolveGpuTrack(sm89);
        Assert.Equal("sm89", t89.Track);
        Assert.Equal("Ada", t89.Architecture);
        Assert.Contains("SM89 · ADA (CC 8.9)", t89.BadgeText);

        // sm8x Ampere (RTX 3090)
        var sm8x = new NodeApplianceStatus
        {
            DaemonOnline = true,
            Gpu = new NodeGpuMetrics { Available = true, Name = "NVIDIA GeForce RTX 3090", VramTotalMb = 24576 },
            GpuCapabilities = new NodeGpuCapabilities { SmMajor = 8, SmMinor = 6, SmTrack = "sm8x" }
        };
        var t8x = NodeApplianceFormatting.ResolveGpuTrack(sm8x);
        Assert.Equal("sm8x", t8x.Track);
        Assert.Equal("Ampere", t8x.Architecture);
        Assert.Contains("SM8X · AMPERE (CC 8.6)", t8x.BadgeText);

        // Name fallback for NVIDIA RTX PRO 4000 Blackwell when nvidia-smi was unavailable (smMajor=0, smTrack="cpu")
        var rtxProBw = new NodeApplianceStatus
        {
            DaemonOnline = true,
            Gpu = new NodeGpuMetrics { Available = true, Name = "NVIDIA RTX PRO 4000 Blackwell", VramTotalMb = 24576 },
            GpuCapabilities = new NodeGpuCapabilities { SmMajor = 0, SmMinor = 0, SmTrack = "cpu", CpuFallback = true }
        };
        Assert.Equal("sm120", NodeApplianceFormatting.ResolveGpuTrack(rtxProBw).Track);

        // AMD ROCm (and ensure AMD A10 APU is NEVER misclassified as NVIDIA A10 Ampere!)
        var rocm = new NodeApplianceStatus
        {
            DaemonOnline = true,
            Gpu = new NodeGpuMetrics { Available = true, Name = "AMD Radeon RX 7900 XTX", VramTotalMb = 24576 }
        };
        Assert.Equal("rocm", NodeApplianceFormatting.ResolveGpuTrack(rocm).Track);
        Assert.Equal("ROCM · AMD", NodeApplianceFormatting.FormatGpuTrackBadge(rocm));

        var amdA10 = new NodeApplianceStatus
        {
            DaemonOnline = true,
            Gpu = new NodeGpuMetrics { Available = true, Name = "AMD A10-7850K Radeon R7", VramTotalMb = 2048 }
        };
        Assert.Equal("rocm", NodeApplianceFormatting.ResolveGpuTrack(amdA10).Track);

        // Intel Arc Vulkan
        var vulkan = new NodeApplianceStatus
        {
            DaemonOnline = true,
            Gpu = new NodeGpuMetrics { Available = true, Name = "Intel(R) Arc(TM) A770 Graphics", VramTotalMb = 16384 }
        };
        Assert.Equal("vulkan", NodeApplianceFormatting.ResolveGpuTrack(vulkan).Track);
        Assert.Equal("VULKAN · GPU", NodeApplianceFormatting.FormatGpuTrackBadge(vulkan));

        // CPU fallback when daemon online with no GPU
        var cpuOnly = new NodeApplianceStatus
        {
            DaemonOnline = true,
            Gpu = new NodeGpuMetrics { Available = false },
            GpuCapabilities = new NodeGpuCapabilities { SmTrack = "cpu", CpuFallback = true, DeviceName = "CPU" }
        };
        var tCpu = NodeApplianceFormatting.ResolveGpuTrack(cpuOnly);
        Assert.Equal("cpu", tCpu.Track);
        Assert.True(tCpu.IsCpuFallback);
        Assert.Equal("CPU FALLBACK", tCpu.BadgeText);
    }

    [Fact]
    public void ClusterRoleBadgesAndLeaseAwareness_CoverAllRoles_FixLeaseLabels_AndGuardRpcSelfHeal()
    {
        // 1. RPC Worker (Wired Direct Ethernet 12s lease)
        var rpcWorker = new NodeApplianceStatus
        {
            DaemonOnline = true,
            OperatingState = NodeOperatingState.ActiveBackbone,
            WorkerPhase = "rpc_serving",
            LeaseTtlSec = 12,
            Coordinator = new NodeCoordinatorInfo { Paired = true, Ip = "169.254.42.10" },
            Network = new NodeNetworkInfo { LinkClass = NodeLinkClass.WiredEthernet, LocalIp = "169.254.42.11" },
            ActiveLease = new NodeActiveLease { Role = "RpcWorker", ModelTag = "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S", RpcPort = 50052, ClusterEpoch = 4, LeaseTtlSec = 12 }
        };
        var rRpc = NodeApplianceFormatting.ResolveClusterRole(rpcWorker);
        Assert.Equal(NodeClusterRoleKind.RpcWorker, rRpc.Kind);
        Assert.Equal("RPC WORKER", rRpc.BadgeText);
        Assert.Equal("DIRECT ETH 169.254 · 12s", rRpc.LinkLeaseBadgeText);
        Assert.StartsWith("RPC WORKER · gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S", NodeApplianceFormatting.FormatLeaseSummary(rpcWorker.ActiveLease));
        Assert.True(NodeApplianceFormatting.IsRpcDaemonExpected(rpcWorker));

        // 2. Slot Worker (Wi-Fi 25s lease) — must NOT be mislabeled Elastic Helper or trigger oflo-rpc self-heal!
        var slotWorker = new NodeApplianceStatus
        {
            DaemonOnline = true,
            OperatingState = NodeOperatingState.Ready,
            WorkerPhase = "slot_serving",
            LeaseTtlSec = 0, // Zero wire default must resolve to 25s on Wi-Fi
            Coordinator = new NodeCoordinatorInfo { Paired = true, Ip = "192.168.1.50" },
            Network = new NodeNetworkInfo { LinkClass = NodeLinkClass.Wifi, LocalIp = "192.168.1.88" },
            ActiveLease = new NodeActiveLease { Role = "SlotWorker", ModelTag = "qwen3:30b-a3b", SlotPort = 11439, RpcPort = 50052, ClusterEpoch = 5 }
        };
        var rSlot = NodeApplianceFormatting.ResolveClusterRole(slotWorker);
        Assert.Equal(NodeClusterRoleKind.SlotWorker, rSlot.Kind);
        Assert.Equal("SLOT WORKER", rSlot.BadgeText);
        Assert.Equal(25, rSlot.EffectiveLeaseTtlSec);
        Assert.Equal("WI-FI · 25s LEASE", rSlot.LinkLeaseBadgeText);
        Assert.StartsWith("SLOT WORKER · qwen3:30b-a3b · SLOT :11439", NodeApplianceFormatting.FormatLeaseSummary(slotWorker.ActiveLease));
        Assert.False(NodeApplianceFormatting.IsRpcDaemonExpected(slotWorker));

        // 3. Draft Helper — must NOT trigger oflo-rpc self-heal
        var draftHelper = new NodeApplianceStatus
        {
            DaemonOnline = true,
            OperatingState = NodeOperatingState.ElasticHelper,
            WorkerPhase = "draft_serving",
            Coordinator = new NodeCoordinatorInfo { Paired = true, Ip = "192.168.1.50" },
            ActiveLease = new NodeActiveLease { Role = "DraftHelper", ModelTag = "qwen3:0.6b", DraftPort = 11440, RpcPort = 50052, ClusterEpoch = 6 }
        };
        Assert.Equal(NodeClusterRoleKind.DraftHelper, NodeApplianceFormatting.ResolveClusterRole(draftHelper).Kind);
        Assert.Equal("DRAFT HELPER", NodeApplianceFormatting.FormatClusterRoleBadge(draftHelper));
        Assert.StartsWith("DRAFT HELPER · qwen3:0.6b · DRAFT :11440", NodeApplianceFormatting.FormatLeaseSummary(draftHelper.ActiveLease));
        Assert.False(NodeApplianceFormatting.IsRpcDaemonExpected(draftHelper));

        // 4. Backbone
        var backbone = new NodeApplianceStatus
        {
            DaemonOnline = true,
            OperatingState = NodeOperatingState.ActiveBackbone,
            Coordinator = new NodeCoordinatorInfo { Paired = true, Ip = "169.254.42.10" },
            ActiveLease = new NodeActiveLease { Role = "Backbone", ModelTag = "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S", LayerStart = 0, LayerEnd = 30, RpcPort = 50052, ClusterEpoch = 7 }
        };
        Assert.Equal(NodeClusterRoleKind.Backbone, NodeApplianceFormatting.ResolveClusterRole(backbone).Kind);
        Assert.Equal("BACKBONE", NodeApplianceFormatting.FormatClusterRoleBadge(backbone));
        Assert.True(NodeApplianceFormatting.IsRpcDaemonExpected(backbone));

        // 5. Standalone Node (Host mode unpaired)
        var standalone = new NodeApplianceStatus
        {
            DaemonOnline = true,
            OperatingState = NodeOperatingState.Ready,
            NodeMode = "host",
            Coordinator = new NodeCoordinatorInfo { Paired = false },
            Network = new NodeNetworkInfo { LinkClass = NodeLinkClass.WiredEthernet, LocalIp = "192.168.1.25" }
        };
        Assert.Equal(NodeClusterRoleKind.StandaloneNode, NodeApplianceFormatting.ResolveClusterRole(standalone).Kind);
        Assert.Equal("STANDALONE NODE", NodeApplianceFormatting.FormatClusterRoleBadge(standalone));

        // 6. Error
        var errorNode = new NodeApplianceStatus
        {
            DaemonOnline = true,
            OperatingState = NodeOperatingState.Ready,
            WorkerPhase = "error",
            WorkerError = "CUDA device lost"
        };
        var rErr = NodeApplianceFormatting.ResolveClusterRole(errorNode);
        Assert.Equal(NodeClusterRoleKind.Error, rErr.Kind);
        Assert.Equal("ERROR", rErr.BadgeText);
        Assert.True(rErr.IsErrorOrOffline);

        // 7. Offline
        var offline = NodeApplianceStatus.CreateDefaultStandby();
        var rOff = NodeApplianceFormatting.ResolveClusterRole(offline);
        Assert.Equal(NodeClusterRoleKind.Offline, rOff.Kind);
        Assert.Equal("OFFLINE", rOff.BadgeText);
        Assert.True(rOff.IsErrorOrOffline);
    }

    [Fact]
    public void ActiveModelTelemetry_ReconcilesStandaloneGguf_NormalizesLegacyLlamaServerToOfloEngine_AndMergesSupplementalSources()
    {
        // Multi-shard raw path + legacy llama-server engineMode normalizes cleanly to canonical gguf/... + oflo-engine
        const string statusJson = @"{
          ""daemonOnline"": true,
          ""operatingState"": ""Ready"",
          ""nodeId"": ""node-host-01"",
          ""engineMode"": ""llama-server"",
          ""activeModel"": {
            ""tag"": ""D:\\models\\DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf"",
            ""loaded"": true,
            ""engineMode"": ""llama-server"",
            ""tokensPerSec"": 46.8
          },
          ""gpu"": {
            ""available"": true,
            ""name"": ""NVIDIA GeForce RTX 5090"",
            ""vramTotalMb"": 32768,
            ""vramUsedMb"": 24576,
            ""vramFreeMb"": 8192
          }
        }";

        var status = JsonSerializer.Deserialize<NodeApplianceStatus>(statusJson, NodeJson.Options)!;
        var model = NodeApplianceFormatting.ResolveActiveModelTelemetry(status);
        Assert.Equal("gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S", model.ModelTag);
        Assert.Equal(NodeModelLoadState.Loaded, model.LoadState);
        Assert.Equal("LOADED", model.LoadStateBadge);
        Assert.Equal("oflo-engine", model.EngineMode);
        Assert.Equal(24576.0, model.VramUsedMb);
        Assert.Equal(32768.0, model.VramTotalMb);
        Assert.Equal(46.8, model.TokensPerSec);
        Assert.Contains("ENGINE: oflo-engine", model.SummaryLine);
        Assert.Contains("VRAM 24.0/32.0 GB", model.SummaryLine);
        Assert.Contains("46.8 tok/s", model.SummaryLine);
        Assert.DoesNotContain("llama-server", model.SummaryLine, StringComparison.OrdinalIgnoreCase);

        // Supplemental merges: /oflo/backend/telemetry + /oflo/cluster/status + /router/status + oflo-config.json
        var baseNode = new NodeApplianceStatus { DaemonOnline = true, NodeId = "node-host-02", OperatingState = NodeOperatingState.Ready };
        NodeSupervisorClient.MergeBackendTelemetryJson(baseNode, @"{""gpus"":[{""name"":""RTX 5080"",""utilizationPct"":78.0,""tempC"":61.0,""vramTotalMb"":16303,""vramUsedMb"":11264,""vramFreeMb"":5039}]}");
        NodeSupervisorClient.MergeClusterStatusJson(baseNode, @"{""nodeMode"":""host"",""measuredTokPerSec"":38.4,""leases"":[{""nodeId"":""node-host-02"",""assignedInferenceRole"":""slot_worker""}]}");
        NodeSupervisorClient.MergeLocalConfigJson(baseNode, @"{""role"":""Host"",""activeModel"":{""tag"":""gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S"",""engineMode"":""llama-server""}}");
        NodeSupervisorClient.MergeRouterStatusJson(baseNode, @"{""activeModel"":""gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S"",""loaded"":true,""engineMode"":""oflo-engine""}");

        Assert.Equal(78.0, baseNode.Gpu.UtilPct);
        Assert.Equal(61.0, baseNode.Gpu.TempC);
        Assert.Equal("host", baseNode.NodeMode);
        Assert.Equal("slot_worker", baseNode.AssignedInferenceRole);

        var mergedModel = NodeApplianceFormatting.ResolveActiveModelTelemetry(baseNode);
        Assert.Equal("gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S", mergedModel.ModelTag);
        Assert.Equal(NodeModelLoadState.Loaded, mergedModel.LoadState);
        Assert.Equal("oflo-engine", mergedModel.EngineMode);
        Assert.Equal(38.4, mergedModel.TokensPerSec);
    }

    [Fact]
    public async Task SelfHealSupervisor_PreventsConcurrentDoubleHeal_AndAutoUpdateRespectsStableChannelOnSingleReleaseObject()
    {
        var gate = new TaskCompletionSource<(bool, string)>(TaskCreationOptions.RunContinuationsAsynchronously);
        int healCalls = 0;

        using var sup = new NodeSelfHealSupervisor(unhealthyProbesBeforeHeal: 1);
        sup.RegisterTarget(new NodeSelfHealTarget(
            name: "oflo-node.exe",
            probeHealthyAsync: _ => Task.FromResult(false),
            healAsync: async _ =>
            {
                Interlocked.Increment(ref healCalls);
                return await gate.Task;
            }));

        Task<bool> t1 = sup.CheckAndHealTargetAsync("oflo-node.exe");
        Task<bool> t2 = sup.CheckAndHealTargetAsync("oflo-node.exe");

        // Second concurrent call must return false immediately instead of launching a duplicate process
        Assert.False(await t2);
        Assert.Equal(1, Volatile.Read(ref healCalls));

        gate.SetResult((true, "healed"));
        Assert.True(await t1);

        // Single-object GitHub release JSON must reject prerelease when includePrereleases=false
        const string prereleaseObjJson = @"{
          ""tag_name"": ""v8.2.0-beta.1"",
          ""prerelease"": true,
          ""draft"": false,
          ""assets"": [{ ""name"": ""oflo-node-win-x64.zip"", ""browser_download_url"": ""https://example.invalid/oflo-node-win-x64.zip"" }]
        }";
        Assert.Null(NodeAutoUpdateService.ParseReleaseFromJson(prereleaseObjJson, includePrereleases: false));
        Assert.NotNull(NodeAutoUpdateService.ParseReleaseFromJson(prereleaseObjJson, includePrereleases: true));
    }

    [Fact]
    public void NodeMainWindow_ApplyStatusSnapshot_DisplaysDirectEthernetSmTrackRoleAndActiveModel_WithZeroStaleUiState()
    {
        Exception? staException = null;
        var thread = new Thread(() =>
        {
            try
            {
                if (Application.Current == null)
                {
                    _ = new Application { ShutdownMode = ShutdownMode.OnExplicitShutdown };
                }
                var theme = new ResourceDictionary
                {
                    Source = new Uri("pack://application:,,,/OfloNode;component/Themes/NodeTheme.xaml", UriKind.Absolute)
                };
                Application.Current!.Resources.MergedDictionaries.Add(theme);

                using var client = new NodeSupervisorClient("http://127.0.0.1:11438");
                var win = new NodeMainWindow(client, autoPoll: false);
                try
                {
                    var active = new NodeApplianceStatus
                    {
                        DaemonOnline = true,
                        MachineName = "RIG-5080",
                        OperatingState = NodeOperatingState.ActiveBackbone,
                        WorkerPhase = "rpc_serving",
                        ConnectionState = "connected",
                        LeaseTtlSec = 12,
                        RamTotalMb = 65536,
                        RamUsedMb = 16384,
                        RamFreeMb = 49152,
                        CoordinatorRouteIp = "169.254.42.10",
                        Coordinator = new NodeCoordinatorInfo { Paired = true, HostName = "MAIN-SERVER", Ip = "169.254.42.10" },
                        Network = new NodeNetworkInfo
                        {
                            TransportMode = ClusterTransportMode.EthernetDirect,
                            LinkClass = NodeLinkClass.WiredEthernet,
                            AdapterName = "Ethernet 2.5GbE",
                            LocalIp = "169.254.42.11",
                            LinkSpeedMbps = 2500,
                            RttMs = 0.4
                        },
                        Gpu = new NodeGpuMetrics
                        {
                            Available = true,
                            Name = "NVIDIA GeForce RTX 5080",
                            VramTotalMb = 16303,
                            VramUsedMb = 12288,
                            VramFreeMb = 4015,
                            TempC = 54,
                            UtilPct = 88
                        },
                        GpuCapabilities = new NodeGpuCapabilities
                        {
                            SmMajor = 12,
                            SmMinor = 0,
                            SmTrack = "sm120",
                            SupportsNvfp4 = true,
                            SupportsFp8 = true,
                            SupportsBf16 = true
                        },
                        OfrpV2 = new NodeOfrpV2Info { Supported = true, ProtocolVersion = 2 },
                        ActiveModel = new NodeActiveModelTelemetry
                        {
                            Tag = "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S",
                            Loaded = true,
                            EngineMode = "llama-server",
                            TokensPerSec = 44.2
                        },
                        ActiveLease = new NodeActiveLease
                        {
                            Role = "RpcWorker",
                            ModelTag = "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S",
                            RpcPort = 50052,
                            ClusterEpoch = 11,
                            LeaseTtlSec = 12
                        }
                    };

                    win.ApplyStatusSnapshot(active);

                    Assert.Equal("RPC WORKER", win.ClusterRoleBadgeText.Text);
                    Assert.Equal("DIRECT ETH 169.254 · 12s", win.LinkLeaseBadgeText.Text);
                    Assert.Contains("SM120 · BLACKWELL (CC 12.0)", win.GpuTrackBadgeText.Text);
                    Assert.Equal(Visibility.Visible, win.OfrpBadgeBorder.Visibility);
                    Assert.Contains("169.254.42.11", win.NetworkDetailsText.Text);
                    Assert.Contains("Direct Ethernet 169.254/16", win.NetworkDetailsText.Text);
                    Assert.Equal("MODEL: gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S", win.ActiveModelTagText.Text);
                    Assert.Equal("LOADED", win.ActiveModelStateBadgeText.Text);
                    Assert.Contains("ENGINE: oflo-engine", win.ActiveModelMetaText.Text);
                    Assert.Contains("44.2 tok/s", win.ActiveModelMetaText.Text);
                    Assert.Equal("16.0 / 64.0 GB", win.RamValueText.Text);
                    Assert.Equal("169.254.42.10", win.CoordinatorIpInput.Text);

                    // Transition to offline standby + null snapshot must clear all stale UI state with zero exceptions
                    win.ApplyStatusSnapshot(null);

                    Assert.Equal("OFFLINE", win.ClusterRoleBadgeText.Text);
                    Assert.Equal(Visibility.Collapsed, win.OfrpBadgeBorder.Visibility);
                    Assert.Equal("NO MODEL", win.ActiveModelStateBadgeText.Text);
                    Assert.Contains("MODEL: --", win.ActiveModelTagText.Text);
                    Assert.Equal("IDLE — AWAITING COORDINATOR LEASE", win.ActiveLeaseText.Text);
                    Assert.Equal("GPU · STANDBY", win.GpuTrackBadgeText.Text);
                }
                finally
                {
                    win.ForceCloseForSelfTest();
                }
            }
            catch (Exception ex)
            {
                staException = ex;
            }
        });
        thread.SetApartmentState(ApartmentState.STA);
        thread.Start();
        thread.Join();

        Assert.Null(staException);
    }
}
