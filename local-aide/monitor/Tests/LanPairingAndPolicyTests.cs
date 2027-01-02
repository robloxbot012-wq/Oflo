using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class LanPairingAndPolicyTests
{
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNameCaseInsensitive = true
    };

    private static string CreateTempDir(string prefix)
    {
        string dir = Path.Combine(Path.GetTempPath(), $"oflo-{prefix}-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        return dir;
    }

    [Theory]
    [InlineData("127.0.0.1", true, false)]
    [InlineData("::1", true, false)]
    [InlineData("10.0.0.5", true, false)]
    [InlineData("172.16.4.20", true, false)]
    [InlineData("172.31.255.254", true, false)]
    [InlineData("192.168.50.10", true, false)]
    [InlineData("100.64.0.1", false, true)]
    [InlineData("100.100.50.10", false, true)]
    [InlineData("100.127.255.254", false, true)]
    [InlineData("169.254.1.10", false, false)]
    [InlineData("8.8.8.8", false, false)]
    [InlineData("1.1.1.1", false, false)]
    public void LanAddressPolicy_AllowsRfc1918AndLoopback_AndRejectsTailscaleAndPublic(
        string ipText,
        bool expectedTrusted,
        bool expectedTailscale)
    {
        var ip = IPAddress.Parse(ipText);
        Assert.Equal(expectedTrusted, LanAddressPolicy.IsTrustedLanOrLoopback(ip));
        Assert.Equal(expectedTailscale, LanAddressPolicy.IsTailscaleCgnat(ip));
        Assert.Equal(expectedTrusted, LanAddressPolicy.TryValidateManualLanIp(ipText, out _, out _));
    }

    [Fact]
    public void LanDiscoveryService_ParsesRfc1918Beacon_AndStrictlyIgnoresTailscaleAndPublic()
    {
        var now = new DateTimeOffset(2026, 12, 22, 12, 0, 0, TimeSpan.Zero);
        var validPacket = new LanBeaconPacket(
            Proto: LanDiscoveryService.BeaconProtocol,
            HostName: "GPU-HOST-01",
            LanIp: "192.168.50.10",
            RouterPort: 11434,
            MonitorPort: 11435,
            GpuName: "RTX Workstation 24GB",
            VramTotalMb: 24576,
            ActiveModel: "llama3.2:8b",
            Slots: 4,
            PairingOpen: true);

        byte[] validBytes = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(validPacket));

        Assert.True(LanDiscoveryService.TryParseBeaconDatagram(
            validBytes, IPAddress.Parse("192.168.50.10"), now, out var parsed));
        Assert.NotNull(parsed);
        Assert.Equal("GPU-HOST-01", parsed!.HostName);
        Assert.Equal("192.168.50.10", parsed.LanIp);
        Assert.Equal(4, parsed.Slots);
        Assert.True(parsed.PairingOpen);

        // Tailscale CGNAT sender (100.64.0.0/10) must be strictly ignored
        Assert.False(LanDiscoveryService.TryParseBeaconDatagram(
            validBytes, IPAddress.Parse("100.64.0.1"), now, out _));
        Assert.False(LanDiscoveryService.TryParseBeaconDatagram(
            validBytes, IPAddress.Parse("100.100.20.5"), now, out _));

        // Public IP sender must be strictly ignored
        Assert.False(LanDiscoveryService.TryParseBeaconDatagram(
            validBytes, IPAddress.Parse("8.8.8.8"), now, out _));

        // RFC1918 sender advertising a spoofed Tailscale IP inside the payload must be rejected
        var spoofedTailscale = validPacket with { LanIp = "100.64.0.1" };
        byte[] spoofedBytes = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(spoofedTailscale));
        Assert.False(LanDiscoveryService.TryParseBeaconDatagram(
            spoofedBytes, IPAddress.Parse("192.168.50.10"), now, out _));

        // Wrong protocol string must be ignored
        var wrongProto = validPacket with { Proto = "other-proto-v1" };
        byte[] wrongProtoBytes = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(wrongProto));
        Assert.False(LanDiscoveryService.TryParseBeaconDatagram(
            wrongProtoBytes, IPAddress.Parse("192.168.50.10"), now, out _));
    }

    [Fact]
    public async Task OfloControlClient_RejectsTailscaleAndPublicHostsBeforeSending()
    {
        using var client = new OfloControlClient();

        var tsInfo = await client.GetInfoAsync("100.64.0.1");
        Assert.False(tsInfo.Ok);
        Assert.Equal(403, tsInfo.StatusCode);
        Assert.Contains("Tailscale", tsInfo.Error, StringComparison.OrdinalIgnoreCase);

        var tsClaim = await client.ClaimPairAsync("100.100.50.10", "123456", persistToStore: false);
        Assert.False(tsClaim.Ok);
        Assert.Equal(403, tsClaim.StatusCode);

        var pubCfg = await client.GetConfigAsync("8.8.8.8");
        Assert.False(pubCfg.Ok);
        Assert.Equal(403, pubCfg.StatusCode);
    }

    [Fact]
    public async Task LiveLoopbackServer_PairStartIsLoopbackOnly_AndInfoLeaksNoSecrets()
    {
        string tempDir = CreateTempDir("pair-start");
        try
        {
            string stateDir = Path.Combine(tempDir, "state");
            var cfgStore = new OfloConfigStore(stateDir, repoRootOverride: tempDir);
            cfgStore.Save(OfloConfig.Default with { Role = OfloRole.Host }, projectCompatFiles: false);
            string preIssuedToken = cfgStore.EnsureHostAuthToken();

            var pairing = new LanPairingManager(cfgStore);
            var telStore = new TelemetryStore(stateDir);
            IPAddress simulatedRemoteIp = IPAddress.Parse("192.168.50.25");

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

            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(5) };
            string baseUrl = $"http://127.0.0.1:{srv.BoundPort}";

            // Non-loopback RFC1918 LAN cannot call POST /pair/start -> 403 Forbidden
            using (var deniedResp = await http.PostAsync($"{baseUrl}/pair/start", new StringContent("")))
            {
                Assert.Equal(HttpStatusCode.Forbidden, deniedResp.StatusCode);
            }

            // GET /oflo/info is reachable from RFC1918 LAN and leaks zero secrets
            string infoJsonBefore = await http.GetStringAsync($"{baseUrl}/oflo/info");
            Assert.DoesNotContain(preIssuedToken, infoJsonBefore, StringComparison.OrdinalIgnoreCase);
            var infoBefore = JsonSerializer.Deserialize<OfloHostInfo>(infoJsonBefore, JsonOpts);
            Assert.NotNull(infoBefore);
            Assert.Equal("Oflo", infoBefore!.App);
            Assert.False(infoBefore.PairingOpen);

            // Loopback POST /pair/start succeeds and returns 6-digit PIN with ~5m TTL
            simulatedRemoteIp = IPAddress.Loopback;
            using var startResp = await http.PostAsync($"{baseUrl}/pair/start", new StringContent(""));
            Assert.Equal(HttpStatusCode.OK, startResp.StatusCode);
            var started = JsonSerializer.Deserialize<PairStartResponse>(
                await startResp.Content.ReadAsStringAsync(), JsonOpts);
            Assert.NotNull(started);
            Assert.Matches(new Regex("^\\d{6}$"), started!.Pin);
            var ttl = started.ExpiresAtUtc - DateTimeOffset.UtcNow;
            Assert.InRange(ttl.TotalMinutes, 4.5, 5.5);

            // GET /oflo/info from LAN now shows PairingOpen=true and STILL leaks neither PIN nor token
            simulatedRemoteIp = IPAddress.Parse("192.168.50.25");
            string infoJsonAfter = await http.GetStringAsync($"{baseUrl}/oflo/info");
            Assert.DoesNotContain(started.Pin, infoJsonAfter, StringComparison.Ordinal);
            Assert.DoesNotContain(preIssuedToken, infoJsonAfter, StringComparison.OrdinalIgnoreCase);
            var infoAfter = JsonSerializer.Deserialize<OfloHostInfo>(infoJsonAfter, JsonOpts);
            Assert.NotNull(infoAfter);
            Assert.True(infoAfter!.PairingOpen);
        }
        finally
        {
            try { Directory.Delete(tempDir, recursive: true); } catch { }
        }
    }

    [Fact]
    public async Task LiveLoopbackServer_LanPairClaim_IssuesToken_BurnsSingleUsePin_AndRejectsReplay()
    {
        string tempDir = CreateTempDir("pair-claim");
        try
        {
            string stateDir = Path.Combine(tempDir, "state");
            var cfgStore = new OfloConfigStore(stateDir, repoRootOverride: tempDir);
            cfgStore.Save(OfloConfig.Default with { Role = OfloRole.Host }, projectCompatFiles: false);
            var pairing = new LanPairingManager(cfgStore);
            var telStore = new TelemetryStore(stateDir);
            IPAddress simulatedRemoteIp = IPAddress.Loopback;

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

            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(5) };
            string baseUrl = $"http://127.0.0.1:{srv.BoundPort}";

            // 1. Host loopback starts pairing
            using var startResp = await http.PostAsync($"{baseUrl}/pair/start", new StringContent(""));
            Assert.Equal(HttpStatusCode.OK, startResp.StatusCode);
            var started = JsonSerializer.Deserialize<PairStartResponse>(
                await startResp.Content.ReadAsStringAsync(), JsonOpts)!;

            // 2. RFC1918 LAN client claims PIN -> 200 OK + 256-bit hex token
            simulatedRemoteIp = IPAddress.Parse("192.168.50.30");
            var claimBody = JsonSerializer.Serialize(new PairClaimRequest(started.Pin, "Laptop-A"));
            using var claimResp = await http.PostAsync(
                $"{baseUrl}/pair/claim",
                new StringContent(claimBody, Encoding.UTF8, "application/json"));
            Assert.Equal(HttpStatusCode.OK, claimResp.StatusCode);

            var claimed = JsonSerializer.Deserialize<PairClaimResponse>(
                await claimResp.Content.ReadAsStringAsync(), JsonOpts);
            Assert.NotNull(claimed);
            Assert.True(claimed!.Token.Length >= 64, "Expected 256-bit (64 hex char) Bearer token.");
            Assert.False(pairing.IsPairingOpen);

            var clients = pairing.GetPairedClients();
            Assert.Single(clients);
            Assert.Equal("Laptop-A", clients[0].ClientName);
            Assert.Equal("192.168.50.30", clients[0].RemoteIp);

            // 3. Replaying the exact same PIN from another LAN IP must return 401 Unauthorized
            simulatedRemoteIp = IPAddress.Parse("192.168.50.31");
            using var replayResp = await http.PostAsync(
                $"{baseUrl}/pair/claim",
                new StringContent(claimBody, Encoding.UTF8, "application/json"));
            Assert.Equal(HttpStatusCode.Unauthorized, replayResp.StatusCode);
        }
        finally
        {
            try { Directory.Delete(tempDir, recursive: true); } catch { }
        }
    }

    [Fact]
    public async Task LiveLoopbackServer_PerIpRateLimit_Returns429AfterFiveAttemptsWithin60s()
    {
        string tempDir = CreateTempDir("pair-429");
        try
        {
            string stateDir = Path.Combine(tempDir, "state");
            var fakeNow = new DateTimeOffset(2026, 12, 22, 14, 0, 0, TimeSpan.Zero);
            var cfgStore = new OfloConfigStore(stateDir, repoRootOverride: tempDir);
            var pairing = new LanPairingManager(cfgStore)
            {
                UtcNowOverride = () => fakeNow
            };
            var telStore = new TelemetryStore(stateDir);
            IPAddress simulatedRemoteIp = IPAddress.Loopback;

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

            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(5) };
            string baseUrl = $"http://127.0.0.1:{srv.BoundPort}";

            using (var s1 = await http.PostAsync($"{baseUrl}/pair/start", new StringContent("")))
                Assert.Equal(HttpStatusCode.OK, s1.StatusCode);

            // Send 5 failed claims from the same LAN IP within 60 seconds -> all 401
            simulatedRemoteIp = IPAddress.Parse("192.168.50.40");
            for (int i = 0; i < 5; i++)
            {
                var badBody = JsonSerializer.Serialize(new PairClaimRequest("000000", "Attacker"));
                using var resp = await http.PostAsync(
                    $"{baseUrl}/pair/claim",
                    new StringContent(badBody, Encoding.UTF8, "application/json"));
                Assert.Equal(HttpStatusCode.Unauthorized, resp.StatusCode);
                fakeNow = fakeNow.AddSeconds(2);
            }

            // Generate a brand-new PIN on loopback
            simulatedRemoteIp = IPAddress.Loopback;
            using var s2 = await http.PostAsync($"{baseUrl}/pair/start", new StringContent(""));
            var freshPin = JsonSerializer.Deserialize<PairStartResponse>(
                await s2.Content.ReadAsStringAsync(), JsonOpts)!.Pin;

            // 6th attempt from the SAME IP within 60s hits 429 Too Many Requests even with the fresh valid PIN
            simulatedRemoteIp = IPAddress.Parse("192.168.50.40");
            var goodBody = JsonSerializer.Serialize(new PairClaimRequest(freshPin, "Client-Retry"));
            using (var rateResp = await http.PostAsync(
                $"{baseUrl}/pair/claim",
                new StringContent(goodBody, Encoding.UTF8, "application/json")))
            {
                Assert.Equal((HttpStatusCode)429, rateResp.StatusCode);
                Assert.True(rateResp.Headers.Contains("Retry-After"));
            }

            // Advance past 60s sliding window -> same IP can now claim cleanly
            fakeNow = fakeNow.AddSeconds(61);
            using (var okResp = await http.PostAsync(
                $"{baseUrl}/pair/claim",
                new StringContent(goodBody, Encoding.UTF8, "application/json")))
            {
                Assert.Equal(HttpStatusCode.OK, okResp.StatusCode);
            }
        }
        finally
        {
            try { Directory.Delete(tempDir, recursive: true); } catch { }
        }
    }

    [Fact]
    public async Task LiveLoopbackServer_FiveFailedClaimsAcrossIps_RevokesActivePin_AndTtlExpiresPin()
    {
        string tempDir = CreateTempDir("pair-revoke-pin");
        try
        {
            string stateDir = Path.Combine(tempDir, "state");
            var fakeNow = new DateTimeOffset(2026, 12, 22, 15, 0, 0, TimeSpan.Zero);
            var cfgStore = new OfloConfigStore(stateDir, repoRootOverride: tempDir);
            var pairing = new LanPairingManager(cfgStore)
            {
                UtcNowOverride = () => fakeNow
            };
            var telStore = new TelemetryStore(stateDir);
            IPAddress simulatedRemoteIp = IPAddress.Loopback;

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

            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(5) };
            string baseUrl = $"http://127.0.0.1:{srv.BoundPort}";

            using var s1 = await http.PostAsync($"{baseUrl}/pair/start", new StringContent(""));
            var activePin = JsonSerializer.Deserialize<PairStartResponse>(
                await s1.Content.ReadAsStringAsync(), JsonOpts)!.Pin;
            string wrongPin = activePin == "111111" ? "222222" : "111111";

            // 5 total failed claims across 5 distinct RFC1918 IPs -> revokes active PIN
            for (int i = 0; i < 5; i++)
            {
                simulatedRemoteIp = IPAddress.Parse($"192.168.50.{101 + i}");
                var body = JsonSerializer.Serialize(new PairClaimRequest(wrongPin, $"Peer-{i}"));
                using var resp = await http.PostAsync(
                    $"{baseUrl}/pair/claim",
                    new StringContent(body, Encoding.UTF8, "application/json"));
                Assert.Equal(HttpStatusCode.Unauthorized, resp.StatusCode);
            }

            Assert.False(pairing.IsPairingOpen);

            // Even a fresh IP presenting the previously valid PIN now gets 401 because PIN was revoked
            simulatedRemoteIp = IPAddress.Parse("192.168.50.150");
            using (var revokedResp = await http.PostAsync(
                $"{baseUrl}/pair/claim",
                new StringContent(JsonSerializer.Serialize(new PairClaimRequest(activePin, "LatePeer")), Encoding.UTF8, "application/json")))
            {
                Assert.Equal(HttpStatusCode.Unauthorized, revokedResp.StatusCode);
            }

            // Verify 5-minute TTL expiration
            simulatedRemoteIp = IPAddress.Loopback;
            using var s2 = await http.PostAsync($"{baseUrl}/pair/start", new StringContent(""));
            var expiringPin = JsonSerializer.Deserialize<PairStartResponse>(
                await s2.Content.ReadAsStringAsync(), JsonOpts)!.Pin;

            fakeNow = fakeNow.AddMinutes(5).AddSeconds(1);
            simulatedRemoteIp = IPAddress.Parse("192.168.50.151");
            using (var expiredResp = await http.PostAsync(
                $"{baseUrl}/pair/claim",
                new StringContent(JsonSerializer.Serialize(new PairClaimRequest(expiringPin, "ExpiredPeer")), Encoding.UTF8, "application/json")))
            {
                Assert.Equal(HttpStatusCode.Unauthorized, expiredResp.StatusCode);
            }
        }
        finally
        {
            try { Directory.Delete(tempDir, recursive: true); } catch { }
        }
    }

    [Fact]
    public async Task LiveLoopbackServer_OfloRoutes_EnforceStrictBearerAuth_AndRevokeRotatesToken()
    {
        string tempDir = CreateTempDir("oflo-auth");
        try
        {
            string stateDir = Path.Combine(tempDir, "state");
            string ollamaDir = Path.Combine(tempDir, "ollama");
            string trainingDir = Path.Combine(tempDir, "training");
            Directory.CreateDirectory(ollamaDir);
            Directory.CreateDirectory(trainingDir);

            var cfgStore = new OfloConfigStore(stateDir, repoRootOverride: tempDir);
            cfgStore.Save(OfloConfig.Default with
            {
                Role = OfloRole.Host,
                OllamaModelsDir = ollamaDir,
                TrainingDir = trainingDir
            }, projectCompatFiles: false);
            var pairing = new LanPairingManager(cfgStore);
            var catalog = new GgufModelCatalog(cfgStore) { ModelDirsOverride = Array.Empty<string>() };
            var engine = new EngineOrchestratorService(cfgStore, catalog);
            var telStore = new TelemetryStore(stateDir);
            IPAddress simulatedRemoteIp = IPAddress.Loopback;

            var sampleAdvisor = new TrainingAdvisorRecommendation(
                RecommendedMethod: TrainingMethod.Grpo,
                Confidence: 0.88,
                Headline: "GRPO recommended for Coding + Math",
                Rationale: "Verifiable reward tests available and model fits 24GB.",
                Warnings: Array.Empty<string>(),
                MethodMatrix: new Dictionary<string, MethodFeasibility>
                {
                    ["sft"] = new(true, true, 16.0, "Ready"),
                    ["grpo"] = new(true, true, 18.5, "Recommended"),
                    ["dpo"] = new(false, true, 17.5, "No preference pack")
                },
                EvaluatedUtc: DateTimeOffset.UtcNow);

            using var srv = new LanStatsServer(
                telStore,
                port: 0,
                enableBackgroundServices: false,
                ofloConfigStore: cfgStore,
                pairingManager: pairing,
                modelCatalog: catalog,
                engineOrchestrator: engine)
            {
                RemoteIpResolverOverride = _ => simulatedRemoteIp,
                TrainingAdvisorOverride = _ => sampleAdvisor,
                TrainingApplyOverride = tr =>
                {
                    var saved = cfgStore.Save(cfgStore.Load() with { Training = tr }, projectCompatFiles: false);
                    return (true, "Saved isolated training config.", saved);
                }
            };
            srv.Start();

            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(5) };
            string baseUrl = $"http://127.0.0.1:{srv.BoundPort}";

            // Pair a LAN client
            using var startResp = await http.PostAsync($"{baseUrl}/pair/start", new StringContent(""));
            var pin = JsonSerializer.Deserialize<PairStartResponse>(
                await startResp.Content.ReadAsStringAsync(), JsonOpts)!.Pin;

            simulatedRemoteIp = IPAddress.Parse("192.168.50.60");
            using var claimResp = await http.PostAsync(
                $"{baseUrl}/pair/claim",
                new StringContent(JsonSerializer.Serialize(new PairClaimRequest(pin, "Workstation-B")), Encoding.UTF8, "application/json"));
            var token = JsonSerializer.Deserialize<PairClaimResponse>(
                await claimResp.Content.ReadAsStringAsync(), JsonOpts)!.Token;

            // Without Bearer token -> every /oflo/* control route returns 401 Unauthorized from LAN
            foreach (var (method, route, body) in new (HttpMethod, string, string?)[]
            {
                (HttpMethod.Get, "/oflo/config", null),
                (HttpMethod.Get, "/oflo/models", null),
                (HttpMethod.Get, "/oflo/control/snapshot", null),
                (HttpMethod.Get, "/oflo/training/advisor", null),
                (HttpMethod.Post, "/oflo/model", JsonSerializer.Serialize(new OfloApplyModelRequest("missing-model:1b", RestartEngine: false))),
                (HttpMethod.Post, "/oflo/slots", JsonSerializer.Serialize(new OfloApplySlotsRequest(SlotAllocationMode.Manual, 3, "q8_0", RestartEngine: false))),
                (HttpMethod.Post, "/oflo/training/config", JsonSerializer.Serialize(TrainingSelectionConfig.Default))
            })
            {
                using var unauthReq = new HttpRequestMessage(method, $"{baseUrl}{route}");
                if (body != null) unauthReq.Content = new StringContent(body, Encoding.UTF8, "application/json");
                using var unauthResp = await http.SendAsync(unauthReq);
                Assert.Equal(HttpStatusCode.Unauthorized, unauthResp.StatusCode);
            }

            // Wrong Bearer token -> 401 Unauthorized
            using (var badTokReq = new HttpRequestMessage(HttpMethod.Get, $"{baseUrl}/oflo/config"))
            {
                badTokReq.Headers.Authorization = new AuthenticationHeaderValue("Bearer", "deadbeef0123456789abcdef0123456789abcdef");
                using var badTokResp = await http.SendAsync(badTokReq);
                Assert.Equal(HttpStatusCode.Unauthorized, badTokResp.StatusCode);
            }

            // Valid Bearer token via OfloControlClient -> 200 OK across /oflo/* endpoints
            using var control = new OfloControlClient(http);
            var cfgRes = await control.GetConfigAsync("127.0.0.1", srv.BoundPort, token);
            Assert.True(cfgRes.Ok);
            Assert.Equal(200, cfgRes.StatusCode);
            Assert.Equal(OfloRole.Host, cfgRes.Data!.Role);

            var modelsRes = await control.GetModelsAsync("127.0.0.1", srv.BoundPort, token);
            Assert.True(modelsRes.Ok);
            Assert.NotNull(modelsRes.Data!.Models);

            var snapRes = await control.GetControlSnapshotAsync("127.0.0.1", srv.BoundPort, token);
            Assert.True(snapRes.Ok);
            Assert.NotNull(snapRes.Data);

            var advisorRes = await control.GetTrainingAdvisorAsync("127.0.0.1", srv.BoundPort, token);
            Assert.True(advisorRes.Ok);
            Assert.Equal(TrainingMethod.Grpo, advisorRes.Data!.RecommendedMethod);

            var newTr = TrainingSelectionConfig.Default with { Method = TrainingMethod.Dpo };
            var applyTrRes = await control.ApplyTrainingConfigAsync(newTr, "127.0.0.1", srv.BoundPort, token);
            Assert.True(applyTrRes.Ok);
            Assert.Equal(TrainingMethod.Dpo, cfgStore.Load().Training.Method);

            // Authenticated POST /oflo/model reaches EngineOrchestrator (404 model_not_found instead of 401)
            var missingModelRes = await control.ApplyModelAsync(
                "missing-model:1b", restartEngine: false,
                hostIp: "127.0.0.1", monitorPort: srv.BoundPort, bearerToken: token);
            Assert.False(missingModelRes.Ok);
            Assert.Equal(404, missingModelRes.StatusCode);

            // POST /oflo/pair/revoke is STRICT loopback-only -> 403 from LAN
            using (var lanRevokeReq = new HttpRequestMessage(HttpMethod.Post, $"{baseUrl}/oflo/pair/revoke"))
            {
                lanRevokeReq.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
                using var lanRevokeResp = await http.SendAsync(lanRevokeReq);
                Assert.Equal(HttpStatusCode.Forbidden, lanRevokeResp.StatusCode);
            }

            // Loopback POST /oflo/pair/revoke rotates token & clears clients
            simulatedRemoteIp = IPAddress.Loopback;
            using (var loopRevokeResp = await http.PostAsync($"{baseUrl}/oflo/pair/revoke", new StringContent("")))
            {
                Assert.Equal(HttpStatusCode.OK, loopRevokeResp.StatusCode);
                var rev = JsonSerializer.Deserialize<OfloRevokeResponse>(
                    await loopRevokeResp.Content.ReadAsStringAsync(), JsonOpts)!;
                Assert.True(rev.Ok);
                Assert.Equal(1, rev.RevokedClients);
                Assert.True(rev.TokenRotated);
            }
            Assert.Empty(pairing.GetPairedClients());

            // Previously valid Bearer token is now rejected with 401 Unauthorized
            simulatedRemoteIp = IPAddress.Parse("192.168.50.60");
            var revokedCheck = await control.GetConfigAsync("127.0.0.1", srv.BoundPort, token);
            Assert.False(revokedCheck.Ok);
            Assert.Equal(401, revokedCheck.StatusCode);
        }
        finally
        {
            try { Directory.Delete(tempDir, recursive: true); } catch { }
        }
    }

    [Fact]
    public async Task LiveLoopbackServer_Tailscale1006401_Returns403ForbiddenOnEveryRoute()
    {
        string tempDir = CreateTempDir("tailscale-403");
        try
        {
            string stateDir = Path.Combine(tempDir, "state");
            var cfgStore = new OfloConfigStore(stateDir, repoRootOverride: tempDir);
            string hostToken = cfgStore.EnsureHostAuthToken();
            var pairing = new LanPairingManager(cfgStore);
            var activePin = pairing.StartPairing().Pin;
            var telStore = new TelemetryStore(stateDir);

            using var srv = new LanStatsServer(
                telStore,
                port: 0,
                enableBackgroundServices: false,
                ofloConfigStore: cfgStore,
                pairingManager: pairing)
            {
                RemoteIpResolverOverride = _ => IPAddress.Parse("100.64.0.1")
            };
            srv.Start();

            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(5) };
            string baseUrl = $"http://127.0.0.1:{srv.BoundPort}";

            var probes = new (HttpMethod Method, string Route, string? Body, bool WithToken)[]
            {
                (HttpMethod.Get, "/stats", null, false),
                (HttpMethod.Get, "/oflo/info", null, false),
                (HttpMethod.Post, "/pair/start", "", false),
                (HttpMethod.Post, "/pair/claim", JsonSerializer.Serialize(new PairClaimRequest(activePin, "TailscaleNode")), false),
                (HttpMethod.Post, "/oflo/pair/revoke", "", true),
                (HttpMethod.Get, "/oflo/config", null, true),
                (HttpMethod.Get, "/oflo/models", null, true)
            };

            foreach (var (method, route, body, withToken) in probes)
            {
                using var req = new HttpRequestMessage(method, $"{baseUrl}{route}");
                if (withToken)
                    req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", hostToken);
                if (body != null)
                    req.Content = new StringContent(body, Encoding.UTF8, "application/json");
                using var resp = await http.SendAsync(req);
                Assert.Equal(HttpStatusCode.Forbidden, resp.StatusCode);
            }
        }
        finally
        {
            try { Directory.Delete(tempDir, recursive: true); } catch { }
        }
    }

    [Fact]
    public async Task StatsPoller_AutoSyncsRemoteConfigOnConfigVersionBump_AndNeverPromotesClientRole()
    {
        string tempDir = CreateTempDir("config-sync");
        try
        {
            string hostStateDir = Path.Combine(tempDir, "host", "state");
            string clientStateDir = Path.Combine(tempDir, "client", "state");
            var hostCfgStore = new OfloConfigStore(hostStateDir, repoRootOverride: Path.Combine(tempDir, "host"));
            var clientCfgStore = new OfloConfigStore(clientStateDir, repoRootOverride: Path.Combine(tempDir, "client"));

            hostCfgStore.Save(OfloConfig.Default with
            {
                Role = OfloRole.Host,
                ActiveModel = ActiveModelSelection.Empty with { Tag = "initial-model:7b" },
                Slots = SlotConfig.DefaultAuto with { ResolvedCount = 2 }
            }, projectCompatFiles: false);

            var pairing = new LanPairingManager(hostCfgStore);
            var hostTel = new TelemetryStore(hostStateDir);
            using var hostServer = new LanStatsServer(
                hostTel,
                port: 0,
                enableBackgroundServices: false,
                ofloConfigStore: hostCfgStore,
                pairingManager: pairing);
            hostServer.Start();

            // Pair Client with Host using OfloControlClient
            var started = pairing.StartPairing(routerPort: 11434, monitorPort: hostServer.BoundPort);
            using var controlClient = new OfloControlClient(clientCfgStore);
            var pairRes = await controlClient.ClaimPairAsync(
                hostIp: "127.0.0.1",
                pin: started.Pin,
                clientName: "Client-Test",
                monitorPort: hostServer.BoundPort,
                persistToStore: true);
            Assert.True(pairRes.Ok, pairRes.Error);
            Assert.Equal(OfloRole.Client, clientCfgStore.Load().Role);
            Assert.False(string.IsNullOrWhiteSpace(clientCfgStore.LoadSecrets().PairedHostToken));

            // Bump Host config version with updated active model, slots, and training config
            var updatedHostCfg = hostCfgStore.Save(hostCfgStore.Load() with
            {
                ActiveModel = ActiveModelSelection.Empty with
                {
                    Tag = "llama3.2:3b",
                    Digest = "sha256:abc123",
                    Family = "llama",
                    ParamSize = "3B",
                    Quant = "Q4_K_M"
                },
                Slots = SlotConfig.DefaultAuto with
                {
                    Mode = SlotAllocationMode.Manual,
                    ManualCount = 6,
                    ResolvedCount = 6
                },
                Training = TrainingSelectionConfig.Default with
                {
                    Method = TrainingMethod.Grpo,
                    BaseModelTag = "llama3.2:3b",
                    BaseModelDigest = "sha256:abc123"
                }
            }, projectCompatFiles: false);

            // Pre-warm hostServer.GetSnapshot() once before polling so cold CI VM WMI/registry probes
            // do not cause the first 3s HTTP client poll to time out and trip the peer circuit breaker.
            _ = hostServer.GetSnapshot();

            var syncedTcs = new TaskCompletionSource<OfloConfig>(TaskCreationOptions.RunContinuationsAsynchronously);
            var clientTel = new TelemetryStore(clientStateDir);
            using var poller = new StatsPoller(clientTel, clientCfgStore);
            poller.RemoteConfigSynced += cfg => syncedTcs.TrySetResult(cfg);

            var snap = await poller.PollOnceAsync();
            for (int attempt = 0; attempt < 3 && snap.ConfigVersion != updatedHostCfg.ConfigVersion; attempt++)
            {
                await Task.Delay(250);
                snap = await poller.PollOnceAsync();
            }
            Assert.False(poller.IsServerHostMode, "Role == Client must NEVER promote to host mode.");
            Assert.Equal(updatedHostCfg.ConfigVersion, snap.ConfigVersion);

            var completed = await Task.WhenAny(syncedTcs.Task, Task.Delay(TimeSpan.FromSeconds(5)));
            Assert.Same(syncedTcs.Task, completed);

            var synced = await syncedTcs.Task;
            Assert.Equal(OfloRole.Client, synced.Role);
            Assert.Equal("llama3.2:3b", synced.ActiveModel.Tag);
            Assert.Equal(6, synced.Slots.ResolvedCount);
            Assert.Equal(TrainingMethod.Grpo, synced.Training.Method);
            Assert.True(synced.ConfigVersion >= updatedHostCfg.ConfigVersion);

            // Verify projected client compatibility config reflects synced active model
            string clientCompatCfg = Path.Combine(tempDir, "client", "config.json");
            Assert.True(File.Exists(clientCompatCfg));
            Assert.Contains("llama3.2:3b", File.ReadAllText(clientCompatCfg, Encoding.UTF8));
        }
        finally
        {
            try { Directory.Delete(tempDir, recursive: true); } catch { }
        }
    }

    [Fact]
    public void LanStatsServer_ParseTrainingStatusTolerant_ReadsWave5TrainingFields()
    {
        string raw = "{"
            + "\"state\":\"running\","
            + "\"method\":\"grpo\","
            + "\"datasets\":[\"coding\",\"math\"],"
            + "\"baseModelTag\":\"qwen2.5-coder:14b\","
            + "\"baseModelDigest\":\"sha256:deadbeef\","
            + "\"grpoMeanReward\":0.78,"
            + "\"grpoPassRate\":0.64,"
            + "\"grpoKlDivergence\":0.042,"
            + "\"dpoRewardMargin\":1.25,"
            + "\"dpoWinAccuracy\":0.81"
            + "}";

        var parsed = LanStatsServer.ParseTrainingStatusTolerant(raw);
        Assert.Equal("grpo", parsed.Method);
        Assert.Equal(new[] { "coding", "math" }, parsed.Datasets);
        Assert.Equal("qwen2.5-coder:14b", parsed.BaseModelTag);
        Assert.Equal("sha256:deadbeef", parsed.BaseModelDigest);
        Assert.Equal(0.78, parsed.GrpoMeanReward);
        Assert.Equal(0.64, parsed.GrpoPassRate);
        Assert.Equal(0.042, parsed.GrpoKlDivergence);
        Assert.Equal(1.25, parsed.DpoRewardMargin);
        Assert.Equal(0.81, parsed.DpoWinAccuracy);
    }

    [Fact]
    public void LanDiscovery_MergeDiscoveredHost_PreservesPairingOpenAndGpuMetadata_AgainstStaleBeacon()
    {
        var t0 = DateTimeOffset.UtcNow;
        var fromCSharp = new DiscoveredLanHost(
            HostName: "SERVERPC",
            LanIp: "192.168.0.101",
            RouterPort: 11434,
            MonitorPort: 11435,
            GpuName: "NVIDIA RTX PRO 4000 Blackwell",
            VramTotalMb: 24467,
            ActiveModel: "gguf/DeepSeek-V4.1",
            Slots: 1,
            PairingOpen: true,
            LastSeenUtc: t0);
        var fromRustBeacon = new DiscoveredLanHost(
            HostName: "SERVERPC",
            LanIp: "192.168.0.101",
            RouterPort: 11434,
            MonitorPort: 11435,
            GpuName: "",
            VramTotalMb: 0,
            ActiveModel: "oflo-coordinator",
            Slots: 1,
            PairingOpen: false,
            LastSeenUtc: t0.AddMilliseconds(5));

        var merged = LanDiscoveryService.MergeDiscoveredHost(fromCSharp, fromRustBeacon, isAuthoritativeHttp: false);
        Assert.True(merged.PairingOpen);
        Assert.Equal("NVIDIA RTX PRO 4000 Blackwell", merged.GpuName);
        Assert.Equal(24467, merged.VramTotalMb);
        Assert.Equal("gguf/DeepSeek-V4.1", merged.ActiveModel);

        // Authoritative HTTP /oflo/info DOES update PairingOpen to false once pairing closes.
        var closedHttp = fromCSharp with { PairingOpen = false, LastSeenUtc = t0.AddSeconds(1) };
        var mergedAuth = LanDiscoveryService.MergeDiscoveredHost(merged, closedHttp, isAuthoritativeHttp: true);
        Assert.False(mergedAuth.PairingOpen);
    }

    [Fact]
    public void LanDiscovery_BuildPrivateSubnetSweepCandidates_ExcludesOwnAlreadyProbedAndTailscale()
    {
        var ifaces = new List<LocalClusterInterfaceInfo>
        {
            new(
                Address: IPAddress.Parse("192.168.0.49"),
                Broadcast: IPAddress.Parse("192.168.0.255"),
                NicName: "Ethernet",
                LinkClass: ClusterLinkClass.WiredEthernet,
                SpeedMbps: 2500,
                IsLinkLocal: false,
                SubnetMask: IPAddress.Parse("255.255.255.0")),
            new(
                Address: IPAddress.Parse("100.64.10.20"),
                Broadcast: IPAddress.Parse("100.64.10.255"),
                NicName: "Tailscale",
                LinkClass: ClusterLinkClass.Wifi,
                SpeedMbps: 1000,
                IsLinkLocal: false,
                SubnetMask: IPAddress.Parse("255.255.255.0"))
        };
        var probed = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { "192.168.0.1" };
        var candidates = LanDiscoveryService.BuildPrivateSubnetSweepCandidates(ifaces, probed);

        Assert.Contains(IPAddress.Parse("192.168.0.101"), candidates);
        Assert.DoesNotContain(IPAddress.Parse("192.168.0.49"), candidates);
        Assert.DoesNotContain(IPAddress.Parse("192.168.0.1"), candidates);
        Assert.All(candidates, ip => Assert.True(LanAddressPolicy.IsRfc1918Lan(ip)));
        Assert.All(candidates, ip => Assert.False(LanAddressPolicy.IsTailscaleCgnat(ip)));
    }
}
