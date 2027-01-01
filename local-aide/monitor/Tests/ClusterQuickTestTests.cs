using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Sockets;
using System.Reflection;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Views;
using LocalAideMonitor.Views.Settings;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class ClusterQuickTestTests : IDisposable
{
    private readonly string _tempRoot;

    public ClusterQuickTestTests()
    {
        _tempRoot = Path.Combine(Path.GetTempPath(), $"oflo-cluster-qt-{Guid.NewGuid():N}");
        Directory.CreateDirectory(_tempRoot);
    }

    public void Dispose()
    {
        Environment.SetEnvironmentVariable("OFLO_ENGINE_DIR", null);
        try { if (Directory.Exists(_tempRoot)) Directory.Delete(_tempRoot, recursive: true); } catch { }
    }

    private sealed class ScriptedHttpHandler : HttpMessageHandler
    {
        private readonly Func<HttpRequestMessage, CancellationToken, Task<HttpResponseMessage>> _handler;
        public List<(HttpMethod Method, Uri Uri, string? AuthHeader, string? Body)> Requests { get; } = new();

        public ScriptedHttpHandler(Func<HttpRequestMessage, CancellationToken, Task<HttpResponseMessage>> handler)
            => _handler = handler;

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            string? body = request.Content != null
                ? await request.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false)
                : null;
            string? auth = request.Headers.Authorization?.ToString();
            lock (Requests)
                Requests.Add((request.Method, request.RequestUri!, auth, body));
            return await _handler(request, cancellationToken).ConfigureAwait(false);
        }
    }

    private static HttpResponseMessage JsonResp(HttpStatusCode status, string json, string mediaType = "application/json")
        => new(status) { Content = new StringContent(json, Encoding.UTF8, mediaType) };

    private static HttpResponseMessage StreamResp(string payload, string mediaType, string? backendNode = null)
    {
        var resp = new HttpResponseMessage(HttpStatusCode.OK)
        {
            Content = new StringContent(payload, Encoding.UTF8, mediaType)
        };
        if (!string.IsNullOrWhiteSpace(backendNode))
            resp.Headers.TryAddWithoutValidation("X-Oflo-Backend-Node", backendNode);
        return resp;
    }

    // ── 1. Role-aware distributed endpoint routing ────────────────────────────

    [Fact]
    public void ResolveEndpoint_LocalRoles_RouteToLoopbackRouterWithDirectEngineFallback()
    {
        string engDir = Path.Combine(_tempRoot, "engine-ports");
        Directory.CreateDirectory(engDir);
        File.WriteAllText(
            Path.Combine(engDir, "engine-config.json"),
            "{\"routerPort\":11434,\"enginePort\":11436}",
            Encoding.UTF8);
        var secrets = new OfloSecrets { HostAuthToken = "local-host-secret" };

        var solo = ClusterPromptRouter.ResolveEndpoint(
            OfloConfig.Default with { Role = OfloRole.Standalone }, secrets, engineDir: engDir);
        Assert.Equal(EngineTargetMode.LocalEngine, solo.TargetMode);
        Assert.Equal("Solo", solo.RoleLabel);
        Assert.False(solo.IsRemote);
        Assert.Equal("http://127.0.0.1:11434", solo.PrimaryInferenceUrl);
        Assert.Contains("http://127.0.0.1:11436", solo.FallbackInferenceUrls);
        Assert.Equal("local-host-secret", solo.BearerToken);

        var host = ClusterPromptRouter.ResolveEndpoint(
            OfloConfig.Default with { Role = OfloRole.Host }, secrets, engineDir: engDir);
        Assert.Equal("Host", host.RoleLabel);
        Assert.Equal("http://127.0.0.1:11434", host.PrimaryInferenceUrl);
        Assert.Contains("http://127.0.0.1:11436", host.FallbackInferenceUrls);

        var clusterServer = ClusterPromptRouter.ResolveEndpoint(
            OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                Cluster = ClusterConfigDto.Default with { Enabled = true, NodeMode = ClusterMachineRole.Server }
            },
            secrets,
            engineDir: engDir);
        Assert.Equal("Cluster Server", clusterServer.RoleLabel);
        Assert.Equal("http://127.0.0.1:11434", clusterServer.PrimaryInferenceUrl);
        Assert.Contains("http://127.0.0.1:11436", clusterServer.FallbackInferenceUrls);

        // Custom routerPort/enginePort from engine-config.json
        File.WriteAllText(
            Path.Combine(engDir, "engine-config.json"),
            "{\"routerPort\":12434,\"enginePort\":12436}",
            Encoding.UTF8);
        var customPorts = ClusterPromptRouter.ResolveEndpoint(
            OfloConfig.Default with { Role = OfloRole.Host }, secrets, engineDir: engDir);
        Assert.Equal("http://127.0.0.1:12434", customPorts.PrimaryInferenceUrl);
        Assert.Contains("http://127.0.0.1:12436", customPorts.FallbackInferenceUrls);
    }

    [Fact]
    public void ResolveEndpoint_PairedClientAndClusterConsumer_UseRemoteLanOrDirectEthernetAndNeverLoopback()
    {
        var secrets = new OfloSecrets { PairedHostToken = "paired-bearer-xyz" };

        var clientCfg = OfloConfig.Default with
        {
            Role = OfloRole.Client,
            LanHost = new LanHostBinding("192.168.1.50", "SERVERPC", 11434, 11435, DateTimeOffset.UtcNow)
        };
        var clientEp = ClusterPromptRouter.ResolveEndpoint(
            clientCfg,
            secrets,
            liveActiveServerHost: "127.0.0.1", // stale loopback MUST be ignored for remote role
            failoverCandidateIps: new[] { "127.0.0.1", "192.168.1.51" });
        Assert.True(clientEp.IsRemote);
        Assert.True(clientEp.CanSendPrompts);
        Assert.Equal("http://192.168.1.50:11434", clientEp.PrimaryInferenceUrl);
        Assert.Equal("http://192.168.1.50:11435", clientEp.MonitorBaseUrl);
        Assert.Equal("paired-bearer-xyz", clientEp.BearerToken);
        Assert.Contains("http://192.168.1.51:11434", clientEp.FallbackInferenceUrls);
        Assert.DoesNotContain(clientEp.AllInferenceBaseUrls, u => u.Contains("127.0.0.1", StringComparison.Ordinal));

        // Cluster Consumer over direct Ethernet 169.254.x.x with RFC1918 failover
        var consumerCfg = OfloConfig.Default with
        {
            Role = OfloRole.Cluster,
            NetworkLinkMode = ClusterNetworkLinkMode.Ethernet,
            Cluster = ClusterConfigDto.Default with
            {
                Enabled = true,
                NodeMode = ClusterMachineRole.Host,
                TransportMode = ClusterTransportMode.EthernetDirect
            },
            LanHost = new LanHostBinding("169.254.42.10", "MAIN-GPU", 11434, 11435, DateTimeOffset.UtcNow)
        };
        var consumerEp = ClusterPromptRouter.ResolveEndpoint(
            consumerCfg,
            secrets,
            failoverCandidateIps: new[] { "192.168.1.25", "100.88.1.9" }); // Tailscale IP must be filtered out
        Assert.True(consumerEp.CanSendPrompts);
        Assert.Equal("Cluster Consumer", consumerEp.RoleLabel);
        Assert.Equal("http://169.254.42.10:11434", consumerEp.PrimaryInferenceUrl);
        Assert.Contains("http://192.168.1.25:11434", consumerEp.FallbackInferenceUrls);
        Assert.DoesNotContain(consumerEp.AllInferenceBaseUrls, u => u.Contains("100.88.1.9", StringComparison.Ordinal));
        Assert.DoesNotContain(consumerEp.AllInferenceBaseUrls, u => u.Contains("127.0.0.1", StringComparison.Ordinal));
    }

    [Fact]
    public void ResolveEndpoint_UnpairedOrForbiddenRemote_ReturnsStructuredOfloErrCode()
    {
        var unpaired = ClusterPromptRouter.ResolveEndpoint(
            OfloConfig.Default with { Role = OfloRole.Client, LanHost = null });
        Assert.True(unpaired.IsUnpaired);
        Assert.False(unpaired.CanSendPrompts);
        Assert.Equal("OFLO_ERR_PAIRING_FAILED", unpaired.BlockDiagnostic?.ErrorCode);

        var tailscaleBlocked = ClusterPromptRouter.ResolveEndpoint(
            OfloConfig.Default with
            {
                Role = OfloRole.Client,
                LanHost = new LanHostBinding("100.64.12.5", "TS-BOX", 11434, 11435, DateTimeOffset.UtcNow)
            });
        Assert.False(tailscaleBlocked.CanSendPrompts);
        Assert.Equal("OFLO_ERR_FORBIDDEN_PEER", tailscaleBlocked.BlockDiagnostic?.ErrorCode);
        Assert.Empty(tailscaleBlocked.AllInferenceBaseUrls);
    }

    [Fact]
    public void CreateStreamingHttpClient_ConfiguresThreeSecondConnectTimeoutAndNoProxy()
    {
        using var client = ClusterPromptStreamingClient.CreateStreamingHttpClient();
        Assert.Equal(Timeout.InfiniteTimeSpan, client.Timeout);

        var handlerField = typeof(HttpMessageInvoker).GetField("_handler", BindingFlags.Instance | BindingFlags.NonPublic);
        Assert.NotNull(handlerField);
        var socketsHandler = Assert.IsType<SocketsHttpHandler>(handlerField!.GetValue(client));
        Assert.Equal(TimeSpan.FromSeconds(3), socketsHandler.ConnectTimeout);
        Assert.False(socketsHandler.UseProxy);
    }

    // ── 2. Clustered model picker reconciliation ─────────────────────────────

    [Fact]
    public void ReconcileModels_ReconcilesActiveModelV1ModelsApiTagsAndSyncedCatalogPreservingStandaloneGguf()
    {
        var (active, models) = ClusterModelCatalogReconciler.ReconcileModels(
            configActiveModel: "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S",
            routerLoadedModel: "auto",
            infoActiveModel: "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S",
            v1ModelIds: new[]
            {
                @"D:\models\DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf",
                "qwen2.5-coder:14b"
            },
            apiTagModels: new[] { "qwen2.5-coder:14b", "llama3.1:8b" },
            syncedCatalogModels: new[] { "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S", "qwen3:32b" });

        Assert.Equal("gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S", active);
        Assert.Equal("gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S", models[0]);
        Assert.Contains("qwen2.5-coder:14b", models);
        Assert.Contains("llama3.1:8b", models);
        Assert.Contains("qwen3:32b", models);
        Assert.DoesNotContain(models, m => m.Equals("auto", StringComparison.OrdinalIgnoreCase));
        Assert.DoesNotContain(models, m => m.Contains("-00001-of-00005.gguf", StringComparison.OrdinalIgnoreCase));
        Assert.Equal(4, models.Count);
    }

    [Fact]
    public async Task ProbeEndpointAndCatalog_SendsBearerHeaderReconcilesGgufAndDoesNotMask503RouterHealth()
    {
        var handler = new ScriptedHttpHandler((req, _) =>
        {
            string path = req.RequestUri!.AbsolutePath;
            if (path == "/router/health")
                return Task.FromResult(JsonResp(HttpStatusCode.ServiceUnavailable, "{\"error\":\"engine_unavailable\",\"errorCode\":\"OFLO_ERR_ENGINE_UNAVAILABLE\",\"hint\":\"Wait for oflo-engine\"}"));
            if (path == "/router/status")
                return Task.FromResult(JsonResp(HttpStatusCode.OK, "{\"model\":\"gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S\",\"engine\":\"oflo-engine\",\"poolMode\":\"wired_rpc\"}"));
            if (path == "/v1/models")
                return Task.FromResult(JsonResp(HttpStatusCode.OK, "{\"data\":[{\"id\":\"gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S\"}]}"));
            if (path == "/api/tags")
                return Task.FromResult(JsonResp(HttpStatusCode.OK, "{\"models\":[{\"name\":\"qwen2.5-coder:14b\"}]}"));
            if (path == "/oflo/info")
                return Task.FromResult(JsonResp(HttpStatusCode.OK, "{\"activeModel\":\"gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S\"}"));
            if (path == "/oflo/models")
                return Task.FromResult(JsonResp(HttpStatusCode.OK, "{\"activeModelTag\":\"gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S\",\"models\":[{\"tag\":\"gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S\"},{\"tag\":\"qwen3:32b\"}]}"));
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.NotFound));
        });

        using var http = new HttpClient(handler);
        var cfg = OfloConfig.Default with
        {
            Role = OfloRole.Client,
            LanHost = new LanHostBinding("192.168.1.50", "SERVERPC", 11434, 11435, DateTimeOffset.UtcNow),
            ActiveModel = ActiveModelSelection.Empty with { Tag = "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S" }
        };
        var endpoint = ClusterPromptRouter.ResolveEndpoint(cfg, new OfloSecrets { PairedHostToken = "tok-123" });

        var probe = await ClusterModelCatalogReconciler.ProbeEndpointAndCatalogAsync(endpoint, cfg, http);

        Assert.True(probe.RouterReachable);
        Assert.False(probe.EngineHealthy); // Explicit 503 on /router/health MUST NOT be masked by 200 on /v1/models
        Assert.Equal("OFLO_ERR_ENGINE_UNAVAILABLE", probe.Diagnostic?.ErrorCode);
        Assert.Equal("gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S", probe.ActiveModel);
        Assert.Contains("gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S", probe.Models);
        Assert.Contains("qwen3:32b", probe.Models);
        Assert.DoesNotContain(handler.Requests, r => r.Uri.AbsolutePath == "/api/tags"); // Zero Ollama /api/tags calls!
        Assert.Contains(handler.Requests, r => r.Uri.AbsolutePath == "/oflo/models" && r.AuthHeader == "Bearer tok-123");
    }

    // ── 3. Dual-protocol streaming, self-heal, metrics, cancellation, OFLO_ERR_* ─

    [Fact]
    public async Task StreamChat_OpenAiSse_StreamsLiveTokensComputesAccurateTtftMsAndDecodeTps()
    {
        string sse =
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n" +
            "data: {\"choices\":[{\"delta\":{\"content\":\" cluster\"}}]}\n\n" +
            "data: {\"choices\":[{\"delta\":{\"content\":\"!\"}}]}\n\n" +
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":14,\"completion_tokens\":42},\"timings\":{\"predicted_n\":42,\"predicted_ms\":500.0,\"predicted_per_second\":84.0}}\n\n" +
            "data: [DONE]\n\n";

        var handler = new ScriptedHttpHandler((req, _) =>
        {
            Assert.Equal("/v1/chat/completions", req.RequestUri!.AbsolutePath);
            Assert.Equal("Bearer remote-tok", req.Headers.Authorization?.ToString());
            return Task.FromResult(StreamResp(sse, "text/event-stream", backendNode: "server-rtx"));
        });

        using var http = new HttpClient(handler);
        var endpoint = ClusterPromptRouter.ResolveEndpoint(
            OfloConfig.Default with
            {
                Role = OfloRole.Client,
                LanHost = new LanHostBinding("192.168.1.90", "GPU-SRV", 11434, 11435, DateTimeOffset.UtcNow)
            },
            new OfloSecrets { PairedHostToken = "remote-tok" });

        var streamed = new List<string>();
        var result = await ClusterPromptStreamingClient.StreamChatAsync(
            endpoint,
            "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S",
            new[] { new Dictionary<string, string> { ["role"] = "user", ["content"] = "Say hi" } },
            maxTokens: 64,
            prefixHash: "abcd1234",
            http: http,
            onToken: (piece, _) => streamed.Add(piece));

        Assert.True(result.Ok, result.Error?.FormatSingleLine());
        Assert.Equal("Hello cluster!", result.AnswerText);
        Assert.Equal(new[] { "Hello", " cluster", "!" }, streamed);
        Assert.Equal("SSE", result.Metrics.ProtocolUsed);
        Assert.Equal("server-rtx", result.Metrics.BackendNode);
        Assert.True(result.Metrics.TtftMs.HasValue && result.Metrics.TtftMs.Value >= 0);
        Assert.Equal(84.0, result.Metrics.DecodeTokPerSec!.Value, precision: 2);
        Assert.Equal(42, result.Metrics.OutputTokens);
        Assert.Equal(14, result.Metrics.PromptTokens);
        Assert.Contains("ms", result.Metrics.FormatBadge());
        Assert.Contains("84.0 tok/s", result.Metrics.FormatBadge());
        Assert.Contains("gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S", handler.Requests[0].Body!);
    }

    [Fact]
    public void ComputeMetrics_HonestMeasuredTelemetry_NeverFabricatesFromChunksAndComputesDecodeTpsFromRealUsage()
    {
        // When server omits usage/timings, MetricsMeasured MUST be false (never fabricate from streamedChunks!)
        var unmeasured = ClusterPromptStreamingClient.ComputeMetrics(
            ttftMs: 120.0, lastTokenMs: 370.0, totalElapsedMs: 370.0,
            streamedChunks: 11, null, null, null, null, null, null, null,
            "SSE", "http://127.0.0.1:11434", "", false);
        Assert.False(unmeasured.MetricsMeasured);
        Assert.Null(unmeasured.DecodeTokPerSec);
        Assert.Equal(0, unmeasured.OutputTokens);
        Assert.Contains("—", unmeasured.FormatBadge());
        Assert.Equal(120.0, unmeasured.TtftMs!.Value, precision: 2);

        // When real usage completion_tokens=11 is reported over 250ms decode after TTFT => exact 40.0 tok/s
        var decoded = ClusterPromptStreamingClient.ComputeMetrics(
            ttftMs: 120.0, lastTokenMs: 370.0, totalElapsedMs: 370.0,
            streamedChunks: 11, serverCompletionTokens: 11, null, null, null, null, null, null,
            "SSE", "http://127.0.0.1:11434", "", false);
        Assert.True(decoded.MetricsMeasured);
        Assert.Equal(40.0, decoded.DecodeTokPerSec!.Value, precision: 2);
        Assert.Equal(11, decoded.OutputTokens);
    }

    [Fact]
    public async Task StreamChat_PureOpenAiSse_NeverCallsOllamaApiChatAndAutoHealsOnHttp500WithMicroProbe()
    {
        int chatAttempts = 0;
        string? ensureBody = null;
        var handler = new ScriptedHttpHandler((req, _) =>
        {
            Assert.NotEqual("/api/chat", req.RequestUri!.AbsolutePath); // Zero Ollama /api/chat fallback!
            if (req.RequestUri.AbsolutePath == "/oflo/engine/ensure")
            {
                ensureBody = req.Content?.ReadAsStringAsync().GetAwaiter().GetResult();
                return Task.FromResult(JsonResp(HttpStatusCode.OK, "{\"ok\":true,\"message\":\"Micro-probe passed\"}"));
            }
            if (req.RequestUri.AbsolutePath == "/v1/chat/completions")
            {
                chatAttempts++;
                if (chatAttempts == 1)
                    return Task.FromResult(JsonResp(HttpStatusCode.InternalServerError, "{\"error\":\"engine_500\"}"));
                string sse =
                    "data: {\"choices\":[{\"delta\":{\"content\":\"OK\"}}]}\n\n" +
                    "data: {\"choices\":[{\"delta\":{\"content\":\" ready\"}}]}\n\n" +
                    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":20},\"timings\":{\"predicted_per_second\":50.0}}\n\n" +
                    "data: [DONE]\n\n";
                return Task.FromResult(StreamResp(sse, "text/event-stream"));
            }
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.BadRequest));
        });

        using var http = new HttpClient(handler);
        var endpoint = ClusterPromptRouter.ResolveEndpoint(
            OfloConfig.Default with
            {
                Role = OfloRole.Client,
                LanHost = new LanHostBinding("192.168.1.90", "GPU-SRV", 11434, 11435, DateTimeOffset.UtcNow)
            },
            new OfloSecrets { PairedHostToken = "tok" });

        var tokens = new List<string>();
        var result = await ClusterPromptStreamingClient.StreamChatAsync(
            endpoint,
            "gguf/Qwen3-8B-Q4_K_M",
            new[] { new Dictionary<string, string> { ["role"] = "user", ["content"] = "Ping" } },
            maxTokens: 64,
            prefixHash: "sse500",
            http: http,
            onToken: (p, _) => tokens.Add(p));

        Assert.True(result.Ok, result.Error?.FormatSingleLine());
        Assert.True(result.Metrics.TriggeredSelfHeal);
        Assert.Equal("OK ready", result.AnswerText);
        Assert.Equal(new[] { "OK", " ready" }, tokens);
        Assert.Equal("SSE", result.Metrics.ProtocolUsed);
        Assert.Equal(20, result.Metrics.OutputTokens);
        Assert.Equal(50.0, result.Metrics.DecodeTokPerSec!.Value, precision: 2);
        Assert.NotNull(ensureBody);
        Assert.Contains("runMicroProbe", ensureBody!, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain(handler.Requests, r => r.Uri.AbsolutePath == "/api/chat");
    }

    [Fact]
    public async Task StreamChat_RemoteConnectFailureTriggersSelfHealAndRetriesWithoutTouchingLoopback()
    {
        bool healed = false;
        var handler = new ScriptedHttpHandler((req, _) =>
        {
            Assert.NotEqual("127.0.0.1", req.RequestUri!.Host);
            if (req.RequestUri.AbsolutePath == "/oflo/engine/ensure")
            {
                Assert.Equal("Bearer cluster-tok", req.Headers.Authorization?.ToString());
                healed = true;
                return Task.FromResult(JsonResp(HttpStatusCode.OK, "{\"ok\":true,\"routerHealthy\":true}"));
            }
            if (req.RequestUri.AbsolutePath == "/v1/chat/completions")
            {
                if (!healed)
                    throw new HttpRequestException("Connection refused", new SocketException((int)SocketError.ConnectionRefused));
                string sse = "data: {\"choices\":[{\"delta\":{\"content\":\"Healed!\"}}]}\n\ndata: [DONE]\n\n";
                return Task.FromResult(StreamResp(sse, "text/event-stream"));
            }
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.NotFound));
        });

        using var http = new HttpClient(handler);
        var endpoint = ClusterPromptRouter.ResolveEndpoint(
            OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                NetworkLinkMode = ClusterNetworkLinkMode.Ethernet,
                Cluster = ClusterConfigDto.Default with { Enabled = true, NodeMode = ClusterMachineRole.Host, TransportMode = ClusterTransportMode.EthernetDirect },
                LanHost = new LanHostBinding("169.254.12.2", "SERVER-ETH", 11434, 11435, DateTimeOffset.UtcNow)
            },
            new OfloSecrets { PairedHostToken = "cluster-tok" });

        var result = await ClusterPromptStreamingClient.StreamChatAsync(
            endpoint,
            "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S",
            new[] { new Dictionary<string, string> { ["role"] = "user", ["content"] = "ping" } },
            maxTokens: 32,
            prefixHash: "heal-1",
            http: http);

        Assert.True(result.Ok, result.Error?.FormatSingleLine());
        Assert.True(result.Metrics.TriggeredSelfHeal);
        Assert.Equal("Healed!", result.AnswerText);
        Assert.Contains(handler.Requests, r => r.Uri.AbsolutePath == "/oflo/engine/ensure");
        Assert.DoesNotContain(handler.Requests, r => r.Uri.Host == "127.0.0.1");
    }

    [Fact]
    public async Task StreamChat_SoloRouterDownFallsBackToDirectEnginePort11436()
    {
        var handler = new ScriptedHttpHandler((req, _) =>
        {
            if (req.RequestUri!.Port == 11434)
                throw new HttpRequestException("Router down", new SocketException((int)SocketError.ConnectionRefused));
            if (req.RequestUri.Port == 11436 && req.RequestUri.AbsolutePath == "/v1/chat/completions")
                return Task.FromResult(StreamResp("data: {\"choices\":[{\"delta\":{\"content\":\"Direct11436\"}}]}\n\ndata: [DONE]\n\n", "text/event-stream"));
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.NotFound));
        });

        using var http = new HttpClient(handler);
        var endpoint = ClusterPromptRouter.ResolveEndpoint(OfloConfig.Default with { Role = OfloRole.Host });

        var result = await ClusterPromptStreamingClient.StreamChatAsync(
            endpoint,
            "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S",
            new[] { new Dictionary<string, string> { ["role"] = "user", ["content"] = "ping" } },
            maxTokens: 32,
            prefixHash: "solo-fb",
            http: http);

        Assert.True(result.Ok, result.Error?.FormatSingleLine());
        Assert.Equal("Direct11436", result.AnswerText);
        Assert.Equal("http://127.0.0.1:11436", result.Metrics.EndpointUsed);
    }

    [Fact]
    public async Task StreamChat_ReturnsStructuredOfloErrCodesAndSupportsCancellation()
    {
        // 1. Remote unreachable after self-heal -> OFLO_ERR_RPC_DISCONNECTED (never loopback)
        var deadHandler = new ScriptedHttpHandler((req, _) =>
        {
            Assert.NotEqual("127.0.0.1", req.RequestUri!.Host);
            throw new HttpRequestException("No route to host", new SocketException((int)SocketError.HostUnreachable));
        });
        using var deadHttp = new HttpClient(deadHandler);
        var remoteEp = ClusterPromptRouter.ResolveEndpoint(
            OfloConfig.Default with
            {
                Role = OfloRole.Client,
                LanHost = new LanHostBinding("192.168.1.99", "DEAD-SRV", 11434, 11435, DateTimeOffset.UtcNow)
            },
            new OfloSecrets { PairedHostToken = "tok" });

        var deadRes = await ClusterPromptStreamingClient.StreamChatAsync(
            remoteEp, "qwen3:32b",
            new[] { new Dictionary<string, string> { ["role"] = "user", ["content"] = "hi" } },
            32, "dead1", deadHttp);
        Assert.False(deadRes.Ok);
        Assert.Equal("OFLO_ERR_RPC_DISCONNECTED", deadRes.Error?.ErrorCode);
        Assert.True(deadRes.Metrics.TriggeredSelfHeal);

        // 2. 503 training_active -> OFLO_ERR_CLUSTER_CONFLICT (does not spin retrying)
        int calls = 0;
        var trainHandler = new ScriptedHttpHandler((_, _) =>
        {
            calls++;
            return Task.FromResult(JsonResp(HttpStatusCode.ServiceUnavailable, "{\"error\":{\"code\":\"training_active\",\"message\":\"LoRA training holds GPU\"}}"));
        });
        using var trainHttp = new HttpClient(trainHandler);
        var localEp = ClusterPromptRouter.ResolveEndpoint(OfloConfig.Default with { Role = OfloRole.Standalone });
        var trainRes = await ClusterPromptStreamingClient.StreamChatAsync(
            localEp, "qwen3:32b",
            new[] { new Dictionary<string, string> { ["role"] = "user", ["content"] = "hi" } },
            32, "train1", trainHttp, retryWindowSeconds: 5, retryDelayMs: 10);
        Assert.False(trainRes.Ok);
        Assert.Equal("OFLO_ERR_CLUSTER_CONFLICT", trainRes.Error?.ErrorCode);
        Assert.Equal(1, calls);

        // 3. Cancellation
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        var cancelRes = await ClusterPromptStreamingClient.StreamChatAsync(
            localEp, "qwen3:32b",
            new[] { new Dictionary<string, string> { ["role"] = "user", ["content"] = "hi" } },
            32, "cancel1", trainHttp, ct: cts.Token);
        Assert.True(cancelRes.Canceled);
    }

    // ── 4. EngineOrchestratorService clustered switch & RPC pool reconfigure ─

    [Fact]
    public void EngineOrchestrator_AlwaysNormalizesToNativeOfloEngineAndPassesFlag()
    {
        Assert.Equal("oflo-engine", EngineOrchestratorService.NormalizeEngineMode("llama-server"));
        Assert.Equal("oflo-engine", EngineOrchestratorService.NormalizeEngineMode("ollama", "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S"));
        Assert.Equal("oflo-engine", EngineOrchestratorService.NormalizeEngineMode("ollama", "qwen2.5-coder:14b"));

        var args = EngineOrchestratorService.BuildRustSwitchEngineArgs("gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S", SlotConfig.DefaultAuto);
        int engIdx = Array.IndexOf(args, "--engine");
        Assert.True(engIdx >= 0 && engIdx + 1 < args.Length);
        Assert.Equal("oflo-engine", args[engIdx + 1]);
    }

    [Fact]
    public async Task EngineOrchestrator_ClusterServerRpcPoolReconfigure_UsesOfloEngineRouterHealthWithoutLegacy11436()
    {
        string stateDir = Path.Combine(_tempRoot, "rpc-state");
        string engineDir = Path.Combine(_tempRoot, "rpc-engine");
        string ggufDir = Path.Combine(_tempRoot, "rpc-gguf");
        string ollamaDir = Path.Combine(_tempRoot, "rpc-ollama");
        Directory.CreateDirectory(stateDir);
        Directory.CreateDirectory(engineDir);
        Directory.CreateDirectory(ggufDir);
        Directory.CreateDirectory(ollamaDir);
        Environment.SetEnvironmentVariable("OFLO_ENGINE_DIR", engineDir);

        // Create a standalone multi-shard GGUF (DeepSeek-V4.1-Flash-1214-UD-IQ1_S)
        string shardPath = Path.Combine(ggufDir, "DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00002.gguf");
        WriteMinimalGguf(shardPath, "deepseek41");
        string shard2Path = Path.Combine(ggufDir, "DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00002-of-00002.gguf");
        WriteMinimalGguf(shard2Path, "deepseek41");

        var store = new OfloConfigStore(stateDir, _tempRoot);
        store.Save(store.Load() with
        {
            Role = OfloRole.Cluster,
            OllamaModelsDir = ollamaDir,
            Cluster = ClusterConfigDto.Default with
            {
                Enabled = true,
                NodeMode = ClusterMachineRole.Server,
                ForcePipelinePool = true
            },
            ActiveModel = ActiveModelSelection.Empty with { Tag = "old:7b", EngineMode = "llama-server" }
        }, projectCompatFiles: false);

        var catalog = new GgufModelCatalog(store)
        {
            ModelDirsOverride = new[] { ggufDir },
            GpuTotalVramMbProbeOverride = () => 24576
        };

        int routerStatusPollCount = 0;
        bool rebalanced = false;
        var handler = new ScriptedHttpHandler((req, _) =>
        {
            string path = req.RequestUri!.AbsolutePath;
            if (path == "/oflo/cluster/status")
            {
                return Task.FromResult(JsonResp(HttpStatusCode.OK,
                    "{\"inferencePoolMode\":\"wired_rpc\",\"leases\":[{\"leaseState\":\"active\",\"capability\":{\"online\":true,\"contributeHardware\":true,\"rpcServerReady\":true}}]}"));
            }
            if (path == "/oflo/cluster/rebalance")
            {
                rebalanced = true;
                return Task.FromResult(JsonResp(HttpStatusCode.OK, "{\"ok\":true}"));
            }
            if (path == "/router/status")
            {
                routerStatusPollCount++;
                // First poll still reconfiguring; second poll ready with new gguf model
                if (routerStatusPollCount == 1)
                    return Task.FromResult(JsonResp(HttpStatusCode.OK, "{\"model\":\"old:7b\",\"rpcReconfiguring\":true}"));
                return Task.FromResult(JsonResp(HttpStatusCode.OK, "{\"model\":\"gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S\",\"rpcReconfiguring\":false,\"engine\":\"oflo-engine-in-process-v8\"}"));
            }
            if (path == "/router/health")
            {
                return Task.FromResult(JsonResp(HttpStatusCode.OK, "{\"ok\":true,\"engine\":\"oflo-engine-in-process-v8\"}"));
            }
            if (req.RequestUri.Port == 11436)
            {
                // Verify we NEVER fail due to legacy :11436 absence when /router/health is 200 OK
                throw new InvalidOperationException("Should not require legacy :11436 when /router/health is healthy");
            }
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.NotFound));
        });

        using var mockHttp = new HttpClient(handler);
        using var orch = new EngineOrchestratorService(store, catalog)
        {
            EffectiveVramMbProvider = () => 40960,
            LocalSoloVramMbProviderOverride = () => 16384,
            ClusterHttpClientOverride = mockHttp,
            ClusterPipelinePollDelayMs = 1,
            ClusterPipelineMaxPolls = 5,
            SwitchRunnerOverride = (_, _, _) => throw new InvalidOperationException("Solo switch-engine should not run when RPC pool reconfigure succeeds")
        };

        var res = await orch.ApplyModelAndSlotsAsync("gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S", SlotAllocationMode.Auto, null, restartEngine: true);

        Assert.True(res.Ok, res.Message + " | " + res.ErrorDetail);
        Assert.True(rebalanced);
        Assert.Equal(2, routerStatusPollCount);
        Assert.Equal("oflo-engine", res.Config.ActiveModel.EngineMode);
        Assert.Equal("gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S", res.Config.ActiveModel.Tag);
    }

    [Fact]
    public async Task EngineOrchestrator_ClusterRpcReconfigure_FailsFastOnFatalSpawnErrorAndRollsBack()
    {
        string stateDir = Path.Combine(_tempRoot, "rpc-fail-state");
        string engineDir = Path.Combine(_tempRoot, "rpc-fail-engine");
        string ggufDir = Path.Combine(_tempRoot, "rpc-fail-gguf");
        string ollamaDir = Path.Combine(_tempRoot, "rpc-fail-ollama");
        Directory.CreateDirectory(stateDir);
        Directory.CreateDirectory(engineDir);
        Directory.CreateDirectory(ggufDir);
        Directory.CreateDirectory(ollamaDir);
        Environment.SetEnvironmentVariable("OFLO_ENGINE_DIR", engineDir);

        WriteMinimalGguf(Path.Combine(ggufDir, "DeepSeek-V4.1-Flash-1214-UD-IQ1_S.gguf"), "deepseek41");

        var store = new OfloConfigStore(stateDir, _tempRoot);
        store.Save(store.Load() with
        {
            Role = OfloRole.Cluster,
            OllamaModelsDir = ollamaDir,
            Cluster = ClusterConfigDto.Default with { Enabled = true, NodeMode = ClusterMachineRole.Server, ForcePipelinePool = true },
            ActiveModel = ActiveModelSelection.Empty with { Tag = "old:7b", EngineMode = "oflo-engine" }
        }, projectCompatFiles: false);

        var catalog = new GgufModelCatalog(store)
        {
            ModelDirsOverride = new[] { ggufDir },
            GpuTotalVramMbProbeOverride = () => 24576
        };

        int statusCalls = 0;
        var handler = new ScriptedHttpHandler((req, _) =>
        {
            string path = req.RequestUri!.AbsolutePath;
            if (path == "/oflo/cluster/status")
            {
                statusCalls++;
                if (statusCalls == 1)
                    return Task.FromResult(JsonResp(HttpStatusCode.OK, "{\"inferencePoolMode\":\"wired_rpc\",\"leases\":[{\"leaseState\":\"active\",\"capability\":{\"online\":true,\"contributeHardware\":true,\"rpcServerReady\":true}}]}"));
                return Task.FromResult(JsonResp(HttpStatusCode.OK, "{\"inferencePoolMode\":\"solo\",\"clusterError\":\"[OFLO_ERR_ENGINE_SPAWN_FAILED] oflo-engine.exe missing\"}"));
            }
            if (path == "/oflo/cluster/rebalance")
                return Task.FromResult(JsonResp(HttpStatusCode.OK, "{\"ok\":true}"));
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.NotFound));
        });

        using var mockHttp = new HttpClient(handler);
        using var orch = new EngineOrchestratorService(store, catalog)
        {
            EffectiveVramMbProvider = () => 40960,
            LocalSoloVramMbProviderOverride = () => 16384,
            ClusterHttpClientOverride = mockHttp,
            ClusterPipelinePollDelayMs = 1,
            ClusterPipelineMaxPolls = 50,
            SwitchRunnerOverride = (_, _, _) => Task.FromResult((0, "")),
            HealthProbeOverride = (_, _, _) => Task.FromResult(true)
        };

        var res = await orch.ApplyModelAndSlotsAsync("gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S", SlotAllocationMode.Auto, null, restartEngine: true);

        Assert.False(res.Ok);
        Assert.True(res.RolledBack);
        Assert.Contains("OFLO_ERR_ENGINE_SPAWN_FAILED", res.ErrorDetail ?? "");
        Assert.Equal("old:7b", store.Load().ActiveModel.Tag);
        Assert.Equal(2, statusCalls); // Failed immediately on first post-rebalance poll instead of looping 50 times
    }

    // ── 5. LocalInferenceView & WorkflowView / WorkflowChatBody helpers ──────

    [Fact]
    public void LocalInferenceAndWorkflowHelpers_ReflectClusteredModelModeAndOfloErrDiagnostics()
    {
        var snap = new StatsSnapshot
        {
            LoadedModels = new List<OllamaModelInfo>(),
            RecentJobs = new List<TelemetryEvent>
            {
                new() { Model = "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S", Status = "done" }
            }
        };
        Assert.Equal(
            "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S",
            LocalInferenceView.ResolveDisplayedActiveModel(snap));

        var cfgWithModel = OfloConfig.Default with
        {
            ActiveModel = ActiveModelSelection.Empty with { Tag = "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S" }
        };
        Assert.Equal(
            "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S",
            LocalInferenceView.ResolveDisplayedActiveModel(new StatsSnapshot(), cfgWithModel));

        var multiGpuNodes = new List<ContributingGpuNodeDto>
        {
            new() { NodeId = "srv", MachineName = "SERVER", Role = "server", GpuName = "RTX 5090", VramTotalMb = 32768, Online = true },
            new() { NodeId = "host", MachineName = "WORKER", Role = "host", GpuName = "RTX 5080", VramTotalMb = 16384, Online = true }
        };
        Assert.Equal("CLUSTER", WorkflowView.ResolveClusterModeBadge(null, null, multiGpuNodes));

        var degradedHealth = new ConnectionHealthSnapshot
        {
            State = ClusterConnectionState.Degraded,
            ActiveServerIp = "169.254.12.2",
            ActiveRouterPort = 11434,
            RouterReachable = false
        };
        string banner = WorkflowChatBody.FormatInferenceBannerMessage(
            engineAvailable: true,
            engineError: "",
            connHealth: degradedHealth,
            endpoint: null,
            lastPromptError: null);
        Assert.Contains("OFLO_ERR_ENGINE_UNAVAILABLE", banner);
        Assert.Contains("169.254.12.2", banner);
    }

    [Fact]
    public async Task StreamChat_SeparatesReasoningContentAndFinalAnswerCleanly()
    {
        var handler = new ScriptedHttpHandler((req, _) =>
        {
            string sse =
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"37*40=1480\"}}]}\n\n" +
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\", +111=1591\"}}]}\n\n" +
                "data: {\"choices\":[{\"delta\":{\"content\":\"37 * 43 = 1591\"}}]}\n\n" +
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":16},\"timings\":{\"predicted_per_second\":45.0}}\n\n" +
                "data: [DONE]\n\n";
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(sse, Encoding.UTF8, "text/event-stream")
            });
        });

        using var http = new HttpClient(handler);
        var endpoint = ClusterPromptRouter.ResolveEndpoint(
            OfloConfig.Default with { Role = OfloRole.Standalone },
            new OfloSecrets());

        var streamed = new StringBuilder();
        var result = await LocalInferenceClient.StreamChatAsync(
            endpoint,
            "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S",
            new[] { new Dictionary<string, string> { ["role"] = "user", ["content"] = "What is 37 * 43?" } },
            maxTokens: 256,
            prefixHash: "math1234",
            http: http,
            onToken: (piece, _) => streamed.Append(piece));

        Assert.True(result.Ok, result.Error?.FormatSingleLine());
        Assert.Equal("37*40=1480, +111=1591", result.ThinkingText);
        Assert.Equal("37 * 43 = 1591", result.AnswerText);
        Assert.Equal("[Thinking]\n37*40=1480, +111=1591\n\n[Answer]\n37 * 43 = 1591", streamed.ToString());
    }

    [Fact]
    public void StreamTokenPacer_InstantFirstToken_SmoothsBurstyClumps_AndPreservesSurrogatePairs()
    {
        var pacer = new StreamTokenPacer();

        // First chunk flushes immediately (0 ms TTFT overhead).
        Assert.Equal("Hello", pacer.Enqueue("Hello", nowMs: 10.0));
        Assert.Equal(0, pacer.BufferedLength);

        // Large bursty arrival queues and drains smoothly across multiple 16 ms frames instead of one clump.
        string burst = " world 🚀 this is a bursty token clump arriving after an NVMe stall!";
        Assert.Equal("", pacer.Enqueue(burst, nowMs: 180.0));
        Assert.Equal(burst.Length, pacer.BufferedLength);

        var reassembled = new StringBuilder();
        int frames = 0;
        double t = 196.0;
        while (pacer.BufferedLength > 0 && frames < 64)
        {
            string frame = pacer.DequeueFrame(t);
            Assert.NotEmpty(frame);
            // Verify no broken UTF-16 surrogate halves in any single frame chunk.
            for (int i = 0; i < frame.Length; i++)
            {
                if (char.IsHighSurrogate(frame[i]))
                    Assert.True(i + 1 < frame.Length && char.IsLowSurrogate(frame[i + 1]), "split high surrogate");
                if (char.IsLowSurrogate(frame[i]))
                    Assert.True(i > 0 && char.IsHighSurrogate(frame[i - 1]), "orphaned low surrogate");
            }
            reassembled.Append(frame);
            frames++;
            t += 16.0;
        }
        reassembled.Append(pacer.DrainAll());

        Assert.Equal(burst, reassembled.ToString());
        Assert.True(frames >= 3, $"Expected burst to pace smoothly across >=3 frames, got {frames}");
    }

    [Fact]
    public void StreamTokenPacer_ContinuousUnderJitterySlowMoE_BridgesGapsAndGlidesToFinish()
    {
        var pacer = new StreamTokenPacer();

        // Simulate a realistic jittery ~8 tok/s MoE stream (4-6 char tokens with 60..280 ms gaps).
        var arrivals = new (double ms, string text)[]
        {
            (0.0, "Sure,"),
            (90.0, " let's"),
            (310.0, " solve"),
            (380.0, " 37 *"),
            (640.0, " 43 ="),
            (710.0, " 1591"),
            (980.0, " cleanly"),
            (1050.0, " without"),
            (1320.0, " any"),
            (1400.0, " jagged"),
            (1680.0, " pauses!"),
        };

        var expected = new StringBuilder();
        var rendered = new StringBuilder();
        int nextIdx = 0;

        // First arrival flushes immediately (0 ms TTFT).
        string first = pacer.Enqueue(arrivals[0].text, arrivals[0].ms);
        Assert.Equal(arrivals[0].text, first);
        expected.Append(arrivals[0].text);
        rendered.Append(first);
        nextIdx = 1;

        double lastVisualEmitMs = 0.0;
        double maxVisualGapMs = 0.0;
        int emitFramesAfterFirst = 0;

        // Simulate 120 Hz VSync frames (8.333 ms) across the entire stream.
        for (double t = 8.333; t <= 2200.0; t += 8.333)
        {
            while (nextIdx < arrivals.Length && arrivals[nextIdx].ms <= t)
            {
                Assert.Equal("", pacer.Enqueue(arrivals[nextIdx].text, arrivals[nextIdx].ms));
                expected.Append(arrivals[nextIdx].text);
                nextIdx++;
                if (nextIdx == arrivals.Length)
                    pacer.MarkCompleted();
            }

            string chunk = pacer.DequeueFrame(t);
            if (!string.IsNullOrEmpty(chunk))
            {
                rendered.Append(chunk);
                if (t >= 350.0 && nextIdx < arrivals.Length)
                    maxVisualGapMs = Math.Max(maxVisualGapMs, t - lastVisualEmitMs);
                lastVisualEmitMs = t;
                emitFramesAfterFirst++;
            }

            if (pacer.IsCompleted && pacer.BufferedLength == 0)
                break;
        }
        rendered.Append(pacer.DrainAll());

        Assert.Equal(expected.ToString(), rendered.ToString());
        // Raw token gaps hit 280 ms, but continuous elastic pacing keeps visual gaps much shorter!
        Assert.True(maxVisualGapMs < 170.0, $"Expected continuous glide (<170 ms max visual gap across 280 ms stalls), got {maxVisualGapMs:F1} ms");
        // Characters flow continuously across many frames rather than dumping in 10 token clumps.
        Assert.True(emitFramesAfterFirst >= 30, $"Expected fine continuous character glide (>=30 emitting frames), got {emitFramesAfterFirst}");
    }

    private static void WriteMinimalGguf(string path, string arch)
    {
        using var fs = File.Create(path);
        using var bw = new BinaryWriter(fs);
        bw.Write(0x46554747u); // "GGUF"
        bw.Write(3u);          // version 3
        bw.Write(1UL);         // tensor_count
        bw.Write(1UL);         // kv_count
        byte[] k = Encoding.UTF8.GetBytes("general.architecture");
        bw.Write((ulong)k.Length);
        bw.Write(k);
        bw.Write(8u);          // GGUF_TYPE_STRING
        byte[] v = Encoding.UTF8.GetBytes(arch);
        bw.Write((ulong)v.Length);
        bw.Write(v);
        byte[] t = Encoding.UTF8.GetBytes("blk.0.attn_k.weight");
        bw.Write((ulong)t.Length);
        bw.Write(t);
        bw.Write(1u);
        bw.Write(16UL);
        bw.Write(0u);
        bw.Write(0UL);
    }
}
