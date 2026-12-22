using System;
using System.Collections.Generic;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

public sealed record OfloHostInfo(
    [property: JsonPropertyName("app")] string App,
    [property: JsonPropertyName("hostName")] string HostName,
    [property: JsonPropertyName("role")] OfloRole Role,
    [property: JsonPropertyName("lanIps")] string[] LanIps,
    [property: JsonPropertyName("routerPort")] int RouterPort,
    [property: JsonPropertyName("monitorPort")] int MonitorPort,
    [property: JsonPropertyName("gpuName")] string GpuName,
    [property: JsonPropertyName("vramTotalMb")] int VramTotalMb,
    [property: JsonPropertyName("activeModel")] string ActiveModel,
    [property: JsonPropertyName("slots")] int Slots,
    [property: JsonPropertyName("pairingOpen")] bool PairingOpen,
    [property: JsonPropertyName("configVersion")] long ConfigVersion
);

public sealed record OfloRevokeResponse(
    [property: JsonPropertyName("ok")] bool Ok,
    [property: JsonPropertyName("revokedClients")] int RevokedClients,
    [property: JsonPropertyName("tokenRotated")] bool TokenRotated
);

public sealed record OfloModelsResponse(
    [property: JsonPropertyName("models")] List<OllamaModelDescriptor> Models,
    [property: JsonPropertyName("activeModelTag")] string ActiveModelTag,
    [property: JsonPropertyName("gpuVramTotalMb")] long GpuVramTotalMb
);

public sealed record OfloModelPullRequest(
    [property: JsonPropertyName("tag")] string Tag
);

public sealed record OfloModelPullStartResponse(
    [property: JsonPropertyName("ok")] bool Ok,
    [property: JsonPropertyName("tag")] string Tag,
    [property: JsonPropertyName("message")] string Message,
    [property: JsonPropertyName("state")] ModelPullState? State = null
);

public sealed record OfloApplyModelRequest(
    [property: JsonPropertyName("tag")] string Tag,
    [property: JsonPropertyName("slotMode")] SlotAllocationMode? SlotMode = null,
    [property: JsonPropertyName("manualSlots")] int? ManualSlots = null,
    [property: JsonPropertyName("kvCacheType")] string? KvCacheType = null,
    [property: JsonPropertyName("allowOllamaFallback")] bool AllowOllamaFallback = true,
    [property: JsonPropertyName("restartEngine")] bool RestartEngine = true
);

public sealed record OfloApplySlotsRequest(
    [property: JsonPropertyName("mode")] SlotAllocationMode Mode,
    [property: JsonPropertyName("manualCount")] int? ManualCount = null,
    [property: JsonPropertyName("kvCacheType")] string? KvCacheType = null,
    [property: JsonPropertyName("restartEngine")] bool RestartEngine = true
);

public sealed record OfloTrainingConfigResponse(
    [property: JsonPropertyName("ok")] bool Ok,
    [property: JsonPropertyName("message")] string Message,
    [property: JsonPropertyName("config")] OfloConfig? Config
);

public sealed record OfloRoutingConfigResponse(
    [property: JsonPropertyName("ok")] bool Ok,
    [property: JsonPropertyName("message")] string Message,
    [property: JsonPropertyName("routing")] RoutingPolicyConfig Routing,
    [property: JsonPropertyName("config")] OfloConfig? Config = null
);

public sealed record OfloApiResult<T>(
    bool Ok,
    int StatusCode,
    T? Data,
    string Error
)
{
    public static OfloApiResult<T> Success(T data, int statusCode = 200)
        => new(true, statusCode, data, "");

    public static OfloApiResult<T> Fail(int statusCode, string error)
        => new(false, statusCode, default, error);
}

/// <summary>
/// LAN-only HTTP control client targeting http://&lt;lanIp&gt;:11435 with Bearer auth from DPAPI secrets.
/// Strictly enforces LanAddressPolicy (RFC1918 + loopback only; rejects Tailscale 100.64.0.0/10
/// and public IPs before sending any HTTP request).
/// </summary>
public sealed class OfloControlClient : IDisposable
{
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNameCaseInsensitive = true
    };

    private static readonly TimeSpan DefaultRequestTimeout = TimeSpan.FromSeconds(8);
    private static readonly TimeSpan EngineApplyTimeout = TimeSpan.FromSeconds(125);

    private readonly OfloConfigStore? _configStore;
    private readonly HttpClient _http;
    private readonly bool _ownsHttpClient;

    public OfloControlClient(OfloConfigStore configStore, HttpClient? httpClient = null)
    {
        _configStore = configStore ?? throw new ArgumentNullException(nameof(configStore));
        if (httpClient != null)
        {
            _http = httpClient;
            _ownsHttpClient = false;
        }
        else
        {
            _http = CreateDefaultHttpClient();
            _ownsHttpClient = true;
        }
    }

    public OfloControlClient(HttpClient? httpClient = null)
    {
        _configStore = null;
        if (httpClient != null)
        {
            _http = httpClient;
            _ownsHttpClient = false;
        }
        else
        {
            _http = CreateDefaultHttpClient();
            _ownsHttpClient = true;
        }
    }

    private static HttpClient CreateDefaultHttpClient()
    {
        var handler = new SocketsHttpHandler
        {
            PooledConnectionLifetime = TimeSpan.FromSeconds(30),
            PooledConnectionIdleTimeout = TimeSpan.FromSeconds(15),
            ConnectTimeout = TimeSpan.FromSeconds(3)
        };
        return new HttpClient(handler, disposeHandler: true)
        {
            Timeout = TimeSpan.FromSeconds(135)
        };
    }

    public static bool TryBuildValidatedBaseUri(string? hostIp, int monitorPort, out Uri? baseUri, out string error)
    {
        baseUri = null;
        if (!LanAddressPolicy.TryValidateManualLanIp(hostIp, out string normalizedIp, out error))
            return false;

        int port = monitorPort is >= 1 and <= 65535 ? monitorPort : LanStatsServer.DefaultPort;
        baseUri = new Uri($"http://{normalizedIp}:{port}", UriKind.Absolute);
        return true;
    }

    private bool TryResolveTarget(
        string? hostIpOverride,
        int? monitorPortOverride,
        string? bearerTokenOverride,
        out Uri? baseUri,
        out string normalizedIp,
        out int resolvedPort,
        out string? token,
        out string error)
    {
        baseUri = null;
        normalizedIp = "";
        resolvedPort = LanStatsServer.DefaultPort;
        token = null;
        error = "";

        string? rawIp = hostIpOverride;
        int port = monitorPortOverride ?? 0;

        if (string.IsNullOrWhiteSpace(rawIp) && _configStore != null)
        {
            var cfg = _configStore.Load();
            if (cfg.LanHost != null)
            {
                rawIp = cfg.LanHost.Ip;
                if (port <= 0) port = cfg.LanHost.MonitorPort;
            }
        }

        if (port <= 0) port = LanStatsServer.DefaultPort;
        resolvedPort = port;

        if (!LanAddressPolicy.TryValidateManualLanIp(rawIp, out normalizedIp, out error))
            return false;

        baseUri = new Uri($"http://{normalizedIp}:{resolvedPort}", UriKind.Absolute);

        if (!string.IsNullOrWhiteSpace(bearerTokenOverride))
        {
            token = bearerTokenOverride.Trim();
        }
        else if (_configStore != null)
        {
            string stored = (_configStore.LoadSecrets().PairedHostToken ?? "").Trim();
            if (!string.IsNullOrEmpty(stored))
                token = stored;
        }

        return true;
    }

    public Task<OfloApiResult<OfloHostInfo>> GetInfoAsync(
        string? hostIp = null,
        int? monitorPort = null,
        CancellationToken ct = default)
    {
        return SendJsonAsync<OfloHostInfo>(
            HttpMethod.Get,
            "/oflo/info",
            bodyObj: null,
            includeBearer: false,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: null,
            timeout: DefaultRequestTimeout,
            ct: ct);
    }

    public async Task<OfloApiResult<PairClaimResponse>> ClaimPairAsync(
        string hostIp,
        string pin,
        string? clientName = null,
        int monitorPort = LanStatsServer.DefaultPort,
        bool persistToStore = true,
        CancellationToken ct = default)
    {
        if (!LanAddressPolicy.TryValidateManualLanIp(hostIp, out string normalizedIp, out string ipError))
            return OfloApiResult<PairClaimResponse>.Fail(403, ipError);

        string cleanPin = (pin ?? "").Trim();
        string effectiveClientName = string.IsNullOrWhiteSpace(clientName) ? Environment.MachineName : clientName.Trim();
        var reqPayload = new PairClaimRequest(cleanPin, effectiveClientName);

        var result = await SendJsonAsync<PairClaimResponse>(
            HttpMethod.Post,
            "/pair/claim",
            bodyObj: reqPayload,
            includeBearer: false,
            hostIpOverride: normalizedIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: null,
            timeout: DefaultRequestTimeout,
            ct: ct);

        if (result.Ok && result.Data != null && persistToStore && _configStore != null)
        {
            var claimed = result.Data;
            var secrets = _configStore.LoadSecrets();
            secrets.PairedHostToken = claimed.Token;
            _configStore.SaveSecrets(secrets);

            var localCfg = _configStore.Load();
            var remoteCfg = claimed.Config ?? OfloConfig.Default;
            var boundPort = claimed.MonitorPort is >= 1 and <= 65535 ? claimed.MonitorPort : monitorPort;
            var routerPort = claimed.RouterPort is >= 1 and <= 65535 ? claimed.RouterPort : 11434;

            var binding = new LanHostBinding(
                Ip: normalizedIp,
                HostName: string.IsNullOrWhiteSpace(claimed.HostName) ? normalizedIp : claimed.HostName,
                RouterPort: routerPort,
                MonitorPort: boundPort,
                PairedAtUtc: claimed.PairedAtUtc);

            var updated = OfloConfigStore.MergeRemoteHostConfig(
                localCfg with
                {
                    Role = OfloRole.Client,
                    LanHost = binding,
                    LastKnownLanHost = binding
                },
                remoteCfg);
            _configStore.SaveConfig(updated, projectCompatFiles: true);
        }

        return result;
    }

    public Task<OfloApiResult<OfloConfig>> GetConfigAsync(
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendJsonAsync<OfloConfig>(
            HttpMethod.Get,
            "/oflo/config",
            bodyObj: null,
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: DefaultRequestTimeout,
            ct: ct);
    }

    public Task<OfloApiResult<OfloModelsResponse>> GetModelsAsync(
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendJsonAsync<OfloModelsResponse>(
            HttpMethod.Get,
            "/oflo/models",
            bodyObj: null,
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: TimeSpan.FromSeconds(15),
            ct: ct);
    }

    public Task<OfloApiResult<OfloModelPullStartResponse>> TriggerModelPullAsync(
        string tag,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendJsonAsync<OfloModelPullStartResponse>(
            HttpMethod.Post,
            "/oflo/models/pull",
            bodyObj: new OfloModelPullRequest((tag ?? "").Trim()),
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: DefaultRequestTimeout,
            ct: ct);
    }

    public Task<OfloApiResult<ModelPullState>> GetPullStatusAsync(
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendJsonAsync<ModelPullState>(
            HttpMethod.Get,
            "/oflo/models/pull-status",
            bodyObj: null,
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: DefaultRequestTimeout,
            ct: ct);
    }

    public Task<OfloApiResult<EngineApplyResult>> ApplyModelAsync(
        OfloApplyModelRequest request,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendJsonAsync<EngineApplyResult>(
            HttpMethod.Post,
            "/oflo/model",
            bodyObj: request,
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: EngineApplyTimeout,
            ct: ct);
    }

    public Task<OfloApiResult<EngineApplyResult>> ApplyModelAsync(
        string tag,
        SlotAllocationMode? slotMode = null,
        int? manualSlots = null,
        string? kvCacheType = null,
        bool allowOllamaFallback = true,
        bool restartEngine = true,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        var req = new OfloApplyModelRequest(tag, slotMode, manualSlots, kvCacheType, allowOllamaFallback, restartEngine);
        return ApplyModelAsync(req, hostIp, monitorPort, bearerToken, ct);
    }

    public Task<OfloApiResult<EngineApplyResult>> ApplySlotsAsync(
        OfloApplySlotsRequest request,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendJsonAsync<EngineApplyResult>(
            HttpMethod.Post,
            "/oflo/slots",
            bodyObj: request,
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: EngineApplyTimeout,
            ct: ct);
    }

    public Task<OfloApiResult<EngineApplyResult>> ApplySlotsAsync(
        SlotAllocationMode mode,
        int? manualCount = null,
        string? kvCacheType = null,
        bool restartEngine = true,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        var req = new OfloApplySlotsRequest(mode, manualCount, kvCacheType, restartEngine);
        return ApplySlotsAsync(req, hostIp, monitorPort, bearerToken, ct);
    }

    public Task<OfloApiResult<TrainingAdvisorRecommendation>> GetTrainingAdvisorAsync(
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendJsonAsync<TrainingAdvisorRecommendation>(
            HttpMethod.Get,
            "/oflo/training/advisor",
            bodyObj: null,
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: DefaultRequestTimeout,
            ct: ct);
    }

    public Task<OfloApiResult<OfloTrainingConfigResponse>> ApplyTrainingConfigAsync(
        TrainingSelectionConfig trainingConfig,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendJsonAsync<OfloTrainingConfigResponse>(
            HttpMethod.Post,
            "/oflo/training/config",
            bodyObj: trainingConfig,
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: DefaultRequestTimeout,
            ct: ct);
    }

    public async Task<OfloApiResult<RoutingPolicyConfig>> GetRoutingConfigAsync(
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        var rawRes = await SendJsonAsync<JsonElement>(
            HttpMethod.Get,
            "/oflo/routing",
            bodyObj: null,
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: DefaultRequestTimeout,
            ct: ct);

        if (!rawRes.Ok)
            return OfloApiResult<RoutingPolicyConfig>.Fail(rawRes.StatusCode, rawRes.Error);

        try
        {
            var root = rawRes.Data;
            if (root.ValueKind == JsonValueKind.Object && root.TryGetProperty("routing", out var nested) && nested.ValueKind == JsonValueKind.Object)
            {
                var unwrapped = JsonSerializer.Deserialize<RoutingPolicyConfig>(nested.GetRawText(), JsonOpts);
                if (unwrapped != null)
                    return OfloApiResult<RoutingPolicyConfig>.Success(unwrapped, rawRes.StatusCode);
            }

            var direct = JsonSerializer.Deserialize<RoutingPolicyConfig>(root.GetRawText(), JsonOpts);
            if (direct != null)
                return OfloApiResult<RoutingPolicyConfig>.Success(direct, rawRes.StatusCode);
        }
        catch (Exception ex)
        {
            return OfloApiResult<RoutingPolicyConfig>.Fail(rawRes.StatusCode, $"Failed to parse routing policy: {ex.Message}");
        }

        return OfloApiResult<RoutingPolicyConfig>.Fail(rawRes.StatusCode, "Failed to deserialize Host routing policy.");
    }

    public async Task<OfloApiResult<OfloRoutingConfigResponse>> SetRoutingModeAsync(
        RoutingPolicyConfig routingPolicy,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        var payload = routingPolicy ?? new RoutingPolicyConfig();
        var rawRes = await SendJsonAsync<JsonElement>(
            HttpMethod.Post,
            "/oflo/routing",
            bodyObj: payload,
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: DefaultRequestTimeout,
            ct: ct);

        if (!rawRes.Ok)
            return OfloApiResult<OfloRoutingConfigResponse>.Fail(rawRes.StatusCode, rawRes.Error);

        try
        {
            var root = rawRes.Data;
            if (root.ValueKind == JsonValueKind.Object && root.TryGetProperty("routing", out var nested) && nested.ValueKind == JsonValueKind.Object)
            {
                var resp = JsonSerializer.Deserialize<OfloRoutingConfigResponse>(root.GetRawText(), JsonOpts);
                if (resp != null)
                    return OfloApiResult<OfloRoutingConfigResponse>.Success(resp, rawRes.StatusCode);
            }

            if (root.ValueKind == JsonValueKind.Object && root.TryGetProperty("mode", out _))
            {
                var bare = JsonSerializer.Deserialize<RoutingPolicyConfig>(root.GetRawText(), JsonOpts) ?? payload;
                return OfloApiResult<OfloRoutingConfigResponse>.Success(
                    new OfloRoutingConfigResponse(true, $"Routing policy updated ({bare.Mode}).", bare, null),
                    rawRes.StatusCode);
            }
        }
        catch (Exception ex)
        {
            return OfloApiResult<OfloRoutingConfigResponse>.Fail(rawRes.StatusCode, $"Failed to parse routing response: {ex.Message}");
        }

        return OfloApiResult<OfloRoutingConfigResponse>.Success(
            new OfloRoutingConfigResponse(true, $"Routing policy updated ({payload.Mode}).", payload, null),
            rawRes.StatusCode);
    }

    public Task<OfloApiResult<ServerModeSnapshot>> GetServerModeStatusAsync(
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        return SendJsonAsync<ServerModeSnapshot>(
            HttpMethod.Get,
            "/server-mode/status",
            bodyObj: null,
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: DefaultRequestTimeout,
            ct: ct);
    }

    public Task<OfloApiResult<ServerModeOperationResult>> ApplyServerModeAsync(
        ServerModeLevel level,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        var action = ServerModeController.ToLevelAction(level);
        return SendJsonAsync<ServerModeOperationResult>(
            HttpMethod.Post,
            "/server-mode/apply",
            bodyObj: new ServerModeActionRequest
            {
                Action = action.ToString(),
                Level = ServerModeConfig.ToLevelString(level)
            },
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: TimeSpan.FromSeconds(95),
            ct: ct);
    }

    public Task<OfloApiResult<ServerModeOperationResult>> ApplyServerModeAsync(
        ServerModeProfile profile = ServerModeProfile.Safe,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default,
        string? level = null)
    {
        ServerModeActionKind action;
        string? reqLevel = null;
        if (!string.IsNullOrWhiteSpace(level))
        {
            reqLevel = ServerModeConfig.NormalizeLevel(level);
            action = ServerModeController.ToLevelAction(ServerModeConfig.ParseLevel(reqLevel));
        }
        else
        {
            action = profile == ServerModeProfile.DedicatedAI
                ? ServerModeActionKind.ApplyDedicatedAI
                : ServerModeActionKind.ApplySafe;
        }
        return SendJsonAsync<ServerModeOperationResult>(
            HttpMethod.Post,
            "/server-mode/apply",
            bodyObj: new ServerModeActionRequest
            {
                Action = action.ToString(),
                Profile = profile.ToString(),
                Level = reqLevel
            },
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: TimeSpan.FromSeconds(95),
            ct: ct);
    }

    public Task<OfloApiResult<ServerModeOperationResult>> RestoreServerModeAsync(
        bool revertBootTier = false,
        string? hostIp = null,
        int? monitorPort = null,
        string? bearerToken = null,
        CancellationToken ct = default)
    {
        var action = revertBootTier ? ServerModeActionKind.RestoreFull : ServerModeActionKind.RestoreLive;
        return SendJsonAsync<ServerModeOperationResult>(
            HttpMethod.Post,
            "/server-mode/restore",
            bodyObj: new ServerModeActionRequest { Action = action.ToString(), RevertBootTier = revertBootTier },
            includeBearer: true,
            hostIpOverride: hostIp,
            monitorPortOverride: monitorPort,
            bearerTokenOverride: bearerToken,
            timeout: TimeSpan.FromSeconds(95),
            ct: ct);
    }

    private async Task<OfloApiResult<T>> SendJsonAsync<T>(
        HttpMethod method,
        string route,
        object? bodyObj,
        bool includeBearer,
        string? hostIpOverride,
        int? monitorPortOverride,
        string? bearerTokenOverride,
        TimeSpan timeout,
        CancellationToken ct)
    {
        if (!TryResolveTarget(
                hostIpOverride,
                monitorPortOverride,
                bearerTokenOverride,
                out var baseUri,
                out _,
                out _,
                out var token,
                out var policyError))
        {
            return OfloApiResult<T>.Fail(403, policyError);
        }

        using var req = new HttpRequestMessage(method, new Uri(baseUri!, route));
        if (includeBearer && !string.IsNullOrWhiteSpace(token))
        {
            req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
        }
        if (bodyObj != null)
        {
            string json = JsonSerializer.Serialize(bodyObj, JsonOpts);
            req.Content = new StringContent(json, Encoding.UTF8, "application/json");
        }

        using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        timeoutCts.CancelAfter(timeout);

        try
        {
            using var resp = await _http.SendAsync(req, timeoutCts.Token);
            int statusCode = (int)resp.StatusCode;
            string rawBody = await resp.Content.ReadAsStringAsync(timeoutCts.Token);

            if (!resp.IsSuccessStatusCode)
            {
                string errMsg = ExtractErrorMessage(rawBody, $"HTTP {statusCode} ({resp.ReasonPhrase})");
                return OfloApiResult<T>.Fail(statusCode, errMsg);
            }

            if (string.IsNullOrWhiteSpace(rawBody))
            {
                return OfloApiResult<T>.Fail(statusCode, "Empty response body from Host.");
            }

            var data = JsonSerializer.Deserialize<T>(rawBody, JsonOpts);
            if (data == null)
            {
                return OfloApiResult<T>.Fail(statusCode, "Failed to deserialize Host response.");
            }

            return OfloApiResult<T>.Success(data, statusCode);
        }
        catch (OperationCanceledException) when (!ct.IsCancellationRequested)
        {
            return OfloApiResult<T>.Fail(408, $"Request to {baseUri}{route} timed out.");
        }
        catch (Exception ex)
        {
            return OfloApiResult<T>.Fail(0, ex.Message);
        }
    }

    private static string ExtractErrorMessage(string rawBody, string fallback)
    {
        if (string.IsNullOrWhiteSpace(rawBody)) return fallback;
        try
        {
            using var doc = JsonDocument.Parse(rawBody);
            if (doc.RootElement.ValueKind == JsonValueKind.Object)
            {
                if (doc.RootElement.TryGetProperty("error", out var errEl) && errEl.ValueKind == JsonValueKind.String)
                {
                    var s = errEl.GetString();
                    if (!string.IsNullOrWhiteSpace(s)) return s;
                }
                if (doc.RootElement.TryGetProperty("message", out var msgEl) && msgEl.ValueKind == JsonValueKind.String)
                {
                    var s = msgEl.GetString();
                    if (!string.IsNullOrWhiteSpace(s)) return s;
                }
            }
        }
        catch { }
        return rawBody.Length > 240 ? rawBody[..240] : rawBody;
    }

    public void Dispose()
    {
        if (_ownsHttpClient)
        {
            _http.Dispose();
        }
    }
}
