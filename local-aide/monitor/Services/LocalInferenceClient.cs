using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Views.Settings;

namespace LocalAideMonitor.Services;

public sealed record LocalInferenceStreamResult(
    string AnswerText,
    string ThinkingText,
    PromptExecutionMetrics Metrics,
    OfloPromptDiagnostic? Error = null,
    bool Canceled = false)
{
    public bool Ok => Error == null && !Canceled;
}

/// <summary>
/// Pure local <c>/v1/chat/completions</c> SSE streaming client (zero Ollama <c>/api/chat</c> fallback,
/// zero external SDKs). Measures real TTFT on first token delta, honors real server <c>usage</c>/<c>timings</c>
/// (setting <c>MetricsMeasured = false</c> instead of fabricating length/4 or chunk-count token metrics),
/// switches models via <c>:11438</c> before dispatch when requested, and triggers micro-probe Self-Heal
/// (<c>POST /oflo/engine/ensure { runMicroProbe: true }</c>) on BOTH transport failure AND HTTP 500.
/// </summary>
public static class LocalInferenceClient
{
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNameCaseInsensitive = true
    };

    public static HttpClient CreateStreamingHttpClient()
    {
        var handler = new SocketsHttpHandler
        {
            ConnectTimeout = ClusterPromptRouter.DefaultConnectTimeout,
            UseProxy = false,
            Proxy = null,
            PooledConnectionLifetime = TimeSpan.FromMinutes(2),
            PooledConnectionIdleTimeout = TimeSpan.FromSeconds(15),
            AutomaticDecompression = DecompressionMethods.None
        };
        return new HttpClient(handler, disposeHandler: true)
        {
            Timeout = Timeout.InfiniteTimeSpan
        };
    }

    public static string ResolveControlPlaneEnsureBaseUrl(ClusterPromptEndpoint endpoint, OfloConfig? cfg = null)
    {
        if (!endpoint.IsRemote)
        {
            int daemonPort = cfg?.Cluster?.CoordinatorPort is >= 1024 and <= 65535
                ? cfg.Cluster.CoordinatorPort
                : ClusterConfigDto.DefaultCoordinatorPort;
            return $"http://127.0.0.1:{daemonPort}";
        }
        return (endpoint.MonitorBaseUrl ?? "").TrimEnd('/');
    }

    /// <summary>
    /// Invokes authoritative Self-Heal (<c>POST /oflo/engine/ensure { "runMicroProbe": true }</c>).
    /// For local roles, targets <c>127.0.0.1:11438</c> first and falls back to <see cref="ClusterPromptEndpoint.MonitorBaseUrl"/>.
    /// For remote roles, targets <see cref="ClusterPromptEndpoint.MonitorBaseUrl"/> (never loopback).
    /// </summary>
    public static async Task<(bool Ok, string Message)> TrySelfHealEndpointAsync(
        ClusterPromptEndpoint endpoint,
        HttpClient http,
        CancellationToken ct = default,
        OfloConfig? cfg = null,
        bool preferMonitorBaseUrlFirst = false)
    {
        if (endpoint == null)
            return (false, "Inference endpoint unavailable.");

        var targets = new List<string>(2);
        string monitorBase = (endpoint.MonitorBaseUrl ?? "").TrimEnd('/');
        string controlBase = ResolveControlPlaneEnsureBaseUrl(endpoint, cfg);
        bool monitorUsesCustomPort = Uri.TryCreate(monitorBase, UriKind.Absolute, out var monUri)
            && monUri.Port != LanStatsServer.DefaultPort;

        if (preferMonitorBaseUrlFirst || endpoint.IsRemote || monitorUsesCustomPort)
        {
            if (!string.IsNullOrWhiteSpace(monitorBase)) targets.Add(monitorBase);
            if (endpoint.IsRemote && Uri.TryCreate(monitorBase, UriKind.Absolute, out var remoteMonUri))
            {
                int daemonPort = cfg?.Cluster?.CoordinatorPort is >= 1024 and <= 65535
                    ? cfg.Cluster.CoordinatorPort
                    : ClusterConfigDto.DefaultCoordinatorPort;
                string remoteCtrl = $"http://{remoteMonUri.Host}:{daemonPort}";
                if (!targets.Contains(remoteCtrl, StringComparer.OrdinalIgnoreCase))
                    targets.Add(remoteCtrl);
            }
            if (!endpoint.IsRemote && !monitorUsesCustomPort && !string.IsNullOrWhiteSpace(controlBase)
                && !targets.Contains(controlBase, StringComparer.OrdinalIgnoreCase))
            {
                targets.Add(controlBase);
            }
        }
        else
        {
            if (!string.IsNullOrWhiteSpace(controlBase)) targets.Add(controlBase);
            if (!string.IsNullOrWhiteSpace(monitorBase) && !targets.Contains(monitorBase, StringComparer.OrdinalIgnoreCase))
                targets.Add(monitorBase);
        }

        if (targets.Count == 0)
            return (false, "Control endpoint unavailable for self-heal.");

        string lastError = "Self-heal endpoint unreachable.";
        foreach (string baseUrl in targets)
        {
            try
            {
                using var healCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                healCts.CancelAfter(TimeSpan.FromSeconds(45));
                using var req = new HttpRequestMessage(HttpMethod.Post, $"{baseUrl}/oflo/engine/ensure")
                {
                    Content = new StringContent("{\"runMicroProbe\":true}", Encoding.UTF8, "application/json")
                };
                ClusterPromptRouter.ApplyBearerAuth(req, endpoint.BearerToken);
                using var resp = await http.SendAsync(req, healCts.Token).ConfigureAwait(false);
                string body = await resp.Content.ReadAsStringAsync(healCts.Token).ConfigureAwait(false);
                if (resp.IsSuccessStatusCode)
                {
                    try
                    {
                        using var doc = JsonDocument.Parse(body.TrimStart('\uFEFF'));
                        if (doc.RootElement.ValueKind == JsonValueKind.Object)
                        {
                            bool okProp = !doc.RootElement.TryGetProperty("ok", out var okEl) || okEl.ValueKind == JsonValueKind.True;
                            string msg = doc.RootElement.TryGetProperty("message", out var mEl) && mEl.ValueKind == JsonValueKind.String
                                ? (mEl.GetString() ?? "Engine healthy (micro-probe passed).")
                                : "Engine healthy (micro-probe passed).";
                            return (okProp, msg);
                        }
                    }
                    catch { }
                    return (true, "Engine healthy (micro-probe passed).");
                }

                var diag = ClusterPromptDiagnostics.ParseOrClassify((int)resp.StatusCode, body, null, baseUrl, endpoint.IsRemote);
                lastError = diag.FormatSingleLine();
                // Incomplete shards (422) or auth errors (401/403) are authoritative; do not mask them.
                if ((int)resp.StatusCode is 401 or 403 or 422)
                    return (false, lastError);
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                throw;
            }
            catch (Exception ex)
            {
                lastError = ex.Message;
            }
        }

        return (false, lastError);
    }

    /// <summary>
    /// Explicitly switches the active model on the control plane (<c>:11438</c> locally or <c>:11435</c> remotely)
    /// BEFORE dispatching a prompt when the user picked a model different from the currently loaded active model.
    /// </summary>
    public static async Task<(bool Ok, string Message)> SwitchModelBeforeDispatchAsync(
        ClusterPromptEndpoint endpoint,
        string targetModel,
        HttpClient http,
        CancellationToken ct = default,
        OfloConfig? cfg = null)
    {
        if (endpoint == null || string.IsNullOrWhiteSpace(targetModel))
            return (true, "");

        string baseUrl = ResolveControlPlaneEnsureBaseUrl(endpoint, cfg);
        string monitorBase = (endpoint.MonitorBaseUrl ?? "").TrimEnd('/');
        var routes = new List<(string Url, string Payload)>();

        string cleanModel = targetModel.Trim();
        if (!string.IsNullOrWhiteSpace(baseUrl))
        {
            routes.Add(($"{baseUrl}/oflo/models/use", JsonSerializer.Serialize(new { id = cleanModel, restartEngine = true })));
        }
        if (!string.IsNullOrWhiteSpace(monitorBase))
        {
            routes.Add(($"{monitorBase}/oflo/model", JsonSerializer.Serialize(new { tag = cleanModel, restartEngine = true })));
        }

        string lastErr = "Could not switch model on control plane.";
        foreach (var (url, payload) in routes)
        {
            try
            {
                using var swCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                swCts.CancelAfter(TimeSpan.FromSeconds(120));
                using var req = new HttpRequestMessage(HttpMethod.Post, url)
                {
                    Content = new StringContent(payload, Encoding.UTF8, "application/json")
                };
                ClusterPromptRouter.ApplyBearerAuth(req, endpoint.BearerToken);
                using var resp = await http.SendAsync(req, swCts.Token).ConfigureAwait(false);
                string body = await resp.Content.ReadAsStringAsync(swCts.Token).ConfigureAwait(false);
                if (resp.IsSuccessStatusCode)
                    return (true, $"Switched active model to {cleanModel}.");

                if (resp.StatusCode == HttpStatusCode.NotFound || resp.StatusCode == HttpStatusCode.MethodNotAllowed)
                    continue;

                var diag = ClusterPromptDiagnostics.ParseOrClassify((int)resp.StatusCode, body, null, url, endpoint.IsRemote);
                lastErr = diag.FormatSingleLine();
                if ((int)resp.StatusCode is 400 or 401 or 403 or 422)
                    return (false, lastErr);
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                throw;
            }
            catch (Exception ex)
            {
                lastErr = ex.Message;
            }
        }
        return (false, lastErr);
    }

    public static PromptExecutionMetrics ComputeHonestMetrics(
        double? ttftMs,
        double? lastTokenMs,
        double totalElapsedMs,
        int? usageCompletionTokens,
        int? usagePromptTokens,
        double? timingsPredictedPerSecond,
        int? timingsPredictedN,
        double? timingsPredictedMs,
        string protocolUsed,
        string endpointUsed,
        string backendNode,
        bool triggeredSelfHeal)
    {
        int? measuredTokens = (usageCompletionTokens is > 0)
            ? usageCompletionTokens
            : (timingsPredictedN is > 0 ? timingsPredictedN : null);

        double? measuredTps = null;
        double? evalMs = null;

        if (timingsPredictedPerSecond.HasValue && double.IsFinite(timingsPredictedPerSecond.Value) && timingsPredictedPerSecond.Value > 0.05)
        {
            measuredTps = Math.Round(timingsPredictedPerSecond.Value, 1);
            evalMs = timingsPredictedMs;
        }
        else if (timingsPredictedN is > 0 && timingsPredictedMs is > 1.0)
        {
            measuredTps = Math.Round(timingsPredictedN.Value * 1000.0 / timingsPredictedMs.Value, 1);
            evalMs = timingsPredictedMs;
        }
        else if (measuredTokens is > 1 && ttftMs.HasValue && lastTokenMs.HasValue && lastTokenMs.Value > ttftMs.Value + 1.0)
        {
            double decodeMs = lastTokenMs.Value - ttftMs.Value;
            measuredTps = Math.Round((measuredTokens.Value - 1) * 1000.0 / decodeMs, 1);
            evalMs = decodeMs;
        }
        else if (measuredTokens is > 0 && totalElapsedMs > 1.0)
        {
            double decodeMs = ttftMs.HasValue && totalElapsedMs > ttftMs.Value + 1.0
                ? (totalElapsedMs - ttftMs.Value)
                : totalElapsedMs;
            measuredTps = Math.Round(measuredTokens.Value * 1000.0 / Math.Max(1.0, decodeMs), 1);
            evalMs = decodeMs;
        }

        bool metricsMeasured = measuredTokens.HasValue || measuredTps.HasValue;

        return new PromptExecutionMetrics(
            TtftMs: ttftMs.HasValue && double.IsFinite(ttftMs.Value) ? Math.Round(Math.Max(0, ttftMs.Value), 1) : null,
            DecodeTokPerSec: metricsMeasured ? measuredTps : null,
            OutputTokens: metricsMeasured ? measuredTokens : null,
            PromptTokens: usagePromptTokens is > 0 ? usagePromptTokens : null,
            EvalDurationMs: evalMs,
            MetricsMeasured: metricsMeasured,
            ProtocolUsed: protocolUsed,
            EndpointUsed: endpointUsed,
            BackendNode: backendNode,
            TriggeredSelfHeal: triggeredSelfHeal);
    }

    /// <summary>
    /// Streams a chat completion strictly via local <c>POST /v1/chat/completions</c> SSE
    /// (zero Ollama <c>/api/chat</c> fallback). Triggers micro-probe Self-Heal on BOTH
    /// transport failure AND HTTP 500/502/503 (excluding training lockout / incomplete shards).
    /// </summary>
    public static async Task<LocalInferenceStreamResult> StreamChatAsync(
        ClusterPromptEndpoint endpoint,
        string model,
        IReadOnlyList<Dictionary<string, string>> messages,
        int maxTokens,
        string prefixHash,
        HttpClient http,
        Action<string, PromptExecutionMetrics>? onToken = null,
        Action<string>? onStatus = null,
        Func<ClusterPromptEndpoint, CancellationToken, Task<bool>>? selfHealOverride = null,
        int retryWindowSeconds = 8,
        int retryDelayMs = 400,
        CancellationToken ct = default,
        OfloConfig? cfg = null)
    {
        if (endpoint == null)
        {
            var err = new OfloPromptDiagnostic("OFLO_ERR_INTERNAL", "Inference endpoint is null.", "Refresh settings and retry.", Retryable: false);
            return new LocalInferenceStreamResult("", "", EmptyMetrics("", "", false), Error: err);
        }

        if (!endpoint.CanSendPrompts)
        {
            var diag = endpoint.BlockDiagnostic ?? new OfloPromptDiagnostic(
                "OFLO_ERR_PAIRING_FAILED",
                "Inference endpoint is not configured or unpaired.",
                "Open Settings → Network & Cluster.",
                Retryable: false);
            return new LocalInferenceStreamResult("", "", EmptyMetrics(endpoint.PrimaryInferenceUrl, "", false), Error: diag);
        }

        if (ct.IsCancellationRequested)
            return new LocalInferenceStreamResult("", "", EmptyMetrics(endpoint.PrimaryInferenceUrl, "", false), Canceled: true);

        string cleanModel = string.IsNullOrWhiteSpace(model) ? "default" : model.Trim();
        var baseUrls = endpoint.AllInferenceBaseUrls;
        if (baseUrls.Count == 0)
        {
            var diag = new OfloPromptDiagnostic("OFLO_ERR_ENGINE_UNAVAILABLE", "No inference endpoint URL available.", "Check Settings → Network & Cluster.", Retryable: false);
            return new LocalInferenceStreamResult("", "", EmptyMetrics("", "", false), Error: diag);
        }

        bool triggeredSelfHeal = false;
        OfloPromptDiagnostic? lastDiag = null;
        string lastBase = baseUrls[0];

        async Task<(bool Ok, bool ShouldSelfHeal, LocalInferenceStreamResult Result, OfloPromptDiagnostic? Diag)> TryBaseUrlsOnceAsync(bool healedFlag)
        {
            OfloPromptDiagnostic? passDiag = null;
            bool anyShouldHeal = false;
            LocalInferenceStreamResult? lastRes = null;

            foreach (string baseUrl in baseUrls)
            {
                ct.ThrowIfCancellationRequested();
                lastBase = baseUrl;
                var attempt = await TryOpenAiSseOnceAsync(
                    baseUrl, endpoint, cleanModel, messages, maxTokens, prefixHash, http, healedFlag, onToken, ct).ConfigureAwait(false);
                if (attempt.Ok)
                    return (true, false, attempt.Result, null);

                passDiag = attempt.Diag;
                lastRes = attempt.Result;

                // Never spin/self-heal on auth errors, client bad-request, incomplete shards (422), or training lock (409/training_active)
                if (passDiag != null && (passDiag.ErrorCode is "OFLO_ERR_AUTH_REQUIRED" or "OFLO_ERR_AUTH_INVALID"
                    or "OFLO_ERR_FORBIDDEN_PEER" or "OFLO_ERR_CLUSTER_CONFLICT" or "OFLO_ERR_BAD_REQUEST"
                    or "OFLO_CLI_ERR_INCOMPLETE_SHARDS"))
                {
                    return (false, false, attempt.Result, passDiag);
                }

                if (attempt.ShouldSelfHeal)
                    anyShouldHeal = true;
            }

            return (false, anyShouldHeal, lastRes ?? new LocalInferenceStreamResult("", "", EmptyMetrics(lastBase, "", healedFlag), Error: passDiag), passDiag);
        }

        try
        {
            var firstPass = await TryBaseUrlsOnceAsync(healedFlag: false).ConfigureAwait(false);
            if (firstPass.Ok)
                return firstPass.Result;

            lastDiag = firstPass.Diag;
            if (!firstPass.ShouldSelfHeal)
                return firstPass.Result;

            // Auto-heal on BOTH transport failure AND HTTP 500/502/503 via real micro-probe ensure
            triggeredSelfHeal = true;
            onStatus?.Invoke("Self-healing engine (micro-probe)...");
            bool healOk;
            if (selfHealOverride != null)
            {
                healOk = await selfHealOverride(endpoint, ct).ConfigureAwait(false);
            }
            else
            {
                var (ok, _) = await TrySelfHealEndpointAsync(endpoint, http, ct, cfg).ConfigureAwait(false);
                healOk = ok;
            }

            if (healOk)
            {
                onStatus?.Invoke("Retrying after self-heal...");
                var secondPass = await TryBaseUrlsOnceAsync(healedFlag: true).ConfigureAwait(false);
                if (secondPass.Ok)
                    return secondPass.Result;
                lastDiag = secondPass.Diag ?? lastDiag;
                return secondPass.Result with
                {
                    Metrics = secondPass.Result.Metrics with { TriggeredSelfHeal = true },
                    Error = lastDiag
                };
            }

            // Brief bounded retry window if engine or remote router was mid-startup / reconnecting
            bool retryableStartupOrLink = lastDiag?.HttpStatus is 502 or 503
                || lastDiag?.ErrorCode is "OFLO_ERR_RPC_DISCONNECTED" or "OFLO_ERR_RPC_TIMEOUT" or "OFLO_ERR_ENGINE_UNAVAILABLE";
            if (retryWindowSeconds > 0 && retryableStartupOrLink)
            {
                var deadline = DateTime.UtcNow.AddSeconds(Math.Clamp(retryWindowSeconds, 1, 35));
                while (DateTime.UtcNow < deadline && !ct.IsCancellationRequested)
                {
                    await Task.Delay(Math.Clamp(retryDelayMs, 50, 1500), ct).ConfigureAwait(false);
                    var retryPass = await TryBaseUrlsOnceAsync(healedFlag: true).ConfigureAwait(false);
                    if (retryPass.Ok)
                        return retryPass.Result;
                    lastDiag = retryPass.Diag ?? lastDiag;
                }
            }

            return firstPass.Result with
            {
                Metrics = firstPass.Result.Metrics with { TriggeredSelfHeal = true },
                Error = lastDiag
            };
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            return new LocalInferenceStreamResult("", "", EmptyMetrics(lastBase, "", triggeredSelfHeal), Canceled: true);
        }
    }

    private static async Task<(bool Ok, bool ShouldSelfHeal, LocalInferenceStreamResult Result, OfloPromptDiagnostic? Diag)> TryOpenAiSseOnceAsync(
        string baseUrl,
        ClusterPromptEndpoint endpoint,
        string model,
        IReadOnlyList<Dictionary<string, string>> messages,
        int maxTokens,
        string prefixHash,
        HttpClient http,
        bool triggeredSelfHeal,
        Action<string, PromptExecutionMetrics>? onToken,
        CancellationToken ct)
    {
        string url = $"{baseUrl.TrimEnd('/')}/v1/chat/completions";
        var payloadObj = new
        {
            model,
            messages,
            max_tokens = Math.Clamp(maxTokens, 1, 16384),
            stream = true,
            stream_options = new { include_usage = true }
        };
        string jsonPayload = JsonSerializer.Serialize(payloadObj);

        var sw = Stopwatch.StartNew();
        try
        {
            using var req = new HttpRequestMessage(HttpMethod.Post, url)
            {
                Content = new StringContent(jsonPayload, Encoding.UTF8, "application/json")
            };
            req.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("text/event-stream"));
            ClusterPromptRouter.ApplyBearerAuth(req, endpoint.BearerToken);
            if (!string.IsNullOrWhiteSpace(prefixHash))
                req.Headers.TryAddWithoutValidation("X-Oflo-Prefix-Hash", prefixHash);

            using var resp = await http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
            string backendNode = resp.Headers.TryGetValues("X-Oflo-Backend-Node", out var vals)
                ? (vals.FirstOrDefault() ?? "").Trim()
                : "";

            int status = (int)resp.StatusCode;
            if (!resp.IsSuccessStatusCode)
            {
                string errBody = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
                var diag = ClusterPromptDiagnostics.ParseOrClassify(status, errBody, null, baseUrl, endpoint.IsRemote);
                // Auto-heal on HTTP 500, 502, 503 (unless training lock or incomplete shards)
                bool shouldHeal = status is 500 or 502 or 503
                    && diag.ErrorCode is not "OFLO_ERR_CLUSTER_CONFLICT"
                    && diag.ErrorCode is not "OFLO_CLI_ERR_INCOMPLETE_SHARDS";
                return (false, shouldHeal,
                    new LocalInferenceStreamResult("", "", EmptyMetrics(baseUrl, backendNode, triggeredSelfHeal), Error: diag),
                    diag);
            }

            string contentType = resp.Content.Headers.ContentType?.MediaType ?? "";
            if (contentType.Contains("application/json", StringComparison.OrdinalIgnoreCase))
            {
                string body = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
                return ParseBufferedOpenAiJson(body, sw.Elapsed.TotalMilliseconds, baseUrl, backendNode, triggeredSelfHeal, endpoint.IsRemote, onToken);
            }

            return await ParseOpenAiSseStreamAsync(resp, sw, baseUrl, backendNode, triggeredSelfHeal, endpoint.IsRemote, onToken, ct).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception ex)
        {
            var diag = ClusterPromptDiagnostics.ParseOrClassify(null, null, ex, baseUrl, endpoint.IsRemote);
            return (false, true,
                new LocalInferenceStreamResult("", "", EmptyMetrics(baseUrl, "", triggeredSelfHeal), Error: diag),
                diag);
        }
    }

    private static (bool Ok, bool ShouldSelfHeal, LocalInferenceStreamResult Result, OfloPromptDiagnostic? Diag) ParseBufferedOpenAiJson(
        string jsonBody,
        double totalElapsedMs,
        string baseUrl,
        string backendNode,
        bool triggeredSelfHeal,
        bool isRemote,
        Action<string, PromptExecutionMetrics>? onToken)
    {
        using var doc = JsonDocument.Parse(jsonBody.TrimStart('\uFEFF'));
        var root = doc.RootElement;
        if (root.TryGetProperty("error", out var errEl) && errEl.ValueKind != JsonValueKind.Null)
        {
            var diag = ClusterPromptDiagnostics.ParseOrClassify(500, jsonBody, null, baseUrl, isRemote);
            return (false, diag.Retryable,
                new LocalInferenceStreamResult("", "", EmptyMetrics(baseUrl, backendNode, triggeredSelfHeal), Error: diag),
                diag);
        }

        string answer = "";
        string thinking = "";
        int? completionTokens = null;
        int? promptTokens = null;
        double? predTps = null;
        int? predN = null;
        double? predMs = null;
        double? serverPromptMs = null;

        ExtractOpenAiStats(root, ref completionTokens, ref promptTokens, ref predTps, ref predN, ref predMs, ref serverPromptMs);

        if (root.TryGetProperty("choices", out var choices) && choices.ValueKind == JsonValueKind.Array && choices.GetArrayLength() > 0)
        {
            if (choices[0].TryGetProperty("message", out var msg) && msg.ValueKind == JsonValueKind.Object)
            {
                if (msg.TryGetProperty("content", out var ctEl) && ctEl.ValueKind == JsonValueKind.String)
                    answer = ctEl.GetString() ?? "";
                if (msg.TryGetProperty("reasoning_content", out var rcEl) && rcEl.ValueKind == JsonValueKind.String)
                    thinking = rcEl.GetString() ?? "";
            }
        }

        // Honest telemetry: NEVER fabricate tokens via display.Length / 4 or totalElapsedMs as TTFT!
        var metrics = ComputeHonestMetrics(
            ttftMs: serverPromptMs,
            lastTokenMs: null,
            totalElapsedMs: totalElapsedMs,
            usageCompletionTokens: completionTokens,
            usagePromptTokens: promptTokens,
            timingsPredictedPerSecond: predTps,
            timingsPredictedN: predN,
            timingsPredictedMs: predMs,
            protocolUsed: "JSON",
            endpointUsed: baseUrl,
            backendNode: backendNode,
            triggeredSelfHeal: triggeredSelfHeal);

        string display;
        if (!string.IsNullOrEmpty(thinking) && !string.IsNullOrEmpty(answer))
            display = $"[Thinking]\n{thinking}\n\n[Answer]\n{answer}";
        else if (!string.IsNullOrEmpty(answer))
            display = answer;
        else if (!string.IsNullOrEmpty(thinking))
            display = $"[Thinking]\n{thinking}";
        else
            display = "";
        if (!string.IsNullOrEmpty(display))
            onToken?.Invoke(display, metrics);

        return (true, false, new LocalInferenceStreamResult(answer, thinking, metrics), null);
    }

    private static async Task<(bool Ok, bool ShouldSelfHeal, LocalInferenceStreamResult Result, OfloPromptDiagnostic? Diag)> ParseOpenAiSseStreamAsync(
        HttpResponseMessage resp,
        Stopwatch sw,
        string baseUrl,
        string backendNode,
        bool triggeredSelfHeal,
        bool isRemote,
        Action<string, PromptExecutionMetrics>? onToken,
        CancellationToken ct)
    {
        double? ttftMs = null;
        double? lastTokenMs = null;
        int? completionTokens = null;
        int? promptTokens = null;
        double? predTps = null;
        int? predN = null;
        double? predMs = null;
        double? serverPromptMs = null;

        var answerBuf = new StringBuilder();
        var thinkingBuf = new StringBuilder();
        bool sawThinking = false;
        bool closedThinking = false;

        await using var stream = await resp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        using var reader = new StreamReader(stream, Encoding.UTF8);

        string? line;
        while ((line = await reader.ReadLineAsync().WaitAsync(ct).ConfigureAwait(false)) != null)
        {
            ct.ThrowIfCancellationRequested();
            string trimmed = line.Trim();
            if (string.IsNullOrEmpty(trimmed) || trimmed.StartsWith(":", StringComparison.Ordinal))
                continue;

            if (!trimmed.StartsWith("data:", StringComparison.Ordinal))
                continue;

            string jsonLine = trimmed[5..].Trim();
            if (string.IsNullOrEmpty(jsonLine) || jsonLine == "[DONE]")
                break;

            JsonDocument? doc = null;
            try { doc = JsonDocument.Parse(jsonLine); }
            catch { continue; }

            using (doc)
            {
                var root = doc.RootElement;
                if (root.ValueKind != JsonValueKind.Object) continue;

                if (root.TryGetProperty("error", out var errEl) && errEl.ValueKind != JsonValueKind.Null)
                {
                    var errDiag = ClusterPromptDiagnostics.ParseOrClassify(500, jsonLine, null, baseUrl, isRemote);
                    var errMetrics = ComputeHonestMetrics(
                        ttftMs, lastTokenMs, sw.Elapsed.TotalMilliseconds,
                        completionTokens, promptTokens, predTps, predN, predMs,
                        "SSE", baseUrl, backendNode, triggeredSelfHeal);
                    return (false, errDiag.Retryable,
                        new LocalInferenceStreamResult(answerBuf.ToString(), thinkingBuf.ToString(), errMetrics, Error: errDiag),
                        errDiag);
                }

                // Parse usage/timings before choices (trailing OpenAI usage chunk has choices: [])
                ExtractOpenAiStats(root, ref completionTokens, ref promptTokens, ref predTps, ref predN, ref predMs, ref serverPromptMs);

                string ansPiece = "";
                string thinkPiece = "";

                if (root.TryGetProperty("choices", out var choices)
                    && choices.ValueKind == JsonValueKind.Array
                    && choices.GetArrayLength() > 0)
                {
                    var ch0 = choices[0];
                    if (ch0.TryGetProperty("delta", out var delta) && delta.ValueKind == JsonValueKind.Object)
                    {
                        if (delta.TryGetProperty("content", out var ctEl) && ctEl.ValueKind == JsonValueKind.String)
                            ansPiece = ctEl.GetString() ?? "";
                        if (delta.TryGetProperty("reasoning_content", out var rcEl) && rcEl.ValueKind == JsonValueKind.String)
                            thinkPiece = rcEl.GetString() ?? "";
                        else if (delta.TryGetProperty("thinking", out var thEl) && thEl.ValueKind == JsonValueKind.String)
                            thinkPiece = thEl.GetString() ?? "";
                    }
                    else if (ch0.TryGetProperty("message", out var msg) && msg.ValueKind == JsonValueKind.Object)
                    {
                        if (msg.TryGetProperty("content", out var ctEl) && ctEl.ValueKind == JsonValueKind.String)
                            ansPiece = ctEl.GetString() ?? "";
                        if (msg.TryGetProperty("reasoning_content", out var rcEl) && rcEl.ValueKind == JsonValueKind.String)
                            thinkPiece = rcEl.GetString() ?? "";
                    }
                }

                if (sawThinking && answerBuf.Length == 0 && ansPiece.StartsWith("</think>", StringComparison.OrdinalIgnoreCase))
                {
                    ansPiece = ansPiece[8..].TrimStart('\r', '\n');
                }
                if (!string.IsNullOrEmpty(thinkPiece)) thinkingBuf.Append(thinkPiece);
                if (!string.IsNullOrEmpty(ansPiece)) answerBuf.Append(ansPiece);

                string displayPiece = "";
                if (!string.IsNullOrEmpty(thinkPiece) && !string.IsNullOrEmpty(ansPiece))
                {
                    if (!sawThinking)
                    {
                        sawThinking = true;
                        closedThinking = true;
                        displayPiece = $"[Thinking]\n{thinkPiece}\n\n[Answer]\n{ansPiece}";
                    }
                    else if (!closedThinking)
                    {
                        closedThinking = true;
                        displayPiece = $"{thinkPiece}\n\n[Answer]\n{ansPiece}";
                    }
                    else
                    {
                        displayPiece = ansPiece;
                    }
                }
                else if (!string.IsNullOrEmpty(thinkPiece))
                {
                    if (!sawThinking)
                    {
                        sawThinking = true;
                        displayPiece = $"[Thinking]\n{thinkPiece}";
                    }
                    else
                    {
                        displayPiece = thinkPiece;
                    }
                }
                else if (!string.IsNullOrEmpty(ansPiece))
                {
                    if (sawThinking && !closedThinking)
                    {
                        closedThinking = true;
                        displayPiece = $"\n\n[Answer]\n{ansPiece}";
                    }
                    else
                    {
                        displayPiece = ansPiece;
                    }
                }
                if (!string.IsNullOrEmpty(displayPiece))
                {
                    double nowMs = sw.Elapsed.TotalMilliseconds;
                    ttftMs ??= nowMs;
                    lastTokenMs = nowMs;

                    var liveMetrics = ComputeHonestMetrics(
                        ttftMs, lastTokenMs, nowMs,
                        completionTokens, promptTokens, predTps, predN, predMs,
                        "SSE", baseUrl, backendNode, triggeredSelfHeal);
                    onToken?.Invoke(displayPiece, liveMetrics);
                }
            }
        }

        double finalElapsedMs = sw.Elapsed.TotalMilliseconds;
        var finalMetrics = ComputeHonestMetrics(
            ttftMs ?? serverPromptMs,
            lastTokenMs,
            finalElapsedMs,
            completionTokens,
            promptTokens,
            predTps,
            predN,
            predMs,
            "SSE",
            baseUrl,
            backendNode,
            triggeredSelfHeal);

        return (true, false, new LocalInferenceStreamResult(answerBuf.ToString(), thinkingBuf.ToString(), finalMetrics), null);
    }

    private static void ExtractOpenAiStats(
        JsonElement root,
        ref int? completionTokens,
        ref int? promptTokens,
        ref double? predTps,
        ref int? predN,
        ref double? predMs,
        ref double? promptMs)
    {
        if (root.TryGetProperty("usage", out var uEl) && uEl.ValueKind == JsonValueKind.Object)
        {
            if (uEl.TryGetProperty("completion_tokens", out var ctEl) && ctEl.TryGetInt32(out int ctVal) && ctVal > 0)
                completionTokens = ctVal;
            if (uEl.TryGetProperty("prompt_tokens", out var ptEl) && ptEl.TryGetInt32(out int ptVal) && ptVal > 0)
                promptTokens = ptVal;
        }
        if (root.TryGetProperty("timings", out var tEl) && tEl.ValueKind == JsonValueKind.Object)
        {
            if (tEl.TryGetProperty("predicted_per_second", out var ppsEl) && ppsEl.TryGetDouble(out double pps) && double.IsFinite(pps) && pps > 0)
                predTps = pps;
            if (tEl.TryGetProperty("predicted_n", out var pnEl) && pnEl.TryGetInt32(out int pn) && pn > 0)
                predN = pn;
            if (tEl.TryGetProperty("predicted_ms", out var pmEl) && pmEl.TryGetDouble(out double pm) && double.IsFinite(pm) && pm > 0)
                predMs = pm;
            if (tEl.TryGetProperty("prompt_ms", out var prEl) && prEl.TryGetDouble(out double pr) && double.IsFinite(pr) && pr > 0)
                promptMs = pr;
        }
    }

    private static PromptExecutionMetrics EmptyMetrics(string baseUrl, string backendNode, bool triggeredSelfHeal)
        => new(null, null, null, null, null, MetricsMeasured: false, "SSE", baseUrl, backendNode, triggeredSelfHeal);
}
