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
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;

namespace LocalAideMonitor.Views.Settings;

/// <summary>
/// Structured Oflo diagnostic error aligned with Rust <c>oflo_core::OfloErrorCode</c> (<c>OFLO_ERR_*</c>).
/// </summary>
public sealed record OfloPromptDiagnostic(
    string ErrorCode,
    string Summary,
    string Hint,
    bool Retryable,
    int? HttpStatus = null,
    string? RawDetail = null)
{
    public string FormatSingleLine() =>
        string.IsNullOrWhiteSpace(Hint)
            ? $"[{ErrorCode}] {Summary}"
            : $"[{ErrorCode}] {Summary} — {Hint}";

    public string FormatTranscriptBlock() =>
        string.IsNullOrWhiteSpace(Hint)
            ? $"[{ErrorCode}] {Summary}"
            : $"[{ErrorCode}] {Summary}\nHint: {Hint}";
}

public sealed class OfloPromptException : Exception
{
    public OfloPromptDiagnostic Diagnostic { get; }

    public OfloPromptException(OfloPromptDiagnostic diagnostic, Exception? inner = null)
        : base(diagnostic.FormatSingleLine(), inner)
    {
        Diagnostic = diagnostic;
    }
}

/// <summary>
/// Role-aware resolved inference endpoint plan for Solo, Host, Cluster Server, Cluster Consumer, and Client PCs.
/// </summary>
public sealed record ClusterPromptEndpoint(
    EngineTargetMode TargetMode,
    string RoleLabel,
    bool IsRemote,
    bool IsUnpaired,
    string PrimaryInferenceUrl,
    IReadOnlyList<string> FallbackInferenceUrls,
    string MonitorBaseUrl,
    string TargetHost,
    int RouterPort,
    int MonitorPort,
    string BearerToken,
    OfloPromptDiagnostic? BlockDiagnostic = null)
{
    public IReadOnlyList<string> AllInferenceBaseUrls
    {
        get
        {
            var list = new List<string>(1 + (FallbackInferenceUrls?.Count ?? 0));
            if (!string.IsNullOrWhiteSpace(PrimaryInferenceUrl))
                list.Add(PrimaryInferenceUrl);
            if (FallbackInferenceUrls != null)
            {
                foreach (var url in FallbackInferenceUrls)
                {
                    if (!string.IsNullOrWhiteSpace(url)
                        && !list.Contains(url, StringComparer.OrdinalIgnoreCase))
                    {
                        list.Add(url);
                    }
                }
            }
            return list;
        }
    }

    public bool CanSendPrompts => !IsUnpaired && BlockDiagnostic == null && !string.IsNullOrWhiteSpace(PrimaryInferenceUrl);
}

public sealed record ClusterPromptMetrics(
    double? TtftMs,
    double? DecodeTokPerSec,
    int OutputTokens,
    int? PromptTokens,
    string ProtocolUsed,
    string EndpointUsed,
    string BackendNode,
    bool TriggeredSelfHeal)
{
    public string FormatBadge()
    {
        var parts = new List<string>(4);
        if (TtftMs.HasValue && double.IsFinite(TtftMs.Value))
            parts.Add(string.Create(CultureInfo.InvariantCulture, $"TTFT {Math.Max(0, TtftMs.Value):0} ms"));
        if (DecodeTokPerSec.HasValue && double.IsFinite(DecodeTokPerSec.Value) && DecodeTokPerSec.Value > 0.05)
            parts.Add(string.Create(CultureInfo.InvariantCulture, $"{DecodeTokPerSec.Value:0.0} tok/s"));
        if (OutputTokens > 0)
            parts.Add(string.Create(CultureInfo.InvariantCulture, $"{OutputTokens} tok"));
        if (!string.IsNullOrWhiteSpace(ProtocolUsed))
            parts.Add(ProtocolUsed);
        return parts.Count > 0 ? string.Join(" · ", parts) : "Done (0 tok)";
    }
}

public sealed record ClusterPromptStreamResult(
    string AnswerText,
    string ThinkingText,
    ClusterPromptMetrics Metrics,
    OfloPromptDiagnostic? Error = null,
    bool Canceled = false)
{
    public bool Ok => Error == null && !Canceled;
}

public sealed record ClusterModelProbeResult(
    string ResolvedBaseUrl,
    bool RouterReachable,
    bool EngineHealthy,
    bool RpcReconfiguring,
    bool TrainingLocked,
    string ActiveModel,
    string EngineLabel,
    string PoolMode,
    IReadOnlyList<string> Models,
    OfloPromptDiagnostic? Diagnostic = null);

/// <summary>
/// Resolves distributed inference endpoints across all Oflo roles (Solo, Host, Cluster Server,
/// Cluster Consumer, and Client), enforcing LAN/Ethernet-Direct policy and never silently routing
/// remote Clients / Cluster Consumers to dead 127.0.0.1:11434.
/// </summary>
public static class ClusterPromptRouter
{
    public static readonly TimeSpan DefaultConnectTimeout = TimeSpan.FromSeconds(3);

    public static ClusterPromptEndpoint ResolveEndpoint(
        OfloConfig? cfg,
        OfloSecrets? secrets = null,
        string? liveActiveServerHost = null,
        IReadOnlyList<string>? failoverCandidateIps = null,
        string? engineDir = null,
        int? localRouterPortOverride = null,
        int? localEnginePortOverride = null)
    {
        var effectiveCfg = cfg ?? OfloConfig.Default;
        bool isClusterConsumer = OfloConfigStore.IsClusterConsumerHost(effectiveCfg);
        bool isClient = effectiveCfg.Role == OfloRole.Client;

        if (isClient || isClusterConsumer)
        {
            string roleLabel = isClusterConsumer ? "Cluster Consumer" : "Client";
            if (effectiveCfg.LanHost == null || string.IsNullOrWhiteSpace(effectiveCfg.LanHost.Ip))
            {
                return new ClusterPromptEndpoint(
                    TargetMode: EngineTargetMode.ClientUnpaired,
                    RoleLabel: roleLabel,
                    IsRemote: true,
                    IsUnpaired: true,
                    PrimaryInferenceUrl: "",
                    FallbackInferenceUrls: Array.Empty<string>(),
                    MonitorBaseUrl: "",
                    TargetHost: "",
                    RouterPort: 11434,
                    MonitorPort: LanStatsServer.DefaultPort,
                    BearerToken: "",
                    BlockDiagnostic: new OfloPromptDiagnostic(
                        "OFLO_ERR_PAIRING_FAILED",
                        "Not paired with Main Server PC.",
                        "Open Settings → Network & Cluster and pair with your LAN Host or Cluster Server first.",
                        Retryable: false));
            }

            bool allowDirect = OfloConfigStore.AllowsWiredLinkLocal(effectiveCfg);
            string configuredIp = ExtractHostOnly(effectiveCfg.LanHost.Ip);
            bool configuredValid = allowDirect
                ? LanAddressPolicy.TryValidateClusterLanIp(configuredIp, allowEthernetDirectLinkLocal: true, out string normConfigured, out string policyErr)
                : LanAddressPolicy.TryValidateManualLanIp(configuredIp, out normConfigured, out policyErr);

            if (!configuredValid || IsLoopbackLiteral(normConfigured))
            {
                string detail = IsLoopbackLiteral(normConfigured)
                    ? "Remote Client/Cluster Consumer cannot target loopback 127.0.0.1."
                    : policyErr;
                return new ClusterPromptEndpoint(
                    TargetMode: EngineTargetMode.ClientUnpaired,
                    RoleLabel: roleLabel,
                    IsRemote: true,
                    IsUnpaired: false,
                    PrimaryInferenceUrl: "",
                    FallbackInferenceUrls: Array.Empty<string>(),
                    MonitorBaseUrl: "",
                    TargetHost: configuredIp,
                    RouterPort: effectiveCfg.LanHost.RouterPort is >= 1 and <= 65535 ? effectiveCfg.LanHost.RouterPort : 11434,
                    MonitorPort: effectiveCfg.LanHost.MonitorPort is >= 1 and <= 65535 ? effectiveCfg.LanHost.MonitorPort : LanStatsServer.DefaultPort,
                    BearerToken: "",
                    BlockDiagnostic: new OfloPromptDiagnostic(
                        "OFLO_ERR_FORBIDDEN_PEER",
                        $"Blocked inference target '{configuredIp}': {detail}",
                        "Connect over a private RFC1918 LAN or wired Ethernet Direct (169.254.0.0/16) interface; Tailscale/public IPs and loopback are blocked for remote roles.",
                        Retryable: false));
            }

            int routerPort = effectiveCfg.LanHost.RouterPort is >= 1 and <= 65535 ? effectiveCfg.LanHost.RouterPort : 11434;
            int monitorPort = effectiveCfg.LanHost.MonitorPort is >= 1 and <= 65535 ? effectiveCfg.LanHost.MonitorPort : LanStatsServer.DefaultPort;

            string primaryIp = normConfigured;
            string liveClean = ExtractHostOnly(liveActiveServerHost);
            if (!string.IsNullOrWhiteSpace(liveClean)
                && !IsLoopbackLiteral(liveClean)
                && (allowDirect
                    ? LanAddressPolicy.TryValidateClusterLanIp(liveClean, allowEthernetDirectLinkLocal: true, out string normLive, out _)
                    : LanAddressPolicy.TryValidateManualLanIp(liveClean, out normLive, out _))
                && !IsLoopbackLiteral(normLive))
            {
                primaryIp = normLive;
            }

            var fallbacks = new List<string>();
            void AddRemoteFallbackIp(string? raw)
            {
                string clean = ExtractHostOnly(raw);
                if (string.IsNullOrWhiteSpace(clean) || IsLoopbackLiteral(clean)) return;
                bool ok = allowDirect
                    ? LanAddressPolicy.TryValidateClusterLanIp(clean, allowEthernetDirectLinkLocal: true, out string norm, out _)
                    : LanAddressPolicy.TryValidateManualLanIp(clean, out norm, out _);
                if (!ok || IsLoopbackLiteral(norm)) return;
                if (norm.Equals(primaryIp, StringComparison.OrdinalIgnoreCase)) return;
                string url = $"http://{norm}:{routerPort}";
                if (!fallbacks.Contains(url, StringComparer.OrdinalIgnoreCase))
                    fallbacks.Add(url);
            }

            AddRemoteFallbackIp(normConfigured);
            if (failoverCandidateIps != null)
            {
                foreach (var cand in failoverCandidateIps)
                    AddRemoteFallbackIp(cand);
            }
            if (effectiveCfg.Cluster?.ManualPeerIps != null)
            {
                foreach (var peerIp in effectiveCfg.Cluster.ManualPeerIps)
                    AddRemoteFallbackIp(peerIp);
            }

            string bearer = (secrets?.PairedHostToken ?? "").Trim();
            return new ClusterPromptEndpoint(
                TargetMode: EngineTargetMode.ClientPaired,
                RoleLabel: roleLabel,
                IsRemote: true,
                IsUnpaired: false,
                PrimaryInferenceUrl: $"http://{primaryIp}:{routerPort}",
                FallbackInferenceUrls: fallbacks,
                MonitorBaseUrl: $"http://{primaryIp}:{monitorPort}",
                TargetHost: primaryIp,
                RouterPort: routerPort,
                MonitorPort: monitorPort,
                BearerToken: bearer,
                BlockDiagnostic: null);
        }

        // Local engine roles: Solo (Standalone), Host, Cluster Server
        string localRoleLabel = effectiveCfg.Role switch
        {
            OfloRole.Cluster => "Cluster Server",
            OfloRole.Host => "Host",
            _ => "Solo"
        };

        var (cfgRouterPort, cfgEnginePort) = EngineOrchestratorService.ReadConfiguredEnginePorts(engineDir);
        int localRouterPort = localRouterPortOverride is >= 1 and <= 65535 ? localRouterPortOverride.Value : cfgRouterPort;
        int localEnginePort = localEnginePortOverride is >= 1 and <= 65535 ? localEnginePortOverride.Value : cfgEnginePort;

        var localFallbacks = new List<string>();
        if (localEnginePort != localRouterPort)
            localFallbacks.Add($"http://127.0.0.1:{localEnginePort}");

        string localBearer = (secrets?.HostAuthToken ?? "").Trim();
        return new ClusterPromptEndpoint(
            TargetMode: EngineTargetMode.LocalEngine,
            RoleLabel: localRoleLabel,
            IsRemote: false,
            IsUnpaired: false,
            PrimaryInferenceUrl: $"http://127.0.0.1:{localRouterPort}",
            FallbackInferenceUrls: localFallbacks,
            MonitorBaseUrl: $"http://127.0.0.1:{LanStatsServer.DefaultPort}",
            TargetHost: "127.0.0.1",
            RouterPort: localRouterPort,
            MonitorPort: LanStatsServer.DefaultPort,
            BearerToken: localBearer,
            BlockDiagnostic: null);
    }

    public static ClusterPromptEndpoint ResolveLiveEndpoint(OfloConfigStore? configStore)
    {
        var store = configStore ?? App.Instance?.OfloConfigStore;
        var cfg = store?.Load();
        var secrets = store?.LoadSecrets();
        var poller = App.Instance?.StatsPoller;
        string? liveIp = poller?.ActiveServerHost;
        IReadOnlyList<string>? candidates = cfg != null && poller != null
            ? poller.ResolveServerCandidateIps(cfg)
            : null;
        string? engineDir = store?.ResolveEngineDir();
        return ResolveEndpoint(cfg, secrets, liveIp, candidates, engineDir);
    }

    public static void ApplyBearerAuth(HttpRequestMessage req, string? bearerToken)
    {
        string clean = (bearerToken ?? "").Trim();
        if (!string.IsNullOrEmpty(clean))
            req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", clean);
    }

    private static string ExtractHostOnly(string? raw)
    {
        string s = (raw ?? "").Trim();
        if (string.IsNullOrEmpty(s)) return "";
        if (Uri.TryCreate(s, UriKind.Absolute, out var uri) && !string.IsNullOrWhiteSpace(uri.Host))
            return uri.Host.Trim();
        int colon = s.IndexOf(':');
        if (colon > 0 && s.IndexOf(':', colon + 1) < 0)
            return s[..colon].Trim();
        return s;
    }

    private static bool IsLoopbackLiteral(string? host)
    {
        string s = (host ?? "").Trim();
        if (string.IsNullOrEmpty(s)) return false;
        if (s.Equals("localhost", StringComparison.OrdinalIgnoreCase)
            || s.Equals("127.0.0.1", StringComparison.Ordinal)
            || s.Equals("::1", StringComparison.Ordinal))
        {
            return true;
        }
        return IPAddress.TryParse(s, out var ip) && IPAddress.IsLoopback(ip);
    }
}

/// <summary>
/// Parses and classifies HTTP, JSON, SSE, NDJSON, and transport errors into canonical <c>OFLO_ERR_*</c> diagnostics.
/// </summary>
public static class ClusterPromptDiagnostics
{
    public static OfloPromptDiagnostic ParseOrClassify(
        int? httpStatus,
        string? responseBody,
        Exception? ex,
        string endpointUrl,
        bool isRemote)
    {
        string? jsonErrCode = null;
        string? jsonErrKey = null;
        string? jsonMessage = null;
        string? jsonHint = null;
        bool? jsonRetryable = null;

        if (!string.IsNullOrWhiteSpace(responseBody))
        {
            TryExtractJsonDiagnostic(responseBody, out jsonErrCode, out jsonErrKey, out jsonMessage, out jsonHint, out jsonRetryable);
        }

        string bodyLower = (responseBody ?? "").ToLowerInvariant();
        string exText = FormatExceptionChain(ex);
        string exLower = exText.ToLowerInvariant();

        // 1. Honor explicit OFLO_ERR_* emitted by Rust router/daemon/engine
        if (!string.IsNullOrWhiteSpace(jsonErrCode)
            && jsonErrCode.StartsWith("OFLO_ERR_", StringComparison.OrdinalIgnoreCase))
        {
            string code = jsonErrCode.Trim().ToUpperInvariant();
            string summary = !string.IsNullOrWhiteSpace(jsonMessage)
                ? jsonMessage!
                : (httpStatus.HasValue ? $"HTTP {httpStatus.Value} from {endpointUrl}" : "Inference request failed.");
            string hint = !string.IsNullOrWhiteSpace(jsonHint)
                ? jsonHint!
                : DefaultHintForCode(code, endpointUrl, isRemote);
            bool retryable = jsonRetryable ?? IsDefaultRetryable(code);
            return new OfloPromptDiagnostic(code, summary, hint, retryable, httpStatus, responseBody);
        }

        // 2. HTTP status & semantic error classification
        if (httpStatus.HasValue)
        {
            int status = httpStatus.Value;
            string detail = !string.IsNullOrWhiteSpace(jsonMessage)
                ? jsonMessage!
                : (!string.IsNullOrWhiteSpace(responseBody) ? Truncate(responseBody.Trim(), 240) : $"HTTP {status}");

            if (status == 401)
            {
                bool missing = bodyLower.Contains("auth_required", StringComparison.Ordinal)
                    || bodyLower.Contains("missing", StringComparison.Ordinal);
                string code = missing ? "OFLO_ERR_AUTH_REQUIRED" : "OFLO_ERR_AUTH_INVALID";
                return new OfloPromptDiagnostic(
                    code,
                    $"Authentication failed at {endpointUrl} ({detail}).",
                    DefaultHintForCode(code, endpointUrl, isRemote),
                    Retryable: false,
                    HttpStatus: status,
                    RawDetail: responseBody);
            }
            if (status == 403)
            {
                return new OfloPromptDiagnostic(
                    "OFLO_ERR_FORBIDDEN_PEER",
                    $"Access denied by {endpointUrl} ({detail}).",
                    DefaultHintForCode("OFLO_ERR_FORBIDDEN_PEER", endpointUrl, isRemote),
                    Retryable: false,
                    HttpStatus: status,
                    RawDetail: responseBody);
            }
            if (status == 409
                || bodyLower.Contains("training_active", StringComparison.Ordinal)
                || bodyLower.Contains("rpc_reconfiguring", StringComparison.Ordinal)
                || string.Equals(jsonErrKey, "training_active", StringComparison.OrdinalIgnoreCase)
                || string.Equals(jsonErrKey, "rpc_reconfiguring", StringComparison.OrdinalIgnoreCase))
            {
                string conflictHint = bodyLower.Contains("training_active", StringComparison.Ordinal)
                    ? "LoRA training currently holds the GPU; pause/stop training or wait for the round to complete."
                    : "Cluster RPC pool is reconfiguring; wait a few seconds and retry.";
                return new OfloPromptDiagnostic(
                    "OFLO_ERR_CLUSTER_CONFLICT",
                    $"Cluster busy at {endpointUrl}: {detail}",
                    !string.IsNullOrWhiteSpace(jsonHint) ? jsonHint! : conflictHint,
                    Retryable: true,
                    HttpStatus: status,
                    RawDetail: responseBody);
            }
            if (status == 404 && IsModelNotFoundMessage(detail, bodyLower))
            {
                return new OfloPromptDiagnostic(
                    "OFLO_ERR_BAD_REQUEST",
                    $"Model unavailable on {endpointUrl}: {detail}",
                    "Select a model from the refreshed cluster picker or apply/load it in Settings → Models.",
                    Retryable: false,
                    HttpStatus: status,
                    RawDetail: responseBody);
            }
            if (status is 400 or 422)
            {
                return new OfloPromptDiagnostic(
                    "OFLO_ERR_BAD_REQUEST",
                    $"Invalid request rejected by {endpointUrl}: {detail}",
                    !string.IsNullOrWhiteSpace(jsonHint) ? jsonHint! : "Verify the selected model tag and prompt payload.",
                    Retryable: false,
                    HttpStatus: status,
                    RawDetail: responseBody);
            }
            if (status is 408 or 504)
            {
                string code = isRemote ? "OFLO_ERR_RPC_TIMEOUT" : "OFLO_ERR_ENGINE_UNAVAILABLE";
                return new OfloPromptDiagnostic(
                    code,
                    $"Inference request timed out at {endpointUrl}: {detail}",
                    DefaultHintForCode(code, endpointUrl, isRemote),
                    Retryable: true,
                    HttpStatus: status,
                    RawDetail: responseBody);
            }
            if (status is 502 or 503)
            {
                return new OfloPromptDiagnostic(
                    "OFLO_ERR_ENGINE_UNAVAILABLE",
                    $"Inference engine unavailable at {endpointUrl}: {detail}",
                    !string.IsNullOrWhiteSpace(jsonHint) ? jsonHint! : DefaultHintForCode("OFLO_ERR_ENGINE_UNAVAILABLE", endpointUrl, isRemote),
                    Retryable: true,
                    HttpStatus: status,
                    RawDetail: responseBody);
            }
            return new OfloPromptDiagnostic(
                "OFLO_ERR_INTERNAL",
                $"HTTP {status} from {endpointUrl}: {detail}",
                !string.IsNullOrWhiteSpace(jsonHint) ? jsonHint! : DefaultHintForCode("OFLO_ERR_INTERNAL", endpointUrl, isRemote),
                Retryable: status >= 500,
                HttpStatus: status,
                RawDetail: responseBody);
        }

        // 3. Transport / socket / timeout exceptions
        bool isTimeout = ex is TimeoutException
            || ex is TaskCanceledException
            || exLower.Contains("timed out", StringComparison.Ordinal)
            || exLower.Contains("timeout", StringComparison.Ordinal)
            || HasSocketError(ex, SocketError.TimedOut);
        if (isTimeout)
        {
            string code = isRemote ? "OFLO_ERR_RPC_TIMEOUT" : "OFLO_ERR_ENGINE_UNAVAILABLE";
            return new OfloPromptDiagnostic(
                code,
                $"Connection to {endpointUrl} timed out ({ClusterPromptRouter.DefaultConnectTimeout.TotalSeconds:0}s connect limit).",
                DefaultHintForCode(code, endpointUrl, isRemote),
                Retryable: true,
                RawDetail: exText);
        }

        bool isTransport = ex is HttpRequestException
            || ex is SocketException
            || HasSocketError(ex, SocketError.ConnectionRefused)
            || HasSocketError(ex, SocketError.HostUnreachable)
            || HasSocketError(ex, SocketError.NetworkUnreachable)
            || HasSocketError(ex, SocketError.ConnectionReset);
        if (isTransport)
        {
            string code = isRemote ? "OFLO_ERR_RPC_DISCONNECTED" : "OFLO_ERR_ENGINE_UNAVAILABLE";
            return new OfloPromptDiagnostic(
                code,
                $"Cannot reach inference endpoint {endpointUrl}: {Truncate(ex?.Message ?? "connection failed", 180)}",
                DefaultHintForCode(code, endpointUrl, isRemote),
                Retryable: true,
                RawDetail: exText);
        }

        return new OfloPromptDiagnostic(
            "OFLO_ERR_INTERNAL",
            !string.IsNullOrWhiteSpace(ex?.Message) ? ex!.Message : "Unexpected inference failure.",
            DefaultHintForCode("OFLO_ERR_INTERNAL", endpointUrl, isRemote),
            Retryable: false,
            RawDetail: exText);
    }

    public static bool IsModelNotFoundMessage(string? message, string? bodyLower = null)
    {
        string combined = ((message ?? "") + " " + (bodyLower ?? "")).ToLowerInvariant();
        return combined.Contains("model", StringComparison.Ordinal)
            && (combined.Contains("not found", StringComparison.Ordinal)
                || combined.Contains("no such", StringComparison.Ordinal)
                || combined.Contains("does not exist", StringComparison.Ordinal)
                || combined.Contains("pull", StringComparison.Ordinal));
    }

    private static void TryExtractJsonDiagnostic(
        string body,
        out string? errorCode,
        out string? errorKey,
        out string? message,
        out string? hint,
        out bool? retryable)
    {
        errorCode = null;
        errorKey = null;
        message = null;
        hint = null;
        retryable = null;
        try
        {
            using var doc = JsonDocument.Parse(body.TrimStart('\uFEFF'));
            if (doc.RootElement.ValueKind != JsonValueKind.Object) return;
            var root = doc.RootElement;

            errorCode = ReadString(root, "errorCode") ?? ReadString(root, "error_code");
            hint = ReadString(root, "hint");
            message = ReadString(root, "message");
            errorKey = ReadString(root, "code");
            if (root.TryGetProperty("retryable", out var retEl) && (retEl.ValueKind == JsonValueKind.True || retEl.ValueKind == JsonValueKind.False))
                retryable = retEl.GetBoolean();

            if (root.TryGetProperty("error", out var errEl))
            {
                if (errEl.ValueKind == JsonValueKind.String)
                {
                    string errStr = (errEl.GetString() ?? "").Trim();
                    errorKey ??= errStr;
                    message ??= errStr;
                }
                else if (errEl.ValueKind == JsonValueKind.Object)
                {
                    errorCode ??= ReadString(errEl, "errorCode") ?? ReadString(errEl, "error_code");
                    hint ??= ReadString(errEl, "hint");
                    message ??= ReadString(errEl, "message");
                    errorKey ??= ReadString(errEl, "code") ?? ReadString(errEl, "type");
                }
            }
        }
        catch { }
    }

    private static string? ReadString(JsonElement obj, string prop)
    {
        if (obj.TryGetProperty(prop, out var el) && el.ValueKind == JsonValueKind.String)
        {
            string s = (el.GetString() ?? "").Trim();
            if (!string.IsNullOrEmpty(s)) return s;
        }
        return null;
    }

    private static bool HasSocketError(Exception? ex, SocketError code)
    {
        for (var cur = ex; cur != null; cur = cur.InnerException)
        {
            if (cur is SocketException se && se.SocketErrorCode == code)
                return true;
        }
        return false;
    }

    private static string FormatExceptionChain(Exception? ex)
    {
        if (ex == null) return "";
        var sb = new StringBuilder();
        for (var cur = ex; cur != null; cur = cur.InnerException)
        {
            if (sb.Length > 0) sb.Append(" -> ");
            sb.Append(cur.GetType().Name).Append(": ").Append(cur.Message);
        }
        return sb.ToString();
    }

    private static string Truncate(string s, int max) =>
        s.Length <= max ? s : s[..max] + "...";

    private static bool IsDefaultRetryable(string code) => code is
        "OFLO_ERR_ENGINE_UNAVAILABLE"
        or "OFLO_ERR_WATCHDOG_OPEN"
        or "OFLO_ERR_CLUSTER_CONFLICT"
        or "OFLO_ERR_RPC_DISCONNECTED"
        or "OFLO_ERR_RPC_TIMEOUT"
        or "OFLO_ERR_RPC_STALE_EPOCH";

    private static string DefaultHintForCode(string code, string endpointUrl, bool isRemote) => code switch
    {
        "OFLO_ERR_AUTH_REQUIRED" => "Provide a valid paired host bearer token by pairing in Settings → Network & Cluster.",
        "OFLO_ERR_AUTH_INVALID" => "Bearer token was rejected by the server; re-pair in Settings → Network & Cluster with a fresh 6-digit PIN.",
        "OFLO_ERR_FORBIDDEN_PEER" => "Connect over a private RFC1918 LAN or wired Ethernet Direct (169.254.0.0/16) link; Tailscale and public IPs are blocked.",
        "OFLO_ERR_CLUSTER_CONFLICT" => "Wait for active training or RPC pool reconfigure to finish, then retry.",
        "OFLO_ERR_RPC_DISCONNECTED" => $"Verify the paired server is online at {endpointUrl}, firewall allows TCP 11434/11435, Ethernet/LAN cable is connected, or click Self-Heal.",
        "OFLO_ERR_RPC_TIMEOUT" => $"Paired server {endpointUrl} did not answer within 3s; check firewall/router port 11434, LAN link congestion, or click Self-Heal.",
        "OFLO_ERR_ENGINE_UNAVAILABLE" => isRemote
            ? $"Remote inference router {endpointUrl} is starting or offline; click Self-Heal to trigger /oflo/engine/ensure on the paired server."
            : $"Local router (:11434) and direct oflo-engine (:11436) are offline; click Self-Heal or apply a model in Settings → Models.",
        "OFLO_ERR_PAIRING_FAILED" => "Pair this PC with your Main Server in Settings → Network & Cluster.",
        _ => "Inspect Oflo logs and click Self-Heal or Refresh to verify engine health."
    };
}

/// <summary>
/// Reconciles active and selectable models across <see cref="OfloConfig.ActiveModel"/>,
/// live <c>/router/status</c>, <c>/oflo/info</c>, <c>/v1/models</c>, <c>/api/tags</c>,
/// and synced host/cluster <c>/oflo/models</c> / local catalog so standalone <c>gguf/...</c>
/// models and Ollama models populate seamlessly.
/// </summary>
public static class ClusterModelCatalogReconciler
{
    private static bool IsPlaceholderTag(string? raw)
    {
        string clean = (raw ?? "").Trim();
        return string.IsNullOrEmpty(clean)
            || clean.Equals("auto", StringComparison.OrdinalIgnoreCase)
            || clean.Equals("default", StringComparison.OrdinalIgnoreCase)
            || clean.Equals("none", StringComparison.OrdinalIgnoreCase)
            || clean.Equals("unknown", StringComparison.OrdinalIgnoreCase);
    }

    private static string NormalizeGgufStemKey(string tag)
    {
        string s = tag.Trim().Replace('\\', '/');
        bool hadGgufPrefix = s.StartsWith("gguf/", StringComparison.OrdinalIgnoreCase);
        if (hadGgufPrefix)
            s = s[5..];
        int slash = s.LastIndexOf('/');
        if (slash >= 0 && slash + 1 < s.Length)
            s = s[(slash + 1)..];
        if (s.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
            s = s[..^5];
        // Strip multi-shard suffix e.g. -00001-of-00005
        int ofIdx = s.LastIndexOf("-of-", StringComparison.OrdinalIgnoreCase);
        if (ofIdx >= 6 && ofIdx + 4 < s.Length)
        {
            int dashBefore = ofIdx - 6;
            if (dashBefore >= 0 && s[dashBefore] == '-')
                s = s[..dashBefore];
        }
        return s.Trim().ToLowerInvariant();
    }

    private static bool LooksLikeRawGgufPath(string tag)
    {
        string s = tag.Trim();
        return s.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)
            || s.Contains(":\\", StringComparison.Ordinal)
            || (s.Contains('/', StringComparison.Ordinal)
                && !s.StartsWith("gguf/", StringComparison.OrdinalIgnoreCase)
                && s.Contains(".gguf", StringComparison.OrdinalIgnoreCase));
    }

    public static (string ActiveModel, IReadOnlyList<string> Models) ReconcileModels(
        string? configActiveModel,
        string? routerLoadedModel,
        string? infoActiveModel,
        IEnumerable<string>? v1ModelIds,
        IEnumerable<string>? apiTagModels,
        IEnumerable<string>? syncedCatalogModels)
    {
        var ordered = new List<string>();
        var exactSeen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var ggufStemToIndex = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);

        void AddCandidate(string? raw)
        {
            string clean = (raw ?? "").Trim();
            if (IsPlaceholderTag(clean)) return;
            if (exactSeen.Contains(clean)) return;

            bool isGgufTag = clean.StartsWith("gguf/", StringComparison.OrdinalIgnoreCase);
            bool isRawPath = LooksLikeRawGgufPath(clean);
            if (isGgufTag || isRawPath)
            {
                string stemKey = NormalizeGgufStemKey(clean);
                if (!string.IsNullOrEmpty(stemKey) && ggufStemToIndex.TryGetValue(stemKey, out int existingIdx))
                {
                    // Prefer canonical gguf/<name> over raw filesystem path or bare .gguf filename
                    string existing = ordered[existingIdx];
                    if (isGgufTag && !existing.StartsWith("gguf/", StringComparison.OrdinalIgnoreCase))
                    {
                        exactSeen.Remove(existing);
                        ordered[existingIdx] = clean;
                        exactSeen.Add(clean);
                    }
                    return;
                }
                if (!string.IsNullOrEmpty(stemKey))
                    ggufStemToIndex[stemKey] = ordered.Count;
            }
            else
            {
                // If an earlier canonical gguf/<stem> already represents this bare stem, avoid duplicate
                string stemKey = NormalizeGgufStemKey(clean);
                if (!string.IsNullOrEmpty(stemKey)
                    && ggufStemToIndex.TryGetValue(stemKey, out int existingIdx)
                    && ordered[existingIdx].StartsWith("gguf/", StringComparison.OrdinalIgnoreCase)
                    && !clean.Contains(':', StringComparison.Ordinal))
                {
                    return;
                }
            }

            exactSeen.Add(clean);
            ordered.Add(clean);
        }

        // Priority order: live router loaded -> monitor info -> config active -> /v1/models -> /api/tags -> synced host/cluster catalog
        AddCandidate(routerLoadedModel);
        AddCandidate(infoActiveModel);
        AddCandidate(configActiveModel);
        if (v1ModelIds != null)
            foreach (var id in v1ModelIds) AddCandidate(id);
        if (apiTagModels != null)
            foreach (var t in apiTagModels) AddCandidate(t);
        if (syncedCatalogModels != null)
            foreach (var s in syncedCatalogModels) AddCandidate(s);

        // Canonicalize active model against reconciled gguf/... preference
        string ResolvePreferred(string? candidate)
        {
            string clean = (candidate ?? "").Trim();
            if (IsPlaceholderTag(clean)) return "";
            if (exactSeen.Contains(clean))
                return ordered.First(m => m.Equals(clean, StringComparison.OrdinalIgnoreCase));
            string stem = NormalizeGgufStemKey(clean);
            if (!string.IsNullOrEmpty(stem) && ggufStemToIndex.TryGetValue(stem, out int idx))
                return ordered[idx];
            return clean;
        }

        string active = ResolvePreferred(routerLoadedModel);
        if (string.IsNullOrEmpty(active)) active = ResolvePreferred(infoActiveModel);
        if (string.IsNullOrEmpty(active)) active = ResolvePreferred(configActiveModel);
        if (string.IsNullOrEmpty(active) && ordered.Count > 0) active = ordered[0];

        return (active, ordered);
    }

    public static IReadOnlyList<string> ParseOpenAiModelIds(string? json)
    {
        var list = new List<string>();
        if (string.IsNullOrWhiteSpace(json)) return list;
        try
        {
            using var doc = JsonDocument.Parse(json.TrimStart('\uFEFF'));
            if (doc.RootElement.ValueKind != JsonValueKind.Object) return list;
            if (doc.RootElement.TryGetProperty("data", out var dataArr) && dataArr.ValueKind == JsonValueKind.Array)
            {
                foreach (var item in dataArr.EnumerateArray())
                {
                    if (item.ValueKind != JsonValueKind.Object) continue;
                    string? id = item.TryGetProperty("id", out var idEl) && idEl.ValueKind == JsonValueKind.String
                        ? idEl.GetString()
                        : null;
                    if (!string.IsNullOrWhiteSpace(id))
                        list.Add(id.Trim());
                }
            }
            if (doc.RootElement.TryGetProperty("models", out var modArr) && modArr.ValueKind == JsonValueKind.Array)
            {
                foreach (var item in modArr.EnumerateArray())
                {
                    if (item.ValueKind != JsonValueKind.Object) continue;
                    string? name = (item.TryGetProperty("name", out var nEl) && nEl.ValueKind == JsonValueKind.String ? nEl.GetString() : null)
                        ?? (item.TryGetProperty("model", out var mEl) && mEl.ValueKind == JsonValueKind.String ? mEl.GetString() : null);
                    if (!string.IsNullOrWhiteSpace(name))
                        list.Add(name.Trim());
                }
            }
        }
        catch { }
        return list;
    }

    public static IReadOnlyList<string> ParseOllamaTagNames(string? json)
    {
        var list = new List<string>();
        if (string.IsNullOrWhiteSpace(json)) return list;
        try
        {
            using var doc = JsonDocument.Parse(json.TrimStart('\uFEFF'));
            if (doc.RootElement.ValueKind != JsonValueKind.Object) return list;
            if (doc.RootElement.TryGetProperty("models", out var arr) && arr.ValueKind == JsonValueKind.Array)
            {
                foreach (var item in arr.EnumerateArray())
                {
                    if (item.ValueKind != JsonValueKind.Object) continue;
                    string? name = (item.TryGetProperty("name", out var nEl) && nEl.ValueKind == JsonValueKind.String ? nEl.GetString() : null)
                        ?? (item.TryGetProperty("model", out var mEl) && mEl.ValueKind == JsonValueKind.String ? mEl.GetString() : null);
                    if (!string.IsNullOrWhiteSpace(name))
                        list.Add(name.Trim());
                }
            }
        }
        catch { }
        return list;
    }

    public static (string ActiveModelTag, IReadOnlyList<string> Models) ParseSyncedOfloModels(string? json)
    {
        string activeTag = "";
        var list = new List<string>();
        if (string.IsNullOrWhiteSpace(json)) return (activeTag, list);
        try
        {
            using var doc = JsonDocument.Parse(json.TrimStart('\uFEFF'));
            if (doc.RootElement.ValueKind != JsonValueKind.Object) return (activeTag, list);
            if (doc.RootElement.TryGetProperty("activeModelTag", out var amEl) && amEl.ValueKind == JsonValueKind.String)
                activeTag = (amEl.GetString() ?? "").Trim();
            if (doc.RootElement.TryGetProperty("models", out var arr) && arr.ValueKind == JsonValueKind.Array)
            {
                foreach (var item in arr.EnumerateArray())
                {
                    if (item.ValueKind == JsonValueKind.String)
                    {
                        string s = (item.GetString() ?? "").Trim();
                        if (!string.IsNullOrEmpty(s)) list.Add(s);
                    }
                    else if (item.ValueKind == JsonValueKind.Object)
                    {
                        string? tag = (item.TryGetProperty("tag", out var tEl) && tEl.ValueKind == JsonValueKind.String ? tEl.GetString() : null)
                            ?? (item.TryGetProperty("name", out var nEl) && nEl.ValueKind == JsonValueKind.String ? nEl.GetString() : null)
                            ?? (item.TryGetProperty("id", out var iEl) && iEl.ValueKind == JsonValueKind.String ? iEl.GetString() : null);
                        if (!string.IsNullOrWhiteSpace(tag))
                            list.Add(tag.Trim());
                    }
                }
            }
        }
        catch { }
        return (activeTag, list);
    }

    public static async Task<ClusterModelProbeResult> ProbeEndpointAndCatalogAsync(
        ClusterPromptEndpoint endpoint,
        OfloConfig? cfg,
        HttpClient http,
        Func<IReadOnlyList<string>>? localCatalogProvider = null,
        CancellationToken ct = default)
    {
        if (endpoint.BlockDiagnostic != null || endpoint.IsUnpaired || string.IsNullOrWhiteSpace(endpoint.PrimaryInferenceUrl))
        {
            var (_, fallbackModels) = ReconcileModels(
                cfg?.ActiveModel?.Tag, null, null, null, null,
                !endpoint.IsRemote ? localCatalogProvider?.Invoke() : null);
            return new ClusterModelProbeResult(
                ResolvedBaseUrl: endpoint.PrimaryInferenceUrl,
                RouterReachable: false,
                EngineHealthy: false,
                RpcReconfiguring: false,
                TrainingLocked: false,
                ActiveModel: cfg?.ActiveModel?.Tag?.Trim() ?? "",
                EngineLabel: "",
                PoolMode: "",
                Models: fallbackModels,
                Diagnostic: endpoint.BlockDiagnostic);
        }

        async Task<(HttpStatusCode? Status, string? Body, Exception? Ex)> TryGetAsync(string url, bool includeBearer)
        {
            try
            {
                using var req = new HttpRequestMessage(HttpMethod.Get, url);
                if (includeBearer)
                    ClusterPromptRouter.ApplyBearerAuth(req, endpoint.BearerToken);
                using var reqCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                reqCts.CancelAfter(TimeSpan.FromSeconds(4));
                using var resp = await http.SendAsync(req, reqCts.Token).ConfigureAwait(false);
                string body = await resp.Content.ReadAsStringAsync(reqCts.Token).ConfigureAwait(false);
                return (resp.StatusCode, body, null);
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                throw;
            }
            catch (Exception ex)
            {
                return (null, null, ex);
            }
        }

        string resolvedBase = endpoint.PrimaryInferenceUrl;
        bool routerReachable = false;
        bool engineHealthy = false;
        bool rpcReconfiguring = false;
        bool trainingLocked = false;
        string routerModel = "";
        string engineLabel = "";
        string poolMode = "";
        Exception? lastTransportEx = null;
        int? lastHttpErr = null;
        string? lastErrBody = null;

        // 1. Probe inference router (with fallback to :11436 on LocalEngine or alternate LAN/Ethernet IPs on remote)
        foreach (string candidateBase in endpoint.AllInferenceBaseUrls)
        {
            var healthTask = TryGetAsync($"{candidateBase}/router/health", includeBearer: true);
            var statusTask = TryGetAsync($"{candidateBase}/router/status", includeBearer: true);
            await Task.WhenAll(healthTask, statusTask).ConfigureAwait(false);

            var hRes = healthTask.Result;
            var sRes = statusTask.Result;

            if (hRes.Status.HasValue)
            {
                routerReachable = true;
                resolvedBase = candidateBase;
                int hCode = (int)hRes.Status.Value;
                if (hCode is >= 200 and < 300)
                {
                    engineHealthy = true;
                }
                else if (hCode == 404 || hCode == 405)
                {
                    // Direct oflo-engine (:11436) or plain Ollama (:11434) does not serve /router/health; check /health or /api/tags
                    var directHealth = await TryGetAsync($"{candidateBase}/health", includeBearer: true).ConfigureAwait(false);
                    if (directHealth.Status.HasValue && (int)directHealth.Status.Value is >= 200 and < 300)
                    {
                        engineHealthy = true;
                        engineLabel = "oflo-engine";
                    }
                }
                else
                {
                    lastHttpErr = hCode;
                    lastErrBody = hRes.Body;
                }
            }
            else if (hRes.Ex != null)
            {
                lastTransportEx ??= hRes.Ex;
            }

            if (sRes.Status.HasValue && (int)sRes.Status.Value is >= 200 and < 300 && !string.IsNullOrWhiteSpace(sRes.Body))
            {
                routerReachable = true;
                resolvedBase = candidateBase;
                try
                {
                    using var doc = JsonDocument.Parse(sRes.Body.TrimStart('\uFEFF'));
                    var root = doc.RootElement;
                    if (root.TryGetProperty("model", out var mEl) && mEl.ValueKind == JsonValueKind.String)
                        routerModel = (mEl.GetString() ?? "").Trim();
                    if (root.TryGetProperty("engine", out var eEl) && eEl.ValueKind == JsonValueKind.String)
                        engineLabel = (eEl.GetString() ?? "").Trim();
                    if (root.TryGetProperty("poolMode", out var pEl) && pEl.ValueKind == JsonValueKind.String)
                        poolMode = (pEl.GetString() ?? "").Trim();
                    if (root.TryGetProperty("rpcReconfiguring", out var rcEl) && rcEl.ValueKind == JsonValueKind.True)
                        rpcReconfiguring = true;
                    if (root.TryGetProperty("locked", out var lkEl) && lkEl.ValueKind == JsonValueKind.True)
                        trainingLocked = true;
                    if (!engineHealthy && root.TryGetProperty("engineHealthy", out var ehEl) && ehEl.ValueKind == JsonValueKind.True)
                        engineHealthy = true;
                }
                catch { }
            }

            if (routerReachable)
                break;
        }

        // 2. Parallel catalog discovery on resolved inference URL + monitor control plane + local catalog
        var v1ModelsTask = TryGetAsync($"{resolvedBase}/v1/models", includeBearer: true);
        var apiTagsTask = TryGetAsync($"{resolvedBase}/api/tags", includeBearer: true);
        var infoTask = !string.IsNullOrWhiteSpace(endpoint.MonitorBaseUrl)
            ? TryGetAsync($"{endpoint.MonitorBaseUrl}/oflo/info", includeBearer: true)
            : Task.FromResult<(HttpStatusCode? Status, string? Body, Exception? Ex)>((null, null, null));
        var syncedModelsTask = !string.IsNullOrWhiteSpace(endpoint.MonitorBaseUrl)
            ? TryGetAsync($"{endpoint.MonitorBaseUrl}/oflo/models", includeBearer: true)
            : Task.FromResult<(HttpStatusCode? Status, string? Body, Exception? Ex)>((null, null, null));
        var localCatalogTask = (!endpoint.IsRemote && localCatalogProvider != null)
            ? Task.Run(() =>
            {
                try { return localCatalogProvider(); }
                catch { return Array.Empty<string>(); }
            }, ct)
            : Task.FromResult<IReadOnlyList<string>>(Array.Empty<string>());

        await Task.WhenAll(v1ModelsTask, apiTagsTask, infoTask, syncedModelsTask, localCatalogTask).ConfigureAwait(false);

        var v1Res = v1ModelsTask.Result;
        var tagsRes = apiTagsTask.Result;
        var infoRes = infoTask.Result;
        var syncedRes = syncedModelsTask.Result;

        IReadOnlyList<string> v1Ids = v1Res.Status.HasValue && (int)v1Res.Status.Value is >= 200 and < 300
            ? ParseOpenAiModelIds(v1Res.Body)
            : Array.Empty<string>();
        IReadOnlyList<string> apiTags = tagsRes.Status.HasValue && (int)tagsRes.Status.Value is >= 200 and < 300
            ? ParseOllamaTagNames(tagsRes.Body)
            : Array.Empty<string>();

        // Plain Ollama (:11434) or direct oflo-engine (:11436) responds 200 on /api/tags or /v1/models
        // without implementing /router/health; do NOT override an explicit 503 from jstack-router /router/health.
        bool routerReportedExplicitUnhealthy = lastHttpErr is 502 or 503 or 500 or 401 or 403;
        if (v1Res.Status.HasValue && (int)v1Res.Status.Value is >= 200 and < 300)
        {
            routerReachable = true;
            if (!routerReportedExplicitUnhealthy && !trainingLocked && !rpcReconfiguring)
                engineHealthy = true;
        }
        if (tagsRes.Status.HasValue && (int)tagsRes.Status.Value is >= 200 and < 300)
        {
            routerReachable = true;
            if (!routerReportedExplicitUnhealthy && !trainingLocked && !rpcReconfiguring)
                engineHealthy = true;
        }

        string infoActiveModel = "";
        if (infoRes.Status.HasValue && (int)infoRes.Status.Value is >= 200 and < 300 && !string.IsNullOrWhiteSpace(infoRes.Body))
        {
            try
            {
                using var doc = JsonDocument.Parse(infoRes.Body.TrimStart('\uFEFF'));
                if (doc.RootElement.TryGetProperty("activeModel", out var amEl) && amEl.ValueKind == JsonValueKind.String)
                    infoActiveModel = (amEl.GetString() ?? "").Trim();
            }
            catch { }
        }

        var syncedList = new List<string>();
        if (syncedRes.Status.HasValue && (int)syncedRes.Status.Value is >= 200 and < 300)
        {
            var (syncedActive, syncedModels) = ParseSyncedOfloModels(syncedRes.Body);
            if (string.IsNullOrWhiteSpace(infoActiveModel) && !string.IsNullOrWhiteSpace(syncedActive))
                infoActiveModel = syncedActive;
            syncedList.AddRange(syncedModels);
        }
        if (localCatalogTask.Result.Count > 0)
            syncedList.AddRange(localCatalogTask.Result);

        var (activeModel, reconciledModels) = ReconcileModels(
            configActiveModel: cfg?.ActiveModel?.Tag,
            routerLoadedModel: routerModel,
            infoActiveModel: infoActiveModel,
            v1ModelIds: v1Ids,
            apiTagModels: apiTags,
            syncedCatalogModels: syncedList);

        OfloPromptDiagnostic? diag = null;
        if (!routerReachable)
        {
            diag = ClusterPromptDiagnostics.ParseOrClassify(
                lastHttpErr,
                lastErrBody,
                lastTransportEx,
                resolvedBase,
                endpoint.IsRemote);
        }
        else if (trainingLocked)
        {
            diag = new OfloPromptDiagnostic(
                "OFLO_ERR_CLUSTER_CONFLICT",
                $"Inference paused at {resolvedBase} (LoRA training active).",
                "Wait for the training round to pause/finish or stop training before running prompts.",
                Retryable: true,
                HttpStatus: 503);
        }
        else if (syncedRes.Status == HttpStatusCode.Unauthorized)
        {
            diag = ClusterPromptDiagnostics.ParseOrClassify(
                401,
                syncedRes.Body,
                null,
                endpoint.MonitorBaseUrl,
                endpoint.IsRemote);
        }
        else if (!engineHealthy && !rpcReconfiguring)
        {
            diag = ClusterPromptDiagnostics.ParseOrClassify(
                lastHttpErr ?? 503,
                lastErrBody,
                lastTransportEx,
                resolvedBase,
                endpoint.IsRemote);
        }

        return new ClusterModelProbeResult(
            ResolvedBaseUrl: resolvedBase,
            RouterReachable: routerReachable,
            EngineHealthy: engineHealthy,
            RpcReconfiguring: rpcReconfiguring,
            TrainingLocked: trainingLocked,
            ActiveModel: activeModel,
            EngineLabel: engineLabel,
            PoolMode: poolMode,
            Models: reconciledModels,
            Diagnostic: diag);
    }
}

/// <summary>
/// Dual-protocol streaming prompt client supporting OpenAI SSE (<c>/v1/chat/completions</c>, primary)
/// and Ollama NDJSON (<c>/api/chat</c>, automatic fallback), with 3s TCP connect timeout, bearer auth,
/// self-heal trigger via <c>/oflo/engine/ensure</c>, accurate TTFT (ms) and decode tok/s calculation,
/// cancellation, and structured <c>OFLO_ERR_*</c> diagnostics.
/// </summary>
public static class ClusterPromptStreamingClient
{
    public static HttpClient CreateStreamingHttpClient(TimeSpan? connectTimeout = null) =>
        OfloHttpClients.CreateLanClient(
            timeout: Timeout.InfiniteTimeSpan,
            connectTimeout: connectTimeout ?? ClusterPromptRouter.DefaultConnectTimeout,
            pooledLifetime: TimeSpan.FromMinutes(10),
            pooledIdleTimeout: TimeSpan.FromSeconds(90));

    public static ClusterPromptMetrics ComputeMetrics(
        double? ttftMs,
        double? lastTokenMs,
        double totalElapsedMs,
        int streamedChunks,
        int? serverCompletionTokens,
        int? serverPromptTokens,
        double? serverPredictedTps,
        int? serverPredictedN,
        double? serverPredictedMs,
        int? ollamaEvalCount,
        long? ollamaEvalDurationNs,
        string protocolUsed,
        string endpointUsed,
        string backendNode,
        bool triggeredSelfHeal)
    {
        int outTokens = serverCompletionTokens
            ?? ollamaEvalCount
            ?? serverPredictedN
            ?? streamedChunks;

        double? decodeTps = null;
        if (serverPredictedTps.HasValue && double.IsFinite(serverPredictedTps.Value) && serverPredictedTps.Value > 0.0)
        {
            decodeTps = serverPredictedTps.Value;
        }
        else if (serverPredictedN is > 0 && serverPredictedMs is > 0.1)
        {
            decodeTps = serverPredictedN.Value / (serverPredictedMs.Value / 1000.0);
        }
        else if (ollamaEvalCount is > 0 && ollamaEvalDurationNs is > 0)
        {
            double evalSec = ollamaEvalDurationNs.Value / 1_000_000_000.0;
            if (evalSec > 0.0001)
                decodeTps = ollamaEvalCount.Value / evalSec;
        }
        else if (ttftMs.HasValue && outTokens >= 2)
        {
            double endMs = lastTokenMs ?? totalElapsedMs;
            double decodeMs = endMs - ttftMs.Value;
            if (decodeMs >= 1.0)
                decodeTps = (outTokens - 1) / (decodeMs / 1000.0);
        }
        else if (outTokens == 1 && totalElapsedMs > 1.0 && !ttftMs.HasValue)
        {
            decodeTps = 1.0 / (totalElapsedMs / 1000.0);
        }

        return new ClusterPromptMetrics(
            TtftMs: ttftMs,
            DecodeTokPerSec: decodeTps,
            OutputTokens: Math.Max(0, outTokens),
            PromptTokens: serverPromptTokens,
            ProtocolUsed: protocolUsed,
            EndpointUsed: endpointUsed,
            BackendNode: backendNode,
            TriggeredSelfHeal: triggeredSelfHeal);
    }

    public static async Task<(bool Ok, string Message)> TrySelfHealEndpointAsync(
        ClusterPromptEndpoint endpoint,
        HttpClient http,
        CancellationToken ct = default)
    {
        if (string.IsNullOrWhiteSpace(endpoint.MonitorBaseUrl))
            return (false, "No monitor endpoint configured for self-heal.");

        try
        {
            using var req = new HttpRequestMessage(HttpMethod.Post, $"{endpoint.MonitorBaseUrl}/oflo/engine/ensure")
            {
                Content = new StringContent("{}", Encoding.UTF8, "application/json")
            };
            ClusterPromptRouter.ApplyBearerAuth(req, endpoint.BearerToken);
            using var healCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            healCts.CancelAfter(TimeSpan.FromSeconds(12));
            using var resp = await http.SendAsync(req, healCts.Token).ConfigureAwait(false);
            string body = await resp.Content.ReadAsStringAsync(healCts.Token).ConfigureAwait(false);
            if (resp.IsSuccessStatusCode)
            {
                try
                {
                    using var doc = JsonDocument.Parse(body.TrimStart('\uFEFF'));
                    bool ok = !doc.RootElement.TryGetProperty("ok", out var okEl) || okEl.ValueKind != JsonValueKind.False;
                    string msg = doc.RootElement.TryGetProperty("message", out var mEl) && mEl.ValueKind == JsonValueKind.String
                        ? (mEl.GetString() ?? "Self-heal triggered.")
                        : "Self-heal triggered.";
                    return (ok, msg);
                }
                catch
                {
                    return (true, "Self-heal triggered.");
                }
            }
            return (false, $"HTTP {(int)resp.StatusCode}: {body}");
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception ex)
        {
            return (false, ex.Message);
        }
    }

    private static bool ShouldFallbackToOllamaNdjson(int statusCode, string errBody)
    {
        string lower = (errBody ?? "").ToLowerInvariant();
        if (statusCode == 405 || statusCode == 501)
            return true;
        if (statusCode == 404)
            return !ClusterPromptDiagnostics.IsModelNotFoundMessage(errBody, lower);
        if (statusCode is 400 or 422)
        {
            return lower.Contains("stream_options", StringComparison.Ordinal)
                || lower.Contains("chat_template_kwargs", StringComparison.Ordinal)
                || lower.Contains("reasoning_effort", StringComparison.Ordinal)
                || lower.Contains("unknown field", StringComparison.Ordinal);
        }
        return false;
    }

    private static bool IsRetryable503(int statusCode, string errBody)
    {
        if (statusCode != 503) return false;
        if (errBody.Contains("training_active", StringComparison.OrdinalIgnoreCase)) return false;
        return errBody.Contains("engine_restarting", StringComparison.OrdinalIgnoreCase)
            || errBody.Contains("rpc_reconfiguring", StringComparison.OrdinalIgnoreCase)
            || errBody.Contains("Loading model", StringComparison.OrdinalIgnoreCase)
            || errBody.Contains("OFLO_ERR_ENGINE_UNAVAILABLE", StringComparison.OrdinalIgnoreCase)
            || errBody.Contains("OFLO_ERR_CLUSTER_CONFLICT", StringComparison.OrdinalIgnoreCase);
    }

    private static string BuildOpenAiPayload(
        string model,
        IReadOnlyList<Dictionary<string, string>> messages,
        int maxTokens)
    {
        return JsonSerializer.Serialize(new
        {
            model,
            messages,
            stream = true,
            cache_prompt = true,
            temperature = 0.6,
            max_tokens = Math.Max(1, maxTokens),
            reasoning_effort = "none",
            chat_template_kwargs = new { enable_thinking = false },
            stream_options = new { include_usage = true }
        });
    }

    private static string BuildOllamaChatPayload(
        string model,
        IReadOnlyList<Dictionary<string, string>> messages,
        int maxTokens)
    {
        return JsonSerializer.Serialize(new
        {
            model,
            messages,
            stream = true,
            think = false,
            options = new
            {
                temperature = 0.6,
                num_predict = Math.Max(1, maxTokens)
            }
        });
    }

    public static async Task<ClusterPromptStreamResult> StreamChatAsync(
        ClusterPromptEndpoint endpoint,
        string model,
        IReadOnlyList<Dictionary<string, string>> messages,
        int maxTokens,
        string prefixHash,
        HttpClient http,
        Action<string, ClusterPromptMetrics>? onToken = null,
        Action<string>? onStatus = null,
        Func<ClusterPromptEndpoint, CancellationToken, Task<bool>>? selfHealOverride = null,
        int retryWindowSeconds = 35,
        int retryDelayMs = 1500,
        CancellationToken ct = default)
    {
        if (endpoint.BlockDiagnostic != null || endpoint.IsUnpaired || string.IsNullOrWhiteSpace(endpoint.PrimaryInferenceUrl))
        {
            var diag = endpoint.BlockDiagnostic ?? new OfloPromptDiagnostic(
                "OFLO_ERR_PAIRING_FAILED",
                "Inference endpoint is not configured.",
                "Pair a Main Server PC or select a local model first.",
                Retryable: false);
            return new ClusterPromptStreamResult(
                "", "",
                new ClusterPromptMetrics(null, null, 0, null, "", endpoint.PrimaryInferenceUrl, "", false),
                Error: diag);
        }

        string effectiveModel = string.IsNullOrWhiteSpace(model) ? "default" : model.Trim();
        var candidates = endpoint.AllInferenceBaseUrls;
        string openAiPayload = BuildOpenAiPayload(effectiveModel, messages, maxTokens);
        string ollamaPayload = BuildOllamaChatPayload(effectiveModel, messages, maxTokens);

        bool triggeredSelfHeal = false;
        OfloPromptDiagnostic? lastDiag = null;
        string lastBaseUsed = endpoint.PrimaryInferenceUrl;

        // Pass 0: primary + fallback candidates; if transport/connect fails, trigger self-heal once and run Pass 1.
        for (int healPass = 0; healPass < 2; healPass++)
        {
            bool sawTransportFailureThisPass = false;

            for (int cIdx = 0; cIdx < candidates.Count; cIdx++)
            {
                string baseUrl = candidates[cIdx];
                lastBaseUsed = baseUrl;

                var attempt = await TryDispatchOnBaseUrlAsync(
                    baseUrl,
                    endpoint,
                    openAiPayload,
                    ollamaPayload,
                    prefixHash,
                    http,
                    triggeredSelfHeal,
                    onToken,
                    onStatus,
                    retryWindowSeconds,
                    retryDelayMs,
                    ct).ConfigureAwait(false);

                if (attempt.Canceled)
                    return attempt.Result;
                if (attempt.Succeeded)
                    return attempt.Result;

                lastDiag = attempt.Diagnostic;
                if (attempt.TransportFailure)
                {
                    sawTransportFailureThisPass = true;
                    // Try next fallback candidate (e.g. :11436 on Solo/Host/Cluster Server, or alternate LAN IP on paired Client)
                    continue;
                }

                // Non-transport HTTP/semantic error (401, 403, 400, 404 model_not_found, 503 training_active): return immediately
                return new ClusterPromptStreamResult(
                    attempt.Result.AnswerText,
                    attempt.Result.ThinkingText,
                    attempt.Result.Metrics,
                    Error: lastDiag);
            }

            if (!sawTransportFailureThisPass || healPass == 1)
                break;

            // Trigger 1-shot self-heal via /oflo/engine/ensure before retrying primary once
            triggeredSelfHeal = true;
            onStatus?.Invoke($"Endpoint unreachable — triggering self-heal on {endpoint.MonitorBaseUrl}...");
            try
            {
                if (selfHealOverride != null)
                {
                    await selfHealOverride(endpoint, ct).ConfigureAwait(false);
                }
                else
                {
                    await TrySelfHealEndpointAsync(endpoint, http, ct).ConfigureAwait(false);
                }
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                return new ClusterPromptStreamResult(
                    "", "",
                    new ClusterPromptMetrics(null, null, 0, null, "", lastBaseUsed, "", triggeredSelfHeal),
                    Canceled: true);
            }
            catch { }
        }

        var finalDiag = lastDiag ?? ClusterPromptDiagnostics.ParseOrClassify(
            null, null, new HttpRequestException("Inference endpoint unreachable"), lastBaseUsed, endpoint.IsRemote);
        return new ClusterPromptStreamResult(
            "", "",
            new ClusterPromptMetrics(null, null, 0, null, "", lastBaseUsed, "", triggeredSelfHeal),
            Error: finalDiag);
    }

    private sealed record DispatchAttempt(
        bool Succeeded,
        bool TransportFailure,
        bool Canceled,
        ClusterPromptStreamResult Result,
        OfloPromptDiagnostic? Diagnostic);

    private static async Task<DispatchAttempt> TryDispatchOnBaseUrlAsync(
        string baseUrl,
        ClusterPromptEndpoint endpoint,
        string openAiPayload,
        string ollamaPayload,
        string prefixHash,
        HttpClient http,
        bool triggeredSelfHeal,
        Action<string, ClusterPromptMetrics>? onToken,
        Action<string>? onStatus,
        int retryWindowSeconds,
        int retryDelayMs,
        CancellationToken ct)
    {
        var sw = Stopwatch.StartNew();
        HttpResponseMessage? resp = null;
        string protocolLabel = "SSE";
        bool usingOllamaEndpoint = false;

        try
        {
            var retryDeadline = DateTime.UtcNow.AddSeconds(Math.Max(1, retryWindowSeconds));
            int retryAttempt = 0;

            while (true)
            {
                ct.ThrowIfCancellationRequested();
                sw.Restart();

                string path = usingOllamaEndpoint ? "/api/chat" : "/v1/chat/completions";
                string payload = usingOllamaEndpoint ? ollamaPayload : openAiPayload;
                using var req = new HttpRequestMessage(HttpMethod.Post, $"{baseUrl}{path}")
                {
                    Content = new StringContent(payload, Encoding.UTF8, "application/json")
                };
                req.Headers.TryAddWithoutValidation("Accept", usingOllamaEndpoint ? "application/x-ndjson, application/json" : "text/event-stream, application/json");
                req.Headers.TryAddWithoutValidation("X-Aide-Priority", "interactive");
                req.Headers.TryAddWithoutValidation("X-Aide-Prefix-Hash", prefixHash);
                ClusterPromptRouter.ApplyBearerAuth(req, endpoint.BearerToken);

                onStatus?.Invoke(retryAttempt == 0
                    ? (usingOllamaEndpoint ? "Fallback /api/chat — waiting for first token..." : "Waiting for first token...")
                    : $"Engine loading — retrying ({retryAttempt})...");

                try
                {
                    resp = await http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
                }
                catch (OperationCanceledException) when (ct.IsCancellationRequested)
                {
                    return new DispatchAttempt(false, false, true,
                        new ClusterPromptStreamResult("", "", new ClusterPromptMetrics(null, null, 0, null, protocolLabel, baseUrl, "", triggeredSelfHeal), Canceled: true),
                        null);
                }
                catch (Exception ex)
                {
                    var diag = ClusterPromptDiagnostics.ParseOrClassify(null, null, ex, baseUrl, endpoint.IsRemote);
                    return new DispatchAttempt(false, TransportFailure: true, false,
                        new ClusterPromptStreamResult("", "", new ClusterPromptMetrics(null, null, 0, null, protocolLabel, baseUrl, "", triggeredSelfHeal), Error: diag),
                        diag);
                }

                if (resp.IsSuccessStatusCode)
                {
                    protocolLabel = usingOllamaEndpoint ? "NDJSON" : "SSE";
                    break;
                }

                int code = (int)resp.StatusCode;
                string errBody = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
                resp.Dispose();
                resp = null;

                // Dual-protocol fallback: OpenAI /v1/chat/completions -> Ollama /api/chat NDJSON
                if (!usingOllamaEndpoint && ShouldFallbackToOllamaNdjson(code, errBody))
                {
                    usingOllamaEndpoint = true;
                    protocolLabel = "NDJSON";
                    retryAttempt = 0;
                    continue;
                }

                if (IsRetryable503(code, errBody) && DateTime.UtcNow < retryDeadline)
                {
                    retryAttempt++;
                    if (retryDelayMs > 0)
                        await Task.Delay(retryDelayMs, ct).ConfigureAwait(false);
                    continue;
                }

                var httpDiag = ClusterPromptDiagnostics.ParseOrClassify(code, errBody, null, baseUrl, endpoint.IsRemote);
                return new DispatchAttempt(false, TransportFailure: false, false,
                    new ClusterPromptStreamResult("", "", new ClusterPromptMetrics(null, null, 0, null, protocolLabel, baseUrl, "", triggeredSelfHeal), Error: httpDiag),
                    httpDiag);
            }

            using (resp)
            {
                string backendNode = resp.Headers.TryGetValues("X-Oflo-Backend-Node", out var nodeVals)
                    ? (nodeVals.FirstOrDefault() ?? "")
                    : "";
                string mediaType = (resp.Content.Headers.ContentType?.MediaType ?? "").Trim().ToLowerInvariant();
                bool isNdjsonContent = usingOllamaEndpoint
                    || mediaType.Contains("ndjson", StringComparison.Ordinal)
                    || mediaType.Contains("jsonl", StringComparison.Ordinal);
                bool isBufferedJson = mediaType == "application/json" && !usingOllamaEndpoint;

                if (isBufferedJson)
                {
                    string jsonBody = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
                    return ParseBufferedJsonResponse(jsonBody, sw.Elapsed.TotalMilliseconds, baseUrl, backendNode, triggeredSelfHeal, endpoint.IsRemote, onToken);
                }

                return await ParseStreamResponseAsync(
                    resp,
                    sw,
                    isNdjsonContent,
                    baseUrl,
                    backendNode,
                    triggeredSelfHeal,
                    endpoint.IsRemote,
                    onToken,
                    ct).ConfigureAwait(false);
            }
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            return new DispatchAttempt(false, false, true,
                new ClusterPromptStreamResult("", "", new ClusterPromptMetrics(null, null, 0, null, protocolLabel, baseUrl, "", triggeredSelfHeal), Canceled: true),
                null);
        }
        catch (OfloPromptException pex)
        {
            return new DispatchAttempt(false, false, false,
                new ClusterPromptStreamResult("", "", new ClusterPromptMetrics(null, null, 0, null, protocolLabel, baseUrl, "", triggeredSelfHeal), Error: pex.Diagnostic),
                pex.Diagnostic);
        }
        catch (Exception ex)
        {
            var diag = ClusterPromptDiagnostics.ParseOrClassify(null, null, ex, baseUrl, endpoint.IsRemote);
            return new DispatchAttempt(false, TransportFailure: false, false,
                new ClusterPromptStreamResult("", "", new ClusterPromptMetrics(null, null, 0, null, protocolLabel, baseUrl, "", triggeredSelfHeal), Error: diag),
                diag);
        }
    }

    private static DispatchAttempt ParseBufferedJsonResponse(
        string jsonBody,
        double totalElapsedMs,
        string baseUrl,
        string backendNode,
        bool triggeredSelfHeal,
        bool isRemote,
        Action<string, ClusterPromptMetrics>? onToken)
    {
        using var doc = JsonDocument.Parse(jsonBody.TrimStart('\uFEFF'));
        var root = doc.RootElement;
        if (root.TryGetProperty("error", out var errEl) && errEl.ValueKind != JsonValueKind.Null)
        {
            var diag = ClusterPromptDiagnostics.ParseOrClassify(500, jsonBody, null, baseUrl, isRemote);
            return new DispatchAttempt(false, false, false,
                new ClusterPromptStreamResult("", "", new ClusterPromptMetrics(null, null, 0, null, "JSON", baseUrl, backendNode, triggeredSelfHeal), Error: diag),
                diag);
        }

        string answer = "";
        string thinking = "";
        int? completionTokens = null;
        int? promptTokens = null;
        double? predTps = null;
        int? predN = null;
        double? predMs = null;
        int? ollamaEvalCount = null;
        long? ollamaEvalDurNs = null;
        double? ttftMs = null;

        ExtractOpenAiStats(root, ref completionTokens, ref promptTokens, ref predTps, ref predN, ref predMs, ref ttftMs);
        ExtractOllamaStats(root, ref ollamaEvalCount, ref ollamaEvalDurNs, ref promptTokens, ref ttftMs);

        if (root.TryGetProperty("choices", out var choices) && choices.ValueKind == JsonValueKind.Array && choices.GetArrayLength() > 0)
        {
            var msg = choices[0].TryGetProperty("message", out var mEl) ? mEl : default;
            if (msg.ValueKind == JsonValueKind.Object)
            {
                if (msg.TryGetProperty("content", out var ctEl) && ctEl.ValueKind == JsonValueKind.String)
                    answer = ctEl.GetString() ?? "";
                if (msg.TryGetProperty("reasoning_content", out var rcEl) && rcEl.ValueKind == JsonValueKind.String)
                    thinking = rcEl.GetString() ?? "";
            }
        }
        else if (root.TryGetProperty("message", out var oMsg) && oMsg.ValueKind == JsonValueKind.Object)
        {
            if (oMsg.TryGetProperty("content", out var ctEl) && ctEl.ValueKind == JsonValueKind.String)
                answer = ctEl.GetString() ?? "";
            if (oMsg.TryGetProperty("thinking", out var thEl) && thEl.ValueKind == JsonValueKind.String)
                thinking = thEl.GetString() ?? "";
        }
        else if (root.TryGetProperty("response", out var rEl) && rEl.ValueKind == JsonValueKind.String)
        {
            answer = rEl.GetString() ?? "";
        }

        string display = !string.IsNullOrEmpty(answer) ? answer : thinking;
        int estTokens = !string.IsNullOrEmpty(display) ? Math.Max(1, display.Length / 4) : 0;
        ttftMs ??= totalElapsedMs;

        var metrics = ComputeMetrics(
            ttftMs, totalElapsedMs, totalElapsedMs, estTokens,
            completionTokens, promptTokens, predTps, predN, predMs,
            ollamaEvalCount, ollamaEvalDurNs,
            "JSON", baseUrl, backendNode, triggeredSelfHeal);

        if (!string.IsNullOrEmpty(display))
            onToken?.Invoke(display, metrics);

        return new DispatchAttempt(true, false, false,
            new ClusterPromptStreamResult(answer, thinking, metrics),
            null);
    }

    private static async Task<DispatchAttempt> ParseStreamResponseAsync(
        HttpResponseMessage resp,
        Stopwatch sw,
        bool expectNdjson,
        string baseUrl,
        string backendNode,
        bool triggeredSelfHeal,
        bool isRemote,
        Action<string, ClusterPromptMetrics>? onToken,
        CancellationToken ct)
    {
        double? ttftMs = null;
        double? lastTokenMs = null;
        int streamedChunks = 0;
        int? completionTokens = null;
        int? promptTokens = null;
        double? predTps = null;
        int? predN = null;
        double? predMs = null;
        int? ollamaEvalCount = null;
        long? ollamaEvalDurNs = null;
        double? serverPromptMs = null;
        string protocolLabel = expectNdjson ? "NDJSON" : "SSE";

        var answerBuf = new StringBuilder();
        var thinkingBuf = new StringBuilder();

        await using var stream = await resp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        using var reader = new StreamReader(stream, Encoding.UTF8);

        string? line;
        while ((line = await reader.ReadLineAsync().WaitAsync(ct).ConfigureAwait(false)) != null)
        {
            ct.ThrowIfCancellationRequested();
            string trimmed = line.Trim();
            if (string.IsNullOrEmpty(trimmed) || trimmed.StartsWith(":", StringComparison.Ordinal))
                continue;

            string jsonLine;
            bool isSseLine = trimmed.StartsWith("data:", StringComparison.Ordinal);
            if (isSseLine)
            {
                protocolLabel = "SSE";
                jsonLine = trimmed[5..].Trim();
                if (string.IsNullOrEmpty(jsonLine) || jsonLine == "[DONE]")
                    break;
            }
            else if (trimmed.StartsWith("{", StringComparison.Ordinal))
            {
                // Auto-detect NDJSON even if server sent text/plain or omitted application/x-ndjson
                protocolLabel = "NDJSON";
                jsonLine = trimmed;
            }
            else
            {
                continue;
            }

            JsonDocument? doc = null;
            try
            {
                doc = JsonDocument.Parse(jsonLine);
            }
            catch
            {
                continue;
            }

            using (doc)
            {
                var root = doc.RootElement;
                if (root.ValueKind != JsonValueKind.Object) continue;

                // Structured error inside SSE or NDJSON frame
                if (root.TryGetProperty("error", out var errEl) && errEl.ValueKind != JsonValueKind.Null)
                {
                    var errDiag = ClusterPromptDiagnostics.ParseOrClassify(500, jsonLine, null, baseUrl, isRemote);
                    var errMetrics = ComputeMetrics(
                        ttftMs, lastTokenMs, sw.Elapsed.TotalMilliseconds, streamedChunks,
                        completionTokens, promptTokens, predTps, predN, predMs,
                        ollamaEvalCount, ollamaEvalDurNs,
                        protocolLabel, baseUrl, backendNode, triggeredSelfHeal);
                    return new DispatchAttempt(false, false, false,
                        new ClusterPromptStreamResult(answerBuf.ToString(), thinkingBuf.ToString(), errMetrics, Error: errDiag),
                        errDiag);
                }

                // Always parse usage/timings BEFORE checking choices (OpenAI trailing usage chunk has choices: [])
                ExtractOpenAiStats(root, ref completionTokens, ref promptTokens, ref predTps, ref predN, ref predMs, ref serverPromptMs);
                ExtractOllamaStats(root, ref ollamaEvalCount, ref ollamaEvalDurNs, ref promptTokens, ref serverPromptMs);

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
                else
                {
                    // Ollama NDJSON /api/chat or /api/generate shape
                    if (root.TryGetProperty("message", out var oMsg) && oMsg.ValueKind == JsonValueKind.Object)
                    {
                        if (oMsg.TryGetProperty("content", out var ctEl) && ctEl.ValueKind == JsonValueKind.String)
                            ansPiece = ctEl.GetString() ?? "";
                        if (oMsg.TryGetProperty("thinking", out var thEl) && thEl.ValueKind == JsonValueKind.String)
                            thinkPiece = thEl.GetString() ?? "";
                    }
                    else if (root.TryGetProperty("response", out var respEl) && respEl.ValueKind == JsonValueKind.String)
                    {
                        ansPiece = respEl.GetString() ?? "";
                    }
                }

                if (!string.IsNullOrEmpty(thinkPiece)) thinkingBuf.Append(thinkPiece);
                if (!string.IsNullOrEmpty(ansPiece)) answerBuf.Append(ansPiece);

                string displayPiece = !string.IsNullOrEmpty(ansPiece) ? ansPiece : thinkPiece;
                if (!string.IsNullOrEmpty(displayPiece))
                {
                    double nowMs = sw.Elapsed.TotalMilliseconds;
                    ttftMs ??= nowMs;
                    lastTokenMs = nowMs;
                    streamedChunks++;

                    var liveMetrics = ComputeMetrics(
                        ttftMs, lastTokenMs, nowMs, streamedChunks,
                        completionTokens, promptTokens, predTps, predN, predMs,
                        ollamaEvalCount, ollamaEvalDurNs,
                        protocolLabel, baseUrl, backendNode, triggeredSelfHeal);
                    onToken?.Invoke(displayPiece, liveMetrics);
                }

                if (!isSseLine
                    && root.TryGetProperty("done", out var doneEl)
                    && doneEl.ValueKind == JsonValueKind.True)
                {
                    break;
                }
            }
        }

        double finalElapsedMs = sw.Elapsed.TotalMilliseconds;
        var finalMetrics = ComputeMetrics(
            ttftMs ?? serverPromptMs,
            lastTokenMs,
            finalElapsedMs,
            streamedChunks,
            completionTokens,
            promptTokens,
            predTps,
            predN,
            predMs,
            ollamaEvalCount,
            ollamaEvalDurNs,
            protocolLabel,
            baseUrl,
            backendNode,
            triggeredSelfHeal);

        return new DispatchAttempt(true, false, false,
            new ClusterPromptStreamResult(answerBuf.ToString(), thinkingBuf.ToString(), finalMetrics),
            null);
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

    private static void ExtractOllamaStats(
        JsonElement root,
        ref int? evalCount,
        ref long? evalDurationNs,
        ref int? promptTokens,
        ref double? promptMs)
    {
        if (root.TryGetProperty("eval_count", out var ecEl) && ecEl.TryGetInt32(out int ec) && ec > 0)
            evalCount = ec;
        if (root.TryGetProperty("eval_duration", out var edEl) && edEl.TryGetInt64(out long ed) && ed > 0)
            evalDurationNs = ed;
        if (root.TryGetProperty("prompt_eval_count", out var pcEl) && pcEl.TryGetInt32(out int pc) && pc > 0)
            promptTokens = pc;
        if (root.TryGetProperty("prompt_eval_duration", out var pdEl) && pdEl.TryGetInt64(out long pd) && pd > 0)
            promptMs = pd / 1_000_000.0;
    }
}

public partial class QuickTestSettingsPanel : UserControl
{
    private static readonly HttpClient SharedHttp = ClusterPromptStreamingClient.CreateStreamingHttpClient();

    private OfloConfigStore? _configStore;
    private CancellationTokenSource? _activeCts;
    private CancellationTokenSource? _probeCts;
    private long _probeSeq;
    private long _activeRequestId;
    private readonly List<Dictionary<string, string>> _history = new();
    private string _sessionPrefixHash = NewSessionHash();
    private ClusterPromptEndpoint _resolvedEndpoint = ClusterPromptRouter.ResolveEndpoint(null);
    private string _lastAutoModel = "";
    private string _historyModel = "";
    private bool _suppressPickerSync;

    private static string NewSessionHash() => Guid.NewGuid().ToString("N")[..16];

    public QuickTestSettingsPanel()
    {
        InitializeComponent();
        Unloaded += (_, _) => CancelActive();
    }

    public void Configure(OfloConfigStore? configStore)
    {
        if (_configStore != null)
            _configStore.ConfigChanged -= OnConfigChanged;
        _configStore = configStore;
        if (_configStore != null)
            _configStore.ConfigChanged += OnConfigChanged;
    }

    private void OnConfigChanged(OfloConfig cfg)
    {
        _ = Dispatcher.BeginInvoke(RefreshView);
    }

    public void CancelActive()
    {
        Interlocked.Increment(ref _activeRequestId);
        try { _activeCts?.Cancel(); } catch { }
        try { _probeCts?.Cancel(); } catch { }
    }

    public void RefreshView()
    {
        ResolveTargetFromConfig();
        _ = ProbeEndpointAsync();
    }

    private void ResolveTargetFromConfig()
    {
        var store = _configStore ?? App.Instance?.OfloConfigStore;
        var cfg = store?.Load();
        _resolvedEndpoint = ClusterPromptRouter.ResolveLiveEndpoint(store);

        bool canSend = _activeCts == null && _resolvedEndpoint.CanSendPrompts;
        SetSendControlsEnabled(canSend);

        if (_resolvedEndpoint.BlockDiagnostic != null)
        {
            TargetEndpointText.Text = $"{_resolvedEndpoint.RoleLabel} · {_resolvedEndpoint.BlockDiagnostic.Summary}";
            MetricsBadgeText.Text = _resolvedEndpoint.IsUnpaired ? "Unpaired" : "Blocked";
            ShowDiagnostic(_resolvedEndpoint.BlockDiagnostic, showSelfHeal: false);
            return;
        }

        HideDiagnostic();
        string cfgModel = cfg?.ActiveModel.Tag?.Trim() ?? "";
        if (!string.IsNullOrWhiteSpace(cfgModel))
            ApplyAutoSelectedModel(cfgModel);
    }

    private void ApplyAutoSelectedModel(string modelTag)
    {
        string clean = (modelTag ?? "").Trim();
        if (string.IsNullOrEmpty(clean)) return;
        if (string.IsNullOrWhiteSpace(ModelTagBox.Text)
            || string.Equals(ModelTagBox.Text.Trim(), _lastAutoModel, StringComparison.OrdinalIgnoreCase))
        {
            ModelTagBox.Text = clean;
            _lastAutoModel = clean;
            SyncPickerSelectionToTag(clean);
        }
    }

    private void PopulateModelPicker(IReadOnlyList<string> models, string preferredActive)
    {
        if (ModelPickerCombo == null) return;
        _suppressPickerSync = true;
        try
        {
            ModelPickerCombo.Items.Clear();
            foreach (var m in models)
                ModelPickerCombo.Items.Add(m);

            string currentText = (ModelTagBox?.Text ?? "").Trim();
            string target = !string.IsNullOrEmpty(currentText)
                && !string.Equals(currentText, _lastAutoModel, StringComparison.OrdinalIgnoreCase)
                ? currentText
                : (!string.IsNullOrWhiteSpace(preferredActive) ? preferredActive : (models.Count > 0 ? models[0] : currentText));

            if (!string.IsNullOrWhiteSpace(target))
            {
                int idx = -1;
                for (int i = 0; i < ModelPickerCombo.Items.Count; i++)
                {
                    if (string.Equals(ModelPickerCombo.Items[i]?.ToString(), target, StringComparison.OrdinalIgnoreCase))
                    {
                        idx = i;
                        break;
                    }
                }
                if (idx >= 0)
                    ModelPickerCombo.SelectedIndex = idx;
                else if (ModelPickerCombo.Items.Count > 0)
                    ModelPickerCombo.SelectedIndex = 0;

                if (ModelTagBox != null
                    && (string.IsNullOrWhiteSpace(ModelTagBox.Text)
                        || string.Equals(ModelTagBox.Text.Trim(), _lastAutoModel, StringComparison.OrdinalIgnoreCase)))
                {
                    ModelTagBox.Text = target;
                    _lastAutoModel = target;
                }
            }
        }
        finally
        {
            _suppressPickerSync = false;
        }
    }

    private void SyncPickerSelectionToTag(string tag)
    {
        if (ModelPickerCombo == null || string.IsNullOrWhiteSpace(tag)) return;
        _suppressPickerSync = true;
        try
        {
            for (int i = 0; i < ModelPickerCombo.Items.Count; i++)
            {
                if (string.Equals(ModelPickerCombo.Items[i]?.ToString(), tag, StringComparison.OrdinalIgnoreCase))
                {
                    ModelPickerCombo.SelectedIndex = i;
                    return;
                }
            }
        }
        finally
        {
            _suppressPickerSync = false;
        }
    }

    private void ModelPickerCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_suppressPickerSync) return;
        if (ModelPickerCombo?.SelectedItem is string selected && !string.IsNullOrWhiteSpace(selected))
        {
            ModelTagBox.Text = selected;
            _lastAutoModel = selected;
        }
    }

    private void ShowDiagnostic(OfloPromptDiagnostic diag, bool showSelfHeal)
    {
        if (DiagnosticBanner != null && DiagnosticBannerText != null)
        {
            DiagnosticBannerText.Text = diag.FormatSingleLine();
            DiagnosticBanner.Visibility = Visibility.Visible;
        }
        if (DiagnosticSelfHealBtn != null)
            DiagnosticSelfHealBtn.Visibility = showSelfHeal ? Visibility.Visible : Visibility.Collapsed;
        if (SelfHealBtn != null)
            SelfHealBtn.Visibility = showSelfHeal ? Visibility.Visible : Visibility.Collapsed;
    }

    private void HideDiagnostic()
    {
        if (DiagnosticBanner != null)
            DiagnosticBanner.Visibility = Visibility.Collapsed;
        if (SelfHealBtn != null)
            SelfHealBtn.Visibility = Visibility.Collapsed;
    }

    private void SetSendControlsEnabled(bool enabled)
    {
        if (SendBtn != null) SendBtn.IsEnabled = enabled;
        if (PresetPingBtn != null) PresetPingBtn.IsEnabled = enabled;
        if (PresetCodeBtn != null) PresetCodeBtn.IsEnabled = enabled;
        if (PresetMathBtn != null) PresetMathBtn.IsEnabled = enabled;
    }

    private async Task ProbeEndpointAsync()
    {
        if (!IsInitialized || !_resolvedEndpoint.CanSendPrompts) return;
        long seq = Interlocked.Increment(ref _probeSeq);
        try { _probeCts?.Cancel(); } catch { }
        try { _probeCts?.Dispose(); } catch { }
        var cts = new CancellationTokenSource(TimeSpan.FromSeconds(5));
        _probeCts = cts;

        var endpoint = _resolvedEndpoint;
        var store = _configStore ?? App.Instance?.OfloConfigStore;
        var cfg = store?.Load();
        TargetEndpointText.Text = $"Probing {endpoint.RoleLabel} ({endpoint.PrimaryInferenceUrl})...";

        Func<IReadOnlyList<string>>? localCatalogProvider = !endpoint.IsRemote && store != null
            ? () => new OllamaCatalogService(store).ScanInstalledModels().Select(m => m.Tag).ToList()
            : null;

        ClusterModelProbeResult probe;
        try
        {
            probe = await ClusterModelCatalogReconciler.ProbeEndpointAndCatalogAsync(
                endpoint, cfg, SharedHttp, localCatalogProvider, cts.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            return;
        }

        if (seq != Interlocked.Read(ref _probeSeq) || cts.IsCancellationRequested) return;

        await Dispatcher.InvokeAsync(() =>
        {
            if (seq != Interlocked.Read(ref _probeSeq)) return;

            PopulateModelPicker(probe.Models, probe.ActiveModel);

            string poolSuffix = !string.IsNullOrWhiteSpace(probe.PoolMode) ? $" · {probe.PoolMode}" : "";
            string countSuffix = probe.Models.Count > 0 ? $" · {probe.Models.Count} {(probe.Models.Count == 1 ? "model" : "models")}" : "";
            if (probe.TrainingLocked)
            {
                TargetEndpointText.Text = $"{endpoint.RoleLabel} ({probe.ResolvedBaseUrl}) · Paused (LoRA training active)";
                if (probe.Diagnostic != null) ShowDiagnostic(probe.Diagnostic, showSelfHeal: false);
            }
            else if (probe.RpcReconfiguring)
            {
                TargetEndpointText.Text = $"{endpoint.RoleLabel} ({probe.ResolvedBaseUrl}) · Engine loading / RPC reconfiguring...";
                HideDiagnostic();
            }
            else if (probe.EngineHealthy)
            {
                TargetEndpointText.Text = !string.IsNullOrWhiteSpace(probe.ActiveModel)
                    ? $"Connected ({endpoint.RoleLabel}) · {probe.ResolvedBaseUrl} · {probe.ActiveModel}{poolSuffix}{countSuffix}"
                    : $"Connected ({endpoint.RoleLabel}) · {probe.ResolvedBaseUrl} · Ready{poolSuffix}{countSuffix}";
                if (probe.Diagnostic != null)
                    ShowDiagnostic(probe.Diagnostic, showSelfHeal: false);
                else
                    HideDiagnostic();
            }
            else if (probe.RouterReachable)
            {
                TargetEndpointText.Text = $"{endpoint.RoleLabel} ({probe.ResolvedBaseUrl}) · Engine starting or offline ({(string.IsNullOrWhiteSpace(probe.ActiveModel) ? "no model" : probe.ActiveModel)})";
                if (probe.Diagnostic != null) ShowDiagnostic(probe.Diagnostic, showSelfHeal: true);
            }
            else
            {
                TargetEndpointText.Text = $"{endpoint.RoleLabel} ({probe.ResolvedBaseUrl}) · Inference endpoint unreachable";
                if (probe.Diagnostic != null) ShowDiagnostic(probe.Diagnostic, showSelfHeal: true);
            }
        });
    }

    private void ProbeBtn_Click(object sender, RoutedEventArgs e) => RefreshView();

    private async void SelfHealBtn_Click(object sender, RoutedEventArgs e)
    {
        ResolveTargetFromConfig();
        if (!_resolvedEndpoint.CanSendPrompts) return;

        if (SelfHealBtn != null) SelfHealBtn.IsEnabled = false;
        if (DiagnosticSelfHealBtn != null) DiagnosticSelfHealBtn.IsEnabled = false;
        MetricsBadgeText.Text = "Self-healing...";
        TargetEndpointText.Text = $"Triggering self-heal on {_resolvedEndpoint.MonitorBaseUrl}/oflo/engine/ensure...";

        try
        {
            var (ok, msg) = await ClusterPromptStreamingClient.TrySelfHealEndpointAsync(_resolvedEndpoint, SharedHttp, CancellationToken.None);
            MetricsBadgeText.Text = ok ? "Self-healed" : "Heal failed";
            if (!ok)
            {
                ShowDiagnostic(
                    new OfloPromptDiagnostic(
                        "OFLO_ERR_ENGINE_UNAVAILABLE",
                        $"Self-heal request failed: {msg}",
                        "Verify Oflo monitor (:11435) is running and paired bearer token is valid.",
                        Retryable: true),
                    showSelfHeal: true);
            }
            await ProbeEndpointAsync();
        }
        finally
        {
            if (SelfHealBtn != null) SelfHealBtn.IsEnabled = true;
            if (DiagnosticSelfHealBtn != null) DiagnosticSelfHealBtn.IsEnabled = true;
        }
    }

    private void ClearBtn_Click(object sender, RoutedEventArgs e)
    {
        Interlocked.Increment(ref _activeRequestId);
        try { _activeCts?.Cancel(); } catch { }
        _history.Clear();
        _sessionPrefixHash = NewSessionHash();
        TranscriptBox.Text = "";
        MetricsBadgeText.Text = "Cleared";
    }

    private void PresetPing_Click(object sender, RoutedEventArgs e) => _ = SendPromptAsync("Reply with OK and your model name in one short sentence.", 64, clearComposer: false);
    private void PresetCode_Click(object sender, RoutedEventArgs e) => _ = SendPromptAsync("Write a concise Python FizzBuzz function for 1..20.", 256, clearComposer: false);
    private void PresetMath_Click(object sender, RoutedEventArgs e) => _ = SendPromptAsync("What is 37 * 43? Show one short line of work.", 128, clearComposer: false);

    private void PromptBox_KeyDown(object sender, KeyEventArgs e)
    {
        if (e.Key == Key.Enter && (Keyboard.Modifiers & ModifierKeys.Shift) == 0)
        {
            e.Handled = true;
            if (_activeCts == null && _resolvedEndpoint.CanSendPrompts)
                _ = SendPromptAsync(PromptBox.Text, 1024, clearComposer: true);
        }
    }

    private void SendBtn_Click(object sender, RoutedEventArgs e) => _ = SendPromptAsync(PromptBox.Text, 1024, clearComposer: true);
    private void StopBtn_Click(object sender, RoutedEventArgs e) => _activeCts?.Cancel();

    private async Task SendPromptAsync(string rawPrompt, int maxTokens, bool clearComposer = true)
    {
        string prompt = (rawPrompt ?? "").Trim();
        if (string.IsNullOrEmpty(prompt) || _activeCts != null) return;

        ResolveTargetFromConfig();
        if (!_resolvedEndpoint.CanSendPrompts) return;

        string model = string.IsNullOrWhiteSpace(ModelTagBox.Text)
            ? (ModelPickerCombo?.SelectedItem?.ToString() ?? "default")
            : ModelTagBox.Text.Trim();
        if (!string.IsNullOrEmpty(_historyModel) && !string.Equals(_historyModel, model, StringComparison.OrdinalIgnoreCase))
        {
            _history.Clear();
            _sessionPrefixHash = NewSessionHash();
        }
        _historyModel = model;

        if (clearComposer) PromptBox.Text = "";
        var userTurn = new Dictionary<string, string> { ["role"] = "user", ["content"] = prompt };
        _history.Add(userTurn);
        while (_history.Count > 16)
            _history.RemoveAt(0);

        var sb = new StringBuilder(TranscriptBox.Text.StartsWith("Send a prompt", StringComparison.Ordinal) ? "" : TranscriptBox.Text);
        if (sb.Length > 0) sb.AppendLine().AppendLine();
        sb.AppendLine($"YOU: {prompt}").Append("MODEL: ");
        TranscriptBox.Text = sb.ToString();
        TranscriptBox.ScrollToEnd();

        long reqId = Interlocked.Increment(ref _activeRequestId);
        SetSendControlsEnabled(false);
        StopBtn.Visibility = Visibility.Visible;
        MetricsBadgeText.Text = "Connecting...";
        HideDiagnostic();

        var cts = new CancellationTokenSource(TimeSpan.FromMinutes(10));
        _activeCts = cts;

        var pendingUiText = new StringBuilder();
        var uiSw = Stopwatch.StartNew();
        long lastUiFlushMs = 0;
        bool flushedFirstToken = false;
        ClusterPromptMetrics? latestMetrics = null;
        var endpoint = _resolvedEndpoint;
        string prefixHash = _sessionPrefixHash;
        var historySnapshot = new List<Dictionary<string, string>>(_history);

        void FlushBufferedUi(bool force, ClusterPromptMetrics? metrics)
        {
            string deltaText;
            lock (pendingUiText)
            {
                if (!force && pendingUiText.Length == 0) return;
                deltaText = pendingUiText.ToString();
                pendingUiText.Clear();
            }
            var priority = !flushedFirstToken
                ? System.Windows.Threading.DispatcherPriority.Render
                : System.Windows.Threading.DispatcherPriority.Background;
            flushedFirstToken = true;
            _ = Dispatcher.BeginInvoke(new Action(() =>
            {
                if (reqId != Interlocked.Read(ref _activeRequestId)) return;
                if (!string.IsNullOrEmpty(deltaText))
                {
                    TranscriptBox.AppendText(deltaText);
                    TranscriptBox.ScrollToEnd();
                }
                if (metrics != null)
                    MetricsBadgeText.Text = metrics.FormatBadge();
            }), priority);
        }

        try
        {
            var result = await ClusterPromptStreamingClient.StreamChatAsync(
                endpoint: endpoint,
                model: model,
                messages: historySnapshot,
                maxTokens: maxTokens,
                prefixHash: prefixHash,
                http: SharedHttp,
                onToken: (piece, m) =>
                {
                    latestMetrics = m;
                    lock (pendingUiText) pendingUiText.Append(piece);
                    long nowMs = uiSw.ElapsedMilliseconds;
                    if (!flushedFirstToken || nowMs - lastUiFlushMs >= 33)
                    {
                        lastUiFlushMs = nowMs;
                        FlushBufferedUi(false, m);
                    }
                },
                onStatus: status =>
                {
                    _ = Dispatcher.BeginInvoke(new Action(() =>
                    {
                        if (reqId == Interlocked.Read(ref _activeRequestId))
                            MetricsBadgeText.Text = status;
                    }));
                },
                ct: cts.Token).ConfigureAwait(false);

            FlushBufferedUi(true, result.Metrics);

            await Dispatcher.InvokeAsync(() =>
            {
                if (reqId != Interlocked.Read(ref _activeRequestId)) return;

                if (result.Canceled)
                {
                    if (string.IsNullOrEmpty(result.AnswerText)
                        && string.IsNullOrEmpty(result.ThinkingText)
                        && _history.Count > 0
                        && ReferenceEquals(_history[^1], userTurn))
                    {
                        _history.RemoveAt(_history.Count - 1);
                    }
                    TranscriptBox.AppendText(" [stopped]");
                    MetricsBadgeText.Text = "Stopped";
                    return;
                }

                if (result.Error != null)
                {
                    if (_history.Count > 0 && ReferenceEquals(_history[^1], userTurn))
                        _history.RemoveAt(_history.Count - 1);
                    TranscriptBox.AppendText($"\n{result.Error.FormatTranscriptBlock()}");
                    TranscriptBox.ScrollToEnd();
                    MetricsBadgeText.Text = result.Error.ErrorCode;
                    ShowDiagnostic(result.Error, showSelfHeal: result.Error.Retryable);
                    return;
                }

                string finalAssistant = !string.IsNullOrEmpty(result.AnswerText)
                    ? result.AnswerText
                    : result.ThinkingText;
                _history.Add(new Dictionary<string, string> { ["role"] = "assistant", ["content"] = finalAssistant });
                MetricsBadgeText.Text = result.Metrics.FormatBadge();
                if (!string.IsNullOrWhiteSpace(result.Metrics.EndpointUsed))
                {
                    string healTag = result.Metrics.TriggeredSelfHeal ? " · Self-Healed" : "";
                    TargetEndpointText.Text = $"Connected ({endpoint.RoleLabel}) · {result.Metrics.EndpointUsed} · {model} ({result.Metrics.ProtocolUsed}{healTag})";
                }
            });
        }
        catch (OperationCanceledException)
        {
            await Dispatcher.InvokeAsync(() =>
            {
                if (reqId != Interlocked.Read(ref _activeRequestId)) return;
                if (_history.Count > 0 && ReferenceEquals(_history[^1], userTurn))
                    _history.RemoveAt(_history.Count - 1);
                TranscriptBox.AppendText(" [stopped]");
                MetricsBadgeText.Text = "Stopped";
            });
        }
        catch (Exception ex)
        {
            var diag = ClusterPromptDiagnostics.ParseOrClassify(null, null, ex, endpoint.PrimaryInferenceUrl, endpoint.IsRemote);
            await Dispatcher.InvokeAsync(() =>
            {
                if (reqId != Interlocked.Read(ref _activeRequestId)) return;
                if (_history.Count > 0 && ReferenceEquals(_history[^1], userTurn))
                    _history.RemoveAt(_history.Count - 1);
                TranscriptBox.AppendText($"\n{diag.FormatTranscriptBlock()}");
                TranscriptBox.ScrollToEnd();
                MetricsBadgeText.Text = diag.ErrorCode;
                ShowDiagnostic(diag, showSelfHeal: diag.Retryable);
            });
        }
        finally
        {
            await Dispatcher.InvokeAsync(() =>
            {
                if (ReferenceEquals(_activeCts, cts))
                    _activeCts = null;
                cts.Dispose();
                SetSendControlsEnabled(_resolvedEndpoint.CanSendPrompts);
                StopBtn.Visibility = Visibility.Collapsed;
            });
        }
    }
}
