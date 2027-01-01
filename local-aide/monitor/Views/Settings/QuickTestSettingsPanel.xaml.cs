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
    bool TriggeredSelfHeal,
    bool MetricsMeasured = true)
{
    public string FormatBadge()
    {
        if (!MetricsMeasured)
        {
            if (TtftMs.HasValue && double.IsFinite(TtftMs.Value))
                return string.Create(CultureInfo.InvariantCulture, $"TTFT {Math.Max(0, TtftMs.Value):0} ms · —");
            return "—";
        }
        var parts = new List<string>(4);
        if (TtftMs.HasValue && double.IsFinite(TtftMs.Value))
            parts.Add(string.Create(CultureInfo.InvariantCulture, $"TTFT {Math.Max(0, TtftMs.Value):0} ms"));
        if (DecodeTokPerSec.HasValue && double.IsFinite(DecodeTokPerSec.Value) && DecodeTokPerSec.Value > 0.05)
            parts.Add(string.Create(CultureInfo.InvariantCulture, $"{DecodeTokPerSec.Value:0.0} tok/s"));
        if (OutputTokens > 0)
            parts.Add(string.Create(CultureInfo.InvariantCulture, $"{OutputTokens} tok"));
        if (!string.IsNullOrWhiteSpace(ProtocolUsed))
            parts.Add(ProtocolUsed);
        return parts.Count > 0 ? string.Join(" · ", parts) : "—";
    }

    public static ClusterPromptMetrics FromExecutionMetrics(PromptExecutionMetrics m) =>
        new(
            TtftMs: m.TtftMs,
            DecodeTokPerSec: m.MetricsMeasured ? m.DecodeTokPerSec : null,
            OutputTokens: m.MetricsMeasured ? (m.OutputTokens ?? 0) : 0,
            PromptTokens: m.PromptTokens,
            ProtocolUsed: m.ProtocolUsed,
            EndpointUsed: m.EndpointUsed,
            BackendNode: m.BackendNode,
            TriggeredSelfHeal: m.TriggeredSelfHeal,
            MetricsMeasured: m.MetricsMeasured);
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
    OfloPromptDiagnostic? Diagnostic = null,
    IReadOnlyList<UnifiedModelEntry>? UnifiedModels = null);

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
        int localControlPort = ResolveLocalControlPlanePort(effectiveCfg);
        return new ClusterPromptEndpoint(
            TargetMode: EngineTargetMode.LocalEngine,
            RoleLabel: localRoleLabel,
            IsRemote: false,
            IsUnpaired: false,
            PrimaryInferenceUrl: $"http://127.0.0.1:{localRouterPort}",
            FallbackInferenceUrls: localFallbacks,
            MonitorBaseUrl: $"http://127.0.0.1:{localControlPort}",
            TargetHost: "127.0.0.1",
            RouterPort: localRouterPort,
            MonitorPort: localControlPort,
            BearerToken: localBearer,
            BlockDiagnostic: null);
    }

    /// <summary>
    /// Local UI control-plane port: authoritative <c>oflo-mcp daemon :11438</c>, not WPF <c>:11435</c>.
    /// Standalone no longer requires LanStatsServer to list models, probe snapshots, or self-heal.
    /// </summary>
    public static int ResolveLocalControlPlanePort(OfloConfig? cfg)
    {
        return cfg?.Cluster?.CoordinatorPort is >= 1024 and <= 65535
            ? cfg.Cluster.CoordinatorPort
            : ClusterConfigDto.DefaultCoordinatorPort;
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
        CancellationToken ct = default,
        Func<IReadOnlyList<UnifiedModelEntry>>? localUnifiedProvider = null)
    {
        if (endpoint.BlockDiagnostic != null || endpoint.IsUnpaired || string.IsNullOrWhiteSpace(endpoint.PrimaryInferenceUrl))
        {
            IReadOnlyList<UnifiedModelEntry>? localUnified = !endpoint.IsRemote ? localUnifiedProvider?.Invoke() : null;
            var (_, fallbackModels) = ReconcileModels(
                cfg?.ActiveModel?.Tag, null, null, null, null,
                !endpoint.IsRemote
                    ? (localUnified?.Select(m => m.Tag) ?? localCatalogProvider?.Invoke())
                    : null);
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
                Diagnostic: endpoint.BlockDiagnostic,
                UnifiedModels: localUnified);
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

        // 1. Probe pure local /v1/health + /router/health + /router/status (zero Ollama /api/tags)
        foreach (string candidateBase in endpoint.AllInferenceBaseUrls)
        {
            var v1HealthTask = TryGetAsync($"{candidateBase}/v1/health", includeBearer: true);
            var healthTask = TryGetAsync($"{candidateBase}/router/health", includeBearer: true);
            var statusTask = TryGetAsync($"{candidateBase}/router/status", includeBearer: true);
            await Task.WhenAll(v1HealthTask, healthTask, statusTask).ConfigureAwait(false);

            var v1H = v1HealthTask.Result;
            var hRes = healthTask.Result;
            var sRes = statusTask.Result;

            var chosenHealth = (v1H.Status.HasValue && (int)v1H.Status.Value != 404 && (int)v1H.Status.Value != 405)
                ? v1H
                : hRes;

            if (chosenHealth.Status.HasValue)
            {
                routerReachable = true;
                resolvedBase = candidateBase;
                int hCode = (int)chosenHealth.Status.Value;
                if (hCode is >= 200 and < 300)
                {
                    engineHealthy = true;
                }
                else if (hCode == 404 || hCode == 405)
                {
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
                    lastErrBody = chosenHealth.Body;
                }
            }
            else if (chosenHealth.Ex != null)
            {
                lastTransportEx ??= chosenHealth.Ex;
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

        // 2. Parallel catalog discovery on resolved inference URL + control snapshot + monitor + local GGUF catalog (zero /api/tags)
        var v1ModelsTask = TryGetAsync($"{resolvedBase}/v1/models", includeBearer: true);
        string snapBase = LocalInferenceClient.ResolveControlPlaneEnsureBaseUrl(endpoint, cfg);
        bool monitorUsesCustomPort = Uri.TryCreate(endpoint.MonitorBaseUrl, UriKind.Absolute, out var monUri)
            && monUri.Port != LanStatsServer.DefaultPort;
        string effectiveSnapBase = (endpoint.IsRemote || monitorUsesCustomPort) && !string.IsNullOrWhiteSpace(endpoint.MonitorBaseUrl)
            ? endpoint.MonitorBaseUrl.TrimEnd('/')
            : snapBase;
        var controlSnapTask = !string.IsNullOrWhiteSpace(effectiveSnapBase)
            ? TryGetAsync($"{effectiveSnapBase}/oflo/control/snapshot", includeBearer: true)
            : Task.FromResult<(HttpStatusCode? Status, string? Body, Exception? Ex)>((null, null, null));
        var infoTask = !string.IsNullOrWhiteSpace(endpoint.MonitorBaseUrl)
            ? TryGetAsync($"{endpoint.MonitorBaseUrl}/oflo/info", includeBearer: true)
            : Task.FromResult<(HttpStatusCode? Status, string? Body, Exception? Ex)>((null, null, null));
        var syncedModelsTask = !string.IsNullOrWhiteSpace(endpoint.MonitorBaseUrl)
            ? TryGetAsync($"{endpoint.MonitorBaseUrl}/oflo/models", includeBearer: true)
            : Task.FromResult<(HttpStatusCode? Status, string? Body, Exception? Ex)>((null, null, null));
        var localUnifiedTask = (!endpoint.IsRemote && localUnifiedProvider != null)
            ? Task.Run(() =>
            {
                try { return localUnifiedProvider(); }
                catch { return Array.Empty<UnifiedModelEntry>(); }
            }, ct)
            : Task.FromResult<IReadOnlyList<UnifiedModelEntry>>(Array.Empty<UnifiedModelEntry>());
        var localCatalogTask = (!endpoint.IsRemote && localCatalogProvider != null)
            ? Task.Run(() =>
            {
                try { return localCatalogProvider(); }
                catch { return Array.Empty<string>(); }
            }, ct)
            : Task.FromResult<IReadOnlyList<string>>(Array.Empty<string>());

        await Task.WhenAll(v1ModelsTask, controlSnapTask, infoTask, syncedModelsTask, localUnifiedTask, localCatalogTask).ConfigureAwait(false);

        var v1Res = v1ModelsTask.Result;
        var snapRes = controlSnapTask.Result;
        var infoRes = infoTask.Result;
        var syncedRes = syncedModelsTask.Result;

        IReadOnlyList<string> v1Ids = v1Res.Status.HasValue && (int)v1Res.Status.Value is >= 200 and < 300
            ? ParseOpenAiModelIds(v1Res.Body)
            : Array.Empty<string>();

        ControlPlaneSnapshot? controlSnap = null;
        if (snapRes.Status.HasValue && (int)snapRes.Status.Value is >= 200 and < 300 && !string.IsNullOrWhiteSpace(snapRes.Body))
        {
            controlSnap = ControlPlaneSnapshot.ParseFlexibleJson(snapRes.Body);
            if (controlSnap != null)
            {
                if (string.IsNullOrWhiteSpace(routerModel) && !string.IsNullOrWhiteSpace(controlSnap.ActiveModelId))
                    routerModel = controlSnap.ActiveModelId.Trim();
                if (controlSnap.Readiness == InferenceReadiness.Ready)
                {
                    routerReachable = true;
                    engineHealthy = true;
                }
                else if (controlSnap.Readiness == InferenceReadiness.Loading)
                {
                    routerReachable = true;
                    rpcReconfiguring = true;
                }
            }
        }

        bool routerReportedExplicitUnhealthy = lastHttpErr is 502 or 503 or 500 or 401 or 403;
        if (v1Res.Status.HasValue && (int)v1Res.Status.Value is >= 200 and < 300)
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
        var unifiedByTag = new Dictionary<string, UnifiedModelEntry>(StringComparer.OrdinalIgnoreCase);

        void MergeUnified(IEnumerable<UnifiedModelEntry>? list)
        {
            if (list == null) return;
            foreach (var entry in list)
            {
                if (string.IsNullOrWhiteSpace(entry.Tag)) continue;
                unifiedByTag[entry.Tag] = entry;
                syncedList.Add(entry.Tag);
            }
        }

        MergeUnified(controlSnap?.Models);
        MergeUnified(localUnifiedTask.Result);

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
            apiTagModels: null,
            syncedCatalogModels: syncedList);

        var finalUnified = new List<UnifiedModelEntry>(reconciledModels.Count);
        foreach (string tag in reconciledModels)
        {
            if (unifiedByTag.TryGetValue(tag, out var existing))
            {
                finalUnified.Add(existing);
            }
            else
            {
                finalUnified.Add(new UnifiedModelEntry(
                    Id: tag, Tag: tag, DisplayName: tag, Family: "", Quant: "GGUF",
                    TotalBytes: 0, ParamBillions: 0, NativeContextLength: 32768,
                    ShardState: GgufShardState.CompleteSingle(0),
                    ModelClass: ModelExecutionClass.Unknown,
                    ShardPaths: Array.Empty<string>()));
            }
        }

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
            Diagnostic: diag,
            UnifiedModels: finalUnified);
    }
}

/// <summary>
/// Compatibility facade delegating strictly to pure local <see cref="LocalInferenceClient"/>
/// (<c>/v1/chat/completions</c> SSE only, zero Ollama <c>/api/chat</c> fallback, honest measured metrics,
/// micro-probe Self-Heal on both transport failure and HTTP 500).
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
        int? legacyEvalCount,
        long? legacyEvalDurationNs,
        string protocolUsed,
        string endpointUsed,
        string backendNode,
        bool triggeredSelfHeal)
    {
        var honest = LocalInferenceClient.ComputeHonestMetrics(
            ttftMs: ttftMs,
            lastTokenMs: lastTokenMs,
            totalElapsedMs: totalElapsedMs,
            usageCompletionTokens: serverCompletionTokens,
            usagePromptTokens: serverPromptTokens,
            timingsPredictedPerSecond: serverPredictedTps,
            timingsPredictedN: serverPredictedN,
            timingsPredictedMs: serverPredictedMs,
            protocolUsed: protocolUsed,
            endpointUsed: endpointUsed,
            backendNode: backendNode,
            triggeredSelfHeal: triggeredSelfHeal);
        return ClusterPromptMetrics.FromExecutionMetrics(honest);
    }

    public static Task<(bool Ok, string Message)> TrySelfHealEndpointAsync(
        ClusterPromptEndpoint endpoint,
        HttpClient http,
        CancellationToken ct = default)
        => LocalInferenceClient.TrySelfHealEndpointAsync(endpoint, http, ct);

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
        var res = await LocalInferenceClient.StreamChatAsync(
            endpoint: endpoint,
            model: model,
            messages: messages,
            maxTokens: maxTokens,
            prefixHash: prefixHash,
            http: http,
            onToken: onToken == null
                ? null
                : (piece, m) => onToken(piece, ClusterPromptMetrics.FromExecutionMetrics(m)),
            onStatus: onStatus,
            selfHealOverride: selfHealOverride,
            retryWindowSeconds: retryWindowSeconds,
            retryDelayMs: retryDelayMs,
            ct: ct).ConfigureAwait(false);

        return new ClusterPromptStreamResult(
            AnswerText: res.AnswerText,
            ThinkingText: res.ThinkingText,
            Metrics: ClusterPromptMetrics.FromExecutionMetrics(res.Metrics),
            Error: res.Error,
            Canceled: res.Canceled);
    }
}

public partial class QuickTestSettingsPanel : UserControl
{
    public QuickTestSettingsPanel()
    {
        InitializeComponent();
        Unloaded += (_, _) => CancelActive();
    }

    public void Configure(OfloConfigStore? configStore)
        => PromptControl?.Configure(configStore);

    public void CancelActive()
        => PromptControl?.CancelActive();

    public void RefreshView()
        => PromptControl?.RefreshView();
}
