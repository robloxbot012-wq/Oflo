using System;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Domain;

/// <summary>
/// Thin client and parameter normalizer delegating authoritative Strata 3-tier placement,
/// slot budgeting, and Roofline tok/s forecasting to Rust <c>oflo-core</c> (<c>/api/oflo/strata/plan</c>).
/// Replaces the deleted duplicate <c>VramSlotCalculator</c>.
/// </summary>
public static class StrataPlanClient
{
    private static readonly HttpClient SharedHttp = new() { Timeout = TimeSpan.FromSeconds(2) };
    private static readonly JsonSerializerOptions JsonOpts = new() { PropertyNameCaseInsensitive = true };

    public static string NormalizeStrataMode(string? raw) =>
        (raw ?? "").Trim().ToLowerInvariant() is "off" or "disabled" or "false" or "0" or "none"
            ? "off"
            : "auto";

    public static string NormalizeKvCacheMode(string? raw) => (raw ?? "").Trim().ToLowerInvariant() switch
    {
        "" or "auto" => "auto",
        "f16" or "fp16" or "bf16" => "f16",
        "q4_0" or "q4_1" => "q4_0",
        "q8_0" => "q8_0",
        _ => "q8_0"
    };

    public static string ResolveConcreteKvFallback(string? resolvedKv, string? requestedKv)
    {
        string first = (resolvedKv ?? "").Trim().ToLowerInvariant();
        if (first is "f16" or "fp16" or "bf16") return "f16";
        if (first is "q4_0" or "q4_1") return "q4_0";
        if (first == "q8_0") return "q8_0";

        string second = (requestedKv ?? "").Trim().ToLowerInvariant();
        if (second is "f16" or "fp16" or "bf16") return "f16";
        if (second is "q4_0" or "q4_1") return "q4_0";
        return "q8_0";
    }

    public static int ClampManualContext(int requestedTokens, int nativeCtx)
    {
        int maxAllowed = Math.Max(4096, Math.Min(131072, nativeCtx));
        int clamped = Math.Clamp(requestedTokens, 4096, maxAllowed);
        return Math.Max(4096, (clamped / 4096) * 4096);
    }

    public sealed record RustStrataPlanResponse(
        [property: System.Text.Json.Serialization.JsonPropertyName("ok")] bool Ok,
        [property: System.Text.Json.Serialization.JsonPropertyName("strataMode")] string? StrataMode,
        [property: System.Text.Json.Serialization.JsonPropertyName("summary")] StrataPlanSummary? Summary
    );

    public static async Task<StrataPlanSummary?> TryQueryRustStrataSummaryAsync(
        string baseUrl,
        string? bearerToken,
        string? modelTag,
        long sizeBytes,
        string strataMode,
        CancellationToken ct = default)
    {
        if (string.IsNullOrWhiteSpace(baseUrl)) return null;
        try
        {
            string url = baseUrl.TrimEnd('/') + "/api/oflo/strata/plan";
            var payload = JsonSerializer.Serialize(new
            {
                modelTag = string.IsNullOrWhiteSpace(modelTag) ? null : modelTag,
                sizeBytes = sizeBytes > 0 ? (ulong?)sizeBytes : null,
                strataMode = NormalizeStrataMode(strataMode)
            });
            using var req = new HttpRequestMessage(HttpMethod.Post, url)
            {
                Content = new StringContent(payload, Encoding.UTF8, "application/json")
            };
            if (!string.IsNullOrWhiteSpace(bearerToken))
                req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", bearerToken);
            using var resp = await SharedHttp.SendAsync(req, ct).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode) return null;
            string body = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            var parsed = JsonSerializer.Deserialize<RustStrataPlanResponse>(body, JsonOpts);
            return parsed is { Ok: true } ? parsed.Summary : null;
        }
        catch
        {
            return null;
        }
    }

    public static async Task<bool> PostStrataModeAsync(
        string baseUrl,
        string? bearerToken,
        string strataMode,
        CancellationToken ct = default)
    {
        if (string.IsNullOrWhiteSpace(baseUrl)) return false;
        try
        {
            string url = baseUrl.TrimEnd('/') + "/api/oflo/strata/mode";
            var payload = JsonSerializer.Serialize(new { mode = NormalizeStrataMode(strataMode) });
            using var req = new HttpRequestMessage(HttpMethod.Post, url)
            {
                Content = new StringContent(payload, Encoding.UTF8, "application/json")
            };
            if (!string.IsNullOrWhiteSpace(bearerToken))
                req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", bearerToken);
            using var resp = await SharedHttp.SendAsync(req, ct).ConfigureAwait(false);
            return resp.IsSuccessStatusCode;
        }
        catch
        {
            return false;
        }
    }

    /// <summary>
    /// Lightweight offline UI preview matching Rust Strata tier semantics when the Rust
    /// <c>/api/oflo/strata/plan</c> endpoint is unreachable (authoritative planning always runs in Rust).
    /// </summary>
    public static SlotConfig BuildPreviewSlotConfig(
        long modelSizeBytes,
        GgufHeaderInfo? gguf,
        long gpuTotalVramMb,
        int logicalCores = 0,
        long freeSystemRamMb = 0,
        SlotAllocationMode mode = SlotAllocationMode.Auto,
        int manualCount = 4,
        string kvCacheType = "auto",
        ContextWindowMode contextMode = ContextWindowMode.Auto,
        int? manualContextTokens = null,
        string strataMode = "auto")
    {
        string requestedKv = NormalizeKvCacheMode(kvCacheType);
        string normStrata = NormalizeStrataMode(strataMode);
        int nativeCtx = Math.Max(4096, Math.Min(131072, gguf?.ContextLength ?? 32768));
        int targetCtx = contextMode == ContextWindowMode.Manual && manualContextTokens.HasValue
            ? ClampManualContext(manualContextTokens.Value, nativeCtx)
            : Math.Min(32768, nativeCtx);
        int clampedManual = Math.Clamp(manualCount, 1, 8);

        if (gpuTotalVramMb <= 0)
        {
            string fallbackKv = ResolveConcreteKvFallback(null, requestedKv);
            int slots = mode == SlotAllocationMode.Manual ? clampedManual : 2;
            return new SlotConfig(
                mode, clampedManual, slots, targetCtx, slots * targetCtx,
                requestedKv, VramFitStatus.UnknownHardware,
                "GPU VRAM unknown; authoritative plan resolved by Rust Strata on apply.",
                ResolvedKvCacheType: fallbackKv,
                ContextMode: contextMode,
                ManualContextTokens: contextMode == ContextWindowMode.Manual ? targetCtx : null);
        }

        double usableVramMb = Math.Max(0, gpuTotalVramMb - Math.Max(1536.0, gpuTotalVramMb * 0.14) - 768.0);
        double modelMb = Math.Max(0, modelSizeBytes / (1024.0 * 1024.0));
        double kvPerTok = Math.Max(1, gguf?.KvLayerCount ?? gguf?.BlockCount ?? 32)
            * (double)Math.Max(1, gguf?.HeadCountKv ?? 8)
            * (Math.Max(32, gguf?.HeadDimK ?? 128) + Math.Max(32, gguf?.HeadDimV ?? 128));
        double KvMb(string kv, int tokens)
        {
            double factor = ResolveConcreteKvFallback(kv, null) switch { "f16" => 2.0, "q4_0" => 0.5625, _ => 1.0625 };
            return Math.Ceiling((kvPerTok * factor * Math.Max(4096, tokens)) / (1024.0 * 1024.0));
        }

        bool exceedsVram = modelMb + KvMb("q4_0", 4096) > usableVramMb;
        if (exceedsVram)
        {
            string kv = requestedKv == "auto" ? "q8_0" : ResolveConcreteKvFallback(requestedKv, null);
            int slots = mode == SlotAllocationMode.Manual ? clampedManual : 1;
            int ctx = contextMode == ContextWindowMode.Manual ? targetCtx : Math.Min(32768, nativeCtx);
            bool strataOn = normStrata == "auto";
            double usableRamMb = freeSystemRamMb > 0 ? freeSystemRamMb : 25000.0;
            bool spillsNvme = modelMb > usableVramMb + usableRamMb;
            string badge = !strataOn ? "CPU Offload Risk" : (spillsNvme ? "Strata NVMe" : "Strata VRAM+RAM");
            var fit = strataOn ? VramFitStatus.StrataTiered : VramFitStatus.CpuOffloadRisk;
            var summary = strataOn
                ? new StrataPlanSummary(
                    FitTier: spillsNvme ? "vramRamNvmeStream" : "vramRamHybrid",
                    BadgeLabel: badge,
                    IsServerPrimary: true,
                    BottleneckTier: spillsNvme ? "nvme-dio" : "ddr5-ram",
                    Provenance: "preview")
                : null;
            return new SlotConfig(
                mode, clampedManual, slots, ctx, slots * ctx,
                requestedKv, fit,
                $"{badge}: {modelMb / 1024.0:0.0} GiB model on {gpuTotalVramMb / 1024.0:0.0} GiB VRAM ({slots} slot x {ctx / 1024}K {kv}).",
                ResolvedKvCacheType: kv,
                ContextMode: contextMode,
                ManualContextTokens: contextMode == ContextWindowMode.Manual ? ctx : null,
                StrataSummary: summary);
        }

        double kvHeadroom = Math.Max(64.0, usableVramMb - modelMb);
        int cores = logicalCores > 0 ? logicalCores : Environment.ProcessorCount;
        int hostCap = Math.Clamp(cores / 2, 1, 4);
        string resolvedKv = requestedKv != "auto"
            ? ResolveConcreteKvFallback(requestedKv, null)
            : (KvMb("f16", targetCtx) * hostCap <= kvHeadroom * 0.70 ? "f16"
                : KvMb("q8_0", targetCtx) * Math.Min(hostCap, 2) <= kvHeadroom ? "q8_0" : "q4_0");

        int resolvedSlots;
        int resolvedCtx;
        if (mode == SlotAllocationMode.Manual)
        {
            resolvedSlots = clampedManual;
            resolvedCtx = contextMode == ContextWindowMode.Manual
                ? targetCtx
                : (KvMb(resolvedKv, targetCtx * resolvedSlots) <= kvHeadroom ? targetCtx : 16384);
        }
        else
        {
            resolvedSlots = 1;
            resolvedCtx = targetCtx;
            for (int s = hostCap; s >= 1; s--)
            {
                if (KvMb(resolvedKv, targetCtx * s) <= kvHeadroom)
                {
                    resolvedSlots = s;
                    break;
                }
            }
            if (contextMode != ContextWindowMode.Manual && KvMb(resolvedKv, targetCtx * resolvedSlots) > kvHeadroom)
            {
                foreach (int c in new[] { 24576, 16384, 8192, 4096 })
                {
                    if (c <= nativeCtx && KvMb(resolvedKv, c) <= kvHeadroom) { resolvedCtx = c; break; }
                }
            }
        }

        var vramFit = KvMb(resolvedKv, resolvedSlots * resolvedCtx) > kvHeadroom
            ? VramFitStatus.CpuOffloadRisk
            : (resolvedCtx < targetCtx ? VramFitStatus.TightReducedCtx : VramFitStatus.FitsVram);
        return new SlotConfig(
            mode, clampedManual, resolvedSlots, resolvedCtx, resolvedSlots * resolvedCtx,
            requestedKv, vramFit,
            $"VRAM: {resolvedSlots} slot(s) x {resolvedCtx / 1024}K {resolvedKv} ({KvMb(resolvedKv, resolvedSlots * resolvedCtx):0} MiB KV).",
            ResolvedKvCacheType: resolvedKv,
            ContextMode: contextMode,
            ManualContextTokens: contextMode == ContextWindowMode.Manual ? resolvedCtx : null,
            StrataSummary: new StrataPlanSummary(FitTier: "vramOnly", BadgeLabel: "VRAM", IsServerPrimary: true, Provenance: "preview"));
    }
}
