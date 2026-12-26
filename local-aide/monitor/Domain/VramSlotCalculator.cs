using System;
using System.Collections.Generic;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Domain;

/// <summary>
/// Pure deterministic VRAM & KV-cache subagent slot calculator (bounded strictly to 1..8).
/// Uses real GPU total VRAM, exact GQA + hybrid full-attention layer geometry (kvLayerCount),
/// model blob size, and CPU/RAM caps to compute safe Auto slots or evaluate Manual slots.
/// </summary>
public static class VramSlotCalculator
{
    private const double MiB = 1024.0 * 1024.0;
    private static readonly int[] ContextLadder = { 32768, 16384, 8192, 4096 };
    public static readonly int[] SupportedContextPresets = { 8192, 16384, 32768, 65536, 131072 };

    public static string NormalizeKvCacheMode(string? raw)
    {
        return (raw ?? "").Trim().ToLowerInvariant() switch
        {
            "" or "auto" => "auto",
            "f16" or "fp16" or "bf16" => "f16",
            "q4_0" or "q4_1" => "q4_0",
            "q8_0" => "q8_0",
            _ => "q8_0"
        };
    }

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

    public static double KvBytesPerToken(GgufHeaderInfo? gguf, string kvType)
    {
        int kvLayers = Math.Max(1, gguf?.KvLayerCount ?? gguf?.BlockCount ?? 32);
        int kvHeads = Math.Max(1, gguf?.HeadCountKv ?? 8);
        int dimK = Math.Max(32, gguf?.HeadDimK ?? 128);
        int dimV = Math.Max(32, gguf?.HeadDimV ?? dimK);

        double quantFactor = ResolveConcreteKvFallback(kvType, null) switch
        {
            "f16" => 2.0,
            "q4_0" => 0.5625,
            _ => 1.0625 // q8_0: 34 bytes per 32 elements
        };

        return kvLayers * (double)kvHeads * (dimK + dimV) * quantFactor;
    }

    public static string ResolveAutoKvCacheType(
        long modelSizeBytes,
        GgufHeaderInfo? gguf,
        long gpuTotalVramMb,
        int hostCap,
        SlotAllocationMode slotMode,
        int manualCount,
        ContextWindowMode contextMode,
        int? manualContextTokens,
        string? kvCacheType)
    {
        string modeKey = NormalizeKvCacheMode(kvCacheType);
        if (modeKey != "auto")
            return modeKey;

        if (gpuTotalVramMb <= 0 || modelSizeBytes <= 0)
            return "q8_0";

        double modelMb = modelSizeBytes / MiB;
        double safetyMb = Math.Max(1024.0, gpuTotalVramMb * 0.06);
        double computeMb = Math.Clamp(modelMb * 0.04 + 256.0, 384.0, 1280.0);
        double availKvMb = gpuTotalVramMb - modelMb - safetyMb - computeMb;

        if (availKvMb <= 64.0)
            return "q4_0";

        int nativeCtx = Math.Max(4096, gguf?.ContextLength ?? 32768);
        int clampedManual = Math.Clamp(manualCount, 1, 8);
        int probeCtx = contextMode == ContextWindowMode.Manual && manualContextTokens.HasValue
            ? ClampManualContext(manualContextTokens.Value, nativeCtx)
            : Math.Min(nativeCtx, 32768);
        int safeHostCap = Math.Clamp(hostCap, 1, 8);
        int comfortSlots = slotMode == SlotAllocationMode.Manual ? clampedManual : Math.Max(1, Math.Min(safeHostCap, 4));
        int minParallel = slotMode == SlotAllocationMode.Manual ? clampedManual : Math.Max(1, Math.Min(safeHostCap, 2));

        double SlotMb(string kv) => Math.Max(1.0, (KvBytesPerToken(gguf, kv) * probeCtx) / MiB);

        if (SlotMb("f16") * comfortSlots <= availKvMb * 0.70)
            return "f16";
        if (SlotMb("q8_0") * minParallel <= availKvMb)
            return "q8_0";
        return "q4_0";
    }

    public static SlotConfig Calculate(
        long modelSizeBytes,
        GgufHeaderInfo? gguf,
        long gpuTotalVramMb,
        int logicalCores = 0,
        long freeSystemRamMb = 0,
        SlotAllocationMode mode = SlotAllocationMode.Auto,
        int manualCount = 4,
        string kvCacheType = "auto",
        ContextWindowMode contextMode = ContextWindowMode.Auto,
        int? manualContextTokens = null)
    {
        int clampedManual = Math.Clamp(manualCount, 1, 8);
        string requestedKv = NormalizeKvCacheMode(kvCacheType);
        int nativeCtx = Math.Max(4096, gguf?.ContextLength ?? 32768);
        bool useManualCtx = contextMode == ContextWindowMode.Manual && manualContextTokens.HasValue;
        int? normalizedManualCtx = useManualCtx ? ClampManualContext(manualContextTokens!.Value, nativeCtx) : null;
        ContextWindowMode effectiveCtxMode = useManualCtx ? ContextWindowMode.Manual : ContextWindowMode.Auto;

        int cores = logicalCores > 0 ? logicalCores : Math.Max(2, Environment.ProcessorCount);
        int cpuCap = Math.Clamp(cores / 2, 1, 8);
        int ramCap = freeSystemRamMb > 0
            ? Math.Clamp((int)((freeSystemRamMb - 4096) / 1024), 1, 8)
            : 8;
        int hostCap = Math.Max(1, Math.Min(cpuCap, ramCap));

        string resolvedKv = ResolveAutoKvCacheType(
            modelSizeBytes,
            gguf,
            gpuTotalVramMb,
            hostCap,
            mode,
            clampedManual,
            effectiveCtxMode,
            normalizedManualCtx,
            requestedKv);
        string kvLabel = requestedKv == "auto" ? $"auto ({resolvedKv})" : resolvedKv;

        if (gpuTotalVramMb <= 0 || modelSizeBytes <= 0)
        {
            int fallbackSlots = mode == SlotAllocationMode.Manual ? clampedManual : 2;
            int fallbackCtx = normalizedManualCtx ?? Math.Min(nativeCtx, 16384);
            return new SlotConfig(
                Mode: mode,
                ManualCount: clampedManual,
                ResolvedCount: fallbackSlots,
                KvPerSlotTokens: fallbackCtx,
                CtxTotalTokens: fallbackSlots * fallbackCtx,
                KvCacheType: requestedKv,
                FitStatus: VramFitStatus.UnknownHardware,
                Rationale: $"No NVIDIA GPU VRAM telemetry detected; using conservative default slot budget ({kvLabel}).",
                ResolvedKvCacheType: resolvedKv,
                ContextMode: effectiveCtxMode,
                ManualContextTokens: normalizedManualCtx);
        }

        double modelMb = modelSizeBytes / MiB;
        double safetyMb = Math.Max(1024.0, gpuTotalVramMb * 0.06);
        double computeMb = Math.Clamp(modelMb * 0.04 + 256.0, 384.0, 1280.0);
        double availKvMb = gpuTotalVramMb - modelMb - safetyMb - computeMb;
        double kvPerTokBytes = KvBytesPerToken(gguf, resolvedKv);

        if (availKvMb <= 64.0)
        {
            int slots = mode == SlotAllocationMode.Manual ? clampedManual : 1;
            int minCtx = normalizedManualCtx ?? Math.Min(nativeCtx, 4096);
            return new SlotConfig(
                Mode: mode,
                ManualCount: clampedManual,
                ResolvedCount: slots,
                KvPerSlotTokens: minCtx,
                CtxTotalTokens: slots * minCtx,
                KvCacheType: requestedKv,
                FitStatus: VramFitStatus.CpuOffloadRisk,
                Rationale: $"{gpuTotalVramMb / 1024.0:0.0} GB VRAM - {modelMb / 1024.0:0.0} GB model - {(safetyMb + computeMb) / 1024.0:0.0} GB overhead = {Math.Max(0, availKvMb):0} MiB KV -> CPU offload risk ({slots} slot @ {minCtx / 1024}k {kvLabel}).",
                ResolvedKvCacheType: resolvedKv,
                ContextMode: effectiveCtxMode,
                ManualContextTokens: normalizedManualCtx);
        }

        if (effectiveCtxMode == ContextWindowMode.Manual && normalizedManualCtx.HasValue)
        {
            int chosenCtx = normalizedManualCtx.Value;
            double kvSlotMb = Math.Max(1.0, (kvPerTokBytes * chosenCtx) / MiB);

            if (mode == SlotAllocationMode.Auto)
            {
                int vramSlots = (int)Math.Floor(availKvMb / kvSlotMb);
                int bestSlots = Math.Clamp(Math.Min(Math.Max(1, vramSlots), hostCap), 1, 8);
                VramFitStatus fit = vramSlots >= 1 ? VramFitStatus.FitsVram : VramFitStatus.CpuOffloadRisk;
                string rationale = $"{gpuTotalVramMb / 1024.0:0.0} GB VRAM - {modelMb / 1024.0:0.0} GB model - {(safetyMb + computeMb) / 1024.0:0.0} GB overhead = {availKvMb / 1024.0:0.00} GB KV; {kvSlotMb:0} MiB/slot @ manual {chosenCtx / 1024}k {kvLabel} -> {bestSlots} slots (host cap {hostCap}).";
                return new SlotConfig(
                    Mode: SlotAllocationMode.Auto,
                    ManualCount: clampedManual,
                    ResolvedCount: bestSlots,
                    KvPerSlotTokens: chosenCtx,
                    CtxTotalTokens: bestSlots * chosenCtx,
                    KvCacheType: requestedKv,
                    FitStatus: fit,
                    Rationale: rationale,
                    ResolvedKvCacheType: resolvedKv,
                    ContextMode: ContextWindowMode.Manual,
                    ManualContextTokens: chosenCtx);
            }
            else
            {
                double neededKvMb = kvSlotMb * clampedManual;
                VramFitStatus fit = neededKvMb <= availKvMb ? VramFitStatus.FitsVram : VramFitStatus.CpuOffloadRisk;
                string rationale = $"Manual {clampedManual} slots @ manual {chosenCtx / 1024}k {kvLabel}: needs {neededKvMb / 1024.0:0.00} GB KV vs {availKvMb / 1024.0:0.00} GB free KV VRAM ({fit}).";
                return new SlotConfig(
                    Mode: SlotAllocationMode.Manual,
                    ManualCount: clampedManual,
                    ResolvedCount: clampedManual,
                    KvPerSlotTokens: chosenCtx,
                    CtxTotalTokens: clampedManual * chosenCtx,
                    KvCacheType: requestedKv,
                    FitStatus: fit,
                    Rationale: rationale,
                    ResolvedKvCacheType: resolvedKv,
                    ContextMode: ContextWindowMode.Manual,
                    ManualContextTokens: chosenCtx);
            }
        }

        if (mode == SlotAllocationMode.Auto)
        {
            int bestSlots = 1;
            int bestCtx = Math.Min(nativeCtx, 4096);
            double bestKvPerSlotMb = 0;
            VramFitStatus fit = VramFitStatus.TightReducedCtx;

            foreach (int rung in ContextLadder)
            {
                int ctx = Math.Min(nativeCtx, rung);
                double kvSlotMb = Math.Max(1.0, (kvPerTokBytes * ctx) / MiB);
                int vramSlots = (int)Math.Floor(availKvMb / kvSlotMb);
                if (vramSlots >= 2 || rung == ContextLadder[^1])
                {
                    bestSlots = Math.Clamp(Math.Min(Math.Max(1, vramSlots), hostCap), 1, 8);
                    bestCtx = ctx;
                    bestKvPerSlotMb = kvSlotMb;
                    fit = (vramSlots >= 1 && ctx >= Math.Min(nativeCtx, 16384))
                        ? VramFitStatus.FitsVram
                        : (vramSlots >= 1 ? VramFitStatus.TightReducedCtx : VramFitStatus.CpuOffloadRisk);
                    break;
                }
            }

            string rationale = $"{gpuTotalVramMb / 1024.0:0.0} GB VRAM - {modelMb / 1024.0:0.0} GB model - {(safetyMb + computeMb) / 1024.0:0.0} GB overhead = {availKvMb / 1024.0:0.00} GB KV; {bestKvPerSlotMb:0} MiB/slot @ {bestCtx / 1024}k {kvLabel} -> {bestSlots} slots (host cap {hostCap}).";
            return new SlotConfig(
                Mode: SlotAllocationMode.Auto,
                ManualCount: clampedManual,
                ResolvedCount: bestSlots,
                KvPerSlotTokens: bestCtx,
                CtxTotalTokens: bestSlots * bestCtx,
                KvCacheType: requestedKv,
                FitStatus: fit,
                Rationale: rationale,
                ResolvedKvCacheType: resolvedKv,
                ContextMode: ContextWindowMode.Auto,
                ManualContextTokens: null);
        }
        else
        {
            int chosenCtx = Math.Min(nativeCtx, 4096);
            VramFitStatus fit = VramFitStatus.CpuOffloadRisk;
            double kvSlotMb = Math.Max(1.0, (kvPerTokBytes * chosenCtx) / MiB);

            foreach (int rung in ContextLadder)
            {
                int ctx = Math.Min(nativeCtx, rung);
                double slotMb = Math.Max(1.0, (kvPerTokBytes * ctx) / MiB);
                if (slotMb * clampedManual <= availKvMb)
                {
                    chosenCtx = ctx;
                    kvSlotMb = slotMb;
                    fit = ctx >= Math.Min(nativeCtx, 16384) ? VramFitStatus.FitsVram : VramFitStatus.TightReducedCtx;
                    break;
                }
            }

            double neededKvMb = kvSlotMb * clampedManual;
            string rationale = $"Manual {clampedManual} slots @ {chosenCtx / 1024}k {kvLabel}: needs {neededKvMb / 1024.0:0.00} GB KV vs {availKvMb / 1024.0:0.00} GB free KV VRAM ({fit}).";
            return new SlotConfig(
                Mode: SlotAllocationMode.Manual,
                ManualCount: clampedManual,
                ResolvedCount: clampedManual,
                KvPerSlotTokens: chosenCtx,
                CtxTotalTokens: clampedManual * chosenCtx,
                KvCacheType: requestedKv,
                FitStatus: fit,
                Rationale: rationale,
                ResolvedKvCacheType: resolvedKv,
                ContextMode: ContextWindowMode.Auto,
                ManualContextTokens: null);
        }
    }

    public static IReadOnlyList<SlotOptionPreview> BuildSlotTable(
        long modelSizeBytes,
        GgufHeaderInfo? gguf,
        long gpuTotalVramMb,
        int logicalCores = 0,
        long freeSystemRamMb = 0,
        string kvCacheType = "auto",
        ContextWindowMode contextMode = ContextWindowMode.Auto,
        int? manualContextTokens = null)
    {
        var table = new List<SlotOptionPreview>(8);
        long modelMb = (long)Math.Ceiling(modelSizeBytes / MiB);
        for (int n = 1; n <= 8; n++)
        {
            var res = Calculate(modelSizeBytes, gguf, gpuTotalVramMb, logicalCores, freeSystemRamMb,
                SlotAllocationMode.Manual, n, kvCacheType, contextMode, manualContextTokens);
            double kvPerTok = KvBytesPerToken(gguf, res.EffectiveKvCacheType);
            long kvTotalMb = (long)Math.Ceiling((kvPerTok * res.CtxTotalTokens) / MiB);
            table.Add(new SlotOptionPreview(
                Slots: n,
                KvPerSlotTokens: res.KvPerSlotTokens,
                CtxTotalTokens: res.CtxTotalTokens,
                EstimatedTotalVramMb: modelMb + kvTotalMb + 1024,
                FitStatus: res.FitStatus,
                Rationale: res.Rationale));
        }
        return table;
    }
}
