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

    public static double KvBytesPerToken(GgufHeaderInfo? gguf, string kvType)
    {
        int kvLayers = Math.Max(1, gguf?.KvLayerCount ?? gguf?.BlockCount ?? 32);
        int kvHeads = Math.Max(1, gguf?.HeadCountKv ?? 8);
        int dimK = Math.Max(32, gguf?.HeadDimK ?? 128);
        int dimV = Math.Max(32, gguf?.HeadDimV ?? dimK);

        double quantFactor = (kvType ?? "q8_0").Trim().ToLowerInvariant() switch
        {
            "f16" or "fp16" or "bf16" => 2.0,
            "q4_0" or "q4_1" => 0.5625,
            _ => 1.0625 // q8_0: 34 bytes per 32 elements
        };

        return kvLayers * (double)kvHeads * (dimK + dimV) * quantFactor;
    }

    public static SlotConfig Calculate(
        long modelSizeBytes,
        GgufHeaderInfo? gguf,
        long gpuTotalVramMb,
        int logicalCores = 0,
        long freeSystemRamMb = 0,
        SlotAllocationMode mode = SlotAllocationMode.Auto,
        int manualCount = 4,
        string kvCacheType = "q8_0")
    {
        int clampedManual = Math.Clamp(manualCount, 1, 8);
        string cleanKv = string.IsNullOrWhiteSpace(kvCacheType) ? "q8_0" : kvCacheType.Trim().ToLowerInvariant();
        int nativeCtx = Math.Max(4096, gguf?.ContextLength ?? 32768);

        if (gpuTotalVramMb <= 0 || modelSizeBytes <= 0)
        {
            int fallbackSlots = mode == SlotAllocationMode.Manual ? clampedManual : 2;
            int fallbackCtx = Math.Min(nativeCtx, 16384);
            return new SlotConfig(
                Mode: mode,
                ManualCount: clampedManual,
                ResolvedCount: fallbackSlots,
                KvPerSlotTokens: fallbackCtx,
                CtxTotalTokens: fallbackSlots * fallbackCtx,
                KvCacheType: cleanKv,
                FitStatus: VramFitStatus.UnknownHardware,
                Rationale: "No NVIDIA GPU VRAM telemetry detected; using conservative default slot budget.");
        }

        int cores = logicalCores > 0 ? logicalCores : Math.Max(2, Environment.ProcessorCount);
        int cpuCap = Math.Clamp(cores / 2, 1, 8);
        int ramCap = freeSystemRamMb > 0
            ? Math.Clamp((int)((freeSystemRamMb - 4096) / 1024), 1, 8)
            : 8;
        int hostCap = Math.Max(1, Math.Min(cpuCap, ramCap));

        double modelMb = modelSizeBytes / MiB;
        double safetyMb = Math.Max(1024.0, gpuTotalVramMb * 0.06);
        double computeMb = Math.Clamp(modelMb * 0.04 + 256.0, 384.0, 1280.0);
        double availKvMb = gpuTotalVramMb - modelMb - safetyMb - computeMb;
        double kvPerTokBytes = KvBytesPerToken(gguf, cleanKv);

        if (availKvMb <= 64.0)
        {
            int slots = mode == SlotAllocationMode.Manual ? clampedManual : 1;
            int minCtx = Math.Min(nativeCtx, 4096);
            return new SlotConfig(
                Mode: mode,
                ManualCount: clampedManual,
                ResolvedCount: slots,
                KvPerSlotTokens: minCtx,
                CtxTotalTokens: slots * minCtx,
                KvCacheType: cleanKv,
                FitStatus: VramFitStatus.CpuOffloadRisk,
                Rationale: $"{gpuTotalVramMb / 1024.0:0.0} GB VRAM - {modelMb / 1024.0:0.0} GB model - {(safetyMb + computeMb) / 1024.0:0.0} GB overhead = {Math.Max(0, availKvMb):0} MiB KV -> CPU offload risk ({slots} slot @ {minCtx / 1024}k).");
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

            string rationale = $"{gpuTotalVramMb / 1024.0:0.0} GB VRAM - {modelMb / 1024.0:0.0} GB model - {(safetyMb + computeMb) / 1024.0:0.0} GB overhead = {availKvMb / 1024.0:0.00} GB KV; {bestKvPerSlotMb:0} MiB/slot @ {bestCtx / 1024}k {cleanKv} -> {bestSlots} slots (host cap {hostCap}).";
            return new SlotConfig(
                Mode: SlotAllocationMode.Auto,
                ManualCount: clampedManual,
                ResolvedCount: bestSlots,
                KvPerSlotTokens: bestCtx,
                CtxTotalTokens: bestSlots * bestCtx,
                KvCacheType: cleanKv,
                FitStatus: fit,
                Rationale: rationale);
        }
        else
        {
            // Manual mode: honor user slot count 1..8 and fit the largest safe context rung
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
            string rationale = $"Manual {clampedManual} slots @ {chosenCtx / 1024}k {cleanKv}: needs {neededKvMb / 1024.0:0.00} GB KV vs {availKvMb / 1024.0:0.00} GB free KV VRAM ({fit}).";
            return new SlotConfig(
                Mode: SlotAllocationMode.Manual,
                ManualCount: clampedManual,
                ResolvedCount: clampedManual,
                KvPerSlotTokens: chosenCtx,
                CtxTotalTokens: clampedManual * chosenCtx,
                KvCacheType: cleanKv,
                FitStatus: fit,
                Rationale: rationale);
        }
    }

    public static IReadOnlyList<SlotOptionPreview> BuildSlotTable(
        long modelSizeBytes,
        GgufHeaderInfo? gguf,
        long gpuTotalVramMb,
        int logicalCores = 0,
        long freeSystemRamMb = 0,
        string kvCacheType = "q8_0")
    {
        var table = new List<SlotOptionPreview>(8);
        double kvPerTok = KvBytesPerToken(gguf, kvCacheType);
        long modelMb = (long)Math.Ceiling(modelSizeBytes / MiB);
        for (int n = 1; n <= 8; n++)
        {
            var res = Calculate(modelSizeBytes, gguf, gpuTotalVramMb, logicalCores, freeSystemRamMb,
                SlotAllocationMode.Manual, n, kvCacheType);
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
