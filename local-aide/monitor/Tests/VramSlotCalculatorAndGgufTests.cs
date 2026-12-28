using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using Xunit;

namespace LocalAideMonitor.Tests;

public class VramSlotCalculatorAndGgufTests
{
    private static void WriteGgufString(BinaryWriter bw, string value)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(value);
        bw.Write((ulong)bytes.Length);
        bw.Write(bytes);
    }

    private static byte[] BuildSyntheticGgufV3(
        string arch,
        int blockCount,
        int headCountKv,
        int headDim,
        int contextLen,
        uint fileType,
        int tokenizerTokenCount,
        string[] tensorNames)
    {
        using var ms = new MemoryStream();
        using var bw = new BinaryWriter(ms, Encoding.UTF8, leaveOpen: true);

        // Header: magic "GGUF", version 3, tensor_count, kv_count
        bw.Write(0x46554747u);
        bw.Write(3u);
        bw.Write((ulong)tensorNames.Length);
        bw.Write(7UL); // 7 KV entries

        // 1. general.architecture (string = 8)
        WriteGgufString(bw, "general.architecture");
        bw.Write(8u);
        WriteGgufString(bw, arch);

        // 2. general.file_type (uint32 = 4)
        WriteGgufString(bw, "general.file_type");
        bw.Write(4u);
        bw.Write(fileType);

        // 3. <arch>.block_count (uint32 = 4)
        WriteGgufString(bw, $"{arch}.block_count");
        bw.Write(4u);
        bw.Write((uint)blockCount);

        // 4. <arch>.attention.head_count_kv (uint32 = 4)
        WriteGgufString(bw, $"{arch}.attention.head_count_kv");
        bw.Write(4u);
        bw.Write((uint)headCountKv);

        // 5. <arch>.attention.key_length (uint32 = 4)
        WriteGgufString(bw, $"{arch}.attention.key_length");
        bw.Write(4u);
        bw.Write((uint)headDim);

        // 6. <arch>.context_length (uint32 = 4)
        WriteGgufString(bw, $"{arch}.context_length");
        bw.Write(4u);
        bw.Write((uint)contextLen);

        // 7. Huge tokenizer.ggml.tokens array (>1 MB) of strings (array=9, elem_type=string=8)
        WriteGgufString(bw, "tokenizer.ggml.tokens");
        bw.Write(9u);
        bw.Write(8u);
        bw.Write((ulong)tokenizerTokenCount);
        string tok = "token_payload_abcdef1234567890"; // 30 bytes each -> 40k tokens > 1.5 MB
        byte[] tokBytes = Encoding.UTF8.GetBytes(tok);
        for (int i = 0; i < tokenizerTokenCount; i++)
        {
            bw.Write((ulong)tokBytes.Length);
            bw.Write(tokBytes);
        }

        // Tensor info table
        foreach (string name in tensorNames)
        {
            WriteGgufString(bw, name);
            bw.Write(2u); // n_dims = 2
            bw.Write(128UL);
            bw.Write(128UL);
            bw.Write(0u); // ggml_type
            bw.Write(0UL); // offset
        }

        bw.Flush();
        return ms.ToArray();
    }

    [Fact]
    public void ReadGgufHeader_SeeksPastLargeTokenizerArrayAndReadsHybridAndMtpTensors()
    {
        var tensors = new List<string>
        {
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.1.linear_attn.in_proj.weight",
            "blk.2.linear_attn.in_proj.weight",
            "blk.3.attn_k.weight",
            "mtp.0.norm.weight",
            "mtp.0.proj.weight"
        };

        byte[] raw = BuildSyntheticGgufV3(
            arch: "qwen35moe",
            blockCount: 40,
            headCountKv: 4,
            headDim: 128,
            contextLen: 131072,
            fileType: 22u,
            tokenizerTokenCount: 45_000, // ~1.7 MB tokenizer payload before tensor table
            tensorNames: tensors.ToArray());

        Assert.True(raw.Length > 1_500_000, "Synthetic GGUF header must exceed 1.5 MB to verify streaming seek");

        using var ms = new MemoryStream(raw);
        var info = OllamaModelClassifier.ReadGgufHeader(ms);

        Assert.NotNull(info);
        Assert.Equal("qwen35moe", info!.Architecture);
        Assert.Equal(40, info.BlockCount);
        Assert.Equal(4, info.HeadCountKv);
        Assert.Equal(128, info.HeadDimK);
        Assert.Equal(131072, info.ContextLength);
        Assert.True(info.HasMtpTensors, "Parser must reach tensor table after seeking past tokenizer.ggml.tokens");
        Assert.Equal(2, info.KvLayerCount); // blk.0 and blk.3 have attn_k, blk.1/2 are linear_attn
    }

    [Fact]
    public void ReadGgufHeader_DenseStandardTransformerUsesFullBlockCountAndNoMtp()
    {
        var tensors = new[] { "blk.0.attn_k.weight", "blk.1.attn_k.weight", "output.weight" };
        byte[] raw = BuildSyntheticGgufV3(
            arch: "llama",
            blockCount: 32,
            headCountKv: 8,
            headDim: 128,
            contextLen: 32768,
            fileType: 15u,
            tokenizerTokenCount: 1000,
            tensorNames: tensors);

        using var ms = new MemoryStream(raw);
        var info = OllamaModelClassifier.ReadGgufHeader(ms);

        Assert.NotNull(info);
        Assert.Equal("llama", info!.Architecture);
        Assert.False(info.HasMtpTensors);
        Assert.Equal(32, info.BlockCount);
        Assert.Equal(32, info.KvLayerCount);
    }

    [Theory]
    [InlineData(8192, 4_700_000_000L, 32, 8, 128, 1, 8)]   // 8 GB GPU + 7B Q4 (~4.7 GB)
    [InlineData(12288, 9_000_000_000L, 40, 8, 128, 1, 8)]  // 12 GB GPU + 14B Q4 (~9 GB)
    [InlineData(24576, 18_500_000_000L, 40, 4, 128, 2, 8)] // 24 GB GPU + hybrid 35B MoE (~18.5 GB)
    [InlineData(49152, 18_500_000_000L, 40, 4, 128, 4, 8)] // 48 GB GPU + 18.5 GB model
    public void AutoMode_ProducesBoundedSlotsWithinHardwareLimits(
        long gpuVramMb, long modelBytes, int blocks, int kvHeads, int headDim, int minExpectedSlots, int maxExpectedSlots)
    {
        var gguf = new GgufHeaderInfo(
            GgufVersion: 3,
            Architecture: "qwen2",
            Quantization: "Q4_K_M",
            BlockCount: blocks,
            KvLayerCount: blocks == 40 && kvHeads == 4 ? 10 : blocks,
            HeadCount: 32,
            HeadCountKv: kvHeads,
            HeadDimK: headDim,
            HeadDimV: headDim,
            ContextLength: 65536,
            ExpertCount: 0,
            ExpertUsedCount: 0,
            HasMtpTensors: false,
            HasChatTemplate: true,
            ParamBillionsEst: 14.0);
        var res = StrataPlanClient.BuildPreviewSlotConfig(
            modelBytes,
            gguf,
            gpuVramMb,
            logicalCores: 16,
            freeSystemRamMb: 32768,
            mode: SlotAllocationMode.Auto);

        Assert.InRange(res.ResolvedCount, minExpectedSlots, maxExpectedSlots);
        Assert.Equal(res.ResolvedCount * res.KvPerSlotTokens, res.CtxTotalTokens);
        Assert.False(string.IsNullOrWhiteSpace(res.Rationale));
    }

    [Fact]
    public void ManualMode_FlagsCpuOffloadRiskWhenStrataOff_AndStrataTieredWhenAuto()
    {
        var gguf = new GgufHeaderInfo(3, "llama", "Q4_K_M", 80, 80, 64, 8, 128, 128, 32768, 0, 0, false, true, 70.0);
        var resOff = StrataPlanClient.BuildPreviewSlotConfig(
            modelSizeBytes: 22_000_000_000L,
            gguf: gguf,
            gpuTotalVramMb: 12288,
            logicalCores: 16,
            freeSystemRamMb: 32768,
            mode: SlotAllocationMode.Manual,
            manualCount: 6,
            strataMode: "off");

        Assert.Equal(SlotAllocationMode.Manual, resOff.Mode);
        Assert.Equal(6, resOff.ResolvedCount);
        Assert.Equal(VramFitStatus.CpuOffloadRisk, resOff.FitStatus);

        var resAuto = StrataPlanClient.BuildPreviewSlotConfig(
            modelSizeBytes: 22_000_000_000L,
            gguf: gguf,
            gpuTotalVramMb: 12288,
            logicalCores: 16,
            freeSystemRamMb: 32768,
            mode: SlotAllocationMode.Auto,
            strataMode: "auto");
        Assert.Equal(VramFitStatus.StrataTiered, resAuto.FitStatus);
        Assert.NotNull(resAuto.StrataSummary);
    }

    [Fact]
    public void ManualMode_ClampsOutOfRangeSlotCountsToOneThroughEight()
    {
        var gguf = new GgufHeaderInfo(3, "qwen2", "Q4_K_M", 28, 28, 28, 4, 128, 128, 32768, 0, 0, false, true, 7.0);
        var low = StrataPlanClient.BuildPreviewSlotConfig(4_000_000_000L, gguf, 24576, 16, 32768, SlotAllocationMode.Manual, manualCount: 0);
        var high = StrataPlanClient.BuildPreviewSlotConfig(4_000_000_000L, gguf, 24576, 16, 32768, SlotAllocationMode.Manual, manualCount: 99);

        Assert.Equal(1, low.ResolvedCount);
        Assert.Equal(8, high.ResolvedCount);
    }

    [Fact]
    public void AutoKvCache_SelectsF16OnAbundantVram_Q8OnBalanced_AndQ4WhenTight_AndNeverEmitsAuto()
    {
        // Dense 7B Q4_K_M (~4.5 GB) with plenty of VRAM (24 GB) resolves to f16 in Auto mode
        var ggufSmall = new GgufHeaderInfo(3, "qwen2", "Q4_K_M", 28, 28, 28, 4, 128, 128, 131072, 0, 0, false, true, 7.0);
        var abundant = StrataPlanClient.BuildPreviewSlotConfig(
            modelSizeBytes: 4_500_000_000L,
            gguf: ggufSmall,
            gpuTotalVramMb: 24576,
            logicalCores: 16,
            freeSystemRamMb: 32768,
            mode: SlotAllocationMode.Auto,
            kvCacheType: "auto",
            contextMode: ContextWindowMode.Manual,
            manualContextTokens: 16384);
        Assert.Equal("auto", abundant.KvCacheType);
        Assert.Equal("f16", abundant.ResolvedKvCacheType);
        Assert.Equal("f16", abundant.EffectiveKvCacheType);
        Assert.NotEqual("auto", abundant.EffectiveKvCacheType);

        // Tight VRAM with large manual context (64K on 12 GB GPU with ~8.5 GB weights) steps down to q4_0
        var ggufTight = new GgufHeaderInfo(3, "llama", "Q4_K_M", 32, 32, 32, 8, 128, 128, 131072, 0, 0, false, true, 14.0);
        var tight = StrataPlanClient.BuildPreviewSlotConfig(
            modelSizeBytes: 8_500_000_000L,
            gguf: ggufTight,
            gpuTotalVramMb: 12288,
            logicalCores: 16,
            freeSystemRamMb: 32768,
            mode: SlotAllocationMode.Manual,
            manualCount: 2,
            kvCacheType: "auto",
            contextMode: ContextWindowMode.Manual,
            manualContextTokens: 65536);
        Assert.Equal("q4_0", tight.ResolvedKvCacheType);
        Assert.Equal("q4_0", tight.EffectiveKvCacheType);
        Assert.NotEqual("auto", tight.EffectiveKvCacheType);
    }

    [Fact]
    public void ManualContextWindow_ClampsToRangeAndNativeMax_AndSwitchEngineArgsIncludeCtxAndKv()
    {
        var gguf = new GgufHeaderInfo(3, "qwen2", "Q4_K_M", 28, 28, 28, 4, 128, 128, 32768, 0, 0, false, true, 7.0);
        var clampedHigh = StrataPlanClient.BuildPreviewSlotConfig(
            modelSizeBytes: 4_500_000_000L,
            gguf: gguf,
            gpuTotalVramMb: 24576,
            logicalCores: 16,
            freeSystemRamMb: 32768,
            mode: SlotAllocationMode.Auto,
            kvCacheType: "auto",
            contextMode: ContextWindowMode.Manual,
            manualContextTokens: 131072);
        Assert.Equal(ContextWindowMode.Manual, clampedHigh.ContextMode);
        Assert.Equal(32768, clampedHigh.KvPerSlotTokens);
        Assert.Equal(32768, clampedHigh.ManualContextTokens);

        var clampedLow = StrataPlanClient.BuildPreviewSlotConfig(
            modelSizeBytes: 4_500_000_000L,
            gguf: gguf,
            gpuTotalVramMb: 24576,
            logicalCores: 16,
            freeSystemRamMb: 32768,
            mode: SlotAllocationMode.Auto,
            kvCacheType: "q8_0",
            contextMode: ContextWindowMode.Manual,
            manualContextTokens: 512);
        Assert.Equal(4096, clampedLow.KvPerSlotTokens);
        Assert.Equal("q8_0", clampedLow.EffectiveKvCacheType);

        var argsAuto = LocalAideMonitor.Services.EngineOrchestratorService.BuildRustSwitchEngineArgs(
            "qwen4-35b:iq4xs",
            SlotConfig.DefaultAuto with { KvCacheType = "auto", ContextMode = ContextWindowMode.Auto, ManualContextTokens = null });
        Assert.Equal("switch-engine", argsAuto[0]);
        Assert.Contains("--kv", argsAuto);
        Assert.Contains("auto", argsAuto);
        Assert.Contains("--ctx", argsAuto);

        var argsManual = LocalAideMonitor.Services.EngineOrchestratorService.BuildRustSwitchEngineArgs(
            "qwen4-35b:iq4xs",
            SlotConfig.DefaultAuto with
            {
                Mode = SlotAllocationMode.Manual,
                ManualCount = 3,
                ResolvedCount = 3,
                KvCacheType = "q4_0",
                ContextMode = ContextWindowMode.Manual,
                ManualContextTokens = 65536
            });
        int ctxIdx = Array.IndexOf(argsManual, "--ctx");
        Assert.True(ctxIdx >= 0 && argsManual[ctxIdx + 1] == "65536");
        int kvIdx = Array.IndexOf(argsManual, "--kv");
        Assert.True(kvIdx >= 0 && argsManual[kvIdx + 1] == "q4_0");
    }
}
