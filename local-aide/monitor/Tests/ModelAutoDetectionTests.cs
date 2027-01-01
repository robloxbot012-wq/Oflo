using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Views.Settings;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class ModelAutoDetectionTests : IDisposable
{
    private const long SixteenMb = 16L * 1024L * 1024L;
    private const long SeventeenMb = 17L * 1024L * 1024L;

    private readonly string _root;

    public ModelAutoDetectionTests()
    {
        _root = Path.Combine(Path.GetTempPath(), $"oflo-model-autodetect-{Guid.NewGuid():N}");
        Directory.CreateDirectory(_root);
    }

    public void Dispose()
    {
        try
        {
            if (Directory.Exists(_root))
                DeleteDirectoryTreeSafe(_root);
        }
        catch { }
    }

    private static void DeleteDirectoryTreeSafe(string dir)
    {
        foreach (string sub in Directory.EnumerateDirectories(dir))
        {
            try
            {
                var di = new DirectoryInfo(sub);
                if (di.Attributes.HasFlag(FileAttributes.ReparsePoint))
                    di.Delete();
                else
                    DeleteDirectoryTreeSafe(sub);
            }
            catch { }
        }
        try { Directory.Delete(dir, recursive: true); } catch { }
    }

    private (OfloConfigStore Store, string StateDir, string HomeDir, string LocalAppData, string AppData, string DriveD) CreateSandbox()
    {
        string box = Path.Combine(_root, "box-" + Guid.NewGuid().ToString("N")[..8]);
        string home = Path.Combine(box, "UserProfile");
        string localApp = Path.Combine(home, "AppData", "Local");
        string appData = Path.Combine(home, "AppData", "Roaming");
        string stateDir = Path.Combine(home, "local-aide", "state");
        string repoDir = Path.Combine(box, "repo");
        string driveD = Path.Combine(box, "DriveD");

        Directory.CreateDirectory(home);
        Directory.CreateDirectory(localApp);
        Directory.CreateDirectory(appData);
        Directory.CreateDirectory(stateDir);
        Directory.CreateDirectory(repoDir);
        Directory.CreateDirectory(driveD);

        var store = new OfloConfigStore(stateDir, repoDir);
        return (store, stateDir, home, localApp, appData, driveD);
    }

    private static Func<string, string?> BuildEnv(
        string home,
        string localAppData,
        string appData,
        Dictionary<string, string>? extra = null)
    {
        var map = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            ["USERPROFILE"] = home,
            ["LOCALAPPDATA"] = localAppData,
            ["APPDATA"] = appData
        };
        if (extra != null)
        {
            foreach (var kv in extra)
                map[kv.Key] = kv.Value;
        }
        return k => map.TryGetValue(k, out var v) ? v : null;
    }

    private static void WriteGgufString(BinaryWriter bw, string value)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(value);
        bw.Write((ulong)bytes.Length);
        bw.Write(bytes);
    }

    private static byte[] BuildSyntheticGguf(
        string arch,
        string generalName,
        int contextLength,
        uint fileType = 15,
        uint version = 3,
        int blockCount = 32,
        int embeddingLength = 4096,
        int headCount = 32,
        int headCountKv = 8,
        int expertCount = 0,
        int expertUsedCount = 0,
        int expertSharedCount = 0,
        int leadingDenseBlockCount = 0,
        int kvLoraRank = 0,
        int keyLengthMla = 0,
        int valueLengthMla = 0,
        int nextnPredictLayers = 0,
        string? sizeLabel = null,
        bool includeChatTemplate = true,
        string[]? tensorNames = null)
    {
        var kvs = new List<(string Key, Action<BinaryWriter> WriteVal)>();

        void AddStr(string k, string v) => kvs.Add((k, bw => { bw.Write(8u); WriteGgufString(bw, v); }));
        void AddU32(string k, uint v) => kvs.Add((k, bw => { bw.Write(4u); bw.Write(v); }));

        AddStr("general.architecture", arch);
        if (!string.IsNullOrWhiteSpace(generalName))
            AddStr("general.name", generalName);
        if (!string.IsNullOrWhiteSpace(sizeLabel))
            AddStr("general.size_label", sizeLabel!);
        AddU32("general.file_type", fileType);
        AddU32($"{arch}.context_length", (uint)contextLength);
        AddU32($"{arch}.block_count", (uint)blockCount);
        AddU32($"{arch}.embedding_length", (uint)embeddingLength);
        AddU32($"{arch}.attention.head_count", (uint)headCount);
        AddU32($"{arch}.attention.head_count_kv", (uint)headCountKv);
        if (expertCount > 0) AddU32($"{arch}.expert_count", (uint)expertCount);
        if (expertUsedCount > 0) AddU32($"{arch}.expert_used_count", (uint)expertUsedCount);
        if (expertSharedCount > 0) AddU32($"{arch}.expert_shared_count", (uint)expertSharedCount);
        if (leadingDenseBlockCount > 0) AddU32($"{arch}.leading_dense_block_count", (uint)leadingDenseBlockCount);
        if (kvLoraRank > 0) AddU32($"{arch}.attention.kv_lora_rank", (uint)kvLoraRank);
        if (keyLengthMla > 0) AddU32($"{arch}.attention.key_length_mla", (uint)keyLengthMla);
        if (valueLengthMla > 0) AddU32($"{arch}.attention.value_length_mla", (uint)valueLengthMla);
        if (nextnPredictLayers > 0) AddU32($"{arch}.nextn_predict_layers", (uint)nextnPredictLayers);
        if (includeChatTemplate)
            AddStr("tokenizer.chat_template", "{% for m in messages %}{{ m.content }}{% endfor %}");

        string[] tensors = tensorNames ?? Array.Empty<string>();

        using var ms = new MemoryStream();
        using var bw = new BinaryWriter(ms, Encoding.UTF8, leaveOpen: true);
        bw.Write(0x46554747u); // "GGUF"
        bw.Write(version);
        bw.Write((ulong)tensors.Length);
        bw.Write((ulong)kvs.Count);

        foreach (var (key, writeVal) in kvs)
        {
            WriteGgufString(bw, key);
            writeVal(bw);
        }

        foreach (string tName in tensors)
        {
            WriteGgufString(bw, tName);
            bw.Write(2u);
            bw.Write(64UL);
            bw.Write(64UL);
            bw.Write(0u);
            bw.Write(0UL);
        }

        bw.Flush();
        return ms.ToArray();
    }

    private static void WriteSizedFile(string path, byte[] headerBytes, long totalBytes)
    {
        string? dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrWhiteSpace(dir)) Directory.CreateDirectory(dir);
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        fs.Write(headerBytes, 0, headerBytes.Length);
        if (totalBytes > headerBytes.Length)
            fs.SetLength(totalBytes);
    }

    // =========================================================================
    // 1. 5-shard deepseek41 grouping, ordering, summed size & MLA/MoE metadata
    // =========================================================================

    [Fact]
    public void MultiShardDeepSeek41_GroupsFiveShardsInOrderWithExactSummedSizeAndMetadata()
    {
        var (store, _, _, _, _, driveD) = CreateSandbox();

        string dsDir = Path.Combine(driveD, "models", "DeepSeek-V4.1-Flash-1214-UD-IQ1_S", "UD-IQ1_S");
        Directory.CreateDirectory(dsDir);

        byte[] shard1Header = BuildSyntheticGguf(
            arch: "deepseek41",
            generalName: "DeepSeek-V4.1-Flash-1214",
            contextLength: 163840,
            fileType: 24,
            version: 3,
            blockCount: 61,
            embeddingLength: 7168,
            headCount: 128,
            headCountKv: 128,
            expertCount: 256,
            expertUsedCount: 8,
            expertSharedCount: 1,
            leadingDenseBlockCount: 3,
            kvLoraRank: 512,
            keyLengthMla: 192,
            valueLengthMla: 128,
            includeChatTemplate: true);

        byte[] minimalGgufMagic = BuildSyntheticGguf("deepseek41", "DeepSeek-V4.1-Flash-1214", 163840, fileType: 24);

        long[] shardSizes =
        {
            SixteenMb + 100_000,
            SixteenMb + 200_000,
            SixteenMb + 300_000,
            SixteenMb + 400_000,
            SixteenMb + 500_000
        };

        int[] writeOrder = { 3, 1, 5, 2, 4 };
        foreach (int idx in writeOrder)
        {
            string shardPath = Path.Combine(dsDir, $"DeepSeek-V4.1-Flash-1214-UD-IQ1_S-{idx:00000}-of-00005.gguf");
            WriteSizedFile(shardPath, idx == 1 ? shard1Header : minimalGgufMagic, shardSizes[idx - 1]);
        }

        // Auxiliary files MUST be excluded
        WriteSizedFile(Path.Combine(dsDir, "mmproj-BF16.gguf"), minimalGgufMagic, SeventeenMb);
        WriteSizedFile(Path.Combine(dsDir, "DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00005-of-00005.gguf.part"), minimalGgufMagic, SeventeenMb);

        var catalog = new GgufModelCatalog(store)
        {
            ModelDirsOverride = new[] { Path.Combine(driveD, "models") },
            GpuTotalVramMbProbeOverride = () => 24576
        };

        var models = catalog.ScanInstalledModels(24576);

        var ds = Assert.Single(models);
        Assert.Equal("gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S", ds.Tag);
        Assert.Equal(5, ds.ShardPaths.Length);
        for (int i = 0; i < 5; i++)
            Assert.EndsWith($"-{i + 1:00000}-of-00005.gguf", ds.ShardPaths[i], StringComparison.OrdinalIgnoreCase);

        Assert.Equal(shardSizes.Sum(), ds.SizeBytes);
        Assert.Equal("deepseek41", ds.Family);
        Assert.Equal("IQ1_S", ds.Quant);
        Assert.Equal(163840, ds.NativeContextLength);
        Assert.NotNull(ds.Gguf);
        Assert.Equal(61, ds.Gguf!.BlockCount);
        Assert.Equal(256, ds.Gguf.ExpertCount);
        Assert.Equal(512, ds.Gguf.KvLoraRank);
        Assert.True(ds.Capabilities.IsMoe);
        Assert.True(ds.Capabilities.CanStageForLlamaServer);
        Assert.Equal("DeepSeek-V4.1-Flash-1214", GgufModelCatalog.ResolveGeneralName(ds));
        Assert.Equal(GgufModelCatalog.SourceLocalGguf, GgufModelCatalog.ResolveModelSource(ds));
    }

    // =========================================================================
    // 2. Non-LLM filtering: mmproj, lora, .part/.tmp, bad magic, skipped dirs
    // =========================================================================

    [Fact]
    public void NonLlmFiltering_RejectsMmprojLoraPartialBadMagicAndSkippedSystemDirs()
    {
        var (store, _, _, _, _, driveD) = CreateSandbox();
        string modelsDir = Path.Combine(driveD, "models");
        Directory.CreateDirectory(modelsDir);

        byte[] validHeader = BuildSyntheticGguf("llama", "Valid-Llama-8B", 32768, fileType: 15);
        byte[] badMagicHeader = Encoding.ASCII.GetBytes("NOT_A_GGUF_FILE_HEADER_1234567890");

        WriteSizedFile(Path.Combine(modelsDir, "Valid-Llama-8B-Q4_K_M.gguf"), validHeader, SeventeenMb);
        WriteSizedFile(Path.Combine(modelsDir, "mmproj-model-f16.gguf"), validHeader, SeventeenMb);
        WriteSizedFile(Path.Combine(modelsDir, "adapter-lora-f16.gguf"), validHeader, SeventeenMb);
        WriteSizedFile(Path.Combine(modelsDir, "partial.gguf.part"), validHeader, SeventeenMb);
        WriteSizedFile(Path.Combine(modelsDir, "temp.gguf.tmp"), validHeader, SeventeenMb);
        WriteSizedFile(Path.Combine(modelsDir, "bad-magic-17mb.gguf"), badMagicHeader, SeventeenMb);
        WriteSizedFile(Path.Combine(modelsDir, ".git", "hidden.gguf"), validHeader, SeventeenMb);
        WriteSizedFile(Path.Combine(modelsDir, "node_modules", "hidden2.gguf"), validHeader, SeventeenMb);

        var catalog = new GgufModelCatalog(store)
        {
            ModelDirsOverride = new[] { modelsDir },
            GpuTotalVramMbProbeOverride = () => 24576
        };

        var models = catalog.ScanInstalledModels(24576);
        var only = Assert.Single(models);
        Assert.Equal("gguf/Valid-Llama-8B-Q4_K_M", only.Tag);
    }

    // =========================================================================
    // 3. Binary GGUF v2/v3 parser safety on corrupt, truncated & locked files
    // =========================================================================

    [Fact]
    public void ReadGgufHeader_ParsesHybridArchitectureAndHandlesTruncatedCorruptAndLockedFiles()
    {
        byte[] qwen4Bytes = BuildSyntheticGguf(
            arch: "qwen4exp",
            generalName: "Qwen4-Exp-Hybrid",
            contextLength: 262144,
            fileType: 30,
            blockCount: 8,
            tensorNames: new[]
            {
                "blk.0.ssm_a.weight",
                "blk.1.linear_attn.q.weight",
                "blk.2.attn_k.weight",
                "blk.3.ssm_a.weight",
                "blk.4.attn_k.weight",
                "mtp.0.weight"
            });
        using (var ms = new MemoryStream(qwen4Bytes))
        {
            var meta = GgufHeaderReader.ReadGgufMetadata(ms, totalModelBytes: 20_000_000_000L);
            Assert.NotNull(meta);
            var info = meta!.Header;
            Assert.Equal("qwen4exp", info.Architecture);
            Assert.Equal(262144, info.ContextLength);
            Assert.Equal("IQ4_XS", info.Quantization);
            Assert.Equal(8, info.BlockCount);
            Assert.Equal(2, info.KvLayerCount);
            Assert.True(info.HasMtpTensors);
            Assert.Equal("Qwen4-Exp-Hybrid", meta.GeneralName);
        }

        // Truncated file -> null, no throw
        string truncPath = Path.Combine(_root, "truncated.gguf");
        File.WriteAllBytes(truncPath, new byte[] { (byte)'G', (byte)'G', (byte)'U', (byte)'F', 3, 0, 0, 0, 1, 0, 0, 0 });
        Assert.Null(GgufHeaderReader.ReadGgufHeader(truncPath));

        // Corrupt GGUF with giant bogus array count -> null immediately (no hang / OOM!)
        string corruptPath = Path.Combine(_root, "corrupt-array.gguf");
        using (var ms = new MemoryStream())
        using (var bw = new BinaryWriter(ms))
        {
            bw.Write(0x46554747u);
            bw.Write(3u);
            bw.Write(0UL);
            bw.Write(1UL);
            WriteGgufString(bw, "tokenizer.ggml.tokens");
            bw.Write(9u);
            bw.Write(8u);
            bw.Write(ulong.MaxValue);
            File.WriteAllBytes(corruptPath, ms.ToArray());
        }
        Assert.Null(GgufHeaderReader.ReadGgufHeader(corruptPath));

        // Exclusively locked file -> returns null without throwing
        string lockedPath = Path.Combine(_root, "locked.gguf");
        WriteSizedFile(lockedPath, qwen4Bytes, SeventeenMb);
        using (var lockStream = new FileStream(lockedPath, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
        {
            Assert.False(GgufHeaderReader.HasGgufMagicHeader(lockedPath));
            Assert.Null(GgufHeaderReader.ReadGgufHeader(lockedPath));
        }
    }

    // =========================================================================
    // 4. EnvironmentDiscoveryService pure GGUF + oflo_engine multi-root discovery
    // =========================================================================

    [Fact]
    public void EnvironmentDiscoveryService_DetectsMultiDriveGgufAndHfRootsWithoutOllama()
    {
        var (store, _, home, localApp, appData, driveD) = CreateSandbox();

        string aiModels = Path.Combine(driveD, "AI", "models");
        string hfHome = Path.Combine(_root, "env-hf-home");
        Directory.CreateDirectory(aiModels);
        Directory.CreateDirectory(Path.Combine(hfHome, "hub"));
        WriteSizedFile(Path.Combine(aiModels, "TestModel-8B-Q4_K_M.gguf"), BuildSyntheticGguf("qwen3", "TestModel-8B", 32768), SeventeenMb);

        var discovery = new EnvironmentDiscoveryService(store)
        {
            EnvVarOverride = BuildEnv(home, localApp, appData, new Dictionary<string, string>
            {
                ["HF_HOME"] = hfHome
            }),
            FixedDriveRootsOverride = () => new[] { driveD }
        };

        var report = discovery.Discover(AppSettings.Default);
        Assert.DoesNotContain(report.Items, i => i.Id == "ollama_exe");
        Assert.Contains(report.Items, i => i.Id == "oflo_engine");
        var ggufItem = Assert.Single(report.Items, i => i.Id == "gguf_models");
        Assert.Equal(DiscoveryStatus.Verified, ggufItem.Status);

        var ggufRoots = discovery.DiscoverHuggingFaceAndGgufRoots();
        Assert.Contains(ggufRoots, p => p.Equals(Path.GetFullPath(aiModels), StringComparison.OrdinalIgnoreCase));
        Assert.Contains(ggufRoots, p => p.Equals(Path.GetFullPath(Path.Combine(hfHome, "hub")), StringComparison.OrdinalIgnoreCase));
    }

    // =========================================================================
    // 5. EngineSettingsPanel Host/Cluster model list merging & source display
    // =========================================================================

    [Fact]
    public void EngineSettingsPanel_MergeModelListsForDisplay_PreservesHuggingFaceAndLocalGgufs()
    {
        var hfModelPoor = MakeDescriptor("gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S", "unknown", 0, Array.Empty<string>(), GgufModelCatalog.SourceHuggingFace, withGguf: false);
        var hfModelRich = MakeDescriptor(
            "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S",
            "deepseek41",
            85_000_000_000L,
            new[]
            {
                @"D:\models\ds-00001-of-00005.gguf",
                @"D:\models\ds-00002-of-00005.gguf",
                @"D:\models\ds-00003-of-00005.gguf",
                @"D:\models\ds-00004-of-00005.gguf",
                @"D:\models\ds-00005-of-00005.gguf"
            },
            GgufModelCatalog.SourceHuggingFace,
            withGguf: true);
        var localGgufModel = MakeDescriptor("gguf/Muse-Glimmer-1.5-30B-Q4_K_M", "muse-glimmer", 18_500_000_000L, new[] { @"D:\LLMs\Muse-Glimmer-1.5-30B-Q4_K_M.gguf" }, GgufModelCatalog.SourceLocalGguf);

        var activeCustomStandalone = new ActiveModelSelection(
            Tag: "gguf/Active-Custom-Model",
            Digest: "sha256:active",
            Family: "qwen4exp",
            ParamSize: "35B",
            Quant: "IQ4_XS",
            SizeBytes: 20_000_000_000L,
            NativeContextLength: 131072,
            GgufPaths: new[] { @"E:\Custom\Active-Custom-Model.gguf" },
            Capabilities: ModelCapabilityFlags.SafeDefault);

        var merged = EngineSettingsPanel.MergeModelListsForDisplay(
            primaryModels: new[] { hfModelPoor },
            supplementalModels: new[] { hfModelRich, localGgufModel },
            activeModel: activeCustomStandalone,
            gpuTotalVramMb: 24576);

        Assert.Equal(3, merged.Count);
        Assert.Equal("gguf/Active-Custom-Model", merged[0].Tag);

        var mergedDs = Assert.Single(merged, m => m.Tag == "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S");
        Assert.Equal(5, mergedDs.ShardPaths.Length);
        Assert.Equal("deepseek41", mergedDs.Family);
        Assert.Equal(85_000_000_000L, mergedDs.SizeBytes);

        var dsChoice = new EngineSettingsPanel.ModelChoiceItem(mergedDs);
        Assert.Contains("HuggingFace", dsChoice.DisplayLabel);
        Assert.Contains("5 shards", dsChoice.DisplayLabel);

        string summary = EngineSettingsPanel.FormatModelCountSummary(merged);
        Assert.Contains("1 HuggingFace", summary);
        Assert.Contains("2 Local GGUF", summary);
    }

    private static OllamaModelDescriptor MakeDescriptor(
        string tag,
        string family,
        long sizeBytes,
        string[] shardPaths,
        string sourceLabel,
        bool withGguf = true)
    {
        GgufHeaderInfo? gguf = withGguf
            ? new GgufHeaderInfo(
                GgufVersion: 3,
                Architecture: family,
                Quantization: "Q4_K_M",
                BlockCount: 32,
                KvLayerCount: 32,
                HeadCount: 32,
                HeadCountKv: 8,
                HeadDimK: 128,
                HeadDimV: 128,
                ContextLength: 131072,
                ExpertCount: 0,
                ExpertUsedCount: 0,
                HasMtpTensors: false,
                HasChatTemplate: true,
                ParamBillionsEst: 8.0)
            {
                ExtraFields = new Dictionary<string, System.Text.Json.JsonElement>
                {
                    ["source"] = System.Text.Json.JsonSerializer.SerializeToElement(sourceLabel)
                }
            }
            : null;

        return new OllamaModelDescriptor(
            Tag: tag,
            Digest: "sha256:test",
            Family: family,
            ParamSize: "8B",
            Quant: "Q4_K_M",
            SizeBytes: sizeBytes,
            NativeContextLength: 131072,
            ShardPaths: shardPaths,
            ShardDigests: new[] { "sha256:test" },
            Capabilities: ModelCapabilityFlags.SafeDefault,
            Gguf: gguf,
            AutoSlotPreview: SlotConfig.DefaultAuto);
    }
}
