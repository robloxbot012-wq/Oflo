using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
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
            // Remove any junctions first so Directory.Delete does not choke on reparse points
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
                {
                    di.Delete();
                }
                else
                {
                    DeleteDirectoryTreeSafe(sub);
                }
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
        uint fileType = 15, // Q4_K_M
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

    private static void WriteOllamaManifestAndBlob(
        string ollamaModelsRoot,
        string manifestRelPath,
        string shaHex,
        byte[] ggufHeader,
        long blobBytes,
        bool useV2Dir = false)
    {
        string manifestsDir = Path.Combine(ollamaModelsRoot, useV2Dir ? "manifests-v2" : "manifests");
        string blobsDir = Path.Combine(ollamaModelsRoot, "blobs");
        Directory.CreateDirectory(blobsDir);

        string blobPath = Path.Combine(blobsDir, $"sha256-{shaHex}");
        WriteSizedFile(blobPath, ggufHeader, blobBytes);

        string manifestPath = Path.Combine(manifestsDir, manifestRelPath.Replace('/', Path.DirectorySeparatorChar));
        Directory.CreateDirectory(Path.GetDirectoryName(manifestPath)!);
        string manifestJson =
            "{\n" +
            "  \"schemaVersion\": 2,\n" +
            "  \"layers\": [\n" +
            $"    {{ \"mediaType\": \"application/vnd.ollama.image.model\", \"digest\": \"sha256:{shaHex}\", \"size\": {blobBytes} }}\n" +
            "  ]\n" +
            "}\n";
        File.WriteAllText(manifestPath, manifestJson, Encoding.UTF8);
    }

    // =========================================================================
    // 1. Ollama offline discovery across all roots + online merge/dedupe
    // =========================================================================

    [Fact]
    public void OllamaOfflineDiscovery_ScansAllRootsAndParsesManifestsWithoutRunningDaemon()
    {
        var (store, stateDir, home, localApp, appData, driveD) = CreateSandbox();

        string envOllamaDir = Path.Combine(_root, "env-ollama-models");
        string cfgOllamaDir = Path.Combine(_root, "cfg-ollama-models");
        string homeOllamaDir = Path.Combine(home, ".ollama", "models");
        string localAppOllamaDir = Path.Combine(localApp, "Ollama", "models");
        string driveDOllamaDir = Path.Combine(driveD, "ollama", "models");

        store.Save(store.Load() with { OllamaModelsDir = cfgOllamaDir }, projectCompatFiles: false);

        WriteOllamaManifestAndBlob(
            envOllamaDir, "registry.ollama.ai/library/qwen3/8b", "1111aaaa",
            BuildSyntheticGguf("qwen3", "Qwen3-8B-Instruct", 40960, fileType: 15),
            SeventeenMb);

        WriteOllamaManifestAndBlob(
            cfgOllamaDir, "registry.ollama.ai/library/llama3.2/3b", "2222bbbb",
            BuildSyntheticGguf("llama", "Llama-3.2-3B-Instruct", 131072, fileType: 15, version: 2),
            SeventeenMb);

        WriteOllamaManifestAndBlob(
            homeOllamaDir, "ollama.com/library/gemma3/12b", "3333cccc",
            BuildSyntheticGguf("gemma", "Gemma-3-12B-IT", 8192, fileType: 15),
            SeventeenMb, useV2Dir: true);

        WriteOllamaManifestAndBlob(
            localAppOllamaDir, "registry.ollama.ai/library/qwen4exp/35b", "4444dddd",
            BuildSyntheticGguf("qwen4exp", "Qwen4-Exp-35B-A3B", 262144, fileType: 30, expertCount: 64, expertUsedCount: 8, nextnPredictLayers: 1),
            SeventeenMb);

        WriteOllamaManifestAndBlob(
            driveDOllamaDir, "hf.co/bartowski/Muse-Glimmer/Q4_K_M", "5555eeee",
            BuildSyntheticGguf("muse-glimmer", "Muse-Glimmer-1.5-30B", 131072, fileType: 15, expertCount: 128, expertUsedCount: 8),
            SeventeenMb);

        var catalog = new OllamaCatalogService(store)
        {
            EnvVarOverride = BuildEnv(home, localApp, appData, new Dictionary<string, string>
            {
                ["OLLAMA_MODELS"] = envOllamaDir
            }),
            FixedDriveRootsOverride = () => new[] { driveD },
            TagsApiBaseUrlOverride = "http://127.0.0.1:1", // Ollama explicitly stopped/unreachable
            CatalogCachePathOverride = Path.Combine(stateDir, "cache.json"),
            GpuTotalVramMbProbeOverride = () => 24576
        };

        var models = catalog.ScanInstalledModels(24576, modelsDirOverride: null, forceRefresh: false);

        Assert.Equal(5, models.Count);

        var qwen3 = Assert.Single(models, m => m.Tag == "qwen3:8b");
        Assert.Equal("qwen3", qwen3.Family);
        Assert.Equal(40960, qwen3.NativeContextLength);
        Assert.Equal("Q4_K_M", qwen3.Quant);
        Assert.Equal(OllamaCatalogService.SourceOllama, OllamaCatalogService.ResolveModelSource(qwen3));
        Assert.Equal("Qwen3-8B-Instruct", OllamaCatalogService.ResolveGeneralName(qwen3));

        var llama = Assert.Single(models, m => m.Tag == "llama3.2:3b");
        Assert.Equal("llama", llama.Family);
        Assert.Equal(131072, llama.NativeContextLength);
        Assert.Equal(2u, llama.Gguf!.GgufVersion);

        var gemma = Assert.Single(models, m => m.Tag == "gemma3:12b");
        Assert.Equal("gemma", gemma.Family);
        Assert.Equal(8192, gemma.NativeContextLength);

        var qwen4 = Assert.Single(models, m => m.Tag == "qwen4exp:35b");
        Assert.Equal("qwen4exp", qwen4.Family);
        Assert.Equal(262144, qwen4.NativeContextLength);
        Assert.Equal("IQ4_XS", qwen4.Quant);
        Assert.True(qwen4.Capabilities.IsMoe);
        Assert.True(qwen4.Capabilities.SupportsDraftMtp);

        var muse = Assert.Single(models, m => m.Tag == "hf.co/bartowski/Muse-Glimmer:Q4_K_M");
        Assert.Equal("muse-glimmer", muse.Family);
        Assert.Equal(131072, muse.NativeContextLength);
        Assert.True(muse.Capabilities.IsMoe);
    }

    [Fact]
    public void OllamaOnlineMerge_DedupesLatestAliasAndPreservesStandaloneHuggingFaceGgufs()
    {
        var (store, stateDir, home, localApp, appData, driveD) = CreateSandbox();
        string homeOllamaDir = Path.Combine(home, ".ollama", "models");
        WriteOllamaManifestAndBlob(
            homeOllamaDir, "registry.ollama.ai/library/qwen3/latest", "aaaa1111",
            BuildSyntheticGguf("qwen3", "Qwen3-8B", 32768, fileType: 15),
            SeventeenMb);

        // Also place a standalone GGUF on DriveD:\models
        string standalonePath = Path.Combine(driveD, "models", "Muse-Glimmer-1.5-30B-Q4_K_M.gguf");
        WriteSizedFile(
            standalonePath,
            BuildSyntheticGguf("muse-glimmer", "Muse-Glimmer-1.5-30B", 131072, fileType: 15),
            SeventeenMb);

        using var mockOllama = new MiniHttpServer((method, path) =>
        {
            if (method == "GET" && path == "/api/tags")
            {
                return (200, "{\"models\":[" +
                    "{\"name\":\"qwen3\",\"size\":17825792,\"digest\":\"sha256:aaaa1111\",\"details\":{\"family\":\"qwen3\",\"parameter_size\":\"8B\",\"quantization_level\":\"Q4_K_M\"}}," +
                    "{\"name\":\"codellama:7b\",\"size\":4000000000,\"digest\":\"sha256:bbbb2222\",\"details\":{\"family\":\"llama\",\"parameter_size\":\"7B\",\"quantization_level\":\"Q4_0\"}}" +
                    "]}");
            }
            return (404, "{}");
        });

        var catalog = new OllamaCatalogService(store)
        {
            EnvVarOverride = BuildEnv(home, localApp, appData),
            FixedDriveRootsOverride = () => new[] { driveD },
            TagsApiBaseUrlOverride = mockOllama.BaseUrl,
            CatalogCachePathOverride = Path.Combine(stateDir, "cache.json"),
            GpuTotalVramMbProbeOverride = () => 24576
        };

        var models = catalog.ScanInstalledModels(24576, modelsDirOverride: null, forceRefresh: false);

        // Must have qwen3:latest (deduped with live "qwen3"), codellama:7b (live), and gguf/Muse-Glimmer (standalone)
        Assert.Equal(3, models.Count);
        var qwen3 = Assert.Single(models, m => m.Tag.StartsWith("qwen3", StringComparison.OrdinalIgnoreCase));
        Assert.Single(qwen3.ShardPaths);
        Assert.Contains(models, m => m.Tag == "codellama:7b");
        var muse = Assert.Single(models, m => m.Tag == "gguf/Muse-Glimmer-1.5-30B-Q4_K_M");
        Assert.Equal(OllamaCatalogService.SourceLocalGguf, OllamaCatalogService.ResolveModelSource(muse));
    }

    // =========================================================================
    // 2. Hugging Face Hub snapshots, symlinks/junctions, cycle protection, no raw blobs
    // =========================================================================

    [Fact]
    public void HuggingFaceHubSnapshots_DiscoversSnapshotsDeduplicatesBlobsAndSurvivesCircularJunction()
    {
        var (store, stateDir, home, localApp, appData, driveD) = CreateSandbox();

        string hfHub = Path.Combine(home, ".cache", "huggingface", "hub");
        string repoDir = Path.Combine(hfHub, "models--bartowski--Qwen3-30B-A3B-GGUF");
        string blobsDir = Path.Combine(repoDir, "blobs");
        string snap1 = Path.Combine(repoDir, "snapshots", "1111111111111111111111111111111111111111");
        string snap2 = Path.Combine(repoDir, "snapshots", "2222222222222222222222222222222222222222");
        Directory.CreateDirectory(blobsDir);
        Directory.CreateDirectory(snap1);
        Directory.CreateDirectory(snap2);

        byte[] ggufHeader = BuildSyntheticGguf(
            arch: "qwen3",
            generalName: "Qwen3-30B-A3B-Instruct",
            contextLength: 131072,
            fileType: 15,
            expertCount: 128,
            expertUsedCount: 8,
            sizeLabel: "30B-A3B");

        string rawBlob = Path.Combine(blobsDir, "99887766554433221100");
        WriteSizedFile(rawBlob, ggufHeader, SeventeenMb);
        // Even if someone left a .gguf file inside blobs/, blobs/ must be skipped!
        WriteSizedFile(Path.Combine(blobsDir, "should-not-duplicate.gguf"), ggufHeader, SeventeenMb);

        string link1 = Path.Combine(snap1, "Qwen3-30B-A3B-Q4_K_M.gguf");
        string link2 = Path.Combine(snap2, "Qwen3-30B-A3B-Q4_K_M.gguf");
        TryCreateSymlinkOrCopy(link1, rawBlob);
        TryCreateSymlinkOrCopy(link2, rawBlob);

        // Create a circular NTFS directory junction inside snap1 pointing back to repoDir (works without admin!)
        string loopJunction = Path.Combine(snap1, "circular_loop_dir");
        TryCreateDirectoryJunction(loopJunction, repoDir);

        // Also test HF_HOME env var with a separate model
        string customHfHome = Path.Combine(_root, "custom-hf-home");
        string hfHomeSnap = Path.Combine(customHfHome, "hub", "models--org--CustomHFModel", "snapshots", "abcdef123456");
        WriteSizedFile(
            Path.Combine(hfHomeSnap, "CustomHF-14B-Q8_0.gguf"),
            BuildSyntheticGguf("qwen3", "CustomHF-14B", 65536, fileType: 7),
            SeventeenMb);

        // Also test HUGGINGFACE_HUB_CACHE env var
        string customHubCache = Path.Combine(_root, "custom-hub-cache");
        string hubCacheSnap = Path.Combine(customHubCache, "models--meta--Llama-3.3-70B-GGUF", "snapshots", "fedcba654321");
        WriteSizedFile(
            Path.Combine(hubCacheSnap, "model.gguf"), // Generic filename -> must disambiguate via repo name!
            BuildSyntheticGguf("llama", "Llama-3.3-70B-Instruct", 131072, fileType: 15),
            SeventeenMb + 1024);

        var catalog = new OllamaCatalogService(store)
        {
            EnvVarOverride = BuildEnv(home, localApp, appData, new Dictionary<string, string>
            {
                ["HF_HOME"] = customHfHome,
                ["HUGGINGFACE_HUB_CACHE"] = customHubCache
            }),
            FixedDriveRootsOverride = () => new[] { driveD },
            TagsApiBaseUrlOverride = "http://127.0.0.1:1",
            CatalogCachePathOverride = Path.Combine(stateDir, "cache.json"),
            GpuTotalVramMbProbeOverride = () => 24576
        };

        var models = catalog.ScanInstalledModels(24576, modelsDirOverride: null, forceRefresh: false);

        // Exactly 3 models: Qwen3-30B-A3B (deduped across 2 snapshots & blobs skipped), CustomHF-14B, Llama-3.3-70B-GGUF-model
        Assert.Equal(3, models.Count);
        Assert.DoesNotContain(models, m => m.Tag.Contains("should-not-duplicate", StringComparison.OrdinalIgnoreCase));

        var qwen3 = Assert.Single(models, m => m.Tag == "gguf/Qwen3-30B-A3B-Q4_K_M");
        Assert.Equal(SeventeenMb, qwen3.SizeBytes);
        Assert.Equal(OllamaCatalogService.SourceHuggingFace, OllamaCatalogService.ResolveModelSource(qwen3));
        Assert.Equal("30B-A3B", qwen3.ParamSize);
        Assert.Equal("Qwen3-30B-A3B-Instruct", OllamaCatalogService.ResolveGeneralName(qwen3));

        var customHf = Assert.Single(models, m => m.Tag == "gguf/CustomHF-14B-Q8_0");
        Assert.Equal(OllamaCatalogService.SourceHuggingFace, OllamaCatalogService.ResolveModelSource(customHf));
        Assert.Equal("Q8_0", customHf.Quant);

        var genericNamed = Assert.Single(models, m => m.Tag.Contains("Llama-3.3-70B-GGUF", StringComparison.OrdinalIgnoreCase));
        Assert.Equal(OllamaCatalogService.SourceHuggingFace, OllamaCatalogService.ResolveModelSource(genericNamed));
        Assert.Equal("llama", genericNamed.Family);
    }

    // =========================================================================
    // 3. 5-shard deepseek41 grouping, ordering, summed size & MLA/MoE metadata
    // =========================================================================

    [Fact]
    public void MultiShardDeepSeek41_GroupsFiveShardsInOrderWithExactSummedSizeAndMetadata()
    {
        var (store, stateDir, home, localApp, appData, driveD) = CreateSandbox();

        string dsDir = Path.Combine(driveD, "models", "DeepSeek-V4.1-Flash-1214-UD-IQ1_S", "UD-IQ1_S");
        Directory.CreateDirectory(dsDir);

        byte[] shard1Header = BuildSyntheticGguf(
            arch: "deepseek41",
            generalName: "DeepSeek-V4.1-Flash-1214",
            contextLength: 163840,
            fileType: 24, // IQ1_S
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

        // Write shards deliberately out of order to prove numeric/lexicographic shard ordering
        int[] writeOrder = { 3, 1, 5, 2, 4 };
        foreach (int idx in writeOrder)
        {
            string shardPath = Path.Combine(dsDir, $"DeepSeek-V4.1-Flash-1214-UD-IQ1_S-{idx:00000}-of-00005.gguf");
            WriteSizedFile(shardPath, idx == 1 ? shard1Header : minimalGgufMagic, shardSizes[idx - 1]);
        }

        // Companion mmproj and incomplete temp file in the exact same directory MUST be skipped!
        WriteSizedFile(Path.Combine(dsDir, "mmproj-BF16.gguf"), minimalGgufMagic, SeventeenMb);
        WriteSizedFile(Path.Combine(dsDir, "DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00005-of-00005.gguf.incomplete"), minimalGgufMagic, SeventeenMb);

        var catalog = new OllamaCatalogService(store)
        {
            EnvVarOverride = BuildEnv(home, localApp, appData),
            FixedDriveRootsOverride = () => new[] { driveD },
            TagsApiBaseUrlOverride = "http://127.0.0.1:1",
            CatalogCachePathOverride = Path.Combine(stateDir, "cache.json"),
            GpuTotalVramMbProbeOverride = () => 24576
        };

        var models = catalog.ScanInstalledModels(24576, modelsDirOverride: null, forceRefresh: false);

        var ds = Assert.Single(models);
        Assert.Equal("gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S", ds.Tag);
        Assert.Equal(5, ds.ShardPaths.Length);
        for (int i = 0; i < 5; i++)
        {
            Assert.EndsWith($"-{i + 1:00000}-of-00005.gguf", ds.ShardPaths[i], StringComparison.OrdinalIgnoreCase);
        }

        Assert.Equal(shardSizes.Sum(), ds.SizeBytes);
        Assert.Equal("deepseek41", ds.Family);
        Assert.Equal("IQ1_S", ds.Quant);
        Assert.Equal(163840, ds.NativeContextLength);
        Assert.NotNull(ds.Gguf);
        Assert.Equal("deepseek41", ds.Gguf!.Architecture);
        Assert.Equal(61, ds.Gguf.BlockCount);
        Assert.Equal(7168, ds.Gguf.EmbeddingLength);
        Assert.Equal(256, ds.Gguf.ExpertCount);
        Assert.Equal(8, ds.Gguf.ExpertUsedCount);
        Assert.Equal(1, ds.Gguf.ExpertSharedCount);
        Assert.Equal(3, ds.Gguf.LeadingDenseBlockCount);
        Assert.Equal(512, ds.Gguf.KvLoraRank);
        Assert.Equal(192, ds.Gguf.HeadDimK);
        Assert.Equal(128, ds.Gguf.HeadDimV);
        Assert.True(ds.Capabilities.IsMoe);
        Assert.True(ds.Capabilities.CanStageForLlamaServer);
        Assert.Equal("DeepSeek-V4.1-Flash-1214", OllamaCatalogService.ResolveGeneralName(ds));
        Assert.Equal(OllamaCatalogService.SourceLocalGguf, OllamaCatalogService.ResolveModelSource(ds));
    }

    // =========================================================================
    // 4. Non-LLM filtering: mmproj, .part/.tmp/.incomplete/.download, <16MB, bad magic, skipped dirs
    // =========================================================================

    [Fact]
    public void NonLlmFiltering_RejectsMmprojPartialFilesSmallFilesBadMagicAndSkippedSystemDirs()
    {
        var (store, stateDir, home, localApp, appData, driveD) = CreateSandbox();
        string modelsDir = Path.Combine(driveD, "models");
        Directory.CreateDirectory(modelsDir);

        byte[] validHeader = BuildSyntheticGguf("llama", "Valid-Llama-8B", 32768, fileType: 15);
        byte[] badMagicHeader = Encoding.ASCII.GetBytes("NOT_A_GGUF_FILE_HEADER_1234567890");

        // The ONE valid LLM file
        WriteSizedFile(Path.Combine(modelsDir, "Valid-Llama-8B-Q4_K_M.gguf"), validHeader, SeventeenMb);

        // Files that MUST all be rejected
        WriteSizedFile(Path.Combine(modelsDir, "mmproj-model-f16.gguf"), validHeader, SeventeenMb);
        WriteSizedFile(Path.Combine(modelsDir, "Qwen-VL-mmproj-BF16.gguf"), validHeader, SeventeenMb);
        WriteSizedFile(Path.Combine(modelsDir, "adapter-lora-f16.gguf"), validHeader, SeventeenMb);
        WriteSizedFile(Path.Combine(modelsDir, "lora-coder.gguf"), validHeader, SeventeenMb);
        WriteSizedFile(Path.Combine(modelsDir, "partial.gguf.part"), validHeader, SeventeenMb);
        WriteSizedFile(Path.Combine(modelsDir, "temp.gguf.tmp"), validHeader, SeventeenMb);
        WriteSizedFile(Path.Combine(modelsDir, "downloading.gguf.incomplete"), validHeader, SeventeenMb);
        WriteSizedFile(Path.Combine(modelsDir, "inprogress.incomplete.gguf"), validHeader, SeventeenMb);
        WriteSizedFile(Path.Combine(modelsDir, "browser.gguf.download"), validHeader, SeventeenMb);
        WriteSizedFile(Path.Combine(modelsDir, ".download"), validHeader, SeventeenMb);
        WriteSizedFile(Path.Combine(modelsDir, "too-small-15mb.gguf"), validHeader, SixteenMb - 4096);
        WriteSizedFile(Path.Combine(modelsDir, "bad-magic-17mb.gguf"), badMagicHeader, SeventeenMb);

        // Files inside excluded system/dev directories MUST be skipped
        foreach (string skippedDir in new[] { ".git", ".venv", "node_modules", "Windows", "Program Files" })
        {
            WriteSizedFile(Path.Combine(modelsDir, skippedDir, $"hidden-in-{skippedDir.Replace(" ", "")}.gguf"), validHeader, SeventeenMb);
        }

        var catalog = new OllamaCatalogService(store)
        {
            EnvVarOverride = BuildEnv(home, localApp, appData),
            FixedDriveRootsOverride = () => new[] { driveD },
            TagsApiBaseUrlOverride = "http://127.0.0.1:1",
            CatalogCachePathOverride = Path.Combine(stateDir, "cache.json"),
            GpuTotalVramMbProbeOverride = () => 24576
        };

        var models = catalog.ScanInstalledModels(24576, modelsDirOverride: null, forceRefresh: false);

        var only = Assert.Single(models);
        Assert.Equal("gguf/Valid-Llama-8B-Q4_K_M", only.Tag);
    }

    // =========================================================================
    // 5. Generalized roots + deduplication (LM Studio, Downloads, Cluster cache, AI/models, LLMs, custom)
    // =========================================================================

    [Fact]
    public void GeneralizedRootsAndDeduplication_FindsAllStoresAndDedupesDownloadsCopy()
    {
        var (store, stateDir, home, localApp, appData, driveD) = CreateSandbox();
        string customDir = Path.Combine(_root, "my-custom-ggufs");

        byte[] hdrA = BuildSyntheticGguf("qwen3", "Qwen3-14B", 32768, fileType: 15);
        byte[] hdrB = BuildSyntheticGguf("llama", "Llama-3-8B", 8192, fileType: 15);
        byte[] hdrC = BuildSyntheticGguf("gemma", "Gemma-2-9B", 8192, fileType: 15);
        byte[] hdrD = BuildSyntheticGguf("muse-glimmer", "Muse-Glimmer-30B", 131072, fileType: 15);
        byte[] hdrE = BuildSyntheticGguf("qwen4exp", "Qwen4-Exp", 262144, fileType: 30);
        byte[] hdrF = BuildSyntheticGguf("llama", "ClusterCached-7B", 32768, fileType: 15);
        byte[] hdrG = BuildSyntheticGguf("qwen3", "CustomDir-4B", 32768, fileType: 7);

        string lmStudioCacheModel = Path.Combine(home, ".cache", "lm-studio", "models", "org", "LmCache-14B-Q4_K_M.gguf");
        string lmStudioDotModel = Path.Combine(home, ".lmstudio", "models", "org", "LmDot-8B-Q4_K_M.gguf");
        string downloadsUnique = Path.Combine(home, "Downloads", "Gemma-2-9B-Q4_K_M.gguf");
        string downloadsDuplicate = Path.Combine(home, "Downloads", "Muse-Glimmer-30B-Q4_K_M.gguf");
        string dedicatedAiModel = Path.Combine(driveD, "AI", "models", "Muse-Glimmer-30B-Q4_K_M.gguf");
        string llmsDirModel = Path.Combine(driveD, "LLMs", "Qwen4-Exp-IQ4_XS.gguf");
        string clusterCacheModel = Path.Combine(driveD, "OfloClusterWorker", "model-cache", "ClusterCached-7B-Q4_K_M.gguf");
        string customDirModel = Path.Combine(customDir, "CustomDir-4B-Q8_0.gguf");

        WriteSizedFile(lmStudioCacheModel, hdrA, SeventeenMb);
        WriteSizedFile(lmStudioDotModel, hdrB, SeventeenMb);
        WriteSizedFile(downloadsUnique, hdrC, SeventeenMb);
        WriteSizedFile(downloadsDuplicate, hdrD, SeventeenMb); // Duplicate of dedicatedAiModel!
        WriteSizedFile(dedicatedAiModel, hdrD, SeventeenMb);
        WriteSizedFile(llmsDirModel, hdrE, SeventeenMb);
        WriteSizedFile(clusterCacheModel, hdrF, SeventeenMb);
        WriteSizedFile(customDirModel, hdrG, SeventeenMb);

        var catalog = new OllamaCatalogService(store)
        {
            EnvVarOverride = BuildEnv(home, localApp, appData, new Dictionary<string, string>
            {
                ["OFLO_MODELS_DIR"] = customDir
            }),
            FixedDriveRootsOverride = () => new[] { driveD },
            TagsApiBaseUrlOverride = "http://127.0.0.1:1",
            CatalogCachePathOverride = Path.Combine(stateDir, "cache.json"),
            GpuTotalVramMbProbeOverride = () => 24576
        };

        var models = catalog.ScanInstalledModels(24576, modelsDirOverride: null, forceRefresh: false);

        Assert.Equal(7, models.Count);
        Assert.Contains(models, m => m.Tag == "gguf/LmCache-14B-Q4_K_M");
        Assert.Contains(models, m => m.Tag == "gguf/LmDot-8B-Q4_K_M");
        Assert.Contains(models, m => m.Tag == "gguf/Gemma-2-9B-Q4_K_M");
        Assert.Contains(models, m => m.Tag == "gguf/Qwen4-Exp-IQ4_XS");
        Assert.Contains(models, m => m.Tag == "gguf/ClusterCached-7B-Q4_K_M");
        Assert.Contains(models, m => m.Tag == "gguf/CustomDir-4B-Q8_0");

        // Duplicate copy in Downloads vs DriveD:\AI\models must deduplicate to ONE entry preferring dedicated store
        var muse = Assert.Single(models, m => m.Tag == "gguf/Muse-Glimmer-30B-Q4_K_M");
        Assert.Equal(Path.GetFullPath(dedicatedAiModel), muse.ShardPaths[0], StringComparer.OrdinalIgnoreCase);
    }

    // =========================================================================
    // 6. Binary GGUF v2/v3 parser safety on corrupt, truncated & locked files
    // =========================================================================

    [Fact]
    public void ReadGgufHeaderSafe_ParsesAllTargetArchitecturesAndHandlesTruncatedCorruptAndLockedFiles()
    {
        // Hybrid SSM + MTP GGUF v3 (qwen4exp)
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
            var info = OllamaCatalogService.ReadGgufHeaderSafe(ms, totalModelBytes: 20_000_000_000L, sourceLabel: OllamaCatalogService.SourceHuggingFace);
            Assert.NotNull(info);
            Assert.Equal("qwen4exp", info!.Architecture);
            Assert.Equal(262144, info.ContextLength);
            Assert.Equal("IQ4_XS", info.Quantization);
            Assert.Equal(8, info.BlockCount);
            Assert.Equal(2, info.KvLayerCount); // 2 full attn_k layers out of 8
            Assert.True(info.HasMtpTensors);
            Assert.True(info.ParamBillionsEst > 30.0); // Multi-shard/total-size aware (~34.8B)
            Assert.Equal("Qwen4-Exp-Hybrid", OllamaCatalogService.ResolveGeneralName(info));
        }

        // Truncated file (12 bytes) -> null, no throw
        string truncPath = Path.Combine(_root, "truncated.gguf");
        File.WriteAllBytes(truncPath, new byte[] { (byte)'G', (byte)'G', (byte)'U', (byte)'F', 3, 0, 0, 0, 1, 0, 0, 0 });
        Assert.Null(OllamaCatalogService.ReadGgufHeaderSafe(truncPath));

        // Corrupt GGUF with giant bogus array count -> null immediately (no hang / OOM!)
        string corruptPath = Path.Combine(_root, "corrupt-array.gguf");
        using (var ms = new MemoryStream())
        using (var bw = new BinaryWriter(ms))
        {
            bw.Write(0x46554747u); // GGUF
            bw.Write(3u);          // v3
            bw.Write(0UL);         // 0 tensors
            bw.Write(1UL);         // 1 KV
            WriteGgufString(bw, "tokenizer.ggml.tokens");
            bw.Write(9u);          // array
            bw.Write(8u);          // string
            bw.Write(ulong.MaxValue); // malicious count!
            File.WriteAllBytes(corruptPath, ms.ToArray());
        }
        Assert.Null(OllamaCatalogService.ReadGgufHeaderSafe(corruptPath));

        // Exclusively locked file -> returns null & HasGgufMagicHeader returns false without throwing
        string lockedPath = Path.Combine(_root, "locked.gguf");
        WriteSizedFile(lockedPath, qwen4Bytes, SeventeenMb);
        using (var lockStream = new FileStream(lockedPath, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
        {
            Assert.False(OllamaCatalogService.HasGgufMagicHeader(lockedPath));
            Assert.Null(OllamaCatalogService.ReadGgufHeaderSafe(lockedPath));
        }
    }

    // =========================================================================
    // 7. EnvironmentDiscoveryService multi-root detection + 9-item contract
    // =========================================================================

    [Fact]
    public void EnvironmentDiscoveryService_DetectsMultiDriveOllamaAndHfRootsWhilePreservingNineItems()
    {
        var (store, _, home, localApp, appData, driveD) = CreateSandbox();

        string driveDOllama = Path.Combine(driveD, "ollama", "models");
        WriteOllamaManifestAndBlob(
            driveDOllama, "registry.ollama.ai/library/qwen3/8b", "9999aaaa",
            BuildSyntheticGguf("qwen3", "Qwen3-8B", 32768),
            SeventeenMb);

        string aiModels = Path.Combine(driveD, "AI", "models");
        string hfHome = Path.Combine(_root, "env-hf-home");
        Directory.CreateDirectory(aiModels);
        Directory.CreateDirectory(Path.Combine(hfHome, "hub"));

        var discovery = new EnvironmentDiscoveryService(store)
        {
            EnvVarOverride = BuildEnv(home, localApp, appData, new Dictionary<string, string>
            {
                ["HF_HOME"] = hfHome
            }),
            FixedDriveRootsOverride = () => new[] { driveD }
        };

        var report = discovery.Discover(AppSettings.Default);
        Assert.Equal(9, report.Items.Count);

        var ollamaItem = Assert.Single(report.Items, i => i.Id == "ollama_models");
        Assert.Equal(DiscoveryStatus.Verified, ollamaItem.Status);
        Assert.Equal(Path.GetFullPath(driveDOllama), ollamaItem.Path, StringComparer.OrdinalIgnoreCase);

        var ggufRoots = discovery.DiscoverHuggingFaceAndGgufRoots();
        Assert.Contains(ggufRoots, p => p.Equals(Path.GetFullPath(aiModels), StringComparison.OrdinalIgnoreCase));
        Assert.Contains(ggufRoots, p => p.Equals(Path.GetFullPath(Path.Combine(hfHome, "hub")), StringComparison.OrdinalIgnoreCase));
    }

    // =========================================================================
    // 8. EngineSettingsPanel Host/Cluster model list merging & source display
    // =========================================================================

    [Fact]
    public void EngineSettingsPanel_MergeModelListsForDisplay_PreservesOllamaHuggingFaceAndStandaloneGgufs()
    {
        var ollamaModel = MakeDescriptor("qwen3:8b", "qwen3", 5_200_000_000L, new[] { @"C:\ollama\blobs\sha256-1" }, OllamaCatalogService.SourceOllama);
        var hfModelPoor = MakeDescriptor("gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S", "unknown", 0, Array.Empty<string>(), OllamaCatalogService.SourceHuggingFace, withGguf: false);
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
            OllamaCatalogService.SourceHuggingFace,
            withGguf: true);
        var localGgufModel = MakeDescriptor("gguf/Muse-Glimmer-1.5-30B-Q4_K_M", "muse-glimmer", 18_500_000_000L, new[] { @"D:\LLMs\Muse-Glimmer-1.5-30B-Q4_K_M.gguf" }, OllamaCatalogService.SourceLocalGguf);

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
            primaryModels: new[] { ollamaModel, hfModelPoor },
            supplementalModels: new[] { hfModelRich, localGgufModel },
            activeModel: activeCustomStandalone,
            gpuTotalVramMb: 24576);

        Assert.Equal(4, merged.Count);
        // Active standalone GGUF preserved and ordered first
        Assert.Equal("gguf/Active-Custom-Model", merged[0].Tag);

        // Duplicate DeepSeek entry merged keeping the richer 5-shard GGUF descriptor
        var mergedDs = Assert.Single(merged, m => m.Tag == "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S");
        Assert.Equal(5, mergedDs.ShardPaths.Length);
        Assert.Equal("deepseek41", mergedDs.Family);
        Assert.Equal(85_000_000_000L, mergedDs.SizeBytes);

        // All sources represented cleanly in UI labels & count summary
        var dsChoice = new EngineSettingsPanel.ModelChoiceItem(mergedDs);
        Assert.Contains("HuggingFace", dsChoice.DisplayLabel);
        Assert.Contains("5 shards", dsChoice.DisplayLabel);

        string summary = EngineSettingsPanel.FormatModelCountSummary(merged);
        Assert.Contains("1 Ollama", summary);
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

    private static void TryCreateSymlinkOrCopy(string linkPath, string targetPath)
    {
        try
        {
            File.CreateSymbolicLink(linkPath, targetPath);
            if (File.Exists(linkPath)) return;
        }
        catch { }

        File.Copy(targetPath, linkPath, overwrite: true);
    }

    private static void TryCreateDirectoryJunction(string junctionPath, string targetDir)
    {
        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = "cmd.exe",
                Arguments = $"/c mklink /J \"{junctionPath}\" \"{targetDir}\"",
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            };
            using var p = Process.Start(psi);
            p?.WaitForExit(3000);
        }
        catch { }
    }

    private sealed class MiniHttpServer : IDisposable
    {
        private readonly TcpListener _listener;
        private readonly CancellationTokenSource _cts = new();
        private readonly Func<string, string, (int Status, string Body)> _handler;

        public string BaseUrl { get; }

        public MiniHttpServer(Func<string, string, (int Status, string Body)> handler)
        {
            _handler = handler;
            _listener = new TcpListener(IPAddress.Loopback, 0);
            _listener.Start();
            int port = ((IPEndPoint)_listener.LocalEndpoint).Port;
            BaseUrl = $"http://127.0.0.1:{port}";
            _ = Task.Run(AcceptLoopAsync);
        }

        private async Task AcceptLoopAsync()
        {
            while (!_cts.IsCancellationRequested)
            {
                try
                {
                    using var client = await _listener.AcceptTcpClientAsync(_cts.Token);
                    using var stream = client.GetStream();
                    var buf = new byte[8192];
                    int read = await stream.ReadAsync(buf, _cts.Token);
                    if (read <= 0) continue;
                    string reqText = Encoding.UTF8.GetString(buf, 0, read);
                    string firstLine = reqText.Split("\r\n", StringSplitOptions.None)[0];
                    var parts = firstLine.Split(' ', StringSplitOptions.RemoveEmptyEntries);
                    string method = parts.Length > 0 ? parts[0] : "GET";
                    string path = parts.Length > 1 ? parts[1] : "/";

                    var (status, body) = _handler(method, path);
                    byte[] bodyBytes = Encoding.UTF8.GetBytes(body);
                    string resp =
                        $"HTTP/1.1 {status} OK\r\n" +
                        "Content-Type: application/json\r\n" +
                        $"Content-Length: {bodyBytes.Length}\r\n" +
                        "Connection: close\r\n\r\n";
                    byte[] headerBytes = Encoding.ASCII.GetBytes(resp);
                    await stream.WriteAsync(headerBytes, _cts.Token);
                    await stream.WriteAsync(bodyBytes, _cts.Token);
                    await stream.FlushAsync(_cts.Token);
                }
                catch
                {
                    if (_cts.IsCancellationRequested) break;
                }
            }
        }

        public void Dispose()
        {
            try { _cts.Cancel(); } catch { }
            try { _listener.Stop(); } catch { }
            _cts.Dispose();
        }
    }
}
