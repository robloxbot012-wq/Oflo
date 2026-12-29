using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Services.Collectors;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class OfloV21CoreTests : IDisposable
{
    private readonly string _root;

    public OfloV21CoreTests()
    {
        _root = Path.Combine(Path.GetTempPath(), $"oflo-v21-tests-{Guid.NewGuid():N}");
        Directory.CreateDirectory(_root);
    }

    public void Dispose()
    {
        try { if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true); } catch { }
    }

    private (OfloConfigStore Store, string StateDir, string RepoDir, string HomeDir) CreateIsolatedEnv()
    {
        string homeDir = Path.Combine(_root, "home-" + Guid.NewGuid().ToString("N")[..8]);
        string stateDir = Path.Combine(homeDir, "local-aide", "state");
        string repoDir = Path.Combine(_root, "repo-" + Guid.NewGuid().ToString("N")[..8]);
        Directory.CreateDirectory(stateDir);
        Directory.CreateDirectory(repoDir);
        var store = new OfloConfigStore(stateDir, repoDir);
        return (store, stateDir, repoDir, homeDir);
    }

    // =========================================================================
    // 1. Complete Ollama / Llama Model Discovery
    // =========================================================================

    [Theory]
    [InlineData("registry.ollama.ai/library/qwen3/8b", "qwen3:8b")]
    [InlineData("registry.ollama.ai/library/qwen3/8b-500k", "qwen3:8b-500k")]
    [InlineData("registry.ollama.ai/customns/huihui-bannerlord/latest", "customns/huihui-bannerlord:latest")]
    [InlineData("ollama.com/library/qwen4-35b-a3b/iq4xs", "qwen4-35b-a3b:iq4xs")]
    [InlineData("ollama.com/huihui_ai/Qwen3.8-abliterated/latest", "huihui_ai/Qwen3.8-abliterated:latest")]
    [InlineData("hf.co/bartowski/Qwen3-30B-GGUF/Q4_K_M", "hf.co/bartowski/Qwen3-30B-GGUF:Q4_K_M")]
    [InlineData("registry.ollama.ai/library/nested/model/v2", "nested/model:v2")]
    [InlineData("localmodel/latest", "localmodel:latest")]
    [InlineData("single", "")]
    public void NormalizeTagFromRelativeManifestPath_SupportsAllRegistryLayouts(string relPath, string expected)
    {
        Assert.Equal(expected, OllamaCatalogService.NormalizeTagFromRelativeManifestPath(relPath));
    }

    [Fact]
    public void TryParseOllamaTagsPayload_RejectsNonOllamaRouterPayload()
    {
        // jstack-router or OpenAI-style response lacking size/digest
        string fake1 = "{\"data\":[{\"id\":\"qwen4\"}]}";
        Assert.False(OllamaCatalogService.TryParseOllamaTagsPayload(fake1, out _));

        string fake2 = "{\"models\":[{\"name\":\"fake-router-model\"}]}";
        Assert.False(OllamaCatalogService.TryParseOllamaTagsPayload(fake2, out _));

        string real = "{\"models\":[{\"name\":\"C:\\\\Users\\\\TestUser\\\\.ollama\\\\models\\\\blobs\\\\sha256-1bd88598\",\"size\":4683073664,\"digest\":\"sha256:bad\"},{\"name\":\"qwen3:8b\",\"size\":5200000000,\"digest\":\"sha256:abc123\",\"details\":{\"family\":\"qwen3\",\"parameter_size\":\"8B\",\"quantization_level\":\"Q4_K_M\"}}]}";
        Assert.True(OllamaCatalogService.TryParseOllamaTagsPayload(real, out var entries));
        Assert.Single(entries);
        Assert.Equal("qwen3:8b", entries[0].Tag);
        Assert.Equal("sha256:abc123", entries[0].Digest);
        Assert.Equal(5200000000L, entries[0].SizeBytes);
    }

    [Fact]
    public void ParseManifestFile_PreservesNonStandardEmbeddingManifestWithFallbackReason()
    {
        string modelsDir = Path.Combine(_root, "ollama-models");
        string manifestsRoot = Path.Combine(modelsDir, "manifests");
        string blobsRoot = Path.Combine(modelsDir, "blobs");
        string manifestPath = Path.Combine(manifestsRoot, "registry.ollama.ai", "library", "nomic-embed", "latest");
        Directory.CreateDirectory(Path.GetDirectoryName(manifestPath)!);
        Directory.CreateDirectory(blobsRoot);

        string blobPath = Path.Combine(blobsRoot, "sha256-deadbeef");
        File.WriteAllBytes(blobPath, new byte[] { 1, 2, 3, 4 }); // non-GGUF bytes

        File.WriteAllText(manifestPath, "{\n  \"schemaVersion\": 2,\n  \"layers\": [\n    { \"mediaType\": \"application/vnd.ollama.image.embed\", \"digest\": \"sha256:deadbeef\", \"size\": 4 }\n  ]\n}\n");

        var desc = OllamaCatalogService.ParseManifestFile(manifestsRoot, blobsRoot, manifestPath, 24576);
        Assert.NotNull(desc);
        Assert.Equal("nomic-embed:latest", desc!.Tag);
        Assert.False(string.IsNullOrWhiteSpace(desc.Capabilities.FallbackReason));
    }

    [Fact]
    public void ScanInstalledModels_UnionsDiskLiveApiAndPersistsCacheForOfflineFallback()
    {
        var (store, stateDir, _, _) = CreateIsolatedEnv();
        string modelsDir = Path.Combine(_root, "models-union");
        string manifestsRoot = Path.Combine(modelsDir, "manifests");
        string blobsRoot = Path.Combine(modelsDir, "blobs");
        Directory.CreateDirectory(blobsRoot);

        // Disk manifest #1: disk-only:latest
        string m1 = Path.Combine(manifestsRoot, "registry.ollama.ai", "library", "disk-only", "latest");
        Directory.CreateDirectory(Path.GetDirectoryName(m1)!);
        File.WriteAllBytes(Path.Combine(blobsRoot, "sha256-1111"), new byte[] { 0, 1, 2, 3 });
        File.WriteAllText(m1, "{\n  \"layers\": [\n    { \"mediaType\": \"application/vnd.ollama.image.model\", \"digest\": \"sha256:1111\", \"size\": 4 }\n  ]\n}\n");

        // Mock HTTP server exposing /api/tags (with extra tag missing from manifests/) and /api/show
        string showBlobPath = Path.Combine(blobsRoot, "sha256-2222");
        File.WriteAllBytes(showBlobPath, new byte[] { 9, 8, 7, 6 });

        using var server = new MiniHttpServer((method, path, _) =>
        {
            if (method == "GET" && path == "/api/tags")
            {
                return (200, "{\"models\":[" +
                    "{\"name\":\"disk-only:latest\",\"size\":4,\"digest\":\"sha256:1111\",\"details\":{\"family\":\"llama\",\"parameter_size\":\"3B\",\"quantization_level\":\"Q4_K_M\"}}," +
                    "{\"name\":\"api-only-model:27b\",\"size\":16000000000,\"digest\":\"sha256:2222\",\"details\":{\"family\":\"qwen3\",\"parameter_size\":\"27B\",\"quantization_level\":\"IQ4_XS\"}}" +
                    "]}");
            }
            if (method == "POST" && path == "/api/show")
            {
                string escapedBlob = showBlobPath.Replace("\\", "\\\\");
                return (200, "{\"modelfile\":\"FROM " + escapedBlob + "\\nPARAMETER temperature 0.7\"," +
                    "\"details\":{\"family\":\"qwen3\",\"parameter_size\":\"27B\",\"quantization_level\":\"IQ4_XS\"}," +
                    "\"model_info\":{\"qwen3.context_length\":131072}}");
            }
            return (404, "{}");
        });

        string cachePath = Path.Combine(stateDir, "ollama-catalog-cache.json");
        var catalog = new OllamaCatalogService(store)
        {
            TagsApiBaseUrlOverride = server.BaseUrl,
            CatalogCachePathOverride = cachePath,
            GpuTotalVramMbProbeOverride = () => 24576
        };

        var online = catalog.ScanInstalledModels(24576, modelsDir, forceRefresh: false);
        Assert.Equal(2, online.Count);
        var apiModel = online.Single(m => m.Tag == "api-only-model:27b");
        Assert.Equal("qwen3", apiModel.Family);
        Assert.Equal("27B", apiModel.ParamSize);
        Assert.Equal("IQ4_XS", apiModel.Quant);
        Assert.Equal(131072, apiModel.NativeContextLength);
        Assert.Contains(showBlobPath, apiModel.ShardPaths);
        Assert.True(File.Exists(cachePath));

        // Now simulate :11434 taken over by llama-server / offline Ollama -> cache must preserve api-only-model:27b
        var offlineCatalog = new OllamaCatalogService(store)
        {
            TagsApiBaseUrlOverride = "http://127.0.0.1:1",
            CatalogCachePathOverride = cachePath,
            GpuTotalVramMbProbeOverride = () => 24576,
            OllamaListRunnerOverride = _ => Task.FromResult<string?>(
                "NAME                 ID          SIZE     MODIFIED\n" +
                "cli-fallback:8b      deadbeef01  4.9 GB   2 days ago\n")
        };

        var fromCache = offlineCatalog.ScanInstalledModels(24576, modelsDir, forceRefresh: false);
        Assert.Contains(fromCache, m => m.Tag == "disk-only:latest");
        Assert.Contains(fromCache, m => m.Tag == "api-only-model:27b");
        Assert.DoesNotContain(fromCache, m => m.Tag == "cli-fallback:8b");

        // On forceRefresh = true, ollama list CLI fallback adds cli-fallback:8b
        var withCli = offlineCatalog.ScanInstalledModels(24576, modelsDir, forceRefresh: true);
        Assert.Contains(withCli, m => m.Tag == "cli-fallback:8b");
    }

    [Fact]
    public void LanStatsServer_ResolvePrewarmModelName_HasNoHardcodedQwen4Default()
    {
        string missingCfg = Path.Combine(_root, "does-not-exist.json");
        Assert.Equal("", LanStatsServer.ResolvePrewarmModelName(missingCfg));
    }

    [Fact]
    public void OllamaCatalogService_DiscoversMultishardStandaloneGgufDirectories_AndExcludesLoraAndMmproj()
    {
        var (store, _, _, _) = CreateIsolatedEnv();
        string ggufRoot = Path.Combine(_root, "standalone-models");
        string dsDir = Path.Combine(ggufRoot, "DeepSeek-V4.1-Flash-1214-UD-IQ1_S");
        Directory.CreateDirectory(dsDir);
        string s2 = Path.Combine(dsDir, "DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00002-of-00002.gguf");
        string s1 = Path.Combine(dsDir, "DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00002.gguf");
        File.WriteAllBytes(s2, new byte[64]);
        File.WriteAllBytes(s1, new byte[128]);
        File.WriteAllBytes(Path.Combine(dsDir, "mmproj-BF16.gguf"), new byte[32]);
        File.WriteAllBytes(Path.Combine(dsDir, "adapter-lora-f16.gguf"), new byte[32]);

        var catalog = new OllamaCatalogService(store)
        {
            StandaloneGgufRootsOverride = new[] { ggufRoot },
            GpuTotalVramMbProbeOverride = () => 24576
        };
        var emptyOllama = Path.Combine(_root, "empty-ollama");
        Directory.CreateDirectory(emptyOllama);

        var models = catalog.ScanInstalledModels(24576, modelsDirOverride: emptyOllama);
        Assert.Single(models);
        Assert.Equal("gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S", models[0].Tag);
        Assert.Equal(2, models[0].ShardPaths.Length);
        Assert.EndsWith("00001-of-00002.gguf", models[0].ShardPaths[0]);
        Assert.Equal(192, models[0].SizeBytes);
    }

    // =========================================================================
    // 2. Harness Opt-Out Persistence
    // =========================================================================

    [Fact]
    public void OfloConfigCanonicalizer_AndMergeRemoteHostConfig_PreserveAndSortOptedOutHarnesses()
    {
        var a = OfloConfig.Default with
        {
            ConnectedHarnesses = new List<string> { "windsurf", "cursor" },
            OptedOutHarnesses = new List<string> { "codex", "claude" }
        };
        var b = OfloConfig.Default with
        {
            ConnectedHarnesses = new List<string> { "CURSOR", "windsurf" },
            OptedOutHarnesses = new List<string> { "CLAUDE", "codex" }
        };
        Assert.Equal(OfloConfigCanonicalizer.ComputeCanonicalHash(a), OfloConfigCanonicalizer.ComputeCanonicalHash(b));

        var c = b with { OptedOutHarnesses = new List<string> { "claude" } };
        Assert.True(OfloConfigCanonicalizer.HasSemanticChanges(a, c));

        var remote = OfloConfig.Default with
        {
            ConfigVersion = 9,
            ActiveModel = OfloConfig.Default.ActiveModel with { Tag = "qwen3:8b" },
            ConnectedHarnesses = new List<string> { "claude" },
            OptedOutHarnesses = new List<string>()
        };
        var merged = OfloConfigStore.MergeRemoteHostConfig(a, remote);
        Assert.Equal("qwen3:8b", merged.ActiveModel.Tag);
        Assert.Contains("claude", merged.OptedOutHarnesses);
        Assert.Contains("codex", merged.OptedOutHarnesses);
        Assert.DoesNotContain("claude", merged.ConnectedHarnesses);
    }

    [Fact]
    public async Task HarnessRegistryService_OptOutDisconnectConnectAndSync_EnforcePermanentOptOut()
    {
        var (store, _, _, homeDir) = CreateIsolatedEnv();
        Directory.CreateDirectory(homeDir);
        string appData = Path.Combine(homeDir, "AppData", "Roaming");
        string localAppData = Path.Combine(homeDir, "AppData", "Local");
        Directory.CreateDirectory(appData);
        Directory.CreateDirectory(localAppData);

        string harnessDirA = Path.Combine(homeDir, ".fake-alpha");
        string cfgA1 = Path.Combine(harnessDirA, "mcp.json");
        string cfgA2 = Path.Combine(harnessDirA, "settings.yaml");
        Directory.CreateDirectory(harnessDirA);

        // Shared file containing unrelated "oflo-local-aide" entry (must NOT make alpha appear connected!)
        File.WriteAllText(cfgA1, "{\"mcpServers\":{\"oflo-local-aide\":{\"command\":\"other\"}}}");
        // YAML file with "Oflo Local" text but NO managed marker (must NOT appear connected!)
        File.WriteAllText(cfgA2, "models:\n  - name: Oflo Local\n");

        string regPath = Path.Combine(_root, "harnesses-test.json");
        File.WriteAllText(regPath, @"{
  ""schemaVersion"": 2,
  ""universal"": {
    ""openaiBaseUrlTemplate"": ""http://{hostIp}:{routerPort}/v1"",
    ""apiKeyPlaceholder"": ""oflo-local"",
    ""mcpServerName"": ""oflo-local-aide"",
    ""mcpScriptRelPath"": ""local-aide/scripts/local-aide-mcp.mjs""
  },
  ""harnesses"": [
    {
      ""id"": ""alpha"",
      ""displayName"": ""Alpha IDE"",
      ""category"": ""ide"",
      ""connectMode"": ""mcp-json"",
      ""detectPaths"": [""{userProfile}/.fake-alpha""],
      ""executables"": [],
      ""capabilities"": [""mcp""],
      ""configTargets"": [
        { ""path"": ""{userProfile}/.fake-alpha/mcp.json"", ""pointer"": ""/mcpServers"", ""entryKey"": ""alpha-oflo"", ""entryShape"": ""standard-stdio"", ""format"": ""json"" },
        { ""path"": ""{userProfile}/.fake-alpha/settings.yaml"", ""pointer"": ""/models"", ""entryKey"": ""alpha-oflo"", ""entryShape"": ""continue-yaml"", ""format"": ""yaml"" }
      ]
    },
    {
      ""id"": ""alpha-yaml"",
      ""displayName"": ""Alpha YAML"",
      ""category"": ""cli"",
      ""connectMode"": ""yaml-config"",
      ""detectPaths"": [""{userProfile}/.fake-alpha""],
      ""executables"": [],
      ""capabilities"": [""openai""],
      ""configTargets"": [
        { ""path"": ""{userProfile}/.fake-alpha/settings.yaml"", ""pointer"": ""/models"", ""entryKey"": ""alpha-yaml"", ""entryShape"": ""continue-yaml"", ""format"": ""yaml"" }
      ]
    }
  ]
}");

        var registry = new HarnessRegistryService(store, regPath)
        {
            EnvVarOverride = name => name switch
            {
                "USERPROFILE" => homeDir,
                "APPDATA" => appData,
                "LOCALAPPDATA" => localAppData,
                "PATH" => "",
                _ => null
            }
        };

        // Tightened CheckIsConnected: unrelated "oflo-local-aide" & unmarked YAML are NOT connected
        var initial = registry.ScanHarnesses();
        Assert.False(initial.Single(h => h.Id == "alpha").Connected);
        Assert.False(initial.Single(h => h.Id == "alpha-yaml").Connected);

        // Connect alpha + alpha-yaml
        var connRes = await registry.ConnectHarnessAsync("alpha");
        Assert.True(connRes.Ok);
        Assert.True((await registry.ConnectHarnessAsync("alpha-yaml")).Ok);
        Assert.True(registry.ScanHarnesses().Single(h => h.Id == "alpha").Connected);

        // Opt out alpha -> strips managed entries across ALL configTargets[], adds to OptedOutHarnesses
        var optOutRes = await registry.OptOutHarnessAsync("alpha");
        Assert.True(optOutRes.Ok);
        Assert.Contains("alpha", store.Load().OptedOutHarnesses);
        Assert.DoesNotContain("alpha", store.Load().ConnectedHarnesses);

        var afterOptOut = registry.ScanHarnesses().Single(h => h.Id == "alpha");
        Assert.True(afterOptOut.IsOptedOut);
        Assert.False(afterOptOut.Connected);
        Assert.DoesNotContain("alpha-oflo", File.ReadAllText(cfgA1));
        Assert.DoesNotContain("# BEGIN OFLO MANAGED", File.ReadAllText(cfgA2));

        // Even if someone manually re-inserts alpha-oflo on disk, SyncConnectedHarnessesFromDisk NEVER re-adds alpha
        var reAdded = JsonNode.Parse(File.ReadAllText(cfgA1))!.AsObject();
        reAdded["mcpServers"]!.AsObject()["alpha-oflo"] = new JsonObject { ["command"] = "test" };
        File.WriteAllText(cfgA1, reAdded.ToJsonString());

        registry.SyncConnectedHarnessesFromDisk();
        Assert.DoesNotContain("alpha", store.Load().ConnectedHarnesses);
        Assert.Contains("alpha", store.Load().OptedOutHarnesses);

        // ConnectAllInstalledAsync MUST skip opted-out alpha
        var bulk = await registry.ConnectAllInstalledAsync();
        Assert.DoesNotContain(bulk, r => r.HarnessId == "alpha");
        Assert.Contains("alpha", store.Load().OptedOutHarnesses);

        // Explicit ConnectHarnessAsync clears opt-out
        var reconnect = await registry.ConnectHarnessAsync("alpha");
        Assert.True(reconnect.Ok);
        Assert.DoesNotContain("alpha", store.Load().OptedOutHarnesses);
        Assert.Contains("alpha", store.Load().ConnectedHarnesses);

        // DisconnectHarnessAsync persists opt-out permanently
        var disc = await registry.DisconnectHarnessAsync("alpha");
        Assert.True(disc.Ok);
        Assert.Contains("alpha", store.Load().OptedOutHarnesses);
    }

    [Fact]
    public async Task DeclarativeCollector_SkipsOptedOutHarnesses()
    {
        var (store, _, _, homeDir) = CreateIsolatedEnv();
        string claudeDir = Path.Combine(homeDir, ".claude", "projects", "demo");
        Directory.CreateDirectory(claudeDir);
        string jsonlPath = Path.Combine(claudeDir, "sess1.jsonl");
        File.WriteAllText(jsonlPath,
            "{\"type\":\"assistant\",\"sessionId\":\"s1\",\"timestamp\":\"2026-12-22T12:00:00Z\",\"cwd\":\"C:/work/demo\",\"message\":{\"id\":\"m1\",\"role\":\"assistant\",\"model\":\"claude-sonnet-4-5-20250929\",\"usage\":{\"input_tokens\":100,\"output_tokens\":50}}}\n");

        var registry = new HarnessRegistryService(store)
        {
            EnvVarOverride = name => name == "USERPROFILE" ? homeDir : null
        };
        store.Save(store.Load() with { OptedOutHarnesses = new List<string> { "claude" } }, projectCompatFiles: false);

        // DeclarativeHarnessUsageCollector must skip claude
        var collector = new DeclarativeHarnessUsageCollector(registry, new ModelPricingService(store.StateDir));
        var collected = await collector.CollectAsync(new AppSettings(), new IncrementalCacheStore(store.StateDir), CancellationToken.None);
        Assert.DoesNotContain(collected.Records, r => r.HarnessId == "claude");
    }

    // =========================================================================
    // 3. Training Base Model Persistence & Remove Hardcoded Qwen4 Defaults
    // =========================================================================

    [Fact]
    public void TrainingOrchestratorService_ProjectsBaseModelMetadataToTrainingConfigJson()
    {
        var (store, _, _, _) = CreateIsolatedEnv();
        string trainingDir = Path.Combine(_root, "custom-training");
        Directory.CreateDirectory(trainingDir);

        store.Save(store.Load() with
        {
            Role = OfloRole.Host,
            TrainingDir = trainingDir,
            ActiveModel = new ActiveModelSelection(
                Tag: "qwen3:8b",
                Digest: "sha256:model8b",
                Family: "qwen3",
                ParamSize: "8B",
                Quant: "Q4_K_M",
                SizeBytes: 5_000_000_000,
                NativeContextLength: 32768,
                GgufPaths: new[] { @"C:\blobs\sha256-model8b" },
                Capabilities: ModelCapabilityFlags.SafeDefault)
        });

        var orch = new TrainingOrchestratorService(store, () => 24.0);
        var (ok, _, saved) = orch.ApplySelectionLocal(new TrainingSelectionConfig(
            Method: TrainingMethod.Sft,
            Datasets: new List<DatasetPackSelection> { new("coding", 1.0) },
            BaseModelTag: "qwen3:8b",
            BaseModelDigest: "sha256:model8b",
            LastAdvisorSnapshot: null));
        Assert.True(ok);
        Assert.Equal("qwen3:8b", saved.Training.BaseModelTag);
        Assert.Equal("sha256:model8b", saved.Training.BaseModelDigest);

        string trCfgPath = Path.Combine(trainingDir, "config.json");
        Assert.True(File.Exists(trCfgPath));
        var doc = JsonNode.Parse(File.ReadAllText(trCfgPath))!.AsObject();
        Assert.Equal("qwen3:8b", doc["base_model_tag"]!.GetValue<string>());
        Assert.Equal("qwen3:8b", doc["ollama_live_tag"]!.GetValue<string>());
        Assert.Equal("sha256:model8b", doc["base_model_digest"]!.GetValue<string>());
        Assert.Equal(@"C:\blobs\sha256-model8b", doc["base_model_gguf_paths"]![0]!.GetValue<string>());
    }

    [Fact]
    public void LossHistoryStore_PrefersConfiguredTrainingDirOverride()
    {
        string customTrainDir = Path.Combine(_root, "my-train-dir");
        Directory.CreateDirectory(customTrainDir);
        var lh = new LossHistoryStore(isServerHost: true, trainingDirOverride: customTrainDir);
        Assert.Equal(Path.Combine(customTrainDir, "state", "loss-history.json"), lh.StoragePath);
    }

    // =========================================================================
    // 4. 3-Mode Server Mode (Low | Medium | Aggressive)
    // =========================================================================

    [Fact]
    public void ServerModeConfig_AndController_SupportThreeModesWithMetrics()
    {
        Assert.Equal("medium", OfloConfig.Default.ServerMode.Level);
        Assert.True(OfloConfig.Default.ServerMode.AutoRestoreOnReboot);
        Assert.Equal("low", ServerModeConfig.NormalizeLevel("LOW"));
        Assert.Equal("aggressive", ServerModeConfig.NormalizeLevel("DedicatedAI"));

        Assert.Contains("-Level Low", ServerModeController.BuildFallbackPowerShellArgs(ServerModeActionKind.ApplyLow, @"C:\tk", @"C:\st", @"C:\out.json"));
        Assert.Contains("-Level Medium", ServerModeController.BuildFallbackPowerShellArgs(ServerModeActionKind.ApplyMedium, @"C:\tk", @"C:\st", @"C:\out.json"));
        Assert.Contains("-Level Aggressive", ServerModeController.BuildFallbackPowerShellArgs(ServerModeActionKind.ApplyAggressive, @"C:\tk", @"C:\st", @"C:\out.json"));

        string stateDir = Path.Combine(_root, "sm-state");
        Directory.CreateDirectory(stateDir);
        File.WriteAllText(Path.Combine(stateDir, "server-mode-state.json"),
            "{\"phase\":\"ServerModeSafe\",\"enabled\":true,\"activeLevel\":\"medium\",\"rebootSafe\":true,\"stoppedServiceCount\":7,\"trimmedProcessCount\":11}");

        var ctrl = new ServerModeController(toolkitOverride: _root, stateDirOverride: stateDir)
        {
            LiveMetricsProvider = () => new ServerModeLiveMetrics(
                GpuVramTotalMb: 24576,
                GpuVramUsedMb: 4096,
                GpuTempC: 48,
                GpuUtilPct: 12,
                RamTotalGb: 64,
                RamFreeGb: 42),
            PairedClientCountProvider = () => 3
        };

        var status = ctrl.ReadStatus();
        Assert.Equal("medium", status.ActiveLevel);
        Assert.True(status.RebootSafe);
        Assert.Equal(7, status.StoppedServiceCount);
        Assert.Equal(11, status.TrimmedProcessCount);
        Assert.Equal(24576, status.GpuVramTotalMb);
        Assert.Equal(20480, status.GpuVramFreeMb);
        Assert.Equal(48, status.GpuTempC);
        Assert.Equal(12, status.GpuUtilPct);
        Assert.Equal(64, status.RamTotalGb);
        Assert.Equal(42, status.RamFreeGb);
        Assert.Equal(3, status.PairedClientCount);
    }

    [Fact]
    public async Task LanStatsServer_ServerModeApply_AcceptsLevelAndRejectsInvalid()
    {
        var (store, _, _, _) = CreateIsolatedEnv();
        var recorded = new List<ServerModeActionKind>();
        var fakeExec = new RecordingServerModeExecutor(recorded);
        var ctrl = new ServerModeController(fakeExec, _root, Path.Combine(_root, "sm-apply-state"));
        using var srv = new LanStatsServer(store: new TelemetryStore(Path.Combine(_root, "t.jsonl")), port: 0, enableBackgroundServices: false, ofloConfigStore: store)
        {
            ServerModeController = ctrl
        };

        var (st1, _) = await srv.HandleServerModeApplyBodyAsync("{\"level\":\"low\"}", CancellationToken.None);
        Assert.Equal("200 OK", st1);
        Assert.Equal(ServerModeActionKind.ApplyLow, recorded[^1]);
        Assert.Equal("low", store.Load().ServerMode.Level);

        var (st2, _) = await srv.HandleServerModeApplyBodyAsync("{\"level\":\"aggressive\"}", CancellationToken.None);
        Assert.Equal("200 OK", st2);
        Assert.Equal(ServerModeActionKind.ApplyAggressive, recorded[^1]);
        Assert.Equal("aggressive", store.Load().ServerMode.Level);

        var (stBad, _) = await srv.HandleServerModeApplyBodyAsync("{\"level\":\"turbo\"}", CancellationToken.None);
        Assert.Equal("400 Bad Request", stBad);
    }

    private sealed class RecordingServerModeExecutor : IServerModeExecutor
    {
        private readonly List<ServerModeActionKind> _recorded;
        public RecordingServerModeExecutor(List<ServerModeActionKind> recorded) => _recorded = recorded;
        public Task<ServerModeOperationResult> ExecuteAsync(ServerModeActionKind action, string? toolkitRoot, string stateDir, bool helperInstalled, CancellationToken ct)
        {
            _recorded.Add(action);
            return Task.FromResult(new ServerModeOperationResult { Ok = true, Action = action.ToString(), ExitCode = 0 });
        }
    }

    private sealed class MiniHttpServer : IDisposable
    {
        private readonly TcpListener _listener;
        private readonly CancellationTokenSource _cts = new();
        private readonly Func<string, string, string, (int Status, string Body)> _handler;
        public string BaseUrl { get; }

        public MiniHttpServer(Func<string, string, string, (int Status, string Body)> handler)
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
                TcpClient client;
                try { client = await _listener.AcceptTcpClientAsync(); }
                catch { break; }
                _ = Task.Run(() => HandleClientAsync(client));
            }
        }

        private async Task HandleClientAsync(TcpClient client)
        {
            using (client)
            using (var stream = client.GetStream())
            {
                try
                {
                    var buf = new byte[16384];
                    int read = await stream.ReadAsync(buf, _cts.Token);
                    if (read <= 0) return;
                    string req = Encoding.UTF8.GetString(buf, 0, read);
                    int headerEnd = req.IndexOf("\r\n\r\n", StringComparison.Ordinal);
                    string headerPart = headerEnd >= 0 ? req[..headerEnd] : req;
                    string body = headerEnd >= 0 ? req[(headerEnd + 4)..] : "";
                    var firstLine = headerPart.Split("\r\n")[0].Split(' ');
                    string method = firstLine.Length > 0 ? firstLine[0] : "GET";
                    string path = firstLine.Length > 1 ? firstLine[1] : "/";

                    var (status, respBody) = _handler(method, path, body);
                    byte[] bodyBytes = Encoding.UTF8.GetBytes(respBody);
                    string reason = status == 200 ? "OK" : "Not Found";
                    string head = $"HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {bodyBytes.Length}\r\nConnection: close\r\n\r\n";
                    byte[] headBytes = Encoding.ASCII.GetBytes(head);
                    await stream.WriteAsync(headBytes, _cts.Token);
                    await stream.WriteAsync(bodyBytes, _cts.Token);
                }
                catch { }
            }
        }

        public void Dispose()
        {
            _cts.Cancel();
            try { _listener.Stop(); } catch { }
            _cts.Dispose();
        }
    }

    [Fact]
    public void MergeRemoteHostConfig_PreservesNewerLocalSettingsAcrossRestart()
    {
        var local = OfloConfig.Default with
        {
            ConfigVersion = 12,
            Role = OfloRole.Client,
            ActiveModel = ActiveModelSelection.Empty with { Tag = "qwen3-coder:30b" },
            Slots = SlotConfig.DefaultAuto with { Mode = SlotAllocationMode.Manual, ManualCount = 3 },
            Routing = new RoutingPolicyConfig { Mode = "aggressive", AutoEscalateOnFailure = false },
            ServerMode = new ServerModeConfig { Level = "aggressive", AutoRestoreOnReboot = true },
            Training = TrainingSelectionConfig.Default with
            {
                BaseModelTag = "qwen3-coder:30b",
                Schedule = TrainingScheduleConfig.Default with { Enabled = true, StartTimeLocal = "22:00", EndTimeLocal = "06:00" }
            },
            OptedOutHarnesses = new List<string> { "claude", "codex" }
        };

        var staleRemote = OfloConfig.Default with
        {
            ConfigVersion = 5,
            Role = OfloRole.Host,
            ActiveModel = ActiveModelSelection.Empty,
            Slots = SlotConfig.DefaultAuto,
            Routing = new RoutingPolicyConfig { Mode = "medium", AutoEscalateOnFailure = true },
            ServerMode = new ServerModeConfig { Level = "low", AutoRestoreOnReboot = true },
            Training = TrainingSelectionConfig.Default with
            {
                Schedule = TrainingScheduleConfig.Default with { Enabled = false }
            }
        };

        var merged = OfloConfigStore.MergeRemoteHostConfig(local, staleRemote);
        Assert.Equal("qwen3-coder:30b", merged.ActiveModel.Tag);
        Assert.Equal(SlotAllocationMode.Manual, merged.Slots.Mode);
        Assert.Equal(3, merged.Slots.ManualCount);
        Assert.Equal("aggressive", merged.Routing.Mode);
        Assert.False(merged.Routing.AutoEscalateOnFailure);
        Assert.Equal("aggressive", merged.ServerMode.Level);
        Assert.NotNull(merged.Training.Schedule);
        Assert.True(merged.Training.Schedule!.Enabled);
        Assert.Equal("22:00", merged.Training.Schedule.StartTimeLocal);
        Assert.Contains("claude", merged.OptedOutHarnesses);
        Assert.Contains("codex", merged.OptedOutHarnesses);

        // When remote is strictly newer, accept remote updates without wiping non-empty local model with an empty remote model
        var newerRemote = staleRemote with
        {
            ConfigVersion = 20,
            Routing = new RoutingPolicyConfig { Mode = "low", AutoEscalateOnFailure = true },
            ServerMode = new ServerModeConfig { Level = "medium", AutoRestoreOnReboot = true }
        };
        var mergedNewer = OfloConfigStore.MergeRemoteHostConfig(local, newerRemote);
        Assert.Equal("low", mergedNewer.Routing.Mode);
        Assert.Equal("medium", mergedNewer.ServerMode.Level);
        Assert.Equal("qwen3-coder:30b", mergedNewer.ActiveModel.Tag);
        Assert.Contains("claude", mergedNewer.OptedOutHarnesses);
    }

    [Fact]
    public void SettingsStore_SaveAndReloadAcrossInstances_PersistsAllFields()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), $"oflo-settings-rt-{Guid.NewGuid():N}");
        try
        {
            var store1 = new SettingsStore(tmpDir);
            var saved = AppSettings.Default with
            {
                ThemePreference = "light",
                ExpandIdleSlots = true,
                GraphifyAutoIndexByDefault = false,
                CloudRefreshIntervalSeconds = 120,
                GitHubRefreshIntervalSeconds = 900
            };
            store1.SaveSettings(saved);

            var store2 = new SettingsStore(tmpDir);
            var reloaded = store2.LoadSettings();
            Assert.Equal("light", reloaded.ThemePreference);
            Assert.True(reloaded.ExpandIdleSlots);
            Assert.False(reloaded.GraphifyAutoIndexByDefault);
            Assert.Equal(120, reloaded.CloudRefreshIntervalSeconds);
            Assert.Equal(900, reloaded.GitHubRefreshIntervalSeconds);
        }
        finally
        {
            try { if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, true); } catch { }
        }
    }
}
