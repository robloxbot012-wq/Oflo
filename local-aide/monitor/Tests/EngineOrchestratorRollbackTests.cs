using System;
using System.IO;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using Xunit;

namespace LocalAideMonitor.Tests;

public class EngineOrchestratorRollbackTests : IDisposable
{
    private readonly string _root;
    private readonly string _stateDir;
    private readonly string _engineDir;
    private readonly string _ollamaDir;
    private readonly string _trainingDir;

    public EngineOrchestratorRollbackTests()
    {
        _root = Path.Combine(Path.GetTempPath(), $"oflo-orch-test-{Guid.NewGuid():N}");
        _stateDir = Path.Combine(_root, "state");
        _engineDir = Path.Combine(_root, "engine");
        _ollamaDir = Path.Combine(_root, "ollama");
        _trainingDir = Path.Combine(_root, "training");
        Directory.CreateDirectory(_stateDir);
        Directory.CreateDirectory(_engineDir);
        Directory.CreateDirectory(_ollamaDir);
        Directory.CreateDirectory(_trainingDir);

        // Create a dummy GGUF blob and Ollama manifest for testmodel:7b
        string blobsDir = Path.Combine(_ollamaDir, "blobs");
        string manifestDir = Path.Combine(_ollamaDir, "manifests", "registry.ollama.ai", "library", "testmodel");
        Directory.CreateDirectory(blobsDir);
        Directory.CreateDirectory(manifestDir);

        string digest = "sha256:1111111111111111111111111111111111111111111111111111111111111111";
        string blobPath = Path.Combine(blobsDir, "sha256-1111111111111111111111111111111111111111111111111111111111111111");
        using (var fs = File.Create(blobPath))
        using (var bw = new BinaryWriter(fs))
        {
            bw.Write(0x46554747u); // GGUF
            bw.Write(3u);
            bw.Write(1UL);
            bw.Write(1UL);
            byte[] k = Encoding.UTF8.GetBytes("general.architecture");
            bw.Write((ulong)k.Length);
            bw.Write(k);
            bw.Write(8u);
            byte[] v = Encoding.UTF8.GetBytes("qwen2");
            bw.Write((ulong)v.Length);
            bw.Write(v);
            byte[] t = Encoding.UTF8.GetBytes("blk.0.attn_k.weight");
            bw.Write((ulong)t.Length);
            bw.Write(t);
            bw.Write(1u);
            bw.Write(16UL);
            bw.Write(0u);
            bw.Write(0UL);
        }

        string manifestJson =
            "{\n" +
            "  \"schemaVersion\": 2,\n" +
            "  \"layers\": [\n" +
            "    {\n" +
            "      \"mediaType\": \"application/vnd.ollama.image.model\",\n" +
            "      \"digest\": \"" + digest + "\",\n" +
            "      \"size\": 4500000000\n" +
            "    }\n" +
            "  ]\n" +
            "}\n";
        File.WriteAllText(Path.Combine(manifestDir, "7b"), manifestJson, Encoding.UTF8);

        // Write dummy switch-engine.mjs so path resolution succeeds
        File.WriteAllText(Path.Combine(_engineDir, "switch-engine.mjs"), "// stub", Encoding.UTF8);
    }

    public void Dispose()
    {
        Environment.SetEnvironmentVariable("OFLO_ENGINE_DIR", null);
        try { if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true); } catch { }
    }

    [Fact]
    public async Task ApplyModelAndSlots_RollsBackEngineConfigAndOfloConfigWhenSwitchFails()
    {
        Environment.SetEnvironmentVariable("OFLO_ENGINE_DIR", _engineDir);
        string engCfgPath = Path.Combine(_engineDir, "engine-config.json");
        string originalEngJson = "{\"activeEngine\":\"llama-server\",\"modelTag\":\"old:7b\",\"llamaSlots\":4}\n";
        File.WriteAllText(engCfgPath, originalEngJson, Encoding.UTF8);

        var store = new OfloConfigStore(_stateDir, _root);
        var initial = store.Load() with
        {
            OllamaModelsDir = _ollamaDir,
            TrainingDir = _trainingDir,
            ActiveModel = new ActiveModelSelection("old:7b", "sha256:old", "qwen2", "7B", "Q4_K_M", 4_000_000_000L, 32768, Array.Empty<string>(), ModelCapabilityFlags.SafeDefault, "llama-server"),
            Slots = new SlotConfig(SlotAllocationMode.Manual, 4, 4, 16384, 65536, "q8_0", VramFitStatus.FitsVram, "init")
        };
        store.Save(initial, projectCompatFiles: false);

        var catalog = new OllamaCatalogService(store);
        var orch = new EngineOrchestratorService(store, catalog)
        {
            SwitchRunnerOverride = (_, _, _) => Task.FromResult((1, "simulated llama-server crash")),
            HealthProbeOverride = (_, _, _) => Task.FromResult(false)
        };

        var result = await orch.ApplyModelAndSlotsAsync("testmodel:7b", SlotAllocationMode.Manual, 6, restartEngine: true, ct: CancellationToken.None);

        Assert.False(result.Ok);
        Assert.True(result.RolledBack);
        Assert.Equal("old:7b", store.Load().ActiveModel.Tag);
        Assert.Equal(originalEngJson, File.ReadAllText(engCfgPath, Encoding.UTF8));
    }

    [Fact]
    public async Task ApplyModelAndSlots_PersistsNewModelAndSlotsWhenSwitchAndHealthSucceed()
    {
        Environment.SetEnvironmentVariable("OFLO_ENGINE_DIR", _engineDir);
        string engCfgPath = Path.Combine(_engineDir, "engine-config.json");
        File.WriteAllText(engCfgPath, "{\"activeEngine\":\"llama-server\",\"modelTag\":\"old:7b\"}\n", Encoding.UTF8);

        var store = new OfloConfigStore(_stateDir, _root);
        store.Save(store.Load() with { OllamaModelsDir = _ollamaDir, TrainingDir = _trainingDir }, projectCompatFiles: false);

        var catalog = new OllamaCatalogService(store);
        var orch = new EngineOrchestratorService(store, catalog)
        {
            SwitchRunnerOverride = (_, _, _) => Task.FromResult((0, "")),
            HealthProbeOverride = (_, _, _) => Task.FromResult(true)
        };

        var result = await orch.ApplyModelAndSlotsAsync("testmodel:7b", SlotAllocationMode.Manual, 3, restartEngine: true, ct: CancellationToken.None);

        Assert.True(result.Ok, result.Message);
        Assert.False(result.RolledBack);
        Assert.Equal("testmodel:7b", store.Load().ActiveModel.Tag);
        Assert.Equal(3, store.Load().Slots.ResolvedCount);
    }
}
