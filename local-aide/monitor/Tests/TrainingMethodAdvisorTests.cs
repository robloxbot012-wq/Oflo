using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using Xunit;

[assembly: Xunit.CollectionBehavior(DisableTestParallelization = true)]

namespace LocalAideMonitor.Tests;

public class TrainingMethodAdvisorTests
{
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNameCaseInsensitive = true
    };

    private static string ResolveRepoRoot()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        for (int i = 0; i < 10 && dir != null; i++, dir = dir.Parent)
        {
            string fixture = Path.Combine(dir.FullName, "test", "fixtures", "training-advisor-cases.json");
            if (File.Exists(fixture)) return dir.FullName;
        }
        throw new FileNotFoundException("Could not locate repo root containing test/fixtures/training-advisor-cases.json.");
    }

    [Fact]
    public void LoadCatalog_LoadsRealTrainingPacksJsonFromDisk()
    {
        string repoRoot = ResolveRepoRoot();
        var catalog = TrainingMethodAdvisor.LoadCatalog(repoRoot);

        Assert.NotEqual("embedded-default", catalog.SourcePath);
        Assert.True(File.Exists(catalog.SourcePath));
        Assert.Contains("sft", catalog.Methods.Keys);
        Assert.Contains("grpo", catalog.Methods.Keys);
        Assert.Contains("dpo", catalog.Methods.Keys);
        Assert.Equal(5, catalog.Packs.Count);
        Assert.True(catalog.TryGetPack("coding", out var coding));
        Assert.Equal("executable_tests", coding!.Verifiability);
        Assert.True(catalog.TryGetPack("math", out var math));
        Assert.False(math!.HasPreferencePairs);
    }

    [Fact]
    public void LoadCatalog_MissingFileFallsBackToEmbeddedDefaults()
    {
        string missingDir = Path.Combine(Path.GetTempPath(), "oflo-missing-catalog-" + Guid.NewGuid().ToString("N"));
        var catalog = TrainingMethodAdvisor.LoadCatalog(missingDir);

        Assert.NotNull(catalog);
        Assert.Contains("sft", catalog.Methods.Keys);
        Assert.Contains("grpo", catalog.Methods.Keys);
        Assert.Contains("dpo", catalog.Methods.Keys);
        Assert.Equal(5, catalog.Packs.Count);
    }

    [Fact]
    public void Recommend_MatchesAll15GoldenCasesFromFixture()
    {
        string repoRoot = ResolveRepoRoot();
        string fixturePath = Path.Combine(repoRoot, "test", "fixtures", "training-advisor-cases.json");
        Assert.True(File.Exists(fixturePath), $"Fixture missing at {fixturePath}");

        var catalog = TrainingMethodAdvisor.LoadCatalog(repoRoot);
        var doc = JsonSerializer.Deserialize<AdvisorFixtureDoc>(File.ReadAllText(fixturePath), JsonOpts);
        Assert.NotNull(doc);
        Assert.NotNull(doc!.Cases);
        Assert.Equal(15, doc.Cases.Count);

        foreach (var tc in doc.Cases)
        {
            var datasets = tc.Input.Datasets
                .Select(d => new DatasetPackSelection(d.PackId, d.Weight, d.CustomPath, d.CustomHfRepo, d.CustomFormat))
                .ToList();

            var input = new TrainingAdvisorInput(
                Model: new TrainingAdvisorModelInfo(
                    Tag: tc.Input.Model.Tag,
                    ParamBillions: tc.Input.Model.ParamBillions,
                    IsInstruct: tc.Input.Model.IsInstruct,
                    IsBaseModel: tc.Input.Model.IsBaseModel,
                    Architecture: tc.Input.Model.Architecture,
                    IsMoe: tc.Input.Model.IsMoe,
                    SizeGb: tc.Input.Model.SizeGb),
                Datasets: datasets,
                GpuVramGb: tc.Input.GpuVramGb,
                History: new TrainingAdvisorHistorySummary(
                    PriorSftRounds: tc.Input.History.PriorSftRounds,
                    FitState: tc.Input.History.FitState,
                    ConsecutiveRejections: tc.Input.History.ConsecutiveRejections));

            var rec = TrainingMethodAdvisor.Recommend(input, catalog);

            var expectedMethod = TrainingMethodAdvisor.ParseMethod(tc.Expected.RecommendedMethod);
            Assert.True(
                rec.RecommendedMethod == expectedMethod,
                $"Case '{tc.Name}': expected recommendedMethod={expectedMethod}, got {rec.RecommendedMethod} (headline: {rec.Headline})");

            Assert.False(string.IsNullOrWhiteSpace(rec.Headline), $"Case '{tc.Name}': headline must not be empty");
            Assert.False(string.IsNullOrWhiteSpace(rec.Rationale), $"Case '{tc.Name}': rationale must not be empty");
            Assert.InRange(rec.Confidence, 0.5, 1.0);

            Assert.True(rec.MethodMatrix.ContainsKey("sft"), $"Case '{tc.Name}': missing sft matrix key");
            Assert.True(rec.MethodMatrix.ContainsKey("grpo"), $"Case '{tc.Name}': missing grpo matrix key");
            Assert.True(rec.MethodMatrix.ContainsKey("dpo"), $"Case '{tc.Name}': missing dpo matrix key");

            Assert.True(
                rec.MethodMatrix["sft"].FitsVram == tc.Expected.SftFits,
                $"Case '{tc.Name}': expected sftFits={tc.Expected.SftFits}, got {rec.MethodMatrix["sft"].FitsVram} (est {rec.MethodMatrix["sft"].EstimatedVramGb} GB)");
            Assert.True(
                rec.MethodMatrix["grpo"].FitsVram == tc.Expected.GrpoFits,
                $"Case '{tc.Name}': expected grpoFits={tc.Expected.GrpoFits}, got {rec.MethodMatrix["grpo"].FitsVram} (est {rec.MethodMatrix["grpo"].EstimatedVramGb} GB)");
            Assert.True(
                rec.MethodMatrix["dpo"].FitsVram == tc.Expected.DpoFits,
                $"Case '{tc.Name}': expected dpoFits={tc.Expected.DpoFits}, got {rec.MethodMatrix["dpo"].FitsVram} (est {rec.MethodMatrix["dpo"].EstimatedVramGb} GB)");

            // Verify pack support flags stay coherent with pack declarations
            Assert.True(rec.MethodMatrix["sft"].SupportedByPacks, $"Case '{tc.Name}': SFT must always be supported by packs");
            if (tc.Name == "math_only_8gb_3b_recommends_grpo")
            {
                Assert.True(rec.MethodMatrix["grpo"].SupportedByPacks);
                Assert.False(rec.MethodMatrix["dpo"].SupportedByPacks);
            }
            if (tc.Name == "custom_dpo_pairs_locks_dpo")
            {
                Assert.True(rec.MethodMatrix["dpo"].SupportedByPacks);
                Assert.False(rec.MethodMatrix["grpo"].SupportedByPacks);
            }
            if (tc.Name == "custom_grpo_verifiable_locks_grpo")
            {
                Assert.True(rec.MethodMatrix["grpo"].SupportedByPacks);
                Assert.False(rec.MethodMatrix["dpo"].SupportedByPacks);
            }
            if (tc.Name == "custom_messages_defaults_sft")
            {
                Assert.False(rec.MethodMatrix["grpo"].SupportedByPacks);
                Assert.False(rec.MethodMatrix["dpo"].SupportedByPacks);
            }

            if (tc.Expected.ExpectWarning == true)
            {
                Assert.True(
                    rec.Warnings != null && rec.Warnings.Length > 0,
                    $"Case '{tc.Name}': expected at least one warning, got none");
            }
        }
    }

    [Fact]
    public void DetectCustomJsonlSchema_IdentifiesDpoGrpoAndMessagesSchemas()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "oflo-schema-test-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            string dpoPath = Path.Combine(tmpDir, "prefs.jsonl");
            File.WriteAllText(dpoPath, "{\"prompt\":\"Write a haiku\",\"chosen\":\"Crisp autumn wind\",\"rejected\":\"bad\"}\n");
            Assert.Equal("dpo_pairs", TrainingMethodAdvisor.DetectCustomJsonlSchema(dpoPath));

            string grpoPath = Path.Combine(tmpDir, "verifiable.jsonl");
            File.WriteAllText(grpoPath, "{\"prompt\":\"Add two numbers\",\"tests\":\"assert add(1,2)==3\"}\n");
            Assert.Equal("grpo_verifiable", TrainingMethodAdvisor.DetectCustomJsonlSchema(grpoPath));

            string msgPath = Path.Combine(tmpDir, "chat.jsonl");
            File.WriteAllText(msgPath, "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"hello\"}]}\n");
            Assert.Equal("messages", TrainingMethodAdvisor.DetectCustomJsonlSchema(msgPath));
        }
        finally
        {
            try { Directory.Delete(tmpDir, recursive: true); } catch { }
        }
    }

    [Fact]
    public async Task TrainingOrchestratorService_SavesLocallyAndForwardsInClientMode()
    {
        string tmpRoot = Path.Combine(Path.GetTempPath(), "oflo-train-orch-" + Guid.NewGuid().ToString("N"));
        string stateDir = Path.Combine(tmpRoot, "state");
        string trainDir = Path.Combine(tmpRoot, "training");
        string engineDir = Path.Combine(tmpRoot, "engine");
        string fakeRepo = Path.Combine(tmpRoot, "repo");
        string fakeStaging = Path.Combine(fakeRepo, "local-aide", "training-staging");
        Directory.CreateDirectory(stateDir);
        Directory.CreateDirectory(trainDir);
        Directory.CreateDirectory(engineDir);
        Directory.CreateDirectory(fakeStaging);

        // Copy real training-packs.json into isolated temp repo so Save() never touches real repo files
        string realPacks = Path.Combine(ResolveRepoRoot(), "local-aide", "training-staging", "training-packs.json");
        File.Copy(realPacks, Path.Combine(fakeStaging, "training-packs.json"), overwrite: true);

        string trainCfgPath = Path.Combine(trainDir, "config.json");
        File.WriteAllText(trainCfgPath, "{\"training_method\":\"sft\"}\n");

        string? prevEngineDir = Environment.GetEnvironmentVariable("OFLO_ENGINE_DIR");
        Environment.SetEnvironmentVariable("OFLO_ENGINE_DIR", engineDir);

        try
        {
            var store = new OfloConfigStore(stateDir, repoRootOverride: fakeRepo);
            store.Save(OfloConfig.Default with
            {
                Role = OfloRole.Host,
                TrainingDir = trainDir,
                ActiveModel = new ActiveModelSelection(
                    Tag: "qwen2.5-coder:14b",
                    Digest: "sha256:abcdef1234567890",
                    Family: "qwen2",
                    ParamSize: "14.8B",
                    Quant: "Q4_K_M",
                    SizeBytes: (long)(8.5 * 1024 * 1024 * 1024),
                    NativeContextLength: 32768,
                    GgufPaths: Array.Empty<string>(),
                    Capabilities: ModelCapabilityFlags.SafeDefault)
            }, projectCompatFiles: false);

            var orch = new TrainingOrchestratorService(store, gpuVramGbProvider: () => 24.0);
            var rec = orch.ComputeRecommendation(datasetsOverride: new[]
            {
                new DatasetPackSelection("coding", 0.7),
                new DatasetPackSelection("math", 0.3)
            });
            Assert.Equal(TrainingMethod.Grpo, rec.RecommendedMethod);

            var selection = new TrainingSelectionConfig(
                Method: TrainingMethod.Grpo,
                Datasets: new List<DatasetPackSelection>
                {
                    new("coding", 0.7),
                    new("math", 0.3)
                },
                BaseModelTag: "",
                BaseModelDigest: "",
                LastAdvisorSnapshot: null);

            var localResult = await orch.SaveTrainingConfigAsync(selection, CancellationToken.None);
            Assert.True(localResult.Ok, localResult.Message);
            Assert.Equal(TrainingMethod.Grpo, localResult.Config.Training.Method);
            Assert.Equal("qwen2.5-coder:14b", localResult.Config.Training.BaseModelTag);
            Assert.Equal("sha256:abcdef1234567890", localResult.Config.Training.BaseModelDigest);
            Assert.NotNull(localResult.Config.Training.LastAdvisorSnapshot);

            string projected = File.ReadAllText(trainCfgPath);
            Assert.Contains("\"training_method\": \"grpo\"", projected);
            Assert.Contains("\"coding\"", projected);
            Assert.Contains("\"math\"", projected);

            // Switch to Client mode and verify RemoteApplyDelegate forwarding
            store.Save(localResult.Config with { Role = OfloRole.Client }, projectCompatFiles: false);
            TrainingSelectionConfig? forwarded = null;
            orch.RemoteApplyDelegate = (sel, _) =>
            {
                forwarded = sel;
                return Task.FromResult((true, "Host applied DPO"));
            };

            var clientSelection = selection with
            {
                Method = TrainingMethod.Dpo,
                Datasets = new List<DatasetPackSelection> { new("literature", 1.0) }
            };
            var remoteResult = await orch.SaveTrainingConfigAsync(clientSelection, CancellationToken.None);
            Assert.True(remoteResult.Ok, remoteResult.Message);
            Assert.NotNull(forwarded);
            Assert.Equal(TrainingMethod.Dpo, forwarded!.Method);
            Assert.Equal(TrainingMethod.Dpo, store.Load().Training.Method);

            // Verify digest-scoped history does not bleed across different base model digests
            orch.UpdateObservedTelemetry(new StatsSnapshot
            {
                Gpu = new GpuInfo { Available = true, VramTotalMb = 16384 },
                TrainingStatus = new TrainingStatus
                {
                    BaseModelDigest = "sha256:digest_model_a",
                    CompletedRounds = 3,
                    Fit = new FitStatusModel { State = "healthy" }
                }
            });

            var modelA = store.Load() with
            {
                ActiveModel = new ActiveModelSelection(
                    Tag: "llama3.2:3b",
                    Digest: "sha256:digest_model_a",
                    Family: "llama",
                    ParamSize: "3.2B",
                    Quant: "Q4_K_M",
                    SizeBytes: (long)(2.0 * 1024 * 1024 * 1024),
                    NativeContextLength: 32768,
                    GgufPaths: Array.Empty<string>(),
                    Capabilities: ModelCapabilityFlags.SafeDefault)
            };
            var modelB = modelA with
            {
                ActiveModel = modelA.ActiveModel with { Digest = "sha256:digest_model_b" }
            };

            var recA = orch.ComputeRecommendation(configOverride: modelA, datasetsOverride: new[] { new DatasetPackSelection("general", 1.0) }, gpuVramGbOverride: 16.0);
            var recB = orch.ComputeRecommendation(configOverride: modelB, datasetsOverride: new[] { new DatasetPackSelection("general", 1.0) }, gpuVramGbOverride: 16.0);
            Assert.Equal(TrainingMethod.Dpo, recA.RecommendedMethod);
            Assert.Equal(TrainingMethod.Sft, recB.RecommendedMethod);
        }
        finally
        {
            Environment.SetEnvironmentVariable("OFLO_ENGINE_DIR", prevEngineDir);
            try { Directory.Delete(tmpRoot, recursive: true); } catch { }
        }
    }

    private sealed class AdvisorFixtureDoc
    {
        [JsonPropertyName("schemaVersion")] public int SchemaVersion { get; set; }
        [JsonPropertyName("cases")] public List<AdvisorFixtureCase> Cases { get; set; } = new();
    }

    private sealed class AdvisorFixtureCase
    {
        [JsonPropertyName("name")] public string Name { get; set; } = "";
        [JsonPropertyName("input")] public AdvisorFixtureInput Input { get; set; } = new();
        [JsonPropertyName("expected")] public AdvisorFixtureExpected Expected { get; set; } = new();
    }

    private sealed class AdvisorFixtureInput
    {
        [JsonPropertyName("model")] public AdvisorFixtureModel Model { get; set; } = new();
        [JsonPropertyName("datasets")] public List<AdvisorFixtureDataset> Datasets { get; set; } = new();
        [JsonPropertyName("gpuVramGb")] public double GpuVramGb { get; set; }
        [JsonPropertyName("history")] public AdvisorFixtureHistory History { get; set; } = new();
    }

    private sealed class AdvisorFixtureModel
    {
        [JsonPropertyName("tag")] public string Tag { get; set; } = "";
        [JsonPropertyName("paramBillions")] public double ParamBillions { get; set; }
        [JsonPropertyName("isInstruct")] public bool IsInstruct { get; set; }
        [JsonPropertyName("isBaseModel")] public bool IsBaseModel { get; set; }
        [JsonPropertyName("architecture")] public string Architecture { get; set; } = "";
        [JsonPropertyName("isMoe")] public bool IsMoe { get; set; }
        [JsonPropertyName("sizeGb")] public double SizeGb { get; set; }
    }

    private sealed class AdvisorFixtureDataset
    {
        [JsonPropertyName("packId")] public string PackId { get; set; } = "";
        [JsonPropertyName("weight")] public double Weight { get; set; }
        [JsonPropertyName("customPath")] public string? CustomPath { get; set; }
        [JsonPropertyName("customHfRepo")] public string? CustomHfRepo { get; set; }
        [JsonPropertyName("customFormat")] public string? CustomFormat { get; set; }
    }

    private sealed class AdvisorFixtureHistory
    {
        [JsonPropertyName("priorSftRounds")] public int PriorSftRounds { get; set; }
        [JsonPropertyName("fitState")] public string FitState { get; set; } = "none";
        [JsonPropertyName("consecutiveRejections")] public int ConsecutiveRejections { get; set; }
    }

    private sealed class AdvisorFixtureExpected
    {
        [JsonPropertyName("recommendedMethod")] public string RecommendedMethod { get; set; } = "";
        [JsonPropertyName("sftFits")] public bool SftFits { get; set; }
        [JsonPropertyName("grpoFits")] public bool GrpoFits { get; set; }
        [JsonPropertyName("dpoFits")] public bool DpoFits { get; set; }
        [JsonPropertyName("expectWarning")] public bool? ExpectWarning { get; set; }
    }
}
