using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Serialization;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Domain;

public sealed record TrainingMethodSpec(
    [property: JsonPropertyName("id")] string Id,
    [property: JsonPropertyName("displayName")] string DisplayName,
    [property: JsonPropertyName("shortLabel")] string ShortLabel,
    [property: JsonPropertyName("trainer")] string Trainer,
    [property: JsonPropertyName("vramMultiplier")] double VramMultiplier,
    [property: JsonPropertyName("vramOverheadGb")] double VramOverheadGb,
    [property: JsonPropertyName("requiresPreferencePairs")] bool RequiresPreferencePairs,
    [property: JsonPropertyName("requiresVerifiableRewards")] bool RequiresVerifiableRewards,
    [property: JsonPropertyName("description")] string Description
);

public sealed record DatasetPackSpec(
    [property: JsonPropertyName("id")] string Id,
    [property: JsonPropertyName("displayName")] string DisplayName,
    [property: JsonPropertyName("description")] string Description,
    [property: JsonPropertyName("verifiability")] string Verifiability,
    [property: JsonPropertyName("hasPreferencePairs")] bool HasPreferencePairs,
    [property: JsonPropertyName("defaultRewardFn")] string? DefaultRewardFn
);

public sealed record AdvisorPolicyConfig(
    [property: JsonPropertyName("verifiableWeightThreshold")] double VerifiableWeightThreshold = 0.50,
    [property: JsonPropertyName("stylisticWeightThreshold")] double StylisticWeightThreshold = 0.50,
    [property: JsonPropertyName("preferenceWeightThreshold")] double PreferenceWeightThreshold = 0.50,
    [property: JsonPropertyName("lowVerifiableCeilingForDpo")] double LowVerifiableCeilingForDpo = 0.30,
    [property: JsonPropertyName("moeOffloadBonusGb")] double MoeOffloadBonusGb = 2.5,
    [property: JsonPropertyName("moeOffloadMinGpuGb")] double MoeOffloadMinGpuGb = 20.0,
    [property: JsonPropertyName("vramSafetyMarginGb")] double VramSafetyMarginGb = 0.5,
    [property: JsonPropertyName("tightGrpoHeadroomGb")] double TightGrpoHeadroomGb = 2.5,
    [property: JsonPropertyName("consecutiveRejectionRecoveryCount")] int ConsecutiveRejectionRecoveryCount = 2
)
{
    public static AdvisorPolicyConfig Default { get; } = new();
}

public sealed record TrainingPacksCatalog(
    int SchemaVersion,
    IReadOnlyDictionary<string, TrainingMethodSpec> Methods,
    IReadOnlyList<DatasetPackSpec> Packs,
    AdvisorPolicyConfig AdvisorPolicy,
    string SourcePath
)
{
    public bool TryGetPack(string? packId, out DatasetPackSpec? spec)
    {
        spec = null;
        if (string.IsNullOrWhiteSpace(packId)) return false;
        string key = packId.Trim();
        for (int i = 0; i < Packs.Count; i++)
        {
            if (string.Equals(Packs[i].Id, key, StringComparison.OrdinalIgnoreCase))
            {
                spec = Packs[i];
                return true;
            }
        }
        return false;
    }

    public TrainingMethodSpec GetMethodSpec(TrainingMethod method)
    {
        string key = TrainingMethodAdvisor.ToMethodKey(method);
        if (Methods.TryGetValue(key, out var spec)) return spec;
        return TrainingMethodAdvisor.DefaultCatalog.Methods[key];
    }
}

public sealed record TrainingAdvisorModelInfo(
    [property: JsonPropertyName("tag")] string Tag,
    [property: JsonPropertyName("paramBillions")] double ParamBillions,
    [property: JsonPropertyName("isInstruct")] bool IsInstruct,
    [property: JsonPropertyName("isBaseModel")] bool IsBaseModel,
    [property: JsonPropertyName("architecture")] string Architecture,
    [property: JsonPropertyName("isMoe")] bool IsMoe,
    [property: JsonPropertyName("sizeGb")] double SizeGb,
    [property: JsonPropertyName("isIncomplete")] bool IsIncomplete = false
)
{
    public static TrainingAdvisorModelInfo FromActiveModel(ActiveModelSelection? model, string? fallbackTag = null)
    {
        if (model == null || string.IsNullOrWhiteSpace(model.Tag))
        {
            string tag = string.IsNullOrWhiteSpace(fallbackTag) ? "unknown" : fallbackTag.Trim();
            double paramsB = GgufHeaderReader.ParseParamBillionsFromTag(tag, 0, "Q4_K_M");
            var flags = GgufHeaderReader.ClassifyModel(tag, null, allShardsPresent: false);
            bool incompleteOrUnknown = paramsB <= 0.0;
            double estSizeGb = paramsB > 0.0 ? Math.Round(paramsB * 0.60, 2) : 0.0;
            return new TrainingAdvisorModelInfo(
                Tag: tag,
                ParamBillions: paramsB,
                IsInstruct: flags.IsInstruct,
                IsBaseModel: flags.IsBaseModel,
                Architecture: "",
                IsMoe: flags.IsMoe,
                SizeGb: estSizeGb,
                IsIncomplete: incompleteOrUnknown);
        }

        double sizeGb = model.SizeBytes > 0
            ? Math.Round(model.SizeBytes / (1024.0 * 1024.0 * 1024.0), 2)
            : 0.0;
        double paramB = (model.Gguf != null && model.Gguf.ParamBillionsEst > 0)
            ? model.Gguf.ParamBillionsEst
            : GgufHeaderReader.ParseParamBillionsFromTag(model.Tag, model.SizeBytes, model.Quant);

        // Check shard completeness when shard paths are known; incomplete shards must never be treated as VRAM-fitting.
        bool shardsIncomplete = !model.Capabilities.CanStageForLlamaServer;
        if (!shardsIncomplete && model.GgufPaths is { Length: > 0 })
        {
            string rootDir = Path.GetDirectoryName(model.GgufPaths[0]) ?? "";
            var (shardState, _, _, _) = GgufHeaderReader.InspectShardSet(model.GgufPaths, rootDir);
            if (!shardState.IsComplete)
                shardsIncomplete = true;
        }

        // If header param count is known (e.g. 748B) but only a partial shard is on disk, estimate full weight footprint from ParamBillions so VRAM fit is honest!
        if (paramB > 0 && (sizeGb <= 0 || shardsIncomplete || (paramB >= 30.0 && sizeGb < paramB * 0.15)))
            sizeGb = Math.Round(paramB * 0.60, 2);
        else if (paramB <= 0 && sizeGb > 0 && !shardsIncomplete)
            paramB = Math.Round(sizeGb / 0.60, 1);

        bool isIncomplete = shardsIncomplete || (paramB <= 0.0 && sizeGb <= 0.0);
        bool isMoe = model.Capabilities.IsMoe || (model.Gguf?.ExpertCount ?? 0) > 1;
        string arch = !string.IsNullOrWhiteSpace(model.Gguf?.Architecture)
            ? model.Gguf!.Architecture
            : model.Family;

        return new TrainingAdvisorModelInfo(
            Tag: model.Tag,
            ParamBillions: paramB,
            IsInstruct: model.Capabilities.IsInstruct,
            IsBaseModel: model.Capabilities.IsBaseModel,
            Architecture: arch ?? "",
            IsMoe: isMoe,
            SizeGb: sizeGb,
            IsIncomplete: isIncomplete);
    }

    public static TrainingAdvisorModelInfo FromUnifiedModel(UnifiedModelEntry? entry)
    {
        if (entry == null)
            return new TrainingAdvisorModelInfo("unknown", 0.0, false, true, "", false, 0.0, IsIncomplete: true);

        bool incomplete = !entry.IsSelectable || (entry.ParamBillions <= 0.0 && entry.TotalBytes <= 0);
        double paramB = entry.ParamBillions;
        double sizeGb = entry.TotalBytes > 0 ? Math.Round(entry.TotalBytes / (1024.0 * 1024.0 * 1024.0), 2) : 0.0;
        if (paramB > 0 && (sizeGb <= 0 || incomplete))
            sizeGb = Math.Round(paramB * 0.60, 2);
        else if (paramB <= 0 && sizeGb > 0 && !incomplete)
            paramB = Math.Round(sizeGb / 0.60, 1);

        var flags = GgufHeaderReader.ClassifyModel(entry.Tag, null, allShardsPresent: entry.IsSelectable);
        bool isMoe = flags.IsMoe || entry.ModelClass is ModelExecutionClass.RegularMoe or ModelExecutionClass.OversizedMoe;
        return new TrainingAdvisorModelInfo(
            Tag: entry.Tag,
            ParamBillions: paramB,
            IsInstruct: flags.IsInstruct,
            IsBaseModel: flags.IsBaseModel,
            Architecture: entry.Family ?? "",
            IsMoe: isMoe,
            SizeGb: sizeGb,
            IsIncomplete: incomplete);
    }
}

public sealed record TrainingAdvisorHistorySummary(
    [property: JsonPropertyName("priorSftRounds")] int PriorSftRounds = 0,
    [property: JsonPropertyName("fitState")] string FitState = "none",
    [property: JsonPropertyName("consecutiveRejections")] int ConsecutiveRejections = 0
)
{
    public static TrainingAdvisorHistorySummary Empty { get; } = new(0, "none", 0);
}

public sealed record TrainingAdvisorInput(
    [property: JsonPropertyName("model")] TrainingAdvisorModelInfo Model,
    [property: JsonPropertyName("datasets")] IReadOnlyList<DatasetPackSelection> Datasets,
    [property: JsonPropertyName("gpuVramGb")] double GpuVramGb,
    [property: JsonPropertyName("history")] TrainingAdvisorHistorySummary? History = null
);

/// <summary>
/// Pure deterministic Training Method Advisor shared in policy with Python's training_advisor.py.
/// Reads local-aide/training-staging/training-packs.json (with embedded fallback defaults) and
/// recommends SFT (rsLoRA), RL (GRPO), or Preference RL (DPO) based on model type, dataset pack
/// verifiability/preference support, GPU VRAM feasibility, and digest-scoped training history.
/// </summary>
public static class TrainingMethodAdvisor
{
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNameCaseInsensitive = true,
        ReadCommentHandling = JsonCommentHandling.Skip,
        AllowTrailingCommas = true
    };

    private static readonly Lazy<TrainingPacksCatalog> EmbeddedCatalogLazy = new(BuildEmbeddedDefaultCatalog);

    public static TrainingPacksCatalog DefaultCatalog => EmbeddedCatalogLazy.Value;

    public static string ToMethodKey(TrainingMethod method) => method switch
    {
        TrainingMethod.Grpo => "grpo",
        TrainingMethod.Dpo => "dpo",
        _ => "sft"
    };

    public static TrainingMethod ParseMethod(string? value)
    {
        string norm = (value ?? "").Trim().ToLowerInvariant();
        return norm switch
        {
            "grpo" or "rl" or "rl_grpo" => TrainingMethod.Grpo,
            "dpo" or "preference" or "preference_dpo" => TrainingMethod.Dpo,
            _ => TrainingMethod.Sft
        };
    }

    public static string FormatMethodDisplayName(TrainingMethod method, TrainingPacksCatalog? catalog = null)
    {
        var cat = catalog ?? DefaultCatalog;
        return cat.GetMethodSpec(method).DisplayName;
    }

    public static TrainingPacksCatalog LoadCatalog(string? repoRoot = null)
    {
        string? resolvedPath = ResolveCatalogPath(repoRoot);
        if (string.IsNullOrWhiteSpace(resolvedPath) || !File.Exists(resolvedPath))
            return DefaultCatalog;

        try
        {
            string raw = File.ReadAllText(resolvedPath).TrimStart('\uFEFF');
            var doc = JsonSerializer.Deserialize<CatalogFileDto>(raw, JsonOpts);
            if (doc == null) return DefaultCatalog;

            var embedded = DefaultCatalog;
            var methods = new Dictionary<string, TrainingMethodSpec>(StringComparer.OrdinalIgnoreCase);
            foreach (var kv in embedded.Methods)
                methods[kv.Key] = kv.Value;

            if (doc.Methods != null)
            {
                foreach (var kv in doc.Methods)
                {
                    if (string.IsNullOrWhiteSpace(kv.Key) || kv.Value == null) continue;
                    string key = kv.Key.Trim().ToLowerInvariant();
                    var fallback = methods.TryGetValue(key, out var existing) ? existing : embedded.Methods["sft"];
                    methods[key] = new TrainingMethodSpec(
                        Id: key,
                        DisplayName: string.IsNullOrWhiteSpace(kv.Value.DisplayName) ? fallback.DisplayName : kv.Value.DisplayName,
                        ShortLabel: string.IsNullOrWhiteSpace(kv.Value.ShortLabel) ? fallback.ShortLabel : kv.Value.ShortLabel,
                        Trainer: string.IsNullOrWhiteSpace(kv.Value.Trainer) ? fallback.Trainer : kv.Value.Trainer,
                        VramMultiplier: kv.Value.VramMultiplier > 0 ? kv.Value.VramMultiplier : fallback.VramMultiplier,
                        VramOverheadGb: kv.Value.VramOverheadGb >= 0 ? kv.Value.VramOverheadGb : fallback.VramOverheadGb,
                        RequiresPreferencePairs: kv.Value.RequiresPreferencePairs ?? fallback.RequiresPreferencePairs,
                        RequiresVerifiableRewards: kv.Value.RequiresVerifiableRewards ?? fallback.RequiresVerifiableRewards,
                        Description: string.IsNullOrWhiteSpace(kv.Value.Description) ? fallback.Description : kv.Value.Description);
                }
            }

            var packs = new List<DatasetPackSpec>();
            if (doc.Packs != null && doc.Packs.Count > 0)
            {
                foreach (var p in doc.Packs)
                {
                    if (p == null || string.IsNullOrWhiteSpace(p.Id)) continue;
                    packs.Add(new DatasetPackSpec(
                        Id: p.Id.Trim().ToLowerInvariant(),
                        DisplayName: string.IsNullOrWhiteSpace(p.DisplayName) ? p.Id.Trim() : p.DisplayName.Trim(),
                        Description: p.Description ?? "",
                        Verifiability: string.IsNullOrWhiteSpace(p.Verifiability) ? "mixed" : p.Verifiability.Trim().ToLowerInvariant(),
                        HasPreferencePairs: p.HasPreferencePairs,
                        DefaultRewardFn: p.DefaultRewardFn));
                }
            }
            if (packs.Count == 0)
                packs.AddRange(embedded.Packs);

            var pol = doc.AdvisorPolicy ?? AdvisorPolicyConfig.Default;
            var cleanPolicy = new AdvisorPolicyConfig(
                VerifiableWeightThreshold: pol.VerifiableWeightThreshold > 0 ? pol.VerifiableWeightThreshold : 0.50,
                StylisticWeightThreshold: pol.StylisticWeightThreshold > 0 ? pol.StylisticWeightThreshold : 0.50,
                PreferenceWeightThreshold: pol.PreferenceWeightThreshold > 0 ? pol.PreferenceWeightThreshold : 0.50,
                LowVerifiableCeilingForDpo: pol.LowVerifiableCeilingForDpo >= 0 ? pol.LowVerifiableCeilingForDpo : 0.30,
                MoeOffloadBonusGb: pol.MoeOffloadBonusGb >= 0 ? pol.MoeOffloadBonusGb : 2.5,
                MoeOffloadMinGpuGb: pol.MoeOffloadMinGpuGb > 0 ? pol.MoeOffloadMinGpuGb : 20.0,
                VramSafetyMarginGb: pol.VramSafetyMarginGb >= 0 ? pol.VramSafetyMarginGb : 0.5,
                TightGrpoHeadroomGb: pol.TightGrpoHeadroomGb >= 0 ? pol.TightGrpoHeadroomGb : 2.5,
                ConsecutiveRejectionRecoveryCount: pol.ConsecutiveRejectionRecoveryCount > 0 ? pol.ConsecutiveRejectionRecoveryCount : 2);

            return new TrainingPacksCatalog(
                SchemaVersion: doc.SchemaVersion > 0 ? doc.SchemaVersion : 1,
                Methods: methods,
                Packs: packs,
                AdvisorPolicy: cleanPolicy,
                SourcePath: resolvedPath);
        }
        catch
        {
            return DefaultCatalog;
        }
    }

    public static TrainingAdvisorRecommendation Recommend(
        TrainingAdvisorInput input,
        TrainingPacksCatalog? catalog = null)
    {
        if (input == null) throw new ArgumentNullException(nameof(input));
        var cat = catalog ?? DefaultCatalog;
        var policy = cat.AdvisorPolicy;
        var model = input.Model ?? new TrainingAdvisorModelInfo("unknown", 0.0, false, true, "", false, 0.0, IsIncomplete: true);
        var history = input.History ?? TrainingAdvisorHistorySummary.Empty;

        // 1. Derive real model checkpoint size from GGUF tensor params / TotalBytes (never fake 8B / 4.5 GB on unknown or incomplete models)
        bool unknownOrIncomplete = model.IsIncomplete || (model.SizeGb <= 0.0 && model.ParamBillions <= 0.0);
        double sizeGb = model.SizeGb;
        if (sizeGb <= 0.0 && model.ParamBillions > 0.0)
        {
            sizeGb = Math.Round(model.ParamBillions * 0.60, 2);
        }

        // 2. Compute GPU VRAM budget (with MoE expert offload bonus on >= 20 GB GPUs)
        bool hasGpu = input.GpuVramGb > 0.0 && double.IsFinite(input.GpuVramGb);
        bool moeBonusApplied = hasGpu && model.IsMoe && input.GpuVramGb >= policy.MoeOffloadMinGpuGb;
        double effectiveVramGb = hasGpu
            ? input.GpuVramGb + (moeBonusApplied ? policy.MoeOffloadBonusGb : 0.0)
            : 0.0;
        double usableVramGb = Math.Max(0.0, effectiveVramGb - policy.VramSafetyMarginGb);

        var sftSpec = cat.GetMethodSpec(TrainingMethod.Sft);
        var grpoSpec = cat.GetMethodSpec(TrainingMethod.Grpo);
        var dpoSpec = cat.GetMethodSpec(TrainingMethod.Dpo);

        double sftEstGb = sizeGb > 0.0 ? Math.Round(sizeGb * sftSpec.VramMultiplier + sftSpec.VramOverheadGb, 2) : 0.0;
        double grpoEstGb = sizeGb > 0.0 ? Math.Round(sizeGb * grpoSpec.VramMultiplier + grpoSpec.VramOverheadGb, 2) : 0.0;
        double dpoEstGb = sizeGb > 0.0 ? Math.Round(sizeGb * dpoSpec.VramMultiplier + dpoSpec.VramOverheadGb, 2) : 0.0;

        bool sftFits = !unknownOrIncomplete && hasGpu && sftEstGb > 0.0 && sftEstGb <= usableVramGb + 1e-6;
        bool grpoFits = !unknownOrIncomplete && hasGpu && grpoEstGb > 0.0 && grpoEstGb <= usableVramGb + 1e-6;
        bool dpoFits = !unknownOrIncomplete && hasGpu && dpoEstGb > 0.0 && dpoEstGb <= usableVramGb + 1e-6;

        // 3. Normalize dataset weights and aggregate pack capabilities
        var rawDatasets = (input.Datasets != null && input.Datasets.Count > 0)
            ? input.Datasets
            : new[] { new DatasetPackSelection("general", 1.0) };

        double totalWeight = 0.0;
        foreach (var ds in rawDatasets)
        {
            if (ds != null && ds.Weight > 0.0 && double.IsFinite(ds.Weight))
                totalWeight += ds.Weight;
        }
        bool useUniform = totalWeight <= 0.0;
        double denom = useUniform ? Math.Max(1, rawDatasets.Count) : totalWeight;

        double verifiableWeight = 0.0;
        double stylisticWeight = 0.0;
        double preferenceWeight = 0.0;
        double customDpoWeight = 0.0;
        double customGrpoWeight = 0.0;

        foreach (var ds in rawDatasets)
        {
            if (ds == null) continue;
            double w = useUniform ? (1.0 / denom) : (ds.Weight > 0.0 && double.IsFinite(ds.Weight) ? ds.Weight / denom : 0.0);
            if (w <= 0.0) continue;

            string pid = (ds.PackId ?? "").Trim().ToLowerInvariant();
            string fmt = NormalizeCustomFormat(ds.CustomFormat);

            if (pid == "custom")
            {
                if (fmt == "dpo_pairs")
                {
                    preferenceWeight += w;
                    customDpoWeight += w;
                }
                else if (fmt == "grpo_verifiable")
                {
                    verifiableWeight += w;
                    customGrpoWeight += w;
                }
            }
            else if (cat.TryGetPack(pid, out var packSpec) && packSpec != null)
            {
                if (string.Equals(packSpec.Verifiability, "executable_tests", StringComparison.OrdinalIgnoreCase)
                    || string.Equals(packSpec.Verifiability, "symbolic_answer", StringComparison.OrdinalIgnoreCase))
                {
                    verifiableWeight += w;
                }
                else if (string.Equals(packSpec.Verifiability, "stylistic_rubric", StringComparison.OrdinalIgnoreCase))
                {
                    stylisticWeight += w;
                }

                if (packSpec.HasPreferencePairs)
                {
                    preferenceWeight += w;
                }
            }
        }

        const double eps = 1e-9;
        bool sftSupported = true;
        bool grpoSupported = verifiableWeight > eps;
        bool dpoSupported = preferenceWeight > eps;

        double grpoHeadroomGb = usableVramGb - grpoEstGb;
        double dpoHeadroomGb = usableVramGb - dpoEstGb;

        // 4. Build method feasibility matrix ("sft", "grpo", "dpo")
        var matrix = new Dictionary<string, MethodFeasibility>(StringComparer.OrdinalIgnoreCase)
        {
            ["sft"] = new MethodFeasibility(
                SupportedByPacks: sftSupported,
                FitsVram: sftFits,
                EstimatedVramGb: sftEstGb,
                Note: BuildFeasibilityNote("SFT", sftSupported, sftFits, hasGpu, sftEstGb, usableVramGb,
                    tight: false, unsupportedHint: "")),
            ["grpo"] = new MethodFeasibility(
                SupportedByPacks: grpoSupported,
                FitsVram: grpoFits,
                EstimatedVramGb: grpoEstGb,
                Note: BuildFeasibilityNote("GRPO", grpoSupported, grpoFits, hasGpu, grpoEstGb, usableVramGb,
                    tight: grpoFits && grpoHeadroomGb < policy.TightGrpoHeadroomGb,
                    unsupportedHint: "Needs verifiable packs (Coding/Math/Custom RL)")),
            ["dpo"] = new MethodFeasibility(
                SupportedByPacks: dpoSupported,
                FitsVram: dpoFits,
                EstimatedVramGb: dpoEstGb,
                Note: BuildFeasibilityNote("DPO", dpoSupported, dpoFits, hasGpu, dpoEstGb, usableVramGb,
                    tight: dpoFits && dpoHeadroomGb < 1.5,
                    unsupportedHint: "Needs preference pairs (Literature/Coding/General/Custom DPO)"))
        };

        // 5. Deterministic decision policy
        var warnings = new List<string>();
        TrainingMethod recommended;
        double confidence;
        string headline;
        string rationale;

        string fitState = (history.FitState ?? "none").Trim().ToLowerInvariant();
        bool isBase = model.IsBaseModel || !model.IsInstruct;
        bool isOverfitting = fitState == "overfitting";
        bool isPlateau = fitState == "plateau";
        bool hasRejectionStreak = history.ConsecutiveRejections >= policy.ConsecutiveRejectionRecoveryCount;
        bool needsRecovery = isOverfitting || isPlateau || hasRejectionStreak;

        string modelLabel = string.IsNullOrWhiteSpace(model.Tag) ? "active model" : model.Tag;

        if (unknownOrIncomplete)
        {
            recommended = TrainingMethod.Sft;
            confidence = 0.25;
            headline = "Incomplete or unknown model size — VRAM fit unverified";
            rationale = string.Format(
                CultureInfo.InvariantCulture,
                "{0} has incomplete multi-shard files or unknown GGUF parameter/byte size. Finish downloading all shards and rescan before launching training.",
                modelLabel);
            warnings.Add($"Model '{modelLabel}' is incomplete or has unknown GGUF size; FitsVram=false across SFT, GRPO, and DPO.");
        }
        else if (!hasGpu)
        {
            recommended = TrainingMethod.Sft;
            confidence = 0.55;
            headline = "No GPU detected — defaulting to SFT (rsLoRA)";
            rationale = string.Format(
                CultureInfo.InvariantCulture,
                "No CUDA GPU VRAM was detected for {0}; defaulting to lowest-footprint SFT (~{1:0.0} GB est.) until a GPU host is connected.",
                modelLabel, sftEstGb);
            warnings.Add("No GPU VRAM detected (0 GB); single-GPU training fit cannot be verified.");
        }
        else if (isBase)
        {
            recommended = TrainingMethod.Sft;
            confidence = 0.94;
            headline = "Base model detected — start with SFT (rsLoRA)";
            rationale = string.Format(
                CultureInfo.InvariantCulture,
                "{0} is a base/pretrained checkpoint without instruction alignment. Run supervised fine-tuning (SFT) first (~{1:0.0} GB est.) before applying RL (GRPO/DPO).",
                modelLabel, sftEstGb);
        }
        else if (customDpoWeight + eps >= policy.PreferenceWeightThreshold)
        {
            if (dpoFits)
            {
                recommended = TrainingMethod.Dpo;
                confidence = 0.95;
                headline = "Custom preference-pair dataset — Preference RL (DPO)";
                rationale = string.Format(
                    CultureInfo.InvariantCulture,
                    "Selected custom dataset provides pairwise chosen/rejected preferences (dpo_pairs). DPO with implicit PEFT reference fits within {0:0.0} GB GPU (~{1:0.0} GB est.).",
                    input.GpuVramGb, dpoEstGb);
            }
            else
            {
                recommended = TrainingMethod.Sft;
                confidence = 0.78;
                headline = "DPO exceeds GPU VRAM — fallback to SFT (rsLoRA)";
                rationale = string.Format(
                    CultureInfo.InvariantCulture,
                    "Custom dpo_pairs dataset prefers DPO (~{0:0.0} GB est.), which exceeds usable VRAM ({1:0.0} GB). Falling back to lower-VRAM SFT (~{2:0.0} GB est.).",
                    dpoEstGb, usableVramGb, sftEstGb);
                warnings.Add(string.Format(
                    CultureInfo.InvariantCulture,
                    "DPO requires ~{0:0.0} GB VRAM (usable budget {1:0.0} GB); fell back to SFT.",
                    dpoEstGb, usableVramGb));
            }
        }
        else if (customGrpoWeight + eps >= policy.VerifiableWeightThreshold)
        {
            if (grpoFits)
            {
                recommended = TrainingMethod.Grpo;
                confidence = 0.95;
                headline = "Custom verifiable dataset — RL (GRPO)";
                rationale = string.Format(
                    CultureInfo.InvariantCulture,
                    "Selected custom dataset provides executable/verifiable ground-truth rewards (grpo_verifiable). GRPO fits within {0:0.0} GB GPU (~{1:0.0} GB est.).",
                    input.GpuVramGb, grpoEstGb);
            }
            else
            {
                recommended = TrainingMethod.Sft;
                confidence = 0.78;
                headline = "GRPO exceeds GPU VRAM — fallback to SFT (rsLoRA)";
                rationale = string.Format(
                    CultureInfo.InvariantCulture,
                    "Custom grpo_verifiable dataset prefers GRPO (~{0:0.0} GB est.), which exceeds usable VRAM ({1:0.0} GB). Falling back to SFT (~{2:0.0} GB est.).",
                    grpoEstGb, usableVramGb, sftEstGb);
                warnings.Add(string.Format(
                    CultureInfo.InvariantCulture,
                    "GRPO requires ~{0:0.0} GB VRAM (usable budget {1:0.0} GB); fell back to SFT.",
                    grpoEstGb, usableVramGb));
            }
        }
        else if (needsRecovery && verifiableWeight + eps >= policy.VerifiableWeightThreshold)
        {
            if (grpoSupported && grpoFits)
            {
                recommended = TrainingMethod.Grpo;
                confidence = 0.93;
                headline = "SFT plateau/recovery on verifiable tasks — switch to RL (GRPO)";
                rationale = string.Format(
                    CultureInfo.InvariantCulture,
                    "After {0} SFT round(s) ({1}), verifiable packs ({2:0}% weight) benefit from ground-truth code/math reward optimization via GRPO (~{3:0.0} GB est.).",
                    history.PriorSftRounds, DescribeRecoveryTrigger(fitState, history.ConsecutiveRejections), verifiableWeight * 100.0, grpoEstGb);
            }
            else
            {
                recommended = TrainingMethod.Sft;
                confidence = 0.79;
                headline = "Tight VRAM for GRPO — stay on SFT (rsLoRA)";
                rationale = string.Format(
                    CultureInfo.InvariantCulture,
                    "History ({0}) and verifiable packs favor GRPO (~{1:0.0} GB est.), but GPU usable budget is {2:0.0} GB. Retaining SFT (~{3:0.0} GB est.) to avoid OOM.",
                    DescribeRecoveryTrigger(fitState, history.ConsecutiveRejections), grpoEstGb, usableVramGb, sftEstGb);
                warnings.Add(string.Format(
                    CultureInfo.InvariantCulture,
                    "GRPO (~{0:0.0} GB) does not fit usable VRAM ({1:0.0} GB); falling back to SFT.",
                    grpoEstGb, usableVramGb));
            }
        }
        else if (needsRecovery
                 && verifiableWeight <= policy.LowVerifiableCeilingForDpo + eps
                 && preferenceWeight + eps >= policy.PreferenceWeightThreshold)
        {
            if (dpoFits)
            {
                recommended = TrainingMethod.Dpo;
                confidence = 0.91;
                headline = "Overfitting/rejection recovery — switch to Preference RL (DPO)";
                rationale = string.Format(
                    CultureInfo.InvariantCulture,
                    "History shows {0} after {1} SFT round(s) on non-verifiable preference packs ({2:0}% pref weight). Switching to DPO (~{3:0.0} GB est., ref_model=None) regularizes outputs against chosen/rejected pairs.",
                    DescribeRecoveryTrigger(fitState, history.ConsecutiveRejections), history.PriorSftRounds, preferenceWeight * 100.0, dpoEstGb);
            }
            else
            {
                recommended = TrainingMethod.Sft;
                confidence = 0.77;
                headline = "DPO exceeds GPU VRAM — stay on SFT (rsLoRA)";
                rationale = string.Format(
                    CultureInfo.InvariantCulture,
                    "Recovery on preference packs favors DPO (~{0:0.0} GB est.), which exceeds usable VRAM ({1:0.0} GB). Staying on SFT (~{2:0.0} GB est.).",
                    dpoEstGb, usableVramGb, sftEstGb);
                warnings.Add(string.Format(
                    CultureInfo.InvariantCulture,
                    "DPO (~{0:0.0} GB) exceeds usable VRAM ({1:0.0} GB); falling back to SFT.",
                    dpoEstGb, usableVramGb));
            }
        }
        else if (verifiableWeight + eps >= policy.VerifiableWeightThreshold)
        {
            if (grpoSupported && grpoFits)
            {
                recommended = TrainingMethod.Grpo;
                confidence = history.PriorSftRounds > 0 ? 0.92 : 0.87;
                headline = "Verifiable coding/math packs — RL (GRPO) recommended";
                rationale = string.Format(
                    CultureInfo.InvariantCulture,
                    "Instruct model {0} with {1:0}% verifiable pack weight (executable code tests / exact math answers) gains highest accuracy from GRPO RL (~{2:0.0} GB est.).",
                    modelLabel, verifiableWeight * 100.0, grpoEstGb);
            }
            else
            {
                recommended = TrainingMethod.Sft;
                confidence = 0.79;
                headline = "GRPO exceeds GPU VRAM — fallback to SFT (rsLoRA)";
                rationale = string.Format(
                    CultureInfo.InvariantCulture,
                    "Verifiable packs ({0:0}% weight) prefer GRPO (~{1:0.0} GB est.), but usable VRAM is {2:0.0} GB. Falling back to SFT (~{3:0.0} GB est.).",
                    verifiableWeight * 100.0, grpoEstGb, usableVramGb, sftEstGb);
                warnings.Add(string.Format(
                    CultureInfo.InvariantCulture,
                    "GRPO requires ~{0:0.0} GB VRAM (usable budget {1:0.0} GB); fell back to SFT.",
                    grpoEstGb, usableVramGb));
            }
        }
        else if (stylisticWeight + eps >= policy.StylisticWeightThreshold
                 && preferenceWeight + eps >= policy.PreferenceWeightThreshold
                 && verifiableWeight <= policy.LowVerifiableCeilingForDpo + eps)
        {
            if (dpoSupported && dpoFits)
            {
                recommended = TrainingMethod.Dpo;
                confidence = 0.91;
                headline = "Literature & writing mix — Preference RL (DPO) recommended";
                rationale = string.Format(
                    CultureInfo.InvariantCulture,
                    "Stylistic/prose tasks ({0:0}% literature weight) have no binary code/math oracle; DPO pairwise alignment (~{1:0.0} GB est., implicit PEFT ref) optimizes writing quality directly.",
                    stylisticWeight * 100.0, dpoEstGb);
            }
            else
            {
                recommended = TrainingMethod.Sft;
                confidence = 0.78;
                headline = "DPO unavailable for VRAM — fallback to SFT (rsLoRA)";
                rationale = string.Format(
                    CultureInfo.InvariantCulture,
                    "Stylistic packs favor DPO (~{0:0.0} GB est.), which exceeds usable VRAM ({1:0.0} GB). Falling back to SFT (~{2:0.0} GB est.).",
                    dpoEstGb, usableVramGb, sftEstGb);
                warnings.Add(string.Format(
                    CultureInfo.InvariantCulture,
                    "DPO requires ~{0:0.0} GB VRAM (usable budget {1:0.0} GB); fell back to SFT.",
                    dpoEstGb, usableVramGb));
            }
        }
        else if (preferenceWeight + eps >= policy.PreferenceWeightThreshold
                 && verifiableWeight <= policy.LowVerifiableCeilingForDpo + eps)
        {
            if (history.PriorSftRounds <= 0)
            {
                recommended = TrainingMethod.Sft;
                confidence = 0.86;
                headline = "Cold start on general mix — start with SFT (rsLoRA)";
                rationale = string.Format(
                    CultureInfo.InvariantCulture,
                    "No prior SFT rounds recorded for {0} on general/mixed data. Establish domain baseline with SFT (~{1:0.0} GB est.) first, then advance to DPO.",
                    modelLabel, sftEstGb);
            }
            else if (dpoSupported && dpoFits)
            {
                recommended = TrainingMethod.Dpo;
                confidence = 0.88;
                headline = "Post-SFT general alignment — advance to Preference RL (DPO)";
                rationale = string.Format(
                    CultureInfo.InvariantCulture,
                    "After {0} prior SFT round(s) on general/preference data, DPO (~{1:0.0} GB est.) sharpens response helpfulness and style without full reference-model duplication.",
                    history.PriorSftRounds, dpoEstGb);
            }
            else
            {
                recommended = TrainingMethod.Sft;
                confidence = 0.78;
                headline = "DPO exceeds GPU VRAM — continue with SFT (rsLoRA)";
                rationale = string.Format(
                    CultureInfo.InvariantCulture,
                    "Post-SFT general mix favors DPO (~{0:0.0} GB est.), which exceeds usable VRAM ({1:0.0} GB). Continuing with SFT (~{2:0.0} GB est.).",
                    dpoEstGb, usableVramGb, sftEstGb);
                warnings.Add(string.Format(
                    CultureInfo.InvariantCulture,
                    "DPO requires ~{0:0.0} GB VRAM (usable budget {1:0.0} GB); continuing with SFT.",
                    dpoEstGb, usableVramGb));
            }
        }
        else
        {
            recommended = TrainingMethod.Sft;
            confidence = 0.88;
            headline = "Supervised dataset mix — SFT (rsLoRA) recommended";
            rationale = string.Format(
                CultureInfo.InvariantCulture,
                "Selected dataset mix uses standard supervised chat/text examples without dominant verifiable rewards or preference pairs. SFT (rsLoRA, ~{0:0.0} GB est.) is the safest fit.",
                sftEstGb);
        }

        // 6. Post-selection VRAM headroom & rollout safety warnings
        if (hasGpu && recommended == TrainingMethod.Grpo && grpoHeadroomGb < policy.TightGrpoHeadroomGb)
        {
            string moeSuffix = moeBonusApplied ? " with MoE expert offload" : "";
            warnings.Add(string.Format(
                CultureInfo.InvariantCulture,
                "Tight GRPO VRAM headroom ({0:0.0} GB free{1}; est. {2:0.0} GB). Trainer will auto-reduce num_generations (4 -> 2) and rollout steps may take longer.",
                Math.Max(0.0, grpoHeadroomGb), moeSuffix, grpoEstGb));
        }
        else if (hasGpu && recommended == TrainingMethod.Dpo && dpoHeadroomGb < 1.5)
        {
            warnings.Add(string.Format(
                CultureInfo.InvariantCulture,
                "Tight DPO VRAM headroom ({0:0.0} GB free; est. {1:0.0} GB). Implicit PEFT reference (ref_model=None) is enforced.",
                Math.Max(0.0, dpoHeadroomGb), dpoEstGb));
        }
        else if (hasGpu && recommended == TrainingMethod.Sft && !sftFits)
        {
            warnings.Add(string.Format(
                CultureInfo.InvariantCulture,
                "SFT estimate (~{0:0.0} GB) exceeds usable GPU VRAM ({1:0.0} GB); expect CPU layer offload or OOM.",
                sftEstGb, usableVramGb));
        }

        return new TrainingAdvisorRecommendation(
            RecommendedMethod: recommended,
            Confidence: Math.Round(Math.Clamp(confidence, 0.0, 1.0), 2),
            Headline: headline,
            Rationale: rationale,
            Warnings: warnings.ToArray(),
            MethodMatrix: matrix,
            EvaluatedUtc: DateTimeOffset.UtcNow);
    }

    /// <summary>
    /// Inspects up to 5 non-empty lines of a local .jsonl dataset to auto-detect schema compatibility:
    /// "dpo_pairs", "grpo_verifiable", "messages", "prompt_completion", "text", or "unknown".
    /// </summary>
    public static string DetectCustomJsonlSchema(string? filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath) || !File.Exists(filePath))
            return "unknown";

        try
        {
            using var reader = new StreamReader(filePath);
            int inspected = 0;
            while (inspected < 5)
            {
                string? line = reader.ReadLine();
                if (line == null) break;
                line = line.Trim();
                if (line.Length == 0) continue;
                inspected++;

                using var doc = JsonDocument.Parse(line);
                if (doc.RootElement.ValueKind != JsonValueKind.Object) continue;
                var root = doc.RootElement;

                bool hasChosen = HasPropertyIgnoreCase(root, "chosen");
                bool hasRejected = HasPropertyIgnoreCase(root, "rejected");
                if (hasChosen && hasRejected)
                    return "dpo_pairs";

                bool hasPrompt = HasPropertyIgnoreCase(root, "prompt") || HasPropertyIgnoreCase(root, "question") || HasPropertyIgnoreCase(root, "problem");
                bool hasVerifier = HasPropertyIgnoreCase(root, "tests")
                    || HasPropertyIgnoreCase(root, "test_code")
                    || HasPropertyIgnoreCase(root, "unit_tests")
                    || HasPropertyIgnoreCase(root, "expected_answer")
                    || HasPropertyIgnoreCase(root, "ground_truth")
                    || HasPropertyIgnoreCase(root, "answer");
                if (hasPrompt && hasVerifier)
                    return "grpo_verifiable";

                if (HasPropertyIgnoreCase(root, "messages") || HasPropertyIgnoreCase(root, "conversations"))
                    return "messages";

                if (hasPrompt && (HasPropertyIgnoreCase(root, "completion") || HasPropertyIgnoreCase(root, "response") || HasPropertyIgnoreCase(root, "output")))
                    return "prompt_completion";

                if (HasPropertyIgnoreCase(root, "text"))
                    return "text";
            }
        }
        catch { }

        return "unknown";
    }

    private static bool HasPropertyIgnoreCase(JsonElement obj, string name)
    {
        foreach (var prop in obj.EnumerateObject())
        {
            if (string.Equals(prop.Name, name, StringComparison.OrdinalIgnoreCase))
                return true;
        }
        return false;
    }

    private static string NormalizeCustomFormat(string? customFormat)
    {
        string fmt = (customFormat ?? "").Trim().ToLowerInvariant();
        return fmt switch
        {
            "dpo_pairs" or "dpo" or "preference" or "preference_pairs" or "chosen_rejected" or "pairwise" => "dpo_pairs",
            "grpo_verifiable" or "grpo" or "verifiable" or "rl_verifiable" or "code_tests" or "math_exact" => "grpo_verifiable",
            "messages" or "chat" or "sft" => "messages",
            "prompt_completion" => "prompt_completion",
            "text" => "text",
            _ => ""
        };
    }

    private static string DescribeRecoveryTrigger(string fitState, int consecutiveRejections)
    {
        if (fitState == "overfitting" && consecutiveRejections > 0)
            return $"overfitting + {consecutiveRejections} rejections";
        if (fitState == "overfitting")
            return "overfitting";
        if (fitState == "plateau")
            return "plateau";
        return $"{consecutiveRejections} consecutive rejections";
    }

    private static string BuildFeasibilityNote(
        string shortLabel,
        bool supported,
        bool fits,
        bool hasGpu,
        double estGb,
        double usableGb,
        bool tight,
        string unsupportedHint)
    {
        if (!hasGpu)
            return string.Format(CultureInfo.InvariantCulture, "No GPU detected (~{0:0.0} GB est.)", estGb);
        if (estGb <= 0.0)
            return "Incomplete/unknown model size (VRAM fit unverified)";
        if (!fits)
            return string.Format(CultureInfo.InvariantCulture, "Exceeds VRAM (~{0:0.0} GB > {1:0.0} GB usable)", estGb, usableGb);
        if (!supported)
            return string.Format(CultureInfo.InvariantCulture, "{0} (~{1:0.0} GB est.)", unsupportedHint, estGb);
        if (tight)
            return string.Format(CultureInfo.InvariantCulture, "Fits tight (~{0:0.0} GB est.)", estGb);
        return string.Format(CultureInfo.InvariantCulture, "{0} ready (~{1:0.0} GB est.)", shortLabel, estGb);
    }

    private static string? ResolveCatalogPath(string? repoRoot)
    {
        var candidates = new List<string>();
        if (!string.IsNullOrWhiteSpace(repoRoot))
        {
            if (repoRoot.EndsWith(".json", StringComparison.OrdinalIgnoreCase))
                candidates.Add(repoRoot);
            candidates.Add(Path.Combine(repoRoot, "local-aide", "training-staging", "training-packs.json"));
            candidates.Add(Path.Combine(repoRoot, "training-packs.json"));
        }

        string? envRoot = Environment.GetEnvironmentVariable("OFLO_REPO_ROOT")
                       ?? Environment.GetEnvironmentVariable("JSTACK_ROOT");
        if (!string.IsNullOrWhiteSpace(envRoot))
        {
            candidates.Add(Path.Combine(envRoot, "local-aide", "training-staging", "training-packs.json"));
        }

        foreach (var path in candidates)
        {
            if (File.Exists(path)) return path;
        }

        try
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            for (int i = 0; i < 8 && dir != null; i++, dir = dir.Parent)
            {
                string probe = Path.Combine(dir.FullName, "local-aide", "training-staging", "training-packs.json");
                if (File.Exists(probe)) return probe;
            }
        }
        catch { }

        return null;
    }

    private static TrainingPacksCatalog BuildEmbeddedDefaultCatalog()
    {
        var methods = new Dictionary<string, TrainingMethodSpec>(StringComparer.OrdinalIgnoreCase)
        {
            ["sft"] = new TrainingMethodSpec(
                Id: "sft",
                DisplayName: "SFT (rsLoRA)",
                ShortLabel: "SFT",
                Trainer: "SFTTrainer",
                VramMultiplier: 1.08,
                VramOverheadGb: 2.4,
                RequiresPreferencePairs: false,
                RequiresVerifiableRewards: false,
                Description: "Supervised fine-tuning with rank-stabilized LoRA. Lowest VRAM footprint; ideal for base models, new domains, and cold starts."),
            ["grpo"] = new TrainingMethodSpec(
                Id: "grpo",
                DisplayName: "RL — GRPO",
                ShortLabel: "GRPO",
                Trainer: "GRPOTrainer",
                VramMultiplier: 1.20,
                VramOverheadGb: 4.2,
                RequiresPreferencePairs: false,
                RequiresVerifiableRewards: true,
                Description: "Group Relative Policy Optimization using real executable code tests and exact math verifiers as ground-truth RL rewards."),
            ["dpo"] = new TrainingMethodSpec(
                Id: "dpo",
                DisplayName: "Preference RL — DPO",
                ShortLabel: "DPO",
                Trainer: "DPOTrainer",
                VramMultiplier: 1.14,
                VramOverheadGb: 3.0,
                RequiresPreferencePairs: true,
                RequiresVerifiableRewards: false,
                Description: "Direct Preference Optimization (implicit PEFT reference, ref_model=None) for prose, literature, style, and pairwise alignment.")
        };

        var packs = new List<DatasetPackSpec>
        {
            new("coding", "Coding", "Multi-language coding tasks with executable unit tests and AST checks.", "executable_tests", true, "code_execution_reward"),
            new("literature", "Literature & Writing", "Prose composition, literary critique, editing, and stylistic preference pairs.", "stylistic_rubric", true, null),
            new("math", "Math & Reasoning", "Step-by-step math and logic problems with exact verifiable answers.", "symbolic_answer", false, "math_exact_reward"),
            new("general", "General / Local Logs", "Balanced assistant dialogue, science QA, and redacted local offload logs.", "mixed", true, null),
            new("custom", "Custom (JSONL / HF)", "Your own local .jsonl file or HuggingFace dataset repo with auto schema detection.", "auto_detect", false, "auto_detect")
        };

        return new TrainingPacksCatalog(
            SchemaVersion: 1,
            Methods: methods,
            Packs: packs,
            AdvisorPolicy: AdvisorPolicyConfig.Default,
            SourcePath: "embedded-default");
    }

    private sealed class CatalogFileDto
    {
        [JsonPropertyName("schemaVersion")] public int SchemaVersion { get; set; } = 1;
        [JsonPropertyName("methods")] public Dictionary<string, MethodSpecDto>? Methods { get; set; }
        [JsonPropertyName("packs")] public List<PackSpecDto>? Packs { get; set; }
        [JsonPropertyName("advisorPolicy")] public AdvisorPolicyConfig? AdvisorPolicy { get; set; }
    }

    private sealed class MethodSpecDto
    {
        [JsonPropertyName("displayName")] public string? DisplayName { get; set; }
        [JsonPropertyName("shortLabel")] public string? ShortLabel { get; set; }
        [JsonPropertyName("trainer")] public string? Trainer { get; set; }
        [JsonPropertyName("vramMultiplier")] public double VramMultiplier { get; set; }
        [JsonPropertyName("vramOverheadGb")] public double VramOverheadGb { get; set; }
        [JsonPropertyName("requiresPreferencePairs")] public bool? RequiresPreferencePairs { get; set; }
        [JsonPropertyName("requiresVerifiableRewards")] public bool? RequiresVerifiableRewards { get; set; }
        [JsonPropertyName("description")] public string? Description { get; set; }
    }

    private sealed class PackSpecDto
    {
        [JsonPropertyName("id")] public string? Id { get; set; }
        [JsonPropertyName("displayName")] public string? DisplayName { get; set; }
        [JsonPropertyName("description")] public string? Description { get; set; }
        [JsonPropertyName("verifiability")] public string? Verifiability { get; set; }
        [JsonPropertyName("hasPreferencePairs")] public bool HasPreferencePairs { get; set; }
        [JsonPropertyName("defaultRewardFn")] public string? DefaultRewardFn { get; set; }
    }
}
