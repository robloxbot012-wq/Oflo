using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Domain;

[JsonConverter(typeof(JsonStringEnumConverter))]
public enum PricingSource
{
    UserOverride,
    LiteLlmCache,
    EmbeddedBaseline,
    Unavailable
}

[JsonConverter(typeof(JsonStringEnumConverter))]
public enum PricingMatchKind
{
    Exact,
    Normalized,
    FamilyLatest,
    Unavailable
}

public sealed record PricingResolution(
    string RequestedModel,
    string MatchedModel,
    ModelRate Rate,
    PricingSource Source,
    PricingMatchKind MatchKind
);

/// <summary>
/// 4-tier future-proof cloud model pricing service:
/// 1. User overrides (&lt;stateDir&gt;/pricing-overrides.json -&gt; PricingSource.UserOverride)
/// 2. 24h ETag-cached LiteLLM model_prices_and_context_window.json (PricingSource.LiteLlmCache)
/// 3. Exact/normalized embedded pricing-baseline.json OR structured future (family, tier) matcher
///    (e.g. claude-opus-5-5 -&gt; anthropic:opus, gpt-6-mini -&gt; openai:mini, gemini-3.5-pro -&gt; google:pro)
/// 4. Honest Unavailable ($0, never fabricated).
/// </summary>
public sealed class ModelPricingService
{
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNameCaseInsensitive = true,
        WriteIndented = true
    };

    private sealed class BaselineModelDto
    {
        [JsonPropertyName("family")] public string Family { get; set; } = "";
        [JsonPropertyName("tier")] public string Tier { get; set; } = "";
        [JsonPropertyName("inputPer1MUsd")] public decimal InputPer1MUsd { get; set; }
        [JsonPropertyName("outputPer1MUsd")] public decimal OutputPer1MUsd { get; set; }
        [JsonPropertyName("cacheReadPer1MUsd")] public decimal CacheReadPer1MUsd { get; set; }
    }

    private sealed class BaselineDocumentDto
    {
        [JsonPropertyName("models")] public Dictionary<string, BaselineModelDto>? Models { get; set; }
        [JsonPropertyName("familyTierDefaults")] public Dictionary<string, BaselineModelDto>? FamilyTierDefaults { get; set; }
    }

    internal sealed class LiteLlmCacheEnvelope
    {
        [JsonPropertyName("fetchedUtc")] public DateTimeOffset? FetchedUtc { get; set; }
        [JsonPropertyName("etag")] public string? Etag { get; set; }
        [JsonPropertyName("models")] public Dictionary<string, StoredRateDto> Models { get; set; } = new(StringComparer.OrdinalIgnoreCase);
    }

    internal sealed class StoredRateDto
    {
        [JsonPropertyName("inputPer1MUsd")] public decimal InputPer1MUsd { get; set; }
        [JsonPropertyName("outputPer1MUsd")] public decimal OutputPer1MUsd { get; set; }
        [JsonPropertyName("cacheReadPer1MUsd")] public decimal CacheReadPer1MUsd { get; set; }

        public ModelRate ToRate() => new(InputPer1MUsd, CacheReadPer1MUsd, OutputPer1MUsd);
        public static StoredRateDto FromRate(ModelRate r) => new()
        {
            InputPer1MUsd = r.UncachedInputPer1M,
            OutputPer1MUsd = r.OutputPer1M,
            CacheReadPer1MUsd = r.CacheReadPer1M
        };
    }

    private readonly object _gate = new();
    private readonly string _stateDir;
    private readonly Dictionary<string, ModelRate> _baselineModels = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, ModelRate> _baselineFamilyTiers = new(StringComparer.OrdinalIgnoreCase);
    private Dictionary<string, ModelRate> _userOverrides = new(StringComparer.OrdinalIgnoreCase);
    private LiteLlmCacheEnvelope _liteLlmCache = new();

    public ModelPricingService(string? stateDir = null)
    {
        _stateDir = string.IsNullOrWhiteSpace(stateDir)
            ? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "local-aide", "state")
            : stateDir;

        LoadEmbeddedBaseline();
        ReloadDiskCaches();
    }

    public string StateDir => _stateDir;
    public string OverridesPath => Path.Combine(_stateDir, "pricing-overrides.json");
    public string LiteLlmCachePath => Path.Combine(_stateDir, "pricing-litellm-cache.json");

    public DateTimeOffset? LiteLlmLastFetchedUtc
    {
        get { lock (_gate) return _liteLlmCache.FetchedUtc; }
    }

    public string? LiteLlmEtag
    {
        get { lock (_gate) return _liteLlmCache.Etag; }
    }

    public int LiteLlmModelCount
    {
        get { lock (_gate) return _liteLlmCache.Models.Count; }
    }

    public int BaselineModelCount => _baselineModels.Count;

    public void ReloadDiskCaches()
    {
        lock (_gate)
        {
            if (File.Exists(OverridesPath))
            {
                try
                {
                    string raw = File.ReadAllText(OverridesPath, Encoding.UTF8).TrimStart('\uFEFF');
                    var parsed = JsonSerializer.Deserialize<Dictionary<string, StoredRateDto>>(raw, JsonOpts);
                    if (parsed != null)
                    {
                        _userOverrides = parsed.ToDictionary(
                            kv => kv.Key.Trim().ToLowerInvariant(),
                            kv => kv.Value.ToRate(),
                            StringComparer.OrdinalIgnoreCase);
                    }
                }
                catch { }
            }
            else
            {
                _userOverrides = new Dictionary<string, ModelRate>(StringComparer.OrdinalIgnoreCase);
            }

            if (File.Exists(LiteLlmCachePath))
            {
                try
                {
                    string raw = File.ReadAllText(LiteLlmCachePath, Encoding.UTF8).TrimStart('\uFEFF');
                    var env = JsonSerializer.Deserialize<LiteLlmCacheEnvelope>(raw, JsonOpts);
                    if (env != null)
                    {
                        env.Models = new Dictionary<string, StoredRateDto>(env.Models ?? new(), StringComparer.OrdinalIgnoreCase);
                        _liteLlmCache = env;
                    }
                }
                catch { }
            }
            else
            {
                _liteLlmCache = new LiteLlmCacheEnvelope();
            }
        }
    }

    public void SetUserOverride(string modelKey, ModelRate rate, bool persist = true)
    {
        if (string.IsNullOrWhiteSpace(modelKey)) return;
        string cleanKey = modelKey.Trim().ToLowerInvariant();
        lock (_gate)
        {
            _userOverrides[cleanKey] = rate;
            if (persist) PersistOverridesUnsafe();
        }
    }

    public bool RemoveUserOverride(string modelKey, bool persist = true)
    {
        if (string.IsNullOrWhiteSpace(modelKey)) return false;
        lock (_gate)
        {
            bool removed = _userOverrides.Remove(modelKey.Trim().ToLowerInvariant());
            if (removed && persist) PersistOverridesUnsafe();
            return removed;
        }
    }

    public int IngestLiteLlmJson(string rawJson, string? etag = null, DateTimeOffset? fetchedUtc = null, bool persist = true)
    {
        var parsed = ParseLiteLlmCatalogJson(rawJson);
        lock (_gate)
        {
            _liteLlmCache = new LiteLlmCacheEnvelope
            {
                FetchedUtc = fetchedUtc ?? DateTimeOffset.UtcNow,
                Etag = etag ?? _liteLlmCache.Etag,
                Models = parsed
            };
            if (persist) PersistLiteLlmCacheUnsafe();
        }
        return parsed.Count;
    }

    internal void TouchLiteLlmCacheTimestamp(string? etag = null)
    {
        lock (_gate)
        {
            _liteLlmCache.FetchedUtc = DateTimeOffset.UtcNow;
            if (!string.IsNullOrWhiteSpace(etag)) _liteLlmCache.Etag = etag;
            PersistLiteLlmCacheUnsafe();
        }
    }

    public PricingResolution Resolve(string? rawModelId)
    {
        string requested = (rawModelId ?? "").Trim();
        if (string.IsNullOrEmpty(requested))
        {
            return new PricingResolution("", "", new ModelRate(0m, 0m, 0m), PricingSource.Unavailable, PricingMatchKind.Unavailable);
        }

        string exactKey = requested.ToLowerInvariant();
        string normKey = NormalizeModelKey(exactKey);

        // Local models have $0 cloud rate (not unavailable — skip false pricing)
        if (exactKey.StartsWith("qwen4", StringComparison.Ordinal)
            || exactKey.StartsWith("qwen2.5-coder:", StringComparison.Ordinal)
            || exactKey.Contains(":iq4", StringComparison.Ordinal)
            || exactKey.Contains(":q4", StringComparison.Ordinal)
            || exactKey.Contains(":q8", StringComparison.Ordinal)
            || exactKey == "zero-llm-parser"
            || exactKey == "ast-parser")
        {
            return new PricingResolution(requested, exactKey, new ModelRate(0m, 0m, 0m), PricingSource.EmbeddedBaseline, PricingMatchKind.Exact);
        }

        lock (_gate)
        {
            // Tier 1: User override
            if (_userOverrides.TryGetValue(exactKey, out var ovExact))
                return new PricingResolution(requested, exactKey, ovExact, PricingSource.UserOverride, PricingMatchKind.Exact);
            if (_userOverrides.TryGetValue(normKey, out var ovNorm))
                return new PricingResolution(requested, normKey, ovNorm, PricingSource.UserOverride, PricingMatchKind.Normalized);

            // Tier 2: 24h ETag-cached LiteLLM catalog
            if (_liteLlmCache.Models.TryGetValue(exactKey, out var llmExact))
                return new PricingResolution(requested, exactKey, llmExact.ToRate(), PricingSource.LiteLlmCache, PricingMatchKind.Exact);
            if (_liteLlmCache.Models.TryGetValue(normKey, out var llmNorm))
                return new PricingResolution(requested, normKey, llmNorm.ToRate(), PricingSource.LiteLlmCache, PricingMatchKind.Normalized);

            // Tier 4 exact/normalized embedded baseline before structured family fallback
            if (_baselineModels.TryGetValue(exactKey, out var baseExact))
                return new PricingResolution(requested, exactKey, baseExact, PricingSource.EmbeddedBaseline, PricingMatchKind.Exact);
            if (_baselineModels.TryGetValue(normKey, out var baseNorm))
                return new PricingResolution(requested, normKey, baseNorm, PricingSource.EmbeddedBaseline, PricingMatchKind.Normalized);

            // Tier 3: Future-proof structured (family, tier) matcher!
            var familyTier = ClassifyFamilyAndTier(normKey);
            if (familyTier.HasValue)
            {
                var (family, tier) = familyTier.Value;
                if (TryFindLatestInLiteLlm(_liteLlmCache.Models, family, tier, out string matchedName, out var liveRate))
                {
                    return new PricingResolution(requested, matchedName, liveRate, PricingSource.LiteLlmCache, PricingMatchKind.FamilyLatest);
                }

                string ftKey = $"{family}:{tier}";
                if (_baselineFamilyTiers.TryGetValue(ftKey, out var ftRate))
                {
                    return new PricingResolution(requested, ftKey, ftRate, PricingSource.EmbeddedBaseline, PricingMatchKind.FamilyLatest);
                }
            }
        }

        // Honest Unavailable ($0, never fabricated)
        return new PricingResolution(requested, "", new ModelRate(0m, 0m, 0m), PricingSource.Unavailable, PricingMatchKind.Unavailable);
    }

    public static decimal EstimateCostUsd(
        ModelRate rate,
        long uncachedInputTokens,
        long cacheReadTokens,
        long outputTokens)
        => EstimateCostUsd(rate, uncachedInputTokens, 0L, cacheReadTokens, outputTokens);

    public static decimal EstimateCostUsd(
        ModelRate rate,
        long uncachedInputTokens,
        long cacheCreationInputTokens,
        long cacheReadTokens,
        long outputTokens,
        decimal cacheCreationMultiplier = 1.25m)
    {
        decimal inUsd = Math.Max(0L, uncachedInputTokens) * rate.UncachedInputPer1M / 1_000_000m;
        decimal cacheWriteUsd = Math.Max(0L, cacheCreationInputTokens) * (rate.UncachedInputPer1M * cacheCreationMultiplier) / 1_000_000m;
        decimal cacheUsd = Math.Max(0L, cacheReadTokens) * rate.CacheReadPer1M / 1_000_000m;
        decimal outUsd = Math.Max(0L, outputTokens) * rate.OutputPer1M / 1_000_000m;
        return Math.Round(inUsd + cacheWriteUsd + cacheUsd + outUsd, 6, MidpointRounding.AwayFromZero);
    }

    /// <summary>
    /// Immutably stamps resolved USD/1M rates and <c>AvoidedCloudUsd</c> onto a <see cref="TelemetryEvent"/> v3.
    /// Already-stamped events are preserved unchanged so historical savings never drift retroactively.
    /// </summary>
    public void StampTelemetryEvent(TelemetryEvent ev)
    {
        if (ev == null) return;
        if (ev.AvoidedCloudUsd.HasValue && ev.ResolvedInputPer1M.HasValue && !string.IsNullOrWhiteSpace(ev.PricingSource))
            return;

        ev.SchemaVersion = Math.Max(ev.SchemaVersion, 3);
        string callerModel = (ev.CallerModel ?? "").Trim();
        var res = Resolve(callerModel);

        ev.ResolvedInputPer1M = res.Rate.UncachedInputPer1M;
        ev.ResolvedOutputPer1M = res.Rate.OutputPer1M;
        ev.ResolvedCacheReadPer1M = res.Rate.CacheReadPer1M;
        ev.PricingSource = res.Source.ToString();
        ev.PricingMatchKind = res.MatchKind.ToString();

        if (res.Source == PricingSource.Unavailable)
        {
            ev.AvoidedCloudUsd = 0m;
            return;
        }

        long uncachedSaved = Math.Max(0L, ev.NetCloudTokensSaved ?? Math.Max(0L, ev.PromptTokens - ev.CompletionTokens));
        long cacheTokens = Math.Max(0L, ev.CachedKvTokens ?? 0L);
        long outputAvoided = Math.Max(0L, ev.CompletionTokens);
        ev.AvoidedCloudUsd = EstimateCostUsd(res.Rate, uncachedSaved, cacheTokens, outputAvoided);
    }

    public static string NormalizeModelKey(string rawLower)
    {
        string s = (rawLower ?? "").Trim().ToLowerInvariant();
        string[] prefixes =
        {
            "openrouter/", "anthropic/", "openai/", "google/",
            "vertex_ai/", "bedrock/", "xai/", "deepseek/", "qwen/", "models/"
        };

        bool stripped;
        do
        {
            stripped = false;
            foreach (var p in prefixes)
            {
                if (s.StartsWith(p, StringComparison.Ordinal))
                {
                    s = s[p.Length..];
                    stripped = true;
                }
            }
        } while (stripped);

        // Strip trailing -YYYYMMDD
        if (s.Length > 9 && s[^9] == '-' && s[^8..].All(char.IsDigit))
            s = s[..^9];

        // Strip trailing -YYYY-MM-DD
        if (s.Length > 11 && s[^11] == '-' && s[^6] == '-' && s[^3] == '-'
            && s[^10..^6].All(char.IsDigit) && s[^5..^3].All(char.IsDigit) && s[^2..].All(char.IsDigit))
            s = s[..^11];

        foreach (var suffix in new[] { "-thinking", "-preview", "-latest", "-xhigh", "-high", "-medium", "-low" })
        {
            if (s.EndsWith(suffix, StringComparison.Ordinal) && s.Length > suffix.Length)
                s = s[..^suffix.Length];
        }

        return s;
    }

    public static (string Family, string Tier)? ClassifyFamilyAndTier(string normLower)
    {
        if (string.IsNullOrWhiteSpace(normLower)) return null;

        if (normLower.Contains("claude"))
        {
            string tier = normLower.Contains("opus") ? "opus"
                : normLower.Contains("haiku") ? "haiku"
                : "sonnet";
            return ("anthropic", tier);
        }

        if (normLower.StartsWith("gpt-", StringComparison.Ordinal)
            || normLower.StartsWith("chatgpt-", StringComparison.Ordinal)
            || normLower.StartsWith("codex", StringComparison.Ordinal))
        {
            string tier = normLower.Contains("nano") ? "nano"
                : normLower.Contains("codex") ? "codex"
                : normLower.Contains("mini") ? "mini"
                : normLower.Contains("pro") ? "pro"
                : "flagship";
            return ("openai", tier);
        }

        if (normLower.StartsWith("o1") || normLower.StartsWith("o3") || normLower.StartsWith("o4") || normLower.StartsWith("o5"))
        {
            string tier = normLower.Contains("pro") ? "pro"
                : normLower.Contains("mini") ? "reasoning-mini"
                : "reasoning";
            return ("openai", tier);
        }

        if (normLower.Contains("gemini"))
        {
            string tier = normLower.Contains("lite") || normLower.Contains("hydrogen") ? "lite"
                : normLower.Contains("flash") ? "flash"
                : "pro";
            return ("google", tier);
        }

        if (normLower.StartsWith("grok"))
        {
            string tier = normLower.Contains("code") || normLower.Contains("fast") ? "fast"
                : normLower.Contains("mini") ? "mini"
                : "flagship";
            return ("xai", tier);
        }

        if (normLower.StartsWith("deepseek"))
        {
            string tier = normLower.Contains("r1") || normLower.Contains("r2") || normLower.Contains("reasoner")
                ? "reasoning"
                : "chat";
            return ("deepseek", tier);
        }

        if (normLower.StartsWith("qwen"))
        {
            string tier = normLower.Contains("coder") ? "coder"
                : normLower.Contains("turbo") || normLower.Contains("flash") ? "fast"
                : normLower.Contains("plus") ? "plus"
                : "flagship";
            return ("qwen", tier);
        }

        return null;
    }

    private static bool TryFindLatestInLiteLlm(
        Dictionary<string, StoredRateDto> cacheModels,
        string family,
        string tier,
        out string matchedName,
        out ModelRate rate)
    {
        matchedName = "";
        rate = default;
        string? bestKey = null;
        StoredRateDto? bestDto = null;

        foreach (var kv in cacheModels)
        {
            string norm = NormalizeModelKey(kv.Key);
            var ft = ClassifyFamilyAndTier(norm);
            if (!ft.HasValue) continue;
            if (!string.Equals(ft.Value.Family, family, StringComparison.OrdinalIgnoreCase)) continue;
            if (!string.Equals(ft.Value.Tier, tier, StringComparison.OrdinalIgnoreCase)) continue;
            if (kv.Value.InputPer1MUsd <= 0m && kv.Value.OutputPer1MUsd <= 0m) continue;

            if (bestKey == null || string.CompareOrdinal(norm, bestKey) > 0)
            {
                bestKey = norm;
                bestDto = kv.Value;
            }
        }

        if (bestKey != null && bestDto != null)
        {
            matchedName = bestKey;
            rate = bestDto.ToRate();
            return true;
        }
        return false;
    }

    internal static Dictionary<string, StoredRateDto> ParseLiteLlmCatalogJson(string rawJson)
    {
        var result = new Dictionary<string, StoredRateDto>(StringComparer.OrdinalIgnoreCase);
        using var doc = JsonDocument.Parse(rawJson.TrimStart('\uFEFF'));
        if (doc.RootElement.ValueKind != JsonValueKind.Object)
            return result;

        foreach (var prop in doc.RootElement.EnumerateObject())
        {
            if (prop.Name == "sample_spec" || prop.Value.ValueKind != JsonValueKind.Object)
                continue;

            decimal? inPerTok = TryGetDecimal(prop.Value, "input_cost_per_token");
            decimal? outPerTok = TryGetDecimal(prop.Value, "output_cost_per_token");
            if (!inPerTok.HasValue && !outPerTok.HasValue)
                continue;

            decimal? cachePerTok = TryGetDecimal(prop.Value, "cache_read_input_token_cost");
            decimal in1M = Math.Round((inPerTok ?? 0m) * 1_000_000m, 6);
            decimal out1M = Math.Round((outPerTok ?? 0m) * 1_000_000m, 6);
            decimal cache1M = cachePerTok.HasValue
                ? Math.Round(cachePerTok.Value * 1_000_000m, 6)
                : Math.Round(in1M * 0.1m, 6);

            string key = prop.Name.Trim().ToLowerInvariant();
            result[key] = new StoredRateDto
            {
                InputPer1MUsd = in1M,
                OutputPer1MUsd = out1M,
                CacheReadPer1MUsd = cache1M
            };
        }

        return result;
    }

    private static decimal? TryGetDecimal(JsonElement obj, string propName)
    {
        if (!obj.TryGetProperty(propName, out var el)) return null;
        if (el.ValueKind == JsonValueKind.Number && el.TryGetDecimal(out var d)) return d;
        return null;
    }

    private void LoadEmbeddedBaseline()
    {
        string? json = ReadEmbeddedAsset("pricing-baseline.json");
        if (string.IsNullOrWhiteSpace(json))
        {
            // Fallback search upward to repo root for development/test runs
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            for (int i = 0; i < 8 && dir != null; i++, dir = dir.Parent)
            {
                string candidate = Path.Combine(dir.FullName, "rust", "oflo-core", "assets", "pricing-baseline.json");
                if (File.Exists(candidate))
                {
                    json = File.ReadAllText(candidate, Encoding.UTF8);
                    break;
                }
            }
        }

        if (string.IsNullOrWhiteSpace(json)) return;

        var doc = JsonSerializer.Deserialize<BaselineDocumentDto>(json.TrimStart('\uFEFF'), JsonOpts);
        if (doc?.Models != null)
        {
            foreach (var kv in doc.Models)
            {
                _baselineModels[kv.Key.Trim().ToLowerInvariant()] = new ModelRate(
                    kv.Value.InputPer1MUsd,
                    kv.Value.CacheReadPer1MUsd,
                    kv.Value.OutputPer1MUsd);
            }
        }
        if (doc?.FamilyTierDefaults != null)
        {
            foreach (var kv in doc.FamilyTierDefaults)
            {
                _baselineFamilyTiers[kv.Key.Trim().ToLowerInvariant()] = new ModelRate(
                    kv.Value.InputPer1MUsd,
                    kv.Value.CacheReadPer1MUsd,
                    kv.Value.OutputPer1MUsd);
            }
        }
    }

    internal static string? ReadEmbeddedAsset(string fileNameSuffix)
    {
        var asm = typeof(ModelPricingService).Assembly;
        string? resName = asm.GetManifestResourceNames()
            .FirstOrDefault(n => n.EndsWith(fileNameSuffix, StringComparison.OrdinalIgnoreCase));
        if (resName == null) return null;
        using var stream = asm.GetManifestResourceStream(resName);
        if (stream == null) return null;
        using var reader = new StreamReader(stream, Encoding.UTF8);
        return reader.ReadToEnd();
    }

    private void PersistOverridesUnsafe()
    {
        try
        {
            Directory.CreateDirectory(_stateDir);
            var dto = _userOverrides.ToDictionary(kv => kv.Key, kv => StoredRateDto.FromRate(kv.Value));
            string tmp = OverridesPath + ".tmp";
            File.WriteAllText(tmp, JsonSerializer.Serialize(dto, JsonOpts), new UTF8Encoding(false));
            File.Move(tmp, OverridesPath, overwrite: true);
        }
        catch { }
    }

    private void PersistLiteLlmCacheUnsafe()
    {
        try
        {
            Directory.CreateDirectory(_stateDir);
            string tmp = LiteLlmCachePath + ".tmp";
            File.WriteAllText(tmp, JsonSerializer.Serialize(_liteLlmCache, JsonOpts), new UTF8Encoding(false));
            File.Move(tmp, LiteLlmCachePath, overwrite: true);
        }
        catch { }
    }
}
