using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Globalization;
using System.Linq;
using System.Net;
using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace LocalAideMonitor.Models;

/// <summary>
/// Serializes enum values in strict camelCase (matching Rust <c>#[serde(rename_all = "camelCase")]</c>)
/// while accepting both camelCase and PascalCase during deserialization.
/// </summary>
public sealed class CamelCaseEnumConverter<T> : JsonConverter<T> where T : struct, Enum
{
    public override T Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.String)
        {
            string raw = (reader.GetString() ?? "").Trim();
            if (Enum.TryParse<T>(raw, ignoreCase: true, out var parsed))
                return parsed;
            string compact = raw.Replace("_", "").Replace("-", "");
            if (Enum.TryParse<T>(compact, ignoreCase: true, out var compactParsed))
                return compactParsed;
            if (typeof(T) == typeof(ClusterTrainSyncStrategy)
                && (compact.Equals("ddp", StringComparison.OrdinalIgnoreCase)
                    || compact.Equals("syncddp", StringComparison.OrdinalIgnoreCase)))
            {
                return (T)(object)ClusterTrainSyncStrategy.SyncDdpGloo;
            }
            if (typeof(T) == typeof(ClusterCapabilityLinkClass))
            {
                if (compact.Equals("wiredethernet", StringComparison.OrdinalIgnoreCase)
                    || compact.Equals("lanethernet", StringComparison.OrdinalIgnoreCase))
                    return (T)(object)ClusterCapabilityLinkClass.EthernetSwitch;
                if (compact.Equals("directethernet", StringComparison.OrdinalIgnoreCase))
                    return (T)(object)ClusterCapabilityLinkClass.EthernetDirect;
                if (compact.Equals("wifi", StringComparison.OrdinalIgnoreCase)
                    || compact.Equals("mixedlan", StringComparison.OrdinalIgnoreCase))
                    return (T)(object)ClusterCapabilityLinkClass.LanWifi;
            }
            if (typeof(T) == typeof(ClusterParallelismMode))
            {
                return (T)(object)ClusterEnumExtensions.ParseParallelismMode(raw);
            }
        }
        else if (reader.TokenType == JsonTokenType.Number && reader.TryGetInt32(out int num))
        {
            if (Enum.IsDefined(typeof(T), num))
                return (T)Enum.ToObject(typeof(T), num);
        }
        return default;
    }

    public override void Write(Utf8JsonWriter writer, T value, JsonSerializerOptions options)
    {
        string name = value.ToString();
        if (string.IsNullOrEmpty(name))
        {
            writer.WriteStringValue("");
            return;
        }
        string camel = char.ToLowerInvariant(name[0]) + name.Substring(1);
        writer.WriteStringValue(camel);
    }
}

/// <summary>
/// Serializes enum values in strict snake_case (matching Rust <c>#[serde(rename_all = "snake_case")]</c>)
/// while accepting snake_case, camelCase, and PascalCase during deserialization.
/// </summary>
public sealed class SnakeCaseEnumConverter<T> : JsonConverter<T> where T : struct, Enum
{
    public override T Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.String)
        {
            string raw = (reader.GetString() ?? "").Trim();
            if (Enum.TryParse<T>(raw, ignoreCase: true, out var parsed))
                return parsed;
            string compact = raw.Replace("_", "").Replace("-", "");
            if (Enum.TryParse<T>(compact, ignoreCase: true, out var compactParsed))
                return compactParsed;
        }
        else if (reader.TokenType == JsonTokenType.Number && reader.TryGetInt32(out int num))
        {
            if (Enum.IsDefined(typeof(T), num))
                return (T)Enum.ToObject(typeof(T), num);
        }
        return default;
    }

    public override void Write(Utf8JsonWriter writer, T value, JsonSerializerOptions options)
    {
        writer.WriteStringValue(ToSnakeCase(value.ToString()));
    }

    public static string ToSnakeCase(string name)
    {
        if (string.IsNullOrEmpty(name)) return "";
        var sb = new System.Text.StringBuilder(name.Length + 4);
        for (int i = 0; i < name.Length; i++)
        {
            char c = name[i];
            if (char.IsUpper(c))
            {
                if (i > 0) sb.Append('_');
                sb.Append(char.ToLowerInvariant(c));
            }
            else
            {
                sb.Append(c);
            }
        }
        return sb.ToString();
    }
}

/// <summary>
/// Serializes integer percentages/metrics cleanly as JSON integers while tolerating
/// floating-point or stringified numeric values during cross-language deserialization.
/// </summary>
public sealed class RoundedInt32JsonConverter : JsonConverter<int>
{
    public override int Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.Number)
        {
            if (reader.TryGetInt32(out int iv)) return iv;
            if (reader.TryGetDouble(out double dv) && double.IsFinite(dv))
                return (int)Math.Round(dv);
        }
        else if (reader.TokenType == JsonTokenType.String)
        {
            string? s = reader.GetString();
            if (int.TryParse(s, out int iv)) return iv;
            if (double.TryParse(s, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double dv)
                && double.IsFinite(dv))
                return (int)Math.Round(dv);
        }
        return 0;
    }

    public override void Write(Utf8JsonWriter writer, int value, JsonSerializerOptions options)
        => writer.WriteNumberValue(value);
}

/// <summary>
/// Tolerantly deserializes <c>clusterErrors</c> whether the daemon emits plain strings
/// or structured Rust <c>ClusterErrorEntry</c> objects (<c>{ nodeId, code, message, observedUtc }</c>).
/// </summary>
public sealed class FlexibleClusterErrorsConverter : JsonConverter<List<string>>
{
    public override List<string> Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        var result = new List<string>();
        if (reader.TokenType == JsonTokenType.Null)
            return result;
        if (reader.TokenType != JsonTokenType.StartArray)
        {
            using var _ = JsonDocument.ParseValue(ref reader);
            return result;
        }
        while (reader.Read() && reader.TokenType != JsonTokenType.EndArray)
        {
            if (reader.TokenType == JsonTokenType.String)
            {
                string s = (reader.GetString() ?? "").Trim();
                if (!string.IsNullOrEmpty(s))
                    result.Add(s);
            }
            else if (reader.TokenType == JsonTokenType.StartObject)
            {
                using var doc = JsonDocument.ParseValue(ref reader);
                var el = doc.RootElement;
                string nodeId = el.TryGetProperty("nodeId", out var nEl) && nEl.ValueKind == JsonValueKind.String
                    ? (nEl.GetString() ?? "").Trim() : "";
                string msg = el.TryGetProperty("message", out var mEl) && mEl.ValueKind == JsonValueKind.String
                    ? (mEl.GetString() ?? "").Trim() : "";
                string code = el.TryGetProperty("code", out var cEl) && cEl.ValueKind == JsonValueKind.String
                    ? (cEl.GetString() ?? "").Trim() : "";
                string summary = !string.IsNullOrEmpty(msg) ? msg : code;
                if (!string.IsNullOrEmpty(summary))
                    result.Add(string.IsNullOrEmpty(nodeId) ? summary : $"{nodeId}: {summary}");
            }
            else
            {
                using var _ = JsonDocument.ParseValue(ref reader);
            }
        }
        return result;
    }

    public override void Write(Utf8JsonWriter writer, List<string> value, JsonSerializerOptions options)
    {
        writer.WriteStartArray();
        if (value != null)
        {
            foreach (var item in value)
            {
                if (!string.IsNullOrWhiteSpace(item))
                    writer.WriteStringValue(item);
            }
        }
        writer.WriteEndArray();
    }
}

/// <summary>
/// Multi-NIC bound coordinator endpoint reported by Rust <c>BoundListenerMeta</c>
/// on <c>/oflo/cluster/status</c> (supports both camelCase and snake_case JSON keys).
/// </summary>
public sealed record BoundEndpointDto
{
    private string _localIp = "";
    private int _port = ClusterConfigDto.DefaultCoordinatorPort;
    private string _linkClass = "";
    private string _wireLinkClass = "";
    private string _adapterName = "";

    [JsonPropertyName("localIp")]
    public string LocalIp { get => _localIp; init => _localIp = value ?? ""; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("local_ip"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? LocalIpSnake { get => null; init { if (!string.IsNullOrEmpty(value) && string.IsNullOrEmpty(_localIp)) _localIp = value; } }

    [JsonPropertyName("port")]
    public int Port { get => _port; init => _port = value > 0 ? value : ClusterConfigDto.DefaultCoordinatorPort; }

    [JsonPropertyName("linkClass")]
    public string LinkClass { get => _linkClass; init => _linkClass = value ?? ""; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("link_class"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? LinkClassSnake { get => null; init { if (!string.IsNullOrEmpty(value) && string.IsNullOrEmpty(_linkClass)) _linkClass = value; } }

    [JsonPropertyName("wireLinkClass")]
    public string WireLinkClass { get => _wireLinkClass; init => _wireLinkClass = value ?? ""; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("wire_link_class"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? WireLinkClassSnake { get => null; init { if (!string.IsNullOrEmpty(value) && string.IsNullOrEmpty(_wireLinkClass)) _wireLinkClass = value; } }

    [JsonPropertyName("adapterName")]
    public string AdapterName { get => _adapterName; init => _adapterName = value ?? ""; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("adapter_name"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? AdapterNameSnake { get => null; init { if (!string.IsNullOrEmpty(value) && string.IsNullOrEmpty(_adapterName)) _adapterName = value; } }

    [JsonIgnore]
    public string EffectiveLinkClass =>
        !string.IsNullOrWhiteSpace(WireLinkClass) ? WireLinkClass : LinkClass;
}

/// <summary>
/// Live 3-tier Strata training cache hit-rate and NVMe streaming telemetry DTO
/// mirroring Rust <c>oflo_core::strata::StrataTrainingTelemetryDto</c> (accepts camelCase and snake_case).
/// </summary>
public sealed record StrataTrainingTelemetryDto
{
    private bool _active;
    private string _fitTier = "";
    private double _vramHitRate;
    private double _ramHitRate;
    private double _nvmeHitRate;
    private double _nvmeReadMbps;
    private double _h2dOverlapPct;
    private double _vramCacheUsedMb;
    private double _vramCacheBudgetMb;
    private double _ramCacheUsedMb;
    private double _ramCacheBudgetMb;
    private double _nvmeCacheUsedMb;
    private int _cacheOomEvictions;
    private bool _routedExpertLora;
    private string? _exportedGgufLoraPath;

    [JsonPropertyName("active")] public bool Active { get => _active; init => _active = value; }

    [JsonPropertyName("fitTier")] public string FitTier { get => _fitTier; init => _fitTier = value ?? ""; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("fit_tier"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? FitTierSnake { get => null; init { if (value != null && string.IsNullOrEmpty(_fitTier)) _fitTier = value; } }

    [JsonPropertyName("vramHitRate")] public double VramHitRate { get => _vramHitRate; init => _vramHitRate = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("vram_hit_rate"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? VramHitRateSnake { get => null; init { if (value.HasValue) _vramHitRate = value.Value; } }

    [JsonPropertyName("ramHitRate")] public double RamHitRate { get => _ramHitRate; init => _ramHitRate = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("ram_hit_rate"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? RamHitRateSnake { get => null; init { if (value.HasValue) _ramHitRate = value.Value; } }

    [JsonPropertyName("nvmeHitRate")] public double NvmeHitRate { get => _nvmeHitRate; init => _nvmeHitRate = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("nvme_hit_rate"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? NvmeHitRateSnake { get => null; init { if (value.HasValue) _nvmeHitRate = value.Value; } }

    [JsonPropertyName("nvmeReadMbps")] public double NvmeReadMbps { get => _nvmeReadMbps; init => _nvmeReadMbps = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("nvme_read_mbps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? NvmeReadMbpsSnake { get => null; init { if (value.HasValue) _nvmeReadMbps = value.Value; } }

    [JsonPropertyName("h2dOverlapPct")] public double H2dOverlapPct { get => _h2dOverlapPct; init => _h2dOverlapPct = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("h2d_overlap_pct"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? H2dOverlapPctSnake { get => null; init { if (value.HasValue) _h2dOverlapPct = value.Value; } }

    [JsonPropertyName("vramCacheUsedMb")] public double VramCacheUsedMb { get => _vramCacheUsedMb; init => _vramCacheUsedMb = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("vram_cache_used_mb"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? VramCacheUsedMbSnake { get => null; init { if (value.HasValue) _vramCacheUsedMb = value.Value; } }

    [JsonPropertyName("vramCacheBudgetMb")] public double VramCacheBudgetMb { get => _vramCacheBudgetMb; init => _vramCacheBudgetMb = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("vram_cache_budget_mb"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? VramCacheBudgetMbSnake { get => null; init { if (value.HasValue) _vramCacheBudgetMb = value.Value; } }

    [JsonPropertyName("ramCacheUsedMb")] public double RamCacheUsedMb { get => _ramCacheUsedMb; init => _ramCacheUsedMb = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("ram_cache_used_mb"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? RamCacheUsedMbSnake { get => null; init { if (value.HasValue) _ramCacheUsedMb = value.Value; } }

    [JsonPropertyName("ramCacheBudgetMb")] public double RamCacheBudgetMb { get => _ramCacheBudgetMb; init => _ramCacheBudgetMb = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("ram_cache_budget_mb"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? RamCacheBudgetMbSnake { get => null; init { if (value.HasValue) _ramCacheBudgetMb = value.Value; } }

    [JsonPropertyName("nvmeCacheUsedMb")] public double NvmeCacheUsedMb { get => _nvmeCacheUsedMb; init => _nvmeCacheUsedMb = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("nvme_cache_used_mb"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? NvmeCacheUsedMbSnake { get => null; init { if (value.HasValue) _nvmeCacheUsedMb = value.Value; } }

    [JsonPropertyName("cacheOomEvictions")] public int CacheOomEvictions { get => _cacheOomEvictions; init => _cacheOomEvictions = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("cache_oom_evictions"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? CacheOomEvictionsSnake { get => null; init { if (value.HasValue) _cacheOomEvictions = value.Value; } }

    [JsonPropertyName("routedExpertLora")] public bool RoutedExpertLora { get => _routedExpertLora; init => _routedExpertLora = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("routed_expert_lora"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? RoutedExpertLoraSnake { get => null; init { if (value.HasValue) _routedExpertLora = value.Value; } }

    [JsonPropertyName("exportedGgufLoraPath"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ExportedGgufLoraPath { get => _exportedGgufLoraPath; init => _exportedGgufLoraPath = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("exported_gguf_lora_path"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ExportedGgufLoraPathSnake { get => null; init { if (value != null && _exportedGgufLoraPath == null) _exportedGgufLoraPath = value; } }

    public string FormatSummaryLine()
    {
        double vramPct = Math.Clamp(VramHitRate * 100.0, 0.0, 100.0);
        double ramPct = Math.Clamp(RamHitRate * 100.0, 0.0, 100.0);
        double nvmePct = Math.Clamp(NvmeHitRate * 100.0, 0.0, 100.0);
        string tierTag = string.IsNullOrWhiteSpace(FitTier) ? "strata_3tier" : FitTier.Trim();
        string routedTag = RoutedExpertLora ? " · Routed LoRA" : "";
        return string.Create(
            CultureInfo.InvariantCulture,
            $"VRAM {vramPct:0.#}% · RAM {ramPct:0.#}% · NVMe {nvmePct:0.#}% · {NvmeReadMbps:0.#} MB/s · H2D {H2dOverlapPct:0.#}% · {tierTag}{routedTag}");
    }
}

/// <summary>
/// Optional cluster training throughput/speedup and mixed-link async telemetry metrics parsed from
/// <c>training-status.json</c> (supports both camelCase and snake_case keys from Python trainers,
/// Rust control plane, and remote <c>/stats</c>).
/// </summary>
public sealed record ClusterTrainingTelemetrySnapshot
{
    private double? _clusterSamplesPerSec;
    private double? _clusterTokensPerSec;
    private double? _clusterSpeedupRatio;
    private List<string> _participatingNodes = new();
    private string? _parallelismMode;
    private string? _syncCoupling;
    private bool? _asyncReplica;
    private int? _leaseTtlSec;
    private int? _lastStalenessTau;
    private double? _deltaCompressionRatio;
    private int? _asyncAcceptedCount;
    private int? _asyncRejectedStaleCount;
    private int? _asyncRejectedCosineCount;
    private int? _asyncPendingCount;
    private double? _baselineStackSps;
    private double? _currentStackSps;
    private double? _monotonicSpeedupPct;
    private string? _autoReroutedReason;
    private List<BoundEndpointDto>? _boundCoordinatorEndpoints;
    private bool? _containerEngine;
    private string? _trainerBackend;
    private string? _hardwareBackend;
    private string? _runtimeMode;
    private string? _activeLinkClass;
    private double? _rttMs;
    private double? _goodputMbps;
    private string? _clusterError;
    private string? _degradedSoloReason;
    private StrataTrainingTelemetryDto? _strataTraining;
    private string? _exportedGgufLoraPath;

    [JsonPropertyName("clusterSamplesPerSec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? ClusterSamplesPerSec { get => _clusterSamplesPerSec; init => _clusterSamplesPerSec = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("cluster_samples_per_sec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? ClusterSamplesPerSecSnake { get => null; init { if (value.HasValue && !_clusterSamplesPerSec.HasValue) _clusterSamplesPerSec = value; } }

    [JsonPropertyName("clusterTokensPerSec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? ClusterTokensPerSec { get => _clusterTokensPerSec; init => _clusterTokensPerSec = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("cluster_tokens_per_sec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? ClusterTokensPerSecSnake { get => null; init { if (value.HasValue && !_clusterTokensPerSec.HasValue) _clusterTokensPerSec = value; } }

    [JsonPropertyName("clusterSpeedupRatio"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? ClusterSpeedupRatio { get => _clusterSpeedupRatio; init => _clusterSpeedupRatio = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("cluster_speedup_ratio"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? ClusterSpeedupRatioSnake { get => null; init { if (value.HasValue && !_clusterSpeedupRatio.HasValue) _clusterSpeedupRatio = value; } }

    [JsonPropertyName("participatingNodes")]
    public List<string> ParticipatingNodes { get => _participatingNodes; init => _participatingNodes = value ?? new(); }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("participating_nodes"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<string>? ParticipatingNodesSnake { get => null; init { if (value is { Count: > 0 } && _participatingNodes.Count == 0) _participatingNodes = value; } }

    [JsonPropertyName("parallelismMode"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ParallelismMode { get => _parallelismMode; init => _parallelismMode = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("parallelism_mode"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ParallelismModeSnake { get => null; init { if (value != null && _parallelismMode == null) _parallelismMode = value; } }

    [JsonPropertyName("syncCoupling"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? SyncCoupling { get => _syncCoupling; init => _syncCoupling = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("sync_coupling"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? SyncCouplingSnake { get => null; init { if (value != null && _syncCoupling == null) _syncCoupling = value; } }

    [JsonPropertyName("asyncReplica"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? AsyncReplica { get => _asyncReplica; init => _asyncReplica = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_replica"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? AsyncReplicaSnake { get => null; init { if (value.HasValue && !_asyncReplica.HasValue) _asyncReplica = value; } }

    [JsonPropertyName("leaseTtlSec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LeaseTtlSec { get => _leaseTtlSec; init => _leaseTtlSec = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("lease_ttl_sec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LeaseTtlSecSnake { get => null; init { if (value.HasValue && !_leaseTtlSec.HasValue) _leaseTtlSec = value; } }

    [JsonPropertyName("lastStalenessTau"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LastStalenessTau { get => _lastStalenessTau; init => _lastStalenessTau = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("last_staleness_tau"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LastStalenessTauSnake { get => null; init { if (value.HasValue && !_lastStalenessTau.HasValue) _lastStalenessTau = value; } }

    [JsonPropertyName("deltaCompressionRatio"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? DeltaCompressionRatio { get => _deltaCompressionRatio; init => _deltaCompressionRatio = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("delta_compression_ratio"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? DeltaCompressionRatioSnake { get => null; init { if (value.HasValue && !_deltaCompressionRatio.HasValue) _deltaCompressionRatio = value; } }

    [JsonPropertyName("asyncAcceptedCount"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncAcceptedCount { get => _asyncAcceptedCount; init => _asyncAcceptedCount = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_accepted_count"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncAcceptedCountSnake { get => null; init { if (value.HasValue && !_asyncAcceptedCount.HasValue) _asyncAcceptedCount = value; } }

    [JsonPropertyName("asyncRejectedStaleCount"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncRejectedStaleCount { get => _asyncRejectedStaleCount; init => _asyncRejectedStaleCount = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_rejected_stale_count"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncRejectedStaleCountSnake { get => null; init { if (value.HasValue && !_asyncRejectedStaleCount.HasValue) _asyncRejectedStaleCount = value; } }

    [JsonPropertyName("asyncRejectedCosineCount"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncRejectedCosineCount { get => _asyncRejectedCosineCount; init => _asyncRejectedCosineCount = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_rejected_cosine_count"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncRejectedCosineCountSnake { get => null; init { if (value.HasValue && !_asyncRejectedCosineCount.HasValue) _asyncRejectedCosineCount = value; } }

    [JsonPropertyName("asyncPendingCount"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncPendingCount { get => _asyncPendingCount; init => _asyncPendingCount = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_pending_count"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncPendingCountSnake { get => null; init { if (value.HasValue && !_asyncPendingCount.HasValue) _asyncPendingCount = value; } }

    [JsonPropertyName("baselineStackSps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? BaselineStackSps { get => _baselineStackSps; init => _baselineStackSps = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("baseline_stack_sps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? BaselineStackSpsSnake { get => null; init { if (value.HasValue && !_baselineStackSps.HasValue) _baselineStackSps = value; } }

    [JsonPropertyName("currentStackSps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? CurrentStackSps { get => _currentStackSps; init => _currentStackSps = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("current_stack_sps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? CurrentStackSpsSnake { get => null; init { if (value.HasValue && !_currentStackSps.HasValue) _currentStackSps = value; } }

    [JsonPropertyName("monotonicSpeedupPct"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? MonotonicSpeedupPct { get => _monotonicSpeedupPct; init => _monotonicSpeedupPct = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("monotonic_speedup_pct"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? MonotonicSpeedupPctSnake { get => null; init { if (value.HasValue && !_monotonicSpeedupPct.HasValue) _monotonicSpeedupPct = value; } }

    [JsonPropertyName("autoReroutedReason"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? AutoReroutedReason { get => _autoReroutedReason; init => _autoReroutedReason = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("auto_rerouted_reason"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? AutoReroutedReasonSnake { get => null; init { if (value != null && _autoReroutedReason == null) _autoReroutedReason = value; } }

    [JsonPropertyName("boundCoordinatorEndpoints"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<BoundEndpointDto>? BoundCoordinatorEndpoints { get => _boundCoordinatorEndpoints; init => _boundCoordinatorEndpoints = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("bound_coordinator_endpoints"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<BoundEndpointDto>? BoundCoordinatorEndpointsSnake { get => null; init { if (value != null && _boundCoordinatorEndpoints == null) _boundCoordinatorEndpoints = value; } }

    [JsonPropertyName("containerEngine"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? ContainerEngine { get => _containerEngine; init => _containerEngine = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("container_engine"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? ContainerEngineSnake { get => null; init { if (value.HasValue && !_containerEngine.HasValue) _containerEngine = value; } }

    [JsonPropertyName("trainerBackend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? TrainerBackend { get => _trainerBackend; init => _trainerBackend = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("trainer_backend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? TrainerBackendSnake { get => null; init { if (value != null && _trainerBackend == null) _trainerBackend = value; } }

    [JsonPropertyName("hardwareBackend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? HardwareBackend { get => _hardwareBackend; init => _hardwareBackend = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("hardware_backend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? HardwareBackendSnake { get => null; init { if (value != null && _hardwareBackend == null) _hardwareBackend = value; } }

    [JsonPropertyName("runtimeMode"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? RuntimeMode { get => _runtimeMode; init => _runtimeMode = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("runtime_mode"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? RuntimeModeSnake { get => null; init { if (value != null && _runtimeMode == null) _runtimeMode = value; } }

    [JsonPropertyName("activeLinkClass"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ActiveLinkClass { get => _activeLinkClass; init => _activeLinkClass = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("active_link_class"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ActiveLinkClassSnake { get => null; init { if (value != null && _activeLinkClass == null) _activeLinkClass = value; } }

    [JsonPropertyName("rttMs"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? RttMs { get => _rttMs; init => _rttMs = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("rtt_ms"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? RttMsSnake { get => null; init { if (value.HasValue && !_rttMs.HasValue) _rttMs = value; } }

    [JsonPropertyName("goodputMbps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? GoodputMbps { get => _goodputMbps; init => _goodputMbps = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("goodput_mbps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? GoodputMbpsSnake { get => null; init { if (value.HasValue && !_goodputMbps.HasValue) _goodputMbps = value; } }

    [JsonPropertyName("clusterError"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ClusterError { get => _clusterError; init => _clusterError = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("cluster_error"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ClusterErrorSnake { get => null; init { if (value != null && _clusterError == null) _clusterError = value; } }

    [JsonPropertyName("degradedSoloReason"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DegradedSoloReason { get => _degradedSoloReason; init => _degradedSoloReason = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("degraded_solo_reason"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DegradedSoloReasonSnake { get => null; init { if (value != null && _degradedSoloReason == null) _degradedSoloReason = value; } }

    [JsonPropertyName("strataTraining"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public StrataTrainingTelemetryDto? StrataTraining { get => _strataTraining; init => _strataTraining = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("strata_training"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public StrataTrainingTelemetryDto? StrataTrainingSnake { get => null; init { if (value != null && _strataTraining == null) _strataTraining = value; } }

    [JsonPropertyName("exportedGgufLoraPath"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ExportedGgufLoraPath { get => _exportedGgufLoraPath; init => _exportedGgufLoraPath = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("exported_gguf_lora_path"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ExportedGgufLoraPathSnake { get => null; init { if (value != null && _exportedGgufLoraPath == null) _exportedGgufLoraPath = value; } }

    [JsonIgnore]
    public double? EffectiveMonotonicSpeedupPct
    {
        get
        {
            if (MonotonicSpeedupPct is double pct && double.IsFinite(pct))
                return pct;
            if (BaselineStackSps is double baseSps && CurrentStackSps is double curSps
                && double.IsFinite(baseSps) && double.IsFinite(curSps) && baseSps > 0.0001)
            {
                return ((curSps - baseSps) / baseSps) * 100.0;
            }
            return null;
        }
    }

    public bool HasAnyMetric =>
        (ClusterSamplesPerSec is > 0.0001)
        || (ClusterTokensPerSec is > 0.05)
        || (ClusterSpeedupRatio is > 0.01)
        || EffectiveMonotonicSpeedupPct.HasValue
        || (CurrentStackSps is > 0.0001)
        || (BaselineStackSps is > 0.0001)
        || (DeltaCompressionRatio is > 0.01)
        || LastStalenessTau.HasValue
        || AsyncAcceptedCount.HasValue
        || AsyncRejectedStaleCount.HasValue
        || AsyncRejectedCosineCount.HasValue
        || AsyncPendingCount.HasValue
        || AsyncReplica.HasValue
        || LeaseTtlSec.HasValue
        || !string.IsNullOrWhiteSpace(ParallelismMode)
        || !string.IsNullOrWhiteSpace(SyncCoupling)
        || !string.IsNullOrWhiteSpace(AutoReroutedReason)
        || ContainerEngine.HasValue
        || !string.IsNullOrWhiteSpace(TrainerBackend)
        || !string.IsNullOrWhiteSpace(HardwareBackend)
        || !string.IsNullOrWhiteSpace(RuntimeMode)
        || !string.IsNullOrWhiteSpace(ActiveLinkClass)
        || RttMs.HasValue
        || GoodputMbps.HasValue
        || !string.IsNullOrWhiteSpace(ClusterError)
        || !string.IsNullOrWhiteSpace(DegradedSoloReason)
        || StrataTraining != null
        || !string.IsNullOrWhiteSpace(ExportedGgufLoraPath)
        || (BoundCoordinatorEndpoints is { Count: > 0 });
}

public static class ClusterTrainingTelemetryStore
{
    private static readonly ConditionalWeakTable<TrainingStatus, ClusterTrainingTelemetrySnapshot> _byStatus = new();

    public static void Attach(TrainingStatus? status, ClusterTrainingTelemetrySnapshot? telemetry)
    {
        if (status == null) return;
        _byStatus.Remove(status);
        if (telemetry != null && (telemetry.HasAnyMetric || telemetry.ParticipatingNodes.Count > 0))
            _byStatus.Add(status, telemetry);
    }

    public static ClusterTrainingTelemetrySnapshot? Get(TrainingStatus? status)
    {
        if (status == null) return null;
        return _byStatus.TryGetValue(status, out var val) ? val : null;
    }

    public static ClusterTrainingTelemetrySnapshot? TryParseFromJsonElement(JsonElement el)
    {
        if (el.ValueKind != JsonValueKind.Object) return null;

        static double? ReadDouble(JsonElement root, string camel, string snake)
        {
            foreach (string key in new[] { camel, snake })
            {
                if (!root.TryGetProperty(key, out var p)) continue;
                if (p.ValueKind == JsonValueKind.Number && p.TryGetDouble(out double d) && double.IsFinite(d))
                    return d;
                if (p.ValueKind == JsonValueKind.String
                    && double.TryParse(p.GetString(), NumberStyles.Float, CultureInfo.InvariantCulture, out double ds)
                    && double.IsFinite(ds))
                    return ds;
            }
            return null;
        }

        static int? ReadInt(JsonElement root, string camel, string snake)
        {
            foreach (string key in new[] { camel, snake })
            {
                if (!root.TryGetProperty(key, out var p)) continue;
                if (p.ValueKind == JsonValueKind.Number)
                {
                    if (p.TryGetInt32(out int iv)) return iv;
                    if (p.TryGetDouble(out double dv) && double.IsFinite(dv)) return (int)Math.Round(dv);
                }
                if (p.ValueKind == JsonValueKind.String)
                {
                    string? raw = p.GetString();
                    if (int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out int iv)) return iv;
                    if (double.TryParse(raw, NumberStyles.Float, CultureInfo.InvariantCulture, out double dv) && double.IsFinite(dv))
                        return (int)Math.Round(dv);
                }
            }
            return null;
        }

        static bool? ReadBool(JsonElement root, string camel, string snake)
        {
            foreach (string key in new[] { camel, snake })
            {
                if (!root.TryGetProperty(key, out var p)) continue;
                if (p.ValueKind == JsonValueKind.True) return true;
                if (p.ValueKind == JsonValueKind.False) return false;
                if (p.ValueKind == JsonValueKind.String && bool.TryParse(p.GetString(), out bool bv)) return bv;
            }
            return null;
        }

        static string? ReadString(JsonElement root, string camel, string snake)
        {
            foreach (string key in new[] { camel, snake })
            {
                if (!root.TryGetProperty(key, out var p)) continue;
                if (p.ValueKind == JsonValueKind.String)
                {
                    string s = (p.GetString() ?? "").Trim();
                    if (!string.IsNullOrEmpty(s)) return s;
                }
            }
            return null;
        }

        double? samplesPerSec = ReadDouble(el, "clusterSamplesPerSec", "cluster_samples_per_sec");
        double? tokensPerSec = ReadDouble(el, "clusterTokensPerSec", "cluster_tokens_per_sec");
        double? speedupRatio = ReadDouble(el, "clusterSpeedupRatio", "cluster_speedup_ratio");
        string? parallelismMode = ReadString(el, "parallelismMode", "parallelism_mode");
        string? syncCoupling = ReadString(el, "syncCoupling", "sync_coupling");
        bool? asyncReplica = ReadBool(el, "asyncReplica", "async_replica");
        int? leaseTtlSec = ReadInt(el, "leaseTtlSec", "lease_ttl_sec");
        int? lastStalenessTau = ReadInt(el, "lastStalenessTau", "last_staleness_tau");
        double? deltaCompressionRatio = ReadDouble(el, "deltaCompressionRatio", "delta_compression_ratio");
        int? asyncAcceptedCount = ReadInt(el, "asyncAcceptedCount", "async_accepted_count");
        int? asyncRejectedStaleCount = ReadInt(el, "asyncRejectedStaleCount", "async_rejected_stale_count");
        int? asyncRejectedCosineCount = ReadInt(el, "asyncRejectedCosineCount", "async_rejected_cosine_count");
        int? asyncPendingCount = ReadInt(el, "asyncPendingCount", "async_pending_count");
        double? baselineStackSps = ReadDouble(el, "baselineStackSps", "baseline_stack_sps");
        double? currentStackSps = ReadDouble(el, "currentStackSps", "current_stack_sps");
        double? monotonicSpeedupPct = ReadDouble(el, "monotonicSpeedupPct", "monotonic_speedup_pct");
        string? autoReroutedReason = ReadString(el, "autoReroutedReason", "auto_rerouted_reason");
        bool? containerEngine = ReadBool(el, "containerEngine", "container_engine");
        string? trainerBackend = ReadString(el, "trainerBackend", "trainer_backend");
        string? hardwareBackend = ReadString(el, "hardwareBackend", "hardware_backend");
        string? runtimeMode = ReadString(el, "runtimeMode", "runtime_mode");
        string? activeLinkClass = ReadString(el, "activeLinkClass", "active_link_class");
        double? rttMs = ReadDouble(el, "rttMs", "rtt_ms");
        double? goodputMbps = ReadDouble(el, "goodputMbps", "goodput_mbps");
        string? clusterError = ReadString(el, "clusterError", "cluster_error");
        string? degradedSoloReason = ReadString(el, "degradedSoloReason", "degraded_solo_reason");
        string? exportedGgufLoraPath = ReadString(el, "exportedGgufLoraPath", "exported_gguf_lora_path");
        StrataTrainingTelemetryDto? strataTraining = null;
        foreach (string key in new[] { "strataTraining", "strata_training" })
        {
            if (el.TryGetProperty(key, out var stEl) && stEl.ValueKind == JsonValueKind.Object)
            {
                try
                {
                    strataTraining = JsonSerializer.Deserialize<StrataTrainingTelemetryDto>(stEl.GetRawText());
                }
                catch { }
                if (strataTraining != null) break;
            }
        }
        if (string.IsNullOrWhiteSpace(exportedGgufLoraPath) && !string.IsNullOrWhiteSpace(strataTraining?.ExportedGgufLoraPath))
            exportedGgufLoraPath = strataTraining!.ExportedGgufLoraPath;

        var nodes = new List<string>();
        foreach (string key in new[] { "participatingNodes", "participating_nodes" })
        {
            if (el.TryGetProperty(key, out var arr) && arr.ValueKind == JsonValueKind.Array)
            {
                foreach (var item in arr.EnumerateArray())
                {
                    if (item.ValueKind == JsonValueKind.String)
                    {
                        string s = (item.GetString() ?? "").Trim();
                        if (!string.IsNullOrEmpty(s)) nodes.Add(s);
                    }
                }
                if (nodes.Count > 0) break;
            }
        }

        List<BoundEndpointDto>? endpoints = null;
        foreach (string key in new[] { "boundCoordinatorEndpoints", "bound_coordinator_endpoints" })
        {
            if (el.TryGetProperty(key, out var arr) && arr.ValueKind == JsonValueKind.Array)
            {
                var list = new List<BoundEndpointDto>();
                foreach (var item in arr.EnumerateArray())
                {
                    if (item.ValueKind != JsonValueKind.Object) continue;
                    string localIp = ReadString(item, "localIp", "local_ip") ?? "";
                    int port = ReadInt(item, "port", "port") ?? ClusterConfigDto.DefaultCoordinatorPort;
                    string linkClass = ReadString(item, "linkClass", "link_class") ?? "";
                    string wireLinkClass = ReadString(item, "wireLinkClass", "wire_link_class") ?? "";
                    string adapterName = ReadString(item, "adapterName", "adapter_name") ?? "";
                    if (!string.IsNullOrEmpty(localIp))
                    {
                        list.Add(new BoundEndpointDto
                        {
                            LocalIp = localIp,
                            Port = port,
                            LinkClass = linkClass,
                            WireLinkClass = wireLinkClass,
                            AdapterName = adapterName
                        });
                    }
                }
                if (list.Count > 0)
                {
                    endpoints = list;
                    break;
                }
            }
        }

        var snapshot = new ClusterTrainingTelemetrySnapshot
        {
            ClusterSamplesPerSec = samplesPerSec,
            ClusterTokensPerSec = tokensPerSec,
            ClusterSpeedupRatio = speedupRatio,
            ParticipatingNodes = nodes,
            ParallelismMode = parallelismMode,
            SyncCoupling = syncCoupling,
            AsyncReplica = asyncReplica,
            LeaseTtlSec = leaseTtlSec,
            LastStalenessTau = lastStalenessTau,
            DeltaCompressionRatio = deltaCompressionRatio,
            AsyncAcceptedCount = asyncAcceptedCount,
            AsyncRejectedStaleCount = asyncRejectedStaleCount,
            AsyncRejectedCosineCount = asyncRejectedCosineCount,
            AsyncPendingCount = asyncPendingCount,
            BaselineStackSps = baselineStackSps,
            CurrentStackSps = currentStackSps,
            MonotonicSpeedupPct = monotonicSpeedupPct,
            AutoReroutedReason = autoReroutedReason,
            BoundCoordinatorEndpoints = endpoints,
            ContainerEngine = containerEngine,
            TrainerBackend = trainerBackend,
            HardwareBackend = hardwareBackend,
            RuntimeMode = runtimeMode,
            ActiveLinkClass = activeLinkClass,
            RttMs = rttMs,
            GoodputMbps = goodputMbps,
            ClusterError = clusterError,
            DegradedSoloReason = degradedSoloReason,
            StrataTraining = strataTraining,
            ExportedGgufLoraPath = exportedGgufLoraPath
        };

        return snapshot.HasAnyMetric || nodes.Count > 0 ? snapshot : null;
    }

    public static string FormatSpeedupBadge(
        TrainingStatus? ts,
        ClusterTrainingTelemetrySnapshot? telemetry = null,
        int activeNodeCount = 0)
    {
        telemetry ??= Get(ts);
        int gpuCount = Math.Max(
            Math.Max(ts?.ParticipatingNodes?.Count ?? 0, telemetry?.ParticipatingNodes?.Count ?? 0),
            activeNodeCount);
        bool active = ts?.ClusterTrainingActive == true
            || (telemetry?.HasAnyMetric == true && gpuCount >= 2);
        if (!active && telemetry?.HasAnyMetric != true)
            return "";

        var parts = new List<string>(5);
        if (gpuCount > 0)
            parts.Add(gpuCount == 1 ? "1 GPU" : $"{gpuCount} GPUs");
        if (telemetry?.EffectiveMonotonicSpeedupPct is double pct && double.IsFinite(pct))
            parts.Add(string.Create(CultureInfo.InvariantCulture, $"{(pct >= 0 ? "+" : "")}{pct:0.#}% vs prior stack"));
        else if (telemetry?.ClusterSpeedupRatio is double ratio && double.IsFinite(ratio) && ratio > 0.05)
            parts.Add(string.Create(CultureInfo.InvariantCulture, $"{ratio:0.0}x speedup"));
        if (telemetry?.ClusterTokensPerSec is double tps && double.IsFinite(tps) && tps > 0.05)
            parts.Add(string.Create(CultureInfo.InvariantCulture, $"{tps:0.0} tok/s"));
        else if (telemetry?.ClusterSamplesPerSec is double sps && double.IsFinite(sps) && sps > 0.005)
            parts.Add(string.Create(CultureInfo.InvariantCulture, $"{sps:0.00} samp/s"));
        if (telemetry?.DeltaCompressionRatio is double zstd && double.IsFinite(zstd) && zstd > 1.005)
            parts.Add(string.Create(CultureInfo.InvariantCulture, $"zstd {zstd:0.0}x"));

        return string.Join(" · ", parts);
    }
}

public sealed record ContributingGpuNodeDto
{
    private string _coordinatorRouteIp = "";
    private double? _lastRttMs;
    private double? _goodputMbps;
    private string? _parallelismMode;
    private string? _syncCoupling;
    private bool? _asyncReplica;
    private int? _leaseTtlSec;
    private int? _lastStalenessTau;
    private double? _deltaCompressionRatio;
    private int? _asyncAcceptedCount;
    private int? _asyncRejectedStaleCount;
    private int? _asyncRejectedCosineCount;
    private int? _asyncPendingCount;
    private double? _baselineStackSps;
    private double? _currentStackSps;
    private double? _monotonicSpeedupPct;
    private string? _autoReroutedReason;
    private List<BoundEndpointDto>? _boundCoordinatorEndpoints;
    private string? _deviceBackend;

    [JsonPropertyName("nodeId")] public string NodeId { get; init; } = "";
    [JsonPropertyName("machineName")] public string MachineName { get; init; } = "";
    [JsonPropertyName("role")] public string Role { get; init; } = "server";
    [JsonPropertyName("gpuName")] public string GpuName { get; init; } = "";
    [JsonPropertyName("vramTotalMb")] public long VramTotalMb { get; init; }
    [JsonPropertyName("vramUsedMb")] public long VramUsedMb { get; init; }
    [JsonPropertyName("ramTotalMb")] public long RamTotalMb { get; init; }
    [JsonPropertyName("utilPct"), JsonConverter(typeof(RoundedInt32JsonConverter))] public int UtilPct { get; init; }
    [JsonPropertyName("online")] public bool Online { get; init; } = true;
    [JsonPropertyName("isLocalMachine")] public bool IsLocalMachine { get; init; }
    [JsonPropertyName("workerPhase")] public string WorkerPhase { get; init; } = "";
    [JsonPropertyName("workerError")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? WorkerError { get; init; }
    [JsonPropertyName("assignedTrainingTier")] public string AssignedTrainingTier { get; init; } = "";
    [JsonPropertyName("assignedInferenceRole")] public string AssignedInferenceRole { get; init; } = "";
    [JsonPropertyName("linkClass")] public string LinkClass { get; init; } = "";
    [JsonPropertyName("throughputMetric")] public double ThroughputMetric { get; init; }
    [JsonPropertyName("leaseState")] public string LeaseState { get; init; } = "";
    [JsonPropertyName("preferredIp")] public string PreferredIp { get; init; } = "";
    [JsonPropertyName("observedPeerIp")] public string ObservedPeerIp { get; init; } = "";
    [JsonPropertyName("coordinatorRouteIp")]
    public string CoordinatorRouteIp { get => _coordinatorRouteIp; init => _coordinatorRouteIp = value ?? ""; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("coordinator_route_ip"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? CoordinatorRouteIpSnake { get => null; init { if (!string.IsNullOrEmpty(value) && string.IsNullOrEmpty(_coordinatorRouteIp)) _coordinatorRouteIp = value; } }

    [JsonPropertyName("lastRttMs"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? LastRttMs { get => _lastRttMs; init => _lastRttMs = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("last_rtt_ms"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? LastRttMsSnake { get => null; init { if (value.HasValue && !_lastRttMs.HasValue) _lastRttMs = value; } }

    [JsonPropertyName("goodputMbps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? GoodputMbps { get => _goodputMbps; init => _goodputMbps = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("goodput_mbps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? GoodputMbpsSnake { get => null; init { if (value.HasValue && !_goodputMbps.HasValue) _goodputMbps = value; } }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("measuredGoodputMbps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? MeasuredGoodputMbpsCamel { get => null; init { if (value.HasValue && !_goodputMbps.HasValue) _goodputMbps = value; } }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("measured_goodput_mbps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? MeasuredGoodputMbpsSnake { get => null; init { if (value.HasValue && !_goodputMbps.HasValue) _goodputMbps = value; } }

    [JsonPropertyName("deviceSlotId")] public string DeviceSlotId { get; init; } = "";
    [JsonPropertyName("isPendingLease")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public bool IsPendingLease { get; init; }
    [JsonPropertyName("pipelineStageIndex")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? PipelineStageIndex { get; init; }
    [JsonPropertyName("pipelineTotalStages")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? PipelineTotalStages { get; init; }
    [JsonPropertyName("layerStart")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LayerStart { get; init; }
    [JsonPropertyName("layerEnd")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LayerEnd { get; init; }
    [JsonPropertyName("estimatedBandwidthMbps")] public double EstimatedBandwidthMbps { get; init; }
    [JsonPropertyName("freeDiskGb")] public double FreeDiskGb { get; init; }

    [JsonPropertyName("parallelismMode"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ParallelismMode { get => _parallelismMode; init => _parallelismMode = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("parallelism_mode"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ParallelismModeSnake { get => null; init { if (value != null && _parallelismMode == null) _parallelismMode = value; } }

    [JsonPropertyName("syncCoupling"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? SyncCoupling { get => _syncCoupling; init => _syncCoupling = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("sync_coupling"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? SyncCouplingSnake { get => null; init { if (value != null && _syncCoupling == null) _syncCoupling = value; } }

    [JsonPropertyName("asyncReplica"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? AsyncReplica { get => _asyncReplica; init => _asyncReplica = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_replica"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? AsyncReplicaSnake { get => null; init { if (value.HasValue && !_asyncReplica.HasValue) _asyncReplica = value; } }

    [JsonPropertyName("leaseTtlSec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LeaseTtlSec { get => _leaseTtlSec; init => _leaseTtlSec = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("lease_ttl_sec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LeaseTtlSecSnake { get => null; init { if (value.HasValue && !_leaseTtlSec.HasValue) _leaseTtlSec = value; } }

    [JsonPropertyName("lastStalenessTau"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LastStalenessTau { get => _lastStalenessTau; init => _lastStalenessTau = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("last_staleness_tau"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LastStalenessTauSnake { get => null; init { if (value.HasValue && !_lastStalenessTau.HasValue) _lastStalenessTau = value; } }

    [JsonPropertyName("deltaCompressionRatio"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? DeltaCompressionRatio { get => _deltaCompressionRatio; init => _deltaCompressionRatio = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("delta_compression_ratio"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? DeltaCompressionRatioSnake { get => null; init { if (value.HasValue && !_deltaCompressionRatio.HasValue) _deltaCompressionRatio = value; } }

    [JsonPropertyName("asyncAcceptedCount"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncAcceptedCount { get => _asyncAcceptedCount; init => _asyncAcceptedCount = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_accepted_count"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncAcceptedCountSnake { get => null; init { if (value.HasValue && !_asyncAcceptedCount.HasValue) _asyncAcceptedCount = value; } }

    [JsonPropertyName("asyncRejectedStaleCount"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncRejectedStaleCount { get => _asyncRejectedStaleCount; init => _asyncRejectedStaleCount = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_rejected_stale_count"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncRejectedStaleCountSnake { get => null; init { if (value.HasValue && !_asyncRejectedStaleCount.HasValue) _asyncRejectedStaleCount = value; } }

    [JsonPropertyName("asyncRejectedCosineCount"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncRejectedCosineCount { get => _asyncRejectedCosineCount; init => _asyncRejectedCosineCount = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_rejected_cosine_count"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncRejectedCosineCountSnake { get => null; init { if (value.HasValue && !_asyncRejectedCosineCount.HasValue) _asyncRejectedCosineCount = value; } }

    [JsonPropertyName("asyncPendingCount"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncPendingCount { get => _asyncPendingCount; init => _asyncPendingCount = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_pending_count"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncPendingCountSnake { get => null; init { if (value.HasValue && !_asyncPendingCount.HasValue) _asyncPendingCount = value; } }

    [JsonPropertyName("baselineStackSps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? BaselineStackSps { get => _baselineStackSps; init => _baselineStackSps = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("baseline_stack_sps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? BaselineStackSpsSnake { get => null; init { if (value.HasValue && !_baselineStackSps.HasValue) _baselineStackSps = value; } }

    [JsonPropertyName("currentStackSps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? CurrentStackSps { get => _currentStackSps; init => _currentStackSps = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("current_stack_sps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? CurrentStackSpsSnake { get => null; init { if (value.HasValue && !_currentStackSps.HasValue) _currentStackSps = value; } }

    [JsonPropertyName("monotonicSpeedupPct"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? MonotonicSpeedupPct { get => _monotonicSpeedupPct; init => _monotonicSpeedupPct = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("monotonic_speedup_pct"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? MonotonicSpeedupPctSnake { get => null; init { if (value.HasValue && !_monotonicSpeedupPct.HasValue) _monotonicSpeedupPct = value; } }

    [JsonPropertyName("autoReroutedReason"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? AutoReroutedReason { get => _autoReroutedReason; init => _autoReroutedReason = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("auto_rerouted_reason"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? AutoReroutedReasonSnake { get => null; init { if (value != null && _autoReroutedReason == null) _autoReroutedReason = value; } }

    [JsonPropertyName("boundCoordinatorEndpoints"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<BoundEndpointDto>? BoundCoordinatorEndpoints { get => _boundCoordinatorEndpoints; init => _boundCoordinatorEndpoints = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("bound_coordinator_endpoints"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<BoundEndpointDto>? BoundCoordinatorEndpointsSnake { get => null; init { if (value != null && _boundCoordinatorEndpoints == null) _boundCoordinatorEndpoints = value; } }

    [JsonPropertyName("deviceBackend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DeviceBackend { get => _deviceBackend; init => _deviceBackend = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("device_backend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DeviceBackendSnake { get => null; init { if (value != null && _deviceBackend == null) _deviceBackend = value; } }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("hardwareBackend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? HardwareBackendAlias { get => null; init { if (value != null && _deviceBackend == null) _deviceBackend = value; } }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("hardware_backend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? HardwareBackendSnakeAlias { get => null; init { if (value != null && _deviceBackend == null) _deviceBackend = value; } }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("backend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? BackendAlias { get => null; init { if (value != null && _deviceBackend == null) _deviceBackend = value; } }
}

[JsonConverter(typeof(SnakeCaseEnumConverter<ClusterInferencePoolMode>))]
public enum ClusterInferencePoolMode
{
    Solo,
    WiredRpc,
    SpeculativeDraft,
    ParallelSlots,
    Hybrid
}

[JsonConverter(typeof(SnakeCaseEnumConverter<ClusterLeaseState>))]
public enum ClusterLeaseState
{
    Active,
    Draining,
    Expired,
    OptedOut
}

[JsonConverter(typeof(SnakeCaseEnumConverter<ClusterTrainingTier>))]
public enum ClusterTrainingTier
{
    FullGpu,
    CpuOffload,
    EvalOffload,
    SoloExcluded
}

[JsonConverter(typeof(SnakeCaseEnumConverter<ClusterInferenceRole>))]
public enum ClusterInferenceRole
{
    Primary,
    RpcBackend,
    SlotWorker,
    DraftHelper,
    Offline
}

[JsonConverter(typeof(SnakeCaseEnumConverter<ClusterWorkerPhase>))]
public enum ClusterWorkerPhase
{
    Idle,
    Probing,
    SyncingScripts,
    ProvisioningVenv,
    SyncingModel,
    Ready,
    PullingShard,
    Training,
    UploadingDelta,
    EvalOffload,
    RpcServing,
    SlotServing,
    Draining,
    OfflineSolo,
    Error
}

[JsonConverter(typeof(CamelCaseEnumConverter<ClusterCapabilityLinkClass>))]
public enum ClusterCapabilityLinkClass
{
    EthernetDirect,
    EthernetSwitch,
    LanWifi
}

public sealed record ClusterNodeCapabilityDto
{
    [JsonPropertyName("nodeId")] public string NodeId { get; init; } = "";
    [JsonPropertyName("hostName")] public string HostName { get; init; } = "";
    [JsonPropertyName("role")] public string Role { get; init; } = "host";
    [JsonPropertyName("contributeHardware")] public bool ContributeHardware { get; init; }
    [JsonPropertyName("online")] public bool Online { get; init; }
    [JsonPropertyName("gpuVendor")] public string GpuVendor { get; init; } = "";
    [JsonPropertyName("gpuName")] public string GpuName { get; init; } = "";
    [JsonPropertyName("gpuCount")] public int GpuCount { get; init; }
    [JsonPropertyName("vramTotalMb")] public long VramTotalMb { get; init; }
    [JsonPropertyName("vramFreeMb")] public long VramFreeMb { get; init; }
    [JsonPropertyName("gpuUtilPct"), JsonConverter(typeof(RoundedInt32JsonConverter))] public int GpuUtilPct { get; init; }
    [JsonPropertyName("ramTotalMb")] public long RamTotalMb { get; init; }
    [JsonPropertyName("ramFreeMb")] public long RamFreeMb { get; init; }
    [JsonPropertyName("fastestDrivePath")] public string FastestDrivePath { get; init; } = "";
    [JsonPropertyName("freeDiskGb")] public double FreeDiskGb { get; init; }
    [JsonPropertyName("linkClass")] public ClusterCapabilityLinkClass LinkClass { get; init; } = ClusterCapabilityLinkClass.EthernetSwitch;
    [JsonPropertyName("preferredIp")] public string PreferredIp { get; init; } = "";
    [JsonPropertyName("estimatedBandwidthMbps")] public double EstimatedBandwidthMbps { get; init; }
    [JsonPropertyName("cachedModelDigests")] public List<string> CachedModelDigests { get; init; } = new();
    [JsonPropertyName("trainingVenvReady")] public bool TrainingVenvReady { get; init; }
    [JsonPropertyName("llamaCppReady")] public bool LlamaCppReady { get; init; }
    [JsonPropertyName("rpcServerPort")] public int RpcServerPort { get; init; }
    [JsonPropertyName("localInferencePort")] public int LocalInferencePort { get; init; }
    [JsonPropertyName("workerPhase")] public ClusterWorkerPhase WorkerPhase { get; init; } = ClusterWorkerPhase.Idle;
    [JsonPropertyName("workerError")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? WorkerError { get; init; }
    private double? _measuredGoodputMbps;
    private List<string>? _supportedDeltaFormats;
    private string? _deviceBackend;
    private bool? _containerRuntimeReady;
    private string? _runtimeMode;

    [JsonPropertyName("deviceBackend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DeviceBackend { get => _deviceBackend; init => _deviceBackend = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("device_backend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DeviceBackendSnake { get => null; init { if (value != null && _deviceBackend == null) _deviceBackend = value; } }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("hardwareBackend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? HardwareBackendAlias { get => null; init { if (value != null && _deviceBackend == null) _deviceBackend = value; } }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("hardware_backend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? HardwareBackendSnakeAlias { get => null; init { if (value != null && _deviceBackend == null) _deviceBackend = value; } }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("backend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? BackendAlias { get => null; init { if (value != null && _deviceBackend == null) _deviceBackend = value; } }

    [JsonPropertyName("containerRuntimeReady"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? ContainerRuntimeReady { get => _containerRuntimeReady; init => _containerRuntimeReady = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("container_runtime_ready"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? ContainerRuntimeReadySnake { get => null; init { if (value.HasValue && !_containerRuntimeReady.HasValue) _containerRuntimeReady = value; } }

    [JsonPropertyName("runtimeMode"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? RuntimeMode { get => _runtimeMode; init => _runtimeMode = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("runtime_mode"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? RuntimeModeSnake { get => null; init { if (value != null && _runtimeMode == null) _runtimeMode = value; } }

    [JsonPropertyName("throughputMetric")] public double ThroughputMetric { get; init; }
    [JsonPropertyName("measuredGoodputMbps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? MeasuredGoodputMbps { get => _measuredGoodputMbps; init => _measuredGoodputMbps = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("measured_goodput_mbps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? MeasuredGoodputMbpsSnake { get => null; init { if (value.HasValue && !_measuredGoodputMbps.HasValue) _measuredGoodputMbps = value; } }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("goodputMbps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? GoodputMbpsAlias { get => null; init { if (value.HasValue && !_measuredGoodputMbps.HasValue) _measuredGoodputMbps = value; } }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("goodput_mbps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? GoodputMbpsSnakeAlias { get => null; init { if (value.HasValue && !_measuredGoodputMbps.HasValue) _measuredGoodputMbps = value; } }

    [JsonPropertyName("supportedDeltaFormats"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<string>? SupportedDeltaFormats { get => _supportedDeltaFormats; init => _supportedDeltaFormats = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("supported_delta_formats"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<string>? SupportedDeltaFormatsSnake { get => null; init { if (value != null && _supportedDeltaFormats == null) _supportedDeltaFormats = value; } }
    [JsonPropertyName("lastHeartbeatUtc")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? LastHeartbeatUtc { get; init; }
}

public sealed record ClusterLeaseRecordDto
{
    private string? _effectiveLinkClass;
    private string? _syncCoupling;
    private bool? _asyncReplica;
    private int? _lastStalenessTau;
    private double? _deltaCompressionRatio;
    private string? _autoReroutedReason;
    private double? _goodputMbps;

    [JsonPropertyName("nodeId")] public string NodeId { get; init; } = "";
    [JsonPropertyName("leaseId")] public string LeaseId { get; init; } = "";
    [JsonPropertyName("clusterEpoch")] public long ClusterEpoch { get; init; }
    [JsonPropertyName("leaseState")] public ClusterLeaseState LeaseState { get; init; } = ClusterLeaseState.Active;
    [JsonPropertyName("leaseTtlSec")] public int LeaseTtlSec { get; init; } = ClusterConfigDto.DefaultLeaseTtlSec;
    [JsonPropertyName("issuedUtc")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? IssuedUtc { get; init; }
    [JsonPropertyName("expiresUtc")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ExpiresUtc { get; init; }
    [JsonPropertyName("assignedTrainingTier")] public ClusterTrainingTier AssignedTrainingTier { get; init; } = ClusterTrainingTier.SoloExcluded;
    [JsonPropertyName("assignedInferenceRole")] public ClusterInferenceRole AssignedInferenceRole { get; init; } = ClusterInferenceRole.Offline;
    [JsonPropertyName("activeWorkUnitId")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ActiveWorkUnitId { get; init; }
    [JsonPropertyName("observedPeerIp")] public string ObservedPeerIp { get; init; } = "";
    [JsonPropertyName("coordinatorRouteIp")] public string CoordinatorRouteIp { get; init; } = "";
    [JsonPropertyName("lastRttMs")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? LastRttMs { get; init; }
    [JsonPropertyName("deviceSlotId")] public string DeviceSlotId { get; init; } = "";
    [JsonPropertyName("pipelineStageIndex")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? PipelineStageIndex { get; init; }
    [JsonPropertyName("pipelineTotalStages")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? PipelineTotalStages { get; init; }
    [JsonPropertyName("layerStart")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LayerStart { get; init; }
    [JsonPropertyName("layerEnd")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LayerEnd { get; init; }
    [JsonPropertyName("effectiveLinkClass"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? EffectiveLinkClass { get => _effectiveLinkClass; init => _effectiveLinkClass = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("effective_link_class"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? EffectiveLinkClassSnake { get => null; init { if (value != null && _effectiveLinkClass == null) _effectiveLinkClass = value; } }

    [JsonPropertyName("syncCoupling"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? SyncCoupling { get => _syncCoupling; init => _syncCoupling = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("sync_coupling"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? SyncCouplingSnake { get => null; init { if (value != null && _syncCoupling == null) _syncCoupling = value; } }

    [JsonPropertyName("asyncReplica"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? AsyncReplica { get => _asyncReplica; init => _asyncReplica = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_replica"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? AsyncReplicaSnake { get => null; init { if (value.HasValue && !_asyncReplica.HasValue) _asyncReplica = value; } }

    [JsonPropertyName("lastStalenessTau"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LastStalenessTau { get => _lastStalenessTau; init => _lastStalenessTau = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("last_staleness_tau"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LastStalenessTauSnake { get => null; init { if (value.HasValue && !_lastStalenessTau.HasValue) _lastStalenessTau = value; } }

    [JsonPropertyName("deltaCompressionRatio"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? DeltaCompressionRatio { get => _deltaCompressionRatio; init => _deltaCompressionRatio = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("delta_compression_ratio"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? DeltaCompressionRatioSnake { get => null; init { if (value.HasValue && !_deltaCompressionRatio.HasValue) _deltaCompressionRatio = value; } }

    [JsonPropertyName("autoReroutedReason"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? AutoReroutedReason { get => _autoReroutedReason; init => _autoReroutedReason = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("auto_rerouted_reason"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? AutoReroutedReasonSnake { get => null; init { if (value != null && _autoReroutedReason == null) _autoReroutedReason = value; } }

    [JsonPropertyName("goodputMbps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? GoodputMbps { get => _goodputMbps; init => _goodputMbps = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("goodput_mbps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? GoodputMbpsSnake { get => null; init { if (value.HasValue && !_goodputMbps.HasValue) _goodputMbps = value; } }

    [JsonPropertyName("capability")] public ClusterNodeCapabilityDto? Capability { get; init; }
}

public sealed record PipelineInferenceStageDto
{
    [JsonPropertyName("stageIndex")] public int StageIndex { get; init; }
    [JsonPropertyName("nodeId")] public string NodeId { get; init; } = "";
    [JsonPropertyName("deviceLabel")] public string DeviceLabel { get; init; } = "";
    [JsonPropertyName("layerStart")] public int LayerStart { get; init; }
    [JsonPropertyName("layerEnd")] public int LayerEnd { get; init; }
    [JsonPropertyName("allocatedVramMb")] public long AllocatedVramMb { get; init; }
    [JsonPropertyName("tensorSplitWeight")] public double TensorSplitWeight { get; init; }
    [JsonPropertyName("isRpc")] public bool IsRpc { get; init; }
    [JsonPropertyName("rpcEndpoint")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? RpcEndpoint { get; init; }
}

public sealed record NodeActivitySummaryDto
{
    [JsonPropertyName("nodeId")] public string NodeId { get; init; } = "";
    [JsonPropertyName("hostName")] public string HostName { get; init; } = "";
    [JsonPropertyName("gpuName")] public string GpuName { get; init; } = "";
    [JsonPropertyName("vramTotalMb")] public long VramTotalMb { get; init; }
    [JsonPropertyName("linkClass")] public string LinkClass { get; init; } = "";
    [JsonPropertyName("preciseActivity")] public string PreciseActivity { get; init; } = "";
    [JsonPropertyName("expectedVramLoadPct")] public double ExpectedVramLoadPct { get; init; }
    [JsonPropertyName("expectedComputeLoadPct")] public double ExpectedComputeLoadPct { get; init; }
    [JsonPropertyName("allocatedVramMb")] public long AllocatedVramMb { get; init; }
    [JsonPropertyName("stageIndex")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? StageIndex { get; init; }
    [JsonPropertyName("totalStages")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? TotalStages { get; init; }
}

public sealed record ClusterLocalConfigPushDto
{
    [JsonPropertyName("contributeHostHardware")] public bool ContributeHostHardware { get; init; } = true;
    [JsonPropertyName("forcePipelinePool")] public bool ForcePipelinePool { get; init; }
    [JsonPropertyName("draftModelTag")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DraftModelTag { get; init; }
    [JsonPropertyName("draftModelPath")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DraftModelPath { get; init; }
    [JsonPropertyName("modelCacheCapGb")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? ModelCacheCapGb { get; init; }
    [JsonPropertyName("leaseTtlSec")] public int LeaseTtlSec { get; init; } = ClusterConfigDto.DefaultLeaseTtlSec;
    [JsonPropertyName("transportMode")] public ClusterTransportMode TransportMode { get; init; } = ClusterTransportMode.Auto;
    [JsonPropertyName("coordinatorIp")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? CoordinatorIp { get; init; }
    [JsonPropertyName("coordinatorIps")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<string>? CoordinatorIps { get; init; }
    [JsonPropertyName("containerEngine")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? ContainerEngine { get; init; }
    [JsonPropertyName("trainerBackend")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? TrainerBackend { get; init; }
    [JsonPropertyName("requireCluster")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? RequireCluster { get; init; }
    [JsonPropertyName("parallelismMode")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ParallelismMode { get; init; }
}

public static class ClusterTelemetryFormatter
{
    private static readonly string[] CanonicalNodeIdPrefixes =
    {
        "server-", "host-", "node-", "local-", "worker-"
    };

    public static string StripNodeIdentityPrefix(string? value)
    {
        string norm = (value ?? "").Trim().ToLowerInvariant();
        if (string.IsNullOrEmpty(norm)) return "";

        bool stripped = true;
        while (stripped)
        {
            stripped = false;
            foreach (string prefix in CanonicalNodeIdPrefixes)
            {
                if (norm.StartsWith(prefix, StringComparison.Ordinal) && norm.Length > prefix.Length)
                {
                    norm = norm.Substring(prefix.Length).Trim();
                    stripped = true;
                    break;
                }
            }
        }

        return norm;
    }

    private static bool TryNormalizeNonLoopbackIp(string? raw, out string normalizedIp)
    {
        normalizedIp = "";
        string s = (raw ?? "").Trim();
        if (string.IsNullOrEmpty(s)) return false;
        if (!IPAddress.TryParse(s, out var ip)) return false;
        if (ip.IsIPv4MappedToIPv6) ip = ip.MapToIPv4();
        if (IPAddress.IsLoopback(ip) || ip.Equals(IPAddress.Any) || ip.Equals(IPAddress.IPv6Any))
            return false;
        normalizedIp = ip.ToString();
        return true;
    }

    private static bool IsIpLiteral(string? raw)
    {
        string s = (raw ?? "").Trim();
        return !string.IsNullOrEmpty(s) && IPAddress.TryParse(s, out _);
    }

    private static string ExtractEffectiveNonLoopbackIp(ContributingGpuNodeDto node)
    {
        if (TryNormalizeNonLoopbackIp(node.PreferredIp, out var ip1)) return ip1;
        if (TryNormalizeNonLoopbackIp(node.MachineName, out var ip2)) return ip2;
        if (TryNormalizeNonLoopbackIp(node.NodeId, out var ip3)) return ip3;
        return "";
    }

    /// <summary>
    /// Computes a stable canonical physical-machine identity key so a single PC reported under
    /// multiple prefixes (<c>node-*</c>, <c>server-*</c>, <c>host-*</c>, <c>local-*</c>,
    /// <c>worker-*</c>) or raw hostname/IP collapses to one deterministic key.
    /// </summary>
    public static string GetCanonicalMachineKey(ContributingGpuNodeDto? node)
    {
        if (node == null) return "";
        string baseKey = GetCanonicalBaseMachineKey(node);
        string slot = (node.DeviceSlotId ?? "").Trim().ToLowerInvariant();
        if (!string.IsNullOrEmpty(slot) && !string.IsNullOrEmpty(baseKey))
            return $"{baseKey}#{slot}";
        return baseKey;
    }

    public static string GetCanonicalBaseMachineKey(ContributingGpuNodeDto? node)
    {
        if (node == null) return "";

        string machine = (node.MachineName ?? "").Trim();
        if (!string.IsNullOrEmpty(machine) && !IsIpLiteral(machine))
        {
            string strippedMachine = StripNodeIdentityPrefix(machine);
            if (!string.IsNullOrEmpty(strippedMachine))
                return strippedMachine;
            return machine.ToLowerInvariant();
        }

        string nodeId = (node.NodeId ?? "").Trim();
        if (!string.IsNullOrEmpty(nodeId) && !IsIpLiteral(nodeId))
        {
            string strippedId = StripNodeIdentityPrefix(nodeId);
            if (!string.IsNullOrEmpty(strippedId))
                return strippedId;
            return nodeId.ToLowerInvariant();
        }

        if (!string.IsNullOrEmpty(machine))
            return machine.ToLowerInvariant();
        if (!string.IsNullOrEmpty(nodeId))
            return nodeId.ToLowerInvariant();

        return (node.PreferredIp ?? "").Trim().ToLowerInvariant();
    }

    /// <summary>
    /// Deduplicates contributing GPU nodes by canonical machine key AND non-loopback
    /// <see cref="ContributingGpuNodeDto.PreferredIp"/>, merging duplicate entries into the
    /// richest deterministic record and sorting stably (server/coordinator first, then
    /// <see cref="ContributingGpuNodeDto.MachineName"/> ordinal ignore-case).
    /// </summary>
    public static List<ContributingGpuNodeDto> DeduplicateContributingNodes(IEnumerable<ContributingGpuNodeDto>? nodes)
    {
        var result = new List<ContributingGpuNodeDto>();
        if (nodes == null) return result;

        var slots = new List<ContributingGpuNodeDto?>();
        var keyToIndex = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        var ipToIndex = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);

        void RegisterAliases(int idx, ContributingGpuNodeDto entry, string extraKey, string extraIp)
        {
            if (!string.IsNullOrEmpty(extraKey)) keyToIndex[extraKey] = idx;
            bool hasSlot = !string.IsNullOrWhiteSpace(entry.DeviceSlotId);
            if (!hasSlot && !string.IsNullOrEmpty(extraIp)) ipToIndex[extraIp] = idx;

            string mergedKey = GetCanonicalMachineKey(entry);
            string mergedIp = ExtractEffectiveNonLoopbackIp(entry);
            if (!string.IsNullOrEmpty(mergedKey)) keyToIndex[mergedKey] = idx;
            if (!hasSlot && !string.IsNullOrEmpty(mergedIp)) ipToIndex[mergedIp] = idx;
        }

        void RepointIndex(int oldIdx, int newIdx)
        {
            foreach (var k in new List<string>(keyToIndex.Keys))
            {
                if (keyToIndex[k] == oldIdx) keyToIndex[k] = newIdx;
            }
            foreach (var k in new List<string>(ipToIndex.Keys))
            {
                if (ipToIndex[k] == oldIdx) ipToIndex[k] = newIdx;
            }
        }

        foreach (var node in nodes)
        {
            if (node == null) continue;
            string key = GetCanonicalMachineKey(node);
            bool hasSlot = !string.IsNullOrWhiteSpace(node.DeviceSlotId);
            string ip = hasSlot ? "" : ExtractEffectiveNonLoopbackIp(node);

            int keyIdx = -1;
            int ipIdx = -1;
            bool hasKeyIdx = !string.IsNullOrEmpty(key) && keyToIndex.TryGetValue(key, out keyIdx);
            bool hasIpIdx = !hasSlot && !string.IsNullOrEmpty(ip) && ipToIndex.TryGetValue(ip, out ipIdx);

            if (!hasKeyIdx && !hasIpIdx)
            {
                int newIdx = slots.Count;
                slots.Add(node);
                RegisterAliases(newIdx, node, key, ip);
            }
            else if (hasKeyIdx && hasIpIdx && keyIdx != ipIdx)
            {
                int keepIdx = Math.Min(keyIdx, ipIdx);
                int dropIdx = Math.Max(keyIdx, ipIdx);
                var combined = MergeContributingNodes(slots[keepIdx]!, slots[dropIdx]!);
                combined = MergeContributingNodes(combined, node);
                slots[keepIdx] = combined;
                slots[dropIdx] = null;
                RepointIndex(dropIdx, keepIdx);
                RegisterAliases(keepIdx, combined, key, ip);
            }
            else
            {
                int targetIdx = hasKeyIdx ? keyIdx : ipIdx;
                var combined = MergeContributingNodes(slots[targetIdx]!, node);
                slots[targetIdx] = combined;
                RegisterAliases(targetIdx, combined, key, ip);
            }
        }

        foreach (var item in slots)
        {
            if (item != null)
                result.Add(item);
        }

        result.Sort((a, b) =>
        {
            bool aServer = string.Equals(a.Role, "server", StringComparison.OrdinalIgnoreCase);
            bool bServer = string.Equals(b.Role, "server", StringComparison.OrdinalIgnoreCase);
            if (aServer != bServer) return aServer ? -1 : 1;

            string aName = string.IsNullOrWhiteSpace(a.MachineName) ? GetCanonicalMachineKey(a) : a.MachineName.Trim();
            string bName = string.IsNullOrWhiteSpace(b.MachineName) ? GetCanonicalMachineKey(b) : b.MachineName.Trim();
            int nameCmp = StringComparer.OrdinalIgnoreCase.Compare(aName, bName);
            if (nameCmp != 0) return nameCmp;

            int keyCmp = StringComparer.OrdinalIgnoreCase.Compare(GetCanonicalMachineKey(a), GetCanonicalMachineKey(b));
            if (keyCmp != 0) return keyCmp;

            return StringComparer.OrdinalIgnoreCase.Compare(a.NodeId ?? "", b.NodeId ?? "");
        });

        return result;
    }

    private static ContributingGpuNodeDto MergeContributingNodes(ContributingGpuNodeDto a, ContributingGpuNodeDto b)
    {
        bool online = a.Online || b.Online;
        bool isLocal = a.IsLocalMachine || b.IsLocalMachine;

        string role = PickRicherRole(a.Role, b.Role);
        string machineName = PickRicherMachineName(a.MachineName, b.MachineName, a.IsLocalMachine, b.IsLocalMachine);
        string nodeId = PickRicherNodeId(a.NodeId, b.NodeId, role);
        string gpuName = PickRicherGpuName(a.GpuName, b.GpuName);
        long vramTotal = Math.Max(Math.Max(0L, a.VramTotalMb), Math.Max(0L, b.VramTotalMb));
        long ramTotal = Math.Max(Math.Max(0L, a.RamTotalMb), Math.Max(0L, b.RamTotalMb));

        int utilPct;
        long vramUsed;
        bool aHasLiveLocal = a.IsLocalMachine && !b.IsLocalMachine && (a.VramTotalMb > 0 || a.VramUsedMb > 0 || a.UtilPct > 0);
        bool bHasLiveLocal = b.IsLocalMachine && !a.IsLocalMachine && (b.VramTotalMb > 0 || b.VramUsedMb > 0 || b.UtilPct > 0);
        if (aHasLiveLocal)
        {
            utilPct = Math.Clamp(a.UtilPct, 0, 100);
            vramUsed = a.VramUsedMb > 0 || b.VramUsedMb <= 0 ? a.VramUsedMb : b.VramUsedMb;
        }
        else if (bHasLiveLocal)
        {
            utilPct = Math.Clamp(b.UtilPct, 0, 100);
            vramUsed = b.VramUsedMb > 0 || a.VramUsedMb <= 0 ? b.VramUsedMb : a.VramUsedMb;
        }
        else
        {
            utilPct = Math.Clamp(Math.Max(a.UtilPct, b.UtilPct), 0, 100);
            vramUsed = Math.Max(Math.Max(0L, a.VramUsedMb), Math.Max(0L, b.VramUsedMb));
        }
        vramUsed = Math.Clamp(vramUsed, 0L, vramTotal);

        string workerPhase = PickRicherWorkerPhase(a.WorkerPhase, b.WorkerPhase, a.IsLocalMachine, b.IsLocalMachine);
        string? workerError = PickRicherWorkerError(a.WorkerError, b.WorkerError, a.IsLocalMachine, b.IsLocalMachine);
        string trainingTier = PickRicherTrainingTier(a.AssignedTrainingTier, b.AssignedTrainingTier);
        string inferenceRole = PickRicherInferenceRole(a.AssignedInferenceRole, b.AssignedInferenceRole);
        string linkClass = PickRicherLinkClass(a.LinkClass, b.LinkClass);
        string leaseState = PickRicherLeaseState(a.LeaseState, b.LeaseState);
        string preferredIp = PickRicherPreferredIp(a.PreferredIp, b.PreferredIp);

        double aTps = double.IsFinite(a.ThroughputMetric) && a.ThroughputMetric > 0 ? a.ThroughputMetric : 0;
        double bTps = double.IsFinite(b.ThroughputMetric) && b.ThroughputMetric > 0 ? b.ThroughputMetric : 0;
        double aBw = double.IsFinite(a.EstimatedBandwidthMbps) && a.EstimatedBandwidthMbps > 0 ? a.EstimatedBandwidthMbps : 0;
        double bBw = double.IsFinite(b.EstimatedBandwidthMbps) && b.EstimatedBandwidthMbps > 0 ? b.EstimatedBandwidthMbps : 0;
        double aDisk = double.IsFinite(a.FreeDiskGb) && a.FreeDiskGb > 0 ? a.FreeDiskGb : 0;
        double bDisk = double.IsFinite(b.FreeDiskGb) && b.FreeDiskGb > 0 ? b.FreeDiskGb : 0;

        return new ContributingGpuNodeDto
        {
            NodeId = nodeId,
            MachineName = machineName,
            Role = role,
            GpuName = gpuName,
            VramTotalMb = vramTotal,
            VramUsedMb = vramUsed,
            RamTotalMb = ramTotal,
            UtilPct = utilPct,
            Online = online,
            IsLocalMachine = isLocal,
            WorkerPhase = workerPhase,
            WorkerError = workerError,
            AssignedTrainingTier = trainingTier,
            AssignedInferenceRole = inferenceRole,
            LinkClass = linkClass,
            ThroughputMetric = Math.Max(aTps, bTps),
            LeaseState = leaseState,
            PreferredIp = preferredIp,
            ObservedPeerIp = !string.IsNullOrWhiteSpace(a.ObservedPeerIp) ? a.ObservedPeerIp : b.ObservedPeerIp,
            CoordinatorRouteIp = !string.IsNullOrWhiteSpace(a.CoordinatorRouteIp) ? a.CoordinatorRouteIp : b.CoordinatorRouteIp,
            LastRttMs = a.LastRttMs ?? b.LastRttMs,
            GoodputMbps = a.GoodputMbps ?? b.GoodputMbps,
            DeviceSlotId = !string.IsNullOrWhiteSpace(a.DeviceSlotId) ? a.DeviceSlotId : b.DeviceSlotId,
            IsPendingLease = a.IsPendingLease && b.IsPendingLease,
            PipelineStageIndex = a.PipelineStageIndex ?? b.PipelineStageIndex,
            PipelineTotalStages = a.PipelineTotalStages ?? b.PipelineTotalStages,
            LayerStart = a.LayerStart ?? b.LayerStart,
            LayerEnd = a.LayerEnd ?? b.LayerEnd,
            EstimatedBandwidthMbps = Math.Max(aBw, bBw),
            FreeDiskGb = Math.Max(aDisk, bDisk),
            ParallelismMode = !string.IsNullOrWhiteSpace(a.ParallelismMode) ? a.ParallelismMode : b.ParallelismMode,
            SyncCoupling = !string.IsNullOrWhiteSpace(a.SyncCoupling) ? a.SyncCoupling : b.SyncCoupling,
            AsyncReplica = a.AsyncReplica ?? b.AsyncReplica,
            LeaseTtlSec = a.LeaseTtlSec ?? b.LeaseTtlSec,
            LastStalenessTau = a.LastStalenessTau ?? b.LastStalenessTau,
            DeltaCompressionRatio = a.DeltaCompressionRatio ?? b.DeltaCompressionRatio,
            AsyncAcceptedCount = a.AsyncAcceptedCount ?? b.AsyncAcceptedCount,
            AsyncRejectedStaleCount = a.AsyncRejectedStaleCount ?? b.AsyncRejectedStaleCount,
            AsyncRejectedCosineCount = a.AsyncRejectedCosineCount ?? b.AsyncRejectedCosineCount,
            AsyncPendingCount = a.AsyncPendingCount ?? b.AsyncPendingCount,
            BaselineStackSps = a.BaselineStackSps ?? b.BaselineStackSps,
            CurrentStackSps = a.CurrentStackSps ?? b.CurrentStackSps,
            MonotonicSpeedupPct = a.MonotonicSpeedupPct ?? b.MonotonicSpeedupPct,
            AutoReroutedReason = !string.IsNullOrWhiteSpace(a.AutoReroutedReason) ? a.AutoReroutedReason : b.AutoReroutedReason,
            BoundCoordinatorEndpoints = (a.BoundCoordinatorEndpoints is { Count: > 0 }) ? a.BoundCoordinatorEndpoints : b.BoundCoordinatorEndpoints,
            DeviceBackend = !string.IsNullOrWhiteSpace(a.DeviceBackend) ? a.DeviceBackend : b.DeviceBackend
        };
    }

    private static string PickRicherRole(string? a, string? b)
    {
        static int Rank(string? r) => (r ?? "").Trim().ToLowerInvariant() switch
        {
            "server" => 3,
            "host" => 2,
            "node" => 1,
            "" => -1,
            _ => 0
        };
        int ra = Rank(a);
        int rb = Rank(b);
        string chosen = rb > ra ? (b ?? "") : (a ?? "");
        string norm = chosen.Trim().ToLowerInvariant();
        return string.IsNullOrEmpty(norm) ? "node" : norm;
    }

    private static string PickRicherMachineName(string? a, string? b, bool aLocal, bool bLocal)
    {
        static int Score(string? name)
        {
            string s = (name ?? "").Trim();
            if (string.IsNullOrEmpty(s)) return 0;
            if (IsIpLiteral(s)) return 1;
            if (!string.Equals(StripNodeIdentityPrefix(s), s.ToLowerInvariant(), StringComparison.Ordinal)) return 2;
            return 3;
        }
        string sa = (a ?? "").Trim();
        string sb = (b ?? "").Trim();
        int scoreA = Score(sa);
        int scoreB = Score(sb);
        if (scoreA != scoreB) return scoreB > scoreA ? sb : sa;
        if (aLocal != bLocal) return aLocal ? sa : sb;
        bool aHasUpper = sa.Any(char.IsUpper);
        bool bHasUpper = sb.Any(char.IsUpper);
        if (aHasUpper != bHasUpper) return aHasUpper ? sa : sb;
        return string.CompareOrdinal(sa, sb) <= 0 ? sa : sb;
    }

    private static string PickRicherNodeId(string? a, string? b, string resolvedRole)
    {
        int Score(string? id)
        {
            string s = (id ?? "").Trim();
            if (string.IsNullOrEmpty(s)) return 0;
            if (IsIpLiteral(s)) return 1;
            string low = s.ToLowerInvariant();
            if (resolvedRole == "server" && low.StartsWith("server-", StringComparison.Ordinal)) return 4;
            if (resolvedRole == "host" && low.StartsWith("host-", StringComparison.Ordinal)) return 4;
            if (resolvedRole == "node" && low.StartsWith("node-", StringComparison.Ordinal)) return 4;
            return 2;
        }
        string sa = (a ?? "").Trim();
        string sb = (b ?? "").Trim();
        int scoreA = Score(sa);
        int scoreB = Score(sb);
        if (scoreA != scoreB) return scoreB > scoreA ? sb : sa;
        return string.Compare(sa, sb, StringComparison.OrdinalIgnoreCase) <= 0 ? sa : sb;
    }

    private static string PickRicherGpuName(string? a, string? b)
    {
        static int Score(string? name)
        {
            string s = (name ?? "").Trim();
            if (string.IsNullOrEmpty(s)) return 0;
            if (s.Equals("Cluster GPU", StringComparison.OrdinalIgnoreCase)
                || s.Equals("Server GPU", StringComparison.OrdinalIgnoreCase)
                || s.Equals("Host GPU", StringComparison.OrdinalIgnoreCase)
                || s.Equals("Unavailable", StringComparison.OrdinalIgnoreCase)
                || s.EndsWith(" GB GPU", StringComparison.OrdinalIgnoreCase))
            {
                return 1;
            }
            return 2;
        }
        string sa = (a ?? "").Trim();
        string sb = (b ?? "").Trim();
        int scoreA = Score(sa);
        int scoreB = Score(sb);
        if (scoreA != scoreB) return scoreB > scoreA ? sb : sa;
        if (sa.Length != sb.Length) return sb.Length > sa.Length ? sb : sa;
        return string.Compare(sa, sb, StringComparison.OrdinalIgnoreCase) <= 0 ? sa : sb;
    }

    private static string PickRicherWorkerPhase(string? a, string? b, bool aLocal, bool bLocal)
    {
        static int Rank(string? phase)
        {
            string norm = NormalizeWorkerPhaseKey(phase);
            if (string.IsNullOrEmpty(norm)) return 0;
            if (norm is "idle" or "offline_solo") return 1;
            if (norm is "ready" or "probing") return 2;
            if (norm == "error") return 4;
            if (IsActiveTrainingPhase(norm)) return 4;
            return 3;
        }
        string sa = (a ?? "").Trim();
        string sb = (b ?? "").Trim();
        int ra = Rank(sa);
        int rb = Rank(sb);
        if (ra != rb) return rb > ra ? sb : sa;
        if (aLocal != bLocal) return aLocal && !string.IsNullOrEmpty(sa) ? sa : (!string.IsNullOrEmpty(sb) ? sb : sa);
        return !string.IsNullOrEmpty(sa) ? sa : sb;
    }

    private static string? PickRicherWorkerError(string? a, string? b, bool aLocal, bool bLocal)
    {
        string sa = (a ?? "").Trim();
        string sb = (b ?? "").Trim();
        if (string.IsNullOrEmpty(sa) && string.IsNullOrEmpty(sb)) return null;
        if (string.IsNullOrEmpty(sa)) return sb;
        if (string.IsNullOrEmpty(sb)) return sa;
        if (aLocal != bLocal) return aLocal ? sa : sb;
        return sa;
    }

    private static string PickRicherTrainingTier(string? a, string? b)
    {
        static int Rank(string? t) => (t ?? "").Trim().ToLowerInvariant() switch
        {
            "" => 0,
            "solo_excluded" => 1,
            "eval_offload" => 2,
            "cpu_offload" => 3,
            "full_gpu" => 4,
            _ => 2
        };
        string sa = (a ?? "").Trim();
        string sb = (b ?? "").Trim();
        return Rank(sb) > Rank(sa) ? sb : sa;
    }

    private static string PickRicherInferenceRole(string? a, string? b)
    {
        static int Rank(string? r) => (r ?? "").Trim().ToLowerInvariant() switch
        {
            "" => 0,
            "offline" => 1,
            "draft_helper" => 2,
            "slot_worker" => 3,
            "rpc_backend" => 3,
            "primary" => 4,
            _ => 2
        };
        string sa = (a ?? "").Trim();
        string sb = (b ?? "").Trim();
        return Rank(sb) > Rank(sa) ? sb : sa;
    }

    private static string PickRicherLinkClass(string? a, string? b)
    {
        static int Rank(string? lc) => (lc ?? "").Trim().ToLowerInvariant() switch
        {
            "" => 0,
            "lanwifi" or "lan_wifi" => 1,
            "ethernetswitch" or "ethernet_switch" => 2,
            "ethernetdirect" or "ethernet_direct" => 3,
            _ => 1
        };
        string sa = (a ?? "").Trim();
        string sb = (b ?? "").Trim();
        return Rank(sb) > Rank(sa) ? sb : sa;
    }

    private static string PickRicherLeaseState(string? a, string? b)
    {
        static int Rank(string? st) => (st ?? "").Trim().ToLowerInvariant() switch
        {
            "" => 0,
            "expired" or "opted_out" or "optedout" => 1,
            "draining" => 2,
            "active" => 3,
            _ => 2
        };
        string sa = (a ?? "").Trim();
        string sb = (b ?? "").Trim();
        return Rank(sb) > Rank(sa) ? sb : sa;
    }

    private static string PickRicherPreferredIp(string? a, string? b)
    {
        if (TryNormalizeNonLoopbackIp(a, out var ipA)) return ipA;
        if (TryNormalizeNonLoopbackIp(b, out var ipB)) return ipB;
        string sa = (a ?? "").Trim();
        string sb = (b ?? "").Trim();
        return !string.IsNullOrEmpty(sa) ? sa : sb;
    }

    public static ContributingGpuNodeDto FromLease(
        ClusterLeaseRecordDto lease,
        string? localMachineName = null,
        string? localNodeId = null)
    {
        var cap = lease.Capability ?? new ClusterNodeCapabilityDto();
        string nodeId = !string.IsNullOrWhiteSpace(lease.NodeId) ? lease.NodeId.Trim() : cap.NodeId.Trim();
        string hostName = !string.IsNullOrWhiteSpace(cap.HostName) ? cap.HostName.Trim() : nodeId;
        string role = string.IsNullOrWhiteSpace(cap.Role) ? "host" : cap.Role.Trim().ToLowerInvariant();
        long totalMb = Math.Max(0L, cap.VramTotalMb);
        long freeMb = Math.Clamp(cap.VramFreeMb, 0L, totalMb);
        long usedMb = totalMb > 0 && cap.VramFreeMb > 0 ? Math.Max(0L, totalMb - freeMb) : 0L;
        string nodeCanonical = StripNodeIdentityPrefix(!string.IsNullOrWhiteSpace(cap.HostName) ? cap.HostName : nodeId);
        string localMachineCanonical = StripNodeIdentityPrefix(localMachineName);
        string localIdCanonical = StripNodeIdentityPrefix(localNodeId);
        bool isLocal = (!string.IsNullOrWhiteSpace(localNodeId) && string.Equals(nodeId, localNodeId.Trim(), StringComparison.OrdinalIgnoreCase))
            || (!string.IsNullOrWhiteSpace(localMachineName) && string.Equals(hostName, localMachineName.Trim(), StringComparison.OrdinalIgnoreCase))
            || (!string.IsNullOrEmpty(nodeCanonical)
                && ((!string.IsNullOrEmpty(localMachineCanonical) && string.Equals(nodeCanonical, localMachineCanonical, StringComparison.OrdinalIgnoreCase))
                    || (!string.IsNullOrEmpty(localIdCanonical) && string.Equals(nodeCanonical, localIdCanonical, StringComparison.OrdinalIgnoreCase))))
            || string.Equals(cap.PreferredIp, "127.0.0.1", StringComparison.OrdinalIgnoreCase);

        string linkWire = !string.IsNullOrWhiteSpace(lease.EffectiveLinkClass)
            ? lease.EffectiveLinkClass!.Trim()
            : cap.LinkClass switch
            {
                ClusterCapabilityLinkClass.EthernetDirect => "ethernetDirect",
                ClusterCapabilityLinkClass.LanWifi => "lanWifi",
                _ => "ethernetSwitch"
            };
        double? goodput = lease.GoodputMbps is double lgp && double.IsFinite(lgp) && lgp > 0
            ? lgp
            : (cap.MeasuredGoodputMbps is double cgp && double.IsFinite(cgp) && cgp > 0 ? cgp : null);

        return new ContributingGpuNodeDto
        {
            NodeId = nodeId,
            MachineName = hostName,
            Role = role,
            GpuName = string.IsNullOrWhiteSpace(cap.GpuName)
                ? (totalMb > 0 ? $"{totalMb / 1024.0:0.#} GB GPU" : "Cluster GPU")
                : cap.GpuName.Trim(),
            VramTotalMb = totalMb,
            VramUsedMb = usedMb,
            RamTotalMb = Math.Max(0L, cap.RamTotalMb),
            UtilPct = Math.Clamp(cap.GpuUtilPct, 0, 100),
            Online = cap.Online && lease.LeaseState is ClusterLeaseState.Active or ClusterLeaseState.Draining,
            IsLocalMachine = isLocal,
            WorkerPhase = SnakeCaseEnumConverter<ClusterWorkerPhase>.ToSnakeCase(cap.WorkerPhase.ToString()),
            WorkerError = string.IsNullOrWhiteSpace(cap.WorkerError) ? null : cap.WorkerError.Trim(),
            AssignedTrainingTier = SnakeCaseEnumConverter<ClusterTrainingTier>.ToSnakeCase(lease.AssignedTrainingTier.ToString()),
            AssignedInferenceRole = SnakeCaseEnumConverter<ClusterInferenceRole>.ToSnakeCase(lease.AssignedInferenceRole.ToString()),
            LinkClass = linkWire,
            ThroughputMetric = double.IsFinite(cap.ThroughputMetric) && cap.ThroughputMetric > 0 ? cap.ThroughputMetric : 0,
            LeaseState = SnakeCaseEnumConverter<ClusterLeaseState>.ToSnakeCase(lease.LeaseState.ToString()),
            PreferredIp = (cap.PreferredIp ?? "").Trim(),
            ObservedPeerIp = (lease.ObservedPeerIp ?? "").Trim(),
            CoordinatorRouteIp = (lease.CoordinatorRouteIp ?? "").Trim(),
            LastRttMs = lease.LastRttMs is double rtt && double.IsFinite(rtt) && rtt >= 0 ? rtt : null,
            GoodputMbps = goodput,
            DeviceSlotId = (lease.DeviceSlotId ?? "").Trim(),
            IsPendingLease = false,
            PipelineStageIndex = lease.PipelineStageIndex,
            PipelineTotalStages = lease.PipelineTotalStages,
            LayerStart = lease.LayerStart,
            LayerEnd = lease.LayerEnd,
            EstimatedBandwidthMbps = double.IsFinite(cap.EstimatedBandwidthMbps) && cap.EstimatedBandwidthMbps > 0 ? cap.EstimatedBandwidthMbps : 0,
            FreeDiskGb = double.IsFinite(cap.FreeDiskGb) && cap.FreeDiskGb > 0 ? cap.FreeDiskGb : 0,
            SyncCoupling = string.IsNullOrWhiteSpace(lease.SyncCoupling) ? null : lease.SyncCoupling.Trim(),
            AsyncReplica = lease.AsyncReplica,
            LeaseTtlSec = lease.LeaseTtlSec > 0 ? lease.LeaseTtlSec : null,
            LastStalenessTau = lease.LastStalenessTau,
            DeltaCompressionRatio = lease.DeltaCompressionRatio is double dcr && double.IsFinite(dcr) && dcr > 0 ? dcr : null,
            AutoReroutedReason = string.IsNullOrWhiteSpace(lease.AutoReroutedReason) ? null : lease.AutoReroutedReason.Trim(),
            DeviceBackend = HardwareBackendFormatter.NormalizeOrNull(cap.DeviceBackend, cap.GpuVendor, cap.GpuName)
        };
    }

    public static string FormatWorkerPhase(string? phase)
    {
        if (string.IsNullOrWhiteSpace(phase)) return "READY";
        return phase.Trim().ToLowerInvariant() switch
        {
            "idle" => "IDLE",
            "probing" => "PROBING",
            "syncing_scripts" => "SYNCING SCRIPTS",
            "provisioning_venv" => "PROVISIONING VENV",
            "syncing_model" => "SYNCING MODEL",
            "ready" => "READY",
            "pulling_shard" => "PULLING SHARD",
            "training" => "TRAINING",
            "uploading_delta" => "UPLOADING DELTA",
            "eval_offload" => "EVAL OFFLOAD",
            "rpc_serving" => "RPC SERVING",
            "slot_serving" => "SLOT SERVING",
            "draining" => "DRAINING",
            "offline_solo" => "OFFLINE SOLO",
            "error" => "ERROR",
            _ => phase.Trim().Replace('_', ' ').ToUpperInvariant()
        };
    }

    public static bool IsActiveTrainingPhase(string? phase)
    {
        string norm = (phase ?? "").Trim().ToLowerInvariant();
        return norm is "training" or "pulling_shard" or "uploading_delta" or "eval_offload";
    }

    public static bool ShouldSuppressInferenceRole(string? phase)
    {
        string norm = (phase ?? "").Trim().ToLowerInvariant();
        return norm is "training" or "pulling_shard" or "uploading_delta" or "eval_offload"
            or "syncing_scripts" or "provisioning_venv" or "syncing_model" or "error";
    }

    public static string NormalizeWorkerPhaseKey(string? phase)
    {
        if (string.IsNullOrWhiteSpace(phase)) return "";
        string trimmed = phase.Trim();
        if (trimmed.Contains('_') || trimmed.Equals(trimmed.ToLowerInvariant(), StringComparison.Ordinal))
            return trimmed.ToLowerInvariant();
        return SnakeCaseEnumConverter<ClusterWorkerPhase>.ToSnakeCase(trimmed);
    }

    public static bool IsWifiLinkClass(string? linkClass)
    {
        string norm = (linkClass ?? "").Trim().Replace("_", "").Replace("-", "").ToLowerInvariant();
        return norm is "lanwifi" or "wifi";
    }

    public static bool IsAsyncCoupling(string? syncCoupling, bool? asyncReplica = null)
    {
        if (asyncReplica == true) return true;
        string norm = (syncCoupling ?? "").Trim().Replace("_", "").Replace("-", "").ToLowerInvariant();
        return norm is "boundedasyncwifi" or "boundedasync" or "asyncbounded" or "async" or "asyncwifi";
    }

    public static bool IsTier3OffloadCoupling(string? syncCoupling)
    {
        string norm = (syncCoupling ?? "").Trim().Replace("_", "").Replace("-", "").ToLowerInvariant();
        return norm is "tier3offload" or "evaloffload";
    }

    public static string FormatSyncCouplingBadge(string? syncCoupling, bool? asyncReplica = null, int? lastStalenessTau = null)
    {
        if (IsAsyncCoupling(syncCoupling, asyncReplica) || lastStalenessTau.HasValue)
        {
            return lastStalenessTau is int tau && tau >= 0
                ? $"ASYNC τ={tau}"
                : "ASYNC";
        }
        if (IsTier3OffloadCoupling(syncCoupling))
            return "TIER-3 OFFLOAD";
        return "";
    }

    public static string FormatBoundEndpoint(BoundEndpointDto? endpoint)
    {
        if (endpoint == null || string.IsNullOrWhiteSpace(endpoint.LocalIp)) return "";
        string linkBadge = FormatLinkClassBadge(endpoint.EffectiveLinkClass);
        string prefix = string.IsNullOrEmpty(linkBadge) ? "" : $"{linkBadge} ";
        string adapter = !string.IsNullOrWhiteSpace(endpoint.AdapterName) ? $" ({endpoint.AdapterName.Trim()})" : "";
        int port = endpoint.Port > 0 ? endpoint.Port : ClusterConfigDto.DefaultCoordinatorPort;
        return $"{prefix}{endpoint.LocalIp.Trim()}:{port}{adapter}";
    }

    public static string FormatBoundEndpointsSummary(IEnumerable<BoundEndpointDto>? endpoints)
    {
        if (endpoints == null) return "";
        var items = new List<string>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var ep in endpoints)
        {
            string formatted = FormatBoundEndpoint(ep);
            if (!string.IsNullOrEmpty(formatted) && seen.Add(formatted))
                items.Add(formatted);
        }
        return string.Join(" · ", items);
    }

    /// <summary>
    /// Compact single-line badge summary for Card 2's header pill so multi-NIC endpoints never
    /// overflow the header row (full endpoint list is rendered inside the wrapped BoundEndpointsBanner).
    /// </summary>
    public static string FormatCompactNicBadge(IEnumerable<BoundEndpointDto>? endpoints)
    {
        if (endpoints == null) return "";
        var nonLoopback = new List<BoundEndpointDto>();
        foreach (var ep in endpoints)
        {
            if (ep == null || string.IsNullOrWhiteSpace(ep.LocalIp)) continue;
            string ip = ep.LocalIp.Trim();
            if (ip == "127.0.0.1" || ip == "::1" || string.Equals(ep.LinkClass, "loopback", StringComparison.OrdinalIgnoreCase))
                continue;
            nonLoopback.Add(ep);
        }
        if (nonLoopback.Count == 0) return "";
        var primary = nonLoopback[0];
        string badge = FormatLinkClassBadge(primary.EffectiveLinkClass);
        string prefix = string.IsNullOrEmpty(badge) ? "LAN" : badge;
        if (nonLoopback.Count == 1)
            return $"{prefix} · {primary.LocalIp.Trim()}";
        return $"{nonLoopback.Count} NICs · {primary.LocalIp.Trim()}";
    }

    /// <summary>
    /// Formats a clean node status badge strip for GPU cards and cluster lease rows.
    /// Strictly suppresses <c>assignedInferenceRole</c> (e.g. <c>RPC BACKEND</c>) whenever
    /// the worker is in an active training, script/model sync, or error phase so the UI never
    /// shows misleading combinations like <c>SYNCING SCRIPTS · RPC BACKEND</c> or
    /// <c>TRAINING · RPC BACKEND</c>. Enriches mixed-link nodes with <c>ETH DIRECT</c> /
    /// <c>ETH SWITCH</c> / <c>LAN WI-FI</c>, RTT ms, goodput Mbps, <c>ASYNC τ=N</c>,
    /// <c>25s</c> vs <c>12s</c> lease TTL, and lossless <c>zstd</c> compression ratio.
    /// </summary>
    public static string FormatNodePhaseAndRoleBadges(
        string? workerPhase,
        string? assignedTrainingTier,
        string? assignedInferenceRole,
        string? linkClass = null,
        double estimatedBandwidthMbps = 0,
        double throughputMetric = 0,
        double? lastRttMs = null,
        double? goodputMbps = null,
        string? syncCoupling = null,
        bool? asyncReplica = null,
        int? lastStalenessTau = null,
        int? leaseTtlSec = null,
        double? deltaCompressionRatio = null,
        string? deviceBackend = null)
    {
        var parts = new List<string>(10);
        string hwBadge = HardwareBackendFormatter.FormatBadge(deviceBackend);
        if (!string.IsNullOrEmpty(hwBadge))
            parts.Add(hwBadge);
        string normPhase = NormalizeWorkerPhaseKey(workerPhase);
        string phaseLabel = !string.IsNullOrWhiteSpace(normPhase) ? FormatWorkerPhase(normPhase) : "";
        if (!string.IsNullOrEmpty(phaseLabel))
            parts.Add(phaseLabel);

        string tier = FormatTrainingTierBadge(assignedTrainingTier);
        bool hasValidTier = !string.IsNullOrEmpty(tier)
            && !string.Equals(assignedTrainingTier?.Trim(), "solo_excluded", StringComparison.OrdinalIgnoreCase);

        if (IsActiveTrainingPhase(normPhase))
        {
            if (hasValidTier && !string.Equals(tier, phaseLabel, StringComparison.OrdinalIgnoreCase))
                parts.Add(tier);
        }
        else if (ShouldSuppressInferenceRole(normPhase))
        {
            if (hasValidTier && !string.Equals(normPhase, "error", StringComparison.OrdinalIgnoreCase))
                parts.Add(tier);
        }
        else
        {
            string infRole = FormatInferenceRoleBadge(assignedInferenceRole);
            if (!string.IsNullOrEmpty(infRole)
                && !string.Equals(assignedInferenceRole?.Trim(), "offline", StringComparison.OrdinalIgnoreCase))
            {
                parts.Add(infRole);
            }
            else if (hasValidTier)
            {
                parts.Add(tier);
            }
        }

        string link = FormatLinkClassBadge(linkClass, estimatedBandwidthMbps);
        if (!string.IsNullOrEmpty(link))
            parts.Add(link);
        if (lastRttMs is double rtt && double.IsFinite(rtt) && rtt >= 0)
            parts.Add(string.Create(CultureInfo.InvariantCulture, $"{rtt:0.#}ms"));
        if (goodputMbps is double gp && double.IsFinite(gp) && gp > 0.05)
            parts.Add(string.Create(CultureInfo.InvariantCulture, $"{gp:0.#} Mbps"));
        string couplingBadge = FormatSyncCouplingBadge(syncCoupling, asyncReplica, lastStalenessTau);
        if (!string.IsNullOrEmpty(couplingBadge)
            && !(couplingBadge == "TIER-3 OFFLOAD" && parts.Any(p => p.Contains("EVAL OFFLOAD", StringComparison.OrdinalIgnoreCase))))
        {
            parts.Add(couplingBadge);
        }
        if (leaseTtlSec is int ttl && ttl > 0)
            parts.Add($"{ttl}s TTL");
        if (deltaCompressionRatio is double zstd && double.IsFinite(zstd) && zstd > 1.005)
            parts.Add(string.Create(CultureInfo.InvariantCulture, $"zstd {zstd:0.0}x"));
        if (double.IsFinite(throughputMetric) && throughputMetric > 0.05)
            parts.Add(string.Create(CultureInfo.InvariantCulture, $"{throughputMetric:0.0}/s"));

        return string.Join(" · ", parts);
    }

    public static string FormatLinkClassBadge(string? linkClass, double bandwidthMbps = 0)
    {
        string raw = (linkClass ?? "").Trim();
        string baseTag = raw.ToLowerInvariant() switch
        {
            "ethernetdirect" or "ethernet_direct" or "direct_ethernet" or "directethernet" => "ETH DIRECT",
            "ethernetswitch" or "ethernet_switch" or "wiredethernet" or "lan_ethernet" or "lanethernet" => "ETH SWITCH",
            "mixed_lan" or "mixedlan" => "MIXED LAN",
            "lanwifi" or "lan_wifi" or "wifi" => "LAN WI-FI",
            "loopback" => "LOCAL",
            _ => ""
        };
        if (string.IsNullOrEmpty(baseTag)) return "";
        if (bandwidthMbps >= 1000)
            return $"{baseTag} {bandwidthMbps / 1000.0:0.#}G";
        if (bandwidthMbps > 0)
            return $"{baseTag} {bandwidthMbps:0}M";
        return baseTag;
    }

    public static string FormatTrainingTierBadge(string? tier) => (tier ?? "").Trim().ToLowerInvariant() switch
    {
        "full_gpu" => "ACTIVE TIER 1 · FULL GPU",
        "cpu_offload" => "ACTIVE TIER 2 · CPU OFFLOAD",
        "eval_offload" => "ACTIVE TIER 3 · EVAL OFFLOAD",
        "solo_excluded" => "SOLO EXCL",
        _ => ""
    };

    public static string FormatPipelineStageOrTierBadge(ContributingGpuNodeDto node)
    {
        if (node == null) return "";
        if (node.IsPendingLease || string.Equals(node.LeaseState, "pending", StringComparison.OrdinalIgnoreCase))
            return "WAITING FOR LEASE";
        if (node.PipelineStageIndex is int stageIdx && node.PipelineTotalStages is int totalStages && totalStages > 0)
        {
            string layers = node.LayerStart is int ls && node.LayerEnd is int le
                ? $" (Layers {ls}-{le})"
                : "";
            return $"Pipeline Stage {stageIdx}/{totalStages}{layers}";
        }
        string tier = FormatTrainingTierBadge(node.AssignedTrainingTier);
        return !string.IsNullOrEmpty(tier) ? tier : node.Role.ToUpperInvariant();
    }

    public static string FormatInferenceRoleBadge(string? role) => (role ?? "").Trim().ToLowerInvariant() switch
    {
        "primary" => "PRIMARY",
        "rpc_backend" => "RPC BACKEND",
        "slot_worker" => "SLOT WORKER",
        "draft_helper" => "DRAFT HELPER",
        "offline" => "OFFLINE",
        _ => ""
    };

    public static string FormatInferencePoolMode(ClusterInferencePoolMode mode) => mode switch
    {
        ClusterInferencePoolMode.WiredRpc => "PIPELINE PARALLEL (RPC)",
        ClusterInferencePoolMode.SpeculativeDraft => "SPECULATIVE DRAFT",
        ClusterInferencePoolMode.ParallelSlots => "PARALLEL SLOTS",
        ClusterInferencePoolMode.Hybrid => "HYBRID POOL",
        _ => "SOLO"
    };

    public static string FormatWorkerErrorBanner(
        IEnumerable<ContributingGpuNodeDto>? nodes,
        IEnumerable<string>? clusterErrors = null,
        string? daemonLastError = null,
        string? clusterError = null,
        string? degradedSoloReason = null)
    {
        var issues = new List<string>();
        if (!string.IsNullOrWhiteSpace(clusterError))
            issues.Add(clusterError.Trim());
        if (!string.IsNullOrWhiteSpace(degradedSoloReason))
            issues.Add($"Degraded Solo: {degradedSoloReason.Trim()}");
        if (!string.IsNullOrWhiteSpace(daemonLastError))
            issues.Add($"Daemon: {daemonLastError.Trim()}");

        if (clusterErrors != null)
        {
            foreach (var err in clusterErrors)
            {
                if (!string.IsNullOrWhiteSpace(err))
                    issues.Add(err.Trim());
            }
        }

        if (nodes != null)
        {
            foreach (var node in nodes)
            {
                if (node == null) continue;
                bool phaseError = string.Equals(node.WorkerPhase, "error", StringComparison.OrdinalIgnoreCase);
                if (!string.IsNullOrWhiteSpace(node.WorkerError) || phaseError)
                {
                    string name = string.IsNullOrWhiteSpace(node.MachineName) ? node.NodeId : node.MachineName;
                    string reason = !string.IsNullOrWhiteSpace(node.WorkerError)
                        ? node.WorkerError!.Trim()
                        : "Worker reported error phase";
                    issues.Add($"{name}: {reason}");
                }
            }
        }

        if (issues.Count == 0) return "";
        var distinct = new List<string>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var item in issues)
        {
            if (seen.Add(item))
                distinct.Add(item);
        }
        return string.Join("  |  ", distinct);
    }
}

public sealed record HostContributionReportDto
{
    [JsonPropertyName("nodeId")] public string NodeId { get; init; } = "";
    [JsonPropertyName("machineName")] public string MachineName { get; init; } = "";
    [JsonPropertyName("lanIp")] public string LanIp { get; init; } = "";
    [JsonPropertyName("contributeHostHardware")] public bool ContributeHostHardware { get; init; }
    [JsonPropertyName("gpuName")] public string GpuName { get; init; } = "";
    [JsonPropertyName("vramTotalMb")] public long VramTotalMb { get; init; }
    [JsonPropertyName("vramUsedMb")] public long VramUsedMb { get; init; }
    [JsonPropertyName("ramTotalMb")] public long RamTotalMb { get; init; }
    [JsonPropertyName("utilPct"), JsonConverter(typeof(RoundedInt32JsonConverter))] public int UtilPct { get; init; }
}

public sealed record HostContributionAckDto
{
    [JsonPropertyName("ok")] public bool Ok { get; init; }
    [JsonPropertyName("message")] public string Message { get; init; } = "";
    [JsonPropertyName("nodeId")] public string NodeId { get; init; } = "";
    [JsonPropertyName("contributing")] public bool Contributing { get; init; }
    [JsonPropertyName("contributingNodes")] public List<ContributingGpuNodeDto> ContributingNodes { get; init; } = new();
}

[JsonConverter(typeof(CamelCaseEnumConverter<ClusterMachineRole>))]
public enum ClusterMachineRole
{
    Server,
    Host
}

[JsonConverter(typeof(CamelCaseEnumConverter<ClusterNetworkLinkMode>))]
public enum ClusterNetworkLinkMode
{
    Lan,
    Ethernet,
    Wifi
}

[JsonConverter(typeof(CamelCaseEnumConverter<ClusterTrainSyncStrategy>))]
public enum ClusterTrainSyncStrategy
{
    DiLoCo,
    SyncDdpGloo
}

[JsonConverter(typeof(CamelCaseEnumConverter<ClusterParallelismMode>))]
public enum ClusterParallelismMode
{
    Auto,
    DataParallel,
    PipelineModelParallel,
    Hybrid
}

public static class ClusterEnumExtensions
{
    public static string ToCliArg(this ClusterParallelismMode mode) => mode switch
    {
        ClusterParallelismMode.DataParallel => "dataParallel",
        ClusterParallelismMode.PipelineModelParallel => "pipelineModelParallel",
        ClusterParallelismMode.Hybrid => "hybrid",
        _ => "auto"
    };

    public static string ToDisplayLabel(this ClusterParallelismMode mode) => mode switch
    {
        ClusterParallelismMode.DataParallel => "Data Parallel (DiLoCo)",
        ClusterParallelismMode.PipelineModelParallel => "Model Parallel (Pipeline 1F1B)",
        ClusterParallelismMode.Hybrid => "Hybrid (PP + DP + Tier-3)",
        _ => "Auto"
    };

    public static ClusterParallelismMode ParseParallelismMode(string? raw)
    {
        string norm = (raw ?? "").Trim().Replace("_", "").Replace("-", "").ToLowerInvariant();
        return norm switch
        {
            "dataparallel" or "dp" or "diloco" or "weighteddiloco" => ClusterParallelismMode.DataParallel,
            "pipelinemodelparallel" or "pipeline" or "modelparallel" or "pp" or "1f1b" or "pipeline1f1b" => ClusterParallelismMode.PipelineModelParallel,
            "hybrid" or "2d" => ClusterParallelismMode.Hybrid,
            _ => ClusterParallelismMode.Auto
        };
    }
    public static ClusterNetworkLinkMode ToNetworkLinkMode(this ClusterTransportMode mode) => mode switch
    {
        ClusterTransportMode.EthernetDirect or ClusterTransportMode.EthernetSwitch => ClusterNetworkLinkMode.Ethernet,
        ClusterTransportMode.WifiLan => ClusterNetworkLinkMode.Wifi,
        _ => ClusterNetworkLinkMode.Lan
    };

    public static ClusterTransportMode ToTransportMode(this ClusterNetworkLinkMode linkMode, ClusterTransportMode? current = null) => linkMode switch
    {
        ClusterNetworkLinkMode.Ethernet => current is ClusterTransportMode.EthernetDirect or ClusterTransportMode.EthernetSwitch
            ? current.Value
            : ClusterTransportMode.EthernetDirect,
        ClusterNetworkLinkMode.Wifi => ClusterTransportMode.WifiLan,
        _ => current is ClusterTransportMode.Auto or ClusterTransportMode.MixedLan
            ? current.Value
            : ClusterTransportMode.Auto
    };

    public static string ToDisplayLabel(this ClusterNetworkLinkMode mode) => mode switch
    {
        ClusterNetworkLinkMode.Ethernet => "Ethernet (Direct Cable 169.254.x.x / Wired Switch)",
        ClusterNetworkLinkMode.Wifi => "Wi-Fi (Wireless Private LAN · 25s Lease + Lossless zstd)",
        _ => "LAN (Mixed LAN · Wi-Fi + Wired)"
    };

    public static string ToCliArg(this ClusterNetworkLinkMode mode) => mode switch
    {
        ClusterNetworkLinkMode.Ethernet => "Ethernet",
        ClusterNetworkLinkMode.Wifi => "Wifi",
        _ => "Lan"
    };

    public static string ToCliArg(this ClusterTrainSyncStrategy strategy) => strategy switch
    {
        ClusterTrainSyncStrategy.SyncDdpGloo => "SyncDdpGloo",
        _ => "DiLoCo"
    };

    public static string ToDisplayLabel(this ClusterTrainSyncStrategy strategy) => strategy switch
    {
        ClusterTrainSyncStrategy.SyncDdpGloo => "Sync DDP (Gloo)",
        _ => "DiLoCo Async LoRA"
    };
}

[JsonConverter(typeof(SnakeCaseEnumConverter<ClusterConnectionState>))]
public enum ClusterConnectionState
{
    Unpaired,
    Connecting,
    Connected,
    Degraded,
    Reconnecting,
    Disconnected,
    AuthRejected
}

/// <summary>
/// Canonical bidirectional connection truth computed by <see cref="Services.StatsPoller"/>
/// combining live <c>:11435</c> Monitor reachability AND live <c>:11438</c> Cluster lease confirmation
/// so neither PC falsely displays "Connected" during split-brain or transport drops.
/// </summary>
public sealed record ConnectionHealthSnapshot
{
    public ClusterConnectionState State { get; init; } = ClusterConnectionState.Unpaired;
    public bool MonitorReachable { get; init; }
    public bool ClusterLeaseConfirmed { get; init; }
    public bool RequiresClusterLease { get; init; }
    public string HostName { get; init; } = "";
    public string ActiveServerIp { get; init; } = "";
    public int ActiveMonitorPort { get; init; } = 11435;
    public string ActiveLinkClass { get; init; } = "";
    public double? LastRttMs { get; init; }
    public IReadOnlyList<string> CandidateEndpoints { get; init; } = Array.Empty<string>();
    public int ConsecutiveFailures { get; init; }
    public DateTimeOffset? LastSuccessUtc { get; init; }
    public string LastError { get; init; } = "";
    public string LastSelfHealAction { get; init; } = "";
}

[JsonConverter(typeof(CamelCaseEnumConverter<ClusterLinkClass>))]
public enum ClusterLinkClass
{
    Unknown,
    Loopback,
    WiredEthernet,
    Wifi
}

[JsonConverter(typeof(CamelCaseEnumConverter<ClusterTransportMode>))]
public enum ClusterTransportMode
{
    Auto,
    EthernetDirect,
    EthernetSwitch,
    MixedLan,
    WifiLan
}

public static class ClusterTransportModeExtensions
{
    public static bool AllowsWiredLinkLocal(this ClusterTransportMode mode) =>
        mode == ClusterTransportMode.Auto || mode == ClusterTransportMode.EthernetDirect;

    public static string ToDisplayLabel(this ClusterTransportMode mode) => mode switch
    {
        ClusterTransportMode.EthernetDirect => "Direct Ethernet-to-Ethernet Cable (169.254.x.x)",
        ClusterTransportMode.EthernetSwitch => "Wired Ethernet Switch",
        ClusterTransportMode.WifiLan => "Wi-Fi LAN (Wireless Private LAN · 25s Lease + zstd)",
        ClusterTransportMode.MixedLan => "Mixed LAN (Ethernet + Wi-Fi)",
        _ => "Auto (Prefer Wired Ethernet)"
    };
}

[JsonConverter(typeof(CamelCaseEnumConverter<StorageBusType>))]
public enum StorageBusType
{
    Unknown,
    Hdd,
    SataSsd,
    Nvme
}

[JsonConverter(typeof(CamelCaseEnumConverter<ClusterSessionPhase>))]
public enum ClusterSessionPhase
{
    Idle,
    Prefill,
    Speculating,
    Verifying,
    Rollback,
    DegradedFallback,
    Complete
}

public sealed record StorageDriveProfileDto
{
    [JsonPropertyName("driveRoot")] public string DriveRoot { get; init; } = "";
    [JsonPropertyName("volumeLabel")] public string VolumeLabel { get; init; } = "";
    [JsonPropertyName("busType")] public StorageBusType BusType { get; init; } = StorageBusType.Unknown;
    [JsonPropertyName("seqReadMbps")] public double SeqReadMbps { get; init; }
    [JsonPropertyName("rand4kIops")] public double Rand4kIops { get; init; }
    [JsonPropertyName("totalBytes")] public long TotalBytes { get; init; }
    [JsonPropertyName("freeBytes")] public long FreeBytes { get; init; }
    [JsonPropertyName("isSelectedFastest")] public bool IsSelectedFastest { get; init; }
    [JsonPropertyName("provenance")] public string Provenance { get; init; } = "estimated";

    [JsonIgnore] public double FreeGb => FreeBytes / (1024.0 * 1024.0 * 1024.0);
    [JsonIgnore] public double TotalGb => TotalBytes / (1024.0 * 1024.0 * 1024.0);
    [JsonIgnore] public string BusBadge => BusType switch
    {
        StorageBusType.Nvme => "NVME",
        StorageBusType.SataSsd => "SATA SSD",
        StorageBusType.Hdd => "HDD",
        _ => "DISK"
    };
}

/// <summary>
/// Mirrors Rust <c>#[serde(tag = "mode", rename_all = "camelCase")] enum FastestDrivePolicy</c>.
/// Serializes as <c>{"mode":"auto"}</c> or <c>{"mode":"manual","driveRoot":"D:\\"}</c>.
/// </summary>
public sealed record FastestDrivePolicyDto
{
    [JsonPropertyName("mode")] public string Mode { get; init; } = "auto";
    [JsonPropertyName("driveRoot")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DriveRoot { get; init; }

    [JsonIgnore] public bool IsAuto => !string.Equals(Mode, "manual", StringComparison.OrdinalIgnoreCase);

    public static FastestDrivePolicyDto AutoPolicy { get; } = new() { Mode = "auto", DriveRoot = null };

    public static FastestDrivePolicyDto ManualPolicy(string driveRoot) => new()
    {
        Mode = "manual",
        DriveRoot = (driveRoot ?? "").Trim()
    };
}

public sealed record DriveSelectionResultDto
{
    [JsonPropertyName("selectedDriveRoot")] public string? SelectedDriveRoot { get; init; }
    [JsonPropertyName("policyUsed")] public FastestDrivePolicyDto PolicyUsed { get; init; } = FastestDrivePolicyDto.AutoPolicy;
    [JsonPropertyName("requiredBytes")] public long RequiredBytes { get; init; }
    [JsonPropertyName("availableBytes")] public long AvailableBytes { get; init; }
    [JsonPropertyName("isFastestDrive")] public bool IsFastestDrive { get; init; } = true;
    [JsonPropertyName("lowSpaceAdvisory")] public string? LowSpaceAdvisory { get; init; }
}

public sealed record GpuDeviceSpecDto
{
    [JsonPropertyName("index")] public int Index { get; init; }
    [JsonPropertyName("name")] public string Name { get; init; } = "";
    [JsonPropertyName("vramTotalMb")] public long VramTotalMb { get; init; }
    [JsonPropertyName("vramFreeMb")] public long VramFreeMb { get; init; }
    [JsonPropertyName("memBwGbps")] public double MemBwGbps { get; init; }
    [JsonPropertyName("computeTflopsFp16")] public double ComputeTflopsFp16 { get; init; }
    [JsonPropertyName("pcieGen")] public int PcieGen { get; init; }
    [JsonPropertyName("pcieLanes")] public int PcieLanes { get; init; }
    [JsonPropertyName("bwProvenance")] public string BwProvenance { get; init; } = "estimated";
}

public sealed record PeerLinkMetricsDto
{
    [JsonPropertyName("fromNodeId")] public string FromNodeId { get; init; } = "";
    [JsonPropertyName("toNodeId")] public string ToNodeId { get; init; } = "";
    [JsonPropertyName("linkClass")] public ClusterLinkClass LinkClass { get; init; } = ClusterLinkClass.Unknown;
    [JsonPropertyName("linkSpeedMbps")] public long LinkSpeedMbps { get; init; }
    [JsonPropertyName("rttMsP50")] public double RttMsP50 { get; init; }
    [JsonPropertyName("rttMsP95")] public double RttMsP95 { get; init; }
    [JsonPropertyName("jitterMs")] public double JitterMs { get; init; }
    [JsonPropertyName("goodputMbps")] public double GoodputMbps { get; init; }
    [JsonPropertyName("measuredAtUtc")] public DateTimeOffset? MeasuredAtUtc { get; init; }
}

/// <summary>
/// Per-peer summary mirroring Rust <c>ClusterPeerSummary</c> (supports camelCase &amp; snake_case wire keys).
/// </summary>
public sealed record ClusterPeerDto
{
    private string? _coordinatorRouteIp;
    private string? _observedPeerIp;
    private string? _effectiveLinkClass;
    private double? _lastRttMs;
    private string? _parallelismMode;
    private string? _syncCoupling;
    private bool? _asyncReplica;
    private int? _leaseTtlSec;
    private int? _lastStalenessTau;
    private double? _deltaCompressionRatio;
    private int? _asyncAcceptedCount;
    private int? _asyncRejectedStaleCount;
    private int? _asyncRejectedCosineCount;
    private int? _asyncPendingCount;
    private double? _baselineStackSps;
    private double? _currentStackSps;
    private double? _monotonicSpeedupPct;
    private string? _autoReroutedReason;
    private List<BoundEndpointDto>? _boundCoordinatorEndpoints;
    private string? _deviceBackend;
    private string? _runtimeMode;
    private bool? _containerRuntimeReady;

    [JsonPropertyName("nodeId")] public string NodeId { get; init; } = "";
    [JsonPropertyName("hostName")] public string HostName { get; init; } = "";
    [JsonPropertyName("lanIp")] public string LanIp { get; init; } = "";
    [JsonPropertyName("isCoordinator")] public bool IsCoordinator { get; init; }
    [JsonPropertyName("nodeMode")] public string NodeMode { get; init; } = "";
    [JsonPropertyName("contributeHostHardware")] public bool ContributeHostHardware { get; init; } = true;
    [JsonPropertyName("trainingCapable")] public bool TrainingCapable { get; init; } = true;
    [JsonPropertyName("linkClass")] public ClusterLinkClass LinkClass { get; init; } = ClusterLinkClass.Unknown;
    [JsonPropertyName("linkSpeedMbps")] public long LinkSpeedMbps { get; init; }
    [JsonPropertyName("rttMsP50")] public double RttMsP50 { get; init; }
    [JsonPropertyName("goodputMbps")] public double GoodputMbps { get; init; }
    [JsonPropertyName("gpus")] public List<GpuDeviceSpecDto> Gpus { get; init; } = new();
    [JsonPropertyName("vramTotalMb")] public long VramTotalMb { get; init; }
    [JsonPropertyName("ramTotalMb")] public long RamTotalMb { get; init; }
    [JsonPropertyName("ramFreeMb")] public long RamFreeMb { get; init; }
    [JsonPropertyName("storageDrives")] public List<StorageDriveProfileDto> StorageDrives { get; init; } = new();
    [JsonPropertyName("selectedModelDrive")] public string? SelectedModelDrive { get; init; }
    [JsonPropertyName("llamaBuildRev")] public string LlamaBuildRev { get; init; } = "";
    [JsonPropertyName("role")] public string Role { get; init; } = "auto";
    [JsonPropertyName("stageLabel")] public string StageLabel { get; init; } = "";
    [JsonPropertyName("manualWifiOverride")] public bool ManualWifiOverride { get; init; }
    [JsonPropertyName("leaseRemainingSec")] public int LeaseRemainingSec { get; init; }
    [JsonPropertyName("online")] public bool Online { get; init; } = true;
    [JsonPropertyName("healthy")] public bool Healthy { get; init; } = true;

    [JsonPropertyName("coordinatorRouteIp"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? CoordinatorRouteIp { get => _coordinatorRouteIp; init => _coordinatorRouteIp = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("coordinator_route_ip"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? CoordinatorRouteIpSnake { get => null; init { if (value != null && _coordinatorRouteIp == null) _coordinatorRouteIp = value; } }

    [JsonPropertyName("observedPeerIp"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ObservedPeerIp { get => _observedPeerIp; init => _observedPeerIp = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("observed_peer_ip"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ObservedPeerIpSnake { get => null; init { if (value != null && _observedPeerIp == null) _observedPeerIp = value; } }

    [JsonPropertyName("effectiveLinkClass"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? EffectiveLinkClass { get => _effectiveLinkClass; init => _effectiveLinkClass = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("effective_link_class"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? EffectiveLinkClassSnake { get => null; init { if (value != null && _effectiveLinkClass == null) _effectiveLinkClass = value; } }

    [JsonPropertyName("lastRttMs"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? LastRttMs { get => _lastRttMs; init => _lastRttMs = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("last_rtt_ms"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? LastRttMsSnake { get => null; init { if (value.HasValue && !_lastRttMs.HasValue) _lastRttMs = value; } }

    [JsonPropertyName("parallelismMode"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ParallelismMode { get => _parallelismMode; init => _parallelismMode = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("parallelism_mode"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ParallelismModeSnake { get => null; init { if (value != null && _parallelismMode == null) _parallelismMode = value; } }

    [JsonPropertyName("syncCoupling"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? SyncCoupling { get => _syncCoupling; init => _syncCoupling = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("sync_coupling"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? SyncCouplingSnake { get => null; init { if (value != null && _syncCoupling == null) _syncCoupling = value; } }

    [JsonPropertyName("asyncReplica"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? AsyncReplica { get => _asyncReplica; init => _asyncReplica = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_replica"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? AsyncReplicaSnake { get => null; init { if (value.HasValue && !_asyncReplica.HasValue) _asyncReplica = value; } }

    [JsonPropertyName("leaseTtlSec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LeaseTtlSec { get => _leaseTtlSec; init => _leaseTtlSec = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("lease_ttl_sec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LeaseTtlSecSnake { get => null; init { if (value.HasValue && !_leaseTtlSec.HasValue) _leaseTtlSec = value; } }

    [JsonPropertyName("lastStalenessTau"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LastStalenessTau { get => _lastStalenessTau; init => _lastStalenessTau = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("last_staleness_tau"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LastStalenessTauSnake { get => null; init { if (value.HasValue && !_lastStalenessTau.HasValue) _lastStalenessTau = value; } }

    [JsonPropertyName("deltaCompressionRatio"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? DeltaCompressionRatio { get => _deltaCompressionRatio; init => _deltaCompressionRatio = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("delta_compression_ratio"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? DeltaCompressionRatioSnake { get => null; init { if (value.HasValue && !_deltaCompressionRatio.HasValue) _deltaCompressionRatio = value; } }

    [JsonPropertyName("asyncAcceptedCount"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncAcceptedCount { get => _asyncAcceptedCount; init => _asyncAcceptedCount = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_accepted_count"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncAcceptedCountSnake { get => null; init { if (value.HasValue && !_asyncAcceptedCount.HasValue) _asyncAcceptedCount = value; } }

    [JsonPropertyName("asyncRejectedStaleCount"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncRejectedStaleCount { get => _asyncRejectedStaleCount; init => _asyncRejectedStaleCount = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_rejected_stale_count"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncRejectedStaleCountSnake { get => null; init { if (value.HasValue && !_asyncRejectedStaleCount.HasValue) _asyncRejectedStaleCount = value; } }

    [JsonPropertyName("asyncRejectedCosineCount"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncRejectedCosineCount { get => _asyncRejectedCosineCount; init => _asyncRejectedCosineCount = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_rejected_cosine_count"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncRejectedCosineCountSnake { get => null; init { if (value.HasValue && !_asyncRejectedCosineCount.HasValue) _asyncRejectedCosineCount = value; } }

    [JsonPropertyName("asyncPendingCount"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncPendingCount { get => _asyncPendingCount; init => _asyncPendingCount = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_pending_count"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncPendingCountSnake { get => null; init { if (value.HasValue && !_asyncPendingCount.HasValue) _asyncPendingCount = value; } }

    [JsonPropertyName("baselineStackSps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? BaselineStackSps { get => _baselineStackSps; init => _baselineStackSps = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("baseline_stack_sps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? BaselineStackSpsSnake { get => null; init { if (value.HasValue && !_baselineStackSps.HasValue) _baselineStackSps = value; } }

    [JsonPropertyName("currentStackSps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? CurrentStackSps { get => _currentStackSps; init => _currentStackSps = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("current_stack_sps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? CurrentStackSpsSnake { get => null; init { if (value.HasValue && !_currentStackSps.HasValue) _currentStackSps = value; } }

    [JsonPropertyName("monotonicSpeedupPct"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? MonotonicSpeedupPct { get => _monotonicSpeedupPct; init => _monotonicSpeedupPct = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("monotonic_speedup_pct"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? MonotonicSpeedupPctSnake { get => null; init { if (value.HasValue && !_monotonicSpeedupPct.HasValue) _monotonicSpeedupPct = value; } }

    [JsonPropertyName("autoReroutedReason"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? AutoReroutedReason { get => _autoReroutedReason; init => _autoReroutedReason = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("auto_rerouted_reason"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? AutoReroutedReasonSnake { get => null; init { if (value != null && _autoReroutedReason == null) _autoReroutedReason = value; } }

    [JsonPropertyName("boundCoordinatorEndpoints"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<BoundEndpointDto>? BoundCoordinatorEndpoints { get => _boundCoordinatorEndpoints; init => _boundCoordinatorEndpoints = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("bound_coordinator_endpoints"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<BoundEndpointDto>? BoundCoordinatorEndpointsSnake { get => null; init { if (value != null && _boundCoordinatorEndpoints == null) _boundCoordinatorEndpoints = value; } }

    [JsonPropertyName("deviceBackend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DeviceBackend { get => _deviceBackend; init => _deviceBackend = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("device_backend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DeviceBackendSnake { get => null; init { if (value != null && _deviceBackend == null) _deviceBackend = value; } }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("hardwareBackend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? HardwareBackendAlias { get => null; init { if (value != null && _deviceBackend == null) _deviceBackend = value; } }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("hardware_backend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? HardwareBackendSnakeAlias { get => null; init { if (value != null && _deviceBackend == null) _deviceBackend = value; } }

    [JsonPropertyName("runtimeMode"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? RuntimeMode { get => _runtimeMode; init => _runtimeMode = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("runtime_mode"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? RuntimeModeSnake { get => null; init { if (value != null && _runtimeMode == null) _runtimeMode = value; } }

    [JsonPropertyName("containerRuntimeReady"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? ContainerRuntimeReady { get => _containerRuntimeReady; init => _containerRuntimeReady = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("container_runtime_ready"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? ContainerRuntimeReadySnake { get => null; init { if (value.HasValue && !_containerRuntimeReady.HasValue) _containerRuntimeReady = value; } }

    [JsonIgnore]
    public long EffectiveVramTotalMb
    {
        get
        {
            if (VramTotalMb > 0) return VramTotalMb;
            long sum = 0;
            foreach (var g in Gpus) sum += Math.Max(0, g.VramTotalMb);
            return sum;
        }
    }

    [JsonIgnore]
    public bool IsEffectiveCoordinator =>
        IsCoordinator || string.Equals(NodeMode, "server", StringComparison.OrdinalIgnoreCase);

    [JsonIgnore]
    public bool IsHostNode =>
        string.Equals(NodeMode, "host", StringComparison.OrdinalIgnoreCase);

    [JsonIgnore]
    public bool IsContributingToPool => !(IsHostNode && !ContributeHostHardware);
}

public sealed record TensorOverrideRuleDto
{
    [JsonPropertyName("pattern")] public string Pattern { get; init; } = "";
    [JsonPropertyName("device")] public string Device { get; init; } = "";
    [JsonPropertyName("reason")] public string Reason { get; init; } = "";
}

public sealed record RooflineEstimateDto
{
    [JsonPropertyName("modelId")] public string ModelId { get; init; } = "";
    [JsonPropertyName("optimalK")] public int OptimalK { get; init; }
    [JsonPropertyName("acceptanceAlpha")] public double AcceptanceAlpha { get; init; } = 0.78;
    [JsonPropertyName("expectedTokensPerStep")] public double ExpectedTokensPerStep { get; init; } = 1.0;
    [JsonPropertyName("uEffRatio")] public double UEffRatio { get; init; } = 1.0;
    [JsonPropertyName("naiveWeightStreamTps")] public double NaiveWeightStreamTps { get; init; }
    [JsonPropertyName("sync1tokRpcTps")] public double Sync1tokRpcTps { get; init; }
    [JsonPropertyName("syncSpecTps")] public double SyncSpecTps { get; init; }
    [JsonPropertyName("netcodeAsyncTps")] public double NetcodeAsyncTps { get; init; }
    [JsonPropertyName("verifyStepMs")] public double VerifyStepMs { get; init; }
    [JsonPropertyName("commMsPerStep")] public double CommMsPerStep { get; init; }
    [JsonPropertyName("engramExposedMs")] public double EngramExposedMs { get; init; }
    [JsonPropertyName("saguaroFanoutBudget")] public int SaguaroFanoutBudget { get; init; }
    [JsonPropertyName("prespecHitRateEst")] public double PrespecHitRateEst { get; init; }
    [JsonPropertyName("vramCoverageRatio")] public double VramCoverageRatio { get; init; }
    [JsonPropertyName("ramCoverageRatio")] public double RamCoverageRatio { get; init; }
    [JsonPropertyName("ssdSpillRatio")] public double SsdSpillRatio { get; init; }
    [JsonPropertyName("primaryBottleneck")] public string PrimaryBottleneck { get; init; } = "";
    [JsonPropertyName("warnings")] public List<string> Warnings { get; init; } = new();
    [JsonPropertyName("provenance")] public string Provenance { get; init; } = "modeled";
}

public sealed record PlacementPlanDto
{
    [JsonPropertyName("planId")] public string PlanId { get; init; } = "";
    [JsonPropertyName("modelId")] public string ModelId { get; init; } = "";
    [JsonPropertyName("rpcEndpoints")] public List<string> RpcEndpoints { get; init; } = new();
    [JsonPropertyName("tensorSplit")] public List<double> TensorSplit { get; init; } = new();
    [JsonPropertyName("tensorOverrides")] public List<TensorOverrideRuleDto> TensorOverrides { get; init; } = new();
    [JsonPropertyName("cliArgs")] public List<string> CliArgs { get; init; } = new();
    [JsonPropertyName("driveSelection")] public DriveSelectionResultDto DriveSelection { get; init; } = new();
    [JsonPropertyName("roofline")] public RooflineEstimateDto Roofline { get; init; } = new();
    [JsonPropertyName("advisories")] public List<string> Advisories { get; init; } = new();
    [JsonPropertyName("hasWifiBackboneOverride")] public bool HasWifiBackboneOverride { get; init; }
    [JsonPropertyName("solveTimeUs")] public long SolveTimeUs { get; init; }
}

public sealed record NetcodeTelemetryDto
{
    [JsonPropertyName("active")] public bool Active { get; init; }
    [JsonPropertyName("clusterEpoch")] public long ClusterEpoch { get; init; }
    [JsonPropertyName("phase")] public ClusterSessionPhase Phase { get; init; } = ClusterSessionPhase.Idle;
    [JsonPropertyName("verifyBackend")] public string VerifyBackend { get; init; } = "";
    [JsonPropertyName("activeBackboneNodes")] public int ActiveBackboneNodes { get; init; }
    [JsonPropertyName("activeHelperNodes")] public int ActiveHelperNodes { get; init; }
    [JsonPropertyName("currentK")] public int CurrentK { get; init; }
    [JsonPropertyName("emaAcceptanceAlpha")] public double EmaAcceptanceAlpha { get; init; }
    [JsonPropertyName("emaVerifyMs")] public double EmaVerifyMs { get; init; }
    [JsonPropertyName("helperTimeoutMs")] public long HelperTimeoutMs { get; init; } = 50;
    [JsonPropertyName("prespecHits")] public long PrespecHits { get; init; }
    [JsonPropertyName("prespecMisses")] public long PrespecMisses { get; init; }
    [JsonPropertyName("prespecHitRate")] public double PrespecHitRate { get; init; }
    [JsonPropertyName("committedTokens")] public long CommittedTokens { get; init; }
    [JsonPropertyName("acceptedDraftTokens")] public long AcceptedDraftTokens { get; init; }
    [JsonPropertyName("rejectedDraftTokens")] public long RejectedDraftTokens { get; init; }
    [JsonPropertyName("rollbacks")] public long Rollbacks { get; init; }
    [JsonPropertyName("helperTimeouts")] public long HelperTimeouts { get; init; }
    [JsonPropertyName("helperFailovers")] public long HelperFailovers { get; init; }
    [JsonPropertyName("engramPrefetches")] public long EngramPrefetches { get; init; }
    [JsonPropertyName("liveTps")] public double LiveTps { get; init; }
    [JsonPropertyName("predictedTps")] public double PredictedTps { get; init; }
    [JsonPropertyName("degradedReason")] public string? DegradedReason { get; init; }
}

public sealed record ClusterPeerOverrideDto
{
    [JsonPropertyName("nodeId")] public string NodeId { get; init; } = "";
    [JsonPropertyName("lanIp")] public string LanIp { get; init; } = "";
    [JsonPropertyName("preferredRole")] public string? PreferredRole { get; init; }
    [JsonPropertyName("manualWifiOverride")] public bool ManualWifiOverride { get; init; }
    [JsonPropertyName("contributeHostHardware")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? ContributeHostHardware { get; init; }
}

public sealed record ClusterTrainingConfigDto
{
    private string _trainerBackend = "native";

    [JsonPropertyName("enabled")] public bool Enabled { get; init; } = false;
    [JsonPropertyName("syncStrategy")] public ClusterTrainSyncStrategy SyncStrategy { get; init; } = ClusterTrainSyncStrategy.DiLoCo;
    [JsonPropertyName("parallelismMode")] public ClusterParallelismMode ParallelismMode { get; init; } = ClusterParallelismMode.Auto;
    [JsonPropertyName("requireCluster")] public bool RequireCluster { get; init; } = false;
    [JsonPropertyName("freshSession")] public bool FreshSession { get; init; } = false;
    [JsonPropertyName("containerEngine")] public bool ContainerEngine { get; init; } = true;
    [JsonPropertyName("trainerBackend")]
    public string TrainerBackend
    {
        get => _trainerBackend;
        init => _trainerBackend = ClusterTrainerBackendCatalog.Normalize(value);
    }
    [JsonPropertyName("allowDegradedSolo"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? AllowDegradedSolo { get; init; }
    [JsonPropertyName("syncEverySteps")] public int SyncEverySteps { get; init; } = 8;
    [JsonPropertyName("outerLr")] public double OuterLr { get; init; } = 0.7;
    [JsonPropertyName("outerMomentum")] public double OuterMomentum { get; init; } = 0.9;
    [JsonPropertyName("includeContributingHost")] public bool IncludeContributingHost { get; init; } = true;
    [JsonPropertyName("continuous")] public bool Continuous { get; init; } = true;
    [JsonPropertyName("stepsPerRound")] public int StepsPerRound { get; init; } = 32;
    [JsonPropertyName("maxRounds"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? MaxRounds { get; init; }
    [JsonPropertyName("maxConsecutiveRestarts")] public int MaxConsecutiveRestarts { get; init; } = 5;
    [JsonPropertyName("restartBackoffBaseMs")] public long RestartBackoffBaseMs { get; init; } = 3000;
    [JsonPropertyName("restartBackoffMaxMs")] public long RestartBackoffMaxMs { get; init; } = 60000;
    [JsonPropertyName("rollbackEvalTolerance")] public double RollbackEvalTolerance { get; init; } = 0.02;

    private string _strataOffload = "auto";
    [JsonPropertyName("strataOffload")]
    public string StrataOffload
    {
        get => _strataOffload;
        init => _strataOffload = NormalizeStrataOffload(value);
    }
    [JsonPropertyName("strataVramCacheMb")] public int StrataVramCacheMb { get; init; } = 0;
    [JsonPropertyName("strataRamCacheMb")] public int StrataRamCacheMb { get; init; } = 0;
    [JsonPropertyName("strataNvmeCacheDir")] public string StrataNvmeCacheDir { get; init; } = "";
    [JsonPropertyName("strataNvmeCacheCapGb")] public int StrataNvmeCacheCapGb { get; init; } = 96;
    [JsonPropertyName("routedExpertLora")] public bool RoutedExpertLora { get; init; } = false;
    [JsonPropertyName("autoExportGgufLora")] public bool AutoExportGgufLora { get; init; } = true;
    [JsonPropertyName("hotReloadStrataInference")] public bool HotReloadStrataInference { get; init; } = true;

    public static string NormalizeStrataOffload(string? raw)
    {
        string norm = (raw ?? "").Trim().ToLowerInvariant();
        return norm is "off" or "disabled" or "false" or "0" or "none" ? "off" : "auto";
    }

    /// <summary>
    /// Resolves effective fail-loud <c>requireCluster</c> behavior: defaults to <c>true</c>
    /// whenever peers are paired unless the user explicitly opted into <see cref="AllowDegradedSolo"/>.
    /// </summary>
    public bool EffectiveRequireCluster(bool hasPairedPeers) =>
        RequireCluster || (hasPairedPeers && AllowDegradedSolo != true);

    public static ClusterTrainingConfigDto Default { get; } = new();
}

/// <summary>
/// Auto-first LAN Cluster configuration mirroring Rust <c>oflo_core::cluster::models::ClusterConfig</c>.
/// Every core automation knob defaults to <c>Auto</c>/<c>true</c>.
/// </summary>
public sealed record ClusterConfigDto
{
    public const int DefaultCoordinatorPort = 11438;
    public const int DefaultSlotGuardPort = 11442;
    public const int DefaultRpcGuardPort = 50052;
    public const int DefaultRpcBackendPort = 50053;
    public const int DefaultHelperDraftPort = 11440;
    public const int DefaultVerifydPort = 11441;
    public const int MinLeaseTtlSec = 6;
    public const int MaxLeaseTtlSec = 15;
    public const int DefaultLeaseTtlSec = 12;
    public const int MinWifiLeaseTtlSec = 15;
    public const int DefaultWifiLeaseTtlSec = 25;
    public const int MaxWifiLeaseTtlSec = 30;
    public const long DefaultLeaseTtlMs = 15_000;

    private ClusterMachineRole _nodeMode = ClusterMachineRole.Server;
    private bool _isCoordinator = true;
    private ClusterTransportMode _transportMode = ClusterTransportMode.Auto;
    private ClusterNetworkLinkMode _networkLinkMode = ClusterNetworkLinkMode.Lan;
    private int _leaseTtlSec = DefaultLeaseTtlSec;

    public static int ClampLeaseTtlSec(int sec) =>
        Math.Clamp(sec <= 0 ? DefaultLeaseTtlSec : sec, MinLeaseTtlSec, MaxLeaseTtlSec);

    public static int ResolveLeaseTtlForLink(string? linkClass, int? requestedSec = null)
    {
        if (ClusterTelemetryFormatter.IsWifiLinkClass(linkClass))
        {
            // Match Rust lease.rs: legacy <= 12s wired requests auto-upgrade to 25s on Wi-Fi.
            int raw = requestedSec is int r && r > DefaultLeaseTtlSec ? r : DefaultWifiLeaseTtlSec;
            return Math.Clamp(raw, MinWifiLeaseTtlSec, MaxWifiLeaseTtlSec);
        }
        return ClampLeaseTtlSec(requestedSec ?? DefaultLeaseTtlSec);
    }

    [JsonPropertyName("enabled")] public bool Enabled { get; init; } = false;

    [JsonPropertyName("isCoordinator")]
    public bool IsCoordinator
    {
        get => _isCoordinator;
        init
        {
            _isCoordinator = value;
            _nodeMode = value ? ClusterMachineRole.Server : ClusterMachineRole.Host;
        }
    }

    [JsonPropertyName("nodeMode")]
    public ClusterMachineRole NodeMode
    {
        get => _nodeMode;
        init
        {
            _nodeMode = value;
            _isCoordinator = value == ClusterMachineRole.Server;
        }
    }

    [JsonPropertyName("contributeHostHardware")] public bool ContributeHostHardware { get; init; } = true;

    [JsonPropertyName("networkLinkMode")]
    public ClusterNetworkLinkMode NetworkLinkMode
    {
        get => _networkLinkMode;
        init
        {
            _networkLinkMode = value;
            _transportMode = value.ToTransportMode(_transportMode);
        }
    }

    [JsonPropertyName("transportMode")]
    public ClusterTransportMode TransportMode
    {
        get => _transportMode;
        init
        {
            _transportMode = value;
            _networkLinkMode = value.ToNetworkLinkMode();
        }
    }

    [JsonPropertyName("training")] public ClusterTrainingConfigDto Training { get; init; } = ClusterTrainingConfigDto.Default;
    [JsonPropertyName("preferredNicName")] public string? PreferredNicName { get; init; }
    [JsonPropertyName("fastestDrivePolicy")] public FastestDrivePolicyDto FastestDrivePolicy { get; init; } = FastestDrivePolicyDto.AutoPolicy;
    [JsonPropertyName("autoRoleAssignment")] public bool AutoRoleAssignment { get; init; } = true;
    [JsonPropertyName("autoHaldaPlacement")] public bool AutoHaldaPlacement { get; init; } = true;
    [JsonPropertyName("autoSpeculativeNetcode")] public bool AutoSpeculativeNetcode { get; init; } = true;
    [JsonPropertyName("autoBinaryRelay")] public bool AutoBinaryRelay { get; init; } = true;
    [JsonPropertyName("allowWifiBackboneOverride")] public bool AllowWifiBackboneOverride { get; init; } = false;
    [JsonPropertyName("manualKOverride")] public int? ManualKOverride { get; init; }
    [JsonPropertyName("coordinatorPort")] public int CoordinatorPort { get; init; } = DefaultCoordinatorPort;
    [JsonPropertyName("rpcGuardPort")] public int RpcGuardPort { get; init; } = DefaultRpcGuardPort;
    [JsonPropertyName("rpcBackendPort")] public int RpcBackendPort { get; init; } = DefaultRpcBackendPort;
    [JsonPropertyName("helperDraftPort")] public int HelperDraftPort { get; init; } = DefaultHelperDraftPort;
    [JsonPropertyName("verifydPort")] public int VerifydPort { get; init; } = DefaultVerifydPort;
    [JsonPropertyName("modelCacheCapGb")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? ModelCacheCapGb { get; init; }
    [JsonPropertyName("leaseTtlSec")]
    public int LeaseTtlSec
    {
        get => _leaseTtlSec;
        init => _leaseTtlSec = ClampLeaseTtlSec(value);
    }
    [JsonPropertyName("leaseTtlMs")] public long LeaseTtlMs { get; init; } = DefaultLeaseTtlMs;
    [JsonPropertyName("forcePipelinePool")] public bool ForcePipelinePool { get; init; }
    [JsonPropertyName("draftModelTag")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DraftModelTag { get; init; }
    [JsonPropertyName("draftModelPath")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DraftModelPath { get; init; }
    [JsonPropertyName("peerOverrides")] public List<ClusterPeerOverrideDto> PeerOverrides { get; init; } = new();
    [JsonPropertyName("manualPeerIps")] public List<string> ManualPeerIps { get; init; } = new();

    // Auto-first convenience accessors (non-serialized aliases for WPF bindings & tests)
    [JsonIgnore] public bool FastestDriveAuto => FastestDrivePolicy?.IsAuto ?? true;
    [JsonIgnore] public bool RoleAssignmentAuto => AutoRoleAssignment;
    [JsonIgnore] public bool HaldaAuto => AutoHaldaPlacement;
    [JsonIgnore] public bool NetcodeAuto => AutoSpeculativeNetcode;
    [JsonIgnore] public bool BinaryRelayAuto => AutoBinaryRelay;

    /// <summary>
    /// Returns true when this node is configured as the Main Cluster Server coordinator
    /// (as opposed to a Cluster Consumer Host workstation).
    /// </summary>
    public bool EffectiveIsServer() => NodeMode == ClusterMachineRole.Server && IsCoordinator;

    public static ClusterConfigDto Default { get; } = new();
}

/// <summary>
/// Cluster control-plane status snapshot mirroring Rust <c>ClusterStatusSnapshot</c>
/// (supports camelCase &amp; snake_case mixed-link telemetry fields).
/// </summary>
public sealed record ClusterStatusSnapshot
{
    private string? _parallelismMode;
    private string? _syncCoupling;
    private bool? _asyncReplica;
    private int? _leaseTtlSec;
    private int? _lastStalenessTau;
    private double? _deltaCompressionRatio;
    private int? _asyncAcceptedCount;
    private int? _asyncRejectedStaleCount;
    private int? _asyncRejectedCosineCount;
    private int? _asyncPendingCount;
    private double? _baselineStackSps;
    private double? _currentStackSps;
    private double? _monotonicSpeedupPct;
    private string? _autoReroutedReason;
    private List<BoundEndpointDto>? _boundCoordinatorEndpoints;
    private bool? _containerEngineAvailable;
    private string? _runtimeMode;
    private string? _localHardwareBackend;
    private string? _clusterError;
    private string? _degradedSoloReason;

    [JsonPropertyName("active")] public bool Active { get; init; }
    [JsonPropertyName("daemonOnline")] public bool DaemonOnline { get; init; }
    [JsonPropertyName("clusterEpoch")] public long ClusterEpoch { get; init; }
    [JsonPropertyName("isCoordinator")] public bool IsCoordinator { get; init; } = true;
    [JsonPropertyName("transportMode")] public ClusterTransportMode TransportMode { get; init; } = ClusterTransportMode.Auto;
    [JsonPropertyName("activeNicName")] public string ActiveNicName { get; init; } = "";
    [JsonPropertyName("activeNicIp")] public string ActiveNicIp { get; init; } = "";
    [JsonPropertyName("activeLinkSpeedMbps")] public long ActiveLinkSpeedMbps { get; init; }
    [JsonPropertyName("peers")] public List<ClusterPeerDto> Peers { get; init; } = new();
    [JsonPropertyName("contributingNodes")] public List<ContributingGpuNodeDto> ContributingNodes { get; init; } = new();
    [JsonPropertyName("configuredPendingNodes")] public List<ContributingGpuNodeDto> ConfiguredPendingNodes { get; init; } = new();
    [JsonPropertyName("combinedVramMb")] public long CombinedVramMb { get; init; }
    [JsonPropertyName("leases")] public List<ClusterLeaseRecordDto> Leases { get; init; } = new();
    [JsonPropertyName("inferencePoolMode")] public ClusterInferencePoolMode InferencePoolMode { get; init; } = ClusterInferencePoolMode.Solo;
    [JsonPropertyName("forcePipelinePool")] public bool ForcePipelinePool { get; init; }
    [JsonPropertyName("orchestratorPhase")] public string OrchestratorPhase { get; init; } = "solo";
    [JsonPropertyName("deviceOrder")] public List<string> DeviceOrder { get; init; } = new();
    [JsonPropertyName("tensorSplit")] public List<double> TensorSplit { get; init; } = new();
    [JsonPropertyName("pipelineStages")] public List<PipelineInferenceStageDto> PipelineStages { get; init; } = new();
    [JsonPropertyName("nodeActivities")] public List<NodeActivitySummaryDto> NodeActivities { get; init; } = new();
    [JsonPropertyName("measuredTokPerSec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? MeasuredTokPerSec { get; init; }
    [JsonPropertyName("speculativeAcceptRate"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? SpeculativeAcceptRate { get; init; }
    [JsonPropertyName("clusterErrors"), JsonConverter(typeof(FlexibleClusterErrorsConverter))] public List<string> ClusterErrors { get; init; } = new();
    [JsonPropertyName("localWorkerPhase")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? LocalWorkerPhase { get; init; }
    [JsonPropertyName("localWorkerError")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? LocalWorkerError { get; init; }
    [JsonPropertyName("localWorkerThroughput")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? LocalWorkerThroughput { get; init; }
    [JsonPropertyName("connectionState")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ConnectionState { get; init; }
    [JsonPropertyName("connectionErrorKind")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ConnectionErrorKind { get; init; }
    [JsonPropertyName("lastHeartbeatAckUtc")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? LastHeartbeatAckUtc { get; init; }
    [JsonPropertyName("activeCoordinatorUrl")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ActiveCoordinatorUrl { get; init; }
    [JsonPropertyName("knownCoordinatorEndpoints")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<string>? KnownCoordinatorEndpoints { get; init; }
    [JsonPropertyName("consecutiveHeartbeatFailures")]
    public int ConsecutiveHeartbeatFailures { get; init; }
    [JsonPropertyName("lastSelfHealAction")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? LastSelfHealAction { get; init; }
    [JsonPropertyName("localDrives")] public List<StorageDriveProfileDto> LocalDrives { get; init; } = new();
    [JsonPropertyName("driveSelection")] public DriveSelectionResultDto? DriveSelection { get; init; }
    [JsonPropertyName("activePlan")] public PlacementPlanDto? ActivePlan { get; init; }
    [JsonPropertyName("telemetry")] public NetcodeTelemetryDto? Telemetry { get; init; }
    [JsonPropertyName("training"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public ClusterTrainingStatusSnapshot? Training { get; init; }
    [JsonPropertyName("warnings")] public List<string> Warnings { get; init; } = new();
    [JsonPropertyName("message")] public string Message { get; init; } = "";

    [JsonPropertyName("parallelismMode"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ParallelismMode { get => _parallelismMode; init => _parallelismMode = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("parallelism_mode"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ParallelismModeSnake { get => null; init { if (value != null && _parallelismMode == null) _parallelismMode = value; } }

    [JsonPropertyName("syncCoupling"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? SyncCoupling { get => _syncCoupling; init => _syncCoupling = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("sync_coupling"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? SyncCouplingSnake { get => null; init { if (value != null && _syncCoupling == null) _syncCoupling = value; } }

    [JsonPropertyName("asyncReplica"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? AsyncReplica { get => _asyncReplica; init => _asyncReplica = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_replica"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? AsyncReplicaSnake { get => null; init { if (value.HasValue && !_asyncReplica.HasValue) _asyncReplica = value; } }

    [JsonPropertyName("leaseTtlSec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LeaseTtlSec { get => _leaseTtlSec; init => _leaseTtlSec = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("lease_ttl_sec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LeaseTtlSecSnake { get => null; init { if (value.HasValue && !_leaseTtlSec.HasValue) _leaseTtlSec = value; } }

    [JsonPropertyName("lastStalenessTau"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LastStalenessTau { get => _lastStalenessTau; init => _lastStalenessTau = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("last_staleness_tau"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LastStalenessTauSnake { get => null; init { if (value.HasValue && !_lastStalenessTau.HasValue) _lastStalenessTau = value; } }

    [JsonPropertyName("deltaCompressionRatio"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? DeltaCompressionRatio { get => _deltaCompressionRatio; init => _deltaCompressionRatio = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("delta_compression_ratio"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? DeltaCompressionRatioSnake { get => null; init { if (value.HasValue && !_deltaCompressionRatio.HasValue) _deltaCompressionRatio = value; } }

    [JsonPropertyName("asyncAcceptedCount"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncAcceptedCount { get => _asyncAcceptedCount; init => _asyncAcceptedCount = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_accepted_count"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncAcceptedCountSnake { get => null; init { if (value.HasValue && !_asyncAcceptedCount.HasValue) _asyncAcceptedCount = value; } }

    [JsonPropertyName("asyncRejectedStaleCount"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncRejectedStaleCount { get => _asyncRejectedStaleCount; init => _asyncRejectedStaleCount = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_rejected_stale_count"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncRejectedStaleCountSnake { get => null; init { if (value.HasValue && !_asyncRejectedStaleCount.HasValue) _asyncRejectedStaleCount = value; } }

    [JsonPropertyName("asyncRejectedCosineCount"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncRejectedCosineCount { get => _asyncRejectedCosineCount; init => _asyncRejectedCosineCount = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_rejected_cosine_count"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncRejectedCosineCountSnake { get => null; init { if (value.HasValue && !_asyncRejectedCosineCount.HasValue) _asyncRejectedCosineCount = value; } }

    [JsonPropertyName("asyncPendingCount"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncPendingCount { get => _asyncPendingCount; init => _asyncPendingCount = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_pending_count"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncPendingCountSnake { get => null; init { if (value.HasValue && !_asyncPendingCount.HasValue) _asyncPendingCount = value; } }

    [JsonPropertyName("baselineStackSps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? BaselineStackSps { get => _baselineStackSps; init => _baselineStackSps = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("baseline_stack_sps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? BaselineStackSpsSnake { get => null; init { if (value.HasValue && !_baselineStackSps.HasValue) _baselineStackSps = value; } }

    [JsonPropertyName("currentStackSps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? CurrentStackSps { get => _currentStackSps; init => _currentStackSps = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("current_stack_sps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? CurrentStackSpsSnake { get => null; init { if (value.HasValue && !_currentStackSps.HasValue) _currentStackSps = value; } }

    [JsonPropertyName("monotonicSpeedupPct"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? MonotonicSpeedupPct { get => _monotonicSpeedupPct; init => _monotonicSpeedupPct = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("monotonic_speedup_pct"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? MonotonicSpeedupPctSnake { get => null; init { if (value.HasValue && !_monotonicSpeedupPct.HasValue) _monotonicSpeedupPct = value; } }

    [JsonPropertyName("autoReroutedReason"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? AutoReroutedReason { get => _autoReroutedReason; init => _autoReroutedReason = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("auto_rerouted_reason"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? AutoReroutedReasonSnake { get => null; init { if (value != null && _autoReroutedReason == null) _autoReroutedReason = value; } }

    [JsonPropertyName("boundCoordinatorEndpoints"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<BoundEndpointDto>? BoundCoordinatorEndpoints { get => _boundCoordinatorEndpoints; init => _boundCoordinatorEndpoints = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("bound_coordinator_endpoints"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<BoundEndpointDto>? BoundCoordinatorEndpointsSnake { get => null; init { if (value != null && _boundCoordinatorEndpoints == null) _boundCoordinatorEndpoints = value; } }

    [JsonPropertyName("containerEngineAvailable"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? ContainerEngineAvailable { get => _containerEngineAvailable; init => _containerEngineAvailable = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("container_engine_available"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? ContainerEngineAvailableSnake { get => null; init { if (value.HasValue && !_containerEngineAvailable.HasValue) _containerEngineAvailable = value; } }

    [JsonPropertyName("runtimeMode"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? RuntimeMode { get => _runtimeMode; init => _runtimeMode = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("runtime_mode"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? RuntimeModeSnake { get => null; init { if (value != null && _runtimeMode == null) _runtimeMode = value; } }

    [JsonPropertyName("localHardwareBackend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? LocalHardwareBackend { get => _localHardwareBackend; init => _localHardwareBackend = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("local_hardware_backend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? LocalHardwareBackendSnake { get => null; init { if (value != null && _localHardwareBackend == null) _localHardwareBackend = value; } }

    [JsonPropertyName("clusterError"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ClusterError { get => _clusterError; init => _clusterError = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("cluster_error"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ClusterErrorSnake { get => null; init { if (value != null && _clusterError == null) _clusterError = value; } }

    [JsonPropertyName("degradedSoloReason"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DegradedSoloReason { get => _degradedSoloReason; init => _degradedSoloReason = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("degraded_solo_reason"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DegradedSoloReasonSnake { get => null; init { if (value != null && _degradedSoloReason == null) _degradedSoloReason = value; } }
}

public sealed record ClusterRoleUpdateRequest(
    [property: JsonPropertyName("nodeId")] string NodeId,
    [property: JsonPropertyName("lanIp")] string LanIp,
    [property: JsonPropertyName("preferredRole")] string PreferredRole,
    [property: JsonPropertyName("manualWifiOverride")] bool ManualWifiOverride
);

public sealed record ClusterActionResponse
{
    [JsonPropertyName("ok")] public bool Ok { get; init; }
    [JsonPropertyName("message")] public string Message { get; init; } = "";
    [JsonPropertyName("status")] public ClusterStatusSnapshot? Status { get; init; }
    [JsonPropertyName("plan")] public PlacementPlanDto? Plan { get; init; }
}

public sealed record ClusterTrainParticipantDto
{
    private string? _deviceBackend;
    private string? _activeLinkClass;
    private double? _rttMs;
    private double? _goodputMbps;
    private double? _utilizationPct;
    private long? _memUsedMb;
    private long? _memTotalMb;
    private double? _tempC;
    private int? _stageIndex;
    private string? _layerRange;

    [JsonPropertyName("nodeId")] public string NodeId { get; init; } = "";
    [JsonPropertyName("hostName")] public string HostName { get; init; } = "";
    [JsonPropertyName("lanIp")] public string LanIp { get; init; } = "";
    [JsonPropertyName("nodeMode")] public string NodeMode { get; init; } = "server";
    [JsonPropertyName("contributeHostHardware")] public bool ContributeHostHardware { get; init; } = true;
    [JsonPropertyName("isDedicatedNode")] public bool IsDedicatedNode { get; init; }
    [JsonPropertyName("linkClass")] public ClusterLinkClass LinkClass { get; init; } = ClusterLinkClass.Unknown;
    [JsonPropertyName("gpuName")] public string GpuName { get; init; } = "";
    [JsonPropertyName("gpuCount")] public int GpuCount { get; init; } = 1;
    [JsonPropertyName("vramTotalMb")] public long VramTotalMb { get; init; }
    [JsonPropertyName("estFp16Tflops")] public double EstFp16Tflops { get; init; }
    [JsonPropertyName("shardPercent")] public double ShardPercent { get; init; }
    [JsonPropertyName("shardIndex")] public int ShardIndex { get; init; }
    [JsonPropertyName("included")] public bool Included { get; init; } = true;
    [JsonPropertyName("excludedReason")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ExcludedReason { get; init; }
    [JsonPropertyName("lastCompletedRound")] public int LastCompletedRound { get; init; }
    [JsonPropertyName("status")] public string Status { get; init; } = "ready";

    [JsonPropertyName("deviceBackend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DeviceBackend { get => _deviceBackend; init => _deviceBackend = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("device_backend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DeviceBackendSnake { get => null; init { if (value != null && _deviceBackend == null) _deviceBackend = value; } }

    [JsonPropertyName("activeLinkClass"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ActiveLinkClass { get => _activeLinkClass; init => _activeLinkClass = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("active_link_class"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ActiveLinkClassSnake { get => null; init { if (value != null && _activeLinkClass == null) _activeLinkClass = value; } }

    [JsonPropertyName("rttMs"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? RttMs { get => _rttMs; init => _rttMs = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("rtt_ms"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? RttMsSnake { get => null; init { if (value.HasValue && !_rttMs.HasValue) _rttMs = value; } }

    [JsonPropertyName("goodputMbps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? GoodputMbps { get => _goodputMbps; init => _goodputMbps = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("goodput_mbps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? GoodputMbpsSnake { get => null; init { if (value.HasValue && !_goodputMbps.HasValue) _goodputMbps = value; } }

    [JsonPropertyName("utilizationPct"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? UtilizationPct { get => _utilizationPct; init => _utilizationPct = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("utilization_pct"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? UtilizationPctSnake { get => null; init { if (value.HasValue && !_utilizationPct.HasValue) _utilizationPct = value; } }

    [JsonPropertyName("memUsedMb"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? MemUsedMb { get => _memUsedMb; init => _memUsedMb = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("mem_used_mb"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? MemUsedMbSnake { get => null; init { if (value.HasValue && !_memUsedMb.HasValue) _memUsedMb = value; } }

    [JsonPropertyName("memTotalMb"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? MemTotalMb { get => _memTotalMb; init => _memTotalMb = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("mem_total_mb"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? MemTotalMbSnake { get => null; init { if (value.HasValue && !_memTotalMb.HasValue) _memTotalMb = value; } }

    [JsonPropertyName("tempC"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? TempC { get => _tempC; init => _tempC = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("temp_c"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? TempCSnake { get => null; init { if (value.HasValue && !_tempC.HasValue) _tempC = value; } }

    [JsonPropertyName("stageIndex"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? StageIndex { get => _stageIndex; init => _stageIndex = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("stage_index"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? StageIndexSnake { get => null; init { if (value.HasValue && !_stageIndex.HasValue) _stageIndex = value; } }

    [JsonPropertyName("layerRange"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? LayerRange { get => _layerRange; init => _layerRange = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("layer_range"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? LayerRangeSnake { get => null; init { if (value != null && _layerRange == null) _layerRange = value; } }

    // Convenience non-serialized aliases for WPF bindings & tests
    [JsonIgnore] public double ShardWeight => Math.Round(ShardPercent / 100.0, 4);
    [JsonIgnore] public double ShardPct => ShardPercent;
    [JsonIgnore] public string? ExcludeReason => ExcludedReason;
}

public sealed record ClusterTrainingStatusSnapshot
{
    private string? _parallelismMode;
    private string? _syncCoupling;
    private bool? _asyncReplica;
    private int? _leaseTtlSec;
    private int? _lastStalenessTau;
    private double? _deltaCompressionRatio;
    private int? _asyncAcceptedCount;
    private int? _asyncRejectedStaleCount;
    private int? _asyncRejectedCosineCount;
    private int? _asyncPendingCount;
    private double? _baselineStackSps;
    private double? _currentStackSps;
    private double? _monotonicSpeedupPct;
    private string? _autoReroutedReason;
    private List<BoundEndpointDto>? _boundCoordinatorEndpoints;
    private string? _runId;
    private string? _state;
    private bool? _containerEngine;
    private string? _trainerBackend;
    private string? _hardwareBackend;
    private string? _runtimeMode;
    private string? _activeLinkClass;
    private double? _rttMs;
    private double? _goodputMbps;
    private string? _telemetryUrl;
    private string? _clusterError;
    private string? _degradedSoloReason;
    private StrataTrainingTelemetryDto? _strataTraining;
    private string? _exportedGgufLoraPath;
    private int? _step;
    private int? _totalSteps;
    private double? _loss;
    private double? _evalLoss;
    private double? _gradNorm;
    private double? _tokensPerSec;
    private List<ClusterTrainingDeviceTelemetryDto>? _devices;
    private bool? _continuousEnabled;
    private int? _round;
    private int? _completedRounds;
    private string? _loopHealth;
    private string? _pauseReason;
    private double? _bestEvalLoss;
    private string? _bestAdapterVersion;
    private int? _rollbackCount;
    private int? _consecutiveFailures;
    private int? _consecutiveRejections;
    private int? _restartCount;

    [JsonPropertyName("active")] public bool Active { get; init; }
    [JsonPropertyName("baseModel")] public string BaseModel { get; init; } = "";
    [JsonPropertyName("method")] public string Method { get; init; } = "sft";
    [JsonPropertyName("syncStrategy")] public ClusterTrainSyncStrategy SyncStrategy { get; init; } = ClusterTrainSyncStrategy.DiLoCo;
    [JsonPropertyName("currentRound")] public int CurrentRound { get; init; }
    [JsonPropertyName("totalRounds")] public int TotalRounds { get; init; }
    [JsonPropertyName("syncEverySteps")] public int SyncEverySteps { get; init; } = 8;
    [JsonPropertyName("participants")] public List<ClusterTrainParticipantDto> Participants { get; init; } = new();
    [JsonPropertyName("combinedVramMb")] public long CombinedVramMb { get; init; }
    [JsonPropertyName("mergedAdapterPath")] public string? MergedAdapterPath { get; init; }
    [JsonPropertyName("lastError")] public string? LastError { get; init; }
    [JsonPropertyName("updatedUtc")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? UpdatedUtc { get; init; }

    [JsonPropertyName("parallelismMode"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ParallelismMode { get => _parallelismMode; init => _parallelismMode = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("parallelism_mode"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ParallelismModeSnake { get => null; init { if (value != null && _parallelismMode == null) _parallelismMode = value; } }

    [JsonPropertyName("syncCoupling"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? SyncCoupling { get => _syncCoupling; init => _syncCoupling = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("sync_coupling"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? SyncCouplingSnake { get => null; init { if (value != null && _syncCoupling == null) _syncCoupling = value; } }

    [JsonPropertyName("asyncReplica"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? AsyncReplica { get => _asyncReplica; init => _asyncReplica = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_replica"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? AsyncReplicaSnake { get => null; init { if (value.HasValue && !_asyncReplica.HasValue) _asyncReplica = value; } }

    [JsonPropertyName("leaseTtlSec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LeaseTtlSec { get => _leaseTtlSec; init => _leaseTtlSec = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("lease_ttl_sec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LeaseTtlSecSnake { get => null; init { if (value.HasValue && !_leaseTtlSec.HasValue) _leaseTtlSec = value; } }

    [JsonPropertyName("lastStalenessTau"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LastStalenessTau { get => _lastStalenessTau; init => _lastStalenessTau = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("last_staleness_tau"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LastStalenessTauSnake { get => null; init { if (value.HasValue && !_lastStalenessTau.HasValue) _lastStalenessTau = value; } }

    [JsonPropertyName("deltaCompressionRatio"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? DeltaCompressionRatio { get => _deltaCompressionRatio; init => _deltaCompressionRatio = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("delta_compression_ratio"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? DeltaCompressionRatioSnake { get => null; init { if (value.HasValue && !_deltaCompressionRatio.HasValue) _deltaCompressionRatio = value; } }

    [JsonPropertyName("asyncAcceptedCount"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncAcceptedCount { get => _asyncAcceptedCount; init => _asyncAcceptedCount = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_accepted_count"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncAcceptedCountSnake { get => null; init { if (value.HasValue && !_asyncAcceptedCount.HasValue) _asyncAcceptedCount = value; } }

    [JsonPropertyName("asyncRejectedStaleCount"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncRejectedStaleCount { get => _asyncRejectedStaleCount; init => _asyncRejectedStaleCount = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_rejected_stale_count"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncRejectedStaleCountSnake { get => null; init { if (value.HasValue && !_asyncRejectedStaleCount.HasValue) _asyncRejectedStaleCount = value; } }

    [JsonPropertyName("asyncRejectedCosineCount"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncRejectedCosineCount { get => _asyncRejectedCosineCount; init => _asyncRejectedCosineCount = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_rejected_cosine_count"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncRejectedCosineCountSnake { get => null; init { if (value.HasValue && !_asyncRejectedCosineCount.HasValue) _asyncRejectedCosineCount = value; } }

    [JsonPropertyName("asyncPendingCount"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncPendingCount { get => _asyncPendingCount; init => _asyncPendingCount = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_pending_count"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? AsyncPendingCountSnake { get => null; init { if (value.HasValue && !_asyncPendingCount.HasValue) _asyncPendingCount = value; } }

    [JsonPropertyName("baselineStackSps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? BaselineStackSps { get => _baselineStackSps; init => _baselineStackSps = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("baseline_stack_sps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? BaselineStackSpsSnake { get => null; init { if (value.HasValue && !_baselineStackSps.HasValue) _baselineStackSps = value; } }

    [JsonPropertyName("currentStackSps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? CurrentStackSps { get => _currentStackSps; init => _currentStackSps = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("current_stack_sps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? CurrentStackSpsSnake { get => null; init { if (value.HasValue && !_currentStackSps.HasValue) _currentStackSps = value; } }

    [JsonPropertyName("monotonicSpeedupPct"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? MonotonicSpeedupPct { get => _monotonicSpeedupPct; init => _monotonicSpeedupPct = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("monotonic_speedup_pct"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? MonotonicSpeedupPctSnake { get => null; init { if (value.HasValue && !_monotonicSpeedupPct.HasValue) _monotonicSpeedupPct = value; } }

    [JsonPropertyName("autoReroutedReason"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? AutoReroutedReason { get => _autoReroutedReason; init => _autoReroutedReason = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("auto_rerouted_reason"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? AutoReroutedReasonSnake { get => null; init { if (value != null && _autoReroutedReason == null) _autoReroutedReason = value; } }

    [JsonPropertyName("boundCoordinatorEndpoints"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<BoundEndpointDto>? BoundCoordinatorEndpoints { get => _boundCoordinatorEndpoints; init => _boundCoordinatorEndpoints = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("bound_coordinator_endpoints"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<BoundEndpointDto>? BoundCoordinatorEndpointsSnake { get => null; init { if (value != null && _boundCoordinatorEndpoints == null) _boundCoordinatorEndpoints = value; } }

    [JsonPropertyName("runId"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? RunId { get => _runId; init => _runId = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("run_id"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? RunIdSnake { get => null; init { if (value != null && _runId == null) _runId = value; } }

    [JsonPropertyName("state"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? State { get => _state; init => _state = value; }

    [JsonPropertyName("containerEngine"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? ContainerEngine { get => _containerEngine; init => _containerEngine = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("container_engine"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? ContainerEngineSnake { get => null; init { if (value.HasValue && !_containerEngine.HasValue) _containerEngine = value; } }

    [JsonPropertyName("trainerBackend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? TrainerBackend { get => _trainerBackend; init => _trainerBackend = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("trainer_backend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? TrainerBackendSnake { get => null; init { if (value != null && _trainerBackend == null) _trainerBackend = value; } }

    [JsonPropertyName("hardwareBackend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? HardwareBackend { get => _hardwareBackend; init => _hardwareBackend = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("hardware_backend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? HardwareBackendSnake { get => null; init { if (value != null && _hardwareBackend == null) _hardwareBackend = value; } }

    [JsonPropertyName("runtimeMode"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? RuntimeMode { get => _runtimeMode; init => _runtimeMode = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("runtime_mode"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? RuntimeModeSnake { get => null; init { if (value != null && _runtimeMode == null) _runtimeMode = value; } }

    [JsonPropertyName("activeLinkClass"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ActiveLinkClass { get => _activeLinkClass; init => _activeLinkClass = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("active_link_class"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ActiveLinkClassSnake { get => null; init { if (value != null && _activeLinkClass == null) _activeLinkClass = value; } }

    [JsonPropertyName("rttMs"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? RttMs { get => _rttMs; init => _rttMs = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("rtt_ms"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? RttMsSnake { get => null; init { if (value.HasValue && !_rttMs.HasValue) _rttMs = value; } }

    [JsonPropertyName("goodputMbps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? GoodputMbps { get => _goodputMbps; init => _goodputMbps = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("goodput_mbps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? GoodputMbpsSnake { get => null; init { if (value.HasValue && !_goodputMbps.HasValue) _goodputMbps = value; } }

    [JsonPropertyName("telemetryUrl"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? TelemetryUrl { get => _telemetryUrl; init => _telemetryUrl = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("telemetry_url"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? TelemetryUrlSnake { get => null; init { if (value != null && _telemetryUrl == null) _telemetryUrl = value; } }

    [JsonPropertyName("clusterError"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ClusterError { get => _clusterError; init => _clusterError = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("cluster_error"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ClusterErrorSnake { get => null; init { if (value != null && _clusterError == null) _clusterError = value; } }

    [JsonPropertyName("degradedSoloReason"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DegradedSoloReason { get => _degradedSoloReason; init => _degradedSoloReason = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("degraded_solo_reason"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DegradedSoloReasonSnake { get => null; init { if (value != null && _degradedSoloReason == null) _degradedSoloReason = value; } }

    [JsonPropertyName("step"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? Step { get => _step; init => _step = value; }

    [JsonPropertyName("totalSteps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? TotalSteps { get => _totalSteps; init => _totalSteps = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("total_steps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? TotalStepsSnake { get => null; init { if (value.HasValue && !_totalSteps.HasValue) _totalSteps = value; } }

    [JsonPropertyName("loss"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? Loss { get => _loss; init => _loss = value; }

    [JsonPropertyName("evalLoss"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? EvalLoss { get => _evalLoss; init => _evalLoss = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("eval_loss"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? EvalLossSnake { get => null; init { if (value.HasValue && !_evalLoss.HasValue) _evalLoss = value; } }

    [JsonPropertyName("gradNorm"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? GradNorm { get => _gradNorm; init => _gradNorm = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("grad_norm"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? GradNormSnake { get => null; init { if (value.HasValue && !_gradNorm.HasValue) _gradNorm = value; } }

    [JsonPropertyName("tokensPerSec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? TokensPerSec { get => _tokensPerSec; init => _tokensPerSec = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("tokens_per_sec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? TokensPerSecSnake { get => null; init { if (value.HasValue && !_tokensPerSec.HasValue) _tokensPerSec = value; } }

    [JsonPropertyName("devices"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<ClusterTrainingDeviceTelemetryDto>? Devices { get => _devices; init => _devices = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("nodes"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<ClusterTrainingDeviceTelemetryDto>? NodesAlias { get => null; init { if (value is { Count: > 0 } && (_devices == null || _devices.Count == 0)) _devices = value; } }

    [JsonPropertyName("continuousEnabled"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? ContinuousEnabled { get => _continuousEnabled; init => _continuousEnabled = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("continuous_enabled"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? ContinuousEnabledSnake { get => null; init { if (value.HasValue && !_continuousEnabled.HasValue) _continuousEnabled = value; } }

    [JsonPropertyName("round"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? Round { get => _round; init => _round = value; }

    [JsonPropertyName("completedRounds"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? CompletedRounds { get => _completedRounds; init => _completedRounds = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("completed_rounds"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? CompletedRoundsSnake { get => null; init { if (value.HasValue && !_completedRounds.HasValue) _completedRounds = value; } }

    [JsonPropertyName("loopHealth"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? LoopHealth { get => _loopHealth; init => _loopHealth = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("loop_health"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? LoopHealthSnake { get => null; init { if (value != null && _loopHealth == null) _loopHealth = value; } }

    [JsonPropertyName("pauseReason"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? PauseReason { get => _pauseReason; init => _pauseReason = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("pause_reason"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? PauseReasonSnake { get => null; init { if (value != null && _pauseReason == null) _pauseReason = value; } }

    [JsonPropertyName("bestEvalLoss"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? BestEvalLoss { get => _bestEvalLoss; init => _bestEvalLoss = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("best_eval_loss"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? BestEvalLossSnake { get => null; init { if (value.HasValue && !_bestEvalLoss.HasValue) _bestEvalLoss = value; } }

    [JsonPropertyName("bestAdapterVersion"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? BestAdapterVersion { get => _bestAdapterVersion; init => _bestAdapterVersion = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("best_adapter_version"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? BestAdapterVersionSnake { get => null; init { if (value != null && _bestAdapterVersion == null) _bestAdapterVersion = value; } }

    [JsonPropertyName("rollbackCount"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? RollbackCount { get => _rollbackCount; init => _rollbackCount = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("rollback_count"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? RollbackCountSnake { get => null; init { if (value.HasValue && !_rollbackCount.HasValue) _rollbackCount = value; } }

    [JsonPropertyName("consecutiveFailures"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? ConsecutiveFailures { get => _consecutiveFailures; init => _consecutiveFailures = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("consecutive_failures"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? ConsecutiveFailuresSnake { get => null; init { if (value.HasValue && !_consecutiveFailures.HasValue) _consecutiveFailures = value; } }

    [JsonPropertyName("consecutiveRejections"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? ConsecutiveRejections { get => _consecutiveRejections; init => _consecutiveRejections = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("consecutive_rejections"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? ConsecutiveRejectionsSnake { get => null; init { if (value.HasValue && !_consecutiveRejections.HasValue) _consecutiveRejections = value; } }

    [JsonPropertyName("restartCount"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? RestartCount { get => _restartCount; init => _restartCount = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("restart_count"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? RestartCountSnake { get => null; init { if (value.HasValue && !_restartCount.HasValue) _restartCount = value; } }

    [JsonPropertyName("strataTraining"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public StrataTrainingTelemetryDto? StrataTraining { get => _strataTraining; init => _strataTraining = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("strata_training"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public StrataTrainingTelemetryDto? StrataTrainingSnake { get => null; init { if (value != null && _strataTraining == null) _strataTraining = value; } }

    [JsonPropertyName("exportedGgufLoraPath"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ExportedGgufLoraPath { get => _exportedGgufLoraPath; init => _exportedGgufLoraPath = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("exported_gguf_lora_path"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ExportedGgufLoraPathSnake { get => null; init { if (value != null && _exportedGgufLoraPath == null) _exportedGgufLoraPath = value; } }
}

public sealed record ClusterTrainingPlanRequest
{
    [JsonPropertyName("baseModel"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? BaseModel { get; init; }
    [JsonPropertyName("method"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? Method { get; init; }
    [JsonPropertyName("syncStrategy"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public ClusterTrainSyncStrategy? SyncStrategy { get; init; }
    [JsonPropertyName("parallelismMode"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? ParallelismMode { get; init; }
    [JsonPropertyName("containerEngine"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public bool? ContainerEngine { get; init; }
    [JsonPropertyName("trainerBackend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? TrainerBackend { get; init; }
    [JsonPropertyName("requireCluster"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public bool? RequireCluster { get; init; }
    [JsonPropertyName("freshSession"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public bool? FreshSession { get; init; }
    [JsonPropertyName("allowDegraded"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public bool? AllowDegraded { get; init; }
    [JsonPropertyName("syncEverySteps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public int? SyncEverySteps { get; init; }
    [JsonPropertyName("totalRounds"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public int? TotalRounds { get; init; }
    [JsonPropertyName("includeContributingHost"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public bool? IncludeContributingHost { get; init; }
    [JsonPropertyName("continuous"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public bool? Continuous { get; init; }
    [JsonPropertyName("stepsPerRound"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public int? StepsPerRound { get; init; }
    [JsonPropertyName("maxRounds"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public int? MaxRounds { get; init; }
    [JsonPropertyName("maxConsecutiveRestarts"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public int? MaxConsecutiveRestarts { get; init; }
    [JsonPropertyName("restartBackoffBaseMs"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public long? RestartBackoffBaseMs { get; init; }
    [JsonPropertyName("restartBackoffMaxMs"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public long? RestartBackoffMaxMs { get; init; }
    [JsonPropertyName("rollbackEvalTolerance"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public double? RollbackEvalTolerance { get; init; }
    [JsonPropertyName("datasetPath"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? DatasetPath { get; init; }
    [JsonPropertyName("outputDir"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? OutputDir { get; init; }
    [JsonPropertyName("rewardPlugin"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? RewardPlugin { get; init; }
}

public sealed record ClusterTrainingPlanResponse
{
    [JsonPropertyName("planId")] public string PlanId { get; init; } = "";
    [JsonPropertyName("baseModel")] public string BaseModel { get; init; } = "";
    [JsonPropertyName("method")] public string Method { get; init; } = "sft";
    [JsonPropertyName("syncStrategy")] public ClusterTrainSyncStrategy SyncStrategy { get; init; } = ClusterTrainSyncStrategy.DiLoCo;
    [JsonPropertyName("syncEverySteps")] public int SyncEverySteps { get; init; } = 8;
    [JsonPropertyName("totalRounds")] public int TotalRounds { get; init; }
    [JsonPropertyName("outerLr")] public double OuterLr { get; init; } = 0.7;
    [JsonPropertyName("outerMomentum")] public double OuterMomentum { get; init; } = 0.9;
    [JsonPropertyName("networkLinkMode")] public ClusterNetworkLinkMode NetworkLinkMode { get; init; } = ClusterNetworkLinkMode.Lan;
    [JsonPropertyName("activeGpuCount")] public int ActiveGpuCount { get; init; }
    [JsonPropertyName("combinedVramMb")] public long CombinedVramMb { get; init; }
    [JsonPropertyName("participants")] public List<ClusterTrainParticipantDto> Participants { get; init; } = new();
    [JsonPropertyName("excludedNodes")] public List<ClusterTrainParticipantDto> ExcludedNodes { get; init; } = new();
    [JsonPropertyName("advisories")] public List<string> Advisories { get; init; } = new();
    [JsonPropertyName("containerEngine"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public bool? ContainerEngine { get; init; }
    [JsonPropertyName("trainerBackend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? TrainerBackend { get; init; }
    [JsonPropertyName("parallelismMode"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? ParallelismMode { get; init; }
    [JsonPropertyName("hardwareBackend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? HardwareBackend { get; init; }
    [JsonPropertyName("runtimeMode"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? RuntimeMode { get; init; }
    [JsonPropertyName("activeLinkClass"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? ActiveLinkClass { get; init; }
    [JsonPropertyName("requireCluster"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public bool? RequireCluster { get; init; }
    [JsonPropertyName("controlPort"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public int? ControlPort { get; init; }
    [JsonPropertyName("tensorPort"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public int? TensorPort { get; init; }
    [JsonPropertyName("telemetryPort"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public int? TelemetryPort { get; init; }
}

public sealed record ClusterTrainingActionResponse
{
    [JsonPropertyName("ok")] public bool Ok { get; init; }
    [JsonPropertyName("message")] public string Message { get; init; } = "";
    [JsonPropertyName("status")] public ClusterTrainingStatusSnapshot? Status { get; init; }
    [JsonPropertyName("plan")] public ClusterTrainingPlanResponse? Plan { get; init; }
}

public sealed record ClusterTrainingPoolSummary(
    IReadOnlyList<ClusterTrainParticipantDto> AllParticipants,
    IReadOnlyList<ClusterTrainParticipantDto> IncludedParticipants,
    IReadOnlyList<ClusterTrainParticipantDto> ExcludedParticipants,
    long CombinedVramMb
);

/// <summary>
/// Deterministic participant filter shared by WPF Training UI, LocalTrainingView, and LanStatsServer.
/// Strictly excludes any Host node where <c>ContributeHostHardware == false</c> or
/// <c>Cluster.Training.IncludeContributingHost == false</c>.
/// </summary>
public static class ClusterTrainingParticipantPlanner
{
    public static ClusterTrainingPoolSummary EvaluateParticipants(
        OfloConfig config,
        string? localGpuName = null,
        long localVramTotalMb = 0,
        IReadOnlyList<ClusterPeerDto>? livePeers = null)
    {
        var cluster = config?.Cluster ?? ClusterConfigDto.Default;
        var trainCfg = cluster.Training ?? ClusterTrainingConfigDto.Default;
        bool allowHostInTraining = trainCfg.IncludeContributingHost;

        var rawList = new List<ClusterTrainParticipantDto>();
        var seenIds = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        if (livePeers != null && livePeers.Count > 0)
        {
            foreach (var peer in livePeers)
            {
                if (peer == null || !peer.Online || !peer.TrainingCapable) continue;
                string nodeId = !string.IsNullOrWhiteSpace(peer.NodeId)
                    ? peer.NodeId
                    : (!string.IsNullOrWhiteSpace(peer.LanIp) ? peer.LanIp : peer.HostName);
                if (!seenIds.Add(nodeId)) continue;

                string resolvedMode = !string.IsNullOrWhiteSpace(peer.NodeMode)
                    ? peer.NodeMode.Trim().ToLowerInvariant()
                    : (peer.IsCoordinator ? "server" : "node");

                bool isLocalHostPeer = cluster.NodeMode == ClusterMachineRole.Host
                    && (string.Equals(peer.HostName, config?.MachineName, StringComparison.OrdinalIgnoreCase)
                        || string.Equals(peer.LanIp, "127.0.0.1", StringComparison.OrdinalIgnoreCase));
                if (isLocalHostPeer) resolvedMode = "host";

                bool peerContrib = isLocalHostPeer
                    ? cluster.ContributeHostHardware
                    : peer.ContributeHostHardware;

                bool included = true;
                string? excludeReason = null;
                if (string.Equals(resolvedMode, "host", StringComparison.OrdinalIgnoreCase))
                {
                    if (!peerContrib)
                    {
                        included = false;
                        excludeReason = "Host GPU contribution is OFF in Cluster Settings";
                    }
                    else if (!allowHostInTraining)
                    {
                        included = false;
                        excludeReason = "Host GPU excluded from Cluster Training";
                    }
                }

                string gpuName = peer.Gpus is { Count: > 0 } && !string.IsNullOrWhiteSpace(peer.Gpus[0].Name)
                    ? peer.Gpus[0].Name
                    : (peer.EffectiveVramTotalMb > 0 ? $"{peer.EffectiveVramTotalMb / 1024.0:0.#} GB GPU" : "GPU");
                double tflops = 0;
                if (peer.Gpus != null)
                {
                    foreach (var g in peer.Gpus)
                        tflops += Math.Max(0, g.ComputeTflopsFp16);
                }

                rawList.Add(new ClusterTrainParticipantDto
                {
                    NodeId = nodeId,
                    HostName = string.IsNullOrWhiteSpace(peer.HostName) ? nodeId : peer.HostName,
                    LanIp = peer.LanIp ?? "",
                    NodeMode = resolvedMode,
                    ContributeHostHardware = peerContrib,
                    IsDedicatedNode = string.Equals(resolvedMode, "node", StringComparison.OrdinalIgnoreCase),
                    Included = included,
                    ExcludedReason = excludeReason,
                    GpuName = gpuName,
                    GpuCount = Math.Max(1, peer.Gpus?.Count ?? 1),
                    VramTotalMb = peer.EffectiveVramTotalMb,
                    EstFp16Tflops = tflops > 0 ? tflops : EstimateTflopsFromVram(peer.EffectiveVramTotalMb),
                    LinkClass = peer.LinkClass,
                    Status = included ? "ready" : "excluded"
                });
            }
        }

        // Synthesize local machine entry if live peer list didn't already include it.
        string localName = string.IsNullOrWhiteSpace(config?.MachineName) ? Environment.MachineName : config!.MachineName;
        bool hasLocal = false;
        foreach (var item in rawList)
        {
            if (string.Equals(item.HostName, localName, StringComparison.OrdinalIgnoreCase)
                || string.Equals(item.LanIp, "127.0.0.1", StringComparison.OrdinalIgnoreCase))
            {
                hasLocal = true;
                break;
            }
        }

        if (!hasLocal)
        {
            bool isHost = cluster.NodeMode == ClusterMachineRole.Host;
            bool contrib = !isHost || cluster.ContributeHostHardware;
            bool included = !isHost || (cluster.ContributeHostHardware && allowHostInTraining);
            string? reason = !included
                ? (!cluster.ContributeHostHardware
                    ? "Host GPU contribution is OFF in Cluster Settings"
                    : "Host GPU excluded from Cluster Training")
                : null;
            rawList.Insert(0, new ClusterTrainParticipantDto
            {
                NodeId = isHost ? $"host-{localName.ToLowerInvariant()}" : $"server-{localName.ToLowerInvariant()}",
                HostName = localName,
                LanIp = "127.0.0.1",
                NodeMode = isHost ? "host" : "server",
                ContributeHostHardware = contrib,
                Included = included,
                ExcludedReason = reason,
                GpuName = string.IsNullOrWhiteSpace(localGpuName) ? "Local GPU" : localGpuName.Trim(),
                VramTotalMb = Math.Max(0, localVramTotalMb),
                EstFp16Tflops = EstimateTflopsFromVram(localVramTotalMb),
                LinkClass = ClusterLinkClass.Loopback,
                Status = included ? "ready" : "excluded"
            });

            // If this PC is a paired Cluster Host and livePeers didn't include the paired Server yet, add the paired Server placeholder so summary stays accurate.
            if (isHost && config?.LanHost != null && !string.IsNullOrWhiteSpace(config.LanHost.Ip))
            {
                bool hasPairedServer = false;
                foreach (var item in rawList)
                {
                    if (string.Equals(item.LanIp, config.LanHost.Ip, StringComparison.OrdinalIgnoreCase)
                        || string.Equals(item.NodeMode, "server", StringComparison.OrdinalIgnoreCase))
                    {
                        hasPairedServer = true;
                        break;
                    }
                }
                if (!hasPairedServer)
                {
                    rawList.Insert(0, new ClusterTrainParticipantDto
                    {
                        NodeId = $"server-{config.LanHost.HostName.ToLowerInvariant()}",
                        HostName = string.IsNullOrWhiteSpace(config.LanHost.HostName) ? config.LanHost.Ip : config.LanHost.HostName,
                        LanIp = config.LanHost.Ip,
                        NodeMode = "server",
                        ContributeHostHardware = true,
                        Included = true,
                        GpuName = "Cluster Server GPU",
                        VramTotalMb = Math.Max(8192, localVramTotalMb),
                        EstFp16Tflops = EstimateTflopsFromVram(Math.Max(8192, localVramTotalMb)),
                        LinkClass = cluster.NetworkLinkMode == ClusterNetworkLinkMode.Ethernet
                            ? ClusterLinkClass.WiredEthernet
                            : ClusterLinkClass.Unknown,
                        Status = "ready"
                    });
                }
            }
        }

        double totalWeight = 0;
        foreach (var p in rawList)
        {
            if (!p.Included) continue;
            double w = ComputeWeight(p);
            totalWeight += w;
        }
        if (totalWeight <= 0) totalWeight = 1.0;

        var allFinal = new List<ClusterTrainParticipantDto>(rawList.Count);
        var includedList = new List<ClusterTrainParticipantDto>();
        var excludedList = new List<ClusterTrainParticipantDto>();
        long combinedVram = 0;
        int shardIdx = 0;

        foreach (var p in rawList)
        {
            if (p.Included)
            {
                double w = ComputeWeight(p);
                double frac = w / totalWeight;
                var weighted = p with
                {
                    ShardPercent = Math.Round(frac * 100.0, 1),
                    ShardIndex = shardIdx++
                };
                allFinal.Add(weighted);
                includedList.Add(weighted);
                combinedVram += Math.Max(0, weighted.VramTotalMb);
            }
            else
            {
                var excl = p with { ShardPercent = 0, ShardIndex = 0 };
                allFinal.Add(excl);
                excludedList.Add(excl);
            }
        }

        return new ClusterTrainingPoolSummary(allFinal, includedList, excludedList, combinedVram);
    }

    public static string SerializeActiveParticipantsJson(IReadOnlyList<ClusterTrainParticipantDto> includedParticipants)
    {
        var list = new List<object>(includedParticipants.Count);
        foreach (var p in includedParticipants)
        {
            if (!p.Included) continue;
            list.Add(new
            {
                nodeId = p.NodeId,
                hostName = p.HostName,
                lanIp = p.LanIp,
                nodeMode = p.NodeMode,
                contributeHostHardware = p.ContributeHostHardware,
                vramTotalMb = p.VramTotalMb,
                estFp16Tflops = p.EstFp16Tflops,
                linkClass = p.LinkClass
            });
        }
        return JsonSerializer.Serialize(list);
    }

    private static double ComputeWeight(ClusterTrainParticipantDto p)
    {
        if (p.EstFp16Tflops > 0.1 && p.VramTotalMb > 0)
            return Math.Max(1.0, (p.VramTotalMb / 1024.0) * 0.5 + p.EstFp16Tflops * 0.25);
        if (p.VramTotalMb > 0)
            return Math.Max(1.0, p.VramTotalMb / 1024.0);
        return 8.0;
    }

    private static double EstimateTflopsFromVram(long vramMb)
    {
        if (vramMb >= 24_000) return 165.0;
        if (vramMb >= 16_000) return 110.0;
        if (vramMb >= 12_000) return 70.0;
        if (vramMb >= 8_000) return 40.0;
        return 20.0;
    }
}

/// <summary>
/// Tolerantly reads <c>layerRange</c>/<c>layer_range</c> whether emitted as a string
/// (<c>"0-15"</c>) or a 2-element integer JSON array (<c>[0, 15]</c>).
/// </summary>
public sealed class FlexibleLayerRangeConverter : JsonConverter<string?>
{
    public override string? Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.Null)
            return null;
        if (reader.TokenType == JsonTokenType.String)
        {
            string s = (reader.GetString() ?? "").Trim();
            return string.IsNullOrEmpty(s) ? null : s;
        }
        if (reader.TokenType == JsonTokenType.StartArray)
        {
            var nums = new List<int>(2);
            while (reader.Read() && reader.TokenType != JsonTokenType.EndArray)
            {
                if (reader.TokenType == JsonTokenType.Number && reader.TryGetInt32(out int iv))
                    nums.Add(iv);
            }
            if (nums.Count >= 2)
                return $"{nums[0]}-{nums[1]}";
            if (nums.Count == 1)
                return nums[0].ToString(CultureInfo.InvariantCulture);
            return null;
        }
        using var _ = JsonDocument.ParseValue(ref reader);
        return null;
    }

    public override void Write(Utf8JsonWriter writer, string? value, JsonSerializerOptions options)
    {
        if (string.IsNullOrWhiteSpace(value))
            writer.WriteNullValue();
        else
            writer.WriteStringValue(value.Trim());
    }
}

/// <summary>
/// Canonical free open-source trainer backend catalog mirrored 1-to-1 with Rust
/// <c>oflo-core</c> and Python <c>oflo_train.trainer_backends</c>.
/// </summary>
public static class ClusterTrainerBackendCatalog
{
    public sealed record TrainerBackendOption(string Key, string DisplayLabel, string Description);

    public static IReadOnlyList<TrainerBackendOption> AllOptions { get; } = new[]
    {
        new TrainerBackendOption("native", "Native", "Oflo native PyTorch engine (Solo, 1F1B Pipeline, Weighted DiLoCo across SFT/DPO/GRPO)"),
        new TrainerBackendOption("trl", "HF TRL", "HuggingFace TRL adapter (SFT/DPO/GRPO across Solo & Weighted DiLoCo)"),
        new TrainerBackendOption("unsloth", "Unsloth", "Unsloth fast kernels on supported CUDA/ROCm GPUs (Solo & Weighted DiLoCo)"),
        new TrainerBackendOption("llama_factory", "LLaMA-Factory", "LLaMA-Factory PEFT adapter exchange via Weighted DiLoCo"),
        new TrainerBackendOption("axolotl", "Axolotl", "Axolotl PEFT adapter exchange via Weighted DiLoCo"),
        new TrainerBackendOption("torchtune", "TorchTune", "PyTorch TorchTune PEFT adapter exchange via Weighted DiLoCo"),
    };

    public static string Normalize(string? raw)
    {
        string compact = (raw ?? "").Trim().ToLowerInvariant().Replace("-", "").Replace("_", "").Replace(" ", "");
        return compact switch
        {
            "trl" or "hftrl" or "huggingfacetrl" => "trl",
            "unsloth" => "unsloth",
            "llamafactory" => "llama_factory",
            "axolotl" => "axolotl",
            "torchtune" => "torchtune",
            _ => "native"
        };
    }

    public static string ToDisplayLabel(string? raw) => Normalize(raw) switch
    {
        "trl" => "HF TRL",
        "unsloth" => "Unsloth",
        "llama_factory" => "LLaMA-Factory",
        "axolotl" => "Axolotl",
        "torchtune" => "TorchTune",
        _ => "Native"
    };
}

/// <summary>
/// Normalizes and formats hardware compute backend labels (<c>CUDA</c>, <c>ROCm</c>,
/// <c>XPU</c>, <c>MPS</c>, <c>CPU</c>) across Rust, Python, and C# telemetry.
/// </summary>
public static class HardwareBackendFormatter
{
    public static string? NormalizeOrNull(string? rawBackend, string? gpuVendor = null, string? gpuName = null)
    {
        string norm = (rawBackend ?? "").Trim().ToLowerInvariant();
        if (!string.IsNullOrEmpty(norm))
        {
            if (norm.Contains("cuda") || norm.Contains("nvidia")) return "cuda";
            if (norm.Contains("rocm") || norm.Contains("hip") || norm.Contains("amd")) return "rocm";
            if (norm.Contains("xpu") || norm.Contains("intel") || norm.Contains("arc")) return "xpu";
            if (norm.Contains("mps") || norm.Contains("metal") || norm.Contains("apple")) return "mps";
            if (norm.Contains("cpu")) return "cpu";
        }

        string combined = $"{gpuVendor} {gpuName}".Trim().ToLowerInvariant();
        if (string.IsNullOrEmpty(combined)) return null;
        if (combined.Contains("nvidia") || combined.Contains("rtx") || combined.Contains("gtx") || combined.Contains("tesla") || combined.Contains("quadro"))
            return "cuda";
        if (combined.Contains("amd") || combined.Contains("radeon") || combined.Contains("rocm") || combined.Contains("instinct"))
            return "rocm";
        if (combined.Contains("intel") && (combined.Contains("arc") || combined.Contains("xpu") || combined.Contains("flex") || combined.Contains("max")))
            return "xpu";
        if (combined.Contains("apple") || combined.Contains("m1") || combined.Contains("m2") || combined.Contains("m3") || combined.Contains("m4"))
            return "mps";
        return null;
    }

    public static string FormatBadge(string? rawBackend, string? gpuVendor = null, string? gpuName = null) =>
        NormalizeOrNull(rawBackend, gpuVendor, gpuName) switch
        {
            "cuda" => "CUDA",
            "rocm" => "ROCm",
            "xpu" => "XPU",
            "mps" => "MPS",
            "cpu" => "CPU",
            _ => ""
        };

    public static string FormatRuntimeMode(string? rawRuntimeMode, bool? containerEngine = null)
    {
        string norm = (rawRuntimeMode ?? "").Trim().ToLowerInvariant();
        if (norm == "docker_host") return "Docker (Host Net)";
        if (norm == "docker_nat") return "Docker (NAT)";
        if (norm == "native") return "Native Fallback";
        if (containerEngine == true) return "Container";
        if (containerEngine == false) return "Legacy Native";
        return "";
    }
}

/// <summary>
/// Real per-device hardware &amp; link telemetry emitted by the containerized training
/// engine (<c>:29520</c> <c>nodes[]</c>) and bridged by Rust <c>oflo-core</c>
/// (<c>devices[]</c> on <c>/oflo/cluster/train/status</c> and <c>training-status.json</c>).
/// </summary>
public sealed record ClusterTrainingDeviceTelemetryDto
{
    private string _nodeId = "";
    private string _hostname = "";
    private string _role = "worker";
    private string _deviceBackend = "";
    private string _deviceName = "";
    private double _utilizationPct;
    private long _memUsedMb;
    private long _memTotalMb;
    private double? _tempC;
    private string _linkClass = "";
    private double? _rttMs;
    private double? _goodputMbps;
    private int? _stageIndex;
    private string? _layerRange;
    private double? _tokensPerSec;
    private bool _healthy = true;
    private string? _error;

    [JsonPropertyName("nodeId")]
    public string NodeId { get => _nodeId; init => _nodeId = value ?? ""; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("node_id"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? NodeIdSnake { get => null; init { if (!string.IsNullOrEmpty(value) && string.IsNullOrEmpty(_nodeId)) _nodeId = value; } }

    [JsonPropertyName("hostname")]
    public string Hostname { get => _hostname; init => _hostname = value ?? ""; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("host_name"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? HostNameSnake { get => null; init { if (!string.IsNullOrEmpty(value) && string.IsNullOrEmpty(_hostname)) _hostname = value; } }

    [JsonPropertyName("role")]
    public string Role { get => _role; init => _role = string.IsNullOrWhiteSpace(value) ? "worker" : value.Trim(); }

    [JsonPropertyName("deviceBackend")]
    public string DeviceBackend { get => _deviceBackend; init => _deviceBackend = value ?? ""; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("device_backend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DeviceBackendSnake { get => null; init { if (!string.IsNullOrEmpty(value) && string.IsNullOrEmpty(_deviceBackend)) _deviceBackend = value; } }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("backend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? BackendAlias { get => null; init { if (!string.IsNullOrEmpty(value) && string.IsNullOrEmpty(_deviceBackend)) _deviceBackend = value; } }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("hardwareBackend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? HardwareBackendAlias { get => null; init { if (!string.IsNullOrEmpty(value) && string.IsNullOrEmpty(_deviceBackend)) _deviceBackend = value; } }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("hardware_backend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? HardwareBackendSnakeAlias { get => null; init { if (!string.IsNullOrEmpty(value) && string.IsNullOrEmpty(_deviceBackend)) _deviceBackend = value; } }

    [JsonPropertyName("deviceName")]
    public string DeviceName { get => _deviceName; init => _deviceName = value ?? ""; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("device_name"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DeviceNameSnake { get => null; init { if (!string.IsNullOrEmpty(value) && string.IsNullOrEmpty(_deviceName)) _deviceName = value; } }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("gpuName"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? GpuNameAlias { get => null; init { if (!string.IsNullOrEmpty(value) && string.IsNullOrEmpty(_deviceName)) _deviceName = value; } }

    [JsonPropertyName("utilizationPct")]
    public double UtilizationPct { get => _utilizationPct; init => _utilizationPct = double.IsFinite(value) ? value : 0; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("utilization_pct"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? UtilizationPctSnake { get => null; init { if (value.HasValue && double.IsFinite(value.Value) && _utilizationPct == 0) _utilizationPct = value.Value; } }

    [JsonPropertyName("memUsedMb")]
    public long MemUsedMb { get => _memUsedMb; init => _memUsedMb = Math.Max(0L, value); }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("mem_used_mb"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? MemUsedMbSnake { get => null; init { if (value.HasValue && _memUsedMb == 0) _memUsedMb = Math.Max(0L, value.Value); } }

    [JsonPropertyName("memTotalMb")]
    public long MemTotalMb { get => _memTotalMb; init => _memTotalMb = Math.Max(0L, value); }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("mem_total_mb"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public long? MemTotalMbSnake { get => null; init { if (value.HasValue && _memTotalMb == 0) _memTotalMb = Math.Max(0L, value.Value); } }

    [JsonPropertyName("tempC"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? TempC { get => _tempC; init => _tempC = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("temp_c"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? TempCSnake { get => null; init { if (value.HasValue && !_tempC.HasValue) _tempC = value; } }

    [JsonPropertyName("linkClass")]
    public string LinkClass { get => _linkClass; init => _linkClass = value ?? ""; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("link_class"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? LinkClassSnake { get => null; init { if (!string.IsNullOrEmpty(value) && string.IsNullOrEmpty(_linkClass)) _linkClass = value; } }

    [JsonPropertyName("rttMs"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? RttMs { get => _rttMs; init => _rttMs = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("rtt_ms"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? RttMsSnake { get => null; init { if (value.HasValue && !_rttMs.HasValue) _rttMs = value; } }

    [JsonPropertyName("goodputMbps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? GoodputMbps { get => _goodputMbps; init => _goodputMbps = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("goodput_mbps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? GoodputMbpsSnake { get => null; init { if (value.HasValue && !_goodputMbps.HasValue) _goodputMbps = value; } }

    [JsonPropertyName("stageIndex"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? StageIndex { get => _stageIndex; init => _stageIndex = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("stage_index"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? StageIndexSnake { get => null; init { if (value.HasValue && !_stageIndex.HasValue) _stageIndex = value; } }

    [JsonPropertyName("layerRange"), JsonConverter(typeof(FlexibleLayerRangeConverter)), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? LayerRange { get => _layerRange; init => _layerRange = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("layer_range"), JsonConverter(typeof(FlexibleLayerRangeConverter)), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? LayerRangeSnake { get => null; init { if (!string.IsNullOrEmpty(value) && string.IsNullOrEmpty(_layerRange)) _layerRange = value; } }

    [JsonPropertyName("tokensPerSec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? TokensPerSec { get => _tokensPerSec; init => _tokensPerSec = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("tokens_per_sec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? TokensPerSecSnake { get => null; init { if (value.HasValue && !_tokensPerSec.HasValue) _tokensPerSec = value; } }

    [JsonPropertyName("healthy")]
    public bool Healthy { get => _healthy; init => _healthy = value; }

    [JsonPropertyName("error"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Error { get => _error; init => _error = string.IsNullOrWhiteSpace(value) ? null : value.Trim(); }

    public ContributingGpuNodeDto ToContributingGpuNodeDto(string? localMachineName = null, int? totalStages = null)
    {
        string host = !string.IsNullOrWhiteSpace(Hostname) ? Hostname.Trim() : NodeId.Trim();
        string normRole = Role.Trim().ToLowerInvariant() switch
        {
            "coordinator" or "server" => "server",
            "host" => "host",
            _ => "node"
        };
        bool isLocal = !string.IsNullOrWhiteSpace(localMachineName)
            && string.Equals(
                ClusterTelemetryFormatter.StripNodeIdentityPrefix(host),
                ClusterTelemetryFormatter.StripNodeIdentityPrefix(localMachineName),
                StringComparison.OrdinalIgnoreCase);

        int? layerStart = null;
        int? layerEnd = null;
        if (!string.IsNullOrWhiteSpace(LayerRange))
        {
            var parts = LayerRange.Split(new[] { '-', ':', ',' }, StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length >= 2
                && int.TryParse(parts[0].Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int ls)
                && int.TryParse(parts[1].Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int le))
            {
                layerStart = ls;
                layerEnd = le;
            }
        }

        string? errMsg = !string.IsNullOrWhiteSpace(Error)
            ? Error
            : (!Healthy ? "Container training device reported unhealthy status" : null);

        return new ContributingGpuNodeDto
        {
            NodeId = string.IsNullOrWhiteSpace(NodeId) ? host : NodeId.Trim(),
            MachineName = host,
            Role = normRole,
            GpuName = string.IsNullOrWhiteSpace(DeviceName) ? "Training Device" : DeviceName.Trim(),
            VramTotalMb = Math.Max(0L, MemTotalMb),
            VramUsedMb = Math.Clamp(MemUsedMb, 0L, Math.Max(0L, MemTotalMb)),
            UtilPct = Math.Clamp((int)Math.Round(UtilizationPct), 0, 100),
            Online = Healthy || string.IsNullOrWhiteSpace(errMsg),
            IsLocalMachine = isLocal,
            WorkerPhase = !string.IsNullOrWhiteSpace(errMsg) ? "error" : "training",
            WorkerError = errMsg,
            LinkClass = LinkClass,
            LastRttMs = RttMs is double r && double.IsFinite(r) && r >= 0 ? r : null,
            GoodputMbps = GoodputMbps is double g && double.IsFinite(g) && g > 0 ? g : null,
            ThroughputMetric = TokensPerSec is double t && double.IsFinite(t) && t > 0 ? t : 0,
            PipelineStageIndex = StageIndex,
            PipelineTotalStages = StageIndex.HasValue ? totalStages : null,
            LayerStart = layerStart,
            LayerEnd = layerEnd,
            LeaseState = "active",
            DeviceBackend = HardwareBackendFormatter.NormalizeOrNull(DeviceBackend, null, DeviceName)
        };
    }
}
