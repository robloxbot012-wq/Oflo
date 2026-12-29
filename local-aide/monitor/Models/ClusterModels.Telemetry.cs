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
    [JsonPropertyName("workerErrorDomain")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? WorkerErrorDomain { get; init; }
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

