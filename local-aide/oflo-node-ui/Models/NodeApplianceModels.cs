using System.ComponentModel;
using System.Globalization;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;

namespace OfloNode.Models;

public static class NodeJson
{
    public static readonly JsonSerializerOptions Options = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        PropertyNameCaseInsensitive = true,
        WriteIndented = true,
        Converters =
        {
            new FlexibleClusterTransportModeConverter(),
            new FlexibleNodeLinkClassConverter(),
            new FlexibleNodeOperatingStateConverter(),
            new JsonStringEnumConverter()
        }
    };
}

[JsonConverter(typeof(FlexibleClusterTransportModeConverter))]
public enum ClusterTransportMode
{
    Auto,
    EthernetDirect,
    EthernetSwitch,
    MixedLan,
    WifiLan
}

[JsonConverter(typeof(FlexibleNodeLinkClassConverter))]
public enum NodeLinkClass
{
    Loopback,
    WiredEthernet,
    Wifi,
    Unknown
}

[JsonConverter(typeof(FlexibleNodeOperatingStateConverter))]
public enum NodeOperatingState
{
    Standby,
    Ready,
    ActiveBackbone,
    ElasticHelper,
    Paused,
    Offline
}

public enum NodeClusterRoleKind
{
    StandaloneNode,
    HostStandby,
    RpcWorker,
    SlotWorker,
    DraftHelper,
    Backbone,
    TrainingWorker,
    Error,
    Offline
}

public enum NodeModelLoadState
{
    None,
    Standby,
    Loading,
    Loaded
}

public sealed class FlexibleClusterTransportModeConverter : JsonConverter<ClusterTransportMode>
{
    public override ClusterTransportMode Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.Number && reader.TryGetInt32(out int num))
            return Enum.IsDefined(typeof(ClusterTransportMode), num) ? (ClusterTransportMode)num : ClusterTransportMode.Auto;
        if (reader.TokenType == JsonTokenType.String)
        {
            string norm = (reader.GetString() ?? string.Empty)
                .Trim()
                .Replace("-", "")
                .Replace("_", "")
                .Replace(" ", "")
                .ToLowerInvariant();
            return norm switch
            {
                "auto" or "lan" => ClusterTransportMode.Auto,
                "ethernetdirect" or "direct" or "ethernet" => ClusterTransportMode.EthernetDirect,
                "ethernetswitch" or "switch" => ClusterTransportMode.EthernetSwitch,
                "mixedlan" or "mixed" => ClusterTransportMode.MixedLan,
                "wifilan" or "wifi" or "wireless" => ClusterTransportMode.WifiLan,
                _ => ClusterTransportMode.Auto
            };
        }
        if (reader.TokenType == JsonTokenType.Null)
            return ClusterTransportMode.Auto;
        reader.Skip();
        return ClusterTransportMode.Auto;
    }

    public override void Write(Utf8JsonWriter writer, ClusterTransportMode value, JsonSerializerOptions options)
        => writer.WriteStringValue(value.ToString());
}

public sealed class FlexibleNodeLinkClassConverter : JsonConverter<NodeLinkClass>
{
    public override NodeLinkClass Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.Number && reader.TryGetInt32(out int num))
            return Enum.IsDefined(typeof(NodeLinkClass), num) ? (NodeLinkClass)num : NodeLinkClass.Unknown;
        if (reader.TokenType == JsonTokenType.String)
        {
            string norm = (reader.GetString() ?? string.Empty)
                .Trim()
                .Replace("-", "")
                .Replace("_", "")
                .Replace(" ", "")
                .ToLowerInvariant();
            return norm switch
            {
                "loopback" or "local" => NodeLinkClass.Loopback,
                "wiredethernet" or "ethernet" or "ethernetdirect" or "ethernetswitch" or "wired" => NodeLinkClass.WiredEthernet,
                "wifi" or "lanwifi" or "wifilan" or "wireless" => NodeLinkClass.Wifi,
                _ => NodeLinkClass.Unknown
            };
        }
        if (reader.TokenType == JsonTokenType.Null)
            return NodeLinkClass.Unknown;
        reader.Skip();
        return NodeLinkClass.Unknown;
    }

    public override void Write(Utf8JsonWriter writer, NodeLinkClass value, JsonSerializerOptions options)
        => writer.WriteStringValue(value.ToString());
}

public sealed class FlexibleNodeOperatingStateConverter : JsonConverter<NodeOperatingState>
{
    public override NodeOperatingState Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.Number && reader.TryGetInt32(out int num))
            return Enum.IsDefined(typeof(NodeOperatingState), num) ? (NodeOperatingState)num : NodeOperatingState.Standby;
        if (reader.TokenType == JsonTokenType.String)
        {
            string norm = (reader.GetString() ?? string.Empty)
                .Trim()
                .Replace("-", "")
                .Replace("_", "")
                .Replace(" ", "")
                .ToLowerInvariant();
            return norm switch
            {
                "standby" => NodeOperatingState.Standby,
                "ready" or "online" or "host" => NodeOperatingState.Ready,
                "activebackbone" or "backbone" or "rpcworker" or "rpcserving" => NodeOperatingState.ActiveBackbone,
                "elastichelper" or "drafthelper" or "helper" => NodeOperatingState.ElasticHelper,
                "paused" or "desktopbaseline" => NodeOperatingState.Paused,
                "offline" or "disconnected" => NodeOperatingState.Offline,
                _ => NodeOperatingState.Standby
            };
        }
        if (reader.TokenType == JsonTokenType.Null)
            return NodeOperatingState.Standby;
        reader.Skip();
        return NodeOperatingState.Standby;
    }

    public override void Write(Utf8JsonWriter writer, NodeOperatingState value, JsonSerializerOptions options)
        => writer.WriteStringValue(value.ToString());
}

public sealed class NodeCoordinatorInfo
{
    public bool Paired { get; set; }
    public string HostName { get; set; } = string.Empty;
    public string Ip { get; set; } = string.Empty;
    public int Port { get; set; } = 11438;
    public string PairingPin { get; set; } = string.Empty;
    public bool AutoRejoin { get; set; } = true;
    public string? LastSeenUtc { get; set; }
}

public sealed class NodeNetworkInfo
{
    public ClusterTransportMode TransportMode { get; set; } = ClusterTransportMode.Auto;
    public NodeLinkClass LinkClass { get; set; } = NodeLinkClass.Unknown;
    public string AdapterName { get; set; } = string.Empty;
    public string LocalIp { get; set; } = string.Empty;
    public double LinkSpeedMbps { get; set; }
    public double? RttMs { get; set; }

    [JsonIgnore]
    public bool IsEthernetDirectLinkLocal =>
        LinkClass == NodeLinkClass.WiredEthernet &&
        NodeApplianceFormatting.IsEthernetDirectLinkLocalIp(LocalIp);

    [JsonIgnore]
    public bool IsEthernetDirectIcs =>
        LinkClass == NodeLinkClass.WiredEthernet &&
        NodeApplianceFormatting.IsIcsDirectEthernetIp(LocalIp);

    [JsonIgnore]
    public bool IsDirectEthernet => IsEthernetDirectLinkLocal || IsEthernetDirectIcs;
}

public sealed class NodeGpuMetrics
{
    public bool Available { get; set; }
    public string Name { get; set; } = string.Empty;
    public double VramTotalMb { get; set; }
    public double VramUsedMb { get; set; }
    public double VramFreeMb { get; set; }
    public double? TempC { get; set; }
    public double? UtilPct { get; set; }
}

public sealed class NodeStorageDrive
{
    public string DriveRoot { get; set; } = string.Empty;
    public string BusType { get; set; } = "Unknown";
    public double SeqReadMbps { get; set; }
    public long FreeBytes { get; set; }
    public bool IsSelectedFastest { get; set; }
}

public sealed class NodeActiveLease
{
    public string LeaseId { get; set; } = string.Empty;
    public long ClusterEpoch { get; set; }
    public string Role { get; set; } = "Idle";
    public string ModelTag { get; set; } = string.Empty;
    public int LayerStart { get; set; }
    public int LayerEnd { get; set; }
    public int? PipelineStageIndex { get; set; }
    public int? PipelineTotalStages { get; set; }
    public string ObservedPeerIp { get; set; } = string.Empty;
    public string CoordinatorRouteIp { get; set; } = string.Empty;
    public double? LastRttMs { get; set; }
    public string DeviceSlotId { get; set; } = string.Empty;
    public int RpcPort { get; set; } = 50052;
    public int SlotPort { get; set; }
    public int DraftPort { get; set; } = 11440;
    public string? ExpiresAtUtc { get; set; }

    private string? _syncCoupling;
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? SyncCoupling { get => _syncCoupling; set => _syncCoupling = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("sync_coupling"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? SyncCouplingSnake { get => null; set { if (value != null && _syncCoupling == null) _syncCoupling = value; } }

    private bool? _asyncReplica;
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? AsyncReplica { get => _asyncReplica; set => _asyncReplica = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_replica"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? AsyncReplicaSnake { get => null; set { if (value.HasValue && !_asyncReplica.HasValue) _asyncReplica = value; } }

    private int? _leaseTtlSec;
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LeaseTtlSec { get => _leaseTtlSec; set => _leaseTtlSec = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("lease_ttl_sec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LeaseTtlSecSnake { get => null; set { if (value.HasValue && !_leaseTtlSec.HasValue) _leaseTtlSec = value; } }

    private int? _lastStalenessTau;
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LastStalenessTau { get => _lastStalenessTau; set => _lastStalenessTau = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("last_staleness_tau"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LastStalenessTauSnake { get => null; set { if (value.HasValue && !_lastStalenessTau.HasValue) _lastStalenessTau = value; } }

    private double? _deltaCompressionRatio;
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? DeltaCompressionRatio { get => _deltaCompressionRatio; set => _deltaCompressionRatio = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("delta_compression_ratio"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? DeltaCompressionRatioSnake { get => null; set { if (value.HasValue && !_deltaCompressionRatio.HasValue) _deltaCompressionRatio = value; } }
}

public sealed class SweptProcessEntry
{
    public int Pid { get; set; }
    public string Name { get; set; } = string.Empty;
    public double RamMb { get; set; }
    public double VramMb { get; set; }
    public string? SweptAtUtc { get; set; }
}

public sealed class NodeServerModeStatus
{
    public bool Enabled { get; set; } = true;
    public string Level { get; set; } = "Aggressive";
    public string Profile { get; set; } = "DedicatedAI";
    public bool ClusterAppliance { get; set; } = true;
    public string Phase { get; set; } = "ServerModeAggressive";
    public bool BaselineCaptured { get; set; } = true;
    public bool RollbackAvailable { get; set; } = true;
    public int SweptProcessCount { get; set; }
    public double ReclaimedRamMb { get; set; }
    public double ReclaimedVramMb { get; set; }
    public string? LastSweepUtc { get; set; }
    public List<SweptProcessEntry> RecentSweptProcesses { get; set; } = new();
}

public sealed class NodeStrataTrainingTelemetry
{
    private bool _active;
    private string _fitTier = "";
    private double _vramHitRate;
    private double _ramHitRate;
    private double _nvmeHitRate;
    private double _nvmeReadMbps;
    private double _h2dOverlapPct;
    private bool _routedExpertLora;
    private string? _exportedGgufLoraPath;

    public bool Active { get => _active; set => _active = value; }

    public string FitTier { get => _fitTier; set => _fitTier = value ?? ""; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("fit_tier"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? FitTierSnake { get => null; set { if (value != null && string.IsNullOrEmpty(_fitTier)) _fitTier = value; } }

    public double VramHitRate { get => _vramHitRate; set => _vramHitRate = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("vram_hit_rate"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? VramHitRateSnake { get => null; set { if (value.HasValue) _vramHitRate = value.Value; } }

    public double RamHitRate { get => _ramHitRate; set => _ramHitRate = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("ram_hit_rate"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? RamHitRateSnake { get => null; set { if (value.HasValue) _ramHitRate = value.Value; } }

    public double NvmeHitRate { get => _nvmeHitRate; set => _nvmeHitRate = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("nvme_hit_rate"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? NvmeHitRateSnake { get => null; set { if (value.HasValue) _nvmeHitRate = value.Value; } }

    public double NvmeReadMbps { get => _nvmeReadMbps; set => _nvmeReadMbps = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("nvme_read_mbps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? NvmeReadMbpsSnake { get => null; set { if (value.HasValue) _nvmeReadMbps = value.Value; } }

    public double H2dOverlapPct { get => _h2dOverlapPct; set => _h2dOverlapPct = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("h2d_overlap_pct"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? H2dOverlapPctSnake { get => null; set { if (value.HasValue) _h2dOverlapPct = value.Value; } }

    public bool RoutedExpertLora { get => _routedExpertLora; set => _routedExpertLora = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("routed_expert_lora"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? RoutedExpertLoraSnake { get => null; set { if (value.HasValue) _routedExpertLora = value.Value; } }

    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ExportedGgufLoraPath { get => _exportedGgufLoraPath; set => _exportedGgufLoraPath = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("exported_gguf_lora_path"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ExportedGgufLoraPathSnake { get => null; set { if (value != null && _exportedGgufLoraPath == null) _exportedGgufLoraPath = value; } }
}

public sealed class NodeGpuCapabilities
{
    private string _deviceName = string.Empty;
    private int _smMajor;
    private int _smMinor;
    private string _smArch = string.Empty;
    private string _smTrack = string.Empty;
    private string _executionTrack = string.Empty;
    private ulong _totalVramMib;
    private ulong _freeVramMib;
    private ulong _totalVramMb;
    private ulong _freeVramMb;
    private ulong? _dxgiHeadroomMib;
    private bool _supportsNvfp4;
    private bool _supportsFp8;
    private bool _supportsBf16;
    private bool _supportsL2Persist;
    private bool? _cpuFallback;
    private string? _backend;
    private string? _forcedTrack;

    public string DeviceName { get => _deviceName; set => _deviceName = value ?? string.Empty; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("device_name"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DeviceNameSnake { get => null; set { if (!string.IsNullOrEmpty(value) && string.IsNullOrEmpty(_deviceName)) _deviceName = value; } }

    public int SmMajor { get => _smMajor; set => _smMajor = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("sm_major"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? SmMajorSnake { get => null; set { if (value.HasValue && _smMajor == 0) _smMajor = value.Value; } }

    public int SmMinor { get => _smMinor; set => _smMinor = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("sm_minor"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? SmMinorSnake { get => null; set { if (value.HasValue && _smMinor == 0) _smMinor = value.Value; } }

    public string SmArch { get => _smArch; set => _smArch = value ?? string.Empty; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("sm_arch"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? SmArchSnake { get => null; set { if (!string.IsNullOrEmpty(value) && string.IsNullOrEmpty(_smArch)) _smArch = value; } }

    /// <summary>
    /// Execution track emitted by Rust <c>oflo-core</c> <c>NodeGpuCapabilitiesDto::sm_track</c>
    /// (<c>sm120</c>, <c>sm100</c>, <c>sm8x</c>, <c>cpu</c>, etc.), synchronized with <see cref="ExecutionTrack"/>.
    /// </summary>
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? SmTrack
    {
        get => !string.IsNullOrWhiteSpace(_smTrack) ? _smTrack : (!string.IsNullOrWhiteSpace(_executionTrack) ? _executionTrack : null);
        set
        {
            if (value == null) return;
            _smTrack = value.Trim();
            if (string.IsNullOrWhiteSpace(_executionTrack)
                || (_executionTrack.Equals("cpu", StringComparison.OrdinalIgnoreCase)
                    && !string.IsNullOrWhiteSpace(_smTrack)
                    && !_smTrack.Equals("cpu", StringComparison.OrdinalIgnoreCase)))
            {
                _executionTrack = _smTrack;
            }
        }
    }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("sm_track"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? SmTrackSnake { get => null; set { if (!string.IsNullOrWhiteSpace(value) && string.IsNullOrWhiteSpace(_smTrack)) SmTrack = value; } }

    public string ExecutionTrack
    {
        get => !string.IsNullOrWhiteSpace(_executionTrack)
            ? _executionTrack
            : (!string.IsNullOrWhiteSpace(_smTrack) ? _smTrack : "cpu");
        set
        {
            _executionTrack = (value ?? string.Empty).Trim();
            if (string.IsNullOrWhiteSpace(_smTrack) && !string.IsNullOrWhiteSpace(_executionTrack))
                _smTrack = _executionTrack;
        }
    }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("execution_track"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ExecutionTrackSnake { get => null; set { if (!string.IsNullOrWhiteSpace(value) && string.IsNullOrWhiteSpace(_executionTrack)) ExecutionTrack = value; } }

    public ulong TotalVramMib
    {
        get => _totalVramMib > 0 ? _totalVramMib : _totalVramMb;
        set
        {
            _totalVramMib = value;
            if (_totalVramMb == 0 && value > 0) _totalVramMb = value;
        }
    }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("total_vram_mib"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public ulong? TotalVramMibSnake { get => null; set { if (value.HasValue && _totalVramMib == 0) TotalVramMib = value.Value; } }

    public ulong TotalVramMb
    {
        get => _totalVramMb > 0 ? _totalVramMb : _totalVramMib;
        set
        {
            _totalVramMb = value;
            if (_totalVramMib == 0 && value > 0) _totalVramMib = value;
        }
    }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("total_vram_mb"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public ulong? TotalVramMbSnake { get => null; set { if (value.HasValue && _totalVramMb == 0) TotalVramMb = value.Value; } }

    public ulong FreeVramMib
    {
        get => _freeVramMib > 0 ? _freeVramMib : _freeVramMb;
        set
        {
            _freeVramMib = value;
            if (_freeVramMb == 0 && value > 0) _freeVramMb = value;
        }
    }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("free_vram_mib"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public ulong? FreeVramMibSnake { get => null; set { if (value.HasValue && _freeVramMib == 0) FreeVramMib = value.Value; } }

    public ulong FreeVramMb
    {
        get => _freeVramMb > 0 ? _freeVramMb : _freeVramMib;
        set
        {
            _freeVramMb = value;
            if (_freeVramMib == 0 && value > 0) _freeVramMib = value;
        }
    }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("free_vram_mb"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public ulong? FreeVramMbSnake { get => null; set { if (value.HasValue && _freeVramMb == 0) FreeVramMb = value.Value; } }

    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public ulong? DxgiHeadroomMib { get => _dxgiHeadroomMib; set => _dxgiHeadroomMib = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("dxgi_headroom_mib"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public ulong? DxgiHeadroomMibSnake { get => null; set { if (value.HasValue && !_dxgiHeadroomMib.HasValue) _dxgiHeadroomMib = value; } }

    public bool SupportsNvfp4 { get => _supportsNvfp4; set => _supportsNvfp4 = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("supports_nvfp4"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? SupportsNvfp4Snake { get => null; set { if (value.HasValue) _supportsNvfp4 = value.Value; } }

    public bool SupportsFp8 { get => _supportsFp8; set => _supportsFp8 = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("supports_fp8"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? SupportsFp8Snake { get => null; set { if (value.HasValue) _supportsFp8 = value.Value; } }

    public bool SupportsBf16 { get => _supportsBf16; set => _supportsBf16 = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("supports_bf16"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? SupportsBf16Snake { get => null; set { if (value.HasValue) _supportsBf16 = value.Value; } }

    public bool SupportsL2Persist { get => _supportsL2Persist; set => _supportsL2Persist = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("supports_l2_persist"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? SupportsL2PersistSnake { get => null; set { if (value.HasValue) _supportsL2Persist = value.Value; } }

    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? CpuFallback { get => _cpuFallback; set => _cpuFallback = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("cpu_fallback"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? CpuFallbackSnake { get => null; set { if (value.HasValue && !_cpuFallback.HasValue) _cpuFallback = value; } }

    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Backend { get => _backend; set => _backend = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("deviceBackend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DeviceBackendAlias { get => null; set { if (!string.IsNullOrWhiteSpace(value) && string.IsNullOrWhiteSpace(_backend)) _backend = value; } }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("device_backend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? DeviceBackendSnake { get => null; set { if (!string.IsNullOrWhiteSpace(value) && string.IsNullOrWhiteSpace(_backend)) _backend = value; } }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("computeBackend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ComputeBackendAlias { get => null; set { if (!string.IsNullOrWhiteSpace(value) && string.IsNullOrWhiteSpace(_backend)) _backend = value; } }

    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ForcedTrack { get => _forcedTrack; set => _forcedTrack = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("forced_track"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ForcedTrackSnake { get => null; set { if (!string.IsNullOrWhiteSpace(value) && string.IsNullOrWhiteSpace(_forcedTrack)) _forcedTrack = value; } }

    [JsonExtensionData]
    public Dictionary<string, JsonElement>? ExtensionData { get; set; }
}

[JsonConverter(typeof(NodeOfrpV2InfoJsonConverter))]
public sealed class NodeOfrpV2Info
{
    public bool Supported { get; set; }
    public int ProtocolVersion { get; set; } = 2;
    public bool PipelinedTransport { get; set; }
    public bool EpochFencing { get; set; }
    public List<string> WireDtypes { get; set; } = new();
    public Dictionary<string, JsonElement>? ExtensionData { get; set; }
}

/// <summary>
/// Accepts both Rust's live boolean wire representation (<c>"ofrpV2": true</c> emitted by
/// <c>oflo-core::cluster::supervisor::NodeApplianceStatusDto</c>) and structured object
/// payloads (<c>"ofrpV2": { "supported": true, "protocolVersion": 2, ... }</c>).
/// </summary>
public sealed class NodeOfrpV2InfoJsonConverter : JsonConverter<NodeOfrpV2Info?>
{
    public override NodeOfrpV2Info? Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.Null)
            return null;
        if (reader.TokenType == JsonTokenType.True)
            return new NodeOfrpV2Info { Supported = true, ProtocolVersion = 2 };
        if (reader.TokenType == JsonTokenType.False)
            return new NodeOfrpV2Info { Supported = false, ProtocolVersion = 0 };
        if (reader.TokenType != JsonTokenType.StartObject)
        {
            reader.Skip();
            return null;
        }

        var info = new NodeOfrpV2Info();
        while (reader.Read())
        {
            if (reader.TokenType == JsonTokenType.EndObject)
                return info;
            if (reader.TokenType != JsonTokenType.PropertyName)
                continue;
            string propName = reader.GetString() ?? string.Empty;
            if (!reader.Read())
                break;

            string norm = propName.Replace("_", "").ToLowerInvariant();
            switch (norm)
            {
                case "supported":
                    if (reader.TokenType is JsonTokenType.True or JsonTokenType.False)
                        info.Supported = reader.GetBoolean();
                    else
                        reader.Skip();
                    break;
                case "protocolversion":
                    if (reader.TokenType == JsonTokenType.Number && reader.TryGetInt32(out int ver))
                        info.ProtocolVersion = ver;
                    else
                        reader.Skip();
                    break;
                case "pipelinedtransport":
                    if (reader.TokenType is JsonTokenType.True or JsonTokenType.False)
                        info.PipelinedTransport = reader.GetBoolean();
                    else
                        reader.Skip();
                    break;
                case "epochfencing":
                    if (reader.TokenType is JsonTokenType.True or JsonTokenType.False)
                        info.EpochFencing = reader.GetBoolean();
                    else
                        reader.Skip();
                    break;
                case "wiredtypes":
                    if (reader.TokenType == JsonTokenType.StartArray)
                    {
                        var list = new List<string>();
                        while (reader.Read() && reader.TokenType != JsonTokenType.EndArray)
                        {
                            if (reader.TokenType == JsonTokenType.String)
                            {
                                string? s = reader.GetString();
                                if (!string.IsNullOrWhiteSpace(s))
                                    list.Add(s);
                            }
                            else
                            {
                                reader.Skip();
                            }
                        }
                        info.WireDtypes = list;
                    }
                    else
                    {
                        reader.Skip();
                    }
                    break;
                default:
                    info.ExtensionData ??= new Dictionary<string, JsonElement>(StringComparer.Ordinal);
                    using (var doc = JsonDocument.ParseValue(ref reader))
                    {
                        info.ExtensionData[propName] = doc.RootElement.Clone();
                    }
                    break;
            }
        }
        return info;
    }

    public override void Write(Utf8JsonWriter writer, NodeOfrpV2Info? value, JsonSerializerOptions options)
    {
        if (value == null)
        {
            writer.WriteNullValue();
            return;
        }
        writer.WriteStartObject();
        writer.WriteBoolean("supported", value.Supported);
        writer.WriteNumber("protocolVersion", value.ProtocolVersion);
        writer.WriteBoolean("pipelinedTransport", value.PipelinedTransport);
        writer.WriteBoolean("epochFencing", value.EpochFencing);
        writer.WritePropertyName("wireDtypes");
        writer.WriteStartArray();
        if (value.WireDtypes != null)
        {
            foreach (string dt in value.WireDtypes)
                writer.WriteStringValue(dt);
        }
        writer.WriteEndArray();
        if (value.ExtensionData != null)
        {
            foreach (var kv in value.ExtensionData)
            {
                writer.WritePropertyName(kv.Key);
                kv.Value.WriteTo(writer);
            }
        }
        writer.WriteEndObject();
    }
}

[JsonConverter(typeof(NodeActiveModelTelemetryJsonConverter))]
public sealed class NodeActiveModelTelemetry
{
    public string Tag { get; set; } = string.Empty;
    public bool? Loaded { get; set; }
    public string State { get; set; } = string.Empty;
    public string EngineMode { get; set; } = "oflo-engine";
    public double? VramUsedMb { get; set; }
    public double? VramTotalMb { get; set; }
    public double? TokensPerSec { get; set; }
    public string Quant { get; set; } = string.Empty;
    public string ParamSize { get; set; } = string.Empty;
    public int? ContextLength { get; set; }
}

public sealed class NodeActiveModelTelemetryJsonConverter : JsonConverter<NodeActiveModelTelemetry?>
{
    public override NodeActiveModelTelemetry? Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.Null)
            return null;
        if (reader.TokenType == JsonTokenType.String)
        {
            string raw = (reader.GetString() ?? string.Empty).Trim();
            return string.IsNullOrEmpty(raw) ? null : new NodeActiveModelTelemetry { Tag = raw };
        }
        if (reader.TokenType != JsonTokenType.StartObject)
        {
            reader.Skip();
            return null;
        }

        var m = new NodeActiveModelTelemetry();
        while (reader.Read())
        {
            if (reader.TokenType == JsonTokenType.EndObject)
                return m;
            if (reader.TokenType != JsonTokenType.PropertyName)
                continue;
            string propName = reader.GetString() ?? string.Empty;
            if (!reader.Read())
                break;

            string norm = propName.Replace("_", "").ToLowerInvariant();
            switch (norm)
            {
                case "tag":
                case "modeltag":
                case "model":
                case "modelid":
                case "id":
                case "name":
                    if (reader.TokenType == JsonTokenType.String)
                    {
                        string val = (reader.GetString() ?? string.Empty).Trim();
                        if (!string.IsNullOrEmpty(val) && (string.IsNullOrEmpty(m.Tag) || norm is "tag" or "modeltag"))
                            m.Tag = val;
                    }
                    else
                    {
                        reader.Skip();
                    }
                    break;
                case "loaded":
                case "isloaded":
                case "ready":
                    if (reader.TokenType is JsonTokenType.True or JsonTokenType.False)
                        m.Loaded = reader.GetBoolean();
                    else
                        reader.Skip();
                    break;
                case "state":
                case "status":
                case "loadstate":
                    if (reader.TokenType == JsonTokenType.String)
                        m.State = (reader.GetString() ?? string.Empty).Trim();
                    else
                        reader.Skip();
                    break;
                case "enginemode":
                case "engine":
                case "runtime":
                case "backend":
                    if (reader.TokenType == JsonTokenType.String)
                        m.EngineMode = (reader.GetString() ?? string.Empty).Trim();
                    else
                        reader.Skip();
                    break;
                case "vramusedmb":
                case "vrammb":
                case "sizevrammb":
                    if (reader.TokenType == JsonTokenType.Number && reader.TryGetDouble(out double vu))
                        m.VramUsedMb = vu;
                    else
                        reader.Skip();
                    break;
                case "vramtotalmb":
                    if (reader.TokenType == JsonTokenType.Number && reader.TryGetDouble(out double vt))
                        m.VramTotalMb = vt;
                    else
                        reader.Skip();
                    break;
                case "tokenspersec":
                case "tokpersec":
                case "measuredtokpersec":
                case "decodetps":
                case "tps":
                    if (reader.TokenType == JsonTokenType.Number && reader.TryGetDouble(out double tps))
                        m.TokensPerSec = tps;
                    else
                        reader.Skip();
                    break;
                case "quant":
                case "quantization":
                    if (reader.TokenType == JsonTokenType.String)
                        m.Quant = (reader.GetString() ?? string.Empty).Trim();
                    else
                        reader.Skip();
                    break;
                case "paramsize":
                    if (reader.TokenType == JsonTokenType.String)
                        m.ParamSize = (reader.GetString() ?? string.Empty).Trim();
                    else
                        reader.Skip();
                    break;
                case "contextlength":
                case "nativecontextlength":
                    if (reader.TokenType == JsonTokenType.Number && reader.TryGetInt32(out int ctx))
                        m.ContextLength = ctx;
                    else
                        reader.Skip();
                    break;
                default:
                    reader.Skip();
                    break;
            }
        }
        return m;
    }

    public override void Write(Utf8JsonWriter writer, NodeActiveModelTelemetry? value, JsonSerializerOptions options)
    {
        if (value == null)
        {
            writer.WriteNullValue();
            return;
        }
        writer.WriteStartObject();
        writer.WriteString("tag", value.Tag ?? string.Empty);
        if (value.Loaded.HasValue) writer.WriteBoolean("loaded", value.Loaded.Value);
        if (!string.IsNullOrWhiteSpace(value.State)) writer.WriteString("state", value.State);
        writer.WriteString("engineMode", NodeApplianceFormatting.NormalizeEngineMode(value.EngineMode, value.Tag));
        if (value.VramUsedMb.HasValue) writer.WriteNumber("vramUsedMb", value.VramUsedMb.Value);
        if (value.VramTotalMb.HasValue) writer.WriteNumber("vramTotalMb", value.VramTotalMb.Value);
        if (value.TokensPerSec.HasValue) writer.WriteNumber("tokensPerSec", value.TokensPerSec.Value);
        if (!string.IsNullOrWhiteSpace(value.Quant)) writer.WriteString("quant", value.Quant);
        if (!string.IsNullOrWhiteSpace(value.ParamSize)) writer.WriteString("paramSize", value.ParamSize);
        if (value.ContextLength.HasValue) writer.WriteNumber("contextLength", value.ContextLength.Value);
        writer.WriteEndObject();
    }
}

public sealed record NodeGpuTrackInfo(
    string Track,
    string Backend,
    string Architecture,
    string ComputeCapability,
    string BadgeText,
    string DetailText,
    bool IsCuda,
    bool IsCpuFallback,
    bool IsStandbyProbe);

public sealed record NodeClusterRoleInfo(
    NodeClusterRoleKind Kind,
    string BadgeText,
    string DetailText,
    string LinkLeaseBadgeText,
    int EffectiveLeaseTtlSec,
    bool IsHealthyActive,
    bool IsErrorOrOffline);

public sealed record NodeResolvedModelTelemetry(
    string ModelTag,
    NodeModelLoadState LoadState,
    string LoadStateBadge,
    string EngineMode,
    double? VramUsedMb,
    double? VramTotalMb,
    double? TokensPerSec,
    string SummaryLine);

public sealed class NodeApplianceStatus
{
    private NodeCoordinatorInfo _coordinator = new();
    private NodeNetworkInfo _network = new();
    private NodeGpuMetrics _gpu = new();
    private List<NodeStorageDrive> _drives = new();
    private NodeServerModeStatus _serverMode = new();

    public int SchemaVersion { get; set; } = 1;
    public string NodeId { get; set; } = string.Empty;
    public string MachineName { get; set; } = Environment.MachineName;
    public bool DaemonOnline { get; set; }
    public string DaemonVersion { get; set; } = "8.2.0";
    public string DaemonUrl { get; set; } = "http://127.0.0.1:11438";
    public NodeOperatingState OperatingState { get; set; } = NodeOperatingState.Standby;
    public double RamTotalMb { get; set; }
    public double RamUsedMb { get; set; }
    public double RamFreeMb { get; set; }
    public NodeCoordinatorInfo Coordinator { get => _coordinator; set => _coordinator = value ?? new(); }
    public NodeNetworkInfo Network { get => _network; set => _network = value ?? new(); }
    public NodeGpuMetrics Gpu { get => _gpu; set => _gpu = value ?? new(); }
    public List<NodeStorageDrive> Drives { get => _drives; set => _drives = value ?? new(); }
    public NodeActiveLease? ActiveLease { get; set; }
    public NodeServerModeStatus ServerMode { get => _serverMode; set => _serverMode = value ?? new(); }

    public string WorkerPhase { get; set; } = "idle";
    public string? WorkerError { get; set; }
    public string AssignedTrainingTier { get; set; } = string.Empty;
    public string AssignedInferenceRole { get; set; } = string.Empty;
    public double ThroughputMetric { get; set; }
    public double EstimatedBandwidthMbps { get; set; }
    public double? LastRttMs { get; set; }
    public string DeviceSlotId { get; set; } = string.Empty;
    public string ObservedPeerIp { get; set; } = string.Empty;
    public string CoordinatorRouteIp { get; set; } = string.Empty;
    public double? ModelCacheCapGb { get; set; }

    private string _nodeMode = string.Empty;
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public string NodeMode { get => _nodeMode; set => _nodeMode = value ?? string.Empty; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("node_mode"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? NodeModeSnake { get => null; set { if (!string.IsNullOrWhiteSpace(value) && string.IsNullOrWhiteSpace(_nodeMode)) _nodeMode = value; } }

    private string _clusterRole = string.Empty;
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)]
    public string ClusterRole { get => _clusterRole; set => _clusterRole = value ?? string.Empty; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("cluster_role"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ClusterRoleSnake { get => null; set { if (!string.IsNullOrWhiteSpace(value) && string.IsNullOrWhiteSpace(_clusterRole)) _clusterRole = value; } }

    public bool TrainingCapable { get; set; }
    public bool TrainingActive { get; set; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? TrainingRole { get; set; }
    public int TrainingRound { get; set; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? TrainingBaseModel { get; set; }

    private NodeActiveModelTelemetry? _activeModel;
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public NodeActiveModelTelemetry? ActiveModel { get => _activeModel; set => _activeModel = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("active_model"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public NodeActiveModelTelemetry? ActiveModelSnake { get => null; set { if (value != null && _activeModel == null) _activeModel = value; } }

    private string? _activeModelTag;
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ActiveModelTag { get => _activeModelTag; set => _activeModelTag = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("active_model_tag"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ActiveModelTagSnake { get => null; set { if (!string.IsNullOrWhiteSpace(value) && string.IsNullOrWhiteSpace(_activeModelTag)) _activeModelTag = value; } }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("modelTag"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ModelTagAlias { get => null; set { if (!string.IsNullOrWhiteSpace(value) && string.IsNullOrWhiteSpace(_activeModelTag)) _activeModelTag = value; } }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("model_tag"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ModelTagSnakeAlias { get => null; set { if (!string.IsNullOrWhiteSpace(value) && string.IsNullOrWhiteSpace(_activeModelTag)) _activeModelTag = value; } }

    private bool? _modelLoaded;
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? ModelLoaded { get => _modelLoaded; set => _modelLoaded = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("model_loaded"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? ModelLoadedSnake { get => null; set { if (value.HasValue && !_modelLoaded.HasValue) _modelLoaded = value; } }

    private string? _engineMode;
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? EngineMode { get => _engineMode; set => _engineMode = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("engine_mode"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? EngineModeSnake { get => null; set { if (!string.IsNullOrWhiteSpace(value) && string.IsNullOrWhiteSpace(_engineMode)) _engineMode = value; } }

    private double? _measuredTokPerSec;
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? MeasuredTokPerSec { get => _measuredTokPerSec; set => _measuredTokPerSec = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("measured_tok_per_sec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? MeasuredTokPerSecSnake { get => null; set { if (value.HasValue && !_measuredTokPerSec.HasValue) _measuredTokPerSec = value; } }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("tokensPerSec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? TokensPerSecAlias { get => null; set { if (value.HasValue && !_measuredTokPerSec.HasValue) _measuredTokPerSec = value; } }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("tokens_per_sec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? TokensPerSecSnakeAlias { get => null; set { if (value.HasValue && !_measuredTokPerSec.HasValue) _measuredTokPerSec = value; } }

    private int _leaseTtlSec = 12;
    public int LeaseTtlSec { get => _leaseTtlSec; set => _leaseTtlSec = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("lease_ttl_sec"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LeaseTtlSecSnake { get => null; set { if (value.HasValue) _leaseTtlSec = value.Value; } }

    private string? _syncCoupling;
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? SyncCoupling { get => _syncCoupling; set => _syncCoupling = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("sync_coupling"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? SyncCouplingSnake { get => null; set { if (value != null && _syncCoupling == null) _syncCoupling = value; } }

    private bool? _asyncReplica;
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? AsyncReplica { get => _asyncReplica; set => _asyncReplica = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("async_replica"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? AsyncReplicaSnake { get => null; set { if (value.HasValue && !_asyncReplica.HasValue) _asyncReplica = value; } }

    private int? _lastStalenessTau;
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LastStalenessTau { get => _lastStalenessTau; set => _lastStalenessTau = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("last_staleness_tau"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LastStalenessTauSnake { get => null; set { if (value.HasValue && !_lastStalenessTau.HasValue) _lastStalenessTau = value; } }

    private double? _deltaCompressionRatio;
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? DeltaCompressionRatio { get => _deltaCompressionRatio; set => _deltaCompressionRatio = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("delta_compression_ratio"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? DeltaCompressionRatioSnake { get => null; set { if (value.HasValue && !_deltaCompressionRatio.HasValue) _deltaCompressionRatio = value; } }

    private double? _monotonicSpeedupPct;
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? MonotonicSpeedupPct { get => _monotonicSpeedupPct; set => _monotonicSpeedupPct = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("monotonic_speedup_pct"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? MonotonicSpeedupPctSnake { get => null; set { if (value.HasValue && !_monotonicSpeedupPct.HasValue) _monotonicSpeedupPct = value; } }

    private double? _goodputMbps;
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? GoodputMbps { get => _goodputMbps; set => _goodputMbps = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("goodput_mbps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? GoodputMbpsSnake { get => null; set { if (value.HasValue && !_goodputMbps.HasValue) _goodputMbps = value; } }

    private string? _autoReroutedReason;
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? AutoReroutedReason { get => _autoReroutedReason; set => _autoReroutedReason = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("auto_rerouted_reason"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? AutoReroutedReasonSnake { get => null; set { if (value != null && _autoReroutedReason == null) _autoReroutedReason = value; } }

    private NodeStrataTrainingTelemetry? _strataTraining;
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public NodeStrataTrainingTelemetry? StrataTraining { get => _strataTraining; set => _strataTraining = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("strata_training"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public NodeStrataTrainingTelemetry? StrataTrainingSnake { get => null; set { if (value != null && _strataTraining == null) _strataTraining = value; } }

    private NodeGpuCapabilities? _gpuCapabilities;
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public NodeGpuCapabilities? GpuCapabilities { get => _gpuCapabilities; set => _gpuCapabilities = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("gpu_capabilities"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public NodeGpuCapabilities? GpuCapabilitiesSnake { get => null; set { if (value != null && _gpuCapabilities == null) _gpuCapabilities = value; } }

    private NodeOfrpV2Info? _ofrpV2;
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public NodeOfrpV2Info? OfrpV2 { get => _ofrpV2; set => _ofrpV2 = value; }
    [EditorBrowsable(EditorBrowsableState.Never), JsonPropertyName("ofrp_v2"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public NodeOfrpV2Info? OfrpV2Snake { get => null; set { if (value != null && _ofrpV2 == null) _ofrpV2 = value; } }

    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ConnectionState { get; set; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ConnectionErrorKind { get; set; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? LastHeartbeatAckUtc { get; set; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ActiveCoordinatorUrl { get; set; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<string>? KnownCoordinatorEndpoints { get; set; }
    public int ConsecutiveHeartbeatFailures { get; set; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? LastSelfHealAction { get; set; }

    public string StatusMessage { get; set; } = "Cluster appliance standby";
    public string UpdatedUtc { get; set; } = DateTime.UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ");

    public static NodeApplianceStatus CreateDefaultStandby(
        string? daemonUrl = null,
        NodeNetworkInfo? detectedNetwork = null,
        string? statusMessage = null)
    {
        var net = detectedNetwork ?? new NodeNetworkInfo { TransportMode = ClusterTransportMode.Auto };
        int defaultLeaseTtl = net.LinkClass == NodeLinkClass.Wifi || net.TransportMode == ClusterTransportMode.WifiLan ? 25 : 12;
        return new NodeApplianceStatus
        {
            SchemaVersion = 1,
            MachineName = Environment.MachineName,
            DaemonOnline = false,
            DaemonVersion = "8.2.0",
            DaemonUrl = string.IsNullOrWhiteSpace(daemonUrl) ? "http://127.0.0.1:11438" : daemonUrl,
            OperatingState = NodeOperatingState.Standby,
            Network = net,
            LeaseTtlSec = defaultLeaseTtl,
            EngineMode = "oflo-engine",
            ServerMode = new NodeServerModeStatus
            {
                Enabled = true,
                Level = "Aggressive",
                Profile = "DedicatedAI",
                ClusterAppliance = true,
                Phase = "ServerModeAggressive",
                BaselineCaptured = true,
                RollbackAvailable = true
            },
            StatusMessage = statusMessage ?? "oflo-node daemon offline — standby ready (Aggressive + ClusterAppliance defaults active)",
            UpdatedUtc = DateTime.UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ")
        };
    }
}

public sealed class JoinCoordinatorRequest
{
    public string Ip { get; set; } = string.Empty;
    public string Pin { get; set; } = string.Empty;
    public ClusterTransportMode TransportMode { get; set; } = ClusterTransportMode.Auto;
    public bool AutoRejoin { get; set; } = true;
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? MonitorPort { get; set; }
}

public sealed class TransportModeRequest
{
    public ClusterTransportMode TransportMode { get; set; } = ClusterTransportMode.Auto;
}

public sealed class ServerModeActionRequest
{
    public string Action { get; set; } = "Apply";
    public string Level { get; set; } = "Aggressive";
    public bool ClusterAppliance { get; set; } = true;
    public bool DryRun { get; set; }
    public bool RevertBootTier { get; set; }
}

public sealed class NodeCommandResult
{
    public bool Ok { get; set; }
    public string Message { get; set; } = string.Empty;
    public int ExitCode { get; set; }
    public bool DryRun { get; set; }
    public int WouldKillCount { get; set; }
    public double EstimatedReclaimedMb { get; set; }
    public List<SweptProcessEntry> SweptProcesses { get; set; } = new();
    public NodeApplianceStatus? UpdatedStatus { get; set; }
}

public sealed class NodeSelfTestReport
{
    public bool Ok { get; set; }
    public string App { get; set; } = "OfloNode";
    public string Version { get; set; } = "8.2.0";
    public string ServerModeDefault { get; set; } = "Aggressive";
    public bool ClusterApplianceDefault { get; set; } = true;
    public string TransportDefault { get; set; } = "Auto";
    public string[] SupportedTransports { get; set; } =
        { "Auto", "EthernetDirect", "EthernetSwitch", "MixedLan", "WifiLan" };
    public string StatusEndpoint { get; set; } = "http://127.0.0.1:11438/oflo/node/status";
    public bool UiVerified { get; set; }
    public bool DtoParityVerified { get; set; }
    public string CheckedAtUtc { get; set; } = DateTime.UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ");
}

public static class NodeApplianceFormatting
{
    private static readonly Regex GgufShardSuffixRegex = new(
        @"-\d{5}-of-\d{5}$",
        RegexOptions.Compiled | RegexOptions.IgnoreCase);

    private static readonly Regex SmArchRegex = new(
        @"sm_?(\d{1,2})(\d)([a-z])?",
        RegexOptions.Compiled | RegexOptions.IgnoreCase);

    private static bool TryParseNormalizedIpv4(string? ipText, out IPAddress ipv4, out byte[] bytes)
    {
        ipv4 = IPAddress.None;
        bytes = Array.Empty<byte>();
        if (string.IsNullOrWhiteSpace(ipText)) return false;
        string trimmed = ipText.Trim().Trim('[', ']');
        if (!IPAddress.TryParse(trimmed, out var addr)) return false;
        if (addr.IsIPv4MappedToIPv6) addr = addr.MapToIPv4();
        if (addr.AddressFamily != AddressFamily.InterNetwork) return false;
        ipv4 = addr;
        bytes = addr.GetAddressBytes();
        return true;
    }

    public static bool AllowsWiredLinkLocal(ClusterTransportMode mode) =>
        mode != ClusterTransportMode.WifiLan;

    public static bool IsLoopbackIp(string? ipText)
    {
        if (string.IsNullOrWhiteSpace(ipText)) return false;
        string trimmed = ipText.Trim().Trim('[', ']');
        if (trimmed.Equals("localhost", StringComparison.OrdinalIgnoreCase)) return true;
        if (!IPAddress.TryParse(trimmed, out var addr)) return false;
        if (addr.IsIPv4MappedToIPv6) addr = addr.MapToIPv4();
        return IPAddress.IsLoopback(addr);
    }

    public static bool IsTailscaleCgnatIp(string? ipText)
    {
        if (!TryParseNormalizedIpv4(ipText, out _, out byte[] b)) return false;
        return b[0] == 100 && b[1] >= 64 && b[1] <= 127;
    }

    public static bool IsEthernetDirectLinkLocalIp(string? ipText)
    {
        if (!TryParseNormalizedIpv4(ipText, out _, out byte[] b)) return false;
        // RFC 3927 169.254.0.0/16 (exclude .0.0 network, .255.255 broadcast, and 169.254.169.254 cloud IMDS)
        return b[0] == 169
            && b[1] == 254
            && !(b[2] == 0 && b[3] == 0)
            && !(b[2] == 255 && b[3] == 255)
            && !(b[2] == 169 && b[3] == 254);
    }

    public static bool IsIcsDirectEthernetIp(string? ipText)
    {
        if (!TryParseNormalizedIpv4(ipText, out _, out byte[] b)) return false;
        return b[0] == 192 && b[1] == 168 && b[2] == 137 && b[3] is > 0 and < 255;
    }

    public static bool IsRfc1918Ip(string? ipText)
    {
        if (!TryParseNormalizedIpv4(ipText, out _, out byte[] b)) return false;
        if (b[0] == 10) return true;
        if (b[0] == 172 && b[1] >= 16 && b[1] <= 31) return true;
        if (b[0] == 192 && b[1] == 168) return true;
        return false;
    }

    public static bool IsTrustedClusterLanIp(string? ipText, NodeLinkClass linkClass)
    {
        if (!TryParseNormalizedIpv4(ipText, out _, out byte[] b)) return false;

        // Explicitly reject CGNAT / Tailscale 100.64.0.0/10
        if (b[0] == 100 && b[1] >= 64 && b[1] <= 127) return false;

        if (IsRfc1918Ip(ipText)) return true;

        // Allow RFC 3927 169.254.0.0/16 exclusively on physical wired Ethernet adapters
        if (linkClass == NodeLinkClass.WiredEthernet && IsEthernetDirectLinkLocalIp(ipText))
        {
            return true;
        }
        return false;
    }

    /// <summary>
    /// Extracts a clean host/IP and optional port from pasted coordinator inputs like
    /// <c>169.254.42.10</c>, <c>169.254.42.10:11435</c>, <c>http://192.168.137.1:11435</c>,
    /// or <c>169.254.42.10:11435 (Ethernet · 2.5 Gbps)</c>.
    /// </summary>
    public static void ExtractHostAndOptionalPort(string? raw, out string hostPart, out int? port)
    {
        hostPart = string.Empty;
        port = null;
        string s = (raw ?? string.Empty).Trim();
        if (string.IsNullOrEmpty(s)) return;

        if (s.StartsWith("http://", StringComparison.OrdinalIgnoreCase))
            s = s[7..];
        else if (s.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
            s = s[8..];

        int slashIdx = s.IndexOf('/');
        if (slashIdx >= 0) s = s[..slashIdx];

        int wsIdx = s.IndexOfAny(new[] { ' ', '\t', '\r', '\n', '(' });
        if (wsIdx >= 0) s = s[..wsIdx];

        s = s.Trim();
        if (s.StartsWith("[", StringComparison.Ordinal))
        {
            int closeIdx = s.IndexOf(']');
            if (closeIdx > 1)
            {
                hostPart = s[1..closeIdx].Trim();
                if (closeIdx + 2 < s.Length && s[closeIdx + 1] == ':'
                    && int.TryParse(s[(closeIdx + 2)..], NumberStyles.None, CultureInfo.InvariantCulture, out int bracketPort)
                    && bracketPort is >= 1 and <= 65535)
                {
                    port = bracketPort;
                }
                return;
            }
        }

        int colonIdx = s.IndexOf(':');
        if (colonIdx > 0 && s.IndexOf(':', colonIdx + 1) < 0)
        {
            string h = s[..colonIdx].Trim();
            string p = s[(colonIdx + 1)..].Trim();
            if (int.TryParse(p, NumberStyles.None, CultureInfo.InvariantCulture, out int parsedPort)
                && parsedPort is >= 1 and <= 65535)
            {
                hostPart = h;
                port = parsedPort;
                return;
            }
        }

        hostPart = s;
    }

    /// <summary>
    /// Validates a Main Server PC Coordinator IP for pairing/join requests.
    /// Permits RFC1918 in all modes and direct-Ethernet <c>169.254.0.0/16</c> in all wired-capable modes
    /// (<c>Auto</c>, <c>EthernetDirect</c>, <c>EthernetSwitch</c>, <c>MixedLan</c>), never falsely
    /// rejecting <c>169.254.x.x</c> on direct Ethernet while strictly blocking Tailscale <c>100.64.0.0/10</c>,
    /// loopback, and public IPs.
    /// </summary>
    public static bool TryValidateCoordinatorJoinIp(
        string? rawInput,
        ClusterTransportMode transportMode,
        out string normalizedIp,
        out int? monitorPort,
        out string error)
    {
        normalizedIp = string.Empty;
        monitorPort = null;
        error = string.Empty;

        ExtractHostAndOptionalPort(rawInput, out string hostPart, out int? parsedPort);
        // Ignore daemon/router ports (:11438/:11434) pasted accidentally so /pair/claim defaults to :11435
        monitorPort = parsedPort is int pp && pp != 11438 && pp != 11434 ? pp : null;

        if (string.IsNullOrWhiteSpace(hostPart))
        {
            error = "Enter a Main Server PC LAN IP (RFC1918 or direct Ethernet 169.254.x.x).";
            return false;
        }
        if (IsLoopbackIp(hostPart))
        {
            error = $"Rejected Coordinator IP '{hostPart}'. Loopback cannot be used to pair with a remote Main Server PC.";
            return false;
        }
        if (!TryParseNormalizedIpv4(hostPart, out var ipv4, out _))
        {
            error = $"Rejected Coordinator IP '{hostPart}'. Must be a valid private IPv4 address (RFC1918 or wired 169.254.0.0/16).";
            return false;
        }
        string canonical = ipv4.ToString();
        if (IsTailscaleCgnatIp(canonical))
        {
            error = $"Rejected Tailscale/CGNAT IP '{canonical}' (100.64.0.0/10). Use a private RFC1918 LAN or direct Ethernet 169.254.x.x IP.";
            return false;
        }
        bool allowLinkLocal = AllowsWiredLinkLocal(transportMode);
        if (IsRfc1918Ip(canonical) || (allowLinkLocal && IsEthernetDirectLinkLocalIp(canonical)))
        {
            normalizedIp = canonical;
            return true;
        }
        error = allowLinkLocal
            ? $"Rejected Coordinator IP '{canonical}'. Must be RFC1918 private LAN or wired Ethernet Direct 169.254.0.0/16 (public/CGNAT rejected)."
            : $"Rejected Coordinator IP '{canonical}'. Wi-Fi LAN mode requires an RFC1918 private LAN IP (switch to Auto or Ethernet Direct for 169.254.0.0/16).";
        return false;
    }

    /// <summary>
    /// Validates a supervisor base URL (e.g. <c>http://127.0.0.1:11438</c>, <c>http://169.254.42.10:11438</c>,
    /// or <c>http://192.168.1.50:11438</c>). Permits loopback, RFC1918, and direct-Ethernet <c>169.254.0.0/16</c>
    /// while strictly rejecting Tailscale/CGNAT <c>100.64.0.0/10</c>, public IPs, and untrusted external hosts.
    /// </summary>
    public static bool TryValidateSupervisorEndpoint(
        string? rawUrl,
        ClusterTransportMode transportMode,
        out string normalizedBaseUrl,
        out string error)
    {
        normalizedBaseUrl = string.Empty;
        error = string.Empty;
        string trimmed = (rawUrl ?? string.Empty).Trim();
        if (string.IsNullOrEmpty(trimmed))
        {
            error = "Supervisor endpoint URL is empty.";
            return false;
        }
        if (!Uri.TryCreate(trimmed, UriKind.Absolute, out var uri)
            || (!uri.Scheme.Equals(Uri.UriSchemeHttp, StringComparison.OrdinalIgnoreCase)
                && !uri.Scheme.Equals(Uri.UriSchemeHttps, StringComparison.OrdinalIgnoreCase))
            || string.IsNullOrWhiteSpace(uri.Host)
            || uri.Port is < 1 or > 65535)
        {
            error = $"Invalid supervisor endpoint URL '{trimmed}'.";
            return false;
        }

        string host = uri.Host.Trim('[', ']');
        if (IsLoopbackIp(host))
        {
            normalizedBaseUrl = trimmed.TrimEnd('/');
            return true;
        }
        if (!TryParseNormalizedIpv4(host, out var ipv4, out _))
        {
            error = $"Rejected supervisor endpoint host '{host}'. Only loopback, RFC1918 LAN, or wired 169.254.0.0/16 IPv4 addresses are allowed.";
            return false;
        }
        string canonical = ipv4.ToString();
        if (IsTailscaleCgnatIp(canonical))
        {
            error = $"Rejected Tailscale/CGNAT supervisor endpoint '{canonical}' (100.64.0.0/10).";
            return false;
        }
        bool allowLinkLocal = AllowsWiredLinkLocal(transportMode);
        if (IsRfc1918Ip(canonical) || (allowLinkLocal && IsEthernetDirectLinkLocalIp(canonical)))
        {
            normalizedBaseUrl = $"{uri.Scheme}://{canonical}:{uri.Port}";
            return true;
        }
        error = $"Rejected untrusted supervisor endpoint '{canonical}'. Only loopback, RFC1918 private LAN, or wired Ethernet Direct 169.254.0.0/16 is permitted.";
        return false;
    }

    public static bool IsTrustedSupervisorEndpoint(
        string? rawUrl,
        ClusterTransportMode transportMode = ClusterTransportMode.Auto)
        => TryValidateSupervisorEndpoint(rawUrl, transportMode, out _, out _);

    public static int ResolveEffectiveLeaseTtlSec(NodeApplianceStatus? status)
    {
        if (status == null) return 12;
        if (status.ActiveLease?.LeaseTtlSec is int leaseTtl && leaseTtl > 0)
            return leaseTtl;
        bool isWifi = status.Network.LinkClass == NodeLinkClass.Wifi
            || status.Network.TransportMode == ClusterTransportMode.WifiLan;
        if (isWifi)
            return status.LeaseTtlSec > 12 ? status.LeaseTtlSec : 25;
        return status.LeaseTtlSec > 0 ? status.LeaseTtlSec : 12;
    }

    public static bool IsRpcDaemonExpected(NodeApplianceStatus? status)
    {
        if (status == null || !status.DaemonOnline) return false;
        string phase = (status.WorkerPhase ?? string.Empty).Trim().ToLowerInvariant();
        if (phase is "rpc_serving" or "rpcserving")
            return true;
        if (status.ActiveLease != null && status.ActiveLease.RpcPort > 0)
        {
            string roleNorm = (status.ActiveLease.Role ?? string.Empty)
                .Trim()
                .Replace("-", "")
                .Replace("_", "")
                .Replace(" ", "")
                .ToLowerInvariant();
            if (roleNorm is "backbone" or "activebackbone" or "rpcworker" or "rpcbackend" or "rpcbackbone" or "rpc")
                return true;
        }
        return false;
    }

    /// <summary>
    /// Synchronizes additive GPU capability, active model, engine mode, and lease fields after
    /// deserializing a status payload from <c>oflo-node</c>.
    /// </summary>
    public static void NormalizeParsedStatus(NodeApplianceStatus status, string? daemonUrl = null)
    {
        if (status == null) return;
        status.Coordinator ??= new NodeCoordinatorInfo();
        status.Network ??= new NodeNetworkInfo();
        status.Gpu ??= new NodeGpuMetrics();
        status.Drives ??= new List<NodeStorageDrive>();
        status.ServerMode ??= new NodeServerModeStatus();
        if (!string.IsNullOrWhiteSpace(daemonUrl))
            status.DaemonUrl = daemonUrl;

        // Sanitize non-finite GPU / RAM numbers so WPF ProgressBars never see NaN/Infinity
        if (!double.IsFinite(status.Gpu.VramTotalMb) || status.Gpu.VramTotalMb < 0) status.Gpu.VramTotalMb = 0;
        if (!double.IsFinite(status.Gpu.VramUsedMb) || status.Gpu.VramUsedMb < 0) status.Gpu.VramUsedMb = 0;
        if (!double.IsFinite(status.Gpu.VramFreeMb) || status.Gpu.VramFreeMb < 0) status.Gpu.VramFreeMb = 0;
        if (!double.IsFinite(status.RamTotalMb) || status.RamTotalMb < 0) status.RamTotalMb = 0;
        if (!double.IsFinite(status.RamUsedMb) || status.RamUsedMb < 0) status.RamUsedMb = 0;
        if (!double.IsFinite(status.RamFreeMb) || status.RamFreeMb < 0) status.RamFreeMb = 0;

        // Backfill GPU metrics from gpuCapabilities when primary gpu object has zero/missing VRAM
        if (status.GpuCapabilities is { } caps)
        {
            ulong capTotal = caps.TotalVramMb > 0 ? caps.TotalVramMb : caps.TotalVramMib;
            ulong capFree = caps.FreeVramMb > 0 ? caps.FreeVramMb : caps.FreeVramMib;
            if (status.Gpu.VramTotalMb <= 0 && capTotal > 0)
            {
                status.Gpu.VramTotalMb = capTotal;
                status.Gpu.VramFreeMb = capFree;
                status.Gpu.VramUsedMb = capTotal >= capFree ? (capTotal - capFree) : 0;
                if (!string.IsNullOrWhiteSpace(caps.DeviceName)
                    && !caps.DeviceName.Equals("CPU", StringComparison.OrdinalIgnoreCase))
                {
                    status.Gpu.Available = true;
                    if (string.IsNullOrWhiteSpace(status.Gpu.Name))
                        status.Gpu.Name = caps.DeviceName;
                }
            }
            if (string.IsNullOrWhiteSpace(caps.DeviceName) && !string.IsNullOrWhiteSpace(status.Gpu.Name))
                caps.DeviceName = status.Gpu.Name;
        }

        if (status.Gpu.VramTotalMb > 0 && status.Gpu.VramUsedMb <= 0 && status.Gpu.VramFreeMb > 0 && status.Gpu.VramFreeMb <= status.Gpu.VramTotalMb)
        {
            status.Gpu.VramUsedMb = status.Gpu.VramTotalMb - status.Gpu.VramFreeMb;
        }
        if (status.RamTotalMb > 0 && status.RamUsedMb <= 0 && status.RamFreeMb > 0 && status.RamFreeMb <= status.RamTotalMb)
        {
            status.RamUsedMb = status.RamTotalMb - status.RamFreeMb;
        }

        // Guard lease TTL against zero/negative wire defaults
        status.LeaseTtlSec = ResolveEffectiveLeaseTtlSec(status);
    }

    public static string FormatLinkClassLabel(NodeNetworkInfo? network)
    {
        if (network == null) return "Unknown";
        return network.LinkClass switch
        {
            NodeLinkClass.WiredEthernet when network.IsEthernetDirectLinkLocal => "Direct Ethernet 169.254/16",
            NodeLinkClass.WiredEthernet when network.IsEthernetDirectIcs => "Direct Ethernet ICS",
            NodeLinkClass.WiredEthernet => "Wired Ethernet",
            NodeLinkClass.Wifi => "Wi-Fi",
            NodeLinkClass.Loopback => "Loopback",
            _ => "Detecting"
        };
    }

    public static string FormatNetworkDetailsLine(NodeApplianceStatus? status)
    {
        if (status == null)
            return "NIC: probing... | IP: -- | Direct Ethernet cable supports 169.254.0.0/16";

        var net = status.Network ?? new NodeNetworkInfo();
        string adapter = string.IsNullOrWhiteSpace(net.AdapterName)
            ? (net.LinkClass == NodeLinkClass.WiredEthernet ? "Ethernet" : net.LinkClass == NodeLinkClass.Wifi ? "Wi-Fi" : "probing...")
            : net.AdapterName.Trim();
        string linkLabel = FormatLinkClassLabel(net);

        string rawIp = (net.LocalIp ?? string.Empty).Trim();
        string ipText;
        if (string.IsNullOrEmpty(rawIp))
        {
            ipText = "--";
        }
        else if (IsTailscaleCgnatIp(rawIp))
        {
            ipText = "-- (CGNAT blocked)";
        }
        else if (IsLoopbackIp(rawIp))
        {
            ipText = rawIp;
        }
        else if (IsRfc1918Ip(rawIp) || (net.LinkClass == NodeLinkClass.WiredEthernet && IsEthernetDirectLinkLocalIp(rawIp)))
        {
            ipText = rawIp;
        }
        else if (IsEthernetDirectLinkLocalIp(rawIp))
        {
            // Direct-Ethernet 169.254/16 is strictly valid only on physical wired Ethernet
            ipText = net.LinkClass == NodeLinkClass.Wifi ? "-- (169.254 blocked on Wi-Fi)" : rawIp;
        }
        else
        {
            ipText = "-- (public IP blocked)";
        }

        double? effRtt = status.LastRttMs ?? status.ActiveLease?.LastRttMs ?? net.RttMs;
        string rttText = effRtt is double r && double.IsFinite(r) && r >= 0
            ? string.Create(CultureInfo.InvariantCulture, $"{r:0.0} ms")
            : "--";
        string speedText = net.LinkSpeedMbps > 0 && double.IsFinite(net.LinkSpeedMbps)
            ? (net.LinkSpeedMbps >= 1000
                ? string.Create(CultureInfo.InvariantCulture, $"{net.LinkSpeedMbps / 1000.0:0.#} Gbps")
                : string.Create(CultureInfo.InvariantCulture, $"{net.LinkSpeedMbps:0.#} Mbps"))
            : "detecting";

        string routeIp = !string.IsNullOrWhiteSpace(status.CoordinatorRouteIp)
            ? status.CoordinatorRouteIp.Trim()
            : (status.ActiveLease?.CoordinatorRouteIp ?? string.Empty).Trim();
        string routeSuffix = !string.IsNullOrEmpty(routeIp) && !IsTailscaleCgnatIp(routeIp)
            ? $" | Route: {routeIp}"
            : string.Empty;

        int effTtl = ResolveEffectiveLeaseTtlSec(status);
        string linkNote = net.LinkClass == NodeLinkClass.Wifi || net.TransportMode == ClusterTransportMode.WifiLan
            ? $"Lease: {effTtl}s (Wi-Fi bounded-async)"
            : (net.IsEthernetDirectLinkLocal
                ? $"Lease: {effTtl}s (Wired Direct 169.254/16)"
                : $"Lease: {effTtl}s (Wired LAN · 169.254/16 direct ready)");

        return $"NIC: {adapter} ({linkLabel}) | IP: {ipText} | Link: {speedText} | RTT: {rttText}{routeSuffix} | {linkNote}";
    }

    public static NodeGpuTrackInfo ResolveGpuTrack(NodeApplianceStatus? status)
    {
        var caps = status?.GpuCapabilities;
        var gpu = status?.Gpu;
        bool daemonOnline = status?.DaemonOnline == true;

        string gpuName = !string.IsNullOrWhiteSpace(gpu?.Name)
            ? gpu!.Name.Trim()
            : (caps?.DeviceName ?? string.Empty).Trim();
        bool hasGpuName = !string.IsNullOrWhiteSpace(gpuName)
            && !gpuName.Equals("CPU", StringComparison.OrdinalIgnoreCase)
            && !gpuName.Equals("none", StringComparison.OrdinalIgnoreCase);
        bool gpuAvailable = gpu?.Available == true || (hasGpuName && (caps?.TotalVramMb > 0 || caps?.TotalVramMib > 0 || gpu?.VramTotalMb > 0));

        string precisionSummary = BuildPrecisionSummary(caps);
        string forced = (caps?.ForcedTrack ?? string.Empty).Trim().ToLowerInvariant();
        if (forced == "cpu")
        {
            return new NodeGpuTrackInfo("cpu", "CPU", "CPU Fallback (Forced)", "", "CPU FALLBACK", "Forced CPU execution track", false, true, false);
        }

        // 1. Explicit CUDA compute capability (smMajor / smMinor) or smArch string (e.g., sm_120a, sm_89, sm_90)
        int smMajor = caps?.SmMajor ?? 0;
        int smMinor = caps?.SmMinor ?? 0;
        string rawArch = (caps?.SmArch ?? string.Empty).Trim();
        string rawTrack = (!string.IsNullOrWhiteSpace(forced) ? forced : (caps?.SmTrack ?? caps?.ExecutionTrack ?? string.Empty)).Trim().ToLowerInvariant();
        string rawBackend = (caps?.Backend ?? string.Empty).Trim().ToLowerInvariant();

        if (smMajor == 0 && !string.IsNullOrWhiteSpace(rawArch))
        {
            var m = SmArchRegex.Match(rawArch);
            if (m.Success
                && int.TryParse(m.Groups[1].Value, NumberStyles.None, CultureInfo.InvariantCulture, out int pmaj)
                && int.TryParse(m.Groups[2].Value, NumberStyles.None, CultureInfo.InvariantCulture, out int pmin))
            {
                smMajor = pmaj;
                smMinor = pmin;
            }
        }

        if (smMajor > 0)
        {
            return BuildCudaTrackInfo(smMajor, smMinor, rawArch, rawTrack, precisionSummary);
        }

        // 2. Explicit track / backend keywords (sm120/sm100/sm90/sm89/sm8x/rocm/vulkan)
        if (!string.IsNullOrWhiteSpace(rawTrack) && rawTrack != "cpu" && rawTrack != "unknown" && rawTrack != "auto")
        {
            if (rawTrack.StartsWith("sm120", StringComparison.Ordinal) || rawTrack.StartsWith("sm_120", StringComparison.Ordinal))
                return BuildCudaTrackInfo(12, 0, rawArch, rawTrack, precisionSummary);
            if (rawTrack.StartsWith("sm100", StringComparison.Ordinal) || rawTrack.StartsWith("sm_100", StringComparison.Ordinal))
                return BuildCudaTrackInfo(10, 0, rawArch, rawTrack, precisionSummary);
            if (rawTrack.StartsWith("sm90", StringComparison.Ordinal) || rawTrack.StartsWith("sm_90", StringComparison.Ordinal))
                return BuildCudaTrackInfo(9, 0, rawArch, rawTrack, precisionSummary);
            if (rawTrack.StartsWith("sm89", StringComparison.Ordinal) || rawTrack.StartsWith("sm_89", StringComparison.Ordinal))
                return BuildCudaTrackInfo(8, 9, rawArch, rawTrack, precisionSummary);
            if (rawTrack.StartsWith("sm86", StringComparison.Ordinal) || rawTrack.StartsWith("sm_86", StringComparison.Ordinal))
                return BuildCudaTrackInfo(8, 6, rawArch, rawTrack, precisionSummary);
            if (rawTrack.StartsWith("sm80", StringComparison.Ordinal) || rawTrack.StartsWith("sm_80", StringComparison.Ordinal))
                return BuildCudaTrackInfo(8, 0, rawArch, rawTrack, precisionSummary);
            if (rawTrack.StartsWith("sm8x", StringComparison.Ordinal) || rawTrack.StartsWith("sm_8x", StringComparison.Ordinal))
            {
                if (TryInferCudaSmFromGpuName(gpuName, out int nmaj, out int nmin))
                    return BuildCudaTrackInfo(nmaj, nmin, rawArch, "sm8x", precisionSummary);
                string detail = string.IsNullOrEmpty(precisionSummary) ? "CUDA sm8x execution track" : $"CUDA sm8x · {precisionSummary}";
                return new NodeGpuTrackInfo("sm8x", "CUDA", "Ampere/Ada", "", "SM8X · CUDA", detail, true, false, false);
            }
            if (rawTrack.StartsWith("sm75", StringComparison.Ordinal) || rawTrack.StartsWith("sm_75", StringComparison.Ordinal))
                return BuildCudaTrackInfo(7, 5, rawArch, rawTrack, precisionSummary);
            if (rawTrack.Contains("rocm") || rawTrack.Contains("hip") || rawTrack.StartsWith("gfx", StringComparison.Ordinal))
                return new NodeGpuTrackInfo("rocm", "ROCm", "AMD ROCm", rawTrack.StartsWith("gfx", StringComparison.Ordinal) ? rawTrack : "", "ROCM · AMD", $"AMD ROCm GPU ({(string.IsNullOrEmpty(gpuName) ? rawTrack : gpuName)})", false, false, false);
            if (rawTrack.Contains("vulkan") || rawTrack == "vk")
                return new NodeGpuTrackInfo("vulkan", "Vulkan", "Vulkan", "", "VULKAN · GPU", $"Vulkan GPU compute ({(string.IsNullOrEmpty(gpuName) ? "GPU" : gpuName)})", false, false, false);
        }

        if (rawBackend.Contains("rocm") || rawBackend.Contains("hip"))
            return new NodeGpuTrackInfo("rocm", "ROCm", "AMD ROCm", "", "ROCM · AMD", $"AMD ROCm GPU ({(string.IsNullOrEmpty(gpuName) ? "AMD" : gpuName)})", false, false, false);
        if (rawBackend.Contains("vulkan") || rawBackend == "vk")
            return new NodeGpuTrackInfo("vulkan", "Vulkan", "Vulkan", "", "VULKAN · GPU", $"Vulkan GPU compute ({(string.IsNullOrEmpty(gpuName) ? "GPU" : gpuName)})", false, false, false);

        // 3. GPU name inference fallback (covers RTX PRO Blackwell, AMD ROCm, Intel Arc / Vulkan, or when nvidia-smi is absent)
        if (hasGpuName)
        {
            if (TryInferCudaSmFromGpuName(gpuName, out int inferredMaj, out int inferredMin))
                return BuildCudaTrackInfo(inferredMaj, inferredMin, rawArch, rawTrack, precisionSummary);

            string lower = gpuName.ToLowerInvariant();
            if (lower.Contains("amd") || lower.Contains("radeon") || lower.Contains("instinct") || lower.Contains("firepro") || lower.Contains("rocm"))
                return new NodeGpuTrackInfo("rocm", "ROCm", "AMD ROCm", "", "ROCM · AMD", $"AMD ROCm GPU ({gpuName})", false, false, false);
            if (lower.Contains("intel") || lower.Contains("arc") || lower.Contains("vulkan") || gpuAvailable)
                return new NodeGpuTrackInfo("vulkan", "Vulkan", "Vulkan", "", "VULKAN · GPU", $"Vulkan GPU compute ({gpuName})", false, false, false);
        }

        if (!daemonOnline && !gpuAvailable && caps == null)
            return new NodeGpuTrackInfo("standby", "Standby", "Probing", "", "GPU · STANDBY", "Awaiting local daemon GPU capability probe", false, false, true);

        return new NodeGpuTrackInfo("cpu", "CPU", "CPU Fallback", "", "CPU FALLBACK", "No compatible GPU detected — CPU execution track", false, true, false);
    }

    private static NodeGpuTrackInfo BuildCudaTrackInfo(int smMajor, int smMinor, string rawArch, string rawTrack, string precisionSummary)
    {
        string track;
        string archName;
        if (smMajor >= 12)
        {
            track = "sm120";
            archName = "Blackwell";
        }
        else if (smMajor == 10)
        {
            track = "sm100";
            archName = "Blackwell";
        }
        else if (smMajor == 9)
        {
            track = "sm90";
            archName = "Hopper";
        }
        else if (smMajor == 8 && smMinor >= 9)
        {
            track = "sm89";
            archName = "Ada";
        }
        else if (smMajor == 8)
        {
            track = "sm8x";
            archName = "Ampere";
        }
        else if (smMajor == 7 && smMinor >= 5)
        {
            track = "sm75";
            archName = "Turing";
        }
        else
        {
            track = $"sm{smMajor}{smMinor}";
            archName = "CUDA";
        }

        string cc = $"{smMajor}.{smMinor}";
        string archToken = !string.IsNullOrWhiteSpace(rawArch) ? rawArch : $"sm_{smMajor}{smMinor}";
        string fatbinSuffix = rawTrack.Equals("sm8x", StringComparison.OrdinalIgnoreCase) && track is "sm89" or "sm90"
            ? " [sm8x]"
            : string.Empty;
        string badge = $"{track.ToUpperInvariant()} · {archName.ToUpperInvariant()} (CC {cc}){fatbinSuffix}";
        string detail = string.IsNullOrEmpty(precisionSummary)
            ? $"CUDA {archToken} ({archName}, CC {cc})"
            : $"CUDA {archToken} ({archName}, CC {cc}) · {precisionSummary}";
        return new NodeGpuTrackInfo(track, "CUDA", archName, cc, badge, detail, true, false, false);
    }

    private static string BuildPrecisionSummary(NodeGpuCapabilities? caps)
    {
        if (caps == null) return string.Empty;
        var flags = new List<string>(3);
        if (caps.SupportsNvfp4) flags.Add("NVFP4");
        if (caps.SupportsFp8) flags.Add("FP8");
        if (caps.SupportsBf16) flags.Add("BF16");
        return string.Join("/", flags);
    }

    private static readonly Regex AmpereShortModelRegex = new(
        @"\b(a100|a800|a6000|a5000|a4500|a4000|a40|a30|a10g|a10)\b",
        RegexOptions.Compiled | RegexOptions.IgnoreCase);

    private static readonly Regex AdaShortModelRegex = new(
        @"\b(l40s|l40|l4)\b",
        RegexOptions.Compiled | RegexOptions.IgnoreCase);

    private static bool TryInferCudaSmFromGpuName(string? gpuName, out int major, out int minor)
    {
        major = 0;
        minor = 0;
        if (string.IsNullOrWhiteSpace(gpuName)) return false;
        string lower = gpuName.ToLowerInvariant();
        if (lower.Contains("amd") || lower.Contains("radeon") || lower.Contains("instinct")
            || lower.Contains("firepro") || lower.Contains("intel") || lower.Contains("apple")
            || lower.Contains("mali") || lower.Contains("adreno"))
        {
            return false;
        }
        if (lower.Contains("b300") || lower.Contains("b200") || lower.Contains("b100") || lower.Contains("gb200"))
        {
            major = 10; minor = 0; return true;
        }
        if (lower.Contains("5090") || lower.Contains("5080") || lower.Contains("5070") || lower.Contains("5060")
            || lower.Contains("5050") || lower.Contains("blackwell") || lower.Contains("rtx pro 6000")
            || lower.Contains("rtx pro 5000") || lower.Contains("rtx pro 4500") || lower.Contains("rtx pro 4000")
            || lower.Contains("gb10"))
        {
            major = 12; minor = 0; return true;
        }
        if (lower.Contains("h200") || lower.Contains("h100") || lower.Contains("gh200") || lower.Contains("hopper"))
        {
            major = 9; minor = 0; return true;
        }
        if (lower.Contains("4090") || lower.Contains("4080") || lower.Contains("4070") || lower.Contains("4060")
            || lower.Contains("4050") || lower.Contains("ada") || AdaShortModelRegex.IsMatch(lower))
        {
            major = 8; minor = 9; return true;
        }
        if (lower.Contains("a100") || lower.Contains("a800"))
        {
            major = 8; minor = 0; return true;
        }
        if (lower.Contains("3090") || lower.Contains("3080") || lower.Contains("3070") || lower.Contains("3060")
            || lower.Contains("3050") || lower.Contains("ampere") || AmpereShortModelRegex.IsMatch(lower))
        {
            major = 8; minor = 6; return true;
        }
        if (lower.Contains("2080") || lower.Contains("2070") || lower.Contains("2060")
            || lower.Contains("1660") || lower.Contains("1650") || lower.Contains("tesla t4") || lower.Contains("turing"))
        {
            major = 7; minor = 5; return true;
        }
        return false;
    }

    public static string FormatGpuTrackBadge(NodeApplianceStatus? status)
        => ResolveGpuTrack(status).BadgeText;

    public static NodeClusterRoleInfo ResolveClusterRole(NodeApplianceStatus? status)
    {
        if (status == null)
        {
            return new NodeClusterRoleInfo(
                NodeClusterRoleKind.Offline,
                "OFFLINE",
                "Daemon offline",
                "LAN · 12s LEASE",
                12,
                false,
                true);
        }

        int leaseTtl = ResolveEffectiveLeaseTtlSec(status);
        bool isWifi = status.Network.LinkClass == NodeLinkClass.Wifi
            || status.Network.TransportMode == ClusterTransportMode.WifiLan;
        string linkLeaseBadge = isWifi
            ? $"WI-FI · {leaseTtl}s LEASE"
            : (status.Network.IsEthernetDirectLinkLocal
                ? $"DIRECT ETH 169.254 · {leaseTtl}s"
                : (status.Network.IsEthernetDirectIcs
                    ? $"DIRECT ETH ICS · {leaseTtl}s"
                    : (status.Network.LinkClass == NodeLinkClass.WiredEthernet
                        ? $"ETHERNET · {leaseTtl}s LEASE"
                        : $"LAN · {leaseTtl}s LEASE")));

        string conn = (status.ConnectionState ?? string.Empty).Trim().ToLowerInvariant();
        string phase = (status.WorkerPhase ?? string.Empty).Trim().ToLowerInvariant();
        string leaseRole = NormalizeRoleToken(status.ActiveLease?.Role);
        string infRole = NormalizeRoleToken(status.AssignedInferenceRole);
        string topRole = NormalizeRoleToken(status.ClusterRole);
        string nodeMode = NormalizeRoleToken(status.NodeMode);

        // 1. Offline / Disconnected / AuthRejected
        if (!status.DaemonOnline
            || status.OperatingState == NodeOperatingState.Offline
            || phase == "offline_solo"
            || (status.Coordinator.Paired && conn is "disconnected" or "auth_rejected"))
        {
            string detail = conn == "auth_rejected"
                ? "Pairing token rejected — re-pair required"
                : (!status.DaemonOnline ? "oflo-node daemon offline" : "Disconnected from Main Server PC");
            return new NodeClusterRoleInfo(NodeClusterRoleKind.Offline, "OFFLINE", detail, linkLeaseBadge, leaseTtl, false, true);
        }

        // 2. Worker Error
        if (!string.IsNullOrWhiteSpace(status.WorkerError) || phase == "error")
        {
            string errDetail = string.IsNullOrWhiteSpace(status.WorkerError) ? "Worker error" : status.WorkerError.Trim();
            return new NodeClusterRoleInfo(NodeClusterRoleKind.Error, "ERROR", errDetail, linkLeaseBadge, leaseTtl, false, true);
        }

        // 3. Active Inference / Cluster Worker Roles
        if (phase is "rpc_serving" or "rpcserving"
            || leaseRole is "rpcworker" or "rpcbackend" or "rpcbackbone" or "rpc")
        {
            return new NodeClusterRoleInfo(NodeClusterRoleKind.RpcWorker, "RPC WORKER", $"Serving OFRP RPC tensors (lease {leaseTtl}s)", linkLeaseBadge, leaseTtl, true, false);
        }

        if (phase is "slot_serving" or "slotserving"
            || leaseRole is "slotworker" or "slot")
        {
            return new NodeClusterRoleInfo(NodeClusterRoleKind.SlotWorker, "SLOT WORKER", $"Serving parallel inference slot (lease {leaseTtl}s)", linkLeaseBadge, leaseTtl, true, false);
        }

        if (phase is "draft_serving" or "draftserving"
            || leaseRole is "drafthelper" or "draft" or "elastichelper")
        {
            return new NodeClusterRoleInfo(NodeClusterRoleKind.DraftHelper, "DRAFT HELPER", $"Serving speculative draft tokens (lease {leaseTtl}s)", linkLeaseBadge, leaseTtl, true, false);
        }

        if (leaseRole is "backbone" or "activebackbone" or "pipelinestage")
        {
            return new NodeClusterRoleInfo(NodeClusterRoleKind.Backbone, "BACKBONE", $"Cluster backbone stage active (lease {leaseTtl}s)", linkLeaseBadge, leaseTtl, true, false);
        }

        if (status.TrainingActive
            || phase is "training" or "pulling_shard" or "uploading_delta" or "eval_offload")
        {
            return new NodeClusterRoleInfo(NodeClusterRoleKind.TrainingWorker, "TRAINING WORKER", $"Cluster training ({phase.Replace('_', ' ')})", linkLeaseBadge, leaseTtl, true, false);
        }

        // 4. Assigned inference role / explicit cluster role (when connected/ready)
        string assigned = !string.IsNullOrEmpty(infRole) ? infRole : topRole;
        if (assigned is "rpcworker" or "rpcbackend" or "rpcbackbone")
            return new NodeClusterRoleInfo(NodeClusterRoleKind.RpcWorker, "RPC WORKER", $"Assigned RPC worker (lease {leaseTtl}s)", linkLeaseBadge, leaseTtl, true, false);
        if (assigned is "slotworker")
            return new NodeClusterRoleInfo(NodeClusterRoleKind.SlotWorker, "SLOT WORKER", $"Assigned slot worker (lease {leaseTtl}s)", linkLeaseBadge, leaseTtl, true, false);
        if (assigned is "drafthelper" or "elastichelper")
            return new NodeClusterRoleInfo(NodeClusterRoleKind.DraftHelper, "DRAFT HELPER", $"Assigned draft helper (lease {leaseTtl}s)", linkLeaseBadge, leaseTtl, true, false);
        if (assigned is "backbone" or "activebackbone")
            return new NodeClusterRoleInfo(NodeClusterRoleKind.Backbone, "BACKBONE", $"Assigned backbone contributor (lease {leaseTtl}s)", linkLeaseBadge, leaseTtl, true, false);

        if (status.OperatingState == NodeOperatingState.ActiveBackbone)
            return new NodeClusterRoleInfo(NodeClusterRoleKind.Backbone, "BACKBONE", $"Cluster backbone active (lease {leaseTtl}s)", linkLeaseBadge, leaseTtl, true, false);
        if (status.OperatingState == NodeOperatingState.ElasticHelper)
            return new NodeClusterRoleInfo(NodeClusterRoleKind.DraftHelper, "DRAFT HELPER", $"Elastic draft helper active (lease {leaseTtl}s)", linkLeaseBadge, leaseTtl, true, false);

        // 5. Unpaired / Host / Standalone vs Paired Standby
        if (!status.Coordinator.Paired || assigned is "primary" or "standalone" or "standalonenode")
        {
            string detail = nodeMode == "host"
                ? "Host mode ready (unpaired — standalone local appliance)"
                : (status.OperatingState == NodeOperatingState.Paused
                    ? "Standalone node paused (Desktop Baseline)"
                    : "Standalone node ready — awaiting Main Server PC pairing");
            bool healthy = status.OperatingState != NodeOperatingState.Paused;
            return new NodeClusterRoleInfo(NodeClusterRoleKind.StandaloneNode, "STANDALONE NODE", detail, linkLeaseBadge, leaseTtl, healthy, false);
        }

        string standbyDetail = conn == "reconnecting"
            ? "Reconnecting to Main Server PC..."
            : (nodeMode == "host"
                ? $"Host mode paired — awaiting coordinator lease ({leaseTtl}s)"
                : $"Paired to Main Server PC — awaiting lease ({leaseTtl}s)");
        bool activeHealthy = conn != "reconnecting" && status.OperatingState != NodeOperatingState.Paused;
        string standbyBadge = conn == "reconnecting" ? "RECONNECTING" : "HOST STANDBY";
        return new NodeClusterRoleInfo(NodeClusterRoleKind.HostStandby, standbyBadge, standbyDetail, linkLeaseBadge, leaseTtl, activeHealthy, false);
    }

    public static string FormatClusterRoleBadge(NodeApplianceStatus? status)
        => ResolveClusterRole(status).BadgeText;

    private static string NormalizeRoleToken(string? raw)
        => (raw ?? string.Empty).Trim().Replace("-", "").Replace("_", "").Replace(" ", "").ToLowerInvariant();

    public static string CanonicalizeModelTag(string? raw)
    {
        if (string.IsNullOrWhiteSpace(raw)) return string.Empty;
        string s = raw.Trim().Replace('\\', '/');
        string lower = s.ToLowerInvariant();
        if (lower is "unknown" or "none" or "n/a" or "default" or "oflo-node" or "cluster-model")
            return string.Empty;

        if (s.StartsWith("gguf/", StringComparison.OrdinalIgnoreCase))
        {
            string rest = s[5..].Trim('/');
            if (rest.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
                rest = rest[..^5];
            rest = GgufShardSuffixRegex.Replace(rest, string.Empty).Trim();
            return string.IsNullOrEmpty(rest) ? string.Empty : $"gguf/{rest}";
        }

        if (s.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
        {
            string fileStem = Path.GetFileNameWithoutExtension(s);
            fileStem = GgufShardSuffixRegex.Replace(fileStem, string.Empty).Trim();
            return string.IsNullOrEmpty(fileStem) ? string.Empty : $"gguf/{fileStem}";
        }

        return s;
    }

    public static string NormalizeEngineMode(string? rawMode, string? modelTag = null)
    {
        if (!string.IsNullOrWhiteSpace(modelTag)
            && modelTag.Trim().StartsWith("gguf/", StringComparison.OrdinalIgnoreCase))
        {
            return "oflo-engine";
        }

        string clean = (rawMode ?? string.Empty).Trim().ToLowerInvariant();
        return clean switch
        {
            "ollama" => "ollama",
            "" or "oflo-engine" or "oflo_engine" or "oflo" or "llama-server" or "llama_server" or "llama.cpp" or "llamacpp" or "llama" or "strata" => "oflo-engine",
            _ => "oflo-engine"
        };
    }

    public static NodeResolvedModelTelemetry ResolveActiveModelTelemetry(NodeApplianceStatus? status)
    {
        if (status == null)
        {
            return new NodeResolvedModelTelemetry(
                string.Empty,
                NodeModelLoadState.None,
                "IDLE",
                "oflo-engine",
                null,
                null,
                null,
                "ENGINE: oflo-engine · VRAM -- / -- · -- tok/s");
        }

        string candidateTag = CanonicalizeModelTag(status.ActiveModel?.Tag);
        if (string.IsNullOrEmpty(candidateTag))
            candidateTag = CanonicalizeModelTag(status.ActiveModelTag);
        if (string.IsNullOrEmpty(candidateTag))
            candidateTag = CanonicalizeModelTag(status.ActiveLease?.ModelTag);
        if (string.IsNullOrEmpty(candidateTag) && (status.TrainingActive || IsTrainingPhase(status.WorkerPhase)))
            candidateTag = CanonicalizeModelTag(status.TrainingBaseModel);

        string rawEngine = !string.IsNullOrWhiteSpace(status.ActiveModel?.EngineMode)
            ? status.ActiveModel!.EngineMode
            : status.EngineMode ?? string.Empty;
        string engineMode = NormalizeEngineMode(rawEngine, candidateTag);

        string phase = (status.WorkerPhase ?? string.Empty).Trim().ToLowerInvariant();
        string modelStateNorm = (status.ActiveModel?.State ?? string.Empty).Trim().ToLowerInvariant();
        bool hasActiveNonIdleLease = status.ActiveLease != null
            && !string.IsNullOrWhiteSpace(status.ActiveLease.Role)
            && !status.ActiveLease.Role.Equals("Idle", StringComparison.OrdinalIgnoreCase);

        NodeModelLoadState loadState;
        if (string.IsNullOrEmpty(candidateTag))
        {
            loadState = NodeModelLoadState.None;
        }
        else if (modelStateNorm is "loading" or "warming" or "syncing"
            || phase is "syncing_model" or "pulling_shard")
        {
            loadState = NodeModelLoadState.Loading;
        }
        else if (status.ActiveModel?.Loaded == true
            || status.ModelLoaded == true
            || modelStateNorm is "loaded" or "ready" or "serving" or "active"
            || phase is "rpc_serving" or "slot_serving" or "draft_serving" or "training"
            || hasActiveNonIdleLease)
        {
            loadState = NodeModelLoadState.Loaded;
        }
        else
        {
            loadState = NodeModelLoadState.Standby;
        }

        string loadBadge = loadState switch
        {
            NodeModelLoadState.Loaded => "LOADED",
            NodeModelLoadState.Loading => "LOADING",
            NodeModelLoadState.Standby => "STANDBY",
            _ => "NO MODEL"
        };

        double? vramUsed = null;
        double? vramTotal = null;
        if (status.ActiveModel?.VramTotalMb is double amt && double.IsFinite(amt) && amt > 0)
        {
            vramTotal = amt;
            vramUsed = status.ActiveModel.VramUsedMb is double amu && double.IsFinite(amu) && amu >= 0 ? amu : null;
        }
        if (!vramTotal.HasValue && status.Gpu.VramTotalMb > 0 && double.IsFinite(status.Gpu.VramTotalMb))
        {
            vramTotal = status.Gpu.VramTotalMb;
            vramUsed = double.IsFinite(status.Gpu.VramUsedMb) && status.Gpu.VramUsedMb >= 0 ? status.Gpu.VramUsedMb : 0;
        }
        if (!vramTotal.HasValue && status.GpuCapabilities != null)
        {
            ulong capTot = status.GpuCapabilities.TotalVramMb > 0 ? status.GpuCapabilities.TotalVramMb : status.GpuCapabilities.TotalVramMib;
            ulong capFree = status.GpuCapabilities.FreeVramMb > 0 ? status.GpuCapabilities.FreeVramMb : status.GpuCapabilities.FreeVramMib;
            if (capTot > 0)
            {
                vramTotal = capTot;
                vramUsed = capTot >= capFree ? capTot - capFree : 0;
            }
        }

        double? tokPerSec = null;
        if (status.ActiveModel?.TokensPerSec is double mtps && double.IsFinite(mtps) && mtps > 0.01)
            tokPerSec = mtps;
        else if (status.MeasuredTokPerSec is double meas && double.IsFinite(meas) && meas > 0.01)
            tokPerSec = meas;
        else if (!IsTrainingPhase(phase) && double.IsFinite(status.ThroughputMetric) && status.ThroughputMetric > 0.05)
            tokPerSec = status.ThroughputMetric;

        string vramText = vramTotal is double vt && vt > 0
            ? string.Create(CultureInfo.InvariantCulture, $"VRAM {(vramUsed ?? 0) / 1024.0:0.0}/{vt / 1024.0:0.0} GB")
            : "VRAM --/-- GB";
        string tpsText = tokPerSec is double tps
            ? string.Create(CultureInfo.InvariantCulture, $"{tps:0.0} tok/s")
            : "-- tok/s";
        string summaryLine = $"ENGINE: {engineMode} · {vramText} · {tpsText}";

        return new NodeResolvedModelTelemetry(
            candidateTag,
            loadState,
            loadBadge,
            engineMode,
            vramUsed,
            vramTotal,
            tokPerSec,
            summaryLine);
    }

    private static bool IsTrainingPhase(string? workerPhase)
    {
        string p = (workerPhase ?? string.Empty).Trim().ToLowerInvariant();
        return p is "training" or "pulling_shard" or "uploading_delta" or "eval_offload" or "syncing_scripts" or "provisioning_venv";
    }

    public static string FormatHeaderBanner(NodeApplianceStatus status)
    {
        if (status == null) return "DAEMON STANDBY";
        string conn = (status.ConnectionState ?? string.Empty).Trim().ToLowerInvariant();
        if (conn == "auth_rejected")
        {
            return "PAIRING REJECTED — RE-PAIR";
        }
        if (conn == "reconnecting")
        {
            return "RECONNECTING TO SERVER";
        }
        if (conn == "disconnected" && status.Coordinator.Paired)
        {
            return "OFFLINE — RECONNECTING";
        }
        if (!string.IsNullOrWhiteSpace(status.WorkerError) ||
            string.Equals(status.WorkerPhase, "error", StringComparison.OrdinalIgnoreCase))
        {
            return "WORKER ERROR";
        }
        if (!string.IsNullOrWhiteSpace(status.WorkerPhase) &&
            !status.WorkerPhase.Equals("idle", StringComparison.OrdinalIgnoreCase) &&
            !status.WorkerPhase.Equals("ready", StringComparison.OrdinalIgnoreCase))
        {
            return status.WorkerPhase.Trim().Replace('_', ' ').ToUpperInvariant();
        }
        if (!status.DaemonOnline && status.OperatingState == NodeOperatingState.Standby)
        {
            return "CLUSTER NODE STANDBY";
        }
        if (status.ActiveLease != null && !string.IsNullOrWhiteSpace(status.ActiveLease.Role))
        {
            string leaseNorm = NormalizeRoleToken(status.ActiveLease.Role);
            if (leaseNorm is "backbone" or "activebackbone")
                return "ACTIVE BACKBONE";
            if (leaseNorm is "rpcworker" or "rpcbackend" or "rpcbackbone")
                return "RPC WORKER";
            if (leaseNorm is "slotworker")
                return "SLOT WORKER";
            if (leaseNorm is "drafthelper")
                return "DRAFT HELPER";
            if (leaseNorm is "elastichelper")
                return "ELASTIC HELPER";
        }
        return status.OperatingState switch
        {
            NodeOperatingState.ActiveBackbone => "ACTIVE BACKBONE",
            NodeOperatingState.ElasticHelper => "ELASTIC HELPER",
            NodeOperatingState.Ready => "CLUSTER NODE READY",
            NodeOperatingState.Paused => "PAUSED — DESKTOP BASELINE",
            NodeOperatingState.Offline => "DAEMON OFFLINE",
            _ => "CLUSTER NODE STANDBY"
        };
    }

    public static string FormatPairedCoordinatorLine(NodeApplianceStatus? status)
    {
        if (status == null || !status.Coordinator.Paired || string.IsNullOrWhiteSpace(status.Coordinator.Ip))
            return "UNPAIRED — READY FOR MAIN SERVER PC";

        string hostLabel = string.IsNullOrWhiteSpace(status.Coordinator.HostName)
            ? status.Coordinator.Ip
            : $"{status.Coordinator.HostName} ({status.Coordinator.Ip})";
        int epCount = status.KnownCoordinatorEndpoints?.Count ?? 0;
        string redundancy = epCount > 1 ? $" · {epCount} links" : string.Empty;
        string conn = (status.ConnectionState ?? string.Empty).Trim().ToLowerInvariant();
        return conn switch
        {
            "connected" => $"CONNECTED: {hostLabel}{redundancy}",
            "reconnecting" => $"RECONNECTING: {hostLabel}{redundancy}",
            "connecting" => $"CONNECTING: {hostLabel}{redundancy}",
            "auth_rejected" => $"TOKEN REJECTED: {hostLabel} — RE-PAIR REQUIRED",
            "disconnected" => $"OFFLINE: {hostLabel} — AUTO-RECONNECTING",
            _ => $"PAIRED: {hostLabel}{redundancy}"
        };
    }

    public static string FormatWorkerTelemetryLine(NodeApplianceStatus? status)
    {
        if (status == null) return "IDLE";
        var parts = new List<string>();
        string normPhase = (status.WorkerPhase ?? "").Trim().ToLowerInvariant();
        string phase = string.IsNullOrWhiteSpace(normPhase)
            ? "IDLE"
            : normPhase.Replace('_', ' ').ToUpperInvariant();
        parts.Add(phase);

        bool suppressInfRole = normPhase is "training" or "pulling_shard" or "uploading_delta"
            or "eval_offload" or "syncing_scripts" or "provisioning_venv" or "syncing_model" or "error";

        if (!string.IsNullOrWhiteSpace(status.AssignedTrainingTier) &&
            !status.AssignedTrainingTier.Equals("solo_excluded", StringComparison.OrdinalIgnoreCase) &&
            !string.Equals(normPhase, "error", StringComparison.OrdinalIgnoreCase))
        {
            parts.Add($"TRAIN:{status.AssignedTrainingTier.Trim().Replace('_', ' ').ToUpperInvariant()}");
        }
        if (!suppressInfRole &&
            !string.IsNullOrWhiteSpace(status.AssignedInferenceRole) &&
            !status.AssignedInferenceRole.Equals("offline", StringComparison.OrdinalIgnoreCase))
        {
            parts.Add($"INF:{status.AssignedInferenceRole.Trim().Replace('_', ' ').ToUpperInvariant()}");
        }
        if (status.Gpu.UtilPct is double gpuUtil && double.IsFinite(gpuUtil))
        {
            parts.Add($"GPU {gpuUtil:0}%");
        }
        if (double.IsFinite(status.ThroughputMetric) && status.ThroughputMetric > 0.05)
        {
            parts.Add(string.Create(CultureInfo.InvariantCulture, $"{status.ThroughputMetric:0.0}/s"));
        }
        double? rtt = status.LastRttMs ?? status.ActiveLease?.LastRttMs ?? status.Network?.RttMs;
        if (rtt is double rttVal && double.IsFinite(rttVal) && rttVal >= 0)
        {
            parts.Add(string.Create(CultureInfo.InvariantCulture, $"{rttVal:0.#} ms"));
        }
        string slotId = !string.IsNullOrWhiteSpace(status.DeviceSlotId)
            ? status.DeviceSlotId.Trim()
            : (status.ActiveLease?.DeviceSlotId ?? string.Empty).Trim();
        if (!string.IsNullOrEmpty(slotId))
        {
            parts.Add(slotId);
        }

        string mixedStrip = FormatMixedLinkHeaderStrip(status);
        if (!string.IsNullOrEmpty(mixedStrip))
        {
            parts.Add(mixedStrip);
        }
        return string.Join(" · ", parts);
    }

    private static bool IsAsyncCoupling(string? syncCoupling, bool? asyncReplica)
    {
        if (asyncReplica == true) return true;
        string norm = (syncCoupling ?? string.Empty).Trim().Replace("_", "").Replace("-", "").ToLowerInvariant();
        return norm is "boundedasyncwifi" or "boundedasync" or "asyncbounded" or "async" or "asyncwifi";
    }

    private static bool IsTier3Offload(string? syncCoupling)
    {
        string norm = (syncCoupling ?? string.Empty).Trim().Replace("_", "").Replace("-", "").ToLowerInvariant();
        return norm is "tier3offload" or "evaloffload";
    }

    /// <summary>
    /// Formats mixed-link Wi-Fi / bounded-async / lossless zstd / monotonic speedup telemetry strip
    /// (e.g. <c>WI-FI 25s · ASYNC τ=1 · zstd 1.8x</c>) while returning an empty string for pure
    /// wired-only nodes so wired-only formatting stays untouched.
    /// </summary>
    public static string FormatMixedLinkHeaderStrip(NodeApplianceStatus? status)
    {
        if (status == null) return string.Empty;

        string? coupling = !string.IsNullOrWhiteSpace(status.SyncCoupling)
            ? status.SyncCoupling
            : status.ActiveLease?.SyncCoupling;
        bool? asyncReplica = status.AsyncReplica ?? status.ActiveLease?.AsyncReplica;
        int? tau = status.LastStalenessTau ?? status.ActiveLease?.LastStalenessTau;
        double? zstd = status.DeltaCompressionRatio ?? status.ActiveLease?.DeltaCompressionRatio;
        double? speedupPct = status.MonotonicSpeedupPct;
        bool isWifi = status.Network?.LinkClass == NodeLinkClass.Wifi;
        bool isAsync = IsAsyncCoupling(coupling, asyncReplica) || tau.HasValue;
        bool isTier3 = !isAsync && IsTier3Offload(coupling);
        bool hasZstd = zstd is double z && double.IsFinite(z) && z > 1.005;
        bool hasSpeedup = speedupPct is double sp && double.IsFinite(sp);

        if (!isWifi && !isAsync && !isTier3 && !hasZstd && !hasSpeedup)
            return string.Empty;

        var parts = new List<string>(5);
        if (isWifi)
        {
            int ttl = status.ActiveLease?.LeaseTtlSec is int leaseTtl && leaseTtl > 0
                ? leaseTtl
                : (status.LeaseTtlSec > 12 ? status.LeaseTtlSec : 25);
            parts.Add($"WI-FI {ttl}s");
        }
        if (isAsync)
        {
            parts.Add(tau is int tauVal && tauVal >= 0 ? $"ASYNC τ={tauVal}" : "ASYNC");
        }
        else if (isTier3)
        {
            parts.Add("TIER-3 OFFLOAD");
        }
        if (hasZstd)
        {
            parts.Add(string.Create(CultureInfo.InvariantCulture, $"zstd {zstd!.Value:0.0}x"));
        }
        if (hasSpeedup)
        {
            double pct = speedupPct!.Value;
            parts.Add(string.Create(CultureInfo.InvariantCulture, $"{(pct >= 0 ? "+" : "")}{pct:0.#}% vs prior"));
        }
        return string.Join(" · ", parts);
    }

    public static string FormatWorkerErrorText(NodeApplianceStatus? status)
    {
        if (status == null) return string.Empty;
        if (!string.IsNullOrWhiteSpace(status.WorkerError))
            return $"ERROR: {status.WorkerError.Trim()}";
        if (string.Equals(status.WorkerPhase, "error", StringComparison.OrdinalIgnoreCase))
            return "ERROR: Worker entered error state";
        return string.Empty;
    }

    public static string FormatTransportBadge(ClusterTransportMode mode, NodeNetworkInfo? network = null)
    {
        string speedTag = FormatLinkSpeed(network?.LinkSpeedMbps ?? 0);
        return mode switch
        {
            ClusterTransportMode.EthernetDirect =>
                network != null && network.IsEthernetDirectLinkLocal
                    ? $"ETHERNET DIRECT · 169.254/16{speedTag}"
                    : (network != null && network.IsEthernetDirectIcs
                        ? $"ETHERNET DIRECT · ICS{speedTag}"
                        : $"ETHERNET DIRECT{speedTag}"),
            ClusterTransportMode.EthernetSwitch =>
                $"ETHERNET SWITCH{speedTag}",
            ClusterTransportMode.WifiLan =>
                $"WI-FI LAN · 25s LEASE{speedTag}",
            ClusterTransportMode.MixedLan =>
                network?.LinkClass == NodeLinkClass.Wifi
                    ? $"MIXED LAN · WI-FI{speedTag}"
                    : $"MIXED LAN{speedTag}",
            _ =>
                network?.LinkClass switch
                {
                    NodeLinkClass.WiredEthernet when network.IsEthernetDirectLinkLocal =>
                        $"AUTO · ETHERNET DIRECT (169.254/16){speedTag}",
                    NodeLinkClass.WiredEthernet when network.IsEthernetDirectIcs =>
                        $"AUTO · ETHERNET DIRECT (ICS){speedTag}",
                    NodeLinkClass.WiredEthernet => $"AUTO · ETHERNET{speedTag}",
                    NodeLinkClass.Wifi => $"AUTO · WI-FI{speedTag}",
                    _ => "AUTO (PREFER ETHERNET)"
                }
        };
    }

    public static string FormatLinkSpeed(double linkSpeedMbps)
    {
        if (!double.IsFinite(linkSpeedMbps) || linkSpeedMbps <= 0) return string.Empty;
        if (linkSpeedMbps >= 1000)
        {
            double gbps = linkSpeedMbps / 1000.0;
            return string.Create(CultureInfo.InvariantCulture, $" · {gbps:0.#}GbE");
        }
        return string.Create(CultureInfo.InvariantCulture, $" · {linkSpeedMbps:0}Mbps");
    }

    public static string FormatPinDisplay(string? pin)
    {
        if (string.IsNullOrWhiteSpace(pin)) return "--- ---";
        string digits = new string(pin.Where(char.IsDigit).ToArray());
        if (digits.Length == 6)
        {
            return $"{digits.Substring(0, 3)} {digits.Substring(3, 3)}";
        }
        return string.IsNullOrWhiteSpace(digits) ? "--- ---" : digits;
    }

    public static string FormatServerModeHeader(NodeServerModeStatus? sm)
    {
        if (sm == null || !sm.Enabled)
        {
            return "PROPRIETARY SERVER MODE: DESKTOP BASELINE (PAUSED)";
        }
        string lvl = string.IsNullOrWhiteSpace(sm.Level) ? "AGGRESSIVE" : sm.Level.ToUpperInvariant();
        string sweepTag = sm.ClusterAppliance ? " + CLUSTER APPLIANCE" : string.Empty;
        return $"PROPRIETARY SERVER MODE: {lvl} (ON){sweepTag}";
    }

    public static string FormatReclaimedSummary(NodeServerModeStatus? sm)
    {
        if (sm == null) return "0 MB RAM · 0 MB VRAM · 0 SWEPT";
        return $"{sm.ReclaimedRamMb:0.#} MB RAM · {sm.ReclaimedVramMb:0.#} MB VRAM · {sm.SweptProcessCount} SWEPT";
    }

    public static string FormatLeaseSummary(NodeActiveLease? lease)
    {
        if (lease == null || string.IsNullOrWhiteSpace(lease.Role) ||
            lease.Role.Equals("Idle", StringComparison.OrdinalIgnoreCase))
        {
            return "IDLE — AWAITING COORDINATOR LEASE";
        }
        string canonicalModel = CanonicalizeModelTag(lease.ModelTag);
        string model = string.IsNullOrEmpty(canonicalModel) ? "cluster-model" : canonicalModel;
        string ttlSuffix = lease.LeaseTtlSec is int ttl && ttl > 0 ? $" · TTL {ttl}s" : string.Empty;

        if (lease.PipelineStageIndex is int stageIdx && lease.PipelineTotalStages is int totalStages && totalStages > 0)
        {
            return $"PIPELINE STAGE {stageIdx}/{totalStages} (LAYERS {lease.LayerStart}-{lease.LayerEnd}) · {model} · EPOCH #{lease.ClusterEpoch}{ttlSuffix}";
        }

        string roleNorm = NormalizeRoleToken(lease.Role);
        if (roleNorm is "backbone" or "activebackbone")
        {
            return $"BACKBONE · {model} · LAYERS {lease.LayerStart}..{lease.LayerEnd} · RPC :{lease.RpcPort} · EPOCH #{lease.ClusterEpoch}{ttlSuffix}";
        }
        if (roleNorm is "rpcworker" or "rpcbackend" or "rpcbackbone" or "rpc")
        {
            string layerTag = lease.LayerEnd > lease.LayerStart ? $" · LAYERS {lease.LayerStart}..{lease.LayerEnd}" : string.Empty;
            return $"RPC WORKER · {model}{layerTag} · RPC :{lease.RpcPort} · EPOCH #{lease.ClusterEpoch}{ttlSuffix}";
        }
        if (roleNorm is "slotworker" or "slot")
        {
            int slotPort = lease.SlotPort > 0 ? lease.SlotPort : (lease.DraftPort > 0 ? lease.DraftPort : 11439);
            return $"SLOT WORKER · {model} · SLOT :{slotPort} · EPOCH #{lease.ClusterEpoch}{ttlSuffix}";
        }
        if (roleNorm is "drafthelper" or "draft")
        {
            return $"DRAFT HELPER · {model} · DRAFT :{lease.DraftPort} · EPOCH #{lease.ClusterEpoch}{ttlSuffix}";
        }
        if (roleNorm.Contains("train"))
        {
            return $"TRAINING LEASE · {model} · EPOCH #{lease.ClusterEpoch}{ttlSuffix}";
        }
        return $"ELASTIC HELPER · {model} · DRAFT :{lease.DraftPort} · EPOCH #{lease.ClusterEpoch}{ttlSuffix}";
    }

    public static string FormatStrataBadge(NodeApplianceStatus? status)
    {
        if (status?.StrataTraining is { Active: true } st)
        {
            double vramPct = Math.Clamp(st.VramHitRate * 100.0, 0.0, 100.0);
            double ramPct = Math.Clamp(st.RamHitRate * 100.0, 0.0, 100.0);
            double nvmePct = Math.Clamp(st.NvmeHitRate * 100.0, 0.0, 100.0);
            string tier = string.IsNullOrWhiteSpace(st.FitTier) ? "3-TIER" : st.FitTier.Trim().ToUpperInvariant();
            string loraTag = !string.IsNullOrWhiteSpace(st.ExportedGgufLoraPath) ? " · GGUF LORA READY" : "";
            return string.Create(
                CultureInfo.InvariantCulture,
                $"STRATA TRAIN ({tier}): VRAM {vramPct:0.#}% · RAM {ramPct:0.#}% · NVMe {nvmePct:0.#}% · {st.NvmeReadMbps:0.#} MB/s{loraTag}");
        }
        if (status == null)
            return "STRATA: SERVER-PC PRIMARY NVMe · STANDBY FOR WIRED RPC0";
        string ofrpSuffix = status.OfrpV2?.Supported == true ? " · OFRP v2" : string.Empty;
        return status.OperatingState == NodeOperatingState.ActiveBackbone
            ? $"STRATA: CLUSTER RPC CONTRIBUTOR ({status.Network.LinkClass}) · SERVER-PC PRIMARY NVMe STREAM{ofrpSuffix}"
            : (status.Coordinator.Paired
                ? $"STRATA: PAIRED TO SERVER PC ({status.Coordinator.HostName}) · SERVER-PC PRIMARY NVMe{ofrpSuffix}"
                : $"STRATA: SERVER-PC PRIMARY NVMe · STANDBY FOR WIRED RPC0{ofrpSuffix}");
    }
}
