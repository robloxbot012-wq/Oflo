using System.ComponentModel;
using System.Net;
using System.Net.Sockets;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace OfloNode.Models;

public static class NodeJson
{
    public static readonly JsonSerializerOptions Options = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        PropertyNameCaseInsensitive = true,
        WriteIndented = true,
        Converters = { new JsonStringEnumConverter() }
    };
}

public enum ClusterTransportMode
{
    Auto,
    EthernetDirect,
    EthernetSwitch,
    MixedLan,
    WifiLan
}

public enum NodeLinkClass
{
    Loopback,
    WiredEthernet,
    Wifi,
    Unknown
}

public enum NodeOperatingState
{
    Standby,
    Ready,
    ActiveBackbone,
    ElasticHelper,
    Paused,
    Offline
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
    public string DeviceName { get; set; } = string.Empty;
    public int SmMajor { get; set; }
    public int SmMinor { get; set; }
    public string SmArch { get; set; } = string.Empty;
    public string ExecutionTrack { get; set; } = "cpu";
    public ulong TotalVramMib { get; set; }
    public ulong FreeVramMib { get; set; }
    public ulong? DxgiHeadroomMib { get; set; }
    public bool SupportsNvfp4 { get; set; }
    public bool SupportsFp8 { get; set; }
    public bool SupportsBf16 { get; set; }
    public bool SupportsL2Persist { get; set; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ForcedTrack { get; set; }
    [JsonExtensionData]
    public Dictionary<string, JsonElement>? ExtensionData { get; set; }
}

public sealed class NodeOfrpV2Info
{
    public bool Supported { get; set; }
    public int ProtocolVersion { get; set; } = 2;
    public bool PipelinedTransport { get; set; }
    public bool EpochFencing { get; set; }
    public List<string> WireDtypes { get; set; } = new();
    [JsonExtensionData]
    public Dictionary<string, JsonElement>? ExtensionData { get; set; }
}

public sealed class NodeApplianceStatus
{
    public int SchemaVersion { get; set; } = 1;
    public string NodeId { get; set; } = string.Empty;
    public string MachineName { get; set; } = Environment.MachineName;
    public bool DaemonOnline { get; set; }
    public string DaemonVersion { get; set; } = "8.1.0";
    public string DaemonUrl { get; set; } = "http://127.0.0.1:11438";
    public NodeOperatingState OperatingState { get; set; } = NodeOperatingState.Standby;
    public double RamTotalMb { get; set; }
    public double RamUsedMb { get; set; }
    public double RamFreeMb { get; set; }
    public NodeCoordinatorInfo Coordinator { get; set; } = new();
    public NodeNetworkInfo Network { get; set; } = new();
    public NodeGpuMetrics Gpu { get; set; } = new();
    public List<NodeStorageDrive> Drives { get; set; } = new();
    public NodeActiveLease? ActiveLease { get; set; }
    public NodeServerModeStatus ServerMode { get; set; } = new();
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
        return new NodeApplianceStatus
        {
            SchemaVersion = 1,
            MachineName = Environment.MachineName,
            DaemonOnline = false,
            DaemonVersion = "8.1.0",
            DaemonUrl = string.IsNullOrWhiteSpace(daemonUrl) ? "http://127.0.0.1:11438" : daemonUrl,
            OperatingState = NodeOperatingState.Standby,
            Network = detectedNetwork ?? new NodeNetworkInfo { TransportMode = ClusterTransportMode.Auto },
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
    public string Version { get; set; } = "8.1.0";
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
    public static bool IsEthernetDirectLinkLocalIp(string? ipText)
    {
        if (string.IsNullOrWhiteSpace(ipText)) return false;
        if (!IPAddress.TryParse(ipText.Trim(), out var addr)) return false;
        if (addr.AddressFamily != AddressFamily.InterNetwork) return false;
        byte[] b = addr.GetAddressBytes();
        return b[0] == 169 && b[1] == 254;
    }

    public static bool IsRfc1918Ip(string? ipText)
    {
        if (string.IsNullOrWhiteSpace(ipText)) return false;
        if (!IPAddress.TryParse(ipText.Trim(), out var addr)) return false;
        if (addr.AddressFamily != AddressFamily.InterNetwork) return false;
        byte[] b = addr.GetAddressBytes();
        if (b[0] == 10) return true;
        if (b[0] == 172 && b[1] >= 16 && b[1] <= 31) return true;
        if (b[0] == 192 && b[1] == 168) return true;
        return false;
    }

    public static bool IsTrustedClusterLanIp(string? ipText, NodeLinkClass linkClass)
    {
        if (string.IsNullOrWhiteSpace(ipText)) return false;
        if (!IPAddress.TryParse(ipText.Trim(), out var addr)) return false;
        if (addr.AddressFamily != AddressFamily.InterNetwork) return false;
        byte[] b = addr.GetAddressBytes();

        // Explicitly reject CGNAT / Tailscale 100.64.0.0/10
        if (b[0] == 100 && b[1] >= 64 && b[1] <= 127) return false;

        if (IsRfc1918Ip(ipText)) return true;

        // Allow RFC 3927 169.254.0.0/16 exclusively on physical wired Ethernet adapters
        if (linkClass == NodeLinkClass.WiredEthernet && b[0] == 169 && b[1] == 254)
        {
            return true;
        }
        return false;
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
            if (status.ActiveLease.Role.Equals("Backbone", StringComparison.OrdinalIgnoreCase))
                return "ACTIVE BACKBONE";
            if (status.ActiveLease.Role.Equals("ElasticHelper", StringComparison.OrdinalIgnoreCase))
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
        if (status.Gpu.UtilPct.HasValue)
        {
            parts.Add($"GPU {status.Gpu.UtilPct.Value:0}%");
        }
        if (status.ThroughputMetric > 0.05)
        {
            parts.Add(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{status.ThroughputMetric:0.0}/s"));
        }
        double? rtt = status.LastRttMs ?? status.ActiveLease?.LastRttMs ?? status.Network?.RttMs;
        if (rtt is double rttVal && double.IsFinite(rttVal) && rttVal >= 0)
        {
            parts.Add(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{rttVal:0.#} ms"));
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
            parts.Add(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"zstd {zstd!.Value:0.0}x"));
        }
        if (hasSpeedup)
        {
            double pct = speedupPct!.Value;
            parts.Add(string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{(pct >= 0 ? "+" : "")}{pct:0.#}% vs prior"));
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
                    : $"ETHERNET DIRECT{speedTag}",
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
                    NodeLinkClass.WiredEthernet => $"AUTO · ETHERNET{speedTag}",
                    NodeLinkClass.Wifi => $"AUTO · WI-FI{speedTag}",
                    _ => "AUTO (PREFER ETHERNET)"
                }
        };
    }

    public static string FormatLinkSpeed(double linkSpeedMbps)
    {
        if (linkSpeedMbps <= 0) return string.Empty;
        if (linkSpeedMbps >= 1000)
        {
            double gbps = linkSpeedMbps / 1000.0;
            return $" · {gbps:0.#}GbE";
        }
        return $" · {linkSpeedMbps:0}Mbps";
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
        string model = string.IsNullOrWhiteSpace(lease.ModelTag) ? "cluster-model" : lease.ModelTag;
        if (lease.PipelineStageIndex is int stageIdx && lease.PipelineTotalStages is int totalStages && totalStages > 0)
        {
            return $"PIPELINE STAGE {stageIdx}/{totalStages} (LAYERS {lease.LayerStart}-{lease.LayerEnd}) · {model} · EPOCH #{lease.ClusterEpoch}";
        }
        if (lease.Role.Equals("Backbone", StringComparison.OrdinalIgnoreCase))
        {
            return $"BACKBONE · {model} · LAYERS {lease.LayerStart}..{lease.LayerEnd} · RPC :{lease.RpcPort} · EPOCH #{lease.ClusterEpoch}";
        }
        return $"ELASTIC HELPER · {model} · DRAFT :{lease.DraftPort} · EPOCH #{lease.ClusterEpoch}";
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
                System.Globalization.CultureInfo.InvariantCulture,
                $"STRATA TRAIN ({tier}): VRAM {vramPct:0.#}% · RAM {ramPct:0.#}% · NVMe {nvmePct:0.#}% · {st.NvmeReadMbps:0.#} MB/s{loraTag}");
        }
        if (status == null)
            return "STRATA: SERVER-PC PRIMARY NVMe · STANDBY FOR WIRED RPC0";
        return status.OperatingState == NodeOperatingState.ActiveBackbone
            ? $"STRATA: CLUSTER RPC CONTRIBUTOR ({status.Network.LinkClass}) · SERVER-PC PRIMARY NVMe STREAM"
            : (status.Coordinator.Paired
                ? $"STRATA: PAIRED TO SERVER PC ({status.Coordinator.HostName}) · SERVER-PC PRIMARY NVMe"
                : "STRATA: SERVER-PC PRIMARY NVMe · STANDBY FOR WIRED RPC0");
    }
}
