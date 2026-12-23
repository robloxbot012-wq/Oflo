using System;
using System.Collections.Generic;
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
    MixedLan
}

public static class ClusterTransportModeExtensions
{
    public static bool AllowsWiredLinkLocal(this ClusterTransportMode mode) =>
        mode == ClusterTransportMode.Auto || mode == ClusterTransportMode.EthernetDirect;

    public static string ToDisplayLabel(this ClusterTransportMode mode) => mode switch
    {
        ClusterTransportMode.EthernetDirect => "Direct Ethernet-to-Ethernet Cable (169.254.x.x)",
        ClusterTransportMode.EthernetSwitch => "Wired Ethernet Switch",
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

public sealed record ClusterPeerDto
{
    [JsonPropertyName("nodeId")] public string NodeId { get; init; } = "";
    [JsonPropertyName("hostName")] public string HostName { get; init; } = "";
    [JsonPropertyName("lanIp")] public string LanIp { get; init; } = "";
    [JsonPropertyName("isCoordinator")] public bool IsCoordinator { get; init; }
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
}

/// <summary>
/// Auto-first LAN Cluster configuration mirroring Rust <c>oflo_core::cluster::models::ClusterConfig</c>.
/// Every core automation knob defaults to <c>Auto</c>/<c>true</c>.
/// </summary>
public sealed record ClusterConfigDto
{
    public const int DefaultCoordinatorPort = 11438;
    public const int DefaultRpcGuardPort = 50052;
    public const int DefaultRpcBackendPort = 50053;
    public const int DefaultHelperDraftPort = 11440;
    public const int DefaultVerifydPort = 11441;
    public const long DefaultLeaseTtlMs = 15_000;

    [JsonPropertyName("enabled")] public bool Enabled { get; init; } = false;
    [JsonPropertyName("isCoordinator")] public bool IsCoordinator { get; init; } = true;
    [JsonPropertyName("transportMode")] public ClusterTransportMode TransportMode { get; init; } = ClusterTransportMode.Auto;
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
    [JsonPropertyName("leaseTtlMs")] public long LeaseTtlMs { get; init; } = DefaultLeaseTtlMs;
    [JsonPropertyName("peerOverrides")] public List<ClusterPeerOverrideDto> PeerOverrides { get; init; } = new();
    [JsonPropertyName("manualPeerIps")] public List<string> ManualPeerIps { get; init; } = new();

    // Auto-first convenience accessors (non-serialized aliases for WPF bindings & tests)
    [JsonIgnore] public bool FastestDriveAuto => FastestDrivePolicy?.IsAuto ?? true;
    [JsonIgnore] public bool RoleAssignmentAuto => AutoRoleAssignment;
    [JsonIgnore] public bool HaldaAuto => AutoHaldaPlacement;
    [JsonIgnore] public bool NetcodeAuto => AutoSpeculativeNetcode;
    [JsonIgnore] public bool BinaryRelayAuto => AutoBinaryRelay;

    public static ClusterConfigDto Default { get; } = new();
}

public sealed record ClusterStatusSnapshot
{
    [JsonPropertyName("active")] public bool Active { get; init; }
    [JsonPropertyName("daemonOnline")] public bool DaemonOnline { get; init; }
    [JsonPropertyName("clusterEpoch")] public long ClusterEpoch { get; init; }
    [JsonPropertyName("isCoordinator")] public bool IsCoordinator { get; init; } = true;
    [JsonPropertyName("transportMode")] public ClusterTransportMode TransportMode { get; init; } = ClusterTransportMode.Auto;
    [JsonPropertyName("activeNicName")] public string ActiveNicName { get; init; } = "";
    [JsonPropertyName("activeNicIp")] public string ActiveNicIp { get; init; } = "";
    [JsonPropertyName("activeLinkSpeedMbps")] public long ActiveLinkSpeedMbps { get; init; }
    [JsonPropertyName("peers")] public List<ClusterPeerDto> Peers { get; init; } = new();
    [JsonPropertyName("localDrives")] public List<StorageDriveProfileDto> LocalDrives { get; init; } = new();
    [JsonPropertyName("driveSelection")] public DriveSelectionResultDto? DriveSelection { get; init; }
    [JsonPropertyName("activePlan")] public PlacementPlanDto? ActivePlan { get; init; }
    [JsonPropertyName("telemetry")] public NetcodeTelemetryDto? Telemetry { get; init; }
    [JsonPropertyName("warnings")] public List<string> Warnings { get; init; } = new();
    [JsonPropertyName("message")] public string Message { get; init; } = "";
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
