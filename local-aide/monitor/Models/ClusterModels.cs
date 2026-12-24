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
            if (typeof(T) == typeof(ClusterTrainSyncStrategy)
                && (compact.Equals("ddp", StringComparison.OrdinalIgnoreCase)
                    || compact.Equals("syncddp", StringComparison.OrdinalIgnoreCase)))
            {
                return (T)(object)ClusterTrainSyncStrategy.SyncDdpGloo;
            }
            if (typeof(T) == typeof(ClusterCapabilityLinkClass))
            {
                if (compact.Equals("wiredethernet", StringComparison.OrdinalIgnoreCase))
                    return (T)(object)ClusterCapabilityLinkClass.EthernetSwitch;
                if (compact.Equals("wifi", StringComparison.OrdinalIgnoreCase))
                    return (T)(object)ClusterCapabilityLinkClass.LanWifi;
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

public sealed record ContributingGpuNodeDto
{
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
    [JsonPropertyName("estimatedBandwidthMbps")] public double EstimatedBandwidthMbps { get; init; }
    [JsonPropertyName("freeDiskGb")] public double FreeDiskGb { get; init; }
}

[JsonConverter(typeof(SnakeCaseEnumConverter<ClusterInferencePoolMode>))]
public enum ClusterInferencePoolMode
{
    Solo,
    WiredRpc,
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
    [JsonPropertyName("throughputMetric")] public double ThroughputMetric { get; init; }
    [JsonPropertyName("lastHeartbeatUtc")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? LastHeartbeatUtc { get; init; }
}

public sealed record ClusterLeaseRecordDto
{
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
    [JsonPropertyName("capability")] public ClusterNodeCapabilityDto? Capability { get; init; }
}

public sealed record ClusterLocalConfigPushDto
{
    [JsonPropertyName("contributeHostHardware")] public bool ContributeHostHardware { get; init; } = true;
    [JsonPropertyName("modelCacheCapGb")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? ModelCacheCapGb { get; init; }
    [JsonPropertyName("leaseTtlSec")] public int LeaseTtlSec { get; init; } = ClusterConfigDto.DefaultLeaseTtlSec;
    [JsonPropertyName("transportMode")] public ClusterTransportMode TransportMode { get; init; } = ClusterTransportMode.Auto;
    [JsonPropertyName("coordinatorIp")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? CoordinatorIp { get; init; }
}

public static class ClusterTelemetryFormatter
{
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
        bool isLocal = (!string.IsNullOrWhiteSpace(localNodeId) && string.Equals(nodeId, localNodeId.Trim(), StringComparison.OrdinalIgnoreCase))
            || (!string.IsNullOrWhiteSpace(localMachineName) && string.Equals(hostName, localMachineName.Trim(), StringComparison.OrdinalIgnoreCase))
            || string.Equals(cap.PreferredIp, "127.0.0.1", StringComparison.OrdinalIgnoreCase);

        string linkWire = cap.LinkClass switch
        {
            ClusterCapabilityLinkClass.EthernetDirect => "ethernetDirect",
            ClusterCapabilityLinkClass.LanWifi => "lanWifi",
            _ => "ethernetSwitch"
        };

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
            EstimatedBandwidthMbps = double.IsFinite(cap.EstimatedBandwidthMbps) && cap.EstimatedBandwidthMbps > 0 ? cap.EstimatedBandwidthMbps : 0,
            FreeDiskGb = double.IsFinite(cap.FreeDiskGb) && cap.FreeDiskGb > 0 ? cap.FreeDiskGb : 0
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

    public static string FormatLinkClassBadge(string? linkClass, double bandwidthMbps = 0)
    {
        string raw = (linkClass ?? "").Trim();
        string baseTag = raw.ToLowerInvariant() switch
        {
            "ethernetdirect" or "ethernet_direct" => "ETH DIRECT",
            "ethernetswitch" or "ethernet_switch" or "wiredethernet" => "ETH SWITCH",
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
        "full_gpu" => "FULL GPU",
        "cpu_offload" => "CPU OFFLOAD",
        "eval_offload" => "EVAL OFFLOAD",
        "solo_excluded" => "SOLO EXCL",
        _ => ""
    };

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
        ClusterInferencePoolMode.WiredRpc => "WIRED RPC",
        ClusterInferencePoolMode.ParallelSlots => "PARALLEL SLOTS",
        ClusterInferencePoolMode.Hybrid => "HYBRID POOL",
        _ => "SOLO"
    };

    public static string FormatWorkerErrorBanner(
        IEnumerable<ContributingGpuNodeDto>? nodes,
        IEnumerable<string>? clusterErrors = null,
        string? daemonLastError = null)
    {
        var issues = new List<string>();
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
    Ethernet
}

[JsonConverter(typeof(CamelCaseEnumConverter<ClusterTrainSyncStrategy>))]
public enum ClusterTrainSyncStrategy
{
    DiLoCo,
    SyncDdpGloo
}

public static class ClusterEnumExtensions
{
    public static ClusterNetworkLinkMode ToNetworkLinkMode(this ClusterTransportMode mode) => mode switch
    {
        ClusterTransportMode.EthernetDirect or ClusterTransportMode.EthernetSwitch => ClusterNetworkLinkMode.Ethernet,
        _ => ClusterNetworkLinkMode.Lan
    };

    public static ClusterTransportMode ToTransportMode(this ClusterNetworkLinkMode linkMode, ClusterTransportMode? current = null) => linkMode switch
    {
        ClusterNetworkLinkMode.Ethernet => current is ClusterTransportMode.EthernetDirect or ClusterTransportMode.EthernetSwitch
            ? current.Value
            : ClusterTransportMode.EthernetDirect,
        _ => current is ClusterTransportMode.Auto or ClusterTransportMode.MixedLan
            ? current.Value
            : ClusterTransportMode.Auto
    };

    public static string ToDisplayLabel(this ClusterNetworkLinkMode mode) => mode switch
    {
        ClusterNetworkLinkMode.Ethernet => "Ethernet (Direct Cable 169.254.x.x / Wired Switch)",
        _ => "LAN (Mixed LAN · Wi-Fi + Wired)"
    };

    public static string ToCliArg(this ClusterNetworkLinkMode mode) => mode switch
    {
        ClusterNetworkLinkMode.Ethernet => "Ethernet",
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
    [JsonPropertyName("enabled")] public bool Enabled { get; init; } = false;
    [JsonPropertyName("syncStrategy")] public ClusterTrainSyncStrategy SyncStrategy { get; init; } = ClusterTrainSyncStrategy.DiLoCo;
    [JsonPropertyName("syncEverySteps")] public int SyncEverySteps { get; init; } = 8;
    [JsonPropertyName("outerLr")] public double OuterLr { get; init; } = 0.7;
    [JsonPropertyName("outerMomentum")] public double OuterMomentum { get; init; } = 0.9;
    [JsonPropertyName("includeContributingHost")] public bool IncludeContributingHost { get; init; } = true;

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
    public const long DefaultLeaseTtlMs = 15_000;

    private ClusterMachineRole _nodeMode = ClusterMachineRole.Server;
    private bool _isCoordinator = true;
    private ClusterTransportMode _transportMode = ClusterTransportMode.Auto;
    private ClusterNetworkLinkMode _networkLinkMode = ClusterNetworkLinkMode.Lan;
    private int _leaseTtlSec = DefaultLeaseTtlSec;

    public static int ClampLeaseTtlSec(int sec) =>
        Math.Clamp(sec <= 0 ? DefaultLeaseTtlSec : sec, MinLeaseTtlSec, MaxLeaseTtlSec);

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
    [JsonPropertyName("contributingNodes")] public List<ContributingGpuNodeDto> ContributingNodes { get; init; } = new();
    [JsonPropertyName("leases")] public List<ClusterLeaseRecordDto> Leases { get; init; } = new();
    [JsonPropertyName("inferencePoolMode")] public ClusterInferencePoolMode InferencePoolMode { get; init; } = ClusterInferencePoolMode.Solo;
    [JsonPropertyName("clusterErrors")] public List<string> ClusterErrors { get; init; } = new();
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

public sealed record ClusterTrainParticipantDto
{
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

    // Convenience non-serialized aliases for WPF bindings & tests
    [JsonIgnore] public double ShardWeight => Math.Round(ShardPercent / 100.0, 4);
    [JsonIgnore] public double ShardPct => ShardPercent;
    [JsonIgnore] public string? ExcludeReason => ExcludedReason;
}

public sealed record ClusterTrainingStatusSnapshot
{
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
}

public sealed record ClusterTrainingPlanRequest
{
    [JsonPropertyName("baseModel")] public string? BaseModel { get; init; }
    [JsonPropertyName("method")] public string? Method { get; init; }
    [JsonPropertyName("syncStrategy")] public ClusterTrainSyncStrategy? SyncStrategy { get; init; }
    [JsonPropertyName("syncEverySteps")] public int? SyncEverySteps { get; init; }
    [JsonPropertyName("totalRounds")] public int? TotalRounds { get; init; }
    [JsonPropertyName("includeContributingHost")] public bool? IncludeContributingHost { get; init; }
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
