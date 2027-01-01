using System;
using System.Collections.Generic;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace LocalAideMonitor.Models;

[JsonConverter(typeof(JsonStringEnumConverter))]
public enum OfloRole
{
    Standalone,
    Host,
    Client,
    Cluster
}

[JsonConverter(typeof(JsonStringEnumConverter))]
public enum EngineTargetMode
{
    LocalEngine,
    ClientPaired,
    ClientUnpaired
}

[JsonConverter(typeof(JsonStringEnumConverter))]
public enum SlotAllocationMode
{
    Auto,
    Manual
}

[JsonConverter(typeof(CamelCaseEnumConverter<ContextWindowMode>))]
public enum ContextWindowMode
{
    Auto,
    Manual
}

[JsonConverter(typeof(JsonStringEnumConverter))]
public enum VramFitStatus
{
    FitsVram,
    TightReducedCtx,
    CpuOffloadRisk,
    UnknownHardware,
    StrataTiered,
    ClusterPooled
}

public sealed record StrataPlanSummary(
    [property: JsonPropertyName("fitTier")] string FitTier = "vramOnly",
    [property: JsonPropertyName("badgeLabel")] string BadgeLabel = "VRAM",
    [property: JsonPropertyName("primaryHostName")] string PrimaryHostName = "",
    [property: JsonPropertyName("isServerPrimary")] bool IsServerPrimary = true,
    [property: JsonPropertyName("predictedDecodeTps")] double PredictedDecodeTps = 0.0,
    [property: JsonPropertyName("predictedMtpTps")] double PredictedMtpTps = 0.0,
    [property: JsonPropertyName("predictedFloorTps")] double PredictedFloorTps = 0.0,
    [property: JsonPropertyName("predictedPrefill2kTps")] double PredictedPrefill2kTps = 0.0,
    [property: JsonPropertyName("predictedTtft2kMs")] double PredictedTtft2kMs = 0.0,
    [property: JsonPropertyName("vramHitRate")] double VramHitRate = 1.0,
    [property: JsonPropertyName("ramHitRate")] double RamHitRate = 0.0,
    [property: JsonPropertyName("nvmeMissRate")] double NvmeMissRate = 0.0,
    [property: JsonPropertyName("moeCacheMib")] ulong MoeCacheMib = 0,
    [property: JsonPropertyName("remoteLayers")] uint RemoteLayers = 0,
    [property: JsonPropertyName("bottleneckTier")] string BottleneckTier = "vram",
    [property: JsonPropertyName("provenance")] string Provenance = "modeled",
    [property: JsonPropertyName("badge")] string? Badge = null,
    [property: JsonPropertyName("streamingHost")] string? StreamingHost = null,
    [property: JsonPropertyName("coordMoeCacheMib")] ulong? CoordMoeCacheMib = null,
    [property: JsonPropertyName("remoteGpuLayers")] uint? RemoteGpuLayers = null,
    [property: JsonPropertyName("expectedVramHitRate")] double? ExpectedVramHitRate = null,
    [property: JsonPropertyName("dioQueueDepth")] uint? DioQueueDepth = null,
    [property: JsonPropertyName("specType")] string? SpecType = null,
    [property: JsonPropertyName("oomBackoffStep")] uint OomBackoffStep = 0,
    [property: JsonPropertyName("measuredNvmeDioGbps")] double? MeasuredNvmeDioGbps = null)
{
    [JsonIgnore] public string EffectiveBadge => !string.IsNullOrWhiteSpace(Badge) ? Badge! : BadgeLabel;
    [JsonIgnore] public string EffectivePrimaryHost => !string.IsNullOrWhiteSpace(StreamingHost) ? StreamingHost! : PrimaryHostName;
    [JsonIgnore] public ulong EffectiveMoeCacheMib => CoordMoeCacheMib ?? MoeCacheMib;
    [JsonIgnore] public uint EffectiveRemoteLayers => RemoteGpuLayers ?? RemoteLayers;
    [JsonIgnore] public double EffectiveVramHitRate => ExpectedVramHitRate ?? VramHitRate;
}

[JsonConverter(typeof(JsonStringEnumConverter))]
public enum TrainingMethod
{
    Sft,
    Grpo,
    Dpo
}

[JsonConverter(typeof(LowercaseOffloadRoutingModeConverter))]
public enum OffloadRoutingMode
{
    Low,
    Medium,
    Aggressive
}

public sealed class LowercaseOffloadRoutingModeConverter : JsonConverter<OffloadRoutingMode>
{
    public override OffloadRoutingMode Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.String)
            return RoutingPolicyConfig.ParseEnum(reader.GetString());
        if (reader.TokenType == JsonTokenType.Number && reader.TryGetInt32(out int num) && Enum.IsDefined(typeof(OffloadRoutingMode), num))
            return (OffloadRoutingMode)num;
        return OffloadRoutingMode.Medium;
    }

    public override void Write(Utf8JsonWriter writer, OffloadRoutingMode value, JsonSerializerOptions options)
    {
        writer.WriteStringValue(RoutingPolicyConfig.ToModeString(value));
    }
}

public sealed record RoutingPolicyConfig
{
    private string _mode = "medium";
    private int _maxLocalRetries = 1;

    [JsonPropertyName("mode")]
    public string Mode
    {
        get => _mode;
        set => _mode = NormalizeMode(value);
    }

    [JsonPropertyName("autoEscalateOnFailure")]
    public bool AutoEscalateOnFailure { get; set; } = true;

    [JsonPropertyName("maxLocalRetries")]
    public int MaxLocalRetries
    {
        get => _maxLocalRetries;
        set => _maxLocalRetries = Math.Clamp(value, 0, 5);
    }

    [JsonPropertyName("zeroLlmAlwaysOn")]
    public bool ZeroLlmAlwaysOn { get; set; } = true;

    [JsonPropertyName("safeKvPercent"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? SafeKvPercent { get; set; }

    [JsonPropertyName("calibrationEnabled"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? CalibrationEnabled { get; set; }

    [JsonPropertyName("oscillationGuardEnabled"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? OscillationGuardEnabled { get; set; }

    [JsonPropertyName("netTokenMargin"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? NetTokenMargin { get; set; }

    [JsonPropertyName("lambdaOverrideBps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? LambdaOverrideBps { get; set; }

    [JsonIgnore]
    public OffloadRoutingMode ParsedMode => ParseEnum(Mode);

    public static RoutingPolicyConfig Default => new();

    public static bool TryParseMode(string? raw, out string normalized)
    {
        string key = (raw ?? "").Trim().ToLowerInvariant();
        switch (key)
        {
            case "low":
                normalized = "low";
                return true;
            case "medium":
                normalized = "medium";
                return true;
            case "aggressive":
                normalized = "aggressive";
                return true;
            default:
                normalized = "medium";
                return false;
        }
    }

    public static string NormalizeMode(string? raw)
    {
        string key = (raw ?? "").Trim().ToLowerInvariant();
        return key switch
        {
            "low" => "low",
            "aggressive" or "agg" => "aggressive",
            _ => "medium"
        };
    }

    public static OffloadRoutingMode ParseEnum(string? raw) => NormalizeMode(raw) switch
    {
        "low" => OffloadRoutingMode.Low,
        "aggressive" => OffloadRoutingMode.Aggressive,
        _ => OffloadRoutingMode.Medium
    };

    public static string ToModeString(OffloadRoutingMode mode) => mode switch
    {
        OffloadRoutingMode.Low => "low",
        OffloadRoutingMode.Aggressive => "aggressive",
        _ => "medium"
    };
}

public sealed record OfloConfig
{
    [JsonPropertyName("schemaVersion")] public int SchemaVersion { get; init; } = 2;
    [JsonPropertyName("configVersion")] public long ConfigVersion { get; init; } = 1;
    [JsonPropertyName("role")] public OfloRole Role { get; init; } = OfloRole.Standalone;
    [JsonPropertyName("networkLinkMode")] public ClusterNetworkLinkMode NetworkLinkMode { get; init; } = ClusterNetworkLinkMode.Lan;
    [JsonPropertyName("machineName")] public string MachineName { get; init; } = Environment.MachineName;
    [JsonPropertyName("lanHost")] public LanHostBinding? LanHost { get; init; }
    [JsonPropertyName("lastKnownLanHost")] public LanHostBinding? LastKnownLanHost { get; init; }
    [JsonPropertyName("activeModel")] public ActiveModelSelection ActiveModel { get; init; } = ActiveModelSelection.Empty;
    [JsonPropertyName("slots")] public SlotConfig Slots { get; init; } = SlotConfig.DefaultAuto;
    [JsonPropertyName("strataMode")] public string StrataMode { get; init; } = "auto";
    [JsonPropertyName("training")] public TrainingSelectionConfig Training { get; init; } = TrainingSelectionConfig.Default;
    [JsonPropertyName("routing")] public RoutingPolicyConfig Routing { get; set; } = new();
    [JsonPropertyName("ollamaModelsDir")] public string OllamaModelsDir { get; init; } = "";
    [JsonPropertyName("ggufModelDirs")] public List<string> GgufModelDirs { get; init; } = new();
    [JsonPropertyName("trainingDir")] public string TrainingDir { get; init; } = "";
    [JsonPropertyName("connectedHarnesses")] public List<string> ConnectedHarnesses { get; init; } = new();
    [JsonPropertyName("optedOutHarnesses")] public List<string> OptedOutHarnesses { get; init; } = new();
    [JsonPropertyName("serverMode")] public ServerModeConfig ServerMode { get; init; } = ServerModeConfig.Default;
    [JsonPropertyName("cluster")] public ClusterConfigDto Cluster { get; init; } = ClusterConfigDto.Default;
    [JsonPropertyName("updatedUtc")] public DateTimeOffset UpdatedUtc { get; init; } = DateTimeOffset.UtcNow;

    [JsonIgnore]
    public Domain.ConnectivityRole EffectiveConnectivityRole => Domain.ControlPlaneRoleExtensions.FromOfloConfig(this);

    public static OfloConfig Default { get; } = new();
}

public sealed record ServerModeConfig
{
    private string _level = "medium";

    [JsonPropertyName("level")]
    public string Level
    {
        get => _level;
        init => _level = NormalizeLevel(value);
    }

    [JsonPropertyName("autoRestoreOnReboot")]
    public bool AutoRestoreOnReboot { get; init; } = true;

    [JsonIgnore]
    public ServerModeLevel ParsedLevel => ParseLevel(Level);

    public static ServerModeConfig Default { get; } = new();

    public static string NormalizeLevel(string? raw) => (raw ?? "").Trim().ToLowerInvariant() switch
    {
        "low" or "light" => "low",
        "aggressive" or "agg" or "dedicatedai" or "dedicated" or "max" => "aggressive",
        _ => "medium"
    };

    public static bool TryParseLevel(string? raw, out ServerModeLevel level)
    {
        string key = (raw ?? "").Trim().ToLowerInvariant();
        switch (key)
        {
            case "low":
            case "light":
                level = ServerModeLevel.Low;
                return true;
            case "medium":
            case "med":
            case "safe":
            case "balanced":
                level = ServerModeLevel.Medium;
                return true;
            case "aggressive":
            case "agg":
            case "dedicatedai":
            case "dedicated":
            case "max":
                level = ServerModeLevel.Aggressive;
                return true;
            default:
                level = ServerModeLevel.Medium;
                return false;
        }
    }

    public static ServerModeLevel ParseLevel(string? raw) => NormalizeLevel(raw) switch
    {
        "low" => ServerModeLevel.Low,
        "aggressive" => ServerModeLevel.Aggressive,
        _ => ServerModeLevel.Medium
    };

    public static string ToLevelString(ServerModeLevel level) => level switch
    {
        ServerModeLevel.Low => "low",
        ServerModeLevel.Aggressive => "aggressive",
        _ => "medium"
    };

    public static string ToPowerShellLevelArg(ServerModeLevel level) => level switch
    {
        ServerModeLevel.Low => "Low",
        ServerModeLevel.Aggressive => "Aggressive",
        _ => "Medium"
    };
}

public sealed record LanHostBinding(
    [property: JsonPropertyName("ip")] string Ip,
    [property: JsonPropertyName("hostName")] string HostName,
    [property: JsonPropertyName("routerPort")] int RouterPort,
    [property: JsonPropertyName("monitorPort")] int MonitorPort,
    [property: JsonPropertyName("pairedAtUtc")] DateTimeOffset PairedAtUtc
);

public sealed record ModelCapabilityFlags(
    [property: JsonPropertyName("supportsDraftMtp")] bool SupportsDraftMtp,
    [property: JsonPropertyName("supportsFlashAttn")] bool SupportsFlashAttn,
    [property: JsonPropertyName("supportsUnifiedKv")] bool SupportsUnifiedKv,
    [property: JsonPropertyName("canStageForLlamaServer")] bool CanStageForLlamaServer,
    [property: JsonPropertyName("isInstruct")] bool IsInstruct,
    [property: JsonPropertyName("isBaseModel")] bool IsBaseModel,
    [property: JsonPropertyName("isMoe")] bool IsMoe,
    [property: JsonPropertyName("fallbackReason")] string? FallbackReason
)
{
    public static ModelCapabilityFlags SafeDefault { get; } = new(false, true, true, true, true, false, false, null);
}

public sealed record GgufHeaderInfo(
    [property: JsonPropertyName("ggufVersion")] uint GgufVersion,
    [property: JsonPropertyName("architecture")] string Architecture,
    [property: JsonPropertyName("quantization")] string Quantization,
    [property: JsonPropertyName("blockCount")] int BlockCount,
    [property: JsonPropertyName("kvLayerCount")] int KvLayerCount,
    [property: JsonPropertyName("headCount")] int HeadCount,
    [property: JsonPropertyName("headCountKv")] int HeadCountKv,
    [property: JsonPropertyName("headDimK")] int HeadDimK,
    [property: JsonPropertyName("headDimV")] int HeadDimV,
    [property: JsonPropertyName("contextLength")] int ContextLength,
    [property: JsonPropertyName("expertCount")] int ExpertCount,
    [property: JsonPropertyName("expertUsedCount")] int ExpertUsedCount,
    [property: JsonPropertyName("hasMtpTensors")] bool HasMtpTensors,
    [property: JsonPropertyName("hasChatTemplate")] bool HasChatTemplate,
    [property: JsonPropertyName("paramBillionsEst")] double ParamBillionsEst,
    [property: JsonPropertyName("embeddingLength")] int EmbeddingLength = 0,
    [property: JsonPropertyName("expertSharedCount")] int ExpertSharedCount = 0,
    [property: JsonPropertyName("encoderBlockCount")] int EncoderBlockCount = 0,
    [property: JsonPropertyName("hasEngramTensors")] bool HasEngramTensors = false,
    [property: JsonPropertyName("engramBytes")] ulong EngramBytes = 0,
    [property: JsonPropertyName("engramTensorNames")] string[]? EngramTensorNames = null,
    [property: JsonPropertyName("routedExpertBytes")] ulong RoutedExpertBytes = 0,
    [property: JsonPropertyName("nonExpertBytes")] ulong NonExpertBytes = 0,
    [property: JsonPropertyName("leadingDenseBlockCount")] int LeadingDenseBlockCount = 0,
    [property: JsonPropertyName("kvLoraRank")] int KvLoraRank = 0,
    [property: JsonPropertyName("ropeDim")] int RopeDim = 0,
    [property: JsonPropertyName("hasSparseAttn")] bool HasSparseAttn = false,
    [property: JsonPropertyName("hasPleTensors")] bool HasPleTensors = false,
    [property: JsonPropertyName("pleBytes")] ulong PleBytes = 0,
    [property: JsonPropertyName("denseFfnBytes")] ulong DenseFfnBytes = 0,
    [property: JsonPropertyName("embdAndOutputBytes")] ulong EmbdAndOutputBytes = 0,
    [property: JsonPropertyName("perLayer")] JsonElement[]? PerLayer = null,
    [property: JsonPropertyName("lookupSpans")] JsonElement[]? LookupSpans = null
)
{
    [JsonExtensionData]
    public Dictionary<string, JsonElement>? ExtraFields { get; set; }
}

public sealed record ActiveModelSelection(
    [property: JsonPropertyName("tag")] string Tag,
    [property: JsonPropertyName("digest")] string Digest,
    [property: JsonPropertyName("family")] string Family,
    [property: JsonPropertyName("paramSize")] string ParamSize,
    [property: JsonPropertyName("quant")] string Quant,
    [property: JsonPropertyName("sizeBytes")] long SizeBytes,
    [property: JsonPropertyName("nativeContextLength")] int NativeContextLength,
    [property: JsonPropertyName("ggufPaths")] string[] GgufPaths,
    [property: JsonPropertyName("capabilities")] ModelCapabilityFlags Capabilities,
    [property: JsonPropertyName("engineMode")] string EngineMode = "oflo-engine",
    [property: JsonPropertyName("gguf")] GgufHeaderInfo? Gguf = null
)
{
    public static ActiveModelSelection Empty { get; } = new(
        "", "", "", "", "", 0, 0, Array.Empty<string>(), ModelCapabilityFlags.SafeDefault, "oflo-engine", null);
}

public sealed record SlotConfig(
    [property: JsonPropertyName("mode")] SlotAllocationMode Mode,
    [property: JsonPropertyName("manualCount")] int ManualCount,
    [property: JsonPropertyName("resolvedCount")] int ResolvedCount,
    [property: JsonPropertyName("kvPerSlotTokens")] int KvPerSlotTokens,
    [property: JsonPropertyName("ctxTotalTokens")] int CtxTotalTokens,
    [property: JsonPropertyName("kvCacheType")] string KvCacheType,
    [property: JsonPropertyName("fitStatus")] VramFitStatus FitStatus,
    [property: JsonPropertyName("rationale")] string Rationale,
    [property: JsonPropertyName("resolvedKvCacheType")] string ResolvedKvCacheType = "",
    [property: JsonPropertyName("contextMode")] ContextWindowMode ContextMode = ContextWindowMode.Auto,
    [property: JsonPropertyName("manualContextTokens")] int? ManualContextTokens = null,
    [property: JsonPropertyName("strataSummary"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] StrataPlanSummary? StrataSummary = null
)
{
    [JsonIgnore]
    public string EffectiveKvCacheType =>
        Domain.StrataPlanClient.ResolveConcreteKvFallback(ResolvedKvCacheType, KvCacheType);

    public static SlotConfig DefaultAuto { get; } = new(
        SlotAllocationMode.Auto,
        4,
        4,
        32768,
        131072,
        "auto",
        VramFitStatus.UnknownHardware,
        "Pending GPU VRAM probe",
        ResolvedKvCacheType: "q8_0",
        ContextMode: ContextWindowMode.Auto,
        ManualContextTokens: null);
}

public sealed record SlotOptionPreview(
    [property: JsonPropertyName("slots")] int Slots,
    [property: JsonPropertyName("kvPerSlotTokens")] int KvPerSlotTokens,
    [property: JsonPropertyName("ctxTotalTokens")] int CtxTotalTokens,
    [property: JsonPropertyName("estimatedTotalVramMb")] long EstimatedTotalVramMb,
    [property: JsonPropertyName("fitStatus")] VramFitStatus FitStatus,
    [property: JsonPropertyName("rationale")] string Rationale
);

public sealed record OllamaModelDescriptor(
    [property: JsonPropertyName("tag")] string Tag,
    [property: JsonPropertyName("digest")] string Digest,
    [property: JsonPropertyName("family")] string Family,
    [property: JsonPropertyName("paramSize")] string ParamSize,
    [property: JsonPropertyName("quant")] string Quant,
    [property: JsonPropertyName("sizeBytes")] long SizeBytes,
    [property: JsonPropertyName("nativeContextLength")] int NativeContextLength,
    [property: JsonPropertyName("shardPaths")] string[] ShardPaths,
    [property: JsonPropertyName("shardDigests")] string[] ShardDigests,
    [property: JsonPropertyName("capabilities")] ModelCapabilityFlags Capabilities,
    [property: JsonPropertyName("gguf")] GgufHeaderInfo? Gguf,
    [property: JsonPropertyName("autoSlotPreview")] SlotConfig AutoSlotPreview
);

public sealed record DatasetPackSelection(
    [property: JsonPropertyName("packId")] string PackId,
    [property: JsonPropertyName("weight")] double Weight,
    [property: JsonPropertyName("customPath")] string? CustomPath = null,
    [property: JsonPropertyName("customHfRepo")] string? CustomHfRepo = null,
    [property: JsonPropertyName("customFormat")] string? CustomFormat = null
);

public sealed record MethodFeasibility(
    [property: JsonPropertyName("supportedByPacks")] bool SupportedByPacks,
    [property: JsonPropertyName("fitsVram")] bool FitsVram,
    [property: JsonPropertyName("estimatedVramGb")] double EstimatedVramGb,
    [property: JsonPropertyName("note")] string Note
);

public sealed record TrainingAdvisorRecommendation(
    [property: JsonPropertyName("recommendedMethod")] TrainingMethod RecommendedMethod,
    [property: JsonPropertyName("confidence")] double Confidence,
    [property: JsonPropertyName("headline")] string Headline,
    [property: JsonPropertyName("rationale")] string Rationale,
    [property: JsonPropertyName("warnings")] string[] Warnings,
    [property: JsonPropertyName("methodMatrix")] Dictionary<string, MethodFeasibility> MethodMatrix,
    [property: JsonPropertyName("evaluatedUtc")] DateTimeOffset EvaluatedUtc
);

public sealed record TrainingScheduleConfig
{
    [JsonPropertyName("enabled")] public bool Enabled { get; init; } = false;
    [JsonPropertyName("startTimeLocal")] public string StartTimeLocal { get; init; } = "08:00";
    [JsonPropertyName("endTimeLocal")] public string EndTimeLocal { get; init; } = "12:00";
    [JsonPropertyName("daysOfWeek")] public List<string> DaysOfWeek { get; init; } = new()
    {
        "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"
    };
    [JsonPropertyName("pauseOnActiveQuery")] public bool PauseOnActiveQuery { get; init; } = true;

    public static TrainingScheduleConfig Default { get; } = new();
}

public sealed record TrainingScheduleStatus(
    [property: JsonPropertyName("enabled")] bool Enabled,
    [property: JsonPropertyName("active")] bool Active,
    [property: JsonPropertyName("remainingSeconds")] int RemainingSeconds,
    [property: JsonPropertyName("nextStartLabel")] string NextStartLabel,
    [property: JsonPropertyName("windowLabel")] string WindowLabel
);

public sealed record TrainingSelectionConfig(
    [property: JsonPropertyName("method")] TrainingMethod Method,
    [property: JsonPropertyName("datasets")] List<DatasetPackSelection> Datasets,
    [property: JsonPropertyName("baseModelTag")] string BaseModelTag,
    [property: JsonPropertyName("baseModelDigest")] string BaseModelDigest,
    [property: JsonPropertyName("lastAdvisorSnapshot")] TrainingAdvisorRecommendation? LastAdvisorSnapshot,
    [property: JsonPropertyName("schedule")] TrainingScheduleConfig? Schedule = null,
    [property: JsonPropertyName("autoDatasetPacks")] bool AutoDatasetPacks = false,
    [property: JsonPropertyName("autoPackRationale")] string AutoPackRationale = ""
)
{
    [JsonIgnore]
    public TrainingScheduleConfig EffectiveSchedule => Schedule ?? TrainingScheduleConfig.Default;

    public static TrainingSelectionConfig Default { get; } = new(
        TrainingMethod.Sft,
        new List<DatasetPackSelection>
        {
            new("coding", 0.6),
            new("general", 0.4)
        },
        "",
        "",
        null,
        TrainingScheduleConfig.Default,
        false,
        "");
}

public sealed record LanBeaconPacket(
    [property: JsonPropertyName("proto")] string Proto,
    [property: JsonPropertyName("hostName")] string HostName,
    [property: JsonPropertyName("lanIp")] string LanIp,
    [property: JsonPropertyName("routerPort")] int RouterPort,
    [property: JsonPropertyName("monitorPort")] int MonitorPort,
    [property: JsonPropertyName("gpuName")] string GpuName,
    [property: JsonPropertyName("vramTotalMb")] int VramTotalMb,
    [property: JsonPropertyName("activeModel")] string ActiveModel,
    [property: JsonPropertyName("slots")] int Slots,
    [property: JsonPropertyName("pairingOpen")] bool PairingOpen,
    [property: JsonPropertyName("clusterCapable")] bool ClusterCapable = false,
    [property: JsonPropertyName("clusterPort"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] int ClusterPort = 0,
    [property: JsonPropertyName("linkClass"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] ClusterLinkClass LinkClass = ClusterLinkClass.Unknown
);

public sealed record DiscoveredLanHost(
    [property: JsonPropertyName("hostName")] string HostName,
    [property: JsonPropertyName("lanIp")] string LanIp,
    [property: JsonPropertyName("routerPort")] int RouterPort,
    [property: JsonPropertyName("monitorPort")] int MonitorPort,
    [property: JsonPropertyName("gpuName")] string GpuName,
    [property: JsonPropertyName("vramTotalMb")] int VramTotalMb,
    [property: JsonPropertyName("activeModel")] string ActiveModel,
    [property: JsonPropertyName("slots")] int Slots,
    [property: JsonPropertyName("pairingOpen")] bool PairingOpen,
    [property: JsonPropertyName("lastSeenUtc")] DateTimeOffset LastSeenUtc,
    [property: JsonPropertyName("clusterCapable")] bool ClusterCapable = false,
    [property: JsonPropertyName("clusterPort")] int? ClusterPort = null,
    [property: JsonPropertyName("linkClass")] ClusterLinkClass? LinkClass = null
);

public sealed record PairStartResponse(
    [property: JsonPropertyName("pin")] string Pin,
    [property: JsonPropertyName("expiresAtUtc")] DateTimeOffset ExpiresAtUtc,
    [property: JsonPropertyName("lanIps")] string[] LanIps,
    [property: JsonPropertyName("hostName")] string HostName,
    [property: JsonPropertyName("monitorPort")] int MonitorPort,
    [property: JsonPropertyName("routerPort")] int RouterPort
);

public sealed record PairClaimRequest(
    [property: JsonPropertyName("pin")] string Pin,
    [property: JsonPropertyName("clientName")] string ClientName
);

public sealed record PairClaimResponse(
    [property: JsonPropertyName("token")] string Token,
    [property: JsonPropertyName("hostName")] string HostName,
    [property: JsonPropertyName("lanIp")] string LanIp,
    [property: JsonPropertyName("routerPort")] int RouterPort,
    [property: JsonPropertyName("monitorPort")] int MonitorPort,
    [property: JsonPropertyName("pairedAtUtc")] DateTimeOffset PairedAtUtc,
    [property: JsonPropertyName("config")] OfloConfig Config,
    [property: JsonPropertyName("lanIps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string[]? LanIps = null
);

public sealed record PairUnpairRequest(
    [property: JsonPropertyName("clientName")] string? ClientName = null,
    [property: JsonPropertyName("nodeId")] string? NodeId = null,
    [property: JsonPropertyName("clientId")] string? ClientId = null,
    [property: JsonPropertyName("remoteIp")] string? RemoteIp = null
);

public sealed record PairUnpairResponse(
    [property: JsonPropertyName("ok")] bool Ok,
    [property: JsonPropertyName("unpaired")] bool Unpaired,
    [property: JsonPropertyName("removedCount")] int RemovedCount = 0
);

public sealed record PairStatusResponse(
    [property: JsonPropertyName("ok")] bool Ok,
    [property: JsonPropertyName("paired")] bool Paired,
    [property: JsonPropertyName("hostName")] string HostName = "",
    [property: JsonPropertyName("pairedClientCount")] int PairedClientCount = 0,
    [property: JsonPropertyName("lanIps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string[]? LanIps = null
);

public sealed record HarnessConfigTarget(
    [property: JsonPropertyName("path")] string Path,
    [property: JsonPropertyName("pointer")] string Pointer,
    [property: JsonPropertyName("entryKey")] string EntryKey,
    [property: JsonPropertyName("entryShape")] string EntryShape,
    [property: JsonPropertyName("openaiProviderPointer")] string? OpenaiProviderPointer = null,
    [property: JsonPropertyName("format")] string Format = "json"
);

public sealed record HarnessSessionSource(
    [property: JsonPropertyName("kind")] string Kind,
    [property: JsonPropertyName("path")] string Path,
    [property: JsonPropertyName("auxPath")] string? AuxPath = null,
    [property: JsonPropertyName("note")] string? Note = null
);

public sealed record HarnessUsageSource(
    [property: JsonPropertyName("kind")] string Kind,
    [property: JsonPropertyName("path")] string Path,
    [property: JsonPropertyName("auxPath")] string? AuxPath = null,
    [property: JsonPropertyName("provenance")] string Provenance = "estimated",
    [property: JsonPropertyName("note")] string? Note = null
);

public sealed record HarnessDescriptor(
    [property: JsonPropertyName("id")] string Id,
    [property: JsonPropertyName("displayName")] string DisplayName,
    [property: JsonPropertyName("category")] string Category,
    [property: JsonPropertyName("connectMode")] string ConnectMode,
    [property: JsonPropertyName("detectPaths")] string[] DetectPaths,
    [property: JsonPropertyName("executables")] string[] Executables,
    [property: JsonPropertyName("capabilities")] string[] Capabilities,
    [property: JsonPropertyName("configTarget")] HarnessConfigTarget? ConfigTarget = null,
    [property: JsonPropertyName("configTargets")] List<HarnessConfigTarget>? ConfigTargets = null,
    [property: JsonPropertyName("shortBadge")] string ShortBadge = "",
    [property: JsonPropertyName("accentColorDark")] string AccentColorDark = "#60A5FA",
    [property: JsonPropertyName("accentColorLight")] string AccentColorLight = "#1D4ED8",
    [property: JsonPropertyName("mcpServerKey")] string McpServerKey = "local-aide",
    [property: JsonPropertyName("openaiCompatible")] bool OpenaiCompatible = false,
    [property: JsonPropertyName("cloudUsageProvider")] string CloudUsageProvider = "multi",
    [property: JsonPropertyName("sessionSources")] List<HarnessSessionSource>? SessionSources = null,
    [property: JsonPropertyName("usageSources")] List<HarnessUsageSource>? UsageSources = null
)
{
    [JsonIgnore]
    public HarnessConfigTarget PrimaryConfigTarget =>
        (ConfigTargets is { Count: > 0 } ? ConfigTargets[0] : ConfigTarget)
        ?? new HarnessConfigTarget("", "/mcpServers", string.IsNullOrWhiteSpace(McpServerKey) ? "local-aide" : McpServerKey, "standard-stdio");

    [JsonIgnore]
    public IReadOnlyList<HarnessConfigTarget> AllConfigTargets =>
        ConfigTargets is { Count: > 0 }
            ? ConfigTargets
            : (ConfigTarget != null ? new[] { ConfigTarget } : Array.Empty<HarnessConfigTarget>());
}

public sealed record UniversalHarnessTemplate(
    [property: JsonPropertyName("openaiBaseUrlTemplate")] string OpenaiBaseUrlTemplate,
    [property: JsonPropertyName("apiKeyPlaceholder")] string ApiKeyPlaceholder,
    [property: JsonPropertyName("mcpServerName")] string McpServerName,
    [property: JsonPropertyName("mcpScriptRelPath")] string McpScriptRelPath,
    [property: JsonPropertyName("mcpBinaryName")] string McpBinaryName = "oflo-mcp.exe"
);

public sealed record HarnessRegistryDocument(
    [property: JsonPropertyName("schemaVersion")] int SchemaVersion,
    [property: JsonPropertyName("universal")] UniversalHarnessTemplate Universal,
    [property: JsonPropertyName("harnesses")] List<HarnessDescriptor> Harnesses
);

public sealed record HarnessStatus(
    [property: JsonPropertyName("id")] string Id,
    [property: JsonPropertyName("displayName")] string DisplayName,
    [property: JsonPropertyName("category")] string Category,
    [property: JsonPropertyName("connectMode")] string ConnectMode,
    [property: JsonPropertyName("installed")] bool Installed,
    [property: JsonPropertyName("connected")] bool Connected,
    [property: JsonPropertyName("detectedPath")] string DetectedPath,
    [property: JsonPropertyName("resolvedConfigPath")] string ResolvedConfigPath,
    [property: JsonPropertyName("capabilities")] string[] Capabilities,
    [property: JsonPropertyName("statusNote")] string StatusNote,
    [property: JsonPropertyName("shortBadge")] string ShortBadge = "",
    [property: JsonPropertyName("accentColorDark")] string AccentColorDark = "#60A5FA",
    [property: JsonPropertyName("accentColorLight")] string AccentColorLight = "#1D4ED8",
    [property: JsonPropertyName("openaiCompatible")] bool OpenaiCompatible = false,
    [property: JsonPropertyName("cloudUsageProvider")] string CloudUsageProvider = "multi",
    [property: JsonPropertyName("isOptedOut")] bool IsOptedOut = false
);

public sealed record HarnessActionResult(
    [property: JsonPropertyName("ok")] bool Ok,
    [property: JsonPropertyName("harnessId")] string HarnessId,
    [property: JsonPropertyName("action")] string Action,
    [property: JsonPropertyName("message")] string Message,
    [property: JsonPropertyName("backupPath")] string? BackupPath = null
);

[JsonConverter(typeof(JsonStringEnumConverter))]
public enum DiscoveryStatus
{
    Verified,
    AutoDetected,
    NotFound
}

public sealed record DiscoveredPathItem(
    [property: JsonPropertyName("id")] string Id,
    [property: JsonPropertyName("label")] string Label,
    [property: JsonPropertyName("path")] string Path,
    [property: JsonPropertyName("status")] DiscoveryStatus Status,
    [property: JsonPropertyName("detail")] string Detail
);

public sealed record EnvironmentDiscoveryReport(
    [property: JsonPropertyName("generatedUtc")] DateTimeOffset GeneratedUtc,
    [property: JsonPropertyName("items")] IReadOnlyList<DiscoveredPathItem> Items,
    [property: JsonPropertyName("detectedHarnessesCount")] int DetectedHarnessesCount,
    [property: JsonPropertyName("connectedHarnessesCount")] int ConnectedHarnessesCount
);
