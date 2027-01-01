using System;
using System.Collections.Generic;
using System.Text.Json.Serialization;

namespace LocalAideMonitor.Models;

public sealed class TelemetryEvent
{
    [JsonPropertyName("ts")] public string Ts { get; set; } = "";
    [JsonPropertyName("jobId")] public string JobId { get; set; } = "";
    [JsonPropertyName("slot")] public int Slot { get; set; }
    [JsonPropertyName("sourceHost")] public string SourceHost { get; set; } = "";
    [JsonPropertyName("caller")] public string Caller { get; set; } = "";
    [JsonPropertyName("callerModel"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? CallerModel { get; set; }
    [JsonPropertyName("callerChatId"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? CallerChatId { get; set; }
    [JsonPropertyName("targetHost")] public string TargetHost { get; set; } = "";
    [JsonPropertyName("model")] public string Model { get; set; } = "";
    [JsonPropertyName("mode")] public string Mode { get; set; } = "prompt";
    [JsonPropertyName("summary")] public string Summary { get; set; } = "";
    [JsonPropertyName("promptTokens")] public long PromptTokens { get; set; }
    [JsonPropertyName("completionTokens")] public long CompletionTokens { get; set; }
    [JsonPropertyName("tokensPerSec")] public double TokensPerSec { get; set; }
    [JsonPropertyName("durationMs")] public long DurationMs { get; set; }
    [JsonPropertyName("cacheHit")] public bool CacheHit { get; set; }
    [JsonPropertyName("status")] public string Status { get; set; } = "done";
    [JsonPropertyName("schemaVersion")] public int SchemaVersion { get; set; } = 1;
    [JsonPropertyName("tier")] public string Tier { get; set; } = "";
    [JsonPropertyName("rawPromptTokens"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public long? RawPromptTokens { get; set; }
    [JsonPropertyName("cachedKvTokens"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public long? CachedKvTokens { get; set; }
    [JsonPropertyName("uniqueContextTokens"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public long? UniqueContextTokens { get; set; }
    [JsonPropertyName("returnedCloudTokens"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public long? ReturnedCloudTokens { get; set; }
    [JsonPropertyName("netCloudTokensSaved"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public long? NetCloudTokensSaved { get; set; }
    [JsonPropertyName("synthetic")] public bool Synthetic { get; set; }
    [JsonPropertyName("resolvedInputPer1M"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public decimal? ResolvedInputPer1M { get; set; }
    [JsonPropertyName("resolvedOutputPer1M"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public decimal? ResolvedOutputPer1M { get; set; }
    [JsonPropertyName("resolvedCacheReadPer1M"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public decimal? ResolvedCacheReadPer1M { get; set; }
    [JsonPropertyName("pricingSource"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? PricingSource { get; set; }
    [JsonPropertyName("pricingMatchKind"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? PricingMatchKind { get; set; }
    [JsonPropertyName("avoidedCloudUsd"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public decimal? AvoidedCloudUsd { get; set; }
}

public sealed class ActiveJob
{
    [JsonPropertyName("jobId")] public string JobId { get; set; } = "";
    [JsonPropertyName("slot")] public int Slot { get; set; }
    [JsonPropertyName("sourceHost")] public string SourceHost { get; set; } = "";
    [JsonPropertyName("caller")] public string Caller { get; set; } = "";
    [JsonPropertyName("callerModel")] public string CallerModel { get; set; } = "";
    [JsonPropertyName("callerChatId")] public string CallerChatId { get; set; } = "";
    [JsonPropertyName("mode")] public string Mode { get; set; } = "";
    [JsonPropertyName("summary")] public string Summary { get; set; } = "";
    [JsonPropertyName("startedUtc")] public DateTime StartedUtc { get; set; }
    [JsonPropertyName("elapsedSec")] public int ElapsedSec { get; set; }
    [JsonPropertyName("liveTps")] public double LiveTps { get; set; }
}

public sealed class GpuInfo
{
    private string _name = "Unavailable";

    [JsonPropertyName("available")] public bool Available { get; set; }
    [JsonPropertyName("name")]
    public string Name
    {
        get => _name;
        set => _name = value ?? "Unavailable";
    }
    [JsonPropertyName("utilizationPct")] public int UtilizationPct { get; set; }
    [JsonPropertyName("vramUsedMb")] public int VramUsedMb { get; set; }
    [JsonPropertyName("vramTotalMb")] public int VramTotalMb { get; set; }
    [JsonPropertyName("tempC")] public double TempC { get; set; }
    [JsonPropertyName("backend"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? Backend { get; set; }
}

public sealed class OllamaModelInfo
{
    [JsonPropertyName("name")] public string Name { get; set; } = "";
    [JsonPropertyName("sizeVramMb")] public long SizeVramMb { get; set; }
    [JsonPropertyName("contextLength")] public int ContextLength { get; set; }
}

public sealed class ModeStat
{
    [JsonPropertyName("mode")] public string Mode { get; set; } = "";
    [JsonPropertyName("count")] public int Count { get; set; }
    [JsonPropertyName("tokensSaved")] public long TokensSaved { get; set; }
}

public sealed class IntelligenceBreakdown
{
    [JsonPropertyName("coding")] public double Coding { get; set; }
    [JsonPropertyName("knowledgeWork")] public double KnowledgeWork { get; set; }
    [JsonPropertyName("science")] public double Science { get; set; }
    [JsonPropertyName("general")] public double General { get; set; }
}

public sealed class TrainingStatus
{
    private string _state = "idle";
    private List<double> _lossHistory = new();
    private List<double> _evalLossHistory = new();
    private List<string> _logTail = new();
    private List<double> _testingLossHistory = new();
    private List<int> _testingLossStepIndices = new();
    private List<int> _lossStepIndices = new();
    private List<string> _diskWarnings = new();
    private List<FitTimelinePointModel> _fitTimeline = new();
    private List<string> _datasets = new();
    private List<string> _participatingNodes = new();
    private List<ClusterTrainingDeviceTelemetryDto> _devices = new();
    private Dictionary<string, TestingLossCategoryModel> _testingLossCategories = new();

    [JsonPropertyName("state")]
    public string State
    {
        get => _state;
        set => _state = value ?? "idle";
    }
    [JsonPropertyName("stage")] public string Stage { get; set; } = "";
    [JsonPropertyName("stageDetail")] public string StageDetail { get; set; } = "";
    [JsonPropertyName("stageIndex")] public int StageIndex { get; set; }
    [JsonPropertyName("stageTotal")] public int StageTotal { get; set; } = 5;
    [JsonPropertyName("startedUtc")] public string StartedUtc { get; set; } = "";
    [JsonPropertyName("updatedUtc")] public string UpdatedUtc { get; set; } = "";
    [JsonPropertyName("elapsedSec")] public int ElapsedSec { get; set; }
    [JsonPropertyName("etaSec")] public int? EtaSec { get; set; }
    [JsonPropertyName("step")] public int Step { get; set; }
    [JsonPropertyName("totalSteps")] public int TotalSteps { get; set; }
    [JsonPropertyName("epoch")] public double Epoch { get; set; }
    [JsonPropertyName("totalEpochs")] public double TotalEpochs { get; set; }
    [JsonPropertyName("progressPct")] public double ProgressPct { get; set; }
    [JsonPropertyName("loss")] public double? Loss { get; set; }
    [JsonPropertyName("startLoss")] public double? StartLoss { get; set; }
    [JsonPropertyName("bestLoss")] public double? BestLoss { get; set; }
    [JsonPropertyName("evalLoss")] public double? EvalLoss { get; set; }
    [JsonPropertyName("learningRate")] public double? LearningRate { get; set; }
    [JsonPropertyName("gradNorm")] public double? GradNorm { get; set; }
    [JsonPropertyName("trainTokensPerSec")] public double TrainTokensPerSec { get; set; }
    [JsonPropertyName("samplesPerSec")] public double SamplesPerSec { get; set; }
    [JsonPropertyName("lossHistory")]
    public List<double> LossHistory
    {
        get => _lossHistory;
        set => _lossHistory = value ?? new();
    }
    [JsonPropertyName("evalLossHistory")]
    public List<double> EvalLossHistory
    {
        get => _evalLossHistory;
        set => _evalLossHistory = value ?? new();
    }
    [JsonPropertyName("datasetRows")] public int DatasetRows { get; set; }
    [JsonPropertyName("holdoutRows")] public int HoldoutRows { get; set; }
    [JsonPropertyName("adapterVersion")] public string AdapterVersion { get; set; } = "";
    [JsonPropertyName("baseModelLabel")] public string BaseModelLabel { get; set; } = "";
    [JsonPropertyName("loraConfigSummary")] public string LoraConfigSummary { get; set; } = "";
    [JsonPropertyName("downloadGb")] public double DownloadGb { get; set; }
    [JsonPropertyName("downloadTotalGb")] public double DownloadTotalGb { get; set; }
    [JsonPropertyName("baselineScore")] public double? BaselineScore { get; set; }
    [JsonPropertyName("baseIntelligenceScore")] public double? BaseIntelligenceScore { get; set; }
    [JsonPropertyName("currentIntelligenceScore")] public double? CurrentIntelligenceScore { get; set; }
    [JsonPropertyName("intelligenceBreakdown")] public IntelligenceBreakdown? IntelligenceBreakdown { get; set; }
    [JsonPropertyName("logTail")]
    public List<string> LogTail
    {
        get => _logTail;
        set => _logTail = value ?? new();
    }
    [JsonPropertyName("lastResult")] public string LastResult { get; set; } = "";
    [JsonPropertyName("lastScore")] public double? LastScore { get; set; }
    [JsonPropertyName("activeVersion")] public string ActiveVersion { get; set; } = "base";
    [JsonPropertyName("pid")] public int? Pid { get; set; } = 0;
    [JsonPropertyName("continuousEnabled")] public bool ContinuousEnabled { get; set; }
    [JsonPropertyName("stopRequested")] public bool StopRequested { get; set; }
    [JsonPropertyName("round")] public int Round { get; set; }
    [JsonPropertyName("promotedCount")] public int PromotedCount { get; set; }
    [JsonPropertyName("improvedSincePromote")] public int ImprovedSincePromote { get; set; }
    [JsonPropertyName("testingLoss")] public double? TestingLoss { get; set; }
    [JsonPropertyName("baseTestingLoss")] public double? BaseTestingLoss { get; set; }
    [JsonPropertyName("bestTestingLoss")] public double? BestTestingLoss { get; set; }
    [JsonPropertyName("liveTestingLoss")] public double? LiveTestingLoss { get; set; }
    [JsonPropertyName("freshTestingLoss")] public double? FreshTestingLoss { get; set; }
    [JsonPropertyName("microTestingLoss")] public double? MicroTestingLoss { get; set; }
    [JsonPropertyName("testingLossCi95")] public double? TestingLossCi95 { get; set; }
    [JsonPropertyName("testingLossPairedSe")] public double? TestingLossPairedSe { get; set; }
    [JsonPropertyName("testingLossPairedZ")] public double? TestingLossPairedZ { get; set; }
    [JsonPropertyName("anchorFreshDrift")] public double? AnchorFreshDrift { get; set; }
    [JsonPropertyName("anchorFreshDriftEma")] public double? AnchorFreshDriftEma { get; set; }
    [JsonPropertyName("testingLossCategories")]
    public Dictionary<string, TestingLossCategoryModel> TestingLossCategories
    {
        get => _testingLossCategories;
        set => _testingLossCategories = value ?? new();
    }
    [JsonPropertyName("auditTestingLoss")] public double? AuditTestingLoss { get; set; }
    [JsonPropertyName("liveAuditTestingLoss")] public double? LiveAuditTestingLoss { get; set; }
    [JsonPropertyName("auditPairedSe")] public double? AuditPairedSe { get; set; }
    [JsonPropertyName("auditPairedZ")] public double? AuditPairedZ { get; set; }
    [JsonPropertyName("evalSchemaVersion")] public int EvalSchemaVersion { get; set; } = 1;
    [JsonPropertyName("testingLossHistory")]
    public List<double> TestingLossHistory
    {
        get => _testingLossHistory;
        set => _testingLossHistory = value ?? new();
    }
    [JsonPropertyName("testingLossStepIndices")]
    public List<int> TestingLossStepIndices
    {
        get => _testingLossStepIndices;
        set => _testingLossStepIndices = value ?? new();
    }
    [JsonPropertyName("lossStepIndices")]
    public List<int> LossStepIndices
    {
        get => _lossStepIndices;
        set => _lossStepIndices = value ?? new();
    }
    [JsonPropertyName("lossHistoryStartStep")] public int LossHistoryStartStep { get; set; }
    [JsonPropertyName("globalStep")] public int GlobalStep { get; set; }
    [JsonPropertyName("completedRounds")] public int CompletedRounds { get; set; }
    [JsonPropertyName("highestVersionNum")] public int HighestVersionNum { get; set; }
    [JsonPropertyName("candidateVersion")] public string CandidateVersion { get; set; } = "";
    [JsonPropertyName("consecutiveRejections")] public int ConsecutiveRejections { get; set; }
    [JsonPropertyName("maxConsecutiveRejections")] public int MaxConsecutiveRejections { get; set; } = 3;
    [JsonPropertyName("loopHealth")] public string LoopHealth { get; set; } = "";
    [JsonPropertyName("diskWarnings")]
    public List<string> DiskWarnings
    {
        get => _diskWarnings;
        set => _diskWarnings = value ?? new();
    }
    [JsonPropertyName("aaProbeDelta")] public AaProbeDeltaModel? AaProbeDelta { get; set; }
    [JsonPropertyName("testRows")] public int TestRows { get; set; }
    [JsonPropertyName("diskFreedGb")] public double DiskFreedGb { get; set; }
    [JsonPropertyName("activeModelDigest")] public string ActiveModelDigest { get; set; } = "";
    [JsonPropertyName("weightDecay")] public double? WeightDecay { get; set; }
    [JsonPropertyName("roundSteps")] public int? RoundSteps { get; set; }
    [JsonPropertyName("reuseFraction")] public double? ReuseFraction { get; set; }
    [JsonPropertyName("fit")] public FitStatusModel? Fit { get; set; }
    [JsonPropertyName("fitTimeline")]
    public List<FitTimelinePointModel> FitTimeline
    {
        get => _fitTimeline;
        set => _fitTimeline = value ?? new();
    }
    [JsonPropertyName("method")] public string Method { get; set; } = "";
    [JsonPropertyName("datasets")]
    public List<string> Datasets
    {
        get => _datasets;
        set => _datasets = value ?? new();
    }
    [JsonPropertyName("baseModelTag")] public string BaseModelTag { get; set; } = "";
    [JsonPropertyName("baseModelDigest")] public string BaseModelDigest { get; set; } = "";
    [JsonPropertyName("grpoMeanReward")] public double? GrpoMeanReward { get; set; }
    [JsonPropertyName("grpoPassRate")] public double? GrpoPassRate { get; set; }
    [JsonPropertyName("grpoKlDivergence")] public double? GrpoKlDivergence { get; set; }
    [JsonPropertyName("dpoRewardMargin")] public double? DpoRewardMargin { get; set; }
    [JsonPropertyName("dpoWinAccuracy")] public double? DpoWinAccuracy { get; set; }
    [JsonPropertyName("clusterTrainingActive")] public bool ClusterTrainingActive { get; set; }
    [JsonPropertyName("participatingNodes")]
    public List<string> ParticipatingNodes
    {
        get => _participatingNodes;
        set => _participatingNodes = value ?? new();
    }
    [JsonPropertyName("syncStrategy")] public string SyncStrategy { get; set; } = "";
    [JsonPropertyName("combinedVramMb")] public long CombinedVramMb { get; set; }
    [JsonPropertyName("clusterSyncRound")] public int ClusterSyncRound { get; set; }
    [JsonPropertyName("clusterCoordinatorUrl")] public string ClusterCoordinatorUrl { get; set; } = "";
    [JsonPropertyName("trainingSessionId")] public string TrainingSessionId { get; set; } = "";
    [JsonPropertyName("runOrigin")] public string RunOrigin { get; set; } = "";
    [JsonPropertyName("freshSession")] public bool FreshSession { get; set; }
    [JsonPropertyName("parallelismMode")] public string ParallelismMode { get; set; } = "";
    [JsonPropertyName("clusterError")] public string ClusterError { get; set; } = "";
    [JsonPropertyName("degradedSoloReason")] public string DegradedSoloReason { get; set; } = "";
    [JsonPropertyName("containerEngine")] public bool ContainerEngine { get; set; }
    [JsonPropertyName("trainerBackend")] public string TrainerBackend { get; set; } = "";
    [JsonPropertyName("hardwareBackend")] public string HardwareBackend { get; set; } = "";
    [JsonPropertyName("runtimeMode")] public string RuntimeMode { get; set; } = "";
    [JsonPropertyName("activeLinkClass")] public string ActiveLinkClass { get; set; } = "";
    [JsonPropertyName("rttMs"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public double? RttMs { get; set; }
    [JsonPropertyName("goodputMbps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public double? GoodputMbps { get; set; }
    [JsonPropertyName("telemetryUrl"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? TelemetryUrl { get; set; }
    [JsonPropertyName("devices")]
    public List<ClusterTrainingDeviceTelemetryDto> Devices
    {
        get => _devices;
        set => _devices = value ?? new();
    }
    [JsonPropertyName("strataTraining"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public StrataTrainingTelemetryDto? StrataTraining { get; set; }
    [JsonPropertyName("exportedGgufLoraPath"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public string? ExportedGgufLoraPath { get; set; }
}

public sealed class AaProbeDeltaModel
{
    [JsonPropertyName("suiteHash")] public string SuiteHash { get; set; } = "";
    [JsonPropertyName("probeCount")] public int ProbeCount { get; set; }
    [JsonPropertyName("liveRaw")] public double? LiveRaw { get; set; }
    [JsonPropertyName("candRaw")] public double? CandRaw { get; set; }
    [JsonPropertyName("rawDelta")] public double? RawDelta { get; set; }
    [JsonPropertyName("wins")] public int Wins { get; set; }
    [JsonPropertyName("losses")] public int Losses { get; set; }
    [JsonPropertyName("ties")] public int Ties { get; set; }
    [JsonPropertyName("mcnemarP")] public double? McnemarP { get; set; }
}

public sealed class TestingLossCategoryModel
{
    [JsonPropertyName("category")] public string Category { get; set; } = "";
    [JsonPropertyName("count")] public int Count { get; set; }
    [JsonPropertyName("macroLoss")] public double MacroLoss { get; set; }
    [JsonPropertyName("microLoss")] public double MicroLoss { get; set; }
    [JsonPropertyName("weight")] public double Weight { get; set; }
    [JsonPropertyName("pairedDelta")] public double? PairedDelta { get; set; }
    [JsonPropertyName("pairedSe")] public double? PairedSe { get; set; }
}

public sealed class FitSignalsModel
{
    [JsonPropertyName("testSlope")] public double? TestSlope { get; set; }
    [JsonPropertyName("testZ")] public double? TestZ { get; set; }
    [JsonPropertyName("trainSlope")] public double? TrainSlope { get; set; }
    [JsonPropertyName("trainZ")] public double? TrainZ { get; set; }
    [JsonPropertyName("gap")] public double? Gap { get; set; }
    [JsonPropertyName("gapRef")] public double? GapRef { get; set; }
    [JsonPropertyName("gapDelta")] public double? GapDelta { get; set; }
    [JsonPropertyName("gapSlope")] public double? GapSlope { get; set; }
    [JsonPropertyName("gapZ")] public double? GapZ { get; set; }
    [JsonPropertyName("generalizationRatio")] public double? GeneralizationRatio { get; set; }
    [JsonPropertyName("sigma")] public double? Sigma { get; set; }
    [JsonPropertyName("riseFromBest")] public double? RiseFromBest { get; set; }
    [JsonPropertyName("riseZ")] public double? RiseZ { get; set; }
}

public sealed class FitLeversModel
{
    [JsonPropertyName("lr")] public double? Lr { get; set; }
    [JsonPropertyName("wd")] public double? Wd { get; set; }
    [JsonPropertyName("roundSteps")] public int? RoundSteps { get; set; }
    [JsonPropertyName("reuseFraction")] public double? ReuseFraction { get; set; }
}

public sealed class FitEventModel
{
    [JsonPropertyName("round")] public int Round { get; set; }
    [JsonPropertyName("kind")] public string Kind { get; set; } = "";
    [JsonPropertyName("lever")] public string Lever { get; set; } = "";
    [JsonPropertyName("reason")] public string Reason { get; set; } = "";
    [JsonPropertyName("verdictState")] public string VerdictState { get; set; } = "";
    [JsonPropertyName("confidence")] public double Confidence { get; set; }
    [JsonPropertyName("effectiveRound")] public int EffectiveRound { get; set; }
    [JsonPropertyName("timestampUtc")] public string TimestampUtc { get; set; } = "";
    [JsonPropertyName("label")] public string Label { get; set; } = "";
}

public sealed class FitControllerModel
{
    [JsonPropertyName("mode")] public string Mode { get; set; } = "act";
    [JsonPropertyName("phase")] public string Phase { get; set; } = "idle";
    [JsonPropertyName("trialProgress")] public string? TrialProgress { get; set; }
    [JsonPropertyName("cooldownLeft")] public int CooldownLeft { get; set; }
    [JsonPropertyName("levers")] public FitLeversModel? Levers { get; set; }
    [JsonPropertyName("lastEvent")] public FitEventModel? LastEvent { get; set; }
}

public sealed class FitStatusModel
{
    [JsonPropertyName("round")] public int Round { get; set; }
    [JsonPropertyName("state")] public string State { get; set; } = "warming_up";
    [JsonPropertyName("subtype")] public string? Subtype { get; set; }
    [JsonPropertyName("severity")] public string Severity { get; set; } = "neutral";
    [JsonPropertyName("confidence")] public double Confidence { get; set; }
    [JsonPropertyName("nValid")] public int NValid { get; set; }
    [JsonPropertyName("warmupTarget")] public int WarmupTarget { get; set; } = 3;
    [JsonPropertyName("isPartial")] public bool IsPartial { get; set; }
    [JsonPropertyName("actionable")] public bool Actionable { get; set; }
    [JsonPropertyName("explanation")] public string Explanation { get; set; } = "";
    [JsonPropertyName("signals")] public FitSignalsModel? Signals { get; set; }
    [JsonPropertyName("controller")] public FitControllerModel? Controller { get; set; }
}

public sealed class FitTimelinePointModel
{
    [JsonPropertyName("round")] public int Round { get; set; }
    [JsonPropertyName("stepStart")] public int StepStart { get; set; }
    [JsonPropertyName("stepEnd")] public int StepEnd { get; set; }
    [JsonPropertyName("state")] public string State { get; set; } = "warming_up";
    [JsonPropertyName("subtype")] public string? Subtype { get; set; }
    [JsonPropertyName("confidence")] public double Confidence { get; set; }
    [JsonPropertyName("isPartial")] public bool IsPartial { get; set; }
    [JsonPropertyName("explanation")] public string Explanation { get; set; } = "";
    [JsonPropertyName("correctionLabel")] public string? CorrectionLabel { get; set; }
    [JsonPropertyName("correctionKind")] public string? CorrectionKind { get; set; }
}

[JsonConverter(typeof(JsonStringEnumConverter))]
public enum SnapshotSourceKind
{
    Local,
    RemoteLanHost,
    CachedFallback
}

public sealed class StatsSnapshot
{
    private string _source = "local";
    private string _serverHost = "";
    private List<double> _tpsHistory = new();
    private List<double> _gpuHistory = new();
    private List<double> _vramHistory = new();
    private GpuInfo _gpu = new();
    private List<OllamaModelInfo> _loadedModels = new();
    private List<ActiveJob> _activeJobs = new();
    private List<ModeStat> _modeBreakdown = new();
    private List<TelemetryEvent> _recentJobs = new();
    private TrainingStatus _trainingStatus = new();
    private List<ContributingGpuNodeDto> _contributingNodes = new();
    private List<ContributingGpuNodeDto> _configuredPendingNodes = new();

    [JsonPropertyName("generatedUtc")] public DateTime GeneratedUtc { get; set; } = DateTime.UtcNow;
    [JsonPropertyName("source")]
    public string Source
    {
        get => _source;
        set => _source = value ?? "local";
    }
    [JsonPropertyName("sourceKind")] public SnapshotSourceKind SourceKind { get; set; } = SnapshotSourceKind.Local;
    [JsonPropertyName("serverOnline")] public bool ServerOnline { get; set; }
    [JsonPropertyName("quietHours")] public bool QuietHours { get; set; }
    [JsonPropertyName("activeLocked")] public bool ActiveLocked { get; set; }
    [JsonPropertyName("pidAlive")] public bool PidAlive { get; set; }
    [JsonPropertyName("pausedForQuery")] public bool PausedForQuery { get; set; }
    [JsonPropertyName("serverHost")]
    public string ServerHost
    {
        get => _serverHost;
        set => _serverHost = value ?? "";
    }
    [JsonPropertyName("maxSlots")] public int MaxSlots { get; set; } = 5;
    [JsonPropertyName("activeSlots")] public int ActiveSlots { get; set; }
    [JsonPropertyName("currentTps")] public double CurrentTps { get; set; }
    [JsonPropertyName("avgTps")] public double AvgTps { get; set; }
    [JsonPropertyName("peakTps")] public double PeakTps { get; set; }
    [JsonPropertyName("tpsHistory")]
    public List<double> TpsHistory
    {
        get => _tpsHistory;
        set => _tpsHistory = value ?? new();
    }
    [JsonPropertyName("gpuHistory")]
    public List<double> GpuHistory
    {
        get => _gpuHistory;
        set => _gpuHistory = value ?? new();
    }
    [JsonPropertyName("vramHistory")]
    public List<double> VramHistory
    {
        get => _vramHistory;
        set => _vramHistory = value ?? new();
    }
    [JsonPropertyName("totalCalls")] public int TotalCalls { get; set; }
    [JsonPropertyName("cacheHits")] public int CacheHits { get; set; }
    [JsonPropertyName("cacheHitRatePct")] public double CacheHitRatePct { get; set; }
    [JsonPropertyName("todayTokensSaved")] public long TodayTokensSaved { get; set; }
    [JsonPropertyName("totalTokensSaved")] public long TotalTokensSaved { get; set; }
    [JsonPropertyName("gpu")]
    public GpuInfo Gpu
    {
        get => _gpu;
        set => _gpu = value ?? new GpuInfo();
    }
    [JsonPropertyName("loadedModels")]
    public List<OllamaModelInfo> LoadedModels
    {
        get => _loadedModels;
        set => _loadedModels = value ?? new();
    }
    [JsonPropertyName("activeJobs")]
    public List<ActiveJob> ActiveJobs
    {
        get => _activeJobs;
        set => _activeJobs = value ?? new();
    }
    [JsonPropertyName("modeBreakdown")]
    public List<ModeStat> ModeBreakdown
    {
        get => _modeBreakdown;
        set => _modeBreakdown = value ?? new();
    }
    [JsonPropertyName("recentJobs")]
    public List<TelemetryEvent> RecentJobs
    {
        get => _recentJobs;
        set => _recentJobs = value ?? new();
    }
    [JsonPropertyName("trainingStatus")]
    public TrainingStatus TrainingStatus
    {
        get => _trainingStatus;
        set => _trainingStatus = value ?? new TrainingStatus();
    }
    [JsonPropertyName("serverMode")] public ServerModeSnapshot? ServerMode { get; set; }
    [JsonPropertyName("routerStatus")] public RouterStatusSnapshot? RouterStatus { get; set; }
    [JsonPropertyName("cluster")] public NetcodeTelemetryDto? Cluster { get; set; }
    [JsonPropertyName("contributingNodes")]
    public List<ContributingGpuNodeDto> ContributingNodes
    {
        get => _contributingNodes;
        set => _contributingNodes = value ?? new();
    }
    [JsonPropertyName("configuredPendingNodes")]
    public List<ContributingGpuNodeDto> ConfiguredPendingNodes
    {
        get => _configuredPendingNodes;
        set => _configuredPendingNodes = value ?? new();
    }
    [JsonPropertyName("serverLanIps"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<string>? ServerLanIps { get; set; }
    [JsonPropertyName("configVersion")] public long ConfigVersion { get; set; }
}

public sealed class RouterSlotInfo
{
    [JsonPropertyName("id")] public int Id { get; set; }
    [JsonPropertyName("busy")] public bool Busy { get; set; }
    [JsonPropertyName("lane")] public string? Lane { get; set; }
    [JsonPropertyName("hasPrefix")] public bool HasPrefix { get; set; }
}

public sealed class RouterMtpTelemetry
{
    [JsonPropertyName("active")] public bool Active { get; set; }
    [JsonPropertyName("specType")] public string SpecType { get; set; } = "";
    [JsonPropertyName("draftTokensTotal")] public long DraftTokensTotal { get; set; }
    [JsonPropertyName("acceptedTokensTotal")] public long AcceptedTokensTotal { get; set; }
    [JsonPropertyName("draftStepsTotal")] public long DraftStepsTotal { get; set; }
    [JsonPropertyName("acceptRatePct")] public double AcceptRatePct { get; set; }
    [JsonPropertyName("tokensPerStep")] public double TokensPerStep { get; set; }
    [JsonPropertyName("pos0AcceptPct")] public double Pos0AcceptPct { get; set; }
    [JsonPropertyName("backendsWithMtp")] public int BackendsWithMtp { get; set; }
    [JsonPropertyName("totalBackends")] public int TotalBackends { get; set; }
    [JsonPropertyName("strataDecodeTps")] public double StrataDecodeTps { get; set; }
    [JsonPropertyName("strataPromptTps")] public double StrataPromptTps { get; set; }
    [JsonPropertyName("strataMoeCacheHitRate")] public double? StrataMoeCacheHitRate { get; set; }
    [JsonPropertyName("moeCacheHitsTotal")] public long MoeCacheHitsTotal { get; set; }
    [JsonPropertyName("moeCacheMissesTotal")] public long MoeCacheMissesTotal { get; set; }
    [JsonPropertyName("moeCacheBytesUploadedTotal")] public long MoeCacheBytesUploadedTotal { get; set; }
    [JsonPropertyName("moeCacheDioBytesTotal")] public long MoeCacheDioBytesTotal { get; set; }
    [JsonPropertyName("strataDioThroughputGbps")] public double? StrataDioThroughputGbps { get; set; }
    [JsonPropertyName("activeCpuShare")] public double ActiveCpuShare { get; set; }
    [JsonPropertyName("topologyFingerprint")] public string TopologyFingerprint { get; set; } = "";
}

public sealed class RouterStatusSnapshot
{
    private List<RouterSlotInfo> _slots = new();

    [JsonPropertyName("engine")] public string Engine { get; set; } = "";
    [JsonPropertyName("upstream")] public string Upstream { get; set; } = "";
    [JsonPropertyName("locked")] public bool Locked { get; set; }
    [JsonPropertyName("lockReason")] public string? LockReason { get; set; }
    [JsonPropertyName("maxSlots")] public int MaxSlots { get; set; } = 5;
    [JsonPropertyName("queueDepth")] public int QueueDepth { get; set; }
    [JsonPropertyName("slots")]
    public List<RouterSlotInfo> Slots
    {
        get => _slots;
        set => _slots = value ?? new();
    }
    [JsonPropertyName("loadMode")] public string LoadMode { get; set; } = "";
    [JsonPropertyName("cacheRamMiB")] public int CacheRamMiB { get; set; }
    [JsonPropertyName("mtp")] public RouterMtpTelemetry? Mtp { get; set; }
}

public sealed class PauseForQueryState
{
    [JsonPropertyName("pausedAtUtc")] public string PausedAtUtc { get; set; } = "";
    [JsonPropertyName("lastTouchUtc")] public string LastTouchUtc { get; set; } = "";
    [JsonPropertyName("reason")] public string Reason { get; set; } = "query";
    [JsonPropertyName("idleResumeSecs")] public int IdleResumeSecs { get; set; } = 120;
    [JsonPropertyName("wasContinuous")] public bool WasContinuous { get; set; }
    [JsonPropertyName("wasInNightlyWindow")] public bool WasInNightlyWindow { get; set; }
}
