using System;
using System.Collections.Generic;
using System.Text.Json.Serialization;

namespace LocalAideMonitor.Models;

public enum ChatHostKind
{
    Fleet = 0,
    Antigravity = 1,
    Cursor = 2,
    ClaudeCode = 3,
    Codex = 4,
    VSCode = 5,
    Windsurf = 6,
    Cline = 7,
    OpenCode = 8,
    RooCode = 9,
    Continue = 10,
    Aider = 11,
    Zed = 12,
    GeminiCli = 13,
    KiloCode = 14
}

public enum CorrelationConfidence
{
    ExactId = 0,
    RepoWindow = 1,
    RepoShared = 2,
    FleetOnly = 3
}

public sealed class NativeTelemetryConfigDto
{
    [JsonPropertyName("localAideStateDir")] public string LocalAideStateDir { get; set; } = "";
    [JsonPropertyName("graphifyHomeDir")] public string GraphifyHomeDir { get; set; } = "";
    [JsonPropertyName("antigravityBrainDir")] public string AntigravityBrainDir { get; set; } = "";
    [JsonPropertyName("maxLogLines")] public int MaxLogLines { get; set; } = 120;
    [JsonPropertyName("windowMinutes")] public long WindowMinutes { get; set; } = 1440;
}

public sealed class NativeActiveChatInputDto
{
    [JsonPropertyName("chatId")] public string ChatId { get; set; } = "";
    [JsonPropertyName("host")] public string Host { get; set; } = "";
    [JsonPropertyName("title")] public string Title { get; set; } = "";
    [JsonPropertyName("workspaceRoot")] public string WorkspaceRoot { get; set; } = "";
    [JsonPropertyName("transcriptPath")] public string TranscriptPath { get; set; } = "";
    [JsonPropertyName("isActive")] public bool IsActive { get; set; }
    [JsonPropertyName("lastModifiedMs")] public long LastModifiedMs { get; set; }
}

public sealed class NativeTelemetryPollRequestDto
{
    [JsonPropertyName("nowUnixMs")] public long NowUnixMs { get; set; }
    [JsonPropertyName("chats")] public List<NativeActiveChatInputDto> Chats { get; set; } = new();
}

public sealed class CircuitBreakerDto
{
    [JsonPropertyName("state")] public string State { get; set; } = "unknown";
    [JsonPropertyName("consecutiveFailures")] public int ConsecutiveFailures { get; set; }
    [JsonPropertyName("remainingSec")] public long RemainingSec { get; set; }
    [JsonPropertyName("lastError")] public string LastError { get; set; } = "";
}

public sealed class HookBlockSummaryDto
{
    [JsonPropertyName("ts")] public string Ts { get; set; } = "";
    [JsonPropertyName("hook")] public string Hook { get; set; } = "";
    [JsonPropertyName("platform")] public string Platform { get; set; } = "";
    [JsonPropertyName("tool")] public string Tool { get; set; } = "";
    [JsonPropertyName("target")] public string Target { get; set; } = "";
    [JsonPropertyName("reason")] public string Reason { get; set; } = "";
}

public sealed class SupervisorRollupDto
{
    [JsonPropertyName("totalHookBlocks")] public long TotalHookBlocks { get; set; }
    [JsonPropertyName("blocksByHook")] public Dictionary<string, long> BlocksByHook { get; set; } = new();
    [JsonPropertyName("lastHookBlock")] public HookBlockSummaryDto? LastHookBlock { get; set; }
    [JsonPropertyName("lastHookAgeSec")] public long LastHookAgeSec { get; set; } = -1;
    [JsonPropertyName("localAideCircuit")] public CircuitBreakerDto LocalAideCircuit { get; set; } = new();
    [JsonPropertyName("activeModelVersion")] public string ActiveModelVersion { get; set; } = "";
    [JsonPropertyName("activeModelName")] public string ActiveModelName { get; set; } = "";
    [JsonPropertyName("activeModelDigest")] public string ActiveModelDigest { get; set; } = "";
    [JsonPropertyName("toolCacheFiles")] public long ToolCacheFiles { get; set; }
    [JsonPropertyName("toolCacheBytes")] public long ToolCacheBytes { get; set; }
    [JsonPropertyName("slotLocksActive")] public List<int> SlotLocksActive { get; set; } = new();
}

public sealed class ZeroLlmRollupDto
{
    [JsonPropertyName("parserCalls")] public long ParserCalls { get; set; }
    [JsonPropertyName("parserTokensSaved")] public long ParserTokensSaved { get; set; }
    [JsonPropertyName("skeletonCalls")] public long SkeletonCalls { get; set; }
    [JsonPropertyName("repomapCalls")] public long RepomapCalls { get; set; }
    [JsonPropertyName("readSmartZeroLlmCalls")] public long ReadSmartZeroLlmCalls { get; set; }
    [JsonPropertyName("fastDirectCalls")] public long FastDirectCalls { get; set; }
    [JsonPropertyName("triageDirectCalls")] public long TriageDirectCalls { get; set; }
    [JsonPropertyName("postCompressCalls")] public long PostCompressCalls { get; set; }
    [JsonPropertyName("cacheHits")] public long CacheHits { get; set; }
    [JsonPropertyName("totalLocalCalls")] public long TotalLocalCalls { get; set; }
    [JsonPropertyName("graphifyQueriedSessions")] public long GraphifyQueriedSessions { get; set; }
    [JsonPropertyName("graphifyFullReads")] public long GraphifyFullReads { get; set; }
    [JsonPropertyName("hookOffloads")] public long HookOffloads { get; set; }
}

public sealed class LocalAgentFileDto
{
    [JsonPropertyName("jobId")] public string JobId { get; set; } = "";
    [JsonPropertyName("label")] public string Label { get; set; } = "";
    [JsonPropertyName("name")] public string Name { get; set; } = "";
    [JsonPropertyName("status")] public string Status { get; set; } = "";
    [JsonPropertyName("slot")] public int Slot { get; set; }
    [JsonPropertyName("step")] public int Step { get; set; }
    [JsonPropertyName("maxSteps")] public int MaxSteps { get; set; }
    [JsonPropertyName("lastAction")] public string LastAction { get; set; } = "";
    [JsonPropertyName("recentActions")] public List<string> RecentActions { get; set; } = new();
    [JsonPropertyName("filesChanged")] public List<string> FilesChanged { get; set; } = new();
    [JsonPropertyName("workspace")] public string Workspace { get; set; } = "";
    [JsonPropertyName("tokensPerSec")] public double TokensPerSec { get; set; }
    [JsonPropertyName("durationMs")] public long DurationMs { get; set; }
    [JsonPropertyName("error")] public string Error { get; set; } = "";
    [JsonPropertyName("createdAt")] public string CreatedAt { get; set; } = "";
    [JsonPropertyName("updatedAt")] public string UpdatedAt { get; set; } = "";
}

public sealed class GraphifySessionDto
{
    [JsonPropertyName("host")] public string Host { get; set; } = "";
    [JsonPropertyName("conversationId")] public string ConversationId { get; set; } = "";
    [JsonPropertyName("repoRoot")] public string RepoRoot { get; set; } = "";
    [JsonPropertyName("seedInjected")] public bool SeedInjected { get; set; }
    [JsonPropertyName("lastSeenRevision")] public long LastSeenRevision { get; set; }
    [JsonPropertyName("turnFullCodeReads")] public long TurnFullCodeReads { get; set; }
    [JsonPropertyName("turnGraphQueried")] public bool TurnGraphQueried { get; set; }
    [JsonPropertyName("updatedAt")] public double UpdatedAt { get; set; }
}

public sealed class TerminalLogDto
{
    [JsonPropertyName("tsUtc")] public string TsUtc { get; set; } = "";
    [JsonPropertyName("hhmmss")] public string Hhmmss { get; set; } = "--:--:--";
    [JsonPropertyName("tier")] public string Tier { get; set; } = "";
    [JsonPropertyName("actor")] public string Actor { get; set; } = "";
    [JsonPropertyName("action")] public string Action { get; set; } = "";
    [JsonPropertyName("target")] public string Target { get; set; } = "";
    [JsonPropertyName("detail")] public string Detail { get; set; } = "";
    [JsonPropertyName("severity")] public string Severity { get; set; } = "normal";
    [JsonPropertyName("host")] public string Host { get; set; } = "";
    [JsonPropertyName("chatId")] public string ChatId { get; set; } = "";
}

public sealed class PerChatTelemetryDto
{
    [JsonPropertyName("chatId")] public string ChatId { get; set; } = "";
    [JsonPropertyName("host")] public string Host { get; set; } = "";
    [JsonPropertyName("modelId")] public string ModelId { get; set; } = "";
    [JsonPropertyName("currentFocus")] public string CurrentFocus { get; set; } = "";
    [JsonPropertyName("currentStepTitle")] public string CurrentStepTitle { get; set; } = "";
    [JsonPropertyName("stepsDone")] public int StepsDone { get; set; }
    [JsonPropertyName("stepsTotal")] public int StepsTotal { get; set; }
    [JsonPropertyName("inputTokens")] public long InputTokens { get; set; }
    [JsonPropertyName("cacheReadTokens")] public long CacheReadTokens { get; set; }
    [JsonPropertyName("outputTokens")] public long OutputTokens { get; set; }
    [JsonPropertyName("turns")] public int Turns { get; set; }
    [JsonPropertyName("localAideCalls")] public int LocalAideCalls { get; set; }
    [JsonPropertyName("cloudSubagentCalls")] public int CloudSubagentCalls { get; set; }
    [JsonPropertyName("compressedOutputs")] public int CompressedOutputs { get; set; }
    [JsonPropertyName("lastActivityUtc")] public string LastActivityUtc { get; set; } = "";
    [JsonPropertyName("touchedFiles")] public List<TouchedFileInputDto> TouchedFiles { get; set; } = new();
    [JsonPropertyName("graphifySession")] public GraphifySessionDto? GraphifySession { get; set; }
    [JsonPropertyName("referencedJobIds")] public List<string> ReferencedJobIds { get; set; } = new();
    [JsonPropertyName("sessionLogs")] public List<TerminalLogDto> SessionLogs { get; set; } = new();
}

public sealed class NativeTelemetryRollupDto
{
    [JsonPropertyName("ok")] public bool Ok { get; set; }
    [JsonPropertyName("polledAtUnixMs")] public long PolledAtUnixMs { get; set; }
    [JsonPropertyName("supervisor")] public SupervisorRollupDto Supervisor { get; set; } = new();
    [JsonPropertyName("zeroLlm")] public ZeroLlmRollupDto ZeroLlm { get; set; } = new();
    [JsonPropertyName("localAgents")] public List<LocalAgentFileDto> LocalAgents { get; set; } = new();
    [JsonPropertyName("graphifySessions")] public List<GraphifySessionDto> GraphifySessions { get; set; } = new();
    [JsonPropertyName("perChat")] public List<PerChatTelemetryDto> PerChat { get; set; } = new();
    [JsonPropertyName("fleetLogs")] public List<TerminalLogDto> FleetLogs { get; set; } = new();
}

public sealed record ChildSubagentNode(
    string ConversationId,
    string AgentName,
    string Title,
    string ModelId,
    bool IsActive,
    int StepCount,
    string Focus);

public sealed record ChatTabDescriptor(
    string ChatId,
    ChatHostKind Host,
    string HostBadge,
    string Title,
    string Preview,
    string WorkspaceRoot,
    string TranscriptPath,
    string ParentConversationId,
    int NestingDepth,
    int StepCount,
    bool IsActive,
    bool IsOpenPresence,
    bool IsPinned,
    DateTimeOffset LastModifiedUtc,
    string AgentName,
    IReadOnlyList<ChildSubagentNode> ChildSubagents,
    string HarnessId = "",
    string AccentColorDark = "#60A5FA",
    string AccentColorLight = "#1D4ED8")
{
    public const string FleetChatId = "__all__";
    public bool IsFleet => string.Equals(ChatId, FleetChatId, StringComparison.Ordinal);
}

public sealed record SupervisorAlertTrigger(
    string Label,
    string Detail,
    string Severity,
    int TargetTier);

public sealed record SupervisorRailState(
    long TotalHookBlocks,
    IReadOnlyDictionary<string, long> BlocksByHook,
    HookBlockSummaryDto? LastHookBlock,
    long LastHookAgeSec,
    CircuitBreakerDto LocalAideCircuit,
    bool TrainingLockout,
    bool QuietHoursLockout,
    bool ServerOnline,
    string ServerHost,
    string ActiveLoraVersion,
    string TrainingState,
    string RejectionStreak,
    string GpuSummary,
    int RouterQueueDepth,
    long ToolCacheFiles,
    SupervisorAlertTrigger? ActiveAlert,
    int OffloadedCallsToday = 0,
    long SavedTokensToday = 0,
    decimal AvoidedCloudUsdToday = 0m,
    string ActiveModelDisplay = "none",
    string ActiveSlotsSummary = "0/0 idle",
    string RouterStatusLabel = "OFFLINE",
    bool GraphifyAutoEnabled = true,
    string GraphifyStatusLabel = "STANDBY",
    string GraphifySummary = "auto-index ready",
    string ConnectedHarnessesSummary = "0 connected · 0 active");

public sealed record CloudLeadState(
    string ModelDisplay,
    string RawModelId,
    string CurrentFocus,
    string CurrentStepTitle,
    int StepsDone,
    int StepsTotal,
    long InputTokens,
    long CacheReadTokens,
    long OutputTokens,
    int Turns,
    int ActiveChatsCount,
    string HostSummary,
    string RepoLabel,
    bool IsRunning,
    IReadOnlyList<ChildSubagentNode> ChildSubagents);

public sealed record ActiveCloudLeadCard(
    string ChatId,
    string HarnessId,
    string HarnessDisplayName,
    string ShortBadge,
    string AccentColorDark,
    string AccentColorLight,
    string ModelDisplay,
    string RawModelId,
    string CurrentFocus,
    string CurrentStepTitle,
    int StepsDone,
    int StepsTotal,
    long InputTokens,
    long CacheReadTokens,
    long OutputTokens,
    int Turns,
    string WorkspaceRoot,
    string RepoLabel,
    bool IsRunning,
    IReadOnlyList<int> AssignedSlotNumbers,
    IReadOnlyList<ChildSubagentNode> ChildSubagents);

public sealed record LocalSlotCardState(
    int SlotNumber,
    string Label,
    string Status,
    bool IsActive,
    bool IsLocked,
    string LockReason,
    string Lane,
    bool HasPrefixCache,
    string AgentOrModeName,
    string ActionSummary,
    int Step,
    int MaxSteps,
    double ProgressPct,
    double LiveTps,
    int ElapsedSec,
    CorrelationConfidence Confidence,
    string ConfidenceBadge,
    IReadOnlyList<string> RecentActions,
    IReadOnlyList<string> FilesChanged,
    string JobId = "");

public sealed record ZeroLlmToolsState(
    long ParserCalls,
    long ParserTokensSaved,
    long SkeletonCalls,
    long RepomapCalls,
    long ReadSmartZeroLlmCalls,
    long FastDirectCalls,
    long TriageDirectCalls,
    long PostCompressCalls,
    long ToolCacheFiles,
    long CacheHits,
    double CacheHitPct,
    long GraphifyQueriedSessions,
    long GraphifyFullReads,
    long HookOffloads);

public sealed record ReturnVerifyState(
    string StatusText,
    int FilesTouchedCount,
    long LocalTokensSaved,
    string RepoRoot,
    bool HasGraphifyGraph);

public sealed record WorkflowChatSnapshot(
    ChatTabDescriptor Tab,
    SupervisorRailState Supervisor,
    CloudLeadState CloudLead,
    IReadOnlyList<LocalSlotCardState> LocalSlots,
    ZeroLlmToolsState ZeroLlmTools,
    ReturnVerifyState VerifyFooter,
    IReadOnlyList<TouchedFileInputDto> TouchedFiles,
    IReadOnlyList<TerminalLogDto> SessionLogs,
    string PromptBarCommand,
    string PromptBarStatus,
    IReadOnlyList<ActiveCloudLeadCard>? ActiveCloudLeads = null)
{
    public IReadOnlyList<ActiveCloudLeadCard> Leads => ActiveCloudLeads ?? Array.Empty<ActiveCloudLeadCard>();
}

public sealed record WorkflowFleetSnapshot(
    long Revision,
    DateTimeOffset GeneratedUtc,
    bool EngineAvailable,
    string EngineError,
    SupervisorRailState Supervisor,
    IReadOnlyList<ChatTabDescriptor> Tabs,
    IReadOnlyDictionary<string, WorkflowChatSnapshot> ByChatId)
{
    public static WorkflowFleetSnapshot Empty { get; } = new(
        0,
        DateTimeOffset.MinValue,
        false,
        "",
        new SupervisorRailState(
            0,
            new Dictionary<string, long>(),
            null,
            -1,
            new CircuitBreakerDto { State = "unknown" },
            false,
            false,
            false,
            "",
            "",
            "idle",
            "0/3",
            "GPU unavailable",
            0,
            0,
            null),
        Array.Empty<ChatTabDescriptor>(),
        new Dictionary<string, WorkflowChatSnapshot>());
}
