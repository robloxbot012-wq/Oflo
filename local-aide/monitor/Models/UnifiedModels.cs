using System;
using System.Collections.Generic;

namespace LocalAideMonitor.Models;

public enum TimeWindow
{
    Today,
    Days7,
    Days30,
    AllTime
}

public enum DataProvenance
{
    Exact,
    Estimated,
    Hybrid,
    Unavailable
}

public enum AiTool
{
    LocalAide,
    Antigravity,
    Cursor,
    GrokCli,
    GeminiCli,
    ClaudeCode,
    CodexCli,
    VsCode,
    Windsurf,
    Cline,
    OpenCode,
    RooCode,
    Continue,
    Aider,
    Zed,
    KiloCode
}

public enum ModelFamily
{
    QwenLocal,
    Gemini,
    Grok,
    Claude,
    OpenAi,
    DeepSeek,
    Other
}

public enum NavSection
{
    Workflow,
    Overview,
    Local,
    Cloud,
    GitHub
}

public enum LocalSubView
{
    Inference,
    Training,
    LossGraph
}

/// <summary>
/// Canonical normalized usage event. Token invariants:
///   UncachedInputTokens >= 0, CacheReadTokens >= 0, OutputTokens >= 0
///   TotalInputTokens == UncachedInputTokens + CacheReadTokens
///   TotalTokens == UncachedInputTokens + CacheReadTokens + OutputTokens
/// </summary>
public sealed record UsageRecord(
    DateTimeOffset TimestampUtc,
    AiTool Tool,
    ModelFamily Family,
    string RawModelId,
    string CanonicalModelName,
    string ProjectName,
    long UncachedInputTokens,
    long CacheReadTokens,
    long OutputTokens,
    int RequestCount,
    decimal? ExactCostUsd,
    decimal EstimatedCostUsd,
    DataProvenance Provenance,
    string SourceId,
    string HarnessId = "")
{
    public bool IsLocal => Tool == AiTool.LocalAide || Family == ModelFamily.QwenLocal;
    public long MainTokens => UncachedInputTokens + OutputTokens;
    public long TotalInputTokens => UncachedInputTokens + CacheReadTokens;
    public long TotalTokens => UncachedInputTokens + CacheReadTokens + OutputTokens;
    public decimal EffectiveCostUsd => IsLocal ? 0m : (ExactCostUsd ?? EstimatedCostUsd);
    public string EffectiveHarnessId => !string.IsNullOrWhiteSpace(HarnessId)
        ? NormalizeHarnessId(HarnessId)
        : Tool switch
        {
            AiTool.LocalAide => "local-aide",
            AiTool.Antigravity => "antigravity",
            AiTool.Cursor => "cursor",
            AiTool.GeminiCli => "gemini-cli",
            AiTool.GrokCli => "grok-cli",
            AiTool.ClaudeCode => "claude",
            AiTool.CodexCli => "codex",
            AiTool.VsCode => "vscode",
            AiTool.Windsurf => "windsurf",
            AiTool.Cline => "cline",
            AiTool.OpenCode => "opencode",
            AiTool.RooCode => "roocode",
            AiTool.Continue => "continue",
            AiTool.Aider => "aider",
            AiTool.Zed => "zed",
            AiTool.KiloCode => "kilocode",
            _ => Tool.ToString().ToLowerInvariant()
        };

    private static string NormalizeHarnessId(string raw)
    {
        string id = raw.Trim().ToLowerInvariant();
        return id switch
        {
            "claude-code" or "claudecode" => "claude",
            "codex-cli" or "codexcli" => "codex",
            "vs-code" => "vscode",
            "open-code" => "opencode",
            "roo-code" => "roocode",
            "kilo-code" => "kilocode",
            _ => id
        };
    }
}

public sealed record TokenTotals(
    long UncachedInputTokens,
    long CacheReadTokens,
    long OutputTokens,
    int RequestCount,
    decimal EffectiveCostUsd,
    bool HasEstimatedCost)
{
    public static readonly TokenTotals Empty = new(0, 0, 0, 0, 0m, false);
    public long MainTokens => UncachedInputTokens + OutputTokens;
    public long TotalInputTokens => UncachedInputTokens + CacheReadTokens;
    public long TotalTokens => UncachedInputTokens + CacheReadTokens + OutputTokens;
}

public sealed record ProviderSummary(
    AiTool Tool,
    string DisplayName,
    TokenTotals Totals,
    DataProvenance Provenance,
    string ProvenanceNote,
    bool IsAvailable,
    DateTimeOffset? LastActivityUtc,
    string HarnessId = "");

public sealed record LeaderboardEntry(
    string Key,
    string DisplayName,
    string Subtitle,
    ModelFamily Family,
    AiTool PrimaryTool,
    long TotalTokens,
    long InputTokens,
    long CacheReadTokens,
    long OutputTokens,
    int RequestCount,
    decimal EffectiveCostUsd,
    double SharePct,
    DataProvenance Provenance,
    string HarnessId = "")
{
    public long MainTokens => InputTokens + OutputTokens;
}

public sealed record DailyUsagePoint(
    DateOnly LocalDate,
    long LocalTokens,
    long CloudTokens,
    long InputTokens,
    long CacheReadTokens,
    long OutputTokens,
    decimal CostUsd)
{
    public long MainTokens => InputTokens + OutputTokens;
}

public sealed record PeakBucket(
    string Label,
    string DetailLabel,
    long MainTokens,
    long CacheReadTokens,
    int Requests);

public sealed record WindowAggregate(
    TimeWindow Window,
    TokenTotals LocalTotals,
    TokenTotals CloudTotals,
    decimal EstimatedCloudSavingsUsd,
    IReadOnlyList<ProviderSummary> ToolSummaries,
    IReadOnlyList<LeaderboardEntry> TopModels,
    IReadOnlyList<LeaderboardEntry> TopTools,
    IReadOnlyList<LeaderboardEntry> TopProjects,
    IReadOnlyList<DailyUsagePoint> DailySeries,
    IReadOnlyList<long> HourlyActivity24,
    int PeakHourLocal,
    int CurrentStreakDays,
    int LongestStreakDays,
    DataProvenance OverallCloudProvenance,
    IReadOnlyList<PeakBucket> PeakSeries,
    string PeakTitle,
    string PeakSummary);

public sealed record CloudDashboardSnapshot(
    DateTimeOffset GeneratedUtc,
    IReadOnlyDictionary<TimeWindow, WindowAggregate> ByWindow,
    IReadOnlyList<UsageRecord> FilteredRecordsSample,
    IReadOnlyList<string> Warnings,
    long LastScanDurationMs)
{
    public static CloudDashboardSnapshot Empty { get; } = CreateEmpty();

    private static CloudDashboardSnapshot CreateEmpty()
    {
        var dict = new Dictionary<TimeWindow, WindowAggregate>();
        var zero24 = new long[24];
        foreach (TimeWindow w in Enum.GetValues(typeof(TimeWindow)))
        {
            dict[w] = new WindowAggregate(
                w,
                TokenTotals.Empty,
                TokenTotals.Empty,
                0m,
                Array.Empty<ProviderSummary>(),
                Array.Empty<LeaderboardEntry>(),
                Array.Empty<LeaderboardEntry>(),
                Array.Empty<LeaderboardEntry>(),
                Array.Empty<DailyUsagePoint>(),
                zero24,
                0,
                0,
                0,
                DataProvenance.Unavailable,
                Array.Empty<PeakBucket>(),
                "PEAK HOURS",
                "No activity");
        }
        return new CloudDashboardSnapshot(
            DateTimeOffset.MinValue,
            dict,
            Array.Empty<UsageRecord>(),
            Array.Empty<string>(),
            0);
    }
}

public sealed record GitHubRepoStat(
    string NameWithOwner,
    int Commits,
    int Pushes,
    int PrsOpened,
    int PrsMerged,
    DateTimeOffset? LastPushedUtc);

public sealed record GitHubPrItem(
    string RepoName,
    int Number,
    string Title,
    string State,
    DateTimeOffset CreatedUtc,
    DateTimeOffset? MergedUtc,
    string Url);

public sealed record GitHubPushItem(
    string RepoName,
    string Branch,
    int CommitCount,
    string HeadMessage,
    DateTimeOffset TimestampUtc);

public sealed record DailyGitHubPoint(
    DateOnly LocalDate,
    int Commits,
    int Pushes,
    int PrsOpened,
    int PrsMerged);

public sealed record GitHubWindowStats(
    TimeWindow Window,
    int Pushes,
    int Commits,
    int PrsOpened,
    int PrsMerged,
    IReadOnlyList<GitHubRepoStat> TopRepos,
    IReadOnlyList<DailyGitHubPoint> DailyCadence);

public enum GitHubAuthMode
{
    None,
    GhCli,
    PersonalAccessToken,
    DeviceFlow
}

public sealed record GitHubAuthState(
    bool IsAuthenticated,
    GitHubAuthMode Mode,
    string Login,
    bool GhCliAvailable,
    bool DeviceFlowConfigured,
    string StatusMessage = "");

public sealed record GitHubCalendarDay(DateOnly Date, int Count);

public sealed record GitHubSnapshot(
    string AccountLogin,
    DateTimeOffset LastRefreshedUtc,
    bool IsFromCache,
    string? Error,
    IReadOnlyDictionary<TimeWindow, GitHubWindowStats> ByWindow,
    IReadOnlyList<GitHubPrItem> RecentPrs,
    IReadOnlyList<GitHubPushItem> RecentPushes,
    IReadOnlyList<GitHubCalendarDay>? ContributionCalendar = null,
    int TotalYearContributions = 0)
{
    public IReadOnlyList<GitHubCalendarDay> CalendarDays => ContributionCalendar ?? Array.Empty<GitHubCalendarDay>();

    public static GitHubSnapshot Empty { get; } = CreateEmpty();

    private static GitHubSnapshot CreateEmpty()
    {
        var dict = new Dictionary<TimeWindow, GitHubWindowStats>();
        foreach (TimeWindow w in Enum.GetValues(typeof(TimeWindow)))
        {
            dict[w] = new GitHubWindowStats(
                w, 0, 0, 0, 0,
                Array.Empty<GitHubRepoStat>(),
                Array.Empty<DailyGitHubPoint>());
        }
        return new GitHubSnapshot(
            "",
            DateTimeOffset.MinValue,
            false,
            null,
            dict,
            Array.Empty<GitHubPrItem>(),
            Array.Empty<GitHubPushItem>(),
            Array.Empty<GitHubCalendarDay>(),
            0);
    }
}
