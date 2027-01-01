using System;
using System.Collections.Generic;

namespace LocalAideMonitor.Models;

public sealed record AppSettings
{
    public string AntigravityBrainPath { get; init; } = "";
    public string AntigravitySummariesDbPath { get; init; } = "";
    public string GeminiCliPath { get; init; } = "";
    public string ServerModeToolkitPath { get; init; } = "";

    public string ThemePreference { get; init; } = "dark";
    public bool ReduceTransparency { get; init; }
    public bool SettingsAdvancedMode { get; init; }
    public bool ExpandIdleSlots { get; init; }
    public bool AutoUpdateEnabled { get; init; } = true;
    public bool? IncludePrereleaseUpdates { get; init; }
    public string GraphifyPythonPath { get; init; } = "";
    public bool GraphifyAutoIndexByDefault { get; set; } = true;
    public List<string> PinnedChatIds { get; init; } = new();

    public int CloudRefreshIntervalSeconds { get; init; } = 60;
    public int GitHubRefreshIntervalSeconds { get; init; } = 600;

    public decimal LocalSavingsInputRatePer1M { get; init; } = 1.25m;
    public decimal LocalSavingsOutputRatePer1M { get; init; } = 5.00m;

    public static AppSettings Default { get; } = new();

    public AppSettings Sanitize()
    {
        string theme = (ThemePreference ?? "").Trim().ToLowerInvariant() switch
        {
            "light" or "paper" => "light",
            "system" or "auto" => "system",
            _ => "dark"
        };
        int cloud = CloudRefreshIntervalSeconds > 0 ? CloudRefreshIntervalSeconds : Default.CloudRefreshIntervalSeconds;
        int github = GitHubRefreshIntervalSeconds > 0 ? GitHubRefreshIntervalSeconds : Default.GitHubRefreshIntervalSeconds;
        return this with
        {
            ThemePreference = theme,
            CloudRefreshIntervalSeconds = Math.Clamp(cloud, 15, 3600),
            GitHubRefreshIntervalSeconds = Math.Clamp(github, 60, 7200),
            PinnedChatIds = PinnedChatIds ?? new List<string>(),
            LocalSavingsInputRatePer1M = LocalSavingsInputRatePer1M > 0 ? LocalSavingsInputRatePer1M : Default.LocalSavingsInputRatePer1M,
            LocalSavingsOutputRatePer1M = LocalSavingsOutputRatePer1M > 0 ? LocalSavingsOutputRatePer1M : Default.LocalSavingsOutputRatePer1M
        };
    }
}
