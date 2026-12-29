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
}
