using System;
using System.Collections.Generic;
using System.Text.Json.Serialization;

namespace LocalAideMonitor.Models;

public enum ServerModePhase
{
    NotInstalled,
    NormalDesktop,
    Applying,
    ServerModeSafe,
    ServerModeDedicatedAI_RebootPending,
    ServerModeDedicatedAI_Active,
    Restoring,
    NormalDesktop_RebootPending,
    Degraded,
    Unknown
}

public enum ServerModeProfile
{
    Safe,
    DedicatedAI
}

[JsonConverter(typeof(JsonStringEnumConverter))]
public enum ServerModeLevel
{
    Low,
    Medium,
    Aggressive
}

public enum ServerModeActionKind
{
    ApplySafe,
    ApplyDedicatedAI,
    ApplyLow,
    ApplyMedium,
    ApplyAggressive,
    RestoreLive,
    RestoreFull,
    Reconcile
}

public sealed class ServerModeSummary
{
    [JsonPropertyName("ramFreedMb")] public double RamFreedMb { get; set; }
    [JsonPropertyName("ramReclaimedMb")] public double RamReclaimedMb { get; set; }
    [JsonPropertyName("beforeRamUsedMb")] public double BeforeRamUsedMb { get; set; }
    [JsonPropertyName("afterRamUsedMb")] public double AfterRamUsedMb { get; set; }
    [JsonPropertyName("cpuDeltaPct")] public double CpuDeltaPct { get; set; }
    [JsonPropertyName("gpuVramFreedMb")] public double GpuVramFreedMb { get; set; }
    [JsonPropertyName("processesTrimmedCount")] public int ProcessesTrimmedCount { get; set; }
    [JsonPropertyName("servicesSuspendedCount")] public int ServicesSuspendedCount { get; set; }
    [JsonPropertyName("activePowerPlan")] public string ActivePowerPlan { get; set; } = "";
    [JsonPropertyName("servicesModified")] public int ServicesModified { get; set; }
    [JsonPropertyName("tasksDisabled")] public int TasksDisabled { get; set; }
    [JsonPropertyName("defenderExclusionsAdded")] public int DefenderExclusionsAdded { get; set; }
}

public sealed class ServerModeMetricsSnapshot
{
    [JsonPropertyName("beforeRamUsedMb")] public double BeforeRamUsedMb { get; set; }
    [JsonPropertyName("afterRamUsedMb")] public double AfterRamUsedMb { get; set; }
    [JsonPropertyName("ramReclaimedMb")] public double RamReclaimedMb { get; set; }
    [JsonPropertyName("cpuDeltaPct")] public double CpuDeltaPct { get; set; }
    [JsonPropertyName("gpuVramFreedMb")] public double GpuVramFreedMb { get; set; }
    [JsonPropertyName("processesTrimmedCount")] public int ProcessesTrimmedCount { get; set; }
    [JsonPropertyName("servicesSuspendedCount")] public int ServicesSuspendedCount { get; set; }
    [JsonPropertyName("activePowerPlan")] public string ActivePowerPlan { get; set; } = "";
}

public sealed class ServerModeSnapshot
{
    [JsonPropertyName("schemaVersion")] public int SchemaVersion { get; set; } = 2;
    [JsonPropertyName("phase")] public string Phase { get; set; } = "NotInstalled";
    [JsonPropertyName("enabled")] public bool Enabled { get; set; }
    [JsonPropertyName("activeProfile")] public string? ActiveProfile { get; set; }
    [JsonPropertyName("bootTierApplied")] public bool BootTierApplied { get; set; }
    [JsonPropertyName("rebootPending")] public bool RebootPending { get; set; }
    [JsonPropertyName("rebootReasons")] public List<string> RebootReasons { get; set; } = new();
    [JsonPropertyName("appliedAtUtc")] public string? AppliedAtUtc { get; set; }
    [JsonPropertyName("appliedAtBootUtc")] public string? AppliedAtBootUtc { get; set; }
    [JsonPropertyName("restoredAtUtc")] public string? RestoredAtUtc { get; set; }
    [JsonPropertyName("restoredAtBootUtc")] public string? RestoredAtBootUtc { get; set; }
    [JsonPropertyName("lastUpdatedUtc")] public string? LastUpdatedUtc { get; set; }
    [JsonPropertyName("machineName")] public string MachineName { get; set; } = "";
    [JsonPropertyName("helperInstalled")] public bool HelperInstalled { get; set; }
    [JsonPropertyName("failedModules")] public List<string> FailedModules { get; set; } = new();
    [JsonPropertyName("summary")] public ServerModeSummary? Summary { get; set; }
    [JsonPropertyName("metrics")] public ServerModeMetricsSnapshot? Metrics { get; set; }

    // V2 flat metrics promoted from either metrics/summary/root for direct binding
    [JsonPropertyName("ramReclaimedMb")] public double RamReclaimedMb { get; set; }
    [JsonPropertyName("beforeRamUsedMb")] public double BeforeRamUsedMb { get; set; }
    [JsonPropertyName("afterRamUsedMb")] public double AfterRamUsedMb { get; set; }
    [JsonPropertyName("cpuDeltaPct")] public double CpuDeltaPct { get; set; }
    [JsonPropertyName("gpuVramFreedMb")] public double GpuVramFreedMb { get; set; }
    [JsonPropertyName("processesTrimmedCount")] public int ProcessesTrimmedCount { get; set; }
    [JsonPropertyName("servicesSuspendedCount")] public int ServicesSuspendedCount { get; set; }
    [JsonPropertyName("activePowerPlan")] public string ActivePowerPlan { get; set; } = "";

    // V2.1 3-mode live hardware & safety telemetry
    [JsonPropertyName("activeLevel")] public string ActiveLevel { get; set; } = "";
    [JsonPropertyName("gpuVramTotalMb")] public double GpuVramTotalMb { get; set; }
    [JsonPropertyName("gpuVramUsedMb")] public double GpuVramUsedMb { get; set; }
    [JsonPropertyName("gpuVramFreeMb")] public double GpuVramFreeMb { get; set; }
    [JsonPropertyName("gpuTempC")] public double GpuTempC { get; set; }
    [JsonPropertyName("gpuUtilPct")] public double GpuUtilPct { get; set; }
    [JsonPropertyName("ramTotalGb")] public double RamTotalGb { get; set; }
    [JsonPropertyName("ramFreeGb")] public double RamFreeGb { get; set; }
    [JsonPropertyName("pairedClientCount")] public int PairedClientCount { get; set; }
    [JsonPropertyName("rebootSafe")] public bool RebootSafe { get; set; } = true;
    [JsonPropertyName("stoppedServiceCount")] public int StoppedServiceCount { get; set; }
    [JsonPropertyName("trimmedProcessCount")] public int TrimmedProcessCount { get; set; }

    [JsonIgnore]
    public ServerModePhase ParsedPhase => Enum.TryParse<ServerModePhase>(Phase, ignoreCase: true, out var p)
        ? p
        : ServerModePhase.Unknown;
}

public sealed class ServerModeOperationResult
{
    [JsonPropertyName("ok")] public bool Ok { get; set; }
    [JsonPropertyName("operationId")] public string OperationId { get; set; } = "";
    [JsonPropertyName("action")] public string Action { get; set; } = "";
    [JsonPropertyName("exitCode")] public int ExitCode { get; set; }
    [JsonPropertyName("phaseAfter")] public string PhaseAfter { get; set; } = "";
    [JsonPropertyName("rebootPending")] public bool RebootPending { get; set; }
    [JsonPropertyName("summary")] public string Summary { get; set; } = "";
    [JsonPropertyName("errors")] public List<string> Errors { get; set; } = new();
    [JsonPropertyName("finishedUtc")] public string? FinishedUtc { get; set; }
    [JsonPropertyName("cancelledByUser")] public bool CancelledByUser { get; set; }
}

public sealed class ServerModeActionRequest
{
    [JsonPropertyName("action")] public string Action { get; set; } = "";
    [JsonPropertyName("profile")] public string? Profile { get; set; }
    [JsonPropertyName("level")] public string? Level { get; set; }
    [JsonPropertyName("revertBootTier")] public bool RevertBootTier { get; set; }
}
