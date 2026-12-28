using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace LocalAideMonitor.Models;

/// <summary>
/// Tolerates JSON <c>null</c> (e.g. from Rust <c>Option&lt;f64&gt;</c> serialized as <c>null</c>)
/// by deserializing to <c>0.0</c> without throwing <see cref="JsonException"/>.
/// </summary>
internal sealed class NullSafeDoubleConverter : JsonConverter<double>
{
    public override double Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.Null) return 0.0;
        if (reader.TokenType == JsonTokenType.Number) return reader.TryGetDouble(out var d) ? d : 0.0;
        if (reader.TokenType == JsonTokenType.String && double.TryParse(reader.GetString(), NumberStyles.Float, CultureInfo.InvariantCulture, out var parsed))
            return parsed;
        return 0.0;
    }

    public override void Write(Utf8JsonWriter writer, double value, JsonSerializerOptions options)
        => writer.WriteNumberValue(double.IsFinite(value) ? value : 0.0);
}

/// <summary>
/// Tolerates JSON <c>null</c> (e.g. from Rust <c>Option&lt;i32&gt;</c> serialized as <c>null</c>)
/// by deserializing to <c>0</c> without throwing <see cref="JsonException"/>.
/// </summary>
internal sealed class NullSafeInt32Converter : JsonConverter<int>
{
    public override int Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.Null) return 0;
        if (reader.TokenType == JsonTokenType.Number)
        {
            if (reader.TryGetInt32(out var iv)) return iv;
            if (reader.TryGetDouble(out var dv) && double.IsFinite(dv)) return (int)Math.Round(dv);
            return 0;
        }
        if (reader.TokenType == JsonTokenType.String && int.TryParse(reader.GetString(), NumberStyles.Integer, CultureInfo.InvariantCulture, out var parsed))
            return parsed;
        return 0;
    }

    public override void Write(Utf8JsonWriter writer, int value, JsonSerializerOptions options)
        => writer.WriteNumberValue(value);
}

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
    [JsonPropertyName("ramFreedMb"), JsonConverter(typeof(NullSafeDoubleConverter))] public double RamFreedMb { get; set; }
    [JsonPropertyName("ramReclaimedMb"), JsonConverter(typeof(NullSafeDoubleConverter))] public double RamReclaimedMb { get; set; }
    [JsonPropertyName("beforeRamUsedMb"), JsonConverter(typeof(NullSafeDoubleConverter))] public double BeforeRamUsedMb { get; set; }
    [JsonPropertyName("afterRamUsedMb"), JsonConverter(typeof(NullSafeDoubleConverter))] public double AfterRamUsedMb { get; set; }
    [JsonPropertyName("cpuDeltaPct"), JsonConverter(typeof(NullSafeDoubleConverter))] public double CpuDeltaPct { get; set; }
    [JsonPropertyName("gpuVramFreedMb"), JsonConverter(typeof(NullSafeDoubleConverter))] public double GpuVramFreedMb { get; set; }
    [JsonPropertyName("processesTrimmedCount"), JsonConverter(typeof(NullSafeInt32Converter))] public int ProcessesTrimmedCount { get; set; }
    [JsonPropertyName("servicesSuspendedCount"), JsonConverter(typeof(NullSafeInt32Converter))] public int ServicesSuspendedCount { get; set; }
    [JsonPropertyName("activePowerPlan")] public string ActivePowerPlan { get; set; } = "";
    [JsonPropertyName("servicesModified"), JsonConverter(typeof(NullSafeInt32Converter))] public int ServicesModified { get; set; }
    [JsonPropertyName("tasksDisabled"), JsonConverter(typeof(NullSafeInt32Converter))] public int TasksDisabled { get; set; }
    [JsonPropertyName("defenderExclusionsAdded"), JsonConverter(typeof(NullSafeInt32Converter))] public int DefenderExclusionsAdded { get; set; }
}

public sealed class ServerModeMetricsSnapshot
{
    [JsonPropertyName("beforeRamUsedMb"), JsonConverter(typeof(NullSafeDoubleConverter))] public double BeforeRamUsedMb { get; set; }
    [JsonPropertyName("afterRamUsedMb"), JsonConverter(typeof(NullSafeDoubleConverter))] public double AfterRamUsedMb { get; set; }
    [JsonPropertyName("ramReclaimedMb"), JsonConverter(typeof(NullSafeDoubleConverter))] public double RamReclaimedMb { get; set; }
    [JsonPropertyName("cpuDeltaPct"), JsonConverter(typeof(NullSafeDoubleConverter))] public double CpuDeltaPct { get; set; }
    [JsonPropertyName("gpuVramFreedMb"), JsonConverter(typeof(NullSafeDoubleConverter))] public double GpuVramFreedMb { get; set; }
    [JsonPropertyName("processesTrimmedCount"), JsonConverter(typeof(NullSafeInt32Converter))] public int ProcessesTrimmedCount { get; set; }
    [JsonPropertyName("servicesSuspendedCount"), JsonConverter(typeof(NullSafeInt32Converter))] public int ServicesSuspendedCount { get; set; }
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
    [JsonPropertyName("ramReclaimedMb"), JsonConverter(typeof(NullSafeDoubleConverter))] public double RamReclaimedMb { get; set; }
    [JsonPropertyName("beforeRamUsedMb"), JsonConverter(typeof(NullSafeDoubleConverter))] public double BeforeRamUsedMb { get; set; }
    [JsonPropertyName("afterRamUsedMb"), JsonConverter(typeof(NullSafeDoubleConverter))] public double AfterRamUsedMb { get; set; }
    [JsonPropertyName("cpuDeltaPct"), JsonConverter(typeof(NullSafeDoubleConverter))] public double CpuDeltaPct { get; set; }
    [JsonPropertyName("gpuVramFreedMb"), JsonConverter(typeof(NullSafeDoubleConverter))] public double GpuVramFreedMb { get; set; }
    [JsonPropertyName("processesTrimmedCount"), JsonConverter(typeof(NullSafeInt32Converter))] public int ProcessesTrimmedCount { get; set; }
    [JsonPropertyName("servicesSuspendedCount"), JsonConverter(typeof(NullSafeInt32Converter))] public int ServicesSuspendedCount { get; set; }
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
