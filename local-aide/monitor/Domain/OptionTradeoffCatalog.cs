using System;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Domain;

public enum TradeoffSeverity
{
    None,
    Info,
    Caution,
    Warning
}

public sealed record OptionTradeoff(
    string Group,
    string OptionKey,
    bool IsRecommended,
    TradeoffSeverity Severity,
    string Headline,
    string? DisadvantageNote
)
{
    public bool ShowBanner => !IsRecommended && !string.IsNullOrWhiteSpace(DisadvantageNote);
}

public static class OptionTradeoffCatalog
{
    public static OptionTradeoff ForRoutingMode(OffloadRoutingMode mode) => mode switch
    {
        OffloadRoutingMode.Medium => new(
            "routing.mode", "medium", true, TradeoffSeverity.None,
            "Recommended", null),
        OffloadRoutingMode.Low => new(
            "routing.mode", "low", false, TradeoffSeverity.Caution,
            "Higher Cloud Usage",
            "Sends most routine tasks to cloud APIs, increasing cloud token spend and leaving local GPU capacity idle."),
        OffloadRoutingMode.Aggressive => new(
            "routing.mode", "aggressive", false, TradeoffSeverity.Caution,
            "Higher Retry Risk",
            "Routes harder multi-step work to local models first, which can reduce accuracy or increase cloud fallback retries."),
        _ => new("routing.mode", "medium", true, TradeoffSeverity.None, "Recommended", null)
    };

    public static OptionTradeoff ForAutoEscalate(bool enabled) => enabled
        ? new("routing.autoEscalate", "on", true, TradeoffSeverity.None, "Recommended", null)
        : new(
            "routing.autoEscalate", "off", false, TradeoffSeverity.Warning,
            "No Automatic Cloud Recovery",
            "Failed or degraded local attempts stay local instead of escalating to cloud, increasing manual retries.");

    public static OptionTradeoff ForContextWindow(
        ContextWindowMode mode,
        int? manualContextTokens,
        int nativeMaxTokens,
        VramFitStatus fitStatus = VramFitStatus.FitsVram)
    {
        if (mode == ContextWindowMode.Auto || !manualContextTokens.HasValue)
        {
            return new("slots.contextWindow", "auto", true, TradeoffSeverity.None, "Recommended", null);
        }

        int tokens = VramSlotCalculator.ClampManualContext(manualContextTokens.Value, Math.Max(4096, nativeMaxTokens));
        string label = $"{tokens / 1024}K";

        if (fitStatus == VramFitStatus.CpuOffloadRisk)
        {
            return new(
                "slots.contextWindow", $"manual:{tokens}", false, TradeoffSeverity.Warning,
                $"{label} Exceeds Safe VRAM",
                $"Pinning {label} context exceeds available KV VRAM and risks slow CPU offload or fewer parallel slots.");
        }

        if (tokens <= 8192)
        {
            return new(
                "slots.contextWindow", $"manual:{tokens}", false, TradeoffSeverity.Info,
                $"Compact {label} Window",
                "Smaller context windows truncate long files, diffs, and multi-turn conversations earlier than Auto.");
        }

        if (tokens >= 65536)
        {
            return new(
                "slots.contextWindow", $"manual:{tokens}", false, TradeoffSeverity.Caution,
                $"Large {label} VRAM Footprint",
                $"Pinning {label} context multiplies KV cache VRAM per slot, reducing parallel subagent slots and slowing prompt prefill.");
        }

        return new(
            "slots.contextWindow", $"manual:{tokens}", false, TradeoffSeverity.Info,
            $"Fixed {label} Window",
            "Bypasses automatic VRAM context scaling when switching models or changing slot counts.");
    }

    public static OptionTradeoff ForKvCacheType(
        string? kvMode,
        string? resolvedKv,
        VramFitStatus fitStatus = VramFitStatus.FitsVram)
    {
        string normalized = VramSlotCalculator.NormalizeKvCacheMode(kvMode);
        if (normalized == "auto")
        {
            return new("slots.kvCacheType", "auto", true, TradeoffSeverity.None, "Recommended", null);
        }

        bool offloadRisk = fitStatus == VramFitStatus.CpuOffloadRisk;
        return normalized switch
        {
            "f16" => new(
                "slots.kvCacheType", "f16", false,
                offloadRisk ? TradeoffSeverity.Warning : TradeoffSeverity.Caution,
                "~2x KV VRAM Cost",
                "Uncompressed FP16 KV cache roughly doubles KV VRAM usage compared to Q8_0, reducing parallel slots with minimal quality gain."),
            "q4_0" => new(
                "slots.kvCacheType", "q4_0", false, TradeoffSeverity.Caution,
                "Lower Attention Precision",
                "4-bit KV cache saves VRAM but can degrade long-context recall and precise multi-file code edits."),
            _ => new(
                "slots.kvCacheType", "q8_0", false,
                offloadRisk ? TradeoffSeverity.Warning : TradeoffSeverity.Info,
                "Manual Q8_0 Lock",
                offloadRisk
                    ? "Locking Q8_0 prevents Auto from stepping down to Q4_0 to avoid CPU offload on tight VRAM."
                    : "Disables automatic F16 upgrade on abundant VRAM and automatic Q4_0 recovery when context is tight.")
        };
    }

    public static OptionTradeoff ForSlotAllocation(
        SlotAllocationMode mode,
        int manualCount,
        VramFitStatus fitStatus = VramFitStatus.FitsVram)
    {
        if (mode == SlotAllocationMode.Auto)
        {
            return new("slots.allocation", "auto", true, TradeoffSeverity.None, "Recommended", null);
        }

        if (fitStatus == VramFitStatus.CpuOffloadRisk)
        {
            return new(
                "slots.allocation", $"manual:{manualCount}", false, TradeoffSeverity.Warning,
                "VRAM Oversubscription",
                $"Forcing {manualCount} slots exceeds safe KV VRAM and risks slow CPU offload or engine instability.");
        }

        if (manualCount <= 1)
        {
            return new(
                "slots.allocation", "manual:1", false, TradeoffSeverity.Info,
                "Serialized Subagents",
                "Limiting to 1 slot queues parallel local agent tasks one at a time instead of running them concurrently.");
        }

        return new(
            "slots.allocation", $"manual:{manualCount}", false, TradeoffSeverity.Caution,
            "Manual Slot Override",
            "Overrides VRAM-aware sizing; may shrink per-slot context or underuse GPU capacity when switching models.");
    }

    public static OptionTradeoff ForNetworkLinkMode(string basicLinkKey)
    {
        return (basicLinkKey ?? "auto").Trim().ToLowerInvariant() switch
        {
            "auto" => new("network.linkMode", "auto", true, TradeoffSeverity.None, "Recommended", null),
            "ethernet" => new(
                "network.linkMode", "ethernet", false, TradeoffSeverity.Info,
                "Wired Adapters Only",
                "Restricts discovery and cluster links to wired Ethernet; Wi-Fi devices will not connect or act as fallback."),
            "mixed" or "lan" => new(
                "network.linkMode", "mixed", false, TradeoffSeverity.Info,
                "Mixed Wired + Wi-Fi",
                "Bridges wired and wireless peers without link-local direct-cable discovery; collective speed is paced by the slowest link."),
            "wifi" => new(
                "network.linkMode", "wifi", false, TradeoffSeverity.Caution,
                "Higher Latency & Lower Throughput",
                "Wi-Fi adds jitter, enforces 25s lease timeouts, and compresses transfers, reducing multi-node inference and training speed."),
            _ => new("network.linkMode", "auto", true, TradeoffSeverity.None, "Recommended", null)
        };
    }

    public static OptionTradeoff ForClusterAutoFlag(string flagKey, bool value)
    {
        return (flagKey ?? "").Trim() switch
        {
            "autoFastestDrive" => value
                ? new("cluster.autoFastestDrive", "on", true, TradeoffSeverity.None, "Recommended", null)
                : new("cluster.autoFastestDrive", "off", false, TradeoffSeverity.Info,
                    "Manual Storage Pin",
                    "Bypasses NVMe/SATA speed benchmarking; pinning a slower drive slows model loading and dataset staging."),
            "autoRoles" => value
                ? new("cluster.autoRoles", "on", true, TradeoffSeverity.None, "Recommended", null)
                : new("cluster.autoRoles", "off", false, TradeoffSeverity.Caution,
                    "Manual Node Roles",
                    "Disables automatic wired-backbone vs Wi-Fi-helper placement, which can assign latency-sensitive layers over Wi-Fi."),
            "autoHalda" => value
                ? new("cluster.autoHalda", "on", true, TradeoffSeverity.None, "Recommended", null)
                : new("cluster.autoHalda", "off", false, TradeoffSeverity.Caution,
                    "Manual Layer Placement",
                    "Disables contiguous VRAM-balanced Halda layer splits, risking uneven GPU memory pressure across nodes."),
            "autoNetcode" => value
                ? new("cluster.autoNetcode", "on", true, TradeoffSeverity.None, "Recommended", null)
                : new("cluster.autoNetcode", "off", false, TradeoffSeverity.Info,
                    "Speculative Netcode Disabled",
                    "Turns off dynamic lossless speculative draft tuning, reducing tokens/sec on eligible LAN topologies."),
            "autoBinaryRelay" => value
                ? new("cluster.autoBinaryRelay", "on", true, TradeoffSeverity.None, "Recommended", null)
                : new("cluster.autoBinaryRelay", "off", false, TradeoffSeverity.Caution,
                    "No Automatic Binary Parity",
                    "Requires manual llama.cpp binary synchronization across cluster machines; version drift can break RPC workers."),
            "forcePipelinePool" => !value
                ? new("cluster.forcePipelinePool", "off", true, TradeoffSeverity.None, "Recommended", null)
                : new("cluster.forcePipelinePool", "on", false, TradeoffSeverity.Caution,
                    "Forced Cross-Node Splitting",
                    "Forces RPC layer splitting across LAN even when single-node or parallel replica slots run faster, adding per-token network latency."),
            _ => new($"cluster.{flagKey}", value ? "on" : "off", true, TradeoffSeverity.None, "Recommended", null)
        };
    }

    public static OptionTradeoff ForServerModeLevel(ServerModeLevel? level, bool isDesktop)
    {
        if (isDesktop || !level.HasValue)
        {
            return new(
                "server.mode", "desktop", false, TradeoffSeverity.Info,
                "Full Desktop Overhead Active",
                "Leaves background Windows apps and services running, reducing available RAM and VRAM headroom during heavy local workloads.");
        }

        return level.Value switch
        {
            ServerModeLevel.Medium => new("server.mode", "medium", true, TradeoffSeverity.None, "Recommended", null),
            ServerModeLevel.Low => new(
                "server.mode", "low", false, TradeoffSeverity.Info,
                "Lighter Resource Reclaim",
                "Retains more background desktop services than Balanced, freeing less RAM and VRAM for large models."),
            ServerModeLevel.Aggressive => new(
                "server.mode", "aggressive", false, TradeoffSeverity.Warning,
                "Suspends Desktop Conveniences",
                "Temporarily stops additional Windows services and desktop apps until you restore Desktop mode or reboot."),
            _ => new("server.mode", "medium", true, TradeoffSeverity.None, "Recommended", null)
        };
    }

    public static OptionTradeoff ForTrainingMethod(
        bool matchesRecommendation,
        TrainingMethod selected,
        TrainingMethod recommended,
        string? advisorReason = null)
    {
        if (matchesRecommendation || selected == recommended)
        {
            return new("training.method", selected.ToString().ToLowerInvariant(), true, TradeoffSeverity.None, "Recommended", null);
        }

        string note = !string.IsNullOrWhiteSpace(advisorReason)
            ? advisorReason
            : $"Overrides recommended {recommended.ToString().ToUpperInvariant()} method; may require more VRAM or different dataset formatting.";

        return new(
            "training.method",
            selected.ToString().ToLowerInvariant(),
            false,
            TradeoffSeverity.Caution,
            $"Overrides {recommended.ToString().ToUpperInvariant()} Recommendation",
            note);
    }
}
