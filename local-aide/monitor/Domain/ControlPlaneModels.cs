using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Serialization;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Domain;

/// <summary>
/// Canonical 5-role connectivity state machine mirroring Rust <c>oflo-core</c> (<c>:11438</c>).
/// </summary>
[JsonConverter(typeof(ConnectivityRoleJsonConverter))]
public enum ConnectivityRole
{
    Standalone,
    LanHost,
    LanClient,
    ClusterServer,
    ClusterWorker
}

/// <summary>
/// Authoritative local inference readiness published by <c>oflo-mcp daemon :11438</c>.
/// </summary>
[JsonConverter(typeof(InferenceReadinessJsonConverter))]
public enum InferenceReadiness
{
    Ready,
    Loading,
    Degraded,
    Stopped,
    TrainingLocked
}

[JsonConverter(typeof(GgufShardStateKindJsonConverter))]
public enum GgufShardStateKind
{
    Complete,
    IncompleteShards,
    CorruptHeader
}

[JsonConverter(typeof(ModelExecutionClassJsonConverter))]
public enum ModelExecutionClass
{
    RegularDense,
    RegularMoe,
    OversizedDense,
    OversizedMoe,
    Unknown
}

public static class ControlPlaneRoleExtensions
{
    /// <summary>
    /// True when this PC runs local inference (<c>127.0.0.1:11434</c> + <c>127.0.0.1:11436</c>).
    /// Never routes to remote hosts or reports false "Server Offline" on itself.
    /// </summary>
    public static bool OwnsLocalInference(this ConnectivityRole role) => role is
        ConnectivityRole.Standalone or ConnectivityRole.LanHost or ConnectivityRole.ClusterServer;

    /// <summary>
    /// True when this PC delegates inference to a paired remote host (never falls back to dead loopback).
    /// </summary>
    public static bool DelegatesToRemoteServer(this ConnectivityRole role) => role is
        ConnectivityRole.LanClient or ConnectivityRole.ClusterWorker;

    /// <summary>
    /// True when <c>oflo-mcp.exe daemon :11438</c> should run locally on this machine.
    /// Runs in ALL local roles (Standalone, LanHost, ClusterServer, ClusterWorker).
    /// </summary>
    public static bool RunsLocalControlDaemon(this ConnectivityRole role) => role is
        ConnectivityRole.Standalone
        or ConnectivityRole.LanHost
        or ConnectivityRole.ClusterServer
        or ConnectivityRole.ClusterWorker;

    /// <summary>
    /// True when <c>:11438</c> and <c>:11434</c> bind <c>0.0.0.0</c> with LAN accept-filtering.
    /// Matches Rust <c>ConnectivityRole::binds_lan</c>. Standalone stays loopback-only.
    /// </summary>
    public static bool BindsLan(this ConnectivityRole role) => role is
        ConnectivityRole.LanHost
        or ConnectivityRole.ClusterServer
        or ConnectivityRole.ClusterWorker;

    /// <summary>
    /// Canonical visibility rule for Settings -> Server tab and the "This PC" / "Main Server" toggle.
    /// Visible across Standalone, LanHost, ClusterServer, and paired ClusterWorker.
    /// </summary>
    public static bool ShouldShowServerTab(this ConnectivityRole role, bool hasPairedServer = false) => role switch
    {
        ConnectivityRole.Standalone => true,
        ConnectivityRole.LanHost => true,
        ConnectivityRole.ClusterServer => true,
        ConnectivityRole.ClusterWorker => hasPairedServer,
        ConnectivityRole.LanClient => false,
        _ => false
    };

    public static string ToWireName(this ConnectivityRole role) => role switch
    {
        ConnectivityRole.Standalone => "standalone",
        ConnectivityRole.LanHost => "lan_host",
        ConnectivityRole.LanClient => "lan_client",
        ConnectivityRole.ClusterServer => "cluster_server",
        ConnectivityRole.ClusterWorker => "cluster_worker",
        _ => "standalone"
    };

    public static string ToDisplayLabel(this ConnectivityRole role) => role switch
    {
        ConnectivityRole.Standalone => "Standalone",
        ConnectivityRole.LanHost => "LAN Host",
        ConnectivityRole.LanClient => "LAN Client",
        ConnectivityRole.ClusterServer => "Cluster Server",
        ConnectivityRole.ClusterWorker => "Cluster Worker",
        _ => "Standalone"
    };

    public static bool TryParse(string? raw, out ConnectivityRole role)
    {
        string key = (raw ?? "").Trim().Replace("-", "_").Replace(" ", "_").ToLowerInvariant();
        switch (key)
        {
            case "standalone":
            case "solo":
                role = ConnectivityRole.Standalone;
                return true;
            case "lan_host":
            case "lanhost":
            case "host":
                role = ConnectivityRole.LanHost;
                return true;
            case "lan_client":
            case "lanclient":
            case "client":
                role = ConnectivityRole.LanClient;
                return true;
            case "cluster_server":
            case "clusterserver":
            case "coordinator":
                role = ConnectivityRole.ClusterServer;
                return true;
            case "cluster_worker":
            case "clusterworker":
            case "worker":
            case "cluster_host":
            case "cluster_consumer":
                role = ConnectivityRole.ClusterWorker;
                return true;
            default:
                role = ConnectivityRole.Standalone;
                return false;
        }
    }

    public static ConnectivityRole FromOfloConfig(OfloConfig? cfg)
    {
        if (cfg == null) return ConnectivityRole.Standalone;
        return FromLegacy(cfg.Role, cfg.Cluster);
    }

    public static ConnectivityRole FromLegacy(OfloRole role, ClusterConfigDto? cluster = null) => role switch
    {
        OfloRole.Standalone => ConnectivityRole.Standalone,
        OfloRole.Host => ConnectivityRole.LanHost,
        OfloRole.Client => ConnectivityRole.LanClient,
        OfloRole.Cluster => (cluster ?? ClusterConfigDto.Default).EffectiveIsServer()
            ? ConnectivityRole.ClusterServer
            : ConnectivityRole.ClusterWorker,
        _ => ConnectivityRole.Standalone
    };

    /// <summary>
    /// Migrates both canonical (<c>connectivityRole</c>/<c>connectivity_role</c>) and legacy
    /// (<c>{ role, isCoordinator, nodeMode, cluster: { isCoordinator, nodeMode } }</c>) JSON shapes.
    /// </summary>
    public static ConnectivityRole MigrateLegacyJson(JsonElement root)
    {
        if (root.ValueKind != JsonValueKind.Object)
            return ConnectivityRole.Standalone;

        foreach (string explicitKey in new[] { "connectivityRole", "connectivity_role" })
        {
            if (root.TryGetProperty(explicitKey, out var crEl)
                && crEl.ValueKind == JsonValueKind.String
                && TryParse(crEl.GetString(), out var explicitRole))
            {
                return explicitRole;
            }
        }

        string rawRole = "";
        if (root.TryGetProperty("role", out var roleEl) && roleEl.ValueKind == JsonValueKind.String)
            rawRole = (roleEl.GetString() ?? "").Trim();

        if (!string.Equals(rawRole, "cluster", StringComparison.OrdinalIgnoreCase)
            && TryParse(rawRole, out var directRole))
        {
            return directRole;
        }

        // Legacy Cluster disambiguation via top-level or nested cluster.{nodeMode, isCoordinator}
        string? nodeMode = ReadStringProp(root, "nodeMode") ?? ReadStringProp(root, "node_mode");
        bool? isCoord = ReadBoolProp(root, "isCoordinator") ?? ReadBoolProp(root, "is_coordinator");

        if (root.TryGetProperty("cluster", out var clusterEl) && clusterEl.ValueKind == JsonValueKind.Object)
        {
            nodeMode ??= ReadStringProp(clusterEl, "nodeMode") ?? ReadStringProp(clusterEl, "node_mode");
            isCoord ??= ReadBoolProp(clusterEl, "isCoordinator") ?? ReadBoolProp(clusterEl, "is_coordinator");
        }

        if (string.Equals(rawRole, "cluster", StringComparison.OrdinalIgnoreCase) || isCoord.HasValue || !string.IsNullOrWhiteSpace(nodeMode))
        {
            if (!string.IsNullOrWhiteSpace(nodeMode))
            {
                string nm = nodeMode.Trim().ToLowerInvariant();
                if (nm is "server" or "coordinator" or "cluster_server")
                    return ConnectivityRole.ClusterServer;
                if (nm is "host" or "worker" or "client" or "cluster_worker")
                    return ConnectivityRole.ClusterWorker;
            }
            if (isCoord.HasValue)
                return isCoord.Value ? ConnectivityRole.ClusterServer : ConnectivityRole.ClusterWorker;
            return ConnectivityRole.ClusterServer;
        }

        return ConnectivityRole.Standalone;
    }

    public static OfloRole ToLegacyOfloRole(this ConnectivityRole role) => role switch
    {
        ConnectivityRole.Standalone => OfloRole.Standalone,
        ConnectivityRole.LanHost => OfloRole.Host,
        ConnectivityRole.LanClient => OfloRole.Client,
        ConnectivityRole.ClusterServer => OfloRole.Cluster,
        ConnectivityRole.ClusterWorker => OfloRole.Cluster,
        _ => OfloRole.Standalone
    };

    private static string? ReadStringProp(JsonElement obj, string name)
    {
        if (obj.TryGetProperty(name, out var el) && el.ValueKind == JsonValueKind.String)
        {
            string s = (el.GetString() ?? "").Trim();
            return string.IsNullOrEmpty(s) ? null : s;
        }
        return null;
    }

    private static bool? ReadBoolProp(JsonElement obj, string name)
    {
        if (obj.TryGetProperty(name, out var el) && (el.ValueKind == JsonValueKind.True || el.ValueKind == JsonValueKind.False))
            return el.GetBoolean();
        return null;
    }
}

public sealed class ConnectivityRoleJsonConverter : JsonConverter<ConnectivityRole>
{
    public override ConnectivityRole Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.String && ControlPlaneRoleExtensions.TryParse(reader.GetString(), out var parsed))
            return parsed;
        if (reader.TokenType == JsonTokenType.Number && reader.TryGetInt32(out int num) && Enum.IsDefined(typeof(ConnectivityRole), num))
            return (ConnectivityRole)num;
        return ConnectivityRole.Standalone;
    }

    public override void Write(Utf8JsonWriter writer, ConnectivityRole value, JsonSerializerOptions options)
        => writer.WriteStringValue(value.ToString());
}

public sealed class InferenceReadinessJsonConverter : JsonConverter<InferenceReadiness>
{
    public override InferenceReadiness Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.String)
        {
            string key = (reader.GetString() ?? "").Trim().Replace("-", "_").ToLowerInvariant();
            return key switch
            {
                "ready" or "online" => InferenceReadiness.Ready,
                "loading" or "starting" or "reconfiguring" => InferenceReadiness.Loading,
                "degraded" => InferenceReadiness.Degraded,
                "training_locked" or "traininglocked" or "training" => InferenceReadiness.TrainingLocked,
                _ => InferenceReadiness.Stopped
            };
        }
        if (reader.TokenType == JsonTokenType.Number && reader.TryGetInt32(out int num) && Enum.IsDefined(typeof(InferenceReadiness), num))
            return (InferenceReadiness)num;
        return InferenceReadiness.Stopped;
    }

    public override void Write(Utf8JsonWriter writer, InferenceReadiness value, JsonSerializerOptions options)
        => writer.WriteStringValue(value.ToString());
}

public sealed class GgufShardStateKindJsonConverter : JsonConverter<GgufShardStateKind>
{
    public override GgufShardStateKind Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.String)
        {
            string key = (reader.GetString() ?? "").Trim().Replace("-", "_").ToLowerInvariant();
            return key switch
            {
                "complete" => GgufShardStateKind.Complete,
                "incomplete_shards" or "incompleteshards" or "incomplete" => GgufShardStateKind.IncompleteShards,
                "corrupt_header" or "corruptheader" or "corrupt" => GgufShardStateKind.CorruptHeader,
                _ => GgufShardStateKind.Complete
            };
        }
        return GgufShardStateKind.Complete;
    }

    public override void Write(Utf8JsonWriter writer, GgufShardStateKind value, JsonSerializerOptions options)
        => writer.WriteStringValue(value.ToString());
}

public sealed class ModelExecutionClassJsonConverter : JsonConverter<ModelExecutionClass>
{
    public override ModelExecutionClass Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.String)
        {
            string key = (reader.GetString() ?? "").Trim().Replace("-", "_").ToLowerInvariant();
            return key switch
            {
                "regular_dense" or "regulardense" => ModelExecutionClass.RegularDense,
                "regular_moe" or "regularmoe" => ModelExecutionClass.RegularMoe,
                "oversized_dense" or "oversizeddense" => ModelExecutionClass.OversizedDense,
                "oversized_moe" or "oversizedmoe" => ModelExecutionClass.OversizedMoe,
                _ => ModelExecutionClass.Unknown
            };
        }
        return ModelExecutionClass.Unknown;
    }

    public override void Write(Utf8JsonWriter writer, ModelExecutionClass value, JsonSerializerOptions options)
        => writer.WriteStringValue(value.ToString());
}

public sealed record GgufShardState(
    [property: JsonPropertyName("kind")] GgufShardStateKind Kind = GgufShardStateKind.Complete,
    [property: JsonPropertyName("have")] int Have = 1,
    [property: JsonPropertyName("expected")] int Expected = 1,
    [property: JsonPropertyName("missingIndices")] int[]? MissingIndices = null,
    [property: JsonPropertyName("presentBytes")] long PresentBytes = 0,
    [property: JsonPropertyName("rootDir")] string RootDir = "",
    [property: JsonPropertyName("reason")] string? Reason = null)
{
    [JsonIgnore] public bool IsComplete => Kind == GgufShardStateKind.Complete;
    [JsonIgnore] public bool IsIncomplete => Kind == GgufShardStateKind.IncompleteShards;

    public static GgufShardState CompleteSingle(long bytes, string rootDir = "") =>
        new(GgufShardStateKind.Complete, 1, 1, Array.Empty<int>(), bytes, rootDir, null);

    public string FormatBadge() => Kind switch
    {
        GgufShardStateKind.Complete => Expected > 1 ? $"{Expected}/{Expected} shards" : "Complete",
        GgufShardStateKind.IncompleteShards => $"Incomplete ({Have}/{Expected})",
        GgufShardStateKind.CorruptHeader => "Corrupt GGUF",
        _ => "Unknown"
    };

    public string FormatTooltip()
    {
        if (Kind == GgufShardStateKind.Complete)
            return Expected > 1 ? $"All {Expected} GGUF shards present and verified." : "Single GGUF model verified.";
        if (Kind == GgufShardStateKind.IncompleteShards)
        {
            string missing = "";
            if (MissingIndices is { Length: > 0 })
            {
                bool zeroBased = MissingIndices.Any(i => i == 0);
                missing = $" (missing shard{(MissingIndices.Length == 1 ? "" : "s")}: {string.Join(", ", MissingIndices.Select(i => zeroBased ? i + 1 : i))})";
            }
            return $"Incomplete multi-shard model: have {Have} of {Expected} shards{missing}. Download remaining shards before running inference.";
        }
        return string.IsNullOrWhiteSpace(Reason) ? "GGUF header could not be parsed." : $"Corrupt GGUF header: {Reason}";
    }
}

public sealed record UnifiedModelEntry(
    [property: JsonPropertyName("id")] string Id,
    [property: JsonPropertyName("tag")] string Tag,
    [property: JsonPropertyName("displayName")] string DisplayName,
    [property: JsonPropertyName("family")] string Family,
    [property: JsonPropertyName("quant")] string Quant,
    [property: JsonPropertyName("totalBytes")] long TotalBytes,
    [property: JsonPropertyName("paramBillions")] double ParamBillions,
    [property: JsonPropertyName("nativeContextLength")] int NativeContextLength,
    [property: JsonPropertyName("shardState")] GgufShardState ShardState,
    [property: JsonPropertyName("modelClass")] ModelExecutionClass ModelClass,
    [property: JsonPropertyName("shardPaths")] string[] ShardPaths,
    [property: JsonPropertyName("isMoe")] bool IsMoe = false,
    [property: JsonPropertyName("isInstruct")] bool IsInstruct = true,
    [property: JsonPropertyName("isBaseModel")] bool IsBaseModel = false,
    [property: JsonPropertyName("hasMtpTensors")] bool HasMtpTensors = false,
    [property: JsonPropertyName("source")] string Source = "Local GGUF",
    [property: JsonPropertyName("digest")] string Digest = "",
    [property: JsonPropertyName("gguf")] GgufHeaderInfo? Gguf = null)
{
    [JsonIgnore] public bool IsSelectable => ShardState == null || ShardState.IsComplete;

    public string FormatClassLabel() => ModelClass switch
    {
        ModelExecutionClass.RegularDense => "Regular Dense",
        ModelExecutionClass.RegularMoe => "Regular MoE",
        ModelExecutionClass.OversizedDense => "Oversized Dense",
        ModelExecutionClass.OversizedMoe => "Oversized MoE",
        _ => IsMoe ? "MoE" : "Dense"
    };

    public OllamaModelDescriptor ToDescriptor(long gpuVramMb = 0)
    {
        bool complete = ShardState == null || ShardState.IsComplete;
        var caps = new ModelCapabilityFlags(
            SupportsDraftMtp: HasMtpTensors,
            SupportsFlashAttn: true,
            SupportsUnifiedKv: complete,
            CanStageForLlamaServer: complete,
            IsInstruct: IsInstruct,
            IsBaseModel: IsBaseModel,
            IsMoe: IsMoe,
            FallbackReason: complete ? null : ShardState?.FormatTooltip());

        var slotPreview = StrataPlanClient.BuildPreviewSlotConfig(
            TotalBytes,
            Gguf,
            gpuVramMb,
            mode: SlotAllocationMode.Auto,
            manualCount: 4,
            kvCacheType: "auto");

        string paramLabel = ParamBillions > 0
            ? string.Create(CultureInfo.InvariantCulture, $"{ParamBillions:0.#}B")
            : "unknown";

        return new OllamaModelDescriptor(
            Tag: Tag,
            Digest: Digest,
            Family: string.IsNullOrWhiteSpace(Family) ? "unknown" : Family,
            ParamSize: paramLabel,
            Quant: string.IsNullOrWhiteSpace(Quant) ? "GGUF" : Quant,
            SizeBytes: TotalBytes,
            NativeContextLength: NativeContextLength > 0 ? NativeContextLength : 32768,
            ShardPaths: ShardPaths ?? Array.Empty<string>(),
            ShardDigests: string.IsNullOrWhiteSpace(Digest) ? Array.Empty<string>() : new[] { Digest },
            Capabilities: caps,
            Gguf: Gguf,
            AutoSlotPreview: slotPreview);
    }
}

public sealed record HfInspectFileEntry(
    [property: JsonPropertyName("filename")] string Filename,
    [property: JsonPropertyName("quant")] string Quant = "",
    [property: JsonPropertyName("totalBytes")] long TotalBytes = 0,
    [property: JsonPropertyName("shardCount")] int ShardCount = 1,
    [property: JsonPropertyName("files")] string[]? Files = null,
    [property: JsonPropertyName("sha256")] string? Sha256 = null,
    [property: JsonPropertyName("variantId")] string? VariantId = null);

public sealed record HfInspectResponse(
    [property: JsonPropertyName("ok")] bool Ok,
    [property: JsonPropertyName("repoId")] string RepoId = "",
    [property: JsonPropertyName("files")] List<HfInspectFileEntry>? Files = null,
    [property: JsonPropertyName("error")] string? Error = null)
{
    /// <summary>
    /// Parses both Rust <c>:11438 POST /oflo/models/hf/inspect</c> (<c>{ ok, repoId, variants: [...] }</c>)
    /// and flat <c>{ ok, repoId, files: [...] }</c> shapes.
    /// </summary>
    public static HfInspectResponse? ParseFlexibleJson(string? json)
    {
        if (string.IsNullOrWhiteSpace(json)) return null;
        try
        {
            using var doc = JsonDocument.Parse(json.TrimStart('\uFEFF'));
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object) return null;

            bool ok = !root.TryGetProperty("ok", out var okEl)
                || okEl.ValueKind != JsonValueKind.False;
            string repoId = root.TryGetProperty("repoId", out var rEl) && rEl.ValueKind == JsonValueKind.String
                ? (rEl.GetString() ?? "").Trim()
                : (root.TryGetProperty("repo_id", out var rsEl) && rsEl.ValueKind == JsonValueKind.String ? (rsEl.GetString() ?? "").Trim() : "");
            string? error = root.TryGetProperty("error", out var eEl) && eEl.ValueKind == JsonValueKind.String
                ? eEl.GetString()
                : null;

            var entries = new List<HfInspectFileEntry>();
            if (root.TryGetProperty("variants", out var variantsEl) && variantsEl.ValueKind == JsonValueKind.Array)
            {
                foreach (var v in variantsEl.EnumerateArray())
                {
                    if (v.ValueKind != JsonValueKind.Object) continue;
                    string variantId = ReadStr(v, "variantId", "variant_id", "displayName", "display_name") ?? "";
                    string quant = ReadStr(v, "quant") ?? variantId;
                    long totalBytes = ReadLong(v, "totalBytes", "total_bytes");
                    int shardCount = (int)Math.Max(1, ReadLong(v, "shardCount", "shard_count"));

                    var shardFiles = new List<string>();
                    string? firstSha = null;
                    if (v.TryGetProperty("shards", out var shardsEl) && shardsEl.ValueKind == JsonValueKind.Array)
                    {
                        foreach (var sh in shardsEl.EnumerateArray())
                        {
                            if (sh.ValueKind != JsonValueKind.Object) continue;
                            string? fn = ReadStr(sh, "filename", "path");
                            if (!string.IsNullOrWhiteSpace(fn)) shardFiles.Add(fn);
                            firstSha ??= ReadStr(sh, "sha256");
                        }
                    }

                    string primaryName = shardFiles.Count > 0
                        ? shardFiles[0]
                        : (!string.IsNullOrWhiteSpace(variantId) ? variantId : quant);
                    if (string.IsNullOrWhiteSpace(primaryName)) continue;

                    entries.Add(new HfInspectFileEntry(
                        Filename: primaryName,
                        Quant: string.IsNullOrWhiteSpace(quant) ? variantId : quant,
                        TotalBytes: totalBytes,
                        ShardCount: Math.Max(shardCount, shardFiles.Count),
                        Files: shardFiles.Count > 0 ? shardFiles.ToArray() : new[] { primaryName },
                        Sha256: firstSha,
                        VariantId: string.IsNullOrWhiteSpace(variantId) ? null : variantId));
                }
            }
            else if (root.TryGetProperty("files", out var filesEl) && filesEl.ValueKind == JsonValueKind.Array)
            {
                foreach (var f in filesEl.EnumerateArray())
                {
                    if (f.ValueKind != JsonValueKind.Object) continue;
                    string? fn = ReadStr(f, "filename", "path");
                    if (string.IsNullOrWhiteSpace(fn)) continue;
                    string quant = ReadStr(f, "quant") ?? "";
                    long totalBytes = ReadLong(f, "totalBytes", "total_bytes");
                    int shardCount = (int)Math.Max(1, ReadLong(f, "shardCount", "shard_count"));
                    string? sha = ReadStr(f, "sha256");
                    string? variantId = ReadStr(f, "variantId", "variant_id");
                    var subFiles = new List<string>();
                    if (f.TryGetProperty("files", out var sfEl) && sfEl.ValueKind == JsonValueKind.Array)
                    {
                        foreach (var s in sfEl.EnumerateArray())
                        {
                            if (s.ValueKind == JsonValueKind.String && !string.IsNullOrWhiteSpace(s.GetString()))
                                subFiles.Add(s.GetString()!.Trim());
                        }
                    }
                    entries.Add(new HfInspectFileEntry(
                        Filename: fn,
                        Quant: quant,
                        TotalBytes: totalBytes,
                        ShardCount: Math.Max(shardCount, Math.Max(1, subFiles.Count)),
                        Files: subFiles.Count > 0 ? subFiles.ToArray() : new[] { fn },
                        Sha256: sha,
                        VariantId: variantId));
                }
            }

            return new HfInspectResponse(ok, repoId, entries, error);
        }
        catch
        {
            return null;
        }
    }

    private static string? ReadStr(JsonElement obj, params string[] names)
    {
        foreach (string n in names)
        {
            if (obj.TryGetProperty(n, out var el) && el.ValueKind == JsonValueKind.String)
            {
                string s = (el.GetString() ?? "").Trim();
                if (!string.IsNullOrEmpty(s)) return s;
            }
        }
        return null;
    }

    private static long ReadLong(JsonElement obj, params string[] names)
    {
        foreach (string n in names)
        {
            if (obj.TryGetProperty(n, out var el) && el.ValueKind == JsonValueKind.Number && el.TryGetInt64(out long v))
                return v;
        }
        return 0;
    }
}

public sealed record HfDownloadRequest(
    [property: JsonPropertyName("repoId")] string RepoId,
    [property: JsonPropertyName("filename")] string? Filename = null,
    [property: JsonPropertyName("quant")] string? Quant = null,
    [property: JsonPropertyName("targetDir")] string? TargetDir = null,
    [property: JsonPropertyName("hfToken")] string? HfToken = null,
    [property: JsonPropertyName("variantId")] string? VariantId = null);

public sealed record HfDownloadProgress(
    [property: JsonPropertyName("jobId")] string JobId,
    [property: JsonPropertyName("repoId")] string RepoId,
    [property: JsonPropertyName("filename")] string Filename = "",
    [property: JsonPropertyName("tag")] string Tag = "",
    [property: JsonPropertyName("phase")] string Phase = "idle",
    [property: JsonPropertyName("statusText")] string StatusText = "",
    [property: JsonPropertyName("inProgress")] bool InProgress = false,
    [property: JsonPropertyName("succeeded")] bool? Succeeded = null,
    [property: JsonPropertyName("error")] string? Error = null,
    [property: JsonPropertyName("completedBytes")] long CompletedBytes = 0,
    [property: JsonPropertyName("totalBytes")] long TotalBytes = 0,
    [property: JsonPropertyName("progressPct")] double ProgressPct = 0.0,
    [property: JsonPropertyName("speedMbps")] double SpeedMbps = 0.0,
    [property: JsonPropertyName("shardsDone")] int ShardsDone = 0,
    [property: JsonPropertyName("shardsTotal")] int ShardsTotal = 1,
    [property: JsonPropertyName("updatedUtc")] DateTimeOffset UpdatedUtc = default)
{
    [JsonIgnore] public bool IsActive => InProgress;
    [JsonIgnore] public bool IsCompleted => !InProgress && Succeeded == true;
}

public sealed record ClusterPeerSummary(
    [property: JsonPropertyName("nodeId")] string NodeId = "",
    [property: JsonPropertyName("machineName")] string MachineName = "",
    [property: JsonPropertyName("role")] string Role = "",
    [property: JsonPropertyName("ip")] string Ip = "",
    [property: JsonPropertyName("online")] bool Online = false,
    [property: JsonPropertyName("vramTotalMb")] long VramTotalMb = 0,
    [property: JsonPropertyName("rpcServerReady")] bool RpcServerReady = false);

public sealed record ControlPlaneSnapshot(
    [property: JsonPropertyName("stateVersion")] ulong StateVersion = 0,
    [property: JsonPropertyName("daemonEpoch")] ulong DaemonEpoch = 0,
    [property: JsonPropertyName("role")] ConnectivityRole Role = ConnectivityRole.Standalone,
    [property: JsonPropertyName("readiness")] InferenceReadiness Readiness = InferenceReadiness.Stopped,
    [property: JsonPropertyName("controlOnline")] bool ControlOnline = false,
    [property: JsonPropertyName("machineName")] string MachineName = "",
    [property: JsonPropertyName("localUtcOffsetSec")] int LocalUtcOffsetSec = 0,
    [property: JsonPropertyName("activeModelId")] string ActiveModelId = "",
    [property: JsonPropertyName("routerUrl")] string RouterUrl = "http://127.0.0.1:11434",
    [property: JsonPropertyName("catalogVersion")] ulong CatalogVersion = 0,
    [property: JsonPropertyName("models")] List<UnifiedModelEntry>? Models = null,
    [property: JsonPropertyName("activeDownloads")] List<HfDownloadProgress>? ActiveDownloads = null,
    [property: JsonPropertyName("clusterPeers")] List<ClusterPeerSummary>? ClusterPeers = null,
    [property: JsonPropertyName("lastError")] string? LastError = null,
    [property: JsonPropertyName("updatedUtc")] DateTimeOffset UpdatedUtc = default)
{
    /// <summary>
    /// Enforces Invariant 1: when <see cref="Role"/> owns local inference,
    /// <c>Ready</c> and <c>Loading</c> never show false "Server Offline".
    /// </summary>
    [JsonIgnore]
    public bool EffectiveServerOnline => Role.OwnsLocalInference()
        ? ControlOnline && Readiness is InferenceReadiness.Ready or InferenceReadiness.Loading or InferenceReadiness.TrainingLocked
        : ControlOnline && Readiness is InferenceReadiness.Ready or InferenceReadiness.Loading;

    [JsonIgnore]
    public bool IsStartingEngine => Readiness == InferenceReadiness.Loading;

    public string FormatReadinessLabel() => Readiness switch
    {
        InferenceReadiness.Ready => "Online",
        InferenceReadiness.Loading => "Starting Engine...",
        InferenceReadiness.TrainingLocked => "Training Active",
        InferenceReadiness.Degraded => "Engine Degraded",
        _ => Role.OwnsLocalInference() ? "Engine Stopped" : "Server Unreachable"
    };

    /// <summary>
    /// Deserializes either camelCase or snake_case JSON emitted by Rust <c>oflo-mcp daemon :11438</c>.
    /// </summary>
    public static ControlPlaneSnapshot? ParseFlexibleJson(string? json)
    {
        if (string.IsNullOrWhiteSpace(json)) return null;
        try
        {
            using var doc = JsonDocument.Parse(json.TrimStart('\uFEFF'));
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object) return null;

            // Unwrap nested { "snapshot": { ... } } if SSE event wraps it
            if (root.TryGetProperty("snapshot", out var nested) && nested.ValueKind == JsonValueKind.Object)
                root = nested;

            ulong stateVersion = ReadU64(root, "stateVersion", "state_version");
            ulong daemonEpoch = ReadU64(root, "daemonEpoch", "daemon_epoch");
            ulong catalogVersion = ReadU64(root, "catalogVersion", "catalog_version");
            var role = ControlPlaneRoleExtensions.MigrateLegacyJson(root);
            var readiness = ReadReadiness(root);
            bool controlOnline = ReadBool(root, "controlOnline", "control_online") ?? true;
            string machineName = ReadString(root, "machineName", "machine_name") ?? Environment.MachineName;
            int utcOffset = (int)ReadI64(root, "localUtcOffsetSec", "local_utc_offset_sec", (long)TimeZoneInfo.Local.GetUtcOffset(DateTimeOffset.Now).TotalSeconds);
            string activeModel = ReadString(root, "activeModelId", "active_model_id", "activeModel", "active_model") ?? "";
            long routerPort = ReadI64(root, "routerPort", "router_port", 11434);
            string routerUrl = ReadString(root, "routerUrl", "router_url")
                ?? $"http://127.0.0.1:{(routerPort is >= 1 and <= 65535 ? routerPort : 11434)}";
            string? lastError = ReadString(root, "lastError", "last_error", "readinessDetail", "readiness_detail");

            var models = ParseModels(root);
            var downloads = ParseDownloads(root);
            var peers = ParsePeers(root);

            return new ControlPlaneSnapshot(
                StateVersion: stateVersion,
                DaemonEpoch: daemonEpoch,
                Role: role,
                Readiness: readiness,
                ControlOnline: controlOnline,
                MachineName: machineName,
                LocalUtcOffsetSec: utcOffset,
                ActiveModelId: activeModel,
                RouterUrl: routerUrl,
                CatalogVersion: catalogVersion,
                Models: models,
                ActiveDownloads: downloads,
                ClusterPeers: peers,
                LastError: lastError,
                UpdatedUtc: DateTimeOffset.UtcNow);
        }
        catch
        {
            return null;
        }
    }

    public static List<UnifiedModelEntry> ParseModels(JsonElement root)
    {
        var list = new List<UnifiedModelEntry>();
        if (!TryGetProp(root, out var arr, "models", "catalog") || arr.ValueKind != JsonValueKind.Array)
            return list;

        foreach (var item in arr.EnumerateArray())
        {
            if (item.ValueKind != JsonValueKind.Object) continue;
            string tag = ReadString(item, "tag", "id", "name") ?? "";
            if (string.IsNullOrWhiteSpace(tag)) continue;
            string id = ReadString(item, "id", "tag") ?? tag;
            string displayName = ReadString(item, "displayName", "display_name", "name", "tag") ?? tag;
            string family = ReadString(item, "family", "architecture", "arch") ?? "unknown";
            string quant = ReadString(item, "quant", "quantization") ?? "GGUF";
            long totalBytes = ReadI64(item, "totalBytes", "total_bytes", ReadI64(item, "sizeBytes", "size_bytes", 0));
            double paramB = ReadDouble(item, "paramBillions", "param_billions", 0);
            int nativeCtx = (int)ReadI64(item, "nativeContextLength", "native_context_length", ReadI64(item, "contextLength", "context_length", 32768));
            bool isMoe = ReadBool(item, "isMoe", "is_moe") ?? false;
            bool isInstruct = ReadBool(item, "isInstruct", "is_instruct") ?? true;
            bool isBase = ReadBool(item, "isBaseModel", "is_base_model") ?? !isInstruct;
            bool hasMtp = ReadBool(item, "hasMtpTensors", "has_mtp_tensors") ?? false;
            string source = ReadString(item, "source") ?? "Local GGUF";
            string digest = ReadString(item, "digest") ?? "";

            var shardPaths = new List<string>();
            if (TryGetProp(item, out var spEl, "shardPaths", "shard_paths") && spEl.ValueKind == JsonValueKind.Array)
            {
                foreach (var p in spEl.EnumerateArray())
                {
                    if (p.ValueKind == JsonValueKind.String && !string.IsNullOrWhiteSpace(p.GetString()))
                        shardPaths.Add(p.GetString()!.Trim());
                }
            }
            if (shardPaths.Count == 0)
            {
                string? primaryPath = ReadString(item, "primaryPath", "primary_path");
                if (!string.IsNullOrWhiteSpace(primaryPath))
                    shardPaths.Add(primaryPath);
            }

            GgufShardState shardState = ParseShardState(item, totalBytes);
            ModelExecutionClass modelClass = ParseModelClass(item, isMoe);

            list.Add(new UnifiedModelEntry(
                Id: id,
                Tag: tag,
                DisplayName: displayName,
                Family: family,
                Quant: quant,
                TotalBytes: totalBytes,
                ParamBillions: paramB,
                NativeContextLength: nativeCtx,
                ShardState: shardState,
                ModelClass: modelClass,
                ShardPaths: shardPaths.ToArray(),
                IsMoe: isMoe,
                IsInstruct: isInstruct,
                IsBaseModel: isBase,
                HasMtpTensors: hasMtp,
                Source: source,
                Digest: digest));
        }

        return list;
    }

    private static GgufShardState ParseShardState(JsonElement item, long totalBytes)
    {
        if (!TryGetProp(item, out var ss, "shardState", "shard_state"))
            return GgufShardState.CompleteSingle(totalBytes);

        if (ss.ValueKind == JsonValueKind.String)
        {
            string s = (ss.GetString() ?? "").Trim().ToLowerInvariant();
            if (s.Contains("incomplete", StringComparison.Ordinal))
                return new GgufShardState(GgufShardStateKind.IncompleteShards, 0, 1, Array.Empty<int>(), totalBytes);
            if (s.Contains("corrupt", StringComparison.Ordinal))
                return new GgufShardState(GgufShardStateKind.CorruptHeader, 0, 1, Array.Empty<int>(), totalBytes);
            return GgufShardState.CompleteSingle(totalBytes);
        }

        if (ss.ValueKind != JsonValueKind.Object)
            return GgufShardState.CompleteSingle(totalBytes);

        // Handle Rust tagged enum: { "Complete": { ... } } or { "IncompleteShards": { ... } } or flat { "kind": "..." }
        GgufShardStateKind kind = GgufShardStateKind.Complete;
        JsonElement body = ss;
        if (TryGetProp(ss, out var incEl, "IncompleteShards", "incomplete_shards") && incEl.ValueKind == JsonValueKind.Object)
        {
            kind = GgufShardStateKind.IncompleteShards;
            body = incEl;
        }
        else if (TryGetProp(ss, out var corEl, "CorruptHeader", "corrupt_header") && corEl.ValueKind == JsonValueKind.Object)
        {
            kind = GgufShardStateKind.CorruptHeader;
            body = corEl;
        }
        else if (TryGetProp(ss, out var cmpEl, "Complete", "complete") && cmpEl.ValueKind == JsonValueKind.Object)
        {
            kind = GgufShardStateKind.Complete;
            body = cmpEl;
        }
        else
        {
            string kStr = (ReadString(ss, "kind", "state", "status") ?? "complete").ToLowerInvariant();
            kind = kStr.Contains("incomplete", StringComparison.Ordinal)
                ? GgufShardStateKind.IncompleteShards
                : (kStr.Contains("corrupt", StringComparison.Ordinal)
                    ? GgufShardStateKind.CorruptHeader
                    : GgufShardStateKind.Complete);
        }

        int have = (int)ReadI64(body, "have", "presentCount", ReadI64(body, "present_count", "split_count_present", kind == GgufShardStateKind.Complete ? 1 : 0));
        int expected = (int)ReadI64(body, "expected", "splitCount", ReadI64(body, "split_count", "expectedCount", Math.Max(1, have)));
        long presentBytes = ReadI64(body, "presentBytes", "present_bytes", ReadI64(body, "totalBytes", "total_bytes", totalBytes));
        string rootDir = ReadString(body, "rootDir", "root_dir") ?? "";
        string? reason = ReadString(body, "reason", "error");

        var missing = new List<int>();
        if (TryGetProp(body, out var mEl, "missingIndices", "missing_indices") && mEl.ValueKind == JsonValueKind.Array)
        {
            foreach (var idx in mEl.EnumerateArray())
            {
                if (idx.TryGetInt32(out int v)) missing.Add(v);
            }
        }

        return new GgufShardState(kind, have, expected, missing.ToArray(), presentBytes, rootDir, reason);
    }

    private static ModelExecutionClass ParseModelClass(JsonElement item, bool isMoe)
    {
        string raw = (ReadString(item, "modelClass", "model_class", "executionClass", "execution_class") ?? "").Replace("-", "_").ToLowerInvariant();
        return raw switch
        {
            "regular_dense" or "regulardense" => ModelExecutionClass.RegularDense,
            "regular_moe" or "regularmoe" => ModelExecutionClass.RegularMoe,
            "oversized_dense" or "oversizeddense" => ModelExecutionClass.OversizedDense,
            "oversized_moe" or "oversizedmoe" => ModelExecutionClass.OversizedMoe,
            _ => ModelExecutionClass.Unknown
        };
    }

    private static List<HfDownloadProgress> ParseDownloads(JsonElement root)
    {
        var list = new List<HfDownloadProgress>();
        if (!TryGetProp(root, out var arr, "activeDownloads", "active_downloads", "downloads") || arr.ValueKind != JsonValueKind.Array)
            return list;
        foreach (var item in arr.EnumerateArray())
        {
            var dl = ParseSingleDownload(item);
            if (dl != null) list.Add(dl);
        }
        return list;
    }

    public static HfDownloadProgress? ParseSingleDownload(JsonElement item)
    {
        if (item.ValueKind != JsonValueKind.Object) return null;
        string jobId = ReadString(item, "jobId", "job_id", "id") ?? "";
        string repoId = ReadString(item, "repoId", "repo_id") ?? "";
        string filename = ReadString(item, "filename", "file", "finalPrimaryPath", "final_primary_path") ?? "";
        string tag = ReadString(item, "tag", "variantId", "variant_id") ?? (!string.IsNullOrWhiteSpace(filename) ? filename : repoId);
        string phase = ReadString(item, "phase", "state", "status") ?? "downloading";
        string statusText = ReadString(item, "statusText", "status_text", "message") ?? $"{phase} {tag}";
        bool inProgress = ReadBool(item, "inProgress", "in_progress")
            ?? (phase.Equals("downloading", StringComparison.OrdinalIgnoreCase)
                || phase.Equals("verifying", StringComparison.OrdinalIgnoreCase)
                || phase.Equals("committing", StringComparison.OrdinalIgnoreCase)
                || phase.Equals("starting", StringComparison.OrdinalIgnoreCase)
                || phase.Equals("queued", StringComparison.OrdinalIgnoreCase));
        bool? succeeded = ReadBool(item, "succeeded");
        if (!succeeded.HasValue && !inProgress)
        {
            if (phase.Equals("complete", StringComparison.OrdinalIgnoreCase)
                || phase.Equals("completed", StringComparison.OrdinalIgnoreCase)
                || phase.Equals("done", StringComparison.OrdinalIgnoreCase))
                succeeded = true;
            else if (phase.Equals("failed", StringComparison.OrdinalIgnoreCase)
                || phase.Equals("error", StringComparison.OrdinalIgnoreCase)
                || phase.Equals("cancelled", StringComparison.OrdinalIgnoreCase)
                || phase.Equals("canceled", StringComparison.OrdinalIgnoreCase))
                succeeded = false;
        }
        string? error = ReadString(item, "error");
        long completedBytes = ReadI64(item, "completedBytes", "completed_bytes", 0);
        long totalBytes = ReadI64(item, "totalBytes", "total_bytes", 0);
        double pct = ReadDouble(item, "progressPct", "progress_pct", totalBytes > 0 ? Math.Clamp(completedBytes * 100.0 / totalBytes, 0, 100) : 0);
        double speed = ReadDouble(item, "speedMbps", "speed_mbps", 0);
        int shardsDone = (int)ReadI64(item, "shardsDone", "shards_done", ReadI64(item, "currentShard", "current_shard", 0));
        int shardsTotal = (int)ReadI64(item, "shardsTotal", "shards_total", ReadI64(item, "totalShards", "total_shards", 1));

        return new HfDownloadProgress(
            JobId: jobId,
            RepoId: repoId,
            Filename: filename,
            Tag: tag,
            Phase: phase,
            StatusText: statusText,
            InProgress: inProgress,
            Succeeded: succeeded,
            Error: error,
            CompletedBytes: completedBytes,
            TotalBytes: totalBytes,
            ProgressPct: pct,
            SpeedMbps: speed,
            ShardsDone: shardsDone,
            ShardsTotal: Math.Max(1, shardsTotal),
            UpdatedUtc: DateTimeOffset.UtcNow);
    }

    private static List<ClusterPeerSummary> ParsePeers(JsonElement root)
    {
        var list = new List<ClusterPeerSummary>();
        if (!TryGetProp(root, out var arr, "clusterPeers", "cluster_peers", "peers") || arr.ValueKind != JsonValueKind.Array)
            return list;
        foreach (var item in arr.EnumerateArray())
        {
            if (item.ValueKind != JsonValueKind.Object) continue;
            list.Add(new ClusterPeerSummary(
                NodeId: ReadString(item, "nodeId", "node_id") ?? "",
                MachineName: ReadString(item, "machineName", "machine_name") ?? "",
                Role: ReadString(item, "role") ?? "",
                Ip: ReadString(item, "ip", "preferredIp", "preferred_ip") ?? "",
                Online: ReadBool(item, "online") ?? false,
                VramTotalMb: ReadI64(item, "vramTotalMb", "vram_total_mb", 0),
                RpcServerReady: ReadBool(item, "rpcServerReady", "rpc_server_ready") ?? false));
        }
        return list;
    }

    public static InferenceReadiness ReadReadiness(JsonElement root)
    {
        string raw = (ReadString(root, "readiness", "inferenceReadiness", "inference_readiness", "inference") ?? "").Replace("-", "_").ToLowerInvariant();
        if (!string.IsNullOrEmpty(raw))
        {
            return raw switch
            {
                "ready" or "online" => InferenceReadiness.Ready,
                "loading" or "starting" or "reconfiguring" => InferenceReadiness.Loading,
                "degraded" => InferenceReadiness.Degraded,
                "training_locked" or "traininglocked" or "training" => InferenceReadiness.TrainingLocked,
                _ => InferenceReadiness.Stopped
            };
        }

        if (TryGetProp(root, out var infObj, "inference") && infObj.ValueKind == JsonValueKind.Object)
        {
            string state = (ReadString(infObj, "state", "readiness", "status") ?? "").Replace("-", "_").ToLowerInvariant();
            return state switch
            {
                "ready" or "online" => InferenceReadiness.Ready,
                "loading" or "starting" => InferenceReadiness.Loading,
                "degraded" => InferenceReadiness.Degraded,
                "training_locked" or "traininglocked" => InferenceReadiness.TrainingLocked,
                _ => InferenceReadiness.Stopped
            };
        }

        bool? healthy = ReadBool(root, "routerHealthy", "router_healthy");
        if (healthy == true) return InferenceReadiness.Ready;
        bool? loading = ReadBool(root, "inferenceLoading", "inference_loading");
        if (loading == true) return InferenceReadiness.Loading;
        return InferenceReadiness.Stopped;
    }

    private static bool TryGetProp(JsonElement obj, out JsonElement val, params string[] names)
    {
        foreach (string n in names)
        {
            if (obj.TryGetProperty(n, out val))
                return true;
        }
        val = default;
        return false;
    }

    private static string? ReadString(JsonElement obj, params string[] names)
    {
        foreach (string n in names)
        {
            if (obj.TryGetProperty(n, out var el) && el.ValueKind == JsonValueKind.String)
            {
                string s = (el.GetString() ?? "").Trim();
                if (!string.IsNullOrEmpty(s)) return s;
            }
        }
        return null;
    }

    private static bool? ReadBool(JsonElement obj, params string[] names)
    {
        foreach (string n in names)
        {
            if (obj.TryGetProperty(n, out var el) && (el.ValueKind == JsonValueKind.True || el.ValueKind == JsonValueKind.False))
                return el.GetBoolean();
        }
        return null;
    }

    private static ulong ReadU64(JsonElement obj, string a, string b)
    {
        if (TryGetProp(obj, out var el, a, b) && el.ValueKind == JsonValueKind.Number && el.TryGetUInt64(out ulong v))
            return v;
        return 0;
    }

    private static long ReadI64(JsonElement obj, string a, string b, long fallback)
    {
        if (TryGetProp(obj, out var el, a, b) && el.ValueKind == JsonValueKind.Number && el.TryGetInt64(out long v))
            return v;
        return fallback;
    }

    private static double ReadDouble(JsonElement obj, string a, string b, double fallback)
    {
        if (TryGetProp(obj, out var el, a, b) && el.ValueKind == JsonValueKind.Number && el.TryGetDouble(out double v) && double.IsFinite(v))
            return v;
        return fallback;
    }
}

public sealed record ControlPlaneSseEvent(
    string EventId,
    string EventType,
    ulong StateVersion,
    ulong CatalogVersion,
    ControlPlaneSnapshot? Snapshot = null,
    HfDownloadProgress? Download = null,
    string RawData = "",
    InferenceReadiness? ReadinessDelta = null,
    string? ReadinessDetailDelta = null,
    List<UnifiedModelEntry>? ModelsDelta = null,
    ConnectivityRole? RoleDelta = null,
    string? ActiveModelIdDelta = null);

/// <summary>
/// Honest prompt execution telemetry. When <see cref="MetricsMeasured"/> is false,
/// unmeasured token counts / tok/s render strictly as <c>"—"</c> (zero length/4 or chunk-count fabrication).
/// </summary>
public sealed record PromptExecutionMetrics(
    double? TtftMs,
    double? DecodeTokPerSec,
    int? OutputTokens,
    int? PromptTokens,
    double? EvalDurationMs,
    bool MetricsMeasured,
    string ProtocolUsed,
    string EndpointUsed,
    string BackendNode,
    bool TriggeredSelfHeal)
{
    public string FormatBadge()
    {
        var parts = new List<string>(4);
        if (TtftMs.HasValue && double.IsFinite(TtftMs.Value))
            parts.Add(string.Create(CultureInfo.InvariantCulture, $"TTFT {Math.Max(0, TtftMs.Value):0} ms"));

        if (MetricsMeasured)
        {
            if (DecodeTokPerSec.HasValue && double.IsFinite(DecodeTokPerSec.Value) && DecodeTokPerSec.Value > 0.05)
                parts.Add(string.Create(CultureInfo.InvariantCulture, $"{DecodeTokPerSec.Value:0.0} tok/s"));
            if (OutputTokens is > 0)
                parts.Add(string.Create(CultureInfo.InvariantCulture, $"{OutputTokens.Value} tok"));
        }
        else
        {
            parts.Add("—");
        }

        if (!string.IsNullOrWhiteSpace(ProtocolUsed))
            parts.Add(ProtocolUsed);

        return parts.Count > 0 ? string.Join(" · ", parts) : "—";
    }
}
