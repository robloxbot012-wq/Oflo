using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

public sealed record ModelPullState(
    bool InProgress,
    string Tag,
    string StatusText,
    bool? Succeeded,
    string? Error,
    DateTimeOffset UpdatedUtc,
    long CompletedBytes = 0,
    long TotalBytes = 0,
    double ProgressPct = 0.0,
    double SpeedMbps = 0.0,
    string Phase = ""
);

/// <summary>
/// Enumerates every installed Ollama model directly from disk manifests and GGUF binary headers
/// (working even while ollama.exe is stopped so llama-server + jstack-router hold :11434),
/// and performs non-disruptive HTTP NDJSON streaming <c>/api/pull</c> on dedicated CPU-only port 11440
/// with async pipe draining and cancellation support.
/// </summary>
public sealed class OllamaCatalogService
{
    public const int PullDaemonPort = 11440; // Dedicated pull port; avoids :11434 router & :11439 training eval

    private readonly OfloConfigStore _configStore;
    private readonly object _pullLock = new();
    private readonly Queue<string> _daemonLogRing = new();
    private const int DaemonLogRingCapacity = 80;
    private CancellationTokenSource? _pullCts;
    private ModelPullState _pullState = new(false, "", "Idle", null, null, DateTimeOffset.UtcNow, 0, 0, 0, 0, "idle");

    /// <summary>
    /// Optional override for unit testing HTTP /api/pull NDJSON streaming directly against a mock server
    /// without spawning ollama.exe.
    /// </summary>
    internal string? PullApiBaseUrlOverride { get; set; }

    /// <summary>
    /// Optional override for unit testing executable validation &amp; ephemeral daemon pipe draining.
    /// </summary>
    internal Func<string?>? OllamaExeResolverOverride { get; set; }

    /// <summary>
    /// Optional override for unit testing live Ollama HTTP discovery (<c>/api/tags</c> + <c>/api/show</c>).
    /// When set, live discovery targets this base URL instead of <c>http://127.0.0.1:11434</c>.
    /// </summary>
    internal string? TagsApiBaseUrlOverride { get; set; }

    /// <summary>
    /// Optional override for unit testing <c>ollama list</c> CLI fallback on <c>forceRefresh = true</c>.
    /// </summary>
    internal Func<CancellationToken, Task<string?>>? OllamaListRunnerOverride { get; set; }

    /// <summary>
    /// Optional override for the persistent catalog cache file path (defaults to <c>&lt;stateDir&gt;/ollama-catalog-cache.json</c>).
    /// </summary>
    internal string? CatalogCachePathOverride { get; set; }

    /// <summary>
    /// Optional override for GPU VRAM probing in tests.
    /// </summary>
    internal Func<long>? GpuTotalVramMbProbeOverride { get; set; }

    /// <summary>
    /// Optional override for standalone GGUF model directory roots in tests.
    /// </summary>
    internal string[]? StandaloneGgufRootsOverride { get; set; }

    public string CatalogCachePath => !string.IsNullOrWhiteSpace(CatalogCachePathOverride)
        ? CatalogCachePathOverride!
        : Path.Combine(_configStore.StateDir, "ollama-catalog-cache.json");

    public OllamaCatalogService(OfloConfigStore configStore)
    {
        _configStore = configStore;
    }

    public ModelPullState GetPullState()
    {
        lock (_pullLock) return _pullState;
    }

    public IReadOnlyList<string> GetRecentDaemonLogs()
    {
        lock (_pullLock) return _daemonLogRing.ToArray();
    }

    public bool CancelPull()
    {
        lock (_pullLock)
        {
            if (!_pullState.InProgress || _pullCts == null) return false;
            try { _pullCts.Cancel(); } catch { }
            return true;
        }
    }

    public IReadOnlyList<OllamaModelDescriptor> ScanInstalledModels(
        long gpuTotalVramMb = 0,
        string? modelsDirOverride = null,
        bool forceRefresh = false)
    {
        var cfg = _configStore.Load();
        string modelsRoot = !string.IsNullOrWhiteSpace(modelsDirOverride)
            ? modelsDirOverride
            : _configStore.ResolveDefaultOllamaModelsDir(cfg);

        string manifestsRoot = Path.Combine(modelsRoot, "manifests");
        string manifestsV2Root = Path.Combine(modelsRoot, "manifests-v2");
        string blobsRoot = Path.Combine(modelsRoot, "blobs");

        if (gpuTotalVramMb <= 0)
            gpuTotalVramMb = GpuTotalVramMbProbeOverride?.Invoke() ?? ProbeLocalGpuTotalVramMb();

        // Union-dedupe case-insensitively by tag across:
        // (a) Disk manifests walk under manifests/** and manifests-v2/** (Ollama 0.40+)
        // (b) Live Ollama HTTP API (/api/tags + /api/show for missing tags)
        // (c) Persistent catalog cache (and optional `ollama list` CLI fallback on forceRefresh)
        var byTag = new Dictionary<string, OllamaModelDescriptor>(StringComparer.OrdinalIgnoreCase);
        bool diskFoundAny = false;

        foreach (string rootDir in new[] { manifestsRoot, manifestsV2Root })
        {
            if (!Directory.Exists(rootDir)) continue;
            foreach (string manifestPath in Directory.EnumerateFiles(rootDir, "*", SearchOption.AllDirectories))
            {
                try
                {
                    var desc = ParseManifestFile(rootDir, blobsRoot, manifestPath, gpuTotalVramMb);
                    if (desc != null && !string.IsNullOrWhiteSpace(desc.Tag) && !IsInvalidModelTag(desc.Tag))
                    {
                        byTag[desc.Tag] = desc;
                        diskFoundAny = true;
                    }
                }
                catch { }
            }
        }

        // In isolated unit tests passing modelsDirOverride without explicit API/cache/list overrides,
        // skip probing the developer machine's live :11434 daemon or global cache.
        bool allowExternalSources = string.IsNullOrWhiteSpace(modelsDirOverride)
            || !string.IsNullOrWhiteSpace(TagsApiBaseUrlOverride)
            || !string.IsNullOrWhiteSpace(CatalogCachePathOverride)
            || OllamaListRunnerOverride != null;

        if (allowExternalSources || StandaloneGgufRootsOverride != null)
        {
            foreach (var standalone in ScanStandaloneGgufDirectories(gpuTotalVramMb))
            {
                if (!string.IsNullOrWhiteSpace(standalone.Tag) && !byTag.ContainsKey(standalone.Tag))
                {
                    byTag[standalone.Tag] = standalone;
                    diskFoundAny = true;
                }
            }
        }

        bool liveApiSucceeded = false;
        if (allowExternalSources)
        {
            string tagsBaseUrl = !string.IsNullOrWhiteSpace(TagsApiBaseUrlOverride)
                ? TagsApiBaseUrlOverride!.TrimEnd('/')
                : "http://127.0.0.1:11434";

            var liveModels = TryFetchLiveOllamaModels(tagsBaseUrl, byTag, gpuTotalVramMb, forceRefresh, out liveApiSucceeded);
            foreach (var live in liveModels)
            {
                if (string.IsNullOrWhiteSpace(live.Tag)) continue;
                if (byTag.TryGetValue(live.Tag, out var existing))
                {
                    byTag[live.Tag] = MergeDescriptor(existing, live, gpuTotalVramMb);
                }
                else
                {
                    byTag[live.Tag] = live;
                }
            }

            if (liveApiSucceeded)
            {
                SaveCatalogCache(byTag.Values.ToList());
            }
            else
            {
                // Fallback (c1): persistent catalog cache so models survive switching :11434 to llama-server
                var cached = LoadCatalogCache();
                foreach (var c in cached)
                {
                    if (string.IsNullOrWhiteSpace(c.Tag)) continue;
                    if (!byTag.ContainsKey(c.Tag))
                    {
                        var preserved = EnsureCachedFallbackReason(c, gpuTotalVramMb);
                        byTag[c.Tag] = preserved;
                    }
                }

                // Fallback (c2): on explicit forceRefresh, optionally run `ollama list` (strict 3s timeout)
                if (forceRefresh)
                {
                    var cliModels = TryFetchOllamaListCli(gpuTotalVramMb);
                    bool cliAdded = false;
                    foreach (var cli in cliModels)
                    {
                        if (string.IsNullOrWhiteSpace(cli.Tag)) continue;
                        if (!byTag.ContainsKey(cli.Tag))
                        {
                            byTag[cli.Tag] = cli;
                            cliAdded = true;
                        }
                    }
                    if (cliAdded)
                    {
                        SaveCatalogCache(byTag.Values.ToList());
                    }
                }
            }

            if (!liveApiSucceeded && diskFoundAny && !File.Exists(CatalogCachePath))
            {
                SaveCatalogCache(byTag.Values.ToList());
            }
        }

        return byTag.Values
            .OrderByDescending(m => m.Tag.Equals(cfg.ActiveModel.Tag, StringComparison.OrdinalIgnoreCase))
            .ThenBy(m => m.Tag, StringComparer.OrdinalIgnoreCase)
            .ToList();
    }

    public OllamaModelDescriptor? FindByTag(string tag, long gpuTotalVramMb = 0, string? modelsDirOverride = null)
    {
        if (string.IsNullOrWhiteSpace(tag)) return null;
        string needle = tag.Trim();
        var all = ScanInstalledModels(gpuTotalVramMb, modelsDirOverride);
        return all.FirstOrDefault(m => m.Tag.Equals(needle, StringComparison.OrdinalIgnoreCase))
            ?? all.FirstOrDefault(m => (m.Tag + ":latest").Equals(needle, StringComparison.OrdinalIgnoreCase)
                                    || m.Tag.Equals(needle + ":latest", StringComparison.OrdinalIgnoreCase));
    }

    private List<OllamaModelDescriptor> TryFetchLiveOllamaModels(
        string baseUrl,
        IReadOnlyDictionary<string, OllamaModelDescriptor> diskByTag,
        long gpuTotalVramMb,
        bool forceRefresh,
        out bool succeeded)
    {
        succeeded = false;
        var results = new List<OllamaModelDescriptor>();
        try
        {
            using var http = new HttpClient
            {
                Timeout = TimeSpan.FromMilliseconds(forceRefresh ? 3000 : 2000)
            };
            using var resp = http.GetAsync($"{baseUrl}/api/tags").GetAwaiter().GetResult();
            if (!resp.IsSuccessStatusCode) return results;

            string body = resp.Content.ReadAsStringAsync().GetAwaiter().GetResult();
            if (!TryParseOllamaTagsPayload(body, out var rawEntries))
                return results;

            succeeded = true;
            foreach (var entry in rawEntries)
            {
                bool needsShow = !diskByTag.TryGetValue(entry.Tag, out var diskDesc)
                    || diskDesc.ShardPaths.Length == 0
                    || diskDesc.Gguf == null;

                ShowDetailsInfo? showInfo = null;
                if (needsShow)
                {
                    showInfo = TryFetchOllamaShow(http, baseUrl, entry.Tag);
                }

                results.Add(BuildDescriptorFromLiveApi(entry, showInfo, gpuTotalVramMb));
            }
        }
        catch
        {
            succeeded = false;
        }
        return results;
    }

    internal sealed record RawOllamaTagEntry(
        string Tag,
        string Digest,
        long SizeBytes,
        string Family,
        string ParamSize,
        string Quant);

    internal sealed record ShowDetailsInfo(
        string[] ShardPaths,
        string Family,
        string ParamSize,
        string Quant,
        int ContextLength);

    internal static bool TryParseOllamaTagsPayload(string json, out List<RawOllamaTagEntry> entries)
    {
        entries = new List<RawOllamaTagEntry>();
        if (string.IsNullOrWhiteSpace(json)) return false;
        try
        {
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object) return false;
            if (!root.TryGetProperty("models", out var modelsEl) || modelsEl.ValueKind != JsonValueKind.Array)
                return false;

            int validCount = 0;
            int totalCount = 0;
            foreach (var item in modelsEl.EnumerateArray())
            {
                totalCount++;
                if (item.ValueKind != JsonValueKind.Object) continue;
                string name = "";
                if (item.TryGetProperty("name", out var nEl) && nEl.ValueKind == JsonValueKind.String)
                    name = (nEl.GetString() ?? "").Trim();
                else if (item.TryGetProperty("model", out var mEl) && mEl.ValueKind == JsonValueKind.String)
                    name = (mEl.GetString() ?? "").Trim();

                bool hasSize = item.TryGetProperty("size", out var szEl) && szEl.ValueKind == JsonValueKind.Number && szEl.TryGetInt64(out long szVal) && szVal >= 0;
                bool hasDigest = item.TryGetProperty("digest", out var dgEl) && dgEl.ValueKind == JsonValueKind.String && !string.IsNullOrWhiteSpace(dgEl.GetString());
                if (string.IsNullOrWhiteSpace(name) || IsInvalidModelTag(name) || (!hasSize && !hasDigest))
                    continue;

                validCount++;
                long sizeBytes = hasSize ? item.GetProperty("size").GetInt64() : 0;
                string digest = hasDigest ? (item.GetProperty("digest").GetString() ?? "").Trim() : "";
                string family = "";
                string paramSize = "";
                string quant = "";
                if (item.TryGetProperty("details", out var detailsEl) && detailsEl.ValueKind == JsonValueKind.Object)
                {
                    if (detailsEl.TryGetProperty("family", out var fEl) && fEl.ValueKind == JsonValueKind.String)
                        family = (fEl.GetString() ?? "").Trim();
                    if (detailsEl.TryGetProperty("parameter_size", out var pEl) && pEl.ValueKind == JsonValueKind.String)
                        paramSize = (pEl.GetString() ?? "").Trim();
                    if (detailsEl.TryGetProperty("quantization_level", out var qEl) && qEl.ValueKind == JsonValueKind.String)
                        quant = (qEl.GetString() ?? "").Trim();
                }

                entries.Add(new RawOllamaTagEntry(name, digest, sizeBytes, family, paramSize, quant));
            }

            // Reject non-Ollama payloads (e.g. jstack-router returning models[] without size/digest)
            if (totalCount > 0 && validCount == 0)
                return false;

            return true;
        }
        catch
        {
            return false;
        }
    }

    private static ShowDetailsInfo? TryFetchOllamaShow(HttpClient http, string baseUrl, string tag)
    {
        try
        {
            using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(3));
            string payload = JsonSerializer.Serialize(new { name = tag });
            using var req = new HttpRequestMessage(HttpMethod.Post, $"{baseUrl}/api/show")
            {
                Content = new StringContent(payload, System.Text.Encoding.UTF8, "application/json")
            };
            using var resp = http.SendAsync(req, cts.Token).GetAwaiter().GetResult();
            if (!resp.IsSuccessStatusCode) return null;
            string body = resp.Content.ReadAsStringAsync(cts.Token).GetAwaiter().GetResult();
            return ParseOllamaShowPayload(body);
        }
        catch
        {
            return null;
        }
    }

    internal static ShowDetailsInfo? ParseOllamaShowPayload(string json)
    {
        if (string.IsNullOrWhiteSpace(json)) return null;
        try
        {
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object) return null;

            var shardPaths = new List<string>();
            if (root.TryGetProperty("modelfile", out var mfEl) && mfEl.ValueKind == JsonValueKind.String)
            {
                string modelfile = mfEl.GetString() ?? "";
                foreach (var rawLine in modelfile.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries))
                {
                    string line = rawLine.Trim();
                    if (!line.StartsWith("FROM ", StringComparison.OrdinalIgnoreCase)) continue;
                    string target = line[5..].Trim().Trim('"');
                    if (string.IsNullOrWhiteSpace(target)) continue;
                    if (Path.IsPathRooted(target) || target.Contains("blobs", StringComparison.OrdinalIgnoreCase) || target.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
                    {
                        if (!shardPaths.Contains(target, StringComparer.OrdinalIgnoreCase))
                            shardPaths.Add(target);
                    }
                }
            }

            string family = "";
            string paramSize = "";
            string quant = "";
            if (root.TryGetProperty("details", out var detailsEl) && detailsEl.ValueKind == JsonValueKind.Object)
            {
                if (detailsEl.TryGetProperty("family", out var fEl) && fEl.ValueKind == JsonValueKind.String)
                    family = (fEl.GetString() ?? "").Trim();
                if (detailsEl.TryGetProperty("parameter_size", out var pEl) && pEl.ValueKind == JsonValueKind.String)
                    paramSize = (pEl.GetString() ?? "").Trim();
                if (detailsEl.TryGetProperty("quantization_level", out var qEl) && qEl.ValueKind == JsonValueKind.String)
                    quant = (qEl.GetString() ?? "").Trim();
            }

            int ctxLen = 0;
            if (root.TryGetProperty("model_info", out var miEl) && miEl.ValueKind == JsonValueKind.Object)
            {
                foreach (var prop in miEl.EnumerateObject())
                {
                    if ((prop.Name.EndsWith(".context_length", StringComparison.OrdinalIgnoreCase)
                            || prop.Name.Equals("context_length", StringComparison.OrdinalIgnoreCase))
                        && prop.Value.ValueKind == JsonValueKind.Number
                        && prop.Value.TryGetInt32(out int cVal) && cVal > 0)
                    {
                        ctxLen = cVal;
                        break;
                    }
                }
            }

            return new ShowDetailsInfo(shardPaths.ToArray(), family, paramSize, quant, ctxLen);
        }
        catch
        {
            return null;
        }
    }

    private static OllamaModelDescriptor BuildDescriptorFromLiveApi(
        RawOllamaTagEntry entry,
        ShowDetailsInfo? show,
        long gpuTotalVramMb)
    {
        var shardPaths = show?.ShardPaths ?? Array.Empty<string>();
        bool firstPresent = shardPaths.Length > 0 && File.Exists(shardPaths[0]);
        GgufHeaderInfo? gguf = null;
        string? parseErr = null;
        if (firstPresent)
        {
            try
            {
                gguf = OllamaModelClassifier.ReadGgufHeader(shardPaths[0]);
            }
            catch (Exception ex)
            {
                parseErr = $"GGUF parse error: {ex.Message}";
            }
        }

        var caps = OllamaModelClassifier.ClassifyModel(entry.Tag, gguf, firstPresent);
        if (parseErr != null || (!firstPresent && string.IsNullOrWhiteSpace(caps.FallbackReason)))
        {
            caps = caps with
            {
                FallbackReason = parseErr ?? (shardPaths.Length > 0 ? "GGUF blob not accessible on disk" : "Discovered via Ollama API (manifest not on disk)")
            };
        }
        else if (firstPresent && gguf == null && string.IsNullOrWhiteSpace(caps.FallbackReason))
        {
            caps = caps with { FallbackReason = "Non-GGUF or unreadable model blob" };
        }

        string family = FirstNonEmpty(gguf?.Architecture, show?.Family, entry.Family, "unknown");
        string quant = FirstNonEmpty(show?.Quant, entry.Quant, gguf?.Quantization, "GGUF");
        double paramB = OllamaModelClassifier.ParseParamBillionsFromTag(entry.Tag, entry.SizeBytes, quant);
        string paramSize = FirstNonEmpty(show?.ParamSize, entry.ParamSize, paramB > 0 ? $"{paramB:0.#}B" : "unknown");
        int nativeCtx = gguf?.ContextLength ?? (show != null && show.ContextLength > 0 ? show.ContextLength : 32768);
        var autoSlot = StrataPlanClient.BuildPreviewSlotConfig(
            entry.SizeBytes, gguf, gpuTotalVramMb,
            mode: SlotAllocationMode.Auto,
            manualCount: 4,
            kvCacheType: "auto");

        return new OllamaModelDescriptor(
            Tag: entry.Tag,
            Digest: entry.Digest,
            Family: family,
            ParamSize: paramSize,
            Quant: quant,
            SizeBytes: entry.SizeBytes,
            NativeContextLength: nativeCtx,
            ShardPaths: shardPaths,
            ShardDigests: !string.IsNullOrWhiteSpace(entry.Digest) ? new[] { entry.Digest } : Array.Empty<string>(),
            Capabilities: caps,
            Gguf: gguf,
            AutoSlotPreview: autoSlot);
    }

    private static OllamaModelDescriptor MergeDescriptor(
        OllamaModelDescriptor disk,
        OllamaModelDescriptor live,
        long gpuTotalVramMb)
    {
        var shardPaths = disk.ShardPaths.Length > 0 ? disk.ShardPaths : live.ShardPaths;
        var shardDigests = disk.ShardDigests.Length > 0 ? disk.ShardDigests : live.ShardDigests;
        var gguf = disk.Gguf ?? live.Gguf;
        long sizeBytes = disk.SizeBytes > 0 ? disk.SizeBytes : live.SizeBytes;
        string digest = !string.IsNullOrWhiteSpace(disk.Digest) ? disk.Digest : live.Digest;
        string family = IsUnknown(disk.Family) ? live.Family : disk.Family;
        string paramSize = IsUnknown(disk.ParamSize) ? live.ParamSize : disk.ParamSize;
        string quant = IsGenericQuant(disk.Quant) && !IsGenericQuant(live.Quant) ? live.Quant : disk.Quant;
        int nativeCtx = disk.Gguf != null ? disk.NativeContextLength : (live.NativeContextLength > 0 ? live.NativeContextLength : disk.NativeContextLength);
        var caps = disk.Gguf != null ? disk.Capabilities : (live.Gguf != null ? live.Capabilities : disk.Capabilities);
        var autoSlot = StrataPlanClient.BuildPreviewSlotConfig(
            sizeBytes, gguf, gpuTotalVramMb,
            mode: SlotAllocationMode.Auto,
            manualCount: 4,
            kvCacheType: "auto");

        return new OllamaModelDescriptor(
            Tag: disk.Tag,
            Digest: digest,
            Family: family,
            ParamSize: paramSize,
            Quant: quant,
            SizeBytes: sizeBytes,
            NativeContextLength: nativeCtx,
            ShardPaths: shardPaths,
            ShardDigests: shardDigests,
            Capabilities: caps,
            Gguf: gguf,
            AutoSlotPreview: autoSlot);
    }

    private static OllamaModelDescriptor EnsureCachedFallbackReason(OllamaModelDescriptor cached, long gpuTotalVramMb)
    {
        bool blobPresent = cached.ShardPaths.Length > 0 && File.Exists(cached.ShardPaths[0]);
        var caps = cached.Capabilities ?? ModelCapabilityFlags.SafeDefault;
        if (!blobPresent && string.IsNullOrWhiteSpace(caps.FallbackReason))
        {
            caps = caps with { FallbackReason = "From catalog cache (Ollama offline)" };
        }
        var autoSlot = cached.AutoSlotPreview ?? StrataPlanClient.BuildPreviewSlotConfig(
            cached.SizeBytes, cached.Gguf, gpuTotalVramMb,
            mode: SlotAllocationMode.Auto,
            manualCount: 4,
            kvCacheType: "auto");
        return cached with { Capabilities = caps, AutoSlotPreview = autoSlot };
    }

    private List<OllamaModelDescriptor> TryFetchOllamaListCli(long gpuTotalVramMb)
    {
        var results = new List<OllamaModelDescriptor>();
        try
        {
            string? output = null;
            if (OllamaListRunnerOverride != null)
            {
                using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(3));
                output = OllamaListRunnerOverride(cts.Token).GetAwaiter().GetResult();
            }
            else
            {
                string? exe = OllamaExeResolverOverride != null
                    ? OllamaExeResolverOverride()
                    : ResolveValidatedOllamaExe();
                if (string.IsNullOrWhiteSpace(exe)) return results;

                var psi = new ProcessStartInfo
                {
                    FileName = exe,
                    Arguments = "list",
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true
                };
                using var p = Process.Start(psi);
                if (p == null) return results;
                var outTask = p.StandardOutput.ReadToEndAsync();
                if (!p.WaitForExit(3000))
                {
                    try { p.Kill(entireProcessTree: true); } catch { }
                    return results;
                }
                if (p.ExitCode == 0)
                    output = outTask.GetAwaiter().GetResult();
            }

            if (string.IsNullOrWhiteSpace(output)) return results;
            foreach (var rawLine in output.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries))
            {
                string line = rawLine.Trim();
                if (string.IsNullOrWhiteSpace(line) || line.StartsWith("NAME", StringComparison.OrdinalIgnoreCase))
                    continue;
                var cols = line.Split(new[] { ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries);
                if (cols.Length < 1) continue;
                string tag = cols[0].Trim();
                if (string.IsNullOrWhiteSpace(tag) || tag.Contains("error", StringComparison.OrdinalIgnoreCase)) continue;
                string digest = cols.Length >= 2 ? cols[1].Trim() : "";
                long sizeBytes = cols.Length >= 4 ? ParseHumanSizeBytes(cols[2], cols[3]) : 0;
                double paramB = OllamaModelClassifier.ParseParamBillionsFromTag(tag, sizeBytes, "GGUF");
                string paramSize = paramB > 0 ? $"{paramB:0.#}B" : "unknown";
                var caps = new ModelCapabilityFlags(
                    SupportsDraftMtp: false,
                    SupportsFlashAttn: true,
                    SupportsUnifiedKv: false,
                    CanStageForLlamaServer: false,
                    IsInstruct: true,
                    IsBaseModel: false,
                    IsMoe: false,
                    FallbackReason: "Discovered via `ollama list` CLI fallback");
                var autoSlot = StrataPlanClient.BuildPreviewSlotConfig(
                    sizeBytes, null, gpuTotalVramMb,
                    mode: SlotAllocationMode.Auto,
                    manualCount: 4,
                    kvCacheType: "auto");
                results.Add(new OllamaModelDescriptor(
                    Tag: tag,
                    Digest: digest,
                    Family: "unknown",
                    ParamSize: paramSize,
                    Quant: "GGUF",
                    SizeBytes: sizeBytes,
                    NativeContextLength: 32768,
                    ShardPaths: Array.Empty<string>(),
                    ShardDigests: string.IsNullOrWhiteSpace(digest) ? Array.Empty<string>() : new[] { digest },
                    Capabilities: caps,
                    Gguf: null,
                    AutoSlotPreview: autoSlot));
            }
        }
        catch { }
        return results;
    }

    private static long ParseHumanSizeBytes(string numStr, string unitStr)
    {
        if (!double.TryParse(numStr, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double v) || v <= 0)
            return 0;
        return unitStr.ToUpperInvariant() switch
        {
            "KB" => (long)Math.Round(v * 1024.0),
            "MB" => (long)Math.Round(v * 1024.0 * 1024.0),
            "GB" => (long)Math.Round(v * 1024.0 * 1024.0 * 1024.0),
            "TB" => (long)Math.Round(v * 1024.0 * 1024.0 * 1024.0 * 1024.0),
            _ => (long)Math.Round(v)
        };
    }

    private static string FirstNonEmpty(params string?[] values)
    {
        foreach (var v in values)
        {
            if (!string.IsNullOrWhiteSpace(v)) return v.Trim();
        }
        return "";
    }

    private static bool IsUnknown(string? s)
        => string.IsNullOrWhiteSpace(s) || string.Equals(s.Trim(), "unknown", StringComparison.OrdinalIgnoreCase);

    private static bool IsGenericQuant(string? s)
        => string.IsNullOrWhiteSpace(s) || string.Equals(s.Trim(), "GGUF", StringComparison.OrdinalIgnoreCase);

    internal List<OllamaModelDescriptor> LoadCatalogCache()
    {
        try
        {
            string path = CatalogCachePath;
            if (!File.Exists(path)) return new List<OllamaModelDescriptor>();
            string raw = File.ReadAllText(path, System.Text.Encoding.UTF8).TrimStart('\uFEFF');
            var parsed = JsonSerializer.Deserialize<List<OllamaModelDescriptor>>(raw, new JsonSerializerOptions
            {
                PropertyNameCaseInsensitive = true
            });
            return (parsed ?? new List<OllamaModelDescriptor>())
                .Where(m => m != null && !string.IsNullOrWhiteSpace(m.Tag) && !IsInvalidModelTag(m.Tag))
                .ToList();
        }
        catch
        {
            return new List<OllamaModelDescriptor>();
        }
    }

    internal void SaveCatalogCache(IReadOnlyList<OllamaModelDescriptor> models)
    {
        try
        {
            string path = CatalogCachePath;
            string? dir = Path.GetDirectoryName(path);
            if (!string.IsNullOrWhiteSpace(dir)) Directory.CreateDirectory(dir);
            string json = JsonSerializer.Serialize(models, new JsonSerializerOptions { WriteIndented = true });
            string tmp = path + $".{Guid.NewGuid():N}.tmp";
            File.WriteAllText(tmp, json + "\n", new System.Text.UTF8Encoding(false));
            File.Move(tmp, path, overwrite: true);
        }
        catch { }
    }

    public static OllamaModelDescriptor? ParseManifestFile(
        string manifestsRoot,
        string blobsRoot,
        string manifestPath,
        long gpuTotalVramMb)
    {
        string rel = Path.GetRelativePath(manifestsRoot, manifestPath).Replace('\\', '/');
        string tag = NormalizeTagFromRelativeManifestPath(rel);
        if (string.IsNullOrWhiteSpace(tag)) return null;

        using var doc = JsonDocument.Parse(File.ReadAllText(manifestPath));
        var root = doc.RootElement;
        if (!root.TryGetProperty("layers", out var layers) || layers.ValueKind != JsonValueKind.Array)
            return null;

        var shardPaths = new List<string>();
        var shardDigests = new List<string>();
        long totalBytes = 0;
        bool allPresent = true;

        foreach (var layer in layers.EnumerateArray())
        {
            string mediaType = layer.TryGetProperty("mediaType", out var mt) ? mt.GetString() ?? "" : "";
            if (!mediaType.Equals("application/vnd.ollama.image.model", StringComparison.OrdinalIgnoreCase))
                continue;

            string digest = layer.TryGetProperty("digest", out var dg) ? dg.GetString() ?? "" : "";
            if (string.IsNullOrWhiteSpace(digest)) continue;
            string blobName = digest.Replace(':', '-');
            string blobPath = Path.Combine(blobsRoot, blobName);
            shardDigests.Add(digest);
            shardPaths.Add(blobPath);

            if (File.Exists(blobPath))
            {
                totalBytes += new FileInfo(blobPath).Length;
            }
            else
            {
                allPresent = false;
                if (layer.TryGetProperty("size", out var sz) && sz.TryGetInt64(out long szVal))
                    totalBytes += szVal;
            }
        }

        string? layerFallbackReason = null;
        if (shardDigests.Count == 0)
        {
            // Preserve custom/embedding/non-standard manifests instead of silently dropping them
            foreach (var layer in layers.EnumerateArray())
            {
                string digest = layer.TryGetProperty("digest", out var dg) ? dg.GetString() ?? "" : "";
                if (string.IsNullOrWhiteSpace(digest)) continue;
                string blobPath = Path.Combine(blobsRoot, digest.Replace(':', '-'));
                shardDigests.Add(digest);
                shardPaths.Add(blobPath);
                if (File.Exists(blobPath))
                    totalBytes += new FileInfo(blobPath).Length;
                else
                {
                    allPresent = false;
                    if (layer.TryGetProperty("size", out var sz) && sz.TryGetInt64(out long szVal))
                        totalBytes += szVal;
                }
                layerFallbackReason = "Non-standard or embedding manifest layer";
                break;
            }
            if (shardDigests.Count == 0) return null;
        }

        // Read optional OCI config blob for Ollama's model_family / file_type / model_type
        string cfgFamily = "";
        string cfgParamSize = "";
        string cfgQuant = "";
        string manifestDigest = shardDigests[0];
        if (root.TryGetProperty("config", out var cfgEl) && cfgEl.TryGetProperty("digest", out var cfgDig))
        {
            string cDig = cfgDig.GetString() ?? "";
            if (!string.IsNullOrWhiteSpace(cDig))
            {
                manifestDigest = cDig;
                string cfgBlobPath = Path.Combine(blobsRoot, cDig.Replace(':', '-'));
                if (File.Exists(cfgBlobPath))
                {
                    try
                    {
                        using var cDoc = JsonDocument.Parse(File.ReadAllText(cfgBlobPath));
                        var cRoot = cDoc.RootElement;
                        if (cRoot.TryGetProperty("model_family", out var mf)) cfgFamily = mf.GetString() ?? "";
                        if (cRoot.TryGetProperty("model_type", out var mp)) cfgParamSize = mp.GetString() ?? "";
                        if (cRoot.TryGetProperty("file_type", out var mq)) cfgQuant = mq.GetString() ?? "";
                    }
                    catch { }
                }
            }
        }

        // Streaming GGUF header inspection on first shard (never drop a model if parsing throws)
        GgufHeaderInfo? gguf = null;
        string? ggufError = null;
        if (allPresent)
        {
            try
            {
                gguf = OllamaModelClassifier.ReadGgufHeader(shardPaths[0]);
            }
            catch (Exception ex)
            {
                ggufError = $"GGUF parse error: {ex.Message}";
            }
        }
        var caps = OllamaModelClassifier.ClassifyModel(tag, gguf, allPresent);
        if (ggufError != null)
        {
            caps = caps with { FallbackReason = ggufError };
        }
        else if (layerFallbackReason != null && string.IsNullOrWhiteSpace(caps.FallbackReason))
        {
            caps = caps with { FallbackReason = layerFallbackReason };
        }

        string family = !string.IsNullOrWhiteSpace(gguf?.Architecture) ? gguf!.Architecture
            : (!string.IsNullOrWhiteSpace(cfgFamily) ? cfgFamily : "unknown");
        string quant = !string.IsNullOrWhiteSpace(cfgQuant) ? cfgQuant
            : (!string.IsNullOrWhiteSpace(gguf?.Quantization) ? gguf!.Quantization : "GGUF");
        double paramB = OllamaModelClassifier.ParseParamBillionsFromTag(tag, totalBytes, quant);
        string paramSize = !string.IsNullOrWhiteSpace(cfgParamSize) ? cfgParamSize
            : (paramB > 0 ? $"{paramB:0.#}B" : "unknown");
        int nativeCtx = gguf?.ContextLength ?? 32768;

        var autoSlot = StrataPlanClient.BuildPreviewSlotConfig(
            totalBytes, gguf, gpuTotalVramMb,
            mode: SlotAllocationMode.Auto,
            manualCount: 4,
            kvCacheType: "auto");

        return new OllamaModelDescriptor(
            Tag: tag,
            Digest: manifestDigest,
            Family: family,
            ParamSize: paramSize,
            Quant: quant,
            SizeBytes: totalBytes,
            NativeContextLength: nativeCtx,
            ShardPaths: shardPaths.ToArray(),
            ShardDigests: shardDigests.ToArray(),
            Capabilities: caps,
            Gguf: gguf,
            AutoSlotPreview: autoSlot);
    }

    internal static bool IsInvalidModelTag(string? rawTag)
    {
        if (string.IsNullOrWhiteSpace(rawTag)) return true;
        string t = rawTag.Trim();
        if (t.Contains('\\') || t.StartsWith("/", StringComparison.Ordinal)) return true;
        if (t.Length >= 2 && char.IsLetter(t[0]) && t[1] == ':') return true;
        if (t.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)) return true;
        return false;
    }

    private static readonly System.Text.RegularExpressions.Regex ShardSuffixRegex =
        new(@"-\d{5}-of-\d{5}$", System.Text.RegularExpressions.RegexOptions.IgnoreCase | System.Text.RegularExpressions.RegexOptions.Compiled);

    private static readonly HashSet<string> SkipGgufScanDirs = new(StringComparer.OrdinalIgnoreCase)
    {
        ".git", ".cache", ".huggingface", "blobs", "manifests", "manifests-v2", "tmp", ".tmp", "__pycache__", "node_modules"
    };

    private IEnumerable<string> ResolveStandaloneGgufRoots()
    {
        if (StandaloneGgufRootsOverride != null)
            return StandaloneGgufRootsOverride.Where(p => !string.IsNullOrWhiteSpace(p) && Directory.Exists(p));

        var roots = new List<string>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        void TryAdd(string? path)
        {
            if (string.IsNullOrWhiteSpace(path)) return;
            try
            {
                string full = Path.GetFullPath(path.Trim());
                if (Directory.Exists(full) && seen.Add(full))
                    roots.Add(full);
            }
            catch { }
        }

        string envDirs = Environment.GetEnvironmentVariable("OFLO_MODELS_DIR") ?? "";
        foreach (string part in envDirs.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
            TryAdd(part);

        try
        {
            foreach (var drv in DriveInfo.GetDrives())
            {
                if (drv.DriveType == DriveType.Fixed && drv.IsReady)
                    TryAdd(Path.Combine(drv.RootDirectory.FullName, "models"));
            }
        }
        catch { }

        string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        if (!string.IsNullOrWhiteSpace(home))
        {
            TryAdd(Path.Combine(home, "models"));
            TryAdd(Path.Combine(home, "qwen4-fit"));
        }

        return roots;
    }

    private static void CollectGgufFilesBounded(string dir, int depth, List<string> acc)
    {
        if (depth > 3) return;
        try
        {
            foreach (string file in Directory.EnumerateFiles(dir, "*.gguf", SearchOption.TopDirectoryOnly))
                acc.Add(file);
            if (depth == 3) return;
            foreach (string sub in Directory.EnumerateDirectories(dir))
            {
                string name = Path.GetFileName(sub);
                if (string.IsNullOrWhiteSpace(name) || SkipGgufScanDirs.Contains(name))
                    continue;
                CollectGgufFilesBounded(sub, depth + 1, acc);
            }
        }
        catch { }
    }

    internal IReadOnlyList<OllamaModelDescriptor> ScanStandaloneGgufDirectories(long gpuTotalVramMb)
    {
        var results = new List<OllamaModelDescriptor>();
        var allFiles = new List<string>();
        foreach (string root in ResolveStandaloneGgufRoots())
            CollectGgufFilesBounded(root, 0, allFiles);

        if (allFiles.Count == 0) return results;

        // Group multi-shard GGUF files by (directory, stem without -00001-of-0000N suffix)
        var groups = new Dictionary<string, List<string>>(StringComparer.OrdinalIgnoreCase);
        foreach (string file in allFiles)
        {
            try
            {
                var fi = new FileInfo(file);
                if (!fi.Exists || fi.Length <= 0) continue;
                string nameLower = fi.Name.ToLowerInvariant();
                if (nameLower.Contains("mmproj") || nameLower.Contains("lora-f16") || nameLower.Contains("adapter-lora") || nameLower.StartsWith("lora-"))
                    continue;
                string dir = fi.DirectoryName ?? "";
                string stem = Path.GetFileNameWithoutExtension(fi.Name);
                string baseStem = ShardSuffixRegex.Replace(stem, "");
                if (string.IsNullOrWhiteSpace(baseStem)) baseStem = stem;
                string key = dir + "|" + baseStem;
                if (!groups.TryGetValue(key, out var list))
                {
                    list = new List<string>();
                    groups[key] = list;
                }
                list.Add(fi.FullName);
            }
            catch { }
        }

        foreach (var kv in groups)
        {
            var shards = kv.Value.OrderBy(p => p, StringComparer.OrdinalIgnoreCase).ToList();
            if (shards.Count == 0) continue;

            string first = shards[0];
            string stem = Path.GetFileNameWithoutExtension(first);
            string baseStem = ShardSuffixRegex.Replace(stem, "");
            if (string.IsNullOrWhiteSpace(baseStem)) baseStem = stem;
            string tag = "gguf/" + baseStem.Replace('\\', '/').Trim('/');
            if (IsInvalidModelTag(tag)) continue;

            long totalBytes = 0;
            var digestSeed = new System.Text.StringBuilder();
            foreach (string s in shards)
            {
                long len = 0;
                try { len = new FileInfo(s).Length; } catch { }
                totalBytes += len;
                digestSeed.Append(s.ToLowerInvariant()).Append(':').Append(len).Append(';');
            }

            string digest;
            using (var sha = System.Security.Cryptography.SHA256.Create())
            {
                byte[] hash = sha.ComputeHash(System.Text.Encoding.UTF8.GetBytes(digestSeed.ToString()));
                digest = "sha256:" + Convert.ToHexString(hash).ToLowerInvariant();
            }

            GgufHeaderInfo? gguf = null;
            string? ggufError = null;
            try
            {
                gguf = OllamaModelClassifier.ReadGgufHeader(first);
            }
            catch (Exception ex)
            {
                ggufError = $"GGUF parse error: {ex.Message}";
            }

            var caps = OllamaModelClassifier.ClassifyModel(tag, gguf, true);
            if (ggufError != null)
                caps = caps with { FallbackReason = ggufError };

            string family = !string.IsNullOrWhiteSpace(gguf?.Architecture) ? gguf!.Architecture : "gguf";
            string quant = !string.IsNullOrWhiteSpace(gguf?.Quantization) ? gguf!.Quantization : "GGUF";
            double paramB = OllamaModelClassifier.ParseParamBillionsFromTag(tag, totalBytes, quant);
            string paramSize = paramB > 0 ? $"{paramB:0.#}B" : "unknown";
            int nativeCtx = gguf?.ContextLength ?? 32768;

            var autoSlot = StrataPlanClient.BuildPreviewSlotConfig(
                totalBytes, gguf, gpuTotalVramMb,
                mode: SlotAllocationMode.Auto,
                manualCount: 4,
                kvCacheType: "auto");

            results.Add(new OllamaModelDescriptor(
                Tag: tag,
                Digest: digest,
                Family: family,
                ParamSize: paramSize,
                Quant: quant,
                SizeBytes: totalBytes,
                NativeContextLength: nativeCtx,
                ShardPaths: shards.ToArray(),
                ShardDigests: new[] { digest },
                Capabilities: caps,
                Gguf: gguf,
                AutoSlotPreview: autoSlot));
        }

        return results;
    }

    public static string NormalizeTagFromRelativeManifestPath(string relPath)
    {
        if (string.IsNullOrWhiteSpace(relPath)) return "";
        string normalized = relPath.Trim().Replace('\\', '/').Trim('/');
        var parts = normalized.Split('/', StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length < 2) return "";

        string tag = parts[^1].Trim();
        if (string.IsNullOrWhiteSpace(tag)) return "";

        bool isDefaultRegistry = parts[0].Equals("registry.ollama.ai", StringComparison.OrdinalIgnoreCase)
            || parts[0].Equals("ollama.com", StringComparison.OrdinalIgnoreCase);

        // registry.ollama.ai/library/<model>/<tag> or ollama.com/library/<model>/<tag> -> <model>:<tag>
        if (parts.Length >= 4
            && isDefaultRegistry
            && parts[1].Equals("library", StringComparison.OrdinalIgnoreCase))
        {
            string model = string.Join("/", parts[2..^1]);
            return $"{model}:{tag}";
        }

        // registry.ollama.ai/<ns>/<model>/<tag> or ollama.com/<ns>/<model>/<tag> -> <ns>/<model>:<tag>
        if (parts.Length >= 4 && isDefaultRegistry)
        {
            string model = string.Join("/", parts[1..^1]);
            return $"{model}:{tag}";
        }

        // hf.co/<ns>/<repo>/<tag> -> hf.co/<ns>/<repo>:<tag> (and any custom registry layout)
        string name = string.Join("/", parts[..^1]);
        return $"{name}:{tag}";
    }

    /// <summary>
    /// Pulls an Ollama model tag non-disruptively using an ephemeral CPU-only daemon on 127.0.0.1:11440
    /// (CUDA_VISIBLE_DEVICES="", OLLAMA_KEEP_ALIVE=0) and streams native HTTP POST /api/pull NDJSON
    /// so live :11434 inference and :11439 eval are untouched and stdout/stderr pipes never deadlock.
    /// </summary>
    public bool TryStartPullModel(string rawTag, out string error)
    {
        error = "";
        string tag = (rawTag ?? "").Trim();
        if (string.IsNullOrWhiteSpace(tag) || tag.Length > 120 || tag.Any(ch => char.IsWhiteSpace(ch) || ch == ';' || ch == '&' || ch == '|'))
        {
            error = "Invalid Ollama model tag.";
            return false;
        }

        // Upfront ollama.exe check when not targeting an injected test HTTP server
        string? ollamaExe = null;
        if (string.IsNullOrWhiteSpace(PullApiBaseUrlOverride))
        {
            ollamaExe = OllamaExeResolverOverride != null
                ? OllamaExeResolverOverride()
                : ResolveValidatedOllamaExe();
            if (string.IsNullOrWhiteSpace(ollamaExe))
            {
                error = "Ollama executable (ollama.exe) not found on PATH or standard install location. Install Ollama on the GPU Server PC to pull models.";
                UpdatePullStatus(false, tag, "Ollama not installed.", false, error, 0, 0, 0, 0, "error");
                return false;
            }
        }

        CancellationTokenSource cts;
        lock (_pullLock)
        {
            if (_pullState.InProgress)
            {
                error = $"Already pulling '{_pullState.Tag}'.";
                return false;
            }
            _daemonLogRing.Clear();
            _pullCts?.Dispose();
            cts = new CancellationTokenSource();
            _pullCts = cts;
            _pullState = new ModelPullState(true, tag, $"Starting isolated pull for {tag}...", null, null, DateTimeOffset.UtcNow, 0, 0, 0, 0, "starting");
        }

        _ = Task.Run(() => RunIsolatedPullAsync(tag, ollamaExe, cts.Token));
        return true;
    }

    internal async Task RunIsolatedPullAsync(string tag, string? ollamaExe, CancellationToken ct)
    {
        Process? daemon = null;
        try
        {
            string baseUrl;
            if (!string.IsNullOrWhiteSpace(PullApiBaseUrlOverride))
            {
                baseUrl = PullApiBaseUrlOverride!.TrimEnd('/');
            }
            else
            {
                string modelsDir = _configStore.ResolveDefaultOllamaModelsDir(_configStore.Load());
                string hostAddr = $"127.0.0.1:{PullDaemonPort}";
                baseUrl = $"http://{hostAddr}";

                var daemonPsi = new ProcessStartInfo
                {
                    FileName = ollamaExe!,
                    Arguments = "serve",
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true
                };
                daemonPsi.Environment["OLLAMA_HOST"] = hostAddr;
                daemonPsi.Environment["OLLAMA_MODELS"] = modelsDir;
                daemonPsi.Environment["OLLAMA_KEEP_ALIVE"] = "0";
                daemonPsi.Environment["CUDA_VISIBLE_DEVICES"] = "";

                daemon = Process.Start(daemonPsi)
                    ?? throw new InvalidOperationException("Failed to launch ephemeral Ollama pull daemon.");

                // Critical Bug 3 fix: asynchronously drain BOTH stdout and stderr into bounded ring buffer
                // so Windows 64 KB pipe buffers NEVER deadlock during long pulls.
                AttachDaemonPipeDrain(daemon);

                using var probeHttp = new HttpClient { Timeout = TimeSpan.FromSeconds(2) };
                bool ready = false;
                for (int i = 0; i < 40; i++)
                {
                    ct.ThrowIfCancellationRequested();
                    if (daemon.HasExited)
                    {
                        string tail = string.Join(" | ", GetRecentDaemonLogs().TakeLast(3));
                        throw new InvalidOperationException(
                            $"Ephemeral Ollama daemon exited prematurely (exit {daemon.ExitCode}). {tail}".Trim());
                    }
                    try
                    {
                        using var r = await probeHttp.GetAsync($"{baseUrl}/api/version", ct);
                        if (r.IsSuccessStatusCode) { ready = true; break; }
                    }
                    catch (OperationCanceledException) when (ct.IsCancellationRequested) { throw; }
                    catch { }
                    await Task.Delay(250, ct);
                }

                if (!ready)
                {
                    string tail = string.Join(" | ", GetRecentDaemonLogs().TakeLast(3));
                    throw new InvalidOperationException(
                        $"Ephemeral Ollama pull daemon failed to start on {hostAddr}. {tail}".Trim());
                }
            }

            await StreamHttpPullNdjsonAsync(baseUrl, tag, ct);
        }
        catch (OperationCanceledException)
        {
            UpdatePullStatus(false, tag, "Pull cancelled.", false, "Cancelled by user.", 0, 0, 0, 0, "cancelled");
        }
        catch (Exception ex)
        {
            UpdatePullStatus(false, tag, "Pull failed.", false, ex.Message, 0, 0, 0, 0, "error");
        }
        finally
        {
            if (daemon != null)
            {
                try { if (!daemon.HasExited) daemon.Kill(entireProcessTree: true); } catch { }
                try { daemon.Dispose(); } catch { }
            }
            lock (_pullLock)
            {
                _pullCts?.Dispose();
                _pullCts = null;
            }
        }
    }

    internal void AttachDaemonPipeDrain(Process daemon)
    {
        daemon.OutputDataReceived += (_, e) =>
        {
            if (!string.IsNullOrEmpty(e.Data)) AppendDaemonLog(e.Data);
        };
        daemon.ErrorDataReceived += (_, e) =>
        {
            if (!string.IsNullOrEmpty(e.Data)) AppendDaemonLog(e.Data);
        };
        daemon.BeginOutputReadLine();
        daemon.BeginErrorReadLine();
    }

    private void AppendDaemonLog(string line)
    {
        lock (_pullLock)
        {
            _daemonLogRing.Enqueue(line.Trim());
            while (_daemonLogRing.Count > DaemonLogRingCapacity)
                _daemonLogRing.Dequeue();
        }
    }

    internal async Task StreamHttpPullNdjsonAsync(string baseUrl, string tag, CancellationToken ct)
    {
        UpdatePullStatus(true, tag, $"Connecting to pull {tag}...", null, null, 0, 0, 0, 0, "manifest");

        using var pullHttp = new HttpClient { Timeout = Timeout.InfiniteTimeSpan };
        string payload = JsonSerializer.Serialize(new { name = tag, stream = true });
        using var req = new HttpRequestMessage(HttpMethod.Post, $"{baseUrl.TrimEnd('/')}/api/pull")
        {
            Content = new StringContent(payload, System.Text.Encoding.UTF8, "application/json")
        };

        using var resp = await pullHttp.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct);
        if (!resp.IsSuccessStatusCode)
        {
            string errBody = await resp.Content.ReadAsStringAsync(ct);
            throw new InvalidOperationException($"Ollama /api/pull returned HTTP {(int)resp.StatusCode}: {errBody}");
        }

        await using var stream = await resp.Content.ReadAsStreamAsync(ct);
        using var reader = new StreamReader(stream, System.Text.Encoding.UTF8);

        long lastCompleted = 0;
        long maxTotal = 0;
        long currentCompleted = 0;
        double speedMbps = 0.0;
        var lastSpeedSampleUtc = DateTimeOffset.UtcNow;
        bool sawSuccess = false;
        string lastStatus = $"Pulling {tag}...";

        while (!ct.IsCancellationRequested)
        {
            string? line = await reader.ReadLineAsync();
            if (line == null) break;
            if (string.IsNullOrWhiteSpace(line)) continue;

            using var doc = JsonDocument.Parse(line);
            var root = doc.RootElement;

            if (root.TryGetProperty("error", out var errEl) && errEl.ValueKind == JsonValueKind.String)
            {
                string errMsg = errEl.GetString() ?? "Unknown pull error";
                throw new InvalidOperationException(errMsg);
            }

            string status = root.TryGetProperty("status", out var stEl) && stEl.ValueKind == JsonValueKind.String
                ? (stEl.GetString() ?? "").Trim()
                : lastStatus;
            lastStatus = status;

            long completed = root.TryGetProperty("completed", out var compEl) && compEl.TryGetInt64(out long cVal) ? cVal : -1;
            long total = root.TryGetProperty("total", out var totEl) && totEl.TryGetInt64(out long tVal) ? tVal : -1;

            if (total > 0) maxTotal = total;
            if (completed >= 0)
            {
                var now = DateTimeOffset.UtcNow;
                double elapsedSec = (now - lastSpeedSampleUtc).TotalSeconds;
                if (completed >= lastCompleted && elapsedSec >= 0.15)
                {
                    double instMbps = ((completed - lastCompleted) / (1024.0 * 1024.0)) / elapsedSec;
                    speedMbps = speedMbps > 0 ? Math.Round(speedMbps * 0.6 + instMbps * 0.4, 2) : Math.Round(instMbps, 2);
                    lastCompleted = completed;
                    lastSpeedSampleUtc = now;
                }
                else if (completed < lastCompleted)
                {
                    // Switched to next layer digest
                    lastCompleted = completed;
                    lastSpeedSampleUtc = now;
                }
                currentCompleted = completed;
            }

            double pct = maxTotal > 0 ? Math.Clamp(Math.Round((currentCompleted * 100.0) / maxTotal, 1), 0.0, 100.0) : 0.0;
            string phase = ClassifyPullPhase(status);
            if (string.Equals(status, "success", StringComparison.OrdinalIgnoreCase))
            {
                sawSuccess = true;
                pct = 100.0;
                if (maxTotal > 0) currentCompleted = maxTotal;
            }

            UpdatePullStatus(
                inProgress: !sawSuccess,
                tag: tag,
                statusText: sawSuccess ? $"Pulled {tag} successfully." : status,
                succeeded: sawSuccess ? true : null,
                error: null,
                completedBytes: currentCompleted,
                totalBytes: maxTotal,
                progressPct: pct,
                speedMbps: speedMbps,
                phase: phase);
        }

        ct.ThrowIfCancellationRequested();

        if (!sawSuccess)
        {
            UpdatePullStatus(false, tag, $"Pulled {tag} successfully.", true, null,
                currentCompleted, maxTotal, maxTotal > 0 ? 100.0 : 0.0, speedMbps, "success");
        }
    }

    internal static string ClassifyPullPhase(string status)
    {
        string lower = (status ?? "").Trim().ToLowerInvariant();
        if (lower.Contains("manifest")) return "manifest";
        if (lower.Contains("pulling")) return "downloading";
        if (lower.Contains("verifying")) return "verifying";
        if (lower.Contains("writing")) return "writing";
        if (lower.Contains("removing")) return "cleanup";
        if (lower == "success") return "success";
        return "pulling";
    }

    private void UpdatePullStatus(
        bool inProgress,
        string tag,
        string statusText,
        bool? succeeded,
        string? error,
        long completedBytes = 0,
        long totalBytes = 0,
        double progressPct = 0.0,
        double speedMbps = 0.0,
        string phase = "")
    {
        lock (_pullLock)
        {
            _pullState = new ModelPullState(
                inProgress,
                tag,
                statusText,
                succeeded,
                error,
                DateTimeOffset.UtcNow,
                completedBytes,
                totalBytes,
                progressPct,
                speedMbps,
                phase);
        }
    }

    public static string? ResolveValidatedOllamaExe()
    {
        string? envOverride = Environment.GetEnvironmentVariable("OFLO_OLLAMA_EXE");
        if (!string.IsNullOrWhiteSpace(envOverride) && File.Exists(envOverride.Trim()))
            return envOverride.Trim();

        string localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        string standard = Path.Combine(localAppData, "Programs", "Ollama", "ollama.exe");
        if (File.Exists(standard))
            return standard;

        string progFiles = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "Ollama", "ollama.exe");
        if (File.Exists(progFiles))
            return progFiles;

        string? pathEnv = Environment.GetEnvironmentVariable("PATH");
        if (!string.IsNullOrWhiteSpace(pathEnv))
        {
            foreach (string dir in pathEnv.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
            {
                try
                {
                    string candidate = Path.Combine(dir.Trim().Trim('"'), "ollama.exe");
                    if (File.Exists(candidate))
                        return candidate;
                }
                catch { }
            }
        }

        return null;
    }

    public bool DeleteModel(string rawTag, out string message, string? modelsDirOverride = null)
    {
        message = "";
        string tag = (rawTag ?? "").Trim();
        if (string.IsNullOrWhiteSpace(tag))
        {
            message = "Model tag is required.";
            return false;
        }
        var cfg = _configStore.Load();
        if (string.Equals(cfg.ActiveModel.Tag?.Trim(), tag, StringComparison.OrdinalIgnoreCase))
        {
            message = $"Cannot delete active model '{tag}'; switch to another model first.";
            return false;
        }

        string modelsRoot = !string.IsNullOrWhiteSpace(modelsDirOverride)
            ? modelsDirOverride
            : _configStore.ResolveDefaultOllamaModelsDir(cfg);
        string manifestsRoot = Path.Combine(modelsRoot, "manifests");
        string manifestsV2Root = Path.Combine(modelsRoot, "manifests-v2");
        string blobsRoot = Path.Combine(modelsRoot, "blobs");

        var deletedManifests = new List<string>();
        var candidateBlobs = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        static IEnumerable<string> ExtractShaDigests(string manifestText)
        {
            var outList = new List<string>();
            try
            {
                using var doc = JsonDocument.Parse(manifestText);
                if (doc.RootElement.TryGetProperty("config", out var cfgEl)
                    && cfgEl.TryGetProperty("digest", out var cd))
                {
                    string d = (cd.GetString() ?? "").Trim();
                    if (d.StartsWith("sha256:", StringComparison.OrdinalIgnoreCase)) outList.Add(d);
                }
                if (doc.RootElement.TryGetProperty("layers", out var layers) && layers.ValueKind == JsonValueKind.Array)
                {
                    foreach (var l in layers.EnumerateArray())
                    {
                        if (l.TryGetProperty("digest", out var ld))
                        {
                            string d = (ld.GetString() ?? "").Trim();
                            if (d.StartsWith("sha256:", StringComparison.OrdinalIgnoreCase)) outList.Add(d);
                        }
                    }
                }
            }
            catch { }
            return outList;
        }

        foreach (string rootDir in new[] { manifestsRoot, manifestsV2Root })
        {
            if (!Directory.Exists(rootDir)) continue;
            foreach (string manifestPath in Directory.EnumerateFiles(rootDir, "*", SearchOption.AllDirectories))
            {
                try
                {
                    var desc = ParseManifestFile(rootDir, blobsRoot, manifestPath, 0);
                    if (desc != null && desc.Tag.Equals(tag, StringComparison.OrdinalIgnoreCase))
                    {
                        string raw = File.ReadAllText(manifestPath, System.Text.Encoding.UTF8);
                        foreach (string d in ExtractShaDigests(raw)) candidateBlobs.Add(d);
                        File.Delete(manifestPath);
                        deletedManifests.Add(manifestPath);
                    }
                }
                catch { }
            }
        }

        if (deletedManifests.Count == 0)
        {
            message = $"Model '{tag}' not found in local Ollama store.";
            return false;
        }

        // Collect all still-referenced digests across remaining manifests before removing blobs.
        var stillReferenced = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (string rootDir in new[] { manifestsRoot, manifestsV2Root })
        {
            if (!Directory.Exists(rootDir)) continue;
            foreach (string manifestPath in Directory.EnumerateFiles(rootDir, "*", SearchOption.AllDirectories))
            {
                try
                {
                    string raw = File.ReadAllText(manifestPath, System.Text.Encoding.UTF8);
                    foreach (string d in ExtractShaDigests(raw)) stillReferenced.Add(d);
                }
                catch { }
            }
        }

        long freedBytes = 0;
        int deletedBlobs = 0;
        foreach (string dig in candidateBlobs)
        {
            if (stillReferenced.Contains(dig)) continue;
            string hex = dig["sha256:".Length..].Trim();
            string blobPath = Path.Combine(blobsRoot, $"sha256-{hex}");
            try
            {
                if (File.Exists(blobPath))
                {
                    freedBytes += new FileInfo(blobPath).Length;
                    File.Delete(blobPath);
                    deletedBlobs++;
                }
            }
            catch { }
        }

        // Refresh persistent cache immediately so deleted model vanishes from /oflo/models
        try
        {
            var remaining = ScanInstalledModels(0, modelsDirOverride, forceRefresh: false).ToList();
            SaveCatalogCache(remaining);
        }
        catch { }

        double freedGb = freedBytes / (1024.0 * 1024.0 * 1024.0);
        message = $"Deleted '{tag}' ({deletedBlobs} blob(s), freed {freedGb:0.00} GB).";
        return true;
    }

    public static string ResolveOllamaExe()
        => ResolveValidatedOllamaExe() ?? "ollama";

    private static long _cachedLocalGpuTotalVramMb;

    public static long ProbeLocalGpuTotalVramMb()
    {
        long cached = Volatile.Read(ref _cachedLocalGpuTotalVramMb);
        if (cached > 0) return cached;
        try
        {
            var nvml = LanStatsServer.QueryNvidiaSmi();
            if (nvml.Available && nvml.VramTotalMb > 0)
            {
                Volatile.Write(ref _cachedLocalGpuTotalVramMb, nvml.VramTotalMb);
                return nvml.VramTotalMb;
            }
        }
        catch { }
        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = "nvidia-smi",
                Arguments = "--query-gpu=memory.total --format=csv,noheader,nounits",
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            };
            using var p = Process.Start(psi);
            if (p == null) return 0;
            string outStr = p.StandardOutput.ReadToEnd();
            p.WaitForExit(2000);
            string first = outStr.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries).FirstOrDefault()?.Trim() ?? "";
            if (double.TryParse(first, System.Globalization.NumberStyles.Float,
                    System.Globalization.CultureInfo.InvariantCulture, out double mb) && mb > 0)
            {
                long rounded = (long)Math.Round(mb);
                Volatile.Write(ref _cachedLocalGpuTotalVramMb, rounded);
                return rounded;
            }
        }
        catch { }
        return 0;
    }
}
