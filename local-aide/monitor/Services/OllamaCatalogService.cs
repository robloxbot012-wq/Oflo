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
    public const string SourceOllama = "Ollama";
    public const string SourceHuggingFace = "HuggingFace";
    public const string SourceLocalGguf = "Local GGUF";
    public const long DefaultMinStandaloneGgufBytes = 16L * 1024L * 1024L; // 16 MiB

    private const uint GgufMagic = 0x46554747; // "GGUF" little-endian
    private const uint GgufTypeUint8 = 0;
    private const uint GgufTypeInt8 = 1;
    private const uint GgufTypeUint16 = 2;
    private const uint GgufTypeInt16 = 3;
    private const uint GgufTypeUint32 = 4;
    private const uint GgufTypeInt32 = 5;
    private const uint GgufTypeFloat32 = 6;
    private const uint GgufTypeBool = 7;
    private const uint GgufTypeString = 8;
    private const uint GgufTypeArray = 9;
    private const uint GgufTypeUint64 = 10;
    private const uint GgufTypeInt64 = 11;
    private const uint GgufTypeFloat64 = 12;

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
    /// Legacy test override for standalone GGUF model directory roots (kept for v2.1 dummy-stub tests).
    /// </summary>
    internal string[]? StandaloneGgufRootsOverride { get; set; }

    /// <summary>
    /// Optional environment variable resolver override for hermetic multi-root unit tests.
    /// </summary>
    internal Func<string, string?>? EnvVarOverride { get; set; }

    /// <summary>
    /// Optional fixed-drive root list override for hermetic multi-drive unit tests.
    /// </summary>
    internal Func<string[]>? FixedDriveRootsOverride { get; set; }

    /// <summary>
    /// Optional explicit Ollama model store roots override for hermetic tests.
    /// </summary>
    internal string[]? OllamaModelRootsOverride { get; set; }

    /// <summary>
    /// Optional additional custom GGUF directories override for tests.
    /// </summary>
    internal string[]? CustomGgufRootsOverride { get; set; }

    /// <summary>
    /// Optional override for the minimum standalone GGUF file size threshold (defaults to 16 MiB).
    /// </summary>
    internal long? MinStandaloneGgufBytesOverride { get; set; }

    /// <summary>
    /// Optional override for requiring the 4-byte GGUF magic header on standalone files (defaults to true).
    /// </summary>
    internal bool? RequireGgufMagicOverride { get; set; }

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

    internal IReadOnlyList<string> ResolveOllamaModelRoots(OfloConfig cfg, string? modelsDirOverride = null)
    {
        if (!string.IsNullOrWhiteSpace(modelsDirOverride))
            return new[] { modelsDirOverride.Trim() };

        if (OllamaModelRootsOverride != null)
        {
            var list = new List<string>();
            var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (string raw in OllamaModelRootsOverride)
            {
                if (string.IsNullOrWhiteSpace(raw)) continue;
                try
                {
                    string full = Path.GetFullPath(raw.Trim());
                    if (Directory.Exists(full) && seen.Add(EnvironmentDiscoveryService.NormalizeDirKey(full)))
                        list.Add(full);
                }
                catch { }
            }
            return list;
        }

        return EnvironmentDiscoveryService.DiscoverOllamaModelRoots(cfg, EnvVarOverride, FixedDriveRootsOverride);
    }

    public IReadOnlyList<OllamaModelDescriptor> ScanInstalledModels(
        long gpuTotalVramMb = 0,
        string? modelsDirOverride = null,
        bool forceRefresh = false)
    {
        var cfg = _configStore.Load();

        if (gpuTotalVramMb <= 0)
            gpuTotalVramMb = GpuTotalVramMbProbeOverride?.Invoke() ?? ProbeLocalGpuTotalVramMb();

        // Union-dedupe case-insensitively across:
        // (a) Disk Ollama manifests across ALL discovered Ollama roots (manifests/** & manifests-v2/**)
        // (b) Hugging Face Hub snapshots + LM Studio / Jan / GPT4All / Downloads / cluster cache / fixed-drive GGUFs
        // (c) Live Ollama HTTP API (/api/tags + /api/show for missing tags)
        // (d) Persistent catalog cache (and optional `ollama list` CLI fallback on forceRefresh)
        var byTag = new Dictionary<string, OllamaModelDescriptor>(StringComparer.OrdinalIgnoreCase);
        bool diskFoundAny = false;

        var ollamaRoots = ResolveOllamaModelRoots(cfg, modelsDirOverride);
        var allBlobsRoots = ollamaRoots
            .Select(r => Path.Combine(r, "blobs"))
            .Where(Directory.Exists)
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .ToList();

        foreach (string modelsRoot in ollamaRoots)
        {
            string manifestsRoot = Path.Combine(modelsRoot, "manifests");
            string manifestsV2Root = Path.Combine(modelsRoot, "manifests-v2");
            string blobsRoot = Path.Combine(modelsRoot, "blobs");

            foreach (string rootDir in new[] { manifestsRoot, manifestsV2Root })
            {
                if (!Directory.Exists(rootDir)) continue;
                var visitedManifestDirs = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                foreach (string manifestPath in EnumerateManifestFilesSafe(rootDir, visitedManifestDirs))
                {
                    try
                    {
                        var desc = ParseManifestFileInternal(rootDir, blobsRoot, manifestPath, gpuTotalVramMb, allBlobsRoots);
                        if (desc != null && !string.IsNullOrWhiteSpace(desc.Tag) && !IsInvalidModelTag(desc.Tag))
                        {
                            if (byTag.TryGetValue(desc.Tag, out var existing))
                                byTag[desc.Tag] = PreferBetterOllamaDiskDescriptor(existing, desc, gpuTotalVramMb);
                            else
                                byTag[desc.Tag] = desc;
                            diskFoundAny = true;
                        }
                    }
                    catch { }
                }
            }
        }

        // In isolated unit tests passing modelsDirOverride without explicit API/cache/list overrides,
        // skip probing the developer machine's live :11434 daemon or global cache.
        bool allowExternalSources = string.IsNullOrWhiteSpace(modelsDirOverride)
            || !string.IsNullOrWhiteSpace(TagsApiBaseUrlOverride)
            || !string.IsNullOrWhiteSpace(CatalogCachePathOverride)
            || OllamaListRunnerOverride != null;

        bool hasIsolatedStandaloneOverrides = StandaloneGgufRootsOverride != null
            || CustomGgufRootsOverride != null
            || EnvVarOverride != null
            || FixedDriveRootsOverride != null;

        // Avoid leaking developer-machine HF/Downloads GGUFs into unit tests that only pass modelsDirOverride
        bool scanStandaloneGgufs = string.IsNullOrWhiteSpace(modelsDirOverride) || hasIsolatedStandaloneOverrides;

        if (scanStandaloneGgufs)
        {
            foreach (var standalone in ScanStandaloneGgufDirectories(gpuTotalVramMb, cfg))
            {
                if (string.IsNullOrWhiteSpace(standalone.Tag)) continue;
                if (!byTag.ContainsKey(standalone.Tag))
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
                if (TryFindMatchingTagKey(byTag, live.Tag, out string matchedKey))
                {
                    byTag[matchedKey] = MergeDescriptor(byTag[matchedKey], live, gpuTotalVramMb);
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
                // Fallback (c1): persistent catalog cache so Ollama models survive switching :11434 to oflo-engine/llama-server.
                // Never resurrect deleted standalone gguf/* models whose shard files no longer exist on disk.
                var cached = LoadCatalogCache();
                foreach (var c in cached)
                {
                    if (string.IsNullOrWhiteSpace(c.Tag)) continue;
                    if (c.Tag.StartsWith("gguf/", StringComparison.OrdinalIgnoreCase))
                    {
                        bool anyShardExists = c.ShardPaths != null && c.ShardPaths.Length > 0 && c.ShardPaths.All(File.Exists);
                        if (!anyShardExists) continue;
                    }
                    if (!TryFindMatchingTagKey(byTag, c.Tag, out _))
                    {
                        var preserved = EnsureCachedFallbackReason(c, gpuTotalVramMb);
                        byTag[c.Tag] = preserved;
                    }
                }

                // Fallback (c2): on explicit forceRefresh, optionally run `ollama list` (strict 3s timeout)
                bool cliAdded = false;
                if (forceRefresh)
                {
                    var cliModels = TryFetchOllamaListCli(gpuTotalVramMb);
                    foreach (var cli in cliModels)
                    {
                        if (string.IsNullOrWhiteSpace(cli.Tag)) continue;
                        if (!TryFindMatchingTagKey(byTag, cli.Tag, out _))
                        {
                            byTag[cli.Tag] = cli;
                            cliAdded = true;
                        }
                    }
                }

                if (cliAdded || (diskFoundAny && (forceRefresh || !File.Exists(CatalogCachePath))))
                {
                    SaveCatalogCache(byTag.Values.ToList());
                }
            }
        }

        return byTag.Values
            .OrderByDescending(m => m.Tag.Equals(cfg.ActiveModel.Tag, StringComparison.OrdinalIgnoreCase))
            .ThenBy(m => m.Tag, StringComparer.OrdinalIgnoreCase)
            .ToList();
    }

    private static bool TryFindMatchingTagKey(
        IReadOnlyDictionary<string, OllamaModelDescriptor> byTag,
        string tag,
        out string matchedKey)
    {
        if (byTag.ContainsKey(tag))
        {
            matchedKey = tag;
            return true;
        }
        if (!tag.Contains(':', StringComparison.Ordinal))
        {
            string withLatest = tag + ":latest";
            if (byTag.ContainsKey(withLatest))
            {
                matchedKey = withLatest;
                return true;
            }
        }
        else if (tag.EndsWith(":latest", StringComparison.OrdinalIgnoreCase))
        {
            string withoutLatest = tag[..^":latest".Length];
            if (!string.IsNullOrWhiteSpace(withoutLatest) && byTag.ContainsKey(withoutLatest))
            {
                matchedKey = withoutLatest;
                return true;
            }
        }
        matchedKey = "";
        return false;
    }

    private static OllamaModelDescriptor PreferBetterOllamaDiskDescriptor(
        OllamaModelDescriptor existing,
        OllamaModelDescriptor candidate,
        long gpuTotalVramMb)
    {
        bool existingUsable = existing.Gguf != null && existing.ShardPaths.Length > 0 && File.Exists(existing.ShardPaths[0]);
        bool candidateUsable = candidate.Gguf != null && candidate.ShardPaths.Length > 0 && File.Exists(candidate.ShardPaths[0]);
        if (candidateUsable && !existingUsable) return candidate;
        if (existingUsable && !candidateUsable) return existing;
        if (candidate.SizeBytes > existing.SizeBytes && existing.SizeBytes <= 0) return candidate;
        return MergeDescriptor(existing, candidate, gpuTotalVramMb);
    }

    private static IEnumerable<string> EnumerateManifestFilesSafe(string rootDir, HashSet<string> visitedDirs)
    {
        var results = new List<string>();
        void Walk(string dir, int depth)
        {
            if (depth > 8) return;
            string key = EnvironmentDiscoveryService.NormalizeDirKey(dir);
            if (!visitedDirs.Add(key)) return;
            try
            {
                foreach (string file in Directory.EnumerateFiles(dir, "*", SearchOption.TopDirectoryOnly))
                {
                    string name = Path.GetFileName(file);
                    if (string.IsNullOrWhiteSpace(name)) continue;
                    string lower = name.ToLowerInvariant();
                    if (lower == ".ds_store"
                        || lower.EndsWith(".tmp", StringComparison.Ordinal)
                        || lower.EndsWith(".part", StringComparison.Ordinal)
                        || lower.EndsWith(".incomplete", StringComparison.Ordinal)
                        || lower.EndsWith(".bak", StringComparison.Ordinal)
                        || lower.EndsWith(".download", StringComparison.Ordinal))
                        continue;
                    results.Add(file);
                }
                foreach (string sub in Directory.EnumerateDirectories(dir))
                {
                    string subName = Path.GetFileName(sub);
                    if (string.IsNullOrWhiteSpace(subName) || subName.StartsWith(".", StringComparison.Ordinal))
                        continue;
                    Walk(sub, depth + 1);
                }
            }
            catch { }
        }
        Walk(rootDir, 0);
        return results;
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
                gguf = ReadGgufHeaderSafe(shardPaths[0], entry.SizeBytes, SourceOllama, entry.Tag);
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
        string quant = FirstNonEmpty(show?.Quant, entry.Quant, gguf?.Quantization, ExtractQuantFromName(entry.Tag), "GGUF");
        string? sizeLabel = ResolveSizeLabel(gguf);
        double paramB = EstimateParamBillionsAccurate(entry.SizeBytes, quant, sizeLabel, entry.Tag);
        string paramSize = FirstNonEmpty(show?.ParamSize, entry.ParamSize, sizeLabel, paramB > 0 ? $"{paramB:0.#}B" : "unknown");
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
        => ParseManifestFileInternal(manifestsRoot, blobsRoot, manifestPath, gpuTotalVramMb, extraBlobsRoots: null);

    private static OllamaModelDescriptor? ParseManifestFileInternal(
        string manifestsRoot,
        string blobsRoot,
        string manifestPath,
        long gpuTotalVramMb,
        IReadOnlyList<string>? extraBlobsRoots)
    {
        string rel = Path.GetRelativePath(manifestsRoot, manifestPath).Replace('\\', '/');
        string tag = NormalizeTagFromRelativeManifestPath(rel);
        if (string.IsNullOrWhiteSpace(tag)) return null;

        string rawJson = ReadTextSharedSafe(manifestPath);
        if (string.IsNullOrWhiteSpace(rawJson)) return null;

        using var doc = JsonDocument.Parse(rawJson);
        var root = doc.RootElement;
        if (!root.TryGetProperty("layers", out var layers) || layers.ValueKind != JsonValueKind.Array)
            return null;

        string ResolveBlobPath(string digest)
        {
            string clean = digest.Trim();
            string blobName = clean.Contains(':', StringComparison.Ordinal)
                ? clean.Replace(':', '-')
                : $"sha256-{clean}";
            string primary = Path.Combine(blobsRoot, blobName);
            if (File.Exists(primary)) return primary;
            if (extraBlobsRoots != null)
            {
                foreach (string altRoot in extraBlobsRoots)
                {
                    if (string.Equals(altRoot, blobsRoot, StringComparison.OrdinalIgnoreCase)) continue;
                    string alt = Path.Combine(altRoot, blobName);
                    if (File.Exists(alt)) return alt;
                }
            }
            return primary;
        }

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
            string blobPath = ResolveBlobPath(digest);
            shardDigests.Add(digest);
            shardPaths.Add(blobPath);

            var (_, blobLen, blobExists) = ResolveFileTargetAndLength(blobPath);
            if (blobExists)
            {
                totalBytes += blobLen;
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
                string blobPath = ResolveBlobPath(digest);
                shardDigests.Add(digest);
                shardPaths.Add(blobPath);
                var (_, blobLen, blobExists) = ResolveFileTargetAndLength(blobPath);
                if (blobExists)
                    totalBytes += blobLen;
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
                string cfgBlobPath = ResolveBlobPath(cDig);
                if (File.Exists(cfgBlobPath))
                {
                    try
                    {
                        string cfgRaw = ReadTextSharedSafe(cfgBlobPath);
                        if (!string.IsNullOrWhiteSpace(cfgRaw))
                        {
                            using var cDoc = JsonDocument.Parse(cfgRaw);
                            var cRoot = cDoc.RootElement;
                            if (cRoot.TryGetProperty("model_family", out var mf)) cfgFamily = mf.GetString() ?? "";
                            if (cRoot.TryGetProperty("model_type", out var mp)) cfgParamSize = mp.GetString() ?? "";
                            if (cRoot.TryGetProperty("file_type", out var mq)) cfgQuant = mq.GetString() ?? "";
                        }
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
                gguf = ReadGgufHeaderSafe(shardPaths[0], totalBytes, SourceOllama, tag);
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
        string quant = !string.IsNullOrWhiteSpace(cfgQuant) && !IsGenericQuant(cfgQuant) ? cfgQuant
            : (!string.IsNullOrWhiteSpace(gguf?.Quantization) && !IsGenericQuant(gguf.Quantization) ? gguf!.Quantization
            : FirstNonEmpty(ExtractQuantFromName(tag), "GGUF"));
        string? sizeLabel = ResolveSizeLabel(gguf);
        double paramB = EstimateParamBillionsAccurate(totalBytes, quant, sizeLabel, FirstNonEmpty(ResolveGeneralName(gguf), tag));
        string paramSize = !string.IsNullOrWhiteSpace(cfgParamSize) ? cfgParamSize
            : (!string.IsNullOrWhiteSpace(sizeLabel) ? sizeLabel!
            : (paramB > 0 ? $"{paramB:0.#}B" : "unknown"));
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
        new(@"[-._](\d{4,5})[-_]of[-_](\d{4,5})$", System.Text.RegularExpressions.RegexOptions.IgnoreCase | System.Text.RegularExpressions.RegexOptions.Compiled);

    private static readonly System.Text.RegularExpressions.Regex QuantNameRegex =
        new(@"(?:^|[-_.:/ ])((?:UD-)?(?:IQ[1-4]_(?:XXS|XS|S|M|NL)|Q[2-8]_K(?:_(?:XL|XXS|XS|S|M|L))?|Q[458]_[01]|MXFP4(?:_MOE)?|TQ[12]_0|BF16|F16|F32))(?=$|[-_.:/ ])",
            System.Text.RegularExpressions.RegexOptions.IgnoreCase | System.Text.RegularExpressions.RegexOptions.Compiled);

    private static readonly System.Text.RegularExpressions.Regex ParamBillionsRegex =
        new(@"(?:^|[-_.:/ ])(\d+(?:\.\d+)?)\s*[bB](?=$|[-_.:/ ]|\d)",
            System.Text.RegularExpressions.RegexOptions.Compiled);

    private static readonly HashSet<string> SkipGgufScanDirs = new(StringComparer.OrdinalIgnoreCase)
    {
        ".git", ".venv", "venv", "node_modules",
        "Windows", "Program Files", "Program Files (x86)", "ProgramData",
        "$Recycle.Bin", "System Volume Information", "PerfLogs", "Recovery",
        ".cache", ".huggingface", "blobs", "manifests", "manifests-v2",
        "refs", ".locks", ".no_exist", "tmp", ".tmp", "__pycache__"
    };

    private static readonly HashSet<string> GenericGgufStems = new(StringComparer.OrdinalIgnoreCase)
    {
        "model", "weights", "ggml-model", "ggml", "llm", "checkpoint", "consolidated"
    };

    private sealed record DiscoveredGgufFile(
        string DisplayPath,
        string CanonicalTargetPath,
        long ByteLength,
        DateTime LastWriteUtc,
        string SourceLabel,
        bool IsDownloads,
        string ScanRootPath,
        string DirectoryPath,
        string BaseStem,
        int ShardIndex,
        int ShardTotal
    );

    internal static bool IsExcludedNonLlmFileName(string? fileName)
    {
        if (string.IsNullOrWhiteSpace(fileName)) return true;
        string lower = fileName.Trim().ToLowerInvariant();
        if (lower.StartsWith(".", StringComparison.Ordinal)) return true;
        if (!lower.EndsWith(".gguf", StringComparison.Ordinal)) return true;

        // Skip partial/in-progress downloads even if ".gguf" appears at end
        if (lower.Contains(".part", StringComparison.Ordinal)
            || lower.Contains(".tmp", StringComparison.Ordinal)
            || lower.Contains(".incomplete", StringComparison.Ordinal)
            || lower.Contains(".download", StringComparison.Ordinal)
            || lower.Contains(".crdownload", StringComparison.Ordinal)
            || lower.Contains(".aria2", StringComparison.Ordinal))
            return true;

        // Skip multimodal projectors, LoRA adapters, and imatrix files
        if (lower.Contains("mmproj", StringComparison.Ordinal)
            || lower.Contains("lora-f16", StringComparison.Ordinal)
            || lower.Contains("adapter-lora", StringComparison.Ordinal)
            || lower.Contains("lora-adapter", StringComparison.Ordinal)
            || lower.Contains("lora_adapter", StringComparison.Ordinal)
            || lower.StartsWith("lora-", StringComparison.Ordinal)
            || lower.StartsWith("lora_", StringComparison.Ordinal)
            || lower.Contains("imatrix", StringComparison.Ordinal))
            return true;

        return false;
    }

    internal static (string CanonicalTargetPath, long ByteLength, bool Exists) ResolveFileTargetAndLength(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath)) return ("", 0, false);
        try
        {
            var fi = new FileInfo(filePath);
            if (!fi.Exists) return ("", 0, false);

            string canonical = Path.GetFullPath(fi.FullName);
            long length = fi.Length;

            bool isReparse = fi.Attributes.HasFlag(FileAttributes.ReparsePoint);
            if (isReparse)
            {
                string? resolvedPath = EnvironmentDiscoveryService.TryResolveReparseTargetSafe(filePath, isDirectory: false);
                if (string.IsNullOrWhiteSpace(resolvedPath))
                    return ("", 0, false); // Broken or circular symlink

                var targetFi = new FileInfo(resolvedPath);
                if (!targetFi.Exists)
                    return ("", 0, false);
                canonical = Path.GetFullPath(targetFi.FullName);
                length = targetFi.Length;

                // On Windows NTFS symlinks/reparse points, FileInfo.Length can still report 0;
                // fall back to opening the stream with shared read access to query real length.
                if (length <= 0)
                {
                    try
                    {
                        using var fs = new FileStream(canonical, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
                        length = fs.Length;
                    }
                    catch
                    {
                        return ("", 0, false);
                    }
                }
            }

            return (canonical, length, true);
        }
        catch
        {
            return ("", 0, false);
        }
    }

    public static bool HasGgufMagicHeader(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath)) return false;
        try
        {
            using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            if (fs.Length < 4) return false;
            Span<byte> buf = stackalloc byte[4];
            int total = 0;
            while (total < 4)
            {
                int read = fs.Read(buf[total..]);
                if (read <= 0) return false;
                total += read;
            }
            return buf[0] == (byte)'G' && buf[1] == (byte)'G' && buf[2] == (byte)'U' && buf[3] == (byte)'F';
        }
        catch
        {
            return false;
        }
    }

    private static string ReadTextSharedSafe(string filePath)
    {
        try
        {
            using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            using var sr = new StreamReader(fs, System.Text.Encoding.UTF8);
            return sr.ReadToEnd().TrimStart('\uFEFF');
        }
        catch
        {
            return "";
        }
    }

    private static string DetectGgufSource(string filePath, LocalModelScanRoot scanRoot)
    {
        if (string.Equals(scanRoot.DefaultSource, SourceHuggingFace, StringComparison.OrdinalIgnoreCase))
            return SourceHuggingFace;

        string normalized = filePath.Replace('/', '\\');
        if (normalized.Contains("\\models--", StringComparison.OrdinalIgnoreCase)
            || normalized.Contains("\\.cache\\huggingface\\", StringComparison.OrdinalIgnoreCase)
            || normalized.Contains("\\huggingface\\hub\\", StringComparison.OrdinalIgnoreCase))
            return SourceHuggingFace;

        // Check if downloaded via `huggingface-cli download --local-dir` (creates .cache\huggingface or .huggingface marker)
        try
        {
            string rootFull = Path.GetFullPath(scanRoot.Path).TrimEnd('\\', '/');
            string? dir = Path.GetDirectoryName(Path.GetFullPath(filePath));
            int hops = 0;
            while (!string.IsNullOrWhiteSpace(dir) && hops < 4)
            {
                if (Directory.Exists(Path.Combine(dir, ".cache", "huggingface"))
                    || Directory.Exists(Path.Combine(dir, ".huggingface")))
                    return SourceHuggingFace;
                if (string.Equals(dir.TrimEnd('\\', '/'), rootFull, StringComparison.OrdinalIgnoreCase))
                    break;
                dir = Path.GetDirectoryName(dir);
                hops++;
            }
        }
        catch { }

        return SourceLocalGguf;
    }

    private static void CollectGgufFilesBounded(
        string dir,
        int depth,
        LocalModelScanRoot scanRoot,
        bool insideHfRepo,
        HashSet<string> visitedDirs,
        List<(string Path, LocalModelScanRoot ScanRoot, bool FromHfRepo)> acc)
    {
        if (depth > scanRoot.MaxDepth) return;
        string canonicalDir = EnvironmentDiscoveryService.NormalizeDirKey(dir);
        if (!visitedDirs.Add(canonicalDir)) return;

        try
        {
            foreach (string file in Directory.EnumerateFiles(dir, "*.gguf", SearchOption.TopDirectoryOnly))
                acc.Add((file, scanRoot, insideHfRepo));

            if (depth >= scanRoot.MaxDepth) return;

            foreach (string sub in Directory.EnumerateDirectories(dir))
            {
                string name = Path.GetFileName(sub);
                if (string.IsNullOrWhiteSpace(name)) continue;

                // Inside Hugging Face Hub models--<org>--<repo>, ONLY traverse snapshots/ (never blobs/ or refs/)
                string parentName = Path.GetFileName(dir);
                if (!string.IsNullOrWhiteSpace(parentName)
                    && parentName.StartsWith("models--", StringComparison.OrdinalIgnoreCase)
                    && !name.Equals("snapshots", StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }

                if (SkipGgufScanDirs.Contains(name))
                    continue;

                bool childIsHfRepo = insideHfRepo || name.StartsWith("models--", StringComparison.OrdinalIgnoreCase);

                // Validate symlinked/junctioned subdirectories resolve cleanly without circular loops
                try
                {
                    var subInfo = new DirectoryInfo(sub);
                    if (subInfo.Attributes.HasFlag(FileAttributes.ReparsePoint))
                    {
                        string? resolvedSub = EnvironmentDiscoveryService.TryResolveReparseTargetSafe(sub, isDirectory: true);
                        if (string.IsNullOrWhiteSpace(resolvedSub) || !Directory.Exists(resolvedSub))
                            continue;
                    }
                }
                catch
                {
                    continue;
                }

                CollectGgufFilesBounded(sub, depth + 1, scanRoot, childIsHfRepo, visitedDirs, acc);
            }
        }
        catch { }
    }

    internal IReadOnlyList<OllamaModelDescriptor> ScanStandaloneGgufDirectories(long gpuTotalVramMb)
        => ScanStandaloneGgufDirectories(gpuTotalVramMb, _configStore.Load());

    internal IReadOnlyList<OllamaModelDescriptor> ScanStandaloneGgufDirectories(long gpuTotalVramMb, OfloConfig? cfg)
    {
        var results = new List<OllamaModelDescriptor>();
        bool legacyOverrideMode = StandaloneGgufRootsOverride != null;

        IReadOnlyList<LocalModelScanRoot> scanRoots;
        if (legacyOverrideMode)
        {
            scanRoots = StandaloneGgufRootsOverride!
                .Where(p => !string.IsNullOrWhiteSpace(p) && Directory.Exists(p))
                .Select(p => new LocalModelScanRoot(Path.GetFullPath(p.Trim()), SourceLocalGguf, MaxDepth: 5))
                .ToList();
        }
        else
        {
            scanRoots = EnvironmentDiscoveryService.DiscoverLocalGgufScanRoots(
                cfg, EnvVarOverride, FixedDriveRootsOverride, CustomGgufRootsOverride);
        }

        if (scanRoots.Count == 0) return results;

        long minBytes = MinStandaloneGgufBytesOverride
            ?? (legacyOverrideMode ? 1L : DefaultMinStandaloneGgufBytes);
        bool requireMagic = RequireGgufMagicOverride
            ?? !legacyOverrideMode;

        var rawFiles = new List<(string Path, LocalModelScanRoot ScanRoot, bool FromHfRepo)>();
        var visitedDirs = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var scanRoot in scanRoots)
        {
            CollectGgufFilesBounded(scanRoot.Path, 0, scanRoot, scanRoot.IsHuggingFaceHubRoot, visitedDirs, rawFiles);
        }

        if (rawFiles.Count == 0) return results;

        // Filter candidates & group multi-shard GGUF files by (directory, baseStem)
        var groups = new Dictionary<string, List<DiscoveredGgufFile>>(StringComparer.OrdinalIgnoreCase);
        foreach (var (file, scanRoot, fromHfRepo) in rawFiles)
        {
            try
            {
                string fileName = Path.GetFileName(file);
                if (IsExcludedNonLlmFileName(fileName))
                    continue;

                string stem = Path.GetFileNameWithoutExtension(fileName);
                bool isNumberedShard = ShardSuffixRegex.IsMatch(stem);
                long effectiveMinBytes = isNumberedShard ? 64L : minBytes;

                var (canonicalTarget, byteLength, exists) = ResolveFileTargetAndLength(file);
                if (!exists || byteLength < effectiveMinBytes)
                    continue;

                if (requireMagic && !HasGgufMagicHeader(file))
                    continue;

                string dir = Path.GetDirectoryName(file) ?? "";
                int shardIdx = 1;
                int shardTotal = 1;
                string baseStem = stem;
                var m = ShardSuffixRegex.Match(stem);
                if (m.Success)
                {
                    int.TryParse(m.Groups[1].Value, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out shardIdx);
                    int.TryParse(m.Groups[2].Value, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out shardTotal);
                    baseStem = stem[..m.Index].TrimEnd('-', '_', '.');
                    if (string.IsNullOrWhiteSpace(baseStem)) baseStem = stem;
                }

                string sourceLabel = fromHfRepo ? SourceHuggingFace : DetectGgufSource(file, scanRoot);
                DateTime mtime = DateTime.MinValue;
                try { mtime = File.GetLastWriteTimeUtc(canonicalTarget); } catch { }

                string groupKey = dir + "|" + baseStem;
                if (!groups.TryGetValue(groupKey, out var list))
                {
                    list = new List<DiscoveredGgufFile>();
                    groups[groupKey] = list;
                }

                // Avoid adding the exact same path twice inside a group
                if (!list.Any(x => x.DisplayPath.Equals(file, StringComparison.OrdinalIgnoreCase)))
                {
                    list.Add(new DiscoveredGgufFile(
                        DisplayPath: Path.GetFullPath(file),
                        CanonicalTargetPath: canonicalTarget,
                        ByteLength: byteLength,
                        LastWriteUtc: mtime,
                        SourceLabel: sourceLabel,
                        IsDownloads: scanRoot.IsDownloads,
                        ScanRootPath: scanRoot.Path,
                        DirectoryPath: dir,
                        BaseStem: baseStem,
                        ShardIndex: shardIdx,
                        ShardTotal: shardTotal));
                }
            }
            catch { }
        }

        // First deduplicate by canonical physical target signature (prevents duplicating multiple HF snapshots
        // or symlinks pointing to identical blobs/*)
        var byTargetSig = new Dictionary<string, (List<DiscoveredGgufFile> Shards, OllamaModelDescriptor Desc, int Priority, DateTime LatestMtime)>(StringComparer.OrdinalIgnoreCase);

        foreach (var kv in groups)
        {
            var shards = kv.Value
                .OrderBy(s => s.ShardIndex)
                .ThenBy(s => s.DisplayPath, StringComparer.OrdinalIgnoreCase)
                .ToList();
            if (shards.Count == 0) continue;

            var first = shards[0];
            string rawTagStem = DeriveTagStem(first);
            string tag = "gguf/" + rawTagStem.Replace('\\', '/').Trim('/');
            if (IsInvalidModelTag(tag)) continue;

            long totalBytes = 0;
            var digestSeed = new System.Text.StringBuilder();
            var canonicalTargets = new List<string>(shards.Count);
            DateTime latestMtime = DateTime.MinValue;

            foreach (var s in shards)
            {
                totalBytes += s.ByteLength;
                digestSeed.Append(s.CanonicalTargetPath.ToLowerInvariant()).Append(':').Append(s.ByteLength).Append(';');
                canonicalTargets.Add(s.CanonicalTargetPath.ToLowerInvariant());
                if (s.LastWriteUtc > latestMtime) latestMtime = s.LastWriteUtc;
            }

            canonicalTargets.Sort(StringComparer.OrdinalIgnoreCase);
            string targetSig = string.Join("|", canonicalTargets);

            string digest;
            using (var sha = System.Security.Cryptography.SHA256.Create())
            {
                byte[] hash = sha.ComputeHash(System.Text.Encoding.UTF8.GetBytes(digestSeed.ToString()));
                digest = "sha256:" + Convert.ToHexString(hash).ToLowerInvariant();
            }

            string sourceLabel = shards.Any(s => string.Equals(s.SourceLabel, SourceHuggingFace, StringComparison.OrdinalIgnoreCase))
                ? SourceHuggingFace
                : SourceLocalGguf;

            GgufHeaderInfo? gguf = null;
            string? ggufError = null;
            try
            {
                gguf = ReadGgufHeaderSafe(first.DisplayPath, totalBytes, sourceLabel, first.BaseStem);
            }
            catch (Exception ex)
            {
                ggufError = $"GGUF parse error: {ex.Message}";
            }

            var caps = OllamaModelClassifier.ClassifyModel(tag, gguf, true);
            if (ggufError != null)
                caps = caps with { FallbackReason = ggufError };

            string family = !string.IsNullOrWhiteSpace(gguf?.Architecture) ? gguf!.Architecture : "gguf";
            string quant = !string.IsNullOrWhiteSpace(gguf?.Quantization) && !IsGenericQuant(gguf.Quantization)
                ? gguf!.Quantization
                : FirstNonEmpty(ExtractQuantFromName(first.BaseStem), ExtractQuantFromName(ResolveGeneralName(gguf)), "GGUF");
            string? sizeLabel = ResolveSizeLabel(gguf);
            double paramB = EstimateParamBillionsAccurate(totalBytes, quant, sizeLabel, FirstNonEmpty(ResolveGeneralName(gguf), first.BaseStem, tag));
            string paramSize = !string.IsNullOrWhiteSpace(sizeLabel)
                ? sizeLabel!
                : (paramB > 0 ? $"{paramB:0.#}B" : "unknown");
            int nativeCtx = gguf?.ContextLength ?? 32768;

            var autoSlot = StrataPlanClient.BuildPreviewSlotConfig(
                totalBytes, gguf, gpuTotalVramMb,
                mode: SlotAllocationMode.Auto,
                manualCount: 4,
                kvCacheType: "auto");

            var desc = new OllamaModelDescriptor(
                Tag: tag,
                Digest: digest,
                Family: family,
                ParamSize: paramSize,
                Quant: quant,
                SizeBytes: totalBytes,
                NativeContextLength: nativeCtx,
                ShardPaths: shards.Select(s => s.DisplayPath).ToArray(),
                ShardDigests: new[] { digest },
                Capabilities: caps,
                Gguf: gguf,
                AutoSlotPreview: autoSlot);

            int priority = ComputeStandalonePriority(sourceLabel, first.IsDownloads, gguf != null, shards.Count);

            if (byTargetSig.TryGetValue(targetSig, out var existing))
            {
                if (priority > existing.Priority || (priority == existing.Priority && latestMtime > existing.LatestMtime))
                    byTargetSig[targetSig] = (shards, desc, priority, latestMtime);
            }
            else
            {
                byTargetSig[targetSig] = (shards, desc, priority, latestMtime);
            }
        }

        // Second pass: deduplicate exact duplicate copies across folders (same tag + same size),
        // and disambiguate genuinely distinct models that happen to share a filename stem.
        var byTag = new Dictionary<string, (OllamaModelDescriptor Desc, int Priority, DateTime LatestMtime)>(StringComparer.OrdinalIgnoreCase);
        foreach (var entry in byTargetSig.Values.OrderByDescending(v => v.Priority).ThenByDescending(v => v.LatestMtime))
        {
            var desc = entry.Desc;
            if (!byTag.TryGetValue(desc.Tag, out var existing))
            {
                byTag[desc.Tag] = (desc, entry.Priority, entry.LatestMtime);
                continue;
            }

            // Same tag AND same total byte size -> duplicate copy of the same model file; keep higher-priority store
            if (existing.Desc.SizeBytes == desc.SizeBytes
                && string.Equals(existing.Desc.Family, desc.Family, StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            // Distinct model colliding on filename stem -> disambiguate with parent repo/folder name
            string parentHint = ExtractParentContextName(entry.Shards[0].DirectoryPath);
            string disambiguatedTag = !string.IsNullOrWhiteSpace(parentHint)
                ? $"gguf/{parentHint}/{entry.Shards[0].BaseStem}".Replace('\\', '/').Trim('/')
                : $"{desc.Tag}-{desc.Digest[^6..]}";
            if (!IsInvalidModelTag(disambiguatedTag) && !byTag.ContainsKey(disambiguatedTag))
            {
                byTag[disambiguatedTag] = (desc with { Tag = disambiguatedTag }, entry.Priority, entry.LatestMtime);
            }
        }

        results.AddRange(byTag.Values.Select(v => v.Desc));
        return results;
    }

    private static int ComputeStandalonePriority(string sourceLabel, bool isDownloads, bool hasValidGguf, int shardCount)
    {
        int score = 0;
        if (string.Equals(sourceLabel, SourceHuggingFace, StringComparison.OrdinalIgnoreCase)) score += 300;
        else if (!isDownloads) score += 200;
        else score += 100;
        if (hasValidGguf) score += 50;
        score += Math.Min(shardCount, 20);
        return score;
    }

    private static string DeriveTagStem(DiscoveredGgufFile first)
    {
        string stem = first.BaseStem.Trim();
        if (!GenericGgufStems.Contains(stem))
            return stem;
        string parent = ExtractParentContextName(first.DirectoryPath);
        return !string.IsNullOrWhiteSpace(parent) ? $"{parent}-{stem}" : stem;
    }

    private static string ExtractParentContextName(string dirPath)
    {
        if (string.IsNullOrWhiteSpace(dirPath)) return "";
        try
        {
            var segments = dirPath.Replace('/', '\\').Split('\\', StringSplitOptions.RemoveEmptyEntries);
            for (int i = segments.Length - 1; i >= 0; i--)
            {
                string seg = segments[i];
                if (seg.StartsWith("models--", StringComparison.OrdinalIgnoreCase))
                {
                    string rest = seg["models--".Length..];
                    var parts = rest.Split("--", StringSplitOptions.RemoveEmptyEntries);
                    if (parts.Length >= 2) return parts[^1];
                    if (parts.Length == 1) return parts[0];
                }
            }
            for (int i = segments.Length - 1; i >= 0; i--)
            {
                string seg = segments[i];
                if (seg.Equals("snapshots", StringComparison.OrdinalIgnoreCase)) continue;
                if (seg.Length == 40 && seg.All(c => Uri.IsHexDigit(c))) continue; // git commit hash
                if (seg.EndsWith(":", StringComparison.Ordinal)) continue;
                return seg;
            }
        }
        catch { }
        return "";
    }

    // =========================================================================
    // Source / Metadata Helpers & Safe Binary GGUF v2/v3 Header Reader
    // =========================================================================

    public static string ResolveModelSource(OllamaModelDescriptor? descriptor)
    {
        if (descriptor == null) return SourceOllama;
        if (TryGetExtraString(descriptor.Gguf, "source", out string explicitSource))
        {
            if (explicitSource.Equals(SourceHuggingFace, StringComparison.OrdinalIgnoreCase)) return SourceHuggingFace;
            if (explicitSource.Equals(SourceLocalGguf, StringComparison.OrdinalIgnoreCase)) return SourceLocalGguf;
            if (explicitSource.Equals(SourceOllama, StringComparison.OrdinalIgnoreCase)) return SourceOllama;
        }

        if (descriptor.Tag.StartsWith("gguf/", StringComparison.OrdinalIgnoreCase))
        {
            if (descriptor.ShardPaths != null)
            {
                foreach (string p in descriptor.ShardPaths)
                {
                    if (string.IsNullOrWhiteSpace(p)) continue;
                    string norm = p.Replace('/', '\\');
                    if (norm.Contains("\\models--", StringComparison.OrdinalIgnoreCase)
                        || norm.Contains("\\.cache\\huggingface\\", StringComparison.OrdinalIgnoreCase)
                        || norm.Contains("\\huggingface\\", StringComparison.OrdinalIgnoreCase))
                        return SourceHuggingFace;
                }
            }
            return SourceLocalGguf;
        }

        return SourceOllama;
    }

    public static string? ResolveGeneralName(OllamaModelDescriptor? descriptor)
        => ResolveGeneralName(descriptor?.Gguf);

    public static string? ResolveGeneralName(GgufHeaderInfo? gguf)
        => TryGetExtraString(gguf, "generalName", out string val) ? val : null;

    private static string? ResolveSizeLabel(GgufHeaderInfo? gguf)
        => TryGetExtraString(gguf, "sizeLabel", out string val) ? val : null;

    private static bool TryGetExtraString(GgufHeaderInfo? gguf, string key, out string value)
    {
        value = "";
        if (gguf?.ExtraFields == null) return false;
        foreach (var kv in gguf.ExtraFields)
        {
            if (kv.Key.Equals(key, StringComparison.OrdinalIgnoreCase)
                && kv.Value.ValueKind == JsonValueKind.String)
            {
                string s = (kv.Value.GetString() ?? "").Trim();
                if (!string.IsNullOrWhiteSpace(s))
                {
                    value = s;
                    return true;
                }
            }
        }
        return false;
    }

    public static string ExtractQuantFromName(string? nameOrTag)
    {
        if (string.IsNullOrWhiteSpace(nameOrTag)) return "";
        var m = QuantNameRegex.Match(nameOrTag);
        return m.Success ? m.Groups[1].Value.ToUpperInvariant() : "";
    }

    public static double EstimateParamBillionsAccurate(long totalBytes, string quant, string? sizeLabel = null, string? nameOrTag = null)
    {
        if (!string.IsNullOrWhiteSpace(sizeLabel))
        {
            var m = ParamBillionsRegex.Match(sizeLabel);
            if (m.Success && double.TryParse(m.Groups[1].Value, System.Globalization.NumberStyles.Float,
                    System.Globalization.CultureInfo.InvariantCulture, out double sb) && sb > 0)
                return Math.Round(sb, 1);
        }

        if (!string.IsNullOrWhiteSpace(nameOrTag))
        {
            var m = ParamBillionsRegex.Match(nameOrTag);
            if (m.Success && double.TryParse(m.Groups[1].Value, System.Globalization.NumberStyles.Float,
                    System.Globalization.CultureInfo.InvariantCulture, out double tb) && tb > 0)
                return Math.Round(tb, 1);
        }

        if (totalBytes <= 0) return 0;
        string q = (quant ?? "").ToUpperInvariant();
        double bpw = q switch
        {
            var x when x.Contains("IQ1_S") => 1.65,
            var x when x.Contains("IQ1_M") => 1.85,
            var x when x.Contains("IQ1") || x.Contains("TQ1") => 1.75,
            var x when x.Contains("IQ2") || x.Contains("Q2") || x.Contains("TQ2") => 2.5,
            var x when x.Contains("IQ3") || x.Contains("Q3") => 3.5,
            var x when x.Contains("IQ4") || x.Contains("Q4") || x.Contains("MXFP4") => 4.6,
            var x when x.Contains("Q5") => 5.6,
            var x when x.Contains("Q6") => 6.6,
            var x when x.Contains("Q8") => 8.5,
            var x when x.Contains("F16") || x.Contains("BF16") => 16.0,
            var x when x.Contains("F32") => 32.0,
            _ => 4.8
        };
        double bytesPerParam = bpw / 8.0;
        return Math.Round(totalBytes / (bytesPerParam * 1e9), 1);
    }

    /// <summary>
    /// Safely parses GGUF v2/v3 binary headers with strict bounds checking and shared file access.
    /// Extracts <c>general.architecture</c> (including <c>deepseek41</c>, <c>qwen4exp</c>, <c>muse-glimmer</c>,
    /// <c>llama</c>, <c>qwen3</c>, <c>gemma</c>, etc.), <c>general.name</c>, <c>general.size_label</c>,
    /// <c>{arch}.context_length</c>, MLA/MoE/MTP metadata, quantization, and multi-shard parameter estimate
    /// without ever crashing on locked, corrupt, or truncated files.
    /// </summary>
    public static GgufHeaderInfo? ReadGgufHeaderSafe(
        string filePath,
        long totalModelBytes = 0,
        string? sourceLabel = null,
        string? fallbackNameHint = null)
    {
        if (string.IsNullOrWhiteSpace(filePath)) return null;
        try
        {
            using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete, 65536);
            return ReadGgufHeaderSafe(fs, totalModelBytes > 0 ? totalModelBytes : fs.Length, sourceLabel, fallbackNameHint ?? Path.GetFileNameWithoutExtension(filePath));
        }
        catch
        {
            return null;
        }
    }

    public static GgufHeaderInfo? ReadGgufHeaderSafe(
        Stream stream,
        long totalModelBytes = 0,
        string? sourceLabel = null,
        string? fallbackNameHint = null)
    {
        if (stream == null || !stream.CanRead || !stream.CanSeek) return null;
        try
        {
            if (stream.Length < 24) return null;
            stream.Position = 0;
            using var br = new BinaryReader(stream, System.Text.Encoding.UTF8, leaveOpen: true);

            uint magic = br.ReadUInt32();
            if (magic != GgufMagic) return null;

            uint version = br.ReadUInt32();
            if (version < 2 || version > 3) return null;

            ulong tensorCount = br.ReadUInt64();
            ulong kvCount = br.ReadUInt64();
            if (kvCount > 100_000 || tensorCount > 500_000) return null;

            string arch = "";
            string generalName = "";
            string sizeLabel = "";
            uint fileType = uint.MaxValue;
            bool hasChatTemplate = false;
            var intKvs = new Dictionary<string, long>(StringComparer.OrdinalIgnoreCase);

            for (ulong i = 0; i < kvCount; i++)
            {
                if (!TryReadGgufStringSafe(br, maxKeepBytes: 512, out string key))
                    return null;
                if (stream.Length - stream.Position < 4)
                    return null;
                uint valType = br.ReadUInt32();

                if (key.StartsWith("tokenizer.ggml.", StringComparison.OrdinalIgnoreCase))
                {
                    if (!TrySkipGgufValueSafe(br, valType, 0)) return null;
                    continue;
                }

                if (key.Equals("tokenizer.chat_template", StringComparison.OrdinalIgnoreCase))
                {
                    hasChatTemplate = true;
                    if (!TrySkipGgufValueSafe(br, valType, 0)) return null;
                    continue;
                }

                if (key.Equals("general.architecture", StringComparison.OrdinalIgnoreCase) && valType == GgufTypeString)
                {
                    if (!TryReadGgufStringSafe(br, maxKeepBytes: 128, out string v)) return null;
                    arch = v.Trim();
                    continue;
                }

                if (key.Equals("general.name", StringComparison.OrdinalIgnoreCase) && valType == GgufTypeString)
                {
                    if (!TryReadGgufStringSafe(br, maxKeepBytes: 256, out string v)) return null;
                    generalName = v.Trim();
                    continue;
                }

                if (key.Equals("general.size_label", StringComparison.OrdinalIgnoreCase) && valType == GgufTypeString)
                {
                    if (!TryReadGgufStringSafe(br, maxKeepBytes: 64, out string v)) return null;
                    sizeLabel = v.Trim();
                    continue;
                }

                if (key.Equals("general.file_type", StringComparison.OrdinalIgnoreCase))
                {
                    if (TryReadScalarLongSafe(br, valType, out long ft))
                        fileType = (uint)Math.Max(0, ft);
                    else if (!TrySkipGgufValueSafe(br, valType, 0))
                        return null;
                    continue;
                }

                if (IsExtendedGeometryKey(key))
                {
                    if (TryReadScalarLongSafe(br, valType, out long v))
                    {
                        intKvs[key] = v;
                        continue;
                    }
                }

                if (!TrySkipGgufValueSafe(br, valType, 0))
                    return null;
            }

            // Bounded tensor info table scan (tolerates truncated/absent tensor payload on synthetic headers or split shards)
            bool hasMtp = false;
            var linearLayers = new HashSet<int>();
            var attnLayers = new HashSet<int>();

            for (ulong t = 0; t < tensorCount && stream.Position < stream.Length; t++)
            {
                if (!TryReadGgufStringSafe(br, maxKeepBytes: 256, out string name))
                    break;
                if (stream.Length - stream.Position < 4)
                    break;
                uint nDims = br.ReadUInt32();
                if (nDims > 16) break;
                long skipBytes = (long)nDims * 8L + 4L + 8L;
                if (skipBytes < 0 || stream.Length - stream.Position < skipBytes)
                    break;
                stream.Seek(skipBytes, SeekOrigin.Current);

                if (!hasMtp && (name.Contains(".mtp.", StringComparison.OrdinalIgnoreCase)
                    || name.StartsWith("mtp.", StringComparison.OrdinalIgnoreCase)
                    || name.Contains("nextn", StringComparison.OrdinalIgnoreCase)))
                {
                    hasMtp = true;
                }

                if (name.StartsWith("blk.", StringComparison.OrdinalIgnoreCase))
                {
                    int dot2 = name.IndexOf('.', 4);
                    if (dot2 > 4 && int.TryParse(name.AsSpan(4, dot2 - 4), out int layerIdx))
                    {
                        if (name.Contains("ssm", StringComparison.OrdinalIgnoreCase)
                            || name.Contains("linear_attn", StringComparison.OrdinalIgnoreCase))
                            linearLayers.Add(layerIdx);
                        else if (name.Contains("attn_k", StringComparison.OrdinalIgnoreCase)
                            || name.Contains("self_attn.k_proj", StringComparison.OrdinalIgnoreCase))
                            attnLayers.Add(layerIdx);
                    }
                }
            }

            int blockCount = (int)ResolveArchIntKv(intKvs, arch, "block_count", 32);
            int embLen = (int)ResolveArchIntKv(intKvs, arch, "embedding_length", 4096);
            int headCount = (int)ResolveArchIntKv(intKvs, arch, "attention.head_count", 32);
            int headCountKv = (int)ResolveArchIntKv(intKvs, arch, "attention.head_count_kv", headCount);
            int fallbackHeadDim = headCount > 0 ? Math.Max(64, embLen / headCount) : 128;
            int headDimK = (int)ResolveArchIntKv(intKvs, arch, "attention.key_length",
                ResolveArchIntKv(intKvs, arch, "attention.key_length_mla", fallbackHeadDim));
            int headDimV = (int)ResolveArchIntKv(intKvs, arch, "attention.value_length",
                ResolveArchIntKv(intKvs, arch, "attention.value_length_mla", headDimK));
            int ctxLen = (int)ResolveArchIntKv(intKvs, arch, "context_length", 32768);
            int expertCount = (int)ResolveArchIntKv(intKvs, arch, "expert_count", 0);
            int expertUsed = (int)ResolveArchIntKv(intKvs, arch, "expert_used_count", 0);
            int expertShared = (int)ResolveArchIntKv(intKvs, arch, "expert_shared_count", 0);
            int leadingDense = (int)ResolveArchIntKv(intKvs, arch, "leading_dense_block_count", 0);
            int kvLoraRank = (int)ResolveArchIntKv(intKvs, arch, "attention.kv_lora_rank", 0);
            int ropeDim = (int)ResolveArchIntKv(intKvs, arch, "rope.dimension_count", 0);

            long nextnLayers = ResolveArchIntKv(intKvs, arch, "nextn_predict_layers", 0);
            if (nextnLayers <= 0) nextnLayers = ResolveArchIntKv(intKvs, arch, "num_nextn_predict_layers", 0);
            if (nextnLayers <= 0) nextnLayers = ResolveArchIntKv(intKvs, arch, "mtp_layers", 0);
            if (nextnLayers <= 0) nextnLayers = ResolveArchIntKv(intKvs, arch, "mtp_num_hidden_layers", 0);
            if (nextnLayers > 0) hasMtp = true;

            int kvLayerCount = blockCount;
            if (linearLayers.Count > 0)
            {
                kvLayerCount = attnLayers.Count > 0
                    ? attnLayers.Count
                    : Math.Max(1, blockCount - linearLayers.Count);
            }

            string quant = MapGgufFileTypeExtended(fileType);
            if (IsGenericQuant(quant))
            {
                string inferred = FirstNonEmpty(ExtractQuantFromName(fallbackNameHint), ExtractQuantFromName(generalName));
                if (!string.IsNullOrWhiteSpace(inferred)) quant = inferred;
            }

            long effectiveBytes = totalModelBytes > 0 ? totalModelBytes : stream.Length;
            double paramB = EstimateParamBillionsAccurate(effectiveBytes, quant, sizeLabel, FirstNonEmpty(generalName, fallbackNameHint));

            var extras = new Dictionary<string, JsonElement>(StringComparer.OrdinalIgnoreCase);
            if (!string.IsNullOrWhiteSpace(sourceLabel))
                extras["source"] = JsonSerializer.SerializeToElement(sourceLabel);
            if (!string.IsNullOrWhiteSpace(generalName))
                extras["generalName"] = JsonSerializer.SerializeToElement(generalName);
            if (!string.IsNullOrWhiteSpace(sizeLabel))
                extras["sizeLabel"] = JsonSerializer.SerializeToElement(sizeLabel);

            return new GgufHeaderInfo(
                GgufVersion: version,
                Architecture: arch,
                Quantization: quant,
                BlockCount: Math.Max(1, blockCount),
                KvLayerCount: Math.Max(1, kvLayerCount),
                HeadCount: Math.Max(1, headCount),
                HeadCountKv: Math.Max(1, headCountKv),
                HeadDimK: Math.Max(32, headDimK),
                HeadDimV: Math.Max(32, headDimV),
                ContextLength: Math.Max(512, ctxLen),
                ExpertCount: Math.Max(0, expertCount),
                ExpertUsedCount: Math.Max(0, expertUsed),
                HasMtpTensors: hasMtp,
                HasChatTemplate: hasChatTemplate,
                ParamBillionsEst: paramB,
                EmbeddingLength: Math.Max(0, embLen),
                ExpertSharedCount: Math.Max(0, expertShared),
                LeadingDenseBlockCount: Math.Max(0, leadingDense),
                KvLoraRank: Math.Max(0, kvLoraRank),
                RopeDim: Math.Max(0, ropeDim))
            {
                ExtraFields = extras.Count > 0 ? extras : null
            };
        }
        catch
        {
            return null;
        }
    }

    private static bool IsExtendedGeometryKey(string key) =>
        key.EndsWith(".block_count", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".context_length", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".embedding_length", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".attention.head_count", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".attention.head_count_kv", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".attention.key_length", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".attention.value_length", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".attention.key_length_mla", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".attention.value_length_mla", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".attention.kv_lora_rank", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".rope.dimension_count", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".expert_count", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".expert_used_count", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".expert_shared_count", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".leading_dense_block_count", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".nextn_predict_layers", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".num_nextn_predict_layers", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".mtp_layers", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".mtp_num_hidden_layers", StringComparison.OrdinalIgnoreCase);

    private static long ResolveArchIntKv(Dictionary<string, long> map, string arch, string suffix, long fallback)
    {
        if (!string.IsNullOrWhiteSpace(arch) && map.TryGetValue($"{arch}.{suffix}", out long exact) && exact > 0)
            return exact;

        string lowerArch = (arch ?? "").ToLowerInvariant();
        if (lowerArch.StartsWith("deepseek", StringComparison.Ordinal))
        {
            if (map.TryGetValue($"deepseek2.{suffix}", out long v1) && v1 > 0) return v1;
            if (map.TryGetValue($"deepseek.{suffix}", out long v2) && v2 > 0) return v2;
        }
        else if (lowerArch.StartsWith("qwen", StringComparison.Ordinal))
        {
            foreach (string alt in new[] { "qwen4", "qwen3moe", "qwen3", "qwen2moe", "qwen2" })
                if (map.TryGetValue($"{alt}.{suffix}", out long v) && v > 0) return v;
        }
        else if (lowerArch.StartsWith("muse", StringComparison.Ordinal))
        {
            foreach (string alt in new[] { "muse", "qwen3moe", "qwen3", "llama" })
                if (map.TryGetValue($"{alt}.{suffix}", out long v) && v > 0) return v;
        }
        else if (lowerArch.StartsWith("gemma", StringComparison.Ordinal))
        {
            foreach (string alt in new[] { "gemma3", "gemma2", "gemma" })
                if (map.TryGetValue($"{alt}.{suffix}", out long v) && v > 0) return v;
        }

        string dotted = "." + suffix;
        foreach (var kv in map)
        {
            if (kv.Key.EndsWith(dotted, StringComparison.OrdinalIgnoreCase) && kv.Value > 0)
                return kv.Value;
        }

        return fallback;
    }

    private static bool TryReadGgufStringSafe(BinaryReader br, int maxKeepBytes, out string value)
    {
        value = "";
        var stream = br.BaseStream;
        if (stream.Length - stream.Position < 8) return false;
        ulong len = br.ReadUInt64();
        if (len == 0) return true;
        ulong remaining = (ulong)Math.Max(0L, stream.Length - stream.Position);
        if (len > remaining) return false;
        if (len > (ulong)maxKeepBytes)
        {
            stream.Seek((long)len, SeekOrigin.Current);
            return true;
        }
        byte[] buf = br.ReadBytes((int)len);
        if (buf.Length != (int)len) return false;
        value = System.Text.Encoding.UTF8.GetString(buf);
        return true;
    }

    private static bool TryReadScalarLongSafe(BinaryReader br, uint valType, out long value)
    {
        value = 0;
        long rem = br.BaseStream.Length - br.BaseStream.Position;
        switch (valType)
        {
            case GgufTypeUint8: if (rem < 1) return false; value = br.ReadByte(); return true;
            case GgufTypeInt8: if (rem < 1) return false; value = br.ReadSByte(); return true;
            case GgufTypeUint16: if (rem < 2) return false; value = br.ReadUInt16(); return true;
            case GgufTypeInt16: if (rem < 2) return false; value = br.ReadInt16(); return true;
            case GgufTypeUint32: if (rem < 4) return false; value = br.ReadUInt32(); return true;
            case GgufTypeInt32: if (rem < 4) return false; value = br.ReadInt32(); return true;
            case GgufTypeUint64: if (rem < 8) return false; value = (long)Math.Min(long.MaxValue, br.ReadUInt64()); return true;
            case GgufTypeInt64: if (rem < 8) return false; value = br.ReadInt64(); return true;
            default: return false;
        }
    }

    private static int FixedGgufScalarSize(uint valType) => valType switch
    {
        GgufTypeUint8 or GgufTypeInt8 or GgufTypeBool => 1,
        GgufTypeUint16 or GgufTypeInt16 => 2,
        GgufTypeUint32 or GgufTypeInt32 or GgufTypeFloat32 => 4,
        GgufTypeUint64 or GgufTypeInt64 or GgufTypeFloat64 => 8,
        _ => -1
    };

    private static bool TrySkipGgufValueSafe(BinaryReader br, uint valType, int depth)
    {
        if (depth > 8) return false;
        var stream = br.BaseStream;
        long remaining = stream.Length - stream.Position;

        int sz = FixedGgufScalarSize(valType);
        if (sz > 0)
        {
            if (remaining < sz) return false;
            stream.Seek(sz, SeekOrigin.Current);
            return true;
        }

        if (valType == GgufTypeString)
        {
            if (remaining < 8) return false;
            ulong len = br.ReadUInt64();
            ulong remAfter = (ulong)Math.Max(0L, stream.Length - stream.Position);
            if (len > remAfter) return false;
            stream.Seek((long)len, SeekOrigin.Current);
            return true;
        }

        if (valType == GgufTypeArray)
        {
            if (remaining < 12) return false;
            uint elemType = br.ReadUInt32();
            ulong count = br.ReadUInt64();
            ulong remAfter = (ulong)Math.Max(0L, stream.Length - stream.Position);

            int elemSz = FixedGgufScalarSize(elemType);
            if (elemSz > 0)
            {
                if (count > remAfter / (ulong)elemSz) return false;
                stream.Seek((long)(count * (ulong)elemSz), SeekOrigin.Current);
                return true;
            }

            // Variable-length elements (strings require >= 8 bytes each, nested arrays >= 12 bytes each)
            if (count > remAfter / 8UL) return false;
            for (ulong i = 0; i < count; i++)
            {
                if (!TrySkipGgufValueSafe(br, elemType, depth + 1))
                    return false;
            }
            return true;
        }

        return false;
    }

    private static string MapGgufFileTypeExtended(uint ft) => ft switch
    {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        38 => "MXFP4",
        _ => "GGUF"
    };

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

        var ollamaRoots = ResolveOllamaModelRoots(cfg, modelsDirOverride);
        var deletedManifests = new List<string>();
        long freedBytes = 0;
        int deletedBlobs = 0;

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

        foreach (string modelsRoot in ollamaRoots)
        {
            string manifestsRoot = Path.Combine(modelsRoot, "manifests");
            string manifestsV2Root = Path.Combine(modelsRoot, "manifests-v2");
            string blobsRoot = Path.Combine(modelsRoot, "blobs");
            var candidateBlobs = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            bool deletedInThisRoot = false;

            foreach (string rootDir in new[] { manifestsRoot, manifestsV2Root })
            {
                if (!Directory.Exists(rootDir)) continue;
                var visited = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                foreach (string manifestPath in EnumerateManifestFilesSafe(rootDir, visited))
                {
                    try
                    {
                        var desc = ParseManifestFile(rootDir, blobsRoot, manifestPath, 0);
                        if (desc != null && desc.Tag.Equals(tag, StringComparison.OrdinalIgnoreCase))
                        {
                            string raw = ReadTextSharedSafe(manifestPath);
                            foreach (string d in ExtractShaDigests(raw)) candidateBlobs.Add(d);
                            File.Delete(manifestPath);
                            deletedManifests.Add(manifestPath);
                            deletedInThisRoot = true;
                        }
                    }
                    catch { }
                }
            }

            if (!deletedInThisRoot) continue;

            // Collect all still-referenced digests across remaining manifests in this root before removing blobs.
            var stillReferenced = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (string rootDir in new[] { manifestsRoot, manifestsV2Root })
            {
                if (!Directory.Exists(rootDir)) continue;
                var visited = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                foreach (string manifestPath in EnumerateManifestFilesSafe(rootDir, visited))
                {
                    try
                    {
                        string raw = ReadTextSharedSafe(manifestPath);
                        foreach (string d in ExtractShaDigests(raw)) stillReferenced.Add(d);
                    }
                    catch { }
                }
            }

            foreach (string dig in candidateBlobs)
            {
                if (stillReferenced.Contains(dig)) continue;
                string hex = dig["sha256:".Length..].Trim();
                string blobPath = Path.Combine(blobsRoot, $"sha256-{hex}");
                try
                {
                    if (File.Exists(blobPath))
                    {
                        var (_, len, _) = ResolveFileTargetAndLength(blobPath);
                        freedBytes += len;
                        File.Delete(blobPath);
                        deletedBlobs++;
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
        return 0;
    }
}
