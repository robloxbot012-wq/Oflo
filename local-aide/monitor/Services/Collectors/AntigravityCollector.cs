using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services.Collectors;

public sealed class AntigravityCollector : IUsageCollector
{
    private static readonly IReadOnlyDictionary<string, string> EmptyProjectMap =
        new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);

    private readonly string? _brainOverride;
    private readonly string? _summariesDbOverride;
    private readonly object _projectMapLock = new();
    private ProjectMapCacheEntry? _projectMapCache;

    public AntigravityCollector(string? brainDir = null, string? summariesDbPath = null)
    {
        _brainOverride = brainDir;
        _summariesDbOverride = summariesDbPath;
    }

    public string Name => "Antigravity";

    public Task<CollectResult> CollectAsync(AppSettings settings, IncrementalCacheStore cache, CancellationToken ct)
    {
        var records = new List<UsageRecord>();
        var warnings = new List<string>();

        string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string brainDir = !string.IsNullOrWhiteSpace(_brainOverride) ? _brainOverride
            : !string.IsNullOrWhiteSpace(settings.AntigravityBrainPath) ? settings.AntigravityBrainPath
            : Path.Combine(home, ".gemini", "antigravity", "brain");

        if (!Directory.Exists(brainDir))
            return Task.FromResult(new CollectResult(records, warnings));

        string summariesDb = !string.IsNullOrWhiteSpace(_summariesDbOverride) ? _summariesDbOverride
            : !string.IsNullOrWhiteSpace(settings.AntigravitySummariesDbPath) ? settings.AntigravitySummariesDbPath
            : Path.Combine(home, ".gemini", "antigravity", "conversation_summaries.db");

        IReadOnlyDictionary<string, string>? projectByConv = null;

        IEnumerable<string> convDirs;
        try
        {
            convDirs = Directory.EnumerateDirectories(brainDir);
        }
        catch (Exception ex)
        {
            warnings.Add($"Antigravity scan failed: {ex.Message}");
            return Task.FromResult(new CollectResult(records, warnings));
        }

        var existingPaths = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (string convDir in convDirs)
        {
            ct.ThrowIfCancellationRequested();
            string path = Path.Combine(convDir, ".system_generated", "logs", "transcript.jsonl");
            if (!File.Exists(path)) continue;

            existingPaths.Add(path);
            try
            {
                var fi = new FileInfo(path);
                if (fi.Length == 0) continue;

                string convId = Path.GetFileName(convDir);
                if (cache.TryGetFresh(path, fi.LastWriteTimeUtc.Ticks, fi.Length, out var cached))
                {
                    records.AddRange(IncrementalCacheStore.MaterializeRecords(cached, $"ag-c:{convId}"));
                    continue;
                }

                projectByConv ??= LoadProjectMap(summariesDb);
                string? dbProject = projectByConv.TryGetValue(convId, out var p) ? p : null;

                var parsedBuckets = ParseTranscriptFile(path, dbProject, ct, convId);
                cache.Put(path, fi.LastWriteTimeUtc.Ticks, fi.Length, parsedBuckets);
                records.AddRange(IncrementalCacheStore.MaterializeRecords(parsedBuckets, $"ag:{convId}"));
            }
            catch (OperationCanceledException) { throw; }
            catch (Exception ex)
            {
                warnings.Add($"Antigravity transcript skipped ({Path.GetFileName(convDir)}): {ex.Message}");
            }
        }

        cache.PruneMissing(brainDir, existingPaths);
        return Task.FromResult(new CollectResult(records, warnings));
    }

    public static IReadOnlyList<CachedFileBucket> ParseTranscriptFile(
        string transcriptPath,
        string? knownProjectName,
        CancellationToken ct,
        string? conversationId = null)
    {
        var accMap = new Dictionary<(long Hour, string Model), BucketAcc>();
        string? inferredProject = knownProjectName;
        string convKey = !string.IsNullOrWhiteSpace(conversationId)
            ? conversationId.Trim()
            : (TryGetConversationId(transcriptPath) ?? Path.GetFileNameWithoutExtension(transcriptPath));
        string? lastSeenModel = null;

        using var fs = new FileStream(transcriptPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        using var sr = new StreamReader(fs);

        string? line;
        while ((line = sr.ReadLine()) != null)
        {
            ct.ThrowIfCancellationRequested();
            if (line.Length < 10) continue;

            if (string.IsNullOrEmpty(inferredProject) && line.Contains("USER_INPUT", StringComparison.Ordinal))
            {
                inferredProject = TryExtractWorkspaceLeaf(line);
            }

            if (!line.Contains("input_tokens", StringComparison.Ordinal)
                && !line.Contains("output_tokens", StringComparison.Ordinal)
                && !line.Contains("cache_read_tokens", StringComparison.Ordinal))
                continue;

            try
            {
                using var doc = JsonDocument.Parse(line);
                var root = doc.RootElement;
                if (!root.TryGetProperty("created_at", out var tsEl)) continue;
                if (!DateTimeOffset.TryParse(tsEl.GetString(), CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal, out var ts))
                    continue;

                long uncachedIn = GetLong(root, "input_tokens");
                long cacheRead = GetLong(root, "cache_read_tokens");
                long output = GetLong(root, "output_tokens");
                if (uncachedIn == 0 && cacheRead == 0 && output == 0) continue;

                string? rawModelVal = root.TryGetProperty("model", out var mEl) && mEl.ValueKind == JsonValueKind.String
                    ? mEl.GetString()
                    : null;
                if (!string.IsNullOrWhiteSpace(rawModelVal))
                    lastSeenModel = rawModelVal.Trim();

                string stepType = root.TryGetProperty("type", out var tEl) && tEl.ValueKind == JsonValueKind.String
                    ? (tEl.GetString() ?? "")
                    : "";
                string rawModel = !string.IsNullOrWhiteSpace(rawModelVal)
                    ? rawModelVal.Trim()
                    : (!string.IsNullOrWhiteSpace(lastSeenModel)
                        ? lastSeenModel!
                        : (string.Equals(stepType, "CHECKPOINT", StringComparison.OrdinalIgnoreCase) ? "antigravity-checkpoint" : "unknown"));

                long hour = IncrementalCacheStore.ToHourBucketUnixSec(ts);
                var key = (hour, rawModel);
                if (!accMap.TryGetValue(key, out var acc))
                {
                    acc = new BucketAcc();
                    accMap[key] = acc;
                }
                acc.UncachedIn += uncachedIn;
                acc.CacheRead += cacheRead;
                acc.Output += output;
                acc.Requests++;
            }
            catch
            {
            }
        }

        if (string.IsNullOrWhiteSpace(inferredProject))
        {
            string inferredWs = WorkspacePathUtils.InferWorkspaceFromTranscript(transcriptPath);
            if (!string.IsNullOrWhiteSpace(inferredWs))
                inferredProject = CleanProjectLabel(inferredWs);
        }

        string finalProject = string.IsNullOrWhiteSpace(inferredProject) ? "Antigravity" : inferredProject;
        var result = new List<CachedFileBucket>(accMap.Count);
        foreach (var (key, acc) in accMap)
        {
            var (family, canonical) = ModelNormalizer.Normalize(key.Model, AiTool.Antigravity);
            decimal estCost = PricingTable.EstimateCostUsd(key.Model, family, acc.UncachedIn, acc.CacheRead, acc.Output);
            result.Add(new CachedFileBucket(
                HourBucketUnixSec: key.Hour,
                Tool: AiTool.Antigravity,
                Family: family,
                RawModelId: key.Model,
                CanonicalModelName: canonical,
                ProjectName: finalProject,
                UncachedInputTokens: acc.UncachedIn,
                CacheReadTokens: acc.CacheRead,
                OutputTokens: acc.Output,
                RequestCount: acc.Requests,
                ExactCostUsd: null,
                EstimatedCostUsd: estCost,
                Provenance: DataProvenance.Exact)
            {
                SourceId = $"ag:{convKey}:{key.Hour}:{key.Model}"
            });
        }

        return result;
    }

    private IReadOnlyDictionary<string, string> LoadProjectMap(string summariesDbPath)
    {
        var sig = GetDbFileSignature(summariesDbPath);
        if (!sig.Exists)
        {
            lock (_projectMapLock)
                _projectMapCache = null;
            return EmptyProjectMap;
        }

        lock (_projectMapLock)
        {
            var cached = _projectMapCache;
            if (cached != null
                && string.Equals(cached.DbPath, summariesDbPath, StringComparison.OrdinalIgnoreCase)
                && cached.DbLength == sig.DbLength
                && cached.DbLastWriteTimeUtc == sig.DbLastWriteTimeUtc
                && cached.WalLength == sig.WalLength
                && cached.WalLastWriteTimeUtc == sig.WalLastWriteTimeUtc)
            {
                return cached.Map;
            }
        }

        var map = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        try
        {
            SafeSqliteReader.ReadWithSnapshot(summariesDbPath, conn =>
            {
                using (var cmd = conn.CreateCommand())
                {
                    cmd.CommandText = "SELECT conversation_id, workspace, project FROM conversations_fts WHERE conversation_id IS NOT NULL;";
                    try
                    {
                        using var rdr = cmd.ExecuteReader();
                        while (rdr.Read())
                        {
                            string id = rdr.IsDBNull(0) ? "" : rdr.GetString(0);
                            string ws = rdr.IsDBNull(1) ? "" : rdr.GetString(1);
                            string pr = rdr.IsDBNull(2) ? "" : rdr.GetString(2);
                            if (string.IsNullOrWhiteSpace(id)) continue;
                            string? leaf = CleanProjectLabel(pr) ?? CleanProjectLabel(ws);
                            if (!string.IsNullOrWhiteSpace(leaf))
                                map[id] = leaf;
                        }
                    }
                    catch (Exception ex)
                    {
                        Trace.WriteLine($"[AntigravityCollector] conversations_fts lookup skipped: {ex.Message}");
                    }
                }

                using (var cmd2 = conn.CreateCommand())
                {
                    cmd2.CommandText = "SELECT conversation_id, workspace_uris FROM conversation_summaries WHERE conversation_id IS NOT NULL;";
                    try
                    {
                        using var rdr2 = cmd2.ExecuteReader();
                        while (rdr2.Read())
                        {
                            string id = rdr2.IsDBNull(0) ? "" : rdr2.GetString(0);
                            if (string.IsNullOrWhiteSpace(id) || map.ContainsKey(id)) continue;
                            string uris = rdr2.IsDBNull(1) ? "" : rdr2.GetString(1);
                            string? leaf = ExtractLeafFromWorkspaceUris(uris);
                            if (!string.IsNullOrWhiteSpace(leaf))
                                map[id] = leaf;
                        }
                    }
                    catch (Exception ex)
                    {
                        Trace.WriteLine($"[AntigravityCollector] conversation_summaries lookup skipped: {ex.Message}");
                    }
                }
                return true;
            });
        }
        catch (Exception ex)
        {
            Trace.WriteLine($"[AntigravityCollector] Failed to load project map from '{summariesDbPath}': {ex.Message}");
            return map;
        }

        lock (_projectMapLock)
        {
            _projectMapCache = new ProjectMapCacheEntry(
                summariesDbPath,
                sig.DbLength,
                sig.DbLastWriteTimeUtc,
                sig.WalLength,
                sig.WalLastWriteTimeUtc,
                map);
        }

        return map;
    }

    private static (bool Exists, long DbLength, DateTime DbLastWriteTimeUtc, long WalLength, DateTime WalLastWriteTimeUtc) GetDbFileSignature(string dbPath)
    {
        if (string.IsNullOrWhiteSpace(dbPath) || !File.Exists(dbPath))
            return (false, 0L, DateTime.MinValue, 0L, DateTime.MinValue);

        var dbInfo = new FileInfo(dbPath);
        long dbLen = dbInfo.Length;
        DateTime dbWrite = dbInfo.LastWriteTimeUtc;

        long walLen = 0L;
        DateTime walWrite = DateTime.MinValue;
        string walPath = dbPath + "-wal";
        if (File.Exists(walPath))
        {
            var walInfo = new FileInfo(walPath);
            walLen = walInfo.Length;
            walWrite = walInfo.LastWriteTimeUtc;
        }

        return (true, dbLen, dbWrite, walLen, walWrite);
    }

    private sealed record ProjectMapCacheEntry(
        string DbPath,
        long DbLength,
        DateTime DbLastWriteTimeUtc,
        long WalLength,
        DateTime WalLastWriteTimeUtc,
        Dictionary<string, string> Map);

    private static string? TryGetConversationId(string transcriptPath)
    {
        try
        {
            // ...\brain\<convId>\.system_generated\logs\transcript.jsonl
            var logsDir = Directory.GetParent(transcriptPath);
            var sysGenDir = logsDir?.Parent;
            var convDir = sysGenDir?.Parent;
            return convDir?.Name;
        }
        catch
        {
            return null;
        }
    }

    private static string? TryExtractWorkspaceLeaf(string line)
    {
        try
        {
            using var doc = JsonDocument.Parse(line);
            if (!doc.RootElement.TryGetProperty("content", out var contentEl)) return null;
            string content = contentEl.GetString() ?? "";
            int idx = content.IndexOf("Active Workspaces:", StringComparison.OrdinalIgnoreCase);
            if (idx < 0) return null;
            string tail = content[idx..];
            foreach (var rawLine in tail.Split('\n').Take(8))
            {
                string trimmed = rawLine.Trim().TrimStart('-', '*').Trim();
                if (trimmed.Contains(":\\", StringComparison.Ordinal) || trimmed.StartsWith("/", StringComparison.Ordinal))
                {
                    return CleanProjectLabel(trimmed);
                }
            }
        }
        catch
        {
        }
        return null;
    }

    private static string? ExtractLeafFromWorkspaceUris(string urisJson)
    {
        if (string.IsNullOrWhiteSpace(urisJson)) return null;
        try
        {
            using var doc = JsonDocument.Parse(urisJson);
            if (doc.RootElement.ValueKind == JsonValueKind.Array && doc.RootElement.GetArrayLength() > 0)
            {
                string? raw = doc.RootElement[0].GetString();
                return CleanProjectLabel(raw);
            }
        }
        catch
        {
            return CleanProjectLabel(urisJson);
        }
        return null;
    }

    private static string? CleanProjectLabel(string? raw)
    {
        if (string.IsNullOrWhiteSpace(raw)) return null;
        string s = Uri.UnescapeDataString(raw.Trim()).Replace("file:///", "").Replace("file://", "").TrimEnd('/', '\\');
        if (string.IsNullOrWhiteSpace(s)) return null;
        int slash = Math.Max(s.LastIndexOf('/'), s.LastIndexOf('\\'));
        string leaf = slash >= 0 && slash < s.Length - 1 ? s[(slash + 1)..] : s;
        if (string.IsNullOrWhiteSpace(leaf) || leaf.Equals(Environment.UserName, StringComparison.OrdinalIgnoreCase))
            return null;
        return leaf;
    }

    private static long GetLong(JsonElement el, string prop)
        => el.TryGetProperty(prop, out var v) && v.ValueKind == JsonValueKind.Number ? Math.Max(0L, v.GetInt64()) : 0L;

    private sealed class BucketAcc
    {
        public long UncachedIn;
        public long CacheRead;
        public long Output;
        public int Requests;
    }
}
