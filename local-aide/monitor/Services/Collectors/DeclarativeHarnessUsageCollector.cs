using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services.Collectors;

/// <summary>
/// Declarative multi-harness usage collector driven directly by embedded <c>harnesses.json</c> v2
/// <c>usageSources</c>. Covers Anthropic Claude Code JSONL (with streaming <c>message.id</c>
/// deduplication, 1.25x cache write pricing, <c>costUSD</c>, and encoded project path decoding),
/// OpenAI Codex CLI JSONL, Cursor SQLite, Cline / Roo Code / Kilo Code <c>ui_messages.json</c>,
/// OpenCode message JSON, Continue sessions, Aider analytics, Zed SQLite multi-path, VS Code chat
/// sessions, standalone Gemini CLI JSON, and Windsurf honest unavailable fallback.
/// (Antigravity remains handled by its dedicated collector so zero double-counting occurs.)
/// </summary>
public sealed class DeclarativeHarnessUsageCollector : IUsageCollector
{
    private static readonly Regex EncodedWindowsPathRx = new(
        @"^[A-Za-z]--(.+)$",
        RegexOptions.Compiled);

    private static readonly Regex EncodedUnixPathRx = new(
        @"^-(?:Users|home|mnt|var|opt|root|workspace|workspaces|srv|tmp)-(.+)$",
        RegexOptions.IgnoreCase | RegexOptions.Compiled);

    private static readonly string[] ProjectPathAnchors =
    {
        "projects", "project", "repos", "repo", "workspaces", "workspace",
        "work", "code", "src", "dev", "git", "github", "gitlab",
        "scratch", "desktop", "documents", "downloads"
    };

    private sealed class ClaudeUsageAcc
    {
        public string SourceId = "";
        public DateTimeOffset TimestampUtc;
        public string Model = "";
        public string Cwd = "";
        public long InTok;
        public long CacheCreate;
        public long CacheRead;
        public long OutTok;
        public decimal? ExactCostUsd;
    }

    private readonly HarnessRegistryService _registry;
    private readonly ModelPricingService _pricing;
    private readonly ConcurrentDictionary<string, (long SigA, long SigB, IReadOnlyList<UsageRecord> Records)> _fileCache =
        new(StringComparer.OrdinalIgnoreCase);

    public string Name => "Declarative Harnesses";

    public DeclarativeHarnessUsageCollector(
        HarnessRegistryService registry,
        ModelPricingService? pricing = null)
    {
        _registry = registry ?? throw new ArgumentNullException(nameof(registry));
        _pricing = pricing ?? new ModelPricingService();
    }

    public void ClearCache() => _fileCache.Clear();

    public Task<CollectResult> CollectAsync(
        AppSettings settings,
        IncrementalCacheStore cache,
        CancellationToken ct)
    {
        var records = new List<UsageRecord>();
        var warnings = new List<string>();
        var seenCacheKeys = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        var doc = _registry.LoadRegistry();
        var optedOut = _registry.GetOptedOutHarnessIds();
        foreach (var harness in doc.Harnesses)
        {
            ct.ThrowIfCancellationRequested();
            if (optedOut.Contains(harness.Id))
                continue;
            if (harness.UsageSources == null || harness.UsageSources.Count == 0)
                continue;

            string detectedDir = ResolveDetectedDir(harness);
            foreach (var src in harness.UsageSources)
            {
                ct.ThrowIfCancellationRequested();
                string kind = (src.Kind ?? "").Trim().ToLowerInvariant();
                // Antigravity has a dedicated collector already wired in CloudTelemetryCoordinator
                if (kind == "antigravity-transcripts")
                    continue;

                string resolvedPath = _registry.ExpandPathTemplate(src.Path, detectedDir);
                if (string.IsNullOrWhiteSpace(resolvedPath)) continue;

                try
                {
                    switch (kind)
                    {
                        case "claude-jsonl":
                            CollectClaudeJsonl(harness, resolvedPath, records, seenCacheKeys, ct);
                            break;
                        case "codex-jsonl":
                            CollectCodexJsonl(harness, resolvedPath, records, seenCacheKeys, ct);
                            break;
                        case "cline-tasks":
                            CollectClineTasks(harness, resolvedPath, records, seenCacheKeys, ct);
                            break;
                        case "opencode-json":
                            CollectOpenCodeMessages(harness, resolvedPath, records, seenCacheKeys, ct);
                            break;
                        case "continue-sessions":
                            CollectContinueSessions(harness, resolvedPath, records, seenCacheKeys, ct);
                            break;
                        case "aider-analytics":
                            CollectAiderAnalytics(harness, resolvedPath, records, seenCacheKeys, ct);
                            break;
                        case "vscode-chat-sessions":
                            CollectVsCodeChatSessions(harness, resolvedPath, records, seenCacheKeys, ct);
                            break;
                        case "cursor-vscdb":
                            CollectCursorVscdb(harness, resolvedPath, records, seenCacheKeys);
                            break;
                        case "zed-sqlite":
                            CollectZedSqlite(harness, resolvedPath, records, seenCacheKeys);
                            break;
                        case "gemini-cli-json":
                            CollectGeminiCliSessions(harness, resolvedPath, records, seenCacheKeys, ct);
                            break;
                        case "windsurf-metadata":
                            // Honest metadata-only: Cascade .pb files are encrypted; NEVER fabricate tokens.
                            break;
                    }
                }
                catch (OperationCanceledException) { throw; }
                catch (Exception ex)
                {
                    warnings.Add($"{harness.DisplayName} ({kind}): {ex.Message}");
                }
            }
        }

        foreach (string cachedKey in _fileCache.Keys)
        {
            if (!seenCacheKeys.Contains(cachedKey))
                _fileCache.TryRemove(cachedKey, out _);
        }

        return Task.FromResult(new CollectResult(records, warnings));
    }

    private string ResolveDetectedDir(HarnessDescriptor h)
    {
        foreach (string p in h.DetectPaths ?? Array.Empty<string>())
        {
            string expanded = _registry.ExpandPathTemplate(p, "");
            if (Directory.Exists(expanded)) return expanded;
        }
        return (h.DetectPaths != null && h.DetectPaths.Length > 0)
            ? _registry.ExpandPathTemplate(h.DetectPaths[0], "")
            : "";
    }

    /// <summary>
    /// Decodes Claude Code's encoded project directory names (e.g. <c>C--Users-dev-projects-myrepo</c> -> <c>myrepo</c>,
    /// <c>-Users-alice-code-api-server</c> -> <c>api-server</c>), always preferring explicit JSON <c>cwd</c> when present.
    /// </summary>
    public static string DecodeClaudeProjectName(string? encodedDirName, string? explicitCwd)
    {
        if (!string.IsNullOrWhiteSpace(explicitCwd))
        {
            string trimmedCwd = explicitCwd.Trim().TrimEnd('\\', '/');
            string leaf = Path.GetFileName(trimmedCwd);
            if (!string.IsNullOrWhiteSpace(leaf))
                return leaf;
        }

        string raw = (encodedDirName ?? string.Empty).Trim();
        if (string.IsNullOrEmpty(raw))
            return "Claude Code";

        string? remainder = null;
        var winMatch = EncodedWindowsPathRx.Match(raw);
        if (winMatch.Success)
        {
            remainder = winMatch.Groups[1].Value;
        }
        else
        {
            var unixMatch = EncodedUnixPathRx.Match(raw);
            if (unixMatch.Success)
                remainder = unixMatch.Groups[1].Value;
        }

        // Plain non-encoded directory name (e.g. "demo-repo")
        if (remainder == null)
            return raw;

        remainder = remainder.Trim('-');
        if (string.IsNullOrEmpty(remainder))
            return raw;

        // Check for the LAST occurrence of common workspace container anchors (e.g. -projects-, -repos-, -code-, -scratch-)
        int bestAfterIdx = -1;
        string lowerRem = remainder.ToLowerInvariant();
        foreach (string anchor in ProjectPathAnchors)
        {
            string token = "-" + anchor + "-";
            int idx = lowerRem.LastIndexOf(token, StringComparison.Ordinal);
            if (idx >= 0)
            {
                int after = idx + token.Length;
                if (after > bestAfterIdx && after < remainder.Length)
                    bestAfterIdx = after;
            }
            else if (lowerRem.StartsWith(anchor + "-", StringComparison.Ordinal))
            {
                int after = anchor.Length + 1;
                if (after > bestAfterIdx && after < remainder.Length)
                    bestAfterIdx = after;
            }
        }

        if (bestAfterIdx >= 0)
        {
            string candidate = remainder[bestAfterIdx..].Trim('-');
            if (!string.IsNullOrEmpty(candidate))
                return candidate;
        }

        // Strip leading Users-<username>- or home-<username>- if present
        string[] segs = remainder.Split('-', StringSplitOptions.RemoveEmptyEntries);
        if (segs.Length >= 3 && (segs[0].Equals("users", StringComparison.OrdinalIgnoreCase)
            || segs[0].Equals("home", StringComparison.OrdinalIgnoreCase)))
        {
            return string.Join('-', segs.Skip(2));
        }
        if (winMatch.Success == false && segs.Length >= 2)
        {
            // Unix match already consumed Users/home; segs[0] is username
            return string.Join('-', segs.Skip(1));
        }

        return segs.Length > 0 ? segs[^1] : raw;
    }

    private void CollectClaudeJsonl(HarnessDescriptor h, string rootDir, List<UsageRecord> output, HashSet<string> seenCacheKeys, CancellationToken ct)
    {
        if (!Directory.Exists(rootDir)) return;
        foreach (string file in EnumerateRecentFiles(rootDir, "*.jsonl", maxFiles: 120))
        {
            ct.ThrowIfCancellationRequested();
            var recs = GetOrParseFile(file, seenCacheKeys, () => ParseClaudeJsonlFile(file, h.Id, _pricing, ct));
            output.AddRange(recs);
        }
    }

    public static IReadOnlyList<UsageRecord> ParseClaudeJsonlFile(
        string filePath,
        string harnessId,
        ModelPricingService pricing,
        CancellationToken ct = default)
    {
        var tool = ModelNormalizer.HarnessIdToAiTool(harnessId);
        string dirName = Path.GetFileName(Path.GetDirectoryName(filePath) ?? "") ?? "";
        string fileCwd = "";
        var byKey = new Dictionary<string, ClaudeUsageAcc>(StringComparer.Ordinal);
        var order = new List<string>();
        int lineNum = 0;

        foreach (string line in SafeReadLines(filePath))
        {
            ct.ThrowIfCancellationRequested();
            lineNum++;
            if (string.IsNullOrWhiteSpace(line)) continue;

            bool hasUsage = line.Contains("\"usage\"", StringComparison.Ordinal);
            if (!hasUsage)
            {
                if (!string.IsNullOrEmpty(fileCwd)) continue;
                if (!line.Contains("\"cwd\"", StringComparison.Ordinal)) continue;
            }

            try
            {
                using var doc = JsonDocument.Parse(line);
                var root = doc.RootElement;
                if (root.ValueKind != JsonValueKind.Object) continue;

                string lineCwd = GetString(root, "cwd");
                if (!string.IsNullOrWhiteSpace(lineCwd))
                    fileCwd = lineCwd;

                if (!hasUsage) continue;
                if (!root.TryGetProperty("message", out var msg) || msg.ValueKind != JsonValueKind.Object) continue;
                if (!msg.TryGetProperty("usage", out var usage) || usage.ValueKind != JsonValueKind.Object) continue;

                long inTok = GetInt64(usage, "input_tokens");
                long cacheCreate = GetInt64(usage, "cache_creation_input_tokens");
                if (cacheCreate == 0 && usage.TryGetProperty("cache_creation", out var ccObj) && ccObj.ValueKind == JsonValueKind.Object)
                {
                    cacheCreate = GetInt64(ccObj, "ephemeral_5m_input_tokens") + GetInt64(ccObj, "ephemeral_1h_input_tokens");
                }
                long cacheRead = GetInt64(usage, "cache_read_input_tokens");
                long outTok = GetInt64(usage, "output_tokens");
                if (inTok + cacheCreate + cacheRead + outTok <= 0) continue;

                string model = GetString(msg, "model");
                if (string.Equals(model, "<synthetic>", StringComparison.OrdinalIgnoreCase)) continue;

                var ts = ParseTimestamp(GetString(root, "timestamp"), filePath);
                decimal? costUsd = TryGetDecimal(root, "costUSD") ?? TryGetDecimal(root, "cost_usd");
                if (costUsd.HasValue && costUsd.Value < 0m) costUsd = null;

                string msgId = GetString(msg, "id");
                string uuid = GetString(root, "uuid");
                string key;
                string srcId;
                if (!string.IsNullOrWhiteSpace(msgId))
                {
                    key = $"msg:{msgId}";
                    srcId = $"claude:{msgId}";
                }
                else if (!string.IsNullOrWhiteSpace(uuid))
                {
                    key = $"uuid:{uuid}";
                    srcId = $"claude:{uuid}";
                }
                else
                {
                    key = $"line:{lineNum}";
                    srcId = $"claude:{Path.GetFileName(filePath)}:{lineNum}";
                }

                string effectiveCwd = !string.IsNullOrWhiteSpace(lineCwd) ? lineCwd : fileCwd;
                if (!byKey.TryGetValue(key, out var acc))
                {
                    acc = new ClaudeUsageAcc
                    {
                        SourceId = srcId,
                        TimestampUtc = ts,
                        Model = model,
                        Cwd = effectiveCwd,
                        InTok = inTok,
                        CacheCreate = cacheCreate,
                        CacheRead = cacheRead,
                        OutTok = outTok,
                        ExactCostUsd = costUsd
                    };
                    byKey[key] = acc;
                    order.Add(key);
                }
                else
                {
                    // Streamed assistant chunks share the same message.id; keep max/final token counts.
                    if (ts > acc.TimestampUtc) acc.TimestampUtc = ts;
                    if (!string.IsNullOrWhiteSpace(model)) acc.Model = model;
                    if (!string.IsNullOrWhiteSpace(effectiveCwd)) acc.Cwd = effectiveCwd;
                    acc.InTok = Math.Max(acc.InTok, inTok);
                    acc.CacheCreate = Math.Max(acc.CacheCreate, cacheCreate);
                    acc.CacheRead = Math.Max(acc.CacheRead, cacheRead);
                    acc.OutTok = Math.Max(acc.OutTok, outTok);
                    if (costUsd.HasValue)
                    {
                        acc.ExactCostUsd = acc.ExactCostUsd.HasValue
                            ? Math.Max(acc.ExactCostUsd.Value, costUsd.Value)
                            : costUsd.Value;
                    }
                }
            }
            catch { }
        }

        var result = new List<UsageRecord>(order.Count);
        foreach (string key in order)
        {
            var acc = byKey[key];
            if (acc.InTok + acc.CacheCreate + acc.CacheRead + acc.OutTok <= 0) continue;
            string project = DecodeClaudeProjectName(dirName, acc.Cwd);
            result.Add(BuildRecordStatic(
                pricing,
                harnessId,
                tool,
                acc.TimestampUtc,
                acc.Model,
                project,
                acc.InTok,
                acc.CacheCreate,
                acc.CacheRead,
                acc.OutTok,
                acc.ExactCostUsd,
                DataProvenance.Exact,
                acc.SourceId));
        }

        return result;
    }

    private void CollectCodexJsonl(HarnessDescriptor h, string rootDir, List<UsageRecord> output, HashSet<string> seenCacheKeys, CancellationToken ct)
    {
        if (!Directory.Exists(rootDir)) return;
        var tool = ModelNormalizer.HarnessIdToAiTool(h.Id);
        foreach (string file in EnumerateRecentFiles(rootDir, "*.jsonl", maxFiles: 120))
        {
            ct.ThrowIfCancellationRequested();
            var recs = GetOrParseFile(file, seenCacheKeys, () => ParseCodexJsonlFile(file, h.Id, tool, _pricing, ct));
            output.AddRange(recs);
        }
    }

    private static IReadOnlyList<UsageRecord> ParseCodexJsonlFile(
        string filePath,
        string harnessId,
        AiTool tool,
        ModelPricingService pricing,
        CancellationToken ct)
    {
        var result = new List<UsageRecord>();
        string currentModel = "gpt-5-codex";
        string project = "Codex CLI";
        string sessionId = Path.GetFileNameWithoutExtension(filePath);
        (long In, long Cached, long Out, long Reason) lastTotalSig = (-1, -1, -1, -1);
        int turnIdx = 0;

        foreach (string line in SafeReadLines(filePath))
        {
            ct.ThrowIfCancellationRequested();
            if (string.IsNullOrWhiteSpace(line)) continue;
            if (!line.Contains("token_count", StringComparison.OrdinalIgnoreCase)
                && !line.Contains("session_meta", StringComparison.OrdinalIgnoreCase)
                && !line.Contains("\"cwd\"", StringComparison.Ordinal)
                && !line.Contains("\"model\"", StringComparison.Ordinal))
                continue;
            try
            {
                using var doc = JsonDocument.Parse(line);
                var root = doc.RootElement;
                if (root.ValueKind != JsonValueKind.Object) continue;
                string evType = GetString(root, "type");
                if (!root.TryGetProperty("payload", out var payload) || payload.ValueKind != JsonValueKind.Object)
                    continue;

                if (string.Equals(evType, "session_meta", StringComparison.OrdinalIgnoreCase))
                {
                    string sid = GetString(payload, "id");
                    if (!string.IsNullOrWhiteSpace(sid)) sessionId = sid;
                }

                string pm = GetString(payload, "model");
                if (!string.IsNullOrWhiteSpace(pm)) currentModel = pm;
                string cwd = GetString(payload, "cwd");
                if (!string.IsNullOrWhiteSpace(cwd))
                {
                    string leaf = Path.GetFileName(cwd.TrimEnd('\\', '/'));
                    if (!string.IsNullOrWhiteSpace(leaf)) project = leaf;
                }

                if (string.Equals(evType, "event_msg", StringComparison.OrdinalIgnoreCase)
                    && string.Equals(GetString(payload, "type"), "token_count", StringComparison.OrdinalIgnoreCase)
                    && payload.TryGetProperty("info", out var info) && info.ValueKind == JsonValueKind.Object
                    && info.TryGetProperty("last_token_usage", out var lastUsage) && lastUsage.ValueKind == JsonValueKind.Object)
                {
                    string infoModel = GetString(info, "model");
                    if (!string.IsNullOrWhiteSpace(infoModel)) currentModel = infoModel;

                    // Deduplicate repeated status token_count emissions that carry identical cumulative total_token_usage
                    if (info.TryGetProperty("total_token_usage", out var totUsage) && totUsage.ValueKind == JsonValueKind.Object)
                    {
                        var curSig = (
                            GetInt64(totUsage, "input_tokens"),
                            GetInt64(totUsage, "cached_input_tokens"),
                            GetInt64(totUsage, "output_tokens"),
                            GetInt64(totUsage, "reasoning_output_tokens"));
                        if (curSig.Item1 + curSig.Item2 + curSig.Item3 + curSig.Item4 > 0 && curSig == lastTotalSig)
                            continue;
                        lastTotalSig = curSig;
                    }

                    long totalIn = GetInt64(lastUsage, "input_tokens");
                    long cachedIn = GetInt64(lastUsage, "cached_input_tokens");
                    long outTok = GetInt64(lastUsage, "output_tokens") + GetInt64(lastUsage, "reasoning_output_tokens");
                    long uncachedIn = Math.Max(0, totalIn - cachedIn);
                    if (uncachedIn + cachedIn + outTok <= 0) continue;

                    decimal? exactCost = TryGetDecimal(info, "cost_usd") ?? TryGetDecimal(payload, "cost_usd");
                    var ts = ParseTimestamp(GetString(root, "timestamp"), filePath);
                    turnIdx++;
                    string srcId = $"codex:{sessionId}:{turnIdx}";
                    result.Add(BuildRecordStatic(
                        pricing, harnessId, tool, ts, currentModel, project,
                        uncachedIn, 0, cachedIn, outTok, exactCost, DataProvenance.Exact, srcId));
                }
            }
            catch { }
        }

        return result;
    }

    private void CollectClineTasks(HarnessDescriptor h, string tasksDir, List<UsageRecord> output, HashSet<string> seenCacheKeys, CancellationToken ct)
    {
        if (!Directory.Exists(tasksDir)) return;
        var tool = ModelNormalizer.HarnessIdToAiTool(h.Id);
        foreach (string taskDir in Directory.EnumerateDirectories(tasksDir).OrderByDescending(Directory.GetLastWriteTimeUtc).Take(80))
        {
            ct.ThrowIfCancellationRequested();
            string uiPath = Path.Combine(taskDir, "ui_messages.json");
            if (!File.Exists(uiPath)) continue;
            string taskId = Path.GetFileName(taskDir);

            var recs = GetOrParseFile(uiPath, seenCacheKeys, () =>
            {
                var list = new List<UsageRecord>();
                try
                {
                    using var doc = JsonDocument.Parse(File.ReadAllText(uiPath, Encoding.UTF8));
                    if (doc.RootElement.ValueKind != JsonValueKind.Array) return list;
                    string project = TryReadClineTaskProject(taskDir) ?? h.DisplayName;
                    int idx = 0;
                    foreach (var item in doc.RootElement.EnumerateArray())
                    {
                        idx++;
                        string say = GetString(item, "say");
                        if (!string.Equals(say, "api_req_started", StringComparison.OrdinalIgnoreCase)) continue;
                        string text = GetString(item, "text");
                        if (string.IsNullOrWhiteSpace(text) || !text.TrimStart().StartsWith('{')) continue;

                        try
                        {
                            using var payloadDoc = JsonDocument.Parse(text);
                            var p = payloadDoc.RootElement;
                            long inTok = GetInt64(p, "tokensIn");
                            long outTok = GetInt64(p, "tokensOut");
                            long cacheRead = GetInt64(p, "cacheReads");
                            long cacheWrite = GetInt64(p, "cacheWrites");
                            if (inTok + cacheWrite + cacheRead + outTok <= 0) continue;

                            decimal? exactCost = TryGetDecimal(p, "cost");
                            string model = GetString(p, "model");
                            if (string.IsNullOrWhiteSpace(model)) model = GetString(p, "apiProtocol");
                            var ts = item.TryGetProperty("ts", out var tsEl) && tsEl.TryGetInt64(out long ms) && ms > 0
                                ? DateTimeOffset.FromUnixTimeMilliseconds(ms)
                                : new DateTimeOffset(File.GetLastWriteTimeUtc(uiPath), TimeSpan.Zero);

                            string srcId = $"{h.Id}:{taskId}:{idx}";
                            list.Add(BuildRecord(h.Id, tool, ts, model, project, inTok, cacheWrite, cacheRead, outTok, exactCost, DataProvenance.Exact, srcId));
                        }
                        catch { }
                    }
                }
                catch { }
                return list;
            });
            output.AddRange(recs);
        }
    }

    private void CollectOpenCodeMessages(HarnessDescriptor h, string msgRoot, List<UsageRecord> output, HashSet<string> seenCacheKeys, CancellationToken ct)
    {
        if (!Directory.Exists(msgRoot)) return;
        var tool = ModelNormalizer.HarnessIdToAiTool(h.Id);
        foreach (string file in EnumerateRecentFiles(msgRoot, "*.json", maxFiles: 200))
        {
            ct.ThrowIfCancellationRequested();
            var recs = GetOrParseFile(file, seenCacheKeys, () =>
            {
                var list = new List<UsageRecord>();
                try
                {
                    using var doc = JsonDocument.Parse(File.ReadAllText(file, Encoding.UTF8));
                    var root = doc.RootElement;
                    if (!root.TryGetProperty("tokens", out var tok) || tok.ValueKind != JsonValueKind.Object) return list;

                    long inTok = GetInt64(tok, "input");
                    long outTok = GetInt64(tok, "output") + GetInt64(tok, "reasoning");
                    long cacheRead = 0;
                    long cacheWrite = 0;
                    if (tok.TryGetProperty("cache", out var cObj) && cObj.ValueKind == JsonValueKind.Object)
                    {
                        cacheRead = GetInt64(cObj, "read");
                        cacheWrite = GetInt64(cObj, "write");
                    }
                    if (inTok + cacheWrite + cacheRead + outTok <= 0) return list;

                    string model = GetString(root, "modelID");
                    if (string.IsNullOrWhiteSpace(model)) model = GetString(root, "model");
                    decimal? exactCost = TryGetDecimal(root, "cost");
                    string project = "OpenCode";
                    if (root.TryGetProperty("path", out var pObj) && pObj.ValueKind == JsonValueKind.Object)
                    {
                        string cwd = GetString(pObj, "cwd");
                        if (!string.IsNullOrWhiteSpace(cwd))
                        {
                            string leaf = Path.GetFileName(cwd.TrimEnd('\\', '/'));
                            if (!string.IsNullOrWhiteSpace(leaf)) project = leaf;
                        }
                    }

                    var ts = new DateTimeOffset(File.GetLastWriteTimeUtc(file), TimeSpan.Zero);
                    if (root.TryGetProperty("time", out var tObj) && tObj.ValueKind == JsonValueKind.Object
                        && tObj.TryGetProperty("created", out var cr) && cr.TryGetInt64(out long crMs) && crMs > 0)
                    {
                        ts = DateTimeOffset.FromUnixTimeMilliseconds(crMs);
                    }

                    string id = GetString(root, "id");
                    string srcId = $"opencode:{(string.IsNullOrEmpty(id) ? Path.GetFileName(file) : id)}";
                    list.Add(BuildRecord(h.Id, tool, ts, model, project, inTok, cacheWrite, cacheRead, outTok, exactCost, DataProvenance.Exact, srcId));
                }
                catch { }
                return list;
            });
            output.AddRange(recs);
        }
    }

    private void CollectContinueSessions(HarnessDescriptor h, string sessDir, List<UsageRecord> output, HashSet<string> seenCacheKeys, CancellationToken ct)
    {
        if (!Directory.Exists(sessDir)) return;
        var tool = ModelNormalizer.HarnessIdToAiTool(h.Id);
        foreach (string file in EnumerateRecentFiles(sessDir, "*.json", maxFiles: 80))
        {
            ct.ThrowIfCancellationRequested();
            var recs = GetOrParseFile(file, seenCacheKeys, () =>
            {
                var list = new List<UsageRecord>();
                try
                {
                    using var doc = JsonDocument.Parse(File.ReadAllText(file, Encoding.UTF8));
                    var root = doc.RootElement;
                    if (!root.TryGetProperty("history", out var hist) || hist.ValueKind != JsonValueKind.Array) return list;
                    string wsDir = GetString(root, "workspaceDirectory");
                    string title = GetString(root, "title");
                    string project = !string.IsNullOrWhiteSpace(wsDir)
                        ? (Path.GetFileName(wsDir.TrimEnd('\\', '/')) ?? "Continue")
                        : (!string.IsNullOrWhiteSpace(title) ? title : "Continue");
                    var fileTs = new DateTimeOffset(File.GetLastWriteTimeUtc(file), TimeSpan.Zero);

                    int idx = 0;
                    foreach (var entry in hist.EnumerateArray())
                    {
                        idx++;
                        if (!entry.TryGetProperty("message", out var msg) || msg.ValueKind != JsonValueKind.Object) continue;
                        if (!msg.TryGetProperty("usage", out var usage) || usage.ValueKind != JsonValueKind.Object) continue;
                        long inTok = GetInt64(usage, "promptTokens") + GetInt64(usage, "input_tokens");
                        long cacheWrite = GetInt64(usage, "cache_creation_input_tokens");
                        long outTok = GetInt64(usage, "completionTokens") + GetInt64(usage, "output_tokens");
                        long cacheRead = GetInt64(usage, "cache_read_input_tokens");
                        if (inTok + cacheWrite + cacheRead + outTok <= 0) continue;

                        string model = GetString(entry, "modelTitle");
                        if (string.IsNullOrWhiteSpace(model)) model = GetString(msg, "model");
                        list.Add(BuildRecord(h.Id, tool, fileTs, model, project, inTok, cacheWrite, cacheRead, outTok, null, DataProvenance.Estimated, $"continue:{Path.GetFileName(file)}:{idx}"));
                    }
                }
                catch { }
                return list;
            });
            output.AddRange(recs);
        }
    }

    private void CollectAiderAnalytics(HarnessDescriptor h, string filePath, List<UsageRecord> output, HashSet<string> seenCacheKeys, CancellationToken ct)
    {
        if (!File.Exists(filePath)) return;
        var tool = ModelNormalizer.HarnessIdToAiTool(h.Id);
        var recs = GetOrParseFile(filePath, seenCacheKeys, () =>
        {
            var list = new List<UsageRecord>();
            int lineNum = 0;
            foreach (string line in SafeReadLines(filePath))
            {
                ct.ThrowIfCancellationRequested();
                lineNum++;
                if (string.IsNullOrWhiteSpace(line)) continue;
                if (!line.Contains("\"prompt_tokens\"", StringComparison.Ordinal)
                    && !line.Contains("\"completion_tokens\"", StringComparison.Ordinal)
                    && !line.Contains("\"cache_read_tokens\"", StringComparison.Ordinal)
                    && !line.Contains("\"cache_write_tokens\"", StringComparison.Ordinal))
                    continue;
                try
                {
                    using var doc = JsonDocument.Parse(line);
                    var root = doc.RootElement;
                    if (!root.TryGetProperty("properties", out var props) || props.ValueKind != JsonValueKind.Object) continue;
                    long inTok = GetInt64(props, "prompt_tokens");
                    long outTok = GetInt64(props, "completion_tokens");
                    long cacheRead = GetInt64(props, "cache_read_tokens");
                    long cacheWrite = GetInt64(props, "cache_write_tokens");
                    if (inTok + cacheWrite + cacheRead + outTok <= 0) continue;

                    string model = GetString(props, "main_model");
                    decimal? exactCost = TryGetDecimal(props, "cost");
                    var ts = ParseTimestamp(GetString(root, "time"), filePath);
                    list.Add(BuildRecord(h.Id, tool, ts, model, "Aider", inTok, cacheWrite, cacheRead, outTok, exactCost, DataProvenance.Exact, $"aider:{lineNum}"));
                }
                catch { }
            }
            return list;
        });
        output.AddRange(recs);
    }

    private void CollectVsCodeChatSessions(HarnessDescriptor h, string wsRoot, List<UsageRecord> output, HashSet<string> seenCacheKeys, CancellationToken ct)
    {
        if (!Directory.Exists(wsRoot)) return;
        var tool = ModelNormalizer.HarnessIdToAiTool(h.Id);
        foreach (string file in EnumerateRecentFiles(wsRoot, "*.json", maxFiles: 80, dirFilter: "chatSessions"))
        {
            ct.ThrowIfCancellationRequested();
            var recs = GetOrParseFile(file, seenCacheKeys, () =>
            {
                var list = new List<UsageRecord>();
                try
                {
                    using var doc = JsonDocument.Parse(File.ReadAllText(file, Encoding.UTF8));
                    var root = doc.RootElement;
                    if (!root.TryGetProperty("requests", out var reqs) || reqs.ValueKind != JsonValueKind.Array) return list;
                    string project = TryReadVsCodeWorkspaceProject(file) ?? "VS Code";
                    var ts = new DateTimeOffset(File.GetLastWriteTimeUtc(file), TimeSpan.Zero);
                    int idx = 0;
                    foreach (var req in reqs.EnumerateArray())
                    {
                        idx++;
                        if (!req.TryGetProperty("result", out var res) || res.ValueKind != JsonValueKind.Object) continue;
                        if (!res.TryGetProperty("metadata", out var meta) || meta.ValueKind != JsonValueKind.Object) continue;
                        long inTok = GetInt64(meta, "promptTokens");
                        long outTok = GetInt64(meta, "outputTokens");
                        if (inTok + outTok <= 0) continue;

                        string model = GetString(req, "modelId");
                        list.Add(BuildRecord(h.Id, tool, ts, model, project, inTok, 0, 0, outTok, null, DataProvenance.Estimated, $"vscode:{Path.GetFileName(file)}:{idx}"));
                    }
                }
                catch { }
                return list;
            });
            output.AddRange(recs);
        }
    }

    private void CollectCursorVscdb(HarnessDescriptor h, string dbPath, List<UsageRecord> output, HashSet<string> seenCacheKeys)
    {
        if (!File.Exists(dbPath)) return;
        var tool = ModelNormalizer.HarnessIdToAiTool(h.Id);
        var sig = SafeSqliteReader.GetSignatureWithWal(dbPath);
        string cacheKey = $"sqlite:cursor:{dbPath}";
        seenCacheKeys.Add(cacheKey);
        if (_fileCache.TryGetValue(cacheKey, out var cached) && cached.SigA == sig.Item1 && cached.SigB == sig.Item2)
        {
            output.AddRange(cached.Records);
            return;
        }

        var list = new List<UsageRecord>();
        SafeSqliteReader.WithSnapshotConnection(dbPath, conn =>
        {
            using var cmd = conn.CreateCommand();
            cmd.CommandText = "SELECT key, value FROM cursorDiskKV WHERE key LIKE 'bubbleId:%' LIMIT 300";
            try
            {
                using var rdr = cmd.ExecuteReader();
                while (rdr.Read())
                {
                    string key = rdr.IsDBNull(0) ? "" : rdr.GetString(0);
                    string val = rdr.IsDBNull(1) ? "" : rdr.GetString(1);
                    if (string.IsNullOrWhiteSpace(val) || !val.Contains("tokenCount", StringComparison.OrdinalIgnoreCase))
                        continue;
                    try
                    {
                        using var doc = JsonDocument.Parse(val);
                        var root = doc.RootElement;
                        if (!root.TryGetProperty("tokenCount", out var tc) || tc.ValueKind != JsonValueKind.Object) continue;
                        long inTok = GetInt64(tc, "inputTokens");
                        long cacheRead = GetInt64(tc, "cacheReadTokens");
                        long outTok = GetInt64(tc, "outputTokens");
                        if (inTok + cacheRead + outTok <= 0) continue;

                        string model = GetString(root, "modelType");
                        var ts = ParseCursorBubbleTimestamp(root, dbPath);
                        list.Add(BuildRecord(h.Id, tool, ts, model, "Cursor", inTok, 0, cacheRead, outTok, null, DataProvenance.Exact, $"cursor:{key}"));
                    }
                    catch { }
                }
            }
            catch { }
        });

        _fileCache[cacheKey] = (sig.Item1, sig.Item2, list);
        output.AddRange(list);
    }

    private void CollectZedSqlite(HarnessDescriptor h, string dbPath, List<UsageRecord> output, HashSet<string> seenCacheKeys)
    {
        if (!File.Exists(dbPath)) return;
        var tool = ModelNormalizer.HarnessIdToAiTool(h.Id);
        var sig = SafeSqliteReader.GetSignatureWithWal(dbPath);
        string cacheKey = $"sqlite:zed:{dbPath}";
        seenCacheKeys.Add(cacheKey);
        if (_fileCache.TryGetValue(cacheKey, out var cached) && cached.SigA == sig.Item1 && cached.SigB == sig.Item2)
        {
            output.AddRange(cached.Records);
            return;
        }

        var list = new List<UsageRecord>();
        SafeSqliteReader.WithSnapshotConnection(dbPath, conn =>
        {
            try
            {
                using var cmd = conn.CreateCommand();
                cmd.CommandText = "SELECT id, summary, updated_at FROM threads ORDER BY updated_at DESC LIMIT 60";
                using var rdr = cmd.ExecuteReader();
                while (rdr.Read())
                {
                    string id = rdr.IsDBNull(0) ? "" : rdr.GetValue(0)?.ToString() ?? "";
                    string summary = rdr.IsDBNull(1) ? "Zed" : rdr.GetValue(1)?.ToString() ?? "Zed";
                    string upd = rdr.IsDBNull(2) ? "" : rdr.GetValue(2)?.ToString() ?? "";
                    if (string.IsNullOrWhiteSpace(id)) continue;
                    var ts = ParseTimestamp(upd, dbPath);
                    // Only emit metadata request count (0 fabricated tokens) when Zed doesn't store token columns
                    list.Add(BuildRecord(h.Id, tool, ts, "zed-assistant", summary, 0, 0, 0, 0, null, DataProvenance.Estimated, $"zed:{id}"));
                }
            }
            catch { }
        });

        _fileCache[cacheKey] = (sig.Item1, sig.Item2, list);
        output.AddRange(list);
    }

    private void CollectGeminiCliSessions(HarnessDescriptor h, string rootDir, List<UsageRecord> output, HashSet<string> seenCacheKeys, CancellationToken ct)
    {
        if (!Directory.Exists(rootDir)) return;
        var tool = ModelNormalizer.HarnessIdToAiTool(h.Id);
        foreach (string file in EnumerateRecentFiles(rootDir, "session-*.json", maxFiles: 80))
        {
            ct.ThrowIfCancellationRequested();
            var recs = GetOrParseFile(file, seenCacheKeys, () =>
            {
                var list = new List<UsageRecord>();
                try
                {
                    using var doc = JsonDocument.Parse(File.ReadAllText(file, Encoding.UTF8));
                    var root = doc.RootElement;
                    if (!root.TryGetProperty("messages", out var msgs) || msgs.ValueKind != JsonValueKind.Array) return list;
                    string sessionId = GetString(root, "sessionId");
                    if (string.IsNullOrWhiteSpace(sessionId)) sessionId = Path.GetFileNameWithoutExtension(file);
                    string project = "Gemini CLI";
                    int idx = 0;
                    foreach (var m in msgs.EnumerateArray())
                    {
                        idx++;
                        if (!m.TryGetProperty("tokens", out var tok) || tok.ValueKind != JsonValueKind.Object) continue;
                        long inTok = GetInt64(tok, "input");
                        long cacheRead = GetInt64(tok, "cached");
                        long outTok = GetInt64(tok, "output") + GetInt64(tok, "thoughts");
                        long uncachedIn = Math.Max(0, inTok - cacheRead);
                        if (uncachedIn + cacheRead + outTok <= 0) continue;

                        string model = GetString(m, "model");
                        var ts = ParseTimestamp(GetString(m, "timestamp"), file);
                        string msgId = GetString(m, "id");
                        string srcId = $"gemini-cli:{sessionId}:{(string.IsNullOrWhiteSpace(msgId) ? idx.ToString(CultureInfo.InvariantCulture) : msgId)}";
                        list.Add(BuildRecord(h.Id, tool, ts, model, project, uncachedIn, 0, cacheRead, outTok, null, DataProvenance.Exact, srcId));
                    }
                }
                catch { }
                return list;
            });
            output.AddRange(recs);
        }
    }

    private IReadOnlyList<UsageRecord> GetOrParseFile(string filePath, HashSet<string> seenCacheKeys, Func<IReadOnlyList<UsageRecord>> parse)
    {
        seenCacheKeys.Add(filePath);
        try
        {
            var fi = new FileInfo(filePath);
            if (!fi.Exists) return Array.Empty<UsageRecord>();
            long ticks = fi.LastWriteTimeUtc.Ticks;
            long len = fi.Length;
            if (_fileCache.TryGetValue(filePath, out var cached) && cached.SigA == ticks && cached.SigB == len)
                return cached.Records;

            var parsed = parse();
            _fileCache[filePath] = (ticks, len, parsed);
            return parsed;
        }
        catch
        {
            return Array.Empty<UsageRecord>();
        }
    }

    private UsageRecord BuildRecord(
        string harnessId,
        AiTool tool,
        DateTimeOffset ts,
        string rawModel,
        string project,
        long regularInputTokens,
        long cacheCreationTokens,
        long cacheReadTokens,
        long outputTokens,
        decimal? exactCost,
        DataProvenance provenance,
        string sourceId)
        => BuildRecordStatic(
            _pricing, harnessId, tool, ts, rawModel, project,
            regularInputTokens, cacheCreationTokens, cacheReadTokens, outputTokens,
            exactCost, provenance, sourceId);

    private static UsageRecord BuildRecordStatic(
        ModelPricingService pricing,
        string harnessId,
        AiTool tool,
        DateTimeOffset ts,
        string rawModel,
        string project,
        long regularInputTokens,
        long cacheCreationTokens,
        long cacheReadTokens,
        long outputTokens,
        decimal? exactCost,
        DataProvenance provenance,
        string sourceId)
    {
        long cleanRegularIn = Math.Max(0L, regularInputTokens);
        long cleanCacheCreate = Math.Max(0L, cacheCreationTokens);
        long cleanCacheRead = Math.Max(0L, cacheReadTokens);
        long cleanOut = Math.Max(0L, outputTokens);
        long uncachedIn = cleanRegularIn + cleanCacheCreate;

        var (family, canonical) = ModelNormalizer.Normalize(rawModel, tool);
        var pricingRes = pricing.Resolve(rawModel);
        decimal estCost = pricingRes.Source != PricingSource.Unavailable
            ? ModelPricingService.EstimateCostUsd(pricingRes.Rate, cleanRegularIn, cleanCacheCreate, cleanCacheRead, cleanOut)
            : 0m;

        return new UsageRecord(
            TimestampUtc: ts,
            Tool: tool,
            Family: family,
            RawModelId: rawModel,
            CanonicalModelName: canonical,
            ProjectName: string.IsNullOrWhiteSpace(project) ? ModelNormalizer.HarnessDisplayName(harnessId, tool) : project,
            UncachedInputTokens: uncachedIn,
            CacheReadTokens: cleanCacheRead,
            OutputTokens: cleanOut,
            RequestCount: 1,
            ExactCostUsd: exactCost,
            EstimatedCostUsd: exactCost ?? estCost,
            Provenance: provenance,
            SourceId: sourceId,
            HarnessId: harnessId);
    }

    private static string? TryReadClineTaskProject(string taskDir)
    {
        try
        {
            string metaPath = Path.Combine(taskDir, "task_metadata.json");
            if (!File.Exists(metaPath)) return null;
            using var doc = JsonDocument.Parse(File.ReadAllText(metaPath, Encoding.UTF8));
            if (doc.RootElement.TryGetProperty("files_in_context", out var files) && files.ValueKind == JsonValueKind.Array)
            {
                foreach (var f in files.EnumerateArray())
                {
                    string p = GetString(f, "path");
                    if (!string.IsNullOrWhiteSpace(p) && p.Length >= 3 && p[1] == ':')
                    {
                        string? dir = Path.GetDirectoryName(p);
                        if (!string.IsNullOrWhiteSpace(dir))
                        {
                            string leaf = Path.GetFileName(dir.TrimEnd('\\', '/'));
                            if (!string.IsNullOrWhiteSpace(leaf)) return leaf;
                        }
                    }
                }
            }
        }
        catch { }
        return null;
    }

    private static string? TryReadVsCodeWorkspaceProject(string chatSessionFile)
    {
        try
        {
            string? chatDir = Path.GetDirectoryName(chatSessionFile);
            string? wsHashDir = chatDir != null ? Path.GetDirectoryName(chatDir) : null;
            if (string.IsNullOrWhiteSpace(wsHashDir)) return null;
            string wsJson = Path.Combine(wsHashDir, "workspace.json");
            if (!File.Exists(wsJson)) return null;
            using var doc = JsonDocument.Parse(File.ReadAllText(wsJson, Encoding.UTF8));
            string folder = GetString(doc.RootElement, "folder");
            if (string.IsNullOrWhiteSpace(folder)) return null;
            string parsed = WorkspacePathUtils.ParseWorkspacePath(folder);
            string leaf = Path.GetFileName(parsed.TrimEnd('\\', '/'));
            return string.IsNullOrWhiteSpace(leaf) ? null : leaf;
        }
        catch { return null; }
    }

    private static DateTimeOffset ParseCursorBubbleTimestamp(JsonElement root, string fallbackDbPath)
    {
        if (root.TryGetProperty("createdAt", out var cEl))
        {
            if (cEl.ValueKind == JsonValueKind.Number && cEl.TryGetInt64(out long ms) && ms > 0)
                return ms > 10_000_000_000L ? DateTimeOffset.FromUnixTimeMilliseconds(ms) : DateTimeOffset.FromUnixTimeSeconds(ms);
            if (cEl.ValueKind == JsonValueKind.String)
                return ParseTimestamp(cEl.GetString() ?? "", fallbackDbPath);
        }
        if (root.TryGetProperty("timestamp", out var tEl) && tEl.ValueKind == JsonValueKind.Number && tEl.TryGetInt64(out long tms) && tms > 0)
            return tms > 10_000_000_000L ? DateTimeOffset.FromUnixTimeMilliseconds(tms) : DateTimeOffset.FromUnixTimeSeconds(tms);
        return new DateTimeOffset(File.GetLastWriteTimeUtc(fallbackDbPath), TimeSpan.Zero);
    }

    private static IEnumerable<string> EnumerateRecentFiles(string rootDir, string pattern, int maxFiles, string? dirFilter = null)
    {
        var list = new List<(string Path, DateTime Mtime)>();
        try
        {
            foreach (string f in Directory.EnumerateFiles(rootDir, pattern, SearchOption.AllDirectories))
            {
                if (!string.IsNullOrEmpty(dirFilter) && !f.Contains(dirFilter, StringComparison.OrdinalIgnoreCase))
                    continue;
                try { list.Add((f, File.GetLastWriteTimeUtc(f))); } catch { }
            }
        }
        catch { }
        return list.OrderByDescending(x => x.Mtime).Take(maxFiles).Select(x => x.Path);
    }

    private static IEnumerable<string> SafeReadLines(string path)
    {
        FileStream? fs = null;
        try
        {
            fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        }
        catch (Exception ex)
        {
            Trace.WriteLine($"[DeclarativeHarnessUsageCollector] Failed to open '{path}': {ex.Message}");
            yield break;
        }

        if (fs == null)
            yield break;

        using (fs)
        using (var sr = new StreamReader(fs, Encoding.UTF8))
        {
            while (true)
            {
                string? line;
                try
                {
                    line = sr.ReadLine();
                }
                catch (Exception ex)
                {
                    Trace.WriteLine($"[DeclarativeHarnessUsageCollector] Read error in '{path}': {ex.Message}");
                    yield break;
                }

                if (line == null)
                    yield break;

                yield return line;
            }
        }
    }

    private static string GetString(JsonElement el, string prop)
        => el.TryGetProperty(prop, out var v) && v.ValueKind == JsonValueKind.String ? (v.GetString() ?? "") : "";

    private static long GetInt64(JsonElement el, string prop)
        => el.TryGetProperty(prop, out var v) && v.ValueKind == JsonValueKind.Number && v.TryGetInt64(out long n) ? n : 0;

    private static decimal? TryGetDecimal(JsonElement el, string prop)
        => el.TryGetProperty(prop, out var v) && v.ValueKind == JsonValueKind.Number && v.TryGetDecimal(out decimal d) ? d : null;

    private static DateTimeOffset ParseTimestamp(string raw, string fallbackFile)
    {
        if (!string.IsNullOrWhiteSpace(raw) && DateTimeOffset.TryParse(raw, CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal, out var parsed))
            return parsed.ToUniversalTime();
        try { return new DateTimeOffset(File.GetLastWriteTimeUtc(fallbackFile), TimeSpan.Zero); }
        catch { return DateTimeOffset.UtcNow; }
    }
}
