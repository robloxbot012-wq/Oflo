using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services.Collectors;
using Microsoft.Data.Sqlite;

namespace LocalAideMonitor.Services;

public sealed class ChatDiscoveryPaths
{
    public string AntigravityRoot { get; init; } = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".gemini", "antigravity");
    public string AntigravityBrainDir { get; init; } = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".gemini", "antigravity", "brain");
    public string AntigravitySummariesDb { get; init; } = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".gemini", "antigravity", "conversation_summaries.db");
    public string AntigravityAnnotationsDir { get; init; } = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".gemini", "antigravity", "annotations");
    public string CursorGlobalStorageDir { get; init; } = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData), "Cursor", "User", "globalStorage");
    public string ClaudeProjectsDir { get; init; } = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".claude", "projects");
    public string CodexSessionsDir { get; init; } = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".codex", "sessions");
    public string GraphifySessionsDir { get; init; } = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".graphify", "sessions");
    public string LocalAideSessionsDir { get; init; } = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "local-aide", "state", "sessions");
}

public sealed class ChatDiscoveryService : IDisposable
{
    private const double ActiveWindowMinutes = 10.0;

    private static readonly Regex XmlTagStripRx = new(@"<[^>]+>", RegexOptions.Compiled);
    private static readonly Regex WhitespaceCollapseRx = new(@"\s+", RegexOptions.Compiled);

    private sealed record ParsedSessionMetadata(
        string SessionId,
        string Title,
        string Preview,
        string WorkspaceRoot,
        string ModelId,
        long InputTokens,
        long CacheReadTokens,
        long OutputTokens,
        int Turns,
        DateTimeOffset LastActivityUtc,
        List<TouchedFileInputDto> TouchedFiles);

    private readonly ChatDiscoveryPaths _paths;
    private readonly bool _customPathsProvided;
    private readonly HarnessRegistryService? _harnessRegistry;
    private readonly HttpClient _hubHttp;
    private readonly bool _enableHubRpc;

    private (long, long) _lastAgDbSig;
    private List<RawAgRow> _cachedAgRows = new();

    private (long, long) _lastCursorDbSig;
    private List<RawCursorRow> _cachedCursorRows = new();

    private readonly ConcurrentDictionary<string, (long Ticks, long Len, ParsedSessionMetadata Meta)> _sessionParseCache =
        new(StringComparer.OrdinalIgnoreCase);

    private readonly ConcurrentDictionary<string, PerChatTelemetryDto> _discoveredTelemetry =
        new(StringComparer.OrdinalIgnoreCase);

    public ChatDiscoveryService(
        ChatDiscoveryPaths? paths = null,
        bool enableHubRpc = true,
        HarnessRegistryService? harnessRegistry = null)
    {
        _customPathsProvided = paths != null;
        _paths = paths ?? new ChatDiscoveryPaths();
        _enableHubRpc = enableHubRpc;
        _harnessRegistry = harnessRegistry;
        _hubHttp = new HttpClient { Timeout = TimeSpan.FromMilliseconds(650) };
    }

    public void InvalidateCaches()
    {
        _lastAgDbSig = default;
        _lastCursorDbSig = default;
        _sessionParseCache.Clear();
        _discoveredTelemetry.Clear();
    }

    public PerChatTelemetryDto? GetDiscoveredChatTelemetry(string chatId)
    {
        if (string.IsNullOrWhiteSpace(chatId)) return null;
        return _discoveredTelemetry.TryGetValue(chatId, out var dto) ? dto : null;
    }

    public IReadOnlyDictionary<string, PerChatTelemetryDto> GetAllDiscoveredChatTelemetry()
        => new Dictionary<string, PerChatTelemetryDto>(_discoveredTelemetry, StringComparer.OrdinalIgnoreCase);

    public async Task<IReadOnlyList<ChatTabDescriptor>> DiscoverAsync(
        IReadOnlyCollection<string>? pinnedChatIds,
        IReadOnlyList<GraphifySessionDto>? graphifySessions,
        CancellationToken ct = default)
    {
        var pinned = new HashSet<string>(pinnedChatIds ?? Array.Empty<string>(), StringComparer.OrdinalIgnoreCase);
        var gfRepoByConv = new Dictionary<string, (string RepoRoot, string Host, double UpdatedAt)>(StringComparer.OrdinalIgnoreCase);
        if (graphifySessions != null)
        {
            foreach (var gs in graphifySessions)
            {
                if (string.IsNullOrWhiteSpace(gs.ConversationId)) continue;
                if (!gfRepoByConv.TryGetValue(gs.ConversationId, out var cur) || gs.UpdatedAt > cur.UpdatedAt)
                    gfRepoByConv[gs.ConversationId] = (gs.RepoRoot, gs.Host, gs.UpdatedAt);
            }
        }

        var (hubStates, hubRpcSucceeded) = _enableHubRpc
            ? await QueryAntigravityHubAsync(ct)
            : (new Dictionary<string, HubConvInfo>(StringComparer.OrdinalIgnoreCase), false);

        var archivedAgIds = ScanArchivedAntigravityIds();
        var openPresence = ScanPresenceLocks();
        var agRows = ReadAntigravityDbCached();
        var cursorRows = ReadCursorDbCached();

        var discovered = new Dictionary<string, ChatTabDescriptor>(StringComparer.OrdinalIgnoreCase);
        var nowUtc = DateTimeOffset.UtcNow;
        var optedOut = _harnessRegistry?.GetOptedOutHarnessIds() ?? new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        // 1. Claude Code (~/.claude/projects/**/*.jsonl) — first-class peer (zero dependency on Antigravity)
        if (!optedOut.Contains("claude"))
        {
            string claudeDir = ResolveEffectiveClaudeProjectsDir();
            DiscoverClaudeCodeSessions(claudeDir, discovered, pinned, gfRepoByConv, nowUtc);
        }

        // 2. Codex CLI (~/.codex/sessions/**/*.jsonl) — first-class peer
        if (!optedOut.Contains("codex"))
        {
            string codexDir = ResolveEffectiveCodexSessionsDir();
            DiscoverCodexSessions(codexDir, discovered, pinned, gfRepoByConv, nowUtc);
        }

        // 3. Antigravity conversations (optional peer; parent-child subagents grouped beneath parent)
        var childrenByParent = new Dictionary<string, List<ChildSubagentNode>>(StringComparer.OrdinalIgnoreCase);
        var rootAgRows = new List<RawAgRow>();
        if (!optedOut.Contains("antigravity"))
        {
            foreach (var r in agRows)
        {
            if (string.IsNullOrWhiteSpace(r.ConversationId)) continue;
            bool isRunning = IsAgRunning(r.Status, r.NotFullyIdle, hubStates.GetValueOrDefault(r.ConversationId));
            if (!string.IsNullOrWhiteSpace(r.ParentConversationId))
            {
                if (!childrenByParent.TryGetValue(r.ParentConversationId, out var list))
                {
                    list = new List<ChildSubagentNode>();
                    childrenByParent[r.ParentConversationId] = list;
                }
                list.Add(new ChildSubagentNode(
                    r.ConversationId,
                    string.IsNullOrWhiteSpace(r.AgentName) ? "subagent" : r.AgentName,
                    string.IsNullOrWhiteSpace(r.Title) ? ShortId(r.ConversationId) : r.Title,
                    "",
                    isRunning,
                    r.StepCount,
                    r.Preview));
            }
            else
            {
                rootAgRows.Add(r);
            }
            }
        }

        foreach (var r in rootAgRows)
        {
            if (archivedAgIds.Contains(r.ConversationId))
                continue;

            hubStates.TryGetValue(r.ConversationId, out var hub);
            if (hubRpcSucceeded && hub == null)
                continue;

            bool isRunning = IsAgRunning(r.Status, r.NotFullyIdle, hub);
            string title = !string.IsNullOrWhiteSpace(hub?.Title) ? hub!.Title
                         : !string.IsNullOrWhiteSpace(r.Title) ? r.Title
                         : !string.IsNullOrWhiteSpace(hub?.Summary) ? hub!.Summary
                         : ShortId(r.ConversationId);
            string ws = ParseWorkspacePath(r.WorkspaceUris);
            if (string.IsNullOrWhiteSpace(ws) && gfRepoByConv.TryGetValue(r.ConversationId, out var gfr))
                ws = NormalizePath(gfr.RepoRoot);
            string transcript = Path.Combine(_paths.AntigravityBrainDir, r.ConversationId, ".system_generated", "logs", "transcript.jsonl");
            if (string.IsNullOrWhiteSpace(ws) && File.Exists(transcript))
                ws = InferWorkspaceFromTranscript(transcript);

            var children = childrenByParent.TryGetValue(r.ConversationId, out var cList)
                ? (IReadOnlyList<ChildSubagentNode>)cList
                : Array.Empty<ChildSubagentNode>();

            var lastMod = hub?.UpdateTimeUtc ?? r.LastModifiedUtc;
            discovered[r.ConversationId] = new ChatTabDescriptor(
                r.ConversationId,
                ChatHostKind.Antigravity,
                "AG",
                title,
                r.Preview,
                ws,
                File.Exists(transcript) ? transcript : "",
                "",
                0,
                r.StepCount,
                isRunning,
                openPresence.Contains(r.ConversationId),
                pinned.Contains(r.ConversationId),
                lastMod,
                r.AgentName,
                children,
                HarnessId: "antigravity",
                AccentColorDark: "#4DA6FF",
                AccentColorLight: "#0057B8");
        }

        // Include any live Antigravity Hub conversations not yet flushed to SQLite
        if (!optedOut.Contains("antigravity"))
        foreach (var kv in hubStates)
        {
            if (discovered.ContainsKey(kv.Key) || archivedAgIds.Contains(kv.Key)) continue;
            if (!string.IsNullOrWhiteSpace(kv.Value.ParentConversationId)) continue;
            string transcript = Path.Combine(_paths.AntigravityBrainDir, kv.Key, ".system_generated", "logs", "transcript.jsonl");
            string ws = gfRepoByConv.TryGetValue(kv.Key, out var gfr) ? NormalizePath(gfr.RepoRoot) : "";
            if (string.IsNullOrWhiteSpace(ws) && File.Exists(transcript))
                ws = InferWorkspaceFromTranscript(transcript);
            discovered[kv.Key] = new ChatTabDescriptor(
                kv.Key,
                ChatHostKind.Antigravity,
                "AG",
                string.IsNullOrWhiteSpace(kv.Value.Title) ? (string.IsNullOrWhiteSpace(kv.Value.Summary) ? ShortId(kv.Key) : kv.Value.Summary) : kv.Value.Title,
                kv.Value.Summary,
                ws,
                File.Exists(transcript) ? transcript : "",
                "",
                0,
                0,
                kv.Value.IsRunning,
                openPresence.Contains(kv.Key),
                pinned.Contains(kv.Key),
                kv.Value.UpdateTimeUtc ?? DateTimeOffset.UtcNow,
                "",
                childrenByParent.TryGetValue(kv.Key, out var cList) ? cList : Array.Empty<ChildSubagentNode>(),
                HarnessId: "antigravity",
                AccentColorDark: "#4DA6FF",
                AccentColorLight: "#0057B8");
        }

        // 4. Cursor conversations (local read-only DB; show recently active or pinned)
        if (!optedOut.Contains("cursor"))
        foreach (var cr in cursorRows)
        {
            if (string.IsNullOrWhiteSpace(cr.Id) || discovered.ContainsKey(cr.Id)) continue;
            bool recentlyActive = cr.UpdatedAtUtc > DateTimeOffset.MinValue && (nowUtc - cr.UpdatedAtUtc).TotalHours <= 24;
            if (!recentlyActive && !pinned.Contains(cr.Id)) continue;
            string ws = !string.IsNullOrWhiteSpace(cr.Workspace) ? ParseWorkspacePath(cr.Workspace) : "";
            if (string.IsNullOrWhiteSpace(ws) && gfRepoByConv.TryGetValue(cr.Id, out var gfr))
                ws = NormalizePath(gfr.RepoRoot);
            bool active = (nowUtc - cr.UpdatedAtUtc).TotalMinutes <= 15;
            discovered[cr.Id] = new ChatTabDescriptor(
                cr.Id,
                ChatHostKind.Cursor,
                "CR",
                string.IsNullOrWhiteSpace(cr.Title) ? ShortId(cr.Id) : cr.Title,
                "",
                ws,
                "",
                "",
                0,
                0,
                active,
                active,
                pinned.Contains(cr.Id),
                cr.UpdatedAtUtc,
                "",
                Array.Empty<ChildSubagentNode>(),
                HarnessId: "cursor",
                AccentColorDark: "#38D9A9",
                AccentColorLight: "#0B7A5C");
        }

        // 5. Declarative session discovery across all remaining harnesses (VS Code, Cline, Roo, Kilo, OpenCode, Continue, Aider, Zed, Gemini CLI, Windsurf)
        if (_harnessRegistry != null)
        {
            DiscoverDeclarativeHarnessSessions(discovered, pinned, nowUtc);
        }

        // 6. Graphify session files (backfills any live/recent sessions not already discovered from direct transcripts)
        foreach (var kv in gfRepoByConv)
        {
            if (discovered.ContainsKey(kv.Key) || archivedAgIds.Contains(kv.Key)) continue;
            var hostKind = ParseHostKind(kv.Value.Host);
            if (optedOut.Contains(HostToHarnessId(hostKind))) continue;
            if (hubRpcSucceeded && hostKind == ChatHostKind.Antigravity && !hubStates.ContainsKey(kv.Key))
                continue;
            var ts = kv.Value.UpdatedAt > 0
                ? DateTimeOffset.FromUnixTimeSeconds((long)kv.Value.UpdatedAt)
                : DateTimeOffset.MinValue;
            if ((ts == DateTimeOffset.MinValue || (nowUtc - ts).TotalHours > 24) && !pinned.Contains(kv.Key))
                continue;
            string badge = HostToBadge(hostKind);
            var (accentDark, accentLight) = HostToAccents(hostKind);
            string ws = NormalizePath(kv.Value.RepoRoot);
            string repoName = string.IsNullOrWhiteSpace(ws) ? ShortId(kv.Key) : Path.GetFileName(ws);
            discovered[kv.Key] = new ChatTabDescriptor(
                kv.Key,
                hostKind,
                badge,
                $"{repoName} ({ShortId(kv.Key)})",
                "",
                ws,
                "",
                "",
                0,
                0,
                (nowUtc - ts).TotalMinutes < 20,
                false,
                pinned.Contains(kv.Key),
                ts,
                "",
                Array.Empty<ChildSubagentNode>(),
                HarnessId: HostToHarnessId(hostKind),
                AccentColorDark: accentDark,
                AccentColorLight: accentLight);
        }

        // Sort deterministically: Active -> Pinned -> OpenPresence -> Most Recently Modified
        var sorted = discovered.Values
            .OrderByDescending(c => c.IsActive)
            .ThenByDescending(c => c.IsPinned)
            .ThenByDescending(c => c.IsOpenPresence)
            .ThenByDescending(c => c.LastModifiedUtc)
            .Take(24)
            .ToList();

        int activeCount = sorted.Count(c => c.IsActive);
        var fleetTab = new ChatTabDescriptor(
            ChatTabDescriptor.FleetChatId,
            ChatHostKind.Fleet,
            "ALL",
            $"ALL CHATS ({sorted.Count})",
            $"{activeCount} active across connected harnesses",
            "",
            "",
            "",
            0,
            sorted.Sum(c => c.StepCount),
            activeCount > 0,
            false,
            true,
            sorted.FirstOrDefault()?.LastModifiedUtc ?? DateTimeOffset.UtcNow,
            "",
            Array.Empty<ChildSubagentNode>());

        var result = new List<ChatTabDescriptor>(sorted.Count + 1) { fleetTab };
        result.AddRange(sorted);
        return result;
    }

    private string ResolveEffectiveClaudeProjectsDir()
    {
        if (!_customPathsProvided && _harnessRegistry != null)
            return _harnessRegistry.ExpandPathTemplate("{userProfile}/.claude/projects", "");
        return _paths.ClaudeProjectsDir;
    }

    private string ResolveEffectiveCodexSessionsDir()
    {
        if (!_customPathsProvided && _harnessRegistry != null)
            return _harnessRegistry.ExpandPathTemplate("{userProfile}/.codex/sessions", "");
        return _paths.CodexSessionsDir;
    }

    private void DiscoverClaudeCodeSessions(
        string claudeProjectsDir,
        Dictionary<string, ChatTabDescriptor> discovered,
        HashSet<string> pinned,
        Dictionary<string, (string RepoRoot, string Host, double UpdatedAt)> gfRepoByConv,
        DateTimeOffset nowUtc)
    {
        if (string.IsNullOrWhiteSpace(claudeProjectsDir) || !Directory.Exists(claudeProjectsDir))
            return;

        try
        {
            var recentFiles = Directory.EnumerateFiles(claudeProjectsDir, "*.jsonl", SearchOption.AllDirectories)
                .Select(f =>
                {
                    try { return new FileInfo(f); } catch { return null; }
                })
                .Where(fi => fi != null && fi.Length > 0)
                .OrderByDescending(fi => fi!.LastWriteTimeUtc)
                .Take(8)
                .ToList();

            foreach (var fi in recentFiles)
            {
                if (fi == null) continue;
                var mtime = new DateTimeOffset(fi.LastWriteTimeUtc, TimeSpan.Zero);
                var meta = GetOrParseSessionFile(fi, ParseClaudeSessionFile);
                if (meta == null) continue;

                string chatId = meta.SessionId;
                if (string.IsNullOrWhiteSpace(chatId) || discovered.ContainsKey(chatId)) continue;

                bool isPinned = pinned.Contains(chatId) || pinned.Contains($"claude:{chatId}");
                if ((nowUtc - mtime).TotalHours > 24 && !isPinned) continue;

                string ws = meta.WorkspaceRoot;
                if (string.IsNullOrWhiteSpace(ws) && gfRepoByConv.TryGetValue(chatId, out var gfr))
                    ws = NormalizePath(gfr.RepoRoot);

                bool isActive = (nowUtc - mtime).TotalMinutes <= ActiveWindowMinutes;
                var (accentDark, accentLight) = HostToAccents(ChatHostKind.ClaudeCode);

                discovered[chatId] = new ChatTabDescriptor(
                    ChatId: chatId,
                    Host: ChatHostKind.ClaudeCode,
                    HostBadge: "CC",
                    Title: meta.Title,
                    Preview: meta.Preview,
                    WorkspaceRoot: ws,
                    TranscriptPath: fi.FullName,
                    ParentConversationId: "",
                    NestingDepth: 0,
                    StepCount: meta.Turns,
                    IsActive: isActive,
                    IsOpenPresence: isActive,
                    IsPinned: isPinned,
                    LastModifiedUtc: mtime,
                    AgentName: "claude",
                    ChildSubagents: Array.Empty<ChildSubagentNode>(),
                    HarnessId: "claude",
                    AccentColorDark: accentDark,
                    AccentColorLight: accentLight);

                RecordDiscoveredTelemetry("claude", meta);
            }
        }
        catch { }
    }

    private void DiscoverCodexSessions(
        string codexSessionsDir,
        Dictionary<string, ChatTabDescriptor> discovered,
        HashSet<string> pinned,
        Dictionary<string, (string RepoRoot, string Host, double UpdatedAt)> gfRepoByConv,
        DateTimeOffset nowUtc)
    {
        if (string.IsNullOrWhiteSpace(codexSessionsDir) || !Directory.Exists(codexSessionsDir))
            return;

        try
        {
            var recentFiles = Directory.EnumerateFiles(codexSessionsDir, "*.jsonl", SearchOption.AllDirectories)
                .Select(f =>
                {
                    try { return new FileInfo(f); } catch { return null; }
                })
                .Where(fi => fi != null && fi.Length > 0)
                .OrderByDescending(fi => fi!.LastWriteTimeUtc)
                .Take(6)
                .ToList();

            foreach (var fi in recentFiles)
            {
                if (fi == null) continue;
                var mtime = new DateTimeOffset(fi.LastWriteTimeUtc, TimeSpan.Zero);
                var meta = GetOrParseSessionFile(fi, ParseCodexSessionFile);
                if (meta == null) continue;

                string chatId = meta.SessionId;
                if (string.IsNullOrWhiteSpace(chatId) || discovered.ContainsKey(chatId)) continue;

                bool isPinned = pinned.Contains(chatId) || pinned.Contains($"codex:{chatId}");
                if ((nowUtc - mtime).TotalHours > 24 && !isPinned) continue;

                string ws = meta.WorkspaceRoot;
                if (string.IsNullOrWhiteSpace(ws) && gfRepoByConv.TryGetValue(chatId, out var gfr))
                    ws = NormalizePath(gfr.RepoRoot);

                bool isActive = (nowUtc - mtime).TotalMinutes <= ActiveWindowMinutes;
                var (accentDark, accentLight) = HostToAccents(ChatHostKind.Codex);

                discovered[chatId] = new ChatTabDescriptor(
                    ChatId: chatId,
                    Host: ChatHostKind.Codex,
                    HostBadge: "CX",
                    Title: meta.Title,
                    Preview: meta.Preview,
                    WorkspaceRoot: ws,
                    TranscriptPath: fi.FullName,
                    ParentConversationId: "",
                    NestingDepth: 0,
                    StepCount: meta.Turns,
                    IsActive: isActive,
                    IsOpenPresence: isActive,
                    IsPinned: isPinned,
                    LastModifiedUtc: mtime,
                    AgentName: "codex",
                    ChildSubagents: Array.Empty<ChildSubagentNode>(),
                    HarnessId: "codex",
                    AccentColorDark: accentDark,
                    AccentColorLight: accentLight);

                RecordDiscoveredTelemetry("codex", meta);
            }
        }
        catch { }
    }

    private void RecordDiscoveredTelemetry(string hostSlug, ParsedSessionMetadata meta)
    {
        _discoveredTelemetry[meta.SessionId] = new PerChatTelemetryDto
        {
            ChatId = meta.SessionId,
            Host = hostSlug,
            ModelId = meta.ModelId,
            CurrentFocus = meta.Title,
            CurrentStepTitle = "",
            StepsDone = meta.Turns,
            StepsTotal = meta.Turns,
            InputTokens = meta.InputTokens,
            CacheReadTokens = meta.CacheReadTokens,
            OutputTokens = meta.OutputTokens,
            Turns = meta.Turns,
            LastActivityUtc = meta.LastActivityUtc.ToString("o", CultureInfo.InvariantCulture),
            TouchedFiles = meta.TouchedFiles
        };
    }

    /// <summary>
    /// On-demand parser for non-Antigravity transcripts (e.g. Claude Code or Codex CLI JSONL) so
    /// Workflow Cloud Lead cards carry real live model, token counts, and focus even when Rust
    /// telemetry only ingests Antigravity transcripts.
    /// </summary>
    internal static PerChatTelemetryDto? TryReadNonAntigravitySessionTelemetry(ChatTabDescriptor tab)
    {
        if (tab.IsFleet || tab.Host == ChatHostKind.Antigravity) return null;
        if (string.IsNullOrWhiteSpace(tab.TranscriptPath) || !File.Exists(tab.TranscriptPath)) return null;

        try
        {
            var fi = new FileInfo(tab.TranscriptPath);
            ParsedSessionMetadata? meta = tab.Host switch
            {
                ChatHostKind.ClaudeCode => ParseClaudeSessionFile(fi),
                ChatHostKind.Codex => ParseCodexSessionFile(fi),
                _ => null
            };
            if (meta == null) return null;
            return new PerChatTelemetryDto
            {
                ChatId = tab.ChatId,
                Host = HostToHarnessId(tab.Host),
                ModelId = meta.ModelId,
                CurrentFocus = meta.Title,
                StepsDone = meta.Turns,
                StepsTotal = meta.Turns,
                InputTokens = meta.InputTokens,
                CacheReadTokens = meta.CacheReadTokens,
                OutputTokens = meta.OutputTokens,
                Turns = meta.Turns,
                LastActivityUtc = meta.LastActivityUtc.ToString("o", CultureInfo.InvariantCulture),
                TouchedFiles = meta.TouchedFiles
            };
        }
        catch
        {
            return null;
        }
    }

    private ParsedSessionMetadata? GetOrParseSessionFile(FileInfo fi, Func<FileInfo, ParsedSessionMetadata?> parser)
    {
        try
        {
            long ticks = fi.LastWriteTimeUtc.Ticks;
            long len = fi.Length;
            if (_sessionParseCache.TryGetValue(fi.FullName, out var cached)
                && cached.Ticks == ticks && cached.Len == len)
            {
                return cached.Meta;
            }
            var parsed = parser(fi);
            if (parsed != null)
                _sessionParseCache[fi.FullName] = (ticks, len, parsed);
            return parsed;
        }
        catch
        {
            return null;
        }
    }

    private static ParsedSessionMetadata? ParseClaudeSessionFile(FileInfo fi)
    {
        string sessionId = Path.GetFileNameWithoutExtension(fi.Name);
        string dirName = Path.GetFileName(fi.DirectoryName ?? "") ?? "";
        string cwd = "";
        string latestUserPrompt = "";
        string firstUserPrompt = "";
        string summaryTitle = "";
        string latestModel = "";
        DateTimeOffset latestTs = new(fi.LastWriteTimeUtc, TimeSpan.Zero);

        var usageByMsg = new Dictionary<string, (long InTok, long CacheRead, long OutTok)>(StringComparer.Ordinal);
        var touchedMap = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        int lineNum = 0;

        try
        {
            using var fs = new FileStream(fi.FullName, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            using var sr = new StreamReader(fs, Encoding.UTF8);
            string? line;
            while ((line = sr.ReadLine()) != null)
            {
                lineNum++;
                if (string.IsNullOrWhiteSpace(line)) continue;
                try
                {
                    using var doc = JsonDocument.Parse(line);
                    var root = doc.RootElement;
                    if (root.ValueKind != JsonValueKind.Object) continue;

                    string sid = GetJsonString(root, "sessionId");
                    if (!string.IsNullOrWhiteSpace(sid)) sessionId = sid;

                    string lineCwd = GetJsonString(root, "cwd");
                    if (!string.IsNullOrWhiteSpace(lineCwd)) cwd = NormalizePath(lineCwd);

                    string tsStr = GetJsonString(root, "timestamp");
                    if (!string.IsNullOrWhiteSpace(tsStr) && DateTimeOffset.TryParse(tsStr, CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal, out var parsedTs))
                    {
                        var utc = parsedTs.ToUniversalTime();
                        if (utc > latestTs) latestTs = utc;
                    }

                    string evType = GetJsonString(root, "type");
                    if (string.Equals(evType, "summary", StringComparison.OrdinalIgnoreCase))
                    {
                        string sum = CleanPromptTitle(GetJsonString(root, "summary"));
                        if (!string.IsNullOrWhiteSpace(sum)) summaryTitle = sum;
                    }

                    if (!root.TryGetProperty("message", out var msg) || msg.ValueKind != JsonValueKind.Object)
                        continue;

                    string role = GetJsonString(msg, "role");
                    if (string.Equals(evType, "user", StringComparison.OrdinalIgnoreCase)
                        || string.Equals(role, "user", StringComparison.OrdinalIgnoreCase))
                    {
                        string prompt = ExtractClaudeMessageText(msg);
                        if (!string.IsNullOrWhiteSpace(prompt))
                        {
                            if (string.IsNullOrEmpty(firstUserPrompt)) firstUserPrompt = prompt;
                            latestUserPrompt = prompt;
                        }
                    }

                    string model = GetJsonString(msg, "model");
                    if (!string.IsNullOrWhiteSpace(model) && !string.Equals(model, "<synthetic>", StringComparison.OrdinalIgnoreCase))
                        latestModel = model;

                    if (msg.TryGetProperty("usage", out var usage) && usage.ValueKind == JsonValueKind.Object)
                    {
                        long inTok = GetJsonInt64(usage, "input_tokens") + GetJsonInt64(usage, "cache_creation_input_tokens");
                        long cacheRead = GetJsonInt64(usage, "cache_read_input_tokens");
                        long outTok = GetJsonInt64(usage, "output_tokens");
                        if (inTok + cacheRead + outTok > 0)
                        {
                            string msgId = GetJsonString(msg, "id");
                            string key = !string.IsNullOrWhiteSpace(msgId)
                                ? msgId
                                : (!string.IsNullOrWhiteSpace(GetJsonString(root, "uuid")) ? GetJsonString(root, "uuid") : $"l:{lineNum}");
                            if (usageByMsg.TryGetValue(key, out var prev))
                            {
                                usageByMsg[key] = (
                                    Math.Max(prev.InTok, inTok),
                                    Math.Max(prev.CacheRead, cacheRead),
                                    Math.Max(prev.OutTok, outTok));
                            }
                            else
                            {
                                usageByMsg[key] = (inTok, cacheRead, outTok);
                            }
                        }
                    }

                    // Extract file paths touched by Claude Code tool_use blocks for Graphify highlighting
                    if (msg.TryGetProperty("content", out var content) && content.ValueKind == JsonValueKind.Array)
                    {
                        foreach (var block in content.EnumerateArray())
                        {
                            if (block.ValueKind != JsonValueKind.Object) continue;
                            if (!string.Equals(GetJsonString(block, "type"), "tool_use", StringComparison.OrdinalIgnoreCase)) continue;
                            string toolName = GetJsonString(block, "name");
                            if (!block.TryGetProperty("input", out var inp) || inp.ValueKind != JsonValueKind.Object) continue;
                            string fp = GetJsonString(inp, "file_path");
                            if (string.IsNullOrWhiteSpace(fp)) fp = GetJsonString(inp, "path");
                            if (string.IsNullOrWhiteSpace(fp)) continue;

                            bool isEdit = toolName.Contains("Edit", StringComparison.OrdinalIgnoreCase)
                                || toolName.Contains("Write", StringComparison.OrdinalIgnoreCase);
                            if (isEdit || !touchedMap.ContainsKey(fp))
                                touchedMap[fp] = isEdit ? "edit" : "read";
                        }
                    }
                }
                catch { }
            }
        }
        catch
        {
            return null;
        }

        long totalIn = 0, totalCache = 0, totalOut = 0;
        foreach (var kv in usageByMsg.Values)
        {
            totalIn += kv.InTok;
            totalCache += kv.CacheRead;
            totalOut += kv.OutTok;
        }

        string repoName = DeclarativeHarnessUsageCollector.DecodeClaudeProjectName(dirName, cwd);
        string title = !string.IsNullOrWhiteSpace(latestUserPrompt) ? latestUserPrompt
                     : !string.IsNullOrWhiteSpace(firstUserPrompt) ? firstUserPrompt
                     : !string.IsNullOrWhiteSpace(summaryTitle) ? summaryTitle
                     : $"{repoName} ({ShortId(sessionId)})";

        string modelDisp = string.IsNullOrWhiteSpace(latestModel)
            ? "Claude Code"
            : ModelNormalizer.Normalize(latestModel, AiTool.ClaudeCode).CanonicalName;
        string preview = $"{modelDisp} · {repoName}";

        var touched = touchedMap.Take(40).Select(kv => new TouchedFileInputDto { Path = kv.Key, Kind = kv.Value }).ToList();

        return new ParsedSessionMetadata(
            SessionId: sessionId,
            Title: title,
            Preview: preview,
            WorkspaceRoot: cwd,
            ModelId: latestModel,
            InputTokens: totalIn,
            CacheReadTokens: totalCache,
            OutputTokens: totalOut,
            Turns: usageByMsg.Count,
            LastActivityUtc: latestTs,
            TouchedFiles: touched);
    }

    private static ParsedSessionMetadata? ParseCodexSessionFile(FileInfo fi)
    {
        string sessionId = Path.GetFileNameWithoutExtension(fi.Name);
        string cwd = "";
        string latestUserPrompt = "";
        string model = "";
        DateTimeOffset latestTs = new(fi.LastWriteTimeUtc, TimeSpan.Zero);
        long totalIn = 0, totalCache = 0, totalOut = 0;
        int turns = 0;
        (long, long, long, long) lastTotalSig = (-1, -1, -1, -1);

        try
        {
            using var fs = new FileStream(fi.FullName, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            using var sr = new StreamReader(fs, Encoding.UTF8);
            string? line;
            while ((line = sr.ReadLine()) != null)
            {
                if (string.IsNullOrWhiteSpace(line)) continue;
                try
                {
                    using var doc = JsonDocument.Parse(line);
                    var root = doc.RootElement;
                    if (root.ValueKind != JsonValueKind.Object) continue;

                    string tsStr = GetJsonString(root, "timestamp");
                    if (!string.IsNullOrWhiteSpace(tsStr) && DateTimeOffset.TryParse(tsStr, CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal, out var parsedTs))
                    {
                        var utc = parsedTs.ToUniversalTime();
                        if (utc > latestTs) latestTs = utc;
                    }

                    string evType = GetJsonString(root, "type");
                    if (!root.TryGetProperty("payload", out var payload) || payload.ValueKind != JsonValueKind.Object)
                        continue;

                    if (string.Equals(evType, "session_meta", StringComparison.OrdinalIgnoreCase))
                    {
                        string sid = GetJsonString(payload, "id");
                        if (!string.IsNullOrWhiteSpace(sid)) sessionId = sid;
                    }

                    string lineCwd = GetJsonString(payload, "cwd");
                    if (!string.IsNullOrWhiteSpace(lineCwd)) cwd = NormalizePath(lineCwd);

                    string lineModel = GetJsonString(payload, "model");
                    if (!string.IsNullOrWhiteSpace(lineModel)) model = lineModel;

                    if (string.Equals(evType, "event_msg", StringComparison.OrdinalIgnoreCase))
                    {
                        string pType = GetJsonString(payload, "type");
                        if (string.Equals(pType, "user_message", StringComparison.OrdinalIgnoreCase))
                        {
                            string msg = CleanPromptTitle(GetJsonString(payload, "message"));
                            if (!string.IsNullOrWhiteSpace(msg)) latestUserPrompt = msg;
                        }
                        else if (string.Equals(pType, "token_count", StringComparison.OrdinalIgnoreCase)
                            && payload.TryGetProperty("info", out var info) && info.ValueKind == JsonValueKind.Object)
                        {
                            string im = GetJsonString(info, "model");
                            if (!string.IsNullOrWhiteSpace(im)) model = im;

                            if (info.TryGetProperty("total_token_usage", out var tot) && tot.ValueKind == JsonValueKind.Object)
                            {
                                var sig = (
                                    GetJsonInt64(tot, "input_tokens"),
                                    GetJsonInt64(tot, "cached_input_tokens"),
                                    GetJsonInt64(tot, "output_tokens"),
                                    GetJsonInt64(tot, "reasoning_output_tokens"));
                                if (sig.Item1 + sig.Item2 + sig.Item3 + sig.Item4 > 0 && sig == lastTotalSig)
                                    continue;
                                lastTotalSig = sig;
                            }

                            if (info.TryGetProperty("last_token_usage", out var last) && last.ValueKind == JsonValueKind.Object)
                            {
                                long rawIn = GetJsonInt64(last, "input_tokens");
                                long cached = GetJsonInt64(last, "cached_input_tokens");
                                long outTok = GetJsonInt64(last, "output_tokens") + GetJsonInt64(last, "reasoning_output_tokens");
                                long uncached = Math.Max(0, rawIn - cached);
                                if (uncached + cached + outTok > 0)
                                {
                                    totalIn += uncached;
                                    totalCache += cached;
                                    totalOut += outTok;
                                    turns++;
                                }
                            }
                        }
                    }
                    else if (string.Equals(evType, "response_item", StringComparison.OrdinalIgnoreCase)
                        && string.Equals(GetJsonString(payload, "role"), "user", StringComparison.OrdinalIgnoreCase))
                    {
                        string prompt = ExtractClaudeMessageText(payload);
                        if (!string.IsNullOrWhiteSpace(prompt)) latestUserPrompt = prompt;
                    }
                }
                catch { }
            }
        }
        catch
        {
            return null;
        }

        if (string.IsNullOrWhiteSpace(model) && turns > 0)
            model = "gpt-5-codex";

        string repoName = !string.IsNullOrWhiteSpace(cwd) ? Path.GetFileName(cwd) : "Codex CLI";
        string title = !string.IsNullOrWhiteSpace(latestUserPrompt)
            ? latestUserPrompt
            : $"{repoName} ({ShortId(sessionId)})";
        string modelDisp = string.IsNullOrWhiteSpace(model)
            ? "Codex CLI"
            : ModelNormalizer.Normalize(model, AiTool.CodexCli).CanonicalName;

        return new ParsedSessionMetadata(
            SessionId: sessionId,
            Title: title,
            Preview: $"{modelDisp} · {repoName}",
            WorkspaceRoot: cwd,
            ModelId: model,
            InputTokens: totalIn,
            CacheReadTokens: totalCache,
            OutputTokens: totalOut,
            Turns: turns,
            LastActivityUtc: latestTs,
            TouchedFiles: new List<TouchedFileInputDto>());
    }

    private static string ExtractClaudeMessageText(JsonElement msg)
    {
        if (!msg.TryGetProperty("content", out var content)) return "";
        if (content.ValueKind == JsonValueKind.String)
            return CleanPromptTitle(content.GetString() ?? "");

        if (content.ValueKind == JsonValueKind.Array)
        {
            foreach (var item in content.EnumerateArray())
            {
                if (item.ValueKind != JsonValueKind.Object) continue;
                string blockType = GetJsonString(item, "type");
                if (string.Equals(blockType, "tool_result", StringComparison.OrdinalIgnoreCase)) continue;
                string text = GetJsonString(item, "text");
                if (string.IsNullOrWhiteSpace(text)) text = GetJsonString(item, "input_text");
                string cleaned = CleanPromptTitle(text);
                if (!string.IsNullOrWhiteSpace(cleaned))
                    return cleaned;
            }
        }
        return "";
    }

    private static string CleanPromptTitle(string raw)
    {
        if (string.IsNullOrWhiteSpace(raw)) return "";
        string stripped = XmlTagStripRx.Replace(raw, " ");
        string collapsed = WhitespaceCollapseRx.Replace(stripped, " ").Trim();
        if (collapsed.Length == 0) return "";
        if (collapsed.Length > 72) collapsed = collapsed[..69] + "...";
        return collapsed;
    }

    private static string GetJsonString(JsonElement el, string prop)
        => el.TryGetProperty(prop, out var v) && v.ValueKind == JsonValueKind.String ? (v.GetString() ?? "") : "";

    private static long GetJsonInt64(JsonElement el, string prop)
        => el.TryGetProperty(prop, out var v) && v.ValueKind == JsonValueKind.Number && v.TryGetInt64(out long n) ? n : 0;

    private static readonly Regex ArchivedAnnotationRegex =
        new(@"\barchived\s*:\s*true\b", RegexOptions.IgnoreCase | RegexOptions.Compiled);

    private HashSet<string> ScanArchivedAntigravityIds()
    {
        var archived = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        try
        {
            string dir = _paths.AntigravityAnnotationsDir;
            if (string.IsNullOrWhiteSpace(dir) || !Directory.Exists(dir))
                return archived;

            foreach (var file in Directory.EnumerateFiles(dir, "*.pbtxt"))
            {
                try
                {
                    string content = File.ReadAllText(file, Encoding.UTF8);
                    if (ArchivedAnnotationRegex.IsMatch(content))
                    {
                        string id = Path.GetFileNameWithoutExtension(file);
                        if (!string.IsNullOrWhiteSpace(id))
                            archived.Add(id);
                    }
                }
                catch { }
            }
        }
        catch { }
        return archived;
    }

    private sealed record HubConvInfo(string Title, string Summary, bool IsRunning, DateTimeOffset? UpdateTimeUtc, string ParentConversationId);

    private async Task<(Dictionary<string, HubConvInfo> Map, bool Succeeded)> QueryAntigravityHubAsync(CancellationToken ct)
    {
        var map = new Dictionary<string, HubConvInfo>(StringComparer.OrdinalIgnoreCase);
        bool succeeded = false;
        try
        {
            string daemonDir = Path.Combine(_paths.AntigravityRoot, "daemon");
            if (!Directory.Exists(daemonDir)) return (map, false);

            var hubFiles = Directory.GetFiles(daemonDir, "hub_*.json")
                .Select(p => new FileInfo(p))
                .OrderByDescending(f => f.LastWriteTimeUtc)
                .Take(4);

            foreach (var fi in hubFiles)
            {
                try
                {
                    using var doc = JsonDocument.Parse(File.ReadAllText(fi.FullName, Encoding.UTF8));
                    var root = doc.RootElement;
                    int pid = root.TryGetProperty("pid", out var pidEl) && pidEl.TryGetInt32(out int p) ? p : 0;
                    int port = root.TryGetProperty("httpPort", out var portEl) && portEl.TryGetInt32(out int pt) ? pt : 0;
                    string csrf = root.TryGetProperty("csrfToken", out var cEl) ? (cEl.GetString() ?? "") : "";
                    if (port <= 0 || string.IsNullOrWhiteSpace(csrf)) continue;
                    if (pid > 0 && !IsProcessAlive(pid)) continue;

                    using var req = new HttpRequestMessage(HttpMethod.Post, $"http://127.0.0.1:{port}/product.v1.ConversationService/ListConversations");
                    req.Headers.TryAddWithoutValidation("Connect-Protocol-Version", "1");
                    req.Headers.TryAddWithoutValidation("x-codeium-csrf-token", csrf);
                    req.Headers.TryAddWithoutValidation("x-antigravity-csrf-token", csrf);
                    req.Content = new StringContent("{\"pageSize\":40,\"includeArchived\":false}", Encoding.UTF8, "application/json");

                    using var resp = await _hubHttp.SendAsync(req, ct);
                    if (!resp.IsSuccessStatusCode) continue;

                    var body = await resp.Content.ReadAsStringAsync(ct);
                    using var rdoc = JsonDocument.Parse(body);
                    if (!rdoc.RootElement.TryGetProperty("conversations", out var arr) || arr.ValueKind != JsonValueKind.Array)
                        continue;

                    foreach (var item in arr.EnumerateArray())
                    {
                        string id = item.TryGetProperty("id", out var idEl) ? (idEl.GetString() ?? "") : "";
                        if (string.IsNullOrWhiteSpace(id)) continue;

                        string title = "";
                        bool isArchived = false;
                        if (item.TryGetProperty("annotations", out var ann) && ann.ValueKind == JsonValueKind.Object)
                        {
                            if (ann.TryGetProperty("archived", out var archEl) && archEl.ValueKind == JsonValueKind.True)
                                isArchived = true;
                            if (ann.TryGetProperty("title", out var tEl) && tEl.ValueKind == JsonValueKind.String)
                                title = tEl.GetString() ?? "";
                        }
                        if (isArchived) continue;

                        string parentId = "";
                        if (item.TryGetProperty("metadata", out var meta) && meta.ValueKind == JsonValueKind.Object &&
                            meta.TryGetProperty("parentConversationId", out var pEl) && pEl.ValueKind == JsonValueKind.String)
                            parentId = pEl.GetString() ?? "";

                        string summary = "";
                        bool running = false;
                        DateTimeOffset? upd = null;
                        if (item.TryGetProperty("state", out var st) && st.ValueKind == JsonValueKind.Object)
                        {
                            if (st.TryGetProperty("summary", out var sEl) && sEl.ValueKind == JsonValueKind.String)
                                summary = sEl.GetString() ?? "";
                            if (st.TryGetProperty("runState", out var rsEl) && rsEl.ValueKind == JsonValueKind.String)
                                running = string.Equals(rsEl.GetString(), "RUN_STATE_RUNNING", StringComparison.OrdinalIgnoreCase);
                            if (st.TryGetProperty("updateTime", out var uEl) && uEl.ValueKind == JsonValueKind.String &&
                                DateTimeOffset.TryParse(uEl.GetString(), out var parsedUpd))
                                upd = parsedUpd.ToUniversalTime();
                        }
                        map[id] = new HubConvInfo(title, summary, running, upd, parentId);
                    }
                    succeeded = true;
                    break;
                }
                catch { }
            }
        }
        catch { }
        return (map, succeeded);
    }

    private HashSet<string> ScanPresenceLocks()
    {
        var set = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        try
        {
            string dir = Path.Combine(_paths.AntigravityRoot, "presence");
            if (!Directory.Exists(dir)) return set;
            foreach (var f in Directory.GetFiles(dir, "*.lock"))
            {
                string id = Path.GetFileNameWithoutExtension(f);
                if (!string.IsNullOrWhiteSpace(id)) set.Add(id);
            }
        }
        catch { }
        return set;
    }

    private sealed record RawAgRow(
        string ConversationId,
        string Title,
        string Preview,
        int StepCount,
        DateTimeOffset LastModifiedUtc,
        string WorkspaceUris,
        string Status,
        string AgentName,
        string ParentConversationId,
        bool NotFullyIdle);

    private List<RawAgRow> ReadAntigravityDbCached()
    {
        if (!File.Exists(_paths.AntigravitySummariesDb)) return _cachedAgRows;
        var sig = SafeSqliteReader.GetSignatureWithWal(_paths.AntigravitySummariesDb);
        if (sig == _lastAgDbSig && _cachedAgRows.Count > 0) return _cachedAgRows;

        var rows = SafeSqliteReader.ReadWithSnapshot(_paths.AntigravitySummariesDb, conn =>
        {
            var list = new List<RawAgRow>();
            using var cmd = conn.CreateCommand();
            cmd.CommandText = @"
                SELECT conversation_id, title, preview, step_count, last_modified_time,
                       workspace_uris, status, agent_name, parent_conversation_id, not_fully_idle
                FROM conversation_summaries
                ORDER BY last_modified_time DESC
                LIMIT 80;";
            using var r = cmd.ExecuteReader();
            while (r.Read())
            {
                string id = SafeGetString(r, 0);
                string title = SafeGetString(r, 1);
                string preview = SafeGetString(r, 2);
                int steps = r.IsDBNull(3) ? 0 : r.GetInt32(3);
                DateTimeOffset mod = ParseDbTimestamp(r, 4);
                string wsUris = SafeGetString(r, 5);
                string status = SafeGetString(r, 6);
                string agentName = SafeGetString(r, 7);
                string parentId = SafeGetString(r, 8);
                bool notIdle = !r.IsDBNull(9) && Convert.ToInt64(r.GetValue(9)) != 0;
                list.Add(new RawAgRow(id, title, preview, steps, mod, wsUris, status, agentName, parentId, notIdle));
            }
            return list;
        }, maxBytes: 128L * 1024 * 1024);

        if (rows != null)
        {
            _lastAgDbSig = sig;
            _cachedAgRows = rows;
        }
        return _cachedAgRows;
    }

    private sealed record RawCursorRow(string Id, string Title, string Workspace, DateTimeOffset UpdatedAtUtc);

    private List<RawCursorRow> ReadCursorDbCached()
    {
        string dbPath = Path.Combine(_paths.CursorGlobalStorageDir, "conversation-search.db");
        if (!File.Exists(dbPath)) return _cachedCursorRows;
        var sig = SafeSqliteReader.GetSignatureWithWal(dbPath);
        if (sig == _lastCursorDbSig && _cachedCursorRows.Count > 0) return _cachedCursorRows;

        var rows = SafeSqliteReader.ReadWithSnapshot(dbPath, conn =>
        {
            var list = new List<RawCursorRow>();
            try
            {
                using var cmd = conn.CreateCommand();
                cmd.CommandText = "SELECT id, title, scope, updated_at FROM conversations WHERE COALESCE(is_archived, 0) = 0 ORDER BY updated_at DESC LIMIT 20;";
                using var r = cmd.ExecuteReader();
                while (r.Read())
                {
                    list.Add(new RawCursorRow(
                        SafeGetString(r, 0),
                        SafeGetString(r, 1),
                        SafeGetString(r, 2),
                        ParseDbTimestamp(r, 3)));
                }
            }
            catch { }
            return list;
        }, maxBytes: 256L * 1024 * 1024);

        if (rows != null)
        {
            _lastCursorDbSig = sig;
            _cachedCursorRows = rows;
        }
        return _cachedCursorRows;
    }

    private static bool IsAgRunning(string status, bool notFullyIdle, HubConvInfo? hub)
    {
        if (hub != null && hub.IsRunning) return true;
        if (notFullyIdle) return true;
        return status.Contains("RUNNING", StringComparison.OrdinalIgnoreCase);
    }

    internal static string ParseWorkspacePath(string raw)
    {
        if (string.IsNullOrWhiteSpace(raw)) return "";
        string candidate = raw.Trim();
        if (candidate.StartsWith("[", StringComparison.Ordinal))
        {
            try
            {
                var arr = JsonSerializer.Deserialize<List<string>>(candidate);
                candidate = arr?.FirstOrDefault(s => !string.IsNullOrWhiteSpace(s)) ?? "";
            }
            catch { }
        }
        else if (candidate.Contains(',', StringComparison.Ordinal) && candidate.Contains("file://", StringComparison.OrdinalIgnoreCase))
        {
            candidate = candidate.Split(',')[0].Trim();
        }

        if (candidate.StartsWith("file://", StringComparison.OrdinalIgnoreCase))
        {
            try
            {
                string unescaped = Uri.UnescapeDataString(candidate);
                var uri = new Uri(unescaped);
                candidate = uri.LocalPath;
            }
            catch
            {
                candidate = Uri.UnescapeDataString(candidate.Replace("file:///", "").Replace("file://", ""));
            }
        }
        return NormalizePath(candidate);
    }

    private static readonly ConcurrentDictionary<string, (long Ticks, long Len, string Workspace)> TranscriptWorkspaceCache =
        new(StringComparer.OrdinalIgnoreCase);

    private static readonly Regex WindowsPathInTranscriptRegex =
        new(@"(?<![A-Za-z0-9_])([A-Za-z]:(?:\\\\|\\|/)[^\r\n""'<>|*?\t`]+)", RegexOptions.Compiled);

    private static readonly string[] IgnoredInternalPathFragments =
    {
        @"\.gemini\antigravity\brain\",
        @"\.gemini\antigravity\annotations\",
        @"\.gemini\antigravity\conversations\",
        @"\.gemini\antigravity\daemon\",
        @"\.gemini\antigravity\presence\",
        @"\.gemini\config\",
        @"\.graphify\",
        @"\local-aide\state\",
        @"\appdata\roaming\",
        @"\appdata\local\microsoft\",
        @"\appdata\local\packages\",
        @"\appdata\local\programs\",
        @"\appdata\local\python\",
        @"\appdata\local\google\",
        @"\appdata\local\cursor\",
        @"\windows\",
        @"\program files",
        @"\programdata\"
    };

    public static string InferWorkspaceFromTranscript(string transcriptPath)
    {
        if (string.IsNullOrWhiteSpace(transcriptPath) || !File.Exists(transcriptPath))
            return "";

        try
        {
            var fi = new FileInfo(transcriptPath);
            if (fi.Length == 0) return "";

            if (TranscriptWorkspaceCache.TryGetValue(transcriptPath, out var cached)
                && cached.Ticks == fi.LastWriteTimeUtc.Ticks
                && cached.Len == fi.Length)
            {
                return cached.Workspace;
            }

            string ws = ExtractWorkspaceFromTranscriptHead(transcriptPath);
            if (string.IsNullOrWhiteSpace(ws))
            {
                ws = ScanTranscriptForDominantRepoRoot(transcriptPath, fi.Length);
            }

            TranscriptWorkspaceCache[transcriptPath] = (fi.LastWriteTimeUtc.Ticks, fi.Length, ws);
            return ws;
        }
        catch
        {
            return "";
        }
    }

    private static string ScanTranscriptForDominantRepoRoot(string transcriptPath, long fileLength)
    {
        const int HeadBytes = 64 * 1024;
        const int TailBytes = 128 * 1024;
        var chunks = new List<string>(2);

        using (var fs = new FileStream(transcriptPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
        {
            if (fileLength <= HeadBytes + TailBytes)
            {
                var buf = new byte[fileLength];
                int read = fs.Read(buf, 0, buf.Length);
                chunks.Add(Encoding.UTF8.GetString(buf, 0, read));
            }
            else
            {
                var head = new byte[HeadBytes];
                int hRead = fs.Read(head, 0, head.Length);
                chunks.Add(Encoding.UTF8.GetString(head, 0, hRead));

                fs.Seek(-TailBytes, SeekOrigin.End);
                var tail = new byte[TailBytes];
                int tRead = fs.Read(tail, 0, tail.Length);
                chunks.Add(Encoding.UTF8.GetString(tail, 0, tRead));
            }
        }

        var scores = new Dictionary<string, (int Hits, bool HasGraph)>(StringComparer.OrdinalIgnoreCase);
        var ancestorCache = new Dictionary<string, (string RepoRoot, bool HasGraph)>(StringComparer.OrdinalIgnoreCase);

        foreach (var text in chunks)
        {
            foreach (Match m in WindowsPathInTranscriptRegex.Matches(text))
            {
                string raw = m.Groups[1].Value;
                if (raw.Length < 4 || raw.Length > 260) continue;

                string cleaned = raw.Replace("\\\\", "\\").Replace('/', '\\');
                cleaned = cleaned.TrimEnd('\\', ',', ';', '.', ')', ']', '}', ':', '"', '\'');
                int hashIdx = cleaned.IndexOf('#');
                if (hashIdx > 3) cleaned = cleaned[..hashIdx];
                int lineColon = cleaned.IndexOf(':', 3);
                if (lineColon > 3) cleaned = cleaned[..lineColon];
                if (cleaned.Length < 4) continue;

                string lower = cleaned.ToLowerInvariant();
                bool skip = false;
                for (int i = 0; i < IgnoredInternalPathFragments.Length; i++)
                {
                    if (lower.Contains(IgnoredInternalPathFragments[i], StringComparison.Ordinal))
                    {
                        skip = true;
                        break;
                    }
                }
                if (skip) continue;

                string probeDir = cleaned;
                if (!Directory.Exists(probeDir))
                {
                    if (File.Exists(probeDir))
                    {
                        try { probeDir = Path.GetDirectoryName(probeDir) ?? ""; } catch { probeDir = ""; }
                    }
                    else
                    {
                        int sp = probeDir.IndexOf(' ');
                        string trimmedAtSpace = sp > 3 ? probeDir[..sp].TrimEnd('\\', ',', ';', '.', ')', ']', '}') : "";
                        if (!string.IsNullOrEmpty(trimmedAtSpace) && (Directory.Exists(trimmedAtSpace) || File.Exists(trimmedAtSpace)))
                        {
                            probeDir = Directory.Exists(trimmedAtSpace)
                                ? trimmedAtSpace
                                : (Path.GetDirectoryName(trimmedAtSpace) ?? "");
                        }
                        else
                        {
                            try { probeDir = Path.GetDirectoryName(probeDir) ?? ""; } catch { probeDir = ""; }
                        }
                    }
                }
                if (string.IsNullOrWhiteSpace(probeDir) || !Directory.Exists(probeDir)) continue;

                if (!ancestorCache.TryGetValue(probeDir, out var resolved))
                {
                    resolved = FindNearestRepoRoot(probeDir);
                    ancestorCache[probeDir] = resolved;
                }
                if (string.IsNullOrWhiteSpace(resolved.RepoRoot)) continue;

                if (scores.TryGetValue(resolved.RepoRoot, out var prev))
                    scores[resolved.RepoRoot] = (prev.Hits + 1, prev.HasGraph || resolved.HasGraph);
                else
                    scores[resolved.RepoRoot] = (1, resolved.HasGraph);
            }
        }

        if (scores.Count == 0) return "";

        return scores
            .OrderByDescending(kv => kv.Value.HasGraph)
            .ThenByDescending(kv => kv.Value.Hits)
            .First().Key;
    }

    private static (string RepoRoot, bool HasGraph) FindNearestRepoRoot(string startDir)
    {
        string? cur = NormalizePath(startDir);
        for (int depth = 0; depth < 8 && !string.IsNullOrWhiteSpace(cur); depth++)
        {
            if (cur.Length <= 3) break;
            bool hasGraph = File.Exists(Path.Combine(cur, "graphify-out", "graph.json"));
            bool hasGit = Directory.Exists(Path.Combine(cur, ".git")) || File.Exists(Path.Combine(cur, ".git"));
            if (hasGraph || hasGit)
            {
                return (cur, hasGraph);
            }
            try
            {
                var parent = Directory.GetParent(cur);
                cur = parent != null ? NormalizePath(parent.FullName) : null;
            }
            catch
            {
                break;
            }
        }
        return ("", false);
    }

    private static string ExtractWorkspaceFromTranscriptHead(string transcriptPath)
    {
        try
        {
            using var fs = new FileStream(transcriptPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            using var sr = new StreamReader(fs, Encoding.UTF8);
            for (int i = 0; i < 6 && !sr.EndOfStream; i++)
            {
                var line = sr.ReadLine();
                if (string.IsNullOrWhiteSpace(line) || !line.Contains("Active Workspaces", StringComparison.OrdinalIgnoreCase))
                    continue;
                int idx = line.IndexOf("Active Workspaces:", StringComparison.OrdinalIgnoreCase);
                if (idx < 0) continue;
                var tail = line[(idx + "Active Workspaces:".Length)..];
                foreach (var token in tail.Split(new[] { "\\n", "\n", ",", "\"" }, StringSplitOptions.RemoveEmptyEntries))
                {
                    var clean = token.Trim().TrimStart('-', '*').Trim();
                    if (clean.Length >= 3 && clean[1] == ':' && Directory.Exists(clean))
                        return NormalizePath(clean);
                }
            }
        }
        catch { }
        return "";
    }

    public static string NormalizePath(string raw)
    {
        if (string.IsNullOrWhiteSpace(raw)) return "";
        string s = raw.Trim().Trim('"');
        if (s.Contains('%'))
        {
            try { s = Uri.UnescapeDataString(s); } catch { }
        }
        s = s.Replace('/', Path.DirectorySeparatorChar);
        if (s.Length >= 3 && (s[0] == '\\' || s[0] == '/') && char.IsLetter(s[1]) && s[2] == ':')
            s = s[1..];
        if (s.Length >= 2 && char.IsLetter(s[0]) && s[1] == ':')
            s = char.ToUpperInvariant(s[0]) + s[1..];
        return s.TrimEnd(Path.DirectorySeparatorChar);
    }

    private static string SafeGetString(SqliteDataReader r, int idx)
        => r.IsDBNull(idx) ? "" : (r.GetValue(idx)?.ToString() ?? "");

    private static DateTimeOffset ParseDbTimestamp(SqliteDataReader r, int idx)
    {
        if (r.IsDBNull(idx)) return DateTimeOffset.MinValue;
        var val = r.GetValue(idx);
        if (val is long l)
            return l > 10_000_000_000L ? DateTimeOffset.FromUnixTimeMilliseconds(l) : DateTimeOffset.FromUnixTimeSeconds(l);
        if (val is double d)
            return d > 10_000_000_000.0 ? DateTimeOffset.FromUnixTimeMilliseconds((long)d) : DateTimeOffset.FromUnixTimeSeconds((long)d);
        if (DateTimeOffset.TryParse(val?.ToString(), out var dt))
            return dt.ToUniversalTime();
        return DateTimeOffset.MinValue;
    }

    private void DiscoverDeclarativeHarnessSessions(
        Dictionary<string, ChatTabDescriptor> discovered,
        HashSet<string> pinned,
        DateTimeOffset nowUtc)
    {
        if (_harnessRegistry == null) return;
        try
        {
            var doc = _harnessRegistry.LoadRegistry();
            var optedOut = _harnessRegistry.GetOptedOutHarnessIds();
            foreach (var h in doc.Harnesses)
            {
                if (optedOut.Contains(h.Id)) continue;
                if (h.SessionSources == null || h.SessionSources.Count == 0) continue;
                var hostKind = ParseHostKind(h.Id);
                // Antigravity, Cursor, Claude Code, and Codex CLI have dedicated first-class discovery above
                if (hostKind == ChatHostKind.Antigravity
                    || hostKind == ChatHostKind.Cursor
                    || hostKind == ChatHostKind.ClaudeCode
                    || hostKind == ChatHostKind.Codex)
                {
                    continue;
                }

                string detectedDir = "";
                foreach (var dp in h.DetectPaths ?? Array.Empty<string>())
                {
                    string exp = _harnessRegistry.ExpandPathTemplate(dp, "");
                    if (Directory.Exists(exp)) { detectedDir = exp; break; }
                }

                foreach (var src in h.SessionSources)
                {
                    string resolved = _harnessRegistry.ExpandPathTemplate(src.Path, detectedDir);
                    if (string.IsNullOrWhiteSpace(resolved)) continue;
                    try
                    {
                        ScanRecentSessionPath(h, hostKind, src.Kind, resolved, discovered, pinned, nowUtc);
                    }
                    catch { }
                }
            }
        }
        catch { }
    }

    private void ScanRecentSessionPath(
        HarnessDescriptor h,
        ChatHostKind hostKind,
        string kind,
        string resolvedPath,
        Dictionary<string, ChatTabDescriptor> discovered,
        HashSet<string> pinned,
        DateTimeOffset nowUtc)
    {
        string k = (kind ?? "").Trim().ToLowerInvariant();
        if (k == "aider-history" && File.Exists(resolvedPath))
        {
            var mtime = new DateTimeOffset(File.GetLastWriteTimeUtc(resolvedPath), TimeSpan.Zero);
            string id = $"aider:{Path.GetFileName(Path.GetDirectoryName(resolvedPath) ?? "home")}";
            if (!discovered.ContainsKey(id) && ((nowUtc - mtime).TotalHours <= 24 || pinned.Contains(id)))
            {
                bool active = (nowUtc - mtime).TotalMinutes <= ActiveWindowMinutes;
                discovered[id] = new ChatTabDescriptor(
                    id, hostKind, h.ShortBadge, "Aider Session", "Recent .aider.chat.history.md",
                    Path.GetDirectoryName(resolvedPath) ?? "", resolvedPath, "", 0, 0,
                    active, active, pinned.Contains(id), mtime, "aider",
                    Array.Empty<ChildSubagentNode>(), h.Id, h.AccentColorDark, h.AccentColorLight);
            }
            return;
        }

        if (k == "zed-sqlite" && File.Exists(resolvedPath))
        {
            SafeSqliteReader.WithSnapshotConnection(resolvedPath, conn =>
            {
                try
                {
                    using var cmd = conn.CreateCommand();
                    cmd.CommandText = "SELECT id, summary, updated_at FROM threads ORDER BY updated_at DESC LIMIT 8";
                    using var rdr = cmd.ExecuteReader();
                    while (rdr.Read())
                    {
                        string tid = rdr.IsDBNull(0) ? "" : rdr.GetValue(0)?.ToString() ?? "";
                        if (string.IsNullOrWhiteSpace(tid) || discovered.ContainsKey(tid)) continue;
                        string title = rdr.IsDBNull(1) ? "Zed Thread" : rdr.GetValue(1)?.ToString() ?? "Zed Thread";
                        var ts = ParseDbTimestamp(rdr, 2);
                        if (ts == DateTimeOffset.MinValue) ts = new DateTimeOffset(File.GetLastWriteTimeUtc(resolvedPath), TimeSpan.Zero);
                        if ((nowUtc - ts).TotalHours > 24 && !pinned.Contains(tid)) continue;
                        bool active = (nowUtc - ts).TotalMinutes <= ActiveWindowMinutes;
                        discovered[tid] = new ChatTabDescriptor(
                            tid, hostKind, h.ShortBadge, title, "Zed Assistant", "", "", "", 0, 0,
                            active, active, pinned.Contains(tid), ts, "zed",
                            Array.Empty<ChildSubagentNode>(), h.Id, h.AccentColorDark, h.AccentColorLight);
                    }
                }
                catch { }
            });
            return;
        }

        if (!Directory.Exists(resolvedPath)) return;

        if (k == "cline-tasks")
        {
            foreach (var dir in Directory.EnumerateDirectories(resolvedPath).OrderByDescending(Directory.GetLastWriteTimeUtc).Take(6))
            {
                string taskId = Path.GetFileName(dir);
                string id = $"{h.Id}:{taskId}";
                if (discovered.ContainsKey(id)) continue;
                var ts = new DateTimeOffset(Directory.GetLastWriteTimeUtc(dir), TimeSpan.Zero);
                if ((nowUtc - ts).TotalHours > 24 && !pinned.Contains(id)) continue;

                string title = $"{h.DisplayName} Task {ShortId(taskId)}";
                string model = "";
                long inTok = 0, cacheRead = 0, outTok = 0;
                int turns = 0;
                string uiPath = Path.Combine(dir, "ui_messages.json");
                if (File.Exists(uiPath))
                {
                    try
                    {
                        using var doc = JsonDocument.Parse(File.ReadAllText(uiPath, Encoding.UTF8));
                        if (doc.RootElement.ValueKind == JsonValueKind.Array)
                        {
                            foreach (var item in doc.RootElement.EnumerateArray())
                            {
                                string say = GetJsonString(item, "say");
                                string txt = GetJsonString(item, "text");
                                if (string.Equals(say, "task", StringComparison.OrdinalIgnoreCase) && !string.IsNullOrWhiteSpace(txt))
                                {
                                    string cleaned = CleanPromptTitle(txt);
                                    if (!string.IsNullOrWhiteSpace(cleaned)) title = cleaned;
                                }
                                else if (string.Equals(say, "api_req_started", StringComparison.OrdinalIgnoreCase) && txt.TrimStart().StartsWith('{'))
                                {
                                    try
                                    {
                                        using var pd = JsonDocument.Parse(txt);
                                        var p = pd.RootElement;
                                        string m = GetJsonString(p, "model");
                                        if (!string.IsNullOrWhiteSpace(m)) model = m;
                                        inTok += GetJsonInt64(p, "tokensIn") + GetJsonInt64(p, "cacheWrites");
                                        cacheRead += GetJsonInt64(p, "cacheReads");
                                        outTok += GetJsonInt64(p, "tokensOut");
                                        turns++;
                                    }
                                    catch { }
                                }
                            }
                        }
                    }
                    catch { }
                }

                bool active = (nowUtc - ts).TotalMinutes <= ActiveWindowMinutes;
                discovered[id] = new ChatTabDescriptor(
                    id, hostKind, h.ShortBadge, title, h.DisplayName,
                    "", File.Exists(uiPath) ? uiPath : "", "", 0, turns,
                    active, active, pinned.Contains(id), ts, h.Id,
                    Array.Empty<ChildSubagentNode>(), h.Id, h.AccentColorDark, h.AccentColorLight);

                if (!string.IsNullOrWhiteSpace(model) || inTok + cacheRead + outTok > 0)
                {
                    _discoveredTelemetry[id] = new PerChatTelemetryDto
                    {
                        ChatId = id,
                        Host = h.Id,
                        ModelId = model,
                        CurrentFocus = title,
                        InputTokens = inTok,
                        CacheReadTokens = cacheRead,
                        OutputTokens = outTok,
                        Turns = turns,
                        LastActivityUtc = ts.ToString("o", CultureInfo.InvariantCulture)
                    };
                }
            }
            return;
        }

        string pattern = k switch
        {
            "claude-jsonl" or "codex-jsonl" => "*.jsonl",
            "windsurf-metadata" => "*.pb",
            "gemini-cli-json" => "session-*.json",
            _ => "*.json"
        };

        foreach (var file in Directory.EnumerateFiles(resolvedPath, pattern, SearchOption.AllDirectories)
            .Select(f => new FileInfo(f))
            .OrderByDescending(fi => fi.LastWriteTimeUtc)
            .Take(6))
        {
            if (k == "vscode-chat-sessions" && !file.FullName.Contains("chatSessions", StringComparison.OrdinalIgnoreCase))
                continue;

            var ts = new DateTimeOffset(file.LastWriteTimeUtc, TimeSpan.Zero);
            string baseId = Path.GetFileNameWithoutExtension(file.Name);
            string id = $"{h.Id}:{baseId}";
            if (discovered.ContainsKey(id)) continue;
            if ((nowUtc - ts).TotalHours > 24 && !pinned.Contains(id)) continue;

            string title = $"{h.DisplayName} ({ShortId(baseId)})";
            string preview = k == "windsurf-metadata" ? "Cascade activity (encrypted metadata)" : h.DisplayName;
            string ws = "";
            string model = "";
            long inTok = 0, cacheRead = 0, outTok = 0;
            int turns = 0;

            if (k != "windsurf-metadata")
            {
                EnrichJsonSession(k, file, ref title, ref ws, ref model, ref inTok, ref cacheRead, ref outTok, ref turns);
            }

            bool active = (nowUtc - ts).TotalMinutes <= ActiveWindowMinutes;
            discovered[id] = new ChatTabDescriptor(
                id, hostKind, h.ShortBadge, title, preview,
                ws, file.FullName, "", 0, turns, active, active, pinned.Contains(id), ts, h.Id,
                Array.Empty<ChildSubagentNode>(), h.Id, h.AccentColorDark, h.AccentColorLight);

            if (!string.IsNullOrWhiteSpace(model) || inTok + cacheRead + outTok > 0)
            {
                _discoveredTelemetry[id] = new PerChatTelemetryDto
                {
                    ChatId = id,
                    Host = h.Id,
                    ModelId = model,
                    CurrentFocus = title,
                    InputTokens = inTok,
                    CacheReadTokens = cacheRead,
                    OutputTokens = outTok,
                    Turns = turns,
                    LastActivityUtc = ts.ToString("o", CultureInfo.InvariantCulture)
                };
            }
        }
    }

    private static void EnrichJsonSession(
        string kind,
        FileInfo file,
        ref string title,
        ref string ws,
        ref string model,
        ref long inTok,
        ref long cacheRead,
        ref long outTok,
        ref int turns)
    {
        try
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(file.FullName, Encoding.UTF8));
            var root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object) return;

            if (kind == "vscode-chat-sessions")
            {
                string customTitle = CleanPromptTitle(GetJsonString(root, "customTitle"));
                if (!string.IsNullOrWhiteSpace(customTitle)) title = customTitle;

                string? chatDir = file.DirectoryName;
                string? wsHashDir = chatDir != null ? Path.GetDirectoryName(chatDir) : null;
                if (!string.IsNullOrWhiteSpace(wsHashDir))
                {
                    string wsJson = Path.Combine(wsHashDir, "workspace.json");
                    if (File.Exists(wsJson))
                    {
                        try
                        {
                            using var wdoc = JsonDocument.Parse(File.ReadAllText(wsJson, Encoding.UTF8));
                            string folder = GetJsonString(wdoc.RootElement, "folder");
                            if (!string.IsNullOrWhiteSpace(folder)) ws = ParseWorkspacePath(folder);
                        }
                        catch { }
                    }
                }

                if (root.TryGetProperty("requests", out var reqs) && reqs.ValueKind == JsonValueKind.Array)
                {
                    foreach (var req in reqs.EnumerateArray())
                    {
                        string m = GetJsonString(req, "modelId");
                        if (!string.IsNullOrWhiteSpace(m)) model = m;
                        if (req.TryGetProperty("message", out var msgObj) && msgObj.ValueKind == JsonValueKind.Object)
                        {
                            string t = CleanPromptTitle(GetJsonString(msgObj, "text"));
                            if (!string.IsNullOrWhiteSpace(t)) title = t;
                        }
                        if (req.TryGetProperty("result", out var res) && res.ValueKind == JsonValueKind.Object
                            && res.TryGetProperty("metadata", out var meta) && meta.ValueKind == JsonValueKind.Object)
                        {
                            inTok += GetJsonInt64(meta, "promptTokens");
                            outTok += GetJsonInt64(meta, "outputTokens");
                            turns++;
                        }
                    }
                }
            }
            else if (kind == "opencode-json")
            {
                string t = CleanPromptTitle(GetJsonString(root, "title"));
                if (!string.IsNullOrWhiteSpace(t)) title = t;
                string dir = GetJsonString(root, "directory");
                if (!string.IsNullOrWhiteSpace(dir)) ws = NormalizePath(dir);
            }
            else if (kind == "continue-sessions")
            {
                string t = CleanPromptTitle(GetJsonString(root, "title"));
                if (!string.IsNullOrWhiteSpace(t)) title = t;
                string dir = GetJsonString(root, "workspaceDirectory");
                if (!string.IsNullOrWhiteSpace(dir)) ws = NormalizePath(dir);
                if (root.TryGetProperty("history", out var hist) && hist.ValueKind == JsonValueKind.Array)
                {
                    foreach (var entry in hist.EnumerateArray())
                    {
                        string mt = GetJsonString(entry, "modelTitle");
                        if (!string.IsNullOrWhiteSpace(mt)) model = mt;
                        if (entry.TryGetProperty("message", out var msg) && msg.ValueKind == JsonValueKind.Object
                            && msg.TryGetProperty("usage", out var u) && u.ValueKind == JsonValueKind.Object)
                        {
                            inTok += GetJsonInt64(u, "promptTokens") + GetJsonInt64(u, "input_tokens");
                            cacheRead += GetJsonInt64(u, "cache_read_input_tokens");
                            outTok += GetJsonInt64(u, "completionTokens") + GetJsonInt64(u, "output_tokens");
                            turns++;
                        }
                    }
                }
            }
            else if (kind == "gemini-cli-json")
            {
                if (root.TryGetProperty("messages", out var msgs) && msgs.ValueKind == JsonValueKind.Array)
                {
                    foreach (var m in msgs.EnumerateArray())
                    {
                        string mType = GetJsonString(m, "type");
                        if (string.Equals(mType, "user", StringComparison.OrdinalIgnoreCase))
                        {
                            string t = CleanPromptTitle(GetJsonString(m, "content"));
                            if (!string.IsNullOrWhiteSpace(t)) title = t;
                        }
                        string mdl = GetJsonString(m, "model");
                        if (!string.IsNullOrWhiteSpace(mdl)) model = mdl;
                        if (m.TryGetProperty("tokens", out var tok) && tok.ValueKind == JsonValueKind.Object)
                        {
                            long rawIn = GetJsonInt64(tok, "input");
                            long cached = GetJsonInt64(tok, "cached");
                            inTok += Math.Max(0, rawIn - cached);
                            cacheRead += cached;
                            outTok += GetJsonInt64(tok, "output") + GetJsonInt64(tok, "thoughts");
                            turns++;
                        }
                    }
                }
            }
        }
        catch { }
    }

    public static ChatHostKind ParseHostKind(string host) => (host ?? "").Trim().ToLowerInvariant() switch
    {
        "antigravity" or "gemini" => ChatHostKind.Antigravity,
        "cursor" => ChatHostKind.Cursor,
        "claude" or "claude-code" or "claudecode" => ChatHostKind.ClaudeCode,
        "codex" or "codex-cli" or "codexcli" => ChatHostKind.Codex,
        "vscode" or "vs-code" or "code" => ChatHostKind.VSCode,
        "windsurf" => ChatHostKind.Windsurf,
        "cline" => ChatHostKind.Cline,
        "opencode" or "open-code" => ChatHostKind.OpenCode,
        "roocode" or "roo-code" or "roo" => ChatHostKind.RooCode,
        "continue" => ChatHostKind.Continue,
        "aider" => ChatHostKind.Aider,
        "zed" => ChatHostKind.Zed,
        "gemini-cli" => ChatHostKind.GeminiCli,
        "kilocode" or "kilo-code" or "kilo" => ChatHostKind.KiloCode,
        _ => ChatHostKind.Antigravity
    };

    public static string HostToBadge(ChatHostKind kind) => kind switch
    {
        ChatHostKind.Antigravity => "AG",
        ChatHostKind.Cursor => "CR",
        ChatHostKind.ClaudeCode => "CC",
        ChatHostKind.Codex => "CX",
        ChatHostKind.VSCode => "VS",
        ChatHostKind.Windsurf => "WS",
        ChatHostKind.Cline => "CL",
        ChatHostKind.OpenCode => "OC",
        ChatHostKind.RooCode => "RC",
        ChatHostKind.Continue => "CN",
        ChatHostKind.Aider => "AD",
        ChatHostKind.Zed => "ZD",
        ChatHostKind.GeminiCli => "GM",
        ChatHostKind.KiloCode => "KC",
        _ => "ALL"
    };

    public static string HostToHarnessId(ChatHostKind kind) => kind switch
    {
        ChatHostKind.Antigravity => "antigravity",
        ChatHostKind.Cursor => "cursor",
        ChatHostKind.ClaudeCode => "claude",
        ChatHostKind.Codex => "codex",
        ChatHostKind.VSCode => "vscode",
        ChatHostKind.Windsurf => "windsurf",
        ChatHostKind.Cline => "cline",
        ChatHostKind.OpenCode => "opencode",
        ChatHostKind.RooCode => "roocode",
        ChatHostKind.Continue => "continue",
        ChatHostKind.Aider => "aider",
        ChatHostKind.Zed => "zed",
        ChatHostKind.GeminiCli => "gemini-cli",
        ChatHostKind.KiloCode => "kilocode",
        _ => "fleet"
    };

    public static (string Dark, string Light) HostToAccents(ChatHostKind kind) => kind switch
    {
        ChatHostKind.Antigravity => ("#4DA6FF", "#0057B8"),
        ChatHostKind.Cursor => ("#38D9A9", "#0B7A5C"),
        ChatHostKind.ClaudeCode => ("#FF9E5E", "#B34700"),
        ChatHostKind.Codex => ("#74E365", "#1D7A1F"),
        ChatHostKind.VSCode => ("#5CC8FF", "#0063A3"),
        ChatHostKind.Windsurf => ("#2DD4BF", "#0E7490"),
        ChatHostKind.Cline => ("#C084FC", "#7E22CE"),
        ChatHostKind.OpenCode => ("#FACC15", "#8F5B00"),
        ChatHostKind.RooCode => ("#FB7185", "#BE123C"),
        ChatHostKind.Continue => ("#A3E635", "#4D7C0F"),
        ChatHostKind.Aider => ("#F97316", "#9A3412"),
        ChatHostKind.Zed => ("#818CF8", "#3730A3"),
        ChatHostKind.GeminiCli => ("#60A5FA", "#1D4ED8"),
        ChatHostKind.KiloCode => ("#F472B6", "#9D174D"),
        _ => ("#60A5FA", "#1D4ED8")
    };

    private static string ShortId(string id) => id.Length > 8 ? id[..8] : id;

    private static bool IsProcessAlive(int pid)
    {
        try
        {
            using var p = Process.GetProcessById(pid);
            return !p.HasExited;
        }
        catch
        {
            return false;
        }
    }

    public void Dispose()
    {
        _hubHttp.Dispose();
    }
}
