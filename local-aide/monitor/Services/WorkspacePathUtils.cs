using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

/// <summary>
/// Pure static workspace path normalization and harness display helpers shared by
/// usage collectors and the fleet workflow coordinator.
/// </summary>
public static class WorkspacePathUtils
{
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
}
