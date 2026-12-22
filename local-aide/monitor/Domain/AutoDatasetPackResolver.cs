using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Domain;

public sealed record AutoPackResolution(
    IReadOnlyList<DatasetPackSelection> Packs,
    string Rationale,
    bool UsedColdStart
);

/// <summary>
/// Pure deterministic <c>AUTO</c> dataset pack solver matching Rust <c>oflo-core/auto_packs.rs</c>
/// and Python <c>dataset_packs.py:resolve_auto_packs</c>.
///
/// Signal weights:
/// - 50% recent non-synthetic telemetry offload modes (coding / math / literature / general)
/// - 35% workspace file extension distribution (code vs math/notebooks vs prose/docs)
/// - 15% local training-inbox.jsonl / general safety floor
/// - Cold-start fallback (no telemetry and no workspace files): 0.60 coding / 0.40 general.
/// </summary>
public static class AutoDatasetPackResolver
{
    private static readonly string[] BucketNames = { "coding", "math", "literature", "general" };

    private static readonly HashSet<string> SkippedDirs = new(StringComparer.OrdinalIgnoreCase)
    {
        ".git", "node_modules", "bin", "obj", "target", ".venv", "venv",
        "__pycache__", ".vs", ".idea", "dist", "build", "graphify-out"
    };

    public static AutoPackResolution ResolveAutoPacks(
        IEnumerable<TelemetryEvent>? telemetryEvents,
        IReadOnlyDictionary<string, int>? workspaceExtensions,
        int inboxSampleCount = 0)
    {
        double[] telCounts = new double[4]; // [coding, math, literature, general]
        if (telemetryEvents != null)
        {
            foreach (var ev in telemetryEvents)
            {
                if (ev == null || ev.Synthetic) continue;
                int bucket = ClassifyTelemetryMode(
                    (ev.Mode ?? "").Trim().ToLowerInvariant(),
                    (ev.Summary ?? "").Trim().ToLowerInvariant());
                telCounts[bucket] += 1.0;
            }
        }
        double telTotal = telCounts.Sum();

        double[] wsCounts = new double[4];
        if (workspaceExtensions != null)
        {
            foreach (var kv in workspaceExtensions)
            {
                if (kv.Value <= 0) continue;
                int? bucket = ClassifyExtension(kv.Key);
                if (bucket.HasValue)
                    wsCounts[bucket.Value] += kv.Value;
            }
        }
        double wsTotal = wsCounts.Sum();

        if (telTotal <= 0.0 && wsTotal <= 0.0)
        {
            return new AutoPackResolution(
                Packs: new List<DatasetPackSelection>
                {
                    new("coding", 0.60),
                    new("general", 0.40)
                },
                Rationale: "Cold-start default: 60% Coding / 40% General (no recent telemetry or workspace files detected yet).",
                UsedColdStart: true);
        }

        double[] combined = new double[4];
        double activeSignalWeight = 0.0;

        if (telTotal > 0.0)
        {
            for (int i = 0; i < 4; i++)
                combined[i] += 0.50 * (telCounts[i] / telTotal);
            activeSignalWeight += 0.50;
        }

        if (wsTotal > 0.0)
        {
            for (int i = 0; i < 4; i++)
                combined[i] += 0.35 * (wsCounts[i] / wsTotal);
            activeSignalWeight += 0.35;
        }

        // Re-scale dynamic signals to 0.85 so general/inbox safety floor always contributes 0.15
        if (activeSignalWeight > 0.0)
        {
            double scale = 0.85 / activeSignalWeight;
            for (int i = 0; i < 4; i++)
                combined[i] *= scale;
        }

        // 15% safety floor -> General / Local Logs
        combined[3] += 0.15;

        var kept = new List<(string Id, double Weight)>();
        for (int i = 0; i < 4; i++)
        {
            if (combined[i] >= 0.05)
                kept.Add((BucketNames[i], combined[i]));
        }

        if (kept.Count == 0)
        {
            kept.Add(("coding", 0.60));
            kept.Add(("general", 0.40));
        }

        double rawSum = kept.Sum(k => k.Weight);
        var packs = kept
            .Select(k => new DatasetPackSelection(k.Id, Math.Round((k.Weight / rawSum), 2, MidpointRounding.AwayFromZero)))
            .OrderByDescending(p => p.Weight)
            .ThenBy(p => p.PackId, StringComparer.Ordinal)
            .ToList();

        // Ensure exact 1.00 sum after rounding
        double roundedSum = packs.Sum(p => p.Weight);
        if (packs.Count > 0 && Math.Abs(roundedSum - 1.0) > 1e-6)
        {
            var first = packs[0];
            double adjusted = Math.Round(first.Weight + (1.0 - roundedSum), 2, MidpointRounding.AwayFromZero);
            packs[0] = first with { Weight = Math.Max(0.05, adjusted) };
        }

        string mixSummary = string.Join(" / ", packs.Select(p => $"{Math.Round(p.Weight * 100):0}% {Capitalize(p.PackId)}"));
        string rationale = $"AUTO selected {mixSummary} from {(int)telTotal} telemetry event(s), {(int)wsTotal} workspace file(s), and {inboxSampleCount} inbox sample(s).";

        return new AutoPackResolution(packs, rationale, UsedColdStart: false);
    }

    public static Dictionary<string, int> ScanWorkspaceExtensions(string? workspaceRoot, int maxFiles = 4000)
    {
        var counts = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        if (string.IsNullOrWhiteSpace(workspaceRoot) || !Directory.Exists(workspaceRoot))
            return counts;

        int visited = 0;
        var stack = new Stack<string>();
        stack.Push(workspaceRoot);

        while (stack.Count > 0 && visited < maxFiles)
        {
            string dir = stack.Pop();
            IEnumerable<string> files;
            try { files = Directory.EnumerateFiles(dir); }
            catch { continue; }

            foreach (var f in files)
            {
                if (++visited > maxFiles) break;
                string ext = Path.GetExtension(f).TrimStart('.').ToLowerInvariant();
                if (string.IsNullOrEmpty(ext)) continue;
                counts.TryGetValue(ext, out int c);
                counts[ext] = c + 1;
            }

            IEnumerable<string> subdirs;
            try { subdirs = Directory.EnumerateDirectories(dir); }
            catch { continue; }

            foreach (var sub in subdirs)
            {
                string name = Path.GetFileName(sub);
                if (string.IsNullOrEmpty(name) || SkippedDirs.Contains(name))
                    continue;
                stack.Push(sub);
            }
        }

        return counts;
    }

    public static int CountInboxSamples(string? trainingDir)
    {
        if (string.IsNullOrWhiteSpace(trainingDir)) return 0;
        string path = Path.Combine(trainingDir, "datasets", "training-inbox.jsonl");
        if (!File.Exists(path))
            path = Path.Combine(trainingDir, "training-inbox.jsonl");
        if (!File.Exists(path)) return 0;

        try
        {
            int count = 0;
            foreach (var line in File.ReadLines(path))
            {
                if (!string.IsNullOrWhiteSpace(line)) count++;
            }
            return count;
        }
        catch
        {
            return 0;
        }
    }

    internal static int ClassifyTelemetryMode(string modeLower, string summaryLower)
    {
        if (modeLower is "code_review" or "edit_file" or "write_file" or "apply_patch"
            or "test_fix_loop" or "skeleton" or "repomap" or "diff" or "run_triage"
            or "investigate" or "read_smart" or "search" or "local-agent" or "git")
            return 0; // coding

        if (modeLower.Contains("math") || modeLower.Contains("proof") || modeLower.Contains("calc")
            || summaryLower.Contains("equation") || summaryLower.Contains("theorem")
            || summaryLower.Contains("algebra") || summaryLower.Contains("calculus"))
            return 1; // math

        if (modeLower.Contains("write") || modeLower.Contains("doc") || modeLower.Contains("prose")
            || modeLower.Contains("essay") || summaryLower.Contains("readme")
            || summaryLower.Contains("chapter") || summaryLower.Contains("manuscript"))
            return 2; // literature

        if (summaryLower.Contains(".cs") || summaryLower.Contains(".rs") || summaryLower.Contains(".ts")
            || summaryLower.Contains(".py") || summaryLower.Contains(".go") || summaryLower.Contains("refactor")
            || summaryLower.Contains("compile") || summaryLower.Contains("test"))
            return 0; // coding

        return 3; // general
    }

    internal static int? ClassifyExtension(string rawExt)
    {
        string ext = (rawExt ?? "").Trim().TrimStart('.').ToLowerInvariant();
        return ext switch
        {
            "rs" or "cs" or "ts" or "tsx" or "js" or "jsx" or "mjs" or "cjs" or "py"
                or "go" or "java" or "kt" or "cpp" or "cc" or "c" or "h" or "hpp"
                or "swift" or "rb" or "php" or "sh" or "ps1" or "sql" or "xaml"
                or "html" or "css" or "scss" or "vue" or "svelte" or "zig" or "lua" => 0, // coding
            "tex" or "ipynb" or "r" or "jl" or "m" or "nb" or "sage" or "lean" => 1, // math
            "md" or "mdx" or "txt" or "rst" or "adoc" or "org" or "docx" or "epub" => 2, // literature
            "json" or "yaml" or "yml" or "toml" or "xml" or "csv" => 3, // general
            _ => null
        };
    }

    private static string Capitalize(string s)
        => string.IsNullOrEmpty(s) ? s : char.ToUpperInvariant(s[0]) + s[1..];
}
