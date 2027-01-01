using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;

namespace LocalAideMonitor.Services;

/// <summary>
/// Platform-native names and search paths for Oflo coordinator / control-plane binaries.
/// Windows packages <c>oflo-mcp.exe</c>; macOS and Linux stage the extensionless <c>oflo-mcp</c>.
/// </summary>
public static class OfloNativeBinaries
{
    public const string McpStem = "oflo-mcp";
    public const string EngineStem = "oflo-engine";
    public const string RpcStem = "oflo-rpc";
    public const string RouterStem = "jstack-router";

    public static readonly string[] CoreRuntimeStems =
    {
        EngineStem,
        RpcStem,
        RouterStem,
        McpStem
    };

    public static bool IsWindowsPlatform => RuntimeInformation.IsOSPlatform(OSPlatform.Windows);

    public static bool RequiresVcRedist => IsWindowsPlatform;

    public static IReadOnlyList<string> FileNamesFor(string stem)
    {
        if (string.IsNullOrWhiteSpace(stem))
            return Array.Empty<string>();
        if (IsWindowsPlatform)
            return new[] { stem + ".exe" };
        return new[] { stem, stem + ".exe" };
    }

    public static bool IsMcpBinaryName(string? fileName)
    {
        if (string.IsNullOrWhiteSpace(fileName)) return false;
        string trimmed = fileName.Trim();
        string name = Path.GetFileName(trimmed);
        if (name.Equals("oflo-mcp", StringComparison.OrdinalIgnoreCase)
            || name.Equals("oflo-mcp.exe", StringComparison.OrdinalIgnoreCase))
            return true;
        int slash = Math.Max(trimmed.LastIndexOf('/'), trimmed.LastIndexOf('\\'));
        string tail = slash >= 0 ? trimmed[(slash + 1)..] : trimmed;
        return tail.Equals("oflo-mcp", StringComparison.OrdinalIgnoreCase)
            || tail.Equals("oflo-mcp.exe", StringComparison.OrdinalIgnoreCase);
    }

    public static string? FindInDirectory(string? directory, string stem)
    {
        if (string.IsNullOrWhiteSpace(directory) || string.IsNullOrWhiteSpace(stem))
            return null;
        foreach (string name in FileNamesFor(stem))
        {
            try
            {
                string path = Path.Combine(directory, name);
                if (File.Exists(path))
                    return Path.GetFullPath(path);
            }
            catch { }
        }
        return null;
    }

    public static string? ResolveEnvMcpOverride()
    {
        foreach (string key in new[] { "OFLO_MCP_EXE", "OFLO_MCP_BIN" })
        {
            try
            {
                string? value = Environment.GetEnvironmentVariable(key);
                if (string.IsNullOrWhiteSpace(value)) continue;
                string trimmed = value.Trim();
                if (File.Exists(trimmed))
                    return Path.GetFullPath(trimmed);
            }
            catch { }
        }
        return null;
    }

    public static IEnumerable<string> EnumerateMcpCandidatePaths(
        string? repoRoot,
        string? userProfile,
        string? baseDirectory)
    {
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var results = new List<string>();

        void AddDir(string? dir)
        {
            if (string.IsNullOrWhiteSpace(dir)) return;
            foreach (string name in FileNamesFor(McpStem))
            {
                try
                {
                    string combined = Path.Combine(dir, name);
                    if (seen.Add(combined))
                        results.Add(combined);
                }
                catch { }
            }
        }

        if (!string.IsNullOrWhiteSpace(repoRoot))
            AddDir(Path.Combine(repoRoot, "rust", "bin"));

        if (!string.IsNullOrWhiteSpace(userProfile))
            AddDir(Path.Combine(userProfile, "local-aide", "bin"));

        if (!string.IsNullOrWhiteSpace(baseDirectory))
        {
            AddDir(baseDirectory);
            try
            {
                var dir = new DirectoryInfo(baseDirectory);
                for (int i = 0; i < 8 && dir != null; i++, dir = dir.Parent)
                    AddDir(Path.Combine(dir.FullName, "rust", "bin"));
            }
            catch { }
        }

        if (!string.IsNullOrWhiteSpace(repoRoot))
            AddDir(Path.Combine(repoRoot, "rust", "target", "release"));

        return results;
    }

    public static string? ResolveNewestExisting(IEnumerable<string> candidates)
    {
        string? bestPath = null;
        DateTime bestMtime = DateTime.MinValue;
        foreach (string candidate in candidates)
        {
            try
            {
                if (string.IsNullOrWhiteSpace(candidate) || !File.Exists(candidate))
                    continue;
                string full = Path.GetFullPath(candidate);
                DateTime mtime = File.GetLastWriteTimeUtc(full);
                if (bestPath == null || mtime > bestMtime)
                {
                    bestPath = full;
                    bestMtime = mtime;
                }
            }
            catch { }
        }
        return bestPath;
    }
}
