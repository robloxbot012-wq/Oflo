using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;

namespace LocalAideMonitor.Services;

public sealed record BundledExtractionResult(
    string TargetDir,
    int EmbeddedCount,
    int ExtractedCount,
    int UpToDateCount,
    int SkippedLockedCount,
    string BundleVersion);

/// <summary>
/// Manages the 7 native Rust binaries embedded inside the unified single-file <c>Oflo.exe</c>
/// (<c>oflo-engine.exe</c>, <c>oflo-rpc.exe</c>, <c>jstack-router.exe</c>, <c>oflo-mcp.exe</c>,
/// <c>jstack-fast.exe</c>, <c>oflo-verifyd.exe</c>, <c>oflo-bench.exe</c>):
/// <list type="bullet">
///   <item>Warm-boot fast path (&lt; 1 ms, 0 bytes written) via <c>bundled-manifest.json</c> stamp.</item>
///   <item>Atomic temp-file + rename extraction on first launch or version upgrade.</item>
///   <item>Direct multi-call CLI forwarding (<c>Oflo.exe engine ...</c>, <c>Oflo.exe mcp ...</c>, etc.).</item>
/// </list>
/// </summary>
public static class BundledBinariesService
{
    public const string ResourcePrefix = "Oflo.BundledBin.";
    public const string ManifestFileName = "bundled-manifest.json";

    public static readonly string[] CanonicalBinaries =
    {
        "oflo-engine.exe",
        "oflo-rpc.exe",
        "jstack-router.exe",
        "oflo-mcp.exe",
        "jstack-fast.exe",
        "oflo-verifyd.exe",
        "oflo-bench.exe"
    };

    private static readonly Dictionary<string, string> CliAliases = new(StringComparer.OrdinalIgnoreCase)
    {
        ["engine"] = "oflo-engine.exe",
        ["oflo-engine"] = "oflo-engine.exe",
        ["oflo-engine.exe"] = "oflo-engine.exe",
        ["rpc"] = "oflo-rpc.exe",
        ["oflo-rpc"] = "oflo-rpc.exe",
        ["oflo-rpc.exe"] = "oflo-rpc.exe",
        ["router"] = "jstack-router.exe",
        ["jstack-router"] = "jstack-router.exe",
        ["jstack-router.exe"] = "jstack-router.exe",
        ["mcp"] = "oflo-mcp.exe",
        ["oflo-mcp"] = "oflo-mcp.exe",
        ["oflo-mcp.exe"] = "oflo-mcp.exe",
        ["fast"] = "jstack-fast.exe",
        ["jstack-fast"] = "jstack-fast.exe",
        ["jstack-fast.exe"] = "jstack-fast.exe",
        ["verifyd"] = "oflo-verifyd.exe",
        ["oflo-verifyd"] = "oflo-verifyd.exe",
        ["oflo-verifyd.exe"] = "oflo-verifyd.exe",
        ["bench"] = "oflo-bench.exe",
        ["oflo-bench"] = "oflo-bench.exe",
        ["oflo-bench.exe"] = "oflo-bench.exe"
    };

    private sealed class BundleManifest
    {
        public string Version { get; set; } = "";
        public long HostBinaryTicksUtc { get; set; }
        public Dictionary<string, BundleEntry> Files { get; set; } = new(StringComparer.OrdinalIgnoreCase);
    }

    private sealed class BundleEntry
    {
        public long Length { get; set; }
        public string Sha256 { get; set; } = "";
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool AttachConsole(int dwProcessId);

    private const int ATTACH_PARENT_PROCESS = -1;

    private static readonly object ExtractLock = new();

    public static string DefaultTargetBinDir()
    {
        string? envOverride = Environment.GetEnvironmentVariable("OFLO_BUNDLED_BIN_DIR");
        if (!string.IsNullOrWhiteSpace(envOverride))
            return Path.GetFullPath(envOverride.Trim());
        return Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
            "local-aide", "bin");
    }

    public static IReadOnlyList<string> GetEmbeddedBinaryNames(Assembly? assembly = null)
    {
        var asm = assembly ?? typeof(BundledBinariesService).Assembly;
        return asm.GetManifestResourceNames()
            .Where(n => n.StartsWith(ResourcePrefix, StringComparison.OrdinalIgnoreCase))
            .Select(n => n.Substring(ResourcePrefix.Length))
            .OrderBy(n => n, StringComparer.OrdinalIgnoreCase)
            .ToArray();
    }

    public static bool HasEmbeddedBinaries(Assembly? assembly = null)
    {
        var names = GetEmbeddedBinaryNames(assembly);
        return names.Any(n => n.Equals("oflo-engine.exe", StringComparison.OrdinalIgnoreCase))
            && names.Any(n => n.Equals("oflo-mcp.exe", StringComparison.OrdinalIgnoreCase));
    }

    public static string? ResolveCliAlias(string? arg)
    {
        if (string.IsNullOrWhiteSpace(arg))
            return null;
        return CliAliases.TryGetValue(arg.Trim(), out string? bin) ? bin : null;
    }

    public static BundledExtractionResult EnsureExtracted(
        string? targetBinDir = null,
        Assembly? assembly = null,
        bool stopLockedSidecars = true)
    {
        var asm = assembly ?? typeof(BundledBinariesService).Assembly;
        string dir = string.IsNullOrWhiteSpace(targetBinDir) ? DefaultTargetBinDir() : Path.GetFullPath(targetBinDir);
        string version = asm.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion
            ?? asm.GetName().Version?.ToString()
            ?? "0.0.0";
        var embeddedNames = GetEmbeddedBinaryNames(asm);
        if (embeddedNames.Count == 0)
        {
            return new BundledExtractionResult(dir, 0, 0, 0, 0, version);
        }

        lock (ExtractLock)
        {
            Directory.CreateDirectory(dir);
            long hostTicks = GetHostBinaryTicksUtc();
            string manifestPath = Path.Combine(dir, ManifestFileName);

            // Sub-millisecond warm-boot fast path: if manifest version + Oflo.exe timestamp match
            // and every bundled file is present with exact expected byte length, skip hashing/writing.
            var existingManifest = TryReadManifest(manifestPath);
            if (existingManifest != null
                && string.Equals(existingManifest.Version, version, StringComparison.Ordinal)
                && existingManifest.HostBinaryTicksUtc == hostTicks
                && existingManifest.Files.Count >= embeddedNames.Count)
            {
                bool allMatch = true;
                foreach (string name in embeddedNames)
                {
                    if (!existingManifest.Files.TryGetValue(name, out var entry))
                    {
                        allMatch = false;
                        break;
                    }
                    string dst = Path.Combine(dir, name);
                    if (!File.Exists(dst) || new FileInfo(dst).Length != entry.Length)
                    {
                        allMatch = false;
                        break;
                    }
                }
                if (allMatch)
                {
                    return new BundledExtractionResult(dir, embeddedNames.Count, 0, embeddedNames.Count, 0, version);
                }
            }

            var nextManifest = new BundleManifest
            {
                Version = version,
                HostBinaryTicksUtc = hostTicks
            };
            int extracted = 0;
            int upToDate = 0;
            int skippedLocked = 0;
            DateTime stampUtc = DateTime.UtcNow;

            foreach (string name in embeddedNames)
            {
                string resName = ResourcePrefix + name;
                using Stream? resStream = asm.GetManifestResourceStream(resName);
                if (resStream == null)
                    continue;

                string expectedSha = ComputeSha256Hex(resStream);
                long expectedLen = resStream.Length;
                string dst = Path.Combine(dir, name);

                nextManifest.Files[name] = new BundleEntry
                {
                    Length = expectedLen,
                    Sha256 = expectedSha
                };

                if (File.Exists(dst))
                {
                    try
                    {
                        var fi = new FileInfo(dst);
                        if (fi.Length == expectedLen && string.Equals(ComputeFileSha256Hex(dst), expectedSha, StringComparison.OrdinalIgnoreCase))
                        {
                            upToDate++;
                            continue;
                        }
                    }
                    catch { }
                }

                resStream.Position = 0;
                if (WriteAtomically(resStream, dst, stopLockedSidecars, stampUtc))
                {
                    extracted++;
                }
                else
                {
                    skippedLocked++;
                }
            }

            if (skippedLocked == 0)
            {
                TryWriteManifestAtomically(manifestPath, nextManifest);
            }

            Trace.WriteLine(
                $"[BundledBinaries] v{version} -> {dir}: embedded={embeddedNames.Count}, extracted={extracted}, upToDate={upToDate}, locked={skippedLocked}");

            return new BundledExtractionResult(dir, embeddedNames.Count, extracted, upToDate, skippedLocked, version);
        }
    }

    /// <summary>
    /// If <paramref name="args"/> starts with a bundled tool alias (e.g. <c>engine</c>, <c>mcp</c>,
    /// <c>router</c>, <c>rpc</c>, <c>bench</c>, <c>verifyd</c>, <c>fast</c>), extracts the merged
    /// binaries if needed, forwards all remaining arguments directly, and returns the child exit code.
    /// Returns <c>null</c> for normal GUI/app launches.
    /// </summary>
    public static int? TryRunCliSubcommand(string[] args, string? targetBinDir = null, Assembly? assembly = null)
    {
        if (args == null || args.Length == 0)
            return null;

        string? binaryName = ResolveCliAlias(args[0]);
        if (string.IsNullOrWhiteSpace(binaryName))
            return null;

        var res = EnsureExtracted(targetBinDir, assembly);
        string exePath = Path.Combine(res.TargetDir, binaryName);
        if (!File.Exists(exePath))
        {
            // Fallback to local repo rust\bin when running an unbundled debug build.
            string fallback = Path.Combine(AppContext.BaseDirectory, binaryName);
            if (File.Exists(fallback))
                exePath = fallback;
            else
                return 127;
        }

        try { AttachConsole(ATTACH_PARENT_PROCESS); } catch { }

        var psi = new ProcessStartInfo
        {
            FileName = exePath,
            UseShellExecute = false,
            CreateNoWindow = false
        };
        for (int i = 1; i < args.Length; i++)
        {
            psi.ArgumentList.Add(args[i]);
        }

        using var proc = Process.Start(psi);
        if (proc == null)
            return 1;
        proc.WaitForExit();
        return proc.ExitCode;
    }

    internal static bool WriteAtomically(Stream src, string destPath, bool stopLockedSidecars, DateTime stampUtc)
    {
        string tmpPath = destPath + $".tmp.{Environment.ProcessId}.{Guid.NewGuid():N}";
        try
        {
            using (var fs = new FileStream(tmpPath, FileMode.Create, FileAccess.Write, FileShare.None, 128 * 1024))
            {
                src.CopyTo(fs);
                fs.Flush();
            }

            try
            {
                File.Move(tmpPath, destPath, overwrite: true);
            }
            catch (Exception ex) when (stopLockedSidecars && (ex is IOException || ex is UnauthorizedAccessException))
            {
                StopProcessesUsingExactPath(destPath);
                File.Move(tmpPath, destPath, overwrite: true);
            }

            try { File.SetLastWriteTimeUtc(destPath, stampUtc); } catch { }
            return true;
        }
        catch (Exception ex)
        {
            Trace.WriteLine($"[BundledBinaries] Failed to update {destPath}: {ex.Message}");
            try { if (File.Exists(tmpPath)) File.Delete(tmpPath); } catch { }
            return false;
        }
    }

    private static void StopProcessesUsingExactPath(string fullExePath)
    {
        string normalized;
        try { normalized = Path.GetFullPath(fullExePath); } catch { return; }
        string procName = Path.GetFileNameWithoutExtension(normalized);
        int selfPid = Environment.ProcessId;
        foreach (var proc in Process.GetProcessesByName(procName))
        {
            try
            {
                if (proc.Id == selfPid || proc.HasExited)
                    continue;
                string? path = proc.MainModule?.FileName;
                if (!string.IsNullOrWhiteSpace(path)
                    && string.Equals(Path.GetFullPath(path), normalized, StringComparison.OrdinalIgnoreCase))
                {
                    proc.Kill(entireProcessTree: true);
                    proc.WaitForExit(2000);
                }
            }
            catch { }
            finally { proc.Dispose(); }
        }
    }

    private static long GetHostBinaryTicksUtc()
    {
        try
        {
            string? procPath = Environment.ProcessPath;
            if (!string.IsNullOrWhiteSpace(procPath) && File.Exists(procPath))
                return File.GetLastWriteTimeUtc(procPath).Ticks;
        }
        catch { }
        return 0;
    }

    private static string ComputeSha256Hex(Stream stream)
    {
        long pos = stream.Position;
        using var sha = SHA256.Create();
        byte[] hash = sha.ComputeHash(stream);
        if (stream.CanSeek)
            stream.Position = pos;
        return Convert.ToHexString(hash);
    }

    private static string ComputeFileSha256Hex(string path)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
        using var sha = SHA256.Create();
        return Convert.ToHexString(sha.ComputeHash(fs));
    }

    private static BundleManifest? TryReadManifest(string path)
    {
        try
        {
            if (!File.Exists(path))
                return null;
            return JsonSerializer.Deserialize<BundleManifest>(File.ReadAllText(path));
        }
        catch
        {
            return null;
        }
    }

    private static void TryWriteManifestAtomically(string path, BundleManifest manifest)
    {
        string tmp = path + $".tmp.{Environment.ProcessId}";
        try
        {
            string json = JsonSerializer.Serialize(manifest, new JsonSerializerOptions { WriteIndented = true });
            File.WriteAllText(tmp, json);
            File.Move(tmp, path, overwrite: true);
        }
        catch
        {
            try { if (File.Exists(tmp)) File.Delete(tmp); } catch { }
        }
    }
}
