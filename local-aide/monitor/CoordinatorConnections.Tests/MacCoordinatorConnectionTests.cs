using System;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using LocalAideMonitor.Services;
using Xunit;

namespace LocalAideMonitor.CoordinatorConnections.Tests;

public sealed class MacCoordinatorConnectionTests : IDisposable
{
    private readonly string _root;

    public MacCoordinatorConnectionTests()
    {
        _root = Path.Combine(Path.GetTempPath(), $"oflo-mac-coord-{Guid.NewGuid():N}");
        Directory.CreateDirectory(_root);
    }

    public void Dispose()
    {
        try { if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true); } catch { }
    }

    [Fact]
    public void FileNamesFor_IncludesExtensionlessMcpOnNonWindows()
    {
        var names = OfloNativeBinaries.FileNamesFor(OfloNativeBinaries.McpStem);
        Assert.Contains("oflo-mcp.exe", names);
        if (!RuntimeInformation.IsOSPlatform(OSPlatform.Windows))
            Assert.Contains("oflo-mcp", names);
        else
            Assert.DoesNotContain("oflo-mcp", names);
    }

    [Fact]
    public void IsMcpBinaryName_AcceptsExeAndExtensionless()
    {
        Assert.True(OfloNativeBinaries.IsMcpBinaryName("oflo-mcp"));
        Assert.True(OfloNativeBinaries.IsMcpBinaryName("oflo-mcp.exe"));
        Assert.True(OfloNativeBinaries.IsMcpBinaryName("/usr/local/bin/oflo-mcp"));
        Assert.True(OfloNativeBinaries.IsMcpBinaryName(@"C:\Oflo\oflo-mcp.exe"));
        Assert.False(OfloNativeBinaries.IsMcpBinaryName("node"));
        Assert.False(OfloNativeBinaries.IsMcpBinaryName("oflo-engine"));
    }

    [Fact]
    public void FindInDirectory_ResolvesNativeCoordinatorBinary()
    {
        string dir = Path.Combine(_root, "rust", "bin");
        Directory.CreateDirectory(dir);
        string nativeName = RuntimeInformation.IsOSPlatform(OSPlatform.Windows) ? "oflo-mcp.exe" : "oflo-mcp";
        string path = Path.Combine(dir, nativeName);
        File.WriteAllText(path, "stub");

        string? resolved = OfloNativeBinaries.FindInDirectory(dir, OfloNativeBinaries.McpStem);
        Assert.Equal(Path.GetFullPath(path), resolved);
    }

    [Fact]
    public void ResolveNewestExisting_PrefersExtensionlessCoordinatorOnMacWhenBothExist()
    {
        string dir = Path.Combine(_root, "both-names");
        Directory.CreateDirectory(dir);
        string exe = Path.Combine(dir, "oflo-mcp.exe");
        File.WriteAllText(exe, "windows-stub");
        File.SetLastWriteTimeUtc(exe, DateTime.UtcNow.AddMinutes(-5));

        if (!RuntimeInformation.IsOSPlatform(OSPlatform.Windows))
        {
            string native = Path.Combine(dir, "oflo-mcp");
            File.WriteAllText(native, "mac-stub");
            File.SetLastWriteTimeUtc(native, DateTime.UtcNow);
            string? resolved = OfloNativeBinaries.ResolveNewestExisting(
                OfloNativeBinaries.EnumerateMcpCandidatePaths(repoRoot: Path.Combine(_root, "empty-repo"), userProfile: null, baseDirectory: dir));
            Assert.Equal(Path.GetFullPath(native), resolved);
        }
        else
        {
            string? resolved = OfloNativeBinaries.ResolveNewestExisting(
                OfloNativeBinaries.EnumerateMcpCandidatePaths(repoRoot: null, userProfile: null, baseDirectory: dir));
            Assert.Equal(Path.GetFullPath(exe), resolved);
        }
    }

    [Fact]
    public void EnumerateMcpCandidatePaths_SearchesRepoUserAndBaseDir()
    {
        string repo = Path.Combine(_root, "repo");
        string profile = Path.Combine(_root, "profile");
        var paths = OfloNativeBinaries.EnumerateMcpCandidatePaths(repo, profile, Path.Combine(_root, "app")).ToList();
        Assert.Contains(paths, p => p.Contains(Path.Combine("repo", "rust", "bin"), StringComparison.Ordinal));
        Assert.Contains(paths, p => p.Contains(Path.Combine("profile", "local-aide", "bin"), StringComparison.Ordinal));
        Assert.Contains(paths, p => p.Contains(Path.Combine("rust", "target", "release"), StringComparison.Ordinal));
    }

    [Fact]
    public void ResolveEnvMcpOverride_AcceptsOfloMcpBin()
    {
        string bin = Path.Combine(_root, "custom-mcp");
        File.WriteAllText(bin, "stub");
        string prevExe = Environment.GetEnvironmentVariable("OFLO_MCP_EXE") ?? "";
        string prevBin = Environment.GetEnvironmentVariable("OFLO_MCP_BIN") ?? "";
        try
        {
            Environment.SetEnvironmentVariable("OFLO_MCP_EXE", null);
            Environment.SetEnvironmentVariable("OFLO_MCP_BIN", bin);
            Assert.Equal(Path.GetFullPath(bin), OfloNativeBinaries.ResolveEnvMcpOverride());
        }
        finally
        {
            Environment.SetEnvironmentVariable("OFLO_MCP_EXE", string.IsNullOrEmpty(prevExe) ? null : prevExe);
            Environment.SetEnvironmentVariable("OFLO_MCP_BIN", string.IsNullOrEmpty(prevBin) ? null : prevBin);
        }
    }

    [Fact]
    public void OsPathFragments_MatchUnixCoordinatorPaths()
    {
        string macCursor = "/Users/jaydon/.cursor/projects/Oflo";
        Assert.True(OsPathFragments.ContainsWindowsStyleFragment(macCursor, @"\.cursor"));
        Assert.True(OsPathFragments.ContainsWindowsStyleFragment("/Users/jaydon/local-aide/state/telemetry.jsonl", @"\local-aide\state"));
        Assert.True(OsPathFragments.ContainsWindowsStyleFragment("/Users/jaydon/.graphify/index", @"\.graphify"));
        Assert.False(OsPathFragments.ContainsWindowsStyleFragment("/Users/jaydon/src/Oflo", @"\.cursor"));
        Assert.Equal(
            Path.Combine(".cursor"),
            OsPathFragments.ToOsSeparator(@".cursor").Trim(Path.DirectorySeparatorChar));
    }

    [Fact]
    public void RequiresVcRedist_OnlyOnWindows()
    {
        Assert.Equal(RuntimeInformation.IsOSPlatform(OSPlatform.Windows), OfloNativeBinaries.RequiresVcRedist);
    }
}
