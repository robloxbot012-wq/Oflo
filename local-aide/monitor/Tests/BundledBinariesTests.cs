using System;
using System.IO;
using System.Text;
using LocalAideMonitor.Services;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class BundledBinariesTests
{
    [Theory]
    [InlineData("engine", "oflo-engine.exe")]
    [InlineData("oflo-engine", "oflo-engine.exe")]
    [InlineData("oflo-engine.exe", "oflo-engine.exe")]
    [InlineData("mcp", "oflo-mcp.exe")]
    [InlineData("router", "jstack-router.exe")]
    [InlineData("rpc", "oflo-rpc.exe")]
    [InlineData("bench", "oflo-bench.exe")]
    [InlineData("verifyd", "oflo-verifyd.exe")]
    [InlineData("fast", "jstack-fast.exe")]
    [InlineData("--minimized", null)]
    [InlineData("--self-test", null)]
    [InlineData("", null)]
    public void ResolveCliAlias_MapsAllSevenMergedToolsAndIgnoresGuiFlags(string input, string? expected)
    {
        Assert.Equal(expected, BundledBinariesService.ResolveCliAlias(input));
    }

    [Fact]
    public void CanonicalBinaries_ContainsAllSevenRustBinaries()
    {
        Assert.Equal(7, BundledBinariesService.CanonicalBinaries.Length);
        Assert.Contains("oflo-engine.exe", BundledBinariesService.CanonicalBinaries);
        Assert.Contains("oflo-rpc.exe", BundledBinariesService.CanonicalBinaries);
        Assert.Contains("jstack-router.exe", BundledBinariesService.CanonicalBinaries);
        Assert.Contains("oflo-mcp.exe", BundledBinariesService.CanonicalBinaries);
        Assert.Contains("jstack-fast.exe", BundledBinariesService.CanonicalBinaries);
        Assert.Contains("oflo-verifyd.exe", BundledBinariesService.CanonicalBinaries);
        Assert.Contains("oflo-bench.exe", BundledBinariesService.CanonicalBinaries);
    }

    [Fact]
    public void WriteAtomically_CreatesAndOverwritesTargetCleanly()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"oflo-bundle-test-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            string dst = Path.Combine(dir, "sample.exe");
            using (var ms1 = new MemoryStream(Encoding.UTF8.GetBytes("payload-v1")))
            {
                Assert.True(BundledBinariesService.WriteAtomically(ms1, dst, stopLockedSidecars: false, DateTime.UtcNow));
            }
            Assert.Equal("payload-v1", File.ReadAllText(dst));

            using (var ms2 = new MemoryStream(Encoding.UTF8.GetBytes("payload-v2-updated")))
            {
                Assert.True(BundledBinariesService.WriteAtomically(ms2, dst, stopLockedSidecars: false, DateTime.UtcNow));
            }
            Assert.Equal("payload-v2-updated", File.ReadAllText(dst));
            // Verify no leftover .tmp files
            Assert.Single(Directory.GetFiles(dir));
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void TryRunCliSubcommand_ReturnsNullForGuiAndEmptyArgs()
    {
        Assert.Null(BundledBinariesService.TryRunCliSubcommand(Array.Empty<string>()));
        Assert.Null(BundledBinariesService.TryRunCliSubcommand(new[] { "--minimized" }));
    }

    [Fact]
    public void PromptUi_HasNoManualClickToSelfHealButtonsOrHints()
    {
        string repoRoot = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", ".."));
        string monitorRoot = Path.Combine(repoRoot, "local-aide", "monitor");
        string xaml = File.ReadAllText(Path.Combine(monitorRoot, "Controls", "UnifiedPromptControl.xaml"));

        Assert.DoesNotContain("SelfHealBtn", xaml, StringComparison.Ordinal);
        Assert.DoesNotContain("DiagnosticSelfHealBtn", xaml, StringComparison.Ordinal);

        foreach (string file in Directory.EnumerateFiles(monitorRoot, "*.*", SearchOption.AllDirectories))
        {
            if (!file.EndsWith(".cs", StringComparison.OrdinalIgnoreCase)
                && !file.EndsWith(".xaml", StringComparison.OrdinalIgnoreCase))
                continue;
            string rel = Path.GetRelativePath(monitorRoot, file).Replace('\\', '/');
            if (rel.StartsWith("Tests/", StringComparison.OrdinalIgnoreCase)
                || rel.StartsWith("bin/", StringComparison.OrdinalIgnoreCase)
                || rel.StartsWith("obj/", StringComparison.OrdinalIgnoreCase))
                continue;

            string text = File.ReadAllText(file);
            Assert.False(text.Contains("Content=\"Self-Heal\"", StringComparison.Ordinal), $"Manual Self-Heal button found in {rel}");
            Assert.False(text.Contains("click Self-Heal", StringComparison.OrdinalIgnoreCase), $"Manual 'click Self-Heal' hint found in {rel}");
            Assert.False(text.Contains("trigger Self-Heal", StringComparison.OrdinalIgnoreCase), $"Manual 'trigger Self-Heal' hint found in {rel}");
        }
    }
}
