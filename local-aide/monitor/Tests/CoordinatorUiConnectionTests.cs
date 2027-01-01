using System;
using System.IO;
using System.Net.NetworkInformation;
using System.Runtime.InteropServices;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class CoordinatorUiConnectionTests : IDisposable
{
    private readonly string _root;

    public CoordinatorUiConnectionTests()
    {
        _root = Path.Combine(Path.GetTempPath(), $"oflo-ui-coord-{Guid.NewGuid():N}");
        Directory.CreateDirectory(_root);
    }

    public void Dispose()
    {
        try { if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true); } catch { }
    }

    [Fact]
    public void ResolveRustMcpExe_FindsNativeCoordinatorBinaryAndOfloMcpBin()
    {
        string prevExe = Environment.GetEnvironmentVariable("OFLO_MCP_EXE") ?? "";
        string prevBin = Environment.GetEnvironmentVariable("OFLO_MCP_BIN") ?? "";
        try
        {
            Environment.SetEnvironmentVariable("OFLO_MCP_EXE", null);
            Environment.SetEnvironmentVariable("OFLO_MCP_BIN", null);

            string repo = Path.Combine(_root, "repo");
            string binDir = Path.Combine(repo, "rust", "bin");
            Directory.CreateDirectory(binDir);
            string nativeName = RuntimeInformation.IsOSPlatform(OSPlatform.Windows) ? "oflo-mcp.exe" : "oflo-mcp";
            string nativePath = Path.Combine(binDir, nativeName);
            File.WriteAllText(nativePath, "stub");

            string? resolved = EngineOrchestratorService.ResolveRustMcpExe(
                configStore: null,
                repoRootOverride: repo,
                userProfileOverride: Path.Combine(_root, "empty-profile"));
            Assert.Equal(Path.GetFullPath(nativePath), resolved);

            string envBin = Path.Combine(_root, "env-mcp");
            File.WriteAllText(envBin, "env-stub");
            Environment.SetEnvironmentVariable("OFLO_MCP_BIN", envBin);
            Assert.Equal(Path.GetFullPath(envBin), EngineOrchestratorService.ResolveRustMcpExe(
                configStore: null,
                repoRootOverride: repo,
                userProfileOverride: Path.Combine(_root, "empty-profile-2")));
        }
        finally
        {
            Environment.SetEnvironmentVariable("OFLO_MCP_EXE", string.IsNullOrEmpty(prevExe) ? null : prevExe);
            Environment.SetEnvironmentVariable("OFLO_MCP_BIN", string.IsNullOrEmpty(prevBin) ? null : prevBin);
        }
    }

    [Fact]
    public void StatsPoller_ConfigureHostServices_WiresClusterDaemonForCoordinatorPush()
    {
        string stateDir = Path.Combine(_root, "poller-state");
        Directory.CreateDirectory(stateDir);
        var store = new OfloConfigStore(stateDir);
        using var daemon = new ClusterDaemonService(store);
        using var poller = new StatsPoller(new TelemetryStore(stateDir), store);
        Assert.Null(poller.ClusterDaemon);

        poller.ConfigureHostServices(clusterDaemon: daemon);
        Assert.Same(daemon, poller.ClusterDaemon);
    }

    [Fact]
    public void LanAddressPolicy_ClassifiesMacCoordinatorAdapters()
    {
        Assert.Equal((ClusterLinkClass.Unknown, true), LanAddressPolicy.ClassifyAdapterLinkClass(NetworkInterfaceType.Unknown, "utun3", "utun3"));
        Assert.Equal((ClusterLinkClass.Unknown, true), LanAddressPolicy.ClassifyAdapterLinkClass(NetworkInterfaceType.Ethernet, "awdl0", "awdl0"));
        Assert.Equal((ClusterLinkClass.Unknown, true), LanAddressPolicy.ClassifyAdapterLinkClass(NetworkInterfaceType.Ethernet, "llw0", "llw0"));
        Assert.Equal((ClusterLinkClass.Unknown, true), LanAddressPolicy.ClassifyAdapterLinkClass(NetworkInterfaceType.Ethernet, "vmnet8", "vmnet8"));
        Assert.Equal((ClusterLinkClass.WiredEthernet, false), LanAddressPolicy.ClassifyAdapterLinkClass(NetworkInterfaceType.Unknown, "USB 10/100/1000 LAN", "en8"));
        Assert.Equal((ClusterLinkClass.WiredEthernet, false), LanAddressPolicy.ClassifyAdapterLinkClass(NetworkInterfaceType.Unknown, "Thunderbolt Ethernet", "en7"));
        Assert.Equal((ClusterLinkClass.Wifi, false), LanAddressPolicy.ClassifyAdapterLinkClass(NetworkInterfaceType.Wireless80211, "Wi-Fi", "en0"));
    }

    [Fact]
    public void WorkflowCoordinator_UnsafeFragments_MatchUnixDotDirectories()
    {
        string homeCursor = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".cursor");
        if (Directory.Exists(homeCursor))
            Assert.False(JStackWorkflowCoordinator.IsSafeRepoForAutoGraphify(homeCursor));

        Assert.True(OsPathFragments.ContainsWindowsStyleFragment("/Users/jaydon/.cursor/work", @"\.cursor"));
        Assert.True(OsPathFragments.ContainsWindowsStyleFragment("/Users/jaydon/local-aide/state", @"\local-aide\state"));
        Assert.False(OsPathFragments.ContainsWindowsStyleFragment("/Users/jaydon/src/Oflo", @"\.cursor"));
    }

    [Fact]
    public void DependencySetup_AcceptsNativeBinariesAndSkipsVcRedistOffWindows()
    {
        string home = Path.Combine(_root, "dep-home");
        string app = Path.Combine(_root, "dep-app");
        string sys = Path.Combine(_root, "dep-sys");
        Directory.CreateDirectory(home);
        Directory.CreateDirectory(Path.Combine(app, "fatbins"));
        Directory.CreateDirectory(sys);

        foreach (string stem in OfloNativeBinaries.CoreRuntimeStems)
        {
            string name = RuntimeInformation.IsOSPlatform(OSPlatform.Windows) ? stem + ".exe" : stem;
            File.WriteAllText(Path.Combine(app, name), "stub");
        }
        File.WriteAllText(Path.Combine(app, "fatbins", "oflo_sm120.fatbin"), "stub");

        if (OfloNativeBinaries.RequiresVcRedist)
        {
            Assert.False(DependencySetupService.AreCoreRuntimesPresent(home, app, sys));
            File.WriteAllText(Path.Combine(sys, "vcruntime140.dll"), "stub");
            Assert.True(DependencySetupService.AreCoreRuntimesPresent(home, app, sys));
        }
        else
        {
            Assert.True(DependencySetupService.AreCoreRuntimesPresent(home, app, sys));
        }
    }
}
