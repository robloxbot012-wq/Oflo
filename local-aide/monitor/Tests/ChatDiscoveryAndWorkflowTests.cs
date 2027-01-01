using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class ChatDiscoveryAndWorkflowTests
{
    [Fact]
    public async Task LanStatsServer_ClusterOrchestratedInference_SkipsAutoRecoveryAndKeepsServerOnlineDuringReconfigure()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"oflo-cluster-own-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            var cfgStore = new OfloConfigStore(tmp);
            cfgStore.Save(OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                Cluster = ClusterConfigDto.Default with
                {
                    Enabled = true,
                    NodeMode = ClusterMachineRole.Server,
                    ForcePipelinePool = true
                }
            }, projectCompatFiles: false);

            using var srv = new LanStatsServer(new TelemetryStore(tmp), port: 0, enableBackgroundServices: false);
            srv.OfloConfigStore = cfgStore;
            srv.ClusterStatusProviderOverride = () => new ClusterStatusSnapshot
            {
                DaemonOnline = true,
                InferencePoolMode = ClusterInferencePoolMode.WiredRpc,
                OrchestratorPhase = "reconfiguring"
            };

            bool recoveryCalled = false;
            srv.EngineEnsureRunnerOverride = (_, _) =>
            {
                recoveryCalled = true;
                return Task.FromResult(true);
            };

            Assert.True(srv.IsClusterOrchestratedInference());
            Assert.True(srv.IsClusterReconfiguringNow());
            Assert.True(srv.GetSnapshot().ServerOnline);

            // Watchdog must NOT kill llama-server or fail over to Ollama while Rust orchestrator owns the engine
            bool recovered = await srv.TryAutoRecoverInferenceAsync(CancellationToken.None, bypassBackoff: true);
            Assert.False(recovered);
            Assert.False(recoveryCalled);
        }
        finally
        {
            try { Directory.Delete(tmp, true); } catch { }
        }
    }

    [Fact]
    public void StatsPoller_ResolveServerCandidateIps_FailsOverAcrossEthernetAndWifiIps()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"oflo-failover-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmp);
        try
        {
            var cfgStore = new OfloConfigStore(tmp);
            var cfg = OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                LanHost = new LanHostBinding("192.168.137.1", "ServerPC", 11434, 11435, DateTimeOffset.UtcNow),
                Cluster = ClusterConfigDto.Default with
                {
                    Enabled = true,
                    NodeMode = ClusterMachineRole.Host,
                    NetworkLinkMode = ClusterNetworkLinkMode.Ethernet
                }
            };
            cfgStore.Save(cfg, projectCompatFiles: false);

            using var poller = new StatsPoller(new TelemetryStore(tmp), cfgStore);
            poller.LatestClusterStatus = new ClusterStatusSnapshot
            {
                DaemonOnline = true,
                Peers = new List<ClusterPeerDto>
                {
                    new()
                    {
                        NodeId = "server-main",
                        HostName = "ServerPC",
                        Role = "server",
                        IsCoordinator = true,
                        Online = true,
                        LanIp = "192.168.137.1",
                        CoordinatorRouteIp = "192.168.1.29"
                    }
                }
            };

            var candidates = poller.ResolveServerCandidateIps(cfg);
            Assert.Equal("192.168.137.1", candidates[0]);
            Assert.Contains("192.168.1.29", candidates);
            Assert.Equal(2, candidates.Count);
        }
        finally
        {
            try { Directory.Delete(tmp, true); } catch { }
        }
    }

    [Fact]
    public void WorkflowUi_RemovesChatBarSplitAndGraphifyButtonWhileKeepingGraphifyBackend()
    {
        string monitorDir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", ".."));
        string workflowViewXaml = File.ReadAllText(Path.Combine(monitorDir, "Views", "WorkflowView.xaml"));
        string workflowBodyXaml = File.ReadAllText(Path.Combine(monitorDir, "Views", "WorkflowChatBody.xaml"));
        string workflowTreeXaml = File.ReadAllText(Path.Combine(monitorDir, "Controls", "WorkflowTreeControl.xaml"));

        Assert.DoesNotContain("ChatTabsPanel", workflowViewXaml, StringComparison.Ordinal);
        Assert.DoesNotContain("PopOutBtn", workflowViewXaml, StringComparison.Ordinal);
        Assert.DoesNotContain("ModeGraphifyBtn", workflowBodyXaml, StringComparison.Ordinal);
        Assert.DoesNotContain("ModeSplitBtn", workflowBodyXaml, StringComparison.Ordinal);
        Assert.DoesNotContain("GraphifyCanvas", workflowBodyXaml, StringComparison.Ordinal);
        Assert.DoesNotContain("OpenGraphifyBtn", workflowTreeXaml, StringComparison.Ordinal);
        Assert.DoesNotContain("GraphifyTile_Click", workflowTreeXaml, StringComparison.Ordinal);
        Assert.Contains("ZeroGraphifyText", workflowTreeXaml, StringComparison.Ordinal);

        Assert.False(File.Exists(Path.Combine(monitorDir, "ChatVisualizerWindow.xaml")));
        Assert.False(File.Exists(Path.Combine(monitorDir, "Controls", "GraphifyCanvasControl.xaml")));
        Assert.False(File.Exists(Path.Combine(monitorDir, "Services", "ChatDiscoveryService.cs")));
    }

    [Fact]
    public void BuildFiveSlots_NormalizesZeroIndexedRouterSlotsAndHonestConfidence()
    {
        var tab = new ChatTabDescriptor(
            "chat-a", ChatHostKind.Antigravity, "AG", "Test", "", @"C:\repo\jstack", "", "", 0, 10,
            true, true, false, DateTimeOffset.UtcNow, "", Array.Empty<ChildSubagentNode>());

        var stats = new StatsSnapshot
        {
            ServerOnline = true,
            RouterStatus = new RouterStatusSnapshot
            {
                MaxSlots = 5,
                Slots = new List<RouterSlotInfo>
                {
                    new() { Id = 0, Busy = true, Lane = "swarm", HasPrefix = true },
                    new() { Id = 1, Busy = true, Lane = "interactive", HasPrefix = false },
                    new() { Id = 2, Busy = false, Lane = null, HasPrefix = true }
                }
            }
        };
        var agents = new List<LocalAgentFileDto>
        {
            new() { JobId = "la-exact-1", Name = "rust-fix", Status = "running", Slot = 1, Step = 3, MaxSteps = 10, Workspace = @"C:\repo\jstack", TokensPerSec = 112.0 },
            new() { JobId = "la-shared-2", Name = "docs", Status = "running", Slot = 2, Step = 1, MaxSteps = 5, Workspace = @"C:\repo\jstack", TokensPerSec = 95.0 }
        };
        var chatTel = new PerChatTelemetryDto
        {
            ChatId = "chat-a",
            ReferencedJobIds = new List<string> { "la-exact-1" }
        };
        var sharedRepoCounts = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase)
        {
            [@"c:\repo\jstack"] = 2
        };

        var slots = JStackWorkflowCoordinator.BuildFiveSlots(
            tab, stats, agents, new List<int>(), chatTel, sharedRepoCounts, trainingLockout: false, quietLockout: false);

        Assert.Equal(5, slots.Count);
        Assert.Equal("S1", slots[0].Label);
        Assert.True(slots[0].IsActive);
        Assert.True(slots[0].HasPrefixCache);
        Assert.Equal("swarm", slots[0].Lane);
        Assert.Equal(CorrelationConfidence.ExactId, slots[0].Confidence);
        Assert.Equal(30.0, slots[0].ProgressPct, 1);

        Assert.Equal("S2", slots[1].Label);
        Assert.Equal(CorrelationConfidence.RepoShared, slots[1].Confidence);
        Assert.Equal("SHARED REPO", slots[1].ConfidenceBadge);

        Assert.Equal("S3", slots[2].Label);
        Assert.False(slots[2].IsActive);
        Assert.True(slots[2].HasPrefixCache);
        Assert.Equal("idle", slots[2].Status);
    }

    [Fact]
    public void NormalizePath_StripsLeadingSlashBeforeDriveAndUnescapesPercentEncoding()
    {
        Assert.Equal(@"C:\Users\Dev\two-pc-display", WorkspacePathUtils.NormalizePath(@"\C:\Users\Dev\two-pc-display"));
        Assert.Equal(@"C:\Users\Dev\two-pc-display", WorkspacePathUtils.NormalizePath("/c%3A/Users/Dev/two-pc-display/"));
        Assert.Equal(@"C:\Users\Dev\local-aide", WorkspacePathUtils.NormalizePath("C:/Users/Dev/local-aide"));
    }

    [Fact]
    public async Task LocalAgentStopService_StopsTargetSlotKillsPidMarksStoppedAndReleasesLock()
    {
        var tmp = Path.Combine(Path.GetTempPath(), "jstack-stop-test-" + Guid.NewGuid().ToString("N"));
        var agentsDir = Path.Combine(tmp, "agents");
        var slotsDir = Path.Combine(tmp, "slots");
        Directory.CreateDirectory(agentsDir);
        Directory.CreateDirectory(slotsDir);
        try
        {
            File.WriteAllText(Path.Combine(agentsDir, "la-job-1.json"),
                "{\"jobId\":\"la-job-1\",\"label\":\"local-1\",\"status\":\"running\",\"slot\":1,\"pid\":41001,\"sourceHost\":\"TESTPC\"}");
            File.WriteAllText(Path.Combine(agentsDir, "la-job-2.json"),
                "{\"jobId\":\"la-job-2\",\"label\":\"local-2\",\"status\":\"running\",\"slot\":2,\"pid\":41002,\"sourceHost\":\"TESTPC\"}");
            File.WriteAllText(Path.Combine(slotsDir, "slot-1.lock"), "TESTPC:41001\n");
            File.WriteAllText(Path.Combine(slotsDir, "slot-2.lock"), "TESTPC:41002\n");

            var killed = new List<int>();
            var svc = new LocalAgentStopService(tmp, pid => { killed.Add(pid); return true; }, "TESTPC");

            // Stop only slot 1 / la-job-1
            var r1 = await svc.StopSlotOrJobAsync("la-job-1", 1);
            Assert.Equal(1, r1.StoppedJobs);
            Assert.Equal(1, r1.KilledProcesses);
            Assert.Equal(1, r1.ReleasedSlots);
            Assert.Contains(41001, killed);
            Assert.DoesNotContain(41002, killed);
            Assert.True(File.Exists(Path.Combine(agentsDir, "la-job-1.cancel")));
            Assert.False(File.Exists(Path.Combine(slotsDir, "slot-1.lock")));
            Assert.True(File.Exists(Path.Combine(slotsDir, "slot-2.lock")));
            Assert.Contains("\"stopped\"", File.ReadAllText(Path.Combine(agentsDir, "la-job-1.json")));
            Assert.Contains("\"running\"", File.ReadAllText(Path.Combine(agentsDir, "la-job-2.json")));

            // Stop all remaining active agents
            var rAll = await svc.StopAllAsync();
            Assert.Equal(1, rAll.StoppedJobs);
            Assert.Equal(1, rAll.KilledProcesses);
            Assert.Equal(1, rAll.ReleasedSlots);
            Assert.Contains(41002, killed);
            Assert.False(File.Exists(Path.Combine(slotsDir, "slot-2.lock")));
            Assert.Contains("\"stopped\"", File.ReadAllText(Path.Combine(agentsDir, "la-job-2.json")));
        }
        finally
        {
            try { Directory.Delete(tmp, true); } catch { }
        }
    }

    [Fact]
    public void LocalAgentStopService_KillsOnlyVerifiedAgentWorkers()
    {
        Assert.True(LocalAgentStopService.IsKillableLocalAgentProcess("oflo-mcp", @"C:\Oflo\oflo-mcp.exe agent-worker --job-file C:\state\agents\la-1.json"));
        Assert.False(LocalAgentStopService.IsKillableLocalAgentProcess("oflo-mcp", @"C:\Oflo\oflo-mcp.exe"));
        Assert.False(LocalAgentStopService.IsKillableLocalAgentProcess("oflo-mcp", @"C:\Oflo\oflo-mcp.exe daemon --port 11438"));
        Assert.True(LocalAgentStopService.IsKillableLocalAgentProcess("node", @"node local-agent-runner.mjs --job-file job.json"));
        Assert.False(LocalAgentStopService.IsKillableLocalAgentProcess("node", @"node C:\Program Files\cursor\resources\app\extensions\node_modules\..."));
        Assert.False(LocalAgentStopService.IsKillableLocalAgentProcess("python", "python continuous_trainer.py"));
    }
}
