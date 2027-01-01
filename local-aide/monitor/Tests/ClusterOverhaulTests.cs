using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Text.Json;
using IOPath = System.IO.Path;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Views;
using Xunit;

namespace Oflo.Tests;

public sealed class ClusterOverhaulTests
{
    private static string CreateTempDir(string prefix)
    {
        string path = IOPath.Combine(IOPath.GetTempPath(), $"oflo-overhaul-{prefix}-{Guid.NewGuid():N}");
        Directory.CreateDirectory(path);
        return path;
    }

    private static string FindRepoRoot()
    {
        string? cur = AppContext.BaseDirectory;
        for (int i = 0; i < 8 && !string.IsNullOrWhiteSpace(cur); i++)
        {
            if (File.Exists(IOPath.Combine(cur, "DEPENDENCIES.md"))
                && Directory.Exists(IOPath.Combine(cur, "local-aide")))
            {
                return cur;
            }
            cur = Directory.GetParent(cur)?.FullName;
        }
        throw new DirectoryNotFoundException("Could not locate Offload repository root from test base directory.");
    }

    [Fact]
    public void LanStatsServer_AllowsWiredLinkLocal169254_AndRejectsTailscaleAndPublicWith403()
    {
        const string validToken = "0123456789abcdef0123456789abcdef";
        var authHeaders = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            ["Authorization"] = $"Bearer {validToken}"
        };

        // Wired 169.254/16 allowed on both mutating & server-mode endpoints when wired link-local enabled
        var mutWired = LanStatsServer.AuthorizeMutatingRequest(
            IPAddress.Parse("169.254.42.11"), authHeaders, validToken, requireLanToken: true,
            allowEthernetDirectLinkLocal: true, peerOnPhysicalWiredNic: true);
        Assert.True(mutWired.Allowed);

        var smWired = LanStatsServer.AuthorizeServerModeMutation(
            IPAddress.Parse("169.254.42.11"), authHeaders, validToken,
            allowEthernetDirectLinkLocal: true, peerOnPhysicalWiredNic: true);
        Assert.True(smWired.Allowed);

        // Non-wired NIC must still reject 169.254/16 with 403
        var mutNotWired = LanStatsServer.AuthorizeMutatingRequest(
            IPAddress.Parse("169.254.42.11"), authHeaders, validToken, requireLanToken: true,
            allowEthernetDirectLinkLocal: true, peerOnPhysicalWiredNic: false);
        Assert.False(mutNotWired.Allowed);
        Assert.StartsWith("403", mutNotWired.HttpStatus);

        // Tailscale CGNAT (100.64.0.0/10) must ALWAYS be 403
        foreach (string tsIp in new[] { "100.64.0.1", "100.100.100.100", "100.127.255.254" })
        {
            var mutTs = LanStatsServer.AuthorizeMutatingRequest(
                IPAddress.Parse(tsIp), authHeaders, validToken, requireLanToken: true,
                allowEthernetDirectLinkLocal: true, peerOnPhysicalWiredNic: true);
            Assert.False(mutTs.Allowed);
            Assert.StartsWith("403", mutTs.HttpStatus);

            var smTs = LanStatsServer.AuthorizeServerModeMutation(
                IPAddress.Parse(tsIp), authHeaders, validToken,
                allowEthernetDirectLinkLocal: true, peerOnPhysicalWiredNic: true);
            Assert.False(smTs.Allowed);
            Assert.StartsWith("403", smTs.HttpStatus);
        }

        // Public IP must ALWAYS be 403
        var mutPub = LanStatsServer.AuthorizeMutatingRequest(
            IPAddress.Parse("8.8.8.8"), authHeaders, validToken, requireLanToken: false,
            allowEthernetDirectLinkLocal: true, peerOnPhysicalWiredNic: true);
        Assert.False(mutPub.Allowed);
        Assert.StartsWith("403", mutPub.HttpStatus);
    }

    [Fact]
    public void LanStatsServer_RemovesSilentSoloFallbackMask_AndParsesContractBFields()
    {
        // Silent solo fallback must remain strictly disabled
        Assert.False(LanStatsServer.ShouldSilentlyFallbackToSolo(isClusterLaunch: true, earlyCrash: true, exitCode: 1));

        var failedStatus = new TrainingStatus { State = "running", Pid = 4242 };
        LanStatsServer.ApplyWatchdogClusterFailureStatus(
            failedStatus,
            isClusterLaunch: true,
            exitCode: 2,
            aliveSecs: 3.4,
            errSummary: "HTTP 400: Round 13 not initialized",
            tailSnapshot: new List<string> { "line1" },
            nowUtc: new DateTime(2026, 12, 24, 18, 0, 0, DateTimeKind.Utc));

        Assert.Equal("failed", failedStatus.State);
        Assert.Equal("cluster_error", failedStatus.Stage);
        Assert.Contains("Round 13 not initialized", failedStatus.ClusterError);
        Assert.Contains("silent solo fallback is disabled", failedStatus.DegradedSoloReason);

        string faultAlert = LocalTrainingView.BuildClusterFaultAlertText(failedStatus);
        Assert.Contains("CLUSTER FAULT", faultAlert);
        Assert.Contains("Round 13 not initialized", faultAlert);
        Assert.Contains("DEGRADED SOLO", faultAlert);

        // ParseTrainingStatusTolerant parses camelCase & snake_case Contract B fields
        const string camelJson = @"{
          ""state"": ""running"",
          ""trainingSessionId"": ""11111111-2222-4333-8444-555555555555"",
          ""runOrigin"": ""new"",
          ""freshSession"": true,
          ""parallelismMode"": ""pipelineModelParallel"",
          ""clusterError"": ""worker timeout"",
          ""degradedSoloReason"": ""strict mode paused"",
          ""freshTestingLoss"": 0.912,
          ""microTestingLoss"": 0.895,
          ""candidateVersion"": ""v29"",
          ""clusterTrainingActive"": true,
          ""participatingNodes"": [""node-a"", ""node-b""]
        }";
        var parsedCamel = LanStatsServer.ParseTrainingStatusTolerant(camelJson);
        Assert.Equal("11111111-2222-4333-8444-555555555555", parsedCamel.TrainingSessionId);
        Assert.Equal("new", parsedCamel.RunOrigin);
        Assert.True(parsedCamel.FreshSession);
        Assert.Equal("pipelineModelParallel", parsedCamel.ParallelismMode);
        Assert.Equal("worker timeout", parsedCamel.ClusterError);
        Assert.Equal("strict mode paused", parsedCamel.DegradedSoloReason);
        Assert.Equal(0.912, parsedCamel.FreshTestingLoss);
        Assert.Equal(0.895, parsedCamel.MicroTestingLoss);
        Assert.Equal("v29", parsedCamel.CandidateVersion);
        Assert.True(parsedCamel.ClusterTrainingActive);
        Assert.Equal(2, parsedCamel.ParticipatingNodes.Count);

        const string snakeJson = @"{
          ""state"": ""running"",
          ""training_session_id"": ""aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"",
          ""run_origin"": ""resume"",
          ""fresh_session"": false,
          ""parallelism_mode"": ""hybrid"",
          ""cluster_error"": ""heartbeat lost"",
          ""degraded_solo_reason"": ""fallback requested""
        }";
        var parsedSnake = LanStatsServer.ParseTrainingStatusTolerant(snakeJson);
        Assert.Equal("aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee", parsedSnake.TrainingSessionId);
        Assert.Equal("resume", parsedSnake.RunOrigin);
        Assert.False(parsedSnake.FreshSession);
        Assert.Equal("hybrid", parsedSnake.ParallelismMode);
        Assert.Equal("heartbeat lost", parsedSnake.ClusterError);
        Assert.Equal("fallback requested", parsedSnake.DegradedSoloReason);
    }

    [Fact]
    public void ClusterDaemonService_BuildLaunchSignature_TracksTransportAndNic_NotContributeToggle()
    {
        var baseCfg = OfloConfig.Default with
        {
            Role = OfloRole.Cluster,
            LanHost = new LanHostBinding("192.168.137.1", "ServerPC", 11434, 11435, DateTimeOffset.UtcNow),
            Cluster = ClusterConfigDto.Default with
            {
                Enabled = true,
                NodeMode = ClusterMachineRole.Host,
                ContributeHostHardware = false,
                TransportMode = ClusterTransportMode.Auto,
                PreferredNicName = "Ethernet"
            }
        };

        string sigBase = ClusterDaemonService.BuildLaunchSignature(baseCfg, 11438, "tok-abc", @"C:\state", @"C:\bundle");

        // Toggling ContributeHostHardware must NOT change launch signature (live POST /oflo/cluster/config patch)
        var contribFlipped = baseCfg with { Cluster = baseCfg.Cluster with { ContributeHostHardware = true } };
        string sigContrib = ClusterDaemonService.BuildLaunchSignature(contribFlipped, 11438, "tok-abc", @"C:\state", @"C:\bundle");
        Assert.Equal(sigBase, sigContrib);

        // Changing TransportMode MUST change launch signature
        var transportChanged = baseCfg with { Cluster = baseCfg.Cluster with { TransportMode = ClusterTransportMode.EthernetDirect } };
        string sigTransport = ClusterDaemonService.BuildLaunchSignature(transportChanged, 11438, "tok-abc", @"C:\state", @"C:\bundle");
        Assert.NotEqual(sigBase, sigTransport);

        // Changing PreferredNicName MUST change launch signature
        var nicChanged = baseCfg with { Cluster = baseCfg.Cluster with { PreferredNicName = "Wi-Fi" } };
        string sigNic = ClusterDaemonService.BuildLaunchSignature(nicChanged, 11438, "tok-abc", @"C:\state", @"C:\bundle");
        Assert.NotEqual(sigBase, sigNic);
    }

    [Fact]
    public void LossHistoryStore_SeparatesIdenticalLossCurvesBySessionId_AndDropsGhostSnapshots()
    {
        string tmp = CreateTempDir("session-sep");
        try
        {
            var store = new LossHistoryStore(IOPath.Combine(tmp, "loss-history.json"));

            // Ghost snapshot (round == 0 && trainLosses empty) must be dropped
            Assert.False(store.IngestTrainingStatus(new TrainingStatus
            {
                TrainingSessionId = "ghost-session-0",
                StartedUtc = "2026-12-24T01:00:00Z",
                Round = 0,
                LossHistory = new List<double>(),
                TestingLossHistory = new List<double> { 1.25 }
            }));
            Assert.Empty(store.GetSnapshot().Sessions);

            // Two DISTINCT sessions with identical first-3 losses must NOT merge
            var identicalTrain = new List<double> { 1.5000, 1.3200, 1.1800 };
            Assert.True(store.IngestTrainingStatus(new TrainingStatus
            {
                TrainingSessionId = "session-uuid-1",
                BaseModelDigest = "sha256:modelA",
                StartedUtc = "2026-12-24T02:00:00Z",
                UpdatedUtc = "2026-12-24T02:05:00Z",
                Round = 1,
                AdapterVersion = "v20",
                LossHistory = new List<double>(identicalTrain),
                TestingLossHistory = new List<double> { 1.40 }
            }));
            Assert.True(store.IngestTrainingStatus(new TrainingStatus
            {
                TrainingSessionId = "session-uuid-2",
                BaseModelDigest = "sha256:modelB",
                StartedUtc = "2026-12-24T03:00:00Z",
                UpdatedUtc = "2026-12-24T03:05:00Z",
                Round = 1,
                AdapterVersion = "v21",
                LossHistory = new List<double>(identicalTrain),
                TestingLossHistory = new List<double> { 1.38 }
            }));

            var sessions = store.GetSnapshot().Sessions;
            Assert.Equal(2, sessions.Count);
            Assert.Equal("session-uuid-1", sessions[0].SessionId);
            Assert.Equal("sha256:modelA", sessions[0].BaseModelDigest);
            Assert.Equal("session-uuid-2", sessions[1].SessionId);
            Assert.Equal("sha256:modelB", sessions[1].BaseModelDigest);

            // BuildCombinedSeries also filters out any legacy ghost snapshot persisted on disk
            var combined = LossHistoryStore.BuildCombinedSeries(new SavedLossHistory
            {
                Sessions = new List<SavedLossSession>
                {
                    new() { SessionId = "legacy-ghost", Round = 0, TrainLosses = new List<double>(), TestLosses = new List<double> { 1.2 } },
                    new() { SessionId = "real-1", Round = 1, TrainLosses = new List<double> { 1.1 }, TestLosses = new List<double> { 1.0 } }
                }
            }, latestOnly: false);
            Assert.Single(combined.SessionBoundaries);
        }
        finally
        {
            Directory.Delete(tmp, true);
        }
    }

    [Fact]
    public void ClusterUi_ParallelismStrictModeArgs_MultiPcieSlots_AndPendingVsLeasedBadges()
    {
        var cfg = OfloConfig.Default with
        {
            Role = OfloRole.Cluster,
            Cluster = ClusterConfigDto.Default with
            {
                Enabled = true,
                NodeMode = ClusterMachineRole.Server,
                Training = ClusterTrainingConfigDto.Default with
                {
                    Enabled = true,
                    ParallelismMode = ClusterParallelismMode.PipelineModelParallel,
                    RequireCluster = true,
                    FreshSession = true
                }
            }
        };

        string args = LanStatsServer.BuildTrainingScriptArguments(
            @"C:\oflo\run-training.ps1",
            @"C:\oflo",
            enableContinuous: true,
            cfg: cfg,
            freshSession: true,
            trainingSessionId: "sess-123");
        Assert.Contains("-ParallelismMode \"pipeline_model_parallel\"", args);
        Assert.Contains("-RequireCluster", args);
        Assert.Contains("-FreshSession", args);
        Assert.Contains("-TrainingSessionId \"sess-123\"", args);

        // Multi-PCIe GPU slots on the same PC must NOT collapse into one card
        var multiGpu = new[]
        {
            new ContributingGpuNodeDto
            {
                NodeId = "node-rig-gpu0",
                MachineName = "WORKSTATION",
                DeviceSlotId = "gpu0",
                PreferredIp = "192.168.137.2",
                GpuName = "RTX 5080",
                VramTotalMb = 16384,
                VramUsedMb = 12288,
                PipelineStageIndex = 1,
                PipelineTotalStages = 2,
                LayerStart = 0,
                LayerEnd = 19,
                LastRttMs = 0.7,
                ThroughputMetric = 3.25,
                WorkerPhase = "training"
            },
            new ContributingGpuNodeDto
            {
                NodeId = "node-rig-gpu1",
                MachineName = "WORKSTATION",
                DeviceSlotId = "gpu1",
                PreferredIp = "192.168.137.2",
                GpuName = "RTX 4060",
                VramTotalMb = 8192,
                VramUsedMb = 6144,
                PipelineStageIndex = 2,
                PipelineTotalStages = 2,
                LayerStart = 20,
                LayerEnd = 39,
                LastRttMs = 0.8,
                ThroughputMetric = 1.85,
                WorkerPhase = "training"
            }
        };

        var deduped = ClusterTelemetryFormatter.DeduplicateContributingNodes(multiGpu);
        Assert.Equal(2, deduped.Count);

        string stageLine = LocalTrainingView.FormatTrainingWorkerCardLine(deduped[0]);
        Assert.Contains("(gpu0)", stageLine);
        Assert.Contains("Pipeline Stage 1/2 (Layers 0-19)", stageLine);
        Assert.Contains("0.7ms", stageLine);
        Assert.Contains("3.25 samp/s", stageLine);

        var pending = new ContributingGpuNodeDto
        {
            NodeId = "host-pending",
            MachineName = "PENDING-PC",
            IsPendingLease = true,
            LeaseState = "pending",
            VramTotalMb = 8192
        };
        string pendingLine = LocalTrainingView.FormatTrainingWorkerCardLine(pending);
        Assert.Contains("WAITING FOR LEASE", pendingLine);
    }

    [Fact]
    public void PowerShellScripts_HaveZeroSyntaxErrors_AndContainRequiredPortsAndFiles()
    {
        string repoRoot = FindRepoRoot();
        string[] scripts =
        {
            IOPath.Combine(repoRoot, "scripts", "install-dependencies.ps1"),
            IOPath.Combine(repoRoot, "server-mode", "scripts", "configure-lan-access.ps1"),
            IOPath.Combine(repoRoot, "local-aide", "training-staging", "deploy-training.ps1")
        };

        foreach (string scriptPath in scripts)
        {
            Assert.True(File.Exists(scriptPath), $"Missing script: {scriptPath}");
            string escaped = scriptPath.Replace("'", "''");
            var psi = new ProcessStartInfo
            {
                FileName = "powershell.exe",
                Arguments = $"-NoProfile -Command \"$errs = $null; [void][System.Management.Automation.Language.Parser]::ParseFile('{escaped}', [ref]$null, [ref]$errs); if ($errs.Count -gt 0) {{ $errs | ForEach-Object {{ Write-Error $_.ToString() }}; exit 1 }}\"",
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            using var proc = Process.Start(psi)!;
            string stderr = proc.StandardError.ReadToEnd();
            proc.WaitForExit(10000);
            Assert.True(proc.ExitCode == 0, $"PowerShell syntax error in {scriptPath}: {stderr}");
        }

        string lanText = File.ReadAllText(scripts[1]);
        foreach (string port in new[] { "11434", "11435", "11437", "11438", "50052" })
            Assert.Contains(port, lanText);
        Assert.Contains("169.254.0.0/16", lanText);
        Assert.Contains("peerAllowlist", lanText);
        Assert.DoesNotContain("New-NetFirewallRule", lanText);

        string deployText = File.ReadAllText(scripts[2]);
        foreach (string file in new[]
        {
            "cluster_trainer.py", "cluster_worker_runner.py", "cluster_client.py",
            "pipeline_parallel_runner.py", "dataset_cursor.py", "prepare_dataset.py",
            "distill.py", "requirements-training.txt", "setup-venv.ps1", "local_aide_probes.jsonl"
        })
        {
            Assert.Contains(file, deployText);
        }

        string batText = File.ReadAllText(IOPath.Combine(repoRoot, "Install-Oflo-Dependencies.bat"));
        Assert.Contains("install-dependencies.ps1", batText);
        Assert.Contains("-RegisterStartup", batText);
    }
}
