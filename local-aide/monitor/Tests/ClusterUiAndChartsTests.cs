using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.ExceptionServices;
using System.Threading;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Shapes;
using IOPath = System.IO.Path;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Views;
using LocalAideMonitor.Views.Settings;
using Xunit;

namespace Oflo.Tests;

public sealed class ClusterUiAndChartsTests
{
    private static string CreateTempDir(string prefix)
    {
        string path = IOPath.Combine(IOPath.GetTempPath(), $"oflo-{prefix}-{Guid.NewGuid():N}");
        Directory.CreateDirectory(path);
        return path;
    }

    private static void RunOnStaThread(Action action)
    {
        ExceptionDispatchInfo? captured = null;
        var thread = new Thread(() =>
        {
            try
            {
                action();
            }
            catch (Exception ex)
            {
                captured = ExceptionDispatchInfo.Capture(ex);
            }
        });
        thread.SetApartmentState(ApartmentState.STA);
        thread.Start();
        thread.Join();
        captured?.Throw();
    }

    [Fact]
    public void LossHistoryStore_SeedsSinglePointEvalLossWhenHistoriesAreEmpty()
    {
        string tmp = CreateTempDir("eval-seed");
        try
        {
            var store = new LossHistoryStore(IOPath.Combine(tmp, "loss-history.json"));
            bool ingested = store.IngestTrainingStatus(new TrainingStatus
            {
                StartedUtc = "2026-12-24T01:00:00Z",
                UpdatedUtc = "2026-12-24T01:05:00Z",
                State = "running",
                AdapterVersion = "v24",
                LossHistory = new List<double> { 1.45, 1.22, 1.05 },
                TestingLossHistory = new List<double>(),
                EvalLossHistory = new List<double>(),
                EvalLoss = 0.9125
            });

            Assert.True(ingested);
            var snap = store.GetSnapshot();
            Assert.Single(snap.Sessions);
            Assert.Single(snap.Sessions[0].TestLosses);
            Assert.Equal(0.9125, snap.Sessions[0].TestLosses[0], 4);
            Assert.Single(snap.Sessions[0].TestStepIndices);

            // Invalid/non-positive EvalLoss must NOT seed bogus test losses
            var storeInvalid = new LossHistoryStore(IOPath.Combine(tmp, "loss-invalid.json"));
            storeInvalid.IngestTrainingStatus(new TrainingStatus
            {
                StartedUtc = "2026-12-24T01:00:00Z",
                LossHistory = new List<double> { 1.2 },
                EvalLoss = 0.0
            });
            Assert.Empty(storeInvalid.GetSnapshot().Sessions[0].TestLosses);
        }
        finally
        {
            Directory.Delete(tmp, true);
        }
    }

    [Fact]
    public void LossHistoryStore_NeverWipesTestLossesOnMidRoundZeroTestPollOrRemoteMerge()
    {
        string tmp = CreateTempDir("no-wipe");
        try
        {
            var store = new LossHistoryStore(IOPath.Combine(tmp, "loss-history.json"));

            // Poll 1: initial train + 2 test losses
            Assert.True(store.IngestTrainingStatus(new TrainingStatus
            {
                StartedUtc = "2026-12-24T02:00:00Z",
                UpdatedUtc = "2026-12-24T02:05:00Z",
                State = "running",
                AdapterVersion = "v24",
                LossHistory = new List<double> { 1.4, 1.2 },
                TestingLossHistory = new List<double> { 1.15, 0.94 },
                TestingLossStepIndices = new List<int> { 0, 1 }
            }));

            // Poll 2: mid-round train advances, but test losses temporarily empty
            Assert.True(store.IngestTrainingStatus(new TrainingStatus
            {
                StartedUtc = "2026-12-24T02:00:00Z",
                UpdatedUtc = "2026-12-24T02:06:00Z",
                State = "running",
                AdapterVersion = "v24",
                LossHistory = new List<double> { 1.4, 1.2, 1.05 },
                TestingLossHistory = new List<double>(),
                EvalLossHistory = new List<double>(),
                EvalLoss = null,
                TestingLoss = null
            }));

            var afterMidRound = store.GetSnapshot().Sessions[0];
            Assert.Equal(3, afterMidRound.TrainLosses.Count);
            Assert.Equal(new[] { 1.15, 0.94 }, afterMidRound.TestLosses);

            // Poll 3: partial poll with fewer test losses (1 < 2) must also NOT shrink TestLosses
            store.IngestTrainingStatus(new TrainingStatus
            {
                StartedUtc = "2026-12-24T02:00:00Z",
                UpdatedUtc = "2026-12-24T02:07:00Z",
                State = "running",
                AdapterVersion = "v24",
                LossHistory = new List<double> { 1.4, 1.2, 1.05, 0.98 },
                TestingLossHistory = new List<double> { 1.15 }
            });
            Assert.Equal(new[] { 1.15, 0.94 }, store.GetSnapshot().Sessions[0].TestLosses);

            // MergeFromRemote with 0 test losses must NEVER wipe existing local test losses
            store.MergeFromRemote(new SavedLossHistory
            {
                Sessions = new List<SavedLossSession>
                {
                    new SavedLossSession
                    {
                        SessionId = "2026-12-24T02:00:00Z",
                        StartedUtc = "2026-12-24T02:00:00Z",
                        UpdatedUtc = "2026-12-24T02:08:00Z",
                        Version = "v20",
                        TrainLosses = new List<double> { 1.4, 1.2, 1.05, 0.98, 0.91 },
                        TestLosses = new List<double>()
                    }
                }
            });

            var afterRemote = store.GetSnapshot().Sessions[0];
            Assert.Equal(5, afterRemote.TrainLosses.Count);
            Assert.Equal(new[] { 1.15, 0.94 }, afterRemote.TestLosses);
            Assert.Equal("v24", afterRemote.Version);

            // Poll 4: 3 test losses (>= existing 2) updates cleanly
            Assert.True(store.IngestTrainingStatus(new TrainingStatus
            {
                StartedUtc = "2026-12-24T02:00:00Z",
                UpdatedUtc = "2026-12-24T02:09:00Z",
                State = "running",
                AdapterVersion = "v24",
                LossHistory = new List<double> { 1.4, 1.2, 1.05, 0.98, 0.91 },
                TestingLossHistory = new List<double> { 1.15, 0.94, 0.87 },
                TestingLossStepIndices = new List<int> { 0, 1, 4 }
            }));
            Assert.Equal(new[] { 1.15, 0.94, 0.87 }, store.GetSnapshot().Sessions[0].TestLosses);
        }
        finally
        {
            Directory.Delete(tmp, true);
        }
    }

    [Theory]
    [InlineData("v24", 24)]
    [InlineData("V24", 24)]
    [InlineData("v2", 2)]
    [InlineData("v0", 0)]
    [InlineData("v2-sft", 2)]
    [InlineData("run", -1)]
    [InlineData("base", -1)]
    [InlineData("", -1)]
    [InlineData(null, -1)]
    [InlineData("v", -1)]
    [InlineData("v-3", -1)]
    [InlineData("v24a", -1)]
    [InlineData("24", -1)]
    public void ParseVersionNumber_ParsesValidAndRejectsInvalid(string? input, int expected)
    {
        Assert.Equal(expected, LossHistoryStore.ParseVersionNumber(input));
    }

    [Fact]
    public void LossHistoryStore_PreservesMonotonicVersion_NeverDowngradesV24ToV20OrRun()
    {
        string tmp = CreateTempDir("monotonic-ver");
        try
        {
            var store = new LossHistoryStore(IOPath.Combine(tmp, "loss-history.json"));

            Assert.True(store.IngestTrainingStatus(new TrainingStatus
            {
                StartedUtc = "2026-12-24T03:00:00Z",
                UpdatedUtc = "2026-12-24T03:05:00Z",
                AdapterVersion = "v24",
                ActiveVersion = "v20",
                LossHistory = new List<double> { 1.3, 1.1 }
            }));
            Assert.Equal("v24", store.GetSnapshot().Sessions[0].Version);

            // Poll sending lower version v20 must NOT downgrade v24
            store.IngestTrainingStatus(new TrainingStatus
            {
                StartedUtc = "2026-12-24T03:00:00Z",
                UpdatedUtc = "2026-12-24T03:06:00Z",
                AdapterVersion = "v20",
                ActiveVersion = "v20",
                LossHistory = new List<double> { 1.3, 1.1, 1.0 }
            });
            Assert.Equal("v24", store.GetSnapshot().Sessions[0].Version);

            // Poll sending blank / "run" must NOT downgrade v24
            store.IngestTrainingStatus(new TrainingStatus
            {
                StartedUtc = "2026-12-24T03:00:00Z",
                UpdatedUtc = "2026-12-24T03:07:00Z",
                AdapterVersion = "",
                ActiveVersion = "",
                LossHistory = new List<double> { 1.3, 1.1, 1.0, 0.95 }
            });
            Assert.Equal("v24", store.GetSnapshot().Sessions[0].Version);

            store.IngestTrainingStatus(new TrainingStatus
            {
                StartedUtc = "2026-12-24T03:00:00Z",
                UpdatedUtc = "2026-12-24T03:08:00Z",
                AdapterVersion = "run",
                ActiveVersion = "base",
                LossHistory = new List<double> { 1.3, 1.1, 1.0, 0.95, 0.90 }
            });
            Assert.Equal("v24", store.GetSnapshot().Sessions[0].Version);

            // Higher version v25 upgrades cleanly
            Assert.True(store.IngestTrainingStatus(new TrainingStatus
            {
                StartedUtc = "2026-12-24T03:00:00Z",
                UpdatedUtc = "2026-12-24T03:09:00Z",
                CandidateVersion = "v25",
                ActiveVersion = "v20",
                LossHistory = new List<double> { 1.3, 1.1, 1.0, 0.95, 0.90 }
            }));
            Assert.Equal("v25", store.GetSnapshot().Sessions[0].Version);
        }
        finally
        {
            Directory.Delete(tmp, true);
        }
    }

    [Fact]
    public void BuildCombinedSeries_SortsNumericVersionTieBreakerAndDisambiguatesLegacyDuplicates()
    {
        var history = new SavedLossHistory
        {
            Sessions = new List<SavedLossSession>
            {
                new SavedLossSession
                {
                    SessionId = "tie-v10",
                    StartedUtc = "2026-12-24T04:00:00Z",
                    Version = "v10",
                    TrainLosses = new List<double> { 1.0 }
                },
                new SavedLossSession
                {
                    SessionId = "tie-v2",
                    StartedUtc = "2026-12-24T04:00:00Z",
                    Version = "v2",
                    TrainLosses = new List<double> { 1.2 }
                },
                new SavedLossSession
                {
                    SessionId = "dup-2",
                    StartedUtc = "2026-12-24T06:00:00Z",
                    Version = "v18",
                    TrainLosses = new List<double> { 0.85 }
                },
                new SavedLossSession
                {
                    SessionId = "dup-1",
                    StartedUtc = "2026-12-24T05:00:00Z",
                    Version = "v18",
                    TrainLosses = new List<double> { 0.90 }
                }
            }
        };

        var combined = LossHistoryStore.BuildCombinedSeries(history, latestOnly: false);
        Assert.Equal(4, combined.SessionBoundaries.Count);
        Assert.StartsWith("v2 ", combined.SessionBoundaries[0].Label);
        Assert.StartsWith("v10 ", combined.SessionBoundaries[1].Label);
        Assert.StartsWith("v18 #1 ", combined.SessionBoundaries[2].Label);
        Assert.StartsWith("v18 #2 ", combined.SessionBoundaries[3].Label);
    }

    [Fact]
    public void LocalTrainingView_TestingLossKpiAndMonotonicDisplayVersion_NeverRevertOrBlank()
    {
        // EvalLoss fallback when TestingLoss is null
        Assert.Equal(0.812, LocalTrainingView.ResolveCurrentTestingLoss(new TrainingStatus
        {
            TestingLoss = null,
            EvalLoss = 0.812
        }));

        // TestingLossHistory fallback when scalars are null
        Assert.Equal(0.775, LocalTrainingView.ResolveCurrentTestingLoss(new TrainingStatus
        {
            TestingLoss = null,
            EvalLoss = null,
            TestingLossHistory = new List<double> { 0.92, 0.775 }
        }));

        // EvalLossHistory fallback when TestingLossHistory is empty
        Assert.Equal(0.805, LocalTrainingView.ResolveCurrentTestingLoss(new TrainingStatus
        {
            TestingLoss = null,
            EvalLoss = null,
            TestingLossHistory = new List<double>(),
            EvalLossHistory = new List<double> { 0.88, 0.805 }
        }));

        // Effective series seeds 1-point from EvalLoss
        var series = LocalTrainingView.ResolveEffectiveTestingLossSeries(new TrainingStatus
        {
            TestingLossHistory = new List<double>(),
            EvalLossHistory = new List<double>(),
            EvalLoss = 0.842
        });
        Assert.Equal(new[] { 0.842 }, series);

        // Monotonic display version keeps v24 even when transient poll sends older ActiveVersion v20 or blank
        string v1 = LocalTrainingView.ResolveMonotonicDisplayVersion(new TrainingStatus
        {
            CandidateVersion = "v24",
            ActiveVersion = "v20"
        });
        Assert.Equal("v24", v1);

        string v2 = LocalTrainingView.ResolveMonotonicDisplayVersion(new TrainingStatus
        {
            CandidateVersion = "",
            AdapterVersion = "",
            ActiveVersion = "v20"
        }, previouslyObservedVersion: v1);
        Assert.Equal("v24", v2);

        string v3 = LocalTrainingView.ResolveMonotonicDisplayVersion(new TrainingStatus
        {
            CandidateVersion = "run",
            AdapterVersion = "v21",
            ActiveVersion = "v20"
        }, previouslyObservedVersion: v2);
        Assert.Equal("v24", v3);

        string v4 = LocalTrainingView.ResolveMonotonicDisplayVersion(new TrainingStatus
        {
            AdapterVersion = "v25",
            ActiveVersion = "v20"
        }, previouslyObservedVersion: v3);
        Assert.Equal("v25", v4);
    }

    [Fact]
    public void LocalTrainingView_DrawTestingLossSeries_RendersSinglePointRefLineAndAllPointMarkers()
    {
        RunOnStaThread(() =>
        {
            var cyan = Color.FromRgb(56, 189, 248);

            // 1-point eval curve must draw a dashed horizontal reference Line + visible marker Ellipse
            var singleCanvas = new Canvas { Width = 400, Height = 200 };
            LocalTrainingView.DrawTestingLossSeries(
                singleCanvas,
                new[] { 0.84 },
                stepIndices: null,
                trainPointCount: 10,
                yMax: 1.5,
                testColor: cyan);

            var refLines = singleCanvas.Children.OfType<Line>()
                .Where(l => Equals(l.Tag, "TestLossRefLine"))
                .ToList();
            var singleMarkers = singleCanvas.Children.OfType<Ellipse>()
                .Where(e => Equals(e.Tag, "TestLossMarker"))
                .ToList();

            Assert.Single(refLines);
            Assert.NotNull(refLines[0].StrokeDashArray);
            Assert.True(refLines[0].X2 > refLines[0].X1 + 100);
            Assert.Equal(refLines[0].Y1, refLines[0].Y2, 3);
            Assert.Single(singleMarkers);
            Assert.True(singleMarkers[0].Width >= 6 && singleMarkers[0].Height >= 6);

            // Multi-point curve (>= 2 points) must draw a Polyline AND a marker Ellipse for EVERY eval point
            var multiCanvas = new Canvas { Width = 400, Height = 200 };
            LocalTrainingView.DrawTestingLossSeries(
                multiCanvas,
                new[] { 1.10, 0.92, 0.81 },
                stepIndices: new[] { 0, 5, 9 },
                trainPointCount: 10,
                yMax: 1.5,
                testColor: cyan);

            var polylines = multiCanvas.Children.OfType<Polyline>()
                .Where(p => Equals(p.Tag, "TestLossLine"))
                .ToList();
            var multiMarkers = multiCanvas.Children.OfType<Ellipse>()
                .Where(e => Equals(e.Tag, "TestLossMarker"))
                .ToList();

            Assert.Single(polylines);
            Assert.Equal(3, polylines[0].Points.Count);
            Assert.Equal(3, multiMarkers.Count);
        });
    }

    [Fact]
    public void NetworkClusterSettingsPanel_DeduplicatesWorkerCardsByCanonicalMachineNameAndIp()
    {
        Assert.Equal("DESKTOP-UG77E1I", NetworkClusterSettingsPanel.CanonicalizeMachineName("node-DESKTOP-UG77E1I"));
        Assert.Equal("DESKTOP-UG77E1I", NetworkClusterSettingsPanel.CanonicalizeMachineName("server-DESKTOP-UG77E1I"));
        Assert.Equal("DESKTOP-UG77E1I", NetworkClusterSettingsPanel.CanonicalizeMachineName("host-DESKTOP-UG77E1I"));
        Assert.Equal("DESKTOP-UG77E1I", NetworkClusterSettingsPanel.CanonicalizeMachineName("local-host-DESKTOP-UG77E1I"));

        var rawNodes = new[]
        {
            new ContributingGpuNodeDto
            {
                NodeId = "server-desktop-ug77e1i",
                MachineName = "DESKTOP-UG77E1I",
                Role = "server",
                GpuName = "RTX 4090",
                VramTotalMb = 24576,
                VramUsedMb = 8192,
                UtilPct = 42,
                Online = true,
                IsLocalMachine = true,
                WorkerPhase = "ready",
                PreferredIp = "192.168.1.10"
            },
            new ContributingGpuNodeDto
            {
                NodeId = "host-desktop-ug77e1i",
                MachineName = "host-desktop-ug77e1i",
                Role = "host",
                GpuName = "Cluster GPU",
                VramTotalMb = 24576,
                VramUsedMb = 0,
                UtilPct = 0,
                Online = true,
                IsLocalMachine = false,
                WorkerPhase = "idle",
                PreferredIp = "127.0.0.1"
            },
            new ContributingGpuNodeDto
            {
                NodeId = "node-worker-rig-2",
                MachineName = "node-WORKER-RIG-2",
                Role = "worker",
                GpuName = "RTX 3090",
                VramTotalMb = 24576,
                Online = true,
                WorkerPhase = "rpc_serving",
                PreferredIp = "192.168.1.25"
            },
            new ContributingGpuNodeDto
            {
                NodeId = "192.168.1.25",
                MachineName = "192.168.1.25",
                Role = "worker",
                GpuName = "Cluster GPU",
                VramTotalMb = 0,
                Online = false,
                PreferredIp = "192.168.1.25"
            }
        };

        var deduped = NetworkClusterSettingsPanel.DeduplicateWorkerNodes(rawNodes, localMachineName: "DESKTOP-UG77E1I");
        Assert.Equal(2, deduped.Count);

        var desktop = Assert.Single(deduped, n => string.Equals(n.MachineName, "DESKTOP-UG77E1I", StringComparison.OrdinalIgnoreCase));
        Assert.Equal("DESKTOP-UG77E1I", desktop.MachineName);
        Assert.True(desktop.IsLocalMachine);
        Assert.Equal("RTX 4090", desktop.GpuName);
        Assert.Equal(42, desktop.UtilPct);

        var worker = Assert.Single(deduped, n => string.Equals(n.MachineName, "WORKER-RIG-2", StringComparison.OrdinalIgnoreCase));
        Assert.Equal("RTX 3090", worker.GpuName);
        Assert.Equal("192.168.1.25", worker.PreferredIp);
    }

    [Fact]
    public void NetworkClusterSettingsPanel_ClassifiesTransitionalRelayCalmlyAndKeepsGenuineErrorsProminent()
    {
        Assert.True(NetworkClusterSettingsPanel.IsBenignTransitionalRelayMessage("Waiting for llama.cpp RPC binary relay"));
        Assert.True(NetworkClusterSettingsPanel.IsBenignTransitionalRelayMessage("Waiting for llama.cpp RPC binary relay from 192.168.1.10"));
        Assert.False(NetworkClusterSettingsPanel.IsBenignTransitionalRelayMessage("ggml-rpc-server not found at C:\\oflo\\ggml-rpc-server.exe"));
        Assert.False(NetworkClusterSettingsPanel.IsBenignTransitionalRelayMessage("SHA-256 mismatch on llama.cpp binary relay"));
        Assert.False(NetworkClusterSettingsPanel.IsBenignTransitionalRelayMessage("Timed out waiting for llama.cpp RPC binary relay"));
        Assert.False(NetworkClusterSettingsPanel.IsBenignTransitionalRelayMessage("CUDA out of memory"));

        // Benign transitional relay message alone -> calm amber/info banner
        var relayNode = new ContributingGpuNodeDto
        {
            NodeId = "node-worker-2",
            MachineName = "WORKER-2",
            WorkerPhase = "error",
            WorkerError = "Waiting for llama.cpp RPC binary relay"
        };
        Assert.Equal(WorkerIssueSeverity.Transitional, NetworkClusterSettingsPanel.ClassifyWorkerIssue(relayNode.WorkerPhase, relayNode.WorkerError));

        var calmBanner = NetworkClusterSettingsPanel.BuildClusterBannerPresentation(new[] { relayNode });
        Assert.True(calmBanner.Visible);
        Assert.Equal(WorkerIssueSeverity.Transitional, calmBanner.Severity);
        Assert.Equal("SignalWarning", calmBanner.ToneResourceKey);
        Assert.Equal("TintWarningBg", calmBanner.BackgroundResourceKey);
        Assert.StartsWith("[ CLUSTER STATUS ]", calmBanner.Text);
        Assert.DoesNotContain("CLUSTER ERROR", calmBanner.Text);

        // Genuine error (even alongside transitional relay) -> prominent red error banner
        var errNode = new ContributingGpuNodeDto
        {
            NodeId = "node-worker-3",
            MachineName = "WORKER-3",
            WorkerPhase = "error",
            WorkerError = "Failed spawning rpc-server: access denied"
        };
        Assert.Equal(WorkerIssueSeverity.Error, NetworkClusterSettingsPanel.ClassifyWorkerIssue(errNode.WorkerPhase, errNode.WorkerError));

        var errBanner = NetworkClusterSettingsPanel.BuildClusterBannerPresentation(new[] { relayNode, errNode });
        Assert.True(errBanner.Visible);
        Assert.Equal(WorkerIssueSeverity.Error, errBanner.Severity);
        Assert.Equal("SignalDanger", errBanner.ToneResourceKey);
        Assert.StartsWith("[ CLUSTER ERROR ]", errBanner.Text);
        Assert.Contains("WORKER-3: Failed spawning rpc-server: access denied", errBanner.Text);
    }
}
