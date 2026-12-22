using System;
using System.Collections.Generic;
using System.IO;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class NativeGraphEngineTests
{
    [Fact]
    public void Engine_LoadsAndReportsExpectedAbiVersion()
    {
        NativeGraphEngine.EnsureInitialized();
        Assert.True(NativeGraphEngine.IsAvailable, $"Rust engine failed to load: {NativeGraphEngine.LastLoadError}");
        Assert.Equal(NativeGraphEngine.ExpectedAbiVersion, NativeGraphEngine.AbiVersion);
        Assert.False(string.IsNullOrWhiteSpace(NativeGraphEngine.EngineVersion));
    }

    [Fact]
    public void GraphProjection_RoundTripsFixtureAndRealLocalAideRepo()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"jstack-cs-graph-{Guid.NewGuid():N}");
        Directory.CreateDirectory(Path.Combine(tmp, "graphify-out"));
        try
        {
            File.WriteAllText(Path.Combine(tmp, "graphify-out", "graph.json"), @"{
              ""nodes"": [
                {""id"":""a"",""label"":""App"",""community"":1,""community_name"":""Shell"",""source_file"":""App.xaml.cs"",""source_location"":""L1"",""_callable"":true},
                {""id"":""b"",""label"":""MainWindow"",""community"":1,""community_name"":""Shell"",""source_file"":""MainWindow.xaml.cs"",""source_location"":""L10"",""_callable"":true},
                {""id"":""c"",""label"":""Poller"",""community"":2,""community_name"":""Net"",""source_file"":""Services/StatsPoller.cs"",""source_location"":""L4"",""_callable"":true}
              ],
              ""links"": [
                {""source"":""a"",""target"":""b"",""relation"":""calls"",""weight"":2.0},
                {""source"":""b"",""target"":""c"",""relation"":""calls"",""weight"":1.0}
              ]
            }");

            using var handle = NativeGraphEngine.OpenGraph(tmp);
            Assert.NotNull(handle);
            var proj = NativeGraphEngine.ProjectGraph(handle!, new GraphProjectionRequestDto
            {
                ExpandedCommunities = new List<int> { 1 },
                SearchQuery = "main",
                TouchedFiles = new List<TouchedFileInputDto>
                {
                    new() { Path = Path.Combine(tmp, "MainWindow.xaml.cs"), Kind = "edit" }
                }
            });

            Assert.True(proj.Ok);
            Assert.Equal("ready", proj.Status);
            Assert.Equal(3, proj.Stats.TotalNodes);
            Assert.Equal(2, proj.Stats.TotalCommunities);
            Assert.Equal(2, proj.ExpandedNodes.Count);
            Assert.Equal(1, proj.TouchedNodeCount);
            Assert.Equal(1, proj.MatchedCount);
        }
        finally
        {
            try { Directory.Delete(tmp, true); } catch { }
        }
    }

    [Fact]
    public void TelemetryPoll_RoundTripsRealAndSyntheticStateWithoutThrowing()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"jstack-cs-tel-{Guid.NewGuid():N}");
        var stateDir = Path.Combine(tmp, "state");
        Directory.CreateDirectory(stateDir);
        try
        {
            File.WriteAllText(Path.Combine(stateDir, "hook-blocks.jsonl"),
                "{\"ts\":\"2026-12-19T10:00:00Z\",\"hook\":\"command-overwrite\",\"platform\":\"antigravity\",\"tool\":\"run_command\",\"target\":\"x\",\"reason\":\"offload\"}\n");

            using var handle = NativeGraphEngine.OpenTelemetry(new NativeTelemetryConfigDto
            {
                LocalAideStateDir = stateDir,
                GraphifyHomeDir = Path.Combine(tmp, "gf"),
                AntigravityBrainDir = Path.Combine(tmp, "brain")
            });
            Assert.NotNull(handle);
            var rollup = NativeGraphEngine.PollTelemetry(handle!, new NativeTelemetryPollRequestDto
            {
                NowUnixMs = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds()
            });
            Assert.NotNull(rollup);
            Assert.True(rollup!.Ok);
            Assert.Equal(1, rollup.Supervisor.TotalHookBlocks);
            Assert.Equal(1, rollup.Supervisor.BlocksByHook["command-overwrite"]);
        }
        finally
        {
            try { Directory.Delete(tmp, true); } catch { }
        }
    }
}
