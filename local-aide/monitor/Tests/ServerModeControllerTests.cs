using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class ServerModeControllerTests
{
    private sealed class FakeExecutor : IServerModeExecutor
    {
        public int Calls;
        public ServerModeActionKind LastAction;
        public bool LastHelperInstalled;
        public TimeSpan Delay = TimeSpan.Zero;
        public ServerModeOperationResult NextResult = new() { Ok = true, ExitCode = 0, Summary = "ok", PhaseAfter = "ServerModeSafe" };

        public async Task<ServerModeOperationResult> ExecuteAsync(
            ServerModeActionKind action,
            string? toolkitRoot,
            string stateDir,
            bool helperInstalled,
            CancellationToken ct)
        {
            Interlocked.Increment(ref Calls);
            LastAction = action;
            LastHelperInstalled = helperInstalled;
            if (Delay > TimeSpan.Zero) await Task.Delay(Delay, ct);
            return NextResult;
        }
    }

    [Fact]
    public void ParseStateJson_HandlesValidMissingAndCorruptHonestly()
    {
        Assert.Equal(ServerModePhase.Unknown, ServerModeController.ParseStateJson("").ParsedPhase);
        Assert.Equal(ServerModePhase.Unknown, ServerModeController.ParseStateJson("{not-json").ParsedPhase);

        var valid = ServerModeController.ParseStateJson(@"{
          ""schemaVersion"": 2,
          ""phase"": ""ServerModeDedicatedAI_RebootPending"",
          ""enabled"": true,
          ""activeProfile"": ""DedicatedAI"",
          ""bootTierApplied"": true,
          ""rebootPending"": true,
          ""appliedAtBootUtc"": ""2026-12-18T01:00:00Z"",
          ""machineName"": ""GPU-SERVER"",
          ""helperInstalled"": true
        }", currentBootUtcOverride: DateTime.Parse("2026-12-18T01:00:00Z").ToUniversalTime());

        Assert.Equal(ServerModePhase.ServerModeDedicatedAI_RebootPending, valid.ParsedPhase);
        Assert.True(valid.RebootPending);
        Assert.True(valid.BootTierApplied);
        Assert.True(valid.HelperInstalled);
    }

    [Fact]
    public void ParseStateJson_ReconcilesRebootPendingAfterBootAdvances()
    {
        var json = @"{
          ""phase"": ""ServerModeDedicatedAI_RebootPending"",
          ""enabled"": true,
          ""activeProfile"": ""DedicatedAI"",
          ""bootTierApplied"": true,
          ""rebootPending"": true,
          ""appliedAtBootUtc"": ""2026-12-18T01:00:00Z""
        }";
        var postBoot = ServerModeController.ParseStateJson(json, DateTime.Parse("2026-12-18T02:00:00Z").ToUniversalTime());
        Assert.Equal(ServerModePhase.ServerModeDedicatedAI_Active, postBoot.ParsedPhase);
        Assert.False(postBoot.RebootPending);
    }

    [Fact]
    public void ResolveTaskName_And_TryParseAction_EnforceClosedEnum()
    {
        Assert.Equal("Apply-Safe", ServerModeController.ResolveTaskName(ServerModeActionKind.ApplySafe));
        Assert.Equal("Apply-DedicatedAI", ServerModeController.ResolveTaskName(ServerModeActionKind.ApplyDedicatedAI));
        Assert.Equal("Restore-Live", ServerModeController.ResolveTaskName(ServerModeActionKind.RestoreLive));
        Assert.Equal("Restore-Full", ServerModeController.ResolveTaskName(ServerModeActionKind.RestoreFull));
        Assert.Equal("Reconcile", ServerModeController.ResolveTaskName(ServerModeActionKind.Reconcile));

        Assert.True(ServerModeController.TryParseAction("ApplyDedicatedAI", out var parsed));
        Assert.Equal(ServerModeActionKind.ApplyDedicatedAI, parsed);
        Assert.False(ServerModeController.TryParseAction("rm -rf /", out _));
        Assert.False(ServerModeController.TryParseAction("999", out _));
    }

    [Fact]
    public async Task ExecuteActionAsync_EnforcesSingleFlightGuardAndDispatchesExecutor()
    {
        var tmpDir = Path.Combine(Path.GetTempPath(), $"sm-ctrl-test-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmpDir);
        try
        {
            var fake = new FakeExecutor { Delay = TimeSpan.FromMilliseconds(150) };
            var ctrl = new ServerModeController(fake, toolkitOverride: tmpDir, stateDirOverride: tmpDir);

            var t1 = ctrl.ExecuteActionAsync(ServerModeActionKind.ApplySafe);
            await Task.Delay(25);
            var t2 = await ctrl.ExecuteActionAsync(ServerModeActionKind.RestoreLive);
            var r1 = await t1;

            Assert.True(r1.Ok);
            Assert.Equal(ServerModeActionKind.ApplySafe, fake.LastAction);
            Assert.Equal(1, fake.Calls);
            Assert.False(t2.Ok);
            Assert.Equal(409, t2.ExitCode);
        }
        finally
        {
            Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public void AuthorizeServerModeMutation_RequiresTokenOnNonLoopbackLan()
    {
        var emptyHeaders = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        const string validToken = "0123456789abcdef0123456789abcdef";

        // Loopback always allowed
        var lo = LanStatsServer.AuthorizeServerModeMutation(IPAddress.Loopback, emptyHeaders, validToken);
        Assert.True(lo.Allowed);

        // Non-loopback LAN without token rejected even when token exists
        var lanNoTok = LanStatsServer.AuthorizeServerModeMutation(IPAddress.Parse("192.168.137.2"), emptyHeaders, validToken);
        Assert.False(lanNoTok.Allowed);
        Assert.StartsWith("401", lanNoTok.HttpStatus);

        // Non-loopback LAN when server has no configured token rejected
        var lanUnconfigured = LanStatsServer.AuthorizeServerModeMutation(IPAddress.Parse("192.168.137.2"), emptyHeaders, null);
        Assert.False(lanUnconfigured.Allowed);
        Assert.StartsWith("401", lanUnconfigured.HttpStatus);

        // Non-loopback LAN with matching Bearer token allowed
        var authHeaders = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            ["Authorization"] = $"Bearer {validToken}"
        };
        var lanAuthed = LanStatsServer.AuthorizeServerModeMutation(IPAddress.Parse("192.168.137.2"), authHeaders, validToken);
        Assert.True(lanAuthed.Allowed);

        // External IP always forbidden
        var ext = LanStatsServer.AuthorizeServerModeMutation(IPAddress.Parse("8.8.8.8"), authHeaders, validToken);
        Assert.False(ext.Allowed);
        Assert.StartsWith("403", ext.HttpStatus);
    }

    [Fact]
    public async Task LanStatsServer_HandleServerModeActionBodyAsync_RejectsInvalidAndRunsValid()
    {
        var tmpDir = Path.Combine(Path.GetTempPath(), $"sm-lan-test-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmpDir);
        try
        {
            var store = new TelemetryStore(tmpDir);
            using var srv = new LanStatsServer(store, 0, enableBackgroundServices: false);
            var fake = new FakeExecutor();
            srv.ServerModeController = new ServerModeController(fake, toolkitOverride: tmpDir, stateDirOverride: tmpDir);

            var bad = await srv.HandleServerModeActionBodyAsync("{\"action\":\"InjectCommand\"}", CancellationToken.None);
            Assert.StartsWith("400", bad.HttpStatus);
            Assert.Equal(0, fake.Calls);

            var good = await srv.HandleServerModeActionBodyAsync("{\"action\":\"ApplyDedicatedAI\"}", CancellationToken.None);
            Assert.StartsWith("200", good.HttpStatus);
            Assert.Equal(1, fake.Calls);
            Assert.Equal(ServerModeActionKind.ApplyDedicatedAI, fake.LastAction);
        }
        finally
        {
            Directory.Delete(tmpDir, recursive: true);
        }
    }
}
