using System.IO;
using System.Text;
using System.Text.Json;
using OfloNode.Services;
using Xunit;

namespace OfloNode.Tests;

public sealed class NodeSelfHealAndHardeningTests
{
    private static string CreateTempDir(string prefix)
    {
        string dir = Path.Combine(Path.GetTempPath(), $"{prefix}-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        return dir;
    }

    [Fact]
    public async Task NodeSelfHealSupervisor_ExponentialBackoffAndCircuitBreaker_HealsOfloNodeAndOfloRpcCleanly()
    {
        var now = new DateTimeOffset(2026, 12, 31, 15, 0, 0, TimeSpan.Zero);
        bool nodeHealthy = false;
        bool nodeHealOk = false;
        int nodeHealCalls = 0;

        bool rpcExpected = true;
        int rpcHealCalls = 0;

        using var sup = new NodeSelfHealSupervisor(
            unhealthyProbesBeforeHeal: 2,
            maxConsecutiveFailures: 5,
            baseBackoff: TimeSpan.FromSeconds(5),
            maxBackoff: TimeSpan.FromSeconds(60),
            circuitCooldown: TimeSpan.FromMinutes(5),
            utcNowOverride: () => now);

        sup.RegisterTarget(new NodeSelfHealTarget(
            name: "oflo-node.exe",
            probeHealthyAsync: _ => Task.FromResult(nodeHealthy),
            healAsync: _ =>
            {
                nodeHealCalls++;
                return Task.FromResult((nodeHealOk, nodeHealOk ? "oflo-node restarted" : $"err #{nodeHealCalls}"));
            }));

        sup.RegisterTarget(new NodeSelfHealTarget(
            name: "oflo-rpc.exe",
            shouldSupervise: () => rpcExpected,
            probeHealthyAsync: _ => Task.FromResult(false),
            healAsync: _ =>
            {
                rpcHealCalls++;
                return Task.FromResult((true, "oflo-rpc restarted"));
            }));

        // Probe 1: Degraded (no restart yet)
        Assert.False(await sup.CheckAndHealTargetAsync("oflo-node.exe"));
        Assert.Equal(0, nodeHealCalls);
        Assert.Equal(NodeSelfHealState.Degraded, sup.GetSnapshot("oflo-node.exe")!.State);

        // Probe 2: Attempt 1 fails -> 5s backoff
        Assert.False(await sup.CheckAndHealTargetAsync("oflo-node.exe"));
        Assert.Equal(1, nodeHealCalls);
        Assert.Equal(now.AddSeconds(5), sup.GetSnapshot("oflo-node.exe")!.NextAllowedAttemptUtc);
        Assert.Contains("SELF-HEAL RETRYING (oflo-node.exe)", sup.FormatActiveAlertBanner());

        // Inside backoff -> suppressed
        now = now.AddSeconds(3);
        Assert.False(await sup.CheckAndHealTargetAsync("oflo-node.exe"));
        Assert.Equal(1, nodeHealCalls);

        // Drive attempts 2..5 through exponential backoff until circuit opens
        now = now.AddSeconds(3); // Attempt 2 -> 10s
        Assert.False(await sup.CheckAndHealTargetAsync("oflo-node.exe"));
        now = now.AddSeconds(11); // Attempt 3 -> 20s
        Assert.False(await sup.CheckAndHealTargetAsync("oflo-node.exe"));
        now = now.AddSeconds(21); // Attempt 4 -> 40s
        Assert.False(await sup.CheckAndHealTargetAsync("oflo-node.exe"));
        now = now.AddSeconds(41); // Attempt 5 -> CircuitOpen (5m)
        Assert.False(await sup.CheckAndHealTargetAsync("oflo-node.exe"));

        Assert.Equal(5, nodeHealCalls);
        var snap = sup.GetSnapshot("oflo-node.exe")!;
        Assert.Equal(NodeSelfHealState.CircuitOpen, snap.State);
        Assert.Contains("SELF-HEAL PAUSED (oflo-node.exe)", sup.FormatActiveAlertBanner());

        // Suppressed during 5-minute cooldown
        now = now.AddMinutes(3);
        Assert.False(await sup.CheckAndHealTargetAsync("oflo-node.exe"));
        Assert.Equal(5, nodeHealCalls);

        // Half-open probe after cooldown succeeds -> resets cleanly
        now = now.AddMinutes(3);
        nodeHealOk = true;
        Assert.True(await sup.CheckAndHealTargetAsync("oflo-node.exe"));
        Assert.Equal(6, nodeHealCalls);
        Assert.Equal(NodeSelfHealState.Healthy, sup.GetSnapshot("oflo-node.exe")!.State);
        Assert.Equal(string.Empty, sup.FormatActiveAlertBanner());

        // Verify oflo-rpc.exe target heals after 2 probes
        Assert.False(await sup.CheckAndHealTargetAsync("oflo-rpc.exe"));
        Assert.True(await sup.CheckAndHealTargetAsync("oflo-rpc.exe"));
        Assert.Equal(1, rpcHealCalls);

        // Verify backoff cap
        Assert.Equal(TimeSpan.FromSeconds(60), sup.ComputeBackoff(5));
        Assert.Equal(TimeSpan.FromSeconds(60), sup.ComputeBackoff(8));
    }

    [Fact]
    public void NodeSelfHealSupervisor_CreateNonElevatedStartInfo_NeverRequestsUacElevation()
    {
        var psi = NodeSelfHealSupervisor.CreateNonElevatedStartInfo("oflo-node.exe", "--headless");
        Assert.False(psi.UseShellExecute);
        Assert.True(psi.CreateNoWindow);
        Assert.NotEqual("runas", psi.Verb ?? "", StringComparer.OrdinalIgnoreCase);
    }

    [Fact]
    public void NodeJsonFileRecovery_QuarantinesCorruptJson_RecoversFromBackup_AndCapsQuarantineFiles()
    {
        string dir = CreateTempDir("oflonode-json-recovery");
        string statePath = Path.Combine(dir, "node-state.json");
        var opts = new JsonSerializerOptions { WriteIndented = true, PropertyNameCaseInsensitive = true };
        try
        {
            var good = new NodeAutoUpdateState(InstalledVersion: "8.1.1", InstalledSha256: "abc123", LastStatus: "ok");
            NodeJsonFileRecovery.SaveWithBackup(statePath, good, opts);

            // Corrupt primary while .bak is valid -> recovers from .bak and quarantines corrupt primary
            File.WriteAllText(statePath, "{corrupt json!!!", Encoding.UTF8);
            var recovered = NodeJsonFileRecovery.LoadWithRecovery(
                statePath,
                () => new NodeAutoUpdateState(),
                opts,
                out bool fromBackup,
                out bool quarantined);

            Assert.True(fromBackup);
            Assert.True(quarantined);
            Assert.Equal("8.1.1", recovered.InstalledVersion);
            Assert.Equal("abc123", recovered.InstalledSha256);
            Assert.Single(Directory.GetFiles(dir, "node-state.json.corrupt.*"));

            // Repeated corruptions cap quarantine files at MaxQuarantineFiles (3)
            for (int i = 0; i < 5; i++)
            {
                File.WriteAllText(statePath, $"broken-{i}", Encoding.UTF8);
                NodeJsonFileRecovery.QuarantineCorruptFile(statePath);
            }
            Assert.True(Directory.GetFiles(dir, "node-state.json.corrupt.*").Length <= NodeJsonFileRecovery.MaxQuarantineFiles);

            // Corrupt both primary and .bak -> cleanly returns default
            File.WriteAllText(statePath, "bad-primary", Encoding.UTF8);
            File.WriteAllText(statePath + ".bak", "bad-backup", Encoding.UTF8);
            var fallback = NodeJsonFileRecovery.LoadWithRecovery(
                statePath,
                () => new NodeAutoUpdateState(InstalledVersion: "default"),
                opts,
                out bool fromBak2,
                out bool q2);
            Assert.False(fromBak2);
            Assert.True(q2);
            Assert.Equal("default", fallback.InstalledVersion);
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }

    [Fact]
    public void NodeAutoUpdateService_LoadState_RecoversFromCorruptStateFileCleanly()
    {
        string dir = CreateTempDir("oflonode-autoupdate-corrupt");
        try
        {
            using var svc = new NodeAutoUpdateService(stateDirOverride: dir);
            svc.SaveState(new NodeAutoUpdateState(InstalledVersion: "8.1.1", InstalledSha256: "deadbeef"));

            File.WriteAllText(svc.StatePath, "<<<corrupt>>>", Encoding.UTF8);
            var recovered = svc.LoadState();
            Assert.Equal("8.1.1", recovered.InstalledVersion);
            Assert.Equal("deadbeef", recovered.InstalledSha256);
            Assert.NotEmpty(Directory.GetFiles(dir, "autoupdate-node-state.json.corrupt.*"));
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }

    [Fact]
    public void NodeCrashGuard_ClassifiesCatastrophicVsRecoverable_WritesLog_AndFormatsSummary()
    {
        string dir = CreateTempDir("oflonode-crash-guard");
        string logPath = Path.Combine(dir, "oflo-node-crash.log");
        try
        {
            Assert.True(NodeCrashGuard.IsCatastrophicException(new OutOfMemoryException("oom")));
            Assert.True(NodeCrashGuard.IsCatastrophicException(new StackOverflowException("so")));
            Assert.True(NodeCrashGuard.IsCatastrophicException(new AccessViolationException("av")));
            Assert.False(NodeCrashGuard.IsCatastrophicException(new InvalidOperationException("ui hiccup")));

            bool handled = NodeCrashGuard.TryHandleDispatcherException(
                new InvalidOperationException("recoverable node ui error"),
                isHeadless: false,
                crashLogPath: logPath,
                out string summary);

            Assert.True(handled);
            Assert.StartsWith("[RECOVERED] DispatcherUnhandledException: InvalidOperationException:", summary);
            Assert.True(File.Exists(logPath));
            string logText = File.ReadAllText(logPath, Encoding.UTF8);
            Assert.Contains("recoverable node ui error", logText);
            Assert.Contains("terminating: False", logText);

            bool handledFatal = NodeCrashGuard.TryHandleDispatcherException(
                new OutOfMemoryException("fatal oom"),
                isHeadless: false,
                crashLogPath: logPath,
                out string fatalSummary);

            Assert.False(handledFatal);
            Assert.StartsWith("[FATAL] DispatcherUnhandledException: OutOfMemoryException:", fatalSummary);
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }
}
