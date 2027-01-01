using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class SelfHealAndHardeningTests
{
    private static string CreateTempDir(string prefix)
    {
        string dir = Path.Combine(Path.GetTempPath(), $"{prefix}-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        return dir;
    }

    [Fact]
    public async Task ProcessSelfHealSupervisor_ExponentialBackoffAndCircuitBreaker_BoundsRetriesAndResetsOnRecovery()
    {
        var now = new DateTimeOffset(2026, 12, 31, 12, 0, 0, TimeSpan.Zero);
        bool healthy = false;
        bool healResult = false;
        int healCalls = 0;

        using var sup = new ProcessSelfHealSupervisor(
            unhealthyProbesBeforeHeal: 2,
            maxConsecutiveFailures: 5,
            baseBackoff: TimeSpan.FromSeconds(5),
            maxBackoff: TimeSpan.FromSeconds(60),
            circuitCooldown: TimeSpan.FromMinutes(5),
            utcNowOverride: () => now);

        sup.RegisterTarget(new SelfHealTargetDefinition(
            name: "jstack-router.exe",
            probeHealthyAsync: _ => Task.FromResult(healthy),
            healAsync: _ =>
            {
                healCalls++;
                return Task.FromResult((healResult, healResult ? "restarted" : $"fail #{healCalls}"));
            }));

        // First unhealthy probe transitions to Degraded without restarting immediately
        Assert.False(await sup.CheckAndHealTargetAsync("jstack-router.exe"));
        Assert.Equal(0, healCalls);
        Assert.Equal(SelfHealState.Degraded, sup.GetSnapshot("jstack-router.exe")!.State);

        // Second unhealthy probe triggers Attempt 1 -> fails -> 5s backoff
        Assert.False(await sup.CheckAndHealTargetAsync("jstack-router.exe"));
        Assert.Equal(1, healCalls);
        var snap = sup.GetSnapshot("jstack-router.exe")!;
        Assert.Equal(SelfHealState.Backoff, snap.State);
        Assert.Equal(now.AddSeconds(5), snap.NextAllowedAttemptUtc);

        // Inside 5s backoff -> suppressed (no spin-loop!)
        now = now.AddSeconds(3);
        Assert.False(await sup.CheckAndHealTargetAsync("jstack-router.exe"));
        Assert.Equal(1, healCalls);

        // Past 5s -> Attempt 2 -> fails -> 10s backoff
        now = now.AddSeconds(3);
        Assert.False(await sup.CheckAndHealTargetAsync("jstack-router.exe"));
        Assert.Equal(2, healCalls);
        Assert.Equal(now.AddSeconds(10), sup.GetSnapshot("jstack-router.exe")!.NextAllowedAttemptUtc);

        // Past 10s -> Attempt 3 -> fails -> 20s backoff
        now = now.AddSeconds(11);
        Assert.False(await sup.CheckAndHealTargetAsync("jstack-router.exe"));
        Assert.Equal(3, healCalls);
        Assert.Equal(now.AddSeconds(20), sup.GetSnapshot("jstack-router.exe")!.NextAllowedAttemptUtc);

        // Past 20s -> Attempt 4 -> fails -> 40s backoff
        now = now.AddSeconds(21);
        Assert.False(await sup.CheckAndHealTargetAsync("jstack-router.exe"));
        Assert.Equal(4, healCalls);
        Assert.Equal(now.AddSeconds(40), sup.GetSnapshot("jstack-router.exe")!.NextAllowedAttemptUtc);

        // Verify backoff cap at 60s
        Assert.Equal(TimeSpan.FromSeconds(60), sup.ComputeBackoff(5));
        Assert.Equal(TimeSpan.FromSeconds(60), sup.ComputeBackoff(10));

        // Past 40s -> Attempt 5 -> fails -> Circuit OPEN for 5 minutes
        now = now.AddSeconds(41);
        Assert.False(await sup.CheckAndHealTargetAsync("jstack-router.exe"));
        Assert.Equal(5, healCalls);
        snap = sup.GetSnapshot("jstack-router.exe")!;
        Assert.Equal(SelfHealState.CircuitOpen, snap.State);
        Assert.Equal(now.AddMinutes(5), snap.CircuitOpenUntilUtc);

        // During 5-minute circuit cooldown -> strictly suppressed
        now = now.AddMinutes(4);
        Assert.False(await sup.CheckAndHealTargetAsync("jstack-router.exe"));
        Assert.Equal(5, healCalls);

        // After 5-minute cooldown -> single half-open probe succeeds -> resets to Healthy
        now = now.AddMinutes(2);
        healResult = true;
        Assert.True(await sup.CheckAndHealTargetAsync("jstack-router.exe"));
        Assert.Equal(6, healCalls);
        snap = sup.GetSnapshot("jstack-router.exe")!;
        Assert.Equal(SelfHealState.Healthy, snap.State);
        Assert.Equal(0, snap.ConsecutiveFailures);
        Assert.Equal(1, snap.TotalSuccessfulHeals);
        Assert.Equal("", snap.LastError);
    }

    [Fact]
    public void ProcessSelfHealSupervisor_CreateNonElevatedStartInfo_NeverRequestsUacElevation()
    {
        var psi = ProcessSelfHealSupervisor.CreateNonElevatedStartInfo("oflo-engine.exe", "--port 11436");
        Assert.False(psi.UseShellExecute);
        Assert.True(psi.CreateNoWindow);
        Assert.NotEqual("runas", psi.Verb ?? "", StringComparer.OrdinalIgnoreCase);
    }

    [Fact]
    public async Task ProcessSelfHealSupervisor_IsolatesTargetsAndRespectsShouldSupervise()
    {
        var now = new DateTimeOffset(2026, 12, 31, 13, 0, 0, TimeSpan.Zero);
        bool superviseEngine = false;
        int engineHeals = 0;
        int routerHeals = 0;

        using var sup = new ProcessSelfHealSupervisor(
            unhealthyProbesBeforeHeal: 1,
            maxConsecutiveFailures: 2,
            utcNowOverride: () => now);

        sup.RegisterTarget(new SelfHealTargetDefinition(
            name: "oflo-engine.exe",
            shouldSupervise: () => superviseEngine,
            probeHealthyAsync: _ => Task.FromResult(false),
            healAsync: _ => { engineHeals++; return Task.FromResult((true, "ok")); }));

        sup.RegisterTarget(new SelfHealTargetDefinition(
            name: "jstack-router.exe",
            shouldSupervise: () => true,
            probeHealthyAsync: _ => Task.FromResult(false),
            healAsync: _ => { routerHeals++; return Task.FromResult((true, "ok")); }));

        int healed = await sup.RunTickAsync();
        Assert.Equal(1, healed);
        Assert.Equal(0, engineHeals);
        Assert.Equal(1, routerHeals);

        superviseEngine = true;
        healed = await sup.RunTickAsync();
        Assert.Equal(2, healed);
        Assert.Equal(1, engineHeals);
        Assert.Equal(2, routerHeals);
    }

    [Fact]
    public async Task LanStatsServer_RecognizesOfloEngineModeAndFailsOverOnCrashLoop()
    {
        string dir = CreateTempDir("oflo-engine-mode-watchdog");
        string loraState = Path.Combine(dir, "lora-state");
        Directory.CreateDirectory(loraState);
        try
        {
            var fakeNow = new DateTimeOffset(2026, 12, 31, 14, 0, 0, TimeSpan.Zero);
            string activeMode = "oflo-engine";
            var calls = new List<string>();

            var store = new TelemetryStore(dir);
            using var srv = new LanStatsServer(store, port: 0, enableBackgroundServices: false)
            {
                LoraStateDirOverride = loraState,
                UtcNowOverride = () => fakeNow,
                ProcessAliveCheckOverride = _ => false,
                EngineModeOverride = () => activeMode,
                EngineEnsureRunnerOverride = (args, _) =>
                {
                    calls.Add(args);
                    if (args.Contains("--force-track cpu", StringComparison.Ordinal)) activeMode = "cpu";
                    return Task.FromResult(true);
                }
            };

            // 3 crash-loop failures under "oflo-engine" mode should invoke --ensure, --ensure, then --ensure --force-track cpu
            await srv.RunInferenceWatchdogTickAsync(false);
            await srv.RunInferenceWatchdogTickAsync(false);
            fakeNow = fakeNow.AddSeconds(15);
            await srv.RunInferenceWatchdogTickAsync(false);
            fakeNow = fakeNow.AddSeconds(35);
            await srv.RunInferenceWatchdogTickAsync(false);

            Assert.Equal(new[] { "--ensure", "--ensure", "--ensure --force-track cpu" }, calls);
            Assert.Equal("cpu", activeMode);
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }

    [Fact]
    public void CorruptConfigRecovery_QuarantinesCorruptJsonAndRestoresBackupOrDefault()
    {
        string dir = CreateTempDir("oflo-corrupt-config");
        try
        {
            var cfgStore = new OfloConfigStore(dir);
            var original = OfloConfig.Default with { MachineName = "SERVER-GOOD-01" };
            cfgStore.Save(original, projectCompatFiles: false);

            // Corrupt primary oflo-config.json while .bak is valid -> recovers from .bak & quarantines corrupt primary
            File.WriteAllText(cfgStore.ConfigPath, "{not-valid-json!!!", Encoding.UTF8);
            var recovered = cfgStore.Load();
            Assert.Equal("SERVER-GOOD-01", recovered.MachineName);
            Assert.NotEmpty(Directory.GetFiles(dir, "oflo-config.json.corrupt.*"));

            // Corrupt both primary and .bak -> cleanly falls back to default without throwing
            var settingsStore = new SettingsStore(dir);
            settingsStore.SaveSettings(AppSettings.Default with { ThemePreference = "light" });
            string settingsPath = Path.Combine(dir, "monitor-settings.json");
            File.WriteAllText(settingsPath, "{{{broken", Encoding.UTF8);
            File.WriteAllText(settingsPath + ".bak", "also-broken", Encoding.UTF8);

            var freshSettingsStore = new SettingsStore(dir);
            var fallback = freshSettingsStore.LoadSettings();
            Assert.NotNull(fallback);
            Assert.NotEmpty(Directory.GetFiles(dir, "monitor-settings.json.corrupt.*"));
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }

    [Fact]
    public void AppCrashGuards_ClassifyCatastrophicVsRecoverableAndFormatStructuredSummary()
    {
        string dir = CreateTempDir("oflo-crash-guard");
        string logPath = Path.Combine(dir, "oflo-crash.log");
        try
        {
            Assert.True(App.IsCatastrophicException(new OutOfMemoryException("oom")));
            Assert.True(App.IsCatastrophicException(new AccessViolationException("av")));
            Assert.True(App.IsCatastrophicException(new AggregateException(new InvalidOperationException("x"), new StackOverflowException("so"))));
            Assert.False(App.IsCatastrophicException(new InvalidOperationException("recoverable ui error")));

            // Recoverable UI error in interactive mode -> handled = true, logged cleanly
            bool handled = App.TryHandleDispatcherException(
                new InvalidOperationException("transient layout glitch"),
                isHeadless: false,
                crashLogPath: logPath,
                out string recoveredSummary);
            Assert.True(handled);
            Assert.StartsWith("[RECOVERED] DispatcherUnhandledException: InvalidOperationException:", recoveredSummary);
            Assert.True(File.Exists(logPath));
            Assert.Contains("transient layout glitch", File.ReadAllText(logPath, Encoding.UTF8));

            // Catastrophic error -> handled = false (must terminate)
            bool handledFatal = App.TryHandleDispatcherException(
                new OutOfMemoryException("out of memory"),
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
