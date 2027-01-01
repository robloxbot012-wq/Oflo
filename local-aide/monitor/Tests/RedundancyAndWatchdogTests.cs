using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class RedundancyAndWatchdogTests
{
    private static string CreateTempDir(string prefix)
    {
        var dir = Path.Combine(Path.GetTempPath(), $"{prefix}-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        return dir;
    }

    [Fact]
    public async Task ReapStaleTrainingLockIfDead_ReapsAfterGracePeriod_PatchesStatus_AndInvokesRecovery()
    {
        var dir = CreateTempDir("oflo-stale-reap");
        var loraState = Path.Combine(dir, "lora-state");
        Directory.CreateDirectory(loraState);
        try
        {
            var fakeNow = new DateTimeOffset(2026, 12, 22, 10, 0, 0, TimeSpan.Zero);
            var recoveryCalls = new List<string>();
            var runLockPath = Path.Combine(loraState, "run-lock.json");
            var statusPath = Path.Combine(loraState, "training-status.json");

            File.WriteAllText(
                runLockPath,
                "{\"pid\":999991,\"startedUtc\":\"2026-12-22T09:50:00Z\"}",
                new UTF8Encoding(false));
            File.WriteAllText(
                statusPath,
                "{\"state\":\"running\",\"stage\":\"train_lora\",\"pid\":999991,\"round\":4}",
                new UTF8Encoding(false));

            var store = new TelemetryStore(dir);
            using var srv = new LanStatsServer(store, port: 0, enableBackgroundServices: false)
            {
                LoraStateDirOverride = loraState,
                UtcNowOverride = () => fakeNow,
                ProcessAliveCheckOverride = _ => false,
                EngineModeOverride = () => "llama-server",
                EngineEnsureRunnerOverride = (args, _) =>
                {
                    recoveryCalls.Add(args);
                    return Task.FromResult(true);
                }
            };

            // First observation starts the 15s grace timer — must NOT reap yet
            Assert.False(srv.ReapStaleTrainingLockIfDead());
            Assert.True(File.Exists(runLockPath));
            Assert.Empty(recoveryCalls);

            // At +15s (not strictly > 15s) — still within grace period
            fakeNow = fakeNow.AddSeconds(15);
            Assert.False(srv.ReapStaleTrainingLockIfDead());
            Assert.True(File.Exists(runLockPath));
            Assert.Empty(recoveryCalls);

            // At +16s (> 15s grace) — automatically reaps stale lock, patches status, kicks inference recovery
            fakeNow = fakeNow.AddSeconds(1);
            Assert.True(srv.ReapStaleTrainingLockIfDead());
            if (srv.LastAutoRecoveryTask != null)
            {
                await srv.LastAutoRecoveryTask;
            }

            Assert.False(File.Exists(runLockPath));
            Assert.Equal(new[] { "--ensure" }, recoveryCalls);

            using var doc = JsonDocument.Parse(File.ReadAllText(statusPath, Encoding.UTF8));
            Assert.Equal("failed", doc.RootElement.GetProperty("state").GetString());
            Assert.Equal("recovered_stale_lock", doc.RootElement.GetProperty("stage").GetString());
            Assert.Equal(0, doc.RootElement.GetProperty("pid").GetInt32());
            Assert.Equal(4, doc.RootElement.GetProperty("round").GetInt32());

            var lockState = srv.EvaluateTrainingLockState();
            Assert.False(lockState.ActiveLocked);
            Assert.False(lockState.PidAlive);
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }

    [Fact]
    public void ReapStaleTrainingLockIfDead_NeverReapsLivePid()
    {
        var dir = CreateTempDir("oflo-live-lock");
        var loraState = Path.Combine(dir, "lora-state");
        Directory.CreateDirectory(loraState);
        try
        {
            var fakeNow = new DateTimeOffset(2026, 12, 22, 10, 0, 0, TimeSpan.Zero);
            var recoveryCalls = new List<string>();
            var runLockPath = Path.Combine(loraState, "run-lock.json");
            var statusPath = Path.Combine(loraState, "training-status.json");

            File.WriteAllText(runLockPath, "{\"pid\":42424}", new UTF8Encoding(false));
            File.WriteAllText(statusPath, "{\"state\":\"running\",\"stage\":\"train_lora\",\"pid\":42424}", new UTF8Encoding(false));

            var store = new TelemetryStore(dir);
            using var srv = new LanStatsServer(store, port: 0, enableBackgroundServices: false)
            {
                LoraStateDirOverride = loraState,
                UtcNowOverride = () => fakeNow,
                ProcessAliveCheckOverride = pid => pid == 42424,
                EngineModeOverride = () => "llama-server",
                EngineEnsureRunnerOverride = (args, _) =>
                {
                    recoveryCalls.Add(args);
                    return Task.FromResult(true);
                }
            };

            Assert.False(srv.ReapStaleTrainingLockIfDead());
            fakeNow = fakeNow.AddSeconds(20);
            Assert.False(srv.ReapStaleTrainingLockIfDead());
            fakeNow = fakeNow.AddMinutes(10);
            Assert.False(srv.ReapStaleTrainingLockIfDead());

            Assert.True(File.Exists(runLockPath));
            using var doc = JsonDocument.Parse(File.ReadAllText(statusPath, Encoding.UTF8));
            Assert.Equal("running", doc.RootElement.GetProperty("state").GetString());
            Assert.Empty(recoveryCalls);
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }

    [Fact]
    public async Task SelfHealingInferenceWatchdog_ResetsOnHealthy_BacksOff_AndFailsOverToOllamaOnCrashLoop()
    {
        var dir = CreateTempDir("oflo-watchdog-failover");
        var loraState = Path.Combine(dir, "lora-state");
        Directory.CreateDirectory(loraState);
        try
        {
            var fakeNow = new DateTimeOffset(2026, 12, 22, 12, 0, 0, TimeSpan.Zero);
            string activeEngineMode = "llama-server";
            var calls = new List<string>();

            var store = new TelemetryStore(dir);
            using var srv = new LanStatsServer(store, port: 0, enableBackgroundServices: false)
            {
                LoraStateDirOverride = loraState,
                UtcNowOverride = () => fakeNow,
                ProcessAliveCheckOverride = _ => false,
                EngineModeOverride = () => activeEngineMode,
                EngineEnsureRunnerOverride = (args, _) =>
                {
                    calls.Add(args);
                    if (args == "--engine ollama")
                    {
                        activeEngineMode = "ollama";
                    }
                    return Task.FromResult(true);
                }
            };

            // Single transient failure -> does not recover yet
            Assert.False(await srv.RunInferenceWatchdogTickAsync(probeHealthy: false));
            Assert.Equal(1, srv.ConsecutiveInferenceFailures);
            Assert.Empty(calls);

            // Healthy probe strictly resets consecutive failure counter to 0
            Assert.False(await srv.RunInferenceWatchdogTickAsync(probeHealthy: true));
            Assert.Equal(0, srv.ConsecutiveInferenceFailures);
            Assert.Empty(calls);

            // 2 consecutive failures -> Attempt 1 invokes "--ensure" and starts 10s backoff
            Assert.False(await srv.RunInferenceWatchdogTickAsync(probeHealthy: false));
            Assert.Equal(1, srv.ConsecutiveInferenceFailures);
            Assert.True(await srv.RunInferenceWatchdogTickAsync(probeHealthy: false));
            Assert.Equal(new[] { "--ensure" }, calls);

            // Within 10s backoff (+5s) -> suppressed
            fakeNow = fakeNow.AddSeconds(5);
            Assert.False(await srv.RunInferenceWatchdogTickAsync(probeHealthy: false));
            Assert.Single(calls);

            // Past 10s backoff (+6s = +11s total) -> Attempt 2 invokes "--ensure" and starts 30s backoff
            fakeNow = fakeNow.AddSeconds(6);
            Assert.True(await srv.RunInferenceWatchdogTickAsync(probeHealthy: false));
            Assert.Equal(new[] { "--ensure", "--ensure" }, calls);

            // Within 30s backoff (+20s) -> suppressed
            fakeNow = fakeNow.AddSeconds(20);
            Assert.False(await srv.RunInferenceWatchdogTickAsync(probeHealthy: false));
            Assert.Equal(2, calls.Count);

            // Past 30s backoff (+11s = +31s total) -> 3rd failure within 10 minutes -> automatic escalation to "--ensure --force-track cpu"!
            fakeNow = fakeNow.AddSeconds(11);
            Assert.True(await srv.RunInferenceWatchdogTickAsync(probeHealthy: false));
            Assert.Equal(new[] { "--ensure", "--ensure", "--ensure --force-track cpu" }, calls);
            Assert.Equal(0, srv.ConsecutiveInferenceFailures);
            Assert.Equal(0, srv.RecentLlamaFailureCount);
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }

    [Fact]
    public async Task SelfHealingInferenceWatchdog_IntermittentCrashLoopWithin10Min_FailsOverToOllama_AndRespectsClientRole()
    {
        var dir = CreateTempDir("oflo-watchdog-intermittent");
        var loraState = Path.Combine(dir, "lora-state");
        var clientState = Path.Combine(dir, "client-state");
        Directory.CreateDirectory(loraState);
        Directory.CreateDirectory(clientState);
        try
        {
            var fakeNow = new DateTimeOffset(2026, 12, 22, 13, 0, 0, TimeSpan.Zero);
            var calls = new List<string>();

            var store = new TelemetryStore(dir);
            using var srv = new LanStatsServer(store, port: 0, enableBackgroundServices: false)
            {
                LoraStateDirOverride = loraState,
                UtcNowOverride = () => fakeNow,
                ProcessAliveCheckOverride = _ => false,
                EngineModeOverride = () => "llama-server",
                EngineEnsureRunnerOverride = (args, _) =>
                {
                    calls.Add(args);
                    return Task.FromResult(true);
                }
            };

            // Crash 1 at t=0m -> --ensure, then recovers healthy
            await srv.RunInferenceWatchdogTickAsync(false);
            await srv.RunInferenceWatchdogTickAsync(false);
            await srv.RunInferenceWatchdogTickAsync(true);
            Assert.Equal(0, srv.ConsecutiveInferenceFailures);

            // Crash 2 at t=3m -> --ensure, then recovers healthy
            fakeNow = fakeNow.AddMinutes(3);
            await srv.RunInferenceWatchdogTickAsync(false);
            await srv.RunInferenceWatchdogTickAsync(false);
            await srv.RunInferenceWatchdogTickAsync(true);
            Assert.Equal(0, srv.ConsecutiveInferenceFailures);

            // Crash 3 at t=6m (3 crashes within 10 minutes!) -> escalates to --ensure --force-track cpu
            fakeNow = fakeNow.AddMinutes(3);
            await srv.RunInferenceWatchdogTickAsync(false);
            await srv.RunInferenceWatchdogTickAsync(false);

            Assert.Equal(new[] { "--ensure", "--ensure", "--ensure --force-track cpu" }, calls);

            // Rolling 10-minute window ages out old failures: 2 failures > 10m apart stay on --ensure
            var agingCalls = new List<string>();
            using var agingSrv = new LanStatsServer(store, port: 0, enableBackgroundServices: false)
            {
                LoraStateDirOverride = loraState,
                UtcNowOverride = () => fakeNow,
                ProcessAliveCheckOverride = _ => false,
                EngineModeOverride = () => "llama-server",
                EngineEnsureRunnerOverride = (args, _) =>
                {
                    agingCalls.Add(args);
                    return Task.FromResult(true);
                }
            };
            await agingSrv.RunInferenceWatchdogTickAsync(false);
            await agingSrv.RunInferenceWatchdogTickAsync(false);
            await agingSrv.RunInferenceWatchdogTickAsync(true);
            fakeNow = fakeNow.AddMinutes(2);
            await agingSrv.RunInferenceWatchdogTickAsync(false);
            await agingSrv.RunInferenceWatchdogTickAsync(false);
            await agingSrv.RunInferenceWatchdogTickAsync(true);
            // Advance 9 more minutes (11m since crash 1, 9m since crash 2) -> crash 1 expires, count is 2 -> still --ensure!
            fakeNow = fakeNow.AddMinutes(9);
            await agingSrv.RunInferenceWatchdogTickAsync(false);
            await agingSrv.RunInferenceWatchdogTickAsync(false);
            Assert.Equal(new[] { "--ensure", "--ensure", "--ensure" }, agingCalls);

            // Client role PC must never trigger local engine recovery
            var clientCfgStore = new OfloConfigStore(clientState);
            clientCfgStore.Save(OfloConfig.Default with { Role = OfloRole.Client }, projectCompatFiles: false);
            var clientCalls = new List<string>();
            using var clientSrv = new LanStatsServer(store, port: 0, enableBackgroundServices: false, ofloConfigStore: clientCfgStore)
            {
                LoraStateDirOverride = loraState,
                UtcNowOverride = () => fakeNow,
                ProcessAliveCheckOverride = _ => false,
                EngineModeOverride = () => "llama-server",
                EngineEnsureRunnerOverride = (args, _) =>
                {
                    clientCalls.Add(args);
                    return Task.FromResult(true);
                }
            };

            await clientSrv.RunInferenceWatchdogTickAsync(false);
            await clientSrv.RunInferenceWatchdogTickAsync(false);
            Assert.Empty(clientCalls);
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }

    [Fact]
    public async Task MoveFileAtomicWithRetry_SucceedsAfterTransientFileContention()
    {
        var dir = CreateTempDir("oflo-atomic-move");
        try
        {
            var destPath = Path.Combine(dir, "state.json");
            var tmpPath = Path.Combine(dir, "state.json.tmp");
            File.WriteAllText(destPath, "{\"v\":1}", new UTF8Encoding(false));
            File.WriteAllText(tmpPath, "{\"v\":2}", new UTF8Encoding(false));

            using var started = new ManualResetEventSlim(false);
            using var lockStream = new FileStream(destPath, FileMode.Open, FileAccess.ReadWrite, FileShare.None);

            var releaser = Task.Run(async () =>
            {
                try
                {
                    started.Wait(TimeSpan.FromSeconds(2));
                    await Task.Delay(75);
                }
                finally
                {
                    lockStream.Dispose();
                }
            });

            started.Set();
            try
            {
                LanStatsServer.MoveFileAtomicWithRetry(tmpPath, destPath, maxAttempts: 6);
                await releaser;
            }
            finally
            {
                lockStream.Dispose();
            }

            Assert.False(File.Exists(tmpPath));
            Assert.Equal("{\"v\":2}", File.ReadAllText(destPath, Encoding.UTF8));
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }
}
