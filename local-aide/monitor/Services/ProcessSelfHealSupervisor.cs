using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;

namespace LocalAideMonitor.Services;

public enum SelfHealState
{
    Healthy = 0,
    Degraded = 1,
    Backoff = 2,
    CircuitOpen = 3
}

public sealed record SelfHealTargetSnapshot(
    string TargetName,
    SelfHealState State,
    int ConsecutiveFailures,
    int TotalHealAttempts,
    int TotalSuccessfulHeals,
    DateTimeOffset NextAllowedAttemptUtc,
    DateTimeOffset CircuitOpenUntilUtc,
    string LastError);

public sealed class SelfHealTargetDefinition
{
    public string Name { get; }
    public Func<CancellationToken, Task<bool>> ProbeHealthyAsync { get; }
    public Func<CancellationToken, Task<(bool Ok, string Message)>> HealAsync { get; }
    public Func<bool>? ShouldSupervise { get; }

    public SelfHealTargetDefinition(
        string name,
        Func<CancellationToken, Task<bool>> probeHealthyAsync,
        Func<CancellationToken, Task<(bool Ok, string Message)>> healAsync,
        Func<bool>? shouldSupervise = null)
    {
        if (string.IsNullOrWhiteSpace(name))
            throw new ArgumentException("Target name is required.", nameof(name));
        Name = name.Trim();
        ProbeHealthyAsync = probeHealthyAsync ?? throw new ArgumentNullException(nameof(probeHealthyAsync));
        HealAsync = healAsync ?? throw new ArgumentNullException(nameof(healAsync));
        ShouldSupervise = shouldSupervise;
    }
}

/// <summary>
/// Bounded background self-heal supervisor for local Oflo runtimes
/// (<c>jstack-router.exe</c>, <c>oflo-engine.exe</c>, <c>oflo-node.exe</c>, <c>oflo-rpc.exe</c>).
/// Enforces exponential backoff (5s -> 10s -> 20s -> 40s -> 60s cap), a per-target circuit breaker
/// (opens after 5 consecutive failures for 5 minutes with single half-open probe), and strictly
/// non-elevated execution (never triggers UAC prompts or spin-loops).
/// </summary>
public sealed class ProcessSelfHealSupervisor : IDisposable
{
    public const int DefaultFailureThreshold = 2;
    public const int DefaultMaxConsecutiveFailures = 5;
    public static readonly TimeSpan DefaultBaseBackoff = TimeSpan.FromSeconds(5);
    public static readonly TimeSpan DefaultMaxBackoff = TimeSpan.FromSeconds(60);
    public static readonly TimeSpan DefaultCircuitCooldown = TimeSpan.FromMinutes(5);
    public static readonly TimeSpan DefaultPollInterval = TimeSpan.FromSeconds(15);

    private sealed class TargetRuntime
    {
        public readonly SelfHealTargetDefinition Definition;
        public readonly object Gate = new();
        public SelfHealState State = SelfHealState.Healthy;
        public int ConsecutiveUnhealthyProbes;
        public int ConsecutiveHealFailures;
        public int TotalHealAttempts;
        public int TotalSuccessfulHeals;
        public DateTimeOffset NextAllowedAttemptUtc = DateTimeOffset.MinValue;
        public DateTimeOffset CircuitOpenUntilUtc = DateTimeOffset.MinValue;
        public bool HalfOpenProbeInFlight;
        public string LastError = "";

        public TargetRuntime(SelfHealTargetDefinition def) => Definition = def;
    }

    private readonly ConcurrentDictionary<string, TargetRuntime> _targets = new(StringComparer.OrdinalIgnoreCase);
    private readonly Func<DateTimeOffset> _utcNow;
    private readonly int _unhealthyProbesBeforeHeal;
    private readonly int _maxConsecutiveFailures;
    private readonly TimeSpan _baseBackoff;
    private readonly TimeSpan _maxBackoff;
    private readonly TimeSpan _circuitCooldown;
    private readonly TimeSpan _pollInterval;
    private readonly ThrottledTraceLogger _log = new("ProcessSelfHealSupervisor", minIntervalSeconds: 5);
    private CancellationTokenSource? _cts;
    private Task? _loopTask;
    private int _disposed;

    public ProcessSelfHealSupervisor(
        int unhealthyProbesBeforeHeal = DefaultFailureThreshold,
        int maxConsecutiveFailures = DefaultMaxConsecutiveFailures,
        TimeSpan? baseBackoff = null,
        TimeSpan? maxBackoff = null,
        TimeSpan? circuitCooldown = null,
        TimeSpan? pollInterval = null,
        Func<DateTimeOffset>? utcNowOverride = null)
    {
        _unhealthyProbesBeforeHeal = Math.Max(1, unhealthyProbesBeforeHeal);
        _maxConsecutiveFailures = Math.Max(1, maxConsecutiveFailures);
        _baseBackoff = baseBackoff ?? DefaultBaseBackoff;
        _maxBackoff = maxBackoff ?? DefaultMaxBackoff;
        if (_maxBackoff < _baseBackoff) _maxBackoff = _baseBackoff;
        _circuitCooldown = circuitCooldown ?? DefaultCircuitCooldown;
        _pollInterval = pollInterval ?? DefaultPollInterval;
        _utcNow = utcNowOverride ?? (() => DateTimeOffset.UtcNow);
    }

    public void RegisterTarget(SelfHealTargetDefinition target)
    {
        if (target == null) throw new ArgumentNullException(nameof(target));
        _targets[target.Name] = new TargetRuntime(target);
    }

    public void Start()
    {
        if (Volatile.Read(ref _disposed) != 0 || _cts != null) return;
        _cts = new CancellationTokenSource();
        var ct = _cts.Token;
        _loopTask = Task.Run(async () =>
        {
            try
            {
                await Task.Delay(TimeSpan.FromSeconds(10), ct).ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                return;
            }

            while (!ct.IsCancellationRequested)
            {
                try
                {
                    await RunTickAsync(ct).ConfigureAwait(false);
                }
                catch (OperationCanceledException) when (ct.IsCancellationRequested)
                {
                    break;
                }
                catch (Exception ex)
                {
                    _log.Log("RunTickAsync", ex);
                }

                try
                {
                    await Task.Delay(_pollInterval, ct).ConfigureAwait(false);
                }
                catch (OperationCanceledException)
                {
                    break;
                }
            }
        }, ct);
    }

    public async Task<int> RunTickAsync(CancellationToken ct = default)
    {
        if (Volatile.Read(ref _disposed) != 0 || ct.IsCancellationRequested)
            return 0;

        int healedCount = 0;
        foreach (var runtime in _targets.Values.ToArray())
        {
            if (ct.IsCancellationRequested) break;
            if (await CheckAndHealTargetAsync(runtime, ct).ConfigureAwait(false))
                healedCount++;
        }
        return healedCount;
    }

    public Task<bool> CheckAndHealTargetAsync(string targetName, CancellationToken ct = default)
    {
        if (!_targets.TryGetValue(targetName, out var runtime))
            return Task.FromResult(false);
        return CheckAndHealTargetAsync(runtime, ct);
    }

    private async Task<bool> CheckAndHealTargetAsync(TargetRuntime runtime, CancellationToken ct)
    {
        if (Volatile.Read(ref _disposed) != 0 || ct.IsCancellationRequested)
            return false;

        if (runtime.Definition.ShouldSupervise != null)
        {
            bool active;
            try { active = runtime.Definition.ShouldSupervise(); }
            catch (Exception ex)
            {
                _log.Log($"ShouldSupervise({runtime.Definition.Name})", ex);
                return false;
            }
            if (!active)
            {
                ResetTargetHealthy(runtime);
                return false;
            }
        }

        bool healthy;
        try
        {
            healthy = await runtime.Definition.ProbeHealthyAsync(ct).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            return false;
        }
        catch (Exception ex)
        {
            _log.Log($"Probe({runtime.Definition.Name})", ex);
            healthy = false;
        }

        if (healthy)
        {
            ResetTargetHealthy(runtime);
            return false;
        }

        var now = _utcNow();
        bool isHalfOpen = false;
        lock (runtime.Gate)
        {
            if (runtime.State == SelfHealState.CircuitOpen)
            {
                if (now < runtime.CircuitOpenUntilUtc || runtime.HalfOpenProbeInFlight)
                    return false;

                runtime.HalfOpenProbeInFlight = true;
                isHalfOpen = true;
            }
            else
            {
                runtime.ConsecutiveUnhealthyProbes++;
                if (runtime.ConsecutiveUnhealthyProbes < _unhealthyProbesBeforeHeal)
                {
                    runtime.State = SelfHealState.Degraded;
                    return false;
                }

                if (now < runtime.NextAllowedAttemptUtc)
                {
                    runtime.State = SelfHealState.Backoff;
                    return false;
                }
            }

            runtime.TotalHealAttempts++;
        }

        bool healOk = false;
        string healMessage = "";
        try
        {
            var result = await runtime.Definition.HealAsync(ct).ConfigureAwait(false);
            healOk = result.Ok;
            healMessage = result.Message ?? "";
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            lock (runtime.Gate)
            {
                runtime.HalfOpenProbeInFlight = false;
            }
            return false;
        }
        catch (Exception ex)
        {
            healOk = false;
            healMessage = ex.Message;
            _log.Log($"Heal({runtime.Definition.Name})", ex);
        }

        var doneNow = _utcNow();
        lock (runtime.Gate)
        {
            runtime.HalfOpenProbeInFlight = false;

            if (healOk)
            {
                runtime.State = SelfHealState.Healthy;
                runtime.ConsecutiveUnhealthyProbes = 0;
                runtime.ConsecutiveHealFailures = 0;
                runtime.TotalSuccessfulHeals++;
                runtime.NextAllowedAttemptUtc = DateTimeOffset.MinValue;
                runtime.CircuitOpenUntilUtc = DateTimeOffset.MinValue;
                runtime.LastError = "";
                return true;
            }

            runtime.ConsecutiveHealFailures = isHalfOpen
                ? _maxConsecutiveFailures
                : runtime.ConsecutiveHealFailures + 1;
            runtime.LastError = string.IsNullOrWhiteSpace(healMessage)
                ? $"Self-heal failed for {runtime.Definition.Name}."
                : healMessage;

            if (runtime.ConsecutiveHealFailures >= _maxConsecutiveFailures)
            {
                runtime.State = SelfHealState.CircuitOpen;
                runtime.CircuitOpenUntilUtc = doneNow + _circuitCooldown;
                runtime.NextAllowedAttemptUtc = runtime.CircuitOpenUntilUtc;
                Trace.WriteLine(
                    $"[ProcessSelfHealSupervisor] Circuit OPEN for {runtime.Definition.Name} until {runtime.CircuitOpenUntilUtc:HH:mm:ss}Z: {runtime.LastError}");
            }
            else
            {
                TimeSpan backoff = ComputeBackoff(runtime.ConsecutiveHealFailures);
                runtime.State = SelfHealState.Backoff;
                runtime.NextAllowedAttemptUtc = doneNow + backoff;
                Trace.WriteLine(
                    $"[ProcessSelfHealSupervisor] Heal failed for {runtime.Definition.Name} (attempt {runtime.ConsecutiveHealFailures}/{_maxConsecutiveFailures}); backing off {backoff.TotalSeconds:0}s: {runtime.LastError}");
            }
        }

        return false;
    }

    public TimeSpan ComputeBackoff(int consecutiveFailures)
    {
        int shift = Math.Clamp(consecutiveFailures - 1, 0, 10);
        double seconds = _baseBackoff.TotalSeconds * (1 << shift);
        return TimeSpan.FromSeconds(Math.Min(seconds, _maxBackoff.TotalSeconds));
    }

    public SelfHealTargetSnapshot? GetSnapshot(string targetName)
    {
        if (!_targets.TryGetValue(targetName, out var runtime))
            return null;
        return ToSnapshot(runtime);
    }

    public IReadOnlyList<SelfHealTargetSnapshot> GetAllSnapshots()
        => _targets.Values.Select(ToSnapshot).ToList();

    public void ResetCircuit(string targetName)
    {
        if (_targets.TryGetValue(targetName, out var runtime))
            ResetTargetHealthy(runtime);
    }

    private static void ResetTargetHealthy(TargetRuntime runtime)
    {
        lock (runtime.Gate)
        {
            runtime.State = SelfHealState.Healthy;
            runtime.ConsecutiveUnhealthyProbes = 0;
            runtime.ConsecutiveHealFailures = 0;
            runtime.NextAllowedAttemptUtc = DateTimeOffset.MinValue;
            runtime.CircuitOpenUntilUtc = DateTimeOffset.MinValue;
            runtime.HalfOpenProbeInFlight = false;
            runtime.LastError = "";
        }
    }

    private static SelfHealTargetSnapshot ToSnapshot(TargetRuntime runtime)
    {
        lock (runtime.Gate)
        {
            return new SelfHealTargetSnapshot(
                runtime.Definition.Name,
                runtime.State,
                runtime.ConsecutiveHealFailures,
                runtime.TotalHealAttempts,
                runtime.TotalSuccessfulHeals,
                runtime.NextAllowedAttemptUtc,
                runtime.CircuitOpenUntilUtc,
                runtime.LastError);
        }
    }

    /// <summary>
    /// Creates a strictly non-elevated <see cref="ProcessStartInfo"/> so background self-healing
    /// can never trigger a Windows UAC elevation prompt.
    /// </summary>
    public static ProcessStartInfo CreateNonElevatedStartInfo(string fileName, string? arguments = null, string? workingDirectory = null)
    {
        return new ProcessStartInfo
        {
            FileName = fileName,
            Arguments = arguments ?? string.Empty,
            WorkingDirectory = string.IsNullOrWhiteSpace(workingDirectory) ? AppContext.BaseDirectory : workingDirectory,
            UseShellExecute = false,
            CreateNoWindow = true,
            WindowStyle = ProcessWindowStyle.Hidden
        };
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        try { _cts?.Cancel(); } catch { }
        try { _cts?.Dispose(); } catch { }
        _cts = null;
    }
}
