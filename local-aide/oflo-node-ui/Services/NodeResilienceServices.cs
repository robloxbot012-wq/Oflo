using System.Collections.Concurrent;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Text.Json;

namespace OfloNode.Services;

public enum NodeSelfHealState
{
    Healthy = 0,
    Degraded = 1,
    Backoff = 2,
    CircuitOpen = 3
}

public sealed record NodeSelfHealTargetSnapshot(
    string TargetName,
    NodeSelfHealState State,
    int ConsecutiveFailures,
    int TotalHealAttempts,
    int TotalSuccessfulHeals,
    DateTimeOffset NextAllowedAttemptUtc,
    DateTimeOffset CircuitOpenUntilUtc,
    string LastError);

public sealed class NodeSelfHealTarget
{
    public string Name { get; }
    public Func<CancellationToken, Task<bool>> ProbeHealthyAsync { get; }
    public Func<CancellationToken, Task<(bool Ok, string Message)>> HealAsync { get; }
    public Func<bool>? ShouldSupervise { get; }

    public NodeSelfHealTarget(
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
/// Bounded background self-heal supervisor for OfloNode runtimes (<c>oflo-node.exe</c> and <c>oflo-rpc.exe</c>).
/// Enforces exponential backoff (5s -> 10s -> 20s -> 40s -> 60s cap) and a per-target circuit breaker
/// (opens after 5 consecutive failures for 5 minutes with single half-open probe) with strictly non-elevated
/// process launches so it never spin-loops or spams UAC.
/// </summary>
public sealed class NodeSelfHealSupervisor : IDisposable
{
    public const int DefaultUnhealthyProbesBeforeHeal = 2;
    public const int DefaultMaxConsecutiveFailures = 5;
    public static readonly TimeSpan DefaultBaseBackoff = TimeSpan.FromSeconds(5);
    public static readonly TimeSpan DefaultMaxBackoff = TimeSpan.FromSeconds(60);
    public static readonly TimeSpan DefaultCircuitCooldown = TimeSpan.FromMinutes(5);
    public static readonly TimeSpan DefaultPollInterval = TimeSpan.FromSeconds(10);

    private sealed class TargetRuntime
    {
        public readonly NodeSelfHealTarget Definition;
        public readonly object Gate = new();
        public NodeSelfHealState State = NodeSelfHealState.Healthy;
        public int ConsecutiveUnhealthyProbes;
        public int ConsecutiveHealFailures;
        public int TotalHealAttempts;
        public int TotalSuccessfulHeals;
        public DateTimeOffset NextAllowedAttemptUtc = DateTimeOffset.MinValue;
        public DateTimeOffset CircuitOpenUntilUtc = DateTimeOffset.MinValue;
        public bool HalfOpenProbeInFlight;
        public bool HealInFlight;
        public string LastError = "";

        public TargetRuntime(NodeSelfHealTarget def) => Definition = def;
    }

    private readonly ConcurrentDictionary<string, TargetRuntime> _targets = new(StringComparer.OrdinalIgnoreCase);
    private readonly Func<DateTimeOffset> _utcNow;
    private readonly int _unhealthyProbesBeforeHeal;
    private readonly int _maxConsecutiveFailures;
    private readonly TimeSpan _baseBackoff;
    private readonly TimeSpan _maxBackoff;
    private readonly TimeSpan _circuitCooldown;
    private readonly TimeSpan _pollInterval;
    private CancellationTokenSource? _cts;
    private int _started;
    private int _disposed;

    public NodeSelfHealSupervisor(
        int unhealthyProbesBeforeHeal = DefaultUnhealthyProbesBeforeHeal,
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

    public void RegisterTarget(NodeSelfHealTarget target)
    {
        if (target == null) throw new ArgumentNullException(nameof(target));
        _targets[target.Name] = new TargetRuntime(target);
    }

    public void Start()
    {
        if (Volatile.Read(ref _disposed) != 0) return;
        if (Interlocked.CompareExchange(ref _started, 1, 0) != 0) return;
        _cts = new CancellationTokenSource();
        var ct = _cts.Token;
        _ = Task.Run(async () =>
        {
            try { await Task.Delay(TimeSpan.FromSeconds(5), ct).ConfigureAwait(false); }
            catch (OperationCanceledException) { return; }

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
                    Trace.WriteLine($"[NodeSelfHealSupervisor] Tick error: {ex.Message}");
                }

                try { await Task.Delay(_pollInterval, ct).ConfigureAwait(false); }
                catch (OperationCanceledException) { break; }
            }
        }, ct);
    }

    public async Task<int> RunTickAsync(CancellationToken ct = default)
    {
        if (Volatile.Read(ref _disposed) != 0 || ct.IsCancellationRequested)
            return 0;

        int healed = 0;
        foreach (var runtime in _targets.Values.ToArray())
        {
            if (ct.IsCancellationRequested) break;
            if (await CheckAndHealTargetAsync(runtime, ct).ConfigureAwait(false))
                healed++;
        }
        return healed;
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
            bool supervise;
            try { supervise = runtime.Definition.ShouldSupervise(); }
            catch (Exception ex)
            {
                Trace.WriteLine($"[NodeSelfHealSupervisor] ShouldSupervise({runtime.Definition.Name}) error: {ex.Message}");
                return false;
            }
            if (!supervise)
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
            Trace.WriteLine($"[NodeSelfHealSupervisor] Probe({runtime.Definition.Name}) error: {ex.Message}");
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
            if (runtime.HealInFlight)
                return false;

            if (runtime.State == NodeSelfHealState.CircuitOpen)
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
                    runtime.State = NodeSelfHealState.Degraded;
                    return false;
                }
                if (now < runtime.NextAllowedAttemptUtc)
                {
                    runtime.State = NodeSelfHealState.Backoff;
                    return false;
                }
            }
            runtime.HealInFlight = true;
            runtime.TotalHealAttempts++;
        }

        bool healOk = false;
        string healMsg = "";
        try
        {
            var res = await runtime.Definition.HealAsync(ct).ConfigureAwait(false);
            healOk = res.Ok;
            healMsg = res.Message ?? "";
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            lock (runtime.Gate)
            {
                runtime.HalfOpenProbeInFlight = false;
                runtime.HealInFlight = false;
            }
            return false;
        }
        catch (Exception ex)
        {
            healOk = false;
            healMsg = ex.Message;
            Trace.WriteLine($"[NodeSelfHealSupervisor] Heal({runtime.Definition.Name}) error: {ex.Message}");
        }

        var doneNow = _utcNow();
        lock (runtime.Gate)
        {
            runtime.HalfOpenProbeInFlight = false;
            runtime.HealInFlight = false;
            if (healOk)
            {
                runtime.State = NodeSelfHealState.Healthy;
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
            runtime.LastError = string.IsNullOrWhiteSpace(healMsg)
                ? $"Self-heal failed for {runtime.Definition.Name}."
                : healMsg;

            if (runtime.ConsecutiveHealFailures >= _maxConsecutiveFailures)
            {
                runtime.State = NodeSelfHealState.CircuitOpen;
                runtime.CircuitOpenUntilUtc = doneNow + _circuitCooldown;
                runtime.NextAllowedAttemptUtc = runtime.CircuitOpenUntilUtc;
            }
            else
            {
                runtime.State = NodeSelfHealState.Backoff;
                runtime.NextAllowedAttemptUtc = doneNow + ComputeBackoff(runtime.ConsecutiveHealFailures);
            }
        }
        return false;
    }

    public TimeSpan ComputeBackoff(int consecutiveFailures)
    {
        int shift = Math.Clamp(consecutiveFailures - 1, 0, 10);
        double sec = _baseBackoff.TotalSeconds * (1 << shift);
        return TimeSpan.FromSeconds(Math.Min(sec, _maxBackoff.TotalSeconds));
    }

    public NodeSelfHealTargetSnapshot? GetSnapshot(string targetName)
    {
        if (!_targets.TryGetValue(targetName, out var runtime))
            return null;
        return ToSnapshot(runtime);
    }

    public IReadOnlyList<NodeSelfHealTargetSnapshot> GetAllSnapshots()
        => _targets.Values.Select(ToSnapshot).ToList();

    public string FormatActiveAlertBanner()
    {
        var ordered = GetAllSnapshots()
            .OrderByDescending(s => s.State == NodeSelfHealState.CircuitOpen ? 2 : (s.State == NodeSelfHealState.Backoff ? 1 : 0))
            .ThenBy(s => s.TargetName, StringComparer.OrdinalIgnoreCase);
        foreach (var snap in ordered)
        {
            if (snap.State == NodeSelfHealState.CircuitOpen)
                return $"SELF-HEAL PAUSED ({snap.TargetName}): circuit open until {snap.CircuitOpenUntilUtc:HH:mm:ss}Z";
            if (snap.State == NodeSelfHealState.Backoff)
                return $"SELF-HEAL RETRYING ({snap.TargetName}): attempt {snap.ConsecutiveFailures}/{_maxConsecutiveFailures}";
        }
        return string.Empty;
    }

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

    private static void ResetTargetHealthy(TargetRuntime runtime)
    {
        lock (runtime.Gate)
        {
            runtime.State = NodeSelfHealState.Healthy;
            runtime.ConsecutiveUnhealthyProbes = 0;
            runtime.ConsecutiveHealFailures = 0;
            runtime.NextAllowedAttemptUtc = DateTimeOffset.MinValue;
            runtime.CircuitOpenUntilUtc = DateTimeOffset.MinValue;
            runtime.HalfOpenProbeInFlight = false;
            runtime.LastError = "";
        }
    }

    private static NodeSelfHealTargetSnapshot ToSnapshot(TargetRuntime runtime)
    {
        lock (runtime.Gate)
        {
            return new NodeSelfHealTargetSnapshot(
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

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        try { _cts?.Cancel(); } catch { }
        try { _cts?.Dispose(); } catch { }
        _cts = null;
    }
}

/// <summary>
/// Crash-safe JSON persistence for OfloNode with atomic writes, <c>.bak</c> backup rotation,
/// corrupt file quarantine (capped at 3 files), and clean default fallback.
/// </summary>
public static class NodeJsonFileRecovery
{
    public const int MaxQuarantineFiles = 3;
    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

    public static T LoadWithRecovery<T>(
        string path,
        Func<T> defaultFactory,
        JsonSerializerOptions options,
        out bool recoveredFromBackup,
        out bool quarantinedCorrupt) where T : class
    {
        recoveredFromBackup = false;
        quarantinedCorrupt = false;
        if (string.IsNullOrWhiteSpace(path))
            return defaultFactory();

        bool primaryCorrupt = false;
        if (File.Exists(path))
        {
            if (TryDeserializeFile<T>(path, options, out var loaded))
                return loaded!;
            primaryCorrupt = true;
        }

        string bakPath = path + ".bak";
        if (File.Exists(bakPath) && TryDeserializeFile<T>(bakPath, options, out var bakLoaded))
        {
            if (primaryCorrupt)
            {
                QuarantineCorruptFile(path);
                quarantinedCorrupt = true;
            }
            try
            {
                WriteAtomic(path, JsonSerializer.Serialize(bakLoaded, options), updateBackup: false);
            }
            catch (Exception ex)
            {
                Trace.WriteLine($"[NodeJsonFileRecovery] Failed restoring '{path}' from .bak: {ex.Message}");
            }
            recoveredFromBackup = true;
            return bakLoaded!;
        }

        if (primaryCorrupt)
        {
            QuarantineCorruptFile(path);
            quarantinedCorrupt = true;
        }

        return defaultFactory();
    }

    public static void SaveWithBackup<T>(string path, T value, JsonSerializerOptions options)
    {
        if (string.IsNullOrWhiteSpace(path)) return;
        string json = JsonSerializer.Serialize(value, options);
        WriteAtomic(path, json, updateBackup: true);
    }

    private static bool TryDeserializeFile<T>(string path, JsonSerializerOptions options, out T? value) where T : class
    {
        value = null;
        try
        {
            string raw = File.ReadAllText(path, Encoding.UTF8).TrimStart('\uFEFF');
            if (string.IsNullOrWhiteSpace(raw)) return false;
            value = JsonSerializer.Deserialize<T>(raw, options);
            return value != null;
        }
        catch (Exception ex)
        {
            Trace.WriteLine($"[NodeJsonFileRecovery] Failed parsing '{path}': {ex.Message}");
            return false;
        }
    }

    private static void WriteAtomic(string destPath, string content, bool updateBackup)
    {
        string? dir = Path.GetDirectoryName(destPath);
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);

        string tmpPath = $"{destPath}.{Environment.ProcessId}.{Guid.NewGuid():N}.tmp";
        try
        {
            byte[] bytes = Utf8NoBom.GetBytes(content);
            using (var fs = new FileStream(tmpPath, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            {
                fs.Write(bytes, 0, bytes.Length);
                fs.Flush(flushToDisk: true);
            }

            if (updateBackup && File.Exists(destPath))
            {
                try
                {
                    string existing = File.ReadAllText(destPath, Encoding.UTF8).TrimStart('\uFEFF');
                    using var _ = JsonDocument.Parse(existing);
                    File.Replace(tmpPath, destPath, destPath + ".bak", ignoreMetadataErrors: true);
                    return;
                }
                catch
                {
                    // Existing primary is corrupt or unreplaceable; keep prior valid .bak intact.
                }
            }

            File.Move(tmpPath, destPath, overwrite: true);
            if (updateBackup)
            {
                try { File.Copy(destPath, destPath + ".bak", overwrite: true); } catch { }
            }
        }
        finally
        {
            try { if (File.Exists(tmpPath)) File.Delete(tmpPath); } catch { }
        }
    }

    public static string? QuarantineCorruptFile(string path)
    {
        try
        {
            if (string.IsNullOrWhiteSpace(path) || !File.Exists(path)) return null;
            string? dir = Path.GetDirectoryName(path);
            string fileName = Path.GetFileName(path);
            if (string.IsNullOrEmpty(dir) || string.IsNullOrEmpty(fileName)) return null;

            string stamp = DateTimeOffset.UtcNow.ToString("yyyyMMddHHmmssfff");
            string qPath = Path.Combine(dir, $"{fileName}.corrupt.{stamp}.{Guid.NewGuid().ToString("N")[..6]}");
            try
            {
                File.Move(path, qPath, overwrite: true);
            }
            catch
            {
                File.Copy(path, qPath, overwrite: true);
                try { File.Delete(path); } catch { }
            }

            var stale = Directory.GetFiles(dir, $"{fileName}.corrupt.*", SearchOption.TopDirectoryOnly)
                .Select(p => new FileInfo(p))
                .OrderByDescending(f => f.LastWriteTimeUtc)
                .ThenByDescending(f => f.Name, StringComparer.Ordinal)
                .Skip(MaxQuarantineFiles)
                .ToList();
            foreach (var f in stale)
            {
                try { f.Delete(); } catch { }
            }
            return qPath;
        }
        catch
        {
            return null;
        }
    }
}

/// <summary>
/// Global unhandled exception logging and graceful non-fatal UI recovery for OfloNode.
/// </summary>
public static class NodeCrashGuard
{
    private static readonly object LogLock = new();
    public const long MaxCrashLogBytes = 512 * 1024;

    public static bool IsCatastrophicException(Exception? ex) => IsCatastrophicCore(ex, 0);

    private static bool IsCatastrophicCore(Exception? ex, int depth)
    {
        if (ex == null || depth > 8) return false;
        if (ex is OutOfMemoryException or StackOverflowException or AccessViolationException)
            return true;
        if (ex is AggregateException agg)
        {
            foreach (var inner in agg.InnerExceptions)
            {
                if (IsCatastrophicCore(inner, depth + 1)) return true;
            }
        }
        return IsCatastrophicCore(ex.InnerException, depth + 1);
    }

    public static bool TryHandleDispatcherException(Exception? ex, bool isHeadless, string crashLogPath, out string summary)
    {
        bool fatal = IsCatastrophicException(ex);
        bool terminating = fatal || isHeadless;
        summary = FormatUserErrorSummary("DispatcherUnhandledException", ex, terminating);
        AppendCrashLogEntry(crashLogPath, "DispatcherUnhandledException", ex, isTerminating: terminating);
        Trace.WriteLine(summary);
        return !terminating;
    }

    public static string FormatUserErrorSummary(string source, Exception? ex, bool isTerminating)
    {
        string severity = isTerminating ? "FATAL" : "RECOVERED";
        string src = string.IsNullOrWhiteSpace(source) ? "Unknown" : source.Trim();
        if (ex == null)
            return $"[{severity}] {src}: unknown unhandled error";
        string typeName = ex.GetType().Name;
        string msg = string.IsNullOrWhiteSpace(ex.Message)
            ? "(no message)"
            : ex.Message.Replace("\r", " ").Replace("\n", " ").Trim();
        if (msg.Length > 240) msg = msg[..240] + "...";
        return $"[{severity}] {src}: {typeName}: {msg}";
    }

    public static string FormatCrashEntry(string source, Exception? ex, bool isTerminating, object? rawObject = null)
    {
        var sb = new StringBuilder();
        sb.AppendLine("================================================================");
        sb.AppendLine($"timestamp_utc: {DateTimeOffset.UtcNow:o}");
        sb.AppendLine($"source: {source}");
        sb.AppendLine($"terminating: {isTerminating}");
        sb.AppendLine($"process_id: {Environment.ProcessId}");
        sb.AppendLine($"os: {Environment.OSVersion}");
        sb.AppendLine($"clr: {Environment.Version}");
        if (ex != null)
        {
            sb.AppendLine($"exception_type: {ex.GetType().FullName}");
            sb.AppendLine($"message: {ex.Message}");
            sb.AppendLine("stack_trace:");
            sb.AppendLine(ex.ToString());
        }
        else if (rawObject != null)
        {
            sb.AppendLine($"exception_object: {rawObject}");
        }
        return sb.ToString();
    }

    public static void AppendCrashLogEntry(string logPath, string source, Exception? ex, bool isTerminating, object? rawObject = null)
    {
        if (string.IsNullOrWhiteSpace(logPath)) return;
        try
        {
            lock (LogLock)
            {
                string? dir = Path.GetDirectoryName(logPath);
                if (!string.IsNullOrEmpty(dir))
                    Directory.CreateDirectory(dir);

                var fi = new FileInfo(logPath);
                if (fi.Exists && fi.Length >= MaxCrashLogBytes)
                {
                    string existing = File.ReadAllText(logPath, Encoding.UTF8);
                    int keepChars = Math.Min(existing.Length, 200_000);
                    int start = existing.Length - keepChars;
                    int nl = existing.IndexOf('\n', start);
                    if (nl > start && nl + 1 < existing.Length)
                        start = nl + 1;
                    File.WriteAllText(logPath, "[truncated older crash entries]\n" + existing.Substring(start), new UTF8Encoding(false));
                }

                File.AppendAllText(logPath, FormatCrashEntry(source, ex, isTerminating, rawObject), new UTF8Encoding(false));
            }
        }
        catch { }
    }
}
