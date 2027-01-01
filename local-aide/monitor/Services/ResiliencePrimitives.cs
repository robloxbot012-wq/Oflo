using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;

namespace LocalAideMonitor.Services;

internal enum PeerCircuitState
{
    Closed = 0,
    Open = 1,
    HalfOpen = 2
}

/// <summary>
/// Thread-safe per-(host, port) circuit breaker with Closed -> Open -> HalfOpen single-probe gating,
/// exponential jittered backoff (2s -> 4s -> 8s -> 16s -> 30s cap), and strict bypass for auth/4xx errors.
/// </summary>
internal sealed class PeerCircuitBreaker
{
    private readonly record struct PeerKey(string Host, int Port);

    private sealed class PeerState
    {
        public PeerCircuitState State = PeerCircuitState.Closed;
        public int ConsecutiveFailures;
        public int OpenCount;
        public DateTimeOffset OpenUntilUtc = DateTimeOffset.MinValue;
        public bool HalfOpenProbeInFlight;
    }

    public const int DefaultFailureThreshold = 2;
    public static readonly TimeSpan BaseBackoff = TimeSpan.FromSeconds(2);
    public static readonly TimeSpan MaxBackoff = TimeSpan.FromSeconds(30);

    private readonly ConcurrentDictionary<PeerKey, PeerState> _peers = new();
    private readonly int _failureThreshold;
    private readonly Func<DateTimeOffset> _utcNow;
    private readonly Func<double> _jitterSample;

    public PeerCircuitBreaker(
        int failureThreshold = DefaultFailureThreshold,
        Func<DateTimeOffset>? utcNowOverride = null,
        Func<double>? jitterSampleOverride = null)
    {
        _failureThreshold = Math.Max(1, failureThreshold);
        _utcNow = utcNowOverride ?? (() => DateTimeOffset.UtcNow);
        _jitterSample = jitterSampleOverride ?? (() => Random.Shared.NextDouble());
    }

    /// <summary>
    /// HTTP 4xx (excluding 408 Request Timeout) represents auth/client errors rather than transport
    /// unavailability and must never trip or keep the peer circuit breaker open.
    /// </summary>
    public static bool IsAuthOrClientError(int? httpStatusCode)
        => httpStatusCode.HasValue
           && httpStatusCode.Value >= 400
           && httpStatusCode.Value <= 499
           && httpStatusCode.Value != 408;

    private static PeerKey NormalizeKey(string host, int port)
        => new((host ?? string.Empty).Trim().ToLowerInvariant(), port);

    private PeerState GetOrCreateState(string host, int port)
        => _peers.GetOrAdd(NormalizeKey(host, port), static _ => new PeerState());

    public PeerCircuitState GetState(string host, int port)
    {
        if (!_peers.TryGetValue(NormalizeKey(host, port), out var state))
            return PeerCircuitState.Closed;

        var now = _utcNow();
        lock (state)
        {
            if (state.State == PeerCircuitState.Open && now >= state.OpenUntilUtc)
                return PeerCircuitState.HalfOpen;
            return state.State;
        }
    }

    public bool IsOpen(string host, int port)
    {
        if (!_peers.TryGetValue(NormalizeKey(host, port), out var state))
            return false;

        var now = _utcNow();
        lock (state)
        {
            if (state.State == PeerCircuitState.Open)
                return now < state.OpenUntilUtc;
            if (state.State == PeerCircuitState.HalfOpen)
                return state.HalfOpenProbeInFlight;
            return false;
        }
    }

    public DateTimeOffset GetOpenUntilUtc(string host, int port)
    {
        if (!_peers.TryGetValue(NormalizeKey(host, port), out var state))
            return DateTimeOffset.MinValue;

        lock (state)
        {
            return state.OpenUntilUtc;
        }
    }

    /// <summary>
    /// Attempts to acquire a request permit for (host, port).
    /// Returns true if Closed, or if Open backoff has elapsed and this caller wins the single HalfOpen probe slot.
    /// </summary>
    public bool TryEnter(string host, int port, out bool isHalfOpenProbe)
    {
        var state = GetOrCreateState(host, port);
        var now = _utcNow();
        lock (state)
        {
            if (state.State == PeerCircuitState.Closed)
            {
                isHalfOpenProbe = false;
                return true;
            }

            if (state.State == PeerCircuitState.Open)
            {
                if (now < state.OpenUntilUtc)
                {
                    isHalfOpenProbe = false;
                    return false;
                }

                state.State = PeerCircuitState.HalfOpen;
                state.HalfOpenProbeInFlight = true;
                isHalfOpenProbe = true;
                return true;
            }

            // HalfOpen: single-probe gate
            if (state.HalfOpenProbeInFlight)
            {
                isHalfOpenProbe = false;
                return false;
            }

            state.HalfOpenProbeInFlight = true;
            isHalfOpenProbe = true;
            return true;
        }
    }

    public void RecordSuccess(string host, int port)
    {
        if (!_peers.TryGetValue(NormalizeKey(host, port), out var state))
            return;

        lock (state)
        {
            state.State = PeerCircuitState.Closed;
            state.ConsecutiveFailures = 0;
            state.OpenCount = 0;
            state.OpenUntilUtc = DateTimeOffset.MinValue;
            state.HalfOpenProbeInFlight = false;
        }
    }

    public void RecordFailure(string host, int port, int? httpStatusCode = null)
    {
        var state = GetOrCreateState(host, port);
        var now = _utcNow();

        lock (state)
        {
            if (IsAuthOrClientError(httpStatusCode))
            {
                // Auth / 4xx proves the peer answered over HTTP: never trip the breaker,
                // and if a HalfOpen probe received a 4xx, release back to Closed.
                if (state.State == PeerCircuitState.HalfOpen)
                {
                    state.State = PeerCircuitState.Closed;
                    state.ConsecutiveFailures = 0;
                    state.OpenCount = 0;
                    state.OpenUntilUtc = DateTimeOffset.MinValue;
                    state.HalfOpenProbeInFlight = false;
                }
                return;
            }

            if (state.State == PeerCircuitState.HalfOpen)
            {
                state.HalfOpenProbeInFlight = false;
                state.OpenCount = Math.Min(state.OpenCount + 1, 10);
                state.State = PeerCircuitState.Open;
                state.OpenUntilUtc = now + ComputeJitteredBackoff(state.OpenCount);
                return;
            }

            if (state.State == PeerCircuitState.Open)
            {
                state.OpenCount = Math.Min(state.OpenCount + 1, 10);
                state.OpenUntilUtc = now + ComputeJitteredBackoff(state.OpenCount);
                return;
            }

            state.ConsecutiveFailures++;
            if (state.ConsecutiveFailures >= _failureThreshold)
            {
                state.OpenCount = Math.Min(state.OpenCount + 1, 10);
                state.State = PeerCircuitState.Open;
                state.OpenUntilUtc = now + ComputeJitteredBackoff(state.OpenCount);
            }
        }
    }

    /// <summary>
    /// Releases a HalfOpen probe slot without recording failure (e.g. when local shutdown cancels the request).
    /// </summary>
    public void ReleaseHalfOpenProbe(string host, int port)
    {
        if (!_peers.TryGetValue(NormalizeKey(host, port), out var state))
            return;

        lock (state)
        {
            if (state.State == PeerCircuitState.HalfOpen)
                state.HalfOpenProbeInFlight = false;
        }
    }

    public void Reset(string host, int port)
    {
        _peers.TryRemove(NormalizeKey(host, port), out _);
    }

    public void ResetAll()
    {
        _peers.Clear();
    }

    private TimeSpan ComputeJitteredBackoff(int openCount)
    {
        int shift = Math.Clamp(openCount - 1, 0, 5);
        double baseSec = Math.Min(MaxBackoff.TotalSeconds, BaseBackoff.TotalSeconds * (1 << shift));
        double sample = Math.Clamp(_jitterSample(), 0.0, 1.0);
        // +/- 15% jitter, capped strictly at MaxBackoff
        double jitteredSec = Math.Clamp(baseSec * (0.85 + 0.30 * sample), 1.0, MaxBackoff.TotalSeconds);
        return TimeSpan.FromSeconds(jitteredSec);
    }
}

/// <summary>
/// Thread-safe crash-resilient atomic file persistence with unique temp naming, Flush(true) durability,
/// pre-rotation primary validation, .bak backup rotation via File.Replace, bounded retry on sharing
/// violations, automatic .bak recovery, and corrupt-file quarantine capped at 3 files.
/// </summary>
internal static class AtomicFileStore
{
    public const int DefaultMaxAttempts = 5;
    public const int MaxQuarantineFiles = 3;

    internal static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

    internal static readonly JsonSerializerOptions IndentedJsonOptions = new()
    {
        WriteIndented = true
    };

    internal static readonly JsonSerializerOptions CaseInsensitiveJsonOptions = new()
    {
        PropertyNameCaseInsensitive = true
    };

    internal static readonly JsonSerializerOptions IndentedCaseInsensitiveJsonOptions = new()
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = true
    };

    public static bool IsValidJson(string? text)
    {
        if (string.IsNullOrWhiteSpace(text)) return false;
        try
        {
            using var _ = JsonDocument.Parse(StripBom(text));
            return true;
        }
        catch
        {
            return false;
        }
    }

    public static string GetBackupPath(string path) => path + ".bak";

    public static string BuildUniqueTempPath(string destPath)
        => $"{destPath}.tmp.{Environment.ProcessId}.{Guid.NewGuid():N}";

    public static void WriteTextAtomic(
        string destPath,
        string content,
        Func<string, bool>? existingPrimaryValidator = null,
        int maxAttempts = DefaultMaxAttempts)
    {
        if (string.IsNullOrWhiteSpace(destPath))
            throw new ArgumentException("Destination path is required.", nameof(destPath));

        string? dir = Path.GetDirectoryName(destPath);
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);

        byte[] bytes = Utf8NoBom.GetBytes(content ?? string.Empty);
        string tmpPath = BuildUniqueTempPath(destPath);
        try
        {
            using (var fs = new FileStream(tmpPath, FileMode.CreateNew, FileAccess.Write, FileShare.None, bufferSize: 4096, useAsync: false))
            {
                fs.Write(bytes, 0, bytes.Length);
                fs.Flush(flushToDisk: true);
            }

            CommitTempFileSync(tmpPath, destPath, existingPrimaryValidator, maxAttempts);
        }
        finally
        {
            TryDeleteQuiet(tmpPath);
        }
    }

    public static async Task WriteTextAtomicAsync(
        string destPath,
        string content,
        Func<string, bool>? existingPrimaryValidator = null,
        int maxAttempts = DefaultMaxAttempts,
        CancellationToken ct = default)
    {
        if (string.IsNullOrWhiteSpace(destPath))
            throw new ArgumentException("Destination path is required.", nameof(destPath));

        string? dir = Path.GetDirectoryName(destPath);
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);

        byte[] bytes = Utf8NoBom.GetBytes(content ?? string.Empty);
        string tmpPath = BuildUniqueTempPath(destPath);
        try
        {
            using (var fs = new FileStream(tmpPath, FileMode.CreateNew, FileAccess.Write, FileShare.None, bufferSize: 4096, useAsync: true))
            {
                await fs.WriteAsync(bytes.AsMemory(), ct).ConfigureAwait(false);
                await fs.FlushAsync(ct).ConfigureAwait(false);
                fs.Flush(flushToDisk: true);
            }

            await CommitTempFileAsync(tmpPath, destPath, existingPrimaryValidator, maxAttempts, ct).ConfigureAwait(false);
        }
        finally
        {
            TryDeleteQuiet(tmpPath);
        }
    }

    public static bool TryReadTextWithRecovery(
        string path,
        Func<string, bool>? validator,
        out string? content,
        out bool recoveredFromBackup,
        out string? error)
    {
        content = null;
        recoveredFromBackup = false;
        error = null;

        if (string.IsNullOrWhiteSpace(path))
            return false;

        bool primaryExists = File.Exists(path);
        bool primaryCorrupt = false;

        if (primaryExists)
        {
            if (TryReadValidatedFile(path, validator, out string? primaryText, out bool sharingViolation, out string? primaryErr))
            {
                content = primaryText;
                return true;
            }

            if (sharingViolation)
            {
                // Transient sharing lock from a concurrent writer: retry once briefly before giving up,
                // and NEVER quarantine a locked file.
                Thread.Sleep(25);
                if (TryReadValidatedFile(path, validator, out primaryText, out _, out primaryErr))
                {
                    content = primaryText;
                    return true;
                }
                error = primaryErr;
            }
            else
            {
                // Retry once briefly in case an external non-atomic writer (e.g. Python) was mid-flush.
                Thread.Sleep(25);
                if (TryReadValidatedFile(path, validator, out primaryText, out bool secondShare, out primaryErr))
                {
                    content = primaryText;
                    return true;
                }
                if (!secondShare && File.Exists(path))
                    primaryCorrupt = true;
                error = primaryErr;
            }
        }

        string bakPath = GetBackupPath(path);
        if (File.Exists(bakPath))
        {
            if (TryReadValidatedFile(bakPath, validator, out string? bakText, out _, out string? bakErr) && bakText != null)
            {
                if (primaryCorrupt)
                    QuarantineCorruptFile(path);

                // Restore primary from valid backup without overwriting .bak
                try
                {
                    RestorePrimaryFromBackupText(path, bakText);
                }
                catch (Exception ex)
                {
                    error = $"Restored in-memory from .bak, failed rewriting primary: {ex.Message}";
                }

                content = bakText;
                recoveredFromBackup = true;
                return true;
            }

            if (string.IsNullOrEmpty(error))
                error = bakErr;
        }

        if (primaryCorrupt)
            QuarantineCorruptFile(path);

        return false;
    }

    public static bool TryReadJsonDocumentWithRecovery(
        string path,
        out JsonDocument? doc,
        out bool recoveredFromBackup,
        out string? error)
    {
        doc = null;
        if (!TryReadTextWithRecovery(path, IsValidJson, out string? raw, out recoveredFromBackup, out error)
            || string.IsNullOrWhiteSpace(raw))
        {
            return false;
        }

        try
        {
            doc = JsonDocument.Parse(StripBom(raw));
            return true;
        }
        catch (Exception ex)
        {
            error = ex.Message;
            return false;
        }
    }

    private static void CommitTempFileSync(
        string tmpPath,
        string destPath,
        Func<string, bool>? existingPrimaryValidator,
        int maxAttempts)
    {
        int attempts = Math.Max(1, maxAttempts);
        string bakPath = GetBackupPath(destPath);
        bool rotateToBackup = ShouldRotateExistingPrimaryToBackup(destPath, existingPrimaryValidator);

        for (int attempt = 1; attempt <= attempts; attempt++)
        {
            try
            {
                if (rotateToBackup && File.Exists(destPath))
                {
                    try
                    {
                        File.Replace(tmpPath, destPath, bakPath, ignoreMetadataErrors: true);
                        return;
                    }
                    catch (FileNotFoundException) when (File.Exists(tmpPath))
                    {
                        File.Move(tmpPath, destPath, overwrite: true);
                        return;
                    }
                }

                File.Move(tmpPath, destPath, overwrite: true);
                return;
            }
            catch (Exception ex) when (IsRetryableSharingViolation(ex) && attempt < attempts)
            {
                Thread.Sleep(40 * attempt);
            }
        }

        throw new IOException($"Failed to atomically replace '{destPath}' after {attempts} attempts.");
    }

    private static async Task CommitTempFileAsync(
        string tmpPath,
        string destPath,
        Func<string, bool>? existingPrimaryValidator,
        int maxAttempts,
        CancellationToken ct)
    {
        int attempts = Math.Max(1, maxAttempts);
        string bakPath = GetBackupPath(destPath);
        bool rotateToBackup = ShouldRotateExistingPrimaryToBackup(destPath, existingPrimaryValidator);

        for (int attempt = 1; attempt <= attempts; attempt++)
        {
            try
            {
                if (rotateToBackup && File.Exists(destPath))
                {
                    try
                    {
                        File.Replace(tmpPath, destPath, bakPath, ignoreMetadataErrors: true);
                        return;
                    }
                    catch (FileNotFoundException) when (File.Exists(tmpPath))
                    {
                        File.Move(tmpPath, destPath, overwrite: true);
                        return;
                    }
                }

                File.Move(tmpPath, destPath, overwrite: true);
                return;
            }
            catch (Exception ex) when (IsRetryableSharingViolation(ex) && attempt < attempts)
            {
                await Task.Delay(40 * attempt, ct).ConfigureAwait(false);
            }
        }

        throw new IOException($"Failed to atomically replace '{destPath}' after {attempts} attempts.");
    }

    private static bool ShouldRotateExistingPrimaryToBackup(string destPath, Func<string, bool>? validator)
    {
        if (!File.Exists(destPath)) return false;
        if (validator == null) return true;
        // Validate existing primary BEFORE rotating it into .bak so we never clobber a valid .bak with corrupt data.
        return TryReadValidatedFile(destPath, validator, out _, out _, out _);
    }

    private static void RestorePrimaryFromBackupText(string destPath, string bakText)
    {
        string? dir = Path.GetDirectoryName(destPath);
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);

        byte[] bytes = Utf8NoBom.GetBytes(bakText);
        string tmpPath = BuildUniqueTempPath(destPath);
        try
        {
            using (var fs = new FileStream(tmpPath, FileMode.CreateNew, FileAccess.Write, FileShare.None, bufferSize: 4096, useAsync: false))
            {
                fs.Write(bytes, 0, bytes.Length);
                fs.Flush(flushToDisk: true);
            }

            int attempts = DefaultMaxAttempts;
            for (int attempt = 1; attempt <= attempts; attempt++)
            {
                try
                {
                    File.Move(tmpPath, destPath, overwrite: true);
                    return;
                }
                catch (Exception ex) when (IsRetryableSharingViolation(ex) && attempt < attempts)
                {
                    Thread.Sleep(40 * attempt);
                }
            }
        }
        finally
        {
            TryDeleteQuiet(tmpPath);
        }
    }

    private static bool TryReadValidatedFile(
        string path,
        Func<string, bool>? validator,
        out string? text,
        out bool sharingViolation,
        out string? error)
    {
        text = null;
        sharingViolation = false;
        error = null;
        try
        {
            using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            using var sr = new StreamReader(fs, Utf8NoBom, detectEncodingFromByteOrderMarks: true);
            string raw = StripBom(sr.ReadToEnd());
            if (string.IsNullOrWhiteSpace(raw))
            {
                error = "File is empty.";
                return false;
            }
            if (validator != null && !validator(raw))
            {
                error = "File failed content validation.";
                return false;
            }
            text = raw;
            return true;
        }
        catch (FileNotFoundException)
        {
            return false;
        }
        catch (DirectoryNotFoundException)
        {
            return false;
        }
        catch (Exception ex) when (ex is IOException || ex is UnauthorizedAccessException)
        {
            sharingViolation = true;
            error = $"{ex.GetType().Name}: {ex.Message}";
            return false;
        }
        catch (Exception ex)
        {
            error = $"{ex.GetType().Name}: {ex.Message}";
            return false;
        }
    }

    private static void QuarantineCorruptFile(string path)
    {
        try
        {
            if (!File.Exists(path)) return;
            string? dir = Path.GetDirectoryName(path);
            string fileName = Path.GetFileName(path);
            if (string.IsNullOrEmpty(dir) || string.IsNullOrEmpty(fileName)) return;

            string stamp = DateTimeOffset.UtcNow.ToString("yyyyMMddHHmmssfff");
            string quarantinePath = Path.Combine(dir, $"{fileName}.corrupt.{stamp}.{Guid.NewGuid().ToString("N")[..6]}");
            try
            {
                File.Move(path, quarantinePath, overwrite: true);
            }
            catch
            {
                try { File.Copy(path, quarantinePath, overwrite: true); } catch { }
            }

            PruneQuarantineFiles(dir, fileName);
        }
        catch { }
    }

    private static void PruneQuarantineFiles(string dir, string baseFileName)
    {
        try
        {
            var files = Directory.GetFiles(dir, baseFileName + ".corrupt.*", SearchOption.TopDirectoryOnly)
                .Select(p => new FileInfo(p))
                .OrderByDescending(f => f.LastWriteTimeUtc)
                .ThenByDescending(f => f.Name, StringComparer.Ordinal)
                .ToList();

            for (int i = MaxQuarantineFiles; i < files.Count; i++)
            {
                TryDeleteQuiet(files[i].FullName);
            }
        }
        catch { }
    }

    internal static bool IsRetryableSharingViolation(Exception ex)
        => (ex is IOException || ex is UnauthorizedAccessException)
           && ex is not FileNotFoundException
           && ex is not DirectoryNotFoundException;

    private static string StripBom(string raw)
        => string.IsNullOrEmpty(raw) ? raw : raw.TrimStart('\uFEFF');

    private static void TryDeleteQuiet(string path)
    {
        try
        {
            if (File.Exists(path))
                File.Delete(path);
        }
        catch { }
    }
}

/// <summary>
/// Thread-safe rate-limited Trace logger used to replace bare catch { } blocks on hot paths
/// without flooding debug output or allocating unbounded state.
/// </summary>
internal sealed class ThrottledTraceLogger
{
    private readonly string _component;
    private readonly long _minIntervalTicks;
    private readonly ConcurrentDictionary<string, long> _lastLoggedTicks = new(StringComparer.Ordinal);

    public ThrottledTraceLogger(string component, int minIntervalSeconds = 10)
    {
        _component = component;
        _minIntervalTicks = TimeSpan.FromSeconds(Math.Max(1, minIntervalSeconds)).Ticks;
    }

    public void Log(string stage, Exception? ex, string? detail = null)
    {
        string key = ex != null ? $"{stage}|{ex.GetType().Name}" : stage;
        long nowTicks = DateTimeOffset.UtcNow.UtcTicks;

        if (_lastLoggedTicks.TryGetValue(key, out long prevTicks) && (nowTicks - prevTicks) < _minIntervalTicks)
            return;

        if (_lastLoggedTicks.Count > 128)
            _lastLoggedTicks.Clear();

        _lastLoggedTicks[key] = nowTicks;

        string msg = ex != null
            ? $"[{_component}] {stage}: {ex.GetType().Name}: {ex.Message}{(string.IsNullOrWhiteSpace(detail) ? "" : $" ({detail})")}"
            : $"[{_component}] {stage}: {detail ?? "unknown error"}";
        Trace.WriteLine(msg);
    }
}
