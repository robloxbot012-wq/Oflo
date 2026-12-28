using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

public sealed record CachedFileBucket(
    long HourBucketUnixSec,
    AiTool Tool,
    ModelFamily Family,
    string RawModelId,
    string CanonicalModelName,
    string ProjectName,
    long UncachedInputTokens,
    long CacheReadTokens,
    long OutputTokens,
    int RequestCount,
    decimal? ExactCostUsd,
    decimal EstimatedCostUsd,
    DataProvenance Provenance)
{
    public string? SourceId { get; init; }
};

public sealed record CachedFileEntry(
    string Path,
    long LastWriteTicksUtc,
    long LengthBytes,
    int ParserVersion,
    IReadOnlyList<CachedFileBucket> Buckets);

public sealed class IncrementalCacheStore
{
    public const int CurrentParserVersion = 4;
    private const int MaxQuarantineFiles = 3;

    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        WriteIndented = false
    };

    private readonly string _cachePath;
    private readonly object _sync = new();
    private readonly Dictionary<string, CachedFileEntry> _entries = new(StringComparer.OrdinalIgnoreCase);
    private bool _dirty;

    public IncrementalCacheStore(string stateDir)
    {
        _cachePath = Path.Combine(stateDir, "cloud-cache.json");
        Load();
    }

    public bool TryGetFresh(string path, long lastWriteTicksUtc, long lengthBytes, out IReadOnlyList<CachedFileBucket> buckets)
    {
        lock (_sync)
        {
            if (_entries.TryGetValue(path, out var entry)
                && entry.ParserVersion == CurrentParserVersion
                && entry.LastWriteTicksUtc == lastWriteTicksUtc
                && entry.LengthBytes == lengthBytes)
            {
                buckets = entry.Buckets;
                return true;
            }
        }
        buckets = Array.Empty<CachedFileBucket>();
        return false;
    }

    public bool TryGetWithin(string path, TimeSpan maxAge, DateTimeOffset nowUtc, out IReadOnlyList<CachedFileBucket> buckets)
    {
        lock (_sync)
        {
            if (_entries.TryGetValue(path, out var entry)
                && entry.ParserVersion == CurrentParserVersion
                && nowUtc.UtcTicks - entry.LastWriteTicksUtc < maxAge.Ticks
                && nowUtc.UtcTicks >= entry.LastWriteTicksUtc)
            {
                buckets = entry.Buckets;
                return true;
            }
        }
        buckets = Array.Empty<CachedFileBucket>();
        return false;
    }

    public bool TryGetAny(string path, out IReadOnlyList<CachedFileBucket> buckets)
    {
        lock (_sync)
        {
            if (_entries.TryGetValue(path, out var entry) && entry.ParserVersion == CurrentParserVersion)
            {
                buckets = entry.Buckets;
                return true;
            }
        }
        buckets = Array.Empty<CachedFileBucket>();
        return false;
    }

    public void MarkAttempt(string path, DateTimeOffset nowUtc)
    {
        lock (_sync)
        {
            IReadOnlyList<CachedFileBucket> buckets = Array.Empty<CachedFileBucket>();
            long length = 0;
            if (_entries.TryGetValue(path, out var entry) && entry.ParserVersion == CurrentParserVersion)
            {
                buckets = entry.Buckets;
                length = entry.LengthBytes;
            }
            _entries[path] = new CachedFileEntry(path, nowUtc.UtcTicks, length, CurrentParserVersion, buckets);
            _dirty = true;
        }
    }

    public void Put(string path, long lastWriteTicksUtc, long lengthBytes, IReadOnlyList<CachedFileBucket> buckets)
    {
        lock (_sync)
        {
            _entries[path] = new CachedFileEntry(path, lastWriteTicksUtc, lengthBytes, CurrentParserVersion, buckets);
            _dirty = true;
        }
    }

    public void PruneMissing(string prefix, HashSet<string> existingPaths)
    {
        lock (_sync)
        {
            var toRemove = new List<string>();
            foreach (var k in _entries.Keys)
            {
                if (k.StartsWith(prefix, StringComparison.OrdinalIgnoreCase) && !existingPaths.Contains(k))
                    toRemove.Add(k);
            }
            foreach (var k in toRemove)
            {
                _entries.Remove(k);
                _dirty = true;
            }
        }
    }

    public void Clear()
    {
        lock (_sync)
        {
            _entries.Clear();
            _dirty = true;
            SaveLocked();
        }
    }

    public void Save()
    {
        lock (_sync)
        {
            SaveLocked();
        }
    }

    private void SaveLocked()
    {
        if (!_dirty) return;
        string? tmp = null;
        try
        {
            string? dir = Path.GetDirectoryName(_cachePath);
            if (!string.IsNullOrEmpty(dir))
                Directory.CreateDirectory(dir);

            var payload = new CacheEnvelope(CurrentParserVersion, new List<CachedFileEntry>(_entries.Values));
            byte[] jsonBytes = JsonSerializer.SerializeToUtf8Bytes(payload, JsonOpts);

            string tmpPath = _cachePath + $".tmp.{Environment.ProcessId}.{Guid.NewGuid():N}";
            tmp = tmpPath;
            using (var fs = new FileStream(tmpPath, FileMode.CreateNew, FileAccess.Write, FileShare.None, 65536, FileOptions.None))
            {
                fs.Write(jsonBytes, 0, jsonBytes.Length);
                fs.Flush(flushToDisk: true);
            }

            string bak = _cachePath + ".bak";
            RetryIo(() =>
            {
                if (File.Exists(_cachePath))
                {
                    if (TryReadEnvelope(_cachePath, out var existing, out bool existingCorrupt, rethrowIo: true)
                        && existing != null
                        && existing.Version == CurrentParserVersion
                        && existing.Entries != null)
                    {
                        File.Copy(_cachePath, bak, overwrite: true);
                    }
                    else if (existingCorrupt)
                    {
                        QuarantineCorruptFile(_cachePath);
                    }
                }

                File.Move(tmpPath, _cachePath, overwrite: true);
            });

            tmp = null;
            _dirty = false;
        }
        catch (Exception ex)
        {
            Trace.WriteLine($"[IncrementalCacheStore] Save failed for '{_cachePath}': {ex}");
        }
        finally
        {
            if (tmp != null)
            {
                try
                {
                    if (File.Exists(tmp))
                        File.Delete(tmp);
                }
                catch (Exception cleanupEx)
                {
                    Trace.WriteLine($"[IncrementalCacheStore] Failed to delete orphaned temp file '{tmp}': {cleanupEx.Message}");
                }
            }
        }
    }

    private void Load()
    {
        lock (_sync)
        {
            if (File.Exists(_cachePath))
            {
                if (TryReadEnvelope(_cachePath, out var payload, out bool corrupt))
                {
                    if (payload != null && payload.Version == CurrentParserVersion && payload.Entries != null)
                        PopulateEntriesLocked(payload.Entries);
                    return;
                }

                if (corrupt)
                {
                    Trace.WriteLine($"[IncrementalCacheStore] Primary cache '{_cachePath}' is corrupt or empty; quarantining and restoring from backup.");
                    QuarantineCorruptFile(_cachePath);
                }

                TryRestoreFromBackupLocked();
                return;
            }

            if (File.Exists(_cachePath + ".bak"))
            {
                Trace.WriteLine($"[IncrementalCacheStore] Primary cache '{_cachePath}' missing; attempting restore from backup.");
                TryRestoreFromBackupLocked();
            }
        }
    }

    private void TryRestoreFromBackupLocked()
    {
        _entries.Clear();
        string bak = _cachePath + ".bak";
        if (!File.Exists(bak)) return;

        if (TryReadEnvelope(bak, out var bakPayload, out bool bakCorrupt)
            && bakPayload != null
            && bakPayload.Version == CurrentParserVersion
            && bakPayload.Entries != null)
        {
            PopulateEntriesLocked(bakPayload.Entries);
            try
            {
                RetryIo(() => File.Copy(bak, _cachePath, overwrite: true));
            }
            catch (Exception ex)
            {
                Trace.WriteLine($"[IncrementalCacheStore] Restored entries from '{bak}' in memory, but failed to copy back to '{_cachePath}': {ex.Message}");
                _dirty = true;
            }
            return;
        }

        if (bakCorrupt)
            Trace.WriteLine($"[IncrementalCacheStore] Backup cache '{bak}' is corrupt or empty; starting with empty cache.");
    }

    private void PopulateEntriesLocked(List<CachedFileEntry> entries)
    {
        foreach (var e in entries)
        {
            if (string.IsNullOrEmpty(e.Path) || e.Buckets == null) continue;
            var kept = new List<CachedFileBucket>(e.Buckets.Count);
            bool droppedLegacy = false;
            foreach (var bucket in e.Buckets)
            {
                if (bucket.Tool == AiTool.GrokCli || bucket.Tool == AiTool.Cursor)
                {
                    droppedLegacy = true;
                    continue;
                }
                kept.Add(bucket);
            }
            if (kept.Count == 0)
            {
                if (droppedLegacy) _dirty = true;
                continue;
            }
            _entries[e.Path] = droppedLegacy ? e with { Buckets = kept } : e;
            if (droppedLegacy) _dirty = true;
        }
    }

    private static bool TryReadEnvelope(string path, out CacheEnvelope? envelope, out bool corrupt, bool rethrowIo = false)
    {
        envelope = null;
        corrupt = false;
        try
        {
            var fi = new FileInfo(path);
            if (!fi.Exists) return false;
            if (fi.Length == 0)
            {
                corrupt = true;
                return false;
            }

            string raw = File.ReadAllText(path);
            if (string.IsNullOrWhiteSpace(raw))
            {
                corrupt = true;
                return false;
            }

            var payload = JsonSerializer.Deserialize<CacheEnvelope>(raw, JsonOpts);
            if (payload == null
                || (payload.Version <= 0 && payload.Entries == null)
                || (payload.Version == CurrentParserVersion && payload.Entries == null))
            {
                corrupt = true;
                return false;
            }

            envelope = payload;
            return true;
        }
        catch (JsonException ex)
        {
            Trace.WriteLine($"[IncrementalCacheStore] Corrupt JSON in '{path}': {ex.Message}");
            corrupt = true;
            return false;
        }
        catch (IOException) when (rethrowIo)
        {
            throw;
        }
        catch (Exception ex)
        {
            Trace.WriteLine($"[IncrementalCacheStore] Failed to read '{path}': {ex.Message}");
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
            if (string.IsNullOrEmpty(dir)) return;

            string quarantinePath = Path.Combine(
                dir,
                $"{fileName}.corrupt.{DateTime.UtcNow:yyyyMMddHHmmssfff}.{Guid.NewGuid():N}");

            RetryIo(() => File.Move(path, quarantinePath, overwrite: false));

            var corruptFiles = new DirectoryInfo(dir)
                .GetFiles($"{fileName}.corrupt.*")
                .OrderByDescending(f => f.LastWriteTimeUtc)
                .ThenByDescending(f => f.Name, StringComparer.Ordinal)
                .ToList();

            for (int i = MaxQuarantineFiles; i < corruptFiles.Count; i++)
            {
                try
                {
                    corruptFiles[i].Delete();
                }
                catch (Exception deleteEx)
                {
                    Trace.WriteLine($"[IncrementalCacheStore] Failed to prune quarantine file '{corruptFiles[i].FullName}': {deleteEx.Message}");
                }
            }
        }
        catch (Exception ex)
        {
            Trace.WriteLine($"[IncrementalCacheStore] Failed to quarantine corrupt cache '{path}': {ex.Message}");
        }
    }

    private static void RetryIo(Action action, int maxAttempts = 4)
    {
        for (int attempt = 1; ; attempt++)
        {
            try
            {
                action();
                return;
            }
            catch (IOException) when (attempt < maxAttempts)
            {
                Thread.Sleep(25 * attempt);
            }
        }
    }

    public static IReadOnlyList<UsageRecord> MaterializeRecords(IEnumerable<CachedFileBucket> buckets, string sourcePrefix)
    {
        var list = new List<UsageRecord>();
        int idx = 0;
        foreach (var b in buckets)
        {
            idx++;
            list.Add(new UsageRecord(
                TimestampUtc: DateTimeOffset.FromUnixTimeSeconds(b.HourBucketUnixSec),
                Tool: b.Tool,
                Family: b.Family,
                RawModelId: b.RawModelId,
                CanonicalModelName: b.CanonicalModelName,
                ProjectName: b.ProjectName,
                UncachedInputTokens: b.UncachedInputTokens,
                CacheReadTokens: b.CacheReadTokens,
                OutputTokens: b.OutputTokens,
                RequestCount: b.RequestCount,
                ExactCostUsd: b.ExactCostUsd,
                EstimatedCostUsd: b.EstimatedCostUsd,
                Provenance: b.Provenance,
                SourceId: string.IsNullOrEmpty(b.SourceId)
                    ? $"{sourcePrefix}:{b.HourBucketUnixSec}:{b.RawModelId}:{b.ProjectName}:{idx}"
                    : b.SourceId));
        }
        return list;
    }

    public static long ToHourBucketUnixSec(DateTimeOffset ts)
    {
        long sec = ts.ToUnixTimeSeconds();
        return sec - ((sec % 3600 + 3600) % 3600);
    }

    private sealed record CacheEnvelope(int Version, List<CachedFileEntry>? Entries);
}
