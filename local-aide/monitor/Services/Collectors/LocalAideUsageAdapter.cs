using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services.Collectors;

public sealed class LocalAideUsageAdapter : IUsageCollector
{
    private readonly string _telemetryPath;

    public LocalAideUsageAdapter(string? telemetryPath = null)
    {
        _telemetryPath = telemetryPath ?? Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
            "local-aide", "state", "telemetry.jsonl");
    }

    public string Name => "Local-Aide";

    public Task<CollectResult> CollectAsync(AppSettings settings, IncrementalCacheStore cache, CancellationToken ct)
    {
        var records = new List<UsageRecord>();
        var warnings = new List<string>();

        if (!File.Exists(_telemetryPath))
            return Task.FromResult(new CollectResult(records, warnings));

        try
        {
            var fi = new FileInfo(_telemetryPath);
            if (cache.TryGetFresh(_telemetryPath, fi.LastWriteTimeUtc.Ticks, fi.Length, out var cached))
            {
                return Task.FromResult(new CollectResult(
                    IncrementalCacheStore.MaterializeRecords(cached, "la-cache"),
                    warnings));
            }

            var buckets = new Dictionary<(long Hour, string Model, bool CacheHit), BucketAcc>();
            using var fs = new FileStream(_telemetryPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            using var sr = new StreamReader(fs, new UTF8Encoding(false), detectEncodingFromByteOrderMarks: true);

            string? rawLine;
            while ((rawLine = sr.ReadLine()) != null)
            {
                ct.ThrowIfCancellationRequested();
                var line = TelemetryStore.StripUtf8Bom(rawLine).Trim();
                if (string.IsNullOrWhiteSpace(line)) continue;
                try
                {
                    var ev = JsonSerializer.Deserialize<TelemetryEvent>(line);
                    if (ev == null) continue;
                    if (!TelemetryStore.IsCountableForSavings(ev))
                        continue;

                    if (!DateTimeOffset.TryParse(ev.Ts, CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal, out var ts))
                        continue;

                    string model = string.IsNullOrWhiteSpace(ev.Model) ? "qwen4-35b-a3b:iq4xs" : ev.Model;
                    bool cacheHit = ev.CacheHit;

                    long hour = IncrementalCacheStore.ToHourBucketUnixSec(ts);
                    var key = (hour, model, cacheHit);
                    if (!buckets.TryGetValue(key, out var acc))
                    {
                        acc = new BucketAcc();
                        buckets[key] = acc;
                    }

                    bool isV2 = ev.SchemaVersion >= 2
                        || ev.NetCloudTokensSaved.HasValue
                        || ev.UniqueContextTokens.HasValue
                        || ev.ReturnedCloudTokens.HasValue
                        || ev.RawPromptTokens.HasValue
                        || ev.CachedKvTokens.HasValue;

                    if (isV2)
                    {
                        // Honest Telemetry v2: count strictly net cloud tokens saved without double-counting KV repeats or returned cloud tokens.
                        long netSaved = TelemetryStore.ComputeNetCloudTokensSaved(ev);
                        if (cacheHit) acc.CacheRead += netSaved;
                        else acc.UncachedIn += netSaved;
                    }
                    else
                    {
                        // Legacy v1 compatibility: never double-count cache hits (promptTokens move into CacheReadTokens when cacheHit == true).
                        if (cacheHit) acc.CacheRead += Math.Max(0, ev.PromptTokens);
                        else acc.UncachedIn += Math.Max(0, ev.PromptTokens);
                        acc.Output += Math.Max(0, ev.CompletionTokens);
                    }
                    acc.Requests++;
                }
                catch
                {
                }
            }

            var cachedBuckets = new List<CachedFileBucket>(buckets.Count);
            foreach (var (key, acc) in buckets)
            {
                var (family, canonical) = ModelNormalizer.Normalize(key.Model, AiTool.LocalAide);
                cachedBuckets.Add(new CachedFileBucket(
                    HourBucketUnixSec: key.Hour,
                    Tool: AiTool.LocalAide,
                    Family: family,
                    RawModelId: key.Model,
                    CanonicalModelName: canonical,
                    ProjectName: "Local-Aide",
                    UncachedInputTokens: acc.UncachedIn,
                    CacheReadTokens: acc.CacheRead,
                    OutputTokens: acc.Output,
                    RequestCount: acc.Requests,
                    ExactCostUsd: 0m,
                    EstimatedCostUsd: 0m,
                    Provenance: DataProvenance.Exact)
                {
                    SourceId = $"la:{key.Hour}:{key.Model}:{(key.CacheHit ? 1 : 0)}"
                });
            }

            cache.Put(_telemetryPath, fi.LastWriteTimeUtc.Ticks, fi.Length, cachedBuckets);
            records.AddRange(IncrementalCacheStore.MaterializeRecords(cachedBuckets, "la"));
        }
        catch (OperationCanceledException) { throw; }
        catch (Exception ex)
        {
            warnings.Add($"Local-Aide telemetry scan error: {ex.Message}");
        }

        return Task.FromResult(new CollectResult(records, warnings));
    }

    private sealed class BucketAcc
    {
        public long UncachedIn;
        public long CacheRead;
        public long Output;
        public int Requests;
    }
}
