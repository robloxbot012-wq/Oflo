using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

public sealed class TelemetryStore
{
    private readonly object _lock = new();
    private readonly string _stateDir;
    private readonly string _telemetryPath;
    private readonly string _usageLogPath;
    private readonly string _slotsDir;
    private readonly ModelPricingService _pricingService;

    private readonly Dictionary<string, ActiveJob> _activeJobs = new();
    private readonly List<TelemetryEvent> _events = new();
    private readonly HashSet<string> _seenKeys = new();
    private readonly Queue<double> _tpsSeries = new();
    private readonly Queue<double> _gpuSeries = new();
    private readonly Queue<double> _vramSeries = new();
    private const int SeriesCapacity = 120;
    private long _lastTelemetryFileLen = -1;
    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

    private TelemetryEvent? _lastNonZeroTpsEvent;
    private DateTime? _lastNonZeroTpsUtc;
    private TelemetryEvent? _lastRealNonZeroTpsEvent;
    private DateTime? _lastRealNonZeroTpsUtc;
    private double _externalLiveTps;
    private DateTime _externalLiveTpsUtc = DateTime.MinValue;
    private int _externalActiveSlots;
    private int _realEventCount;
    private int _realTpsCount;
    private double _realTpsSum;
    private double _realCompletionTokensSum;
    private double _realEvalSecondsSum;
    private double _realTpsPeak;
    private long _totalTokensSaved;
    private int _realCacheHits;
    private readonly Dictionary<string, (int count, long saved)> _modeStats = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<DateTime, long> _savedByLocalDate = new();

    private void ResetAggregatesLocked()
    {
        _seenKeys.Clear();
        _events.Clear();
        _lastNonZeroTpsEvent = null;
        _lastNonZeroTpsUtc = null;
        _lastRealNonZeroTpsEvent = null;
        _lastRealNonZeroTpsUtc = null;
        _realEventCount = 0;
        _realTpsCount = 0;
        _realTpsSum = 0;
        _realCompletionTokensSum = 0;
        _realEvalSecondsSum = 0;
        _realTpsPeak = 0;
        _totalTokensSaved = 0;
        _realCacheHits = 0;
        _modeStats.Clear();
        _savedByLocalDate.Clear();
    }

    private void IngestEventLocked(TelemetryEvent ev)
    {
        _events.Add(ev);

        bool hasTs = DateTimeOffset.TryParse(ev.Ts, out var dto);
        DateTime? parsedUtc = hasTs ? dto.UtcDateTime : null;

        if (ev.TokensPerSec > 0.1)
        {
            _lastNonZeroTpsEvent = ev;
            _lastNonZeroTpsUtc = parsedUtc;
        }

        if (ev.Synthetic)
            return;

        _realEventCount++;

        if (ev.TokensPerSec > 0.1)
        {
            _realTpsCount++;
            _realTpsSum += ev.TokensPerSec;
            if (ev.CompletionTokens > 0)
            {
                _realCompletionTokensSum += ev.CompletionTokens;
                _realEvalSecondsSum += ev.CompletionTokens / ev.TokensPerSec;
            }
            if (ev.TokensPerSec > _realTpsPeak)
                _realTpsPeak = ev.TokensPerSec;
            _lastRealNonZeroTpsEvent = ev;
            _lastRealNonZeroTpsUtc = parsedUtc;
        }
        else if (ev.CompletionTokens > 0 && ev.DurationMs > 0)
        {
            double evalSec = ev.DurationMs / 1000.0;
            if (evalSec > 0.001)
            {
                _realCompletionTokensSum += ev.CompletionTokens;
                _realEvalSecondsSum += evalSec;
            }
        }

        long saved = ComputeNetCloudTokensSaved(ev);
        _totalTokensSaved += saved;
        if (ev.CacheHit && IsCountableForSavings(ev))
            _realCacheHits++;

        if (saved > 0 && hasTs)
        {
            var localDate = TimeZoneInfo.ConvertTime(dto, TimeZoneInfo.Local).Date;
            _savedByLocalDate[localDate] = _savedByLocalDate.TryGetValue(localDate, out var existing)
                ? existing + saved
                : saved;
        }

        var mode = string.IsNullOrWhiteSpace(ev.Mode) ? "prompt" : ev.Mode;
        if (!_modeStats.TryGetValue(mode, out var cur)) cur = (0, 0);
        _modeStats[mode] = (cur.count + 1, cur.saved + saved);
    }

    internal int ActiveJobCount
    {
        get
        {
            lock (_lock)
            {
                var now = DateTime.UtcNow;
                return _activeJobs.Values.Count(j => (now - j.StartedUtc).TotalMinutes <= 15);
            }
        }
    }

    public TelemetryStore(string stateDir, ModelPricingService? pricingService = null)
    {
        _stateDir = stateDir;
        _telemetryPath = Path.Combine(stateDir, "telemetry.jsonl");
        _usageLogPath = Path.Combine(stateDir, "usage.log");
        _slotsDir = Path.Combine(stateDir, "slots");
        _pricingService = pricingService ?? new ModelPricingService(stateDir);
        Directory.CreateDirectory(stateDir);
        ReloadFromDisk();
    }

    public ModelPricingService PricingService => _pricingService;

    public IReadOnlyList<TelemetryEvent> GetRecentEventsSnapshot(int maxCount = 500)
    {
        lock (_lock)
        {
            int limit = Math.Max(1, maxCount);
            int take = Math.Min(limit, _events.Count);
            var result = new List<TelemetryEvent>(take);
            for (int i = _events.Count - 1; i >= _events.Count - take; i--)
            {
                result.Add(_events[i]);
            }
            return result;
        }
    }

    public void RecordTick(TelemetryEvent ev)
    {
        if (string.IsNullOrWhiteSpace(ev.JobId)) return;
        lock (_lock)
        {
            if (!_activeJobs.TryGetValue(ev.JobId, out var job))
            {
                job = new ActiveJob
                {
                    JobId = ev.JobId,
                    Slot = ev.Slot > 0 ? ev.Slot : 1,
                    SourceHost = string.IsNullOrWhiteSpace(ev.SourceHost) ? Environment.MachineName : ev.SourceHost,
                    Caller = ResolveCaller(ev),
                    CallerModel = (ev.CallerModel ?? "").Trim(),
                    CallerChatId = (ev.CallerChatId ?? "").Trim(),
                    Mode = string.IsNullOrWhiteSpace(ev.Mode) ? "prompt" : ev.Mode,
                    Summary = string.IsNullOrWhiteSpace(ev.Summary) ? "Running local task..." : ev.Summary,
                    StartedUtc = DateTime.UtcNow
                };
                _activeJobs[ev.JobId] = job;
            }
            job.LiveTps = Math.Max(0, Math.Round(ev.TokensPerSec, 1));
            if (!string.IsNullOrWhiteSpace(ev.Summary)) job.Summary = ev.Summary;
            if (ev.Slot > 0) job.Slot = ev.Slot;
            string tickCaller = ResolveCaller(ev);
            if (!string.IsNullOrWhiteSpace(tickCaller)) job.Caller = tickCaller;
            if (!string.IsNullOrWhiteSpace(ev.CallerModel)) job.CallerModel = ev.CallerModel.Trim();
            if (!string.IsNullOrWhiteSpace(ev.CallerChatId)) job.CallerChatId = ev.CallerChatId.Trim();
        }
    }

    public void RecordTick(string jobId, double liveTps, string? summary = null)
    {
        RecordTick(new TelemetryEvent { JobId = jobId, TokensPerSec = liveTps, Summary = summary ?? "" });
    }

    public void RecordExternalLiveTps(double liveTps, int activeRequests)
    {
        lock (_lock)
        {
            var now = DateTime.UtcNow;
            double clamped = double.IsFinite(liveTps) && liveTps > 0 ? Math.Round(liveTps, 1) : 0;
            _externalLiveTps = clamped;
            _externalLiveTpsUtc = now;
            _externalActiveSlots = Math.Max(0, activeRequests);
            if (clamped > 0.1)
            {
                // Live 1s poll updates CurrentLiveTps / PeakTps ONLY — never pollutes weighted completed-job AvgTps!
                _realTpsPeak = Math.Max(_realTpsPeak, clamped);
            }
        }
    }

    public void SampleTick(GpuInfo gpu)
    {
        lock (_lock)
        {
            var now = DateTime.UtcNow;
            double liveTps = 0;
            foreach (var job in _activeJobs.Values)
            {
                liveTps += job.LiveTps;
            }
            if ((now - _externalLiveTpsUtc).TotalSeconds <= 4.0 && _externalLiveTps > liveTps)
            {
                liveTps = _externalLiveTps;
            }
            if (liveTps <= 0.05 && _lastNonZeroTpsEvent != null && _lastNonZeroTpsUtc.HasValue)
            {
                if ((now - _lastNonZeroTpsUtc.Value).TotalSeconds <= 2.5)
                {
                    liveTps = _lastNonZeroTpsEvent.TokensPerSec;
                }
            }
            EnqueueCapped(_tpsSeries, Math.Round(liveTps, 1));
            EnqueueCapped(_gpuSeries, gpu.Available ? gpu.UtilizationPct : 0);
            double vramPct = (gpu.Available && gpu.VramTotalMb > 0) ? Math.Round(gpu.VramUsedMb * 100.0 / gpu.VramTotalMb, 1) : 0;
            EnqueueCapped(_vramSeries, vramPct);
        }
    }

    private static void EnqueueCapped(Queue<double> q, double val)
    {
        q.Enqueue(val);
        while (q.Count > SeriesCapacity) q.Dequeue();
    }

    public void RecordStart(TelemetryEvent ev)
    {
        if (string.IsNullOrWhiteSpace(ev.JobId)) ev.JobId = Guid.NewGuid().ToString("N")[..12];
        lock (_lock)
        {
            _activeJobs[ev.JobId] = new ActiveJob
            {
                JobId = ev.JobId,
                Slot = ev.Slot > 0 ? ev.Slot : 1,
                SourceHost = string.IsNullOrWhiteSpace(ev.SourceHost) ? Environment.MachineName : ev.SourceHost,
                Caller = ResolveCaller(ev),
                CallerModel = (ev.CallerModel ?? "").Trim(),
                CallerChatId = (ev.CallerChatId ?? "").Trim(),
                Mode = string.IsNullOrWhiteSpace(ev.Mode) ? "prompt" : ev.Mode,
                Summary = string.IsNullOrWhiteSpace(ev.Summary) ? "Running local task..." : ev.Summary,
                StartedUtc = DateTime.UtcNow
            };
        }
    }

    public void RecordFinish(TelemetryEvent ev, bool persistToDisk)
    {
        if (string.IsNullOrWhiteSpace(ev.Ts)) ev.Ts = DateTimeOffset.UtcNow.ToString("o");
        if (string.IsNullOrWhiteSpace(ev.JobId)) ev.JobId = Guid.NewGuid().ToString("N")[..12];
        if (string.IsNullOrWhiteSpace(ev.CallerHarness) && !string.IsNullOrWhiteSpace(ev.Caller))
            ev.CallerHarness = ev.Caller;
        if (string.IsNullOrWhiteSpace(ev.Caller) && !string.IsNullOrWhiteSpace(ev.CallerHarness))
            ev.Caller = ev.CallerHarness;
        lock (_lock)
        {
            if (_activeJobs.TryGetValue(ev.JobId, out var prevJob))
            {
                if (string.IsNullOrWhiteSpace(ev.Caller) && !string.IsNullOrWhiteSpace(prevJob.Caller))
                    ev.Caller = prevJob.Caller;
                if (string.IsNullOrWhiteSpace(ev.CallerHarness) && !string.IsNullOrWhiteSpace(prevJob.Caller))
                    ev.CallerHarness = prevJob.Caller;
                if (string.IsNullOrWhiteSpace(ev.CallerModel) && !string.IsNullOrWhiteSpace(prevJob.CallerModel))
                    ev.CallerModel = prevJob.CallerModel;
                if (string.IsNullOrWhiteSpace(ev.CallerChatId) && !string.IsNullOrWhiteSpace(prevJob.CallerChatId))
                    ev.CallerChatId = prevJob.CallerChatId;
            }
            _activeJobs.Remove(ev.JobId);

            if (!string.IsNullOrWhiteSpace(ev.CallerModel))
            {
                _pricingService.StampTelemetryEvent(ev);
            }
            if (!IsCountableForSavings(ev))
            {
                ev.NetCloudTokensSaved = 0;
                ev.AvoidedCloudUsd = 0m;
            }

            var key = $"{ev.JobId}|{ev.Ts}|{ev.Mode}";
            if (_seenKeys.Add(key))
            {
                IngestEventLocked(ev);
                if (persistToDisk)
                {
                    try
                    {
                        // Leave _lastTelemetryFileLen unchanged so ReloadFromDisk still
                        // ingests concurrent appends written by other processes.
                        AppendLineUtf8NoBomWithRetry(_telemetryPath, JsonSerializer.Serialize(ev) + "\n");
                    }
                    catch { }
                }
            }
        }
    }

    internal static void AppendLineUtf8NoBomWithRetry(string path, string lineWithNewline, int maxAttempts = 5)
    {
        var dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        var bytes = Utf8NoBom.GetBytes(lineWithNewline);
        for (int attempt = 0; attempt < maxAttempts; attempt++)
        {
            try
            {
                using var fs = new FileStream(path, FileMode.Append, FileAccess.Write, FileShare.ReadWrite | FileShare.Delete);
                fs.Write(bytes, 0, bytes.Length);
                fs.Flush();
                return;
            }
            catch (IOException) when (attempt + 1 < maxAttempts)
            {
                Thread.Sleep(15 * (1 << attempt));
            }
        }
    }

    internal static string StripUtf8Bom(string line)
    {
        if (string.IsNullOrEmpty(line)) return "";
        return line.TrimStart('\uFEFF');
    }

    private static readonly HashSet<string> NonCountableSavingsModes = new(StringComparer.OrdinalIgnoreCase)
    {
        "prompt-translator", "prompt_translator", "route", "routing", "triage-decision",
        "classify", "calibration", "health-probe", "auto-route", "project_guide",
        "project-guide", "graphify-enrich", "cues-enrich", "cues-sidecar",
        "graphify-index", "session-track", "self-test", "bench", "eval-ab"
    };

    internal static string ResolveCaller(TelemetryEvent ev)
    {
        if (ev == null) return "";
        if (!string.IsNullOrWhiteSpace(ev.CallerHarness)) return ev.CallerHarness.Trim();
        return (ev.Caller ?? "").Trim();
    }

    public static bool IsCountableForSavings(TelemetryEvent ev)
    {
        if (ev == null) return false;
        if (ev.Synthetic || ev.PluginOverhead) return false;
        if (string.Equals((ev.Model ?? "").Trim(), "triage-direct", StringComparison.OrdinalIgnoreCase))
            return false;

        var mode = (ev.Mode ?? "").Trim();
        if (NonCountableSavingsModes.Contains(mode))
            return false;

        var status = (ev.Status ?? "done").Trim();
        if (string.IsNullOrEmpty(status)) return true;

        if (status.Contains("error", StringComparison.OrdinalIgnoreCase) ||
            status.Contains("fail", StringComparison.OrdinalIgnoreCase) ||
            status.Contains("fallback", StringComparison.OrdinalIgnoreCase) ||
            status.Contains("timeout", StringComparison.OrdinalIgnoreCase) ||
            status.Contains("cancel", StringComparison.OrdinalIgnoreCase) ||
            status.Contains("escalat", StringComparison.OrdinalIgnoreCase) ||
            status.Contains("oscillat", StringComparison.OrdinalIgnoreCase) ||
            status.Equals("stopped", StringComparison.OrdinalIgnoreCase) ||
            status.Equals("bypass", StringComparison.OrdinalIgnoreCase) ||
            status.Equals("skipped", StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        return true;
    }

    public static long ComputeNetCloudTokensSaved(TelemetryEvent ev)
    {
        if (!IsCountableForSavings(ev)) return 0;

        if (ev.NetCloudTokensSaved.HasValue)
            return Math.Max(0L, ev.NetCloudTokensSaved.Value);

        bool hasV2Fields = ev.SchemaVersion >= 2
            || ev.UniqueContextTokens.HasValue
            || ev.ReturnedCloudTokens.HasValue
            || ev.RawPromptTokens.HasValue
            || ev.CachedKvTokens.HasValue;

        if (hasV2Fields)
        {
            long uniqueCtx;
            if (ev.UniqueContextTokens.HasValue)
            {
                uniqueCtx = Math.Max(0L, ev.UniqueContextTokens.Value);
            }
            else if (ev.RawPromptTokens.HasValue)
            {
                uniqueCtx = Math.Max(0L, ev.RawPromptTokens.Value - Math.Max(0L, ev.CachedKvTokens ?? 0L));
            }
            else
            {
                uniqueCtx = Math.Max(0L, ev.PromptTokens - Math.Max(0L, ev.CachedKvTokens ?? 0L));
            }

            long returned = Math.Max(0L, ev.ReturnedCloudTokens ?? ev.CompletionTokens);
            return Math.Max(0L, uniqueCtx - returned);
        }

        // Legacy v1 fallback: never add completionTokens (returned to cloud) on top of promptTokens.
        return Math.Max(0L, ev.PromptTokens - Math.Max(0L, ev.CompletionTokens));
    }

    private DateTime _cachedSlotsCfgMtimeUtc;
    private long _cachedSlotsCfgLen = -1;
    private int _cachedMaxSlots = 5;

    public void ReloadFromDisk()
    {
        lock (_lock)
        {
            if (!File.Exists(_telemetryPath))
                return;

            try
            {
                using var fs = new FileStream(_telemetryPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
                long len = fs.Length;
                if (len == _lastTelemetryFileLen)
                    return;

                if (_lastTelemetryFileLen < 0 || len < _lastTelemetryFileLen)
                {
                    ResetAggregatesLocked();
                    _lastTelemetryFileLen = 0;
                }

                fs.Seek(_lastTelemetryFileLen, SeekOrigin.Begin);
                using var ms = new MemoryStream();
                fs.CopyTo(ms);
                byte[] buf = ms.ToArray();
                int offset = 0;
                if (_lastTelemetryFileLen == 0 && buf.Length >= 3 && buf[0] == 0xEF && buf[1] == 0xBB && buf[2] == 0xBF)
                    offset = 3;

                int lineStart = offset;
                for (int i = offset; i < buf.Length; i++)
                {
                    if (buf[i] != (byte)'\n')
                        continue;

                    int lineLen = i - lineStart;
                    if (lineLen > 0 && buf[lineStart + lineLen - 1] == (byte)'\r')
                        lineLen--;
                    IngestTelemetryLineLocked(Utf8NoBom.GetString(buf, lineStart, lineLen));
                    lineStart = i + 1;
                }

                // Incomplete trailing line without '\n' stays unread until the writer finishes it.
                _lastTelemetryFileLen = _lastTelemetryFileLen + lineStart;
            }
            catch
            {
                // Keep the previous offset so the next poll retries the same unread bytes.
            }

            // Only real measured telemetry.jsonl records are loaded (never estimated bytes/4 usage.log backfill)
        }
    }

    private void IngestTelemetryLineLocked(string rawLine)
    {
        var line = StripUtf8Bom(rawLine).Trim();
        if (string.IsNullOrWhiteSpace(line)) return;
        try
        {
            var ev = JsonSerializer.Deserialize<TelemetryEvent>(line);
            if (ev == null) return;
            var key = $"{ev.JobId}|{ev.Ts}|{ev.Mode}";
            if (_seenKeys.Add(key)) IngestEventLocked(ev);
        }
        catch { }
    }

    private int ResolveConfiguredMaxSlots()
    {
        try
        {
            string ofloPath = Path.Combine(_stateDir, "oflo-config.json");
            if (File.Exists(ofloPath))
            {
                var fi = new FileInfo(ofloPath);
                if (fi.Length == _cachedSlotsCfgLen && fi.LastWriteTimeUtc == _cachedSlotsCfgMtimeUtc)
                    return _cachedMaxSlots;
                int slots = 5;
                using var doc = JsonDocument.Parse(StripUtf8Bom(File.ReadAllText(ofloPath, Encoding.UTF8)));
                if (doc.RootElement.TryGetProperty("slots", out var slotsEl) && slotsEl.ValueKind == JsonValueKind.Object)
                {
                    if (slotsEl.TryGetProperty("resolvedCount", out var rc) && rc.TryGetInt32(out int resolved) && resolved is >= 1 and <= 8)
                        slots = resolved;
                    else if (slotsEl.TryGetProperty("manualCount", out var mc) && mc.TryGetInt32(out int manual) && manual is >= 1 and <= 8)
                        slots = manual;
                }
                _cachedSlotsCfgLen = fi.Length;
                _cachedSlotsCfgMtimeUtc = fi.LastWriteTimeUtc;
                _cachedMaxSlots = slots;
                return slots;
            }
        }
        catch { }
        return 5;
    }

    public StatsSnapshot BuildSnapshot(string source, string serverHost, bool serverOnline, GpuInfo gpu, List<OllamaModelInfo> loadedModels)
    {
        ReloadFromDisk();
        lock (_lock)
        {
            var now = DateTime.UtcNow;
            foreach (var staleId in _activeJobs.Where(kv => (now - kv.Value.StartedUtc).TotalMinutes > 15).Select(kv => kv.Key).ToList())
                _activeJobs.Remove(staleId);

            var activeList = _activeJobs.Values
                .OrderBy(j => j.Slot)
                .Select(j => new ActiveJob
                {
                    JobId = j.JobId,
                    Slot = j.Slot,
                    SourceHost = j.SourceHost,
                    Caller = j.Caller,
                    CallerModel = j.CallerModel,
                    CallerChatId = j.CallerChatId,
                    Mode = j.Mode,
                    Summary = j.Summary,
                    StartedUtc = j.StartedUtc,
                    ElapsedSec = Math.Max(0, (int)(now - j.StartedUtc).TotalSeconds),
                    LiveTps = j.LiveTps
                })
                .ToList();

            // Also check slot lock files if activeJobs is empty
            int lockCount = 0;
            if (Directory.Exists(_slotsDir))
            {
                try { lockCount = Directory.GetFiles(_slotsDir, "slot-*.lock").Length; } catch { }
            }

            var tpsHistory = _tpsSeries.ToList();
            var gpuHistory = _gpuSeries.ToList();
            var vramHistory = _vramSeries.ToList();
            int extActive = (now - _externalLiveTpsUtc).TotalSeconds <= 4.0 ? _externalActiveSlots : 0;
            int effectiveActive = Math.Max(Math.Max(activeList.Count, lockCount), extActive);
            double streamingTps = activeList.Sum(j => j.LiveTps);
            if ((now - _externalLiveTpsUtc).TotalSeconds <= 4.0 && _externalLiveTps > streamingTps)
                streamingTps = _externalLiveTps;
            double lastTps = _lastRealNonZeroTpsEvent != null ? Math.Round(_lastRealNonZeroTpsEvent.TokensPerSec, 1) : 0;
            bool recentlyActive = _lastRealNonZeroTpsEvent != null
                && _lastRealNonZeroTpsUtc.HasValue
                && (now - _lastRealNonZeroTpsUtc.Value).TotalSeconds <= 2.5;
            double currentTps = streamingTps > 0.1 ? Math.Round(streamingTps, 1) : (recentlyActive ? lastTps : 0);
            double avgTps = _realEvalSecondsSum > 0.001
                ? Math.Round(_realCompletionTokensSum / _realEvalSecondsSum, 1)
                : (_realTpsCount > 0 ? Math.Round(_realTpsSum / _realTpsCount, 1) : 0);
            double peakTps = Math.Max(_realTpsPeak > 0.1 ? Math.Round(_realTpsPeak, 1) : 0, tpsHistory.Count > 0 ? tpsHistory.Max() : 0);

            var todayLocal = TimeZoneInfo.ConvertTime(DateTimeOffset.UtcNow, TimeZoneInfo.Local).Date;
            long todaySaved = _savedByLocalDate.TryGetValue(todayLocal, out var savedToday) ? savedToday : 0;
            long totalSaved = _totalTokensSaved;
            int cacheHits = _realCacheHits;
            int totalCalls = _realEventCount;
            double hitRate = totalCalls > 0 ? Math.Round((cacheHits * 100.0) / totalCalls, 1) : 0;

            var recentJobs = new List<TelemetryEvent>(Math.Min(40, totalCalls));
            for (int i = _events.Count - 1; i >= 0 && recentJobs.Count < 40; i--)
            {
                var ev = _events[i];
                if (!ev.Synthetic)
                {
                    recentJobs.Add(ev);
                }
            }

            return new StatsSnapshot
            {
                GeneratedUtc = now,
                Source = source,
                SourceKind = SnapshotSourceKind.Local,
                ServerOnline = serverOnline,
                QuietHours = false,
                ServerHost = serverHost,
                MaxSlots = ResolveConfiguredMaxSlots(),
                ActiveSlots = effectiveActive,
                CurrentTps = currentTps,
                AvgTps = avgTps,
                PeakTps = peakTps,
                TpsHistory = tpsHistory,
                GpuHistory = gpuHistory,
                VramHistory = vramHistory,
                TotalCalls = totalCalls,
                CacheHits = cacheHits,
                CacheHitRatePct = hitRate,
                TodayTokensSaved = todaySaved,
                TotalTokensSaved = totalSaved,
                Gpu = gpu,
                LoadedModels = loadedModels,
                ActiveJobs = activeList,
                ModeBreakdown = _modeStats
                    .OrderByDescending(kv => kv.Value.count)
                    .Take(8)
                    .Select(kv => new ModeStat { Mode = kv.Key, Count = kv.Value.count, TokensSaved = kv.Value.saved })
                    .ToList(),
                RecentJobs = recentJobs
            };
        }
    }
}
