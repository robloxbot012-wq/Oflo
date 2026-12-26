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
            return _events.AsEnumerable().Reverse().Take(Math.Max(1, maxCount)).ToList();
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
                    Caller = (ev.Caller ?? "").Trim(),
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
            if (!string.IsNullOrWhiteSpace(ev.Caller)) job.Caller = ev.Caller.Trim();
            if (!string.IsNullOrWhiteSpace(ev.CallerModel)) job.CallerModel = ev.CallerModel.Trim();
            if (!string.IsNullOrWhiteSpace(ev.CallerChatId)) job.CallerChatId = ev.CallerChatId.Trim();
        }
    }

    public void RecordTick(string jobId, double liveTps, string? summary = null)
    {
        RecordTick(new TelemetryEvent { JobId = jobId, TokensPerSec = liveTps, Summary = summary ?? "" });
    }

    public void SampleTick(GpuInfo gpu)
    {
        lock (_lock)
        {
            var now = DateTime.UtcNow;
            double liveTps = _activeJobs.Values.Sum(j => j.LiveTps);
            if (liveTps <= 0.05)
            {
                var last = _events.LastOrDefault(e => e.TokensPerSec > 0.1);
                if (last != null && DateTimeOffset.TryParse(last.Ts, out var dto) && (now - dto.UtcDateTime).TotalSeconds <= 2.5)
                {
                    liveTps = last.TokensPerSec;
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
                Slot = ev.Slot,
                SourceHost = string.IsNullOrWhiteSpace(ev.SourceHost) ? Environment.MachineName : ev.SourceHost,
                Caller = (ev.Caller ?? "").Trim(),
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
        lock (_lock)
        {
            if (_activeJobs.TryGetValue(ev.JobId, out var prevJob))
            {
                if (string.IsNullOrWhiteSpace(ev.Caller) && !string.IsNullOrWhiteSpace(prevJob.Caller))
                    ev.Caller = prevJob.Caller;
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

            var key = $"{ev.JobId}|{ev.Ts}|{ev.Mode}";
            if (_seenKeys.Add(key))
            {
                _events.Add(ev);
                if (persistToDisk)
                {
                    try
                    {
                        AppendLineUtf8NoBomWithRetry(_telemetryPath, JsonSerializer.Serialize(ev) + "\n");
                        _lastTelemetryFileLen = new FileInfo(_telemetryPath).Length;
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

    public static bool IsCountableForSavings(TelemetryEvent ev)
    {
        if (ev == null) return false;
        if (ev.Synthetic) return false;

        var status = (ev.Status ?? "done").Trim();
        if (string.IsNullOrEmpty(status)) return true;

        if (status.Contains("error", StringComparison.OrdinalIgnoreCase) ||
            status.Contains("fail", StringComparison.OrdinalIgnoreCase) ||
            status.Contains("fallback", StringComparison.OrdinalIgnoreCase) ||
            status.Contains("timeout", StringComparison.OrdinalIgnoreCase) ||
            status.Contains("cancel", StringComparison.OrdinalIgnoreCase) ||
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
            if (File.Exists(_telemetryPath))
            {
                var len = new FileInfo(_telemetryPath).Length;
                if (len != _lastTelemetryFileLen)
                {
                    long prevLen = _lastTelemetryFileLen;
                    bool incremental = len > prevLen && prevLen > 0;
                    if (!incremental && len < prevLen)
                    {
                        _seenKeys.Clear();
                        _events.Clear();
                    }
                    _lastTelemetryFileLen = len;
                    try
                    {
                        using var fs = new FileStream(_telemetryPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
                        if (incremental)
                            fs.Seek(prevLen, SeekOrigin.Begin);
                        using var sr = new StreamReader(fs, Utf8NoBom, detectEncodingFromByteOrderMarks: !incremental);
                        string? rawLine;
                        while ((rawLine = sr.ReadLine()) != null)
                        {
                            var line = StripUtf8Bom(rawLine).Trim();
                            if (string.IsNullOrWhiteSpace(line)) continue;
                            try
                            {
                                var ev = JsonSerializer.Deserialize<TelemetryEvent>(line);
                                if (ev == null) continue;
                                var key = $"{ev.JobId}|{ev.Ts}|{ev.Mode}";
                                if (_seenKeys.Add(key)) _events.Add(ev);
                            }
                            catch { }
                        }
                    }
                    catch { }
                }
            }

            // Only real measured telemetry.jsonl records are loaded (never estimated bytes/4 usage.log backfill)
        }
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

            var realEvents = _events.Where(e => !e.Synthetic).ToList();
            var tpsEvents = realEvents.Where(e => e.TokensPerSec > 0.1).ToList();
            var tpsHistory = _tpsSeries.ToList();
            var gpuHistory = _gpuSeries.ToList();
            var vramHistory = _vramSeries.ToList();
            int effectiveActive = Math.Max(activeList.Count, lockCount);
            double streamingTps = activeList.Sum(j => j.LiveTps);
            double lastTps = tpsEvents.Count > 0 ? Math.Round(tpsEvents[^1].TokensPerSec, 1) : 0;
            bool recentlyActive = tpsEvents.Count > 0 && DateTimeOffset.TryParse(tpsEvents[^1].Ts, out var lastDto) && (now - lastDto.UtcDateTime).TotalSeconds <= 2.5;
            double currentTps = streamingTps > 0.1 ? Math.Round(streamingTps, 1) : (recentlyActive ? lastTps : 0);
            double avgTps = tpsEvents.Count > 0 ? Math.Round(tpsEvents.Average(e => e.TokensPerSec), 1) : 0;
            double peakTps = Math.Max(tpsEvents.Count > 0 ? Math.Round(tpsEvents.Max(e => e.TokensPerSec), 1) : 0, tpsHistory.Count > 0 ? tpsHistory.Max() : 0);

            var todayUtc8 = now.AddHours(8).Date;
            long todaySaved = 0;
            long totalSaved = 0;
            int cacheHits = 0;
            var modeMap = new Dictionary<string, (int count, long saved)>(StringComparer.OrdinalIgnoreCase);

            foreach (var ev in realEvents)
            {
                long saved = ComputeNetCloudTokensSaved(ev);
                totalSaved += saved;
                if (ev.CacheHit) cacheHits++;
                if (saved > 0 && DateTimeOffset.TryParse(ev.Ts, out var dto) && dto.ToOffset(TimeSpan.FromHours(8)).Date == todayUtc8)
                    todaySaved += saved;

                var m = string.IsNullOrWhiteSpace(ev.Mode) ? "prompt" : ev.Mode;
                if (!modeMap.TryGetValue(m, out var cur)) cur = (0, 0);
                modeMap[m] = (cur.count + 1, cur.saved + saved);
            }

            int totalCalls = realEvents.Count;
            double hitRate = totalCalls > 0 ? Math.Round((cacheHits * 100.0) / totalCalls, 1) : 0;

            return new StatsSnapshot
            {
                GeneratedUtc = now,
                Source = source,
                SourceKind = SnapshotSourceKind.Local,
                ServerOnline = serverOnline,
                QuietHours = false,
                ServerHost = serverHost,
                MaxSlots = ResolveConfiguredMaxSlots(),
                ActiveSlots = Math.Max(activeList.Count, lockCount),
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
                ModeBreakdown = modeMap
                    .OrderByDescending(kv => kv.Value.count)
                    .Take(8)
                    .Select(kv => new ModeStat { Mode = kv.Key, Count = kv.Value.count, TokensSaved = kv.Value.saved })
                    .ToList(),
                RecentJobs = realEvents.AsEnumerable().Reverse().Take(40).ToList()
            };
        }
    }
}
