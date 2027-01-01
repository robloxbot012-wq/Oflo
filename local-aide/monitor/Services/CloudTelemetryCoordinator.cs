using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services.Collectors;

namespace LocalAideMonitor.Services;

public sealed class CloudTelemetryCoordinator : IDisposable
{
    private readonly SettingsStore _settingsStore;
    private readonly IncrementalCacheStore _cache;
    private readonly IReadOnlyList<IUsageCollector> _collectors;
    private readonly OfloConfigStore _ofloConfigStore;
    private readonly object _gate = new();
    private readonly SemaphoreSlim _refreshGate = new(1, 1);
    private CancellationTokenSource? _cts;
    private CloudDashboardSnapshot _latest = CloudDashboardSnapshot.Empty;

    public event Action<CloudDashboardSnapshot>? SnapshotUpdated;

    public CloudTelemetryCoordinator(
        SettingsStore settingsStore,
        IncrementalCacheStore? cache = null,
        IReadOnlyList<IUsageCollector>? collectors = null,
        OfloConfigStore? ofloConfigStore = null)
    {
        _settingsStore = settingsStore;
        _ofloConfigStore = ofloConfigStore ?? new OfloConfigStore(settingsStore.StateDir);
        _cache = cache ?? new IncrementalCacheStore(settingsStore.StateDir);
        _collectors = collectors ?? CreateDefaultCollectors(_settingsStore, _ofloConfigStore);
    }

    public static IReadOnlyList<IUsageCollector> CreateDefaultCollectors(
        SettingsStore settingsStore,
        OfloConfigStore? ofloConfigStore = null,
        ModelPricingService? pricingService = null)
    {
        var cfgStore = ofloConfigStore ?? new OfloConfigStore(settingsStore.StateDir);
        var registry = new HarnessRegistryService(cfgStore);
        var pricing = pricingService ?? new ModelPricingService(settingsStore.StateDir);
        return new IUsageCollector[]
        {
            new LocalAideUsageAdapter(),
            new AntigravityCollector(),
            new GeminiCliCollector(),
            new DeclarativeHarnessUsageCollector(registry, pricing)
        };
    }

    public CloudDashboardSnapshot Latest
    {
        get { lock (_gate) return _latest; }
    }

    public void Start()
    {
        CancellationToken ct;
        lock (_gate)
        {
            if (_cts != null) return;
            _cts = new CancellationTokenSource();
            ct = _cts.Token;
        }

        _ = Task.Run(async () =>
        {
            try
            {
                await RefreshAsync(ct);
                while (!ct.IsCancellationRequested)
                {
                    int intervalSec = Math.Max(15, _settingsStore.LoadSettings().CloudRefreshIntervalSeconds);
                    await Task.Delay(TimeSpan.FromSeconds(intervalSec), ct).ConfigureAwait(false);
                    await RefreshAsync(ct);
                }
            }
            catch (OperationCanceledException)
            {
            }
            catch (Exception ex)
            {
                Trace.WriteLine($"[CloudTelemetryCoordinator] Background refresh loop terminated unexpectedly: {ex}");
            }
        }, ct);
    }

    public async Task<CloudDashboardSnapshot> RefreshAsync(CancellationToken ct = default)
    {
        await _refreshGate.WaitAsync(ct);
        try
        {
            var sw = Stopwatch.StartNew();
            var settings = _settingsStore.LoadSettings();
            var allRecords = new List<UsageRecord>(512);
            var allWarnings = new List<string>();

            var optedOut = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            try
            {
                var cfg = _ofloConfigStore.Load();
                foreach (var h in cfg.OptedOutHarnesses ?? new List<string>())
                {
                    if (!string.IsNullOrWhiteSpace(h))
                        optedOut.Add(h.Trim().ToLowerInvariant());
                }
            }
            catch (Exception ex)
            {
                Trace.WriteLine($"[CloudTelemetryCoordinator] Failed to load opted-out harnesses: {ex.Message}");
            }

            foreach (var collector in _collectors)
            {
                ct.ThrowIfCancellationRequested();
                if (collector is AntigravityCollector && optedOut.Contains("antigravity"))
                    continue;
                if (collector is GeminiCliCollector && optedOut.Contains("gemini-cli"))
                    continue;
                try
                {
                    var res = await collector.CollectAsync(settings, _cache, ct);
                    allRecords.AddRange(res.Records);
                    allWarnings.AddRange(res.Warnings);
                }
                catch (OperationCanceledException) { throw; }
                catch (Exception ex)
                {
                    allWarnings.Add($"{collector.Name}: {ex.Message}");
                }
            }

            _cache.Save();
            sw.Stop();

            var snapshot = UsageAggregator.Aggregate(
                allRecords,
                settings,
                DateTimeOffset.UtcNow,
                allWarnings,
                sw.ElapsedMilliseconds);

            lock (_gate) _latest = snapshot;
            SnapshotUpdated?.Invoke(snapshot);
            return snapshot;
        }
        finally
        {
            _refreshGate.Release();
        }
    }

    public void ClearCache()
    {
        _cache.Clear();
        foreach (var collector in _collectors)
        {
            if (collector is DeclarativeHarnessUsageCollector decl)
                decl.ClearCache();
        }
    }

    public void Dispose()
    {
        CancellationTokenSource? cts;
        lock (_gate)
        {
            cts = _cts;
            _cts = null;
        }
        cts?.Cancel();
        cts?.Dispose();
    }
}
