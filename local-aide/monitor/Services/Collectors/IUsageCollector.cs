using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services.Collectors;

public sealed record CollectResult(
    IReadOnlyList<UsageRecord> Records,
    IReadOnlyList<string> Warnings);

public interface IUsageCollector
{
    string Name { get; }
    Task<CollectResult> CollectAsync(
        AppSettings settings,
        IncrementalCacheStore cache,
        CancellationToken ct);
}
