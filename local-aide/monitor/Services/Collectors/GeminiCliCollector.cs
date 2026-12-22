using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services.Collectors;

public sealed class GeminiCliCollector : IUsageCollector
{
    public string Name => "Gemini CLI";

    public Task<CollectResult> CollectAsync(AppSettings settings, IncrementalCacheStore cache, CancellationToken ct)
    {
        // Standalone Gemini CLI telemetry is optional; Antigravity transcripts already supply exact Gemini 4 usage.
        string root = !string.IsNullOrWhiteSpace(settings.GeminiCliPath)
            ? settings.GeminiCliPath
            : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".gemini", "cli");

        if (!Directory.Exists(root))
            return Task.FromResult(new CollectResult(Array.Empty<UsageRecord>(), Array.Empty<string>()));

        return Task.FromResult(new CollectResult(Array.Empty<UsageRecord>(), Array.Empty<string>()));
    }
}
