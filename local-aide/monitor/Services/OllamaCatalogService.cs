using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

public sealed record ModelPullState(
    bool InProgress,
    string Tag,
    string StatusText,
    bool? Succeeded,
    string? Error,
    DateTimeOffset UpdatedUtc,
    long CompletedBytes = 0,
    long TotalBytes = 0,
    double ProgressPct = 0.0,
    double SpeedMbps = 0.0,
    string Phase = ""
);

/// <summary>
/// Enumerates every installed Ollama model directly from disk manifests and GGUF binary headers
/// (working even while ollama.exe is stopped so llama-server + jstack-router hold :11434),
/// and performs non-disruptive HTTP NDJSON streaming <c>/api/pull</c> on dedicated CPU-only port 11440
/// with async pipe draining and cancellation support.
/// </summary>
public sealed class OllamaCatalogService
{
    public const int PullDaemonPort = 11440; // Dedicated pull port; avoids :11434 router & :11439 training eval

    private readonly OfloConfigStore _configStore;
    private readonly object _pullLock = new();
    private readonly Queue<string> _daemonLogRing = new();
    private const int DaemonLogRingCapacity = 80;
    private CancellationTokenSource? _pullCts;
    private ModelPullState _pullState = new(false, "", "Idle", null, null, DateTimeOffset.UtcNow, 0, 0, 0, 0, "idle");

    /// <summary>
    /// Optional override for unit testing HTTP /api/pull NDJSON streaming directly against a mock server
    /// without spawning ollama.exe.
    /// </summary>
    internal string? PullApiBaseUrlOverride { get; set; }

    /// <summary>
    /// Optional override for unit testing executable validation &amp; ephemeral daemon pipe draining.
    /// </summary>
    internal Func<string?>? OllamaExeResolverOverride { get; set; }

    public OllamaCatalogService(OfloConfigStore configStore)
    {
        _configStore = configStore;
    }

    public ModelPullState GetPullState()
    {
        lock (_pullLock) return _pullState;
    }

    public IReadOnlyList<string> GetRecentDaemonLogs()
    {
        lock (_pullLock) return _daemonLogRing.ToArray();
    }

    public bool CancelPull()
    {
        lock (_pullLock)
        {
            if (!_pullState.InProgress || _pullCts == null) return false;
            try { _pullCts.Cancel(); } catch { }
            return true;
        }
    }

    public IReadOnlyList<OllamaModelDescriptor> ScanInstalledModels(long gpuTotalVramMb = 0, string? modelsDirOverride = null)
    {
        var cfg = _configStore.Load();
        string modelsRoot = !string.IsNullOrWhiteSpace(modelsDirOverride)
            ? modelsDirOverride
            : _configStore.ResolveDefaultOllamaModelsDir(cfg);

        string manifestsRoot = Path.Combine(modelsRoot, "manifests");
        string blobsRoot = Path.Combine(modelsRoot, "blobs");
        if (!Directory.Exists(manifestsRoot))
            return Array.Empty<OllamaModelDescriptor>();

        if (gpuTotalVramMb <= 0)
            gpuTotalVramMb = ProbeLocalGpuTotalVramMb();

        var results = new List<OllamaModelDescriptor>();
        foreach (string manifestPath in Directory.EnumerateFiles(manifestsRoot, "*", SearchOption.AllDirectories))
        {
            try
            {
                var desc = ParseManifestFile(manifestsRoot, blobsRoot, manifestPath, gpuTotalVramMb);
                if (desc != null) results.Add(desc);
            }
            catch { }
        }

        return results
            .OrderByDescending(m => m.Tag.Equals(cfg.ActiveModel.Tag, StringComparison.OrdinalIgnoreCase))
            .ThenBy(m => m.Tag, StringComparer.OrdinalIgnoreCase)
            .ToList();
    }

    public OllamaModelDescriptor? FindByTag(string tag, long gpuTotalVramMb = 0, string? modelsDirOverride = null)
    {
        if (string.IsNullOrWhiteSpace(tag)) return null;
        string needle = tag.Trim();
        var all = ScanInstalledModels(gpuTotalVramMb, modelsDirOverride);
        return all.FirstOrDefault(m => m.Tag.Equals(needle, StringComparison.OrdinalIgnoreCase))
            ?? all.FirstOrDefault(m => (m.Tag + ":latest").Equals(needle, StringComparison.OrdinalIgnoreCase)
                                    || m.Tag.Equals(needle + ":latest", StringComparison.OrdinalIgnoreCase));
    }

    public static OllamaModelDescriptor? ParseManifestFile(
        string manifestsRoot,
        string blobsRoot,
        string manifestPath,
        long gpuTotalVramMb)
    {
        string rel = Path.GetRelativePath(manifestsRoot, manifestPath).Replace('\\', '/');
        string tag = NormalizeTagFromRelativeManifestPath(rel);
        if (string.IsNullOrWhiteSpace(tag)) return null;

        using var doc = JsonDocument.Parse(File.ReadAllText(manifestPath));
        var root = doc.RootElement;
        if (!root.TryGetProperty("layers", out var layers) || layers.ValueKind != JsonValueKind.Array)
            return null;

        var shardPaths = new List<string>();
        var shardDigests = new List<string>();
        long totalBytes = 0;
        bool allPresent = true;

        foreach (var layer in layers.EnumerateArray())
        {
            string mediaType = layer.TryGetProperty("mediaType", out var mt) ? mt.GetString() ?? "" : "";
            if (!mediaType.Equals("application/vnd.ollama.image.model", StringComparison.OrdinalIgnoreCase))
                continue;

            string digest = layer.TryGetProperty("digest", out var dg) ? dg.GetString() ?? "" : "";
            if (string.IsNullOrWhiteSpace(digest)) continue;
            string blobName = digest.Replace(':', '-');
            string blobPath = Path.Combine(blobsRoot, blobName);
            shardDigests.Add(digest);
            shardPaths.Add(blobPath);

            if (File.Exists(blobPath))
            {
                totalBytes += new FileInfo(blobPath).Length;
            }
            else
            {
                allPresent = false;
                if (layer.TryGetProperty("size", out var sz) && sz.TryGetInt64(out long szVal))
                    totalBytes += szVal;
            }
        }

        if (shardDigests.Count == 0) return null;

        // Read optional OCI config blob for Ollama's model_family / file_type / model_type
        string cfgFamily = "";
        string cfgParamSize = "";
        string cfgQuant = "";
        string manifestDigest = shardDigests[0];
        if (root.TryGetProperty("config", out var cfgEl) && cfgEl.TryGetProperty("digest", out var cfgDig))
        {
            string cDig = cfgDig.GetString() ?? "";
            if (!string.IsNullOrWhiteSpace(cDig))
            {
                manifestDigest = cDig;
                string cfgBlobPath = Path.Combine(blobsRoot, cDig.Replace(':', '-'));
                if (File.Exists(cfgBlobPath))
                {
                    try
                    {
                        using var cDoc = JsonDocument.Parse(File.ReadAllText(cfgBlobPath));
                        var cRoot = cDoc.RootElement;
                        if (cRoot.TryGetProperty("model_family", out var mf)) cfgFamily = mf.GetString() ?? "";
                        if (cRoot.TryGetProperty("model_type", out var mp)) cfgParamSize = mp.GetString() ?? "";
                        if (cRoot.TryGetProperty("file_type", out var mq)) cfgQuant = mq.GetString() ?? "";
                    }
                    catch { }
                }
            }
        }

        // Streaming GGUF header inspection on first shard (fast seek over multi-MB tokenizers)
        GgufHeaderInfo? gguf = allPresent ? OllamaModelClassifier.ReadGgufHeader(shardPaths[0]) : null;
        var caps = OllamaModelClassifier.ClassifyModel(tag, gguf, allPresent);

        string family = !string.IsNullOrWhiteSpace(gguf?.Architecture) ? gguf!.Architecture
            : (!string.IsNullOrWhiteSpace(cfgFamily) ? cfgFamily : "unknown");
        string quant = !string.IsNullOrWhiteSpace(cfgQuant) ? cfgQuant
            : (!string.IsNullOrWhiteSpace(gguf?.Quantization) ? gguf!.Quantization : "GGUF");
        double paramB = OllamaModelClassifier.ParseParamBillionsFromTag(tag, totalBytes, quant);
        string paramSize = !string.IsNullOrWhiteSpace(cfgParamSize) ? cfgParamSize
            : (paramB > 0 ? $"{paramB:0.#}B" : "unknown");
        int nativeCtx = gguf?.ContextLength ?? 32768;

        var autoSlot = VramSlotCalculator.Calculate(
            totalBytes, gguf, gpuTotalVramMb,
            mode: SlotAllocationMode.Auto,
            manualCount: 4,
            kvCacheType: "q8_0");

        return new OllamaModelDescriptor(
            Tag: tag,
            Digest: manifestDigest,
            Family: family,
            ParamSize: paramSize,
            Quant: quant,
            SizeBytes: totalBytes,
            NativeContextLength: nativeCtx,
            ShardPaths: shardPaths.ToArray(),
            ShardDigests: shardDigests.ToArray(),
            Capabilities: caps,
            Gguf: gguf,
            AutoSlotPreview: autoSlot);
    }

    public static string NormalizeTagFromRelativeManifestPath(string relPath)
    {
        var parts = relPath.Split('/', StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length < 2) return "";
        // registry.ollama.ai/library/llama3.2/3b -> llama3.2:3b
        if (parts.Length == 4
            && parts[0].Equals("registry.ollama.ai", StringComparison.OrdinalIgnoreCase)
            && parts[1].Equals("library", StringComparison.OrdinalIgnoreCase))
        {
            return $"{parts[2]}:{parts[3]}";
        }
        // registry.ollama.ai/user/repo/tag -> user/repo:tag
        if (parts.Length == 4 && parts[0].Equals("registry.ollama.ai", StringComparison.OrdinalIgnoreCase))
        {
            return $"{parts[1]}/{parts[2]}:{parts[3]}";
        }
        string tag = parts[^1];
        string name = string.Join("/", parts[..^1]);
        return $"{name}:{tag}";
    }

    /// <summary>
    /// Pulls an Ollama model tag non-disruptively using an ephemeral CPU-only daemon on 127.0.0.1:11440
    /// (CUDA_VISIBLE_DEVICES="", OLLAMA_KEEP_ALIVE=0) and streams native HTTP POST /api/pull NDJSON
    /// so live :11434 inference and :11439 eval are untouched and stdout/stderr pipes never deadlock.
    /// </summary>
    public bool TryStartPullModel(string rawTag, out string error)
    {
        error = "";
        string tag = (rawTag ?? "").Trim();
        if (string.IsNullOrWhiteSpace(tag) || tag.Length > 120 || tag.Any(ch => char.IsWhiteSpace(ch) || ch == ';' || ch == '&' || ch == '|'))
        {
            error = "Invalid Ollama model tag.";
            return false;
        }

        // Upfront ollama.exe check when not targeting an injected test HTTP server
        string? ollamaExe = null;
        if (string.IsNullOrWhiteSpace(PullApiBaseUrlOverride))
        {
            ollamaExe = OllamaExeResolverOverride != null
                ? OllamaExeResolverOverride()
                : ResolveValidatedOllamaExe();
            if (string.IsNullOrWhiteSpace(ollamaExe))
            {
                error = "Ollama executable (ollama.exe) not found on PATH or standard install location. Install Ollama on the GPU Server PC to pull models.";
                UpdatePullStatus(false, tag, "Ollama not installed.", false, error, 0, 0, 0, 0, "error");
                return false;
            }
        }

        CancellationTokenSource cts;
        lock (_pullLock)
        {
            if (_pullState.InProgress)
            {
                error = $"Already pulling '{_pullState.Tag}'.";
                return false;
            }
            _daemonLogRing.Clear();
            _pullCts?.Dispose();
            cts = new CancellationTokenSource();
            _pullCts = cts;
            _pullState = new ModelPullState(true, tag, $"Starting isolated pull for {tag}...", null, null, DateTimeOffset.UtcNow, 0, 0, 0, 0, "starting");
        }

        _ = Task.Run(() => RunIsolatedPullAsync(tag, ollamaExe, cts.Token));
        return true;
    }

    internal async Task RunIsolatedPullAsync(string tag, string? ollamaExe, CancellationToken ct)
    {
        Process? daemon = null;
        try
        {
            string baseUrl;
            if (!string.IsNullOrWhiteSpace(PullApiBaseUrlOverride))
            {
                baseUrl = PullApiBaseUrlOverride!.TrimEnd('/');
            }
            else
            {
                string modelsDir = _configStore.ResolveDefaultOllamaModelsDir(_configStore.Load());
                string hostAddr = $"127.0.0.1:{PullDaemonPort}";
                baseUrl = $"http://{hostAddr}";

                var daemonPsi = new ProcessStartInfo
                {
                    FileName = ollamaExe!,
                    Arguments = "serve",
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true
                };
                daemonPsi.Environment["OLLAMA_HOST"] = hostAddr;
                daemonPsi.Environment["OLLAMA_MODELS"] = modelsDir;
                daemonPsi.Environment["OLLAMA_KEEP_ALIVE"] = "0";
                daemonPsi.Environment["CUDA_VISIBLE_DEVICES"] = "";

                daemon = Process.Start(daemonPsi)
                    ?? throw new InvalidOperationException("Failed to launch ephemeral Ollama pull daemon.");

                // Critical Bug 3 fix: asynchronously drain BOTH stdout and stderr into bounded ring buffer
                // so Windows 64 KB pipe buffers NEVER deadlock during long pulls.
                AttachDaemonPipeDrain(daemon);

                using var probeHttp = new HttpClient { Timeout = TimeSpan.FromSeconds(2) };
                bool ready = false;
                for (int i = 0; i < 40; i++)
                {
                    ct.ThrowIfCancellationRequested();
                    if (daemon.HasExited)
                    {
                        string tail = string.Join(" | ", GetRecentDaemonLogs().TakeLast(3));
                        throw new InvalidOperationException(
                            $"Ephemeral Ollama daemon exited prematurely (exit {daemon.ExitCode}). {tail}".Trim());
                    }
                    try
                    {
                        using var r = await probeHttp.GetAsync($"{baseUrl}/api/version", ct);
                        if (r.IsSuccessStatusCode) { ready = true; break; }
                    }
                    catch (OperationCanceledException) when (ct.IsCancellationRequested) { throw; }
                    catch { }
                    await Task.Delay(250, ct);
                }

                if (!ready)
                {
                    string tail = string.Join(" | ", GetRecentDaemonLogs().TakeLast(3));
                    throw new InvalidOperationException(
                        $"Ephemeral Ollama pull daemon failed to start on {hostAddr}. {tail}".Trim());
                }
            }

            await StreamHttpPullNdjsonAsync(baseUrl, tag, ct);
        }
        catch (OperationCanceledException)
        {
            UpdatePullStatus(false, tag, "Pull cancelled.", false, "Cancelled by user.", 0, 0, 0, 0, "cancelled");
        }
        catch (Exception ex)
        {
            UpdatePullStatus(false, tag, "Pull failed.", false, ex.Message, 0, 0, 0, 0, "error");
        }
        finally
        {
            if (daemon != null)
            {
                try { if (!daemon.HasExited) daemon.Kill(entireProcessTree: true); } catch { }
                try { daemon.Dispose(); } catch { }
            }
            lock (_pullLock)
            {
                _pullCts?.Dispose();
                _pullCts = null;
            }
        }
    }

    internal void AttachDaemonPipeDrain(Process daemon)
    {
        daemon.OutputDataReceived += (_, e) =>
        {
            if (!string.IsNullOrEmpty(e.Data)) AppendDaemonLog(e.Data);
        };
        daemon.ErrorDataReceived += (_, e) =>
        {
            if (!string.IsNullOrEmpty(e.Data)) AppendDaemonLog(e.Data);
        };
        daemon.BeginOutputReadLine();
        daemon.BeginErrorReadLine();
    }

    private void AppendDaemonLog(string line)
    {
        lock (_pullLock)
        {
            _daemonLogRing.Enqueue(line.Trim());
            while (_daemonLogRing.Count > DaemonLogRingCapacity)
                _daemonLogRing.Dequeue();
        }
    }

    internal async Task StreamHttpPullNdjsonAsync(string baseUrl, string tag, CancellationToken ct)
    {
        UpdatePullStatus(true, tag, $"Connecting to pull {tag}...", null, null, 0, 0, 0, 0, "manifest");

        using var pullHttp = new HttpClient { Timeout = Timeout.InfiniteTimeSpan };
        string payload = JsonSerializer.Serialize(new { name = tag, stream = true });
        using var req = new HttpRequestMessage(HttpMethod.Post, $"{baseUrl.TrimEnd('/')}/api/pull")
        {
            Content = new StringContent(payload, System.Text.Encoding.UTF8, "application/json")
        };

        using var resp = await pullHttp.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct);
        if (!resp.IsSuccessStatusCode)
        {
            string errBody = await resp.Content.ReadAsStringAsync(ct);
            throw new InvalidOperationException($"Ollama /api/pull returned HTTP {(int)resp.StatusCode}: {errBody}");
        }

        await using var stream = await resp.Content.ReadAsStreamAsync(ct);
        using var reader = new StreamReader(stream, System.Text.Encoding.UTF8);

        long lastCompleted = 0;
        long maxTotal = 0;
        long currentCompleted = 0;
        double speedMbps = 0.0;
        var lastSpeedSampleUtc = DateTimeOffset.UtcNow;
        bool sawSuccess = false;
        string lastStatus = $"Pulling {tag}...";

        while (!ct.IsCancellationRequested)
        {
            string? line = await reader.ReadLineAsync();
            if (line == null) break;
            if (string.IsNullOrWhiteSpace(line)) continue;

            using var doc = JsonDocument.Parse(line);
            var root = doc.RootElement;

            if (root.TryGetProperty("error", out var errEl) && errEl.ValueKind == JsonValueKind.String)
            {
                string errMsg = errEl.GetString() ?? "Unknown pull error";
                throw new InvalidOperationException(errMsg);
            }

            string status = root.TryGetProperty("status", out var stEl) && stEl.ValueKind == JsonValueKind.String
                ? (stEl.GetString() ?? "").Trim()
                : lastStatus;
            lastStatus = status;

            long completed = root.TryGetProperty("completed", out var compEl) && compEl.TryGetInt64(out long cVal) ? cVal : -1;
            long total = root.TryGetProperty("total", out var totEl) && totEl.TryGetInt64(out long tVal) ? tVal : -1;

            if (total > 0) maxTotal = total;
            if (completed >= 0)
            {
                var now = DateTimeOffset.UtcNow;
                double elapsedSec = (now - lastSpeedSampleUtc).TotalSeconds;
                if (completed >= lastCompleted && elapsedSec >= 0.15)
                {
                    double instMbps = ((completed - lastCompleted) / (1024.0 * 1024.0)) / elapsedSec;
                    speedMbps = speedMbps > 0 ? Math.Round(speedMbps * 0.6 + instMbps * 0.4, 2) : Math.Round(instMbps, 2);
                    lastCompleted = completed;
                    lastSpeedSampleUtc = now;
                }
                else if (completed < lastCompleted)
                {
                    // Switched to next layer digest
                    lastCompleted = completed;
                    lastSpeedSampleUtc = now;
                }
                currentCompleted = completed;
            }

            double pct = maxTotal > 0 ? Math.Clamp(Math.Round((currentCompleted * 100.0) / maxTotal, 1), 0.0, 100.0) : 0.0;
            string phase = ClassifyPullPhase(status);
            if (string.Equals(status, "success", StringComparison.OrdinalIgnoreCase))
            {
                sawSuccess = true;
                pct = 100.0;
                if (maxTotal > 0) currentCompleted = maxTotal;
            }

            UpdatePullStatus(
                inProgress: !sawSuccess,
                tag: tag,
                statusText: sawSuccess ? $"Pulled {tag} successfully." : status,
                succeeded: sawSuccess ? true : null,
                error: null,
                completedBytes: currentCompleted,
                totalBytes: maxTotal,
                progressPct: pct,
                speedMbps: speedMbps,
                phase: phase);
        }

        ct.ThrowIfCancellationRequested();

        if (!sawSuccess)
        {
            UpdatePullStatus(false, tag, $"Pulled {tag} successfully.", true, null,
                currentCompleted, maxTotal, maxTotal > 0 ? 100.0 : 0.0, speedMbps, "success");
        }
    }

    internal static string ClassifyPullPhase(string status)
    {
        string lower = (status ?? "").Trim().ToLowerInvariant();
        if (lower.Contains("manifest")) return "manifest";
        if (lower.Contains("pulling")) return "downloading";
        if (lower.Contains("verifying")) return "verifying";
        if (lower.Contains("writing")) return "writing";
        if (lower.Contains("removing")) return "cleanup";
        if (lower == "success") return "success";
        return "pulling";
    }

    private void UpdatePullStatus(
        bool inProgress,
        string tag,
        string statusText,
        bool? succeeded,
        string? error,
        long completedBytes = 0,
        long totalBytes = 0,
        double progressPct = 0.0,
        double speedMbps = 0.0,
        string phase = "")
    {
        lock (_pullLock)
        {
            _pullState = new ModelPullState(
                inProgress,
                tag,
                statusText,
                succeeded,
                error,
                DateTimeOffset.UtcNow,
                completedBytes,
                totalBytes,
                progressPct,
                speedMbps,
                phase);
        }
    }

    public static string? ResolveValidatedOllamaExe()
    {
        string? envOverride = Environment.GetEnvironmentVariable("OFLO_OLLAMA_EXE");
        if (!string.IsNullOrWhiteSpace(envOverride) && File.Exists(envOverride.Trim()))
            return envOverride.Trim();

        string localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        string standard = Path.Combine(localAppData, "Programs", "Ollama", "ollama.exe");
        if (File.Exists(standard))
            return standard;

        string progFiles = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "Ollama", "ollama.exe");
        if (File.Exists(progFiles))
            return progFiles;

        string? pathEnv = Environment.GetEnvironmentVariable("PATH");
        if (!string.IsNullOrWhiteSpace(pathEnv))
        {
            foreach (string dir in pathEnv.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
            {
                try
                {
                    string candidate = Path.Combine(dir.Trim().Trim('"'), "ollama.exe");
                    if (File.Exists(candidate))
                        return candidate;
                }
                catch { }
            }
        }

        return null;
    }

    public static string ResolveOllamaExe()
        => ResolveValidatedOllamaExe() ?? "ollama";

    public static long ProbeLocalGpuTotalVramMb()
    {
        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = "nvidia-smi",
                Arguments = "--query-gpu=memory.total --format=csv,noheader,nounits",
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            };
            using var p = Process.Start(psi);
            if (p == null) return 0;
            string outStr = p.StandardOutput.ReadToEnd();
            p.WaitForExit(2000);
            string first = outStr.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries).FirstOrDefault()?.Trim() ?? "";
            if (double.TryParse(first, System.Globalization.NumberStyles.Float,
                    System.Globalization.CultureInfo.InvariantCulture, out double mb) && mb > 0)
                return (long)Math.Round(mb);
        }
        catch { }
        return 0;
    }
}
