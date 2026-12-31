using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Net.Http;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

public sealed record EngineApplyResult(
    bool Ok,
    string Message,
    OfloConfig Config,
    bool RolledBack = false,
    string? ErrorDetail = null
);

/// <summary>
/// Atomic model &amp; subagent slot switch orchestrator.
/// Snapshots engine-config.json before mutating, prefers native Rust <c>oflo-mcp.exe switch-engine</c>
/// (keeping <c>node switch-engine.mjs</c> strictly as cold fallback), probes live router health,
/// and automatically restores the previous known-good configuration if engine startup fails.
/// </summary>
public sealed class EngineOrchestratorService : IDisposable
{
    private readonly OfloConfigStore _configStore;
    private readonly OllamaCatalogService _catalog;
    private readonly SemaphoreSlim _applyGate = new(1, 1);
    private readonly HttpClient _http = OfloHttpClients.CreateLanClient(
        timeout: Timeout.InfiniteTimeSpan,
        connectTimeout: TimeSpan.FromSeconds(3));
    private int _disposed;

    // Injectable delegates for deterministic rollback & Rust resolver unit tests
    public Func<long>? EffectiveVramMbProvider { get; set; }
    internal Func<string, string[], CancellationToken, Task<(int ExitCode, string Stderr)>>? SwitchRunnerOverride { get; set; }
    internal Func<int, string, CancellationToken, Task<bool>>? HealthProbeOverride { get; set; }
    internal Func<string?>? RustMcpExeResolverOverride { get; set; }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Auto)]
    private struct MEMORYSTATUSEX
    {
        public uint dwLength;
        public uint dwMemoryLoad;
        public ulong ullTotalPhys;
        public ulong ullAvailPhys;
        public ulong ullTotalPageFile;
        public ulong ullAvailPageFile;
        public ulong ullTotalVirtual;
        public ulong ullAvailVirtual;
        public ulong ullAvailExtendedVirtual;
    }

    [DllImport("kernel32.dll", CharSet = CharSet.Auto, SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GlobalMemoryStatusEx(ref MEMORYSTATUSEX lpBuffer);

    internal static long ProbeAvailableSystemRamMb()
    {
        try
        {
            var mem = new MEMORYSTATUSEX { dwLength = (uint)Marshal.SizeOf<MEMORYSTATUSEX>() };
            if (GlobalMemoryStatusEx(ref mem) && mem.ullAvailPhys > 0)
                return (long)(mem.ullAvailPhys / (1024UL * 1024UL));
        }
        catch { }
        return 0;
    }

    public EngineOrchestratorService(OfloConfigStore configStore, OllamaCatalogService catalog)
    {
        _configStore = configStore;
        _catalog = catalog;
    }

    public string? ResolveRustMcpExe()
    {
        if (RustMcpExeResolverOverride != null)
            return RustMcpExeResolverOverride();
        return ResolveRustMcpExe(_configStore);
    }

    public static string? ResolveRustMcpExe(
        OfloConfigStore? configStore = null,
        string? repoRootOverride = null,
        string? userProfileOverride = null)
    {
        string? envExe = Environment.GetEnvironmentVariable("OFLO_MCP_EXE");
        if (!string.IsNullOrWhiteSpace(envExe) && File.Exists(envExe.Trim()))
            return envExe.Trim();

        string userProfile = !string.IsNullOrWhiteSpace(userProfileOverride)
            ? userProfileOverride
            : Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

        var candidates = new List<string>();

        string? repoRoot = !string.IsNullOrWhiteSpace(repoRootOverride)
            ? repoRootOverride
            : configStore?.ResolveRepoRoot();
        if (!string.IsNullOrWhiteSpace(repoRoot))
        {
            candidates.Add(Path.Combine(repoRoot, "rust", "bin", "oflo-mcp.exe"));
        }

        if (!string.IsNullOrWhiteSpace(userProfile))
        {
            candidates.Add(Path.Combine(userProfile, "local-aide", "bin", "oflo-mcp.exe"));
        }

        // Side-by-side with Oflo.exe (packaged release installs) & upward repo discovery
        if (!string.IsNullOrWhiteSpace(AppContext.BaseDirectory))
        {
            candidates.Add(Path.Combine(AppContext.BaseDirectory, "oflo-mcp.exe"));
            try
            {
                var dir = new DirectoryInfo(AppContext.BaseDirectory);
                for (int i = 0; i < 8 && dir != null; i++, dir = dir.Parent)
                {
                    candidates.Add(Path.Combine(dir.FullName, "rust", "bin", "oflo-mcp.exe"));
                }
            }
            catch { }
        }

        if (!string.IsNullOrWhiteSpace(repoRoot))
        {
            candidates.Add(Path.Combine(repoRoot, "rust", "target", "release", "oflo-mcp.exe"));
        }

        string? bestPath = null;
        DateTime bestMtime = DateTime.MinValue;
        foreach (string candidate in candidates)
        {
            try
            {
                if (!string.IsNullOrWhiteSpace(candidate) && File.Exists(candidate))
                {
                    string full = Path.GetFullPath(candidate);
                    DateTime mtime = File.GetLastWriteTimeUtc(full);
                    if (bestPath == null || mtime > bestMtime)
                    {
                        bestPath = full;
                        bestMtime = mtime;
                    }
                }
            }
            catch { }
        }

        return bestPath;
    }

    internal static string[] BuildRustSwitchEngineArgs(
        string modelTag,
        SlotConfig slots,
        string? engineDir = null,
        string? modelsDir = null)
    {
        var args = new List<string>
        {
            "switch-engine",
            "--model",
            modelTag.Trim(),
            "--slots",
            slots.Mode == SlotAllocationMode.Auto
                ? "auto"
                : Math.Clamp(slots.ManualCount > 0 ? slots.ManualCount : slots.ResolvedCount, 1, 8)
                    .ToString(CultureInfo.InvariantCulture)
        };

        if (!string.IsNullOrWhiteSpace(slots.KvCacheType))
        {
            args.Add("--kv");
            args.Add(StrataPlanClient.NormalizeKvCacheMode(slots.KvCacheType));
        }

        if (slots.ContextMode == ContextWindowMode.Manual && slots.ManualContextTokens is > 0)
        {
            args.Add("--ctx");
            args.Add(slots.ManualContextTokens.Value.ToString(CultureInfo.InvariantCulture));
        }
        else
        {
            args.Add("--ctx");
            args.Add("auto");
        }

        if (!string.IsNullOrWhiteSpace(engineDir) && Directory.Exists(engineDir))
        {
            args.Add("--engine-dir");
            args.Add(engineDir);
        }

        if (!string.IsNullOrWhiteSpace(modelsDir) && Directory.Exists(modelsDir))
        {
            args.Add("--models-dir");
            args.Add(modelsDir);
        }

        return args.ToArray();
    }

    public async Task<EngineApplyResult> ApplyModelAndSlotsAsync(
        string? modelTag,
        SlotAllocationMode? slotMode,
        int? manualSlots,
        string? kvCacheType = null,
        bool allowOllamaFallback = true,
        bool restartEngine = true,
        CancellationToken ct = default,
        ContextWindowMode? contextMode = null,
        int? manualContextTokens = null)
    {
        if (Volatile.Read(ref _disposed) != 0)
            throw new ObjectDisposedException(nameof(EngineOrchestratorService));

        await _applyGate.WaitAsync(ct);
        try
        {
            var prevConfig = _configStore.Load();
            if (OfloConfigStore.ResolveEngineTargetMode(prevConfig) == EngineTargetMode.ClientUnpaired)
            {
                return new EngineApplyResult(
                    Ok: false,
                    Message: "Client PC is not paired with a Main Server host. Pair a host in Settings → Network & Cluster before changing models or slots.",
                    Config: prevConfig,
                    RolledBack: false,
                    ErrorDetail: "client_unpaired");
            }

            long gpuVramMb = EffectiveVramMbProvider != null ? EffectiveVramMbProvider() : 0;
            if (gpuVramMb <= 0)
                gpuVramMb = OllamaCatalogService.ProbeLocalGpuTotalVramMb();
            long freeRamMb = ProbeAvailableSystemRamMb();

            ActiveModelSelection targetModel = prevConfig.ActiveModel;
            GgufHeaderInfo? gguf = prevConfig.ActiveModel.Gguf;
            if (!string.IsNullOrWhiteSpace(modelTag))
            {
                var found = _catalog.FindByTag(modelTag, gpuVramMb);
                if (found == null)
                {
                    return new EngineApplyResult(false, $"Model '{modelTag}' not found in local Ollama store.", prevConfig, false, "model_not_found");
                }
                string engineMode = found.Capabilities.CanStageForLlamaServer
                    ? "oflo-engine"
                    : (allowOllamaFallback ? "ollama" : "oflo-engine");
                if (!found.Capabilities.CanStageForLlamaServer && !allowOllamaFallback)
                {
                    return new EngineApplyResult(false, $"Model '{modelTag}' cannot stage into oflo-engine: {found.Capabilities.FallbackReason}", prevConfig, false, found.Capabilities.FallbackReason);
                }
                gguf = found.Gguf;
                targetModel = new ActiveModelSelection(
                    Tag: found.Tag,
                    Digest: found.Digest,
                    Family: found.Family,
                    ParamSize: found.ParamSize,
                    Quant: found.Quant,
                    SizeBytes: found.SizeBytes,
                    NativeContextLength: found.NativeContextLength,
                    GgufPaths: found.ShardPaths,
                    Capabilities: found.Capabilities,
                    EngineMode: engineMode,
                    Gguf: found.Gguf);
            }

            var targetMode = slotMode ?? prevConfig.Slots.Mode;
            int targetManual = Math.Clamp(manualSlots ?? prevConfig.Slots.ManualCount, 1, 8);
            string targetKv = string.IsNullOrWhiteSpace(kvCacheType) ? prevConfig.Slots.KvCacheType : kvCacheType!;
            var targetCtxMode = contextMode ?? prevConfig.Slots.ContextMode;
            int? targetManualCtx = targetCtxMode == ContextWindowMode.Manual
                ? (manualContextTokens ?? prevConfig.Slots.ManualContextTokens ?? prevConfig.Slots.KvPerSlotTokens)
                : null;

            var computedSlots = StrataPlanClient.BuildPreviewSlotConfig(
                targetModel.SizeBytes,
                gguf,
                gpuVramMb,
                logicalCores: Environment.ProcessorCount,
                freeSystemRamMb: freeRamMb,
                mode: targetMode,
                manualCount: targetManual,
                kvCacheType: targetKv,
                contextMode: targetCtxMode,
                manualContextTokens: targetManualCtx,
                strataMode: prevConfig.StrataMode);

            var nextConfig = prevConfig with
            {
                ActiveModel = targetModel,
                Slots = computedSlots,
                Training = !string.IsNullOrWhiteSpace(targetModel.Tag)
                    && (!string.IsNullOrWhiteSpace(modelTag) || string.IsNullOrWhiteSpace(prevConfig.Training.BaseModelTag))
                    ? prevConfig.Training with { BaseModelTag = targetModel.Tag, BaseModelDigest = targetModel.Digest }
                    : prevConfig.Training
            };

            string engineDir = _configStore.ResolveEngineDir();
            string engCfgPath = Path.Combine(engineDir, "engine-config.json");
            string engBakPath = engCfgPath + ".bak";
            bool hadEngCfg = false;
            if (restartEngine)
            {
                hadEngCfg = File.Exists(engCfgPath);
                if (hadEngCfg)
                {
                    File.Copy(engCfgPath, engBakPath, overwrite: true);
                }
            }

            // Persist & project new config
            var saved = _configStore.Save(nextConfig, projectCompatFiles: true);

            if (!restartEngine)
            {
                return new EngineApplyResult(true, $"Saved {saved.ActiveModel.Tag} ({saved.Slots.ResolvedCount} slots).", saved);
            }

            string? failureDetail = null;
            try
            {
                string engineTarget = string.Equals(saved.ActiveModel.EngineMode, "ollama", StringComparison.OrdinalIgnoreCase)
                    ? "ollama"
                    : "oflo-engine";

                // In Cluster Server or Host mode, when a model exceeds local solo GPU VRAM (>85% of solo VRAM),
                // let the local cluster orchestrator (:11438) launch oflo-engine in cross-PC PipelineSplit/Hybrid
                // instead of failing a solo load.
                bool isClusterServer = (saved.Role == OfloRole.Cluster && OfloConfigStore.IsClusterServer(saved))
                    || saved.Role == OfloRole.Host;
                bool needsClusterPipeline = false;
                if (isClusterServer && (engineTarget == "oflo-engine" || engineTarget == "llama-server"))
                {
                    long localSoloVramMb = OllamaCatalogService.ProbeLocalGpuTotalVramMb();
                    needsClusterPipeline = localSoloVramMb > 0
                        && saved.ActiveModel.SizeBytes > (long)(localSoloVramMb * 0.85 * 1024.0 * 1024.0);
                }

                if (needsClusterPipeline)
                {
                    bool pipelineOk = await TryApplyViaClusterPipelineAsync(saved, ct);
                    if (pipelineOk)
                    {
                        try { if (File.Exists(engBakPath)) File.Delete(engBakPath); } catch { }
                        return new EngineApplyResult(
                            true,
                            $"Engine ready (PipelineSplit): {saved.ActiveModel.Tag} across cluster GPUs ({saved.Slots.ResolvedCount} slots).",
                            saved);
                    }
                }

                var (exitCode, stderr) = await RunSwitchEngineAsync(
                    engineDir,
                    new[] { "--engine", engineTarget },
                    targetConfig: saved,
                    engineTarget: engineTarget,
                    ct: ct);
                bool healthy = exitCode == 0 && await ProbeRouterHealthAsync(11434, engineTarget, ct);

                if (healthy)
                {
                    if (isClusterServer)
                        _ = TriggerClusterRebalanceFireAndForgetAsync();
                    try { if (File.Exists(engBakPath)) File.Delete(engBakPath); } catch { }
                    return new EngineApplyResult(
                        true,
                        $"Engine ready: {saved.ActiveModel.Tag} on {engineTarget} ({saved.Slots.ResolvedCount} slots).",
                        saved);
                }

                // Optional graceful Ollama fallback if oflo-engine rejected an unsupported GGUF arch
                // Never fall back to Ollama for standalone gguf/ models (Ollama has no manifest for them).
                bool isStandaloneGguf = saved.ActiveModel.Tag.StartsWith("gguf/", StringComparison.OrdinalIgnoreCase);
                if ((engineTarget == "oflo-engine" || engineTarget == "llama-server") && allowOllamaFallback && !isStandaloneGguf)
                {
                    var fallbackCfg = saved with
                    {
                        ActiveModel = saved.ActiveModel with { EngineMode = "ollama" }
                    };
                    saved = _configStore.Save(fallbackCfg, projectCompatFiles: true);
                    var (fbExit, fbErr) = await RunSwitchEngineAsync(
                        engineDir,
                        new[] { "--engine", "ollama" },
                        targetConfig: saved,
                        engineTarget: "ollama",
                        ct: ct);
                    bool fbOk = fbExit == 0 && await ProbeRouterHealthAsync(11434, "ollama", ct);
                    if (fbOk)
                    {
                        try { if (File.Exists(engBakPath)) File.Delete(engBakPath); } catch { }
                        return new EngineApplyResult(
                            true,
                            $"{engineTarget} could not load {saved.ActiveModel.Tag}; fell back cleanly to Ollama ({saved.Slots.ResolvedCount} slots).",
                            saved);
                    }
                    stderr = $"{stderr}\nFallback error: {fbErr}".Trim();
                }

                failureDetail = string.IsNullOrWhiteSpace(stderr) ? $"Exit code {exitCode}" : stderr;
            }
            catch (OperationCanceledException)
            {
                failureDetail = "Engine switch canceled.";
            }
            catch (Exception ex)
            {
                failureDetail = ex.Message;
            }

            return await RollbackAsync(prevConfig, engineDir, engCfgPath, engBakPath, hadEngCfg, failureDetail);
        }
        finally
        {
            try { _applyGate.Release(); } catch (ObjectDisposedException) { }
        }
    }

    private async Task<EngineApplyResult> RollbackAsync(
        OfloConfig prevConfig,
        string engineDir,
        string engCfgPath,
        string engBakPath,
        bool hadEngCfg,
        string? failureDetail)
    {
        // Atomic Rollback to previous known-good configuration using a fresh bounded CTS
        // independent of caller cancellation so rollback always completes cleanly.
        using var rollbackCts = new CancellationTokenSource(TimeSpan.FromSeconds(45));
        var rolled = _configStore.Save(prevConfig, projectCompatFiles: true);

        if (hadEngCfg)
        {
            if (File.Exists(engBakPath))
            {
                File.Move(engBakPath, engCfgPath, overwrite: true);
            }
        }
        else
        {
            try { if (File.Exists(engCfgPath)) File.Delete(engCfgPath); } catch { }
            try { if (File.Exists(engBakPath)) File.Delete(engBakPath); } catch { }
        }

        string prevEngine = string.Equals(prevConfig.ActiveModel.EngineMode, "ollama", StringComparison.OrdinalIgnoreCase)
            ? "ollama"
            : "oflo-engine";

        bool restoredHealthy = false;
        try
        {
            var (rbExit, _) = await RunSwitchEngineAsync(
                engineDir,
                new[] { "--engine", prevEngine },
                targetConfig: rolled,
                engineTarget: prevEngine,
                ct: rollbackCts.Token);
            if (rbExit == 0)
            {
                using var probeCts = CancellationTokenSource.CreateLinkedTokenSource(rollbackCts.Token);
                probeCts.CancelAfter(TimeSpan.FromSeconds(15));
                restoredHealthy = await ProbeRouterHealthAsync(11434, prevEngine, probeCts.Token);
            }
        }
        catch (Exception rbEx)
        {
            Trace.WriteLine($"[EngineOrchestratorService] Rollback engine restore failed ({prevEngine}): {rbEx.Message}");
        }

        string msg = restoredHealthy
            ? $"Engine switch failed; rolled back and verified previous config ({rolled.ActiveModel.Tag})."
            : $"Engine switch failed; rolled back to previous config ({rolled.ActiveModel.Tag}), but restored router health check did not pass.";

        return new EngineApplyResult(
            false,
            msg,
            rolled,
            RolledBack: true,
            ErrorDetail: failureDetail);
    }

    private async Task<(int ExitCode, string Stderr)> RunSwitchEngineAsync(
        string engineDir,
        string[] nodeFallbackArgs,
        OfloConfig? targetConfig,
        string engineTarget,
        CancellationToken ct)
    {
        if (SwitchRunnerOverride != null)
            return await SwitchRunnerOverride(engineDir, nodeFallbackArgs, ct);

        // Native Rust hot path: invoke oflo-mcp.exe switch-engine --model <tag> --slots <auto|N> (zero Node.js dependency!)
        bool useRustHotPath = (string.Equals(engineTarget, "oflo-engine", StringComparison.OrdinalIgnoreCase)
                || string.Equals(engineTarget, "llama-server", StringComparison.OrdinalIgnoreCase))
            && targetConfig != null
            && !string.IsNullOrWhiteSpace(targetConfig.ActiveModel.Tag);
        string? rustMcpExe = useRustHotPath ? ResolveRustMcpExe() : null;

        ProcessStartInfo psi;
        string runnerLabel;
        if (!string.IsNullOrWhiteSpace(rustMcpExe))
        {
            string modelsDir = _configStore.ResolveDefaultOllamaModelsDir(targetConfig);
            string[] rustArgs = BuildRustSwitchEngineArgs(targetConfig!.ActiveModel.Tag, targetConfig.Slots, engineDir, modelsDir);
            psi = new ProcessStartInfo
            {
                FileName = rustMcpExe,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            };
            foreach (var a in rustArgs) psi.ArgumentList.Add(a);
            runnerLabel = "oflo-mcp.exe switch-engine";
        }
        else
        {
            // Cold fallback strictly when oflo-mcp.exe is missing or explicit Ollama fallback is requested
            string scriptPath = Path.Combine(engineDir, "switch-engine.mjs");
            if (!File.Exists(scriptPath))
                scriptPath = Path.Combine(_configStore.ResolveRepoRoot(), "local-aide", "engine", "switch-engine.mjs");
            if (!File.Exists(scriptPath))
                return (1, $"Neither oflo-mcp.exe nor switch-engine.mjs found (checked {scriptPath})");

            psi = new ProcessStartInfo
            {
                FileName = "node",
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            };
            psi.ArgumentList.Add(scriptPath);
            foreach (var a in nodeFallbackArgs) psi.ArgumentList.Add(a);
            runnerLabel = "node switch-engine.mjs";
        }

        using var p = Process.Start(psi);
        if (p == null) return (1, $"Failed to spawn {runnerLabel}");
        var errTask = p.StandardError.ReadToEndAsync();
        var outTask = p.StandardOutput.ReadToEndAsync();
        using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        timeoutCts.CancelAfter(TimeSpan.FromSeconds(110));
        try
        {
            await p.WaitForExitAsync(timeoutCts.Token);
        }
        catch (OperationCanceledException)
        {
            try { if (!p.HasExited) p.Kill(entireProcessTree: true); } catch { }
            await ObservePipeTasksAsync(errTask, outTask, 500);
            if (ct.IsCancellationRequested)
                throw;
            return (124, $"{runnerLabel} timed out after 110s");
        }
        // Detached daemons (llama-server / jstack-router) spawned by switch-engine may inherit
        // stdout/stderr pipe handles; bound the post-exit pipe drain so we never hang waiting for EOF.
        await ObservePipeTasksAsync(errTask, outTask, 750);
        string stderr = errTask.IsCompletedSuccessfully ? errTask.Result.Trim() : "";
        string stdout = outTask.IsCompletedSuccessfully ? outTask.Result.Trim() : "";
        return (p.ExitCode, string.IsNullOrWhiteSpace(stderr) ? stdout : stderr);
    }

    private static async Task ObservePipeTasksAsync(Task<string> errTask, Task<string> outTask, int drainTimeoutMs)
    {
        try
        {
            await Task.WhenAny(Task.WhenAll(errTask, outTask), Task.Delay(drainTimeoutMs));
        }
        catch { }

        ObservePipeTask(errTask);
        ObservePipeTask(outTask);
    }

    private static void ObservePipeTask(Task<string> task)
    {
        if (task.IsFaulted)
        {
            _ = task.Exception;
        }
        else if (!task.IsCompleted)
        {
            _ = task.ContinueWith(
                static t => _ = t.Exception,
                CancellationToken.None,
                TaskContinuationOptions.OnlyOnFaulted | TaskContinuationOptions.ExecuteSynchronously,
                TaskScheduler.Default);
        }
    }

    private async Task<bool> ProbeRouterHealthAsync(int routerPort, string engineMode, CancellationToken ct)
    {
        if (HealthProbeOverride != null)
            return await HealthProbeOverride(routerPort, engineMode, ct);

        string url = engineMode == "ollama"
            ? $"http://127.0.0.1:{routerPort}/api/tags"
            : $"http://127.0.0.1:{routerPort}/router/health";

        for (int i = 0; i < 45; i++)
        {
            ct.ThrowIfCancellationRequested();
            try
            {
                using var reqCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                reqCts.CancelAfter(TimeSpan.FromSeconds(3));
                using var resp = await _http.GetAsync(url, reqCts.Token);
                if (resp.IsSuccessStatusCode) return true;
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                throw;
            }
            catch { }
            await Task.Delay(500, ct);
        }
        return false;
    }

    private async Task<bool> TryApplyViaClusterPipelineAsync(OfloConfig targetConfig, CancellationToken ct)
    {
        if (SwitchRunnerOverride != null) return false;
        try
        {
            string token = (_configStore.LoadSecrets().HostAuthToken ?? "").Trim();

            // Confirm cluster daemon :11438 has at least one online contributing RPC-ready remote worker
            using (var stReq = new HttpRequestMessage(HttpMethod.Get, "http://127.0.0.1:11438/oflo/cluster/status"))
            {
                if (!string.IsNullOrEmpty(token))
                    stReq.Headers.TryAddWithoutValidation("Authorization", $"Bearer {token}");
                using var stCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                stCts.CancelAfter(TimeSpan.FromSeconds(4));
                using var stResp = await _http.SendAsync(stReq, stCts.Token);
                if (!stResp.IsSuccessStatusCode) return false;
                using var doc = System.Text.Json.JsonDocument.Parse(await stResp.Content.ReadAsStringAsync(stCts.Token));
                bool hasRpcWorker = false;
                if (doc.RootElement.TryGetProperty("leases", out var leases) && leases.ValueKind == System.Text.Json.JsonValueKind.Array)
                {
                    foreach (var l in leases.EnumerateArray())
                    {
                        if (l.TryGetProperty("capability", out var cap)
                            && cap.TryGetProperty("online", out var on) && on.ValueKind == System.Text.Json.JsonValueKind.True
                            && cap.TryGetProperty("contributeHardware", out var ch) && ch.ValueKind == System.Text.Json.JsonValueKind.True
                            && cap.TryGetProperty("rpcServerReady", out var rr) && rr.ValueKind == System.Text.Json.JsonValueKind.True)
                        {
                            hasRpcWorker = true;
                            break;
                        }
                    }
                }
                if (!hasRpcWorker) return false;
            }

            // Trigger immediate ModelChanged reconcile -> PipelineSplit (--rpc --split-mode layer --tensor-split ...)
            using (var rbReq = new HttpRequestMessage(HttpMethod.Post, "http://127.0.0.1:11438/oflo/cluster/rebalance"))
            {
                if (!string.IsNullOrEmpty(token))
                    rbReq.Headers.TryAddWithoutValidation("Authorization", $"Bearer {token}");
                rbReq.Content = new StringContent("{}", System.Text.Encoding.UTF8, "application/json");
                using var rbCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                rbCts.CancelAfter(TimeSpan.FromSeconds(4));
                using var rbResp = await _http.SendAsync(rbReq, rbCts.Token);
                if (!rbResp.IsSuccessStatusCode) return false;
            }

            // Wait up to 240s for PipelineSplit/Hybrid llama-server + jstack-router to become healthy with the new model
            string wantTag = (targetConfig.ActiveModel.Tag ?? "").Trim();
            for (int i = 0; i < 240; i++)
            {
                ct.ThrowIfCancellationRequested();
                await Task.Delay(1000, ct);
                try
                {
                    using var pollCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                    pollCts.CancelAfter(TimeSpan.FromSeconds(4));
                    using var cReq = new HttpRequestMessage(HttpMethod.Get, "http://127.0.0.1:11438/oflo/cluster/status");
                    if (!string.IsNullOrEmpty(token))
                        cReq.Headers.TryAddWithoutValidation("Authorization", $"Bearer {token}");
                    using var cResp = await _http.SendAsync(cReq, pollCts.Token);
                    if (!cResp.IsSuccessStatusCode) continue;
                    using var cDoc = System.Text.Json.JsonDocument.Parse(await cResp.Content.ReadAsStringAsync(pollCts.Token));
                    string poolMode = cDoc.RootElement.TryGetProperty("inferencePoolMode", out var pm) ? (pm.GetString() ?? "") : "";
                    bool isReadyPoolMode = poolMode.Equals("pipeline_split", StringComparison.OrdinalIgnoreCase)
                        || poolMode.Equals("wired_rpc", StringComparison.OrdinalIgnoreCase)
                        || poolMode.Equals("wifi_rpc", StringComparison.OrdinalIgnoreCase)
                        || poolMode.Equals("hybrid", StringComparison.OrdinalIgnoreCase)
                        || poolMode.Equals("solo", StringComparison.OrdinalIgnoreCase);
                    if (!isReadyPoolMode) continue;

                    using var rResp = await _http.GetAsync("http://127.0.0.1:11434/router/status", pollCts.Token);
                    if (!rResp.IsSuccessStatusCode) continue;
                    using var rDoc = System.Text.Json.JsonDocument.Parse(await rResp.Content.ReadAsStringAsync(pollCts.Token));
                    string liveModel = rDoc.RootElement.TryGetProperty("model", out var lm) ? (lm.GetString() ?? "") : "";
                    if (string.IsNullOrEmpty(wantTag) || liveModel.Equals(wantTag, StringComparison.OrdinalIgnoreCase))
                    {
                        using var hResp = await _http.GetAsync("http://127.0.0.1:11436/health", pollCts.Token);
                        if (hResp.IsSuccessStatusCode) return true;
                    }
                }
                catch (OperationCanceledException) when (ct.IsCancellationRequested)
                {
                    throw;
                }
                catch { }
            }
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            throw;
        }
        catch { }
        return false;
    }

    private async Task TriggerClusterRebalanceFireAndForgetAsync()
    {
        if (Volatile.Read(ref _disposed) != 0) return;
        try
        {
            string token = (_configStore.LoadSecrets().HostAuthToken ?? "").Trim();
            using var reqCts = new CancellationTokenSource(TimeSpan.FromSeconds(3));
            using var req = new HttpRequestMessage(HttpMethod.Post, "http://127.0.0.1:11438/oflo/cluster/rebalance");
            if (!string.IsNullOrEmpty(token))
                req.Headers.TryAddWithoutValidation("Authorization", $"Bearer {token}");
            req.Content = new StringContent("{}", System.Text.Encoding.UTF8, "application/json");
            using var _ = await _http.SendAsync(req, reqCts.Token);
        }
        catch { }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        try { _http.Dispose(); } catch { }
        try { _applyGate.Dispose(); } catch { }
    }
}
