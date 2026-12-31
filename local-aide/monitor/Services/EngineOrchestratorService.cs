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

    // Injectable delegates for deterministic rollback, clustered RPC reconfigure & Rust resolver unit tests
    public Func<long>? EffectiveVramMbProvider { get; set; }
    internal Func<long>? LocalSoloVramMbProviderOverride { get; set; }
    internal Func<string, string[], CancellationToken, Task<(int ExitCode, string Stderr)>>? SwitchRunnerOverride { get; set; }
    internal Func<int, string, CancellationToken, Task<bool>>? HealthProbeOverride { get; set; }
    internal Func<string?>? RustMcpExeResolverOverride { get; set; }
    internal HttpClient? ClusterHttpClientOverride { get; set; }
    internal int ClusterPipelinePollDelayMs { get; set; } = 1000;
    internal int ClusterPipelineMaxPolls { get; set; } = 240;

    internal static string NormalizeEngineMode(string? rawMode, string? modelTag = null)
    {
        if (!string.IsNullOrWhiteSpace(modelTag)
            && modelTag.Trim().StartsWith("gguf/", StringComparison.OrdinalIgnoreCase))
        {
            return "oflo-engine";
        }
        string clean = (rawMode ?? "").Trim().ToLowerInvariant();
        return clean switch
        {
            "ollama" => "ollama",
            _ => "oflo-engine"
        };
    }

    internal static (int RouterPort, int EnginePort) ReadConfiguredEnginePorts(string? engineDir)
    {
        int routerPort = 11434;
        int enginePort = 11436;
        try
        {
            if (!string.IsNullOrWhiteSpace(engineDir))
            {
                string cfgPath = Path.Combine(engineDir, "engine-config.json");
                if (File.Exists(cfgPath))
                {
                    string raw = File.ReadAllText(cfgPath).TrimStart('\uFEFF');
                    using var doc = System.Text.Json.JsonDocument.Parse(raw);
                    if (doc.RootElement.ValueKind == System.Text.Json.JsonValueKind.Object)
                    {
                        if (doc.RootElement.TryGetProperty("routerPort", out var rp)
                            && rp.ValueKind == System.Text.Json.JsonValueKind.Number
                            && rp.TryGetInt32(out int rpVal)
                            && rpVal is >= 1 and <= 65535)
                        {
                            routerPort = rpVal;
                        }
                        if (doc.RootElement.TryGetProperty("enginePort", out var ep)
                            && ep.ValueKind == System.Text.Json.JsonValueKind.Number
                            && ep.TryGetInt32(out int epVal)
                            && epVal is >= 1 and <= 65535)
                        {
                            enginePort = epVal;
                        }
                    }
                }
            }
        }
        catch { }
        return (routerPort, enginePort);
    }

    internal static bool ModelTagsMatch(string? liveModel, string? targetTag)
    {
        string a = (liveModel ?? "").Trim();
        string b = (targetTag ?? "").Trim();
        if (string.IsNullOrEmpty(b)) return true;
        if (string.IsNullOrEmpty(a)) return false;
        if (a.Equals(b, StringComparison.OrdinalIgnoreCase)) return true;

        static string StripGgufStem(string raw)
        {
            string s = raw.Trim().Replace('\\', '/');
            if (s.StartsWith("gguf/", StringComparison.OrdinalIgnoreCase))
                s = s[5..];
            int slash = s.LastIndexOf('/');
            if (slash >= 0 && slash + 1 < s.Length)
                s = s[(slash + 1)..];
            if (s.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
                s = s[..^5];
            return s.Trim();
        }

        string sa = StripGgufStem(a);
        string sb = StripGgufStem(b);
        return !string.IsNullOrEmpty(sa) && sa.Equals(sb, StringComparison.OrdinalIgnoreCase);
    }

    internal static bool IsReadyInferencePoolMode(string? poolMode)
    {
        string clean = (poolMode ?? "").Trim().Replace("-", "_").ToLowerInvariant();
        return clean is "pipeline_split" or "pipelinesplit"
            or "wired_rpc" or "wiredrpc"
            or "wifi_rpc" or "wifirpc"
            or "hybrid"
            or "parallel_slots" or "parallelslots"
            or "speculative_draft" or "speculativedraft"
            or "solo";
    }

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

        // Always prefer native v8 oflo-engine over legacy llama-server
        args.Add("--engine");
        args.Add("oflo-engine");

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

            ActiveModelSelection targetModel = prevConfig.ActiveModel with
            {
                EngineMode = NormalizeEngineMode(prevConfig.ActiveModel.EngineMode, prevConfig.ActiveModel.Tag)
            };
            GgufHeaderInfo? gguf = prevConfig.ActiveModel.Gguf;
            if (!string.IsNullOrWhiteSpace(modelTag))
            {
                var found = _catalog.FindByTag(modelTag, gpuVramMb);
                if (found == null)
                {
                    return new EngineApplyResult(false, $"Model '{modelTag}' not found in local Ollama or GGUF model catalog.", prevConfig, false, "model_not_found");
                }
                bool isStandaloneGgufModel = found.Tag.StartsWith("gguf/", StringComparison.OrdinalIgnoreCase);
                bool canStageNativeEngine = isStandaloneGgufModel || found.Capabilities.CanStageForLlamaServer;
                string engineMode = canStageNativeEngine
                    ? "oflo-engine"
                    : (allowOllamaFallback ? "ollama" : "oflo-engine");
                if (!canStageNativeEngine && !allowOllamaFallback)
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
                    EngineMode: NormalizeEngineMode(engineMode, found.Tag),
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
                string engineTarget = NormalizeEngineMode(saved.ActiveModel.EngineMode, saved.ActiveModel.Tag);
                var (routerPort, enginePort) = ReadConfiguredEnginePorts(engineDir);

                // In Cluster Server or Host mode, when a model exceeds local solo GPU VRAM (>85% of solo VRAM),
                // or ForcePipelinePool is enabled, let the local cluster orchestrator (:11438) launch native
                // oflo-engine across the RPC/cluster pool instead of attempting a solo load or legacy llama-server.
                bool isClusterServerRole = saved.Role == OfloRole.Cluster && OfloConfigStore.IsClusterServer(saved);
                bool isClusterServer = isClusterServerRole || saved.Role == OfloRole.Host;
                bool needsClusterPipeline = false;
                if (isClusterServer && engineTarget == "oflo-engine")
                {
                    long localSoloVramMb = LocalSoloVramMbProviderOverride != null
                        ? LocalSoloVramMbProviderOverride()
                        : OllamaCatalogService.ProbeLocalGpuTotalVramMb();
                    bool exceedsSoloVram = localSoloVramMb > 0
                        && saved.ActiveModel.SizeBytes > (long)(localSoloVramMb * 0.85 * 1024.0 * 1024.0);
                    bool forcePool = saved.Cluster?.ForcePipelinePool == true;
                    needsClusterPipeline = isClusterServerRole || exceedsSoloVram || forcePool;
                }

                if (needsClusterPipeline)
                {
                    var (attempted, pipelineOk, activePoolMode, pipelineErr) =
                        await TryApplyViaClusterPipelineAsync(saved, routerPort, enginePort, ct);
                    if (pipelineOk)
                    {
                        try { if (File.Exists(engBakPath)) File.Delete(engBakPath); } catch { }
                        string modeLabel = string.IsNullOrWhiteSpace(activePoolMode) ? "PipelineSplit" : activePoolMode;
                        return new EngineApplyResult(
                            true,
                            $"Engine ready ({modeLabel}): {saved.ActiveModel.Tag} across cluster GPUs on oflo-engine ({saved.Slots.ResolvedCount} slots).",
                            saved);
                    }
                    if (attempted && !string.IsNullOrWhiteSpace(pipelineErr))
                    {
                        failureDetail = pipelineErr;
                        return await RollbackAsync(prevConfig, engineDir, engCfgPath, engBakPath, hadEngCfg, failureDetail);
                    }
                }

                var (exitCode, stderr) = await RunSwitchEngineAsync(
                    engineDir,
                    new[] { "--engine", engineTarget },
                    targetConfig: saved,
                    engineTarget: engineTarget,
                    ct: ct);
                bool healthy = exitCode == 0 && await ProbeRouterHealthAsync(routerPort, engineTarget, ct, enginePort);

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

                // Optional graceful Ollama fallback if oflo-engine rejected an unsupported GGUF arch.
                // Never fall back to Ollama for standalone gguf/ models (Ollama has no manifest for them).
                bool isStandaloneGguf = saved.ActiveModel.Tag.StartsWith("gguf/", StringComparison.OrdinalIgnoreCase);
                if (engineTarget == "oflo-engine" && allowOllamaFallback && !isStandaloneGguf)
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
                    bool fbOk = fbExit == 0 && await ProbeRouterHealthAsync(routerPort, "ollama", ct, enginePort);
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

                failureDetail = string.IsNullOrWhiteSpace(stderr)
                    ? $"[OFLO_ERR_ENGINE_UNAVAILABLE] Exit code {exitCode}"
                    : stderr;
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

        string prevEngine = NormalizeEngineMode(prevConfig.ActiveModel.EngineMode, prevConfig.ActiveModel.Tag);
        var (routerPort, enginePort) = ReadConfiguredEnginePorts(engineDir);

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
                restoredHealthy = await ProbeRouterHealthAsync(routerPort, prevEngine, probeCts.Token, enginePort);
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

        // Native Rust hot path: invoke oflo-mcp.exe switch-engine --model <tag> --slots <auto|N> --engine oflo-engine
        string normalizedTarget = NormalizeEngineMode(engineTarget, targetConfig?.ActiveModel.Tag);
        bool useRustHotPath = string.Equals(normalizedTarget, "oflo-engine", StringComparison.OrdinalIgnoreCase)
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
        // Detached daemons (oflo-engine / jstack-router) spawned by switch-engine may inherit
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

    private async Task<bool> ProbeRouterHealthAsync(int routerPort, string engineMode, CancellationToken ct, int enginePort = 11436)
    {
        if (HealthProbeOverride != null)
            return await HealthProbeOverride(routerPort, engineMode, ct);

        var http = ClusterHttpClientOverride ?? _http;
        string normalizedMode = NormalizeEngineMode(engineMode);
        string primaryUrl = normalizedMode == "ollama"
            ? $"http://127.0.0.1:{routerPort}/api/tags"
            : $"http://127.0.0.1:{routerPort}/router/health";
        string directFallbackUrl = $"http://127.0.0.1:{enginePort}/health";

        for (int i = 0; i < 45; i++)
        {
            ct.ThrowIfCancellationRequested();
            try
            {
                using var reqCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                reqCts.CancelAfter(TimeSpan.FromSeconds(3));
                using var resp = await http.GetAsync(primaryUrl, reqCts.Token);
                if (resp.IsSuccessStatusCode) return true;
                if (normalizedMode != "ollama"
                    && (resp.StatusCode == System.Net.HttpStatusCode.NotFound
                        || resp.StatusCode == System.Net.HttpStatusCode.MethodNotAllowed))
                {
                    using var directResp = await http.GetAsync(directFallbackUrl, reqCts.Token);
                    if (directResp.IsSuccessStatusCode) return true;
                }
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

    private static bool TryExtractFatalClusterError(System.Text.Json.JsonElement root, out string fatalError)
    {
        fatalError = "";
        static bool IsFatal(string? s)
        {
            if (string.IsNullOrWhiteSpace(s)) return false;
            return s.Contains("OFLO_ERR_ENGINE_SPAWN_FAILED", StringComparison.OrdinalIgnoreCase)
                || s.Contains("OFLO_ERR_PORT_SQUATTER", StringComparison.OrdinalIgnoreCase)
                || s.Contains("OFLO_ERR_WATCHDOG_OPEN", StringComparison.OrdinalIgnoreCase)
                || s.Contains("OFLO_ERR_AUTH_INVALID", StringComparison.OrdinalIgnoreCase)
                || s.Contains("executable not found", StringComparison.OrdinalIgnoreCase)
                || s.Contains("failed to spawn", StringComparison.OrdinalIgnoreCase);
        }

        foreach (string key in new[] { "clusterError", "cluster_error", "localWorkerError", "local_worker_error" })
        {
            if (root.TryGetProperty(key, out var el) && el.ValueKind == System.Text.Json.JsonValueKind.String)
            {
                string val = (el.GetString() ?? "").Trim();
                if (IsFatal(val))
                {
                    fatalError = val;
                    return true;
                }
            }
        }
        return false;
    }

    private async Task<(bool Attempted, bool Ok, string PoolMode, string? ErrorDetail)> TryApplyViaClusterPipelineAsync(
        OfloConfig targetConfig,
        int routerPort,
        int enginePort,
        CancellationToken ct)
    {
        if (SwitchRunnerOverride != null && ClusterHttpClientOverride == null)
            return (false, false, "", null);

        var http = ClusterHttpClientOverride ?? _http;
        int coordPort = targetConfig.Cluster?.CoordinatorPort is >= 1024 and <= 65535
            ? targetConfig.Cluster.CoordinatorPort
            : ClusterConfigDto.DefaultCoordinatorPort;
        string coordBase = $"http://127.0.0.1:{coordPort}";
        string routerBase = $"http://127.0.0.1:{routerPort}";
        string directEngineBase = $"http://127.0.0.1:{enginePort}";

        try
        {
            string token = (_configStore.LoadSecrets().HostAuthToken ?? "").Trim();
            if (string.IsNullOrEmpty(token))
                token = _configStore.EnsureHostAuthToken();

            // Confirm cluster daemon (:11438) has at least one online contributing RPC/pool-ready remote worker
            using (var stReq = new HttpRequestMessage(HttpMethod.Get, $"{coordBase}/oflo/cluster/status"))
            {
                if (!string.IsNullOrEmpty(token))
                    stReq.Headers.TryAddWithoutValidation("Authorization", $"Bearer {token}");
                using var stCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                stCts.CancelAfter(TimeSpan.FromSeconds(4));
                using var stResp = await http.SendAsync(stReq, stCts.Token);
                if (!stResp.IsSuccessStatusCode) return (false, false, "", null);
                using var doc = System.Text.Json.JsonDocument.Parse(await stResp.Content.ReadAsStringAsync(stCts.Token));
                bool hasRpcWorker = false;
                if (doc.RootElement.TryGetProperty("leases", out var leases) && leases.ValueKind == System.Text.Json.JsonValueKind.Array)
                {
                    foreach (var l in leases.EnumerateArray())
                    {
                        if (l.TryGetProperty("leaseState", out var ls) && ls.ValueKind == System.Text.Json.JsonValueKind.String)
                        {
                            string stateVal = (ls.GetString() ?? "").Trim();
                            if (stateVal.Equals("expired", StringComparison.OrdinalIgnoreCase)
                                || stateVal.Equals("opted_out", StringComparison.OrdinalIgnoreCase)
                                || stateVal.Equals("optedOut", StringComparison.OrdinalIgnoreCase))
                            {
                                continue;
                            }
                        }
                        if (l.TryGetProperty("capability", out var cap)
                            && cap.TryGetProperty("online", out var on) && on.ValueKind == System.Text.Json.JsonValueKind.True
                            && cap.TryGetProperty("contributeHardware", out var ch) && ch.ValueKind == System.Text.Json.JsonValueKind.True)
                        {
                            bool rpcReady = (cap.TryGetProperty("rpcServerReady", out var rr) && rr.ValueKind == System.Text.Json.JsonValueKind.True)
                                || (cap.TryGetProperty("rpc_server_ready", out var rrs) && rrs.ValueKind == System.Text.Json.JsonValueKind.True)
                                || (cap.TryGetProperty("rpcServerPort", out var rp) && rp.ValueKind == System.Text.Json.JsonValueKind.Number && rp.TryGetInt32(out int rpPort) && rpPort > 0);
                            if (rpcReady)
                            {
                                hasRpcWorker = true;
                                break;
                            }
                        }
                    }
                }
                if (!hasRpcWorker) return (false, false, "", null);
            }

            // Trigger immediate ModelChanged reconcile -> native oflo-engine RPC pool / Hybrid reconfigure
            using (var rbReq = new HttpRequestMessage(HttpMethod.Post, $"{coordBase}/oflo/cluster/rebalance"))
            {
                if (!string.IsNullOrEmpty(token))
                    rbReq.Headers.TryAddWithoutValidation("Authorization", $"Bearer {token}");
                rbReq.Content = new StringContent("{}", System.Text.Encoding.UTF8, "application/json");
                using var rbCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                rbCts.CancelAfter(TimeSpan.FromSeconds(4));
                using var rbResp = await http.SendAsync(rbReq, rbCts.Token);
                if (!rbResp.IsSuccessStatusCode)
                    return (true, false, "", $"[OFLO_ERR_CLUSTER_CONFLICT] Cluster rebalance rejected (HTTP {(int)rbResp.StatusCode}).");
            }

            // Wait for oflo-engine + jstack-router to finish RPC reconfigure and become healthy with the new model
            string wantTag = (targetConfig.ActiveModel.Tag ?? "").Trim();
            int maxPolls = Math.Max(1, ClusterPipelineMaxPolls);
            int pollDelayMs = Math.Clamp(ClusterPipelinePollDelayMs, 0, 5000);
            string lastObservedPoolMode = "";
            for (int i = 0; i < maxPolls; i++)
            {
                ct.ThrowIfCancellationRequested();
                if (pollDelayMs > 0)
                    await Task.Delay(pollDelayMs, ct);
                try
                {
                    using var pollCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                    pollCts.CancelAfter(TimeSpan.FromSeconds(4));
                    using var cReq = new HttpRequestMessage(HttpMethod.Get, $"{coordBase}/oflo/cluster/status");
                    if (!string.IsNullOrEmpty(token))
                        cReq.Headers.TryAddWithoutValidation("Authorization", $"Bearer {token}");
                    using var cResp = await http.SendAsync(cReq, pollCts.Token);
                    if (!cResp.IsSuccessStatusCode) continue;
                    using var cDoc = System.Text.Json.JsonDocument.Parse(await cResp.Content.ReadAsStringAsync(pollCts.Token));
                    if (TryExtractFatalClusterError(cDoc.RootElement, out string fatalErr))
                        return (true, false, lastObservedPoolMode, fatalErr);

                    string poolMode = cDoc.RootElement.TryGetProperty("inferencePoolMode", out var pm)
                        ? (pm.GetString() ?? "")
                        : (cDoc.RootElement.TryGetProperty("inference_pool_mode", out var pms) ? (pms.GetString() ?? "") : "");
                    if (!string.IsNullOrWhiteSpace(poolMode))
                        lastObservedPoolMode = poolMode;
                    if (!IsReadyInferencePoolMode(poolMode)) continue;

                    using var rResp = await http.GetAsync($"{routerBase}/router/status", pollCts.Token);
                    if (!rResp.IsSuccessStatusCode) continue;
                    using var rDoc = System.Text.Json.JsonDocument.Parse(await rResp.Content.ReadAsStringAsync(pollCts.Token));
                    if (rDoc.RootElement.TryGetProperty("rpcReconfiguring", out var rcEl) && rcEl.ValueKind == System.Text.Json.JsonValueKind.True)
                        continue;
                    if (rDoc.RootElement.TryGetProperty("locked", out var lkEl) && lkEl.ValueKind == System.Text.Json.JsonValueKind.True)
                        continue;

                    string liveModel = rDoc.RootElement.TryGetProperty("model", out var lm) ? (lm.GetString() ?? "") : "";
                    if (ModelTagsMatch(liveModel, wantTag))
                    {
                        // Probe jstack-router /router/health first (authoritative for BOTH in-process v8 oflo-engine
                        // and external oflo-engine :11436, avoiding false failure when legacy :11436 is not used).
                        using var rhResp = await http.GetAsync($"{routerBase}/router/health", pollCts.Token);
                        if (rhResp.IsSuccessStatusCode)
                            return (true, true, poolMode, null);

                        if (rhResp.StatusCode == System.Net.HttpStatusCode.NotFound
                            || rhResp.StatusCode == System.Net.HttpStatusCode.MethodNotAllowed)
                        {
                            using var hResp = await http.GetAsync($"{directEngineBase}/health", pollCts.Token);
                            if (hResp.IsSuccessStatusCode)
                                return (true, true, poolMode, null);
                        }
                    }
                }
                catch (OperationCanceledException) when (ct.IsCancellationRequested)
                {
                    throw;
                }
                catch { }
            }
            return (true, false, lastObservedPoolMode, "[OFLO_ERR_ENGINE_UNAVAILABLE] Cluster RPC pool reconfigure timed out before oflo-engine became healthy.");
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception ex)
        {
            return (false, false, "", ex.Message);
        }
    }

    private async Task TriggerClusterRebalanceFireAndForgetAsync()
    {
        if (Volatile.Read(ref _disposed) != 0) return;
        try
        {
            var cfg = _configStore.Load();
            int coordPort = cfg.Cluster?.CoordinatorPort is >= 1024 and <= 65535
                ? cfg.Cluster.CoordinatorPort
                : ClusterConfigDto.DefaultCoordinatorPort;
            string token = (_configStore.LoadSecrets().HostAuthToken ?? "").Trim();
            if (string.IsNullOrEmpty(token))
                token = _configStore.EnsureHostAuthToken();
            var http = ClusterHttpClientOverride ?? _http;
            using var reqCts = new CancellationTokenSource(TimeSpan.FromSeconds(3));
            using var req = new HttpRequestMessage(HttpMethod.Post, $"http://127.0.0.1:{coordPort}/oflo/cluster/rebalance");
            if (!string.IsNullOrEmpty(token))
                req.Headers.TryAddWithoutValidation("Authorization", $"Bearer {token}");
            req.Content = new StringContent("{}", System.Text.Encoding.UTF8, "application/json");
            using var _ = await http.SendAsync(req, reqCts.Token);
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
