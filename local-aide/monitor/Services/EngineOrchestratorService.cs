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
public sealed class EngineOrchestratorService
{
    private readonly OfloConfigStore _configStore;
    private readonly OllamaCatalogService _catalog;
    private readonly SemaphoreSlim _applyGate = new(1, 1);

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
            args.Add(slots.KvCacheType.Trim().ToLowerInvariant());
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
        CancellationToken ct = default)
    {
        await _applyGate.WaitAsync(ct);
        try
        {
            var prevConfig = _configStore.Load();
            if (OfloConfigStore.ResolveEngineTargetMode(prevConfig) == EngineTargetMode.ClientUnpaired)
            {
                return new EngineApplyResult(
                    Ok: false,
                    Message: "Client PC is not paired with a GPU Server host. Pair a host in Settings → Connect before changing models or slots.",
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
                    ? "llama-server"
                    : (allowOllamaFallback ? "ollama" : "llama-server");
                if (!found.Capabilities.CanStageForLlamaServer && !allowOllamaFallback)
                {
                    return new EngineApplyResult(false, $"Model '{modelTag}' cannot stage into llama-server: {found.Capabilities.FallbackReason}", prevConfig, false, found.Capabilities.FallbackReason);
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

            var computedSlots = VramSlotCalculator.Calculate(
                targetModel.SizeBytes,
                gguf,
                gpuVramMb,
                logicalCores: Environment.ProcessorCount,
                freeSystemRamMb: freeRamMb,
                mode: targetMode,
                manualCount: targetManual,
                kvCacheType: targetKv);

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
            bool hadEngCfg = File.Exists(engCfgPath);
            if (hadEngCfg)
            {
                File.Copy(engCfgPath, engBakPath, overwrite: true);
            }

            // Persist & project new config
            var saved = _configStore.Save(nextConfig, projectCompatFiles: true);

            if (!restartEngine)
            {
                return new EngineApplyResult(true, $"Saved {saved.ActiveModel.Tag} ({saved.Slots.ResolvedCount} slots).", saved);
            }

            string engineTarget = string.Equals(saved.ActiveModel.EngineMode, "ollama", StringComparison.OrdinalIgnoreCase)
                ? "ollama"
                : "llama-server";

            var (exitCode, stderr) = await RunSwitchEngineAsync(
                engineDir,
                new[] { "--engine", engineTarget },
                targetConfig: saved,
                engineTarget: engineTarget,
                ct: ct);
            bool healthy = exitCode == 0 && await ProbeRouterHealthAsync(11434, engineTarget, ct);

            if (healthy)
            {
                try { if (File.Exists(engBakPath)) File.Delete(engBakPath); } catch { }
                return new EngineApplyResult(
                    true,
                    $"Engine ready: {saved.ActiveModel.Tag} on {engineTarget} ({saved.Slots.ResolvedCount} slots).",
                    saved);
            }

            // Optional graceful Ollama fallback if llama-server rejected an unsupported GGUF arch
            if (engineTarget == "llama-server" && allowOllamaFallback)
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
                        $"llama-server could not load {saved.ActiveModel.Tag}; fell back cleanly to Ollama ({saved.Slots.ResolvedCount} slots).",
                        saved);
                }
                stderr = $"{stderr}\nFallback error: {fbErr}".Trim();
            }

            // Atomic Rollback to previous known-good configuration (restore .bak AFTER compat projection so prior engine-config.json is restored byte-for-byte)
            var rolled = _configStore.Save(prevConfig, projectCompatFiles: true);
            if (hadEngCfg && File.Exists(engBakPath))
            {
                File.Copy(engBakPath, engCfgPath, overwrite: true);
                try { File.Delete(engBakPath); } catch { }
            }
            string prevEngine = string.Equals(prevConfig.ActiveModel.EngineMode, "ollama", StringComparison.OrdinalIgnoreCase)
                ? "ollama"
                : "llama-server";
            try
            {
                await RunSwitchEngineAsync(
                    engineDir,
                    new[] { "--engine", prevEngine },
                    targetConfig: rolled,
                    engineTarget: prevEngine,
                    ct: ct);
            }
            catch { }

            return new EngineApplyResult(
                false,
                $"Engine switch failed; rolled back to previous config ({rolled.ActiveModel.Tag}).",
                rolled,
                RolledBack: true,
                ErrorDetail: string.IsNullOrWhiteSpace(stderr) ? $"Exit code {exitCode}" : stderr);
        }
        finally
        {
            _applyGate.Release();
        }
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
        bool useRustHotPath = string.Equals(engineTarget, "llama-server", StringComparison.OrdinalIgnoreCase)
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
            return (124, $"{runnerLabel} timed out after 110s");
        }
        // Detached daemons (llama-server / jstack-router) spawned by switch-engine may inherit
        // stdout/stderr pipe handles; bound the post-exit pipe drain so we never hang waiting for EOF.
        await Task.WhenAny(Task.WhenAll(errTask, outTask), Task.Delay(750));
        string stderr = errTask.IsCompletedSuccessfully ? errTask.Result.Trim() : "";
        string stdout = outTask.IsCompletedSuccessfully ? outTask.Result.Trim() : "";
        return (p.ExitCode, string.IsNullOrWhiteSpace(stderr) ? stdout : stderr);
    }

    private async Task<bool> ProbeRouterHealthAsync(int routerPort, string engineMode, CancellationToken ct)
    {
        if (HealthProbeOverride != null)
            return await HealthProbeOverride(routerPort, engineMode, ct);

        string url = engineMode == "ollama"
            ? $"http://127.0.0.1:{routerPort}/api/tags"
            : $"http://127.0.0.1:{routerPort}/router/health";

        using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(3) };
        for (int i = 0; i < 45; i++)
        {
            ct.ThrowIfCancellationRequested();
            try
            {
                using var resp = await http.GetAsync(url, ct);
                if (resp.IsSuccessStatusCode) return true;
            }
            catch { }
            await Task.Delay(500, ct);
        }
        return false;
    }
}
