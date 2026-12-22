using System;
using System.Diagnostics;
using System.IO;
using System.Net.Http;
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
/// Atomic model & subagent slot switch orchestrator.
/// Snapshots engine-config.json before mutating, runs switch-engine.mjs, probes live router health,
/// and automatically restores the previous known-good configuration if engine startup fails.
/// </summary>
public sealed class EngineOrchestratorService
{
    private readonly OfloConfigStore _configStore;
    private readonly OllamaCatalogService _catalog;
    private readonly SemaphoreSlim _applyGate = new(1, 1);

    // Injectable delegates for deterministic rollback unit tests
    internal Func<string, string[], CancellationToken, Task<(int ExitCode, string Stderr)>>? SwitchRunnerOverride { get; set; }
    internal Func<int, string, CancellationToken, Task<bool>>? HealthProbeOverride { get; set; }

    public EngineOrchestratorService(OfloConfigStore configStore, OllamaCatalogService catalog)
    {
        _configStore = configStore;
        _catalog = catalog;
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

            long gpuVramMb = OllamaCatalogService.ProbeLocalGpuTotalVramMb();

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
                mode: targetMode,
                manualCount: targetManual,
                kvCacheType: targetKv);

            var nextConfig = prevConfig with
            {
                ActiveModel = targetModel,
                Slots = computedSlots,
                Training = string.IsNullOrWhiteSpace(prevConfig.Training.BaseModelTag) && !string.IsNullOrWhiteSpace(targetModel.Tag)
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

            var (exitCode, stderr) = await RunSwitchEngineAsync(engineDir, new[] { "--engine", engineTarget }, ct);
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
                var (fbExit, fbErr) = await RunSwitchEngineAsync(engineDir, new[] { "--engine", "ollama" }, ct);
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
            try { await RunSwitchEngineAsync(engineDir, new[] { "--engine", prevEngine }, ct); } catch { }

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

    private async Task<(int ExitCode, string Stderr)> RunSwitchEngineAsync(string engineDir, string[] args, CancellationToken ct)
    {
        if (SwitchRunnerOverride != null)
            return await SwitchRunnerOverride(engineDir, args, ct);

        string scriptPath = Path.Combine(engineDir, "switch-engine.mjs");
        if (!File.Exists(scriptPath))
            scriptPath = Path.Combine(_configStore.ResolveRepoRoot(), "local-aide", "engine", "switch-engine.mjs");
        if (!File.Exists(scriptPath))
            return (1, $"switch-engine.mjs not found at {scriptPath}");

        var psi = new ProcessStartInfo
        {
            FileName = "node",
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true
        };
        psi.ArgumentList.Add(scriptPath);
        foreach (var a in args) psi.ArgumentList.Add(a);

        using var p = Process.Start(psi);
        if (p == null) return (1, "Failed to spawn node switch-engine.mjs");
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
            return (124, "switch-engine.mjs timed out after 110s");
        }
        string stderr = (await errTask).Trim();
        string stdout = (await outTask).Trim();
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
        for (int i = 0; i < 15; i++)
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
