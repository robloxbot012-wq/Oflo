using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

public interface IServerModeExecutor
{
    Task<ServerModeOperationResult> ExecuteAsync(
        ServerModeActionKind action,
        string? toolkitRoot,
        string stateDir,
        bool helperInstalled,
        CancellationToken ct);
}

public sealed class DefaultServerModeExecutor : IServerModeExecutor
{
    public async Task<ServerModeOperationResult> ExecuteAsync(
        ServerModeActionKind action,
        string? toolkitRoot,
        string stateDir,
        bool helperInstalled,
        CancellationToken ct)
    {
        string taskName = ServerModeController.ResolveTaskName(action);
        string lastOpPath = Path.Combine(stateDir, "last-operation.json");
        DateTime beforeWriteUtc = File.Exists(lastOpPath) ? File.GetLastWriteTimeUtc(lastOpPath) : DateTime.MinValue;

        if (helperInstalled)
        {
            var candidateTasks = new List<string> { taskName };
            string? legacyTask = ServerModeController.ResolveLegacyFallbackTaskName(action);
            if (!string.IsNullOrWhiteSpace(legacyTask)
                && !string.Equals(legacyTask, taskName, StringComparison.OrdinalIgnoreCase))
            {
                candidateTasks.Add(legacyTask);
            }

            foreach (string candidateTask in candidateTasks)
            {
                var taskRun = await RunProcessAsync("schtasks.exe", $"/Run /TN \"\\LocalAideServerMode\\{candidateTask}\"", useShellExecute: false, verb: null, TimeSpan.FromSeconds(30), ct);
                if (taskRun.ExitCode == 0)
                {
                    var waited = await WaitForOperationResultAsync(lastOpPath, beforeWriteUtc, TimeSpan.FromSeconds(90), ct);
                    if (waited != null) return waited;
                    return new ServerModeOperationResult
                    {
                        Ok = false,
                        Action = action.ToString(),
                        ExitCode = -1,
                        Summary = $"Timed out waiting for scheduled task \\LocalAideServerMode\\{candidateTask} to finish."
                    };
                }
            }
        }

        // Clean single-prompt UAC runas fallback when helper tasks are not installed
        if (string.IsNullOrWhiteSpace(toolkitRoot) || !File.Exists(Path.Combine(toolkitRoot, "server-mode.ps1")))
        {
            return new ServerModeOperationResult
            {
                Ok = false,
                Action = action.ToString(),
                ExitCode = 2,
                Summary = "Server Mode toolkit is not installed on this machine."
            };
        }

        string tempResult = Path.Combine(Path.GetTempPath(), $"server-mode-result-{Guid.NewGuid():N}.json");
        string psArgs = ServerModeController.BuildFallbackPowerShellArgs(action, toolkitRoot, stateDir, tempResult);
        try
        {
            var uacRun = await RunProcessAsync("powershell.exe", psArgs, useShellExecute: true, verb: "runas", TimeSpan.FromSeconds(120), ct);
            if (File.Exists(tempResult))
            {
                try
                {
                    var raw = await File.ReadAllTextAsync(tempResult, Encoding.UTF8, ct);
                    var parsed = ServerModeController.ParseOperationResultJson(raw);
                    if (parsed != null) return parsed;
                }
                catch { }
            }
            return new ServerModeOperationResult
            {
                Ok = uacRun.ExitCode == 0,
                Action = action.ToString(),
                ExitCode = uacRun.ExitCode,
                Summary = uacRun.ExitCode == 0
                    ? $"Server Mode action {action} completed."
                    : (uacRun.ExitCode == 124
                        ? $"Server Mode action {action} timed out after 120s."
                        : $"Server Mode action {action} failed (exit {uacRun.ExitCode}).")
            };
        }
        catch (Win32Exception ex) when (ex.NativeErrorCode == 1223)
        {
            return new ServerModeOperationResult
            {
                Ok = false,
                Action = action.ToString(),
                ExitCode = 1223,
                CancelledByUser = true,
                Summary = "Server Mode toggle cancelled (UAC prompt declined)."
            };
        }
        finally
        {
            try { if (File.Exists(tempResult)) File.Delete(tempResult); } catch { }
        }
    }

    private static async Task<(int ExitCode, string StdOut, string StdErr)> RunProcessAsync(
        string fileName,
        string arguments,
        bool useShellExecute,
        string? verb,
        TimeSpan timeout,
        CancellationToken ct)
    {
        var psi = new ProcessStartInfo
        {
            FileName = fileName,
            Arguments = arguments,
            UseShellExecute = useShellExecute,
            CreateNoWindow = !useShellExecute,
            WindowStyle = ProcessWindowStyle.Hidden,
            RedirectStandardOutput = !useShellExecute,
            RedirectStandardError = !useShellExecute
        };
        if (!string.IsNullOrEmpty(verb)) psi.Verb = verb;

        using var proc = Process.Start(psi);
        if (proc == null) return (-1, "", "");

        // Drain stdout and stderr concurrently to prevent classic 4KB OS pipe buffer deadlocks.
        Task<string>? outTask = !useShellExecute ? proc.StandardOutput.ReadToEndAsync() : null;
        Task<string>? errTask = !useShellExecute ? proc.StandardError.ReadToEndAsync() : null;

        using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        timeoutCts.CancelAfter(timeout);

        try
        {
            await proc.WaitForExitAsync(timeoutCts.Token);
        }
        catch (OperationCanceledException)
        {
            try { if (!proc.HasExited) proc.Kill(entireProcessTree: true); } catch { }
            await ObservePipeTasksAsync(outTask, errTask, 500);
            if (ct.IsCancellationRequested)
                throw;
            return (124, "", $"{fileName} timed out after {(int)timeout.TotalSeconds}s.");
        }

        await ObservePipeTasksAsync(outTask, errTask, 2000);
        string stdout = outTask != null && outTask.IsCompletedSuccessfully ? outTask.Result : "";
        string stderr = errTask != null && errTask.IsCompletedSuccessfully ? errTask.Result : "";
        return (proc.ExitCode, stdout, stderr);
    }

    private static async Task ObservePipeTasksAsync(Task<string>? outTask, Task<string>? errTask, int drainTimeoutMs)
    {
        if (outTask == null && errTask == null) return;
        try
        {
            Task drain = (outTask != null && errTask != null)
                ? Task.WhenAll(outTask, errTask)
                : (outTask ?? errTask)!;
            await Task.WhenAny(drain, Task.Delay(drainTimeoutMs));
        }
        catch { }

        ObservePipeTask(outTask);
        ObservePipeTask(errTask);
    }

    private static void ObservePipeTask(Task<string>? task)
    {
        if (task == null) return;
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

    private static async Task<ServerModeOperationResult?> WaitForOperationResultAsync(
        string lastOpPath,
        DateTime previousWriteUtc,
        TimeSpan timeout,
        CancellationToken ct)
    {
        var deadline = DateTime.UtcNow + timeout;
        while (DateTime.UtcNow < deadline && !ct.IsCancellationRequested)
        {
            await Task.Delay(300, ct);
            try
            {
                if (!File.Exists(lastOpPath)) continue;
                var mtime = File.GetLastWriteTimeUtc(lastOpPath);
                if (mtime <= previousWriteUtc) continue;
                using var fs = new FileStream(lastOpPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
                using var sr = new StreamReader(fs, Encoding.UTF8);
                var raw = await sr.ReadToEndAsync();
                var parsed = ServerModeController.ParseOperationResultJson(raw);
                if (parsed != null) return parsed;
            }
            catch { }
        }
        return null;
    }
}

public sealed record ServerModeLiveMetrics(
    double GpuVramTotalMb = 0,
    double GpuVramUsedMb = 0,
    double GpuVramFreeMb = 0,
    double GpuTempC = 0,
    double GpuUtilPct = 0,
    double RamTotalGb = 0,
    double RamFreeGb = 0,
    int PairedClientCount = 0
);

public sealed class ServerModeController
{
    public const string ProgramDataRoot = @"C:\ProgramData\LocalAideServerMode";
    private readonly IServerModeExecutor _executor;
    private readonly string? _toolkitOverride;
    private readonly string? _stateDirOverride;
    private readonly SemaphoreSlim _singleFlight = new(1, 1);

    public Func<ServerModeLiveMetrics>? LiveMetricsProvider { get; set; }
    public Func<int>? PairedClientCountProvider { get; set; }

    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNameCaseInsensitive = true
    };

    public ServerModeController(
        IServerModeExecutor? executor = null,
        string? toolkitOverride = null,
        string? stateDirOverride = null)
    {
        _executor = executor ?? new DefaultServerModeExecutor();
        _toolkitOverride = toolkitOverride;
        _stateDirOverride = stateDirOverride;
    }

    public bool IsTransitioning => _singleFlight.CurrentCount == 0;

    public static ServerModeActionKind ToLevelAction(ServerModeLevel level) => level switch
    {
        ServerModeLevel.Low => ServerModeActionKind.ApplyLow,
        ServerModeLevel.Aggressive => ServerModeActionKind.ApplyAggressive,
        _ => ServerModeActionKind.ApplyMedium
    };

    public static ServerModeLevel? TryMapActionToLevel(ServerModeActionKind action) => action switch
    {
        ServerModeActionKind.ApplyLow => ServerModeLevel.Low,
        ServerModeActionKind.ApplyMedium or ServerModeActionKind.ApplySafe => ServerModeLevel.Medium,
        ServerModeActionKind.ApplyAggressive or ServerModeActionKind.ApplyDedicatedAI => ServerModeLevel.Aggressive,
        _ => null
    };

    public static string? ResolveLegacyFallbackTaskName(ServerModeActionKind action) => action switch
    {
        ServerModeActionKind.ApplyLow        => "Apply-Safe",
        ServerModeActionKind.ApplyMedium     => "Apply-Safe",
        ServerModeActionKind.ApplyAggressive => "Apply-DedicatedAI",
        _ => null
    };

    public static string ResolveTaskName(ServerModeActionKind action) => action switch
    {
        ServerModeActionKind.ApplyLow         => "Apply-Low",
        ServerModeActionKind.ApplyMedium      => "Apply-Medium",
        ServerModeActionKind.ApplyAggressive  => "Apply-Aggressive",
        ServerModeActionKind.ApplySafe        => "Apply-Safe",
        ServerModeActionKind.ApplyDedicatedAI => "Apply-DedicatedAI",
        ServerModeActionKind.RestoreLive      => "Restore-Live",
        ServerModeActionKind.RestoreFull      => "Restore-Full",
        ServerModeActionKind.Reconcile        => "Reconcile",
        _ => throw new ArgumentOutOfRangeException(nameof(action), action, "Unsupported Server Mode action.")
    };

    public static bool TryParseAction(string? raw, out ServerModeActionKind action)
    {
        action = default;
        if (string.IsNullOrWhiteSpace(raw)) return false;
        string trimmed = raw.Trim();
        if (trimmed.Equals("low", StringComparison.OrdinalIgnoreCase)) { action = ServerModeActionKind.ApplyLow; return true; }
        if (trimmed.Equals("medium", StringComparison.OrdinalIgnoreCase)) { action = ServerModeActionKind.ApplyMedium; return true; }
        if (trimmed.Equals("aggressive", StringComparison.OrdinalIgnoreCase)) { action = ServerModeActionKind.ApplyAggressive; return true; }
        return Enum.TryParse(trimmed, ignoreCase: true, out action) && Enum.IsDefined(typeof(ServerModeActionKind), action);
    }

    public static string BuildFallbackPowerShellArgs(
        ServerModeActionKind action,
        string toolkitRoot,
        string stateDir,
        string resultFile)
    {
        string ctl = Path.Combine(toolkitRoot, "server-mode.ps1");
        string actionFlags = action switch
        {
            ServerModeActionKind.ApplyLow         => "-Action Apply -Level Low",
            ServerModeActionKind.ApplyMedium      => "-Action Apply -Level Medium",
            ServerModeActionKind.ApplyAggressive  => "-Action Apply -Level Aggressive",
            ServerModeActionKind.ApplySafe        => "-Action Apply -Level Medium",
            ServerModeActionKind.ApplyDedicatedAI => "-Action Apply -Level Aggressive",
            ServerModeActionKind.RestoreLive      => "-Action Restore -Scope All",
            ServerModeActionKind.RestoreFull      => "-Action Restore -Scope All -RevertBootTier",
            ServerModeActionKind.Reconcile        => "-Action Reconcile",
            _ => throw new ArgumentOutOfRangeException(nameof(action), action, null)
        };
        return $"-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File \"{ctl}\" {actionFlags} -StateDir \"{stateDir}\" -ResultFile \"{resultFile}\"";
    }

    internal static bool ToolkitSupportsLevels(string? toolkitDir)
    {
        if (string.IsNullOrWhiteSpace(toolkitDir)) return false;
        string ctl = Path.Combine(toolkitDir, "server-mode.ps1");
        if (!File.Exists(ctl)) return false;
        try
        {
            // Read only header (first 2 KB) to verify v2.1+ 3-level Low/Medium/Aggressive parameter exists
            using var fs = new FileStream(ctl, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            var buf = new byte[2048];
            int n = fs.Read(buf, 0, buf.Length);
            string head = Encoding.UTF8.GetString(buf, 0, n);
            return head.Contains("$Level", StringComparison.OrdinalIgnoreCase);
        }
        catch
        {
            return false;
        }
    }

    public (string? ToolkitRoot, string StateDir, bool HelperBinPresent) DiscoverPaths()
    {
        string progBin = Path.Combine(ProgramDataRoot, "bin");
        string progState = Path.Combine(ProgramDataRoot, "state");
        bool helperBinPresent = File.Exists(Path.Combine(progBin, "server-mode.ps1")) && ToolkitSupportsLevels(progBin);

        if (!string.IsNullOrWhiteSpace(_stateDirOverride))
        {
            string? tk = !string.IsNullOrWhiteSpace(_toolkitOverride)
                ? _toolkitOverride
                : (helperBinPresent ? progBin : null);
            return (tk, _stateDirOverride, helperBinPresent);
        }

        if (helperBinPresent)
            return (progBin, progState, true);

        var candidates = new List<string>();
        void AddCand(string? p)
        {
            if (string.IsNullOrWhiteSpace(p)) return;
            try
            {
                string full = Path.GetFullPath(p.Trim());
                if (!candidates.Exists(c => string.Equals(c, full, StringComparison.OrdinalIgnoreCase)))
                    candidates.Add(full);
            }
            catch { }
        }

        AddCand(_toolkitOverride);
        AddCand(Environment.GetEnvironmentVariable("SERVER_MODE_DIR"));

        // Prefer the current Oflo installation's bundled server-mode/ toolkit first (supports Low/Medium/Aggressive)
        string? exeRoot = AutoUpdateService.DeriveInstallRootFromExe(Environment.ProcessPath);
        if (!string.IsNullOrWhiteSpace(exeRoot))
            AddCand(Path.Combine(exeRoot, "server-mode"));
        AddCand(Path.Combine(AppContext.BaseDirectory, "server-mode"));

        string userHome = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        AddCand(Path.Combine(userHome, "Offload", "server-mode"));
        AddCand(Path.Combine(userHome, ".gemini", "antigravity", "scratch", "Offload", "server-mode"));
        AddCand(progBin);
        AddCand(Path.Combine(userHome, "local-aide-server"));
        AddCand(Path.Combine(userHome, ".gemini", "antigravity", "scratch", "JStack", "server-mode"));

        // Pass 1: strictly prefer a v2.1+ toolkit supporting -Level Low|Medium|Aggressive
        foreach (var c in candidates)
        {
            if (ToolkitSupportsLevels(c))
                return (c, Path.Combine(c, "state"), false);
        }

        // Pass 2: fallback to any discovered legacy server-mode.ps1
        foreach (var c in candidates)
        {
            if (File.Exists(Path.Combine(c, "server-mode.ps1")))
                return (c, Path.Combine(c, "state"), false);
        }
        return (null, progState, false);
    }

    public ServerModeSnapshot ReadStatus(DateTime? currentBootUtcOverride = null)
    {
        var (toolkitRoot, stateDir, helperBinPresent) = DiscoverPaths();
        return ReadStatusCore(toolkitRoot, stateDir, helperBinPresent, currentBootUtcOverride);
    }

    private ServerModeSnapshot ReadStatusCore(
        string? toolkitRoot,
        string stateDir,
        bool helperBinPresent,
        DateTime? currentBootUtcOverride)
    {
        string statePath = Path.Combine(stateDir, "server-mode-state.json");
        ServerModeSnapshot snap;
        if (File.Exists(statePath))
        {
            try
            {
                using var fs = new FileStream(statePath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
                using var sr = new StreamReader(fs, Encoding.UTF8);
                var raw = sr.ReadToEnd();
                snap = ParseStateJson(raw, currentBootUtcOverride);
                if (helperBinPresent && !snap.HelperInstalled) snap.HelperInstalled = true;
            }
            catch
            {
                snap = new ServerModeSnapshot
                {
                    Phase = nameof(ServerModePhase.Unknown),
                    MachineName = Environment.MachineName,
                    HelperInstalled = helperBinPresent,
                    FailedModules = new List<string> { "Corrupt server-mode-state.json" }
                };
            }
        }
        else if (string.IsNullOrWhiteSpace(toolkitRoot))
        {
            snap = new ServerModeSnapshot
            {
                Phase = nameof(ServerModePhase.NotInstalled),
                MachineName = Environment.MachineName,
                HelperInstalled = false
            };
        }
        else
        {
            snap = new ServerModeSnapshot
            {
                Phase = nameof(ServerModePhase.NormalDesktop),
                Enabled = false,
                MachineName = Environment.MachineName,
                HelperInstalled = helperBinPresent
            };
        }

        PopulateLiveTelemetry(snap);
        return snap;
    }

    private void PopulateLiveTelemetry(ServerModeSnapshot snap)
    {
        // Derive activeLevel cleanly if not explicitly recorded in state file
        if (string.IsNullOrWhiteSpace(snap.ActiveLevel))
        {
            if (!snap.Enabled)
            {
                snap.ActiveLevel = "desktop";
            }
            else if (!string.IsNullOrWhiteSpace(snap.ActiveProfile))
            {
                snap.ActiveLevel = ServerModeConfig.NormalizeLevel(snap.ActiveProfile);
            }
            else if (snap.ParsedPhase == ServerModePhase.ServerModeDedicatedAI_Active
                     || snap.ParsedPhase == ServerModePhase.ServerModeDedicatedAI_RebootPending)
            {
                snap.ActiveLevel = "aggressive";
            }
            else if (snap.ParsedPhase == ServerModePhase.ServerModeSafe)
            {
                snap.ActiveLevel = "medium";
            }
        }

        if (snap.StoppedServiceCount <= 0 && snap.ServicesSuspendedCount > 0)
            snap.StoppedServiceCount = snap.ServicesSuspendedCount;
        if (snap.TrimmedProcessCount <= 0 && snap.ProcessesTrimmedCount > 0)
            snap.TrimmedProcessCount = snap.ProcessesTrimmedCount;

        // Populate live RAM metrics (zero process spawn)
        if (LiveMetricsProvider != null)
        {
            try
            {
                var live = LiveMetricsProvider();
                if (live.GpuVramTotalMb > 0) snap.GpuVramTotalMb = live.GpuVramTotalMb;
                if (live.GpuVramUsedMb > 0) snap.GpuVramUsedMb = live.GpuVramUsedMb;
                if (live.GpuVramFreeMb > 0) snap.GpuVramFreeMb = live.GpuVramFreeMb;
                else if (snap.GpuVramTotalMb > 0 && snap.GpuVramUsedMb >= 0)
                    snap.GpuVramFreeMb = Math.Max(0, snap.GpuVramTotalMb - snap.GpuVramUsedMb);
                if (live.GpuTempC > 0) snap.GpuTempC = live.GpuTempC;
                if (live.GpuUtilPct >= 0 && live.GpuVramTotalMb > 0) snap.GpuUtilPct = live.GpuUtilPct;
                if (live.RamTotalGb > 0) snap.RamTotalGb = live.RamTotalGb;
                if (live.RamFreeGb > 0) snap.RamFreeGb = live.RamFreeGb;
                if (live.PairedClientCount > 0) snap.PairedClientCount = live.PairedClientCount;
            }
            catch { }
        }

        if (PairedClientCountProvider != null)
        {
            try { snap.PairedClientCount = Math.Max(0, PairedClientCountProvider()); }
            catch { }
        }

        if (snap.RamTotalGb <= 0)
        {
            var (totalGb, freeGb) = ProbeLocalSystemRamGb();
            if (totalGb > 0) snap.RamTotalGb = totalGb;
            if (freeGb > 0) snap.RamFreeGb = freeGb;
        }
    }

    [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
    private struct MemoryStatusEx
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

    [System.Runtime.InteropServices.DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GlobalMemoryStatusEx(ref MemoryStatusEx lpBuffer);

    internal static (double TotalGb, double FreeGb) ProbeLocalSystemRamGb()
    {
        try
        {
            if (OperatingSystem.IsWindows())
            {
                var mem = new MemoryStatusEx { dwLength = (uint)System.Runtime.InteropServices.Marshal.SizeOf<MemoryStatusEx>() };
                if (GlobalMemoryStatusEx(ref mem) && mem.ullTotalPhys > 0)
                {
                    double totalGb = Math.Round(mem.ullTotalPhys / (1024.0 * 1024.0 * 1024.0), 2);
                    double freeGb = Math.Round(mem.ullAvailPhys / (1024.0 * 1024.0 * 1024.0), 2);
                    return (totalGb, freeGb);
                }
            }
            var gcInfo = GC.GetGCMemoryInfo();
            if (gcInfo.TotalAvailableMemoryBytes > 0)
            {
                return (Math.Round(gcInfo.TotalAvailableMemoryBytes / (1024.0 * 1024.0 * 1024.0), 2), 0);
            }
        }
        catch { }
        return (0, 0);
    }

    public static ServerModeSnapshot ParseStateJson(string? json, DateTime? currentBootUtcOverride = null)
    {
        if (string.IsNullOrWhiteSpace(json))
        {
            return new ServerModeSnapshot { Phase = nameof(ServerModePhase.Unknown) };
        }
        try
        {
            var snap = JsonSerializer.Deserialize<ServerModeSnapshot>(json, JsonOpts);
            if (snap == null || string.IsNullOrWhiteSpace(snap.Phase))
                return new ServerModeSnapshot { Phase = nameof(ServerModePhase.Unknown) };

            if (!Enum.TryParse<ServerModePhase>(snap.Phase, ignoreCase: true, out var phase))
            {
                snap.Phase = nameof(ServerModePhase.Unknown);
                return snap;
            }

            // Reconcile stale RebootPending optimistically if boot time advanced (real verification runs via Reconcile task)
            if (currentBootUtcOverride.HasValue)
            {
                if (phase == ServerModePhase.ServerModeDedicatedAI_RebootPending
                    && DateTime.TryParse(snap.AppliedAtBootUtc, out var appBoot)
                    && currentBootUtcOverride.Value > appBoot.ToUniversalTime().AddSeconds(5))
                {
                    snap.Phase = nameof(ServerModePhase.ServerModeDedicatedAI_Active);
                    snap.RebootPending = false;
                }
                else if (phase == ServerModePhase.NormalDesktop_RebootPending
                    && DateTime.TryParse(snap.RestoredAtBootUtc, out var resBoot)
                    && currentBootUtcOverride.Value > resBoot.ToUniversalTime().AddSeconds(5))
                {
                    snap.Phase = nameof(ServerModePhase.NormalDesktop);
                    snap.RebootPending = false;
                    snap.BootTierApplied = false;
                }
            }
            NormalizeReclaimedMetrics(snap);
            return snap;
        }
        catch
        {
            return new ServerModeSnapshot
            {
                Phase = nameof(ServerModePhase.Unknown),
                FailedModules = new List<string> { "Invalid JSON in server-mode-state.json" }
            };
        }
    }

    private static void NormalizeReclaimedMetrics(ServerModeSnapshot snap)
    {
        var m = snap.Metrics;
        var s = snap.Summary;

        double ramReclaimed = snap.RamReclaimedMb > 0 ? snap.RamReclaimedMb
            : (m != null && m.RamReclaimedMb > 0 ? m.RamReclaimedMb
            : (s != null && s.RamReclaimedMb > 0 ? s.RamReclaimedMb
            : (s?.RamFreedMb ?? 0.0)));
        double beforeRam = snap.BeforeRamUsedMb > 0 ? snap.BeforeRamUsedMb
            : (m != null && m.BeforeRamUsedMb > 0 ? m.BeforeRamUsedMb : (s?.BeforeRamUsedMb ?? 0.0));
        double afterRam = snap.AfterRamUsedMb > 0 ? snap.AfterRamUsedMb
            : (m != null && m.AfterRamUsedMb > 0 ? m.AfterRamUsedMb : (s?.AfterRamUsedMb ?? 0.0));
        if (ramReclaimed <= 0 && beforeRam > afterRam && afterRam > 0)
            ramReclaimed = Math.Round(beforeRam - afterRam, 1);

        double cpuDelta = Math.Abs(snap.CpuDeltaPct) > 0.001 ? snap.CpuDeltaPct
            : (m != null && Math.Abs(m.CpuDeltaPct) > 0.001 ? m.CpuDeltaPct : (s?.CpuDeltaPct ?? 0.0));
        double vramFreed = snap.GpuVramFreedMb > 0 ? snap.GpuVramFreedMb
            : (m != null && m.GpuVramFreedMb > 0 ? m.GpuVramFreedMb : (s?.GpuVramFreedMb ?? 0.0));
        int procsTrimmed = snap.ProcessesTrimmedCount > 0 ? snap.ProcessesTrimmedCount
            : (m != null && m.ProcessesTrimmedCount > 0 ? m.ProcessesTrimmedCount : (s?.ProcessesTrimmedCount ?? 0));
        int svcsSuspended = snap.ServicesSuspendedCount > 0 ? snap.ServicesSuspendedCount
            : (m != null && m.ServicesSuspendedCount > 0 ? m.ServicesSuspendedCount
            : (s != null && s.ServicesSuspendedCount > 0 ? s.ServicesSuspendedCount : (s?.ServicesModified ?? 0)));
        string powerPlan = !string.IsNullOrWhiteSpace(snap.ActivePowerPlan) ? snap.ActivePowerPlan
            : (!string.IsNullOrWhiteSpace(m?.ActivePowerPlan) ? m!.ActivePowerPlan : (s?.ActivePowerPlan ?? ""));

        snap.RamReclaimedMb = ramReclaimed;
        snap.BeforeRamUsedMb = beforeRam;
        snap.AfterRamUsedMb = afterRam;
        snap.CpuDeltaPct = cpuDelta;
        snap.GpuVramFreedMb = vramFreed;
        snap.ProcessesTrimmedCount = procsTrimmed;
        snap.ServicesSuspendedCount = svcsSuspended;
        if (snap.StoppedServiceCount <= 0) snap.StoppedServiceCount = svcsSuspended;
        if (snap.TrimmedProcessCount <= 0) snap.TrimmedProcessCount = procsTrimmed;
        snap.ActivePowerPlan = powerPlan;

        snap.Summary ??= new ServerModeSummary();
        snap.Summary.RamReclaimedMb = ramReclaimed;
        if (snap.Summary.RamFreedMb <= 0) snap.Summary.RamFreedMb = ramReclaimed;
        snap.Summary.BeforeRamUsedMb = beforeRam;
        snap.Summary.AfterRamUsedMb = afterRam;
        snap.Summary.CpuDeltaPct = cpuDelta;
        snap.Summary.GpuVramFreedMb = vramFreed;
        snap.Summary.ProcessesTrimmedCount = procsTrimmed;
        snap.Summary.ServicesSuspendedCount = svcsSuspended;
        snap.Summary.ActivePowerPlan = powerPlan;
    }

    public static ServerModeOperationResult? ParseOperationResultJson(string? json)
    {
        if (string.IsNullOrWhiteSpace(json)) return null;
        try
        {
            var res = JsonSerializer.Deserialize<ServerModeOperationResult>(json, JsonOpts);
            if (res == null) return null;
            res.Ok = res.ExitCode == 0;
            return res;
        }
        catch
        {
            return null;
        }
    }

    public Task<ServerModeOperationResult> ExecuteApplyLevelAsync(ServerModeLevel level, CancellationToken ct = default)
        => ExecuteActionAsync(ToLevelAction(level), ct);

    public async Task<ServerModeOperationResult> ExecuteActionAsync(ServerModeActionKind action, CancellationToken ct = default)
    {
        if (!await _singleFlight.WaitAsync(0, ct))
        {
            return new ServerModeOperationResult
            {
                Ok = false,
                Action = action.ToString(),
                ExitCode = 409,
                Summary = "Another Server Mode transition is already in progress."
            };
        }
        try
        {
            var (toolkitRoot, stateDir, helperBinPresent) = DiscoverPaths();
            var current = ReadStatusCore(toolkitRoot, stateDir, helperBinPresent, currentBootUtcOverride: null);
            bool useHelper = helperBinPresent || current.HelperInstalled;
            return await _executor.ExecuteAsync(action, toolkitRoot, stateDir, useHelper, ct);
        }
        finally
        {
            _singleFlight.Release();
        }
    }
}
