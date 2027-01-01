using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading;
using System.Threading.Tasks;

namespace LocalAideMonitor.Services;

public sealed record LocalAgentStopResult(
    int StoppedJobs,
    int KilledProcesses,
    int ReleasedSlots,
    int NotifiedRemote,
    string Message);

public sealed class LocalAgentStopService
{
    private readonly string _stateDir;
    private readonly Func<int, bool> _killNodePid;
    private readonly string _machineName;

    public LocalAgentStopService(
        string? stateDir = null,
        Func<int, bool>? killNodePid = null,
        string? machineName = null)
    {
        _stateDir = !string.IsNullOrWhiteSpace(stateDir)
            ? stateDir
            : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "local-aide", "state");
        _killNodePid = killNodePid ?? TryKillVerifiedNodeProcess;
        _machineName = !string.IsNullOrWhiteSpace(machineName) ? machineName : Environment.MachineName;
    }

    public Task<LocalAgentStopResult> StopSlotOrJobAsync(
        string? jobId,
        int? slotNumber,
        StatsPoller? poller = null,
        CancellationToken ct = default)
        => StopInternalAsync(jobId, slotNumber, stopAll: false, poller, ct);

    public Task<LocalAgentStopResult> StopAllAsync(
        StatsPoller? poller = null,
        CancellationToken ct = default)
        => StopInternalAsync(jobId: null, slotNumber: null, stopAll: true, poller, ct);

    private async Task<LocalAgentStopResult> StopInternalAsync(
        string? jobId,
        int? slotNumber,
        bool stopAll,
        StatsPoller? poller,
        CancellationToken ct)
    {
        string agentsDir = Path.Combine(_stateDir, "agents");
        string slotsDir = Path.Combine(_stateDir, "slots");

        int stoppedJobs = 0;
        int killedPids = 0;
        int releasedSlots = 0;
        int notifiedRemote = 0;

        var killedPidSet = new HashSet<int>();
        var targetSlots = new HashSet<int>();
        var jobsToNotify = new List<(string JobId, int Slot)>();

        if (slotNumber is >= 1 and <= 5)
            targetSlots.Add(slotNumber.Value);

        // 1. Scan agent JSON files for matching active (running/queued) local agents
        if (Directory.Exists(agentsDir))
        {
            foreach (string file in Directory.EnumerateFiles(agentsDir, "*.json"))
            {
                ct.ThrowIfCancellationRequested();
                try
                {
                    string raw = File.ReadAllText(file, Encoding.UTF8);
                    var node = JsonNode.Parse(raw) as JsonObject;
                    if (node == null) continue;

                    string fileJobId = node["jobId"]?.GetValue<string>() ?? Path.GetFileNameWithoutExtension(file);
                    string status = (node["status"]?.GetValue<string>() ?? "").Trim().ToLowerInvariant();
                    int fileSlot = node["slot"]?.GetValue<int?>() ?? 0;
                    int filePid = node["pid"]?.GetValue<int?>() ?? 0;
                    string srcHost = node["sourceHost"]?.GetValue<string>() ?? "";

                    bool isActive = status is "running" or "queued";
                    bool matches = stopAll
                        ? isActive
                        : (!string.IsNullOrWhiteSpace(jobId) && string.Equals(fileJobId, jobId, StringComparison.OrdinalIgnoreCase))
                          || (slotNumber.HasValue && fileSlot == slotNumber.Value && isActive);

                    if (!matches) continue;

                    // Write cooperative cancel flag first so runner aborts in-flight HTTP stream
                    string cancelFlag = Path.Combine(agentsDir, $"{fileJobId}.cancel");
                    try { File.WriteAllText(cancelFlag, DateTimeOffset.UtcNow.ToString("o"), Encoding.UTF8); } catch { }

                    // Terminate verified node process if it lives on this machine
                    bool sameHost = string.IsNullOrWhiteSpace(srcHost)
                        || string.Equals(srcHost, _machineName, StringComparison.OrdinalIgnoreCase);
                    if (sameHost && filePid > 0 && killedPidSet.Add(filePid))
                    {
                        if (_killNodePid(filePid))
                            killedPids++;
                    }

                    // Mark state file stopped immediately so UI updates cleanly
                    node["status"] = "stopped";
                    node["cancelRequested"] = true;
                    node["error"] = "Stopped by user from dashboard";
                    node["lastAction"] = "stopped by user";
                    node["updatedAt"] = DateTimeOffset.UtcNow.ToString("o");
                    WriteFileAtomic(file, node.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));

                    stoppedJobs++;
                    if (fileSlot is >= 1 and <= 5) targetSlots.Add(fileSlot);
                    jobsToNotify.Add((fileJobId, fileSlot));
                }
                catch
                {
                }
            }
        }

        // 2. Check slot lock files (handles both local agents and single-shot local-aide slot calls)
        if (Directory.Exists(slotsDir))
        {
            var slotsToInspect = stopAll
                ? Enumerable.Range(1, 5)
                : targetSlots.AsEnumerable();

            foreach (int slot in slotsToInspect)
            {
                string lockPath = Path.Combine(slotsDir, $"slot-{slot}.lock");
                if (!File.Exists(lockPath)) continue;

                try
                {
                    string owner = File.ReadAllText(lockPath, Encoding.UTF8).Trim();
                    int colon = owner.LastIndexOf(':');
                    string lockHost = colon > 0 ? owner[..colon].Trim() : "";
                    int lockPid = colon > 0 && int.TryParse(owner[(colon + 1)..].Trim(), out int p) ? p : 0;

                    bool sameHost = string.IsNullOrWhiteSpace(lockHost)
                        || string.Equals(lockHost, _machineName, StringComparison.OrdinalIgnoreCase);
                    if (sameHost && lockPid > 0 && killedPidSet.Add(lockPid))
                    {
                        if (_killNodePid(lockPid))
                            killedPids++;
                    }

                    File.Delete(lockPath);
                    releasedSlots++;
                }
                catch
                {
                }
            }
        }

        // 3. Also match any active host jobs from poller snapshot so the host clears slot immediately
        if (poller != null)
        {
            var snapJobs = poller.Latest?.ActiveJobs ?? new List<Models.ActiveJob>();
            foreach (var aj in snapJobs)
            {
                bool matches = stopAll
                    || (!string.IsNullOrWhiteSpace(jobId) && string.Equals(aj.JobId, jobId, StringComparison.OrdinalIgnoreCase))
                    || (slotNumber.HasValue && aj.Slot == slotNumber.Value);
                if (!matches) continue;
                if (!jobsToNotify.Any(x => string.Equals(x.JobId, aj.JobId, StringComparison.OrdinalIgnoreCase)))
                {
                    jobsToNotify.Add((aj.JobId, aj.Slot));
                }
            }

            if (!string.IsNullOrWhiteSpace(jobId) &&
                !jobsToNotify.Any(x => string.Equals(x.JobId, jobId, StringComparison.OrdinalIgnoreCase)))
            {
                jobsToNotify.Add((jobId!, slotNumber ?? 0));
            }

            foreach (var (jid, sl) in jobsToNotify)
            {
                if (string.IsNullOrWhiteSpace(jid)) continue;
                if (await poller.FinishActiveJobAsync(jid, sl, "Stopped by user from dashboard", ct))
                    notifiedRemote++;
            }
        }

        int totalActions = stoppedJobs + killedPids + releasedSlots + notifiedRemote;
        string msg = totalActions > 0
            ? $"Stopped local agent(s): {stoppedJobs} job(s), {killedPids} proc(s), {releasedSlots} slot(s)."
            : "No active local agent found to stop.";

        return new LocalAgentStopResult(stoppedJobs, killedPids, releasedSlots, notifiedRemote, msg);
    }

    internal static bool IsKillableLocalAgentProcess(string? processName, string? commandLine)
    {
        string name = (processName ?? "").Trim();
        string cmd = commandLine ?? "";
        if (name.Equals("oflo-mcp", StringComparison.OrdinalIgnoreCase))
            return cmd.IndexOf("agent-worker", StringComparison.OrdinalIgnoreCase) >= 0;
        if (name.Equals("node", StringComparison.OrdinalIgnoreCase))
        {
            return cmd.IndexOf("local-agent-runner", StringComparison.OrdinalIgnoreCase) >= 0
                || cmd.IndexOf("agent-worker", StringComparison.OrdinalIgnoreCase) >= 0;
        }
        return false;
    }

    private static string? TryReadCommandLine(int pid)
    {
        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = "powershell.exe",
                Arguments = $"-NoProfile -NonInteractive -Command \"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine\"",
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            };
            using var reader = Process.Start(psi);
            if (reader == null) return null;
            string output = reader.StandardOutput.ReadToEnd();
            if (!reader.WaitForExit(4000))
            {
                try { reader.Kill(); } catch { }
                return null;
            }
            string trimmed = (output ?? "").Trim();
            return string.IsNullOrWhiteSpace(trimmed) ? null : trimmed;
        }
        catch
        {
            return null;
        }
    }

    private static bool TryKillVerifiedNodeProcess(int pid)
    {
        if (pid <= 0 || pid == Environment.ProcessId) return false;
        try
        {
            using var proc = Process.GetProcessById(pid);
            if (proc.HasExited) return false;
            string name = (proc.ProcessName ?? "").Trim();
            string? cmd = TryReadCommandLine(pid);
            if (!IsKillableLocalAgentProcess(name, cmd))
                return false;
            proc.Kill(entireProcessTree: true);
            return true;
        }
        catch
        {
            return false;
        }
    }

    private static void WriteFileAtomic(string path, string content)
    {
        string tmp = path + ".tmp." + Guid.NewGuid().ToString("N")[..8];
        try
        {
            File.WriteAllText(tmp, content, new UTF8Encoding(false));
            File.Move(tmp, path, overwrite: true);
        }
        finally
        {
            try { if (File.Exists(tmp)) File.Delete(tmp); } catch { }
        }
    }
}
