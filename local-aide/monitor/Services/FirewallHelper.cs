using System;
using System.Diagnostics;
using System.IO;
using System.Threading;
using System.Threading.Tasks;

namespace LocalAideMonitor.Services;

/// <summary>
/// Idempotently verifies and repairs Windows Firewall rules for Oflo LAN/Cluster ports (11434, 11435, 11436, 11437 UDP,
/// 11438, 11440-11442, 50052, 29500-29520) across ALL profiles (Private, Public, Domain) scoped to RFC1918 + link-local subnets.
/// Uses a read-only check first so zero UAC prompts occur when rules are already healthy; only elevates once when missing
/// rules or conflicting Windows Defender Block rules are detected.
/// </summary>
public static class FirewallHelper
{
    private static int _attemptedThisSession;

    public static string? ResolveFirewallScriptPath()
    {
        string? exeDir = Path.GetDirectoryName(Environment.ProcessPath);
        string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string[] candidates =
        {
            string.IsNullOrWhiteSpace(exeDir) ? "" : Path.Combine(exeDir, "scripts", "ensure-oflo-firewall.ps1"),
            string.IsNullOrWhiteSpace(exeDir) ? "" : Path.Combine(exeDir, "ensure-oflo-firewall.ps1"),
            string.IsNullOrWhiteSpace(exeDir) ? "" : Path.GetFullPath(Path.Combine(exeDir, "..", "scripts", "ensure-oflo-firewall.ps1")),
            Path.Combine(home, "local-aide", "scripts", "ensure-oflo-firewall.ps1"),
            Path.Combine(home, "Oflo", "scripts", "ensure-oflo-firewall.ps1"),
        };
        foreach (string c in candidates)
        {
            if (!string.IsNullOrWhiteSpace(c) && File.Exists(c))
                return c;
        }
        return null;
    }

    public static Task EnsureClusterFirewallOnceAsync(bool forcePrompt = false, CancellationToken ct = default)
    {
        if (!forcePrompt && Interlocked.Exchange(ref _attemptedThisSession, 1) == 1)
            return Task.CompletedTask;

        return Task.Run(() => EnsureClusterFirewallSync(ct), ct);
    }

    public static bool IsFirewallReadyReadOnly(string scriptPath, CancellationToken ct = default)
    {
        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = "powershell.exe",
                Arguments = $"-NoProfile -ExecutionPolicy Bypass -File \"{scriptPath}\" -CheckOnly",
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            };
            using var proc = Process.Start(psi);
            if (proc == null) return false;
            if (!proc.WaitForExit(10_000))
            {
                try { proc.Kill(entireProcessTree: true); } catch { }
                return false;
            }
            return proc.ExitCode == 0;
        }
        catch
        {
            return false;
        }
    }

    private static void EnsureClusterFirewallSync(CancellationToken ct)
    {
        if (ct.IsCancellationRequested) return;
        string? scriptPath = ResolveFirewallScriptPath();
        if (string.IsNullOrWhiteSpace(scriptPath)) return;

        // Read-only check requires no admin rights and prevents unnecessary UAC prompts.
        if (IsFirewallReadyReadOnly(scriptPath, ct))
            return;

        if (ct.IsCancellationRequested) return;

        try
        {
            string installRoot = Path.GetDirectoryName(Environment.ProcessPath) ?? "";
            string rootArg = string.IsNullOrWhiteSpace(installRoot) ? "" : $" -InstallRoot \"{installRoot}\"";
            var psi = new ProcessStartInfo
            {
                FileName = "powershell.exe",
                Arguments = $"-NoProfile -ExecutionPolicy Bypass -File \"{scriptPath}\" -ElevateIfNeeded{rootArg}",
                UseShellExecute = true,
                Verb = "runas",
                WindowStyle = ProcessWindowStyle.Minimized
            };
            using var proc = Process.Start(psi);
            // Fire-and-forget bounded wait; never block app startup or update applier on UAC.
            proc?.WaitForExit(15_000);
        }
        catch
        {
            // User declined UAC or elevation unavailable; status banner will surface actionable :11434 warning.
        }
    }
}
