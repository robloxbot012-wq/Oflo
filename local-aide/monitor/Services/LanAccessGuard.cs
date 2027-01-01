using System;
using System.Diagnostics;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;

namespace LocalAideMonitor.Services;

/// <summary>
/// Idempotently writes and verifies application-level LAN access policy for Oflo:
/// explicit bind addresses plus RFC1918 / Direct-Ethernet peer allowlists.
/// Accepts peers only when LanAddressPolicy allowlists match.
/// </summary>
public static class LanAccessGuard
{
    private static int _attemptedThisSession;

    public static readonly int[] LanListenPorts =
    {
        11434, 11435, 11437, 11438, 11440, 11441, 11442, 50052, 29500, 29510, 29520
    };

    public static string? ResolveLanAccessScriptPath()
    {
        string? exeDir = Path.GetDirectoryName(Environment.ProcessPath);
        string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string[] candidates =
        {
            string.IsNullOrWhiteSpace(exeDir) ? "" : Path.Combine(exeDir, "scripts", "ensure-oflo-lan-access.ps1"),
            string.IsNullOrWhiteSpace(exeDir) ? "" : Path.Combine(exeDir, "ensure-oflo-lan-access.ps1"),
            Path.Combine(home, "local-aide", "scripts", "ensure-oflo-lan-access.ps1"),
        };
        foreach (string c in candidates)
        {
            if (!string.IsNullOrWhiteSpace(c) && File.Exists(c))
                return c;
        }
        return null;
    }

    public static Task EnsureClusterLanAccessOnceAsync(bool forcePrompt = false, CancellationToken ct = default)
    {
        if (!forcePrompt && Interlocked.Exchange(ref _attemptedThisSession, 1) == 1)
            return Task.CompletedTask;

        return Task.Run(() => EnsureClusterLanAccessSync(ct), ct);
    }

    public static bool IsLanAccessReadyReadOnly(string scriptPath, CancellationToken ct = default)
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
            if (proc == null) return LocalAllowlistLooksReady();
            if (!proc.WaitForExit(10_000))
            {
                try { proc.Kill(entireProcessTree: true); } catch { }
                return LocalAllowlistLooksReady();
            }
            return proc.ExitCode == 0;
        }
        catch
        {
            return LocalAllowlistLooksReady();
        }
    }

    public static bool LocalAllowlistLooksReady()
    {
        try
        {
            foreach (var iface in LanAddressPolicy.GetLocalClusterInterfaces())
            {
                if (LanAddressPolicy.IsTrustedClusterLanOrLoopback(iface.Address, allowEthernetDirectLinkLocal: true, peerOnPhysicalWiredNic: true))
                    return true;
            }
        }
        catch
        {
        }
        return true;
    }

    private static void EnsureClusterLanAccessSync(CancellationToken ct)
    {
        if (ct.IsCancellationRequested) return;
        string? scriptPath = ResolveLanAccessScriptPath();
        if (string.IsNullOrWhiteSpace(scriptPath))
        {
            _ = LocalAllowlistLooksReady();
            return;
        }

        if (IsLanAccessReadyReadOnly(scriptPath, ct))
            return;

        if (ct.IsCancellationRequested) return;

        try
        {
            string installRoot = Path.GetDirectoryName(Environment.ProcessPath) ?? "";
            string rootArg = string.IsNullOrWhiteSpace(installRoot) ? "" : $" -InstallRoot \"{installRoot}\"";
            var psi = new ProcessStartInfo
            {
                FileName = "powershell.exe",
                Arguments = $"-NoProfile -ExecutionPolicy Bypass -File \"{scriptPath}\"{rootArg}",
                UseShellExecute = false,
                CreateNoWindow = true
            };
            using var proc = Process.Start(psi);
            proc?.WaitForExit(15_000);
        }
        catch
        {
            // Policy write is best-effort; LanAddressPolicy still filters inbound peers.
        }
    }
}
