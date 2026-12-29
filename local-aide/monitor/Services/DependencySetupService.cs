using System;
using System.Diagnostics;
using System.IO;
using System.Threading.Tasks;

namespace LocalAideMonitor.Services;

/// <summary>
/// Locates the bundled <c>scripts\install-dependencies.ps1</c> bootstrapper and runs the
/// automated dependency setup wizard when core runtimes (llama-server.exe or training .venv)
/// are missing on first launch or on demand from Settings -> General.
/// </summary>
public static class DependencySetupService
{
    public static string? FindInstallerScript(string? baseDir = null)
    {
        string root = !string.IsNullOrWhiteSpace(baseDir) ? baseDir! : AppContext.BaseDirectory;
        var candidates = new[]
        {
            Path.Combine(root, "scripts", "install-dependencies.ps1"),
            Path.Combine(root, "..", "scripts", "install-dependencies.ps1"),
            Path.Combine(root, "install-dependencies.ps1"),
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "local-aide", "scripts", "install-dependencies.ps1")
        };

        foreach (string c in candidates)
        {
            try
            {
                string full = Path.GetFullPath(c);
                if (File.Exists(full))
                    return full;
            }
            catch { }
        }
        return null;
    }

    public static bool AreCoreRuntimesPresent(string? userProfile = null)
    {
        string home = !string.IsNullOrWhiteSpace(userProfile)
            ? userProfile!
            : Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        if (string.IsNullOrWhiteSpace(home)) return true;

        string llamaExe = Path.Combine(home, "local-aide", "engine", "llama-server.exe");
        string strataLlamaExe = Path.Combine(home, "local-aide", "engine", "strata", "llama-server.exe");
        bool hasLlama = File.Exists(llamaExe) || File.Exists(strataLlamaExe);

        string exeDir = AppContext.BaseDirectory;
        bool hasVenv =
            File.Exists(Path.Combine(exeDir, "local-aide", "training-staging", ".venv", "Scripts", "python.exe"))
            || File.Exists(Path.Combine(exeDir, "..", "local-aide", "training-staging", ".venv", "Scripts", "python.exe"))
            || File.Exists(Path.Combine(home, "local-aide", "training-staging", ".venv", "Scripts", "python.exe"));

        return hasLlama && hasVenv;
    }

    public static (bool Started, string Message) LaunchInstallWizard(string? scriptPathOverride = null)
    {
        string? scriptPath = !string.IsNullOrWhiteSpace(scriptPathOverride) && File.Exists(scriptPathOverride)
            ? scriptPathOverride
            : FindInstallerScript();
        if (string.IsNullOrWhiteSpace(scriptPath))
        {
            return (false, "Bundled install-dependencies.ps1 was not found in this Oflo folder.");
        }

        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = "powershell.exe",
                Arguments = $"-NoProfile -ExecutionPolicy Bypass -NoExit -File \"{scriptPath}\"",
                UseShellExecute = true,
                WorkingDirectory = Path.GetDirectoryName(scriptPath) ?? AppContext.BaseDirectory
            };
            Process.Start(psi);
            return (true, "Launched Oflo Dependency Install Wizard.");
        }
        catch (Exception ex)
        {
            return (false, $"Failed to start install wizard: {ex.Message}");
        }
    }

    public static void TryAutoLaunchOnceOnFirstRun(string stateDir, bool isHeadlessOrTest)
    {
        if (isHeadlessOrTest || string.IsNullOrWhiteSpace(stateDir)) return;
        try
        {
            string flagPath = Path.Combine(stateDir, "auto-setup-prompted.flag");
            if (File.Exists(flagPath)) return;
            if (AreCoreRuntimesPresent()) return;
            string? script = FindInstallerScript();
            if (string.IsNullOrWhiteSpace(script)) return;

            Directory.CreateDirectory(stateDir);
            File.WriteAllText(flagPath, DateTimeOffset.UtcNow.ToString("o"));
            _ = Task.Run(() => LaunchInstallWizard(script));
        }
        catch { }
    }
}
