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

    public static bool AreCoreRuntimesPresent(string? userProfile = null, string? appBaseDirOverride = null)
    {
        string home = !string.IsNullOrWhiteSpace(userProfile)
            ? userProfile!
            : Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        if (string.IsNullOrWhiteSpace(home)) return true;

        string exeDir = !string.IsNullOrWhiteSpace(appBaseDirOverride)
            ? appBaseDirOverride!
            : AppContext.BaseDirectory;

        bool hasOfloEngine = ValidateOfloEngineRuntimes(home, exeDir);
        bool hasVenv = PythonLocator.HasAnyTrainingVenv(home, exeDir);

        return hasOfloEngine && hasVenv;
    }

    /// <summary>
    /// Validates Oflo v8.1+ native inference runtimes (<c>oflo-engine.exe</c>, <c>oflo-rpc.exe</c>, and <c>fatbins/</c>)
    /// without requiring legacy <c>strata/llama-server.exe</c> or <c>strata/ggml-rpc-server.exe</c>.
    /// </summary>
    public static bool ValidateOfloEngineRuntimes(string userProfile, string? appBaseDir = null)
    {
        string exeDir = !string.IsNullOrWhiteSpace(appBaseDir) ? appBaseDir! : AppContext.BaseDirectory;
        var searchDirs = new[]
        {
            Path.Combine(userProfile, "local-aide", "bin"),
            Path.Combine(userProfile, "local-aide", "engine"),
            Path.Combine(exeDir, "rust", "bin"),
            exeDir,
            Path.Combine(exeDir, "..", "rust", "bin")
        };

        bool hasEngine = false;
        bool hasRpc = false;
        bool hasFatbins = false;

        foreach (string dir in searchDirs)
        {
            if (string.IsNullOrWhiteSpace(dir)) continue;
            string full;
            try { full = Path.GetFullPath(dir); } catch { continue; }
            if (!Directory.Exists(full)) continue;

            if (!hasEngine && File.Exists(Path.Combine(full, "oflo-engine.exe")))
                hasEngine = true;
            if (!hasRpc && File.Exists(Path.Combine(full, "oflo-rpc.exe")))
                hasRpc = true;
            if (!hasFatbins)
            {
                string fbDir = Path.Combine(full, "fatbins");
                if (Directory.Exists(fbDir) && Directory.EnumerateFiles(fbDir, "*.fatbin", SearchOption.AllDirectories).GetEnumerator().MoveNext())
                    hasFatbins = true;
            }
        }

        // Also check cuda/fatbins adjacent to exeDir or repo root
        if (!hasFatbins)
        {
            foreach (string fbCandidate in new[]
            {
                Path.Combine(exeDir, "fatbins"),
                Path.Combine(exeDir, "cuda", "fatbins"),
                Path.Combine(exeDir, "..", "cuda", "fatbins"),
                Path.Combine(userProfile, "local-aide", "fatbins")
            })
            {
                try
                {
                    string fullFb = Path.GetFullPath(fbCandidate);
                    if (Directory.Exists(fullFb) && Directory.EnumerateFiles(fullFb, "*.fatbin", SearchOption.AllDirectories).GetEnumerator().MoveNext())
                    {
                        hasFatbins = true;
                        break;
                    }
                }
                catch { }
            }
        }

        return hasEngine && hasRpc && hasFatbins;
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

    /// <summary>
    /// True when the startup read-only check detected missing core runtimes (llama-server or training .venv).
    /// Startup never auto-launches winget/UAC; users can explicitly launch the wizard from Settings -> General.
    /// </summary>
    public static bool MissingCoreRuntimesDetected { get; private set; }

    public static void TryAutoLaunchOnceOnFirstRun(string stateDir, bool isHeadlessOrTest)
    {
        if (isHeadlessOrTest || string.IsNullOrWhiteSpace(stateDir)) return;
        try
        {
            MissingCoreRuntimesDetected = !AreCoreRuntimesPresent();
        }
        catch { }
    }
}
