using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

namespace LocalAideMonitor.Services;

/// <summary>
/// Single authoritative Python interpreter locator for Oflo C# services
/// (replacing duplicate search chains in EnvironmentDiscoveryService,
/// JStackWorkflowCoordinator, DependencySetupService, and LanStatsServer).
/// Strictly rejects Windows Store App Execution Alias stubs without spawning them
/// and never returns bare <c>"python"</c> / <c>"python.exe"</c>.
/// </summary>
public static class PythonLocator
{
    public static bool IsWindowsStoreStub(string? path)
    {
        if (string.IsNullOrWhiteSpace(path)) return false;
        string normalized = path.Replace('/', '\\');
        return normalized.Contains(@"\Microsoft\WindowsApps\", StringComparison.OrdinalIgnoreCase);
    }

    public static bool HasTorchPackage(string? pythonExe)
    {
        if (string.IsNullOrWhiteSpace(pythonExe) || IsWindowsStoreStub(pythonExe) || !File.Exists(pythonExe))
            return false;
        try
        {
            string? exeDir = Path.GetDirectoryName(pythonExe);
            if (string.IsNullOrEmpty(exeDir)) return false;
            string? venvRoot = Directory.GetParent(exeDir)?.FullName;
            var roots = new List<string> { exeDir };
            if (!string.IsNullOrEmpty(venvRoot))
                roots.Add(venvRoot);

            foreach (string root in roots)
            {
                if (File.Exists(Path.Combine(root, "Lib", "site-packages", "torch", "__init__.py")))
                    return true;
            }
        }
        catch { }
        return false;
    }

    public static bool HasGraphifyPackage(string? pythonExe)
    {
        if (string.IsNullOrWhiteSpace(pythonExe) || IsWindowsStoreStub(pythonExe) || !File.Exists(pythonExe))
            return false;
        try
        {
            string? exeDir = Path.GetDirectoryName(pythonExe);
            if (string.IsNullOrEmpty(exeDir)) return false;
            var siteDirs = new List<string>
            {
                Path.Combine(exeDir, "Lib", "site-packages")
            };
            string? parentDir = Directory.GetParent(exeDir)?.FullName;
            if (!string.IsNullOrEmpty(parentDir))
                siteDirs.Add(Path.Combine(parentDir, "Lib", "site-packages"));

            foreach (string site in siteDirs.Distinct(StringComparer.OrdinalIgnoreCase))
            {
                if (!Directory.Exists(site)) continue;
                if (Directory.Exists(Path.Combine(site, "graphify"))) return true;
                if (Directory.EnumerateFileSystemEntries(site, "*graphify*").Any()) return true;
            }
        }
        catch { }
        return false;
    }

    private static void CollectSystemPythons(List<string> candidates, Func<string, string?> getEnv)
    {
        string localAppData = getEnv("LOCALAPPDATA")
            ?? Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        if (!string.IsNullOrWhiteSpace(localAppData))
        {
            try
            {
                string pyPrograms = Path.Combine(localAppData, "Programs", "Python");
                if (Directory.Exists(pyPrograms))
                {
                    var dirs = Directory.EnumerateDirectories(pyPrograms, "Python3*")
                        .OrderBy(d =>
                        {
                            string name = Path.GetFileName(d);
                            if (name.Contains("312", StringComparison.OrdinalIgnoreCase)) return 0;
                            if (name.Contains("311", StringComparison.OrdinalIgnoreCase)) return 1;
                            if (name.Contains("310", StringComparison.OrdinalIgnoreCase)) return 2;
                            if (name.Contains("313", StringComparison.OrdinalIgnoreCase)) return 3;
                            return 4;
                        })
                        .ThenByDescending(d => d, StringComparer.OrdinalIgnoreCase);
                    foreach (string d in dirs)
                        candidates.Add(Path.Combine(d, "python.exe"));
                }
            }
            catch { }

            try
            {
                string pyMgr = Path.Combine(localAppData, "Python");
                if (Directory.Exists(pyMgr))
                {
                    foreach (string d in Directory.EnumerateDirectories(pyMgr, "pythoncore-*")
                        .OrderByDescending(x => x, StringComparer.OrdinalIgnoreCase))
                    {
                        candidates.Add(Path.Combine(d, "python.exe"));
                    }
                    candidates.Add(Path.Combine(pyMgr, "bin", "python.exe"));
                }
            }
            catch { }
        }

        candidates.Add(@"C:\Python312\python.exe");
        candidates.Add(@"C:\Program Files\Python312\python.exe");
        candidates.Add(@"C:\Python311\python.exe");
        candidates.Add(@"C:\Program Files\Python311\python.exe");

        string? pathEnv = getEnv("PATH");
        if (!string.IsNullOrWhiteSpace(pathEnv))
        {
            foreach (string rawDir in pathEnv.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
            {
                string dir = rawDir.Trim().Trim('"');
                if (string.IsNullOrWhiteSpace(dir)) continue;
                if (dir.Contains("WindowsApps", StringComparison.OrdinalIgnoreCase)) continue;
                try { candidates.Add(Path.Combine(dir, "python.exe")); } catch { }
            }
        }
    }

    public static string? ResolveTrainingPython(
        string? trainingDir = null,
        string? repoRoot = null,
        string? baseDir = null,
        string? userProfile = null,
        Func<string, string?>? envGetter = null)
    {
        Func<string, string?> getEnv = envGetter ?? Environment.GetEnvironmentVariable;

        foreach (string key in new[] { "OFLO_TRAIN_PYTHON", "OFLO_TRAINING_PYTHON" })
        {
            string? envVal = getEnv(key)?.Trim();
            if (!string.IsNullOrWhiteSpace(envVal) && !IsWindowsStoreStub(envVal) && File.Exists(envVal))
                return envVal;
        }

        string home = !string.IsNullOrWhiteSpace(userProfile)
            ? userProfile!
            : Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string exeBase = !string.IsNullOrWhiteSpace(baseDir) ? baseDir! : AppContext.BaseDirectory;

        var venvCandidates = new List<string>();
        void AddVenvBase(string? dir)
        {
            if (string.IsNullOrWhiteSpace(dir)) return;
            try
            {
                string full = Path.GetFullPath(Path.Combine(dir.Trim(), ".venv", "Scripts", "python.exe"));
                if (!IsWindowsStoreStub(full))
                    venvCandidates.Add(full);
            }
            catch { }
        }

        AddVenvBase(trainingDir);
        if (!string.IsNullOrWhiteSpace(repoRoot))
        {
            AddVenvBase(Path.Combine(repoRoot, "training-cluster"));
            AddVenvBase(Path.Combine(repoRoot, "local-aide", "training-staging"));
        }
        try
        {
            DirectoryInfo? cur = new DirectoryInfo(exeBase);
            for (int i = 0; i < 6 && cur != null; i++, cur = cur.Parent)
            {
                AddVenvBase(Path.Combine(cur.FullName, "training-cluster"));
                AddVenvBase(Path.Combine(cur.FullName, "local-aide", "training-staging"));
            }
        }
        catch { }

        if (!string.IsNullOrWhiteSpace(home))
        {
            AddVenvBase(Path.Combine(home, "oflo", "training"));
            AddVenvBase(Path.Combine(home, "local-aide", "training"));
            AddVenvBase(Path.Combine(home, "local-aide", "training-staging"));
            AddVenvBase(Path.Combine(home, "Offload", "training-cluster"));
            AddVenvBase(Path.Combine(home, "Offload", "local-aide", "training-staging"));
        }
        AddVenvBase(@"C:\OfloClusterWorker");
        AddVenvBase(@"C:\OfloClusterWorker\training");

        var distinctVenvs = venvCandidates.Distinct(StringComparer.OrdinalIgnoreCase).ToList();
        foreach (string c in distinctVenvs)
        {
            if (File.Exists(c) && HasTorchPackage(c))
                return c;
        }
        foreach (string c in distinctVenvs)
        {
            if (File.Exists(c))
                return c;
        }
        return null;
    }

    public static bool HasAnyTrainingVenv(string? userProfile = null, string? baseDir = null)
        => ResolveTrainingPython(baseDir: baseDir, userProfile: userProfile) != null;

    public static (string? Path, bool Verified) ResolveGraphifyPython(
        string? configuredPath,
        string? repoRoot,
        Func<string, string?>? envGetter = null)
    {
        Func<string, string?> getEnv = envGetter ?? Environment.GetEnvironmentVariable;
        var candidates = new List<string>();

        string? envPy = getEnv("JSTACK_PYTHON_EXE")?.Trim();
        if (!string.IsNullOrWhiteSpace(envPy)) candidates.Add(envPy);
        if (!string.IsNullOrWhiteSpace(configuredPath)) candidates.Add(configuredPath.Trim());

        if (!string.IsNullOrWhiteSpace(repoRoot))
        {
            candidates.Add(Path.Combine(repoRoot, "graphify", ".venv", "Scripts", "python.exe"));
            candidates.Add(Path.Combine(repoRoot, ".venv", "Scripts", "python.exe"));
        }

        string localAppData = getEnv("LOCALAPPDATA")
            ?? Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        if (!string.IsNullOrWhiteSpace(localAppData))
            candidates.Add(Path.Combine(localAppData, "Python", "pythoncore-3.14-64", "python.exe"));

        CollectSystemPythons(candidates, getEnv);

        bool vendoredGraphify = !string.IsNullOrWhiteSpace(repoRoot)
            && File.Exists(Path.Combine(repoRoot, "graphify", "graphify", "__init__.py"));

        string? firstExisting = null;
        foreach (string c in candidates.Distinct(StringComparer.OrdinalIgnoreCase))
        {
            if (string.IsNullOrWhiteSpace(c) || IsWindowsStoreStub(c) || !File.Exists(c)) continue;
            firstExisting ??= c;
            if (HasGraphifyPackage(c) || vendoredGraphify)
                return (c, true);
        }
        return firstExisting != null ? (firstExisting, false) : (null, false);
    }
}
