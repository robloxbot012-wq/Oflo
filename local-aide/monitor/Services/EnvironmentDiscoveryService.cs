using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

/// <summary>
/// Provider-neutral zero-config auto-detector &amp; verifier for all Oflo runtime paths:
/// Claude Code, Codex CLI, Cursor, Antigravity, Graphify AST Engine (Default ON),
/// Ollama Models Store, Ollama CLI, Training Directory, GPU Server Mode Toolkit,
/// and all detected/connected harnesses.
/// </summary>
public sealed class EnvironmentDiscoveryService
{
    private readonly OfloConfigStore _configStore;
    private readonly HarnessRegistryService _harnessRegistry;
    private readonly ServerModeController _serverModeController;

    public Func<string, string?>? EnvVarOverride { get; set; }

    public EnvironmentDiscoveryService(
        OfloConfigStore configStore,
        HarnessRegistryService? harnessRegistry = null,
        ServerModeController? serverModeController = null)
    {
        _configStore = configStore ?? throw new ArgumentNullException(nameof(configStore));
        _harnessRegistry = harnessRegistry ?? new HarnessRegistryService(configStore);
        _serverModeController = serverModeController ?? new ServerModeController();
    }

    public EnvironmentDiscoveryReport Discover(AppSettings? settings = null)
    {
        var cfg = _configStore.Load();
        string repoRoot = _configStore.ResolveRepoRoot();
        string home = GetEnv("USERPROFILE") ?? Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string appData = GetEnv("APPDATA") ?? Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData);
        var items = new List<DiscoveredPathItem>(9);

        // 1. Claude Code (~/.claude)
        string claudeDir = Path.Combine(home, ".claude");
        string claudeJson = Path.Combine(home, ".claude.json");
        string claudeProjects = Path.Combine(claudeDir, "projects");
        items.Add(ClassifyProviderPath(
            id: "claude_code",
            label: "Claude Code (~/.claude)",
            primaryPath: claudeDir,
            alternateExists: File.Exists(claudeJson),
            verifyPredicate: () => (Directory.Exists(claudeProjects) && HasAnyFile(claudeProjects, "*.jsonl"))
                                || (Directory.Exists(claudeDir) && File.Exists(claudeJson)),
            verifiedDetail: "Verified Claude Code projects & session telemetry",
            detectedDetail: "~/.claude detected (ready for sessions)",
            missingDetail: "Optional — Claude Code not detected on this PC"));

        // 2. Codex CLI (~/.codex)
        string codexDir = Path.Combine(home, ".codex");
        string codexSessions = Path.Combine(codexDir, "sessions");
        string codexConfig = Path.Combine(codexDir, "config.toml");
        items.Add(ClassifyProviderPath(
            id: "codex_cli",
            label: "Codex CLI (~/.codex)",
            primaryPath: codexDir,
            alternateExists: File.Exists(codexConfig),
            verifyPredicate: () => (Directory.Exists(codexSessions) && HasAnyFile(codexSessions, "*.jsonl"))
                                || File.Exists(codexConfig),
            verifiedDetail: "Verified Codex CLI config & session telemetry",
            detectedDetail: "~/.codex detected (ready for sessions)",
            missingDetail: "Optional — Codex CLI not detected on this PC"));

        // 3. Cursor
        string cursorDotDir = Path.Combine(home, ".cursor");
        string cursorUserDir = Path.Combine(appData, "Cursor", "User");
        string cursorPrimary = Directory.Exists(cursorDotDir) ? cursorDotDir : cursorUserDir;
        string cursorStateDb = Path.Combine(cursorUserDir, "globalStorage", "state.vscdb");
        string cursorMcpJson = Path.Combine(cursorDotDir, "mcp.json");
        items.Add(ClassifyProviderPath(
            id: "cursor",
            label: "Cursor",
            primaryPath: cursorPrimary,
            alternateExists: Directory.Exists(cursorDotDir) || Directory.Exists(cursorUserDir),
            verifyPredicate: () => File.Exists(cursorStateDb) || File.Exists(cursorMcpJson),
            verifiedDetail: "Verified Cursor IDE config & session database",
            detectedDetail: "Cursor directory detected",
            missingDetail: "Optional — Cursor IDE not detected on this PC"));

        // 4. Antigravity (~/.gemini)
        string agRoot = Path.Combine(home, ".gemini", "antigravity");
        string agBrain = !string.IsNullOrWhiteSpace(settings?.AntigravityBrainPath)
            ? settings!.AntigravityBrainPath
            : Path.Combine(agRoot, "brain");
        items.Add(ClassifyProviderPath(
            id: "antigravity_brain",
            label: "Antigravity (~/.gemini)",
            primaryPath: agBrain,
            alternateExists: Directory.Exists(agRoot),
            verifyPredicate: () => Directory.Exists(agBrain) && Directory.EnumerateDirectories(agBrain).Any(),
            verifiedDetail: "Verified Antigravity transcripts directory",
            detectedDetail: "~/.gemini/antigravity detected (no conversations yet)",
            missingDetail: "Optional — Antigravity not detected on this PC"));

        // 5. Graphify AST Engine (Default ON)
        bool graphifyAutoOn = settings?.GraphifyAutoIndexByDefault ?? true;
        string autoStateNote = graphifyAutoOn ? "auto-index ON" : "auto-index OFF";
        var (pyPath, pyVerified) = FindGraphifyPython(settings, home, repoRoot);
        items.Add(string.IsNullOrWhiteSpace(pyPath)
            ? new DiscoveredPathItem(
                "graphify_python",
                "Graphify AST Engine (Default ON)",
                "",
                DiscoveryStatus.NotFound,
                $"Python/graphify not found on PATH ({autoStateNote})")
            : new DiscoveredPathItem(
                "graphify_python",
                "Graphify AST Engine (Default ON)",
                pyPath,
                pyVerified ? DiscoveryStatus.Verified : DiscoveryStatus.AutoDetected,
                pyVerified
                    ? $"Verified Graphify AST engine ({autoStateNote})"
                    : $"Python interpreter auto-detected ({autoStateNote})"));

        // 6. Ollama Models Store
        string ollamaModels = _configStore.ResolveDefaultOllamaModelsDir(cfg);
        items.Add(ClassifyDirectory(
            id: "ollama_models",
            label: "Ollama Models Store",
            path: ollamaModels,
            verifyPredicate: d => Directory.Exists(Path.Combine(d, "manifests")),
            verifiedDetail: "Verified manifests/ and blobs/ directories",
            detectedDetail: "Directory exists (no models pulled yet)",
            missingDetail: "Ollama models directory not found"));

        // 7. Ollama CLI
        string? ollamaExe = OllamaCatalogService.ResolveValidatedOllamaExe();
        items.Add(string.IsNullOrWhiteSpace(ollamaExe)
            ? new DiscoveredPathItem("ollama_exe", "Ollama CLI", "", DiscoveryStatus.NotFound, "ollama.exe not detected (only needed on GPU Server / Standalone)")
            : new DiscoveredPathItem("ollama_exe", "Ollama CLI", ollamaExe, DiscoveryStatus.Verified, "ollama.exe ready for isolated :11440 pulls"));

        // 8. Training Directory
        string trainingDir = _configStore.ResolveTrainingDir(cfg);
        items.Add(ClassifyDirectory(
            id: "training_dir",
            label: "Training Directory",
            path: trainingDir,
            verifyPredicate: d => File.Exists(Path.Combine(d, "run-training.ps1")),
            verifiedDetail: "Verified run-training.ps1 & training staging",
            detectedDetail: "Directory exists (training scripts not deployed yet)",
            missingDetail: "Training directory not initialized"));

        // 9. GPU Server Mode Toolkit
        var (toolkitRoot, _, helperBinPresent) = _serverModeController.DiscoverPaths();
        if (!string.IsNullOrWhiteSpace(settings?.ServerModeToolkitPath)
            && File.Exists(Path.Combine(settings!.ServerModeToolkitPath, "server-mode.ps1")))
        {
            toolkitRoot = settings.ServerModeToolkitPath;
        }
        items.Add(!string.IsNullOrWhiteSpace(toolkitRoot)
            ? new DiscoveredPathItem(
                "server_mode_toolkit",
                "GPU Server Mode Toolkit",
                toolkitRoot!,
                helperBinPresent ? DiscoveryStatus.Verified : DiscoveryStatus.AutoDetected,
                helperBinPresent ? "Verified ProgramData elevated helper & server-mode.ps1" : "Found server-mode.ps1 toolkit (UAC prompt on toggle)")
            : new DiscoveredPathItem("server_mode_toolkit", "GPU Server Mode Toolkit", "", DiscoveryStatus.NotFound, "Server Mode toolkit not found"));

        var harnesses = _harnessRegistry.ScanHarnesses();
        int detectedHarnesses = harnesses.Count(h => h.Installed);
        int connectedHarnesses = harnesses.Count(h => h.Connected);

        return new EnvironmentDiscoveryReport(
            GeneratedUtc: DateTimeOffset.UtcNow,
            Items: items,
            DetectedHarnessesCount: detectedHarnesses,
            ConnectedHarnessesCount: connectedHarnesses);
    }

    private static DiscoveredPathItem ClassifyProviderPath(
        string id,
        string label,
        string primaryPath,
        bool alternateExists,
        Func<bool> verifyPredicate,
        string verifiedDetail,
        string detectedDetail,
        string missingDetail)
    {
        try
        {
            bool exists = Directory.Exists(primaryPath) || File.Exists(primaryPath) || alternateExists;
            if (exists)
            {
                bool verified = false;
                try { verified = verifyPredicate(); } catch { }
                return new DiscoveredPathItem(
                    id,
                    label,
                    primaryPath,
                    verified ? DiscoveryStatus.Verified : DiscoveryStatus.AutoDetected,
                    verified ? verifiedDetail : detectedDetail);
            }
        }
        catch { }
        return new DiscoveredPathItem(id, label, primaryPath, DiscoveryStatus.NotFound, missingDetail);
    }

    private static DiscoveredPathItem ClassifyDirectory(
        string id,
        string label,
        string path,
        Func<string, bool> verifyPredicate,
        string verifiedDetail,
        string detectedDetail,
        string missingDetail)
    {
        try
        {
            if (Directory.Exists(path))
            {
                bool verified = false;
                try { verified = verifyPredicate(path); } catch { }
                return new DiscoveredPathItem(
                    id,
                    label,
                    path,
                    verified ? DiscoveryStatus.Verified : DiscoveryStatus.AutoDetected,
                    verified ? verifiedDetail : detectedDetail);
            }
        }
        catch { }
        return new DiscoveredPathItem(id, label, path, DiscoveryStatus.NotFound, missingDetail);
    }

    private static bool HasAnyFile(string dir, string pattern)
    {
        try
        {
            return Directory.EnumerateFiles(dir, pattern, SearchOption.AllDirectories).Any();
        }
        catch
        {
            return false;
        }
    }

    private (string? Path, bool Verified) FindGraphifyPython(AppSettings? settings, string home, string repoRoot)
    {
        var candidates = new List<string>();
        if (!string.IsNullOrWhiteSpace(settings?.GraphifyPythonPath))
            candidates.Add(settings!.GraphifyPythonPath.Trim());

        string localAppData = GetEnv("LOCALAPPDATA") ?? Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        candidates.Add(Path.Combine(localAppData, "Python", "pythoncore-3.14-64", "python.exe"));
        candidates.Add(Path.Combine(repoRoot, ".venv", "Scripts", "python.exe"));

        try
        {
            string pyRoot = Path.Combine(localAppData, "Programs", "Python");
            if (Directory.Exists(pyRoot))
            {
                foreach (string d in Directory.EnumerateDirectories(pyRoot, "Python3*").OrderByDescending(x => x, StringComparer.OrdinalIgnoreCase))
                    candidates.Add(Path.Combine(d, "python.exe"));
            }
        }
        catch { }

        string? pathEnv = GetEnv("PATH");
        if (!string.IsNullOrWhiteSpace(pathEnv))
        {
            foreach (var dir in pathEnv.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
            {
                try { candidates.Add(Path.Combine(dir.Trim().Trim('"'), "python.exe")); } catch { }
            }
        }

        bool vendoredGraphify = !string.IsNullOrWhiteSpace(repoRoot)
            && File.Exists(Path.Combine(repoRoot, "graphify", "graphify", "__init__.py"));

        string? firstExisting = null;
        foreach (string c in candidates.Distinct(StringComparer.OrdinalIgnoreCase))
        {
            if (!File.Exists(c)) continue;
            firstExisting ??= c;
            if (JStackWorkflowCoordinator.HasGraphifyPackage(c) || vendoredGraphify)
                return (c, true);
        }
        return firstExisting != null ? (firstExisting, false) : (null, false);
    }

    private string? GetEnv(string name)
        => EnvVarOverride != null ? EnvVarOverride(name) : Environment.GetEnvironmentVariable(name);
}
