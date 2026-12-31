using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

internal sealed record LocalModelScanRoot(
    string Path,
    string DefaultSource,
    int MaxDepth,
    bool IsHuggingFaceHubRoot = false,
    bool IsDownloads = false
);

/// <summary>
/// Provider-neutral zero-config auto-detector &amp; verifier for all Oflo runtime paths:
/// Claude Code, Codex CLI, Cursor, Antigravity, Graphify AST Engine (Default ON),
/// Ollama Models Store (plus Hugging Face / local GGUF model roots), Ollama CLI,
/// Training Directory, GPU Server Mode Toolkit, and all detected/connected harnesses.
/// </summary>
public sealed class EnvironmentDiscoveryService
{
    private readonly OfloConfigStore _configStore;
    private readonly HarnessRegistryService _harnessRegistry;
    private readonly ServerModeController _serverModeController;

    public Func<string, string?>? EnvVarOverride { get; set; }
    internal Func<string[]>? FixedDriveRootsOverride { get; set; }

    public EnvironmentDiscoveryService(
        OfloConfigStore configStore,
        HarnessRegistryService? harnessRegistry = null,
        ServerModeController? serverModeController = null)
    {
        _configStore = configStore ?? throw new ArgumentNullException(nameof(configStore));
        _harnessRegistry = harnessRegistry ?? new HarnessRegistryService(configStore);
        _serverModeController = serverModeController ?? new ServerModeController();
    }

    public IReadOnlyList<string> DiscoverOllamaModelRoots(OfloConfig? cfg = null)
        => DiscoverOllamaModelRoots(cfg ?? _configStore.Load(), EnvVarOverride, FixedDriveRootsOverride);

    public IReadOnlyList<string> DiscoverHuggingFaceAndGgufRoots(OfloConfig? cfg = null)
        => DiscoverLocalGgufScanRoots(cfg ?? _configStore.Load(), EnvVarOverride, FixedDriveRootsOverride)
            .Select(r => r.Path)
            .ToList();

    internal static IReadOnlyList<string> DiscoverOllamaModelRoots(
        OfloConfig? cfg,
        Func<string, string?>? envOverride,
        Func<string[]>? fixedDrivesOverride)
    {
        var roots = new List<string>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        void TryAddOllamaRoot(string? rawPath)
        {
            if (string.IsNullOrWhiteSpace(rawPath)) return;
            try
            {
                string trimmed = rawPath.Trim().Trim('"');
                if (string.IsNullOrWhiteSpace(trimmed)) return;
                string full = Path.GetFullPath(trimmed);
                if (!Directory.Exists(full)) return;

                string canonical = NormalizeDirKey(full);
                if (seen.Add(canonical))
                    roots.Add(full);

                // Common misconfiguration: user sets OllamaModelsDir / OLLAMA_MODELS to <root>\ollama
                // instead of <root>\ollama\models. Include the nested models\ directory if it holds manifests.
                if (!HasOllamaManifestDir(full))
                {
                    string nested = Path.Combine(full, "models");
                    if (Directory.Exists(nested) && HasOllamaManifestDir(nested))
                    {
                        string nestedKey = NormalizeDirKey(nested);
                        if (seen.Add(nestedKey))
                            roots.Add(nested);
                    }
                }
            }
            catch { }
        }

        // 1. OLLAMA_MODELS environment variable (supports single or PathSeparator-delimited entries)
        string? envOllama = ReadEnv("OLLAMA_MODELS", envOverride);
        if (!string.IsNullOrWhiteSpace(envOllama))
        {
            foreach (string part in envOllama.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
                TryAddOllamaRoot(part);
        }

        // 2. Configured OllamaModelsDir
        if (!string.IsNullOrWhiteSpace(cfg?.OllamaModelsDir))
            TryAddOllamaRoot(cfg!.OllamaModelsDir);

        // 3. %USERPROFILE%\.ollama\models
        string? home = ResolveUserProfile(envOverride);
        if (!string.IsNullOrWhiteSpace(home))
            TryAddOllamaRoot(Path.Combine(home, ".ollama", "models"));

        // 4. %LOCALAPPDATA%\Ollama\models
        string? localAppData = ResolveLocalAppData(envOverride);
        if (!string.IsNullOrWhiteSpace(localAppData))
            TryAddOllamaRoot(Path.Combine(localAppData, "Ollama", "models"));

        // 5. <Drive>:\ollama\models across all ready fixed local drives
        foreach (string driveRoot in EnumerateReadyFixedDriveRoots(fixedDrivesOverride))
        {
            TryAddOllamaRoot(Path.Combine(driveRoot, "ollama", "models"));
        }

        return roots;
    }

    internal static IReadOnlyList<LocalModelScanRoot> DiscoverLocalGgufScanRoots(
        OfloConfig? cfg,
        Func<string, string?>? envOverride,
        Func<string[]>? fixedDrivesOverride,
        IEnumerable<string>? extraCustomRoots = null)
    {
        var roots = new List<LocalModelScanRoot>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        void TryAddRoot(string? rawPath, string defaultSource, int maxDepth, bool isHfHub = false, bool isDownloads = false)
        {
            if (string.IsNullOrWhiteSpace(rawPath)) return;
            try
            {
                string trimmed = rawPath.Trim().Trim('"');
                if (string.IsNullOrWhiteSpace(trimmed)) return;
                string full = Path.GetFullPath(trimmed);
                if (!Directory.Exists(full)) return;
                string key = NormalizeDirKey(full);
                if (seen.Add(key))
                    roots.Add(new LocalModelScanRoot(full, defaultSource, maxDepth, isHfHub, isDownloads));
            }
            catch { }
        }

        void TryAddEnvList(string envName, string defaultSource, int maxDepth, bool isHfHub = false, bool includeHubChild = false)
        {
            string? val = ReadEnv(envName, envOverride);
            if (string.IsNullOrWhiteSpace(val)) return;
            foreach (string part in val.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
            {
                string clean = part.Trim().Trim('"');
                if (string.IsNullOrWhiteSpace(clean)) continue;
                if (includeHubChild)
                    TryAddRoot(Path.Combine(clean, "hub"), defaultSource, maxDepth, isHfHub: true);
                TryAddRoot(clean, defaultSource, includeHubChild ? Math.Min(maxDepth, 4) : maxDepth, isHfHub: isHfHub);
            }
        }

        string? home = ResolveUserProfile(envOverride);
        string? localAppData = ResolveLocalAppData(envOverride);
        string? appData = ResolveAppData(envOverride);

        // 1. Hugging Face Hub caches (HF_HOME, HUGGINGFACE_HUB_CACHE, ~/.cache/huggingface/hub)
        TryAddEnvList("HUGGINGFACE_HUB_CACHE", OllamaCatalogService.SourceHuggingFace, maxDepth: 5, isHfHub: true);
        TryAddEnvList("HF_HOME", OllamaCatalogService.SourceHuggingFace, maxDepth: 5, isHfHub: false, includeHubChild: true);
        if (!string.IsNullOrWhiteSpace(home))
            TryAddRoot(Path.Combine(home, ".cache", "huggingface", "hub"), OllamaCatalogService.SourceHuggingFace, maxDepth: 5, isHfHub: true);
        if (!string.IsNullOrWhiteSpace(localAppData))
            TryAddRoot(Path.Combine(localAppData, "huggingface", "hub"), OllamaCatalogService.SourceHuggingFace, maxDepth: 5, isHfHub: true);

        // 2. Explicit custom dirs from env vars / config / caller overrides
        TryAddEnvList("OFLO_MODELS_DIR", OllamaCatalogService.SourceLocalGguf, maxDepth: 5);
        TryAddEnvList("OFLO_GGUF_DIRS", OllamaCatalogService.SourceLocalGguf, maxDepth: 5);
        TryAddEnvList("OFLO_EXTRA_MODEL_DIRS", OllamaCatalogService.SourceLocalGguf, maxDepth: 5);

        if (extraCustomRoots != null)
        {
            foreach (string custom in extraCustomRoots)
                TryAddRoot(custom, OllamaCatalogService.SourceLocalGguf, maxDepth: 5);
        }

        string? fastestDrive = cfg?.Cluster?.FastestDrivePolicy?.DriveRoot;
        if (!string.IsNullOrWhiteSpace(fastestDrive))
        {
            TryAddRoot(Path.Combine(fastestDrive, "OfloClusterWorker", "model-cache"), OllamaCatalogService.SourceLocalGguf, maxDepth: 5);
            TryAddRoot(Path.Combine(fastestDrive, "models"), OllamaCatalogService.SourceLocalGguf, maxDepth: 5);
        }

        // Preserve directory of any currently active standalone GGUF model even if stored in a bespoke folder
        if (cfg?.ActiveModel?.GgufPaths is { Length: > 0 } activePaths)
        {
            foreach (string p in activePaths)
            {
                if (string.IsNullOrWhiteSpace(p) || !p.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
                    continue;
                try
                {
                    string? parent = Path.GetDirectoryName(p);
                    if (!string.IsNullOrWhiteSpace(parent)
                        && !parent.EndsWith($"{Path.DirectorySeparatorChar}blobs", StringComparison.OrdinalIgnoreCase))
                    {
                        TryAddRoot(parent, OllamaCatalogService.SourceLocalGguf, maxDepth: 2);
                    }
                }
                catch { }
            }
        }

        // 3. Popular local LLM app caches (LM Studio, Jan, GPT4All, ~/models)
        if (!string.IsNullOrWhiteSpace(home))
        {
            TryAddRoot(Path.Combine(home, ".cache", "lm-studio", "models"), OllamaCatalogService.SourceLocalGguf, maxDepth: 5);
            TryAddRoot(Path.Combine(home, ".lmstudio", "models"), OllamaCatalogService.SourceLocalGguf, maxDepth: 5);
            TryAddRoot(Path.Combine(home, "jan", "data", "models"), OllamaCatalogService.SourceLocalGguf, maxDepth: 5);
            TryAddRoot(Path.Combine(home, ".cache", "gpt4all"), OllamaCatalogService.SourceLocalGguf, maxDepth: 4);
            TryAddRoot(Path.Combine(home, "models"), OllamaCatalogService.SourceLocalGguf, maxDepth: 5);
        }
        if (!string.IsNullOrWhiteSpace(appData))
        {
            TryAddRoot(Path.Combine(appData, "Jan", "data", "models"), OllamaCatalogService.SourceLocalGguf, maxDepth: 5);
        }
        if (!string.IsNullOrWhiteSpace(localAppData))
        {
            TryAddRoot(Path.Combine(localAppData, "nomic.ai", "GPT4All"), OllamaCatalogService.SourceLocalGguf, maxDepth: 4);
        }

        // 4. Ready fixed local drives (<Drive>:\OfloClusterWorker\model-cache, \models, \AI\models, \LLMs)
        foreach (string driveRoot in EnumerateReadyFixedDriveRoots(fixedDrivesOverride))
        {
            TryAddRoot(Path.Combine(driveRoot, "OfloClusterWorker", "model-cache"), OllamaCatalogService.SourceLocalGguf, maxDepth: 5);
            TryAddRoot(Path.Combine(driveRoot, "models"), OllamaCatalogService.SourceLocalGguf, maxDepth: 5);
            TryAddRoot(Path.Combine(driveRoot, "AI", "models"), OllamaCatalogService.SourceLocalGguf, maxDepth: 5);
            TryAddRoot(Path.Combine(driveRoot, "LLMs"), OllamaCatalogService.SourceLocalGguf, maxDepth: 5);
        }

        // 5. %USERPROFILE%\Downloads (bounded shallower depth; scanned after dedicated model roots so dedupe prefers dedicated stores)
        if (!string.IsNullOrWhiteSpace(home))
        {
            TryAddRoot(Path.Combine(home, "Downloads"), OllamaCatalogService.SourceLocalGguf, maxDepth: 3, isDownloads: true);
        }

        return roots;
    }

    internal static bool HasOllamaManifestDir(string dir)
    {
        try
        {
            return Directory.Exists(Path.Combine(dir, "manifests"))
                || Directory.Exists(Path.Combine(dir, "manifests-v2"));
        }
        catch
        {
            return false;
        }
    }

    internal static IReadOnlyList<string> EnumerateReadyFixedDriveRoots(Func<string[]>? fixedDrivesOverride)
    {
        if (fixedDrivesOverride != null)
        {
            return fixedDrivesOverride()
                .Where(d => !string.IsNullOrWhiteSpace(d) && Directory.Exists(d))
                .Distinct(StringComparer.OrdinalIgnoreCase)
                .ToList();
        }

        var list = new List<string>();
        try
        {
            foreach (var drv in DriveInfo.GetDrives())
            {
                try
                {
                    if (drv.DriveType == DriveType.Fixed && drv.IsReady)
                        list.Add(drv.RootDirectory.FullName);
                }
                catch { }
            }
        }
        catch { }
        return list;
    }

    internal static string? ReadEnv(string name, Func<string, string?>? envOverride)
        => envOverride != null ? envOverride(name) : Environment.GetEnvironmentVariable(name);

    internal static string? ResolveUserProfile(Func<string, string?>? envOverride)
    {
        if (envOverride != null) return envOverride("USERPROFILE");
        return Environment.GetEnvironmentVariable("USERPROFILE")
            ?? Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
    }

    internal static string? ResolveLocalAppData(Func<string, string?>? envOverride)
    {
        if (envOverride != null) return envOverride("LOCALAPPDATA");
        return Environment.GetEnvironmentVariable("LOCALAPPDATA")
            ?? Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
    }

    internal static string? ResolveAppData(Func<string, string?>? envOverride)
    {
        if (envOverride != null) return envOverride("APPDATA");
        return Environment.GetEnvironmentVariable("APPDATA")
            ?? Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData);
    }

    internal static string? TryResolveReparseTargetSafe(string path, bool isDirectory, int maxHops = 16)
    {
        if (string.IsNullOrWhiteSpace(path)) return null;
        try
        {
            string current = Path.GetFullPath(path);
            var visited = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { current };

            for (int hop = 0; hop < maxHops; hop++)
            {
                FileSystemInfo info = isDirectory ? new DirectoryInfo(current) : new FileInfo(current);
                if (!info.Exists) return null;
                if (!info.Attributes.HasFlag(FileAttributes.ReparsePoint))
                    return current;

                string? linkTarget = info.LinkTarget;
                if (string.IsNullOrWhiteSpace(linkTarget))
                {
                    try
                    {
                        var resolved = info.ResolveLinkTarget(returnFinalTarget: false);
                        linkTarget = resolved?.FullName;
                    }
                    catch
                    {
                        return null;
                    }
                }

                if (string.IsNullOrWhiteSpace(linkTarget))
                    return current; // Non-symlink reparse point (e.g. OneDrive/cloud placeholder)

                string cleanTarget = linkTarget.Trim();
                if (cleanTarget.StartsWith(@"\\?\", StringComparison.Ordinal) && cleanTarget.Length > 4)
                    cleanTarget = cleanTarget[4..];
                else if (cleanTarget.StartsWith(@"\??\", StringComparison.Ordinal) && cleanTarget.Length > 4)
                    cleanTarget = cleanTarget[4..];

                string next;
                if (Path.IsPathRooted(cleanTarget))
                {
                    next = Path.GetFullPath(cleanTarget);
                }
                else
                {
                    string? parent = Path.GetDirectoryName(current);
                    if (string.IsNullOrWhiteSpace(parent)) return null;
                    next = Path.GetFullPath(Path.Combine(parent, cleanTarget));
                }

                if (!visited.Add(next))
                    return null; // Circular symlink/junction loop detected

                current = next;
            }

            return null; // Exceeded max hop depth
        }
        catch
        {
            return null;
        }
    }

    internal static string NormalizeDirKey(string dirPath)
    {
        try
        {
            string resolved = TryResolveReparseTargetSafe(dirPath, isDirectory: true)
                ?? Path.GetFullPath(dirPath);
            return resolved.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        }
        catch
        {
            return dirPath.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        }
    }

    public EnvironmentDiscoveryReport Discover(AppSettings? settings = null)
    {
        var cfg = _configStore.Load();
        string repoRoot = _configStore.ResolveRepoRoot();
        string home = ResolveUserProfile(EnvVarOverride) ?? "";
        string appData = ResolveAppData(EnvVarOverride) ?? "";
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

        // 6. Ollama Models Store (+ discovered Hugging Face / local GGUF model roots)
        var discoveredOllamaRoots = DiscoverOllamaModelRoots(cfg);
        var discoveredGgufRoots = DiscoverLocalGgufScanRoots(cfg, EnvVarOverride, FixedDriveRootsOverride)
            .Where(r => !r.IsDownloads)
            .ToList();
        string? verifiedOllamaRoot = discoveredOllamaRoots.FirstOrDefault(HasOllamaManifestsWithFiles)
            ?? discoveredOllamaRoots.FirstOrDefault(HasOllamaManifestDir);
        string? existingOllamaRoot = verifiedOllamaRoot ?? discoveredOllamaRoots.FirstOrDefault();

        int extraOllamaCount = Math.Max(0, discoveredOllamaRoots.Count - (existingOllamaRoot != null ? 1 : 0));
        int ggufDirCount = discoveredGgufRoots.Count;
        string extraNote = BuildModelStoreExtraNote(extraOllamaCount, ggufDirCount);

        if (!string.IsNullOrWhiteSpace(verifiedOllamaRoot))
        {
            items.Add(new DiscoveredPathItem(
                "ollama_models",
                "Ollama Models Store",
                verifiedOllamaRoot!,
                DiscoveryStatus.Verified,
                $"Verified manifests/ and blobs/ directories{extraNote}"));
        }
        else if (!string.IsNullOrWhiteSpace(existingOllamaRoot))
        {
            items.Add(new DiscoveredPathItem(
                "ollama_models",
                "Ollama Models Store",
                existingOllamaRoot!,
                DiscoveryStatus.AutoDetected,
                $"Directory exists (no Ollama models pulled yet){extraNote}"));
        }
        else if (ggufDirCount > 0)
        {
            items.Add(new DiscoveredPathItem(
                "ollama_models",
                "Ollama Models Store",
                discoveredGgufRoots[0].Path,
                DiscoveryStatus.AutoDetected,
                $"No Ollama store found; auto-detected {ggufDirCount} Hugging Face / local GGUF model dir{(ggufDirCount == 1 ? "" : "s")}"));
        }
        else
        {
            string defaultOllama = _configStore.ResolveDefaultOllamaModelsDir(cfg);
            items.Add(new DiscoveredPathItem(
                "ollama_models",
                "Ollama Models Store",
                defaultOllama,
                DiscoveryStatus.NotFound,
                "Ollama models directory not found"));
        }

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

    private static bool HasOllamaManifestsWithFiles(string dir)
    {
        try
        {
            foreach (string sub in new[] { Path.Combine(dir, "manifests"), Path.Combine(dir, "manifests-v2") })
            {
                if (Directory.Exists(sub) && Directory.EnumerateFiles(sub, "*", SearchOption.AllDirectories).Any())
                    return true;
            }
        }
        catch { }
        return false;
    }

    private static string BuildModelStoreExtraNote(int extraOllamaCount, int ggufDirCount)
    {
        var parts = new List<string>(2);
        if (extraOllamaCount > 0)
            parts.Add($"+{extraOllamaCount} extra Ollama store{(extraOllamaCount == 1 ? "" : "s")}");
        if (ggufDirCount > 0)
            parts.Add($"+{ggufDirCount} HF/GGUF model dir{(ggufDirCount == 1 ? "" : "s")}");
        return parts.Count > 0 ? $" ({string.Join(", ", parts)})" : "";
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
        => PythonLocator.ResolveGraphifyPython(settings?.GraphifyPythonPath, repoRoot, GetEnv);

    private string? GetEnv(string name)
        => EnvVarOverride != null ? EnvVarOverride(name) : Environment.GetEnvironmentVariable(name);
}
