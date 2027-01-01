using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;
using System.Threading;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

public sealed class OfloSecrets
{
    [JsonPropertyName("hostAuthToken")]
    public string HostAuthToken { get; set; } = "";

    [JsonPropertyName("pairedHostToken")]
    public string PairedHostToken { get; set; } = "";

    [JsonExtensionData]
    public Dictionary<string, JsonElement>? ExtraFields { get; set; }
}

/// <summary>
/// Single authoritative config store for Oflo (oflo-config.json + DPAPI oflo-secrets.bin).
/// Synchronously projects scoped compatibility slices to engine-config.json, local-aide/config.json,
/// swarm-config.json, jstack.local.json, and training config.json so existing Node/Rust/Python
/// executors stay 100% consistent with zero manual JSON editing.
/// </summary>
public enum ConfigSaveOrigin
{
    LocalUser,
    RemoteSync,
    SelfHeal
}

public sealed class OfloConfigStore
{
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = true
    };
    private static readonly JsonSerializerOptions IndentedJsonOpts = new()
    {
        WriteIndented = true
    };
    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);
    private static readonly TimeSpan TrainingDirCacheTtl = TimeSpan.FromSeconds(60);

    private readonly object _gate = new();
    private readonly string _stateDir;
    private readonly string _configPath;
    private readonly string _configLockPath;
    private readonly string _secretsPath;
    private readonly string? _repoRootOverride;

    public event Action<OfloConfig>? ConfigChanged;
    public event Action<OfloConfig, ConfigSaveOrigin>? ConfigChangedWithOrigin;

    public OfloConfigStore(string stateDir, string? repoRootOverride = null)
    {
        _stateDir = stateDir;
        _configPath = Path.Combine(stateDir, "oflo-config.json");
        _configLockPath = Path.Combine(stateDir, "oflo-config.json.lock");
        _secretsPath = Path.Combine(stateDir, "oflo-secrets.bin");
        _repoRootOverride = repoRootOverride;
    }

    private sealed class CrossProcessFileLock : IDisposable
    {
        private readonly string _lockPath;
        private FileStream? _stream;

        private CrossProcessFileLock(string lockPath, FileStream stream)
        {
            _lockPath = lockPath;
            _stream = stream;
        }

        public static CrossProcessFileLock? TryAcquire(string lockPath, int timeoutMs = 600)
        {
            try
            {
                string? dir = Path.GetDirectoryName(lockPath);
                if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            }
            catch { }

            var deadline = Stopwatch.StartNew();
            while (true)
            {
                try
                {
                    var fs = new FileStream(lockPath, FileMode.CreateNew, FileAccess.Write, FileShare.None);
                    byte[] pidBytes = Encoding.ASCII.GetBytes(Environment.ProcessId.ToString());
                    fs.Write(pidBytes, 0, pidBytes.Length);
                    fs.Flush();
                    return new CrossProcessFileLock(lockPath, fs);
                }
                catch (IOException)
                {
                    try
                    {
                        if (File.Exists(lockPath) && (DateTime.UtcNow - File.GetLastWriteTimeUtc(lockPath)) > TimeSpan.FromSeconds(10))
                        {
                            File.Delete(lockPath);
                            continue;
                        }
                    }
                    catch { }

                    if (deadline.ElapsedMilliseconds >= timeoutMs)
                        return null;
                    Thread.Sleep(15);
                }
                catch
                {
                    return null;
                }
            }
        }

        public void Dispose()
        {
            try { _stream?.Dispose(); } catch { }
            _stream = null;
            try { if (File.Exists(_lockPath)) File.Delete(_lockPath); } catch { }
        }
    }

    public string StateDir => _stateDir;
    public string ConfigPath => _configPath;

    public string ResolveRepoRoot()
    {
        if (!string.IsNullOrWhiteSpace(_repoRootOverride) && Directory.Exists(_repoRootOverride))
            return _repoRootOverride;

        string? envRoot = Environment.GetEnvironmentVariable("OFLO_REPO_ROOT")
                       ?? Environment.GetEnvironmentVariable("JSTACK_ROOT");
        if (!string.IsNullOrWhiteSpace(envRoot) && Directory.Exists(envRoot))
            return envRoot;

        // Walk upward from AppContext.BaseDirectory looking for harnesses.json or hosts.json
        try
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            for (int i = 0; i < 8 && dir != null; i++, dir = dir.Parent)
            {
                if (File.Exists(Path.Combine(dir.FullName, "harnesses.json"))
                    || File.Exists(Path.Combine(dir.FullName, "hosts.json")))
                    return dir.FullName;
            }
        }
        catch { }

        return Directory.GetCurrentDirectory();
    }

    public string ResolveDefaultOllamaModelsDir(OfloConfig? cfg = null)
    {
        if (!string.IsNullOrWhiteSpace(cfg?.OllamaModelsDir))
            return cfg.OllamaModelsDir;
        string? env = Environment.GetEnvironmentVariable("OLLAMA_MODELS");
        if (!string.IsNullOrWhiteSpace(env)) return env;
        return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".ollama", "models");
    }

    private string? _cachedTrainingDir;
    private DateTime _cachedTrainingDirAtUtc = DateTime.MinValue;
    private DateTime _cachedTrainingDirCfgMtimeUtc = DateTime.MinValue;
    private long _cachedTrainingDirCfgLength = -2;
    private bool _cachedTrainingDirFromConfig;
    private string _cachedTrainingDirEnvOflo = "";
    private string _cachedTrainingDirEnvLocal = "";
    private string _cachedTrainingDirEnvRepo = "";
    private long _trainingDirCacheGen;

    private void InvalidateTrainingDirCacheLocked()
    {
        _trainingDirCacheGen++;
        _cachedTrainingDir = null;
        _cachedTrainingDirAtUtc = DateTime.MinValue;
    }

    public string ResolveTrainingDir(OfloConfig? cfg = null)
    {
        if (!string.IsNullOrWhiteSpace(cfg?.TrainingDir))
            return cfg.TrainingDir;

        string envOflo = Environment.GetEnvironmentVariable("OFLO_TRAINING_DIR") ?? "";
        string envLocal = Environment.GetEnvironmentVariable("LOCAL_AIDE_TRAINING_DIR") ?? "";
        string envRepo = Environment.GetEnvironmentVariable("OFLO_REPO_ROOT")
                      ?? Environment.GetEnvironmentVariable("JSTACK_ROOT")
                      ?? "";

        bool checkConfigFile = cfg == null;
        DateTime cfgMtimeUtc = DateTime.MinValue;
        long cfgLength = -1;
        if (checkConfigFile)
        {
            try
            {
                if (File.Exists(_configPath))
                {
                    var fi = new FileInfo(_configPath);
                    cfgMtimeUtc = fi.LastWriteTimeUtc;
                    cfgLength = fi.Length;
                }
            }
            catch { }
        }

        string? configuredFromCache = null;
        bool usedCachedConfig = false;
        long gen;
        DateTime nowUtc = DateTime.UtcNow;

        lock (_gate)
        {
            gen = _trainingDirCacheGen;
            if (_cachedTrainingDir != null
                && (nowUtc - _cachedTrainingDirAtUtc) < TrainingDirCacheTtl
                && _cachedTrainingDirFromConfig == checkConfigFile
                && _cachedTrainingDirCfgMtimeUtc == cfgMtimeUtc
                && _cachedTrainingDirCfgLength == cfgLength
                && string.Equals(_cachedTrainingDirEnvOflo, envOflo, StringComparison.Ordinal)
                && string.Equals(_cachedTrainingDirEnvLocal, envLocal, StringComparison.Ordinal)
                && string.Equals(_cachedTrainingDirEnvRepo, envRepo, StringComparison.Ordinal))
            {
                return _cachedTrainingDir;
            }

            if (checkConfigFile
                && cfgLength >= 0
                && _cachedConfig != null
                && _cachedConfigMtimeUtc == cfgMtimeUtc
                && _cachedConfigLength == cfgLength)
            {
                configuredFromCache = _cachedConfig.TrainingDir;
                usedCachedConfig = true;
            }
        }

        string resolved = ResolveTrainingDirUncached(
            usedCachedConfig ? configuredFromCache : (checkConfigFile && cfgLength >= 0 ? TryReadConfiguredTrainingDirNoBootstrap() : null),
            envOflo,
            envLocal);

        lock (_gate)
        {
            if (_trainingDirCacheGen == gen)
            {
                _cachedTrainingDir = resolved;
                _cachedTrainingDirAtUtc = DateTime.UtcNow;
                _cachedTrainingDirFromConfig = checkConfigFile;
                _cachedTrainingDirCfgMtimeUtc = cfgMtimeUtc;
                _cachedTrainingDirCfgLength = cfgLength;
                _cachedTrainingDirEnvOflo = envOflo;
                _cachedTrainingDirEnvLocal = envLocal;
                _cachedTrainingDirEnvRepo = envRepo;
            }
        }

        return resolved;
    }

    private string ResolveTrainingDirUncached(string? configured, string envOflo, string envLocal)
    {
        if (!string.IsNullOrWhiteSpace(configured))
            return configured;

        if (!string.IsNullOrWhiteSpace(envOflo)) return envOflo;
        if (!string.IsNullOrWhiteSpace(envLocal)) return envLocal;

        string userProfile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string defaultDir = Path.Combine(userProfile, "oflo", "training");
        if (File.Exists(Path.Combine(defaultDir, "run-training.ps1")))
            return defaultDir;

        var candidates = new List<string>
        {
            Path.Combine(userProfile, "Offload", "local-aide", "training-staging"),
            Path.Combine(ResolveRepoRoot(), "local-aide", "training-staging"),
        };

        try
        {
            foreach (var drive in DriveInfo.GetDrives()
                .Where(d => d.IsReady && d.DriveType == DriveType.Fixed)
                .OrderByDescending(d => d.AvailableFreeSpace))
            {
                candidates.Add(Path.Combine(drive.RootDirectory.FullName, "oflo", "training"));
            }
        }
        catch { }

        foreach (var candidate in candidates)
        {
            try
            {
                if (!string.IsNullOrWhiteSpace(candidate) && File.Exists(Path.Combine(candidate, "run-training.ps1")))
                    return candidate;
            }
            catch { }
        }

        return defaultDir;
    }

    private string? TryReadConfiguredTrainingDirNoBootstrap()
    {
        try
        {
            if (!File.Exists(_configPath)) return null;
            string raw = ReadTextSharedWithRetry(_configPath).TrimStart('\uFEFF');
            if (string.IsNullOrWhiteSpace(raw)) return null;
            using var doc = JsonDocument.Parse(raw);
            if (doc.RootElement.TryGetProperty("trainingDir", out var prop) && prop.ValueKind == JsonValueKind.String)
                return prop.GetString();
        }
        catch { }
        return null;
    }

    public string ResolveEngineDir()
    {
        string? env = Environment.GetEnvironmentVariable("OFLO_ENGINE_DIR");
        if (!string.IsNullOrWhiteSpace(env) && Directory.Exists(env)) return env;
        string localAideEngine = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "local-aide", "engine");
        if (Directory.Exists(localAideEngine)) return localAideEngine;
        return Path.Combine(ResolveRepoRoot(), "local-aide", "engine");
    }

    private OfloConfig? _cachedConfig;
    private DateTime _cachedConfigMtimeUtc = DateTime.MinValue;
    private long _cachedConfigLength = -1;

    private string ReadTextSharedWithRetry(string path)
    {
        for (int attempt = 0; attempt < 4; attempt++)
        {
            try
            {
                using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
                using var sr = new StreamReader(fs, Encoding.UTF8);
                return sr.ReadToEnd();
            }
            catch (IOException) when (attempt < 3)
            {
                System.Threading.Thread.Sleep(25 * (attempt + 1));
            }
        }
        using var finalFs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        using var finalSr = new StreamReader(finalFs, Encoding.UTF8);
        return finalSr.ReadToEnd();
    }

    private static byte[] ReadBytesSharedWithRetry(string path)
    {
        for (int attempt = 0; attempt < 4; attempt++)
        {
            try
            {
                using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
                using var ms = new MemoryStream();
                fs.CopyTo(ms);
                return ms.ToArray();
            }
            catch (IOException) when (attempt < 3)
            {
                Thread.Sleep(25 * (attempt + 1));
            }
        }
        using var finalFs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        using var finalMs = new MemoryStream();
        finalFs.CopyTo(finalMs);
        return finalMs.ToArray();
    }

    private static void QuarantineCorruptFile(string path, string reason)
    {
        try
        {
            Trace.WriteLine($"[OfloConfigStore] Quarantining corrupt file '{path}': {reason}");
            if (!File.Exists(path)) return;
            string? dir = Path.GetDirectoryName(path);
            string fileName = Path.GetFileName(path);
            string quarantinePath = $"{path}.corrupt.{DateTime.UtcNow:yyyyMMddHHmmssfff}.{Guid.NewGuid():N}";
            try
            {
                File.Move(path, quarantinePath);
            }
            catch
            {
                try { File.Copy(path, quarantinePath, overwrite: true); } catch { }
            }

            if (!string.IsNullOrEmpty(dir) && Directory.Exists(dir))
            {
                var obsolete = Directory.GetFiles(dir, $"{fileName}.corrupt.*")
                    .Select(p => new FileInfo(p))
                    .OrderByDescending(f => f.LastWriteTimeUtc)
                    .ThenByDescending(f => f.Name, StringComparer.Ordinal)
                    .Skip(3)
                    .ToList();
                foreach (var old in obsolete)
                {
                    try { old.Delete(); } catch { }
                }
            }
        }
        catch { }
    }

    private bool TryRecoverPartialConfigFromPrimaryLocked(string reason, out OfloConfig recoveredConfig)
    {
        recoveredConfig = OfloConfig.Default;
        try
        {
            if (!File.Exists(_configPath)) return false;
            string raw = ReadTextSharedWithRetry(_configPath).TrimStart('\uFEFF');
            if (!TryParsePartialConfigObject(raw, out var partial)) return false;

            partial = CoerceModelDirsFromRaw(partial, raw);
            var sanitized = Sanitize(partial);
            try
            {
                var fi = new FileInfo(_configPath);
                _cachedConfig = sanitized;
                _cachedConfigMtimeUtc = fi.LastWriteTimeUtc;
                _cachedConfigLength = fi.Length;
            }
            catch
            {
                _cachedConfig = sanitized;
                _cachedConfigMtimeUtc = DateTime.MinValue;
                _cachedConfigLength = -1;
            }
            Trace.WriteLine($"[OfloConfigStore] Partially recovered config fields without quarantine ({reason}).");
            recoveredConfig = sanitized;
            return true;
        }
        catch
        {
            return false;
        }
    }

    internal static bool TryParsePartialConfigObject(string raw, out OfloConfig recovered)
    {
        recovered = OfloConfig.Default;
        if (string.IsNullOrWhiteSpace(raw)) return false;
        JsonNode? parsedNode;
        try
        {
            parsedNode = JsonNode.Parse(raw);
        }
        catch
        {
            return false;
        }
        if (parsedNode is not JsonObject obj) return false;

        static T ReadField<T>(JsonObject src, string name, T fallback)
        {
            try
            {
                if (!src.TryGetPropertyValue(name, out var node) || node == null)
                    return fallback;
                var val = node.Deserialize<T>(JsonOpts);
                return val is null ? fallback : val;
            }
            catch
            {
                return fallback;
            }
        }

        static T? ReadNullableField<T>(JsonObject src, string name, T? fallback) where T : class
        {
            try
            {
                if (!src.TryGetPropertyValue(name, out var node))
                    return fallback;
                if (node == null) return null;
                return node.Deserialize<T>(JsonOpts);
            }
            catch
            {
                return fallback;
            }
        }

        var d = OfloConfig.Default;
        recovered = d with
        {
            SchemaVersion = ReadField(obj, "schemaVersion", d.SchemaVersion),
            ConfigVersion = ReadField(obj, "configVersion", d.ConfigVersion),
            Role = ReadField(obj, "role", d.Role),
            NetworkLinkMode = ReadField(obj, "networkLinkMode", d.NetworkLinkMode),
            MachineName = ReadField(obj, "machineName", d.MachineName),
            LanHost = ReadNullableField<LanHostBinding>(obj, "lanHost", d.LanHost),
            LastKnownLanHost = ReadNullableField<LanHostBinding>(obj, "lastKnownLanHost", d.LastKnownLanHost),
            ActiveModel = ReadField(obj, "activeModel", d.ActiveModel),
            Slots = ReadField(obj, "slots", d.Slots),
            StrataMode = ReadField(obj, "strataMode", d.StrataMode),
            Training = ReadField(obj, "training", d.Training),
            Routing = ReadField(obj, "routing", d.Routing),
            OllamaModelsDir = ReadField(obj, "ollamaModelsDir", d.OllamaModelsDir),
            GgufModelDirs = ReadModelDirsField(obj, d.GgufModelDirs),
            TrainingDir = ReadField(obj, "trainingDir", d.TrainingDir),
            ConnectedHarnesses = ReadField(obj, "connectedHarnesses", d.ConnectedHarnesses),
            OptedOutHarnesses = ReadField(obj, "optedOutHarnesses", d.OptedOutHarnesses),
            ServerMode = ReadField(obj, "serverMode", d.ServerMode),
            Cluster = ReadField(obj, "cluster", d.Cluster),
            UpdatedUtc = ReadField(obj, "updatedUtc", d.UpdatedUtc)
        };
        return true;
    }

    private bool TryRecoverConfigFromBackupLocked(string reason, bool quarantinePrimary, bool restorePrimary, out OfloConfig recoveredConfig)
    {
        recoveredConfig = OfloConfig.Default;
        if (quarantinePrimary && File.Exists(_configPath))
        {
            QuarantineCorruptFile(_configPath, reason);
        }

        string bakPath = _configPath + ".bak";
        if (!File.Exists(bakPath))
        {
            Trace.WriteLine($"[OfloConfigStore] Primary config invalid ({reason}) and no backup found at '{bakPath}'.");
            return false;
        }

        try
        {
            string bakRaw = ReadTextSharedWithRetry(bakPath).TrimStart('\uFEFF');
            if (string.IsNullOrWhiteSpace(bakRaw))
            {
                Trace.WriteLine($"[OfloConfigStore] Backup config '{bakPath}' is empty; cannot recover ({reason}).");
                return false;
            }

            OfloConfig? recovered = null;
            try
            {
                recovered = JsonSerializer.Deserialize<OfloConfig>(bakRaw, JsonOpts);
            }
            catch (JsonException)
            {
                recovered = null;
            }
            if (recovered == null)
            {
                if (!TryParsePartialConfigObject(bakRaw, out var partialBak))
                {
                    Trace.WriteLine($"[OfloConfigStore] Backup config '{bakPath}' deserialized to null; cannot recover ({reason}).");
                    return false;
                }
                recovered = partialBak;
            }

            recovered = CoerceModelDirsFromRaw(recovered, bakRaw);
            var sanitized = Sanitize(recovered);
            if (restorePrimary)
            {
                WriteAtomicFile(_configPath, JsonSerializer.Serialize(sanitized, JsonOpts));
                try
                {
                    var restoredFi = new FileInfo(_configPath);
                    _cachedConfig = sanitized;
                    _cachedConfigMtimeUtc = restoredFi.LastWriteTimeUtc;
                    _cachedConfigLength = restoredFi.Length;
                }
                catch
                {
                    _cachedConfig = sanitized;
                    _cachedConfigMtimeUtc = DateTime.MinValue;
                    _cachedConfigLength = -1;
                }
                InvalidateTrainingDirCacheLocked();
            }

            Trace.WriteLine($"[OfloConfigStore] Recovered config from '{bakPath}' ({reason}).");
            recoveredConfig = sanitized;
            return true;
        }
        catch (Exception ex)
        {
            Trace.WriteLine($"[OfloConfigStore] Backup config recovery failed ({reason}): {ex.Message}");
            return false;
        }
    }

    public OfloConfig Load()
    {
        lock (_gate)
        {
            if (!File.Exists(_configPath))
            {
                if (File.Exists(_configPath + ".bak")
                    && TryRecoverConfigFromBackupLocked("primary missing", quarantinePrimary: false, restorePrimary: true, out var recoveredMissing))
                {
                    return recoveredMissing;
                }
                return BootstrapDefaultConfig();
            }

            try
            {
                var fi = new FileInfo(_configPath);
                if (_cachedConfig != null
                    && fi.LastWriteTimeUtc == _cachedConfigMtimeUtc
                    && fi.Length == _cachedConfigLength)
                {
                    return _cachedConfig;
                }

                if (fi.Length == 0)
                {
                    if (TryRecoverConfigFromBackupLocked("primary is 0 bytes", quarantinePrimary: true, restorePrimary: true, out var recoveredEmpty))
                        return recoveredEmpty;
                    return _cachedConfig ?? BootstrapDefaultConfig();
                }

                string raw = ReadTextSharedWithRetry(_configPath).TrimStart('\uFEFF');
                if (string.IsNullOrWhiteSpace(raw))
                {
                    if (TryRecoverConfigFromBackupLocked("primary is empty/whitespace", quarantinePrimary: true, restorePrimary: true, out var recoveredWs))
                        return recoveredWs;
                    return _cachedConfig ?? BootstrapDefaultConfig();
                }

                var loaded = JsonSerializer.Deserialize<OfloConfig>(raw, JsonOpts);
                if (loaded != null)
                {
                    loaded = CoerceModelDirsFromRaw(loaded, raw);
                    var sanitized = Sanitize(loaded);
                    _cachedConfig = sanitized;
                    _cachedConfigMtimeUtc = fi.LastWriteTimeUtc;
                    _cachedConfigLength = fi.Length;
                    return sanitized;
                }

                if (TryRecoverConfigFromBackupLocked("primary deserialized to null", quarantinePrimary: true, restorePrimary: true, out var recoveredNull))
                    return recoveredNull;
                return _cachedConfig ?? BootstrapDefaultConfig();
            }
            catch (JsonException ex)
            {
                if (TryRecoverPartialConfigFromPrimaryLocked(ex.Message, out var partial))
                    return partial;
                if (TryRecoverConfigFromBackupLocked($"JsonException: {ex.Message}", quarantinePrimary: true, restorePrimary: true, out var recovered))
                    return recovered;
                return _cachedConfig ?? BootstrapDefaultConfig();
            }
            catch (NotSupportedException ex)
            {
                if (TryRecoverPartialConfigFromPrimaryLocked(ex.Message, out var partial))
                    return partial;
                if (TryRecoverConfigFromBackupLocked($"NotSupportedException: {ex.Message}", quarantinePrimary: true, restorePrimary: true, out var recovered))
                    return recovered;
                return _cachedConfig ?? BootstrapDefaultConfig();
            }
            catch (IOException ex)
            {
                Trace.WriteLine($"[OfloConfigStore] Transient I/O error reading '{_configPath}': {ex.Message}");
                if (_cachedConfig != null)
                    return _cachedConfig;
                if (File.Exists(_configPath + ".bak")
                    && TryRecoverConfigFromBackupLocked($"IOException without cache: {ex.Message}", quarantinePrimary: false, restorePrimary: false, out var recovered))
                {
                    return recovered;
                }
                return BootstrapDefaultConfig();
            }
            catch (Exception ex)
            {
                Trace.WriteLine($"[OfloConfigStore] Unexpected error reading '{_configPath}': {ex.Message}");
                if (_cachedConfig != null)
                    return _cachedConfig;
                return BootstrapDefaultConfig();
            }
        }
    }

    public OfloConfig Save(OfloConfig config, bool projectCompatFiles = true, ConfigSaveOrigin origin = ConfigSaveOrigin.LocalUser)
        => SaveConfig(config, projectCompatFiles, origin).Config;

    public (OfloConfig Config, bool Changed) SaveConfig(
        OfloConfig config,
        bool projectCompatFiles = true,
        ConfigSaveOrigin origin = ConfigSaveOrigin.LocalUser)
    {
        OfloConfig saved;
        bool changed;
        lock (_gate)
        {
            using var _xproc = CrossProcessFileLock.TryAcquire(_configLockPath);
            var prevRaw = File.Exists(_configPath) ? LoadUnsafe() : null;
            var prev = prevRaw != null ? Sanitize(prevRaw, null) : null;

            var candidate = Sanitize(PreserveLastKnownLanHost(config, prev), prev);
            changed = prev == null || OfloConfigCanonicalizer.HasSemanticChanges(prev, candidate);

            if (!changed && prev != null)
            {
                long preservedVersion = Math.Max(prev.ConfigVersion, candidate.ConfigVersion);
                saved = prev with { ConfigVersion = preservedVersion };
                if (preservedVersion != prev.ConfigVersion)
                {
                    string preservedJson = JsonSerializer.Serialize(saved, JsonOpts);
                    WriteAtomicFile(_configPath, preservedJson);
                    try { WriteAtomicFile(_configPath + ".bak", preservedJson); } catch { }
                    try
                    {
                        var fi = new FileInfo(_configPath);
                        _cachedConfig = saved;
                        _cachedConfigMtimeUtc = fi.LastWriteTimeUtc;
                        _cachedConfigLength = fi.Length;
                    }
                    catch { _cachedConfig = saved; }
                    InvalidateTrainingDirCacheLocked();
                }
                return (saved, false);
            }

            long nextVer = Math.Max(candidate.ConfigVersion, (prev?.ConfigVersion ?? 0) + 1);
            saved = candidate with
            {
                SchemaVersion = Math.Max(2, candidate.SchemaVersion),
                ConfigVersion = nextVer,
                UpdatedUtc = DateTimeOffset.UtcNow
            };

            string serialized = JsonSerializer.Serialize(saved, JsonOpts);
            WriteAtomicFile(_configPath, serialized);
            try { WriteAtomicFile(_configPath + ".bak", serialized); } catch { }
            try
            {
                var fi = new FileInfo(_configPath);
                _cachedConfig = saved;
                _cachedConfigMtimeUtc = fi.LastWriteTimeUtc;
                _cachedConfigLength = fi.Length;
            }
            catch { _cachedConfig = saved; }
            InvalidateTrainingDirCacheLocked();

            if (projectCompatFiles)
            {
                ProjectCompatibilityFiles(saved);
            }
        }
        ConfigChangedWithOrigin?.Invoke(saved, origin);
        ConfigChanged?.Invoke(saved);
        return (saved, changed);
    }

    public static bool IsClusterServer(OfloConfig? cfg)
        => cfg != null && cfg.Role == OfloRole.Cluster && (cfg.Cluster ?? ClusterConfigDto.Default).EffectiveIsServer();

    public static bool IsClusterConsumerHost(OfloConfig? cfg)
        => cfg != null && cfg.Role == OfloRole.Cluster && !(cfg.Cluster ?? ClusterConfigDto.Default).EffectiveIsServer();

    public static bool UsesRemoteServerEngine(OfloConfig? cfg)
        => cfg != null && (cfg.Role == OfloRole.Client || IsClusterConsumerHost(cfg));

    public static bool AllowsWiredLinkLocal(OfloConfig? cfg)
    {
        if (cfg == null) return false;
        if (cfg.Role is OfloRole.Cluster or OfloRole.Host or OfloRole.Client)
        {
            var c = cfg.Cluster ?? ClusterConfigDto.Default;
            return c.TransportMode.AllowsWiredLinkLocal()
                || cfg.NetworkLinkMode == ClusterNetworkLinkMode.Ethernet;
        }
        return false;
    }

    public static bool IsEthernetOnlyMode(OfloConfig? cfg)
    {
        if (cfg == null) return false;
        if (cfg.Role is OfloRole.Cluster or OfloRole.Host or OfloRole.Client)
        {
            var c = cfg.Cluster ?? ClusterConfigDto.Default;
            return c.TransportMode is ClusterTransportMode.EthernetDirect or ClusterTransportMode.EthernetSwitch
                || cfg.NetworkLinkMode == ClusterNetworkLinkMode.Ethernet;
        }
        return false;
    }

    public static EngineTargetMode ResolveEngineTargetMode(OfloConfig? cfg)
    {
        if (cfg == null) return EngineTargetMode.LocalEngine;
        if (cfg.Role == OfloRole.Client)
        {
            bool allowDirect = AllowsWiredLinkLocal(cfg);
            return cfg.LanHost != null
                   && (allowDirect
                       ? LanAddressPolicy.TryValidateClusterLanIp(cfg.LanHost.Ip, allowEthernetDirectLinkLocal: true, out _, out _)
                       : LanAddressPolicy.TryValidateManualLanIp(cfg.LanHost.Ip, out _, out _))
                ? EngineTargetMode.ClientPaired
                : EngineTargetMode.ClientUnpaired;
        }
        if (IsClusterConsumerHost(cfg))
        {
            bool allowDirect = AllowsWiredLinkLocal(cfg);
            return cfg.LanHost != null
                   && LanAddressPolicy.TryValidateClusterLanIp(cfg.LanHost.Ip, allowDirect, out _, out _)
                ? EngineTargetMode.ClientPaired
                : EngineTargetMode.ClientUnpaired;
        }
        return EngineTargetMode.LocalEngine;
    }

    /// <summary>
    /// Merges remote Host/Server fields into a local Client or Cluster Consumer Host config.
    /// On a Cluster Consumer Host, the Main Server PC's ActiveModel always wins authoritatively
    /// while preserving Host-local Role, LanHost, LastKnownLanHost, Cluster node/contribution/link
    /// settings, ServerMode, ConnectedHarnesses, and OptedOutHarnesses.
    /// </summary>
    public static OfloConfig MergeRemoteHostConfig(OfloConfig local, OfloConfig remote)
    {
        if (local == null) throw new ArgumentNullException(nameof(local));
        if (remote == null) return local;

        bool isClusterHost = IsClusterConsumerHost(local);
        bool remoteIsNewer = remote.ConfigVersion > local.ConfigVersion
            || (remote.ConfigVersion == local.ConfigVersion && remote.UpdatedUtc > local.UpdatedUtc);

        ActiveModelSelection mergedModel;
        if (isClusterHost)
        {
            // Main Server PC ALWAYS dictates the active model on a paired Cluster Consumer Host.
            mergedModel = !string.IsNullOrWhiteSpace(remote.ActiveModel?.Tag)
                ? remote.ActiveModel!
                : (local.ActiveModel ?? remote.ActiveModel ?? ActiveModelSelection.Empty);
        }
        else if (remoteIsNewer)
        {
            mergedModel = !string.IsNullOrWhiteSpace(remote.ActiveModel?.Tag)
                ? remote.ActiveModel!
                : (local.ActiveModel ?? remote.ActiveModel ?? ActiveModelSelection.Empty);
        }
        else
        {
            mergedModel = !string.IsNullOrWhiteSpace(local.ActiveModel?.Tag)
                ? local.ActiveModel!
                : (!string.IsNullOrWhiteSpace(remote.ActiveModel?.Tag)
                    ? remote.ActiveModel!
                    : (local.ActiveModel ?? ActiveModelSelection.Empty));
        }

        var localCluster = local.Cluster ?? ClusterConfigDto.Default;
        var baseCluster = remoteIsNewer
            ? (remote.Cluster ?? localCluster)
            : localCluster;
        bool preserveLocalNetIdentity = isClusterHost || local.Role == OfloRole.Client;
        var mergedCluster = preserveLocalNetIdentity
            ? baseCluster with
            {
                Enabled = localCluster.Enabled,
                NodeMode = localCluster.NodeMode,
                ContributeHostHardware = localCluster.ContributeHostHardware,
                TransportMode = localCluster.TransportMode,
                NetworkLinkMode = localCluster.NetworkLinkMode,
                PreferredNicName = localCluster.PreferredNicName,
                FastestDrivePolicy = localCluster.FastestDrivePolicy,
                ModelCacheCapGb = localCluster.ModelCacheCapGb,
                ManualPeerIps = localCluster.ManualPeerIps,
                PeerOverrides = localCluster.PeerOverrides,
                Training = remote.Cluster?.Training ?? baseCluster.Training ?? localCluster.Training,
                LeaseTtlSec = ClusterConfigDto.ClampLeaseTtlSec(baseCluster.LeaseTtlSec)
            }
            : baseCluster;

        bool adoptRemoteSlots = remoteIsNewer
            || (isClusterHost && !string.IsNullOrWhiteSpace(remote.ActiveModel?.Tag));

        return Sanitize(local with
        {
            SchemaVersion = Math.Max(2, Math.Max(local.SchemaVersion, remote.SchemaVersion)),
            ConfigVersion = Math.Max(local.ConfigVersion, remote.ConfigVersion),
            ActiveModel = mergedModel,
            Slots = adoptRemoteSlots ? (remote.Slots ?? local.Slots) : (local.Slots ?? remote.Slots),
            Training = (isClusterHost || remoteIsNewer)
                ? (remote.Training ?? local.Training)
                : (local.Training ?? remote.Training),
            Routing = remoteIsNewer
                ? (remote.Routing ?? local.Routing ?? new RoutingPolicyConfig())
                : (local.Routing ?? remote.Routing ?? new RoutingPolicyConfig()),
            ServerMode = isClusterHost
                ? (local.ServerMode ?? ServerModeConfig.Default)
                : (remoteIsNewer
                    ? (remote.ServerMode ?? local.ServerMode ?? ServerModeConfig.Default)
                    : (local.ServerMode ?? remote.ServerMode ?? ServerModeConfig.Default)),
            Cluster = mergedCluster,
            ConnectedHarnesses = local.ConnectedHarnesses ?? new List<string>(),
            OptedOutHarnesses = local.OptedOutHarnesses ?? new List<string>()
        });
    }

    private void WriteAtomicFile(string targetPath, string content)
        => WriteAtomicBytes(targetPath, Utf8NoBom.GetBytes(content));

    private static void WriteAtomicBytes(string targetPath, byte[] bytes)
    {
        string? dir = Path.GetDirectoryName(targetPath);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        string tmp = $"{targetPath}.{Guid.NewGuid():N}.tmp";
        try
        {
            using (var fs = new FileStream(tmp, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            {
                fs.Write(bytes, 0, bytes.Length);
                fs.Flush(flushToDisk: true);
            }
            for (int attempt = 0; attempt < 4; attempt++)
            {
                try
                {
                    File.Move(tmp, targetPath, overwrite: true);
                    return;
                }
                catch (IOException) when (attempt < 3)
                {
                    Thread.Sleep(25 * (attempt + 1));
                }
            }
        }
        finally
        {
            try { if (File.Exists(tmp)) File.Delete(tmp); } catch { }
        }
    }

    public OfloConfig UnpairClient(bool projectCompatFiles = true)
    {
        var current = Load();
        var preservedLast = current.LanHost ?? current.LastKnownLanHost;
        var updated = current with
        {
            Role = current.Role == OfloRole.Cluster ? OfloRole.Cluster : OfloRole.Client,
            LanHost = null,
            LastKnownLanHost = preservedLast
        };
        var secrets = LoadSecrets();
        if (!string.IsNullOrEmpty(secrets.PairedHostToken))
        {
            secrets.PairedHostToken = "";
            SaveSecrets(secrets);
        }
        return SaveConfig(updated, projectCompatFiles).Config;
    }

    private OfloSecrets? _cachedSecrets;
    private DateTime _cachedSecretsMtimeUtc = DateTime.MinValue;
    private long _cachedSecretsLength = -1;

    private static OfloSecrets CloneSecrets(OfloSecrets src) => new()
    {
        HostAuthToken = src.HostAuthToken,
        PairedHostToken = src.PairedHostToken,
        ExtraFields = src.ExtraFields != null
            ? new Dictionary<string, JsonElement>(src.ExtraFields, StringComparer.Ordinal)
            : null
    };

    private bool TryRecoverSecretsFromBackupLocked(string reason, bool quarantinePrimary, bool restorePrimary, out OfloSecrets recoveredSecrets)
    {
        recoveredSecrets = new OfloSecrets();
        if (quarantinePrimary && File.Exists(_secretsPath))
        {
            QuarantineCorruptFile(_secretsPath, reason);
        }

        string bakPath = _secretsPath + ".bak";
        if (!File.Exists(bakPath))
        {
            Trace.WriteLine($"[OfloConfigStore] Primary secrets invalid ({reason}) and no backup found at '{bakPath}'.");
            return false;
        }

        try
        {
            byte[] encrypted = ReadBytesSharedWithRetry(bakPath);
            if (encrypted.Length == 0)
            {
                Trace.WriteLine($"[OfloConfigStore] Backup secrets '{bakPath}' is 0 bytes; cannot recover ({reason}).");
                return false;
            }

            byte[] plain = ProtectedData.Unprotect(encrypted, null, DataProtectionScope.CurrentUser);
            string json = Encoding.UTF8.GetString(plain).TrimStart('\uFEFF');
            if (string.IsNullOrWhiteSpace(json))
            {
                Trace.WriteLine($"[OfloConfigStore] Backup secrets '{bakPath}' decoded to empty JSON; cannot recover ({reason}).");
                return false;
            }

            var decoded = JsonSerializer.Deserialize<OfloSecrets>(json, JsonOpts);
            if (decoded == null)
            {
                Trace.WriteLine($"[OfloConfigStore] Backup secrets '{bakPath}' deserialized to null; cannot recover ({reason}).");
                return false;
            }

            if (restorePrimary)
            {
                WriteAtomicBytes(_secretsPath, encrypted);
                try
                {
                    var restoredFi = new FileInfo(_secretsPath);
                    _cachedSecrets = decoded;
                    _cachedSecretsLength = restoredFi.Length;
                    _cachedSecretsMtimeUtc = restoredFi.LastWriteTimeUtc;
                }
                catch
                {
                    _cachedSecrets = decoded;
                    _cachedSecretsLength = -1;
                    _cachedSecretsMtimeUtc = DateTime.MinValue;
                }
            }

            Trace.WriteLine($"[OfloConfigStore] Recovered secrets from '{bakPath}' ({reason}).");
            recoveredSecrets = CloneSecrets(decoded);
            return true;
        }
        catch (Exception ex)
        {
            Trace.WriteLine($"[OfloConfigStore] Backup secrets recovery failed ({reason}): {ex.Message}");
            return false;
        }
    }

    public OfloSecrets LoadSecrets()
    {
        lock (_gate)
        {
            if (!File.Exists(_secretsPath))
            {
                if (File.Exists(_secretsPath + ".bak")
                    && TryRecoverSecretsFromBackupLocked("primary missing", quarantinePrimary: false, restorePrimary: true, out var recoveredMissing))
                {
                    return recoveredMissing;
                }
                _cachedSecrets = null;
                _cachedSecretsLength = -1;
                _cachedSecretsMtimeUtc = DateTime.MinValue;
                return new OfloSecrets();
            }

            try
            {
                var fi = new FileInfo(_secretsPath);
                if (_cachedSecrets != null
                    && fi.Length == _cachedSecretsLength
                    && fi.LastWriteTimeUtc == _cachedSecretsMtimeUtc)
                {
                    return CloneSecrets(_cachedSecrets);
                }

                if (fi.Length == 0)
                {
                    if (TryRecoverSecretsFromBackupLocked("primary is 0 bytes", quarantinePrimary: true, restorePrimary: true, out var recoveredEmpty))
                        return recoveredEmpty;
                    return _cachedSecrets != null ? CloneSecrets(_cachedSecrets) : new OfloSecrets();
                }

                byte[] encrypted = ReadBytesSharedWithRetry(_secretsPath);
                if (encrypted.Length == 0)
                {
                    if (TryRecoverSecretsFromBackupLocked("primary read 0 bytes", quarantinePrimary: true, restorePrimary: true, out var recoveredEmpty))
                        return recoveredEmpty;
                    return _cachedSecrets != null ? CloneSecrets(_cachedSecrets) : new OfloSecrets();
                }

                byte[] plain = ProtectedData.Unprotect(encrypted, null, DataProtectionScope.CurrentUser);
                string json = Encoding.UTF8.GetString(plain).TrimStart('\uFEFF');
                if (string.IsNullOrWhiteSpace(json))
                {
                    if (TryRecoverSecretsFromBackupLocked("primary decoded to empty JSON", quarantinePrimary: true, restorePrimary: true, out var recoveredWs))
                        return recoveredWs;
                    return _cachedSecrets != null ? CloneSecrets(_cachedSecrets) : new OfloSecrets();
                }

                var decoded = JsonSerializer.Deserialize<OfloSecrets>(json, JsonOpts);
                if (decoded == null)
                {
                    if (TryRecoverSecretsFromBackupLocked("primary deserialized to null", quarantinePrimary: true, restorePrimary: true, out var recoveredNull))
                        return recoveredNull;
                    return _cachedSecrets != null ? CloneSecrets(_cachedSecrets) : new OfloSecrets();
                }

                _cachedSecrets = decoded;
                _cachedSecretsLength = fi.Length;
                _cachedSecretsMtimeUtc = fi.LastWriteTimeUtc;
                return CloneSecrets(decoded);
            }
            catch (CryptographicException ex)
            {
                if (TryRecoverSecretsFromBackupLocked($"CryptographicException: {ex.Message}", quarantinePrimary: true, restorePrimary: true, out var recovered))
                    return recovered;
                return _cachedSecrets != null ? CloneSecrets(_cachedSecrets) : new OfloSecrets();
            }
            catch (JsonException ex)
            {
                if (TryRecoverSecretsFromBackupLocked($"JsonException: {ex.Message}", quarantinePrimary: true, restorePrimary: true, out var recovered))
                    return recovered;
                return _cachedSecrets != null ? CloneSecrets(_cachedSecrets) : new OfloSecrets();
            }
            catch (NotSupportedException ex)
            {
                if (TryRecoverSecretsFromBackupLocked($"NotSupportedException: {ex.Message}", quarantinePrimary: true, restorePrimary: true, out var recovered))
                    return recovered;
                return _cachedSecrets != null ? CloneSecrets(_cachedSecrets) : new OfloSecrets();
            }
            catch (IOException ex)
            {
                Trace.WriteLine($"[OfloConfigStore] Transient I/O error reading '{_secretsPath}': {ex.Message}");
                if (_cachedSecrets != null)
                    return CloneSecrets(_cachedSecrets);
                if (File.Exists(_secretsPath + ".bak")
                    && TryRecoverSecretsFromBackupLocked($"IOException without cache: {ex.Message}", quarantinePrimary: false, restorePrimary: false, out var recovered))
                {
                    return recovered;
                }
                return new OfloSecrets();
            }
            catch (Exception ex)
            {
                Trace.WriteLine($"[OfloConfigStore] Unexpected error reading '{_secretsPath}': {ex.Message}");
                return _cachedSecrets != null ? CloneSecrets(_cachedSecrets) : new OfloSecrets();
            }
        }
    }

    public void SaveSecrets(OfloSecrets secrets)
    {
        lock (_gate)
        {
            Directory.CreateDirectory(_stateDir);
            byte[] plain = Utf8NoBom.GetBytes(JsonSerializer.Serialize(secrets, JsonOpts));
            byte[] encrypted = ProtectedData.Protect(plain, null, DataProtectionScope.CurrentUser);

            WriteAtomicBytes(_secretsPath, encrypted);
            try
            {
                WriteAtomicBytes(_secretsPath + ".bak", encrypted);
            }
            catch (Exception ex)
            {
                Trace.WriteLine($"[OfloConfigStore] Failed to update secrets backup '{_secretsPath}.bak': {ex.Message}");
            }

            var cachedCopy = JsonSerializer.Deserialize<OfloSecrets>(plain, JsonOpts) ?? CloneSecrets(secrets);
            try
            {
                var fi = new FileInfo(_secretsPath);
                _cachedSecrets = cachedCopy;
                _cachedSecretsLength = fi.Length;
                _cachedSecretsMtimeUtc = fi.LastWriteTimeUtc;
            }
            catch
            {
                _cachedSecrets = cachedCopy;
                _cachedSecretsLength = -1;
                _cachedSecretsMtimeUtc = DateTime.MinValue;
            }

            // Keep gateway-token.txt synced on Host for legacy compatibility
            if (!string.IsNullOrWhiteSpace(secrets.HostAuthToken))
            {
                string gwPath = Path.Combine(_stateDir, "gateway-token.txt");
                try
                {
                    WriteAtomicFile(gwPath, secrets.HostAuthToken.Trim());
                }
                catch { }
            }
        }
    }

    public string EnsureHostAuthToken()
    {
        lock (_gate)
        {
            var sec = LoadSecrets();
            if (!string.IsNullOrWhiteSpace(sec.HostAuthToken) && sec.HostAuthToken.Length >= 32)
                return sec.HostAuthToken;

            string gwPath = Path.Combine(_stateDir, "gateway-token.txt");
            if (File.Exists(gwPath))
            {
                try
                {
                    string existing = File.ReadAllText(gwPath).Trim();
                    if (existing.Length >= 32)
                    {
                        sec.HostAuthToken = existing;
                        SaveSecrets(sec);
                        return existing;
                    }
                }
                catch { }
            }

            return RotateHostAuthToken();
        }
    }

    public string RotateHostAuthToken()
    {
        lock (_gate)
        {
            byte[] raw = RandomNumberGenerator.GetBytes(32);
            string token = Convert.ToHexString(raw).ToLowerInvariant();
            var sec = LoadSecrets();
            sec.HostAuthToken = token;
            SaveSecrets(sec);
            return token;
        }
    }

    private OfloConfig? LoadUnsafe()
    {
        try
        {
            if (!File.Exists(_configPath)) return null;
            string raw = ReadTextSharedWithRetry(_configPath).TrimStart('\uFEFF');
            var loaded = JsonSerializer.Deserialize<OfloConfig>(raw, JsonOpts);
            return loaded == null ? null : CoerceModelDirsFromRaw(loaded, raw);
        }
        catch { return null; }
    }

    private OfloConfig BootstrapDefaultConfig()
    {
        // Clean machine-agnostic bootstrap (zero personal IPs or usernames)
        return OfloConfig.Default with
        {
            MachineName = Environment.MachineName,
            OllamaModelsDir = ResolveDefaultOllamaModelsDir(),
            TrainingDir = ResolveTrainingDir()
        };
    }

    private static OfloConfig PreserveLastKnownLanHost(OfloConfig next, OfloConfig? prev)
    {
        LanHostBinding? lastKnown = next.LanHost ?? next.LastKnownLanHost ?? prev?.LanHost ?? prev?.LastKnownLanHost;
        return next with { LastKnownLanHost = lastKnown };
    }

    private static OfloConfig Sanitize(OfloConfig cfg, OfloConfig? prev = null)
    {
        int clampedManual = Math.Clamp(cfg.Slots.ManualCount, 1, 8);
        int clampedResolved = Math.Clamp(cfg.Slots.ResolvedCount, 1, 8);
        var rawClusterEarly = cfg.Cluster ?? ClusterConfigDto.Default;
        ClusterTransportMode effectiveTransportMode = rawClusterEarly.TransportMode;
        bool explicitTransportChanged = prev?.Cluster != null
            && prev.Cluster.TransportMode != rawClusterEarly.TransportMode
            && cfg.NetworkLinkMode == prev.NetworkLinkMode;
        if (!explicitTransportChanged
            && effectiveTransportMode == ClusterTransportMode.Auto
            && cfg.NetworkLinkMode != ClusterNetworkLinkMode.Lan)
        {
            effectiveTransportMode = cfg.NetworkLinkMode.ToTransportMode(ClusterTransportMode.Auto);
        }
        ClusterNetworkLinkMode canonicalTopLinkMode = effectiveTransportMode.ToNetworkLinkMode();
        bool allowDirectLinkLocalForLanHost =
            cfg.Role is OfloRole.Cluster or OfloRole.Host or OfloRole.Client
            && (effectiveTransportMode.AllowsWiredLinkLocal() || canonicalTopLinkMode == ClusterNetworkLinkMode.Ethernet);
        var cleanHost = cfg.LanHost;
        if (cleanHost != null)
        {
            bool validHost = allowDirectLinkLocalForLanHost
                ? LanAddressPolicy.TryValidateClusterLanIp(cleanHost.Ip, allowEthernetDirectLinkLocal: true, out _, out _)
                : LanAddressPolicy.TryValidateManualLanIp(cleanHost.Ip, out _, out _);
            if (!validHost) cleanHost = null;
        }
        var cleanLastKnown = cfg.LastKnownLanHost ?? cleanHost;
        if (cleanLastKnown != null)
        {
            bool validLast = LanAddressPolicy.TryValidateClusterLanIp(
                cleanLastKnown.Ip,
                allowEthernetDirectLinkLocal: true,
                out _,
                out _);
            if (!validLast) cleanLastKnown = null;
        }
        var training = cfg.Training ?? TrainingSelectionConfig.Default;
        var rawSched = training.Schedule ?? TrainingScheduleConfig.Default;
        var cleanSched = rawSched with
        {
            StartTimeLocal = TrainingScheduleEvaluator.TryParseHhmm(rawSched.StartTimeLocal, out int sh, out int sm)
                ? $"{sh:00}:{sm:00}" : "08:00",
            EndTimeLocal = TrainingScheduleEvaluator.TryParseHhmm(rawSched.EndTimeLocal, out int eh, out int em)
                ? $"{eh:00}:{em:00}" : "12:00",
            DaysOfWeek = TrainingScheduleEvaluator.NormalizeDaysList(rawSched.DaysOfWeek)
        };
        var cleanOptedOut = (cfg.OptedOutHarnesses ?? new List<string>())
            .Where(h => !string.IsNullOrWhiteSpace(h))
            .Select(h => h.Trim().ToLowerInvariant())
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .OrderBy(h => h, StringComparer.OrdinalIgnoreCase)
            .ToList();
        var optedOutSet = new HashSet<string>(cleanOptedOut, StringComparer.OrdinalIgnoreCase);
        var cleanHarnesses = (cfg.ConnectedHarnesses ?? new List<string>())
            .Where(h => !string.IsNullOrWhiteSpace(h))
            .Select(h => h.Trim().ToLowerInvariant())
            .Where(h => !optedOutSet.Contains(h))
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .OrderBy(h => h, StringComparer.OrdinalIgnoreCase)
            .ToList();
        var rawServerMode = cfg.ServerMode ?? ServerModeConfig.Default;
        var cleanServerMode = new ServerModeConfig
        {
            Level = ServerModeConfig.NormalizeLevel(rawServerMode.Level),
            AutoRestoreOnReboot = rawServerMode.AutoRestoreOnReboot
        };
        var rawRouting = cfg.Routing ?? new RoutingPolicyConfig();
        var cleanRouting = new RoutingPolicyConfig
        {
            Mode = RoutingPolicyConfig.NormalizeMode(rawRouting.Mode),
            AutoEscalateOnFailure = rawRouting.AutoEscalateOnFailure,
            MaxLocalRetries = Math.Clamp(rawRouting.MaxLocalRetries, 0, 5),
            ZeroLlmAlwaysOn = rawRouting.ZeroLlmAlwaysOn,
            SafeKvPercent = rawRouting.SafeKvPercent,
            CalibrationEnabled = rawRouting.CalibrationEnabled,
            OscillationGuardEnabled = rawRouting.OscillationGuardEnabled,
            NetTokenMargin = rawRouting.NetTokenMargin,
            LambdaOverrideBps = rawRouting.LambdaOverrideBps
        };
        var rawCluster = cfg.Cluster ?? ClusterConfigDto.Default;
        bool allowDirectLinkLocal = effectiveTransportMode.AllowsWiredLinkLocal();
        bool isClusterServer = rawCluster.EffectiveIsServer();
        var cleanManualPeers = (rawCluster.ManualPeerIps ?? new List<string>())
            .Where(ip => !string.IsNullOrWhiteSpace(ip))
            .Select(ip => LanAddressPolicy.TryValidateClusterLanIp(ip, allowDirectLinkLocal, out var norm, out _) ? norm : "")
            .Where(ip => !string.IsNullOrEmpty(ip) && (isClusterServer || !LanAddressPolicy.IsLocalSelfIp(ip)))
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .ToList();
        var cleanDrivePolicy = rawCluster.FastestDrivePolicy ?? FastestDrivePolicyDto.AutoPolicy;
        if (!cleanDrivePolicy.IsAuto && string.IsNullOrWhiteSpace(cleanDrivePolicy.DriveRoot))
            cleanDrivePolicy = FastestDrivePolicyDto.AutoPolicy;
        var rawClusterTrain = rawCluster.Training ?? ClusterTrainingConfigDto.Default;
        var cleanClusterTrain = rawClusterTrain with
        {
            SyncEverySteps = Math.Clamp(rawClusterTrain.SyncEverySteps > 0 ? rawClusterTrain.SyncEverySteps : 8, 1, 256),
            OuterLr = (double.IsFinite(rawClusterTrain.OuterLr) && rawClusterTrain.OuterLr > 0)
                ? Math.Clamp(rawClusterTrain.OuterLr, 0.01, 2.0)
                : 0.7,
            OuterMomentum = (double.IsFinite(rawClusterTrain.OuterMomentum) && rawClusterTrain.OuterMomentum >= 0)
                ? Math.Clamp(rawClusterTrain.OuterMomentum, 0.0, 0.999)
                : 0.9
        };
        int clampedLeaseTtlSec = ClusterConfigDto.ClampLeaseTtlSec(rawCluster.LeaseTtlSec);
        double? cleanModelCacheCapGb = (rawCluster.ModelCacheCapGb is double cap && double.IsFinite(cap) && cap > 0)
            ? Math.Round(Math.Clamp(cap, 1.0, 100_000.0), 1)
            : null;
        var cleanCluster = rawCluster with
        {
            Enabled = cfg.Role == OfloRole.Cluster && rawCluster.Enabled,
            NodeMode = rawCluster.NodeMode,
            NetworkLinkMode = canonicalTopLinkMode,
            TransportMode = effectiveTransportMode,
            Training = cleanClusterTrain,
            FastestDrivePolicy = cleanDrivePolicy,
            CoordinatorPort = rawCluster.CoordinatorPort is >= 1024 and <= 65535 ? rawCluster.CoordinatorPort : ClusterConfigDto.DefaultCoordinatorPort,
            RpcGuardPort = rawCluster.RpcGuardPort is >= 1024 and <= 65535 ? rawCluster.RpcGuardPort : ClusterConfigDto.DefaultRpcGuardPort,
            RpcBackendPort = rawCluster.RpcBackendPort is >= 1024 and <= 65535 ? rawCluster.RpcBackendPort : ClusterConfigDto.DefaultRpcBackendPort,
            HelperDraftPort = rawCluster.HelperDraftPort is >= 1024 and <= 65535 ? rawCluster.HelperDraftPort : ClusterConfigDto.DefaultHelperDraftPort,
            VerifydPort = rawCluster.VerifydPort is >= 1024 and <= 65535 ? rawCluster.VerifydPort : ClusterConfigDto.DefaultVerifydPort,
            ModelCacheCapGb = cleanModelCacheCapGb,
            LeaseTtlSec = clampedLeaseTtlSec,
            LeaseTtlMs = Math.Clamp(rawCluster.LeaseTtlMs > 0 ? rawCluster.LeaseTtlMs : clampedLeaseTtlSec * 1000L, 3_000, 120_000),
            PeerOverrides = rawCluster.PeerOverrides ?? new List<ClusterPeerOverrideDto>(),
            ManualPeerIps = cleanManualPeers
        };

        return cfg with
        {
            SchemaVersion = Math.Max(2, cfg.SchemaVersion),
            NetworkLinkMode = canonicalTopLinkMode,
            LanHost = cleanHost,
            LastKnownLanHost = cleanLastKnown,
            ConnectedHarnesses = cleanHarnesses,
            OptedOutHarnesses = cleanOptedOut,
            ServerMode = cleanServerMode,
            Cluster = cleanCluster,
            Slots = cfg.Slots with
            {
                ManualCount = clampedManual,
                ResolvedCount = clampedResolved
            },
            Training = training with
            {
                Schedule = cleanSched,
                Datasets = training.Datasets ?? new List<DatasetPackSelection>(),
                AutoPackRationale = training.AutoPackRationale ?? ""
            },
            Routing = cleanRouting,
            GgufModelDirs = (cfg.GgufModelDirs ?? new List<string>())
                .Where(d => !string.IsNullOrWhiteSpace(d))
                .Select(d => d.Trim())
                .Distinct(StringComparer.OrdinalIgnoreCase)
                .ToList()
        };
    }

    private static List<string> ReadModelDirsField(JsonObject src, List<string> fallback)
    {
        foreach (string key in new[] { "modelDirs", "ggufModelDirs" })
        {
            var parsed = ReadStringListField(src, key);
            if (parsed.Count > 0) return parsed;
        }
        return fallback ?? new List<string>();
    }

    private static List<string> ReadStringListField(JsonObject src, string name)
    {
        var outList = new List<string>();
        try
        {
            if (!src.TryGetPropertyValue(name, out var node) || node == null)
                return outList;
            if (node is JsonArray arr)
            {
                foreach (var item in arr)
                {
                    string? s = item?.GetValue<string>()?.Trim();
                    if (!string.IsNullOrWhiteSpace(s)) outList.Add(s);
                }
                return outList;
            }
            if (node is JsonValue jv && jv.TryGetValue<string>(out var single) && !string.IsNullOrWhiteSpace(single))
                outList.Add(single.Trim());
        }
        catch { }
        return outList;
    }

    private static OfloConfig CoerceModelDirsFromRaw(OfloConfig cfg, string raw)
    {
        var current = cfg.GgufModelDirs ?? new List<string>();
        if (current.Count > 0) return cfg with { GgufModelDirs = current };
        try
        {
            if (JsonNode.Parse(raw) is JsonObject obj)
            {
                var coerced = ReadModelDirsField(obj, current);
                return cfg with { GgufModelDirs = coerced };
            }
        }
        catch { }
        return cfg with { GgufModelDirs = current };
    }

    /// <summary>
    /// Extracts existing valid RFC1918 (non-loopback) LAN hosts from a JSON array so LanRouteGuard
    /// never clobbers an already-working LAN route when a Client is unpaired.
    /// </summary>
    private static List<string> ExtractExistingRfc1918Hosts(JsonNode? hostsNode, bool allowWiredLinkLocal = false)
    {
        var preserved = new List<string>();
        if (hostsNode is not JsonArray arr) return preserved;
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var item in arr)
        {
            string? raw = item?.GetValue<string>();
            if (string.IsNullOrWhiteSpace(raw)) continue;
            bool valid = allowWiredLinkLocal
                ? LanAddressPolicy.TryValidateClusterLanIp(raw, allowEthernetDirectLinkLocal: true, out string norm, out _)
                : LanAddressPolicy.TryValidateManualLanIp(raw, out norm, out _);
            if (valid
                && !string.Equals(norm, "127.0.0.1", StringComparison.Ordinal)
                && seen.Add(norm))
            {
                preserved.Add(norm);
            }
        }
        return preserved;
    }

    /// <summary>
    /// Projects scoped slices into existing JStack runtime configs so Node/Rust/Python executors
    /// always reflect the active Oflo model, LAN host, slots, and training settings.
    /// Enforces LanRouteGuard: when Role == Client &amp;&amp; LanHost == null, NEVER wipes existing
    /// RFC1918 hosts or deletes resolved-endpoint.json.
    /// </summary>
    public void ProjectCompatibilityFiles(OfloConfig cfg)
    {
        string userLocalAideRoot = Path.GetDirectoryName(_stateDir) ?? _stateDir;
        string repoRoot = ResolveRepoRoot();
        bool isUnpairedClient = ResolveEngineTargetMode(cfg) == EngineTargetMode.ClientUnpaired;

        // 1. Delete stale 15s endpoint cache ONLY when NOT an unpaired client (LanRouteGuard)
        if (!isUnpairedClient)
        {
            try
            {
                string resolvedCache = Path.Combine(_stateDir, "resolved-endpoint.json");
                if (File.Exists(resolvedCache)) File.Delete(resolvedCache);
            }
            catch { }
        }

        // 2. Project local-aide/config.json (LAN hosts + active model; never Tailscale)
        try
        {
            string localCfgPath = Path.Combine(userLocalAideRoot, "config.json");
            var obj = ReadJsonObjectOrNew(localCfgPath);
            if (!string.IsNullOrWhiteSpace(cfg.ActiveModel.Tag))
                obj["model"] = cfg.ActiveModel.Tag;

            if (isUnpairedClient)
            {
                // LanRouteGuard: preserve any existing RFC1918 LAN hosts untouched
                var existingRfc1918 = ExtractExistingRfc1918Hosts(obj["hosts"], AllowsWiredLinkLocal(cfg));
                if (existingRfc1918.Count > 0)
                {
                    var preservedArr = new JsonArray();
                    foreach (var h in existingRfc1918) preservedArr.Add(h);
                    preservedArr.Add("127.0.0.1");
                    obj["hosts"] = preservedArr;
                }
            }
            else
            {
                var hosts = new JsonArray();
                if (UsesRemoteServerEngine(cfg) && cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip))
                    hosts.Add(cfg.LanHost.Ip);
                hosts.Add("127.0.0.1");
                obj["hosts"] = hosts;
            }
            obj.Remove("tailscaleHost");
            WriteJsonAtomic(localCfgPath, obj);
        }
        catch { }

        // 3. Project local-aide/swarm-config.json (localAgentsFirst = resolvedCount)
        foreach (var swarmPath in new[]
        {
            Path.Combine(userLocalAideRoot, "swarm-config.json"),
            Path.Combine(repoRoot, "local-aide", "swarm-config.json")
        }.Distinct(StringComparer.OrdinalIgnoreCase))
        {
            try
            {
                if (!File.Exists(swarmPath)) continue;
                var obj = ReadJsonObjectOrNew(swarmPath);
                obj["localAgentsFirst"] = cfg.Slots.ResolvedCount;
                obj["maxLocalSlots"] = cfg.Slots.ResolvedCount;
                WriteJsonAtomic(swarmPath, obj);
            }
            catch { }
        }

        // 4. Surgical patch jstack.local.json if present in repo root
        try
        {
            string jstackLocalPath = Path.Combine(repoRoot, "jstack.local.json");
            if (File.Exists(jstackLocalPath))
            {
                var root = ReadJsonObjectOrNew(jstackLocalPath);
                if (root["localAide"] is not JsonObject la)
                {
                    la = new JsonObject();
                    root["localAide"] = la;
                }
                if (!string.IsNullOrWhiteSpace(cfg.ActiveModel.Tag))
                    la["model"] = cfg.ActiveModel.Tag;

                if (isUnpairedClient)
                {
                    // LanRouteGuard: preserve existing RFC1918 lanHosts untouched
                    var existingRfc1918 = ExtractExistingRfc1918Hosts(la["lanHosts"], AllowsWiredLinkLocal(cfg));
                    if (existingRfc1918.Count > 0)
                    {
                        var preservedArr = new JsonArray();
                        foreach (var h in existingRfc1918) preservedArr.Add(h);
                        preservedArr.Add("127.0.0.1");
                        la["lanHosts"] = preservedArr;
                    }
                }
                else
                {
                    var lanHosts = new JsonArray();
                    if (UsesRemoteServerEngine(cfg) && cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip))
                        lanHosts.Add(cfg.LanHost.Ip);
                    lanHosts.Add("127.0.0.1");
                    la["lanHosts"] = lanHosts;
                }
                la.Remove("tailscaleHost");
                WriteJsonAtomic(jstackLocalPath, root);
            }
        }
        catch { }

        // 5. Project engine-config.json only when running a local engine (never on Client or Cluster Host)
        bool repoIsGit = !string.IsNullOrWhiteSpace(repoRoot) && Directory.Exists(Path.Combine(repoRoot, ".git"));
        if (!UsesRemoteServerEngine(cfg))
        {
            string liveEngPath = Path.Combine(ResolveEngineDir(), "engine-config.json");
            string repoEngPath = Path.Combine(repoRoot, "local-aide", "engine", "engine-config.json");
            var engTargets = new List<string> { liveEngPath };
            if (!repoIsGit || !File.Exists(liveEngPath))
                engTargets.Add(repoEngPath);

            foreach (var engPath in engTargets.Distinct(StringComparer.OrdinalIgnoreCase))
            {
                try
                {
                    if (!File.Exists(engPath)) continue;
                    var obj = ReadJsonObjectOrNew(engPath);
                    if (!string.IsNullOrWhiteSpace(cfg.ActiveModel.Tag))
                    {
                        string prevTag = obj["modelTag"]?.GetValue<string>()?.Trim() ?? "";
                        string prevDigest = obj["modelDigest"]?.GetValue<string>()?.Trim() ?? "";
                        bool modelChanged =
                            (!string.IsNullOrEmpty(prevTag) && !string.Equals(prevTag, cfg.ActiveModel.Tag.Trim(), StringComparison.OrdinalIgnoreCase))
                            || (!string.IsNullOrEmpty(prevDigest) && !string.IsNullOrWhiteSpace(cfg.ActiveModel.Digest)
                                && !string.Equals(prevDigest, cfg.ActiveModel.Digest.Trim(), StringComparison.OrdinalIgnoreCase));
                        if (modelChanged)
                        {
                            foreach (string staleKey in new[]
                            {
                                "loraPath", "tensorOverrides", "strataTensorOverrides",
                                "allCpuMoe", "nCpuMoe", "nCpuFfn",
                                "moeCacheMiB", "perDeviceMoeCacheMiB", "moeCachePerDeviceMiB",
                                "moeCacheCpuShare", "moeCacheDirectIo",
                                "strataMode", "strataTier", "strataOffloadMode",
                                "loadMode", "lazyMode", "rpcEndpoints", "tensorSplit",
                                "mainGpu", "nGpuLayers", "ctxSize", "kvUnified", "cacheRamMiB"
                            })
                            {
                                obj.Remove(staleKey);
                            }
                        }
                        obj["modelTag"] = cfg.ActiveModel.Tag;
                        obj["modelFamily"] = cfg.ActiveModel.Family;
                        obj["modelParamSize"] = cfg.ActiveModel.ParamSize;
                        obj["modelQuant"] = cfg.ActiveModel.Quant;
                        obj["modelDigest"] = cfg.ActiveModel.Digest;
                        obj["mode"] = string.IsNullOrWhiteSpace(cfg.ActiveModel.EngineMode) ? "llama-server" : cfg.ActiveModel.EngineMode;
                        obj["specType"] = cfg.ActiveModel.Capabilities.SupportsDraftMtp ? "draft-mtp" : "ngram-simple";
                        if (cfg.ActiveModel.Capabilities.SupportsDraftMtp && obj["specDraftNMax"] == null)
                            obj["specDraftNMax"] = 3;
                        var existingLocalShards = cfg.ActiveModel.GgufPaths
                            .Where(p => !string.IsNullOrWhiteSpace(p) && File.Exists(p))
                            .ToList();
                        if (existingLocalShards.Count > 0)
                        {
                            var arr = new JsonArray();
                            foreach (var p in existingLocalShards) arr.Add(p);
                            obj["modelShardPaths"] = arr;
                            obj["modelPath"] = existingLocalShards[0];
                        }
                    }
                    obj["nParallel"] = cfg.Slots.ResolvedCount;
                    obj["ctxTotal"] = cfg.Slots.CtxTotalTokens;
                    obj["kvUnifiedPerSlot"] = cfg.Slots.KvPerSlotTokens;
                    obj["kvType"] = cfg.Slots.EffectiveKvCacheType;
                    obj["ollamaModelsDir"] = ResolveDefaultOllamaModelsDir(cfg);
                    obj["ollamaBlobsDir"] = Path.Combine(ResolveDefaultOllamaModelsDir(cfg), "blobs");
                    WriteJsonAtomic(engPath, obj);
                }
                catch { }
            }
        }

        // 6. Project training config.json (never dirtying a Git-tracked training-staging template when a live dir exists)
        if (cfg.Role != OfloRole.Client)
        {
            string liveTrainingDir = ResolveTrainingDir(cfg);
            string effectiveBaseTag = !string.IsNullOrWhiteSpace(cfg.Training.BaseModelTag)
                ? cfg.Training.BaseModelTag.Trim()
                : (cfg.ActiveModel.Tag ?? "").Trim();
            string effectiveBaseDigest = !string.IsNullOrWhiteSpace(cfg.Training.BaseModelDigest)
                ? cfg.Training.BaseModelDigest.Trim()
                : ((string.IsNullOrWhiteSpace(cfg.Training.BaseModelTag)
                    || string.Equals(cfg.Training.BaseModelTag.Trim(), cfg.ActiveModel.Tag?.Trim(), StringComparison.OrdinalIgnoreCase))
                    ? (cfg.ActiveModel.Digest ?? "").Trim()
                    : "");
            bool ggufMatchesBase = cfg.ActiveModel.GgufPaths.Length > 0
                && (string.IsNullOrWhiteSpace(effectiveBaseTag)
                    || string.Equals(effectiveBaseTag, cfg.ActiveModel.Tag?.Trim(), StringComparison.OrdinalIgnoreCase));

            string liveTrPath = Path.Combine(liveTrainingDir, "config.json");
            string repoTrPath = Path.Combine(repoRoot, "local-aide", "training-staging", "config.json");
            var trTargets = new List<string> { liveTrPath };
            if (!repoIsGit || !Directory.Exists(liveTrainingDir))
                trTargets.Add(repoTrPath);

            foreach (var trPath in trTargets.Distinct(StringComparer.OrdinalIgnoreCase))
            {
                try
                {
                    string? parentDir = Path.GetDirectoryName(trPath);
                    bool isLiveTrainingTarget = string.Equals(
                        trPath,
                        Path.Combine(liveTrainingDir, "config.json"),
                        StringComparison.OrdinalIgnoreCase);
                    if (!File.Exists(trPath) && !(isLiveTrainingTarget && !string.IsNullOrWhiteSpace(parentDir) && Directory.Exists(parentDir)))
                        continue;

                    var obj = ReadJsonObjectOrNew(trPath);
                    obj["training_method"] = cfg.Training.Method.ToString().ToLowerInvariant();
                    if (!string.IsNullOrWhiteSpace(effectiveBaseTag))
                    {
                        obj["base_model_tag"] = effectiveBaseTag;
                        obj["ollama_live_tag"] = effectiveBaseTag;
                    }
                    if (!string.IsNullOrWhiteSpace(effectiveBaseDigest))
                        obj["base_model_digest"] = effectiveBaseDigest;
                    if (ggufMatchesBase)
                    {
                        var ggufArr = new JsonArray();
                        foreach (var p in cfg.ActiveModel.GgufPaths)
                        {
                            if (!string.IsNullOrWhiteSpace(p)) ggufArr.Add(p);
                        }
                        obj["base_model_gguf_paths"] = ggufArr;
                    }
                    var packsArr = new JsonArray();
                    foreach (var ds in cfg.Training.Datasets)
                    {
                        var item = new JsonObject
                        {
                            ["packId"] = ds.PackId,
                            ["weight"] = ds.Weight
                        };
                        if (!string.IsNullOrWhiteSpace(ds.CustomPath)) item["customPath"] = ds.CustomPath;
                        if (!string.IsNullOrWhiteSpace(ds.CustomHfRepo)) item["customHfRepo"] = ds.CustomHfRepo;
                        if (!string.IsNullOrWhiteSpace(ds.CustomFormat)) item["customFormat"] = ds.CustomFormat;
                        packsArr.Add(item);
                    }
                    obj["dataset_packs"] = packsArr;
                    var sched = cfg.Training.EffectiveSchedule;
                    var daysArr = new JsonArray();
                    var nestedDaysArr = new JsonArray();
                    foreach (var d in TrainingScheduleEvaluator.NormalizeDaysList(sched.DaysOfWeek))
                    {
                        daysArr.Add(d);
                        nestedDaysArr.Add(d);
                    }
                    obj["schedule_enabled"] = sched.Enabled;
                    obj["window_start_local"] = sched.StartTimeLocal;
                    obj["window_end_local"] = sched.EndTimeLocal;
                    obj["window_days"] = daysArr;
                    obj["pause_on_active_query"] = sched.PauseOnActiveQuery;
                    obj["auto_dataset_packs"] = cfg.Training.AutoDatasetPacks;
                    obj["auto_pack_rationale"] = cfg.Training.AutoPackRationale ?? "";
                    obj["schedule"] = new JsonObject
                    {
                        ["enabled"] = sched.Enabled,
                        ["startTimeLocal"] = sched.StartTimeLocal,
                        ["endTimeLocal"] = sched.EndTimeLocal,
                        ["daysOfWeek"] = nestedDaysArr,
                        ["pauseOnActiveQuery"] = sched.PauseOnActiveQuery
                    };
                    var clusterCfg = cfg.Cluster ?? ClusterConfigDto.Default;
                    var clusterTrain = clusterCfg.Training ?? ClusterTrainingConfigDto.Default;
                    bool clusterTrainEnabled = (cfg.Role == OfloRole.Cluster || clusterCfg.Enabled) && clusterTrain.Enabled;
                    var ctObj = obj["clusterTraining"] as JsonObject ?? new JsonObject();
                    ctObj["enabled"] = clusterTrainEnabled;
                    ctObj["contributeHostHardware"] = clusterCfg.ContributeHostHardware;
                    ctObj["networkLinkMode"] = clusterCfg.NetworkLinkMode switch
                    {
                        ClusterNetworkLinkMode.Ethernet => "ethernet",
                        ClusterNetworkLinkMode.Wifi => "wifi",
                        _ => "lan"
                    };
                    ctObj["syncStrategy"] = clusterTrain.SyncStrategy == ClusterTrainSyncStrategy.SyncDdpGloo ? "syncDdpGloo" : "diLoCo";
                    ctObj["parallelismMode"] = clusterTrain.ParallelismMode.ToCliArg();
                    ctObj["requireCluster"] = clusterTrain.RequireCluster;
                    ctObj["freshSession"] = clusterTrain.FreshSession;
                    ctObj["containerEngine"] = clusterTrain.ContainerEngine;
                    ctObj["trainerBackend"] = clusterTrain.TrainerBackend;
                    if (clusterTrain.AllowDegradedSolo.HasValue)
                        ctObj["allowDegradedSolo"] = clusterTrain.AllowDegradedSolo.Value;
                    ctObj["syncEverySteps"] = clusterTrain.SyncEverySteps;
                    ctObj["outerLr"] = clusterTrain.OuterLr;
                    ctObj["outerMomentum"] = clusterTrain.OuterMomentum;
                    ctObj["includeContributingHost"] = clusterTrain.IncludeContributingHost;
                    ctObj["continuous"] = clusterTrain.Continuous;
                    ctObj["stepsPerRound"] = clusterTrain.StepsPerRound;
                    if (clusterTrain.MaxRounds.HasValue)
                        ctObj["maxRounds"] = clusterTrain.MaxRounds.Value;
                    else
                        ctObj.Remove("maxRounds");
                    ctObj["maxConsecutiveRestarts"] = clusterTrain.MaxConsecutiveRestarts;
                    ctObj["restartBackoffBaseMs"] = clusterTrain.RestartBackoffBaseMs;
                    ctObj["restartBackoffMaxMs"] = clusterTrain.RestartBackoffMaxMs;
                    ctObj["rollbackEvalTolerance"] = clusterTrain.RollbackEvalTolerance;
                    obj["clusterTraining"] = ctObj;
                    WriteJsonAtomic(trPath, obj);
                }
                catch { }
            }
        }
    }

    private static JsonObject ReadJsonObjectOrNew(string path)
    {
        try
        {
            if (File.Exists(path))
            {
                string raw = File.ReadAllText(path).TrimStart('\uFEFF');
                if (JsonNode.Parse(raw) is JsonObject parsed) return parsed;
            }
        }
        catch { }
        return new JsonObject();
    }

    private static void WriteJsonAtomic(string path, JsonNode node)
    {
        byte[] bytes = Utf8NoBom.GetBytes(node.ToJsonString(IndentedJsonOpts) + "\n");
        WriteAtomicBytes(path, bytes);
    }
}
