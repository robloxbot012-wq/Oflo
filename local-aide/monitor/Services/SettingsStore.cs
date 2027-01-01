using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Threading;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

public enum CloudApiKeyProvider
{
    Anthropic,
    OpenAi,
    Gemini,
    Xai,
    OpenRouter,
    DeepSeek
}

public sealed class ApiSecrets
{
    public string AnthropicApiKey { get; set; } = "";
    public string OpenAiApiKey { get; set; } = "";
    public string GeminiApiKey { get; set; } = "";
    public string XaiApiKey { get; set; } = "";
    public string OpenRouterApiKey { get; set; } = "";
    public string DeepSeekApiKey { get; set; } = "";

    public string GitHubAccessToken { get; set; } = "";
    public string GitHubAuthMode { get; set; } = "";
    public string GitHubLogin { get; set; } = "";

    public string GetProviderKey(CloudApiKeyProvider provider) => provider switch
    {
        CloudApiKeyProvider.Anthropic => AnthropicApiKey,
        CloudApiKeyProvider.OpenAi => OpenAiApiKey,
        CloudApiKeyProvider.Gemini => GeminiApiKey,
        CloudApiKeyProvider.Xai => XaiApiKey,
        CloudApiKeyProvider.OpenRouter => OpenRouterApiKey,
        CloudApiKeyProvider.DeepSeek => DeepSeekApiKey,
        _ => ""
    };

    public void SetProviderKey(CloudApiKeyProvider provider, string? value)
    {
        string clean = (value ?? "").Trim();
        switch (provider)
        {
            case CloudApiKeyProvider.Anthropic: AnthropicApiKey = clean; break;
            case CloudApiKeyProvider.OpenAi: OpenAiApiKey = clean; break;
            case CloudApiKeyProvider.Gemini: GeminiApiKey = clean; break;
            case CloudApiKeyProvider.Xai: XaiApiKey = clean; break;
            case CloudApiKeyProvider.OpenRouter: OpenRouterApiKey = clean; break;
            case CloudApiKeyProvider.DeepSeek: DeepSeekApiKey = clean; break;
        }
    }
}

public sealed class SettingsStore
{
    private static readonly JsonSerializerOptions JsonOpts = new() { WriteIndented = true, PropertyNameCaseInsensitive = true };
    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);
    private readonly object _gate = new();
    private readonly string _stateDir;
    private readonly string _settingsPath;
    private readonly string _secretsPath;
    private DateTime _cachedSettingsMtimeUtc;
    private long _cachedSettingsLen = -1;
    private AppSettings? _cachedSettings;
    private DateTime _cachedSecretsMtimeUtc;
    private long _cachedSecretsLen = -1;
    private ApiSecrets? _cachedSecrets;

    public SettingsStore(string stateDir)
    {
        _stateDir = stateDir;
        _settingsPath = Path.Combine(stateDir, "monitor-settings.json");
        _secretsPath = Path.Combine(stateDir, "monitor-secrets.bin");
    }

    public string StateDir => _stateDir;

    private static string ReadTextSharedWithRetry(string path)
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
                Thread.Sleep(25 * (attempt + 1));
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

    private void WriteAtomicBytes(string targetPath, byte[] bytes)
    {
        Directory.CreateDirectory(_stateDir);
        string tmp = $"{targetPath}.{Guid.NewGuid():N}.tmp";
        try
        {
            using (var fs = new FileStream(tmp, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            {
                fs.Write(bytes, 0, bytes.Length);
                fs.Flush(flushToDisk: true);
            }
            Exception? lastMoveError = null;
            for (int attempt = 0; attempt < 4; attempt++)
            {
                try
                {
                    File.Move(tmp, targetPath, overwrite: true);
                    return;
                }
                catch (IOException ex) when (attempt < 3)
                {
                    lastMoveError = ex;
                    Thread.Sleep(25 * (attempt + 1));
                }
                catch (UnauthorizedAccessException ex) when (attempt < 3)
                {
                    lastMoveError = ex;
                    Thread.Sleep(25 * (attempt + 1));
                }
            }
            throw new IOException($"Failed to atomically replace '{targetPath}'.", lastMoveError);
        }
        finally
        {
            try { if (File.Exists(tmp)) File.Delete(tmp); } catch { }
        }
    }

    private static void QuarantineCorruptFile(string path, string reason)
    {
        try
        {
            Trace.WriteLine($"[SettingsStore] Quarantining corrupt file '{path}': {reason}");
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

    private static ApiSecrets CloneSecrets(ApiSecrets src) => new()
    {
        AnthropicApiKey = src.AnthropicApiKey,
        OpenAiApiKey = src.OpenAiApiKey,
        GeminiApiKey = src.GeminiApiKey,
        XaiApiKey = src.XaiApiKey,
        OpenRouterApiKey = src.OpenRouterApiKey,
        DeepSeekApiKey = src.DeepSeekApiKey,
        GitHubAccessToken = src.GitHubAccessToken,
        GitHubAuthMode = src.GitHubAuthMode,
        GitHubLogin = src.GitHubLogin
    };

    private bool TryRecoverSettingsFromBackupLocked(string reason, bool quarantinePrimary, bool restorePrimary, out AppSettings recoveredSettings)
    {
        recoveredSettings = AppSettings.Default;
        if (quarantinePrimary && File.Exists(_settingsPath))
        {
            QuarantineCorruptFile(_settingsPath, reason);
        }

        string bakPath = _settingsPath + ".bak";
        if (!File.Exists(bakPath))
        {
            Trace.WriteLine($"[SettingsStore] Primary settings invalid ({reason}) and no backup found at '{bakPath}'.");
            return false;
        }

        try
        {
            string bakRaw = ReadTextSharedWithRetry(bakPath).TrimStart('\uFEFF');
            if (string.IsNullOrWhiteSpace(bakRaw))
            {
                Trace.WriteLine($"[SettingsStore] Backup settings '{bakPath}' is empty; cannot recover ({reason}).");
                return false;
            }

            var loaded = JsonSerializer.Deserialize<AppSettings>(bakRaw, JsonOpts);
            if (loaded == null)
            {
                Trace.WriteLine($"[SettingsStore] Backup settings '{bakPath}' deserialized to null; cannot recover ({reason}).");
                return false;
            }

            loaded = loaded.Sanitize();
            if (restorePrimary)
            {
                byte[] restoredBytes = Utf8NoBom.GetBytes(JsonSerializer.Serialize(loaded, JsonOpts));
                WriteAtomicBytes(_settingsPath, restoredBytes);
                try
                {
                    var fi = new FileInfo(_settingsPath);
                    _cachedSettings = loaded;
                    _cachedSettingsLen = fi.Length;
                    _cachedSettingsMtimeUtc = fi.LastWriteTimeUtc;
                }
                catch
                {
                    _cachedSettings = loaded;
                    _cachedSettingsLen = -1;
                    _cachedSettingsMtimeUtc = DateTime.MinValue;
                }
            }

            Trace.WriteLine($"[SettingsStore] Recovered settings from '{bakPath}' ({reason}).");
            recoveredSettings = loaded.Sanitize();
            return true;
        }
        catch (Exception ex)
        {
            Trace.WriteLine($"[SettingsStore] Backup settings recovery failed ({reason}): {ex.Message}");
            return false;
        }
    }

    private bool TryRecoverSecretsFromBackupLocked(string reason, bool quarantinePrimary, bool restorePrimary, out ApiSecrets recoveredSecrets)
    {
        recoveredSecrets = new ApiSecrets();
        if (quarantinePrimary && File.Exists(_secretsPath))
        {
            QuarantineCorruptFile(_secretsPath, reason);
        }

        string bakPath = _secretsPath + ".bak";
        if (!File.Exists(bakPath))
        {
            Trace.WriteLine($"[SettingsStore] Primary secrets invalid ({reason}) and no backup found at '{bakPath}'.");
            return false;
        }

        try
        {
            byte[] encrypted = ReadBytesSharedWithRetry(bakPath);
            if (encrypted.Length == 0)
            {
                Trace.WriteLine($"[SettingsStore] Backup secrets '{bakPath}' is 0 bytes; cannot recover ({reason}).");
                return false;
            }

            byte[] plain = ProtectedData.Unprotect(encrypted, null, DataProtectionScope.CurrentUser);
            string json = Encoding.UTF8.GetString(plain).TrimStart('\uFEFF');
            if (string.IsNullOrWhiteSpace(json))
            {
                Trace.WriteLine($"[SettingsStore] Backup secrets '{bakPath}' decoded to empty JSON; cannot recover ({reason}).");
                return false;
            }

            var decoded = JsonSerializer.Deserialize<ApiSecrets>(json, JsonOpts);
            if (decoded == null)
            {
                Trace.WriteLine($"[SettingsStore] Backup secrets '{bakPath}' deserialized to null; cannot recover ({reason}).");
                return false;
            }

            if (restorePrimary)
            {
                WriteAtomicBytes(_secretsPath, encrypted);
                try
                {
                    var fi = new FileInfo(_secretsPath);
                    _cachedSecrets = decoded;
                    _cachedSecretsLen = fi.Length;
                    _cachedSecretsMtimeUtc = fi.LastWriteTimeUtc;
                }
                catch
                {
                    _cachedSecrets = decoded;
                    _cachedSecretsLen = -1;
                    _cachedSecretsMtimeUtc = DateTime.MinValue;
                }
            }

            Trace.WriteLine($"[SettingsStore] Recovered secrets from '{bakPath}' ({reason}).");
            recoveredSecrets = CloneSecrets(decoded);
            return true;
        }
        catch (Exception ex)
        {
            Trace.WriteLine($"[SettingsStore] Backup secrets recovery failed ({reason}): {ex.Message}");
            return false;
        }
    }

    public AppSettings LoadSettings()
    {
        lock (_gate)
        {
            if (!File.Exists(_settingsPath))
            {
                if (File.Exists(_settingsPath + ".bak")
                    && TryRecoverSettingsFromBackupLocked("primary missing", quarantinePrimary: false, restorePrimary: true, out var recoveredMissing))
                {
                    return recoveredMissing;
                }
                _cachedSettings = null;
                _cachedSettingsLen = -1;
                _cachedSettingsMtimeUtc = DateTime.MinValue;
                return AppSettings.Default;
            }

            try
            {
                var fi = new FileInfo(_settingsPath);
                if (_cachedSettings != null
                    && fi.Length == _cachedSettingsLen
                    && fi.LastWriteTimeUtc == _cachedSettingsMtimeUtc)
                {
                    return _cachedSettings;
                }

                if (fi.Length == 0)
                {
                    if (TryRecoverSettingsFromBackupLocked("primary is 0 bytes", quarantinePrimary: true, restorePrimary: true, out var recoveredEmpty))
                        return recoveredEmpty;
                    return _cachedSettings ?? AppSettings.Default;
                }

                string raw = ReadTextSharedWithRetry(_settingsPath).TrimStart('\uFEFF');
                if (string.IsNullOrWhiteSpace(raw))
                {
                    if (TryRecoverSettingsFromBackupLocked("primary is empty/whitespace", quarantinePrimary: true, restorePrimary: true, out var recoveredWs))
                        return recoveredWs;
                    return _cachedSettings ?? AppSettings.Default;
                }

                var loaded = JsonSerializer.Deserialize<AppSettings>(raw, JsonOpts);
                if (loaded == null)
                {
                    if (TryRecoverSettingsFromBackupLocked("primary deserialized to null", quarantinePrimary: true, restorePrimary: true, out var recoveredNull))
                        return recoveredNull;
                    return _cachedSettings ?? AppSettings.Default;
                }

                loaded = loaded.Sanitize();
                _cachedSettings = loaded;
                _cachedSettingsLen = fi.Length;
                _cachedSettingsMtimeUtc = fi.LastWriteTimeUtc;
                return loaded;
            }
            catch (JsonException ex)
            {
                if (TryRecoverSettingsFromBackupLocked($"JsonException: {ex.Message}", quarantinePrimary: true, restorePrimary: true, out var recovered))
                    return recovered;
                return _cachedSettings ?? AppSettings.Default;
            }
            catch (NotSupportedException ex)
            {
                if (TryRecoverSettingsFromBackupLocked($"NotSupportedException: {ex.Message}", quarantinePrimary: true, restorePrimary: true, out var recovered))
                    return recovered;
                return _cachedSettings ?? AppSettings.Default;
            }
            catch (IOException ex)
            {
                Trace.WriteLine($"[SettingsStore] Transient I/O error reading '{_settingsPath}': {ex.Message}");
                if (_cachedSettings != null)
                    return _cachedSettings;
                if (File.Exists(_settingsPath + ".bak")
                    && TryRecoverSettingsFromBackupLocked($"IOException without cache: {ex.Message}", quarantinePrimary: false, restorePrimary: false, out var recovered))
                {
                    return recovered;
                }
                return AppSettings.Default;
            }
            catch (Exception ex)
            {
                Trace.WriteLine($"[SettingsStore] Unexpected error reading '{_settingsPath}': {ex.Message}");
                return _cachedSettings ?? AppSettings.Default;
            }
        }
    }

    public void SaveSettings(AppSettings settings)
    {
        lock (_gate)
        {
            settings = (settings ?? AppSettings.Default).Sanitize();
            byte[] bytes = Utf8NoBom.GetBytes(JsonSerializer.Serialize(settings, JsonOpts));
            WriteAtomicBytes(_settingsPath, bytes);
            try
            {
                WriteAtomicBytes(_settingsPath + ".bak", bytes);
            }
            catch (Exception ex)
            {
                Trace.WriteLine($"[SettingsStore] Failed to update settings backup '{_settingsPath}.bak': {ex.Message}");
            }

            try
            {
                var fi = new FileInfo(_settingsPath);
                _cachedSettings = settings;
                _cachedSettingsLen = fi.Length;
                _cachedSettingsMtimeUtc = fi.LastWriteTimeUtc;
            }
            catch
            {
                _cachedSettings = settings;
                _cachedSettingsLen = -1;
                _cachedSettingsMtimeUtc = DateTime.MinValue;
            }
        }
    }

    public ApiSecrets LoadSecrets()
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
                _cachedSecretsLen = -1;
                _cachedSecretsMtimeUtc = DateTime.MinValue;
                return new ApiSecrets();
            }

            try
            {
                var fi = new FileInfo(_secretsPath);
                if (_cachedSecrets != null
                    && fi.Length == _cachedSecretsLen
                    && fi.LastWriteTimeUtc == _cachedSecretsMtimeUtc)
                {
                    return CloneSecrets(_cachedSecrets);
                }

                if (fi.Length == 0)
                {
                    if (TryRecoverSecretsFromBackupLocked("primary is 0 bytes", quarantinePrimary: true, restorePrimary: true, out var recoveredEmpty))
                        return recoveredEmpty;
                    return _cachedSecrets != null ? CloneSecrets(_cachedSecrets) : new ApiSecrets();
                }

                byte[] encrypted = ReadBytesSharedWithRetry(_secretsPath);
                if (encrypted.Length == 0)
                {
                    if (TryRecoverSecretsFromBackupLocked("primary read 0 bytes", quarantinePrimary: true, restorePrimary: true, out var recoveredEmpty))
                        return recoveredEmpty;
                    return _cachedSecrets != null ? CloneSecrets(_cachedSecrets) : new ApiSecrets();
                }

                byte[] plain = ProtectedData.Unprotect(encrypted, null, DataProtectionScope.CurrentUser);
                string json = Encoding.UTF8.GetString(plain).TrimStart('\uFEFF');
                if (string.IsNullOrWhiteSpace(json))
                {
                    if (TryRecoverSecretsFromBackupLocked("primary decoded to empty JSON", quarantinePrimary: true, restorePrimary: true, out var recoveredWs))
                        return recoveredWs;
                    return _cachedSecrets != null ? CloneSecrets(_cachedSecrets) : new ApiSecrets();
                }

                var decoded = JsonSerializer.Deserialize<ApiSecrets>(json, JsonOpts);
                if (decoded == null)
                {
                    if (TryRecoverSecretsFromBackupLocked("primary deserialized to null", quarantinePrimary: true, restorePrimary: true, out var recoveredNull))
                        return recoveredNull;
                    return _cachedSecrets != null ? CloneSecrets(_cachedSecrets) : new ApiSecrets();
                }

                _cachedSecrets = decoded;
                _cachedSecretsLen = fi.Length;
                _cachedSecretsMtimeUtc = fi.LastWriteTimeUtc;
                return CloneSecrets(decoded);
            }
            catch (CryptographicException ex)
            {
                if (TryRecoverSecretsFromBackupLocked($"CryptographicException: {ex.Message}", quarantinePrimary: true, restorePrimary: true, out var recovered))
                    return recovered;
                return _cachedSecrets != null ? CloneSecrets(_cachedSecrets) : new ApiSecrets();
            }
            catch (JsonException ex)
            {
                if (TryRecoverSecretsFromBackupLocked($"JsonException: {ex.Message}", quarantinePrimary: true, restorePrimary: true, out var recovered))
                    return recovered;
                return _cachedSecrets != null ? CloneSecrets(_cachedSecrets) : new ApiSecrets();
            }
            catch (NotSupportedException ex)
            {
                if (TryRecoverSecretsFromBackupLocked($"NotSupportedException: {ex.Message}", quarantinePrimary: true, restorePrimary: true, out var recovered))
                    return recovered;
                return _cachedSecrets != null ? CloneSecrets(_cachedSecrets) : new ApiSecrets();
            }
            catch (IOException ex)
            {
                Trace.WriteLine($"[SettingsStore] Transient I/O error reading '{_secretsPath}': {ex.Message}");
                if (_cachedSecrets != null)
                    return CloneSecrets(_cachedSecrets);
                if (File.Exists(_secretsPath + ".bak")
                    && TryRecoverSecretsFromBackupLocked($"IOException without cache: {ex.Message}", quarantinePrimary: false, restorePrimary: false, out var recovered))
                {
                    return recovered;
                }
                return new ApiSecrets();
            }
            catch (Exception ex)
            {
                Trace.WriteLine($"[SettingsStore] Unexpected error reading '{_secretsPath}': {ex.Message}");
                return _cachedSecrets != null ? CloneSecrets(_cachedSecrets) : new ApiSecrets();
            }
        }
    }

    public void SaveSecrets(ApiSecrets secrets)
    {
        lock (_gate)
        {
            byte[] plain = Utf8NoBom.GetBytes(JsonSerializer.Serialize(secrets, JsonOpts));
            byte[] encrypted = ProtectedData.Protect(plain, null, DataProtectionScope.CurrentUser);
            WriteAtomicBytes(_secretsPath, encrypted);
            try
            {
                WriteAtomicBytes(_secretsPath + ".bak", encrypted);
            }
            catch (Exception ex)
            {
                Trace.WriteLine($"[SettingsStore] Failed to update secrets backup '{_secretsPath}.bak': {ex.Message}");
            }

            var cachedCopy = CloneSecrets(secrets);
            try
            {
                var fi = new FileInfo(_secretsPath);
                _cachedSecrets = cachedCopy;
                _cachedSecretsLen = fi.Length;
                _cachedSecretsMtimeUtc = fi.LastWriteTimeUtc;
            }
            catch
            {
                _cachedSecrets = cachedCopy;
                _cachedSecretsLen = -1;
                _cachedSecretsMtimeUtc = DateTime.MinValue;
            }
        }
    }

    public void SetProviderApiKey(CloudApiKeyProvider provider, string apiKey)
    {
        lock (_gate)
        {
            var secrets = LoadSecrets();
            secrets.SetProviderKey(provider, apiKey);
            SaveSecrets(secrets);
        }
    }

    public void ClearProviderApiKey(CloudApiKeyProvider provider)
    {
        lock (_gate)
        {
            var secrets = LoadSecrets();
            secrets.SetProviderKey(provider, "");
            SaveSecrets(secrets);
        }
    }

    public bool HasProviderApiKey(CloudApiKeyProvider provider)
        => !string.IsNullOrWhiteSpace(LoadSecrets().GetProviderKey(provider));

    public string GetMaskedProviderKey(CloudApiKeyProvider provider)
    {
        string raw = LoadSecrets().GetProviderKey(provider);
        if (string.IsNullOrWhiteSpace(raw)) return "";
        if (raw.Length <= 8) return new string('*', raw.Length);
        return $"{raw[..4]}...{raw[^4..]}";
    }

    public Dictionary<CloudApiKeyProvider, bool> GetConfiguredProviderStatus()
    {
        var secrets = LoadSecrets();
        var map = new Dictionary<CloudApiKeyProvider, bool>();
        foreach (CloudApiKeyProvider p in Enum.GetValues(typeof(CloudApiKeyProvider)))
            map[p] = !string.IsNullOrWhiteSpace(secrets.GetProviderKey(p));
        return map;
    }

    public void SaveGitHubAuth(string accessToken, GitHubAuthMode mode, string login)
    {
        lock (_gate)
        {
            var secrets = LoadSecrets();
            secrets.GitHubAccessToken = (accessToken ?? "").Trim();
            secrets.GitHubAuthMode = mode.ToString();
            secrets.GitHubLogin = (login ?? "").Trim();
            SaveSecrets(secrets);
        }
    }

    public void ClearGitHubAuth()
    {
        lock (_gate)
        {
            var secrets = LoadSecrets();
            secrets.GitHubAccessToken = "";
            secrets.GitHubAuthMode = "";
            secrets.GitHubLogin = "";
            SaveSecrets(secrets);
        }
    }
}
