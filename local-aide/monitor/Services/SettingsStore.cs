using System;
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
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

    public AppSettings LoadSettings()
    {
        lock (_gate)
        {
            try
            {
                if (!File.Exists(_settingsPath))
                {
                    _cachedSettings = null;
                    _cachedSettingsLen = -1;
                    return AppSettings.Default;
                }
                var fi = new FileInfo(_settingsPath);
                if (_cachedSettings != null
                    && fi.Length == _cachedSettingsLen
                    && fi.LastWriteTimeUtc == _cachedSettingsMtimeUtc)
                {
                    return _cachedSettings;
                }
                var loaded = JsonSerializer.Deserialize<AppSettings>(File.ReadAllText(_settingsPath), JsonOpts) ?? AppSettings.Default;
                _cachedSettings = loaded;
                _cachedSettingsLen = fi.Length;
                _cachedSettingsMtimeUtc = fi.LastWriteTimeUtc;
                return loaded;
            }
            catch
            {
                return AppSettings.Default;
            }
        }
    }

    public void SaveSettings(AppSettings settings)
    {
        lock (_gate)
        {
            Directory.CreateDirectory(_stateDir);
            string tmp = $"{_settingsPath}.{Guid.NewGuid():N}.tmp";
            try
            {
                File.WriteAllText(tmp, JsonSerializer.Serialize(settings, JsonOpts), new UTF8Encoding(false));
                for (int attempt = 0; attempt < 4; attempt++)
                {
                    try
                    {
                        File.Move(tmp, _settingsPath, overwrite: true);
                        var fi = new FileInfo(_settingsPath);
                        _cachedSettings = settings;
                        _cachedSettingsLen = fi.Length;
                        _cachedSettingsMtimeUtc = fi.LastWriteTimeUtc;
                        return;
                    }
                    catch (IOException) when (attempt < 3)
                    {
                        System.Threading.Thread.Sleep(25 * (attempt + 1));
                    }
                }
            }
            finally
            {
                try { if (File.Exists(tmp)) File.Delete(tmp); } catch { }
            }
        }
    }

    public ApiSecrets LoadSecrets()
    {
        lock (_gate)
        {
            try
            {
                if (!File.Exists(_secretsPath))
                {
                    _cachedSecrets = null;
                    _cachedSecretsLen = -1;
                    return new ApiSecrets();
                }
                var fi = new FileInfo(_secretsPath);
                if (_cachedSecrets != null
                    && fi.Length == _cachedSecretsLen
                    && fi.LastWriteTimeUtc == _cachedSecretsMtimeUtc)
                {
                    return _cachedSecrets;
                }
                byte[] encrypted = File.ReadAllBytes(_secretsPath);
                byte[] plain = ProtectedData.Unprotect(encrypted, null, DataProtectionScope.CurrentUser);
                var decoded = JsonSerializer.Deserialize<ApiSecrets>(Encoding.UTF8.GetString(plain), JsonOpts) ?? new ApiSecrets();
                _cachedSecrets = decoded;
                _cachedSecretsLen = fi.Length;
                _cachedSecretsMtimeUtc = fi.LastWriteTimeUtc;
                return decoded;
            }
            catch
            {
                return new ApiSecrets();
            }
        }
    }

    public void SaveSecrets(ApiSecrets secrets)
    {
        lock (_gate)
        {
            _cachedSecrets = null;
            _cachedSecretsLen = -1;
            Directory.CreateDirectory(_stateDir);
            byte[] plain = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(secrets, JsonOpts));
            byte[] encrypted = ProtectedData.Protect(plain, null, DataProtectionScope.CurrentUser);
            string tmp = _secretsPath + ".tmp";
            File.WriteAllBytes(tmp, encrypted);
            File.Move(tmp, _secretsPath, overwrite: true);
        }
    }

    public void SetProviderApiKey(CloudApiKeyProvider provider, string apiKey)
    {
        var secrets = LoadSecrets();
        secrets.SetProviderKey(provider, apiKey);
        SaveSecrets(secrets);
    }

    public void ClearProviderApiKey(CloudApiKeyProvider provider)
    {
        var secrets = LoadSecrets();
        secrets.SetProviderKey(provider, "");
        SaveSecrets(secrets);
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
        var secrets = LoadSecrets();
        secrets.GitHubAccessToken = (accessToken ?? "").Trim();
        secrets.GitHubAuthMode = mode.ToString();
        secrets.GitHubLogin = (login ?? "").Trim();
        SaveSecrets(secrets);
    }

    public void ClearGitHubAuth()
    {
        var secrets = LoadSecrets();
        secrets.GitHubAccessToken = "";
        secrets.GitHubAuthMode = "";
        secrets.GitHubLogin = "";
        SaveSecrets(secrets);
    }
}
