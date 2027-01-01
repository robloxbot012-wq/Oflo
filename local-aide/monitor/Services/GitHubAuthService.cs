using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

public sealed record DeviceFlowStartResult(
    bool Ok,
    string DeviceCode,
    string UserCode,
    string VerificationUri,
    int ExpiresInSeconds,
    int IntervalSeconds,
    string Error = ""
);

public enum DeviceFlowPollStatus
{
    Pending,
    SlowDown,
    Authorized,
    Expired,
    Denied,
    Error
}

public sealed record DeviceFlowPollResult(
    DeviceFlowPollStatus Status,
    string Login = "",
    string Error = ""
);

/// <summary>
/// Multi-mode GitHub authentication service:
/// 1. Personal Access Token (DPAPI encrypted, works with ZERO gh.exe installed!)
/// 2. 1-click <c>gh auth login --web</c>
/// 3. Env-configurable RFC 8628 OAuth Device Flow when <c>OFLO_GITHUB_CLIENT_ID</c> is configured
/// 4. Clean <see cref="SignOutAsync"/> clearing DPAPI credentials.
/// </summary>
public sealed class GitHubAuthService : IDisposable
{
    private readonly SettingsStore _settingsStore;
    private readonly HttpClient _http;
    private readonly bool _ownsHttp;
    private readonly string _oauthBaseUrl;
    private readonly string _apiBaseUrl;
    private readonly string? _clientIdOverride;

    public Func<string, string[], CancellationToken, Task<(int ExitCode, string Stdout, string Stderr)>>? ProcessRunnerOverride { get; set; }

    public GitHubAuthService(
        SettingsStore settingsStore,
        HttpClient? httpClient = null,
        string? oauthBaseUrl = null,
        string? apiBaseUrl = null,
        string? clientIdOverride = null)
    {
        _settingsStore = settingsStore ?? throw new ArgumentNullException(nameof(settingsStore));
        if (httpClient != null)
        {
            _http = httpClient;
            _ownsHttp = false;
        }
        else
        {
            _http = new HttpClient { Timeout = TimeSpan.FromSeconds(15) };
            _ownsHttp = true;
        }
        _oauthBaseUrl = string.IsNullOrWhiteSpace(oauthBaseUrl) ? "https://github.com" : oauthBaseUrl.TrimEnd('/');
        _apiBaseUrl = string.IsNullOrWhiteSpace(apiBaseUrl) ? "https://api.github.com" : apiBaseUrl.TrimEnd('/');
        _clientIdOverride = clientIdOverride;
    }

    public string ApiBaseUrl => _apiBaseUrl;

    /// <summary>
    /// Allows only HTTPS GitHub device-login URLs (or the configured OAuth origin used in tests).
    /// Rejects javascript:, file:, custom protocols, and unexpected hosts before the UI opens a browser.
    /// </summary>
    public static bool IsAllowedDeviceVerificationUri(string? uri, string? oauthBaseUrl = null)
    {
        if (string.IsNullOrWhiteSpace(uri)) return false;
        if (!Uri.TryCreate(uri.Trim(), UriKind.Absolute, out Uri? parsed)) return false;
        if (!string.Equals(parsed.Scheme, Uri.UriSchemeHttps, StringComparison.OrdinalIgnoreCase))
            return false;
        if (!string.IsNullOrEmpty(parsed.UserInfo)) return false;

        string host = parsed.Host;
        if (host.Equals("github.com", StringComparison.OrdinalIgnoreCase)
            || host.Equals("www.github.com", StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        if (!string.IsNullOrWhiteSpace(oauthBaseUrl)
            && Uri.TryCreate(oauthBaseUrl.Trim(), UriKind.Absolute, out Uri? oauth)
            && string.Equals(oauth.Scheme, Uri.UriSchemeHttps, StringComparison.OrdinalIgnoreCase)
            && host.Equals(oauth.Host, StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        return false;
    }

    public string? ResolveOAuthClientId()
    {
        if (!string.IsNullOrWhiteSpace(_clientIdOverride))
            return _clientIdOverride.Trim();
        string? env = Environment.GetEnvironmentVariable("OFLO_GITHUB_CLIENT_ID");
        return string.IsNullOrWhiteSpace(env) ? null : env.Trim();
    }

    public bool IsGhCliAvailable()
    {
        try
        {
            if (ProcessRunnerOverride != null)
            {
                var r = ProcessRunnerOverride("gh", new[] { "--version" }, CancellationToken.None).GetAwaiter().GetResult();
                return r.ExitCode == 0;
            }
            var psi = new ProcessStartInfo
            {
                FileName = "gh",
                Arguments = "--version",
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            };
            using var p = Process.Start(psi);
            if (p == null) return false;
            p.WaitForExit(2000);
            return p.ExitCode == 0;
        }
        catch
        {
            return false;
        }
    }

    public string? ReadGhCliToken()
    {
        try
        {
            if (ProcessRunnerOverride != null)
            {
                var r = ProcessRunnerOverride("gh", new[] { "auth", "token" }, CancellationToken.None).GetAwaiter().GetResult();
                return r.ExitCode == 0 && !string.IsNullOrWhiteSpace(r.Stdout) ? r.Stdout.Trim() : null;
            }
            var psi = new ProcessStartInfo
            {
                FileName = "gh",
                Arguments = "auth token",
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            };
            using var p = Process.Start(psi);
            if (p == null) return null;
            string stdout = p.StandardOutput.ReadToEnd();
            p.WaitForExit(3000);
            if (p.ExitCode != 0) return null;
            string tok = stdout.Trim();
            return string.IsNullOrEmpty(tok) ? null : tok;
        }
        catch
        {
            return null;
        }
    }

    /// <summary>
    /// Resolves active Bearer token: DPAPI stored token first, then <c>gh auth token</c> fallback.
    /// </summary>
    public (string Token, GitHubAuthMode Mode)? ResolveAccessToken()
    {
        var secrets = _settingsStore.LoadSecrets();
        if (!string.IsNullOrWhiteSpace(secrets.GitHubAccessToken))
        {
            if (!Enum.TryParse<GitHubAuthMode>(secrets.GitHubAuthMode, ignoreCase: true, out var mode)
                || mode == GitHubAuthMode.None)
            {
                mode = GitHubAuthMode.PersonalAccessToken;
            }
            return (secrets.GitHubAccessToken.Trim(), mode);
        }

        string? ghToken = ReadGhCliToken();
        if (!string.IsNullOrWhiteSpace(ghToken))
            return (ghToken, GitHubAuthMode.GhCli);

        return null;
    }

    public GitHubAuthState GetAuthState()
    {
        var secrets = _settingsStore.LoadSecrets();
        bool ghAvail = IsGhCliAvailable();
        bool deviceFlow = !string.IsNullOrWhiteSpace(ResolveOAuthClientId());

        if (!string.IsNullOrWhiteSpace(secrets.GitHubAccessToken))
        {
            if (!Enum.TryParse<GitHubAuthMode>(secrets.GitHubAuthMode, ignoreCase: true, out var mode)
                || mode == GitHubAuthMode.None)
                mode = GitHubAuthMode.PersonalAccessToken;
            return new GitHubAuthState(true, mode, secrets.GitHubLogin ?? "", ghAvail, deviceFlow, $"Signed in via {mode}");
        }

        if (ghAvail && !string.IsNullOrWhiteSpace(ReadGhCliToken()))
        {
            return new GitHubAuthState(true, GitHubAuthMode.GhCli, secrets.GitHubLogin ?? "", ghAvail, deviceFlow, "Authenticated via GitHub CLI (gh)");
        }

        return new GitHubAuthState(false, GitHubAuthMode.None, "", ghAvail, deviceFlow, "Not signed in to GitHub");
    }

    /// <summary>
    /// Validates a GitHub Personal Access Token directly over HTTPS (<c>GET /user</c>) and stores
    /// it encrypted in DPAPI. Requires zero <c>gh.exe</c> installation.
    /// </summary>
    public async Task<(bool Ok, string Login, string Message)> SignInWithPatAsync(string rawToken, CancellationToken ct = default)
    {
        string token = (rawToken ?? "").Trim();
        if (string.IsNullOrWhiteSpace(token))
            return (false, "", "GitHub Personal Access Token cannot be empty.");

        var (ok, login, err) = await VerifyTokenAsync(token, ct);
        if (!ok)
            return (false, "", err);

        _settingsStore.SaveGitHubAuth(token, GitHubAuthMode.PersonalAccessToken, login);
        return (true, login, $"Signed in as @{login} (DPAPI encrypted PAT).");
    }

    /// <summary>
    /// 1-click GitHub CLI web login (<c>gh auth login --web --hostname github.com</c>).
    /// </summary>
    public async Task<(bool Ok, string Login, string Message)> StartGhCliWebLoginAsync(CancellationToken ct = default)
    {
        if (!IsGhCliAvailable())
            return (false, "", "GitHub CLI (gh) is not installed. Use a Personal Access Token or install gh.");

        var args = new[] { "auth", "login", "--web", "--hostname", "github.com", "--git-protocol", "https" };
        int exitCode;
        string stderr;
        if (ProcessRunnerOverride != null)
        {
            var r = await ProcessRunnerOverride("gh", args, ct);
            exitCode = r.ExitCode;
            stderr = r.Stderr;
        }
        else
        {
            var psi = new ProcessStartInfo
            {
                FileName = "gh",
                UseShellExecute = false,
                CreateNoWindow = false,
                RedirectStandardError = true
            };
            foreach (var a in args) psi.ArgumentList.Add(a);
            using var p = Process.Start(psi);
            if (p == null) return (false, "", "Failed to start gh auth login.");
            stderr = await p.StandardError.ReadToEndAsync();
            await p.WaitForExitAsync(ct);
            exitCode = p.ExitCode;
        }

        if (exitCode != 0)
            return (false, "", string.IsNullOrWhiteSpace(stderr) ? $"gh auth login exited with {exitCode}." : stderr.Trim());

        string? token = ReadGhCliToken();
        if (string.IsNullOrWhiteSpace(token))
            return (false, "", "gh auth login completed but no token was returned.");

        var (ok, login, err) = await VerifyTokenAsync(token, ct);
        if (!ok) return (false, "", err);
        _settingsStore.SaveGitHubAuth(token, GitHubAuthMode.GhCli, login);
        return (true, login, $"Signed in as @{login} via gh CLI.");
    }

    /// <summary>
    /// Starts RFC 8628 GitHub OAuth Device Flow when <c>OFLO_GITHUB_CLIENT_ID</c> is set.
    /// </summary>
    public async Task<DeviceFlowStartResult> StartDeviceFlowAsync(string scope = "read:user repo", CancellationToken ct = default)
    {
        string? clientId = ResolveOAuthClientId();
        if (string.IsNullOrWhiteSpace(clientId))
            return new DeviceFlowStartResult(false, "", "", "", 0, 0, "OFLO_GITHUB_CLIENT_ID environment variable is not set.");

        try
        {
            using var req = new HttpRequestMessage(HttpMethod.Post, $"{_oauthBaseUrl}/login/device/code");
            req.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("application/json"));
            req.Headers.UserAgent.ParseAdd("Oflo/2.0");
            req.Content = new FormUrlEncodedContent(new[]
            {
                new KeyValuePair<string, string>("client_id", clientId),
                new KeyValuePair<string, string>("scope", scope)
            });

            using var resp = await _http.SendAsync(req, ct);
            string body = await resp.Content.ReadAsStringAsync(ct);
            if (!resp.IsSuccessStatusCode)
                return new DeviceFlowStartResult(false, "", "", "", 0, 0, $"GitHub device code HTTP {(int)resp.StatusCode}: {body}");

            using var doc = JsonDocument.Parse(body);
            var root = doc.RootElement;
            string deviceCode = root.TryGetProperty("device_code", out var dc) ? dc.GetString() ?? "" : "";
            string userCode = root.TryGetProperty("user_code", out var uc) ? uc.GetString() ?? "" : "";
            string verUri = root.TryGetProperty("verification_uri", out var vu) ? vu.GetString() ?? "https://github.com/login/device" : "https://github.com/login/device";
            int expiresIn = root.TryGetProperty("expires_in", out var ex) && ex.TryGetInt32(out int eVal) ? eVal : 900;
            int interval = root.TryGetProperty("interval", out var iv) && iv.TryGetInt32(out int iVal) ? iVal : 5;

            if (string.IsNullOrWhiteSpace(deviceCode) || string.IsNullOrWhiteSpace(userCode))
                return new DeviceFlowStartResult(false, "", "", "", 0, 0, "Invalid device flow response from GitHub.");

            if (!IsAllowedDeviceVerificationUri(verUri, _oauthBaseUrl))
                verUri = "https://github.com/login/device";

            return new DeviceFlowStartResult(true, deviceCode, userCode, verUri, expiresIn, interval);
        }
        catch (Exception ex)
        {
            return new DeviceFlowStartResult(false, "", "", "", 0, 0, ex.Message);
        }
    }

    public async Task<DeviceFlowPollResult> PollDeviceFlowOnceAsync(string deviceCode, CancellationToken ct = default)
    {
        string? clientId = ResolveOAuthClientId();
        if (string.IsNullOrWhiteSpace(clientId))
            return new DeviceFlowPollResult(DeviceFlowPollStatus.Error, "", "OFLO_GITHUB_CLIENT_ID is not set.");

        try
        {
            using var req = new HttpRequestMessage(HttpMethod.Post, $"{_oauthBaseUrl}/login/oauth/access_token");
            req.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("application/json"));
            req.Headers.UserAgent.ParseAdd("Oflo/2.0");
            req.Content = new FormUrlEncodedContent(new[]
            {
                new KeyValuePair<string, string>("client_id", clientId),
                new KeyValuePair<string, string>("device_code", deviceCode),
                new KeyValuePair<string, string>("grant_type", "urn:ietf:params:oauth:grant-type:device_code")
            });

            using var resp = await _http.SendAsync(req, ct);
            string body = await resp.Content.ReadAsStringAsync(ct);
            using var doc = JsonDocument.Parse(body);
            var root = doc.RootElement;

            if (root.TryGetProperty("access_token", out var atEl) && atEl.ValueKind == JsonValueKind.String)
            {
                string tok = (atEl.GetString() ?? "").Trim();
                if (!string.IsNullOrEmpty(tok))
                {
                    var (ok, login, err) = await VerifyTokenAsync(tok, ct);
                    string effectiveLogin = ok ? login : "";
                    _settingsStore.SaveGitHubAuth(tok, GitHubAuthMode.DeviceFlow, effectiveLogin);
                    return new DeviceFlowPollResult(DeviceFlowPollStatus.Authorized, effectiveLogin, ok ? "" : err);
                }
            }

            string errCode = root.TryGetProperty("error", out var errEl) ? errEl.GetString() ?? "" : "";
            return errCode switch
            {
                "authorization_pending" => new DeviceFlowPollResult(DeviceFlowPollStatus.Pending),
                "slow_down" => new DeviceFlowPollResult(DeviceFlowPollStatus.SlowDown),
                "expired_token" => new DeviceFlowPollResult(DeviceFlowPollStatus.Expired, "", "Device code expired."),
                "access_denied" => new DeviceFlowPollResult(DeviceFlowPollStatus.Denied, "", "Authorization denied."),
                _ => new DeviceFlowPollResult(DeviceFlowPollStatus.Error, "", string.IsNullOrWhiteSpace(errCode) ? body : errCode)
            };
        }
        catch (Exception ex)
        {
            return new DeviceFlowPollResult(DeviceFlowPollStatus.Error, "", ex.Message);
        }
    }

    public Task SignOutAsync(CancellationToken ct = default)
    {
        _settingsStore.ClearGitHubAuth();
        return Task.CompletedTask;
    }

    public async Task<(bool Ok, string Login, string Error)> VerifyTokenAsync(string token, CancellationToken ct = default)
    {
        try
        {
            using var req = new HttpRequestMessage(HttpMethod.Get, $"{_apiBaseUrl}/user");
            req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
            req.Headers.UserAgent.ParseAdd("Oflo/2.0");
            req.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("application/vnd.github+json"));

            using var resp = await _http.SendAsync(req, ct);
            string body = await resp.Content.ReadAsStringAsync(ct);
            if (!resp.IsSuccessStatusCode)
                return (false, "", $"GitHub authentication failed (HTTP {(int)resp.StatusCode}).");

            using var doc = JsonDocument.Parse(body);
            string login = doc.RootElement.TryGetProperty("login", out var lEl) ? lEl.GetString() ?? "" : "";
            if (string.IsNullOrWhiteSpace(login))
                return (false, "", "GitHub /user response missing login.");

            return (true, login, "");
        }
        catch (Exception ex)
        {
            return (false, "", $"GitHub verification error: {ex.Message}");
        }
    }

    public async Task<string> PostGraphQlAsync(string token, string query, Dictionary<string, object> variables, CancellationToken ct = default)
    {
        using var req = new HttpRequestMessage(HttpMethod.Post, $"{_apiBaseUrl}/graphql");
        req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
        req.Headers.UserAgent.ParseAdd("Oflo/2.0");
        req.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("application/json"));
        string payload = JsonSerializer.Serialize(new { query, variables });
        req.Content = new StringContent(payload, Encoding.UTF8, "application/json");

        using var resp = await _http.SendAsync(req, ct);
        string body = await resp.Content.ReadAsStringAsync(ct);
        if (!resp.IsSuccessStatusCode)
            throw new InvalidOperationException($"GitHub GraphQL HTTP {(int)resp.StatusCode}: {body}");
        return body;
    }

    public async Task<string> GetRestJsonAsync(string token, string relativePath, CancellationToken ct = default)
    {
        string path = relativePath.TrimStart('/');
        using var req = new HttpRequestMessage(HttpMethod.Get, $"{_apiBaseUrl}/{path}");
        req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
        req.Headers.UserAgent.ParseAdd("Oflo/2.0");
        req.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("application/vnd.github+json"));

        using var resp = await _http.SendAsync(req, ct);
        string body = await resp.Content.ReadAsStringAsync(ct);
        if (!resp.IsSuccessStatusCode)
            throw new InvalidOperationException($"GitHub REST HTTP {(int)resp.StatusCode}: {body}");
        return body;
    }

    public void Dispose()
    {
        if (_ownsHttp) _http.Dispose();
    }
}
