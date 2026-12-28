using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Net.Http;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

public sealed record ReleaseAssetInfo(
    string TagName,
    string NormalizedVersion,
    string AssetName,
    string DownloadUrl,
    long SizeBytes,
    string HtmlUrl);

public sealed record AutoUpdateCheckResult(
    bool Ok,
    bool UpdateAvailable,
    string CurrentVersion,
    string LatestVersion,
    string Message,
    ReleaseAssetInfo? Asset = null);

public sealed record AutoUpdateApplyResult(
    bool Ok,
    bool RestartInitiated,
    string Message,
    string TargetVersion = "",
    IReadOnlyList<string>? UpdatedTargets = null,
    bool Deferred = false);

public sealed record PeerUpdateSyncResult(
    bool Ok,
    bool UpdatePushed,
    bool RestartInitiated,
    bool Deferred,
    string HostVersion,
    string ServerVersion,
    string ServerLabel,
    string Message);

public sealed record LocalUpdateBundleInfo(
    string ZipPath,
    string Sha256Hex,
    long SizeBytes,
    int FileCount);

public sealed record AutoUpdatePersistedState(
    [property: JsonPropertyName("lastCheckedUtc")] DateTimeOffset? LastCheckedUtc = null,
    [property: JsonPropertyName("lastAppliedTag")] string LastAppliedTag = "",
    [property: JsonPropertyName("lastFailedTag")] string LastFailedTag = "",
    [property: JsonPropertyName("lastFailedUtc")] DateTimeOffset? LastFailedUtc = null,
    [property: JsonPropertyName("lastStatus")] string LastStatus = "");

/// <summary>
/// Built-in automatic self-updater for Oflo.
/// Polls GitHub Releases on startup and in the background, verifies downloaded candidates with an
/// isolated <c>Oflo.exe --self-test</c>, then atomically overwrites the running binary and EVERY
/// Windows Taskbar / Start Menu pinned <c>Oflo.exe</c> copy in place before relaunching.
/// </summary>
public sealed class AutoUpdateService : IDisposable
{
    public const string DefaultReleaseApiUrl = "https://api.github.com/repos/robloxbot012-wq/Oflo/releases/latest";
    public const string DefaultAssetName = "offload-win-x64.zip";
    public static readonly TimeSpan InitialDelay = TimeSpan.FromSeconds(8);
    public static readonly TimeSpan PollInterval = TimeSpan.FromMinutes(15);
    public static readonly TimeSpan FailedTagCooldown = TimeSpan.FromHours(2);

    private static readonly Regex SemVerRegex = new(@"(\d+)\.(\d+)\.(\d+)", RegexOptions.Compiled);
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = true
    };

    private readonly string _stateDir;
    private readonly string _statePath;
    private readonly HttpClient _http;
    private readonly bool _ownsHttp;
    private readonly SemaphoreSlim _runGate = new(1, 1);
    private readonly SemaphoreSlim _peerSyncGate = new(1, 1);
    private readonly Func<bool> _isAutoUpdateEnabled;
    private readonly Func<bool> _isBusyDeferring;
    private readonly Action _requestAppShutdown;
    private readonly string _releaseApiUrl;
    private readonly string _currentVersion;
    private readonly OfloConfigStore? _configStore;
    private readonly OfloControlClient? _controlClient;
    private readonly Func<string, CancellationToken, Task<bool>>? _selfTestRunnerOverride;
    private readonly Action<string, string>? _applierLauncherOverride;
    private readonly string? _runningExePathOverride;
    private readonly Lazy<string> _runningExeSha256;

    private string _lastFailedPeerKey = "";
    private DateTimeOffset? _lastFailedPeerUtc;
    private CancellationTokenSource? _loopCts;
    private bool _disposed;

    public string CurrentVersion => _currentVersion;
    public string LastStatusMessage { get; private set; }
    public string PeerSyncStatusMessage { get; private set; } = "";
    public string LastSyncedPeerHost { get; private set; } = "";
    public string LastSyncedPeerVersion { get; private set; } = "";
    public bool IsUpdating => _runGate.CurrentCount == 0;
    public bool IsAutoUpdateEnabled => _isAutoUpdateEnabled();
    public bool IsBusyDeferring => _isBusyDeferring();
    public string RunningExeSha256 => _runningExeSha256.Value;
    public DateTimeOffset? LastCheckedUtc { get; private set; }
    public event Action<string>? StatusChanged;
    public event Action<string>? PeerSyncStatusChanged;

    public AutoUpdateService(
        string stateDir,
        Func<bool>? isAutoUpdateEnabled = null,
        Func<bool>? isBusyDeferring = null,
        Action? requestAppShutdown = null,
        HttpClient? httpClient = null,
        string? releaseApiUrl = null,
        string? currentVersionOverride = null,
        OfloConfigStore? configStore = null,
        OfloControlClient? controlClient = null,
        Func<string, CancellationToken, Task<bool>>? selfTestRunnerOverride = null,
        Action<string, string>? applierLauncherOverride = null,
        string? runningExePathOverride = null)
    {
        _stateDir = stateDir ?? throw new ArgumentNullException(nameof(stateDir));
        _statePath = Path.Combine(_stateDir, "autoupdate-state.json");
        _isAutoUpdateEnabled = isAutoUpdateEnabled ?? (() => true);
        _isBusyDeferring = isBusyDeferring ?? (() => false);
        _requestAppShutdown = requestAppShutdown ?? (() => { });
        _configStore = configStore;
        _controlClient = controlClient;
        _selfTestRunnerOverride = selfTestRunnerOverride;
        _applierLauncherOverride = applierLauncherOverride;
        _runningExePathOverride = runningExePathOverride;
        _runningExeSha256 = new Lazy<string>(() => ComputeFileSha256Safe(_runningExePathOverride ?? Environment.ProcessPath));
        _releaseApiUrl = !string.IsNullOrWhiteSpace(releaseApiUrl)
            ? releaseApiUrl.Trim()
            : (Environment.GetEnvironmentVariable("OFLO_RELEASE_API_URL")?.Trim() is { Length: > 0 } envUrl
                ? envUrl
                : DefaultReleaseApiUrl);
        _currentVersion = !string.IsNullOrWhiteSpace(currentVersionOverride)
            ? NormalizeSemVer(currentVersionOverride)
            : ResolveCurrentAssemblyVersion();

        if (httpClient != null)
        {
            _http = httpClient;
            _ownsHttp = false;
        }
        else
        {
            _http = new HttpClient { Timeout = TimeSpan.FromSeconds(300) };
            _ownsHttp = true;
        }

        var persisted = LoadState();
        LastCheckedUtc = persisted.LastCheckedUtc;
        LastStatusMessage = !string.IsNullOrWhiteSpace(persisted.LastStatus)
            ? persisted.LastStatus
            : $"Running Oflo v{_currentVersion} · Auto-update ready";
    }

    public static string ResolveCurrentAssemblyVersion()
    {
        try
        {
            var asm = typeof(AutoUpdateService).Assembly;
            var info = asm.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion;
            if (TryParseSemVer(info, out var vInfo))
                return $"{vInfo.Major}.{vInfo.Minor}.{vInfo.Build}";
            var ver = asm.GetName().Version;
            if (ver != null && (ver.Major > 0 || ver.Minor > 0 || ver.Build > 0))
                return $"{ver.Major}.{ver.Minor}.{Math.Max(0, ver.Build)}";
        }
        catch { }
        return "5.0.0";
    }

    public static string ComputeFileSha256Safe(string? path)
    {
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path)) return "";
        try
        {
            using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            using var sha = SHA256.Create();
            return Convert.ToHexString(sha.ComputeHash(fs)).ToLowerInvariant();
        }
        catch { return ""; }
    }

    public static bool TryParseSemVer(string? raw, out Version parsed)
    {
        parsed = new Version(0, 0, 0);
        if (string.IsNullOrWhiteSpace(raw)) return false;
        var m = SemVerRegex.Match(raw.Trim());
        if (!m.Success) return false;
        if (!int.TryParse(m.Groups[1].Value, out int maj)
            || !int.TryParse(m.Groups[2].Value, out int min)
            || !int.TryParse(m.Groups[3].Value, out int pat))
            return false;
        parsed = new Version(maj, min, pat);
        return true;
    }

    public static string NormalizeSemVer(string? raw)
        => TryParseSemVer(raw, out var v) ? $"{v.Major}.{v.Minor}.{v.Build}" : "0.0.0";

    public static bool IsNewerVersion(string? remoteVersion, string? currentVersion)
    {
        if (!TryParseSemVer(remoteVersion, out var remote)) return false;
        if (!TryParseSemVer(currentVersion, out var current)) return false;
        return remote > current;
    }

    /// <summary>
    /// Collects a deduplicated, ordered list of every <c>Oflo.exe</c> target to overwrite in place:
    /// the running executable, any taskbar/Start Menu/Desktop shortcut targets pointing to an
    /// <c>Oflo.exe</c>, any sibling <c>local-aide\monitor\dist\Oflo.exe</c>, and an existing
    /// <c>~/Offload/dist/Oflo.exe</c> install if present.
    /// </summary>
    public static IReadOnlyList<string> CollectTargetExePaths(
        string? runningExePath,
        IEnumerable<string>? shortcutTargets,
        string? defaultHomeExePath = null,
        Func<string, bool>? fileExists = null)
    {
        var exists = fileExists ?? File.Exists;
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var ordered = new List<string>();

        void TryAdd(string? rawPath, bool requireExisting)
        {
            if (string.IsNullOrWhiteSpace(rawPath)) return;
            string cleaned = rawPath.Trim().Trim('"');
            if (!Path.GetFileName(cleaned).Equals("Oflo.exe", StringComparison.OrdinalIgnoreCase))
                return;
            string full;
            try { full = Path.GetFullPath(cleaned); }
            catch { return; }
            if (requireExisting && !exists(full)) return;
            if (seen.Add(full))
                ordered.Add(full);
        }

        // 1. Always overwrite the currently running executable first (primary relaunch target)
        TryAdd(runningExePath, requireExisting: false);

        // 2. Any Windows Taskbar / Start Menu / Desktop pinned Oflo.exe shortcuts
        if (shortcutTargets != null)
        {
            foreach (var target in shortcutTargets)
            {
                TryAdd(target, requireExisting: false);
            }
        }

        // 3. Sibling local-aide\monitor\dist\Oflo.exe if we are updating a repo checkout
        foreach (var exe in ordered.ToList())
        {
            string? root = DeriveInstallRootFromExe(exe);
            if (!string.IsNullOrWhiteSpace(root))
            {
                TryAdd(Path.Combine(root, "dist", "Oflo.exe"), requireExisting: true);
                TryAdd(Path.Combine(root, "local-aide", "monitor", "dist", "Oflo.exe"), requireExisting: true);
            }
        }

        // 4. Default ~/Offload/dist/Oflo.exe if an older copy exists there
        TryAdd(defaultHomeExePath, requireExisting: true);

        return ordered;
    }

    public static string? DeriveInstallRootFromExe(string? exePath)
    {
        if (string.IsNullOrWhiteSpace(exePath)) return null;
        string full;
        try { full = Path.GetFullPath(exePath.Trim().Trim('"')); }
        catch { return null; }

        string? parent = Path.GetDirectoryName(full);
        if (string.IsNullOrWhiteSpace(parent)) return null;

        if (Path.GetFileName(parent).Equals("dist", StringComparison.OrdinalIgnoreCase))
        {
            string? grand = Path.GetDirectoryName(parent);
            if (!string.IsNullOrWhiteSpace(grand)
                && Path.GetFileName(grand).Equals("monitor", StringComparison.OrdinalIgnoreCase))
            {
                string? great = Path.GetDirectoryName(grand);
                if (!string.IsNullOrWhiteSpace(great)
                    && Path.GetFileName(great).Equals("local-aide", StringComparison.OrdinalIgnoreCase))
                {
                    return Path.GetDirectoryName(great);
                }
            }
            return grand;
        }
        return parent;
    }

    public static IReadOnlyList<string> DiscoverPinnedOfloShortcutTargets()
    {
        var targets = new List<string>();
        try
        {
            string ps =
                "$wsh = New-Object -ComObject WScript.Shell; " +
                "$dirs = @(" +
                "  (Join-Path $env:APPDATA 'Microsoft\\Internet Explorer\\Quick Launch\\User Pinned\\TaskBar')," +
                "  (Join-Path $env:APPDATA 'Microsoft\\Windows\\Start Menu\\Programs')," +
                "  [Environment]::GetFolderPath('Desktop')" +
                "); " +
                "$out = @(); " +
                "foreach ($d in $dirs) { " +
                "  if (-not $d -or -not (Test-Path -LiteralPath $d)) { continue }; " +
                "  Get-ChildItem -LiteralPath $d -Filter '*.lnk' -ErrorAction SilentlyContinue | ForEach-Object { " +
                "    try { $t = $wsh.CreateShortcut($_.FullName).TargetPath; if ($t -and ([System.IO.Path]::GetFileName($t) -ieq 'Oflo.exe')) { $out += $t } } catch { } " +
                "  } " +
                "}; " +
                "$out | Select-Object -Unique";

            var psi = new ProcessStartInfo
            {
                FileName = "powershell",
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            };
            psi.ArgumentList.Add("-NoProfile");
            psi.ArgumentList.Add("-ExecutionPolicy");
            psi.ArgumentList.Add("Bypass");
            psi.ArgumentList.Add("-Command");
            psi.ArgumentList.Add(ps);

            using var proc = Process.Start(psi);
            if (proc == null) return targets;
            string stdout = proc.StandardOutput.ReadToEnd();
            proc.WaitForExit(4000);
            foreach (var line in stdout.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries))
            {
                string trimmed = line.Trim();
                if (!string.IsNullOrWhiteSpace(trimmed))
                    targets.Add(trimmed);
            }
        }
        catch { }
        return targets;
    }

    public void StartBackgroundLoop()
    {
        if (_disposed || _loopCts != null) return;
        _loopCts = new CancellationTokenSource();
        var ct = _loopCts.Token;
        _ = Task.Run(async () =>
        {
            try { await Task.Delay(InitialDelay, ct).ConfigureAwait(false); }
            catch (OperationCanceledException) { return; }

            while (!ct.IsCancellationRequested)
            {
                try
                {
                    if (_isAutoUpdateEnabled())
                    {
                        var localRes = await CheckAndApplyUpdateAsync(forceManual: false, ct).ConfigureAwait(false);
                        if (!localRes.RestartInitiated)
                        {
                            await SyncPairedServerUpdateAsync(forcePush: false, ct).ConfigureAwait(false);
                            await SyncPairedClusterNodesUpdateAsync(forcePush: false, ct).ConfigureAwait(false);
                        }
                    }
                }
                catch { }

                try { await Task.Delay(PollInterval, ct).ConfigureAwait(false); }
                catch (OperationCanceledException) { break; }
            }
        }, ct);
    }

    public void TriggerPeerSyncSoon(int delayMs = 2500)
    {
        if (_disposed || _configStore == null || _controlClient == null) return;
        _ = Task.Run(async () =>
        {
            try
            {
                if (delayMs > 0) await Task.Delay(delayMs).ConfigureAwait(false);
                if (!_disposed && _isAutoUpdateEnabled())
                {
                    await SyncPairedServerUpdateAsync(forcePush: false).ConfigureAwait(false);
                    await SyncPairedClusterNodesUpdateAsync(forcePush: false).ConfigureAwait(false);
                }
            }
            catch { }
        });
    }

    public void Stop()
    {
        if (_loopCts != null)
        {
            try { _loopCts.Cancel(); } catch { }
            try { _loopCts.Dispose(); } catch { }
            _loopCts = null;
        }
    }

    internal static string? TryDeriveGitHubWebLatestUrl(string? apiUrl)
    {
        if (string.IsNullOrWhiteSpace(apiUrl)) return null;
        var m = Regex.Match(
            apiUrl.Trim(),
            @"^https://api\.github\.com/repos/([^/]+/[^/]+)/releases/latest/?$",
            RegexOptions.IgnoreCase);
        return m.Success ? $"https://github.com/{m.Groups[1].Value}/releases/latest" : null;
    }

    internal async Task<ReleaseAssetInfo?> TryResolveReleaseViaWebRedirectAsync(CancellationToken ct)
    {
        string? webLatestUrl = TryDeriveGitHubWebLatestUrl(_releaseApiUrl);
        if (string.IsNullOrWhiteSpace(webLatestUrl)) return null;

        try
        {
            using var req = new HttpRequestMessage(HttpMethod.Get, webLatestUrl);
            req.Headers.TryAddWithoutValidation("User-Agent", $"Oflo/{_currentVersion}");
            using var resp = await _http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
            string finalUrl = resp.RequestMessage?.RequestUri?.ToString() ?? "";
            var tagMatch = Regex.Match(finalUrl, @"/releases/tag/([^/?#]+)", RegexOptions.IgnoreCase);
            if (!tagMatch.Success) return null;

            string tag = Uri.UnescapeDataString(tagMatch.Groups[1].Value).Trim();
            string latestNorm = NormalizeSemVer(tag);
            if (latestNorm == "0.0.0") return null;

            string repoBase = webLatestUrl[..webLatestUrl.IndexOf("/releases/latest", StringComparison.OrdinalIgnoreCase)];
            string dlUrl = $"{repoBase}/releases/download/{Uri.EscapeDataString(tag)}/{DefaultAssetName}";
            return new ReleaseAssetInfo(tag, latestNorm, DefaultAssetName, dlUrl, 0, finalUrl);
        }
        catch
        {
            return null;
        }
    }

    public async Task<AutoUpdateCheckResult> CheckLatestReleaseAsync(CancellationToken ct = default)
    {
        try
        {
            using var req = new HttpRequestMessage(HttpMethod.Get, _releaseApiUrl);
            req.Headers.TryAddWithoutValidation("Accept", "application/vnd.github+json");
            req.Headers.TryAddWithoutValidation("User-Agent", $"Oflo/{_currentVersion}");

            using var resp = await _http.SendAsync(req, ct).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode)
            {
                // Fallback to rate-limit-free github.com/releases/latest redirect (handles HTTP 403/429 API limits)
                var fallbackAsset = await TryResolveReleaseViaWebRedirectAsync(ct).ConfigureAwait(false);
                if (fallbackAsset != null)
                {
                    LastCheckedUtc = DateTimeOffset.UtcNow;
                    bool fallbackNewer = IsNewerVersion(fallbackAsset.NormalizedVersion, _currentVersion);
                    string fallbackMsg = fallbackNewer
                        ? $"Update available: v{fallbackAsset.NormalizedVersion} (running v{_currentVersion})."
                        : $"Up to date (v{_currentVersion}).";
                    return new AutoUpdateCheckResult(true, fallbackNewer, _currentVersion, fallbackAsset.NormalizedVersion, fallbackMsg, fallbackAsset);
                }

                return new AutoUpdateCheckResult(
                    false,
                    false,
                    _currentVersion,
                    _currentVersion,
                    $"Release check returned HTTP {(int)resp.StatusCode}.");
            }

            string body = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            using var doc = JsonDocument.Parse(body);
            var root = doc.RootElement;
            string tag = root.TryGetProperty("tag_name", out var tagEl) ? (tagEl.GetString() ?? "") : "";
            string htmlUrl = root.TryGetProperty("html_url", out var htmlEl) ? (htmlEl.GetString() ?? "") : "";
            string latestNorm = NormalizeSemVer(tag);

            ReleaseAssetInfo? matched = null;
            if (root.TryGetProperty("assets", out var assetsEl) && assetsEl.ValueKind == JsonValueKind.Array)
            {
                foreach (var a in assetsEl.EnumerateArray())
                {
                    string name = a.TryGetProperty("name", out var nEl) ? (nEl.GetString() ?? "") : "";
                    if (!name.Equals(DefaultAssetName, StringComparison.OrdinalIgnoreCase)) continue;
                    string dl = a.TryGetProperty("browser_download_url", out var uEl) ? (uEl.GetString() ?? "") : "";
                    long size = a.TryGetProperty("size", out var sEl) && sEl.TryGetInt64(out var sz) ? sz : 0;
                    if (!string.IsNullOrWhiteSpace(dl))
                    {
                        matched = new ReleaseAssetInfo(tag, latestNorm, name, dl, size, htmlUrl);
                        break;
                    }
                }
            }

            var now = DateTimeOffset.UtcNow;
            LastCheckedUtc = now;

            if (matched == null)
            {
                return new AutoUpdateCheckResult(
                    true,
                    false,
                    _currentVersion,
                    latestNorm,
                    $"Latest release ({tag}) does not include {DefaultAssetName}.");
            }

            bool newer = IsNewerVersion(latestNorm, _currentVersion);
            string msg = newer
                ? $"Update available: v{latestNorm} (running v{_currentVersion})."
                : $"Up to date (v{_currentVersion}).";
            return new AutoUpdateCheckResult(true, newer, _currentVersion, latestNorm, msg, matched);
        }
        catch (Exception ex)
        {
            return new AutoUpdateCheckResult(
                false,
                false,
                _currentVersion,
                _currentVersion,
                $"Update check failed: {ex.Message}");
        }
    }

    public async Task<AutoUpdateApplyResult> CheckAndApplyUpdateAsync(
        bool forceManual,
        CancellationToken ct = default,
        bool delayShutdownForHttpReply = false)
    {
        if (_disposed) return new AutoUpdateApplyResult(false, false, "Updater disposed.");
        if (!await _runGate.WaitAsync(0, ct).ConfigureAwait(false))
            return new AutoUpdateApplyResult(false, false, "An update check is already running.");

        try
        {
            UpdateStatus($"Checking GitHub Releases for updates (running v{_currentVersion})...");
            var check = await CheckLatestReleaseAsync(ct).ConfigureAwait(false);
            var prev = LoadState();

            if (!check.Ok)
            {
                SaveState(prev with { LastCheckedUtc = DateTimeOffset.UtcNow, LastStatus = check.Message });
                UpdateStatus(check.Message);
                return new AutoUpdateApplyResult(false, false, check.Message);
            }

            if (!check.UpdateAvailable || check.Asset == null)
            {
                string upToDate = $"Up to date (v{_currentVersion}) · Taskbar app synced";
                SaveState(prev with { LastCheckedUtc = DateTimeOffset.UtcNow, LastStatus = upToDate });
                UpdateStatus(upToDate);
                return new AutoUpdateApplyResult(true, false, upToDate, _currentVersion);
            }

            if (!forceManual
                && string.Equals(prev.LastFailedTag, check.Asset.TagName, StringComparison.OrdinalIgnoreCase)
                && prev.LastFailedUtc.HasValue
                && DateTimeOffset.UtcNow - prev.LastFailedUtc.Value < FailedTagCooldown)
            {
                string cooled = $"v{check.LatestVersion} previously failed verification; retrying later or click [ CHECK & UPDATE NOW ].";
                UpdateStatus(cooled);
                return new AutoUpdateApplyResult(false, false, cooled, check.LatestVersion);
            }

            if (!forceManual && _isBusyDeferring())
            {
                string deferred = $"Update v{check.LatestVersion} ready — deferred while active LoRA training is running.";
                SaveState(prev with { LastCheckedUtc = DateTimeOffset.UtcNow, LastStatus = deferred });
                UpdateStatus(deferred);
                return new AutoUpdateApplyResult(true, false, deferred, check.LatestVersion, Deferred: true);
            }

            return await DownloadVerifyAndLaunchApplierAsync(check.Asset, prev, delayShutdownForHttpReply, ct).ConfigureAwait(false);
        }
        finally
        {
            _runGate.Release();
        }
    }

    /// <summary>
    /// Extracts a ZIP archive while strictly preventing Zip Slip path traversal outside <paramref name="extractDir"/>.
    /// </summary>
    public static void ExtractZipSafely(string zipPath, string extractDir)
    {
        Directory.CreateDirectory(extractDir);
        string fullRoot = Path.GetFullPath(extractDir);
        if (!fullRoot.EndsWith(Path.DirectorySeparatorChar))
            fullRoot += Path.DirectorySeparatorChar;

        using var archive = ZipFile.OpenRead(zipPath);
        foreach (var entry in archive.Entries)
        {
            string rel = entry.FullName.Replace('/', Path.DirectorySeparatorChar);
            if (string.IsNullOrWhiteSpace(rel)) continue;

            string destPath = Path.GetFullPath(Path.Combine(fullRoot, rel));
            if (!destPath.StartsWith(fullRoot, StringComparison.OrdinalIgnoreCase))
                throw new InvalidOperationException($"Unsafe archive entry path rejected: {entry.FullName}");

            if (entry.FullName.EndsWith("/", StringComparison.Ordinal) || entry.FullName.EndsWith("\\", StringComparison.Ordinal))
            {
                Directory.CreateDirectory(destPath);
                continue;
            }

            string? destDir = Path.GetDirectoryName(destPath);
            if (!string.IsNullOrWhiteSpace(destDir))
                Directory.CreateDirectory(destDir);
            entry.ExtractToFile(destPath, overwrite: true);
        }
    }

    /// <summary>
    /// Verifies and applies a locally staged Oflo ZIP archive pushed directly over LAN/Ethernet from a paired Host PC.
    /// </summary>
    public async Task<AutoUpdateApplyResult> ApplyLocalArchiveAsync(
        string zipPath,
        string targetVersion,
        bool forceManual,
        string sourceLabel = "paired Host PC",
        bool delayShutdownForHttpReply = false,
        CancellationToken ct = default)
    {
        if (_disposed) return new AutoUpdateApplyResult(false, false, "Updater disposed.");
        if (string.IsNullOrWhiteSpace(zipPath) || !File.Exists(zipPath))
            return new AutoUpdateApplyResult(false, false, "Staged update archive not found.");

        string normVer = TryParseSemVer(targetVersion, out var parsed)
            ? $"{parsed.Major}.{parsed.Minor}.{parsed.Build}"
            : _currentVersion;
        string tagName = $"v{normVer}";

        if (!await _runGate.WaitAsync(0, ct).ConfigureAwait(false))
            return new AutoUpdateApplyResult(false, false, "An update is already in progress on this PC.", normVer);

        try
        {
            var prev = LoadState();

            if (!forceManual && !IsNewerVersion(normVer, _currentVersion))
            {
                string upToDate = $"Server PC is already up to date (v{_currentVersion}).";
                TryDeleteArchiveWorkDir(zipPath);
                return new AutoUpdateApplyResult(true, false, upToDate, _currentVersion);
            }

            if (!forceManual && _isBusyDeferring())
            {
                string deferred = $"Update v{normVer} from {sourceLabel} deferred while active LoRA training is running.";
                SaveState(prev with { LastCheckedUtc = DateTimeOffset.UtcNow, LastStatus = deferred });
                UpdateStatus(deferred);
                TryDeleteArchiveWorkDir(zipPath);
                return new AutoUpdateApplyResult(true, false, deferred, normVer, Deferred: true);
            }

            string workDir = Path.GetDirectoryName(zipPath)
                ?? Path.Combine(Path.GetTempPath(), $"oflo-lan-apply-{normVer}-{Guid.NewGuid():N}");
            string extractDir = Path.Combine(workDir, "extracted");
            Directory.CreateDirectory(extractDir);

            return await VerifyExtractAndLaunchApplierAsync(
                workDir: workDir,
                zipPath: zipPath,
                extractDir: extractDir,
                targetVersion: normVer,
                tagName: tagName,
                prev: prev,
                sourceLabel: sourceLabel,
                delayShutdownForHttpReply: delayShutdownForHttpReply,
                ct: ct).ConfigureAwait(false);
        }
        finally
        {
            _runGate.Release();
        }
    }

    private static void TryDeleteArchiveWorkDir(string zipPath)
    {
        try
        {
            string? dir = Path.GetDirectoryName(zipPath);
            if (!string.IsNullOrWhiteSpace(dir)
                && Directory.Exists(dir)
                && Path.GetFileName(dir).StartsWith("oflo-", StringComparison.OrdinalIgnoreCase))
            {
                Directory.Delete(dir, recursive: true);
            }
            else if (File.Exists(zipPath))
            {
                File.Delete(zipPath);
            }
        }
        catch { }
    }

    /// <summary>
    /// Packages this Host PC's currently installed Oflo binary + Rust cluster binaries + scripts + server-mode
    /// into a self-contained ZIP archive suitable for direct LAN/Ethernet push to the paired Server PC.
    /// </summary>
    public async Task<LocalUpdateBundleInfo> BuildLocalUpdateBundleZipAsync(
        string outputZipPath,
        string? runningExePath = null,
        CancellationToken ct = default)
    {
        return await Task.Run(() =>
        {
            string? exePath = !string.IsNullOrWhiteSpace(runningExePath)
                ? runningExePath
                : (!string.IsNullOrWhiteSpace(_runningExePathOverride) ? _runningExePathOverride : Environment.ProcessPath);
            if (string.IsNullOrWhiteSpace(exePath) || !File.Exists(exePath))
                throw new InvalidOperationException("Cannot locate running Oflo.exe to bundle for Server PC update.");

            string exeFull = Path.GetFullPath(exePath);
            string exeDir = Path.GetDirectoryName(exeFull) ?? "";
            string? installRoot = DeriveInstallRootFromExe(exeFull) ?? exeDir;
            string localAideBinDir = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                "local-aide", "bin");

            string? outDir = Path.GetDirectoryName(outputZipPath);
            if (!string.IsNullOrWhiteSpace(outDir))
                Directory.CreateDirectory(outDir);
            if (File.Exists(outputZipPath))
                File.Delete(outputZipPath);

            int fileCount = 0;
            var addedEntries = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

            void AddFile(ZipArchive archive, string srcPath, string entryName)
            {
                ct.ThrowIfCancellationRequested();
                if (!File.Exists(srcPath)) return;
                string normalizedEntry = entryName.Replace('\\', '/').TrimStart('/');
                if (!addedEntries.Add(normalizedEntry)) return;

                var entry = archive.CreateEntry(normalizedEntry, CompressionLevel.Fastest);
                using var es = entry.Open();
                using var fs = new FileStream(srcPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
                fs.CopyTo(es);
                fileCount++;
            }

            using (var zipFs = new FileStream(outputZipPath, FileMode.Create, FileAccess.Write, FileShare.None))
            using (var archive = new ZipArchive(zipFs, ZipArchiveMode.Create, leaveOpen: false))
            {
                // 1. Primary Oflo.exe
                AddFile(archive, exeFull, "Oflo.exe");

                // 2. Icon
                string? iconPath = new[]
                {
                    Path.Combine(exeDir, "app.ico"),
                    Path.Combine(installRoot, "local-aide", "monitor", "Assets", "app.ico")
                }.FirstOrDefault(File.Exists);
                if (!string.IsNullOrWhiteSpace(iconPath))
                    AddFile(archive, iconPath, "app.ico");

                // 3. Rust binaries
                string[] rustBins =
                {
                    "oflo-mcp.exe", "jstack-router.exe", "jstack-fast.exe",
                    "oflo-verifyd.exe", "oflo-node.exe", "jstack_graph_engine.dll"
                };
                foreach (string bn in rustBins)
                {
                    string? src = new[]
                    {
                        Path.Combine(installRoot, "rust", "bin", bn),
                        Path.Combine(localAideBinDir, bn),
                        Path.Combine(exeDir, bn)
                    }.FirstOrDefault(File.Exists);
                    if (!string.IsNullOrWhiteSpace(src))
                        AddFile(archive, src, $"rust/bin/{bn}");
                }

                // 4. harnesses.json
                string harnessesPath = Path.Combine(installRoot, "harnesses.json");
                if (File.Exists(harnessesPath))
                    AddFile(archive, harnessesPath, "harnesses.json");

                // 5. Core scripts & 1-click dependency installer
                string[] scriptNames =
                {
                    "build-oflo.ps1", "build-oflo-node.ps1", "build-rust.ps1",
                    "register-startup.ps1", "reset-server-backend.ps1",
                    "install-dependencies.ps1", "package-github-release.ps1"
                };
                foreach (string sn in scriptNames)
                {
                    string sp = Path.Combine(installRoot, "scripts", sn);
                    if (File.Exists(sp))
                        AddFile(archive, sp, $"scripts/{sn}");
                }
                foreach (string rootDoc in new[] { "Install-Oflo-Dependencies.bat", "DEPENDENCIES.md" })
                {
                    string rp = Path.Combine(installRoot, rootDoc);
                    if (File.Exists(rp))
                        AddFile(archive, rp, rootDoc);
                }

                // 6. server-mode toolkit (excluding tests/.git)
                string smDir = Path.Combine(installRoot, "server-mode");
                if (Directory.Exists(smDir))
                {
                    foreach (string f in Directory.EnumerateFiles(smDir, "*", SearchOption.AllDirectories))
                    {
                        string rel = Path.GetRelativePath(smDir, f);
                        if (rel.StartsWith(".git", StringComparison.OrdinalIgnoreCase)
                            || rel.StartsWith("tests" + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
                            continue;
                        AddFile(archive, f, $"server-mode/{rel}");
                    }
                }

                // 7. Engine orchestrator + local-aide runtime scripts + full training-staging pipeline
                string engDir = Path.Combine(installRoot, "local-aide", "engine");
                if (Directory.Exists(engDir))
                {
                    foreach (string f in Directory.EnumerateFiles(engDir, "*", SearchOption.AllDirectories))
                    {
                        string rel = Path.GetRelativePath(engDir, f);
                        AddFile(archive, f, $"local-aide/engine/{rel}");
                    }
                }
                // 7b. Optional ggml-rpc & OpenMP runtime files (ggml-rpc.dll, rpc-server.exe, ggml-rpc-server.exe, libomp.dll)
                // placed under engine-runtime/ so older appliers never invoke blocking llama-server probes.
                string userEngineDir = Path.Combine(
                    Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                    "local-aide", "engine");
                if (Directory.Exists(userEngineDir)
                    && File.Exists(Path.Combine(userEngineDir, "ggml-rpc.dll")))
                {
                    foreach (string rpcFile in new[] { "ggml-rpc.dll", "rpc-server.exe", "ggml-rpc-server.exe", "libomp.dll" })
                    {
                        string rp = Path.Combine(userEngineDir, rpcFile);
                        if (File.Exists(rp))
                            AddFile(archive, rp, $"engine-runtime/{rpcFile}");
                    }
                }

                string tsDir = Path.Combine(installRoot, "local-aide", "training-staging");
                if (Directory.Exists(tsDir))
                {
                    foreach (string f in Directory.EnumerateFiles(tsDir, "*", SearchOption.AllDirectories))
                    {
                        string rel = Path.GetRelativePath(tsDir, f);
                        if (rel.StartsWith(".venv", StringComparison.OrdinalIgnoreCase)
                            || rel.StartsWith("__pycache__", StringComparison.OrdinalIgnoreCase)
                            || rel.StartsWith("tests" + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase)
                            || rel.StartsWith("logs" + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase)
                            || rel.StartsWith("state" + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase)
                            || rel.StartsWith("reports" + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase)
                            || f.EndsWith(".pyc", StringComparison.OrdinalIgnoreCase))
                            continue;
                        AddFile(archive, f, $"local-aide/training-staging/{rel}");
                    }
                }

                // 7c. Containerized multi-PC training cluster package (training-cluster/)
                string tcDir = Path.Combine(installRoot, "training-cluster");
                if (!Directory.Exists(tcDir))
                    tcDir = Path.Combine(installRoot, "dist", "training-cluster");
                if (Directory.Exists(tcDir))
                {
                    foreach (string f in Directory.EnumerateFiles(tcDir, "*", SearchOption.AllDirectories))
                    {
                        string rel = Path.GetRelativePath(tcDir, f);
                        var segs = rel.Split(new[] { Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar }, StringSplitOptions.RemoveEmptyEntries);
                        bool skipTc = segs.Any(s =>
                            s.Equals(".venv", StringComparison.OrdinalIgnoreCase)
                            || s.Equals("venv", StringComparison.OrdinalIgnoreCase)
                            || s.Equals("__pycache__", StringComparison.OrdinalIgnoreCase)
                            || s.Equals(".pytest_cache", StringComparison.OrdinalIgnoreCase)
                            || s.Equals(".mypy_cache", StringComparison.OrdinalIgnoreCase)
                            || s.Equals(".ruff_cache", StringComparison.OrdinalIgnoreCase)
                            || s.Equals(".git", StringComparison.OrdinalIgnoreCase)
                            || s.Equals("tests", StringComparison.OrdinalIgnoreCase)
                            || s.Equals("benchmarks", StringComparison.OrdinalIgnoreCase)
                            || s.Equals("dist", StringComparison.OrdinalIgnoreCase)
                            || s.Equals("build", StringComparison.OrdinalIgnoreCase)
                            || s.EndsWith(".egg-info", StringComparison.OrdinalIgnoreCase))
                            || f.EndsWith(".pyc", StringComparison.OrdinalIgnoreCase)
                            || f.EndsWith(".pyo", StringComparison.OrdinalIgnoreCase);
                        if (skipTc)
                            continue;
                        AddFile(archive, f, $"training-cluster/{rel}");
                    }
                }
            }

            string sha256 = ComputeFileSha256Safe(outputZipPath);
            long sizeBytes = new FileInfo(outputZipPath).Length;
            return new LocalUpdateBundleInfo(outputZipPath, sha256, sizeBytes, fileCount);
        }, ct).ConfigureAwait(false);
    }

    /// <summary>
    /// Checks the paired Server PC over LAN/Ethernet and automatically pushes this Host PC's newer Oflo build
    /// directly to it (zero internet required on Server PC).
    /// </summary>
    public async Task<PeerUpdateSyncResult> SyncPairedServerUpdateAsync(bool forcePush = false, CancellationToken ct = default)
    {
        if (_disposed)
            return new PeerUpdateSyncResult(false, false, false, false, _currentVersion, "", "", "Updater disposed.");

        if (_configStore == null || _controlClient == null)
            return new PeerUpdateSyncResult(true, false, false, false, _currentVersion, "", "", "Peer sync not configured.");

        var cfg = _configStore.Load();
        bool isRemoteRole = cfg.Role == OfloRole.Client
            || (cfg.Role == OfloRole.Cluster && !OfloConfigStore.IsClusterServer(cfg));
        if (!isRemoteRole || cfg.LanHost == null || string.IsNullOrWhiteSpace(cfg.LanHost.Ip))
        {
            UpdatePeerSyncStatus("");
            return new PeerUpdateSyncResult(true, false, false, false, _currentVersion, "", "", "No paired Server PC configured.");
        }

        string hostIp = cfg.LanHost.Ip.Trim();
        int monitorPort = cfg.LanHost.MonitorPort > 0 ? cfg.LanHost.MonitorPort : LanStatsServer.DefaultPort;
        string serverLabel = string.IsNullOrWhiteSpace(cfg.LanHost.HostName)
            ? hostIp
            : $"{cfg.LanHost.HostName} ({hostIp})";

        var secrets = _configStore.LoadSecrets();
        if (string.IsNullOrWhiteSpace(secrets.PairedHostToken))
        {
            string msg = $"{serverLabel}: paired bearer token missing — re-pair to enable automatic Server PC updates.";
            UpdatePeerSyncStatus(msg);
            return new PeerUpdateSyncResult(false, false, false, false, _currentVersion, "", serverLabel, msg);
        }

        if (!await _peerSyncGate.WaitAsync(0, ct).ConfigureAwait(false))
        {
            return new PeerUpdateSyncResult(true, false, false, false, _currentVersion, "", serverLabel, "Server PC update sync already running.");
        }

        string? tempBundleDir = null;
        try
        {
            var statusRes = await _controlClient.GetServerUpdateStatusAsync(
                hostIpOverride: hostIp,
                monitorPortOverride: monitorPort,
                ct: ct).ConfigureAwait(false);

            if (!statusRes.Ok || statusRes.Data == null)
            {
                if (statusRes.StatusCode == 404)
                {
                    // Server PC is running a pre-v2.4.0 build without /oflo/update/push yet.
                    var infoRes = await _controlClient.GetInfoAsync(hostIp, monitorPort, ct).ConfigureAwait(false);
                    string oldVer = !string.IsNullOrWhiteSpace(infoRes.Data?.AppVersion)
                        ? infoRes.Data.AppVersion
                        : "pre-2.4.0";
                    string legacyMsg = $"{serverLabel} is on {oldVer} (no LAN push endpoint yet) — update Server PC once via GitHub Releases to enable instant Host->Server auto-updates.";
                    UpdatePeerSyncStatus(legacyMsg);
                    return new PeerUpdateSyncResult(false, false, false, false, _currentVersion, oldVer, serverLabel, legacyMsg);
                }

                string offlineMsg = $"{serverLabel} unreachable for update sync ({statusRes.Error}).";
                UpdatePeerSyncStatus(offlineMsg);
                return new PeerUpdateSyncResult(false, false, false, false, _currentVersion, "", serverLabel, offlineMsg);
            }

            var remote = statusRes.Data;
            string remoteVer = NormalizeSemVer(remote.AppVersion);
            if (remoteVer == "0.0.0" && !string.IsNullOrWhiteSpace(remote.AppVersion))
                remoteVer = remote.AppVersion.Trim();

            if (remote.Updating)
            {
                string busyMsg = $"{serverLabel} is already applying an update (v{remoteVer}).";
                UpdatePeerSyncStatus(busyMsg);
                return new PeerUpdateSyncResult(true, false, false, false, _currentVersion, remoteVer, serverLabel, busyMsg);
            }

            bool hostIsNewer = IsNewerVersion(_currentVersion, remoteVer);
            if (!forcePush && !hostIsNewer)
            {
                LastSyncedPeerHost = serverLabel;
                LastSyncedPeerVersion = remoteVer;
                string syncedMsg = $"{serverLabel} synced on v{remoteVer}";
                UpdatePeerSyncStatus(syncedMsg);
                return new PeerUpdateSyncResult(true, false, false, false, _currentVersion, remoteVer, serverLabel, syncedMsg);
            }

            string failKey = $"{hostIp}|{_currentVersion}";
            if (!forcePush
                && string.Equals(_lastFailedPeerKey, failKey, StringComparison.OrdinalIgnoreCase)
                && _lastFailedPeerUtc.HasValue
                && DateTimeOffset.UtcNow - _lastFailedPeerUtc.Value < FailedTagCooldown)
            {
                string cooledMsg = $"{serverLabel} push of v{_currentVersion} paused after earlier failure — click [ SYNC SERVER PC ] to retry.";
                UpdatePeerSyncStatus(cooledMsg);
                return new PeerUpdateSyncResult(false, false, false, false, _currentVersion, remoteVer, serverLabel, cooledMsg);
            }

            UpdatePeerSyncStatus($"Packaging Oflo v{_currentVersion} for {serverLabel}...");
            tempBundleDir = Path.Combine(Path.GetTempPath(), $"oflo-peer-bundle-{_currentVersion}-{Guid.NewGuid():N}");
            string zipPath = Path.Combine(tempBundleDir, DefaultAssetName);
            var bundle = await BuildLocalUpdateBundleZipAsync(zipPath, ct: ct).ConfigureAwait(false);

            UpdatePeerSyncStatus($"Pushing Oflo v{_currentVersion} ({bundle.SizeBytes / (1024.0 * 1024.0):0.0} MB) to {serverLabel} over LAN...");
            var pushRes = await _controlClient.PushUpdateArchiveAsync(
                zipPath: bundle.ZipPath,
                targetVersion: _currentVersion,
                sha256Hex: bundle.Sha256Hex,
                force: forcePush,
                hostIpOverride: hostIp,
                monitorPortOverride: monitorPort,
                ct: ct).ConfigureAwait(false);

            if (!pushRes.Ok || pushRes.Data == null || !pushRes.Data.Ok)
            {
                _lastFailedPeerKey = failKey;
                _lastFailedPeerUtc = DateTimeOffset.UtcNow;
                string err = !string.IsNullOrWhiteSpace(pushRes.Data?.Message)
                    ? pushRes.Data.Message
                    : (!string.IsNullOrWhiteSpace(pushRes.Error) ? pushRes.Error : $"HTTP {pushRes.StatusCode}");
                string failMsg = $"Server PC update push failed ({serverLabel}): {err}";
                UpdatePeerSyncStatus(failMsg);
                return new PeerUpdateSyncResult(false, true, false, false, _currentVersion, remoteVer, serverLabel, failMsg);
            }

            _lastFailedPeerKey = "";
            _lastFailedPeerUtc = null;
            if (pushRes.Data.Deferred)
            {
                string defMsg = $"{serverLabel} deferred v{_currentVersion} while LoRA training is active.";
                UpdatePeerSyncStatus(defMsg);
                return new PeerUpdateSyncResult(true, true, false, true, _currentVersion, remoteVer, serverLabel, defMsg);
            }

            LastSyncedPeerHost = serverLabel;
            LastSyncedPeerVersion = _currentVersion;
            string okMsg = pushRes.Data.RestartInitiated
                ? $"Pushed Oflo v{_currentVersion} to {serverLabel} — Server PC is restarting with the update."
                : (!string.IsNullOrWhiteSpace(pushRes.Data.Message) ? pushRes.Data.Message : $"{serverLabel} synced on v{_currentVersion}.");
            UpdatePeerSyncStatus(okMsg);
            return new PeerUpdateSyncResult(true, true, pushRes.Data.RestartInitiated, false, _currentVersion, _currentVersion, serverLabel, okMsg);
        }
        catch (Exception ex)
        {
            string errMsg = $"Server PC sync error ({serverLabel}): {ex.Message}";
            UpdatePeerSyncStatus(errMsg);
            return new PeerUpdateSyncResult(false, false, false, false, _currentVersion, "", serverLabel, errMsg);
        }
        finally
        {
            if (!string.IsNullOrWhiteSpace(tempBundleDir))
            {
                try { if (Directory.Exists(tempBundleDir)) Directory.Delete(tempBundleDir, recursive: true); } catch { }
            }
            _peerSyncGate.Release();
        }
    }

    /// <summary>
    /// Automatically discovers paired standalone OfloNode cluster PCs from the active cluster daemon
    /// (:11438/oflo/cluster/status) and pushes the latest verified <c>oflo-node-win-x64.zip</c> over LAN/Ethernet
    /// whenever a paired node is running an older version or mismatched SHA-256 (works even if the cluster PC has zero internet).
    /// </summary>
    public async Task<int> SyncPairedClusterNodesUpdateAsync(bool forcePush = false, CancellationToken ct = default)
    {
        if (_disposed || _configStore == null || _controlClient == null)
            return 0;

        int pushedCount = 0;
        try
        {
            var cfg = _configStore.Load();
            if (cfg.Role != OfloRole.Cluster && cfg.Role != OfloRole.Host)
                return 0;

            var secrets = _configStore.LoadSecrets();
            bool isServer = cfg.Role == OfloRole.Host || OfloConfigStore.IsClusterServer(cfg);
            string token = isServer
                ? (secrets.HostAuthToken ?? "").Trim()
                : (!string.IsNullOrWhiteSpace(secrets.PairedHostToken) ? secrets.PairedHostToken.Trim() : (secrets.HostAuthToken ?? "").Trim());
            if (string.IsNullOrWhiteSpace(token))
                return 0;

            string coordIp = isServer ? "127.0.0.1" : (cfg.LanHost?.Ip ?? "").Trim();
            if (string.IsNullOrWhiteSpace(coordIp))
                return 0;

            var peerIps = await DiscoverPairedClusterNodeIpsAsync(coordIp, 11438, token, ct).ConfigureAwait(false);
            if (peerIps.Count == 0)
                return 0;

            var candidateNodes = new List<(string Ip, OfloNodeUpdateStatusResponse Status)>();
            foreach (string ip in peerIps)
            {
                var st = await _controlClient.GetNodeUpdateStatusAsync(ip, 11438, token, ct).ConfigureAwait(false);
                if (st.Ok && st.Data != null && st.Data.StandaloneNode && !st.Data.Updating)
                {
                    candidateNodes.Add((ip, st.Data));
                }
            }
            if (candidateNodes.Count == 0)
                return 0;

            var (nodeZipPath, nodeZipVer, nodeZipSha) = await ResolveOrCacheNodeUpdateZipAsync(ct).ConfigureAwait(false);
            if (string.IsNullOrWhiteSpace(nodeZipPath) || !File.Exists(nodeZipPath) || string.IsNullOrWhiteSpace(nodeZipSha))
                return 0;

            foreach (var (ip, remote) in candidateNodes)
            {
                string remoteVer = NormalizeSemVer(remote.AppVersion);
                bool versionNewer = IsNewerVersion(nodeZipVer, remoteVer);
                bool shaChanged = !string.IsNullOrWhiteSpace(remote.InstalledSha256)
                    && !nodeZipSha.Equals(remote.InstalledSha256.Trim(), StringComparison.OrdinalIgnoreCase)
                    && !IsNewerVersion(remoteVer, nodeZipVer);
                bool unrecordedSha = string.IsNullOrWhiteSpace(remote.InstalledSha256)
                    && (versionNewer || forcePush);

                if (!forcePush && !versionNewer && !shaChanged && !unrecordedSha)
                    continue;

                var pushRes = await _controlClient.PushNodeUpdateArchiveAsync(
                    zipPath: nodeZipPath,
                    targetVersion: nodeZipVer,
                    sha256Hex: nodeZipSha,
                    peerIp: ip,
                    clusterPort: 11438,
                    force: forcePush,
                    bearerTokenOverride: token,
                    ct: ct).ConfigureAwait(false);
                if (pushRes.Ok && pushRes.Data != null && pushRes.Data.Ok && pushRes.Data.RestartInitiated)
                    pushedCount++;
            }
        }
        catch { }
        return pushedCount;
    }

    private async Task<List<string>> DiscoverPairedClusterNodeIpsAsync(
        string coordIp,
        int clusterPort,
        string bearerToken,
        CancellationToken ct)
    {
        var ips = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        try
        {
            using var req = new HttpRequestMessage(HttpMethod.Get, $"http://{coordIp}:{clusterPort}/oflo/cluster/status");
            req.Headers.TryAddWithoutValidation("Authorization", $"Bearer {bearerToken}");
            using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            cts.CancelAfter(TimeSpan.FromSeconds(3));
            using var resp = await _http.SendAsync(req, cts.Token).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode) return new List<string>();
            using var doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync(cts.Token).ConfigureAwait(false));
            var root = doc.RootElement;

            void TryAddIp(string? raw)
            {
                string ip = (raw ?? "").Trim();
                if (string.IsNullOrWhiteSpace(ip)
                    || ip.Equals("127.0.0.1", StringComparison.Ordinal)
                    || ip.Equals("::1", StringComparison.Ordinal)
                    || ip.Equals("localhost", StringComparison.OrdinalIgnoreCase))
                    return;
                ips.Add(ip);
            }

            if (root.TryGetProperty("peers", out var peersEl) && peersEl.ValueKind == JsonValueKind.Array)
            {
                foreach (var p in peersEl.EnumerateArray())
                {
                    if (p.TryGetProperty("online", out var onEl) && onEl.ValueKind == JsonValueKind.False)
                        continue;
                    if (p.TryGetProperty("preferredIp", out var pip)) TryAddIp(pip.GetString());
                    else if (p.TryGetProperty("ip", out var ipEl)) TryAddIp(ipEl.GetString());
                }
            }
            if (root.TryGetProperty("leases", out var leasesEl) && leasesEl.ValueKind == JsonValueKind.Array)
            {
                foreach (var l in leasesEl.EnumerateArray())
                {
                    if (l.TryGetProperty("endpointIp", out var ep)) TryAddIp(ep.GetString());
                    else if (l.TryGetProperty("preferredIp", out var pip)) TryAddIp(pip.GetString());
                }
            }
        }
        catch { }
        return ips.ToList();
    }

    private async Task<(string ZipPath, string Version, string Sha256)> ResolveOrCacheNodeUpdateZipAsync(CancellationToken ct)
    {
        // 1. Prefer fresh local release-dist archive from this build/checkout if available
        string? installRoot = DeriveInstallRootFromExe(Environment.ProcessPath);
        if (!string.IsNullOrWhiteSpace(installRoot))
        {
            string localReleaseZip = Path.Combine(installRoot, "release-dist", $"v{_currentVersion}", "oflo-node-win-x64.zip");
            if (File.Exists(localReleaseZip) && new FileInfo(localReleaseZip).Length > 1024 * 1024)
            {
                return (localReleaseZip, _currentVersion, ComputeFileSha256Safe(localReleaseZip));
            }
        }

        // 2. Fall back to cached/downloaded official GitHub Release oflo-node-win-x64.zip
        try
        {
            string cacheDir = Path.Combine(_stateDir, "node-update-cache");
            Directory.CreateDirectory(cacheDir);

            string? webLatestUrl = TryDeriveGitHubWebLatestUrl(_releaseApiUrl);
            string tag = $"v{_currentVersion}";
            string dlUrl = $"https://github.com/robloxbot012-wq/Oflo/releases/download/{tag}/oflo-node-win-x64.zip";
            string sumsUrl = $"https://github.com/robloxbot012-wq/Oflo/releases/download/{tag}/SHA256SUMS.txt";

            if (!string.IsNullOrWhiteSpace(webLatestUrl))
            {
                string repoBase = webLatestUrl[..webLatestUrl.IndexOf("/releases/latest", StringComparison.OrdinalIgnoreCase)];
                using var req = new HttpRequestMessage(HttpMethod.Get, webLatestUrl);
                req.Headers.TryAddWithoutValidation("User-Agent", $"Oflo/{_currentVersion}");
                using var resp = await _http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
                string finalUrl = resp.RequestMessage?.RequestUri?.ToString() ?? "";
                var m = Regex.Match(finalUrl, @"/releases/tag/([^/?#]+)", RegexOptions.IgnoreCase);
                if (m.Success)
                {
                    tag = Uri.UnescapeDataString(m.Groups[1].Value).Trim();
                    string esc = Uri.EscapeDataString(tag);
                    dlUrl = $"{repoBase}/releases/download/{esc}/oflo-node-win-x64.zip";
                    sumsUrl = $"{repoBase}/releases/download/{esc}/SHA256SUMS.txt";
                }
            }

            string targetVer = NormalizeSemVer(tag);
            if (targetVer == "0.0.0") targetVer = _currentVersion;

            string expectedSha = "";
            try
            {
                using var sr = new HttpRequestMessage(HttpMethod.Get, sumsUrl);
                sr.Headers.TryAddWithoutValidation("User-Agent", $"Oflo/{_currentVersion}");
                using var sresp = await _http.SendAsync(sr, ct).ConfigureAwait(false);
                if (sresp.IsSuccessStatusCode)
                {
                    string body = await sresp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
                    foreach (string line in body.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries))
                    {
                        var parts = line.Trim().Split(new[] { ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries);
                        if (parts.Length >= 2 && parts[^1].TrimStart('*').Equals("oflo-node-win-x64.zip", StringComparison.OrdinalIgnoreCase))
                        {
                            expectedSha = parts[0].Trim().ToLowerInvariant();
                            break;
                        }
                    }
                }
            }
            catch { }

            string cachedZip = Path.Combine(cacheDir, $"oflo-node-win-x64-{targetVer}.zip");
            if (File.Exists(cachedZip) && new FileInfo(cachedZip).Length > 1024 * 1024)
            {
                string curSha = ComputeFileSha256Safe(cachedZip);
                if (string.IsNullOrWhiteSpace(expectedSha) || curSha.Equals(expectedSha, StringComparison.OrdinalIgnoreCase))
                    return (cachedZip, targetVer, curSha);
            }

            string tmpZip = cachedZip + $".{Guid.NewGuid():N}.tmp";
            using (var dlReq = new HttpRequestMessage(HttpMethod.Get, dlUrl))
            {
                dlReq.Headers.TryAddWithoutValidation("User-Agent", $"Oflo/{_currentVersion}");
                using var dlResp = await _http.SendAsync(dlReq, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
                if (!dlResp.IsSuccessStatusCode) return ("", "", "");
                await using var net = await dlResp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
                await using var fs = new FileStream(tmpZip, FileMode.Create, FileAccess.Write, FileShare.None, 81920, true);
                await net.CopyToAsync(fs, ct).ConfigureAwait(false);
            }

            string actualSha = ComputeFileSha256Safe(tmpZip);
            if (!string.IsNullOrWhiteSpace(expectedSha) && !actualSha.Equals(expectedSha, StringComparison.OrdinalIgnoreCase))
            {
                try { File.Delete(tmpZip); } catch { }
                return ("", "", "");
            }
            File.Move(tmpZip, cachedZip, overwrite: true);
            return (cachedZip, targetVer, actualSha);
        }
        catch
        {
            return ("", "", "");
        }
    }

    private async Task<AutoUpdateApplyResult> DownloadVerifyAndLaunchApplierAsync(
        ReleaseAssetInfo asset,
        AutoUpdatePersistedState prev,
        bool delayShutdownForHttpReply,
        CancellationToken ct)
    {
        string workDir = Path.Combine(Path.GetTempPath(), $"oflo-autoupdate-{asset.NormalizedVersion}-{Guid.NewGuid():N}");
        string zipPath = Path.Combine(workDir, asset.AssetName);
        string extractDir = Path.Combine(workDir, "extracted");
        Directory.CreateDirectory(extractDir);

        try
        {
            string sizeHint = asset.SizeBytes > 0 ? $" ({asset.SizeBytes / (1024.0 * 1024.0):0.0} MB)" : "";
            Exception? lastDownloadErr = null;
            for (int attempt = 1; attempt <= 3; attempt++)
            {
                ct.ThrowIfCancellationRequested();
                try
                {
                    UpdateStatus(attempt == 1
                        ? $"Downloading Oflo v{asset.NormalizedVersion}{sizeHint}..."
                        : $"Downloading Oflo v{asset.NormalizedVersion}{sizeHint} (retry {attempt}/3)...");
                    using var req = new HttpRequestMessage(HttpMethod.Get, asset.DownloadUrl);
                    req.Headers.TryAddWithoutValidation("User-Agent", $"Oflo/{_currentVersion}");
                    using var resp = await _http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
                    if (!resp.IsSuccessStatusCode)
                        throw new InvalidOperationException($"Download returned HTTP {(int)resp.StatusCode}.");

                    await using var netStream = await resp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
                    await using var fileStream = new FileStream(zipPath, FileMode.Create, FileAccess.Write, FileShare.None, 81920, true);
                    await netStream.CopyToAsync(fileStream, ct).ConfigureAwait(false);
                    await fileStream.FlushAsync(ct).ConfigureAwait(false);
                    lastDownloadErr = null;
                    break;
                }
                catch (Exception ex) when (attempt < 3 && !ct.IsCancellationRequested)
                {
                    lastDownloadErr = ex;
                    await Task.Delay(1500 * attempt, ct).ConfigureAwait(false);
                }
            }
            if (lastDownloadErr != null)
                throw lastDownloadErr;

            return await VerifyExtractAndLaunchApplierAsync(
                workDir: workDir,
                zipPath: zipPath,
                extractDir: extractDir,
                targetVersion: asset.NormalizedVersion,
                tagName: asset.TagName,
                prev: prev,
                sourceLabel: "GitHub Releases",
                delayShutdownForHttpReply: delayShutdownForHttpReply,
                ct: ct).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            string err = $"Auto-update to v{asset.NormalizedVersion} failed: {ex.Message}";
            SaveState(prev with
            {
                LastCheckedUtc = DateTimeOffset.UtcNow,
                LastFailedTag = asset.TagName,
                LastFailedUtc = DateTimeOffset.UtcNow,
                LastStatus = err
            });
            UpdateStatus(err);
            try { if (Directory.Exists(workDir)) Directory.Delete(workDir, recursive: true); } catch { }
            return new AutoUpdateApplyResult(false, false, err, asset.NormalizedVersion);
        }
    }

    private async Task<AutoUpdateApplyResult> VerifyExtractAndLaunchApplierAsync(
        string workDir,
        string zipPath,
        string extractDir,
        string targetVersion,
        string tagName,
        AutoUpdatePersistedState prev,
        string sourceLabel,
        bool delayShutdownForHttpReply,
        CancellationToken ct)
    {
        try
        {
            UpdateStatus($"Verifying Oflo v{targetVersion} from {sourceLabel}...");
            ExtractZipSafely(zipPath, extractDir);

            string? stagedExe = Directory.EnumerateFiles(extractDir, "Oflo.exe", SearchOption.AllDirectories).FirstOrDefault();
            long minExeBytes = _selfTestRunnerOverride != null ? 1 : (1024 * 1024);
            if (string.IsNullOrWhiteSpace(stagedExe) || new FileInfo(stagedExe).Length < minExeBytes)
                throw new InvalidOperationException("Update archive did not contain a valid Oflo.exe binary.");

            if (_selfTestRunnerOverride != null)
            {
                bool stOk = await _selfTestRunnerOverride(stagedExe, ct).ConfigureAwait(false);
                if (!stOk)
                    throw new InvalidOperationException("Staged Oflo.exe verification failed.");
            }
            else
            {
                // Run fast, 100% headless --verify-update first (avoids WPF window creation on headless/RDP
                // Server PCs and handles Defender cold-start scans cleanly with a 90s timeout + stderr capture).
                // Automatically falls back to --self-test if verifying a pre-v2.4.1 archive.
                string verifyFlag = IsNewerVersion(targetVersion, "2.4.0") ? "--verify-update" : "--self-test";
                var (ok, exitCode, detail) = await RunStagedVerificationAsync(stagedExe, verifyFlag, extractDir, timeoutMs: 90_000, ct).ConfigureAwait(false);
                if (!ok)
                {
                    string extra = string.IsNullOrWhiteSpace(detail) ? "" : $": {detail}";
                    throw new InvalidOperationException($"Staged Oflo.exe {verifyFlag} failed (exit {exitCode}){extra}");
                }
            }

            string? runningExe = !string.IsNullOrWhiteSpace(_runningExePathOverride)
                ? _runningExePathOverride
                : Environment.ProcessPath;
            string defaultHomeExe = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                "Offload",
                "dist",
                "Oflo.exe");
            var shortcutTargets = _applierLauncherOverride != null
                ? Array.Empty<string>()
                : DiscoverPinnedOfloShortcutTargets();
            var targets = CollectTargetExePaths(runningExe, shortcutTargets, defaultHomeExe);
            if (targets.Count == 0)
                throw new InvalidOperationException("Could not resolve an Oflo.exe target path to overwrite.");

            string primaryExe = targets[0];
            string primaryRoot = DeriveInstallRootFromExe(primaryExe)
                ?? Path.GetDirectoryName(primaryExe)
                ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "Offload");

            string localAideBinDir = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                "local-aide",
                "bin");
            bool startedMinimized = Environment.GetCommandLineArgs()
                .Any(a => a.Equals("--minimized", StringComparison.OrdinalIgnoreCase));

            string scriptPath = Path.Combine(workDir, "apply-oflo-update.ps1");
            string targetsJson = JsonSerializer.Serialize(targets);
            string scriptText = BuildApplyUpdatePowerShellScript(
                Environment.ProcessId,
                extractDir,
                primaryExe,
                primaryRoot,
                localAideBinDir,
                targetsJson,
                targetVersion,
                startedMinimized,
                workDir);
            File.WriteAllText(scriptPath, scriptText, new UTF8Encoding(false));

            SaveState(new AutoUpdatePersistedState(
                LastCheckedUtc: DateTimeOffset.UtcNow,
                LastAppliedTag: tagName,
                LastFailedTag: "",
                LastFailedUtc: null,
                LastStatus: $"Auto-updated taskbar app to v{targetVersion} ({sourceLabel})"));
            UpdateStatus($"Applying Oflo v{targetVersion} to {targets.Count} pinned target(s) and restarting...");

            if (_applierLauncherOverride != null)
            {
                _applierLauncherOverride(scriptPath, scriptText);
            }
            else
            {
                var applyPsi = new ProcessStartInfo
                {
                    FileName = "powershell",
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    WindowStyle = ProcessWindowStyle.Hidden
                };
                applyPsi.ArgumentList.Add("-NoProfile");
                applyPsi.ArgumentList.Add("-ExecutionPolicy");
                applyPsi.ArgumentList.Add("Bypass");
                applyPsi.ArgumentList.Add("-File");
                applyPsi.ArgumentList.Add(scriptPath);
                Process.Start(applyPsi);
            }

            if (delayShutdownForHttpReply)
            {
                _ = Task.Run(async () =>
                {
                    try { await Task.Delay(450).ConfigureAwait(false); } catch { }
                    try { _requestAppShutdown(); } catch { }
                });
            }
            else
            {
                _requestAppShutdown();
            }

            return new AutoUpdateApplyResult(
                true,
                true,
                $"Installing Oflo v{targetVersion} ({sourceLabel}) onto taskbar-pinned app and restarting...",
                targetVersion,
                targets);
        }
        catch (Exception ex)
        {
            string err = $"Auto-update to v{targetVersion} ({sourceLabel}) failed: {ex.Message}";
            SaveState(prev with
            {
                LastCheckedUtc = DateTimeOffset.UtcNow,
                LastFailedTag = tagName,
                LastFailedUtc = DateTimeOffset.UtcNow,
                LastStatus = err
            });
            UpdateStatus(err);
            try { if (Directory.Exists(workDir)) Directory.Delete(workDir, recursive: true); } catch { }
            return new AutoUpdateApplyResult(false, false, err, targetVersion);
        }
    }

    private static async Task<(bool Ok, int ExitCode, string Detail)> RunStagedVerificationAsync(
        string stagedExe,
        string flag,
        string extractDir,
        int timeoutMs,
        CancellationToken ct)
    {
        var psi = new ProcessStartInfo
        {
            FileName = stagedExe,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardError = true,
            RedirectStandardOutput = true,
            WorkingDirectory = Path.GetDirectoryName(stagedExe) ?? extractDir
        };
        psi.ArgumentList.Add(flag);

        using var proc = Process.Start(psi);
        if (proc == null)
            return (false, -1, $"Could not launch staged Oflo.exe {flag}.");

        var stderrTask = proc.StandardError.ReadToEndAsync();
        var stdoutTask = proc.StandardOutput.ReadToEndAsync();

        bool exited = await Task.Run(() => proc.WaitForExit(timeoutMs), ct).ConfigureAwait(false);
        if (!exited)
        {
            try { proc.Kill(entireProcessTree: true); } catch { }
            return (false, -2, $"timed out after {timeoutMs / 1000}s (antivirus scan or busy disk)");
        }

        string stderr = "";
        try { stderr = (await stderrTask.ConfigureAwait(false)).Trim(); } catch { }
        try { _ = await stdoutTask.ConfigureAwait(false); } catch { }

        if (proc.ExitCode == 0)
            return (true, 0, "");

        string firstLine = stderr.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries).FirstOrDefault() ?? "";
        if (firstLine.Length > 240) firstLine = firstLine[..240];
        return (false, proc.ExitCode, firstLine);
    }

    internal static string BuildApplyUpdatePowerShellScript(
        int parentPid,
        string extractDir,
        string primaryExe,
        string primaryRoot,
        string localAideBinDir,
        string targetsJson,
        string newVersion,
        bool relaunchMinimized,
        string cleanupDir)
    {
        static string Q(string s) => "'" + (s ?? "").Replace("'", "''") + "'";
        string relaunchArgs = relaunchMinimized ? "'--minimized'" : "$null";
        return $@"
$ErrorActionPreference = 'Continue'
$parentPid = {parentPid}
$extractDir = {Q(extractDir)}
$primaryExe = {Q(primaryExe)}
$primaryRoot = {Q(primaryRoot)}
$localAideBinDir = {Q(localAideBinDir)}
$newVersion = {Q(newVersion)}
$cleanupDir = {Q(cleanupDir)}
$targets = @((ConvertFrom-Json {Q(targetsJson)}))
$stateDir = Join-Path $env:USERPROFILE 'local-aide\state'
$logPath = Join-Path $stateDir 'autoupdate-apply.log'
try {{ New-Item -ItemType Directory -Path $stateDir -Force | Out-Null }} catch {{ }}

function Write-ApplyLog([string]$msg) {{
    try {{
        $line = ""[$([DateTimeOffset]::UtcNow.ToString('o'))] $msg""
        Add-Content -LiteralPath $logPath -Value $line -Encoding UTF8 -ErrorAction SilentlyContinue
    }} catch {{ }}
}}

Write-ApplyLog ""Starting apply to v$newVersion (parentPid=$parentPid, primaryExe=$primaryExe, targets=$($targets.Count))""

# 1. Wait cleanly for the running Oflo.exe process to exit, then force-stop lingering UI processes.
# Preserve jstack-router / llama-server across C#-only UI updates when staged jstack-router.exe hash matches!
$stagedRouterExe = Get-ChildItem -LiteralPath $extractDir -Filter 'jstack-router.exe' -Recurse -File | Select-Object -First 1
$installedRouterExe = Join-Path $localAideBinDir 'jstack-router.exe'
$routerNeedsUpdate = $true
try {{
    if ($stagedRouterExe -and (Test-Path -LiteralPath $installedRouterExe)) {{
        $h1 = (Get-FileHash -LiteralPath $stagedRouterExe.FullName -Algorithm SHA256).Hash
        $h2 = (Get-FileHash -LiteralPath $installedRouterExe -Algorithm SHA256).Hash
        if ($h1 -eq $h2) {{ $routerNeedsUpdate = $false }}
    }}
}} catch {{ }}

for ($i = 0; $i -lt 30; $i++) {{
    if (-not (Get-Process -Id $parentPid -ErrorAction SilentlyContinue)) {{ break }}
    Start-Sleep -Milliseconds 300
}}
$stopEarly = if ($routerNeedsUpdate) {{ @('Oflo','LocalAideMonitor','jstack-router','oflo-verifyd','oflo-node') }} else {{ @('Oflo','LocalAideMonitor','oflo-verifyd','oflo-node') }}
foreach ($p in $stopEarly) {{
    Get-Process -Name $p -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
}}
Start-Sleep -Milliseconds 500

function Copy-WithRetry([string]$src, [string]$dst, [switch]$KillOfloOnLock) {{
    $parent = Split-Path -Parent $dst
    if ($parent -and -not (Test-Path -LiteralPath $parent)) {{ New-Item -ItemType Directory -Path $parent -Force | Out-Null }}
    $tmpDst = ""$dst.updating.$([Guid]::NewGuid().ToString('N').Substring(0,8))""
    for ($a = 1; $a -le 20; $a++) {{
        try {{
            Copy-Item -LiteralPath $src -Destination $tmpDst -Force
            Move-Item -LiteralPath $tmpDst -Destination $dst -Force
            return $true
        }}
        catch {{
            try {{ if (Test-Path -LiteralPath $tmpDst) {{ Remove-Item -LiteralPath $tmpDst -Force -ErrorAction SilentlyContinue }} }} catch {{ }}
            if ($KillOfloOnLock -and ($a % 4 -eq 0)) {{
                foreach ($pn in @('Oflo','LocalAideMonitor')) {{
                    Get-Process -Name $pn -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
                }}
            }}
            if ($a -eq 20) {{
                Write-ApplyLog ""Copy failed after 20 attempts: $src -> $dst ($($_.Exception.Message))""
            }}
            Start-Sleep -Milliseconds 500
        }}
    }}
    return $false
}}

$stagedExe = Get-ChildItem -LiteralPath $extractDir -Filter 'Oflo.exe' -Recurse -File | Select-Object -First 1
$stagedIcon = Get-ChildItem -LiteralPath $extractDir -Filter 'app.ico' -Recurse -File | Select-Object -First 1

# 2. Atomically overwrite EVERY pinned/installed Oflo.exe target and sibling app.ico
if ($stagedExe) {{
    foreach ($t in $targets) {{
        if ([string]::IsNullOrWhiteSpace($t)) {{ continue }}
        $ok = Copy-WithRetry $stagedExe.FullName $t -KillOfloOnLock
        Write-ApplyLog ""Replaced Oflo.exe target $t : ok=$ok""
        if ($stagedIcon) {{
            [void](Copy-WithRetry $stagedIcon.FullName (Join-Path (Split-Path -Parent $t) 'app.ico'))
        }}
    }}
}} else {{
    Write-ApplyLog ""ERROR: No Oflo.exe found under $extractDir""
}}

# 3. Stop running Oflo cluster sidecars (and jstack-router only when updated) and update all Rust binaries
try {{
    Get-CimInstance Win32_Process -Filter ""Name='oflo-mcp.exe'"" -ErrorAction SilentlyContinue |
        Where-Object {{ $_.CommandLine -match '\b(cluster-daemon|worker)\b' }} |
        ForEach-Object {{ Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }}
    $stopRust = if ($routerNeedsUpdate) {{ @('jstack-router','oflo-node','oflo-verifyd') }} else {{ @('oflo-node','oflo-verifyd') }}
    foreach ($pn in $stopRust) {{
        Get-Process -Name $pn -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    }}
    Start-Sleep -Milliseconds 300
}} catch {{ }}
$rustBinNames = @('oflo-mcp.exe','jstack-router.exe','jstack-fast.exe','oflo-verifyd.exe','oflo-node.exe','jstack_graph_engine.dll')
$rustBinDirs = New-Object System.Collections.Generic.List[string]
foreach ($d in @((Join-Path $primaryRoot 'rust\bin'), $localAideBinDir)) {{
    if (-not [string]::IsNullOrWhiteSpace($d) -and -not $rustBinDirs.Contains($d)) {{ [void]$rustBinDirs.Add($d) }}
}}
foreach ($t in $targets) {{
    if ([string]::IsNullOrWhiteSpace($t)) {{ continue }}
    $td = Split-Path -Parent $t
    if (Test-Path -LiteralPath (Join-Path $td 'oflo-mcp.exe')) {{
        if (-not $rustBinDirs.Contains($td)) {{ [void]$rustBinDirs.Add($td) }}
    }}
    $tRoot = if ((Split-Path -Leaf $td) -ieq 'dist') {{ Split-Path -Parent $td }} else {{ $td }}
    $tRustBin = Join-Path $tRoot 'rust\bin'
    if (-not [string]::IsNullOrWhiteSpace($tRustBin) -and -not $rustBinDirs.Contains($tRustBin)) {{
        [void]$rustBinDirs.Add($tRustBin)
    }}
}}
$cfgJsonPath = Join-Path $stateDir 'oflo-config.json'
if (Test-Path -LiteralPath $cfgJsonPath) {{
    try {{
        $cfgObj = Get-Content -LiteralPath $cfgJsonPath -Raw | ConvertFrom-Json
        if ($cfgObj.paths -and $cfgObj.paths.repoRoot) {{
            $cfgRustBin = Join-Path $cfgObj.paths.repoRoot 'rust\bin'
            if (-not $rustBinDirs.Contains($cfgRustBin)) {{ [void]$rustBinDirs.Add($cfgRustBin) }}
        }}
    }} catch {{ }}
}}
foreach ($bn in $rustBinNames) {{
    $src = Get-ChildItem -LiteralPath $extractDir -Filter $bn -Recurse -File | Select-Object -First 1
    if ($src) {{
        foreach ($dstDir in $rustBinDirs) {{
            $okBin = Copy-WithRetry $src.FullName (Join-Path $dstDir $bn)
            if ($bn -eq 'oflo-mcp.exe') {{
                Write-ApplyLog ""Updated $bn -> $dstDir : ok=$okBin""
            }}
        }}
    }}
}}

# 4. Update harnesses.json, scripts, server-mode, and cluster training helpers
$harnesses = Get-ChildItem -LiteralPath $extractDir -Filter 'harnesses.json' -Recurse -File | Select-Object -First 1
if ($harnesses) {{ [void](Copy-WithRetry $harnesses.FullName (Join-Path $primaryRoot 'harnesses.json')) }}

foreach ($sn in @('build-oflo.ps1','build-oflo-node.ps1','build-rust.ps1','register-startup.ps1','reset-server-backend.ps1','install-dependencies.ps1','package-github-release.ps1')) {{
    $sf = Get-ChildItem -LiteralPath $extractDir -Filter $sn -Recurse -File | Select-Object -First 1
    if ($sf) {{ [void](Copy-WithRetry $sf.FullName (Join-Path $primaryRoot (Join-Path 'scripts' $sn))) }}
}}
foreach ($rd in @('Install-Oflo-Dependencies.bat','DEPENDENCIES.md')) {{
    $rf = Get-ChildItem -LiteralPath $extractDir -Filter $rd -Recurse -File | Select-Object -First 1
    if ($rf) {{ [void](Copy-WithRetry $rf.FullName (Join-Path $primaryRoot $rd)) }}
}}

$smEntry = Get-ChildItem -LiteralPath $extractDir -Filter 'server-mode.ps1' -Recurse -File | Select-Object -First 1
if ($smEntry) {{
    $smSrcDir = $smEntry.DirectoryName
    $smDstDir = Join-Path $primaryRoot 'server-mode'
    New-Item -ItemType Directory -Path $smDstDir -Force | Out-Null
    Get-ChildItem -LiteralPath $smSrcDir | ForEach-Object {{
        Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $smDstDir $_.Name) -Recurse -Force -ErrorAction SilentlyContinue
    }}
}}

$engEntry = Get-ChildItem -LiteralPath $extractDir -Filter 'switch-engine.mjs' -Recurse -File | Select-Object -First 1
if ($engEntry) {{
    $engDstDir = Join-Path $primaryRoot 'local-aide\engine'
    New-Item -ItemType Directory -Path $engDstDir -Force | Out-Null
    Get-ChildItem -LiteralPath $engEntry.DirectoryName | ForEach-Object {{
        Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $engDstDir $_.Name) -Recurse -Force -ErrorAction SilentlyContinue
    }}
}}

# 4b. Install missing ggml-rpc & OpenMP runtime files (fast zero-spawn copy; never blocks Oflo.exe relaunch)
$rpcStageDir = Join-Path $extractDir 'engine-runtime'
if (Test-Path -LiteralPath $rpcStageDir) {{
    $userEngineDir = Join-Path $env:USERPROFILE 'local-aide\engine'
    $rpcDstDirs = @($userEngineDir)
    foreach ($sub in @('cuda_v13','cuda_v12')) {{
        $subPath = Join-Path $userEngineDir $sub
        if (Test-Path -LiteralPath $subPath) {{ $rpcDstDirs += $subPath }}
    }}
    foreach ($dstDir in $rpcDstDirs) {{
        if (-not (Test-Path -LiteralPath $dstDir)) {{ continue }}
        foreach ($rf in Get-ChildItem -LiteralPath $rpcStageDir -File) {{
            $isRpcHelper = $rf.Name -in @('ggml-rpc.dll','rpc-server.exe','ggml-rpc-server.exe','libomp.dll')
            if (-not $isRpcHelper) {{ continue }}
            $dstFile = Join-Path $dstDir $rf.Name
            if (-not (Test-Path -LiteralPath $dstFile)) {{
                $okRpc = Copy-WithRetry $rf.FullName $dstFile
                Write-ApplyLog ""Synced engine-runtime $($rf.Name) -> $dstDir : ok=$okRpc""
            }}
        }}
    }}
}}

$tsEntry = Get-ChildItem -LiteralPath $extractDir -Filter 'cluster_trainer.py' -Recurse -File | Select-Object -First 1
if ($tsEntry) {{
    $tsSrcDir = $tsEntry.DirectoryName
    $tsDstDir = Join-Path $primaryRoot 'local-aide\training-staging'
    New-Item -ItemType Directory -Path $tsDstDir -Force | Out-Null
    Get-ChildItem -LiteralPath $tsSrcDir | Where-Object {{ $_.Name -notin @('.venv','__pycache__','tests','logs','state','reports') }} | ForEach-Object {{
        Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $tsDstDir $_.Name) -Recurse -Force -ErrorAction SilentlyContinue
    }}

    $syncFiles = Get-ChildItem -LiteralPath $tsSrcDir -File | Where-Object {{
        $_.Extension -in @('.py','.ps1','.json','.txt') -and $_.Name -notin @('config.json','gold.jsonl')
    }} | ForEach-Object {{ $_.Name }}
    $activeTrainDirs = New-Object 'System.Collections.Generic.List[string]'
    $activeTrainDirs.Add((Join-Path $env:USERPROFILE 'oflo\training'))
    $activeTrainDirs.Add('A:\qwen4-lora')
    try {{
        foreach ($drv in [System.IO.DriveInfo]::GetDrives()) {{
            if ($drv.IsReady -and $drv.DriveType -ne [System.IO.DriveType]::CDRom -and $drv.DriveType -ne [System.IO.DriveType]::NoRootDirectory) {{
                $cand = Join-Path $drv.RootDirectory.FullName 'qwen4-lora'
                if (-not $activeTrainDirs.Contains($cand)) {{ $activeTrainDirs.Add($cand) }}
            }}
        }}
    }} catch {{ }}
    foreach ($tf in $syncFiles) {{
        $tSrcPath = Join-Path $tsSrcDir $tf
        if (-not (Test-Path -LiteralPath $tSrcPath)) {{ continue }}
        foreach ($td in $activeTrainDirs) {{
            if (Test-Path -LiteralPath $td) {{
                [void](Copy-WithRetry $tSrcPath (Join-Path $td $tf))
                $tdScripts = Join-Path $td 'scripts'
                if ($tf -ne 'run-training.ps1' -and (Test-Path -LiteralPath $tdScripts)) {{
                    [void](Copy-WithRetry $tSrcPath (Join-Path $tdScripts $tf))
                }}
            }}
        }}
    }}
}}

$tcCliEntry = Get-ChildItem -LiteralPath $extractDir -Filter 'cli.py' -Recurse -File | Where-Object {{ $_.FullName -match 'training-cluster[\\/]src[\\/]oflo_train[\\/]cli\.py$' }} | Select-Object -First 1
if ($tcCliEntry) {{
    $tcSrcRoot = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $tcCliEntry.FullName))
    $tcTargets = @((Join-Path $primaryRoot 'training-cluster'), (Join-Path $env:USERPROFILE 'local-aide\training-cluster'))
    foreach ($tcDstDir in $tcTargets) {{
        if (-not $tcDstDir) {{ continue }}
        New-Item -ItemType Directory -Path $tcDstDir -Force | Out-Null
        Get-ChildItem -LiteralPath $tcSrcRoot | Where-Object {{ $_.Name -notin @('.venv','venv','__pycache__','.pytest_cache','.git','dist','build') }} | ForEach-Object {{
            Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $tcDstDir $_.Name) -Recurse -Force -ErrorAction SilentlyContinue
        }}
        Write-ApplyLog ""Synced training-cluster -> $tcDstDir""
    }}
}}

# Ensure Windows Firewall allows direct-Ethernet & private-LAN Cluster ports
# scoped strictly to RFC1918 + RFC3927 link-local subnets across -Profile Any (public internet IPs stay blocked).
try {{
    $clusterSubnets = @('10.0.0.0/8','172.16.0.0/12','192.168.0.0/16','169.254.0.0/16')
    $clusterFwRules = @(
        @{{ Name = 'Oflo Router API (11434)'; Port = 11434; Proto = 'TCP' }},
        @{{ Name = 'Oflo Monitor Control (11435)'; Port = 11435; Proto = 'TCP' }},
        @{{ Name = 'Oflo LAN Discovery (11437 UDP)'; Port = 11437; Proto = 'UDP' }},
        @{{ Name = 'Oflo Cluster Control Plane (11438)'; Port = 11438; Proto = 'TCP' }},
        @{{ Name = 'Oflo Cluster Helper Draft (11440)'; Port = 11440; Proto = 'TCP' }},
        @{{ Name = 'Oflo Cluster Slot Guard (11442)'; Port = 11442; Proto = 'TCP' }},
        @{{ Name = 'Oflo Pipeline Rendezvous (29500)'; Port = 29500; Proto = 'TCP' }},
        @{{ Name = 'Oflo Container Tensor Plane (29510)'; Port = 29510; Proto = 'TCP' }},
        @{{ Name = 'Oflo Container Telemetry (29520)'; Port = 29520; Proto = 'TCP' }},
        @{{ Name = 'Oflo Cluster RPC Guard (50052)'; Port = 50052; Proto = 'TCP' }}
    )
    foreach ($cRule in $clusterFwRules) {{
        $existingFw = Get-NetFirewallRule -DisplayName $cRule.Name -ErrorAction SilentlyContinue
        if (-not $existingFw) {{
            New-NetFirewallRule -DisplayName $cRule.Name -Direction Inbound -Action Allow -Protocol $cRule.Proto -LocalPort $cRule.Port -RemoteAddress $clusterSubnets -Profile Any -ErrorAction SilentlyContinue | Out-Null
        }} else {{
            Set-NetFirewallRule -DisplayName $cRule.Name -Profile Any -Action Allow -ErrorAction SilentlyContinue | Out-Null
            $existingFw | Get-NetFirewallAddressFilter -ErrorAction SilentlyContinue | Set-NetFirewallAddressFilter -RemoteAddress $clusterSubnets -ErrorAction SilentlyContinue | Out-Null
        }}
    }}
}} catch {{ }}

# 5. Refresh Windows Taskbar pin, Start Menu, Run key, App Paths, and Uninstall DisplayVersion in place
$primaryDir = Split-Path -Parent $primaryExe
$iconFile = Join-Path $primaryDir 'app.ico'
if (-not (Test-Path -LiteralPath $iconFile)) {{ $iconFile = $primaryExe }}
try {{
    $wsh = New-Object -ComObject WScript.Shell
    $tbDir = Join-Path $env:APPDATA 'Microsoft\Internet Explorer\Quick Launch\User Pinned\TaskBar'
    $smDir = Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs'
    foreach ($dir in @($tbDir, $smDir)) {{
        if (-not (Test-Path -LiteralPath $dir)) {{ continue }}
        Get-ChildItem -LiteralPath $dir -Filter '*.lnk' -ErrorAction SilentlyContinue | ForEach-Object {{
            try {{
                $lnk = $wsh.CreateShortcut($_.FullName)
                if ($_.Name -match '^(Oflo|Offload).*\.lnk$' -or ([System.IO.Path]::GetFileName($lnk.TargetPath) -ieq 'Oflo.exe')) {{
                    $lnk.TargetPath = $primaryExe
                    $lnk.WorkingDirectory = $primaryDir
                    $lnk.IconLocation = ($iconFile + ',0')
                    $lnk.Save()
                }}
            }} catch {{ }}
        }}
    }}
    Set-ItemProperty -Path 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run' -Name 'Oflo' -Value ('""' + $primaryExe + '"" --minimized') -ErrorAction SilentlyContinue
    $uk = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Oflo'
    if (Test-Path -LiteralPath $uk) {{
        Set-ItemProperty -Path $uk -Name 'DisplayVersion' -Value $newVersion -ErrorAction SilentlyContinue
        Set-ItemProperty -Path $uk -Name 'DisplayIcon' -Value ($primaryExe + ',0') -ErrorAction SilentlyContinue
        Set-ItemProperty -Path $uk -Name 'InstallLocation' -Value $primaryDir -ErrorAction SilentlyContinue
    }}
}} catch {{ }}

# 6. Relaunch updated taskbar-pinned Oflo.exe cleanly detached
$relaunchArgs = {relaunchArgs}
if (Test-Path -LiteralPath $primaryExe) {{
    $cmdLine = if ($relaunchArgs) {{ '""' + $primaryExe + '"" ' + $relaunchArgs }} else {{ '""' + $primaryExe + '""' }}
    try {{
        $cim = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{{ CommandLine = $cmdLine; CurrentDirectory = $primaryDir }}
        if ($null -eq $cim -or $cim.ReturnValue -ne 0) {{ throw ""Win32_Process Create returned $($cim.ReturnValue)"" }}
        Write-ApplyLog ""Relaunched via Win32_Process: $cmdLine (pid=$($cim.ProcessId))""
    }} catch {{
        if ($relaunchArgs) {{
            Start-Process -FilePath $primaryExe -ArgumentList $relaunchArgs -WorkingDirectory $primaryDir
        }} else {{
            Start-Process -FilePath $primaryExe -WorkingDirectory $primaryDir
        }}
        Write-ApplyLog ""Relaunched via Start-Process: $cmdLine""
    }}
}}

# 7. Clean up temp staging folder
Start-Sleep -Seconds 2
Remove-Item -LiteralPath $cleanupDir -Recurse -Force -ErrorAction SilentlyContinue
Write-ApplyLog ""Apply complete for v$newVersion""
";
    }

    private AutoUpdatePersistedState LoadState()
    {
        try
        {
            if (File.Exists(_statePath))
            {
                var parsed = JsonSerializer.Deserialize<AutoUpdatePersistedState>(File.ReadAllText(_statePath), JsonOpts);
                if (parsed != null) return parsed;
            }
        }
        catch { }
        return new AutoUpdatePersistedState();
    }

    private void SaveState(AutoUpdatePersistedState state)
    {
        try
        {
            Directory.CreateDirectory(_stateDir);
            string tmp = $"{_statePath}.{Guid.NewGuid():N}.tmp";
            File.WriteAllText(tmp, JsonSerializer.Serialize(state, JsonOpts), new UTF8Encoding(false));
            File.Move(tmp, _statePath, overwrite: true);
        }
        catch { }
    }

    private void UpdateStatus(string message)
    {
        LastStatusMessage = message;
        try { StatusChanged?.Invoke(message); } catch { }
    }

    private void UpdatePeerSyncStatus(string message)
    {
        PeerSyncStatusMessage = message;
        try { PeerSyncStatusChanged?.Invoke(message); } catch { }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        Stop();
        _runGate.Dispose();
        _peerSyncGate.Dispose();
        if (_ownsHttp) _http.Dispose();
    }
}
