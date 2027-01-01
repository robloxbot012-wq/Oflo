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
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

public sealed record ReleaseAssetInfo(
    string TagName,
    string NormalizedVersion,
    string AssetName,
    string DownloadUrl,
    long SizeBytes,
    string HtmlUrl,
    string ChecksumsUrl = "",
    bool IsPrerelease = false);

public readonly record struct SemVerVersion(int Major, int Minor, int Patch, string Prerelease = "")
    : IComparable<SemVerVersion>
{
    public bool IsPrerelease => !string.IsNullOrEmpty(Prerelease);

    public string ToNormalizedString()
        => string.IsNullOrEmpty(Prerelease) ? $"{Major}.{Minor}.{Patch}" : $"{Major}.{Minor}.{Patch}-{Prerelease}";

    public int CompareTo(SemVerVersion other)
    {
        int c = Major.CompareTo(other.Major);
        if (c != 0) return c;
        c = Minor.CompareTo(other.Minor);
        if (c != 0) return c;
        c = Patch.CompareTo(other.Patch);
        if (c != 0) return c;

        bool leftPre = !string.IsNullOrEmpty(Prerelease);
        bool rightPre = !string.IsNullOrEmpty(other.Prerelease);
        if (!leftPre && !rightPre) return 0;
        if (!leftPre) return 1;  // Stable release > prerelease of same Major.Minor.Patch (SemVer 2.0 §11.3)
        if (!rightPre) return -1;

        var leftIds = Prerelease.Split('.');
        var rightIds = other.Prerelease.Split('.');
        int count = Math.Min(leftIds.Length, rightIds.Length);
        for (int i = 0; i < count; i++)
        {
            string l = leftIds[i];
            string r = rightIds[i];
            if (string.Equals(l, r, StringComparison.Ordinal)) continue;

            bool lNum = long.TryParse(l, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out long lv);
            bool rNum = long.TryParse(r, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out long rv);
            if (lNum && rNum)
            {
                int nc = lv.CompareTo(rv);
                if (nc != 0) return nc;
            }
            else if (lNum != rNum)
            {
                // Numeric identifiers always have lower precedence than non-numeric identifiers (SemVer 2.0 §11.4.3)
                return lNum ? -1 : 1;
            }
            else
            {
                int sc = string.CompareOrdinal(l, r);
                if (sc != 0) return sc;
            }
        }
        return leftIds.Length.CompareTo(rightIds.Length);
    }
}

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
    [property: JsonPropertyName("lastStatus")] string LastStatus = "",
    [property: JsonPropertyName("installedAssetSha256")] string InstalledAssetSha256 = "",
    [property: JsonPropertyName("lastFailedSha256")] string LastFailedSha256 = "",
    [property: JsonPropertyName("lastSource")] string LastSource = "",
    [property: JsonPropertyName("installedExeSha256")] string InstalledExeSha256 = "");

/// <summary>
/// Built-in automatic self-updater for Oflo.
/// Polls GitHub Releases (stable and, when opted-in or running a test build, pre-releases) on startup
/// and in the background, verifies SHA-256 digests and runs an isolated <c>Oflo.exe --verify-update</c>,
/// then atomically overwrites the running binary and EVERY Windows Taskbar / Start Menu pinned
/// <c>Oflo.exe</c> copy in place with rollback protection before relaunching.
/// </summary>
public sealed class AutoUpdateService : IDisposable
{
    public const string DefaultReleaseApiUrl = "https://api.github.com/repos/robloxbot012-wq/Oflo/releases/latest";
    public const string DefaultAssetName = "offload-win-x64.zip";
    public const string DefaultNodeAssetName = "oflo-node-win-x64.zip";
    public const string DefaultStrataEngineAssetName = "strata-win-cuda12.zip";
    public const string DefaultChecksumsAssetName = "SHA256SUMS.txt";
    public static readonly TimeSpan InitialDelay = TimeSpan.FromSeconds(8);
    public static readonly TimeSpan PollInterval = TimeSpan.FromMinutes(15);
    public static readonly TimeSpan FailedTagCooldown = TimeSpan.FromHours(2);

    private static readonly Regex SemVerRegex = new(
        @"(?:^|[^0-9A-Za-z])v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?(?:\+[0-9A-Za-z.-]+)?",
        RegexOptions.Compiled);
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
    private readonly object _peerSyncDebounceLock = new();
    private CancellationTokenSource? _peerSyncDebounceCts;
    private readonly Func<bool> _isAutoUpdateEnabled;
    private readonly Func<bool?>? _isPrereleaseEnabled;
    private readonly Func<bool> _isBusyDeferring;
    private readonly Action _requestAppShutdown;
    private readonly string _releaseApiUrl;
    private readonly string _currentVersion;
    private readonly OfloConfigStore? _configStore;
    private readonly OfloControlClient? _controlClient;
    private readonly Func<string, CancellationToken, Task<bool>>? _selfTestRunnerOverride;
    private readonly Action<string, string>? _applierLauncherOverride;
    private readonly string? _runningExePathOverride;
    private readonly Func<string?>? _activeServerIpProvider;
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
    public bool IncludePrereleases => ResolveIncludePrereleases(overrideValue: null);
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
        string? runningExePathOverride = null,
        Func<bool?>? isPrereleaseEnabled = null,
        Func<string?>? activeServerIpProvider = null)
    {
        _stateDir = stateDir ?? throw new ArgumentNullException(nameof(stateDir));
        _statePath = Path.Combine(_stateDir, "autoupdate-state.json");
        _isAutoUpdateEnabled = isAutoUpdateEnabled ?? (() => true);
        _isPrereleaseEnabled = isPrereleaseEnabled;
        _isBusyDeferring = isBusyDeferring ?? (() => false);
        _requestAppShutdown = requestAppShutdown ?? (() => { });
        _configStore = configStore;
        _controlClient = controlClient;
        _selfTestRunnerOverride = selfTestRunnerOverride;
        _applierLauncherOverride = applierLauncherOverride;
        _runningExePathOverride = runningExePathOverride;
        _activeServerIpProvider = activeServerIpProvider;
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
            if (TryParseSemVerFull(info, out _, out string normalized))
                return normalized;
            var ver = asm.GetName().Version;
            if (ver != null && (ver.Major > 0 || ver.Minor > 0 || ver.Build > 0))
                return $"{ver.Major}.{ver.Minor}.{Math.Max(0, ver.Build)}";
        }
        catch { }
        return "8.2.2-test.5";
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

    public static bool TryParseSemVerFull(string? raw, out SemVerVersion parsed, out string normalized)
    {
        parsed = default;
        normalized = "0.0.0";
        if (string.IsNullOrWhiteSpace(raw)) return false;
        var m = SemVerRegex.Match(raw.Trim());
        if (!m.Success) return false;
        if (!int.TryParse(m.Groups[1].Value, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int maj)
            || !int.TryParse(m.Groups[2].Value, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int min)
            || !int.TryParse(m.Groups[3].Value, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int pat))
            return false;
        string pre = m.Groups[4].Success ? m.Groups[4].Value.Trim() : "";
        parsed = new SemVerVersion(maj, min, pat, pre);
        normalized = parsed.ToNormalizedString();
        return true;
    }

    public static bool TryParseSemVer(string? raw, out Version parsed)
    {
        parsed = new Version(0, 0, 0);
        if (!TryParseSemVerFull(raw, out var full, out _)) return false;
        parsed = new Version(full.Major, full.Minor, full.Patch);
        return true;
    }

    public static string NormalizeSemVer(string? raw)
        => TryParseSemVerFull(raw, out _, out string norm) ? norm : "0.0.0";

    public static bool IsPrereleaseVersion(string? raw)
        => TryParseSemVerFull(raw, out var full, out _) && full.IsPrerelease;

    public static int CompareSemVer(string? left, string? right)
    {
        bool okL = TryParseSemVerFull(left, out var l, out _);
        bool okR = TryParseSemVerFull(right, out var r, out _);
        if (!okL && !okR) return 0;
        if (!okL) return -1;
        if (!okR) return 1;
        return l.CompareTo(r);
    }

    public static bool IsNewerVersion(string? remoteVersion, string? currentVersion)
    {
        if (!TryParseSemVerFull(remoteVersion, out var remote, out _)) return false;
        if (!TryParseSemVerFull(currentVersion, out var current, out _)) return false;
        return remote.CompareTo(current) > 0;
    }

    public static bool IsSameOrNewerVersion(string? remoteVersion, string? currentVersion)
    {
        if (!TryParseSemVerFull(remoteVersion, out var remote, out _)) return false;
        if (!TryParseSemVerFull(currentVersion, out var current, out _)) return false;
        return remote.CompareTo(current) >= 0;
    }

    public static string ParseSha256ForAsset(string? sumsText, string assetName)
    {
        if (string.IsNullOrWhiteSpace(sumsText) || string.IsNullOrWhiteSpace(assetName))
            return "";
        foreach (string rawLine in sumsText.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries))
        {
            string line = rawLine.Trim();
            if (line.Length < 65) continue;
            var parts = line.Split(new[] { ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length < 2) continue;
            string hash = parts[0].Trim().ToLowerInvariant();
            string name = parts[^1].Trim().TrimStart('*');
            if (hash.Length == 64 && Regex.IsMatch(hash, "^[0-9a-f]{64}$")
                && name.Equals(assetName, StringComparison.OrdinalIgnoreCase))
            {
                return hash;
            }
        }
        return "";
    }

    internal bool ResolveIncludePrereleases(bool? overrideValue = null)
    {
        if (overrideValue == true)
            return true;

        string? envChannel = Environment.GetEnvironmentVariable("OFLO_UPDATE_CHANNEL")?.Trim();
        if (!string.IsNullOrWhiteSpace(envChannel))
        {
            if (envChannel.Equals("stable", StringComparison.OrdinalIgnoreCase)
                || envChannel.Equals("0", StringComparison.Ordinal)
                || envChannel.Equals("false", StringComparison.OrdinalIgnoreCase))
                return false;
            if (envChannel.Equals("prerelease", StringComparison.OrdinalIgnoreCase)
                || envChannel.Equals("test", StringComparison.OrdinalIgnoreCase)
                || envChannel.Equals("beta", StringComparison.OrdinalIgnoreCase)
                || envChannel.Equals("all", StringComparison.OrdinalIgnoreCase)
                || envChannel.Equals("1", StringComparison.Ordinal)
                || envChannel.Equals("true", StringComparison.OrdinalIgnoreCase))
                return true;
        }

        // Running a pre-release build (e.g. 5.1.0-test.x) must keep tracking pre-releases even when
        // a previous stable 5.0.0 session persisted IncludePrereleaseUpdates = false.
        if (IsPrereleaseVersion(_currentVersion))
            return true;

        if (overrideValue.HasValue)
            return overrideValue.Value;

        bool? configured = _isPrereleaseEnabled?.Invoke();
        if (configured.HasValue)
            return configured.Value;

        return false;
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
        CancellationTokenSource cts;
        lock (_peerSyncDebounceLock)
        {
            if (_disposed) return;
            try { _peerSyncDebounceCts?.Cancel(); } catch { }
            try { _peerSyncDebounceCts?.Dispose(); } catch { }
            _peerSyncDebounceCts = new CancellationTokenSource();
            cts = _peerSyncDebounceCts;
        }
        var ct = cts.Token;
        _ = Task.Run(async () =>
        {
            try
            {
                if (delayMs > 0) await Task.Delay(delayMs, ct).ConfigureAwait(false);
                if (!ct.IsCancellationRequested && !_disposed && _isAutoUpdateEnabled())
                {
                    await SyncPairedServerUpdateAsync(forcePush: false, ct).ConfigureAwait(false);
                    await SyncPairedClusterNodesUpdateAsync(forcePush: false, ct).ConfigureAwait(false);
                }
            }
            catch (OperationCanceledException) { }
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
        lock (_peerSyncDebounceLock)
        {
            try { _peerSyncDebounceCts?.Cancel(); } catch { }
            try { _peerSyncDebounceCts?.Dispose(); } catch { }
            _peerSyncDebounceCts = null;
        }
    }

    internal static string? TryDeriveGitHubRepoSlug(string? apiUrl)
    {
        if (string.IsNullOrWhiteSpace(apiUrl)) return null;
        var m = Regex.Match(
            apiUrl.Trim(),
            @"^https://api\.github\.com/repos/([^/]+/[^/]+)/releases(?:/latest|\?.*)?/?$",
            RegexOptions.IgnoreCase);
        return m.Success ? m.Groups[1].Value : null;
    }

    internal static string ResolveEffectiveReleaseApiUrl(string apiUrl, bool includePrereleases)
    {
        string trimmed = (apiUrl ?? "").Trim();
        if (string.IsNullOrWhiteSpace(trimmed)) return DefaultReleaseApiUrl;
        if (!includePrereleases) return trimmed;
        if (Regex.IsMatch(trimmed, @"/releases/latest/?$", RegexOptions.IgnoreCase))
            return Regex.Replace(trimmed, @"/releases/latest/?$", "/releases?per_page=15", RegexOptions.IgnoreCase);
        return trimmed;
    }

    internal static string? TryDeriveGitHubWebLatestUrl(string? apiUrl)
    {
        string? slug = TryDeriveGitHubRepoSlug(apiUrl);
        return !string.IsNullOrWhiteSpace(slug) ? $"https://github.com/{slug}/releases/latest" : null;
    }

    internal static string? TryDeriveGitHubReleasesAtomUrl(string? apiUrl)
    {
        string? slug = TryDeriveGitHubRepoSlug(apiUrl);
        return !string.IsNullOrWhiteSpace(slug) ? $"https://github.com/{slug}/releases.atom" : null;
    }

    internal static ReleaseAssetInfo? ParseReleaseAssetFromJson(
        string jsonBody,
        string assetName,
        bool includePrereleases,
        out string? fallbackTagWhenAssetMissing)
    {
        fallbackTagWhenAssetMissing = null;
        if (string.IsNullOrWhiteSpace(jsonBody)) return null;
        using var doc = JsonDocument.Parse(jsonBody);
        var root = doc.RootElement;

        static ReleaseAssetInfo? ExtractFromReleaseObject(
            JsonElement relObj,
            string targetAssetName,
            bool allowPrerelease,
            ref string? seenTag)
        {
            if (relObj.ValueKind != JsonValueKind.Object) return null;
            if (relObj.TryGetProperty("draft", out var draftEl) && draftEl.ValueKind == JsonValueKind.True)
                return null;
            bool isPre = relObj.TryGetProperty("prerelease", out var preEl) && preEl.ValueKind == JsonValueKind.True;
            string tag = relObj.TryGetProperty("tag_name", out var tagEl) ? (tagEl.GetString() ?? "") : "";
            string latestNorm = NormalizeSemVer(tag);
            bool tagLooksPre = IsPrereleaseVersion(tag);
            if (!allowPrerelease && (isPre || tagLooksPre))
                return null;
            if (latestNorm == "0.0.0")
                return null;

            seenTag ??= tag;
            string htmlUrl = relObj.TryGetProperty("html_url", out var htmlEl) ? (htmlEl.GetString() ?? "") : "";
            string dlUrl = "";
            string checksumsUrl = "";
            long size = 0;

            if (relObj.TryGetProperty("assets", out var assetsEl) && assetsEl.ValueKind == JsonValueKind.Array)
            {
                foreach (var a in assetsEl.EnumerateArray())
                {
                    string name = a.TryGetProperty("name", out var nEl) ? (nEl.GetString() ?? "") : "";
                    string u = a.TryGetProperty("browser_download_url", out var uEl) ? (uEl.GetString() ?? "") : "";
                    if (string.IsNullOrWhiteSpace(u)) continue;
                    if (name.Equals(targetAssetName, StringComparison.OrdinalIgnoreCase))
                    {
                        dlUrl = u;
                        size = a.TryGetProperty("size", out var sEl) && sEl.TryGetInt64(out var sz) ? sz : 0;
                    }
                    else if (name.Equals(DefaultChecksumsAssetName, StringComparison.OrdinalIgnoreCase))
                    {
                        checksumsUrl = u;
                    }
                }
            }

            if (string.IsNullOrWhiteSpace(dlUrl)) return null;
            return new ReleaseAssetInfo(tag, latestNorm, targetAssetName, dlUrl, size, htmlUrl, checksumsUrl, isPre || tagLooksPre);
        }

        if (root.ValueKind == JsonValueKind.Object)
        {
            string? tag = null;
            var res = ExtractFromReleaseObject(root, assetName, allowPrerelease: true, ref tag);
            fallbackTagWhenAssetMissing = tag;
            return res;
        }

        if (root.ValueKind == JsonValueKind.Array)
        {
            ReleaseAssetInfo? best = null;
            string? highestTag = null;
            foreach (var item in root.EnumerateArray())
            {
                string? itemTag = null;
                var cand = ExtractFromReleaseObject(item, assetName, includePrereleases, ref itemTag);
                if (!string.IsNullOrWhiteSpace(itemTag)
                    && (highestTag == null || CompareSemVer(itemTag, highestTag) > 0))
                {
                    highestTag = itemTag;
                }
                if (cand != null && (best == null || CompareSemVer(cand.NormalizedVersion, best.NormalizedVersion) > 0))
                {
                    best = cand;
                }
            }
            fallbackTagWhenAssetMissing = highestTag;
            return best;
        }

        return null;
    }

    internal static ReleaseAssetInfo? ParseReleaseAssetFromAtomFeed(
        string atomXml,
        string repoBaseUrl,
        string assetName,
        bool includePrereleases)
    {
        if (string.IsNullOrWhiteSpace(atomXml) || string.IsNullOrWhiteSpace(repoBaseUrl)) return null;
        string cleanBase = repoBaseUrl.TrimEnd('/');
        ReleaseAssetInfo? best = null;
        var matches = Regex.Matches(atomXml, @"/releases/tag/([^""'\s<>?#]+)", RegexOptions.IgnoreCase);
        foreach (Match m in matches)
        {
            string tag = Uri.UnescapeDataString(m.Groups[1].Value).Trim();
            string norm = NormalizeSemVer(tag);
            if (norm == "0.0.0") continue;
            bool isPre = IsPrereleaseVersion(tag);
            if (!includePrereleases && isPre) continue;

            if (best == null || CompareSemVer(norm, best.NormalizedVersion) > 0)
            {
                string esc = Uri.EscapeDataString(tag);
                best = new ReleaseAssetInfo(
                    TagName: tag,
                    NormalizedVersion: norm,
                    AssetName: assetName,
                    DownloadUrl: $"{cleanBase}/releases/download/{esc}/{assetName}",
                    SizeBytes: 0,
                    HtmlUrl: $"{cleanBase}/releases/tag/{esc}",
                    ChecksumsUrl: $"{cleanBase}/releases/download/{esc}/{DefaultChecksumsAssetName}",
                    IsPrerelease: isPre);
            }
        }
        return best;
    }

    internal async Task<ReleaseAssetInfo?> TryResolveReleaseViaWebRedirectAsync(
        CancellationToken ct,
        string assetName = DefaultAssetName)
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
            string escTag = Uri.EscapeDataString(tag);
            string dlUrl = $"{repoBase}/releases/download/{escTag}/{assetName}";
            string sumsUrl = $"{repoBase}/releases/download/{escTag}/{DefaultChecksumsAssetName}";
            return new ReleaseAssetInfo(tag, latestNorm, assetName, dlUrl, 0, finalUrl, sumsUrl, IsPrereleaseVersion(tag));
        }
        catch
        {
            return null;
        }
    }

    internal async Task<ReleaseAssetInfo?> TryResolveReleaseViaAtomFeedAsync(
        string assetName,
        bool includePrereleases,
        CancellationToken ct)
    {
        string? atomUrl = TryDeriveGitHubReleasesAtomUrl(_releaseApiUrl);
        if (string.IsNullOrWhiteSpace(atomUrl)) return null;

        try
        {
            using var req = new HttpRequestMessage(HttpMethod.Get, atomUrl);
            req.Headers.TryAddWithoutValidation("User-Agent", $"Oflo/{_currentVersion}");
            using var resp = await _http.SendAsync(req, ct).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode) return null;
            string xml = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            string repoBase = atomUrl[..atomUrl.IndexOf("/releases.atom", StringComparison.OrdinalIgnoreCase)];
            return ParseReleaseAssetFromAtomFeed(xml, repoBase, assetName, includePrereleases);
        }
        catch
        {
            return null;
        }
    }

    internal async Task<ReleaseAssetInfo?> TryResolveReleaseViaWebFallbackAsync(
        string assetName,
        bool includePrereleases,
        CancellationToken ct)
    {
        if (includePrereleases)
        {
            var atomAsset = await TryResolveReleaseViaAtomFeedAsync(assetName, includePrereleases: true, ct).ConfigureAwait(false);
            if (atomAsset != null) return atomAsset;
            return await TryResolveReleaseViaWebRedirectAsync(ct, assetName).ConfigureAwait(false);
        }

        var redirectAsset = await TryResolveReleaseViaWebRedirectAsync(ct, assetName).ConfigureAwait(false);
        if (redirectAsset != null) return redirectAsset;
        return await TryResolveReleaseViaAtomFeedAsync(assetName, includePrereleases: false, ct).ConfigureAwait(false);
    }

    private async Task<string> FetchChecksumsBodyAsync(ReleaseAssetInfo asset, CancellationToken ct)
    {
        if (string.IsNullOrWhiteSpace(asset.ChecksumsUrl)) return "";
        try
        {
            using var shaCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            shaCts.CancelAfter(TimeSpan.FromSeconds(15));
            using var req = new HttpRequestMessage(HttpMethod.Get, asset.ChecksumsUrl);
            req.Headers.TryAddWithoutValidation("User-Agent", $"Oflo/{_currentVersion}");
            using var resp = await _http.SendAsync(req, shaCts.Token).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode) return "";
            return await resp.Content.ReadAsStringAsync(shaCts.Token).ConfigureAwait(false);
        }
        catch
        {
            return "";
        }
    }

    private async Task<string> FetchExpectedAssetSha256Async(ReleaseAssetInfo asset, CancellationToken ct)
    {
        string body = await FetchChecksumsBodyAsync(asset, ct).ConfigureAwait(false);
        return ParseSha256ForAsset(body, asset.AssetName);
    }

    /// <summary>
    /// Validates an extracted Oflo v8.1+ payload contains <c>oflo-engine.exe</c>, <c>oflo-rpc.exe</c>, and <c>fatbins/</c>
    /// without requiring legacy <c>strata/llama-server.exe</c> or <c>strata/ggml-rpc-server.exe</c>.
    /// </summary>
    public static bool ValidateOfloEnginePayload(string rootDir)
    {
        if (string.IsNullOrWhiteSpace(rootDir) || !Directory.Exists(rootDir)) return false;
        bool hasEngine = Directory.EnumerateFiles(rootDir, "oflo-engine.exe", SearchOption.AllDirectories).Any();
        bool hasRpc = Directory.EnumerateFiles(rootDir, "oflo-rpc.exe", SearchOption.AllDirectories).Any();
        bool hasFatbins = Directory.EnumerateDirectories(rootDir, "fatbins", SearchOption.AllDirectories)
            .Any(d => Directory.EnumerateFiles(d, "*.fatbin", SearchOption.AllDirectories).Any());
        return hasEngine && hasRpc && hasFatbins;
    }

    /// <summary>
    /// Verifies and atomically stages a downloaded <c>strata-win-cuda12.zip</c> drop-in into
    /// <c>&lt;engineDir&gt;\strata</c> (preserving stock <c>&lt;engineDir&gt;</c> untouched for automatic fallback).
    /// Returns <c>true</c> when staged cleanly or already up to date.
    /// </summary>
    public static bool StageStrataEngineDropInFromZip(
        string zipPath,
        string expectedSha256,
        string engineDir,
        Action? beforeSwap = null)
    {
        if (string.IsNullOrWhiteSpace(zipPath) || !File.Exists(zipPath) || string.IsNullOrWhiteSpace(engineDir))
            return false;

        string actualSha = ComputeFileSha256Safe(zipPath);
        if (!string.IsNullOrWhiteSpace(expectedSha256)
            && !actualSha.Equals(expectedSha256.Trim(), StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        string strataDir = Path.Combine(engineDir, "strata");
        string markerPath = Path.Combine(strataDir, ".strata-sha256");
        if (File.Exists(markerPath)
            && File.Exists(Path.Combine(strataDir, "llama-server.exe"))
            && File.ReadAllText(markerPath).Trim().Equals(actualSha, StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        string stageDir = Path.Combine(engineDir, $".strata-staging-{Guid.NewGuid():N}");
        string backupDir = Path.Combine(engineDir, $".strata-backup-{Guid.NewGuid():N}");
        try
        {
            ExtractZipSafely(zipPath, stageDir);
            string? stagedLlama = Directory.EnumerateFiles(stageDir, "llama-server.exe", SearchOption.AllDirectories).FirstOrDefault();
            if (string.IsNullOrWhiteSpace(stagedLlama))
                return false;
            string payloadRoot = Path.GetDirectoryName(stagedLlama) ?? stageDir;
            File.WriteAllText(Path.Combine(payloadRoot, ".strata-sha256"), actualSha + Environment.NewLine, Encoding.ASCII);

            Directory.CreateDirectory(engineDir);
            beforeSwap?.Invoke();
            bool movedOld = false;
            if (Directory.Exists(strataDir))
            {
                try
                {
                    Directory.Move(strataDir, backupDir);
                    movedOld = true;
                }
                catch
                {
                    // Active strata binaries in use: leave existing directory intact until next restart.
                    return false;
                }
            }

            try
            {
                Directory.Move(payloadRoot, strataDir);
            }
            catch
            {
                if (movedOld && Directory.Exists(backupDir) && !Directory.Exists(strataDir))
                {
                    try { Directory.Move(backupDir, strataDir); } catch { }
                }
                return false;
            }

            if (movedOld && Directory.Exists(backupDir))
            {
                try { Directory.Delete(backupDir, recursive: true); } catch { }
            }
            return true;
        }
        catch
        {
            return false;
        }
        finally
        {
            if (Directory.Exists(stageDir))
            {
                try { Directory.Delete(stageDir, recursive: true); } catch { }
            }
        }
    }

    private async Task TrySyncStrataEngineDropInAsync(ReleaseAssetInfo mainAsset, string checksumsBody, CancellationToken ct)
    {
        if (string.IsNullOrWhiteSpace(checksumsBody)) return;
        string expectedStrataSha = ParseSha256ForAsset(checksumsBody, DefaultStrataEngineAssetName);
        if (string.IsNullOrWhiteSpace(expectedStrataSha)) return;

        string engineDir = _configStore?.ResolveEngineDir()
            ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "local-aide", "engine");
        string markerPath = Path.Combine(engineDir, "strata", ".strata-sha256");
        if (File.Exists(markerPath)
            && File.Exists(Path.Combine(engineDir, "strata", "llama-server.exe"))
            && File.ReadAllText(markerPath).Trim().Equals(expectedStrataSha, StringComparison.OrdinalIgnoreCase))
        {
            return;
        }

        string baseUrl = mainAsset.DownloadUrl;
        int lastSlash = baseUrl.LastIndexOf('/');
        if (lastSlash <= 0) return;
        string strataUrl = baseUrl[..(lastSlash + 1)] + DefaultStrataEngineAssetName;
        string tmpZip = Path.Combine(Path.GetTempPath(), $"oflo-strata-{Guid.NewGuid():N}.zip");
        try
        {
            using var dlReq = new HttpRequestMessage(HttpMethod.Get, strataUrl);
            dlReq.Headers.TryAddWithoutValidation("User-Agent", $"Oflo/{_currentVersion}");
            using var dlResp = await _http.SendAsync(dlReq, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
            if (!dlResp.IsSuccessStatusCode) return;
            await using (var net = await dlResp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false))
            await using (var fs = new FileStream(tmpZip, FileMode.Create, FileAccess.Write, FileShare.None, 81920, true))
            {
                await net.CopyToAsync(fs, ct).ConfigureAwait(false);
                await fs.FlushAsync(ct).ConfigureAwait(false);
            }
            StageStrataEngineDropInFromZip(tmpZip, expectedStrataSha, engineDir);
        }
        catch { }
        finally
        {
            try { if (File.Exists(tmpZip)) File.Delete(tmpZip); } catch { }
        }
    }

    public async Task<AutoUpdateCheckResult> CheckLatestReleaseAsync(
        CancellationToken ct = default,
        bool? includePrereleasesOverride = null)
    {
        bool includePrereleases = ResolveIncludePrereleases(includePrereleasesOverride);
        string requestUrl = ResolveEffectiveReleaseApiUrl(_releaseApiUrl, includePrereleases);
        try
        {
            using var reqCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            reqCts.CancelAfter(TimeSpan.FromSeconds(15));
            using var req = new HttpRequestMessage(HttpMethod.Get, requestUrl);
            req.Headers.TryAddWithoutValidation("Accept", "application/vnd.github+json");
            req.Headers.TryAddWithoutValidation("User-Agent", $"Oflo/{_currentVersion}");

            using var resp = await _http.SendAsync(req, reqCts.Token).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode)
            {
                // Fallback to rate-limit-free GitHub web redirect / releases.atom feed (handles HTTP 403/429 API limits)
                var fallbackAsset = await TryResolveReleaseViaWebFallbackAsync(DefaultAssetName, includePrereleases, ct).ConfigureAwait(false);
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
            var matched = ParseReleaseAssetFromJson(body, DefaultAssetName, includePrereleases, out string? fallbackTag);
            LastCheckedUtc = DateTimeOffset.UtcNow;

            if (matched == null)
            {
                string tagDisplay = string.IsNullOrWhiteSpace(fallbackTag) ? "latest" : fallbackTag;
                string latestNorm = !string.IsNullOrWhiteSpace(fallbackTag) ? NormalizeSemVer(fallbackTag) : _currentVersion;
                return new AutoUpdateCheckResult(
                    true,
                    false,
                    _currentVersion,
                    latestNorm == "0.0.0" ? _currentVersion : latestNorm,
                    $"Latest release ({tagDisplay}) does not include {DefaultAssetName}.");
            }

            bool newer = IsNewerVersion(matched.NormalizedVersion, _currentVersion);
            string msg = newer
                ? $"Update available: v{matched.NormalizedVersion} (running v{_currentVersion})."
                : $"Up to date (v{_currentVersion}).";
            return new AutoUpdateCheckResult(true, newer, _currentVersion, matched.NormalizedVersion, msg, matched);
        }
        catch (Exception ex)
        {
            var fallbackAsset = await TryResolveReleaseViaWebFallbackAsync(DefaultAssetName, includePrereleases, ct).ConfigureAwait(false);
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
                $"Update check failed: {ex.Message}");
        }
    }

    public async Task<AutoUpdateApplyResult> CheckAndApplyUpdateAsync(
        bool forceManual,
        CancellationToken ct = default,
        bool delayShutdownForHttpReply = false,
        bool? includePrereleasesOverride = null)
    {
        if (_disposed) return new AutoUpdateApplyResult(false, false, "Updater disposed.");
        int waitMs = forceManual ? 3000 : 0;
        if (!await _runGate.WaitAsync(waitMs, ct).ConfigureAwait(false))
            return new AutoUpdateApplyResult(false, false, "An update check is already running.");

        try
        {
            bool includePre = ResolveIncludePrereleases(includePrereleasesOverride);
            string channelLabel = includePre ? "GitHub Releases (incl. test builds)" : "GitHub Releases";
            UpdateStatus($"Checking {channelLabel} for updates (running v{_currentVersion})...");
            var check = await CheckLatestReleaseAsync(ct, includePrereleasesOverride).ConfigureAwait(false);
            var prev = LoadState();

            if (!check.Ok)
            {
                SaveState(prev with { LastCheckedUtc = DateTimeOffset.UtcNow, LastStatus = check.Message });
                UpdateStatus(check.Message);
                return new AutoUpdateApplyResult(false, false, check.Message);
            }

            if (check.Asset == null)
            {
                string upToDate = $"Up to date (v{_currentVersion}) · Taskbar app synced";
                SaveState(prev with { LastCheckedUtc = DateTimeOffset.UtcNow, LastStatus = upToDate });
                UpdateStatus(upToDate);
                return new AutoUpdateApplyResult(true, false, upToDate, _currentVersion);
            }

            string checksumsBody = await FetchChecksumsBodyAsync(check.Asset, ct).ConfigureAwait(false);
            string expectedSha = ParseSha256ForAsset(checksumsBody, check.Asset.AssetName);
            await TrySyncStrataEngineDropInAsync(check.Asset, checksumsBody, ct).ConfigureAwait(false);
            // Strictly restrict same-version hotfix refresh to GitHub Releases so a LAN-pushed
            // build (whose dynamic zip hash never equals GitHub SHA256SUMS.txt) never ping-pongs.
            bool fromLanPush = string.Equals(prev.LastSource, "lan-push", StringComparison.OrdinalIgnoreCase);
            bool sameVersionHotfix = !check.UpdateAvailable
                && !fromLanPush
                && CompareSemVer(check.LatestVersion, _currentVersion) == 0
                && !string.IsNullOrWhiteSpace(expectedSha)
                && !string.IsNullOrWhiteSpace(prev.InstalledAssetSha256)
                && !expectedSha.Equals(prev.InstalledAssetSha256, StringComparison.OrdinalIgnoreCase);

            if (!check.UpdateAvailable && !sameVersionHotfix)
            {
                string upToDate = $"Up to date (v{_currentVersion}) · Taskbar app synced";
                SaveState(prev with { LastCheckedUtc = DateTimeOffset.UtcNow, LastStatus = upToDate });
                UpdateStatus(upToDate);
                return new AutoUpdateApplyResult(true, false, upToDate, _currentVersion);
            }

            // Defense-in-depth against infinite re-apply loops if a release binary forgot to bump its embedded version
            if (!forceManual
                && string.Equals(prev.LastAppliedTag, check.Asset.TagName, StringComparison.OrdinalIgnoreCase)
                && !string.IsNullOrWhiteSpace(expectedSha)
                && string.Equals(prev.InstalledAssetSha256, expectedSha, StringComparison.OrdinalIgnoreCase))
            {
                string alreadyApplied = $"Up to date ({check.Asset.TagName} already applied) · Taskbar app synced";
                SaveState(prev with { LastCheckedUtc = DateTimeOffset.UtcNow, LastStatus = alreadyApplied });
                UpdateStatus(alreadyApplied);
                return new AutoUpdateApplyResult(true, false, alreadyApplied, check.LatestVersion);
            }

            bool sameFailedBuild = !string.IsNullOrWhiteSpace(expectedSha) && !string.IsNullOrWhiteSpace(prev.LastFailedSha256)
                ? string.Equals(prev.LastFailedSha256, expectedSha, StringComparison.OrdinalIgnoreCase)
                : string.Equals(prev.LastFailedTag, check.Asset.TagName, StringComparison.OrdinalIgnoreCase);

            if (!forceManual
                && sameFailedBuild
                && prev.LastFailedUtc.HasValue
                && DateTimeOffset.UtcNow - prev.LastFailedUtc.Value < FailedTagCooldown)
            {
                string cooled = $"v{check.LatestVersion} previously failed verification; retrying later or click [ Check Now ].";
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

            return await DownloadVerifyAndLaunchApplierAsync(
                check.Asset,
                prev,
                delayShutdownForHttpReply,
                expectedSha,
                ct).ConfigureAwait(false);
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
        CancellationToken ct = default,
        string remoteExeSha256 = "")
    {
        if (_disposed) return new AutoUpdateApplyResult(false, false, "Updater disposed.");
        if (string.IsNullOrWhiteSpace(zipPath) || !File.Exists(zipPath))
            return new AutoUpdateApplyResult(false, false, "Staged update archive not found.");

        string normVer = NormalizeSemVer(targetVersion);
        if (normVer == "0.0.0") normVer = _currentVersion;
        string tagName = $"v{normVer}";

        if (!await _runGate.WaitAsync(0, ct).ConfigureAwait(false))
            return new AutoUpdateApplyResult(false, false, "An update is already in progress on this PC.", normVer);

        try
        {
            var prev = LoadState();

            bool alreadyAppliedSameExe = CompareSemVer(normVer, _currentVersion) == 0
                && !string.IsNullOrWhiteSpace(remoteExeSha256)
                && !string.IsNullOrWhiteSpace(prev.InstalledExeSha256)
                && remoteExeSha256.Equals(prev.InstalledExeSha256, StringComparison.OrdinalIgnoreCase);

            bool samePrereleaseRebuild = !alreadyAppliedSameExe
                && IsPrereleaseVersion(normVer)
                && CompareSemVer(normVer, _currentVersion) == 0
                && !string.IsNullOrWhiteSpace(remoteExeSha256)
                && !string.IsNullOrWhiteSpace(RunningExeSha256)
                && !remoteExeSha256.Equals(RunningExeSha256, StringComparison.OrdinalIgnoreCase);

            if (!forceManual && !IsNewerVersion(normVer, _currentVersion) && !samePrereleaseRebuild)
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
                ct: ct,
                updateSource: "lan-push").ConfigureAwait(false);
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

                // 3. Rust binaries (including v8 Blackwell engine + RPC + bench)
                string[] rustBins =
                {
                    "oflo-mcp.exe", "jstack-router.exe", "jstack-fast.exe",
                    "oflo-verifyd.exe", "oflo-engine.exe",
                    "oflo-rpc.exe", "oflo-bench.exe", "jstack_graph_engine.dll"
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

                // 3b. Multi-arch CUDA fatbins (common, sm120, sm100, sm8x) required by ValidateOfloEnginePayload & oflo-engine
                string? fatbinsSrc = new[]
                {
                    Path.Combine(installRoot, "rust", "bin", "fatbins"),
                    Path.Combine(installRoot, "cuda", "build", "fatbins"),
                    Path.Combine(installRoot, "cuda", "fatbins"),
                    Path.Combine(localAideBinDir, "fatbins"),
                    Path.Combine(exeDir, "fatbins")
                }.FirstOrDefault(d => Directory.Exists(d)
                    && Directory.EnumerateFiles(d, "*.fatbin", SearchOption.AllDirectories).Any());
                if (!string.IsNullOrWhiteSpace(fatbinsSrc))
                {
                    foreach (string fb in Directory.EnumerateFiles(fatbinsSrc, "*.fatbin", SearchOption.AllDirectories))
                    {
                        string rel = Path.GetRelativePath(fatbinsSrc, fb);
                        AddFile(archive, fb, $"rust/bin/fatbins/{rel}");
                    }
                }

                // 4. harnesses.json
                string harnessesPath = Path.Combine(installRoot, "harnesses.json");
                if (File.Exists(harnessesPath))
                    AddFile(archive, harnessesPath, "harnesses.json");

                // 5. Core scripts & 1-click dependency installer
                string[] scriptNames =
                {
                    "build-oflo.ps1", "build-rust.ps1",
                    "register-startup.ps1", "reset-server-backend.ps1",
                    "install-dependencies.ps1", "package-github-release.ps1"
                };
                foreach (string sn in scriptNames)
                {
                    string sp = Path.Combine(installRoot, "scripts", sn);
                    if (File.Exists(sp))
                        AddFile(archive, sp, $"scripts/{sn}");
                }
                foreach (string rootDoc in new[] { "Install-Oflo-Dependencies.bat", "DEPENDENCIES.md", "package.json" })
                {
                    string rp = Path.Combine(installRoot, rootDoc);
                    if (File.Exists(rp))
                        AddFile(archive, rp, rootDoc);
                }

                string cliSrc = Path.Combine(installRoot, "bin", "offload.mjs");
                if (File.Exists(cliSrc))
                    AddFile(archive, cliSrc, "bin/offload.mjs");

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

                // 7. Full training-staging pipeline (pure Rust engine binaries ship in rust/bin; zero legacy engine wrappers)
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

                // 7b. Bundled Graphify AST engine (runtime package + metadata)
                string graphifyDir = Path.Combine(installRoot, "graphify");
                if (Directory.Exists(graphifyDir))
                {
                    foreach (string f in Directory.EnumerateFiles(graphifyDir, "*", SearchOption.AllDirectories))
                    {
                        string rel = Path.GetRelativePath(graphifyDir, f);
                        var segs = rel.Split(new[] { Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar }, StringSplitOptions.RemoveEmptyEntries);
                        bool skipGf = segs.Any(s =>
                            s.Equals(".git", StringComparison.OrdinalIgnoreCase)
                            || s.Equals(".venv", StringComparison.OrdinalIgnoreCase)
                            || s.Equals("__pycache__", StringComparison.OrdinalIgnoreCase)
                            || s.Equals(".pytest_cache", StringComparison.OrdinalIgnoreCase)
                            || s.Equals("tests", StringComparison.OrdinalIgnoreCase)
                            || s.Equals("worked", StringComparison.OrdinalIgnoreCase));
                        if (skipGf || f.EndsWith(".pyc", StringComparison.OrdinalIgnoreCase))
                            continue;
                        AddFile(archive, f, $"graphify/{rel.Replace('\\', '/')}");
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

    internal static List<string> BuildOrderedServerCandidateIps(OfloConfig cfg, string? activeIp = null)
    {
        var result = new List<string>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        void TryAdd(string? raw)
        {
            if (string.IsNullOrWhiteSpace(raw)) return;
            LanAddressPolicy.ExtractIpAndOptionalPort(raw.Trim(), out string ip, out _);
            if (string.IsNullOrWhiteSpace(ip)
                || ip.Equals("127.0.0.1", StringComparison.Ordinal)
                || ip.Equals("::1", StringComparison.Ordinal)
                || ip.Equals("localhost", StringComparison.OrdinalIgnoreCase))
                return;
            if (seen.Add(ip))
                result.Add(ip);
        }

        TryAdd(activeIp);
        TryAdd(cfg.LanHost?.Ip);
        if (cfg.Cluster?.ManualPeerIps != null)
        {
            foreach (var peer in cfg.Cluster.ManualPeerIps)
                TryAdd(peer);
        }
        return result;
    }

    /// <summary>
    /// Checks the paired Server PC over LAN/Ethernet (with multi-NIC failover across active/Ethernet/Wi-Fi IPs)
    /// and automatically pushes this Host PC's newer Oflo build directly to it (zero internet required on Server PC).
    /// </summary>
    public async Task<PeerUpdateSyncResult> SyncPairedServerUpdateAsync(bool forcePush = false, CancellationToken ct = default)
    {
        if (_disposed)
            return new PeerUpdateSyncResult(false, false, false, false, _currentVersion, "", "", "Updater disposed.");

        if (_configStore == null || _controlClient == null)
            return new PeerUpdateSyncResult(true, false, false, false, _currentVersion, "", "", "Peer sync not configured.");

        var cfg = _configStore.Load();
        bool isRemoteRole = forcePush
            || cfg.Role == OfloRole.Client
            || (cfg.Role == OfloRole.Cluster && !OfloConfigStore.IsClusterServer(cfg));
        var candidateIps = BuildOrderedServerCandidateIps(cfg, _activeServerIpProvider?.Invoke());
        if (!isRemoteRole || cfg.LanHost == null || candidateIps.Count == 0)
        {
            UpdatePeerSyncStatus("");
            return new PeerUpdateSyncResult(true, false, false, false, _currentVersion, "", "", "No paired Server PC configured.");
        }

        int monitorPort = cfg.LanHost.MonitorPort > 0 ? cfg.LanHost.MonitorPort : LanStatsServer.DefaultPort;
        string primaryHostIp = candidateIps[0];
        string serverLabel = string.IsNullOrWhiteSpace(cfg.LanHost.HostName)
            ? primaryHostIp
            : $"{cfg.LanHost.HostName} ({primaryHostIp})";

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
            string hostIp = primaryHostIp;
            OfloApiResult<OfloUpdateStatusResponse>? statusRes = null;
            string? legacyOldVer = null;

            foreach (string candIp in candidateIps)
            {
                var attempt = await _controlClient.GetServerUpdateStatusAsync(
                    hostIpOverride: candIp,
                    monitorPortOverride: monitorPort,
                    ct: ct).ConfigureAwait(false);

                if (attempt.Ok && attempt.Data != null)
                {
                    hostIp = candIp;
                    statusRes = attempt;
                    break;
                }

                if (attempt.StatusCode == 404)
                {
                    hostIp = candIp;
                    statusRes = attempt;
                    var infoRes = await _controlClient.GetInfoAsync(candIp, monitorPort, ct).ConfigureAwait(false);
                    legacyOldVer = !string.IsNullOrWhiteSpace(infoRes.Data?.AppVersion)
                        ? infoRes.Data.AppVersion
                        : "pre-2.4.0";
                    break;
                }

                statusRes ??= attempt;
                if (attempt.StatusCode is 401 or 403)
                {
                    hostIp = candIp;
                    statusRes = attempt;
                    break;
                }
            }

            serverLabel = string.IsNullOrWhiteSpace(cfg.LanHost.HostName)
                ? hostIp
                : $"{cfg.LanHost.HostName} ({hostIp})";

            if (statusRes == null || !statusRes.Ok || statusRes.Data == null)
            {
                if (statusRes?.StatusCode == 404)
                {
                    string oldVer = legacyOldVer ?? "pre-2.4.0";
                    string legacyMsg = $"{serverLabel} is on {oldVer} (no LAN push endpoint yet) — update Server PC once via GitHub Releases to enable instant Host->Server auto-updates.";
                    UpdatePeerSyncStatus(legacyMsg);
                    return new PeerUpdateSyncResult(false, false, false, false, _currentVersion, oldVer, serverLabel, legacyMsg);
                }

                string offlineMsg = $"{serverLabel} unreachable for update sync ({statusRes?.Error ?? "no response"}).";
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
            bool samePrereleaseRebuild = IsPrereleaseVersion(_currentVersion)
                && CompareSemVer(_currentVersion, remoteVer) == 0
                && !string.IsNullOrWhiteSpace(remote.ExeSha256)
                && !string.IsNullOrWhiteSpace(RunningExeSha256)
                && !remote.ExeSha256.Equals(RunningExeSha256, StringComparison.OrdinalIgnoreCase);

            if (!forcePush && !hostIsNewer && !samePrereleaseRebuild)
            {
                LastSyncedPeerHost = serverLabel;
                LastSyncedPeerVersion = remoteVer;
                string syncedMsg = $"{serverLabel} synced on v{remoteVer}";
                UpdatePeerSyncStatus(syncedMsg);
                return new PeerUpdateSyncResult(true, false, false, false, _currentVersion, remoteVer, serverLabel, syncedMsg);
            }

            string failKey = $"{hostIp}|{_currentVersion}|{RunningExeSha256}";
            if (!forcePush
                && string.Equals(_lastFailedPeerKey, failKey, StringComparison.OrdinalIgnoreCase)
                && _lastFailedPeerUtc.HasValue
                && DateTimeOffset.UtcNow - _lastFailedPeerUtc.Value < FailedTagCooldown)
            {
                string cooledMsg = $"{serverLabel} push of v{_currentVersion} paused after earlier failure — click [ Sync Server ] to retry.";
                UpdatePeerSyncStatus(cooledMsg);
                return new PeerUpdateSyncResult(false, false, false, false, _currentVersion, remoteVer, serverLabel, cooledMsg);
            }

            UpdatePeerSyncStatus($"Packaging Oflo v{_currentVersion} for {serverLabel}...");
            tempBundleDir = Path.Combine(Path.GetTempPath(), $"oflo-peer-bundle-{_currentVersion}-{Guid.NewGuid():N}");
            string zipPath = Path.Combine(tempBundleDir, DefaultAssetName);
            var bundle = await BuildLocalUpdateBundleZipAsync(zipPath, ct: ct).ConfigureAwait(false);

            // Try the reachable IP first, then fail over across any alternate LAN/Wi-Fi candidate IPs on transport failure
            var pushIps = new List<string> { hostIp };
            foreach (string altIp in candidateIps)
            {
                if (!altIp.Equals(hostIp, StringComparison.OrdinalIgnoreCase))
                    pushIps.Add(altIp);
            }

            OfloApiResult<OfloUpdateApplyResponse>? pushRes = null;
            foreach (string pushIp in pushIps)
            {
                string tryLabel = string.IsNullOrWhiteSpace(cfg.LanHost.HostName)
                    ? pushIp
                    : $"{cfg.LanHost.HostName} ({pushIp})";
                UpdatePeerSyncStatus($"Pushing Oflo v{_currentVersion} ({bundle.SizeBytes / (1024.0 * 1024.0):0.0} MB) to {tryLabel} over LAN...");
                pushRes = await _controlClient.PushUpdateArchiveAsync(
                    zipPath: bundle.ZipPath,
                    targetVersion: _currentVersion,
                    sha256Hex: bundle.Sha256Hex,
                    force: forcePush,
                    hostIpOverride: pushIp,
                    monitorPortOverride: monitorPort,
                    exeSha256Hex: RunningExeSha256,
                    ct: ct).ConfigureAwait(false);

                if (pushRes.Ok && pushRes.Data != null && pushRes.Data.Ok)
                {
                    hostIp = pushIp;
                    serverLabel = tryLabel;
                    break;
                }

                // Only fail over on transport/timeout errors; HTTP 4xx/5xx from the peer is authoritative
                if (pushRes.StatusCode != 0 && pushRes.StatusCode != 408)
                    break;
            }

            if (pushRes == null || !pushRes.Ok || pushRes.Data == null || !pushRes.Data.Ok)
            {
                _lastFailedPeerKey = failKey;
                _lastFailedPeerUtc = DateTimeOffset.UtcNow;
                string err = !string.IsNullOrWhiteSpace(pushRes?.Data?.Message)
                    ? pushRes!.Data!.Message
                    : (!string.IsNullOrWhiteSpace(pushRes?.Error) ? pushRes!.Error : $"HTTP {pushRes?.StatusCode ?? 0}");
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

            var coordIps = isServer
                ? new List<string> { "127.0.0.1" }
                : BuildOrderedServerCandidateIps(cfg, _activeServerIpProvider?.Invoke());
            if (coordIps.Count == 0)
                return 0;

            var peerIps = new List<string>();
            foreach (string coordIp in coordIps)
            {
                peerIps = await DiscoverPairedClusterNodeIpsAsync(coordIp, 11438, token, ct).ConfigureAwait(false);
                if (peerIps.Count > 0) break;
            }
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

    internal static List<string> ParseClusterNodeIpsFromStatusJson(string json)
    {
        var ips = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        if (string.IsNullOrWhiteSpace(json)) return new List<string>();

        void TryAddIp(string? raw)
        {
            if (string.IsNullOrWhiteSpace(raw)) return;
            LanAddressPolicy.ExtractIpAndOptionalPort(raw.Trim(), out string ip, out _);
            if (string.IsNullOrWhiteSpace(ip)
                || ip.Equals("127.0.0.1", StringComparison.Ordinal)
                || ip.Equals("::1", StringComparison.Ordinal)
                || ip.Equals("localhost", StringComparison.OrdinalIgnoreCase))
                return;
            ips.Add(ip);
        }

        try
        {
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;

            if (root.TryGetProperty("peers", out var peersEl) && peersEl.ValueKind == JsonValueKind.Array)
            {
                foreach (var p in peersEl.EnumerateArray())
                {
                    if (p.TryGetProperty("online", out var onEl) && onEl.ValueKind == JsonValueKind.False)
                        continue;
                    if (p.TryGetProperty("preferredIp", out var pip)) TryAddIp(pip.GetString());
                    if (p.TryGetProperty("lanIp", out var lip)) TryAddIp(lip.GetString());
                    if (p.TryGetProperty("observedPeerIp", out var oip)) TryAddIp(oip.GetString());
                    if (p.TryGetProperty("endpointIp", out var ep)) TryAddIp(ep.GetString());
                    if (p.TryGetProperty("ip", out var ipEl)) TryAddIp(ipEl.GetString());
                }
            }
            if (root.TryGetProperty("leases", out var leasesEl) && leasesEl.ValueKind == JsonValueKind.Array)
            {
                foreach (var l in leasesEl.EnumerateArray())
                {
                    if (l.TryGetProperty("observedPeerIp", out var oip)) TryAddIp(oip.GetString());
                    if (l.TryGetProperty("endpointIp", out var ep)) TryAddIp(ep.GetString());
                    if (l.TryGetProperty("preferredIp", out var pip)) TryAddIp(pip.GetString());
                    if (l.TryGetProperty("lanIp", out var lip)) TryAddIp(lip.GetString());
                    if (l.TryGetProperty("capability", out var cap) && cap.ValueKind == JsonValueKind.Object)
                    {
                        if (cap.TryGetProperty("preferredIp", out var cpip)) TryAddIp(cpip.GetString());
                        if (cap.TryGetProperty("lanIp", out var clip)) TryAddIp(clip.GetString());
                        if (cap.TryGetProperty("candidateIps", out var cands) && cands.ValueKind == JsonValueKind.Array)
                        {
                            foreach (var cand in cands.EnumerateArray())
                                TryAddIp(cand.GetString());
                        }
                    }
                }
            }
        }
        catch { }
        return ips.ToList();
    }

    private async Task<List<string>> DiscoverPairedClusterNodeIpsAsync(
        string coordIp,
        int clusterPort,
        string bearerToken,
        CancellationToken ct)
    {
        try
        {
            using var req = new HttpRequestMessage(HttpMethod.Get, $"http://{coordIp}:{clusterPort}/oflo/cluster/status");
            req.Headers.TryAddWithoutValidation("Authorization", $"Bearer {bearerToken}");
            using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            cts.CancelAfter(TimeSpan.FromSeconds(3));
            using var resp = await _http.SendAsync(req, cts.Token).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode) return new List<string>();
            string json = await resp.Content.ReadAsStringAsync(cts.Token).ConfigureAwait(false);
            return ParseClusterNodeIpsFromStatusJson(json);
        }
        catch
        {
            return new List<string>();
        }
    }

    private async Task<(string ZipPath, string Version, string Sha256)> ResolveOrCacheNodeUpdateZipAsync(CancellationToken ct)
    {
        // 1. Prefer fresh local release-dist archive from this build/checkout if available
        string? installRoot = DeriveInstallRootFromExe(_runningExePathOverride ?? Environment.ProcessPath);
        if (!string.IsNullOrWhiteSpace(installRoot))
        {
            string localReleaseZip = Path.Combine(installRoot, "release-dist", $"v{_currentVersion}", DefaultNodeAssetName);
            if (File.Exists(localReleaseZip) && new FileInfo(localReleaseZip).Length > 1024 * 1024)
            {
                return (localReleaseZip, _currentVersion, ComputeFileSha256Safe(localReleaseZip));
            }
            string localDesktopZip = Path.Combine(installRoot, "release-dist", $"v{_currentVersion}", DefaultAssetName);
            if (File.Exists(localDesktopZip) && new FileInfo(localDesktopZip).Length > 1024 * 1024)
            {
                return (localDesktopZip, _currentVersion, ComputeFileSha256Safe(localDesktopZip));
            }
        }

        // 2. Fall back to cached/downloaded official GitHub Release oflo-node-win-x64.zip (respecting prerelease channel)
        try
        {
            string cacheDir = Path.Combine(_stateDir, "node-update-cache");
            Directory.CreateDirectory(cacheDir);

            bool includePre = ResolveIncludePrereleases(overrideValue: null);
            ReleaseAssetInfo? asset = null;
            string apiUrl = ResolveEffectiveReleaseApiUrl(_releaseApiUrl, includePre);
            try
            {
                using var req = new HttpRequestMessage(HttpMethod.Get, apiUrl);
                req.Headers.TryAddWithoutValidation("Accept", "application/vnd.github+json");
                req.Headers.TryAddWithoutValidation("User-Agent", $"Oflo/{_currentVersion}");
                using var resp = await _http.SendAsync(req, ct).ConfigureAwait(false);
                if (resp.IsSuccessStatusCode)
                {
                    string body = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
                    asset = ParseReleaseAssetFromJson(body, DefaultNodeAssetName, includePre, out _);
                }
            }
            catch { }

            asset ??= await TryResolveReleaseViaWebFallbackAsync(DefaultNodeAssetName, includePre, ct).ConfigureAwait(false);
            // Cluster PCs now ship the unified Oflo desktop payload; fall back when the retired node zip is absent.
            if (asset == null)
            {
                try
                {
                    using var req = new HttpRequestMessage(HttpMethod.Get, apiUrl);
                    req.Headers.TryAddWithoutValidation("Accept", "application/vnd.github+json");
                    req.Headers.TryAddWithoutValidation("User-Agent", $"Oflo/{_currentVersion}");
                    using var resp = await _http.SendAsync(req, ct).ConfigureAwait(false);
                    if (resp.IsSuccessStatusCode)
                    {
                        string body = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
                        asset = ParseReleaseAssetFromJson(body, DefaultAssetName, includePre, out _);
                    }
                }
                catch { }
                asset ??= await TryResolveReleaseViaWebFallbackAsync(DefaultAssetName, includePre, ct).ConfigureAwait(false);
            }
            if (asset == null)
            {
                string fallbackTag = $"v{_currentVersion}";
                string esc = Uri.EscapeDataString(fallbackTag);
                asset = new ReleaseAssetInfo(
                    fallbackTag,
                    _currentVersion,
                    DefaultAssetName,
                    $"https://github.com/robloxbot012-wq/Oflo/releases/download/{esc}/{DefaultAssetName}",
                    0,
                    "",
                    $"https://github.com/robloxbot012-wq/Oflo/releases/download/{esc}/{DefaultChecksumsAssetName}",
                    IsPrereleaseVersion(_currentVersion));
            }

            string targetVer = asset.NormalizedVersion == "0.0.0" ? _currentVersion : asset.NormalizedVersion;
            string expectedSha = await FetchExpectedAssetSha256Async(asset, ct).ConfigureAwait(false);

            string cachedZip = Path.Combine(cacheDir, $"{Path.GetFileNameWithoutExtension(asset.AssetName)}-{targetVer}.zip");
            if (File.Exists(cachedZip) && new FileInfo(cachedZip).Length > 1024 * 1024)
            {
                string curSha = ComputeFileSha256Safe(cachedZip);
                if (string.IsNullOrWhiteSpace(expectedSha) || curSha.Equals(expectedSha, StringComparison.OrdinalIgnoreCase))
                    return (cachedZip, targetVer, curSha);
            }

            string tmpZip = cachedZip + $".{Guid.NewGuid():N}.tmp";
            using (var dlReq = new HttpRequestMessage(HttpMethod.Get, asset.DownloadUrl))
            {
                dlReq.Headers.TryAddWithoutValidation("User-Agent", $"Oflo/{_currentVersion}");
                using var dlResp = await _http.SendAsync(dlReq, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
                if (!dlResp.IsSuccessStatusCode) return ("", "", "");
                await using var net = await dlResp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
                await using var fs = new FileStream(tmpZip, FileMode.Create, FileAccess.Write, FileShare.None, 81920, true);
                await net.CopyToAsync(fs, ct).ConfigureAwait(false);
                await fs.FlushAsync(ct).ConfigureAwait(false);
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
        string expectedSha256,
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

            string actualZipSha = ComputeFileSha256Safe(zipPath);
            if (!string.IsNullOrWhiteSpace(expectedSha256)
                && !actualZipSha.Equals(expectedSha256, StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidOperationException($"Downloaded archive SHA-256 mismatch (expected {expectedSha256[..Math.Min(12, expectedSha256.Length)]}…, got {actualZipSha[..Math.Min(12, actualZipSha.Length)]}…).");
            }

            return await VerifyExtractAndLaunchApplierAsync(
                workDir: workDir,
                zipPath: zipPath,
                extractDir: extractDir,
                targetVersion: asset.NormalizedVersion,
                tagName: asset.TagName,
                prev: prev,
                sourceLabel: "GitHub Releases",
                delayShutdownForHttpReply: delayShutdownForHttpReply,
                ct: ct,
                assetSha256: actualZipSha,
                updateSource: "github").ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            string err = $"Auto-update to v{asset.NormalizedVersion} failed: {ex.Message}";
            SaveState(prev with
            {
                LastCheckedUtc = DateTimeOffset.UtcNow,
                LastFailedTag = asset.TagName,
                LastFailedSha256 = expectedSha256,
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
        CancellationToken ct,
        string assetSha256 = "",
        string updateSource = "github")
    {
        try
        {
            if (string.IsNullOrWhiteSpace(assetSha256))
                assetSha256 = ComputeFileSha256Safe(zipPath);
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

            string stagedExeSha = ComputeFileSha256Safe(stagedExe);
            SaveState(new AutoUpdatePersistedState(
                LastCheckedUtc: DateTimeOffset.UtcNow,
                LastAppliedTag: tagName,
                LastFailedTag: "",
                LastFailedUtc: null,
                LastStatus: $"Auto-updated taskbar app to v{targetVersion} ({sourceLabel})",
                InstalledAssetSha256: assetSha256,
                LastFailedSha256: "",
                LastSource: updateSource,
                InstalledExeSha256: stagedExeSha));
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
                LastFailedSha256 = assetSha256,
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

# 0. Snapshot critical pairing/config state files before stopping processes or updating binaries.
$preUpdateBackupDir = Join-Path $stateDir 'pre-update-backup'
$protectedStateFiles = @(
    'oflo-config.json',
    'oflo-config.json.bak',
    'oflo-secrets.bin',
    'oflo-secrets.bin.bak',
    'paired-clients.json',
    'paired-clients.json.bak',
    'monitor-settings.json',
    'monitor-settings.json.bak',
    'monitor-prefs.json',
    'monitor-prefs.json.bak',
    'monitor-secrets.bin',
    'monitor-secrets.bin.bak'
)
$preCfgRole = ''
$preCfgHasLanHost = $false
try {{
    New-Item -ItemType Directory -Path $preUpdateBackupDir -Force | Out-Null
    foreach ($sfName in $protectedStateFiles) {{
        $sfSrc = Join-Path $stateDir $sfName
        if ((Test-Path -LiteralPath $sfSrc) -and ((Get-Item -LiteralPath $sfSrc -ErrorAction SilentlyContinue).Length -gt 0)) {{
            Copy-Item -LiteralPath $sfSrc -Destination (Join-Path $preUpdateBackupDir $sfName) -Force -ErrorAction SilentlyContinue
        }}
    }}
    $preCfgPath = Join-Path $stateDir 'oflo-config.json'
    if (Test-Path -LiteralPath $preCfgPath) {{
        $preCfgObj = Get-Content -LiteralPath $preCfgPath -Raw | ConvertFrom-Json
        $preCfgRole = [string]$preCfgObj.role
        $preCfgHasLanHost = ($null -ne $preCfgObj.lanHost -and -not [string]::IsNullOrWhiteSpace([string]$preCfgObj.lanHost.ip))
        Write-ApplyLog ""Pre-update state snapshot: role=$preCfgRole, configVersion=$($preCfgObj.configVersion), lanHost=$([string]$preCfgObj.lanHost.ip)""
    }}
}} catch {{
    Write-ApplyLog ""WARNING: Pre-update state snapshot failed: $($_.Exception.Message)""
}}

# 1. Wait cleanly for the running Oflo.exe process to exit, then force-stop lingering UI processes.
# Preserve jstack-router / llama-server across C#-only UI updates when staged jstack-router.exe hash matches!
$stagedRouterExe = Get-ChildItem -LiteralPath $extractDir -Filter 'jstack-router.exe' -Recurse -File | Select-Object -First 1
$installedRouterExe = Join-Path $localAideBinDir 'jstack-router.exe'
$stagedEngineExe = Get-ChildItem -LiteralPath $extractDir -Filter 'oflo-engine.exe' -Recurse -File | Select-Object -First 1
$installedEngineExe = Join-Path $localAideBinDir 'oflo-engine.exe'
$routerWasRunning = $null -ne (Get-Process -Name 'jstack-router' -ErrorAction SilentlyContinue | Select-Object -First 1)
$routerNeedsUpdate = $true
$engineNeedsUpdate = $true
try {{
    if ($stagedRouterExe -and (Test-Path -LiteralPath $installedRouterExe)) {{
        $h1 = (Get-FileHash -LiteralPath $stagedRouterExe.FullName -Algorithm SHA256).Hash
        $h2 = (Get-FileHash -LiteralPath $installedRouterExe -Algorithm SHA256).Hash
        if ($h1 -eq $h2) {{ $routerNeedsUpdate = $false }}
    }}
}} catch {{ }}
try {{
    if ($stagedEngineExe -and (Test-Path -LiteralPath $installedEngineExe)) {{
        $eh1 = (Get-FileHash -LiteralPath $stagedEngineExe.FullName -Algorithm SHA256).Hash
        $eh2 = (Get-FileHash -LiteralPath $installedEngineExe -Algorithm SHA256).Hash
        if ($eh1 -eq $eh2) {{ $engineNeedsUpdate = $false }}
    }}
}} catch {{ }}
$stopRouterForUpdate = $routerNeedsUpdate -or $engineNeedsUpdate

for ($i = 0; $i -lt 30; $i++) {{
    if (-not (Get-Process -Id $parentPid -ErrorAction SilentlyContinue)) {{ break }}
    Start-Sleep -Milliseconds 300
}}
$stopEarly = if ($stopRouterForUpdate) {{ @('Oflo','LocalAideMonitor','jstack-router','oflo-engine','oflo-rpc','oflo-verifyd','oflo-node') }} else {{ @('Oflo','LocalAideMonitor','oflo-engine','oflo-rpc','oflo-verifyd','oflo-node') }}
foreach ($p in $stopEarly) {{
    Get-Process -Name $p -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
}}
for ($w = 0; $w -lt 10; $w++) {{
    $alive = Get-Process -Name @('jstack-router','oflo-engine') -ErrorAction SilentlyContinue
    if (-not $alive -or -not $stopRouterForUpdate) {{ break }}
    Start-Sleep -Milliseconds 400
}}
Start-Sleep -Milliseconds 300

function Copy-WithRetry([string]$src, [string]$dst, [switch]$KillOfloOnLock) {{
    $parent = Split-Path -Parent $dst
    if ($parent -and -not (Test-Path -LiteralPath $parent)) {{ New-Item -ItemType Directory -Path $parent -Force | Out-Null }}
    try {{
        if (Test-Path -LiteralPath $dst) {{
            $srcHash = (Get-FileHash -LiteralPath $src -Algorithm SHA256).Hash
            $dstHash = (Get-FileHash -LiteralPath $dst -Algorithm SHA256).Hash
            if ($srcHash -eq $dstHash) {{ return $true }}
        }}
    }} catch {{ }}
    $tmpDst = ""$dst.updating.$([Guid]::NewGuid().ToString('N').Substring(0,8))""
    for ($a = 1; $a -le 20; $a++) {{
        try {{
            Copy-Item -LiteralPath $src -Destination $tmpDst -Force
            try {{
                Move-Item -LiteralPath $tmpDst -Destination $dst -Force
                return $true
            }} catch {{
                if (Test-Path -LiteralPath $dst) {{
                    $oldPath = ""$dst.old.$([Guid]::NewGuid().ToString('N').Substring(0,6))""
                    try {{
                        Move-Item -LiteralPath $dst -Destination $oldPath -Force -ErrorAction Stop
                        Move-Item -LiteralPath $tmpDst -Destination $dst -Force -ErrorAction Stop
                        try {{ Remove-Item -LiteralPath $oldPath -Force -ErrorAction SilentlyContinue }} catch {{ }}
                        return $true
                    }} catch {{
                        if ((Test-Path -LiteralPath $oldPath) -and -not (Test-Path -LiteralPath $dst)) {{
                            try {{ Move-Item -LiteralPath $oldPath -Destination $dst -Force -ErrorAction SilentlyContinue }} catch {{ }}
                        }}
                        throw
                    }}
                }}
                throw
            }}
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

function Copy-CleanTree([string]$SrcRoot, [string]$DstRoot, [string[]]$ExcludeNames = @(), [string[]]$ExcludePatterns = @()) {{
    if (-not $SrcRoot -or -not (Test-Path -LiteralPath $SrcRoot)) {{ return }}
    New-Item -ItemType Directory -Path $DstRoot -Force | Out-Null
    $srcFull = [System.IO.Path]::GetFullPath($SrcRoot).TrimEnd('\','/')
    Get-ChildItem -LiteralPath $srcFull -Recurse -File -Force -ErrorAction SilentlyContinue | ForEach-Object {{
        $rel = $_.FullName.Substring($srcFull.Length).TrimStart('\','/')
        if ([string]::IsNullOrWhiteSpace($rel)) {{ return }}
        $segments = $rel -split '[\\/]'
        $skip = $false
        foreach ($seg in $segments) {{
            if ($ExcludeNames -contains $seg) {{ $skip = $true; break }}
        }}
        if (-not $skip) {{
            foreach ($pat in $ExcludePatterns) {{
                if ($_.Name -like $pat) {{ $skip = $true; break }}
            }}
        }}
        if ($skip) {{ return }}
        $dstPath = Join-Path $DstRoot $rel
        [void](Copy-WithRetry $_.FullName $dstPath)
    }}
}}

$stagedExe = Get-ChildItem -LiteralPath $extractDir -Filter 'Oflo.exe' -Recurse -File | Select-Object -First 1
$stagedIcon = Get-ChildItem -LiteralPath $extractDir -Filter 'app.ico' -Recurse -File | Select-Object -First 1

# Save rollback backup of primary Oflo.exe before replacing
$primaryRollbackBak = ""$primaryExe.rollback.bak""
if (Test-Path -LiteralPath $primaryExe) {{
    try {{ Copy-Item -LiteralPath $primaryExe -Destination $primaryRollbackBak -Force -ErrorAction SilentlyContinue }} catch {{ }}
}}

# 2. Atomically overwrite EVERY pinned/installed Oflo.exe target and sibling app.ico
$primaryReplaced = $false
if ($stagedExe) {{
    foreach ($t in $targets) {{
        if ([string]::IsNullOrWhiteSpace($t)) {{ continue }}
        $ok = Copy-WithRetry $stagedExe.FullName $t -KillOfloOnLock
        if ($t -ieq $primaryExe -and $ok) {{ $primaryReplaced = $true }}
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
    $stopRust = if ($stopRouterForUpdate) {{ @('jstack-router','oflo-engine','oflo-rpc','oflo-node','oflo-verifyd') }} else {{ @('oflo-engine','oflo-rpc','oflo-node','oflo-verifyd') }}
    foreach ($pn in $stopRust) {{
        Get-Process -Name $pn -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    }}
    Start-Sleep -Milliseconds 300
}} catch {{ }}
$rustBinNames = @('oflo-mcp.exe','jstack-router.exe','jstack-fast.exe','oflo-verifyd.exe','oflo-engine.exe','oflo-rpc.exe','oflo-bench.exe','jstack_graph_engine.dll')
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
foreach ($engCand in @(
    (Join-Path $env:USERPROFILE 'local-aide\engine'),
    (Join-Path $env:USERPROFILE 'local-aide\engine\v8'),
    (Join-Path $env:USERPROFILE 'local-aide\engine\bin'),
    (Join-Path $primaryRoot 'local-aide\engine'),
    (Join-Path $primaryRoot 'local-aide\engine\v8')
)) {{
    if ((Test-Path -LiteralPath (Join-Path $engCand 'oflo-engine.exe')) -or (Test-Path -LiteralPath (Join-Path $engCand 'oflo-rpc.exe'))) {{
        if (-not $rustBinDirs.Contains($engCand)) {{ [void]$rustBinDirs.Add($engCand) }}
    }}
}}
foreach ($bn in $rustBinNames) {{
    $src = Get-ChildItem -LiteralPath $extractDir -Filter $bn -Recurse -File | Select-Object -First 1
    if ($src) {{
        foreach ($dstDir in $rustBinDirs) {{
            $okBin = Copy-WithRetry $src.FullName (Join-Path $dstDir $bn)
            if ($bn -in @('oflo-mcp.exe','oflo-engine.exe','jstack-router.exe')) {{
                Write-ApplyLog ""Updated $bn -> $dstDir : ok=$okBin""
            }}
        }}
    }}
}}
if ($stopRouterForUpdate) {{
    foreach ($pn in @('jstack-router','oflo-engine','oflo-rpc')) {{
        Get-Process -Name $pn -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    }}
}}
$fatbinsSrc = Get-ChildItem -LiteralPath $extractDir -Filter 'fatbins' -Recurse -Directory | Select-Object -First 1
if ($fatbinsSrc) {{
    foreach ($dstDir in $rustBinDirs) {{
        $fbDst = Join-Path $dstDir 'fatbins'
        New-Item -ItemType Directory -Path $fbDst -Force | Out-Null
        Get-ChildItem -LiteralPath $fatbinsSrc.FullName -Recurse -File -Filter '*.fatbin' | ForEach-Object {{
            $rel = $_.FullName.Substring($fatbinsSrc.FullName.Length).TrimStart('\')
            $targetFb = Join-Path $fbDst $rel
            $targetFbParent = Split-Path -Parent $targetFb
            if (-not (Test-Path -LiteralPath $targetFbParent)) {{ New-Item -ItemType Directory -Path $targetFbParent -Force | Out-Null }}
            [void](Copy-WithRetry $_.FullName $targetFb)
        }}
    }}
    Write-ApplyLog ""Synced fatbins -> $($rustBinDirs -join ', ')""
}}

# 4. Update harnesses.json, scripts, server-mode, and cluster training helpers
$harnesses = Get-ChildItem -LiteralPath $extractDir -Filter 'harnesses.json' -Recurse -File | Select-Object -First 1
if ($harnesses) {{ [void](Copy-WithRetry $harnesses.FullName (Join-Path $primaryRoot 'harnesses.json')) }}

foreach ($sn in @('build-oflo.ps1','build-rust.ps1','register-startup.ps1','reset-server-backend.ps1','install-dependencies.ps1','package-github-release.ps1')) {{
    $sf = Get-ChildItem -LiteralPath $extractDir -Filter $sn -Recurse -File | Select-Object -First 1
    if ($sf) {{ [void](Copy-WithRetry $sf.FullName (Join-Path $primaryRoot (Join-Path 'scripts' $sn))) }}
}}
foreach ($rd in @('Install-Oflo-Dependencies.bat','DEPENDENCIES.md','package.json')) {{
    $rf = Join-Path $extractDir $rd
    if (-not (Test-Path -LiteralPath $rf)) {{
        $rfObj = Get-ChildItem -LiteralPath $extractDir -Filter $rd -File -Recurse -ErrorAction SilentlyContinue | Where-Object {{ $_.DirectoryName -eq $extractDir }} | Select-Object -First 1
        if ($rfObj) {{ $rf = $rfObj.FullName }}
    }}
    if (Test-Path -LiteralPath $rf) {{ [void](Copy-WithRetry $rf (Join-Path $primaryRoot $rd)) }}
}}
$cliEntry = Join-Path $extractDir 'bin\offload.mjs'
if (-not (Test-Path -LiteralPath $cliEntry)) {{
    $cliObj = Get-ChildItem -LiteralPath $extractDir -Filter 'offload.mjs' -Recurse -File -ErrorAction SilentlyContinue | Where-Object {{ $_.Directory.Name -eq 'bin' }} | Select-Object -First 1
    if ($cliObj) {{ $cliEntry = $cliObj.FullName }}
}}
if (Test-Path -LiteralPath $cliEntry) {{
    $cliDstDir = Join-Path $primaryRoot 'bin'
    New-Item -ItemType Directory -Path $cliDstDir -Force | Out-Null
    [void](Copy-WithRetry $cliEntry (Join-Path $cliDstDir 'offload.mjs'))
}}
$gfSrcDir = Join-Path $extractDir 'graphify'
if (-not (Test-Path -LiteralPath $gfSrcDir)) {{
    $gfObj = Get-ChildItem -LiteralPath $extractDir -Filter 'graphify' -Directory -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($gfObj) {{ $gfSrcDir = $gfObj.FullName }}
}}
if (Test-Path -LiteralPath $gfSrcDir) {{
    $gfDstDir = Join-Path $primaryRoot 'graphify'
    Copy-CleanTree -SrcRoot $gfSrcDir -DstRoot $gfDstDir -ExcludeNames @('.git','.venv','__pycache__','.pytest_cache','tests','worked')
    Write-ApplyLog ""Synced graphify -> $gfDstDir""
}}

$smEntry = Get-ChildItem -LiteralPath $extractDir -Filter 'server-mode.ps1' -Recurse -File | Select-Object -First 1
if ($smEntry) {{
    $smSrcDir = $smEntry.DirectoryName
    $smDstDir = Join-Path $primaryRoot 'server-mode'
    Copy-CleanTree -SrcRoot $smSrcDir -DstRoot $smDstDir -ExcludeNames @('state','logs')
}}

$tsEntry = Get-ChildItem -LiteralPath $extractDir -Filter 'cluster_trainer.py' -Recurse -File | Select-Object -First 1
if ($tsEntry) {{
    $tsSrcDir = $tsEntry.DirectoryName
    $tsDstDir = Join-Path $primaryRoot 'local-aide\training-staging'
    Copy-CleanTree -SrcRoot $tsSrcDir -DstRoot $tsDstDir -ExcludeNames @('.venv','__pycache__','tests','logs','state','reports')

    $syncFiles = Get-ChildItem -LiteralPath $tsSrcDir -File | Where-Object {{
        $_.Extension -in @('.py','.ps1','.json','.txt') -and $_.Name -notin @('config.json','gold.jsonl')
    }} | ForEach-Object {{ $_.Name }}
    $activeTrainDirs = New-Object 'System.Collections.Generic.List[string]'
    $activeTrainDirs.Add((Join-Path $env:USERPROFILE 'oflo\training'))
    try {{
        if ($cfgObj -and $cfgObj.trainingDir -and -not [string]::IsNullOrWhiteSpace([string]$cfgObj.trainingDir)) {{
            $cfgTrainDir = [string]$cfgObj.trainingDir
            if (-not $activeTrainDirs.Contains($cfgTrainDir)) {{ $activeTrainDirs.Add($cfgTrainDir) }}
        }} elseif ($cfgObj -and $cfgObj.paths -and $cfgObj.paths.trainingDir -and -not [string]::IsNullOrWhiteSpace([string]$cfgObj.paths.trainingDir)) {{
            $cfgTrainDir = [string]$cfgObj.paths.trainingDir
            if (-not $activeTrainDirs.Contains($cfgTrainDir)) {{ $activeTrainDirs.Add($cfgTrainDir) }}
        }}
    }} catch {{ }}
    try {{
        foreach ($drv in [System.IO.DriveInfo]::GetDrives()) {{
            if ($drv.IsReady -and $drv.DriveType -ne [System.IO.DriveType]::CDRom -and $drv.DriveType -ne [System.IO.DriveType]::NoRootDirectory) {{
                $candOflo = Join-Path $drv.RootDirectory.FullName 'oflo\training'
                if (-not $activeTrainDirs.Contains($candOflo)) {{ $activeTrainDirs.Add($candOflo) }}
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
        Copy-CleanTree -SrcRoot $tcSrcRoot -DstRoot $tcDstDir -ExcludeNames @('.venv','venv','__pycache__','.pytest_cache','.git','dist','build')
        Write-ApplyLog ""Synced training-cluster -> $tcDstDir""
    }}
}}

# Ensure Windows Firewall rules only inline when already running elevated; NEVER block the hidden
# update applier on interactive UAC before relaunching Oflo.exe (FirewallHelper handles
# interactive elevation asynchronously after Oflo.exe has relaunched).
try {{
    $fwIsAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
    $fwScriptCandidates = @(
        (Join-Path $primaryRoot 'scripts\ensure-oflo-firewall.ps1'),
        (Join-Path $extractDir 'scripts\ensure-oflo-firewall.ps1'),
        (Join-Path $env:USERPROFILE 'local-aide\scripts\ensure-oflo-firewall.ps1')
    )
    $fwScript = $fwScriptCandidates | Where-Object {{ $_ -and (Test-Path -LiteralPath $_) }} | Select-Object -First 1
    if ($fwScript) {{
        if ($fwIsAdmin) {{
            & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $fwScript -InstallRoot $primaryRoot *> $null
            Write-ApplyLog ""Applied Windows Firewall rules inline (elevated applier)""
        }} else {{
            Write-ApplyLog ""Deferring interactive UAC firewall repair until after Oflo.exe relaunches""
        }}
    }}
}} catch {{ Write-ApplyLog ""Firewall check skipped: $($_.Exception.Message)"" }}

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
                if ($_.Name -match '^(Oflo|Offload)\.lnk$') {{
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

# 5.5 Verify protected state files survived update; restore from pre-update-backup if missing, empty, or unexpectedly reverted.
try {{
    foreach ($sfName in @('oflo-config.json', 'oflo-secrets.bin', 'paired-clients.json', 'monitor-settings.json', 'monitor-prefs.json', 'monitor-secrets.bin')) {{
        $sfDst = Join-Path $stateDir $sfName
        $sfBak = Join-Path $preUpdateBackupDir $sfName
        if (-not (Test-Path -LiteralPath $sfBak)) {{ continue }}
        $bakLen = (Get-Item -LiteralPath $sfBak -ErrorAction SilentlyContinue).Length
        if ($bakLen -le 0) {{ continue }}

        $needsRestore = $false
        $dstExists = Test-Path -LiteralPath $sfDst
        $dstLen = if ($dstExists) {{ (Get-Item -LiteralPath $sfDst -ErrorAction SilentlyContinue).Length }} else {{ 0 }}
        if (-not $dstExists -or $dstLen -le 0) {{
            $needsRestore = $true
            Write-ApplyLog ""WARNING: $sfName missing/empty after update; restoring from pre-update-backup""
        }} elseif ($sfName -eq 'oflo-config.json' -and (($preCfgRole -and $preCfgRole -ne 'Standalone') -or $preCfgHasLanHost)) {{
            try {{
                $postCfgObj = Get-Content -LiteralPath $sfDst -Raw | ConvertFrom-Json
                $postRole = [string]$postCfgObj.role
                $postHasLanHost = ($null -ne $postCfgObj.lanHost -and -not [string]::IsNullOrWhiteSpace([string]$postCfgObj.lanHost.ip))
                if (($postRole -eq 'Standalone' -and -not $postHasLanHost) -or ($preCfgHasLanHost -and -not $postHasLanHost)) {{
                    $needsRestore = $true
                    Write-ApplyLog ""WARNING: oflo-config.json reverted to Standalone or lost pairing (was role=$preCfgRole, hasLanHost=$preCfgHasLanHost; now role=$postRole, hasLanHost=$postHasLanHost); restoring from pre-update-backup""
                }}
            }} catch {{
                $needsRestore = $true
                Write-ApplyLog ""WARNING: oflo-config.json unreadable after update; restoring from pre-update-backup""
            }}
        }}

        if ($needsRestore) {{
            $tmpRestore = ""$sfDst.restore.$([Guid]::NewGuid().ToString('N').Substring(0,8))""
            Copy-Item -LiteralPath $sfBak -Destination $tmpRestore -Force
            Move-Item -LiteralPath $tmpRestore -Destination $sfDst -Force
            $sfBakCompanion = ""$sfBak.bak""
            if (Test-Path -LiteralPath $sfBakCompanion) {{
                Copy-Item -LiteralPath $sfBakCompanion -Destination ""$sfDst.bak"" -Force -ErrorAction SilentlyContinue
            }}
            Write-ApplyLog ""Restored $sfName from pre-update-backup""
        }}
    }}
}} catch {{
    Write-ApplyLog ""WARNING: State verification/restore failed: $($_.Exception.Message)""
}}

# 5.7 Relaunch jstack-router.exe cleanly detached if it was running before the Rust update
if ($routerWasRunning -and $routerNeedsUpdate) {{
    $routerExeToRun = $installedRouterExe
    if (-not (Test-Path -LiteralPath $routerExeToRun)) {{
        $routerExeToRun = Join-Path (Join-Path $primaryRoot 'rust\bin') 'jstack-router.exe'
    }}
    if ((Test-Path -LiteralPath $routerExeToRun) -and -not (Get-Process -Name 'jstack-router' -ErrorAction SilentlyContinue)) {{
        try {{
            $rDir = Split-Path -Parent $routerExeToRun
            $rCmd = '""' + $routerExeToRun + '""'
            $rCim = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{{ CommandLine = $rCmd; CurrentDirectory = $rDir }}
            if ($null -ne $rCim -and $rCim.ReturnValue -eq 0) {{
                Write-ApplyLog ""Relaunched jstack-router.exe after Rust update (pid=$($rCim.ProcessId))""
            }} else {{
                Start-Process -FilePath $routerExeToRun -WorkingDirectory $rDir -WindowStyle Hidden -ErrorAction SilentlyContinue
                Write-ApplyLog ""Relaunched jstack-router.exe via Start-Process""
            }}
        }} catch {{
            try {{ Start-Process -FilePath $routerExeToRun -WorkingDirectory (Split-Path -Parent $routerExeToRun) -WindowStyle Hidden -ErrorAction SilentlyContinue }} catch {{ }}
        }}
    }}
}}

# 6. Relaunch updated taskbar-pinned Oflo.exe cleanly detached + post-launch rollback guard
function Launch-OfloExe([string]$exePath, [string]$workDir, [string]$argText) {{
    $cmdLine = if ($argText) {{ '""' + $exePath + '"" ' + $argText }} else {{ '""' + $exePath + '""' }}
    try {{
        $cim = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{{ CommandLine = $cmdLine; CurrentDirectory = $workDir }}
        if ($null -eq $cim -or $cim.ReturnValue -ne 0) {{ throw ""Win32_Process Create returned $($cim.ReturnValue)"" }}
        Write-ApplyLog ""Relaunched via Win32_Process: $cmdLine (pid=$($cim.ProcessId))""
        return $true
    }} catch {{
        try {{
            if ($argText) {{
                Start-Process -FilePath $exePath -ArgumentList $argText -WorkingDirectory $workDir
            }} else {{
                Start-Process -FilePath $exePath -WorkingDirectory $workDir
            }}
            Write-ApplyLog ""Relaunched via Start-Process: $cmdLine""
            return $true
        }} catch {{
            Write-ApplyLog ""ERROR: Relaunch failed for $exePath : $($_.Exception.Message)""
            return $false
        }}
    }}
}}

$relaunchArgs = {relaunchArgs}
$launched = $false
if (Test-Path -LiteralPath $primaryExe) {{
    $launched = Launch-OfloExe $primaryExe $primaryDir $relaunchArgs
}}

$startupHealthy = $false
if ($launched -and $primaryReplaced) {{
    Start-Sleep -Seconds 3
    if (Get-Process -Name 'Oflo' -ErrorAction SilentlyContinue) {{
        $startupHealthy = $true
    }}
}}

if ($startupHealthy) {{
    if (Test-Path -LiteralPath $primaryRollbackBak) {{
        Remove-Item -LiteralPath $primaryRollbackBak -Force -ErrorAction SilentlyContinue
    }}
    Write-ApplyLog ""Verified healthy relaunch for v$newVersion""
}} elseif (Test-Path -LiteralPath $primaryRollbackBak) {{
    Write-ApplyLog ""WARNING: New Oflo v$newVersion failed startup liveness check (primaryReplaced=$primaryReplaced, launched=$launched); restoring rollback backup!""
    Get-Process -Name 'Oflo' -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 500
    [void](Copy-WithRetry $primaryRollbackBak $primaryExe -KillOfloOnLock)
    Remove-Item -LiteralPath $primaryRollbackBak -Force -ErrorAction SilentlyContinue
    [void](Launch-OfloExe $primaryExe $primaryDir $relaunchArgs)
    try {{
        $stateJsonPath = Join-Path $stateDir 'autoupdate-state.json'
        $failState = @{{
            lastCheckedUtc = [DateTimeOffset]::UtcNow.ToString('o')
            lastAppliedTag = ''
            lastFailedTag = ""v$newVersion""
            lastFailedUtc = [DateTimeOffset]::UtcNow.ToString('o')
            lastStatus = ""Rolled back failed update v$newVersion""
            installedAssetSha256 = ''
        }}
        ($failState | ConvertTo-Json -Depth 4) | Set-Content -LiteralPath $stateJsonPath -Encoding UTF8
    }} catch {{ }}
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
