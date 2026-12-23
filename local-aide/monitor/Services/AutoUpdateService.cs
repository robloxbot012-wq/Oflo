using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Net.Http;
using System.Reflection;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;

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
    IReadOnlyList<string>? UpdatedTargets = null);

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
    private readonly Func<bool> _isAutoUpdateEnabled;
    private readonly Func<bool> _isBusyDeferring;
    private readonly Action _requestAppShutdown;
    private readonly string _releaseApiUrl;
    private readonly string _currentVersion;

    private CancellationTokenSource? _loopCts;
    private bool _disposed;

    public string CurrentVersion => _currentVersion;
    public string LastStatusMessage { get; private set; }
    public DateTimeOffset? LastCheckedUtc { get; private set; }
    public event Action<string>? StatusChanged;

    public AutoUpdateService(
        string stateDir,
        Func<bool>? isAutoUpdateEnabled = null,
        Func<bool>? isBusyDeferring = null,
        Action? requestAppShutdown = null,
        HttpClient? httpClient = null,
        string? releaseApiUrl = null,
        string? currentVersionOverride = null)
    {
        _stateDir = stateDir ?? throw new ArgumentNullException(nameof(stateDir));
        _statePath = Path.Combine(_stateDir, "autoupdate-state.json");
        _isAutoUpdateEnabled = isAutoUpdateEnabled ?? (() => true);
        _isBusyDeferring = isBusyDeferring ?? (() => false);
        _requestAppShutdown = requestAppShutdown ?? (() => { });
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
            _http = new HttpClient { Timeout = TimeSpan.FromSeconds(120) };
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
        return "2.3.0";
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
                        await CheckAndApplyUpdateAsync(forceManual: false, ct).ConfigureAwait(false);
                    }
                }
                catch { }

                try { await Task.Delay(PollInterval, ct).ConfigureAwait(false); }
                catch (OperationCanceledException) { break; }
            }
        }, ct);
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

    public async Task<AutoUpdateApplyResult> CheckAndApplyUpdateAsync(bool forceManual, CancellationToken ct = default)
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
                return new AutoUpdateApplyResult(true, false, deferred, check.LatestVersion);
            }

            return await DownloadVerifyAndLaunchApplierAsync(check.Asset, prev, ct).ConfigureAwait(false);
        }
        finally
        {
            _runGate.Release();
        }
    }

    private async Task<AutoUpdateApplyResult> DownloadVerifyAndLaunchApplierAsync(
        ReleaseAssetInfo asset,
        AutoUpdatePersistedState prev,
        CancellationToken ct)
    {
        string workDir = Path.Combine(Path.GetTempPath(), $"oflo-autoupdate-{asset.NormalizedVersion}-{Guid.NewGuid():N}");
        string zipPath = Path.Combine(workDir, asset.AssetName);
        string extractDir = Path.Combine(workDir, "extracted");
        Directory.CreateDirectory(extractDir);

        try
        {
            UpdateStatus($"Downloading Oflo v{asset.NormalizedVersion} ({asset.SizeBytes / (1024.0 * 1024.0):0.0} MB)...");
            using (var req = new HttpRequestMessage(HttpMethod.Get, asset.DownloadUrl))
            {
                req.Headers.TryAddWithoutValidation("User-Agent", $"Oflo/{_currentVersion}");
                using var resp = await _http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
                if (!resp.IsSuccessStatusCode)
                    throw new InvalidOperationException($"Download returned HTTP {(int)resp.StatusCode}.");

                await using var netStream = await resp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
                await using var fileStream = new FileStream(zipPath, FileMode.Create, FileAccess.Write, FileShare.None, 81920, true);
                await netStream.CopyToAsync(fileStream, ct).ConfigureAwait(false);
            }

            UpdateStatus($"Verifying Oflo v{asset.NormalizedVersion} (--self-test)...");
            ZipFile.ExtractToDirectory(zipPath, extractDir, overwriteFiles: true);

            string? stagedExe = Directory.EnumerateFiles(extractDir, "Oflo.exe", SearchOption.AllDirectories).FirstOrDefault();
            if (string.IsNullOrWhiteSpace(stagedExe) || new FileInfo(stagedExe).Length < 1024 * 1024)
                throw new InvalidOperationException("Downloaded archive did not contain a valid Oflo.exe binary.");

            // Isolated self-test BEFORE replacing the running taskbar-pinned binary
            var selfTestPsi = new ProcessStartInfo
            {
                FileName = stagedExe,
                UseShellExecute = false,
                CreateNoWindow = true,
                WorkingDirectory = Path.GetDirectoryName(stagedExe) ?? extractDir
            };
            selfTestPsi.ArgumentList.Add("--self-test");
            using (var stProc = Process.Start(selfTestPsi))
            {
                if (stProc == null) throw new InvalidOperationException("Could not launch downloaded Oflo.exe --self-test.");
                bool exited = await Task.Run(() => stProc.WaitForExit(30_000), ct).ConfigureAwait(false);
                if (!exited)
                {
                    try { stProc.Kill(entireProcessTree: true); } catch { }
                    throw new InvalidOperationException("Downloaded Oflo.exe --self-test timed out.");
                }
                if (stProc.ExitCode != 0)
                    throw new InvalidOperationException($"Downloaded Oflo.exe --self-test failed (exit {stProc.ExitCode}).");
            }

            string? runningExe = Environment.ProcessPath;
            string defaultHomeExe = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                "Offload",
                "dist",
                "Oflo.exe");
            var targets = CollectTargetExePaths(runningExe, DiscoverPinnedOfloShortcutTargets(), defaultHomeExe);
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
            File.WriteAllText(
                scriptPath,
                BuildApplyUpdatePowerShellScript(
                    Environment.ProcessId,
                    extractDir,
                    primaryExe,
                    primaryRoot,
                    localAideBinDir,
                    targetsJson,
                    asset.NormalizedVersion,
                    startedMinimized,
                    workDir),
                new UTF8Encoding(false));

            SaveState(new AutoUpdatePersistedState(
                LastCheckedUtc: DateTimeOffset.UtcNow,
                LastAppliedTag: asset.TagName,
                LastFailedTag: "",
                LastFailedUtc: null,
                LastStatus: $"Auto-updated taskbar app to v{asset.NormalizedVersion}"));
            UpdateStatus($"Applying Oflo v{asset.NormalizedVersion} to {targets.Count} pinned target(s) and restarting...");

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

            _requestAppShutdown();
            return new AutoUpdateApplyResult(
                true,
                true,
                $"Installing Oflo v{asset.NormalizedVersion} onto taskbar-pinned app and restarting...",
                asset.NormalizedVersion,
                targets);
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

# 1. Wait cleanly for the running Oflo.exe process to exit
for ($i = 0; $i -lt 30; $i++) {{
    if (-not (Get-Process -Id $parentPid -ErrorAction SilentlyContinue)) {{ break }}
    Start-Sleep -Milliseconds 300
}}
foreach ($p in @('Oflo','LocalAideMonitor','jstack-router','oflo-verifyd','oflo-node')) {{
    Get-Process -Name $p -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
}}
Start-Sleep -Milliseconds 600

function Copy-WithRetry([string]$src, [string]$dst) {{
    $parent = Split-Path -Parent $dst
    if ($parent -and -not (Test-Path -LiteralPath $parent)) {{ New-Item -ItemType Directory -Path $parent -Force | Out-Null }}
    for ($a = 1; $a -le 10; $a++) {{
        try {{ Copy-Item -LiteralPath $src -Destination $dst -Force; return $true }}
        catch {{ Start-Sleep -Milliseconds 400 }}
    }}
    return $false
}}

$stagedExe = Get-ChildItem -LiteralPath $extractDir -Filter 'Oflo.exe' -Recurse -File | Select-Object -First 1
$stagedIcon = Get-ChildItem -LiteralPath $extractDir -Filter 'app.ico' -Recurse -File | Select-Object -First 1

# 2. Overwrite EVERY pinned/installed Oflo.exe target and sibling app.ico
if ($stagedExe) {{
    foreach ($t in $targets) {{
        if ([string]::IsNullOrWhiteSpace($t)) {{ continue }}
        [void](Copy-WithRetry $stagedExe.FullName $t)
        if ($stagedIcon) {{
            [void](Copy-WithRetry $stagedIcon.FullName (Join-Path (Split-Path -Parent $t) 'app.ico'))
        }}
    }}
}}

# 3. Update all Rust cluster/router/MCP binaries in primary install root + ~/local-aide/bin
$rustBinNames = @('oflo-mcp.exe','jstack-router.exe','jstack-fast.exe','oflo-verifyd.exe','oflo-node.exe','jstack_graph_engine.dll')
$primaryRustBin = Join-Path $primaryRoot 'rust\bin'
foreach ($bn in $rustBinNames) {{
    $src = Get-ChildItem -LiteralPath $extractDir -Filter $bn -Recurse -File | Select-Object -First 1
    if ($src) {{
        [void](Copy-WithRetry $src.FullName (Join-Path $primaryRustBin $bn))
        [void](Copy-WithRetry $src.FullName (Join-Path $localAideBinDir $bn))
    }}
}}

# 4. Update harnesses.json, scripts, server-mode, and cluster training helpers
$harnesses = Get-ChildItem -LiteralPath $extractDir -Filter 'harnesses.json' -Recurse -File | Select-Object -First 1
if ($harnesses) {{ [void](Copy-WithRetry $harnesses.FullName (Join-Path $primaryRoot 'harnesses.json')) }}

foreach ($sn in @('build-oflo.ps1','build-oflo-node.ps1','build-rust.ps1','register-startup.ps1','reset-server-backend.ps1')) {{
    $sf = Get-ChildItem -LiteralPath $extractDir -Filter $sn -Recurse -File | Select-Object -First 1
    if ($sf) {{ [void](Copy-WithRetry $sf.FullName (Join-Path $primaryRoot (Join-Path 'scripts' $sn))) }}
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

foreach ($tf in @('cluster_trainer.py','run-training.ps1')) {{
    $tSrc = Get-ChildItem -LiteralPath $extractDir -Filter $tf -Recurse -File | Select-Object -First 1
    if ($tSrc) {{ [void](Copy-WithRetry $tSrc.FullName (Join-Path $primaryRoot (Join-Path 'local-aide\training-staging' $tf))) }}
}}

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

# 6. Relaunch updated taskbar-pinned Oflo.exe
$relaunchArgs = {relaunchArgs}
if (Test-Path -LiteralPath $primaryExe) {{
    if ($relaunchArgs) {{
        Start-Process -FilePath $primaryExe -ArgumentList $relaunchArgs -WorkingDirectory $primaryDir
    }} else {{
        Start-Process -FilePath $primaryExe -WorkingDirectory $primaryDir
    }}
}}

# 7. Clean up temp staging folder
Start-Sleep -Seconds 2
Remove-Item -LiteralPath $cleanupDir -Recurse -Force -ErrorAction SilentlyContinue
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

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        Stop();
        _runGate.Dispose();
        if (_ownsHttp) _http.Dispose();
    }
}
