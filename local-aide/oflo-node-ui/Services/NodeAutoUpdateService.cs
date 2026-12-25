using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Net.Http;
using System.Reflection;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace OfloNode.Services;

/// <summary>
/// Built-in automatic self-updater for the standalone OfloNode Cluster Appliance.
/// Checks GitHub Releases for <c>oflo-node-win-x64.zip</c>, verifies the downloaded
/// <c>OfloNode.exe --self-test</c> before replacing, then overwrites every taskbar-pinned
/// and installed <c>OfloNode.exe</c> + <c>oflo-node.exe</c> + <c>server-mode/</c> in place
/// and relaunches cleanly.
/// </summary>
public sealed class NodeAutoUpdateService : IDisposable
{
    public const string DefaultReleaseApiUrl = "https://api.github.com/repos/robloxbot012-wq/Oflo/releases/latest";
    public const string DefaultAssetName = "oflo-node-win-x64.zip";
    private static readonly Regex SemVerRegex = new(@"(\d+)\.(\d+)\.(\d+)", RegexOptions.Compiled);

    private readonly HttpClient _http;
    private readonly Action _requestShutdown;
    private readonly string _currentVersion;
    private CancellationTokenSource? _cts;
    private bool _disposed;

    public string CurrentVersion => _currentVersion;

    public NodeAutoUpdateService(Action? requestShutdown = null, string? currentVersionOverride = null)
    {
        _requestShutdown = requestShutdown ?? (() => { });
        _currentVersion = !string.IsNullOrWhiteSpace(currentVersionOverride)
            ? currentVersionOverride.Trim()
            : ResolveCurrentVersion();
        _http = new HttpClient { Timeout = TimeSpan.FromSeconds(300) };
    }

    public static string ResolveCurrentVersion()
    {
        try
        {
            var info = typeof(NodeAutoUpdateService).Assembly
                .GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion;
            if (TryParseSemVer(info, out var v))
                return $"{v.Major}.{v.Minor}.{v.Build}";
            var av = typeof(NodeAutoUpdateService).Assembly.GetName().Version;
            if (av != null && (av.Major > 0 || av.Minor > 0 || av.Build > 0))
                return $"{av.Major}.{av.Minor}.{Math.Max(0, av.Build)}";
        }
        catch { }
        return "2.8.0";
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

    public static bool IsNewerVersion(string? remote, string? current)
        => TryParseSemVer(remote, out var r) && TryParseSemVer(current, out var c) && r > c;

    public void StartBackgroundLoop()
    {
        if (_disposed || _cts != null) return;
        _cts = new CancellationTokenSource();
        var ct = _cts.Token;
        _ = Task.Run(async () =>
        {
            try { await Task.Delay(TimeSpan.FromSeconds(10), ct).ConfigureAwait(false); }
            catch (OperationCanceledException) { return; }

            while (!ct.IsCancellationRequested)
            {
                try { await CheckAndApplyAsync(ct).ConfigureAwait(false); }
                catch { }

                try { await Task.Delay(TimeSpan.FromMinutes(15), ct).ConfigureAwait(false); }
                catch (OperationCanceledException) { break; }
            }
        }, ct);
    }

    public async Task<bool> CheckAndApplyAsync(CancellationToken ct = default)
    {
        string apiUrl = Environment.GetEnvironmentVariable("OFLO_RELEASE_API_URL")?.Trim() is { Length: > 0 } envUrl
            ? envUrl
            : DefaultReleaseApiUrl;

        string tag = "";
        string? downloadUrl = null;
        try
        {
            using var req = new HttpRequestMessage(HttpMethod.Get, apiUrl);
            req.Headers.TryAddWithoutValidation("Accept", "application/vnd.github+json");
            req.Headers.TryAddWithoutValidation("User-Agent", $"OfloNode/{_currentVersion}");

            using var resp = await _http.SendAsync(req, ct).ConfigureAwait(false);
            if (resp.IsSuccessStatusCode)
            {
                using var doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false));
                var root = doc.RootElement;
                tag = root.TryGetProperty("tag_name", out var tEl) ? (tEl.GetString() ?? "") : "";
                if (root.TryGetProperty("assets", out var assets) && assets.ValueKind == JsonValueKind.Array)
                {
                    foreach (var a in assets.EnumerateArray())
                    {
                        string name = a.TryGetProperty("name", out var nEl) ? (nEl.GetString() ?? "") : "";
                        if (name.Equals(DefaultAssetName, StringComparison.OrdinalIgnoreCase))
                        {
                            downloadUrl = a.TryGetProperty("browser_download_url", out var uEl) ? uEl.GetString() : null;
                            break;
                        }
                    }
                }
            }
        }
        catch { }

        if (string.IsNullOrWhiteSpace(downloadUrl))
        {
            var repoMatch = Regex.Match(apiUrl, @"^https://api\.github\.com/repos/([^/]+/[^/]+)/releases/latest/?$", RegexOptions.IgnoreCase);
            if (repoMatch.Success)
            {
                string slug = repoMatch.Groups[1].Value;
                using var webReq = new HttpRequestMessage(HttpMethod.Get, $"https://github.com/{slug}/releases/latest");
                webReq.Headers.TryAddWithoutValidation("User-Agent", $"OfloNode/{_currentVersion}");
                using var webResp = await _http.SendAsync(webReq, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
                string finalUrl = webResp.RequestMessage?.RequestUri?.ToString() ?? "";
                var tagMatch = Regex.Match(finalUrl, @"/releases/tag/([^/?#]+)", RegexOptions.IgnoreCase);
                if (tagMatch.Success)
                {
                    tag = Uri.UnescapeDataString(tagMatch.Groups[1].Value).Trim();
                    downloadUrl = $"https://github.com/{slug}/releases/download/{Uri.EscapeDataString(tag)}/{DefaultAssetName}";
                }
            }
        }

        if (string.IsNullOrWhiteSpace(tag) || string.IsNullOrWhiteSpace(downloadUrl) || !IsNewerVersion(tag, _currentVersion))
            return false;

        string latestVer = TryParseSemVer(tag, out var parsed) ? $"{parsed.Major}.{parsed.Minor}.{parsed.Build}" : tag.TrimStart('v');
        string workDir = Path.Combine(Path.GetTempPath(), $"oflonode-autoupdate-{latestVer}-{Guid.NewGuid():N}");
        string zipPath = Path.Combine(workDir, DefaultAssetName);
        string extractDir = Path.Combine(workDir, "extracted");
        Directory.CreateDirectory(extractDir);

        try
        {
            using (var dlReq = new HttpRequestMessage(HttpMethod.Get, downloadUrl))
            {
                dlReq.Headers.TryAddWithoutValidation("User-Agent", $"OfloNode/{_currentVersion}");
                using var dlResp = await _http.SendAsync(dlReq, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
                if (!dlResp.IsSuccessStatusCode) return false;
                await using var net = await dlResp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
                await using var fs = new FileStream(zipPath, FileMode.Create, FileAccess.Write, FileShare.None, 81920, true);
                await net.CopyToAsync(fs, ct).ConfigureAwait(false);
            }

            ZipFile.ExtractToDirectory(zipPath, extractDir, overwriteFiles: true);
            string? stagedExe = Directory.EnumerateFiles(extractDir, "OfloNode.exe", SearchOption.AllDirectories).FirstOrDefault();
            if (string.IsNullOrWhiteSpace(stagedExe) || new FileInfo(stagedExe).Length < 1024 * 1024)
                return false;

            var stPsi = new ProcessStartInfo
            {
                FileName = stagedExe,
                UseShellExecute = false,
                CreateNoWindow = true,
                WorkingDirectory = Path.GetDirectoryName(stagedExe) ?? extractDir
            };
            stPsi.ArgumentList.Add("--self-test");
            using (var st = Process.Start(stPsi))
            {
                if (st == null || !st.WaitForExit(90_000) || st.ExitCode != 0)
                    return false;
            }

            string primaryExe = Environment.ProcessPath
                ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "OfloNode", "OfloNode.exe");
            string primaryDir = Path.GetDirectoryName(primaryExe)
                ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "OfloNode");
            bool startedMinimized = Environment.GetCommandLineArgs()
                .Any(a => a.Equals("--minimized", StringComparison.OrdinalIgnoreCase));

            static string Q(string s) => "'" + (s ?? "").Replace("'", "''") + "'";
            string scriptPath = Path.Combine(workDir, "apply-oflonode-update.ps1");
            string ps = $@"
$ErrorActionPreference = 'Continue'
$parentPid = {Environment.ProcessId}
$extractDir = {Q(extractDir)}
$primaryExe = {Q(primaryExe)}
$primaryDir = {Q(primaryDir)}
$newVersion = {Q(latestVer)}
$cleanupDir = {Q(workDir)}

for ($i = 0; $i -lt 30; $i++) {{
    if (-not (Get-Process -Id $parentPid -ErrorAction SilentlyContinue)) {{ break }}
    Start-Sleep -Milliseconds 300
}}
foreach ($p in @('OfloNode','oflo-node')) {{
    Get-Process -Name $p -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
}}
Start-Sleep -Milliseconds 600

$targets = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
[void]$targets.Add($primaryExe)
try {{
    $wsh = New-Object -ComObject WScript.Shell
    $tb = Join-Path $env:APPDATA 'Microsoft\Internet Explorer\Quick Launch\User Pinned\TaskBar\OfloNode.lnk'
    if (Test-Path -LiteralPath $tb) {{
        $t = $wsh.CreateShortcut($tb).TargetPath
        if ($t -and ([System.IO.Path]::GetFileName($t) -ieq 'OfloNode.exe')) {{ [void]$targets.Add($t) }}
    }}
}} catch {{ }}

$stagedUi = Get-ChildItem -LiteralPath $extractDir -Filter 'OfloNode.exe' -Recurse -File | Select-Object -First 1
$stagedDaemon = Get-ChildItem -LiteralPath $extractDir -Filter 'oflo-node.exe' -Recurse -File | Select-Object -First 1
$stagedIcon = Get-ChildItem -LiteralPath $extractDir -Filter 'app.ico' -Recurse -File | Select-Object -First 1
$smEntry = Get-ChildItem -LiteralPath $extractDir -Filter 'server-mode.ps1' -Recurse -File | Select-Object -First 1

foreach ($targetExe in $targets) {{
    $dir = Split-Path -Parent $targetExe
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
    if ($stagedUi) {{ Copy-Item -LiteralPath $stagedUi.FullName -Destination $targetExe -Force -ErrorAction SilentlyContinue }}
    if ($stagedDaemon) {{ Copy-Item -LiteralPath $stagedDaemon.FullName -Destination (Join-Path $dir 'oflo-node.exe') -Force -ErrorAction SilentlyContinue }}
    if ($stagedIcon) {{ Copy-Item -LiteralPath $stagedIcon.FullName -Destination (Join-Path $dir 'app.ico') -Force -ErrorAction SilentlyContinue }}
    if ($smEntry) {{
        $smDst = Join-Path $dir 'server-mode'
        New-Item -ItemType Directory -Path $smDst -Force | Out-Null
        Get-ChildItem -LiteralPath $smEntry.DirectoryName | ForEach-Object {{
            Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $smDst $_.Name) -Recurse -Force -ErrorAction SilentlyContinue
        }}
    }}
}}

$uk = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\OfloNode'
if (Test-Path -LiteralPath $uk) {{
    Set-ItemProperty -Path $uk -Name 'DisplayVersion' -Value $newVersion -ErrorAction SilentlyContinue
}}

if (Test-Path -LiteralPath $primaryExe) {{
    {(startedMinimized ? "Start-Process -FilePath $primaryExe -ArgumentList '--minimized' -WorkingDirectory $primaryDir" : "Start-Process -FilePath $primaryExe -WorkingDirectory $primaryDir")}
}}
Start-Sleep -Seconds 2
Remove-Item -LiteralPath $cleanupDir -Recurse -Force -ErrorAction SilentlyContinue
";
            File.WriteAllText(scriptPath, ps, new UTF8Encoding(false));

            var psi = new ProcessStartInfo
            {
                FileName = "powershell",
                UseShellExecute = false,
                CreateNoWindow = true,
                WindowStyle = ProcessWindowStyle.Hidden
            };
            psi.ArgumentList.Add("-NoProfile");
            psi.ArgumentList.Add("-ExecutionPolicy");
            psi.ArgumentList.Add("Bypass");
            psi.ArgumentList.Add("-File");
            psi.ArgumentList.Add(scriptPath);
            Process.Start(psi);

            _requestShutdown();
            return true;
        }
        catch
        {
            try { if (Directory.Exists(workDir)) Directory.Delete(workDir, recursive: true); } catch { }
            return false;
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_cts != null)
        {
            try { _cts.Cancel(); } catch { }
            try { _cts.Dispose(); } catch { }
            _cts = null;
        }
        _http.Dispose();
    }
}
