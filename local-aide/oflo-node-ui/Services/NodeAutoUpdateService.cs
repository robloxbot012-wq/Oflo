using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Net.Http;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;

namespace OfloNode.Services;

public sealed record NodeAutoUpdateState(
    [property: JsonPropertyName("installedVersion")] string InstalledVersion = "",
    [property: JsonPropertyName("installedSha256")] string InstalledSha256 = "",
    [property: JsonPropertyName("lastSource")] string LastSource = "",
    [property: JsonPropertyName("lastStatus")] string LastStatus = "",
    [property: JsonPropertyName("lastError")] string LastError = "",
    [property: JsonPropertyName("lastFailedSha256")] string LastFailedSha256 = "",
    [property: JsonPropertyName("lastFailedUtc")] DateTimeOffset? LastFailedUtc = null,
    [property: JsonPropertyName("lastUpdatedUtc")] string LastUpdatedUtc = "");

/// <summary>
/// Built-in fault-tolerant automatic self-updater for the standalone OfloNode Cluster Appliance.
/// Supports:
/// - GitHub Releases polling (API + web-redirect fallback) with <c>SHA256SUMS.txt</c> digest verification
///   so both newer SemVer tags AND same-version hotfix refreshes update automatically;
/// - 3x download retry with exponential backoff;
/// - Active cluster training deferral check via <c>127.0.0.1:11438/oflo/node/status</c>;
/// - Dual pre-flight self-test (<c>oflo-node.exe --self-test</c> + <c>OfloNode.exe --self-test</c>);
/// - Atomic replacement across all installed/pinned paths + <c>.rollback.bak</c> 12s post-launch health guard
///   that automatically restores the previous known-good build if the new build fails to boot.
/// </summary>
public readonly record struct NodeSemVer(int Major, int Minor, int Patch, string Prerelease = "")
    : IComparable<NodeSemVer>
{
    public bool IsPrerelease => !string.IsNullOrEmpty(Prerelease);

    public string ToNormalizedString()
        => string.IsNullOrEmpty(Prerelease) ? $"{Major}.{Minor}.{Patch}" : $"{Major}.{Minor}.{Patch}-{Prerelease}";

    public int CompareTo(NodeSemVer other)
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
        if (!leftPre) return 1;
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

public sealed record NodeReleaseCandidate(
    string TagName,
    string NormalizedVersion,
    string DownloadUrl,
    string ChecksumsUrl,
    bool IsPrerelease);

public sealed class NodeAutoUpdateService : IDisposable
{
    public const string DefaultReleaseApiUrl = "https://api.github.com/repos/robloxbot012-wq/Oflo/releases/latest";
    public const string DefaultAssetName = "oflo-node-win-x64.zip";
    public const string DefaultStrataEngineAssetName = "strata-win-cuda12.zip";
    public const string DefaultChecksumsAssetName = "SHA256SUMS.txt";
    private static readonly Regex SemVerRegex = new(
        @"(?:^|[^0-9A-Za-z])v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?(?:\+[0-9A-Za-z.-]+)?",
        RegexOptions.Compiled);
    private static readonly TimeSpan FailedCooldown = TimeSpan.FromMinutes(30);
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = true
    };

    private readonly HttpClient _http;
    private readonly bool _ownsHttp;
    private readonly Action _requestShutdown;
    private readonly string _currentVersion;
    private readonly string _stateDir;
    private readonly string _statePath;
    private readonly string? _releaseApiUrlOverride;
    private readonly bool? _includePrereleasesOverride;
    private CancellationTokenSource? _cts;
    private bool _disposed;

    public string CurrentVersion => _currentVersion;
    public string StatePath => _statePath;

    public NodeAutoUpdateService(
        Action? requestShutdown = null,
        string? currentVersionOverride = null,
        string? stateDirOverride = null,
        HttpClient? httpClient = null,
        string? releaseApiUrlOverride = null,
        bool? includePrereleasesOverride = null)
    {
        _requestShutdown = requestShutdown ?? (() => { });
        _currentVersion = !string.IsNullOrWhiteSpace(currentVersionOverride)
            ? NormalizeSemVer(currentVersionOverride)
            : ResolveCurrentVersion();
        _stateDir = !string.IsNullOrWhiteSpace(stateDirOverride)
            ? stateDirOverride
            : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "local-aide", "state");
        _statePath = Path.Combine(_stateDir, "autoupdate-node-state.json");
        _releaseApiUrlOverride = releaseApiUrlOverride;
        _includePrereleasesOverride = includePrereleasesOverride;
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
    }

    public static string ResolveCurrentVersion()
    {
        try
        {
            var info = typeof(NodeAutoUpdateService).Assembly
                .GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion;
            if (TryParseSemVerFull(info, out _, out string normalized))
                return normalized;
            var av = typeof(NodeAutoUpdateService).Assembly.GetName().Version;
            if (av != null && (av.Major > 0 || av.Minor > 0 || av.Build > 0))
                return $"{av.Major}.{av.Minor}.{Math.Max(0, av.Build)}";
        }
        catch { }
        return "8.1.1";
    }

    public static bool TryParseSemVerFull(string? raw, out NodeSemVer parsed, out string normalized)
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
        parsed = new NodeSemVer(maj, min, pat, pre);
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

    public static bool IsNewerVersion(string? remote, string? current)
        => TryParseSemVerFull(remote, out var r, out _) && TryParseSemVerFull(current, out var c, out _) && r.CompareTo(c) > 0;

    public static bool IsSameOrNewerVersion(string? remote, string? current)
        => TryParseSemVerFull(remote, out var r, out _) && TryParseSemVerFull(current, out var c, out _) && r.CompareTo(c) >= 0;

    internal bool ResolveIncludePrereleases()
    {
        if (_includePrereleasesOverride.HasValue) return _includePrereleasesOverride.Value;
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
        return IsPrereleaseVersion(_currentVersion);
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

    internal static NodeReleaseCandidate? ParseReleaseFromJson(string jsonBody, bool includePrereleases)
    {
        if (string.IsNullOrWhiteSpace(jsonBody)) return null;
        using var doc = JsonDocument.Parse(jsonBody);
        var root = doc.RootElement;

        static NodeReleaseCandidate? ExtractOne(JsonElement obj, bool allowPre)
        {
            if (obj.ValueKind != JsonValueKind.Object) return null;
            if (obj.TryGetProperty("draft", out var dEl) && dEl.ValueKind == JsonValueKind.True) return null;
            bool isPre = obj.TryGetProperty("prerelease", out var pEl) && pEl.ValueKind == JsonValueKind.True;
            string tag = obj.TryGetProperty("tag_name", out var tEl) ? (tEl.GetString() ?? "") : "";
            string norm = NormalizeSemVer(tag);
            bool tagPre = IsPrereleaseVersion(tag);
            if (!allowPre && (isPre || tagPre)) return null;
            if (norm == "0.0.0") return null;

            string dlUrl = "";
            string sumsUrl = "";
            if (obj.TryGetProperty("assets", out var assets) && assets.ValueKind == JsonValueKind.Array)
            {
                foreach (var a in assets.EnumerateArray())
                {
                    string name = a.TryGetProperty("name", out var nEl) ? (nEl.GetString() ?? "") : "";
                    string u = a.TryGetProperty("browser_download_url", out var uEl) ? (uEl.GetString() ?? "") : "";
                    if (string.IsNullOrWhiteSpace(u)) continue;
                    if (name.Equals(DefaultAssetName, StringComparison.OrdinalIgnoreCase))
                        dlUrl = u;
                    else if (name.Equals(DefaultChecksumsAssetName, StringComparison.OrdinalIgnoreCase))
                        sumsUrl = u;
                }
            }
            if (string.IsNullOrWhiteSpace(dlUrl)) return null;
            return new NodeReleaseCandidate(tag, norm, dlUrl, sumsUrl, isPre || tagPre);
        }

        if (root.ValueKind == JsonValueKind.Object)
            return ExtractOne(root, allowPre: includePrereleases);

        if (root.ValueKind == JsonValueKind.Array)
        {
            NodeReleaseCandidate? best = null;
            foreach (var item in root.EnumerateArray())
            {
                var cand = ExtractOne(item, includePrereleases);
                if (cand != null && (best == null || CompareSemVer(cand.NormalizedVersion, best.NormalizedVersion) > 0))
                    best = cand;
            }
            return best;
        }
        return null;
    }

    internal static NodeReleaseCandidate? ParseReleaseFromAtomFeed(string atomXml, string repoBaseUrl, bool includePrereleases)
    {
        if (string.IsNullOrWhiteSpace(atomXml) || string.IsNullOrWhiteSpace(repoBaseUrl)) return null;
        string cleanBase = repoBaseUrl.TrimEnd('/');
        NodeReleaseCandidate? best = null;
        foreach (Match m in Regex.Matches(atomXml, @"/releases/tag/([^""'\s<>?#]+)", RegexOptions.IgnoreCase))
        {
            string tag = Uri.UnescapeDataString(m.Groups[1].Value).Trim();
            string norm = NormalizeSemVer(tag);
            if (norm == "0.0.0") continue;
            bool isPre = IsPrereleaseVersion(tag);
            if (!includePrereleases && isPre) continue;
            if (best == null || CompareSemVer(norm, best.NormalizedVersion) > 0)
            {
                string esc = Uri.EscapeDataString(tag);
                best = new NodeReleaseCandidate(
                    tag,
                    norm,
                    $"{cleanBase}/releases/download/{esc}/{DefaultAssetName}",
                    $"{cleanBase}/releases/download/{esc}/{DefaultChecksumsAssetName}",
                    isPre);
            }
        }
        return best;
    }

    /// <summary>
    /// Validates an extracted OfloNode v8.1+ payload contains <c>oflo-node.exe</c>, <c>oflo-rpc.exe</c>, and <c>fatbins/</c>
    /// without requiring legacy <c>strata/ggml-rpc-server.exe</c>.
    /// </summary>
    public static bool ValidateOfloNodePayload(string rootDir)
    {
        if (string.IsNullOrWhiteSpace(rootDir) || !Directory.Exists(rootDir)) return false;
        bool hasNode = Directory.EnumerateFiles(rootDir, "oflo-node.exe", SearchOption.AllDirectories).Any();
        bool hasRpc = Directory.EnumerateFiles(rootDir, "oflo-rpc.exe", SearchOption.AllDirectories).Any();
        bool hasFatbins = Directory.EnumerateDirectories(rootDir, "fatbins", SearchOption.AllDirectories)
            .Any(d => Directory.EnumerateFiles(d, "*.fatbin", SearchOption.AllDirectories).Any());
        return hasNode && hasRpc && hasFatbins;
    }

    /// <summary>
    /// Verifies and atomically stages <c>strata-win-cuda12.zip</c> into <c>&lt;engineDir&gt;\strata</c>
    /// on OfloNode appliances while keeping stock <c>&lt;engineDir&gt;</c> intact as fallback.
    /// </summary>
    public static bool StageStrataEngineDropInFromZip(string zipPath, string expectedSha256, string engineDir)
    {
        if (string.IsNullOrWhiteSpace(zipPath) || !File.Exists(zipPath) || string.IsNullOrWhiteSpace(engineDir))
            return false;

        string actualSha = ComputeFileSha256(zipPath);
        if (!string.IsNullOrWhiteSpace(expectedSha256)
            && !actualSha.Equals(expectedSha256.Trim(), StringComparison.OrdinalIgnoreCase))
            return false;

        string strataDir = Path.Combine(engineDir, "strata");
        string markerPath = Path.Combine(strataDir, ".strata-sha256");
        if (File.Exists(markerPath)
            && (File.Exists(Path.Combine(strataDir, "oflo-rpc.exe"))
                || File.Exists(Path.Combine(strataDir, "ggml-rpc-server.exe")))
            && File.ReadAllText(markerPath).Trim().Equals(actualSha, StringComparison.OrdinalIgnoreCase))
            return true;

        string stageDir = Path.Combine(engineDir, $".strata-staging-{Guid.NewGuid():N}");
        string backupDir = Path.Combine(engineDir, $".strata-backup-{Guid.NewGuid():N}");
        try
        {
            ExtractZipSafely(zipPath, stageDir);
            string? stagedRpc = Directory.EnumerateFiles(stageDir, "oflo-rpc.exe", SearchOption.AllDirectories).FirstOrDefault()
                ?? Directory.EnumerateFiles(stageDir, "oflo-engine.exe", SearchOption.AllDirectories).FirstOrDefault()
                ?? Directory.EnumerateFiles(stageDir, "ggml-rpc-server.exe", SearchOption.AllDirectories).FirstOrDefault()
                ?? Directory.EnumerateFiles(stageDir, "rpc-server.exe", SearchOption.AllDirectories).FirstOrDefault();
            if (string.IsNullOrWhiteSpace(stagedRpc))
                return false;
            string payloadRoot = Path.GetDirectoryName(stagedRpc) ?? stageDir;
            File.WriteAllText(Path.Combine(payloadRoot, ".strata-sha256"), actualSha + Environment.NewLine, Encoding.ASCII);

            Directory.CreateDirectory(engineDir);
            bool movedOld = false;
            if (Directory.Exists(strataDir))
            {
                try { Directory.Move(strataDir, backupDir); movedOld = true; }
                catch { return false; }
            }
            try { Directory.Move(payloadRoot, strataDir); }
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
        catch { return false; }
        finally
        {
            if (Directory.Exists(stageDir))
            {
                try { Directory.Delete(stageDir, recursive: true); } catch { }
            }
        }
    }

    private async Task TrySyncStrataEngineDropInAsync(string mainDownloadUrl, string checksumsBody, CancellationToken ct)
    {
        if (string.IsNullOrWhiteSpace(checksumsBody) || string.IsNullOrWhiteSpace(mainDownloadUrl)) return;
        string expectedStrataSha = ParseSha256ForAsset(checksumsBody, DefaultStrataEngineAssetName);
        if (string.IsNullOrWhiteSpace(expectedStrataSha)) return;

        string engineDir = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
            "local-aide", "engine");
        string markerPath = Path.Combine(engineDir, "strata", ".strata-sha256");
        if (File.Exists(markerPath)
            && (File.Exists(Path.Combine(engineDir, "strata", "oflo-rpc.exe"))
                || File.Exists(Path.Combine(engineDir, "strata", "ggml-rpc-server.exe")))
            && File.ReadAllText(markerPath).Trim().Equals(expectedStrataSha, StringComparison.OrdinalIgnoreCase))
            return;

        int lastSlash = mainDownloadUrl.LastIndexOf('/');
        if (lastSlash <= 0) return;
        string strataUrl = mainDownloadUrl[..(lastSlash + 1)] + DefaultStrataEngineAssetName;
        string tmpZip = Path.Combine(Path.GetTempPath(), $"oflonode-strata-{Guid.NewGuid():N}.zip");
        try
        {
            using var dlReq = new HttpRequestMessage(HttpMethod.Get, strataUrl);
            dlReq.Headers.TryAddWithoutValidation("User-Agent", $"OfloNode/{_currentVersion}");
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

    public static string ComputeFileSha256(string path)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        using var sha = SHA256.Create();
        return Convert.ToHexString(sha.ComputeHash(fs)).ToLowerInvariant();
    }

    public NodeAutoUpdateState LoadState()
    {
        return NodeJsonFileRecovery.LoadWithRecovery(
            _statePath,
            () => new NodeAutoUpdateState(),
            JsonOpts,
            out _,
            out _);
    }

    public void SaveState(NodeAutoUpdateState state)
    {
        try
        {
            NodeJsonFileRecovery.SaveWithBackup(_statePath, state, JsonOpts);
        }
        catch (Exception ex)
        {
            Trace.WriteLine($"[NodeAutoUpdateService] SaveState failed: {ex.Message}");
        }
    }

    public static bool ShouldApplyRelease(
        string remoteTag,
        string currentVersion,
        string? remoteAssetSha256,
        NodeAutoUpdateState state,
        DateTimeOffset nowUtc)
    {
        if (string.IsNullOrWhiteSpace(remoteTag) || !IsSameOrNewerVersion(remoteTag, currentVersion))
            return false;

        string cleanSha = (remoteAssetSha256 ?? "").Trim().ToLowerInvariant();
        if (!string.IsNullOrWhiteSpace(cleanSha)
            && !string.IsNullOrWhiteSpace(state.LastFailedSha256)
            && cleanSha.Equals(state.LastFailedSha256, StringComparison.OrdinalIgnoreCase)
            && state.LastFailedUtc.HasValue
            && nowUtc - state.LastFailedUtc.Value < FailedCooldown)
        {
            return false;
        }

        if (IsNewerVersion(remoteTag, currentVersion))
            return true;

        // Same-version hotfix refresh detection (strictly restricted to GitHub Releases; never
        // overwrite a LAN/coordinator-pushed build whose dynamic zip hash differs from SHA256SUMS.txt).
        bool fromLanPush = state.LastSource.Equals("lan-push", StringComparison.OrdinalIgnoreCase)
            || state.LastSource.Equals("coordinator-push", StringComparison.OrdinalIgnoreCase);
        if (!fromLanPush
            && !string.IsNullOrWhiteSpace(cleanSha)
            && !string.IsNullOrWhiteSpace(state.InstalledSha256)
            && !cleanSha.Equals(state.InstalledSha256, StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        return false;
    }

    public void StartBackgroundLoop()
    {
        if (_disposed || _cts != null) return;
        _cts = new CancellationTokenSource();
        var ct = _cts.Token;
        _ = Task.Run(async () =>
        {
            try { await Task.Delay(TimeSpan.FromSeconds(8), ct).ConfigureAwait(false); }
            catch (OperationCanceledException) { return; }

            while (!ct.IsCancellationRequested)
            {
                try { await CheckAndApplyAsync(ct).ConfigureAwait(false); }
                catch { }

                try { await Task.Delay(TimeSpan.FromMinutes(10), ct).ConfigureAwait(false); }
                catch (OperationCanceledException) { break; }
            }
        }, ct);
    }

    private async Task<bool> IsLocalNodeTrainingActiveAsync(CancellationToken ct)
    {
        try
        {
            using var req = new HttpRequestMessage(HttpMethod.Get, "http://127.0.0.1:11438/oflo/node/status");
            using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            cts.CancelAfter(TimeSpan.FromSeconds(2));
            using var resp = await _http.SendAsync(req, cts.Token).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode) return false;
            using var doc = JsonDocument.Parse(await resp.Content.ReadAsStringAsync(cts.Token).ConfigureAwait(false));
            if (doc.RootElement.TryGetProperty("trainingActive", out var ta) && ta.ValueKind == JsonValueKind.True)
                return true;
            if (doc.RootElement.TryGetProperty("workerPhase", out var wp))
            {
                string phase = (wp.GetString() ?? "").Trim().Replace("_", "").Replace("-", "");
                if (phase.Equals("training", StringComparison.OrdinalIgnoreCase)
                    || phase.Equals("syncing", StringComparison.OrdinalIgnoreCase)
                    || phase.Equals("pullingshard", StringComparison.OrdinalIgnoreCase)
                    || phase.Equals("uploadingdelta", StringComparison.OrdinalIgnoreCase)
                    || phase.Equals("evaloffload", StringComparison.OrdinalIgnoreCase)
                    || phase.Equals("syncingscripts", StringComparison.OrdinalIgnoreCase)
                    || phase.Equals("provisioningvenv", StringComparison.OrdinalIgnoreCase)
                    || phase.Equals("syncingmodel", StringComparison.OrdinalIgnoreCase)
                    || phase.Equals("rpcserving", StringComparison.OrdinalIgnoreCase)
                    || phase.Equals("slotserving", StringComparison.OrdinalIgnoreCase)
                    || phase.Equals("draftserving", StringComparison.OrdinalIgnoreCase)
                    || phase.Equals("draining", StringComparison.OrdinalIgnoreCase))
                {
                    return true;
                }
            }
        }
        catch { }
        return false;
    }

    internal async Task<NodeReleaseCandidate?> ResolveLatestReleaseCandidateAsync(CancellationToken ct = default)
    {
        string baseApiUrl = !string.IsNullOrWhiteSpace(_releaseApiUrlOverride)
            ? _releaseApiUrlOverride.Trim()
            : (Environment.GetEnvironmentVariable("OFLO_RELEASE_API_URL")?.Trim() is { Length: > 0 } envUrl
                ? envUrl
                : DefaultReleaseApiUrl);

        bool includePrereleases = ResolveIncludePrereleases();
        string effectiveApiUrl = ResolveEffectiveReleaseApiUrl(baseApiUrl, includePrereleases);

        NodeReleaseCandidate? cand = null;
        try
        {
            using var req = new HttpRequestMessage(HttpMethod.Get, effectiveApiUrl);
            req.Headers.TryAddWithoutValidation("Accept", "application/vnd.github+json");
            req.Headers.TryAddWithoutValidation("User-Agent", $"OfloNode/{_currentVersion}");

            using var resp = await _http.SendAsync(req, ct).ConfigureAwait(false);
            if (resp.IsSuccessStatusCode)
            {
                string body = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
                cand = ParseReleaseFromJson(body, includePrereleases);
            }
        }
        catch { }

        if (cand == null)
        {
            var repoMatch = Regex.Match(baseApiUrl, @"^https://api\.github\.com/repos/([^/]+/[^/]+)/releases(?:/latest|\?.*)?/?$", RegexOptions.IgnoreCase);
            if (repoMatch.Success)
            {
                string slug = repoMatch.Groups[1].Value;
                string repoBase = $"https://github.com/{slug}";
                if (includePrereleases)
                {
                    try
                    {
                        using var atomReq = new HttpRequestMessage(HttpMethod.Get, $"{repoBase}/releases.atom");
                        atomReq.Headers.TryAddWithoutValidation("User-Agent", $"OfloNode/{_currentVersion}");
                        using var atomResp = await _http.SendAsync(atomReq, ct).ConfigureAwait(false);
                        if (atomResp.IsSuccessStatusCode)
                        {
                            string xml = await atomResp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
                            cand = ParseReleaseFromAtomFeed(xml, repoBase, includePrereleases: true);
                        }
                    }
                    catch { }
                }
                if (cand == null)
                {
                    try
                    {
                        using var webReq = new HttpRequestMessage(HttpMethod.Get, $"{repoBase}/releases/latest");
                        webReq.Headers.TryAddWithoutValidation("User-Agent", $"OfloNode/{_currentVersion}");
                        using var webResp = await _http.SendAsync(webReq, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
                        string finalUrl = webResp.RequestMessage?.RequestUri?.ToString() ?? "";
                        var tagMatch = Regex.Match(finalUrl, @"/releases/tag/([^/?#]+)", RegexOptions.IgnoreCase);
                        if (tagMatch.Success)
                        {
                            string tag = Uri.UnescapeDataString(tagMatch.Groups[1].Value).Trim();
                            string norm = NormalizeSemVer(tag);
                            if (norm != "0.0.0")
                            {
                                string escTag = Uri.EscapeDataString(tag);
                                cand = new NodeReleaseCandidate(
                                    tag,
                                    norm,
                                    $"{repoBase}/releases/download/{escTag}/{DefaultAssetName}",
                                    $"{repoBase}/releases/download/{escTag}/{DefaultChecksumsAssetName}",
                                    IsPrereleaseVersion(tag));
                            }
                        }
                    }
                    catch { }
                }
            }
        }

        return cand;
    }

    public async Task<bool> CheckAndApplyAsync(CancellationToken ct = default)
    {
        var cand = await ResolveLatestReleaseCandidateAsync(ct).ConfigureAwait(false);
        if (cand == null || string.IsNullOrWhiteSpace(cand.TagName) || string.IsNullOrWhiteSpace(cand.DownloadUrl))
            return false;

        string tag = cand.TagName;
        string downloadUrl = cand.DownloadUrl;
        string checksumsUrl = cand.ChecksumsUrl;

        string checksumsBody = "";
        string expectedSha = "";
        if (!string.IsNullOrWhiteSpace(checksumsUrl))
        {
            try
            {
                using var shaReq = new HttpRequestMessage(HttpMethod.Get, checksumsUrl);
                shaReq.Headers.TryAddWithoutValidation("User-Agent", $"OfloNode/{_currentVersion}");
                using var shaResp = await _http.SendAsync(shaReq, ct).ConfigureAwait(false);
                if (shaResp.IsSuccessStatusCode)
                {
                    checksumsBody = await shaResp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
                    expectedSha = ParseSha256ForAsset(checksumsBody, DefaultAssetName);
                }
            }
            catch { }
        }

        await TrySyncStrataEngineDropInAsync(downloadUrl, checksumsBody, ct).ConfigureAwait(false);

        var prevState = LoadState();
        if (!ShouldApplyRelease(tag, _currentVersion, expectedSha, prevState, DateTimeOffset.UtcNow))
            return false;

        if (await IsLocalNodeTrainingActiveAsync(ct).ConfigureAwait(false))
            return false;

        string latestVer = NormalizeSemVer(tag);
        if (latestVer == "0.0.0") latestVer = tag.TrimStart('v');
        string workDir = Path.Combine(Path.GetTempPath(), $"oflonode-autoupdate-{latestVer}-{Guid.NewGuid():N}");
        string zipPath = Path.Combine(workDir, DefaultAssetName);
        string extractDir = Path.Combine(workDir, "extracted");
        Directory.CreateDirectory(extractDir);

        try
        {
            bool downloaded = false;
            for (int attempt = 1; attempt <= 3; attempt++)
            {
                try
                {
                    using var dlReq = new HttpRequestMessage(HttpMethod.Get, downloadUrl);
                    dlReq.Headers.TryAddWithoutValidation("User-Agent", $"OfloNode/{_currentVersion}");
                    using var dlResp = await _http.SendAsync(dlReq, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
                    if (!dlResp.IsSuccessStatusCode)
                        throw new InvalidOperationException($"HTTP {(int)dlResp.StatusCode}");
                    await using var net = await dlResp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
                    await using var fs = new FileStream(zipPath, FileMode.Create, FileAccess.Write, FileShare.None, 81920, true);
                    await net.CopyToAsync(fs, ct).ConfigureAwait(false);
                    await fs.FlushAsync(ct).ConfigureAwait(false);
                    downloaded = true;
                    break;
                }
                catch when (attempt < 3 && !ct.IsCancellationRequested)
                {
                    await Task.Delay(1500 * attempt, ct).ConfigureAwait(false);
                }
            }
            if (!downloaded) return false;

            string actualSha = ComputeFileSha256(zipPath);
            if (!string.IsNullOrWhiteSpace(expectedSha)
                && !actualSha.Equals(expectedSha, StringComparison.OrdinalIgnoreCase))
            {
                SaveState(prevState with
                {
                    LastFailedSha256 = expectedSha,
                    LastFailedUtc = DateTimeOffset.UtcNow,
                    LastError = $"SHA-256 mismatch ({actualSha} != {expectedSha})"
                });
                return false;
            }

            ExtractZipSafely(zipPath, extractDir);
            string? stagedExe = Directory.EnumerateFiles(extractDir, "OfloNode.exe", SearchOption.AllDirectories).FirstOrDefault();
            string? stagedDaemon = Directory.EnumerateFiles(extractDir, "oflo-node.exe", SearchOption.AllDirectories).FirstOrDefault();
            if (string.IsNullOrWhiteSpace(stagedExe) || new FileInfo(stagedExe).Length < 512 * 1024)
                return false;

            foreach (string? testBin in new[] { stagedDaemon, stagedExe })
            {
                if (string.IsNullOrWhiteSpace(testBin)) continue;
                var stPsi = new ProcessStartInfo
                {
                    FileName = testBin,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    WorkingDirectory = Path.GetDirectoryName(testBin) ?? extractDir
                };
                stPsi.ArgumentList.Add("--self-test");
                stPsi.Environment["LOCAL_AIDE_STATE_DIR"] = _stateDir;
                using var st = Process.Start(stPsi);
                if (st == null || !st.WaitForExit(90_000) || st.ExitCode != 0)
                {
                    SaveState(prevState with
                    {
                        LastFailedSha256 = actualSha,
                        LastFailedUtc = DateTimeOffset.UtcNow,
                        LastError = $"Self-test failed on {Path.GetFileName(testBin)}"
                    });
                    return false;
                }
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
$newSha = {Q(actualSha)}
$cleanupDir = {Q(workDir)}
$stateDir = {Q(_stateDir)}
$logPath = Join-Path $stateDir 'autoupdate-node-apply.log'
$stateJsonPath = Join-Path $stateDir 'autoupdate-node-state.json'
try {{ New-Item -ItemType Directory -Path $stateDir -Force | Out-Null }} catch {{ }}

function Write-ApplyLog([string]$msg) {{
    try {{
        Add-Content -LiteralPath $logPath -Value ""[$([DateTimeOffset]::UtcNow.ToString('o'))] $msg"" -Encoding UTF8 -ErrorAction SilentlyContinue
    }} catch {{ }}
}}

function Stop-NodeWorkers {{
    foreach ($pn in @('OfloNode','oflo-node','oflo-verifyd','oflo-engine','oflo-rpc','llama-server','rpc-server','ggml-rpc-server')) {{
        Get-Process -Name $pn -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    }}
}}

function Copy-WithRetry([string]$src, [string]$dst) {{
    $parent = Split-Path -Parent $dst
    if ($parent -and -not (Test-Path -LiteralPath $parent)) {{ New-Item -ItemType Directory -Path $parent -Force | Out-Null }}
    $tmpDst = ""$dst.updating.$([Guid]::NewGuid().ToString('N').Substring(0,8))""
    for ($a = 1; $a -le 24; $a++) {{
        try {{
            Copy-Item -LiteralPath $src -Destination $tmpDst -Force
            Move-Item -LiteralPath $tmpDst -Destination $dst -Force
            return $true
        }} catch {{
            try {{ if (Test-Path -LiteralPath $tmpDst) {{ Remove-Item -LiteralPath $tmpDst -Force -ErrorAction SilentlyContinue }} }} catch {{ }}
            if ($a % 4 -eq 0) {{ Stop-NodeWorkers }}
            if ($a -eq 24) {{ Write-ApplyLog ""Copy failed after 24 attempts: $src -> $dst ($($_.Exception.Message))"" }}
            Start-Sleep -Milliseconds 500
        }}
    }}
    return $false
}}

function Launch-NodeExe([string]$exePath, [string]$workDir) {{
    $cmdLine = {(startedMinimized ? "'\"' + $exePath + '\" --minimized'" : "'\"' + $exePath + '\"'")}
    try {{
        $cim = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{{ CommandLine = $cmdLine; CurrentDirectory = $workDir }}
        if ($null -ne $cim -and $cim.ReturnValue -eq 0) {{
            Write-ApplyLog ""Relaunched via Win32_Process: $cmdLine (pid=$($cim.ProcessId))""
            return $true
        }}
    }} catch {{ }}
    try {{
        {(startedMinimized ? "Start-Process -FilePath $exePath -ArgumentList '--minimized' -WorkingDirectory $workDir" : "Start-Process -FilePath $exePath -WorkingDirectory $workDir")}
        Write-ApplyLog ""Relaunched via Start-Process: $cmdLine""
        return $true
    }} catch {{
        Write-ApplyLog ""Relaunch failed: $($_.Exception.Message)""
        return $false
    }}
}}

Write-ApplyLog ""Starting OfloNode apply to v$newVersion (sha=$newSha, parentPid=$parentPid, primaryExe=$primaryExe)""

for ($i = 0; $i -lt 30; $i++) {{
    if (-not (Get-Process -Id $parentPid -ErrorAction SilentlyContinue)) {{ break }}
    Start-Sleep -Milliseconds 300
}}
Stop-NodeWorkers
Start-Sleep -Milliseconds 800

$targets = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
[void]$targets.Add($primaryExe)
try {{
    $wsh = New-Object -ComObject WScript.Shell
    foreach ($lnkDir in @(
        (Join-Path $env:APPDATA 'Microsoft\Internet Explorer\Quick Launch\User Pinned\TaskBar'),
        (Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs')
    )) {{
        if (-not (Test-Path -LiteralPath $lnkDir)) {{ continue }}
        Get-ChildItem -LiteralPath $lnkDir -Filter '*.lnk' -ErrorAction SilentlyContinue | ForEach-Object {{
            try {{
                $t = $wsh.CreateShortcut($_.FullName).TargetPath
                if ($t -and ([System.IO.Path]::GetFileName($t) -ieq 'OfloNode.exe')) {{ [void]$targets.Add($t) }}
            }} catch {{ }}
        }}
    }}
}} catch {{ }}

$uiBak = ""$primaryExe.rollback.bak""
$daemonPrimary = Join-Path $primaryDir 'oflo-node.exe'
$daemonBak = ""$daemonPrimary.rollback.bak""
if (Test-Path -LiteralPath $primaryExe) {{ Copy-Item -LiteralPath $primaryExe -Destination $uiBak -Force -ErrorAction SilentlyContinue }}
if (Test-Path -LiteralPath $daemonPrimary) {{ Copy-Item -LiteralPath $daemonPrimary -Destination $daemonBak -Force -ErrorAction SilentlyContinue }}

$stagedUi = Get-ChildItem -LiteralPath $extractDir -Filter 'OfloNode.exe' -Recurse -File | Select-Object -First 1
$stagedDaemon = Get-ChildItem -LiteralPath $extractDir -Filter 'oflo-node.exe' -Recurse -File | Select-Object -First 1
$stagedVerifyd = Get-ChildItem -LiteralPath $extractDir -Filter 'oflo-verifyd.exe' -Recurse -File | Select-Object -First 1
$stagedEngine = Get-ChildItem -LiteralPath $extractDir -Filter 'oflo-engine.exe' -Recurse -File | Select-Object -First 1
$stagedRpc = Get-ChildItem -LiteralPath $extractDir -Filter 'oflo-rpc.exe' -Recurse -File | Select-Object -First 1
$stagedFatbins = Get-ChildItem -LiteralPath $extractDir -Filter 'fatbins' -Recurse -Directory | Select-Object -First 1
$stagedIcon = Get-ChildItem -LiteralPath $extractDir -Filter 'app.ico' -Recurse -File | Select-Object -First 1
$smEntry = Get-ChildItem -LiteralPath $extractDir -Filter 'server-mode.ps1' -Recurse -File | Select-Object -First 1
$trainClusterDir = Get-ChildItem -LiteralPath $extractDir -Filter 'training-cluster' -Recurse -Directory | Select-Object -First 1
$trainEntry = Get-ChildItem -LiteralPath $extractDir -Filter 'cluster_worker_runner.py' -Recurse -File | Select-Object -First 1

$allOk = $true
foreach ($targetExe in $targets) {{
    $dir = Split-Path -Parent $targetExe
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
    if ($stagedUi) {{
        $okUi = Copy-WithRetry $stagedUi.FullName $targetExe
        if (-not $okUi) {{ $allOk = $false }}
        Write-ApplyLog ""Replaced OfloNode.exe target $targetExe : ok=$okUi""
    }}
    if ($stagedDaemon) {{
        $okD = Copy-WithRetry $stagedDaemon.FullName (Join-Path $dir 'oflo-node.exe')
        if (-not $okD) {{ $allOk = $false }}
    }}
    if ($stagedVerifyd) {{ [void](Copy-WithRetry $stagedVerifyd.FullName (Join-Path $dir 'oflo-verifyd.exe')) }}
    if ($stagedEngine) {{ [void](Copy-WithRetry $stagedEngine.FullName (Join-Path $dir 'oflo-engine.exe')) }}
    if ($stagedRpc) {{ [void](Copy-WithRetry $stagedRpc.FullName (Join-Path $dir 'oflo-rpc.exe')) }}
    if ($stagedFatbins) {{
        $fbDst = Join-Path $dir 'fatbins'
        New-Item -ItemType Directory -Path $fbDst -Force | Out-Null
        Get-ChildItem -LiteralPath $stagedFatbins.FullName -Recurse -File -Filter '*.fatbin' | ForEach-Object {{
            $rel = $_.FullName.Substring($stagedFatbins.FullName.Length).TrimStart('\')
            $targetFb = Join-Path $fbDst $rel
            $targetFbParent = Split-Path -Parent $targetFb
            if (-not (Test-Path -LiteralPath $targetFbParent)) {{ New-Item -ItemType Directory -Path $targetFbParent -Force | Out-Null }}
            [void](Copy-WithRetry $_.FullName $targetFb)
        }}
    }}
    if ($stagedIcon) {{ [void](Copy-WithRetry $stagedIcon.FullName (Join-Path $dir 'app.ico')) }}
    if ($smEntry) {{
        $smDst = Join-Path $dir 'server-mode'
        New-Item -ItemType Directory -Path $smDst -Force | Out-Null
        Get-ChildItem -LiteralPath $smEntry.DirectoryName | ForEach-Object {{
            Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $smDst $_.Name) -Recurse -Force -ErrorAction SilentlyContinue
        }}
    }}
    if ($trainClusterDir) {{
        $tcDst = Join-Path $dir 'training-cluster'
        if (Test-Path -LiteralPath $tcDst) {{
            Remove-Item -LiteralPath $tcDst -Recurse -Force -ErrorAction SilentlyContinue
        }}
        New-Item -ItemType Directory -Path $tcDst -Force | Out-Null
        Get-ChildItem -LiteralPath $trainClusterDir.FullName | ForEach-Object {{
            Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $tcDst $_.Name) -Recurse -Force -ErrorAction SilentlyContinue
        }}
    }}
    if ($trainEntry) {{
        $trDst = Join-Path $dir 'local-aide\training-staging'
        New-Item -ItemType Directory -Path $trDst -Force | Out-Null
        Get-ChildItem -LiteralPath $trainEntry.DirectoryName | ForEach-Object {{
            Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $trDst $_.Name) -Recurse -Force -ErrorAction SilentlyContinue
        }}
    }}
}}

$uk = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\OfloNode'
if (Test-Path -LiteralPath $uk) {{
    Set-ItemProperty -Path $uk -Name 'DisplayVersion' -Value $newVersion -ErrorAction SilentlyContinue
}}

$launched = $false
if (Test-Path -LiteralPath $primaryExe) {{
    $launched = Launch-NodeExe $primaryExe $primaryDir
}}

$healthy = $false
if ($launched -and $allOk) {{
    for ($h = 0; $h -lt 90; $h++) {{
        Start-Sleep -Milliseconds 500
        try {{
            $r = Invoke-RestMethod -Uri 'http://127.0.0.1:11438/oflo/node/status' -TimeoutSec 2 -ErrorAction Stop
            if ($null -ne $r) {{ $healthy = $true; break }}
        }} catch {{ }}
    }}
}}

if ($healthy) {{
    $stateObj = @{{
        installedVersion = $newVersion
        installedSha256 = $newSha
        lastSource = 'github-release'
        lastStatus = ""Updated to v$newVersion (GitHub Releases)""
        lastError = ''
        lastUpdatedUtc = [DateTimeOffset]::UtcNow.ToString('o')
    }}
    try {{ ($stateObj | ConvertTo-Json -Depth 4) | Set-Content -LiteralPath $stateJsonPath -Encoding UTF8 }} catch {{ }}
    Remove-Item -LiteralPath $uiBak,$daemonBak -Force -ErrorAction SilentlyContinue
    Write-ApplyLog ""Apply complete & verified healthy for OfloNode v$newVersion""
}} else {{
    Write-ApplyLog ""WARNING: New OfloNode v$newVersion failed post-launch health check; rolling back!""
    Stop-NodeWorkers
    Start-Sleep -Milliseconds 600
    if (Test-Path -LiteralPath $uiBak) {{ [void](Copy-WithRetry $uiBak $primaryExe) }}
    if (Test-Path -LiteralPath $daemonBak) {{ [void](Copy-WithRetry $daemonBak $daemonPrimary) }}
    if (Test-Path -LiteralPath $primaryExe) {{ [void](Launch-NodeExe $primaryExe $primaryDir) }}
    $failObj = @{{
        installedVersion = ''
        installedSha256 = ''
        lastSource = 'github-release'
        lastStatus = ""Rolled back failed update v$newVersion""
        lastError = 'post_launch_health_check_failed'
        lastFailedSha256 = $newSha
        lastFailedUtc = [DateTimeOffset]::UtcNow.ToString('o')
        lastUpdatedUtc = [DateTimeOffset]::UtcNow.ToString('o')
    }}
    try {{ ($failObj | ConvertTo-Json -Depth 4) | Set-Content -LiteralPath $stateJsonPath -Encoding UTF8 }} catch {{ }}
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
        if (_ownsHttp) _http.Dispose();
    }
}
