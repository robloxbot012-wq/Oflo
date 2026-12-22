using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services.Collectors;

public sealed class GitHubCollector : IDisposable
{
    private readonly string _cachePath;
    private readonly TimeSpan _refreshInterval;
    private readonly GitHubAuthService? _authService;
    private readonly object _gate = new();
    private CancellationTokenSource? _cts;
    private GitHubSnapshot _latest;

    public event Action<GitHubSnapshot>? SnapshotUpdated;

    public GitHubCollector(string stateDir, int refreshSeconds = 600, GitHubAuthService? authService = null)
    {
        _cachePath = Path.Combine(stateDir, "github-cache.json");
        _refreshInterval = TimeSpan.FromSeconds(Math.Max(60, refreshSeconds));
        _authService = authService;
        _latest = LoadCache() ?? GitHubSnapshot.Empty;
    }

    public GitHubAuthService? AuthService => _authService;

    public GitHubSnapshot Latest
    {
        get { lock (_gate) return _latest; }
    }

    public void Start()
    {
        if (_cts != null) return;
        _cts = new CancellationTokenSource();
        var ct = _cts.Token;
        _ = Task.Run(async () =>
        {
            await RefreshAsync(ct);
            using var timer = new PeriodicTimer(_refreshInterval);
            while (await timer.WaitForNextTickAsync(ct))
            {
                await RefreshAsync(ct);
            }
        }, ct);
    }

    public async Task<GitHubSnapshot> RefreshAsync(CancellationToken ct = default)
    {
        try
        {
            DateTimeOffset nowUtc = DateTimeOffset.UtcNow;
            string fromIso = nowUtc.AddDays(-364).ToString("yyyy-MM-ddTHH:mm:ssZ", CultureInfo.InvariantCulture);
            string toIso = nowUtc.ToString("yyyy-MM-ddTHH:mm:ssZ", CultureInfo.InvariantCulture);

            string graphqlQuery =
                "query($from: DateTime!, $to: DateTime!) { " +
                "  viewer { " +
                "    login " +
                "    contributionsCollection(from: $from, to: $to) { " +
                "      totalCommitContributions " +
                "      totalPullRequestContributions " +
                "      contributionCalendar { weeks { contributionDays { date contributionCount } } } " +
                "      commitContributionsByRepository(maxRepositories: 40) { " +
                "        repository { nameWithOwner pushedAt } " +
                "        contributions(first: 100) { nodes { commitCount occurredAt } } " +
                "      } " +
                "    } " +
                "    pullRequests(first: 100, orderBy: {field: CREATED_AT, direction: DESC}) { " +
                "      nodes { number title state createdAt mergedAt url repository { nameWithOwner } } " +
                "    } " +
                "  } " +
                "}";

            string gqlJson;
            string eventsJson;
            var resolvedAuth = _authService?.ResolveAccessToken();
            if (resolvedAuth.HasValue && _authService != null)
            {
                string token = resolvedAuth.Value.Token;
                gqlJson = await _authService.PostGraphQlAsync(
                    token,
                    graphqlQuery,
                    new Dictionary<string, object> { ["from"] = fromIso, ["to"] = toIso },
                    ct);
                string login = ExtractLogin(gqlJson) ?? "";
                if (string.IsNullOrWhiteSpace(login))
                    throw new InvalidOperationException("GitHub token did not return a viewer login.");
                eventsJson = await _authService.GetRestJsonAsync(token, $"users/{login}/events?per_page=100", ct);
            }
            else
            {
                gqlJson = await RunGhAsync(
                    new[] { "api", "graphql", "-f", $"query={graphqlQuery}", "-f", $"from={fromIso}", "-f", $"to={toIso}" },
                    ct);

                string login = ExtractLogin(gqlJson) ?? "";
                if (string.IsNullOrWhiteSpace(login))
                    throw new InvalidOperationException("GitHub not authenticated (add a PAT in Settings or sign in via gh CLI).");
                eventsJson = await RunGhAsync(
                    new[] { "api", $"users/{login}/events?per_page=100" },
                    ct);
            }

            var snapshot = ParsePayloads(gqlJson, eventsJson, nowUtc);
            lock (_gate) _latest = snapshot;
            SaveCache(snapshot);
            SnapshotUpdated?.Invoke(snapshot);
            return snapshot;
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception ex)
        {
            GitHubSnapshot fallback;
            lock (_gate)
            {
                var baseSnap = _latest.LastRefreshedUtc != DateTimeOffset.MinValue
                    ? _latest
                    : (LoadCache() ?? GitHubSnapshot.Empty);
                fallback = baseSnap with
                {
                    IsFromCache = true,
                    Error = $"Offline / gh error: {ex.Message}"
                };
                _latest = fallback;
            }
            SnapshotUpdated?.Invoke(fallback);
            return fallback;
        }
    }

    public static GitHubSnapshot ParsePayloads(string gqlJson, string eventsJson, DateTimeOffset nowUtc)
    {
        using var gqlDoc = JsonDocument.Parse(gqlJson);
        var viewer = gqlDoc.RootElement.GetProperty("data").GetProperty("viewer");
        string login = viewer.GetProperty("login").GetString() ?? "";
        var contrib = viewer.GetProperty("contributionsCollection");

        int annualCommits = contrib.TryGetProperty("totalCommitContributions", out var tc) ? tc.GetInt32() : 0;

        var dailyCommitMap = new Dictionary<DateOnly, int>();
        if (contrib.TryGetProperty("contributionCalendar", out var cal)
            && cal.TryGetProperty("weeks", out var weeks))
        {
            foreach (var w in weeks.EnumerateArray())
            {
                if (!w.TryGetProperty("contributionDays", out var days)) continue;
                foreach (var d in days.EnumerateArray())
                {
                    string dateStr = d.GetProperty("date").GetString() ?? "";
                    int cnt = d.GetProperty("contributionCount").GetInt32();
                    if (DateOnly.TryParseExact(dateStr, "yyyy-MM-dd", CultureInfo.InvariantCulture, DateTimeStyles.None, out var day))
                    {
                        dailyCommitMap[day] = cnt;
                    }
                }
            }
        }

        var repoCommitsList = new List<(string Repo, DateTimeOffset OccurredUtc, int Count, DateTimeOffset? LastPushed)>();
        if (contrib.TryGetProperty("commitContributionsByRepository", out var byRepo))
        {
            foreach (var entry in byRepo.EnumerateArray())
            {
                var repoEl = entry.GetProperty("repository");
                string repoName = repoEl.GetProperty("nameWithOwner").GetString() ?? "";
                DateTimeOffset? lastPushed = repoEl.TryGetProperty("pushedAt", out var pEl) && pEl.ValueKind == JsonValueKind.String
                    && DateTimeOffset.TryParse(pEl.GetString(), CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal, out var lp)
                    ? lp : null;

                if (entry.TryGetProperty("contributions", out var cObj) && cObj.TryGetProperty("nodes", out var nodes))
                {
                    foreach (var n in nodes.EnumerateArray())
                    {
                        int count = n.GetProperty("commitCount").GetInt32();
                        if (DateTimeOffset.TryParse(n.GetProperty("occurredAt").GetString(), CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal, out var occ))
                        {
                            repoCommitsList.Add((repoName, occ, count, lastPushed));
                        }
                    }
                }
            }
        }

        var prs = new List<GitHubPrItem>();
        if (viewer.TryGetProperty("pullRequests", out var prObj) && prObj.TryGetProperty("nodes", out var prNodes))
        {
            foreach (var p in prNodes.EnumerateArray())
            {
                string repoName = p.GetProperty("repository").GetProperty("nameWithOwner").GetString() ?? "";
                int number = p.GetProperty("number").GetInt32();
                string title = p.GetProperty("title").GetString() ?? "";
                string state = p.GetProperty("state").GetString() ?? "OPEN";
                DateTimeOffset created = DateTimeOffset.Parse(p.GetProperty("createdAt").GetString()!, CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal);
                DateTimeOffset? merged = p.TryGetProperty("mergedAt", out var mEl) && mEl.ValueKind == JsonValueKind.String
                    && DateTimeOffset.TryParse(mEl.GetString(), CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal, out var mDt)
                    ? mDt : null;
                string url = p.TryGetProperty("url", out var uEl) ? (uEl.GetString() ?? "") : "";
                prs.Add(new GitHubPrItem(repoName, number, title, state, created, merged, url));
            }
        }

        var pushes = new List<GitHubPushItem>();
        if (!string.IsNullOrWhiteSpace(eventsJson))
        {
            using var evDoc = JsonDocument.Parse(eventsJson);
            if (evDoc.RootElement.ValueKind == JsonValueKind.Array)
            {
                foreach (var ev in evDoc.RootElement.EnumerateArray())
                {
                    string type = ev.TryGetProperty("type", out var tEl) ? (tEl.GetString() ?? "") : "";
                    if (!string.Equals(type, "PushEvent", StringComparison.Ordinal)) continue;

                    string repoName = ev.TryGetProperty("repo", out var rEl) && rEl.TryGetProperty("name", out var nEl)
                        ? (nEl.GetString() ?? "") : "";
                    if (!DateTimeOffset.TryParse(ev.GetProperty("created_at").GetString(), CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal, out var ts))
                        continue;

                    string branch = "main";
                    int commitCount = 1;
                    string headMsg = "Push";
                    if (ev.TryGetProperty("payload", out var pay))
                    {
                        if (pay.TryGetProperty("ref", out var refEl))
                            branch = (refEl.GetString() ?? "").Replace("refs/heads/", "");
                        if (pay.TryGetProperty("size", out var szEl) && szEl.ValueKind == JsonValueKind.Number)
                            commitCount = Math.Max(1, szEl.GetInt32());
                        if (pay.TryGetProperty("commits", out var cArr) && cArr.ValueKind == JsonValueKind.Array && cArr.GetArrayLength() > 0)
                        {
                            var lastCommit = cArr[cArr.GetArrayLength() - 1];
                            if (lastCommit.TryGetProperty("message", out var msgEl))
                            {
                                string full = msgEl.GetString() ?? "Push";
                                int nl = full.IndexOf('\n');
                                headMsg = nl >= 0 ? full[..nl] : full;
                            }
                        }
                    }
                    pushes.Add(new GitHubPushItem(repoName, branch, commitCount, headMsg, ts));
                }
            }
        }

        var todayLocal = DateOnly.FromDateTime(nowUtc.ToLocalTime().Date);
        var byWindow = new Dictionary<TimeWindow, GitHubWindowStats>();
        foreach (TimeWindow w in Enum.GetValues(typeof(TimeWindow)))
        {
            byWindow[w] = BuildWindowStats(w, todayLocal, annualCommits, dailyCommitMap, repoCommitsList, prs, pushes);
        }

        var calendarDays = dailyCommitMap
            .OrderBy(kv => kv.Key)
            .Select(kv => new GitHubCalendarDay(kv.Key, kv.Value))
            .ToList();
        int totalYearContrib = dailyCommitMap.Values.Sum();

        return new GitHubSnapshot(
            AccountLogin: login,
            LastRefreshedUtc: nowUtc,
            IsFromCache: false,
            Error: null,
            ByWindow: byWindow,
            RecentPrs: prs.OrderByDescending(p => p.CreatedUtc).Take(25).ToList(),
            RecentPushes: pushes.OrderByDescending(p => p.TimestampUtc).Take(25).ToList(),
            ContributionCalendar: calendarDays,
            TotalYearContributions: totalYearContrib);
    }

    private static GitHubWindowStats BuildWindowStats(
        TimeWindow window,
        DateOnly todayLocal,
        int annualCommits,
        Dictionary<DateOnly, int> calendarCounts,
        List<(string Repo, DateTimeOffset OccurredUtc, int Count, DateTimeOffset? LastPushed)> repoCommits,
        List<GitHubPrItem> prs,
        List<GitHubPushItem> pushes)
    {
        bool InWin(DateTimeOffset ts) => Domain.UsageAggregator.IsInWindow(DateOnly.FromDateTime(ts.ToLocalTime().Date), todayLocal, window);

        var winPushes = pushes.Where(p => InWin(p.TimestampUtc)).ToList();
        var winRepoCommits = repoCommits.Where(c => InWin(c.OccurredUtc)).ToList();
        var winPrsOpened = prs.Where(p => InWin(p.CreatedUtc)).ToList();
        var winPrsMerged = prs.Where(p => p.MergedUtc.HasValue && InWin(p.MergedUtc.Value)).ToList();

        int commitsCount = window == TimeWindow.AllTime
            ? Math.Max(annualCommits, winRepoCommits.Sum(c => c.Count))
            : Math.Max(winRepoCommits.Sum(c => c.Count), winPushes.Sum(p => p.CommitCount));

        int pushesCount = winPushes.Count;

        var repoMap = new Dictionary<string, (int Pushes, int Commits, int Opened, int Merged, DateTimeOffset? Last)>(StringComparer.OrdinalIgnoreCase);
        void EnsureRepo(string name)
        {
            if (!repoMap.ContainsKey(name))
                repoMap[name] = (0, 0, 0, 0, null);
        }

        foreach (var c in winRepoCommits)
        {
            EnsureRepo(c.Repo);
            var cur = repoMap[c.Repo];
            var last = cur.Last == null || c.OccurredUtc > cur.Last ? c.OccurredUtc : cur.Last;
            repoMap[c.Repo] = (cur.Pushes, cur.Commits + c.Count, cur.Opened, cur.Merged, last);
        }
        foreach (var p in winPushes)
        {
            EnsureRepo(p.RepoName);
            var cur = repoMap[p.RepoName];
            var last = cur.Last == null || p.TimestampUtc > cur.Last ? p.TimestampUtc : cur.Last;
            repoMap[p.RepoName] = (cur.Pushes + 1, cur.Commits, cur.Opened, cur.Merged, last);
        }
        foreach (var pr in winPrsOpened)
        {
            EnsureRepo(pr.RepoName);
            var cur = repoMap[pr.RepoName];
            var last = cur.Last == null || pr.CreatedUtc > cur.Last ? pr.CreatedUtc : cur.Last;
            repoMap[pr.RepoName] = (cur.Pushes, cur.Commits, cur.Opened + 1, cur.Merged, last);
        }
        foreach (var pr in winPrsMerged)
        {
            EnsureRepo(pr.RepoName);
            var cur = repoMap[pr.RepoName];
            repoMap[pr.RepoName] = (cur.Pushes, cur.Commits, cur.Opened, cur.Merged + 1, cur.Last);
        }

        var topRepos = repoMap
            .Select(kv => new GitHubRepoStat(
                kv.Key,
                kv.Value.Commits,
                kv.Value.Pushes,
                kv.Value.Opened,
                kv.Value.Merged,
                kv.Value.Last))
            .OrderByDescending(r => r.Commits)
            .ThenByDescending(r => r.PrsOpened + r.PrsMerged)
            .ThenByDescending(r => r.Pushes)
            .Take(12)
            .ToList();

        int days = window == TimeWindow.Today ? 1 : window == TimeWindow.Days7 ? 7 : 30;
        var cadence = new List<DailyGitHubPoint>(days);
        for (int i = days - 1; i >= 0; i--)
        {
            var d = todayLocal.AddDays(-i);
            int dCommits = calendarCounts.TryGetValue(d, out int calC) ? calC : 0;
            int dPushes = winPushes.Count(p => DateOnly.FromDateTime(p.TimestampUtc.ToLocalTime().Date) == d);
            int dOpen = prs.Count(p => DateOnly.FromDateTime(p.CreatedUtc.ToLocalTime().Date) == d);
            int dMerged = prs.Count(p => p.MergedUtc.HasValue && DateOnly.FromDateTime(p.MergedUtc.Value.ToLocalTime().Date) == d);
            cadence.Add(new DailyGitHubPoint(d, dCommits, dPushes, dOpen, dMerged));
        }

        return new GitHubWindowStats(
            Window: window,
            Pushes: pushesCount,
            Commits: commitsCount,
            PrsOpened: winPrsOpened.Count,
            PrsMerged: winPrsMerged.Count,
            TopRepos: topRepos,
            DailyCadence: cadence);
    }

    private static string? ExtractLogin(string gqlJson)
    {
        try
        {
            using var doc = JsonDocument.Parse(gqlJson);
            return doc.RootElement.GetProperty("data").GetProperty("viewer").GetProperty("login").GetString();
        }
        catch
        {
            return null;
        }
    }

    private static async Task<string> RunGhAsync(string[] args, CancellationToken ct)
    {
        var psi = new ProcessStartInfo
        {
            FileName = "gh",
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true
        };
        foreach (var a in args) psi.ArgumentList.Add(a);

        using var proc = Process.Start(psi) ?? throw new InvalidOperationException("Failed to launch gh CLI.");
        using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        timeoutCts.CancelAfter(TimeSpan.FromSeconds(15));

        var stdOutTask = proc.StandardOutput.ReadToEndAsync();
        var stdErrTask = proc.StandardError.ReadToEndAsync();
        await proc.WaitForExitAsync(timeoutCts.Token);

        string stdout = await stdOutTask;
        string stderr = await stdErrTask;
        if (proc.ExitCode != 0)
            throw new InvalidOperationException(string.IsNullOrWhiteSpace(stderr) ? $"gh exited with {proc.ExitCode}" : stderr.Trim());

        return stdout;
    }

    private static readonly JsonSerializerOptions CacheJsonOpts = new()
    {
        Converters = { new DateOnlyJsonConverter() }
    };

    private GitHubSnapshot? LoadCache()
    {
        try
        {
            if (!File.Exists(_cachePath)) return null;
            var dto = JsonSerializer.Deserialize<GitHubCacheDto>(File.ReadAllText(_cachePath), CacheJsonOpts);
            if (dto == null) return null;

            var byWindow = new Dictionary<TimeWindow, GitHubWindowStats>();
            foreach (TimeWindow w in Enum.GetValues(typeof(TimeWindow)))
            {
                var found = dto.Windows?.FirstOrDefault(x => x.Window == w);
                byWindow[w] = found ?? new GitHubWindowStats(w, 0, 0, 0, 0, Array.Empty<GitHubRepoStat>(), Array.Empty<DailyGitHubPoint>());
            }

            return new GitHubSnapshot(
                AccountLogin: dto.AccountLogin,
                LastRefreshedUtc: dto.LastRefreshedUtc,
                IsFromCache: false,
                Error: null,
                ByWindow: byWindow,
                RecentPrs: dto.RecentPrs ?? new List<GitHubPrItem>(),
                RecentPushes: dto.RecentPushes ?? new List<GitHubPushItem>(),
                ContributionCalendar: dto.ContributionCalendar ?? new List<GitHubCalendarDay>(),
                TotalYearContributions: dto.TotalYearContributions);
        }
        catch
        {
            return null;
        }
    }

    internal void SaveCache(GitHubSnapshot snap)
    {
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(_cachePath)!);
            var dto = new GitHubCacheDto(
                snap.AccountLogin,
                snap.LastRefreshedUtc,
                snap.ByWindow.Values.ToList(),
                snap.RecentPrs.ToList(),
                snap.RecentPushes.ToList(),
                snap.CalendarDays.ToList(),
                snap.TotalYearContributions);
            string tmp = _cachePath + ".tmp";
            File.WriteAllText(tmp, JsonSerializer.Serialize(dto, CacheJsonOpts));
            File.Move(tmp, _cachePath, overwrite: true);
        }
        catch
        {
        }
    }

    private sealed record GitHubCacheDto(
        string AccountLogin,
        DateTimeOffset LastRefreshedUtc,
        List<GitHubWindowStats>? Windows,
        List<GitHubPrItem>? RecentPrs,
        List<GitHubPushItem>? RecentPushes,
        List<GitHubCalendarDay>? ContributionCalendar = null,
        int TotalYearContributions = 0);

    private sealed class DateOnlyJsonConverter : JsonConverter<DateOnly>
    {
        public override DateOnly Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
            => DateOnly.ParseExact(reader.GetString()!, "yyyy-MM-dd", CultureInfo.InvariantCulture);

        public override void Write(Utf8JsonWriter writer, DateOnly value, JsonSerializerOptions options)
            => writer.WriteStringValue(value.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture));
    }

    public void Dispose()
    {
        _cts?.Cancel();
        _cts?.Dispose();
    }
}
