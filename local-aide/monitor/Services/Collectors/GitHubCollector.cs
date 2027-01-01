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
                "query($from: DateTime!, $to: DateTime!, $since: GitTimestamp!) { " +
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
                "    repositories(first: 40, ownerAffiliations: [OWNER, COLLABORATOR], orderBy: {field: PUSHED_AT, direction: DESC}) { " +
                "      nodes { " +
                "        nameWithOwner isPrivate pushedAt " +
                "        defaultBranchRef { " +
                "          target { " +
                "            ... on Commit { " +
                "              history(first: 100, since: $since) { " +
                "                nodes { oid committedDate author { name email user { login } } messageHeadline } " +
                "              } " +
                "            } " +
                "          } " +
                "        } " +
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
                    new Dictionary<string, object> { ["from"] = fromIso, ["to"] = toIso, ["since"] = fromIso },
                    ct);
                string login = ExtractLogin(gqlJson) ?? "";
                if (string.IsNullOrWhiteSpace(login))
                    throw new InvalidOperationException("GitHub token did not return a viewer login.");
                eventsJson = await _authService.GetRestJsonAsync(token, $"users/{login}/events?per_page=100", ct);
            }
            else
            {
                gqlJson = await RunGhAsync(
                    new[] { "api", "graphql", "-f", $"query={graphqlQuery}", "-f", $"from={fromIso}", "-f", $"to={toIso}", "-f", $"since={fromIso}" },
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
        using var gqlDoc = JsonDocument.Parse(string.IsNullOrWhiteSpace(gqlJson) ? "{}" : gqlJson);
        if (!TryGetObject(gqlDoc.RootElement, "data", out var data)
            || !TryGetObject(data, "viewer", out var viewer))
        {
            return EmptySnapshot(nowUtc);
        }

        string login = ReadString(viewer, "login");
        JsonElement contrib = TryGetObject(viewer, "contributionsCollection", out var contribEl)
            ? contribEl
            : default;

        int annualCommits = contrib.ValueKind == JsonValueKind.Object
            && contrib.TryGetProperty("totalCommitContributions", out var tc)
            && tc.TryGetInt32(out int annual)
            ? annual : 0;

        var dailyCommitMap = new Dictionary<DateOnly, int>();
        if (contrib.ValueKind == JsonValueKind.Object
            && contrib.TryGetProperty("contributionCalendar", out var cal)
            && cal.ValueKind == JsonValueKind.Object
            && cal.TryGetProperty("weeks", out var weeks)
            && weeks.ValueKind == JsonValueKind.Array)
        {
            foreach (var w in weeks.EnumerateArray())
            {
                if (w.ValueKind != JsonValueKind.Object
                    || !w.TryGetProperty("contributionDays", out var days)
                    || days.ValueKind != JsonValueKind.Array)
                    continue;
                foreach (var d in days.EnumerateArray())
                {
                    if (d.ValueKind != JsonValueKind.Object) continue;
                    string dateStr = ReadString(d, "date");
                    int cnt = d.TryGetProperty("contributionCount", out var cntEl) && cntEl.TryGetInt32(out int c) ? c : 0;
                    if (DateOnly.TryParseExact(dateStr, "yyyy-MM-dd", CultureInfo.InvariantCulture, DateTimeStyles.None, out var day))
                    {
                        dailyCommitMap[day] = cnt;
                    }
                }
            }
        }

        var repoCommitsList = new List<(string Repo, DateTimeOffset OccurredUtc, int Count, DateTimeOffset? LastPushed)>();
        if (contrib.ValueKind == JsonValueKind.Object
            && contrib.TryGetProperty("commitContributionsByRepository", out var byRepo)
            && byRepo.ValueKind == JsonValueKind.Array)
        {
            foreach (var entry in byRepo.EnumerateArray())
            {
                if (entry.ValueKind != JsonValueKind.Object
                    || !TryGetObject(entry, "repository", out var repoEl))
                    continue;
                string repoName = ReadString(repoEl, "nameWithOwner");
                DateTimeOffset? lastPushed = repoEl.TryGetProperty("pushedAt", out var pEl) && pEl.ValueKind == JsonValueKind.String
                    && DateTimeOffset.TryParse(pEl.GetString(), CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal, out var lp)
                    ? lp : null;

                if (entry.TryGetProperty("contributions", out var cObj)
                    && cObj.ValueKind == JsonValueKind.Object
                    && cObj.TryGetProperty("nodes", out var nodes)
                    && nodes.ValueKind == JsonValueKind.Array)
                {
                    foreach (var n in nodes.EnumerateArray())
                    {
                        if (n.ValueKind != JsonValueKind.Object) continue;
                        int count = n.TryGetProperty("commitCount", out var ccEl) && ccEl.TryGetInt32(out int cc) ? cc : 0;
                        if (n.TryGetProperty("occurredAt", out var occEl)
                            && occEl.ValueKind == JsonValueKind.String
                            && DateTimeOffset.TryParse(occEl.GetString(), CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal, out var occ))
                        {
                            repoCommitsList.Add((repoName, occ, count, lastPushed));
                        }
                    }
                }
            }
        }

        var prs = new List<GitHubPrItem>();
        if (viewer.TryGetProperty("pullRequests", out var prObj)
            && prObj.ValueKind == JsonValueKind.Object
            && prObj.TryGetProperty("nodes", out var prNodes)
            && prNodes.ValueKind == JsonValueKind.Array)
        {
            foreach (var p in prNodes.EnumerateArray())
            {
                if (p.ValueKind != JsonValueKind.Object) continue;
                string repoName = TryGetObject(p, "repository", out var prRepo)
                    ? ReadString(prRepo, "nameWithOwner")
                    : "";
                if (!p.TryGetProperty("number", out var numEl) || !numEl.TryGetInt32(out int number))
                    continue;
                string title = ReadString(p, "title");
                string state = p.TryGetProperty("state", out var stEl) && stEl.ValueKind == JsonValueKind.String
                    ? (stEl.GetString() ?? "OPEN") : "OPEN";
                if (!p.TryGetProperty("createdAt", out var createdEl)
                    || createdEl.ValueKind != JsonValueKind.String
                    || !DateTimeOffset.TryParse(createdEl.GetString(), CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal, out var created))
                    continue;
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
            try
            {
                using var evDoc = JsonDocument.Parse(eventsJson);
                if (evDoc.RootElement.ValueKind == JsonValueKind.Array)
                {
                    foreach (var ev in evDoc.RootElement.EnumerateArray())
                    {
                        if (ev.ValueKind != JsonValueKind.Object) continue;
                        string type = ev.TryGetProperty("type", out var tEl) ? (tEl.GetString() ?? "") : "";
                        if (!string.Equals(type, "PushEvent", StringComparison.Ordinal)) continue;

                        string repoName = ev.TryGetProperty("repo", out var rEl)
                            && rEl.ValueKind == JsonValueKind.Object
                            && rEl.TryGetProperty("name", out var nEl)
                            ? (nEl.GetString() ?? "") : "";
                        if (!ev.TryGetProperty("created_at", out var createdAtEl)
                            || createdAtEl.ValueKind != JsonValueKind.String
                            || !DateTimeOffset.TryParse(createdAtEl.GetString(), CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal, out var ts))
                            continue;

                        string branch = "main";
                        int commitCount = 1;
                        string headMsg = "Push";
                        if (ev.TryGetProperty("payload", out var pay) && pay.ValueKind == JsonValueKind.Object)
                        {
                            if (pay.TryGetProperty("ref", out var refEl))
                                branch = (refEl.GetString() ?? "").Replace("refs/heads/", "");
                            if (pay.TryGetProperty("size", out var szEl) && szEl.ValueKind == JsonValueKind.Number && szEl.TryGetInt32(out int sz))
                                commitCount = Math.Max(1, sz);
                            if (pay.TryGetProperty("commits", out var cArr) && cArr.ValueKind == JsonValueKind.Array && cArr.GetArrayLength() > 0)
                            {
                                var lastCommit = cArr[cArr.GetArrayLength() - 1];
                                if (lastCommit.ValueKind == JsonValueKind.Object && lastCommit.TryGetProperty("message", out var msgEl))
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
            catch (JsonException)
            {
            }
        }

        var todayLocal = DateOnly.FromDateTime(nowUtc.ToLocalTime().Date);
        var minDay = todayLocal.AddDays(-364);

        // Merge authenticated private & public repo commit history into dailyCommitMap & repoCommitsList.
        // GitHub's contributionCalendar omits private repo commits when profile private-contributions is OFF
        // or when commits use secondary/local git emails. Deduplicate by commit SHA (oid) and filter strictly
        // to commits authored by the viewer so upstream fork commits by third parties are never counted.
        if (viewer.TryGetProperty("repositories", out var reposObj)
            && reposObj.TryGetProperty("nodes", out var repoNodes)
            && repoNodes.ValueKind == JsonValueKind.Array)
        {
            var seenOids = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            var repoHistoryDayCounts = new Dictionary<DateOnly, int>();
            var existingRepoDayCounts = new Dictionary<(string Repo, DateOnly Day), int>();
            foreach (var rc in repoCommitsList)
            {
                var d = DateOnly.FromDateTime(rc.OccurredUtc.ToLocalTime().Date);
                var key = (rc.Repo.ToLowerInvariant(), d);
                existingRepoDayCounts[key] = existingRepoDayCounts.TryGetValue(key, out int prev) ? prev + rc.Count : rc.Count;
            }
            var extraRepoDayBuckets = new Dictionary<(string Repo, DateOnly Day), (string CanonicalRepo, DateTimeOffset LatestUtc, DateTimeOffset? LastPushed, int Count)>();

            foreach (var repoNode in repoNodes.EnumerateArray())
            {
                if (repoNode.ValueKind != JsonValueKind.Object) continue;
                string repoName = repoNode.TryGetProperty("nameWithOwner", out var rnEl) ? (rnEl.GetString() ?? "") : "";
                if (string.IsNullOrWhiteSpace(repoName)) continue;

                bool viewerOwnsRepo = !string.IsNullOrWhiteSpace(login)
                    && repoName.StartsWith(login + "/", StringComparison.OrdinalIgnoreCase);
                DateTimeOffset? lastPushed = repoNode.TryGetProperty("pushedAt", out var pEl) && pEl.ValueKind == JsonValueKind.String
                    && DateTimeOffset.TryParse(pEl.GetString(), CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal, out var lp)
                    ? lp : null;

                if (!repoNode.TryGetProperty("defaultBranchRef", out var dbr) || dbr.ValueKind != JsonValueKind.Object) continue;
                if (!dbr.TryGetProperty("target", out var tgt) || tgt.ValueKind != JsonValueKind.Object) continue;
                if (!tgt.TryGetProperty("history", out var hist) || hist.ValueKind != JsonValueKind.Object) continue;
                if (!hist.TryGetProperty("nodes", out var cNodes) || cNodes.ValueKind != JsonValueKind.Array) continue;

                foreach (var cNode in cNodes.EnumerateArray())
                {
                    if (cNode.ValueKind != JsonValueKind.Object) continue;
                    string oid = cNode.TryGetProperty("oid", out var oidEl) ? (oidEl.GetString() ?? "") : "";
                    if (!string.IsNullOrEmpty(oid) && !seenOids.Add(oid)) continue;

                    string? authorLogin = null;
                    string authorEmail = "";
                    if (cNode.TryGetProperty("author", out var authEl) && authEl.ValueKind == JsonValueKind.Object)
                    {
                        if (authEl.TryGetProperty("email", out var emEl) && emEl.ValueKind == JsonValueKind.String)
                            authorEmail = (emEl.GetString() ?? "").Trim();
                        if (authEl.TryGetProperty("user", out var uEl) && uEl.ValueKind == JsonValueKind.Object
                            && uEl.TryGetProperty("login", out var ulEl) && ulEl.ValueKind == JsonValueKind.String)
                        {
                            authorLogin = (ulEl.GetString() ?? "").Trim();
                        }
                    }

                    bool isViewerCommit = false;
                    if (!string.IsNullOrWhiteSpace(authorLogin))
                    {
                        isViewerCommit = string.Equals(authorLogin, login, StringComparison.OrdinalIgnoreCase);
                    }
                    else if (!string.IsNullOrWhiteSpace(login) && !string.IsNullOrWhiteSpace(authorEmail))
                    {
                        isViewerCommit = authorEmail.Contains(login, StringComparison.OrdinalIgnoreCase)
                            || (viewerOwnsRepo && (authorEmail.EndsWith("@localhost", StringComparison.OrdinalIgnoreCase)
                                || authorEmail.EndsWith(".localhost", StringComparison.OrdinalIgnoreCase)
                                || authorEmail.EndsWith(".local", StringComparison.OrdinalIgnoreCase)
                                || authorEmail.EndsWith(".localdomain", StringComparison.OrdinalIgnoreCase)));
                    }
                    if (!isViewerCommit) continue;

                    if (!cNode.TryGetProperty("committedDate", out var cdEl) || cdEl.ValueKind != JsonValueKind.String) continue;
                    if (!DateTimeOffset.TryParse(cdEl.GetString(), CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal, out var committedUtc)) continue;

                    var localDay = DateOnly.FromDateTime(committedUtc.ToLocalTime().Date);
                    if (localDay < minDay || localDay > todayLocal) continue;

                    repoHistoryDayCounts[localDay] = repoHistoryDayCounts.TryGetValue(localDay, out int dc) ? dc + 1 : 1;

                    var rk = (repoName.ToLowerInvariant(), localDay);
                    if (extraRepoDayBuckets.TryGetValue(rk, out var b))
                    {
                        extraRepoDayBuckets[rk] = (
                            b.CanonicalRepo,
                            committedUtc > b.LatestUtc ? committedUtc : b.LatestUtc,
                            b.LastPushed ?? lastPushed,
                            b.Count + 1);
                    }
                    else
                    {
                        extraRepoDayBuckets[rk] = (repoName, committedUtc, lastPushed, 1);
                    }
                }
            }

            foreach (var kv in repoHistoryDayCounts)
            {
                int prev = dailyCommitMap.TryGetValue(kv.Key, out int existing) ? existing : 0;
                if (kv.Value > prev)
                    dailyCommitMap[kv.Key] = kv.Value;
            }

            foreach (var kv in extraRepoDayBuckets)
            {
                int already = existingRepoDayCounts.TryGetValue(kv.Key, out int ex) ? ex : 0;
                int delta = kv.Value.Count - already;
                if (delta > 0)
                {
                    repoCommitsList.Add((kv.Value.CanonicalRepo, kv.Value.LatestUtc, delta, kv.Value.LastPushed));
                }
            }
        }

        // Ensure annualCommits reflects merged private + public contributions
        int mergedYearTotal = dailyCommitMap.Values.Sum();
        if (mergedYearTotal > annualCommits)
            annualCommits = mergedYearTotal;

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

        int calendarWinCommits = cadence.Sum(d => d.Commits);
        int commitsCount = window == TimeWindow.AllTime
            ? Math.Max(annualCommits, Math.Max(winRepoCommits.Sum(c => c.Count), calendarWinCommits))
            : Math.Max(calendarWinCommits, Math.Max(winRepoCommits.Sum(c => c.Count), winPushes.Sum(p => p.CommitCount)));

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
            if (!TryGetObject(doc.RootElement, "data", out var data)
                || !TryGetObject(data, "viewer", out var viewer))
                return null;
            string login = ReadString(viewer, "login");
            return string.IsNullOrWhiteSpace(login) ? null : login;
        }
        catch
        {
            return null;
        }
    }

    private static bool TryGetObject(JsonElement parent, string name, out JsonElement obj)
    {
        if (parent.ValueKind == JsonValueKind.Object
            && parent.TryGetProperty(name, out obj)
            && obj.ValueKind == JsonValueKind.Object)
            return true;
        obj = default;
        return false;
    }

    private static string ReadString(JsonElement obj, string name)
    {
        if (obj.ValueKind == JsonValueKind.Object
            && obj.TryGetProperty(name, out var el)
            && el.ValueKind == JsonValueKind.String)
            return el.GetString() ?? "";
        return "";
    }

    private static GitHubSnapshot EmptySnapshot(DateTimeOffset nowUtc)
    {
        var empty = GitHubSnapshot.Empty;
        return empty with { LastRefreshedUtc = nowUtc, IsFromCache = false, Error = null };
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
                AccountLogin: dto.AccountLogin ?? "",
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
