using System;
using System.IO;
using System.Linq;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services.Collectors;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class GitHubParserTests
{
    [Fact]
    public void ParsePayloads_AggregatesPushesCommitsAndPrsAcrossWindows()
    {
        var now = new DateTimeOffset(2026, 12, 16, 12, 0, 0, TimeSpan.Zero);
        const string gql =
            "{\"data\":{\"viewer\":{\"login\":\"robloxbot012-wq\",\"contributionsCollection\":{\"totalCommitContributions\":14,\"totalPullRequestContributions\":2," +
            "\"contributionCalendar\":{\"weeks\":[{\"contributionDays\":[{\"date\":\"2026-12-16\",\"contributionCount\":5},{\"date\":\"2026-12-14\",\"contributionCount\":4}]}]}," +
            "\"commitContributionsByRepository\":[{\"repository\":{\"nameWithOwner\":\"robloxbot012-wq/local-aide\",\"pushedAt\":\"2026-12-16T11:00:00Z\"},\"contributions\":{\"nodes\":[{\"commitCount\":5,\"occurredAt\":\"2026-12-16T10:00:00Z\"}]}}]}," +
            "\"pullRequests\":{\"nodes\":[{\"number\":12,\"title\":\"Add unified AI dashboard\",\"state\":\"MERGED\",\"createdAt\":\"2026-12-15T10:00:00Z\",\"mergedAt\":\"2026-12-16T09:00:00Z\",\"url\":\"https://github.com/robloxbot012-wq/local-aide/pull/12\",\"repository\":{\"nameWithOwner\":\"robloxbot012-wq/local-aide\"}}]}}}}";

        const string events =
            "[{\"type\":\"PushEvent\",\"created_at\":\"2026-12-16T11:00:00Z\",\"repo\":{\"name\":\"robloxbot012-wq/local-aide\"},\"payload\":{\"ref\":\"refs/heads/main\",\"size\":3,\"commits\":[{\"message\":\"feat: dashboard\"}]}}]";

        var snap = GitHubCollector.ParsePayloads(gql, events, now);
        Assert.Equal("robloxbot012-wq", snap.AccountLogin);
        Assert.False(snap.IsFromCache);

        var today = snap.ByWindow[TimeWindow.Today];
        Assert.Equal(1, today.Pushes);
        Assert.Equal(5, today.Commits);
        Assert.Equal(1, today.PrsMerged);

        var d7 = snap.ByWindow[TimeWindow.Days7];
        Assert.Equal(1, d7.PrsOpened);
        Assert.Equal(1, d7.PrsMerged);
        Assert.Single(d7.TopRepos);
        Assert.Equal("robloxbot012-wq/local-aide", d7.TopRepos[0].NameWithOwner);
    }

    [Fact]
    public void SaveAndLoadCache_RoundTripsCleanlyInNet6()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"gh-cache-test-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            var now = new DateTimeOffset(2026, 12, 16, 12, 0, 0, TimeSpan.Zero);
            const string gql =
                "{\"data\":{\"viewer\":{\"login\":\"robloxbot012-wq\",\"contributionsCollection\":{\"totalCommitContributions\":14,\"totalPullRequestContributions\":2," +
                "\"contributionCalendar\":{\"weeks\":[{\"contributionDays\":[{\"date\":\"2026-12-16\",\"contributionCount\":5}]}]}," +
                "\"commitContributionsByRepository\":[{\"repository\":{\"nameWithOwner\":\"robloxbot012-wq/local-aide\",\"pushedAt\":\"2026-12-16T11:00:00Z\"},\"contributions\":{\"nodes\":[{\"commitCount\":5,\"occurredAt\":\"2026-12-16T10:00:00Z\"}]}}]}," +
                "\"pullRequests\":{\"nodes\":[{\"number\":12,\"title\":\"Cache test\",\"state\":\"OPEN\",\"createdAt\":\"2026-12-15T10:00:00Z\",\"mergedAt\":null,\"url\":\"https://github.com/robloxbot012-wq/local-aide/pull/12\",\"repository\":{\"nameWithOwner\":\"robloxbot012-wq/local-aide\"}}]}}}}";
            const string events =
                "[{\"type\":\"PushEvent\",\"created_at\":\"2026-12-16T11:00:00Z\",\"repo\":{\"name\":\"robloxbot012-wq/local-aide\"},\"payload\":{\"ref\":\"refs/heads/main\",\"size\":3,\"commits\":[{\"message\":\"feat: cache\"}]}}]";

            var snap = GitHubCollector.ParsePayloads(gql, events, now);
            using (var writer = new GitHubCollector(dir))
            {
                writer.SaveCache(snap);
            }

            string cacheFile = Path.Combine(dir, "github-cache.json");
            Assert.True(File.Exists(cacheFile));
            Assert.True(new FileInfo(cacheFile).Length > 0);

            using var reader = new GitHubCollector(dir);
            var reloaded = reader.Latest;
            Assert.Equal("robloxbot012-wq", reloaded.AccountLogin);
            Assert.Equal(snap.ByWindow[TimeWindow.Days7].Commits, reloaded.ByWindow[TimeWindow.Days7].Commits);
            Assert.Equal(snap.ByWindow[TimeWindow.Days7].DailyCadence[0].LocalDate, reloaded.ByWindow[TimeWindow.Days7].DailyCadence[0].LocalDate);
            Assert.Single(reloaded.RecentPrs);
            Assert.Single(reloaded.RecentPushes);
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void ParsePayloads_MergesPrivateRepositoryCommitHistoryIntoCalendarAndExcludesForkAuthors()
    {
        var now = new DateTimeOffset(2026, 12, 23, 14, 0, 0, TimeSpan.Zero);
        // Public contributionCalendar has 0 on 2026-12-18 (private contributions hidden on profile),
        // while viewer.repositories holds 2 private commits by viewer (one via login, one via @localhost)
        // plus 1 duplicate oid and 1 upstream third-party commit that must be excluded.
        const string gql =
            "{\"data\":{\"viewer\":{\"login\":\"robloxbot012-wq\",\"contributionsCollection\":{\"totalCommitContributions\":3,\"totalPullRequestContributions\":0," +
            "\"contributionCalendar\":{\"weeks\":[{\"contributionDays\":[{\"date\":\"2026-12-18\",\"contributionCount\":0},{\"date\":\"2026-12-23\",\"contributionCount\":3}]}]}," +
            "\"commitContributionsByRepository\":[]}," +
            "\"repositories\":{\"nodes\":[" +
            "{\"nameWithOwner\":\"robloxbot012-wq/private-app\",\"isPrivate\":true,\"pushedAt\":\"2026-12-18T18:00:00Z\",\"defaultBranchRef\":{\"target\":{\"history\":{\"nodes\":[" +
            "{\"oid\":\"aaa111\",\"committedDate\":\"2026-12-18T09:00:00Z\",\"messageHeadline\":\"feat: private fix\",\"author\":{\"name\":\"Jaydon\",\"email\":\"robloxbot012-wq@users.noreply.github.com\",\"user\":{\"login\":\"robloxbot012-wq\"}}}," +
            "{\"oid\":\"aaa111\",\"committedDate\":\"2026-12-18T09:00:00Z\",\"messageHeadline\":\"feat: duplicate oid\",\"author\":{\"name\":\"Jaydon\",\"email\":\"robloxbot012-wq@users.noreply.github.com\",\"user\":{\"login\":\"robloxbot012-wq\"}}}," +
            "{\"oid\":\"bbb222\",\"committedDate\":\"2026-12-18T11:30:00Z\",\"messageHeadline\":\"chore: local author\",\"author\":{\"name\":\"Jaydon\",\"email\":\"Jaydon@DESKTOP.localhost\",\"user\":null}}," +
            "{\"oid\":\"ccc333\",\"committedDate\":\"2026-12-18T10:00:00Z\",\"messageHeadline\":\"upstream commit\",\"author\":{\"name\":\"OtherDev\",\"email\":\"other@example.com\",\"user\":{\"login\":\"otherdev\"}}}" +
            "]}}}}]}," +
            "\"pullRequests\":{\"nodes\":[]}}}}";

        var snap = GitHubCollector.ParsePayloads(gql, "[]", now);
        var d7 = snap.ByWindow[TimeWindow.Days7];

        // 3 on Dec 23 + 2 viewer commits on Dec 18 = 5 total commits (excluding duplicate oid and otherdev)
        Assert.Equal(5, d7.Commits);
        Assert.Contains(d7.DailyCadence, d => d.LocalDate == new DateOnly(2026, 12, 18) && d.Commits == 2);
        Assert.Contains(d7.DailyCadence, d => d.LocalDate == new DateOnly(2026, 12, 23) && d.Commits == 3);
        Assert.Contains(d7.TopRepos, r => r.NameWithOwner == "robloxbot012-wq/private-app" && r.Commits == 2);
    }

    [Fact]
    public void ParsePayloads_MissingGraphqlFields_ReturnsEmptyWindowsWithoutThrowing()
    {
        var now = new DateTimeOffset(2026, 12, 16, 12, 0, 0, TimeSpan.Zero);

        var missingViewer = GitHubCollector.ParsePayloads("{\"errors\":[{\"message\":\"denied\"}],\"data\":null}", "[]", now);
        Assert.Equal("", missingViewer.AccountLogin);
        Assert.Equal(0, missingViewer.ByWindow[TimeWindow.Today].Commits);

        var missingContrib = GitHubCollector.ParsePayloads(
            "{\"data\":{\"viewer\":{\"login\":\"robloxbot012-wq\"}}}",
            "[{\"type\":\"PushEvent\",\"repo\":{\"name\":\"robloxbot012-wq/local-aide\"}}]",
            now);
        Assert.Equal("robloxbot012-wq", missingContrib.AccountLogin);
        Assert.Equal(0, missingContrib.ByWindow[TimeWindow.Days7].Pushes);
        Assert.Empty(missingContrib.RecentPrs);

        var partialNodes = GitHubCollector.ParsePayloads(
            "{\"data\":{\"viewer\":{\"login\":\"robloxbot012-wq\",\"contributionsCollection\":{\"contributionCalendar\":{\"weeks\":[{\"contributionDays\":[{\"date\":\"2026-12-16\"},{}]}]},\"commitContributionsByRepository\":[{\"contributions\":{\"nodes\":[{\"commitCount\":2}]}}]},\"pullRequests\":{\"nodes\":[{\"title\":\"no number\"},{\"number\":3,\"createdAt\":\"2026-12-15T10:00:00Z\"}]}}}}",
            "[]",
            now);
        Assert.Equal("robloxbot012-wq", partialNodes.AccountLogin);
        Assert.Single(partialNodes.RecentPrs);
        Assert.Equal(3, partialNodes.RecentPrs[0].Number);
    }
}
