using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using Microsoft.Data.Sqlite;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class ChatDiscoveryAndWorkflowTests
{
    [Fact]
    public async Task Discovery_ReadsWalSqliteSnapshotsGroupsSubagentsAndMultiHostSessions()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"jstack-disc-{Guid.NewGuid():N}");
        var agRoot = Path.Combine(tmp, "ag");
        var agBrain = Path.Combine(agRoot, "brain");
        var curDir = Path.Combine(tmp, "cursor");
        Directory.CreateDirectory(agBrain);
        Directory.CreateDirectory(Path.Combine(agRoot, "presence"));
        Directory.CreateDirectory(curDir);
        string agDb = Path.Combine(agRoot, "conversation_summaries.db");
        string curDb = Path.Combine(curDir, "conversation-search.db");

        try
        {
            using (var conn = new SqliteConnection($"Data Source={agDb}"))
            {
                conn.Open();
                using var cmd = conn.CreateCommand();
                cmd.CommandText = @"
                    PRAGMA journal_mode=WAL;
                    CREATE TABLE conversation_summaries (
                        conversation_id TEXT PRIMARY KEY,
                        title TEXT, preview TEXT, step_count INTEGER,
                        last_modified_time TEXT, workspace_uris TEXT,
                        status TEXT, agent_name TEXT,
                        parent_conversation_id TEXT, not_fully_idle INTEGER
                    );
                    INSERT INTO conversation_summaries VALUES
                        ('parent-1', 'Main Feature', 'Building UI', 24, '2026-12-19T10:15:00Z', 'file:///C:/repo/app', 'CASCADE_RUN_STATUS_RUNNING', '', '', 1),
                        ('child-1', 'Researcher', 'Scanning files', 8, '2026-12-19T10:14:00Z', 'file:///C:/repo/app', 'CASCADE_RUN_STATUS_RUNNING', 'research', 'parent-1', 1);";
                cmd.ExecuteNonQuery();
            }

            using (var conn = new SqliteConnection($"Data Source={curDb}"))
            {
                conn.Open();
                using var cmd = conn.CreateCommand();
                cmd.CommandText = @"
                    CREATE TABLE conversations (id TEXT PRIMARY KEY, title TEXT, scope TEXT, updated_at TEXT, is_archived INTEGER);
                    INSERT INTO conversations VALUES ('cur-1', 'Cursor Refactor', 'C:/repo/api', '2026-12-19T10:10:00Z', 0);";
                cmd.ExecuteNonQuery();
            }

            File.WriteAllText(Path.Combine(agRoot, "presence", "parent-1.lock"), "1");

            using var svc = new ChatDiscoveryService(new ChatDiscoveryPaths
            {
                AntigravityRoot = agRoot,
                AntigravityBrainDir = agBrain,
                AntigravitySummariesDb = agDb,
                CursorGlobalStorageDir = curDir,
                GraphifySessionsDir = Path.Combine(tmp, "gf"),
                LocalAideSessionsDir = Path.Combine(tmp, "sessions")
            }, enableHubRpc: false);

            var gfSessions = new List<GraphifySessionDto>
            {
                new() { Host = "claude", ConversationId = "cc-1", RepoRoot = "C:/repo/scripts", UpdatedAt = DateTimeOffset.UtcNow.ToUnixTimeSeconds() },
                new() { Host = "codex", ConversationId = "cx-1", RepoRoot = "C:/repo/cli", UpdatedAt = DateTimeOffset.UtcNow.ToUnixTimeSeconds() }
            };

            var tabs = await svc.DiscoverAsync(new[] { "cur-1" }, gfSessions);

            Assert.Equal(ChatTabDescriptor.FleetChatId, tabs[0].ChatId);
            Assert.DoesNotContain(tabs, t => t.ChatId == "child-1");

            var parent = Assert.Single(tabs, t => t.ChatId == "parent-1");
            Assert.Equal(ChatHostKind.Antigravity, parent.Host);
            Assert.True(parent.IsActive);
            Assert.True(parent.IsOpenPresence);
            Assert.Single(parent.ChildSubagents);
            Assert.Equal("research", parent.ChildSubagents[0].AgentName);

            Assert.Contains(tabs, t => t.ChatId == "cur-1" && t.Host == ChatHostKind.Cursor && t.IsPinned);
            Assert.Contains(tabs, t => t.ChatId == "cc-1" && t.Host == ChatHostKind.ClaudeCode);
            Assert.Contains(tabs, t => t.ChatId == "cx-1" && t.Host == ChatHostKind.Codex);
        }
        finally
        {
            SqliteConnection.ClearAllPools();
            try { Directory.Delete(tmp, true); } catch { }
        }
    }

    [Fact]
    public void BuildFiveSlots_NormalizesZeroIndexedRouterSlotsAndHonestConfidence()
    {
        var tab = new ChatTabDescriptor(
            "chat-a", ChatHostKind.Antigravity, "AG", "Test", "", @"C:\repo\jstack", "", "", 0, 10,
            true, true, false, DateTimeOffset.UtcNow, "", Array.Empty<ChildSubagentNode>());

        var stats = new StatsSnapshot
        {
            ServerOnline = true,
            RouterStatus = new RouterStatusSnapshot
            {
                MaxSlots = 5,
                Slots = new List<RouterSlotInfo>
                {
                    new() { Id = 0, Busy = true, Lane = "swarm", HasPrefix = true },
                    new() { Id = 1, Busy = true, Lane = "interactive", HasPrefix = false },
                    new() { Id = 2, Busy = false, Lane = null, HasPrefix = true }
                }
            }
        };
        var agents = new List<LocalAgentFileDto>
        {
            new() { JobId = "la-exact-1", Name = "rust-fix", Status = "running", Slot = 1, Step = 3, MaxSteps = 10, Workspace = @"C:\repo\jstack", TokensPerSec = 112.0 },
            new() { JobId = "la-shared-2", Name = "docs", Status = "running", Slot = 2, Step = 1, MaxSteps = 5, Workspace = @"C:\repo\jstack", TokensPerSec = 95.0 }
        };
        var chatTel = new PerChatTelemetryDto
        {
            ChatId = "chat-a",
            ReferencedJobIds = new List<string> { "la-exact-1" }
        };
        var sharedRepoCounts = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase)
        {
            [@"c:\repo\jstack"] = 2
        };

        var slots = JStackWorkflowCoordinator.BuildFiveSlots(
            tab, stats, agents, new List<int>(), chatTel, sharedRepoCounts, trainingLockout: false, quietLockout: false);

        Assert.Equal(5, slots.Count);
        Assert.Equal("S1", slots[0].Label);
        Assert.True(slots[0].IsActive);
        Assert.True(slots[0].HasPrefixCache);
        Assert.Equal("swarm", slots[0].Lane);
        Assert.Equal(CorrelationConfidence.ExactId, slots[0].Confidence);
        Assert.Equal(30.0, slots[0].ProgressPct, 1);

        Assert.Equal("S2", slots[1].Label);
        Assert.Equal(CorrelationConfidence.RepoShared, slots[1].Confidence);
        Assert.Equal("SHARED REPO", slots[1].ConfidenceBadge);

        Assert.Equal("S3", slots[2].Label);
        Assert.False(slots[2].IsActive);
        Assert.True(slots[2].HasPrefixCache);
        Assert.Equal("idle", slots[2].Status);
    }

    [Fact]
    public void NormalizePath_StripsLeadingSlashBeforeDriveAndUnescapesPercentEncoding()
    {
        Assert.Equal(@"C:\Users\dev\two-pc-display", ChatDiscoveryService.NormalizePath(@"\c:\Users\dev\two-pc-display"));
        Assert.Equal(@"C:\Users\dev\two-pc-display", ChatDiscoveryService.NormalizePath("/c%3A/Users/dev/two-pc-display/"));
        Assert.Equal(@"C:\Users\dev\local-aide", ChatDiscoveryService.NormalizePath("c:/Users/dev/local-aide"));
    }

    [Fact]
    public async Task ChatDiscovery_FiltersOutStaleGraphifySessionsOlderThan24h()
    {
        var tmp = Path.Combine(Path.GetTempPath(), "jstack-stale-test-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmp);
        try
        {
            var paths = new ChatDiscoveryPaths
            {
                AntigravityRoot = tmp,
                AntigravityBrainDir = Path.Combine(tmp, "brain"),
                AntigravitySummariesDb = Path.Combine(tmp, "missing.db"),
                CursorGlobalStorageDir = Path.Combine(tmp, "cursor"),
                GraphifySessionsDir = Path.Combine(tmp, "gf"),
                LocalAideSessionsDir = Path.Combine(tmp, "la")
            };
            using var svc = new ChatDiscoveryService(paths, enableHubRpc: false);
            var sessions = new List<GraphifySessionDto>
            {
                new() { ConversationId = "fresh-1", Host = "claude", RepoRoot = @"C:\repo\a", UpdatedAt = DateTimeOffset.UtcNow.AddMinutes(-30).ToUnixTimeSeconds() },
                new() { ConversationId = "stale-old", Host = "claude", RepoRoot = @"C:\repo\b", UpdatedAt = DateTimeOffset.UtcNow.AddDays(-5).ToUnixTimeSeconds() }
            };

            var tabs = await svc.DiscoverAsync(Array.Empty<string>(), sessions);
            Assert.Contains(tabs, t => t.ChatId == "fresh-1");
            Assert.DoesNotContain(tabs, t => t.ChatId == "stale-old");
        }
        finally
        {
            try { Directory.Delete(tmp, true); } catch { }
        }
    }

    [Fact]
    public async Task ChatDiscovery_AutomaticallyDeletesArchivedChatsFromAnnotationsEvenWhenPinned()
    {
        var tmp = Path.Combine(Path.GetTempPath(), "jstack-archive-test-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmp);
        var annDir = Path.Combine(tmp, "annotations");
        Directory.CreateDirectory(annDir);
        try
        {
            string dbPath = Path.Combine(tmp, "conversation_summaries.db");
            using (var conn = new SqliteConnection($"Data Source={dbPath}"))
            {
                conn.Open();
                using var cmd = conn.CreateCommand();
                cmd.CommandText = @"
                    CREATE TABLE conversation_summaries (
                        conversation_id TEXT PRIMARY KEY,
                        title TEXT,
                        preview TEXT,
                        step_count INTEGER,
                        last_modified_time INTEGER,
                        workspace_uris TEXT,
                        status TEXT,
                        agent_name TEXT,
                        parent_conversation_id TEXT,
                        not_fully_idle INTEGER
                    );
                    INSERT INTO conversation_summaries VALUES ('active-chat-1', 'Active Chat', 'working', 10, 1797600000, '', 'CASCADE_RUN_STATUS_RUNNING', '', '', 1);
                    INSERT INTO conversation_summaries VALUES ('archived-chat-2', 'Archived Chat', 'done', 20, 1797600000, '', 'CASCADE_RUN_STATUS_IDLE', '', '', 0);
                ";
                cmd.ExecuteNonQuery();
            }

            File.WriteAllText(Path.Combine(annDir, "active-chat-1.pbtxt"), "title:\"Active Chat\" last_user_view_time:{seconds:1797600000}");
            File.WriteAllText(Path.Combine(annDir, "archived-chat-2.pbtxt"), "title:\"Archived Chat\" archived:true archival_status_timestamp:{seconds:1797600100}");

            var paths = new ChatDiscoveryPaths
            {
                AntigravityRoot = tmp,
                AntigravityBrainDir = Path.Combine(tmp, "brain"),
                AntigravitySummariesDb = dbPath,
                AntigravityAnnotationsDir = annDir,
                CursorGlobalStorageDir = Path.Combine(tmp, "cursor"),
                GraphifySessionsDir = Path.Combine(tmp, "gf"),
                LocalAideSessionsDir = Path.Combine(tmp, "la")
            };
            using var svc = new ChatDiscoveryService(paths, enableHubRpc: false);

            // Even if archived-chat-2 was previously pinned, archiving it removes it immediately.
            var tabs = await svc.DiscoverAsync(new[] { "archived-chat-2" }, Array.Empty<GraphifySessionDto>());
            Assert.Contains(tabs, t => t.ChatId == "active-chat-1");
            Assert.DoesNotContain(tabs, t => t.ChatId == "archived-chat-2");
        }
        finally
        {
            try { Directory.Delete(tmp, true); } catch { }
        }
    }

    [Fact]
    public async Task LocalAgentStopService_StopsTargetSlotKillsPidMarksStoppedAndReleasesLock()
    {
        var tmp = Path.Combine(Path.GetTempPath(), "jstack-stop-test-" + Guid.NewGuid().ToString("N"));
        var agentsDir = Path.Combine(tmp, "agents");
        var slotsDir = Path.Combine(tmp, "slots");
        Directory.CreateDirectory(agentsDir);
        Directory.CreateDirectory(slotsDir);
        try
        {
            File.WriteAllText(Path.Combine(agentsDir, "la-job-1.json"),
                "{\"jobId\":\"la-job-1\",\"label\":\"local-1\",\"status\":\"running\",\"slot\":1,\"pid\":41001,\"sourceHost\":\"TESTPC\"}");
            File.WriteAllText(Path.Combine(agentsDir, "la-job-2.json"),
                "{\"jobId\":\"la-job-2\",\"label\":\"local-2\",\"status\":\"running\",\"slot\":2,\"pid\":41002,\"sourceHost\":\"TESTPC\"}");
            File.WriteAllText(Path.Combine(slotsDir, "slot-1.lock"), "TESTPC:41001\n");
            File.WriteAllText(Path.Combine(slotsDir, "slot-2.lock"), "TESTPC:41002\n");

            var killed = new List<int>();
            var svc = new LocalAgentStopService(tmp, pid => { killed.Add(pid); return true; }, "TESTPC");

            // Stop only slot 1 / la-job-1
            var r1 = await svc.StopSlotOrJobAsync("la-job-1", 1);
            Assert.Equal(1, r1.StoppedJobs);
            Assert.Equal(1, r1.KilledProcesses);
            Assert.Equal(1, r1.ReleasedSlots);
            Assert.Contains(41001, killed);
            Assert.DoesNotContain(41002, killed);
            Assert.True(File.Exists(Path.Combine(agentsDir, "la-job-1.cancel")));
            Assert.False(File.Exists(Path.Combine(slotsDir, "slot-1.lock")));
            Assert.True(File.Exists(Path.Combine(slotsDir, "slot-2.lock")));
            Assert.Contains("\"stopped\"", File.ReadAllText(Path.Combine(agentsDir, "la-job-1.json")));
            Assert.Contains("\"running\"", File.ReadAllText(Path.Combine(agentsDir, "la-job-2.json")));

            // Stop all remaining active agents
            var rAll = await svc.StopAllAsync();
            Assert.Equal(1, rAll.StoppedJobs);
            Assert.Equal(1, rAll.KilledProcesses);
            Assert.Equal(1, rAll.ReleasedSlots);
            Assert.Contains(41002, killed);
            Assert.False(File.Exists(Path.Combine(slotsDir, "slot-2.lock")));
            Assert.Contains("\"stopped\"", File.ReadAllText(Path.Combine(agentsDir, "la-job-2.json")));
        }
        finally
        {
            try { Directory.Delete(tmp, true); } catch { }
        }
    }
}
