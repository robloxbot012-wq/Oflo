using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Http;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class LanStatsAndLossHistoryTests
{
    // ── LossHistoryStore tests ──────────────────────────────────────────────

    [Fact]
    public void GetEffectiveElapsedSec_PrefersExplicitElapsedSec_OverTimestamps()
    {
        var sess = new SavedLossSession
        {
            ElapsedSec = 420,
            StartedUtc = "2026-12-16T10:00:00Z",
            UpdatedUtc = "2026-12-16T10:01:00Z"
        };

        Assert.Equal(420, LossHistoryStore.GetEffectiveElapsedSec(sess));
    }

    [Fact]
    public void GetEffectiveElapsedSec_FallsBackToTimestampDelta_WhenElapsedSecIsZero()
    {
        var sess = new SavedLossSession
        {
            ElapsedSec = 0,
            StartedUtc = "2026-12-16T10:00:00Z",
            UpdatedUtc = "2026-12-16T10:15:30Z"
        };

        Assert.Equal(930, LossHistoryStore.GetEffectiveElapsedSec(sess));
    }

    [Fact]
    public void GetEffectiveElapsedSec_ReturnsZero_ForInvalidInvertedOrExcessiveTimestamps()
    {
        var inverted = new SavedLossSession
        {
            ElapsedSec = 0,
            StartedUtc = "2026-12-16T12:00:00Z",
            UpdatedUtc = "2026-12-16T11:00:00Z"
        };
        var invalid = new SavedLossSession
        {
            ElapsedSec = 0,
            StartedUtc = "not-a-timestamp",
            UpdatedUtc = "2026-12-16T11:00:00Z"
        };
        var tooLong = new SavedLossSession
        {
            ElapsedSec = 0,
            StartedUtc = "2026-12-01T00:00:00Z",
            UpdatedUtc = "2026-12-16T00:00:00Z"
        };

        Assert.Equal(0, LossHistoryStore.GetEffectiveElapsedSec(inverted));
        Assert.Equal(0, LossHistoryStore.GetEffectiveElapsedSec(invalid));
        Assert.Equal(0, LossHistoryStore.GetEffectiveElapsedSec(tooLong));
    }

    [Theory]
    [InlineData(-10, "—")]
    [InlineData(0, "—")]
    [InlineData(45, "45s")]
    [InlineData(60, "1m 00s")]
    [InlineData(125, "2m 05s")]
    [InlineData(3600, "1h 00m")]
    [InlineData(3665, "1h 01m")]
    [InlineData(7320, "2h 02m")]
    public void FormatDuration_FormatsAllRanges(int elapsedSec, string expected)
    {
        Assert.Equal(expected, LossHistoryStore.FormatDuration(elapsedSec));
    }

    [Fact]
    public void BuildCombinedSeries_CombinesSessionsDurationsOffsetsAndFilters()
    {
        var history = new SavedLossHistory
        {
            Sessions = new List<SavedLossSession>
            {
                new SavedLossSession
                {
                    SessionId = "s2",
                    StartedUtc = "2026-12-16T12:00:00Z",
                    UpdatedUtc = "2026-12-16T12:05:00Z",
                    Version = "v2",
                    Round = 4,
                    ElapsedSec = 0, // fallback from timestamps -> 300s -> 5m 00s
                    Promoted = false,
                    TrainLosses = new List<double> { 0.9, 0.8 },
                    TestLosses = new List<double> { 0.85 },
                    TestStepIndices = new List<int> { 1 }
                },
                new SavedLossSession
                {
                    SessionId = "s1",
                    StartedUtc = "2026-12-16T10:00:00Z",
                    UpdatedUtc = "2026-12-16T10:02:00Z",
                    Version = "v1",
                    Round = 2,
                    ElapsedSec = 3660, // explicit -> 1h 01m
                    Promoted = true,
                    AaScore = 76.5,
                    TrainLosses = new List<double> { 1.4, 1.2, 1.0 },
                    TestLosses = new List<double> { 1.3, 1.1 },
                    TestStepIndices = new List<int> { 0, 2 }
                }
            }
        };

        var all = LossHistoryStore.BuildCombinedSeries(history, latestOnly: false, promotedOnly: false, movingAvgWindow: 3);
        Assert.Equal(5, all.RawTrainLosses.Count);
        Assert.Equal(5, all.SmoothedTrainLosses.Count);
        Assert.Equal(2, all.SessionBoundaries.Count);
        // Sorted chronologically: s1 first (offset 0), s2 second (offset 3)
        Assert.Equal(0, all.SessionBoundaries[0].GlobalIndex);
        Assert.Equal(3660, all.SessionBoundaries[0].ElapsedSec);
        Assert.Equal("1h 01m", all.SessionBoundaries[0].DurationText);
        Assert.Equal(1.1, all.SessionBoundaries[0].BestTestLoss);

        Assert.Equal(3, all.SessionBoundaries[1].GlobalIndex);
        Assert.Equal(300, all.SessionBoundaries[1].ElapsedSec);
        Assert.Equal("5m 00s", all.SessionBoundaries[1].DurationText);

        Assert.Equal(3, all.TestPoints.Count);
        Assert.Equal(0, all.TestPoints[0].GlobalIndex);
        Assert.Equal(2, all.TestPoints[1].GlobalIndex);
        Assert.Equal(4, all.TestPoints[2].GlobalIndex); // offset 3 + local step 1

        var latest = LossHistoryStore.BuildCombinedSeries(history, latestOnly: true);
        Assert.Single(latest.SessionBoundaries);
        Assert.Equal(2, latest.RawTrainLosses.Count);

        var promoted = LossHistoryStore.BuildCombinedSeries(history, latestOnly: false, promotedOnly: true);
        Assert.Single(promoted.SessionBoundaries);
        Assert.True(promoted.SessionBoundaries[0].Promoted);
        Assert.Equal(3, promoted.RawTrainLosses.Count);
    }

    [Fact]
    public void BuildCombinedSeries_UnifiesAaV2ScoresAndFlagsLegacySuites()
    {
        var history = new SavedLossHistory
        {
            Sessions = new List<SavedLossSession>
            {
                new SavedLossSession
                {
                    SessionId = "legacy-era2",
                    StartedUtc = "2026-12-16T18:24:34Z",
                    Version = "v11",
                    Promoted = true,
                    AaScore = 71.5,
                    EvalSchemaVersion = 0,
                    TrainLosses = new List<double> { 1.1, 1.0 }
                },
                new SavedLossSession
                {
                    SessionId = "legacy-era3",
                    StartedUtc = "2026-12-19T07:05:58Z",
                    Version = "v15",
                    Promoted = true,
                    AaScore = 32.5,
                    EvalSchemaVersion = 1,
                    TrainLosses = new List<double> { 0.95, 0.90 }
                },
                new SavedLossSession
                {
                    SessionId = "v2-cutoff",
                    StartedUtc = "2026-12-19T07:32:14Z",
                    Version = "v14",
                    Promoted = true,
                    AaScore = 25.0,
                    AaBaseScore = 25.0,
                    EvalSchemaVersion = 0,
                    TrainLosses = new List<double> { 0.88, 0.84 }
                },
                new SavedLossSession
                {
                    SessionId = "v2-explicit",
                    StartedUtc = "2026-12-19T12:25:02Z",
                    Version = "v16",
                    Promoted = false,
                    AaScore = 25.4,
                    AaBaseScore = 25.0,
                    EvalSchemaVersion = 2,
                    TrainLosses = new List<double> { 0.82, 0.80 }
                }
            }
        };

        var all = LossHistoryStore.BuildCombinedSeries(history, latestOnly: false);
        Assert.Equal(4, all.SessionBoundaries.Count);

        // Legacy sessions are flagged and never emitted on the unified AA v2 scale
        Assert.Equal(1, all.SessionBoundaries[0].EvalSchemaVersion);
        Assert.True(all.SessionBoundaries[0].IsLegacyAaScale);
        Assert.Null(all.SessionBoundaries[0].UnifiedAaScore);
        Assert.Equal(71.5, all.SessionBoundaries[0].AaScore);

        Assert.Equal(1, all.SessionBoundaries[1].EvalSchemaVersion);
        Assert.True(all.SessionBoundaries[1].IsLegacyAaScale);
        Assert.Null(all.SessionBoundaries[1].UnifiedAaScore);

        // Post-cutoff and explicit v2 sessions share the unified AA v2 scale
        Assert.Equal(2, all.SessionBoundaries[2].EvalSchemaVersion);
        Assert.False(all.SessionBoundaries[2].IsLegacyAaScale);
        Assert.Equal(25.0, all.SessionBoundaries[2].UnifiedAaScore);

        Assert.Equal(2, all.SessionBoundaries[3].EvalSchemaVersion);
        Assert.False(all.SessionBoundaries[3].IsLegacyAaScale);
        Assert.Equal(25.4, all.SessionBoundaries[3].UnifiedAaScore);

        // aaV2Only filter excludes legacy pre-v2 suites cleanly
        var v2Only = LossHistoryStore.BuildCombinedSeries(history, latestOnly: false, aaV2Only: true);
        Assert.Equal(2, v2Only.SessionBoundaries.Count);
        Assert.All(v2Only.SessionBoundaries, b =>
        {
            Assert.False(b.IsLegacyAaScale);
            Assert.NotNull(b.UnifiedAaScore);
        });
        Assert.Equal(4, v2Only.RawTrainLosses.Count);
    }

    // ── LanStatsServer IP & Auth guard tests ────────────────────────────────

    [Theory]
    [InlineData("127.0.0.1", true)]
    [InlineData("::1", true)]
    [InlineData("::ffff:127.0.0.1", true)]
    [InlineData("10.0.0.1", true)]
    [InlineData("10.255.255.254", true)]
    [InlineData("172.16.0.1", true)]
    [InlineData("172.31.255.254", true)]
    [InlineData("172.15.255.255", false)]
    [InlineData("172.32.0.1", false)]
    [InlineData("192.168.1.20", true)]
    [InlineData("192.168.50.1", true)]
    [InlineData("::ffff:192.168.1.20", true)]
    [InlineData("100.64.0.1", false)]
    [InlineData("100.100.50.10", false)]
    [InlineData("100.127.255.254", false)]
    [InlineData("::ffff:100.80.1.2", false)]
    [InlineData("100.63.255.255", false)]
    [InlineData("100.128.0.1", false)]
    [InlineData("8.8.8.8", false)]
    [InlineData("1.1.1.1", false)]
    [InlineData("::ffff:8.8.8.8", false)]
    [InlineData("2001:4860:4860::8888", false)]
    public void IsTrustedLanOrLoopback_MatchesExpectedPolicy(string ipText, bool expected)
    {
        var ip = IPAddress.Parse(ipText);
        Assert.Equal(expected, LanStatsServer.IsTrustedLanOrLoopback(ip));
    }

    [Fact]
    public void IsTrustedLanOrLoopback_RejectsNullIp()
    {
        Assert.False(LanStatsServer.IsTrustedLanOrLoopback(null));
    }

    [Fact]
    public void AuthorizeMutatingRequest_EnforcesIpAndTokenPolicies()
    {
        const string validToken = "0123456789abcdef0123456789abcdef";
        var emptyHeaders = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);

        // Public IP rejected even with valid token
        var pubRes = LanStatsServer.AuthorizeMutatingRequest(
            IPAddress.Parse("8.8.8.8"),
            new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase) { ["Authorization"] = $"Bearer {validToken}" },
            validToken,
            requireLanToken: false);
        Assert.False(pubRes.Allowed);
        Assert.StartsWith("403", pubRes.HttpStatus);

        // Loopback always allowed even when requireLanToken is enabled
        var loopRes = LanStatsServer.AuthorizeMutatingRequest(
            IPAddress.Loopback, emptyHeaders, validToken, requireLanToken: true);
        Assert.True(loopRes.Allowed);

        // Trusted LAN without token allowed when requireLanToken=false (preserves LAN Monitor & CLI callers)
        var lanOpen = LanStatsServer.AuthorizeMutatingRequest(
            IPAddress.Parse("192.168.50.10"), emptyHeaders, validToken, requireLanToken: false);
        Assert.True(lanOpen.Allowed);

        // Trusted LAN without token rejected when requireLanToken=true and token file exists
        var lanStrictMissing = LanStatsServer.AuthorizeMutatingRequest(
            IPAddress.Parse("192.168.50.10"), emptyHeaders, validToken, requireLanToken: true);
        Assert.False(lanStrictMissing.Allowed);
        Assert.StartsWith("401", lanStrictMissing.HttpStatus);

        // Trusted LAN with wrong token rejected even when requireLanToken=false
        var lanBadToken = LanStatsServer.AuthorizeMutatingRequest(
            IPAddress.Parse("192.168.1.50"),
            new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase) { ["Authorization"] = "Bearer wrong-token-0123456789abcdef" },
            validToken,
            requireLanToken: false);
        Assert.False(lanBadToken.Allowed);
        Assert.StartsWith("401", lanBadToken.HttpStatus);

        // Tailscale CGNAT (100.64.0.0/10) is explicitly rejected even with valid Bearer token
        var tailscaleRejected = LanStatsServer.AuthorizeMutatingRequest(
            IPAddress.Parse("100.68.10.2"),
            new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase) { ["Authorization"] = $"Bearer {validToken}" },
            validToken,
            requireLanToken: true);
        Assert.False(tailscaleRejected.Allowed);
        Assert.StartsWith("403", tailscaleRejected.HttpStatus);

        // Trusted RFC1918 LAN with valid Bearer or X-Local-Aide-Token accepted when requireLanToken=true
        var lanBearer = LanStatsServer.AuthorizeMutatingRequest(
            IPAddress.Parse("192.168.1.50"),
            new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase) { ["Authorization"] = $"Bearer {validToken}" },
            validToken,
            requireLanToken: true);
        Assert.True(lanBearer.Allowed);

        var lanCustomHdr = LanStatsServer.AuthorizeMutatingRequest(
            IPAddress.Parse("10.0.0.12"),
            new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase) { ["X-Local-Aide-Token"] = validToken },
            validToken,
            requireLanToken: true);
        Assert.True(lanCustomHdr.Allowed);
    }

    // ── Byte-accurate HTTP framing, 413 cap & read timeout tests ────────────

    [Fact]
    public async Task ReadHttpRequestAsync_HandlesMultibyteUtf8SplitAcrossChunks()
    {
        var payload = "{\"prompt\":\"你好世界 🚀 café — naïve\",\"n\":42}";
        var payloadBytes = Encoding.UTF8.GetBytes(payload);
        var header = $"POST /ingest/sample HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {payloadBytes.Length}\r\n\r\n";
        var headerBytes = Encoding.ASCII.GetBytes(header);

        var wire = new byte[headerBytes.Length + payloadBytes.Length];
        Buffer.BlockCopy(headerBytes, 0, wire, 0, headerBytes.Length);
        Buffer.BlockCopy(payloadBytes, 0, wire, headerBytes.Length, payloadBytes.Length);

        // Deliver 2 bytes at a time so both \r\n\r\n and 3-/4-byte UTF-8 code points split across reads
        using var stream = new ChunkedReadStream(wire, maxBytesPerRead: 2);
        var res = await LanStatsServer.ReadHttpRequestAsync(stream, CancellationToken.None, TimeSpan.FromSeconds(5));

        Assert.Equal(LanStatsServer.HttpReadOutcome.Ok, res.Outcome);
        Assert.Equal("POST", res.Method);
        Assert.Equal("/ingest/sample", res.Path);
        Assert.Equal(payload, res.Body);
        Assert.DoesNotContain('\uFFFD', res.Body);
    }

    [Fact]
    public async Task ReadHttpRequestAsync_ReturnsPayloadTooLarge_Over512KbCap()
    {
        int oversizedLen = LanStatsServer.MaxRequestBytes + 128;
        var headerOnly = Encoding.ASCII.GetBytes(
            $"POST /ingest/sample HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {oversizedLen}\r\n\r\n");

        using var declaredStream = new MemoryStream(headerOnly);
        var declaredRes = await LanStatsServer.ReadHttpRequestAsync(declaredStream, CancellationToken.None, TimeSpan.FromSeconds(5));
        Assert.Equal(LanStatsServer.HttpReadOutcome.PayloadTooLarge, declaredRes.Outcome);

        // Also verify raw bytes exceeding 512KB without Content-Length header
        var rawBig = new byte[LanStatsServer.MaxRequestBytes + 2048];
        Array.Fill(rawBig, (byte)'A');
        using var rawStream = new MemoryStream(rawBig);
        var rawRes = await LanStatsServer.ReadHttpRequestAsync(rawStream, CancellationToken.None, TimeSpan.FromSeconds(5));
        Assert.Equal(LanStatsServer.HttpReadOutcome.PayloadTooLarge, rawRes.Outcome);
    }

    [Fact]
    public async Task ReadHttpRequestAsync_TimesOutOnStalledPeer()
    {
        using var stalled = new StalledReadStream();
        var sw = Stopwatch.StartNew();
        var res = await LanStatsServer.ReadHttpRequestAsync(stalled, CancellationToken.None, TimeSpan.FromMilliseconds(150));
        sw.Stop();

        Assert.Equal(LanStatsServer.HttpReadOutcome.TimedOut, res.Outcome);
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(3), $"Expected prompt timeout, took {sw.Elapsed}");
    }

    // ── /ingest/sample validation tests ─────────────────────────────────────

    [Fact]
    public void ValidateAndCompactSampleJson_RejectsInvalidNewlineInjectionAndOversized_AndCompactsValidObject()
    {
        var invalid = LanStatsServer.ValidateAndCompactSampleJson("{not valid json");
        Assert.False(invalid.Ok);
        Assert.StartsWith("400", invalid.HttpStatus);

        var injection = LanStatsServer.ValidateAndCompactSampleJson("{\"a\":1}\n{\"b\":2}");
        Assert.False(injection.Ok);
        Assert.StartsWith("400", injection.HttpStatus);

        var array = LanStatsServer.ValidateAndCompactSampleJson("[1,2,3]");
        Assert.False(array.Ok);
        Assert.StartsWith("400", array.HttpStatus);

        var empty = LanStatsServer.ValidateAndCompactSampleJson("   ");
        Assert.False(empty.Ok);
        Assert.StartsWith("400", empty.HttpStatus);

        var huge = "{\"x\":\"" + new string('z', LanStatsServer.MaxSampleBodyBytes + 10) + "\"}";
        var tooBig = LanStatsServer.ValidateAndCompactSampleJson(huge);
        Assert.False(tooBig.Ok);
        Assert.StartsWith("413", tooBig.HttpStatus);

        var multiLinePretty = "{\n  \"prompt\": \"line1\\nline2\",\n  \"score\": 1\n}";
        var valid = LanStatsServer.ValidateAndCompactSampleJson(multiLinePretty);
        Assert.True(valid.Ok);
        Assert.NotNull(valid.CompactLine);
        Assert.DoesNotContain('\n', valid.CompactLine!);
        Assert.DoesNotContain('\r', valid.CompactLine!);
        using var parsed = JsonDocument.Parse(valid.CompactLine!);
        Assert.Equal("line1\nline2", parsed.RootElement.GetProperty("prompt").GetString());
    }

    // ── End-to-end loopback isolation + /ingest/sample + 413 test ───────────

    [Fact]
    public async Task LanStatsServer_SelfTestIsolationAndSampleIngest_WorksEndToEnd()
    {
        var tempDir = Path.Combine(Path.GetTempPath(), "local-aide-test-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        try
        {
            var inboxPath = Path.Combine(tempDir, "training-inbox.jsonl");
            var store = new TelemetryStore(tempDir);
            using var srv = new LanStatsServer(store, port: 0, enableBackgroundServices: false)
            {
                SampleInboxPathOverride = inboxPath
            };
            srv.Start();

            Assert.True(srv.IsRunning);
            Assert.False(srv.BackgroundServicesEnabled);
            Assert.True(srv.BoundPort > 0);

            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(5) };
            var baseUrl = $"http://127.0.0.1:{srv.BoundPort}";

            var statsJson = await http.GetStringAsync($"{baseUrl}/stats");
            Assert.Contains("\"maxSlots\":5", statsJson);

            var lhJson = await http.GetStringAsync($"{baseUrl}/train/loss-history");
            Assert.Contains("\"sessions\"", lhJson);

            // Reject newline injection
            using var badResp = await http.PostAsync(
                $"{baseUrl}/ingest/sample",
                new StringContent("{\"a\":1}\n{\"injected\":true}", Encoding.UTF8, "application/json"));
            Assert.Equal(HttpStatusCode.BadRequest, badResp.StatusCode);
            Assert.False(File.Exists(inboxPath));

            // Accept valid multi-line pretty JSON with multibyte UTF-8 and compact to 1 line
            var sampleBody = "{\n  \"prompt\": \"hello 你好 🚀\\nnext\",\n  \"ok\": true\n}";
            using var goodResp = await http.PostAsync(
                $"{baseUrl}/ingest/sample",
                new StringContent(sampleBody, Encoding.UTF8, "application/json"));
            Assert.Equal(HttpStatusCode.OK, goodResp.StatusCode);

            var lines = File.ReadAllLines(inboxPath, Encoding.UTF8);
            Assert.Single(lines);
            using var doc = JsonDocument.Parse(lines[0]);
            Assert.Equal("hello 你好 🚀\nnext", doc.RootElement.GetProperty("prompt").GetString());

            // Verify raw 413 response over TCP when request exceeds 512KB
            using var tcp = new TcpClient();
            await tcp.ConnectAsync(IPAddress.Loopback, srv.BoundPort);
            using var netStream = tcp.GetStream();
            var bigReq = Encoding.ASCII.GetBytes(
                $"POST /ingest/sample HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {LanStatsServer.MaxRequestBytes + 64}\r\n\r\n");
            await netStream.WriteAsync(bigReq, 0, bigReq.Length);
            var respBuf = new byte[512];
            int n = await netStream.ReadAsync(respBuf, 0, respBuf.Length);
            var statusLine = Encoding.ASCII.GetString(respBuf, 0, n);
            Assert.StartsWith("HTTP/1.1 413 Payload Too Large", statusLine);
        }
        finally
        {
            try { Directory.Delete(tempDir, recursive: true); } catch { }
        }
    }

    // ── Config parsing tests ────────────────────────────────────────────────

    [Fact]
    public void ResolvePrewarmModelName_ReadsConfigOrFallsBackToDefault()
    {
        var tempDir = Path.Combine(Path.GetTempPath(), "local-aide-cfg-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        try
        {
            var cfgPath = Path.Combine(tempDir, "config.json");
            Assert.Equal("qwen4-35b-a3b:iq4xs", LanStatsServer.ResolvePrewarmModelName(cfgPath));

            File.WriteAllText(cfgPath, "{\"model\":\"custom-qwen:latest\"}", new UTF8Encoding(false));
            Assert.Equal("custom-qwen:latest", LanStatsServer.ResolvePrewarmModelName(cfgPath));

            File.WriteAllText(cfgPath, "{\"model\":\"   \"}", new UTF8Encoding(false));
            Assert.Equal("qwen4-35b-a3b:iq4xs", LanStatsServer.ResolvePrewarmModelName(cfgPath));
        }
        finally
        {
            try { Directory.Delete(tempDir, recursive: true); } catch { }
        }
    }

    [Fact]
    public void StatsPoller_ParseConfiguredHosts_UsesCustomHostsOrCleanDefaults()
    {
        using var emptyDoc = JsonDocument.Parse("{}");
        var defaults = StatsPoller.ParseConfiguredHosts(emptyDoc.RootElement);
        Assert.Empty(defaults);

        using var customDoc = JsonDocument.Parse("{\"hosts\":[\"192.168.1.55\",\" 10.0.0.9 \",\"192.168.1.55\",\"100.64.0.44\",\"\"]}");
        var custom = StatsPoller.ParseConfiguredHosts(customDoc.RootElement);
        Assert.Equal(new[] { "192.168.1.55", "10.0.0.9" }, custom);
    }

    // ── Test Stream helpers ─────────────────────────────────────────────────

    private sealed class ChunkedReadStream : Stream
    {
        private readonly byte[] _data;
        private readonly int _maxBytesPerRead;
        private int _pos;

        public ChunkedReadStream(byte[] data, int maxBytesPerRead)
        {
            _data = data;
            _maxBytesPerRead = maxBytesPerRead;
        }

        public override bool CanRead => true;
        public override bool CanSeek => false;
        public override bool CanWrite => false;
        public override long Length => _data.Length;
        public override long Position { get => _pos; set => throw new NotSupportedException(); }

        public override ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
        {
            if (_pos >= _data.Length) return ValueTask.FromResult(0);
            int toCopy = Math.Min(_maxBytesPerRead, Math.Min(buffer.Length, _data.Length - _pos));
            _data.AsSpan(_pos, toCopy).CopyTo(buffer.Span);
            _pos += toCopy;
            return ValueTask.FromResult(toCopy);
        }

        public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();
        public override void Flush() { }
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }

    private sealed class StalledReadStream : Stream
    {
        public override bool CanRead => true;
        public override bool CanSeek => false;
        public override bool CanWrite => false;
        public override long Length => 0;
        public override long Position { get => 0; set => throw new NotSupportedException(); }

        public override async ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
        {
            await Task.Delay(Timeout.Infinite, cancellationToken);
            return 0;
        }

        public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();
        public override void Flush() { }
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }

    [Fact]
    public void LossHistoryStore_DoesNotClampFitTimelineAndIgnoresGlobalPromotedCount()
    {
        var tmp = Path.Combine(Path.GetTempPath(), "lhs-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmp);
        try
        {
            var store = new LossHistoryStore(Path.Combine(tmp, "loss-history.json"));
            store.IngestTrainingStatus(new TrainingStatus
            {
                StartedUtc = "2026-12-19T01:00:00Z",
                State = "running",
                ActiveVersion = "v11",
                PromotedCount = 11,
                LossHistory = new List<double> { 1.0, 0.9 },
                TestingLossHistory = new List<double> { 0.95 },
                TestingLossStepIndices = new List<int> { 1 },
                FitTimeline = new List<FitTimelinePointModel>
                {
                    new FitTimelinePointModel { Round = 1, StepStart = 120, StepEnd = 150, State = "healthy" }
                }
            });
            var hist = store.GetSnapshot();
            Assert.Single(hist.Sessions);
            Assert.False(hist.Sessions[0].Promoted);
            var combined = LossHistoryStore.BuildCombinedSeries(hist, latestOnly: true);
            Assert.Equal(120, combined.FitRegions[0].GlobalStartStep);
            Assert.Equal(150, combined.FitRegions[0].GlobalEndStep);
        }
        finally { Directory.Delete(tmp, true); }
    }

    [Fact]
    public void LossHistoryStore_Reset_ClearsPersistsAndBlocksPreResetResurrection()
    {
        var tmp = Path.Combine(Path.GetTempPath(), "lhs-reset-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmp);
        try
        {
            var path = Path.Combine(tmp, "loss-history.json");
            var store = new LossHistoryStore(path);
            store.IngestTrainingStatus(new TrainingStatus
            {
                StartedUtc = "2026-12-19T01:00:00Z",
                UpdatedUtc = "2026-12-19T01:05:00Z",
                State = "stopped",
                ActiveVersion = "v14",
                LossHistory = new List<double> { 1.1, 0.9 },
                TestingLossHistory = new List<double> { 0.95 },
                TestingLossStepIndices = new List<int> { 1 }
            });
            Assert.Single(store.GetSnapshot().Sessions);

            var resetAt = new DateTimeOffset(2026, 12, 19, 2, 0, 0, TimeSpan.Zero);
            var afterReset = store.Reset(resetAt);
            Assert.Empty(afterReset.Sessions);
            Assert.False(string.IsNullOrWhiteSpace(afterReset.ResetUtc));

            // Reload from disk preserves cleared state and resetUtc
            var reloaded = new LossHistoryStore(path);
            Assert.Empty(reloaded.GetSnapshot().Sessions);
            Assert.Equal(afterReset.ResetUtc, reloaded.GetSnapshot().ResetUtc);

            // Stale pre-reset TrainingStatus must NOT resurrect cleared history
            bool ingestedOld = reloaded.IngestTrainingStatus(new TrainingStatus
            {
                StartedUtc = "2026-12-19T01:00:00Z",
                UpdatedUtc = "2026-12-19T01:05:00Z",
                State = "stopped",
                LossHistory = new List<double> { 1.1, 0.9 },
                TestingLossHistory = new List<double> { 0.95 }
            });
            Assert.False(ingestedOld);
            Assert.Empty(reloaded.GetSnapshot().Sessions);

            // Stale remote snapshot without newer resetUtc must NOT resurrect cleared history
            bool mergedOld = reloaded.MergeFromRemote(new SavedLossHistory
            {
                Sessions = new List<SavedLossSession>
                {
                    new SavedLossSession
                    {
                        SessionId = "old-s1",
                        StartedUtc = "2026-12-19T01:00:00Z",
                        UpdatedUtc = "2026-12-19T01:05:00Z",
                        TrainLosses = new List<double> { 1.1, 0.9 }
                    }
                }
            });
            Assert.False(mergedOld);
            Assert.Empty(reloaded.GetSnapshot().Sessions);

            // Brand-new post-reset run ingests cleanly
            bool ingestedNew = reloaded.IngestTrainingStatus(new TrainingStatus
            {
                StartedUtc = "2026-12-19T02:05:00Z",
                UpdatedUtc = "2026-12-19T02:06:00Z",
                State = "running",
                ActiveVersion = "v15",
                LossHistory = new List<double> { 0.85, 0.80 },
                TestingLossHistory = new List<double> { 0.82 }
            });
            Assert.True(ingestedNew);
            Assert.Single(reloaded.GetSnapshot().Sessions);
        }
        finally { Directory.Delete(tmp, true); }
    }

    [Fact]
    public void LossHistoryStore_MergeFromRemote_PropagatesServerResetToClient()
    {
        var tmp = Path.Combine(Path.GetTempPath(), "lhs-prop-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmp);
        try
        {
            var clientStore = new LossHistoryStore(Path.Combine(tmp, "client.json"));
            clientStore.IngestTrainingStatus(new TrainingStatus
            {
                StartedUtc = "2026-12-19T01:00:00Z",
                UpdatedUtc = "2026-12-19T01:05:00Z",
                State = "promoted",
                LossHistory = new List<double> { 1.0, 0.8 }
            });
            Assert.Single(clientStore.GetSnapshot().Sessions);

            // Remote server was reset later and now has 0 sessions
            bool changed = clientStore.MergeFromRemote(new SavedLossHistory
            {
                ResetUtc = "2026-12-19T03:00:00Z",
                Sessions = new List<SavedLossSession>()
            });
            Assert.True(changed);
            Assert.Empty(clientStore.GetSnapshot().Sessions);
            Assert.Equal("2026-12-19T03:00:00Z", clientStore.GetSnapshot().ResetUtc);
        }
        finally { Directory.Delete(tmp, true); }
    }

    [Fact]
    public void LanStatsServer_HandleTrainLossHistoryReset_ClearsStoppedStatusOnly()
    {
        var tmp = Path.Combine(Path.GetTempPath(), "lhs-srv-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmp);
        try
        {
            var tel = new TelemetryStore(tmp);
            var lhs = new LossHistoryStore(Path.Combine(tmp, "loss-history.json"));
            lhs.IngestTrainingStatus(new TrainingStatus
            {
                StartedUtc = "2026-12-19T01:00:00Z",
                UpdatedUtc = "2026-12-19T01:05:00Z",
                State = "stopped",
                LossHistory = new List<double> { 1.0, 0.9 }
            });

            var stoppedStatusPath = Path.Combine(tmp, "training-status.json");
            File.WriteAllText(stoppedStatusPath,
                "{\"state\":\"stopped\",\"loss\":0.9,\"lossHistory\":[1.0,0.9],\"testingLossHistory\":[0.95],\"evalLossHistory\":[0.95],\"testingLossStepIndices\":[1],\"lossStepIndices\":[0,1],\"fitTimeline\":[{\"round\":1}]}");

            using var srv = new LanStatsServer(tel, port: 0, enableBackgroundServices: false, lossHistoryOverride: lhs)
            {
                TrainingStatusPathOverride = stoppedStatusPath
            };

            var (httpStatus, json) = srv.HandleTrainLossHistoryReset();
            Assert.Equal("200 OK", httpStatus);
            Assert.Contains("\"ok\":true", json);
            Assert.Empty(lhs.GetSnapshot().Sessions);

            using (var doc = JsonDocument.Parse(File.ReadAllText(stoppedStatusPath)))
            {
                Assert.Equal(0, doc.RootElement.GetProperty("lossHistory").GetArrayLength());
                Assert.Equal(0, doc.RootElement.GetProperty("testingLossHistory").GetArrayLength());
                Assert.Equal(0, doc.RootElement.GetProperty("fitTimeline").GetArrayLength());
            }

            // Running status file must NOT be overwritten during active training
            var runningStatusPath = Path.Combine(tmp, "training-status-running.json");
            File.WriteAllText(runningStatusPath, "{\"state\":\"running\",\"lossHistory\":[1.2,1.1]}");
            srv.TrainingStatusPathOverride = runningStatusPath;
            srv.HandleTrainLossHistoryReset();
            using (var doc = JsonDocument.Parse(File.ReadAllText(runningStatusPath)))
            {
                Assert.Equal(2, doc.RootElement.GetProperty("lossHistory").GetArrayLength());
            }
        }
        finally { Directory.Delete(tmp, true); }
    }
}
