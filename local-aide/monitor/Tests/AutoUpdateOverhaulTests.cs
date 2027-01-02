using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Net.Http;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class AutoUpdateOverhaulTests
{
    private sealed class RoutingHttpHandler : HttpMessageHandler
    {
        private readonly Func<HttpRequestMessage, HttpResponseMessage> _handler;
        public List<string> RequestedUrls { get; } = new();

        public RoutingHttpHandler(Func<HttpRequestMessage, HttpResponseMessage> handler) => _handler = handler;

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            RequestedUrls.Add(request.RequestUri?.ToString() ?? "");
            return Task.FromResult(_handler(request));
        }
    }

    private sealed class SelectiveFailoverLoopbackHandler : HttpMessageHandler
    {
        private readonly string _reachableIp;
        private readonly int _loopbackPort;
        public List<string> AttemptedHosts { get; } = new();

        public SelectiveFailoverLoopbackHandler(string reachableIp, int loopbackPort)
        {
            _reachableIp = reachableIp;
            _loopbackPort = loopbackPort;
        }

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            string host = request.RequestUri?.Host ?? "";
            AttemptedHosts.Add(host);
            if (!string.Equals(host, _reachableIp, StringComparison.OrdinalIgnoreCase))
            {
                throw new HttpRequestException($"Simulated unreachable NIC {host}");
            }

            var ub = new UriBuilder(request.RequestUri!)
            {
                Host = "127.0.0.1",
                Port = _loopbackPort
            };
            using var clone = new HttpRequestMessage(request.Method, ub.Uri);
            foreach (var h in request.Headers)
                clone.Headers.TryAddWithoutValidation(h.Key, h.Value);
            if (request.Content != null)
            {
                byte[] bytes = await request.Content.ReadAsByteArrayAsync(cancellationToken);
                clone.Content = new ByteArrayContent(bytes);
                foreach (var h in request.Content.Headers)
                    clone.Content.Headers.TryAddWithoutValidation(h.Key, h.Value);
            }
            using var inner = new HttpClient();
            return await inner.SendAsync(clone, cancellationToken);
        }
    }

    private static (byte[] ZipBytes, string Sha256Hex) BuildFakeOfloZip(string exePayload)
    {
        using var ms = new MemoryStream();
        using (var zip = new ZipArchive(ms, ZipArchiveMode.Create, leaveOpen: true))
        {
            var entry = zip.CreateEntry("Oflo.exe");
            using var s = entry.Open();
            var bytes = Encoding.UTF8.GetBytes(exePayload);
            s.Write(bytes, 0, bytes.Length);
        }
        byte[] data = ms.ToArray();
        string sha = Convert.ToHexString(SHA256.HashData(data)).ToLowerInvariant();
        return (data, sha);
    }

    [Fact]
    public void SemVer20_PrereleaseOrdering_BuildMetadataStripping_AndBrandBadge()
    {
        // Normalization preserves prerelease, strips leading v and +buildmeta
        Assert.Equal("5.1.0-test.2", AutoUpdateService.NormalizeSemVer("v5.1.0-test.2"));
        Assert.Equal("5.1.0-test.3", AutoUpdateService.NormalizeSemVer("5.1.0-test.3+0cc11a9"));
        Assert.Equal("5.1.0", AutoUpdateService.NormalizeSemVer("v5.1.0+deadbeef"));
        Assert.Equal("0.0.0", AutoUpdateService.NormalizeSemVer("not-a-version"));

        Assert.True(AutoUpdateService.IsPrereleaseVersion("5.1.0-test.3"));
        Assert.False(AutoUpdateService.IsPrereleaseVersion("5.1.0"));

        // Exact SemVer 2.0 precedence: 5.0.0 < 5.1.0-alpha.1 < 5.1.0-test.1 < 5.1.0-test.2 < 5.1.0-test.10 < 5.1.0
        Assert.True(AutoUpdateService.IsNewerVersion("v5.1.0-test.1", "5.0.0"));
        Assert.True(AutoUpdateService.IsNewerVersion("v5.1.0-test.2", "5.1.0-test.1"));
        Assert.True(AutoUpdateService.IsNewerVersion("v5.1.0-test.10", "5.1.0-test.2"));
        Assert.True(AutoUpdateService.IsNewerVersion("v5.1.0", "5.1.0-test.10"));
        Assert.True(AutoUpdateService.IsNewerVersion("v5.1.0-test.1", "5.1.0-alpha.9"));

        // Reverse / equal comparisons must be false
        Assert.False(AutoUpdateService.IsNewerVersion("v5.1.0-test.1", "5.1.0-test.2"));
        Assert.False(AutoUpdateService.IsNewerVersion("v5.1.0-test.2", "5.1.0-test.2"));
        Assert.False(AutoUpdateService.IsNewerVersion("v5.1.0-test.99", "5.1.0"));
        Assert.False(AutoUpdateService.IsNewerVersion("v5.0.0", "5.1.0-test.1"));

        // Brand badge formats prereleases cleanly
        Assert.Equal("v5.1.0-test.3", LocalAideMonitor.MainWindow.FormatBrandVersionLabel("5.1.0-test.3"));
        Assert.Equal("v5.1.0-test.3", LocalAideMonitor.MainWindow.FormatBrandVersionLabel("v5.1.0-test.3+abc123"));
    }

    [Fact]
    public async Task PrereleaseChannel_QueriesReleasesList_SelectsHighestSemVer_AndFallsBackToAtomFeedOn403()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"oflo-upd-pre-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            const string releasesArrayJson = @"[
              {
                ""tag_name"": ""v5.1.0-test.99"",
                ""draft"": true,
                ""prerelease"": true,
                ""html_url"": ""https://github.com/robloxbot012-wq/Oflo/releases/tag/v5.1.0-test.99"",
                ""assets"": [{ ""name"": ""offload-win-x64.zip"", ""size"": 1000, ""browser_download_url"": ""https://example.invalid/draft.zip"" }]
              },
              {
                ""tag_name"": ""v5.0.1"",
                ""draft"": false,
                ""prerelease"": false,
                ""html_url"": ""https://github.com/robloxbot012-wq/Oflo/releases/tag/v5.0.1"",
                ""assets"": [{ ""name"": ""offload-win-x64.zip"", ""size"": 1000, ""browser_download_url"": ""https://example.invalid/5.0.1.zip"" }]
              },
              {
                ""tag_name"": ""v5.1.0-test.3"",
                ""draft"": false,
                ""prerelease"": true,
                ""html_url"": ""https://github.com/robloxbot012-wq/Oflo/releases/tag/v5.1.0-test.3"",
                ""assets"": [
                  { ""name"": ""offload-win-x64.zip"", ""size"": 75000000, ""browser_download_url"": ""https://example.invalid/5.1.0-test.3.zip"" },
                  { ""name"": ""SHA256SUMS.txt"", ""size"": 256, ""browser_download_url"": ""https://example.invalid/SHA256SUMS.txt"" }
                ]
              },
              {
                ""tag_name"": ""v5.1.0-test.2"",
                ""draft"": false,
                ""prerelease"": true,
                ""html_url"": ""https://github.com/robloxbot012-wq/Oflo/releases/tag/v5.1.0-test.2"",
                ""assets"": [{ ""name"": ""offload-win-x64.zip"", ""size"": 74000000, ""browser_download_url"": ""https://example.invalid/5.1.0-test.2.zip"" }]
              }
            ]";

            // 1. Running test build v5.1.0-test.2 automatically tracks prereleases (rewrites /releases/latest -> /releases?per_page=15)
            //    and picks v5.1.0-test.3 (ignoring draft v5.1.0-test.99 and older v5.0.1 even though v5.0.1 appears earlier in array).
            var handler = new RoutingHttpHandler(req => new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(releasesArrayJson, Encoding.UTF8, "application/json")
            });
            using var http = new HttpClient(handler);
            using var svc = new AutoUpdateService(
                stateDir: tempDir,
                httpClient: http,
                releaseApiUrl: AutoUpdateService.DefaultReleaseApiUrl,
                currentVersionOverride: "5.1.0-test.2");

            Assert.True(svc.IncludePrereleases);
            var check = await svc.CheckLatestReleaseAsync();
            Assert.True(check.Ok, check.Message);
            Assert.True(check.UpdateAvailable);
            Assert.Equal("5.1.0-test.3", check.LatestVersion);

            // Stale IncludePrereleaseUpdates=false persisted from an older stable 5.0.0 install must not block test builds
            using var staleFlagSvc = new AutoUpdateService(
                stateDir: tempDir,
                httpClient: http,
                releaseApiUrl: AutoUpdateService.DefaultReleaseApiUrl,
                currentVersionOverride: "5.1.0-test.2",
                isPrereleaseEnabled: () => false);
            Assert.True(staleFlagSvc.IncludePrereleases);
            Assert.True(staleFlagSvc.ResolveIncludePrereleases(overrideValue: false));
            Assert.NotNull(check.Asset);
            Assert.Equal("https://example.invalid/SHA256SUMS.txt", check.Asset!.ChecksumsUrl);
            Assert.Contains(handler.RequestedUrls, u => u.Contains("/releases?per_page=15", StringComparison.OrdinalIgnoreCase));

            // 2. API HTTP 403 rate-limit on prerelease channel falls back to rate-limit-free releases.atom XML feed
            const string atomFeedXml = @"<?xml version=""1.0"" encoding=""UTF-8""?>
              <feed xmlns=""http://www.w3.org/2005/Atom"">
                <entry><link rel=""alternate"" type=""text/html"" href=""https://github.com/robloxbot012-wq/Oflo/releases/tag/v5.0.0""/></entry>
                <entry><link rel=""alternate"" type=""text/html"" href=""https://github.com/robloxbot012-wq/Oflo/releases/tag/v5.1.0-test.4""/></entry>
                <entry><link rel=""alternate"" type=""text/html"" href=""https://github.com/robloxbot012-wq/Oflo/releases/tag/v5.1.0-test.2""/></entry>
              </feed>";
            var rateLimitHandler = new RoutingHttpHandler(req =>
            {
                string url = req.RequestUri?.ToString() ?? "";
                if (url.Contains("api.github.com", StringComparison.OrdinalIgnoreCase))
                    return new HttpResponseMessage(HttpStatusCode.Forbidden);
                if (url.EndsWith("/releases.atom", StringComparison.OrdinalIgnoreCase))
                    return new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent(atomFeedXml, Encoding.UTF8, "application/atom+xml") };
                return new HttpResponseMessage(HttpStatusCode.NotFound);
            });
            using var rlHttp = new HttpClient(rateLimitHandler);
            using var rlSvc = new AutoUpdateService(
                stateDir: tempDir,
                httpClient: rlHttp,
                releaseApiUrl: AutoUpdateService.DefaultReleaseApiUrl,
                currentVersionOverride: "5.1.0-test.3");

            var atomCheck = await rlSvc.CheckLatestReleaseAsync();
            Assert.True(atomCheck.Ok, atomCheck.Message);
            Assert.True(atomCheck.UpdateAvailable);
            Assert.Equal("5.1.0-test.4", atomCheck.LatestVersion);
            Assert.Equal(
                "https://github.com/robloxbot012-wq/Oflo/releases/download/v5.1.0-test.4/offload-win-x64.zip",
                atomCheck.Asset!.DownloadUrl);
            Assert.Equal(
                "https://github.com/robloxbot012-wq/Oflo/releases/download/v5.1.0-test.4/SHA256SUMS.txt",
                atomCheck.Asset!.ChecksumsUrl);
        }
        finally
        {
            try { Directory.Delete(tempDir, true); } catch { }
        }
    }

    [Fact]
    public async Task Sha256Verification_RejectsCorruptDownload_AppliesSameVersionHotfix_AndGuardsInfiniteLoop()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"oflo-upd-sha-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        string fakeExe = Path.Combine(tempDir, "dist", "Oflo.exe");
        Directory.CreateDirectory(Path.GetDirectoryName(fakeExe)!);
        await File.WriteAllBytesAsync(fakeExe, Encoding.UTF8.GetBytes("LOCAL-CURRENT-EXE"));

        try
        {
            var (zipBytes, goodSha) = BuildFakeOfloZip("NEW-HOTFIX-OFLO-EXE");
            string wrongSha = new string('f', 64);

            string currentExpectedSha = wrongSha;
            string currentTag = "v5.1.0-test.3";
            var handler = new RoutingHttpHandler(req =>
            {
                string url = req.RequestUri?.ToString() ?? "";
                if (url.Contains("/releases", StringComparison.OrdinalIgnoreCase))
                {
                    string json = $@"[{{
                        ""tag_name"": ""{currentTag}"",
                        ""draft"": false,
                        ""prerelease"": true,
                        ""html_url"": ""https://example.invalid/rel"",
                        ""assets"": [
                            {{ ""name"": ""offload-win-x64.zip"", ""size"": {zipBytes.Length}, ""browser_download_url"": ""https://example.invalid/download/offload-win-x64.zip"" }},
                            {{ ""name"": ""SHA256SUMS.txt"", ""size"": 128, ""browser_download_url"": ""https://example.invalid/download/SHA256SUMS.txt"" }}
                        ]
                    }}]";
                    return new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent(json, Encoding.UTF8, "application/json") };
                }
                if (url.EndsWith("SHA256SUMS.txt", StringComparison.OrdinalIgnoreCase))
                    return new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent($"{currentExpectedSha}  offload-win-x64.zip\n", Encoding.UTF8, "text/plain") };
                if (url.EndsWith("offload-win-x64.zip", StringComparison.OrdinalIgnoreCase))
                    return new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(zipBytes) };
                return new HttpResponseMessage(HttpStatusCode.NotFound);
            });

            int applierCount = 0;
            using var http = new HttpClient(handler);
            using var svc = new AutoUpdateService(
                stateDir: tempDir,
                httpClient: http,
                releaseApiUrl: "https://example.invalid/releases/latest",
                currentVersionOverride: "5.1.0-test.2",
                selfTestRunnerOverride: (_, _) => Task.FromResult(true),
                applierLauncherOverride: (_, _) => applierCount++,
                runningExePathOverride: fakeExe);

            // 1. Mismatched SHA-256 must fail BEFORE launching applier
            var badRes = await svc.CheckAndApplyUpdateAsync(forceManual: true);
            Assert.False(badRes.Ok);
            Assert.False(badRes.RestartInitiated);
            Assert.Contains("SHA-256 mismatch", badRes.Message, StringComparison.OrdinalIgnoreCase);
            Assert.Equal(0, applierCount);

            // 2. Corrected SHA-256 succeeds and persists InstalledAssetSha256
            currentExpectedSha = goodSha;
            var okRes = await svc.CheckAndApplyUpdateAsync(forceManual: false);
            Assert.True(okRes.Ok, okRes.Message);
            Assert.True(okRes.RestartInitiated);
            Assert.Equal(1, applierCount);

            // 3. Infinite-loop guard: if the binary still reports 5.1.0-test.2 after applying v5.1.0-test.3
            //    with the exact same SHA-256, non-forced poll must NOT re-apply endlessly
            var guardRes = await svc.CheckAndApplyUpdateAsync(forceManual: false);
            Assert.True(guardRes.Ok, guardRes.Message);
            Assert.False(guardRes.RestartInitiated);
            Assert.Equal(1, applierCount);

            // 4. Same-version hotfix refresh: now running 5.1.0-test.3 with InstalledAssetSha256 == oldSha,
            //    remote v5.1.0-test.3 gets republished with newZip/newSha -> auto-updates!
            var (hotfixBytes, hotfixSha) = BuildFakeOfloZip("NEW-HOTFIX-OFLO-EXE-REV2");
            zipBytes = hotfixBytes;
            currentExpectedSha = hotfixSha;

            using var svcSameVer = new AutoUpdateService(
                stateDir: tempDir,
                httpClient: http,
                releaseApiUrl: "https://example.invalid/releases/latest",
                currentVersionOverride: "5.1.0-test.3",
                selfTestRunnerOverride: (_, _) => Task.FromResult(true),
                applierLauncherOverride: (_, _) => applierCount++,
                runningExePathOverride: fakeExe);

            var hotfixRes = await svcSameVer.CheckAndApplyUpdateAsync(forceManual: false);
            Assert.True(hotfixRes.Ok, hotfixRes.Message);
            Assert.True(hotfixRes.RestartInitiated);
            Assert.Equal(2, applierCount);
        }
        finally
        {
            try { Directory.Delete(tempDir, true); } catch { }
        }
    }

    [Fact]
    public async Task SyncPairedServer_FailsOverAcrossMultiNicCandidates_AndSyncsSamePrereleaseRebuild()
    {
        string rootDir = Path.Combine(Path.GetTempPath(), $"oflo-upd-nic-{Guid.NewGuid():N}");
        string serverStateDir = Path.Combine(rootDir, "server-state");
        string hostStateDir = Path.Combine(rootDir, "host-state");
        string hostDist = Path.Combine(rootDir, "host", "dist");
        string serverDist = Path.Combine(rootDir, "server", "dist");
        Directory.CreateDirectory(serverStateDir);
        Directory.CreateDirectory(hostStateDir);
        Directory.CreateDirectory(hostDist);
        Directory.CreateDirectory(serverDist);

        string fakeHostExe = Path.Combine(hostDist, "Oflo.exe");
        string fakeServerExe = Path.Combine(serverDist, "Oflo.exe");
        await File.WriteAllBytesAsync(fakeHostExe, Encoding.UTF8.GetBytes("HOST-TEST3-REBUILD-B"));
        await File.WriteAllBytesAsync(fakeServerExe, Encoding.UTF8.GetBytes("SERVER-TEST3-OLD-A"));

        try
        {
            var serverCfg = new OfloConfigStore(serverStateDir);
            serverCfg.Save(OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                MachineName = "ServerPC",
                Cluster = ClusterConfigDto.Default with { Enabled = true, NodeMode = ClusterMachineRole.Server }
            }, projectCompatFiles: false);
            string token = serverCfg.EnsureHostAuthToken();

            bool applierLaunched = false;
            string capturedScript = "";
            using var serverUpdater = new AutoUpdateService(
                stateDir: serverStateDir,
                isAutoUpdateEnabled: () => true,
                currentVersionOverride: "5.1.0-test.3",
                selfTestRunnerOverride: (_, _) => Task.FromResult(true),
                applierLauncherOverride: (_, script) => { applierLaunched = true; capturedScript = script; },
                runningExePathOverride: fakeServerExe);

            var serverStore = new TelemetryStore(serverStateDir);
            using var lanServer = new LanStatsServer(
                serverStore,
                port: 0,
                enableBackgroundServices: false,
                ofloConfigStore: serverCfg)
            {
                AutoUpdateService = serverUpdater,
                RemoteIpResolverOverride = _ => IPAddress.Parse("192.168.1.50")
            };
            lanServer.Start();
            int port = lanServer.BoundPort;

            var hostCfg = new OfloConfigStore(hostStateDir);
            hostCfg.Save(OfloConfig.Default with
            {
                Role = OfloRole.Cluster,
                MachineName = "HostPC",
                LanHost = new LanHostBinding("192.168.137.1", "ServerPC", 11434, port, DateTimeOffset.UtcNow),
                Cluster = ClusterConfigDto.Default with
                {
                    Enabled = true,
                    NodeMode = ClusterMachineRole.Host,
                    ManualPeerIps = new List<string> { "192.168.1.50" }
                }
            }, projectCompatFiles: false);
            var secrets = hostCfg.LoadSecrets();
            secrets.PairedHostToken = token;
            hostCfg.SaveSecrets(secrets);

            // Primary Ethernet IP 192.168.137.1 fails; must automatically fail over to Wi-Fi IP 192.168.1.50!
            // Both Host and Server are on 5.1.0-test.3 with different ExeSha256 -> must push automatically!
            var failoverHandler = new SelectiveFailoverLoopbackHandler("192.168.1.50", port);
            using var http = new HttpClient(failoverHandler);
            using var ctrl = new OfloControlClient(hostCfg, http);
            using var hostUpdater = new AutoUpdateService(
                stateDir: hostStateDir,
                currentVersionOverride: "5.1.0-test.3",
                configStore: hostCfg,
                controlClient: ctrl,
                runningExePathOverride: fakeHostExe);

            var res = await hostUpdater.SyncPairedServerUpdateAsync(forcePush: false);
            Assert.True(res.Ok, res.Message);
            Assert.True(res.UpdatePushed);
            Assert.True(res.RestartInitiated);
            Assert.True(applierLaunched);
            Assert.Contains("192.168.137.1", failoverHandler.AttemptedHosts);
            Assert.Contains("192.168.1.50", failoverHandler.AttemptedHosts);
            Assert.Contains("5.1.0-test.3", capturedScript);
            Assert.Contains(".rollback.bak", capturedScript);
            Assert.Contains("startupHealthy", capturedScript);
        }
        finally
        {
            try { Directory.Delete(rootDir, true); } catch { }
        }
    }

    [Fact]
    public void ParseClusterNodeIpsFromStatusJson_ExtractsObservedAndCapabilityIps_AndSkipsLoopbackAndOffline()
    {
        const string json = @"{
          ""peers"": [
            { ""online"": true, ""lanIp"": ""192.168.1.40"", ""preferredIp"": ""169.254.10.2"" },
            { ""online"": false, ""preferredIp"": ""192.168.1.99"" }
          ],
          ""leases"": [
            {
              ""observedPeerIp"": ""192.168.137.22"",
              ""capability"": {
                ""preferredIp"": ""169.254.22.5"",
                ""candidateIps"": [""127.0.0.1"", ""192.168.1.55""]
              }
            }
          ]
        }";

        var ips = AutoUpdateService.ParseClusterNodeIpsFromStatusJson(json);
        Assert.Contains("192.168.1.40", ips);
        Assert.Contains("169.254.10.2", ips);
        Assert.Contains("192.168.137.22", ips);
        Assert.Contains("169.254.22.5", ips);
        Assert.Contains("192.168.1.55", ips);
        Assert.DoesNotContain("192.168.1.99", ips);
        Assert.DoesNotContain("127.0.0.1", ips);
    }

    [Fact]
    public void BuildApplyUpdatePowerShellScript_SnapshotsAndRestoresProtectedStateFiles()
    {
        string ps = AutoUpdateService.BuildApplyUpdatePowerShellScript(
            parentPid: 1234,
            extractDir: @"C:\temp\extract",
            primaryExe: @"C:\Oflo\dist\Oflo.exe",
            primaryRoot: @"C:\Oflo",
            localAideBinDir: @"C:\Users\test\local-aide\bin",
            targetsJson: @"[""C:\\Oflo\\dist\\Oflo.exe""]",
            newVersion: "5.1.0-test.8",
            relaunchMinimized: false,
            cleanupDir: @"C:\temp\cleanup");

        Assert.Contains("pre-update-backup", ps);
        Assert.Contains("oflo-config.json", ps);
        Assert.Contains("oflo-secrets.bin", ps);
        Assert.Contains("paired-clients.json", ps);
        Assert.Contains("monitor-settings.json", ps);
        Assert.Contains("monitor-prefs.json", ps);
        Assert.Contains("monitor-secrets.bin", ps);
        Assert.Contains("reverted to Standalone", ps);
        Assert.Contains("Restored $sfName from pre-update-backup", ps);
    }

    [Fact]
    public async Task LanPushUpdate_DoesNotPingPongWithGitHubSameVersionHotfix()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"oflo-upd-nopong-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        string fakeExe = Path.Combine(tempDir, "dist", "Oflo.exe");
        Directory.CreateDirectory(Path.GetDirectoryName(fakeExe)!);
        await File.WriteAllBytesAsync(fakeExe, Encoding.UTF8.GetBytes("SERVER-OLD-EXE"));

        try
        {
            var (lanZipBytes, _) = BuildFakeOfloZip("HOST-PUSHED-EXE");
            string lanZipPath = Path.Combine(tempDir, "staged-lan.zip");
            await File.WriteAllBytesAsync(lanZipPath, lanZipBytes);

            int applierCount = 0;
            using var lanSvc = new AutoUpdateService(
                stateDir: tempDir,
                currentVersionOverride: "5.1.0-test.8",
                selfTestRunnerOverride: (_, _) => Task.FromResult(true),
                applierLauncherOverride: (_, _) => applierCount++,
                runningExePathOverride: fakeExe);

            var lanRes = await lanSvc.ApplyLocalArchiveAsync(
                zipPath: lanZipPath,
                targetVersion: "5.1.0-test.8",
                forceManual: false,
                sourceLabel: "paired Host PC",
                remoteExeSha256: new string('a', 64));
            Assert.True(lanRes.Ok, lanRes.Message);
            Assert.True(lanRes.RestartInitiated);
            Assert.Equal(1, applierCount);

            // Now simulate GitHub Releases polling 8s later with a DIFFERENT SHA256SUMS.txt hash for v5.1.0-test.8
            var (ghZipBytes, ghSha) = BuildFakeOfloZip("GITHUB-RELEASE-EXE");
            var handler = new RoutingHttpHandler(req =>
            {
                string url = req.RequestUri?.ToString() ?? "";
                if (url.Contains("/releases", StringComparison.OrdinalIgnoreCase))
                {
                    string json = $@"[{{
                        ""tag_name"": ""v5.1.0-test.8"",
                        ""draft"": false,
                        ""prerelease"": true,
                        ""html_url"": ""https://example.invalid/rel"",
                        ""assets"": [
                            {{ ""name"": ""offload-win-x64.zip"", ""size"": {ghZipBytes.Length}, ""browser_download_url"": ""https://example.invalid/download/offload-win-x64.zip"" }},
                            {{ ""name"": ""SHA256SUMS.txt"", ""size"": 128, ""browser_download_url"": ""https://example.invalid/download/SHA256SUMS.txt"" }}
                        ]
                    }}]";
                    return new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent(json, Encoding.UTF8, "application/json") };
                }
                if (url.EndsWith("SHA256SUMS.txt", StringComparison.OrdinalIgnoreCase))
                    return new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent($"{ghSha}  offload-win-x64.zip\n", Encoding.UTF8, "text/plain") };
                return new HttpResponseMessage(HttpStatusCode.NotFound);
            });

            using var http = new HttpClient(handler);
            using var ghSvc = new AutoUpdateService(
                stateDir: tempDir,
                httpClient: http,
                releaseApiUrl: "https://example.invalid/releases/latest",
                currentVersionOverride: "5.1.0-test.8",
                selfTestRunnerOverride: (_, _) => Task.FromResult(true),
                applierLauncherOverride: (_, _) => applierCount++,
                runningExePathOverride: fakeExe);

            var ghRes = await ghSvc.CheckAndApplyUpdateAsync(forceManual: false);
            Assert.True(ghRes.Ok, ghRes.Message);
            Assert.False(ghRes.RestartInitiated);
            Assert.Equal(1, applierCount);
        }
        finally
        {
            try { Directory.Delete(tempDir, true); } catch { }
        }
    }

    [Fact]
    public void OfloConfigStore_Load_PartiallyRecoversRoleAndLanHost_WhenOptionalSubObjectIsMalformed()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"oflo-partial-recover-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            string cfgPath = Path.Combine(dir, "oflo-config.json");
            File.WriteAllText(cfgPath, @"{
              ""schemaVersion"": 2,
              ""configVersion"": 19,
              ""role"": ""Cluster"",
              ""lanHost"": { ""ip"": ""192.168.0.101"", ""hostName"": ""SERVERPC"", ""routerPort"": 11434, ""monitorPort"": 11435 },
              ""slots"": { ""mode"": ""Auto"", ""strataSummary"": ""unexpected-string"" },
              ""cluster"": { ""enabled"": true, ""nodeMode"": ""host"", ""isCoordinator"": false }
            }");

            var store = new OfloConfigStore(dir);
            var loaded = store.Load();
            Assert.Equal(OfloRole.Cluster, loaded.Role);
            Assert.Equal(19, loaded.ConfigVersion);
            Assert.NotNull(loaded.LanHost);
            Assert.Equal("192.168.0.101", loaded.LanHost!.Ip);
            Assert.Empty(Directory.GetFiles(dir, "oflo-config.json.corrupt.*"));
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }

    [Fact]
    public void StrataPlanSummary_DeserializesCanonicalRustTelemetryFields()
    {
        string rustJson = @"{
          ""fitTier"": ""clusterHaldaStrata"",
          ""badge"": ""Cluster Strata"",
          ""streamingHost"": ""SERVERPC"",
          ""isServerPrimary"": true,
          ""remoteGpuLayers"": 4,
          ""coordMoeCacheMib"": 19200,
          ""predictedDecodeTps"": 11.4,
          ""predictedMtpTps"": 19.2,
          ""expectedVramHitRate"": 0.56,
          ""dioQueueDepth"": 32,
          ""specType"": ""ngram-mod,ngram-simple"",
          ""oomBackoffStep"": 1,
          ""measuredNvmeDioGbps"": 12.6,
          ""provenance"": ""calibrated""
        }";
        var summary = System.Text.Json.JsonSerializer.Deserialize<StrataPlanSummary>(rustJson);
        Assert.NotNull(summary);
        Assert.Equal("Cluster Strata", summary!.EffectiveBadge);
        Assert.Equal("SERVERPC", summary.EffectivePrimaryHost);
        Assert.Equal(4u, summary.EffectiveRemoteLayers);
        Assert.Equal(19200ul, summary.EffectiveMoeCacheMib);
        Assert.Equal(32u, summary.DioQueueDepth);
        Assert.Equal("ngram-mod,ngram-simple", summary.SpecType);
        Assert.Equal(1u, summary.OomBackoffStep);
        Assert.Equal(12.6, summary.MeasuredNvmeDioGbps);
    }

    [Fact]
    public void AutoUpdateService_StageStrataEngineDropInFromZip_VerifiesShaAndPreservesStockFallback()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"oflo-strata-stage-{Guid.NewGuid():N}");
        string engineDir = Path.Combine(dir, "engine");
        Directory.CreateDirectory(engineDir);
        string stockExe = Path.Combine(engineDir, "llama-server.exe");
        File.WriteAllText(stockExe, "stock-b13642");
        string zipPath = Path.Combine(dir, "strata-win-cuda12.zip");
        try
        {
            using (var fs = new FileStream(zipPath, FileMode.Create, FileAccess.Write))
            using (var zip = new System.IO.Compression.ZipArchive(fs, System.IO.Compression.ZipArchiveMode.Create))
            {
                var e1 = zip.CreateEntry("llama-server.exe");
                using (var s = e1.Open()) { var b = Encoding.UTF8.GetBytes("strata-cuda12"); s.Write(b, 0, b.Length); }
                var e2 = zip.CreateEntry("ggml-rpc-server.exe");
                using (var s = e2.Open()) { var b = Encoding.UTF8.GetBytes("strata-rpc"); s.Write(b, 0, b.Length); }
            }
            string goodSha = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(File.ReadAllBytes(zipPath))).ToLowerInvariant();
            Assert.False(AutoUpdateService.StageStrataEngineDropInFromZip(zipPath, "0000000000000000000000000000000000000000000000000000000000000000", engineDir));
            Assert.False(Directory.Exists(Path.Combine(engineDir, "strata")));

            Assert.True(AutoUpdateService.StageStrataEngineDropInFromZip(zipPath, goodSha, engineDir));
            Assert.True(File.Exists(Path.Combine(engineDir, "strata", "llama-server.exe")));
            Assert.True(File.Exists(Path.Combine(engineDir, "strata", "ggml-rpc-server.exe")));
            Assert.Equal("stock-b13642", File.ReadAllText(stockExe));
            // Second call with matching SHA marker is an idempotent no-op.
            Assert.True(AutoUpdateService.StageStrataEngineDropInFromZip(zipPath, goodSha, engineDir));
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }

    [System.Runtime.InteropServices.DllImport("kernel32.dll", SetLastError = true)]
    private static extern IntPtr GetStdHandle(int nStdHandle);

    [System.Runtime.InteropServices.DllImport("kernel32.dll", SetLastError = true)]
    [return: System.Runtime.InteropServices.MarshalAs(System.Runtime.InteropServices.UnmanagedType.Bool)]
    private static extern bool SetStdHandle(int nStdHandle, IntPtr hHandle);

    [Fact]
    public async Task RunStagedVerification_Succeeds_EvenWithInvalidInheritedStdInputHandle()
    {
        if (!OperatingSystem.IsWindows()) return;
        const int StdInputHandle = -10;
        IntPtr originalStdin = GetStdHandle(StdInputHandle);
        try
        {
            // Simulate a WinExe launched by a closed background PowerShell / WMI Win32_Process.Create
            // whose inherited STD_INPUT_HANDLE is a dangling invalid handle (Win32 error 6).
            SetStdHandle(StdInputHandle, new IntPtr(0x00123454));

            string cmdExe = Path.Combine(Environment.SystemDirectory, "cmd.exe");
            var (ok, exitCode, detail) = await AutoUpdateService.RunStagedVerificationAsync(
                cmdExe,
                "/c exit 0",
                Environment.SystemDirectory,
                timeoutMs: 10_000,
                CancellationToken.None);

            Assert.True(ok, $"Expected verification to succeed despite invalid stdin handle, got exit={exitCode} detail={detail}");
            Assert.Equal(0, exitCode);
            Assert.Equal(IntPtr.Zero, GetStdHandle(StdInputHandle));
        }
        finally
        {
            SetStdHandle(StdInputHandle, originalStdin);
        }
    }
}
