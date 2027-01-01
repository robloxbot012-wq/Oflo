using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

/// <summary>
/// Lifecycle wrapper managing the authoritative Rust control plane <c>oflo-mcp.exe daemon</c>
/// on <c>127.0.0.1:11438</c> across ALL local roles (Standalone, LanHost, ClusterServer, ClusterWorker).
/// </summary>
public sealed class ClusterDaemonService : IDisposable
{
    public const int DefaultDaemonPort = ClusterConfigDto.DefaultCoordinatorPort;
    private const int MaxConsecutiveCrashRestarts = 5;
    private static readonly TimeSpan CircuitBreakerCooldown = TimeSpan.FromMinutes(5);

    private readonly OfloConfigStore _configStore;
    private readonly HttpClient _http;
    private readonly object _procLock = new();
    private readonly SemaphoreSlim _activateGate = new(1, 1);
    private readonly SemaphoreSlim _startGate = new(1, 1);
    private readonly CancellationTokenSource _disposeCts = new();
    private Process? _daemonProcess;
    private string _activeLaunchSignature = "";
    private volatile bool _daemonReady;
    private int _disposedFlag;
    private bool _disposed => Volatile.Read(ref _disposedFlag) != 0;
    private volatile bool _intentionalStop;
    private int _crashRestartStreak;
    private int _crashRestartInFlight;
    private long _circuitOpenUntilUtcTicks;

    public Func<string?>? RustMcpExeResolverOverride { get; set; }
    internal string? BaseUrlOverride { get; set; }
    public int DaemonPort { get; private set; } = DefaultDaemonPort;
    public string BaseUrl => !string.IsNullOrWhiteSpace(BaseUrlOverride)
        ? BaseUrlOverride!.TrimEnd('/')
        : $"http://127.0.0.1:{DaemonPort}";
    public string LastError { get; private set; } = "";

    public bool IsProcessAlive
    {
        get
        {
            lock (_procLock)
            {
                try { return _daemonProcess != null && !_daemonProcess.HasExited; }
                catch { return false; }
            }
        }
    }

    public ClusterDaemonService(OfloConfigStore configStore)
    {
        _configStore = configStore ?? throw new ArgumentNullException(nameof(configStore));
        _http = OfloHttpClients.CreateLanClient(
            timeout: TimeSpan.FromSeconds(2),
            connectTimeout: TimeSpan.FromSeconds(2));
    }

    public string? ResolveRustMcpExe()
    {
        if (RustMcpExeResolverOverride != null)
            return RustMcpExeResolverOverride();
        return EngineOrchestratorService.ResolveRustMcpExe(_configStore);
    }

    public async Task<bool> ProbeHealthAsync(CancellationToken ct = default)
    {
        if (_disposed) return false;
        try
        {
            using var snapResp = await _http.GetAsync($"{BaseUrl}/oflo/control/snapshot", ct);
            if (snapResp.IsSuccessStatusCode || (int)snapResp.StatusCode == 401)
            {
                ResetCrashCircuitBreaker();
                return true;
            }
            if ((int)snapResp.StatusCode == 404 || (int)snapResp.StatusCode == 405)
            {
                using var legacyResp = await _http.GetAsync($"{BaseUrl}/oflo/cluster/status", ct);
                bool legacyOk = legacyResp.IsSuccessStatusCode || (int)legacyResp.StatusCode == 401;
                if (legacyOk) ResetCrashCircuitBreaker();
                return legacyOk;
            }
            return false;
        }
        catch
        {
            return false;
        }
    }

    public async Task<Domain.ControlPlaneSnapshot?> ProbeControlSnapshotAsync(CancellationToken ct = default)
    {
        if (_disposed) return null;
        try
        {
            string? token = ResolveLocalControlToken();
            using var req = new HttpRequestMessage(HttpMethod.Get, $"{BaseUrl}/oflo/control/snapshot");
            if (!string.IsNullOrWhiteSpace(token))
                req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
            using var resp = await _http.SendAsync(req, ct).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode) return null;
            string body = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            return Domain.ControlPlaneSnapshot.ParseFlexibleJson(body);
        }
        catch
        {
            return null;
        }
    }

    private void ResetCrashCircuitBreaker()
    {
        Interlocked.Exchange(ref _crashRestartStreak, 0);
        Interlocked.Exchange(ref _circuitOpenUntilUtcTicks, 0);
    }

    private string ResolveClusterStateDir()
    {
        return _configStore.StateDir;
    }

    private string? ResolveBundleSourceDir(OfloConfig cfg)
    {
        string repoStaging = Path.Combine(_configStore.ResolveRepoRoot(), "local-aide", "training-staging");
        if (Directory.Exists(repoStaging))
            return repoStaging;
        string trainingDir = _configStore.ResolveTrainingDir(cfg);
        if (!string.IsNullOrWhiteSpace(trainingDir) && Directory.Exists(trainingDir))
            return trainingDir;
        return null;
    }

    private string? ResolveDaemonToken(OfloConfig cfg, bool isServer)
    {
        var role = Domain.ControlPlaneRoleExtensions.FromOfloConfig(cfg);
        if (role == Domain.ConnectivityRole.ClusterWorker)
        {
            string paired = (_configStore.LoadSecrets().PairedHostToken ?? "").Trim();
            if (!string.IsNullOrEmpty(paired)) return paired;
        }
        return _configStore.EnsureHostAuthToken();
    }

    private string? ResolveLocalControlToken()
    {
        return _configStore.EnsureHostAuthToken();
    }

    public static System.Collections.Generic.List<string> BuildDaemonArguments(
        OfloConfig cfg,
        int port,
        string? token,
        string stateDir,
        string? bundleSourceDir)
    {
        var role = Domain.ControlPlaneRoleExtensions.FromOfloConfig(cfg);
        var args = new System.Collections.Generic.List<string>
        {
            "daemon",
            "--port",
            port.ToString(),
            "--role",
            Domain.ControlPlaneRoleExtensions.ToWireName(role)
        };

        if (role is Domain.ConnectivityRole.LanHost or Domain.ConnectivityRole.ClusterServer or Domain.ConnectivityRole.ClusterWorker)
        {
            args.Add("--bind-lan");
        }

        if (role == Domain.ConnectivityRole.ClusterWorker && cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip))
        {
            args.Add("--join");
            args.Add(cfg.LanHost.Ip.Trim());
        }

        if (!string.IsNullOrWhiteSpace(token))
        {
            args.Add("--token");
            args.Add(token.Trim());
        }

        if (!string.IsNullOrWhiteSpace(stateDir))
        {
            args.Add("--state-dir");
            args.Add(stateDir.Trim());
        }

        if (!string.IsNullOrWhiteSpace(bundleSourceDir))
        {
            args.Add("--bundle-source");
            args.Add(bundleSourceDir.Trim());
        }

        return args;
    }

    internal static string BuildLaunchSignature(OfloConfig cfg, int port, string? token, string stateDir, string? bundleSourceDir)
    {
        var role = Domain.ControlPlaneRoleExtensions.FromOfloConfig(cfg);
        var cluster = cfg.Cluster ?? ClusterConfigDto.Default;
        string joinIp = role == Domain.ConnectivityRole.ClusterWorker && cfg.LanHost != null ? (cfg.LanHost.Ip ?? "").Trim() : "";
        string tokTag = string.IsNullOrWhiteSpace(token) ? "" : token.Trim().GetHashCode(StringComparison.Ordinal).ToString("x");
        string transport = cluster.TransportMode.ToString();
        string nic = (cluster.PreferredNicName ?? "").Trim();
        // NOTE: ContributeHostHardware is intentionally omitted so toggling it applies live via
        // POST /oflo/cluster/config without causing a stale daemon restart.
        return $"{Domain.ControlPlaneRoleExtensions.ToWireName(role)}|{port}|{joinIp}|{transport}|{nic}|{tokTag}|{stateDir}|{bundleSourceDir ?? ""}";
    }

    /// <summary>
    /// Ensures the authoritative Rust control daemon (<c>oflo-mcp.exe daemon :11438</c>) is running
    /// in ALL local roles (Standalone, LanHost, ClusterServer, ClusterWorker).
    /// </summary>
    public async Task<(bool Ok, string Message)> EnsureDaemonForRoleAsync(OfloConfig? cfg = null, CancellationToken ct = default)
    {
        if (_disposed) return (false, "ClusterDaemonService disposed.");
        cfg ??= _configStore.Load();
        var role = Domain.ControlPlaneRoleExtensions.FromOfloConfig(cfg);
        if (!Domain.ControlPlaneRoleExtensions.RunsLocalControlDaemon(role))
        {
            Stop();
            return (true, $"Local control daemon not required for {role}.");
        }

        if (role is Domain.ConnectivityRole.ClusterServer or Domain.ConnectivityRole.ClusterWorker)
            return await EnsureClusterActiveAsync(cfg, ct).ConfigureAwait(false);

        return await EnsureStartedAsync(cfg, ct).ConfigureAwait(false);
    }

    public async Task<(bool Ok, string Message)> EnsureStartedAsync(OfloConfig? cfg = null, CancellationToken ct = default)
    {
        if (_disposed) return (false, "ClusterDaemonService disposed.");

        CancellationTokenSource? linkedCts = null;
        try
        {
            linkedCts = CancellationTokenSource.CreateLinkedTokenSource(ct, _disposeCts.Token);
        }
        catch (ObjectDisposedException)
        {
            return (false, "ClusterDaemonService disposed.");
        }

        using (linkedCts)
        {
            CancellationToken effectiveCt = linkedCts.Token;
            bool gateAcquired = false;
            try
            {
                await _startGate.WaitAsync(effectiveCt);
                gateAcquired = true;
            }
            catch (OperationCanceledException)
            {
                return (false, _disposed ? "ClusterDaemonService disposed." : "Cluster daemon start canceled.");
            }
            catch (ObjectDisposedException)
            {
                return (false, "ClusterDaemonService disposed.");
            }

            try
            {
                if (_disposed) return (false, "ClusterDaemonService disposed.");

                cfg ??= _configStore.Load();
                var cluster = cfg.Cluster ?? ClusterConfigDto.Default;
                bool isServer = cluster.EffectiveIsServer();
                DaemonPort = cluster.CoordinatorPort is >= 1024 and <= 65535
                    ? cluster.CoordinatorPort
                    : DefaultDaemonPort;
                string stateDir = ResolveClusterStateDir();
                string? bundleSource = ResolveBundleSourceDir(cfg);
                string? daemonToken = ResolveDaemonToken(cfg, isServer);
                string desiredSig = BuildLaunchSignature(cfg, DaemonPort, daemonToken, stateDir, bundleSource);

                bool signatureChanged = false;
                lock (_procLock)
                {
                    if (!string.IsNullOrEmpty(_activeLaunchSignature)
                        && !string.Equals(_activeLaunchSignature, desiredSig, StringComparison.OrdinalIgnoreCase))
                    {
                        signatureChanged = true;
                    }
                }
                if (signatureChanged)
                {
                    ResetCrashCircuitBreaker();
                    Stop();
                }

                bool hasOwnedProcess;
                lock (_procLock)
                {
                    hasOwnedProcess = _daemonProcess != null && !_daemonProcess.HasExited;
                }
                if (!hasOwnedProcess)
                {
                    // On cold boot, recycle any orphaned pre-update oflo-mcp/oflo-node listener holding DaemonPort
                    // so we never adopt a stale binary or mismatched flags from an older Oflo version.
                    TryStopOrphanedSidecarOnPort(DaemonPort);
                }

                if (!signatureChanged && await ProbeHealthAsync(effectiveCt))
                {
                    lock (_procLock)
                    {
                        if (string.IsNullOrEmpty(_activeLaunchSignature))
                            _activeLaunchSignature = desiredSig;
                        _daemonReady = true;
                    }
                    LastError = "";
                    return (true, $"oflo-mcp cluster-daemon already listening on 127.0.0.1:{DaemonPort}.");
                }

                string? mcpExe = ResolveRustMcpExe();
                if (string.IsNullOrWhiteSpace(mcpExe) || !File.Exists(mcpExe))
                {
                    LastError = "oflo-mcp not found; build or stage Rust binaries first.";
                    return (false, LastError);
                }

                lock (_procLock)
                {
                    if (_daemonProcess != null)
                    {
                        try
                        {
                            if (!_daemonProcess.HasExited
                                && _daemonReady
                                && string.Equals(_activeLaunchSignature, desiredSig, StringComparison.OrdinalIgnoreCase))
                            {
                                return (true, $"Cluster daemon PID {_daemonProcess.Id} running on :{DaemonPort}.");
                            }
                        }
                        catch { }
                        try { if (!_daemonProcess.HasExited) _daemonProcess.Kill(entireProcessTree: true); } catch { }
                        try { _daemonProcess.Dispose(); } catch { }
                        _daemonProcess = null;
                        _daemonReady = false;
                        _activeLaunchSignature = "";
                    }

                    var psi = new ProcessStartInfo
                    {
                        FileName = mcpExe,
                        UseShellExecute = false,
                        CreateNoWindow = true,
                        WindowStyle = ProcessWindowStyle.Hidden,
                        RedirectStandardOutput = false,
                        RedirectStandardError = false,
                        WorkingDirectory = Path.GetDirectoryName(mcpExe) ?? Environment.CurrentDirectory
                    };

                    try { Directory.CreateDirectory(stateDir); } catch { }
                    foreach (string arg in BuildDaemonArguments(cfg, DaemonPort, daemonToken, stateDir, bundleSource))
                    {
                        psi.ArgumentList.Add(arg);
                    }

                    try
                    {
                        _intentionalStop = false;
                        _daemonReady = false;
                        _daemonProcess = Process.Start(psi);
                        if (_daemonProcess == null)
                        {
                            LastError = "Failed to spawn oflo-mcp daemon.";
                            return (false, LastError);
                        }
                        var watchedProc = _daemonProcess;
                        try
                        {
                            watchedProc.EnableRaisingEvents = true;
                            watchedProc.Exited += (_, _) => OnDaemonProcessExitedUnexpectedly(watchedProc);
                        }
                        catch { }
                        _activeLaunchSignature = desiredSig;
                    }
                    catch (Exception ex)
                    {
                        LastError = $"Failed to spawn cluster daemon: {ex.Message}";
                        return (false, LastError);
                    }
                }

                try
                {
                    var deadlineUtc = DateTime.UtcNow.AddSeconds(15);
                    int pollDelayMs = 35;
                    while (DateTime.UtcNow < deadlineUtc && !effectiveCt.IsCancellationRequested)
                    {
                        await Task.Delay(pollDelayMs, effectiveCt);
                        if (await ProbeHealthAsync(effectiveCt))
                        {
                            _daemonReady = true;
                            ResetCrashCircuitBreaker();
                            LastError = "";
                            return (true, $"Started oflo-mcp cluster-daemon on 127.0.0.1:{DaemonPort}.");
                        }
                        if (!IsProcessAlive)
                            break;
                        pollDelayMs = Math.Min(120, pollDelayMs + 15);
                    }
                }
                catch (OperationCanceledException)
                {
                    KillAndDisposeOwnedProcess();
                    LastError = _disposed
                        ? "ClusterDaemonService disposed during startup."
                        : $"Cluster daemon startup canceled on 127.0.0.1:{DaemonPort}.";
                    return (false, LastError);
                }

                KillAndDisposeOwnedProcess();
                LastError = $"Cluster daemon did not become ready on 127.0.0.1:{DaemonPort}.";
                return (false, LastError);
            }
            finally
            {
                if (gateAcquired)
                {
                    try { _startGate.Release(); } catch (ObjectDisposedException) { }
                }
            }
        }
    }

    /// <summary>
    /// Immediately pushes local cluster settings (<c>contributeHostHardware</c>, <c>modelCacheCapGb</c>,
    /// <c>leaseTtlSec</c>, <c>transportMode</c>, <c>coordinatorIp</c>) to the local Rust daemon
    /// (<c>POST http://127.0.0.1:11438/oflo/cluster/config</c>).
    /// Never silently swallows failures: populates <see cref="LastError"/> on any non-2xx or network error.
    /// </summary>
    public async Task<(bool Ok, string Message)> PushLocalConfigAsync(
        OfloConfig? cfg = null,
        CancellationToken ct = default,
        IReadOnlyList<string>? extraCoordinatorIps = null)
    {
        if (_disposed) return (false, "ClusterDaemonService disposed.");
        cfg ??= _configStore.Load();
        var cluster = cfg.Cluster ?? ClusterConfigDto.Default;
        DaemonPort = cluster.CoordinatorPort is >= 1024 and <= 65535
            ? cluster.CoordinatorPort
            : DefaultDaemonPort;

        var payload = BuildLocalConfigPushDto(cfg, extraCoordinatorIps);
        string json = JsonSerializer.Serialize(payload);
        // Local POST /oflo/cluster/config authenticates against the local node's host_auth_token
        // without clobbering or substituting the coordinator's paired_host_token.
        string? token = ResolveLocalControlToken();

        try
        {
            using var req = new HttpRequestMessage(HttpMethod.Post, $"{BaseUrl}/oflo/cluster/config")
            {
                Content = new StringContent(json, Encoding.UTF8, "application/json")
            };
            if (!string.IsNullOrWhiteSpace(token))
                req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);

            using var resp = await _http.SendAsync(req, ct).ConfigureAwait(false);
            if (resp.IsSuccessStatusCode)
            {
                // When running as a Cluster Host PC, also forward cluster-wide inference policy
                // (forcePipelinePool, draftModelTag, draftModelPath) across ALL candidate Server PC IPs
                // so toggling Settings -> CLUSTER succeeds seamlessly over Ethernet, LAN, or Wi-Fi failover.
                if (OfloConfigStore.IsClusterConsumerHost(cfg))
                {
                    var (allowLl, _, _) = LanDiscoveryService.ResolveLinkPolicy(cfg);
                    var remoteTargets = new List<string>();
                    void AddRemote(string? raw)
                    {
                        string t = (raw ?? "").Trim();
                        if (!string.IsNullOrEmpty(t)
                            && Domain.LanAddressPolicy.TryValidateClusterLanIp(t, allowEthernetDirectLinkLocal: allowLl, out string norm, out _)
                            && !Domain.LanAddressPolicy.IsLocalSelfIp(norm)
                            && !remoteTargets.Exists(x => string.Equals(x, norm, StringComparison.OrdinalIgnoreCase)))
                        {
                            remoteTargets.Add(norm);
                        }
                    }
                    if (extraCoordinatorIps != null)
                    {
                        foreach (var ip in extraCoordinatorIps) AddRemote(ip);
                    }
                    AddRemote(cfg.LanHost?.Ip);
                    if (cluster.ManualPeerIps != null)
                    {
                        foreach (var ip in cluster.ManualPeerIps) AddRemote(ip);
                    }

                    string? pairedToken = _configStore.LoadSecrets().PairedHostToken;
                    if (remoteTargets.Count > 0 && !string.IsNullOrWhiteSpace(pairedToken))
                    {
                        string remotePayload = JsonSerializer.Serialize(new
                        {
                            forcePipelinePool = payload.ForcePipelinePool,
                            draftModelTag = payload.DraftModelTag,
                            draftModelPath = payload.DraftModelPath
                        });
                        foreach (var remoteIp in remoteTargets)
                        {
                            try
                            {
                                using var remoteCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                                remoteCts.CancelAfter(TimeSpan.FromMilliseconds(2500));
                                using var remoteReq = new HttpRequestMessage(HttpMethod.Post, $"http://{remoteIp}:{DaemonPort}/oflo/cluster/config")
                                {
                                    Content = new StringContent(remotePayload, Encoding.UTF8, "application/json")
                                };
                                remoteReq.Headers.Authorization = new AuthenticationHeaderValue("Bearer", pairedToken.Trim());
                                using var remoteResp = await _http.SendAsync(remoteReq, remoteCts.Token).ConfigureAwait(false);
                                if (remoteResp.IsSuccessStatusCode)
                                    break;
                            }
                            catch { }
                        }
                    }
                }

                ResetCrashCircuitBreaker();
                LastError = "";
                return (true, $"Pushed cluster config to {BaseUrl}/oflo/cluster/config.");
            }
            string detail = "";
            try { detail = (await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false)).Trim(); } catch { }
            LastError = string.IsNullOrWhiteSpace(detail)
                ? $"Push cluster config failed: HTTP {(int)resp.StatusCode} ({resp.ReasonPhrase})."
                : $"Push cluster config failed: HTTP {(int)resp.StatusCode} — {detail}";
            return (false, LastError);
        }
        catch (Exception ex)
        {
            LastError = $"Push cluster config failed ({BaseUrl}): {ex.Message}";
            return (false, LastError);
        }
    }

    /// <summary>
    /// Immediately notifies the local Rust <c>:11438</c> daemon that OS network adapters or routes
    /// changed (<c>POST /oflo/cluster/network/refresh</c>) so multi-bind listeners rebind hot-plugged
    /// Ethernet/Wi-Fi NICs and <c>WorkerAgent</c> re-ranks routes in under 100ms.
    /// </summary>
    public async Task<bool> NotifyNetworkRefreshAsync(CancellationToken ct = default)
    {
        if (_disposed) return false;
        try
        {
            using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(ct, _disposeCts.Token);
            timeoutCts.CancelAfter(TimeSpan.FromSeconds(2));
            string? token = ResolveLocalControlToken();
            using var req = new HttpRequestMessage(HttpMethod.Post, $"{BaseUrl}/oflo/cluster/network/refresh")
            {
                Content = new StringContent("{}", Encoding.UTF8, "application/json")
            };
            if (!string.IsNullOrWhiteSpace(token))
                req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
            using var resp = await _http.SendAsync(req, timeoutCts.Token).ConfigureAwait(false);
            return resp.IsSuccessStatusCode;
        }
        catch
        {
            return false;
        }
    }

    public static ClusterLocalConfigPushDto BuildLocalConfigPushDto(
        OfloConfig cfg,
        IReadOnlyList<string>? extraCoordinatorIps = null)
    {
        var cluster = cfg.Cluster ?? ClusterConfigDto.Default;
        var (allowLl, _, wifiOnly) = LanDiscoveryService.ResolveLinkPolicy(cfg);
        string? coordIp = null;
        List<string>? coordIps = null;
        if (!cluster.EffectiveIsServer())
        {
            var ips = new List<string>();
            void AddIp(string? raw)
            {
                string t = (raw ?? "").Trim();
                if (!string.IsNullOrEmpty(t)
                    && Domain.LanAddressPolicy.TryValidateClusterLanIp(t, allowEthernetDirectLinkLocal: allowLl, out string norm, out _)
                    && !Domain.LanAddressPolicy.IsLocalSelfIp(norm)
                    && !ips.Exists(x => string.Equals(x, norm, StringComparison.OrdinalIgnoreCase)))
                {
                    ips.Add(norm);
                }
            }
            if (extraCoordinatorIps != null)
            {
                foreach (var ip in extraCoordinatorIps) AddIp(ip);
            }
            AddIp(cfg.LanHost?.Ip);
            if (cluster.ManualPeerIps != null)
            {
                foreach (var ip in cluster.ManualPeerIps) AddIp(ip);
            }
            if (ips.Count > 0)
            {
                coordIp = ips[0];
                coordIps = ips;
            }
        }
        int effectiveLeaseTtlSec = wifiOnly
            ? ClusterConfigDto.ResolveLeaseTtlForLink("lanWifi", cluster.LeaseTtlSec)
            : ClusterConfigDto.ClampLeaseTtlSec(cluster.LeaseTtlSec);
        return new ClusterLocalConfigPushDto
        {
            ContributeHostHardware = cluster.EffectiveIsServer() || cluster.ContributeHostHardware,
            ForcePipelinePool = cluster.ForcePipelinePool,
            DraftModelTag = string.IsNullOrWhiteSpace(cluster.DraftModelTag) ? null : cluster.DraftModelTag.Trim(),
            DraftModelPath = string.IsNullOrWhiteSpace(cluster.DraftModelPath) ? null : cluster.DraftModelPath.Trim(),
            ModelCacheCapGb = cluster.ModelCacheCapGb,
            LeaseTtlSec = effectiveLeaseTtlSec,
            TransportMode = cluster.TransportMode,
            CoordinatorIp = coordIp,
            CoordinatorIps = coordIps
        };
    }

    public async Task<(ClusterStatusSnapshot? Status, string Error)> GetLocalStatusAsync(CancellationToken ct = default)
    {
        if (_disposed) return (null, "ClusterDaemonService disposed.");
        var cfg = _configStore.Load();
        var cluster = cfg.Cluster ?? ClusterConfigDto.Default;
        DaemonPort = cluster.CoordinatorPort is >= 1024 and <= 65535
            ? cluster.CoordinatorPort
            : DefaultDaemonPort;
        string? token = ResolveLocalControlToken();
        try
        {
            using var req = new HttpRequestMessage(HttpMethod.Get, $"{BaseUrl}/oflo/cluster/status");
            if (!string.IsNullOrWhiteSpace(token))
                req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
            using var resp = await _http.SendAsync(req, ct).ConfigureAwait(false);
            string body = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode)
            {
                LastError = $"Cluster daemon status HTTP {(int)resp.StatusCode}: {body}";
                return (null, LastError);
            }
            var parsed = JsonSerializer.Deserialize<ClusterStatusSnapshot>(body, new JsonSerializerOptions
            {
                PropertyNameCaseInsensitive = true
            });
            if (parsed == null)
            {
                LastError = "Cluster daemon returned empty status JSON.";
                return (null, LastError);
            }
            if (parsed.ClusterErrors is { Count: > 0 })
                LastError = string.Join(" | ", parsed.ClusterErrors);
            else
                LastError = "";
            return (parsed, LastError);
        }
        catch (Exception ex)
        {
            LastError = $"Cluster daemon unreachable ({BaseUrl}): {ex.Message}";
            return (null, LastError);
        }
    }

    /// <summary>
    /// Ensures the cluster daemon is running AND automatically activates cluster pooling
    /// (<c>POST /oflo/cluster/start</c>) whenever Cluster mode is enabled so users never need
    /// a manual Start Cluster click.
    /// </summary>
    public async Task<(bool Ok, string Message)> EnsureClusterActiveAsync(OfloConfig? cfg = null, CancellationToken ct = default)
    {
        if (_disposed) return (false, "ClusterDaemonService disposed.");
        CancellationTokenSource? linkedCts = null;
        try
        {
            linkedCts = CancellationTokenSource.CreateLinkedTokenSource(ct, _disposeCts.Token);
        }
        catch (ObjectDisposedException)
        {
            return (false, "ClusterDaemonService disposed.");
        }

        using (linkedCts)
        {
            CancellationToken effectiveCt = linkedCts.Token;
            bool gateAcquired = false;
            try
            {
                await _activateGate.WaitAsync(effectiveCt);
                gateAcquired = true;
            }
            catch (OperationCanceledException)
            {
                return (false, _disposed ? "ClusterDaemonService disposed." : "Cluster activation canceled.");
            }
            catch (ObjectDisposedException)
            {
                return (false, "ClusterDaemonService disposed.");
            }

            try
            {
                if (_disposed) return (false, "ClusterDaemonService disposed.");
                cfg ??= _configStore.Load();
                if (cfg.Role != OfloRole.Cluster && cfg.Cluster?.Enabled != true)
                    return (false, "Cluster mode is not active.");

                var (started, startMsg) = await EnsureStartedAsync(cfg, effectiveCt);
                if (!started) return (false, startMsg);

                await PushLocalConfigAsync(cfg, effectiveCt).ConfigureAwait(false);

                if (OfloConfigStore.IsClusterConsumerHost(cfg) && cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip))
                    return (true, $"Cluster Host daemon active (paired to {cfg.LanHost.Ip}).");

                string? token = ResolveLocalControlToken();
                try
                {
                    using var statusReq = new HttpRequestMessage(HttpMethod.Get, $"{BaseUrl}/oflo/cluster/status");
                    if (!string.IsNullOrWhiteSpace(token))
                        statusReq.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
                    using var statusResp = await _http.SendAsync(statusReq, effectiveCt);
                    if (statusResp.IsSuccessStatusCode)
                    {
                        string statusBody = await statusResp.Content.ReadAsStringAsync(effectiveCt);
                        using var doc = JsonDocument.Parse(statusBody);
                        if (doc.RootElement.TryGetProperty("active", out var actEl) && actEl.ValueKind == JsonValueKind.True)
                        {
                            LastError = "";
                            return (true, $"Cluster pool already active on 127.0.0.1:{DaemonPort}.");
                        }
                    }
                }
                catch { }

                try
                {
                    using var activateReq = new HttpRequestMessage(HttpMethod.Post, $"{BaseUrl}/oflo/cluster/start")
                    {
                        Content = new StringContent("{}", Encoding.UTF8, "application/json")
                    };
                    if (!string.IsNullOrWhiteSpace(token))
                        activateReq.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
                    using var activateResp = await _http.SendAsync(activateReq, effectiveCt);
                    if (activateResp.IsSuccessStatusCode)
                    {
                        LastError = "";
                        return (true, $"Cluster pool auto-activated on 127.0.0.1:{DaemonPort}.");
                    }
                    if ((int)activateResp.StatusCode == 409)
                    {
                        return (true, "Cluster paused while LoRA training holds the GPU.");
                    }
                    LastError = $"Cluster auto-activate returned HTTP {(int)activateResp.StatusCode}.";
                    return (false, LastError);
                }
                catch (Exception ex)
                {
                    LastError = $"Cluster auto-activate failed: {ex.Message}";
                    return (false, LastError);
                }
            }
            finally
            {
                if (gateAcquired)
                {
                    try { _activateGate.Release(); } catch (ObjectDisposedException) { }
                }
            }
        }
    }

    /// <summary>
    /// Best-effort notification to the local Rust <c>:11438</c> coordinator that the active
    /// training session has stopped (<c>POST /oflo/cluster/train/session/end</c>, 2s timeout)
    /// so remote workers immediately exit training mode.
    /// </summary>
    public async Task<bool> NotifyTrainingSessionEndedAsync(CancellationToken ct = default)
    {
        if (_disposed) return false;
        try
        {
            var cfg = _configStore.Load();
            var cluster = cfg.Cluster ?? ClusterConfigDto.Default;
            DaemonPort = cluster.CoordinatorPort is >= 1024 and <= 65535
                ? cluster.CoordinatorPort
                : DefaultDaemonPort;
            string? token = ResolveLocalControlToken();

            using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            timeoutCts.CancelAfter(TimeSpan.FromSeconds(2));
            using var req = new HttpRequestMessage(HttpMethod.Post, $"{BaseUrl}/oflo/cluster/train/session/end")
            {
                Content = new StringContent("{}", Encoding.UTF8, "application/json")
            };
            if (!string.IsNullOrWhiteSpace(token))
                req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
            using var resp = await _http.SendAsync(req, timeoutCts.Token).ConfigureAwait(false);
            return resp.IsSuccessStatusCode;
        }
        catch
        {
            return false;
        }
    }

    private const int AF_INET = 2;
    private const int AF_INET6 = 23;
    private const int TCP_TABLE_OWNER_PID_LISTENER = 3;
    private const uint ERROR_INSUFFICIENT_BUFFER = 122;

    [DllImport("iphlpapi.dll", SetLastError = true)]
    private static extern uint GetExtendedTcpTable(
        IntPtr pTcpTable,
        ref int dwOutBufLen,
        [MarshalAs(UnmanagedType.Bool)] bool sort,
        int ipVersion,
        int tblClass,
        uint reserved);

    private static void CollectTcpListenerPids(int ipVersion, int rowSize, int localPortOffset, int owningPidOffset, int targetPort, HashSet<int> pids)
    {
        int bufSize = 0;
        uint ret = GetExtendedTcpTable(IntPtr.Zero, ref bufSize, false, ipVersion, TCP_TABLE_OWNER_PID_LISTENER, 0);
        if (ret != ERROR_INSUFFICIENT_BUFFER || bufSize < 4)
            return;

        for (int attempt = 0; attempt < 3; attempt++)
        {
            IntPtr buffer = Marshal.AllocHGlobal(bufSize);
            try
            {
                ret = GetExtendedTcpTable(buffer, ref bufSize, false, ipVersion, TCP_TABLE_OWNER_PID_LISTENER, 0);
                if (ret == ERROR_INSUFFICIENT_BUFFER)
                    continue;
                if (ret != 0)
                    return;

                int count = Marshal.ReadInt32(buffer, 0);
                if (count <= 0 || 4L + (long)count * rowSize > bufSize)
                    return;

                for (int i = 0; i < count; i++)
                {
                    int rowOffset = 4 + i * rowSize;
                    uint rawPort = (uint)Marshal.ReadInt32(buffer, rowOffset + localPortOffset);
                    int localPort = (int)(((rawPort & 0xFF) << 8) | ((rawPort >> 8) & 0xFF));
                    if (localPort != targetPort)
                        continue;

                    int pid = Marshal.ReadInt32(buffer, rowOffset + owningPidOffset);
                    if (pid > 0 && pid != Environment.ProcessId)
                        pids.Add(pid);
                }
                return;
            }
            finally
            {
                Marshal.FreeHGlobal(buffer);
            }
        }
    }

    private static void TryStopOrphanedSidecarOnPort(int port)
    {
        try
        {
            var listenerPids = new HashSet<int>();
            if (OfloNativeBinaries.IsWindowsPlatform)
            {
                // In-process iphlpapi.dll lookup (<1 ms, zero child processes): resolve the exact PID listening on `port`.
                // MIB_TCPROW_OWNER_PID: 24 bytes (dwLocalPort @ +8, dwOwningPid @ +20)
                CollectTcpListenerPids(AF_INET, rowSize: 24, localPortOffset: 8, owningPidOffset: 20, targetPort: port, listenerPids);
                // MIB_TCP6ROW_OWNER_PID: 56 bytes (dwLocalPort @ +20, dwOwningPid @ +52)
                CollectTcpListenerPids(AF_INET6, rowSize: 56, localPortOffset: 20, owningPidOffset: 52, targetPort: port, listenerPids);
            }
            else
            {
                CollectUnixListenerPids(port, listenerPids);
            }

            foreach (int pid in listenerPids)
            {
                try
                {
                    using var proc = Process.GetProcessById(pid);
                    string procName = proc.ProcessName;
                    if (!procName.Equals("oflo-mcp", StringComparison.OrdinalIgnoreCase)
                        && !procName.Equals("oflo-node", StringComparison.OrdinalIgnoreCase))
                    {
                        continue;
                    }
                    if (!proc.HasExited)
                    {
                        proc.Kill(entireProcessTree: true);
                        try { proc.WaitForExit(3000); } catch { }
                    }
                }
                catch { }
            }
        }
        catch { }
    }

    private static void CollectUnixListenerPids(int port, HashSet<int> pids)
    {
        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = "lsof",
                Arguments = $"-nP -iTCP:{port} -sTCP:LISTEN",
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true
            };
            using var proc = Process.Start(psi);
            if (proc == null) return;
            string output = proc.StandardOutput.ReadToEnd();
            if (!proc.WaitForExit(1500))
            {
                try { proc.Kill(); } catch { }
                return;
            }
            using var reader = new StringReader(output);
            string? line;
            bool header = true;
            while ((line = reader.ReadLine()) != null)
            {
                if (header)
                {
                    header = false;
                    continue;
                }
                string[] parts = line.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
                if (parts.Length < 2) continue;
                if (!int.TryParse(parts[1], out int pid) || pid <= 0 || pid == Environment.ProcessId)
                    continue;
                pids.Add(pid);
            }
        }
        catch { }
    }

    private void OnDaemonProcessExitedUnexpectedly(Process exitedProc)
    {
        if (_disposed || _intentionalStop) return;
        lock (_procLock)
        {
            if (!ReferenceEquals(_daemonProcess, exitedProc)) return;
            _daemonReady = false;
        }
        if (Interlocked.CompareExchange(ref _crashRestartInFlight, 1, 0) != 0) return;

        DateTime nowUtc = DateTime.UtcNow;
        long openUntilTicks = Interlocked.Read(ref _circuitOpenUntilUtcTicks);
        if (openUntilTicks > nowUtc.Ticks)
        {
            TimeSpan remaining = new DateTime(openUntilTicks, DateTimeKind.Utc) - nowUtc;
            LastError = $"Cluster daemon auto-restart circuit breaker open ({(int)Math.Ceiling(remaining.TotalSeconds)}s remaining).";
            Interlocked.Exchange(ref _crashRestartInFlight, 0);
            return;
        }
        if (openUntilTicks != 0)
        {
            Interlocked.Exchange(ref _circuitOpenUntilUtcTicks, 0);
            Interlocked.Exchange(ref _crashRestartStreak, 0);
        }

        int streak = Interlocked.Increment(ref _crashRestartStreak);
        if (streak > MaxConsecutiveCrashRestarts)
        {
            DateTime openUntil = nowUtc + CircuitBreakerCooldown;
            Interlocked.Exchange(ref _circuitOpenUntilUtcTicks, openUntil.Ticks);
            LastError = $"Cluster daemon crashed {MaxConsecutiveCrashRestarts} times consecutively; circuit breaker open for 5 minutes until {openUntil:HH:mm:ss} UTC.";
            Interlocked.Exchange(ref _crashRestartInFlight, 0);
            return;
        }

        // Exponential jittered backoff: 1s -> 2s -> 4s -> 8s -> 16s (+0..20% jitter).
        int baseDelayMs = 1000 << (streak - 1);
        int jitterMs = Random.Shared.Next(0, Math.Max(1, baseDelayMs / 5));
        int delayMs = baseDelayMs + jitterMs;

        LastError = $"Cluster daemon exited unexpectedly; auto-restarting in {delayMs}ms (attempt {streak}/{MaxConsecutiveCrashRestarts}).";
        CancellationToken disposeToken;
        try
        {
            disposeToken = _disposeCts.Token;
        }
        catch (ObjectDisposedException)
        {
            Interlocked.Exchange(ref _crashRestartInFlight, 0);
            return;
        }

        _ = Task.Run(async () =>
        {
            try
            {
                await Task.Delay(delayMs, disposeToken).ConfigureAwait(false);
                if (_disposed || _intentionalStop) return;
                await EnsureClusterActiveAsync(_configStore.Load(), disposeToken).ConfigureAwait(false);
            }
            catch (OperationCanceledException) { }
            catch (ObjectDisposedException) { }
            catch (Exception ex)
            {
                LastError = $"Cluster daemon auto-restart failed: {ex.Message}";
                Trace.WriteLine($"[ClusterDaemonService] Auto-restart task error: {ex}");
            }
            finally
            {
                Interlocked.Exchange(ref _crashRestartInFlight, 0);
            }
        });
    }

    private void KillAndDisposeOwnedProcess()
    {
        Process? proc;
        lock (_procLock)
        {
            proc = _daemonProcess;
            _daemonProcess = null;
            _activeLaunchSignature = "";
            _daemonReady = false;
        }
        if (proc == null) return;
        try
        {
            if (!proc.HasExited)
                proc.Kill(entireProcessTree: true);
        }
        catch { }
        try { proc.Dispose(); } catch { }
    }

    public void Stop()
    {
        _intentionalStop = true;
        KillAndDisposeOwnedProcess();
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposedFlag, 1) != 0) return;
        try { _disposeCts.Cancel(); } catch { }
        Stop();
        try { _activateGate.Dispose(); } catch { }
        try { _startGate.Dispose(); } catch { }
        try { _http.Dispose(); } catch { }
        try { _disposeCts.Dispose(); } catch { }
    }
}
