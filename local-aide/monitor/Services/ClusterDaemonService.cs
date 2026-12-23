using System;
using System.Diagnostics;
using System.IO;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

/// <summary>
/// Thin lifecycle wrapper managing the Rust <c>oflo-mcp.exe cluster-daemon</c>
/// (or <c>oflo-mcp.exe worker</c>) sidecar on <c>127.0.0.1:11438</c>.
/// Zero cluster orchestration logic is duplicated in C#.
/// </summary>
public sealed class ClusterDaemonService : IDisposable
{
    public const int DefaultDaemonPort = ClusterConfigDto.DefaultCoordinatorPort;

    private readonly OfloConfigStore _configStore;
    private readonly HttpClient _http;
    private readonly object _procLock = new();
    private readonly SemaphoreSlim _activateGate = new(1, 1);
    private Process? _daemonProcess;
    private string _activeLaunchSignature = "";
    private bool _disposed;

    public Func<string?>? RustMcpExeResolverOverride { get; set; }
    public int DaemonPort { get; private set; } = DefaultDaemonPort;
    public string BaseUrl => $"http://127.0.0.1:{DaemonPort}";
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
        _http = new HttpClient { Timeout = TimeSpan.FromSeconds(2) };
    }

    public string? ResolveRustMcpExe()
    {
        if (RustMcpExeResolverOverride != null)
            return RustMcpExeResolverOverride();
        return EngineOrchestratorService.ResolveRustMcpExe(_configStore);
    }

    public async Task<bool> ProbeHealthAsync(CancellationToken ct = default)
    {
        try
        {
            using var resp = await _http.GetAsync($"{BaseUrl}/oflo/cluster/status", ct);
            return resp.IsSuccessStatusCode || (int)resp.StatusCode == 401;
        }
        catch
        {
            return false;
        }
    }

    private static string BuildLaunchSignature(OfloConfig cfg, int port)
    {
        var cluster = cfg.Cluster ?? ClusterConfigDto.Default;
        bool isServer = cluster.EffectiveIsServer();
        string joinIp = !isServer && cfg.LanHost != null ? (cfg.LanHost.Ip ?? "").Trim() : "";
        return $"{(isServer ? "server" : "host")}|{port}|{joinIp}";
    }

    public async Task<(bool Ok, string Message)> EnsureStartedAsync(OfloConfig? cfg = null, CancellationToken ct = default)
    {
        if (_disposed) return (false, "ClusterDaemonService disposed.");

        cfg ??= _configStore.Load();
        var cluster = cfg.Cluster ?? ClusterConfigDto.Default;
        bool isServer = cluster.EffectiveIsServer();
        DaemonPort = cluster.CoordinatorPort is >= 1024 and <= 65535
            ? cluster.CoordinatorPort
            : DefaultDaemonPort;
        string desiredSig = BuildLaunchSignature(cfg, DaemonPort);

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
            Stop();
        }

        if (!signatureChanged && await ProbeHealthAsync(ct))
        {
            lock (_procLock)
            {
                if (string.IsNullOrEmpty(_activeLaunchSignature))
                    _activeLaunchSignature = desiredSig;
            }
            LastError = "";
            return (true, $"oflo-mcp cluster-daemon already listening on 127.0.0.1:{DaemonPort}.");
        }

        string? mcpExe = ResolveRustMcpExe();
        if (string.IsNullOrWhiteSpace(mcpExe) || !File.Exists(mcpExe))
        {
            LastError = "oflo-mcp.exe not found; build or stage Rust binaries first.";
            return (false, LastError);
        }

        lock (_procLock)
        {
            if (_daemonProcess != null)
            {
                try
                {
                    if (!_daemonProcess.HasExited && string.Equals(_activeLaunchSignature, desiredSig, StringComparison.OrdinalIgnoreCase))
                        return (true, $"Cluster daemon PID {_daemonProcess.Id} starting on :{DaemonPort}.");
                }
                catch { }
                try { if (!_daemonProcess.HasExited) _daemonProcess.Kill(entireProcessTree: true); } catch { }
                try { _daemonProcess.Dispose(); } catch { }
                _daemonProcess = null;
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

            if (isServer)
            {
                psi.ArgumentList.Add("cluster-daemon");
                psi.ArgumentList.Add("--port");
                psi.ArgumentList.Add(DaemonPort.ToString());
            }
            else
            {
                psi.ArgumentList.Add("worker");
                psi.ArgumentList.Add("--port");
                psi.ArgumentList.Add(DaemonPort.ToString());
                if (cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip))
                {
                    psi.ArgumentList.Add("--join");
                    psi.ArgumentList.Add(cfg.LanHost.Ip);
                }
            }

            try
            {
                _daemonProcess = Process.Start(psi);
                if (_daemonProcess == null)
                {
                    LastError = "Failed to spawn oflo-mcp.exe cluster-daemon.";
                    return (false, LastError);
                }
                _activeLaunchSignature = desiredSig;
            }
            catch (Exception ex)
            {
                LastError = $"Failed to spawn cluster daemon: {ex.Message}";
                return (false, LastError);
            }
        }

        for (int i = 0; i < 12 && !ct.IsCancellationRequested; i++)
        {
            await Task.Delay(250, ct);
            if (await ProbeHealthAsync(ct))
            {
                LastError = "";
                return (true, $"Started oflo-mcp cluster-daemon on 127.0.0.1:{DaemonPort}.");
            }
            if (!IsProcessAlive)
                break;
        }

        LastError = $"Cluster daemon did not become ready on 127.0.0.1:{DaemonPort}.";
        return (false, LastError);
    }

    /// <summary>
    /// Ensures the cluster daemon is running AND automatically activates cluster pooling
    /// (<c>POST /oflo/cluster/start</c>) whenever Cluster mode is enabled so users never need
    /// a manual Start Cluster click.
    /// </summary>
    public async Task<(bool Ok, string Message)> EnsureClusterActiveAsync(OfloConfig? cfg = null, CancellationToken ct = default)
    {
        if (_disposed) return (false, "ClusterDaemonService disposed.");
        await _activateGate.WaitAsync(ct);
        try
        {
            cfg ??= _configStore.Load();
            if (cfg.Role != OfloRole.Cluster && cfg.Cluster?.Enabled != true)
                return (false, "Cluster mode is not active.");

            var (started, startMsg) = await EnsureStartedAsync(cfg, ct);
            if (!started) return (false, startMsg);

            if (OfloConfigStore.IsClusterConsumerHost(cfg) && cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip))
                return (true, $"Cluster Host daemon active (paired to {cfg.LanHost.Ip}).");

            string? token = _configStore.EnsureHostAuthToken();
            try
            {
                using var statusReq = new HttpRequestMessage(HttpMethod.Get, $"{BaseUrl}/oflo/cluster/status");
                if (!string.IsNullOrWhiteSpace(token))
                    statusReq.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
                using var statusResp = await _http.SendAsync(statusReq, ct);
                if (statusResp.IsSuccessStatusCode)
                {
                    string statusBody = await statusResp.Content.ReadAsStringAsync(ct);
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
                using var activateResp = await _http.SendAsync(activateReq, ct);
                if (activateResp.IsSuccessStatusCode)
                {
                    LastError = "";
                    return (true, $"Cluster pool auto-activated on 127.0.0.1:{DaemonPort}.");
                }
                if ((int)activateResp.StatusCode == 409)
                {
                    return (true, "Cluster paused while LoRA training holds the GPU.");
                }
                return (false, $"Cluster auto-activate returned HTTP {(int)activateResp.StatusCode}.");
            }
            catch (Exception ex)
            {
                LastError = $"Cluster auto-activate failed: {ex.Message}";
                return (false, LastError);
            }
        }
        finally
        {
            _activateGate.Release();
        }
    }

    public void Stop()
    {
        Process? proc;
        lock (_procLock)
        {
            proc = _daemonProcess;
            _daemonProcess = null;
            _activeLaunchSignature = "";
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

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        Stop();
        _activateGate.Dispose();
        _http.Dispose();
    }
}
