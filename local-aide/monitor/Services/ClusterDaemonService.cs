using System;
using System.Diagnostics;
using System.IO;
using System.Net.Http;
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
    private Process? _daemonProcess;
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

    public async Task<(bool Ok, string Message)> EnsureStartedAsync(OfloConfig? cfg = null, CancellationToken ct = default)
    {
        if (_disposed) return (false, "ClusterDaemonService disposed.");

        cfg ??= _configStore.Load();
        var cluster = cfg.Cluster ?? ClusterConfigDto.Default;
        DaemonPort = cluster.CoordinatorPort is >= 1024 and <= 65535
            ? cluster.CoordinatorPort
            : DefaultDaemonPort;

        if (await ProbeHealthAsync(ct))
        {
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
                    if (!_daemonProcess.HasExited)
                        return (true, $"Cluster daemon PID {_daemonProcess.Id} starting on :{DaemonPort}.");
                }
                catch { }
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

            if (cluster.IsCoordinator)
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

    public void Stop()
    {
        Process? proc;
        lock (_procLock)
        {
            proc = _daemonProcess;
            _daemonProcess = null;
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
        _http.Dispose();
    }
}
