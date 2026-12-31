using System.Diagnostics;
using System.IO;
using System.Net.Http;
using System.Net.Http.Json;
using System.Net.NetworkInformation;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using OfloNode.Models;

namespace OfloNode.Services;

public sealed class NodeSupervisorClient : IDisposable
{
    public const string DefaultBaseUrl = "http://127.0.0.1:11438";
    public const string StatusEndpointPath = "/oflo/node/status";

    private readonly HttpClient _http;
    private readonly bool _ownsHttp;
    private readonly string _baseUrl;
    private ClusterTransportMode _preferredTransport = ClusterTransportMode.Auto;
    private bool _daemonLaunchAttempted;

    public string BaseUrl => _baseUrl;
    public string StatusEndpointUrl => $"{_baseUrl}{StatusEndpointPath}";
    public string LastError { get; private set; } = string.Empty;

    public NodeSupervisorClient(string? baseUrl = null, HttpMessageHandler? handler = null)
    {
        _baseUrl = (string.IsNullOrWhiteSpace(baseUrl) ? DefaultBaseUrl : baseUrl).TrimEnd('/');
        if (handler != null)
        {
            _http = new HttpClient(handler, disposeHandler: false) { Timeout = Timeout.InfiniteTimeSpan };
            _ownsHttp = true;
        }
        else
        {
            var defaultHandler = new SocketsHttpHandler
            {
                UseProxy = false,
                ConnectTimeout = TimeSpan.FromSeconds(2),
                PooledConnectionLifetime = TimeSpan.FromMinutes(2),
                PooledConnectionIdleTimeout = TimeSpan.FromSeconds(90)
            };
            _http = new HttpClient(defaultHandler, disposeHandler: true) { Timeout = Timeout.InfiniteTimeSpan };
            _ownsHttp = true;
        }
    }

    public static string? ResolveNodeDaemonPath(string? baseDirectoryOverride = null)
    {
        string baseDir = string.IsNullOrWhiteSpace(baseDirectoryOverride)
            ? AppContext.BaseDirectory
            : baseDirectoryOverride;

        var candidates = new List<string>
        {
            Path.Combine(baseDir, "oflo-node.exe")
        };

        string? cursor = baseDir;
        for (int depth = 0; depth < 6 && !string.IsNullOrWhiteSpace(cursor); depth++)
        {
            candidates.Add(Path.Combine(cursor, "rust", "bin", "oflo-node.exe"));
            candidates.Add(Path.Combine(cursor, "dist-node", "oflo-node.exe"));
            cursor = Directory.GetParent(cursor)?.FullName;
        }

        string userProfile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        if (!string.IsNullOrWhiteSpace(userProfile))
        {
            candidates.Add(Path.Combine(userProfile, "OfloNode", "oflo-node.exe"));
            candidates.Add(Path.Combine(userProfile, "local-aide", "bin", "oflo-node.exe"));
        }

        foreach (string c in candidates)
        {
            if (File.Exists(c)) return c;
        }
        return null;
    }

    public static string? ResolveServerModeScriptPath(string scriptName = "server-mode.ps1", string? baseDirectoryOverride = null)
    {
        string baseDir = string.IsNullOrWhiteSpace(baseDirectoryOverride)
            ? AppContext.BaseDirectory
            : baseDirectoryOverride;

        var candidates = new List<string>
        {
            Path.Combine(baseDir, "server-mode", scriptName)
        };

        string? cursor = baseDir;
        for (int depth = 0; depth < 6 && !string.IsNullOrWhiteSpace(cursor); depth++)
        {
            candidates.Add(Path.Combine(cursor, "server-mode", scriptName));
            cursor = Directory.GetParent(cursor)?.FullName;
        }

        string userProfile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        if (!string.IsNullOrWhiteSpace(userProfile))
        {
            candidates.Add(Path.Combine(userProfile, "OfloNode", "server-mode", scriptName));
        }

        foreach (string c in candidates)
        {
            if (File.Exists(c)) return c;
        }
        return null;
    }

    public static string? ResolveRpcDaemonPath(string? baseDirectoryOverride = null)
    {
        string baseDir = string.IsNullOrWhiteSpace(baseDirectoryOverride)
            ? AppContext.BaseDirectory
            : baseDirectoryOverride;

        var candidates = new List<string>
        {
            Path.Combine(baseDir, "oflo-rpc.exe")
        };

        string? cursor = baseDir;
        for (int depth = 0; depth < 6 && !string.IsNullOrWhiteSpace(cursor); depth++)
        {
            candidates.Add(Path.Combine(cursor, "rust", "bin", "oflo-rpc.exe"));
            candidates.Add(Path.Combine(cursor, "dist-node", "oflo-rpc.exe"));
            cursor = Directory.GetParent(cursor)?.FullName;
        }

        string userProfile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        if (!string.IsNullOrWhiteSpace(userProfile))
        {
            candidates.Add(Path.Combine(userProfile, "OfloNode", "oflo-rpc.exe"));
            candidates.Add(Path.Combine(userProfile, "local-aide", "bin", "oflo-rpc.exe"));
        }

        foreach (string c in candidates)
        {
            if (File.Exists(c)) return c;
        }
        return null;
    }

    public static bool IsProcessRunning(string processName)
    {
        try
        {
            var procs = Process.GetProcessesByName(processName);
            try
            {
                return procs.Length > 0;
            }
            finally
            {
                foreach (var p in procs)
                {
                    try { p.Dispose(); } catch { }
                }
            }
        }
        catch (Exception ex)
        {
            Trace.WriteLine($"[NodeSupervisorClient] IsProcessRunning({processName}) error: {ex.Message}");
            return false;
        }
    }

    public bool TryEnsureDaemonRunning()
    {
        if (_daemonLaunchAttempted) return false;
        _daemonLaunchAttempted = true;
        return TryStartDaemonProcess().Ok;
    }

    public (bool Ok, string Message) TryStartDaemonProcess()
    {
        try
        {
            if (IsProcessRunning("oflo-node"))
            {
                LastError = string.Empty;
                return (true, "oflo-node.exe already running.");
            }
            string? daemonPath = ResolveNodeDaemonPath();
            if (string.IsNullOrWhiteSpace(daemonPath) || !File.Exists(daemonPath))
            {
                LastError = "oflo-node.exe binary not found.";
                Trace.WriteLine($"[NodeSupervisorClient] {LastError}");
                return (false, LastError);
            }
            var psi = NodeSelfHealSupervisor.CreateNonElevatedStartInfo(
                daemonPath,
                "--headless",
                Path.GetDirectoryName(daemonPath) ?? AppContext.BaseDirectory);
            using var proc = Process.Start(psi);
            if (proc == null)
            {
                LastError = "Process.Start returned null for oflo-node.exe.";
                return (false, LastError);
            }
            LastError = string.Empty;
            return (true, $"Started oflo-node.exe (PID {proc.Id}).");
        }
        catch (Exception ex)
        {
            LastError = $"Failed to launch oflo-node.exe: {ex.Message}";
            Trace.WriteLine($"[NodeSupervisorClient] {LastError}");
            return (false, LastError);
        }
    }

    public (bool Ok, string Message) TryStartRpcProcess(int port = 50052)
    {
        try
        {
            if (IsProcessRunning("oflo-rpc"))
            {
                LastError = string.Empty;
                return (true, "oflo-rpc.exe already running.");
            }
            string? rpcPath = ResolveRpcDaemonPath();
            if (string.IsNullOrWhiteSpace(rpcPath) || !File.Exists(rpcPath))
            {
                LastError = "oflo-rpc.exe binary not found.";
                Trace.WriteLine($"[NodeSupervisorClient] {LastError}");
                return (false, LastError);
            }
            int safePort = port is >= 1024 and <= 65535 ? port : 50052;
            var psi = NodeSelfHealSupervisor.CreateNonElevatedStartInfo(
                rpcPath,
                $"--host 0.0.0.0 --port {safePort}",
                Path.GetDirectoryName(rpcPath) ?? AppContext.BaseDirectory);
            using var proc = Process.Start(psi);
            if (proc == null)
            {
                LastError = "Process.Start returned null for oflo-rpc.exe.";
                return (false, LastError);
            }
            LastError = string.Empty;
            return (true, $"Started oflo-rpc.exe on :{safePort} (PID {proc.Id}).");
        }
        catch (Exception ex)
        {
            LastError = $"Failed to launch oflo-rpc.exe: {ex.Message}";
            Trace.WriteLine($"[NodeSupervisorClient] {LastError}");
            return (false, LastError);
        }
    }

    public static NodeNetworkInfo DetectLocalNetworkSnapshot(ClusterTransportMode preferredMode = ClusterTransportMode.Auto)
    {
        var fallback = new NodeNetworkInfo
        {
            TransportMode = preferredMode,
            LinkClass = NodeLinkClass.Unknown,
            AdapterName = "No active LAN adapter",
            LocalIp = string.Empty,
            LinkSpeedMbps = 0
        };

        try
        {
            var candidates = new List<(NodeLinkClass Link, string Name, string Ip, double SpeedMbps, int Score)>();
            foreach (NetworkInterface nic in NetworkInterface.GetAllNetworkInterfaces())
            {
                if (nic.OperationalStatus != OperationalStatus.Up) continue;
                if (nic.NetworkInterfaceType == NetworkInterfaceType.Loopback ||
                    nic.NetworkInterfaceType == NetworkInterfaceType.Tunnel)
                {
                    continue;
                }
                string desc = (nic.Description + " " + nic.Name).ToLowerInvariant();
                if (desc.Contains("vpn") || desc.Contains("wireguard") || desc.Contains("virtual") ||
                    desc.Contains("hyper-v") || desc.Contains("vethernet") || desc.Contains("bluetooth") ||
                    desc.Contains("docker") || desc.Contains("wsl") || desc.Contains("vmware") ||
                    desc.Contains("virtualbox") || desc.Contains("tailscale") || desc.Contains("zerotier") ||
                    desc.Contains("wintun") || desc.Contains("openvpn") || desc.Contains("npcap"))
                {
                    continue;
                }

                NodeLinkClass linkClass = nic.NetworkInterfaceType switch
                {
                    NetworkInterfaceType.Ethernet or
                    NetworkInterfaceType.GigabitEthernet or
                    NetworkInterfaceType.FastEthernetT or
                    NetworkInterfaceType.FastEthernetFx => NodeLinkClass.WiredEthernet,
                    NetworkInterfaceType.Wireless80211 => NodeLinkClass.Wifi,
                    _ => (desc.Contains("ethernet") || desc.Contains("gbe") || desc.Contains("thunderbolt") || desc.Contains("rtl815") || desc.Contains("ax88179"))
                        ? NodeLinkClass.WiredEthernet
                        : NodeLinkClass.Unknown
                };
                if (linkClass == NodeLinkClass.Unknown) continue;
                if (preferredMode == ClusterTransportMode.WifiLan && linkClass != NodeLinkClass.Wifi) continue;
                if (preferredMode is ClusterTransportMode.EthernetDirect or ClusterTransportMode.EthernetSwitch
                    && linkClass != NodeLinkClass.WiredEthernet) continue;

                double speedMbps = nic.Speed > 0 ? Math.Round(nic.Speed / 1_000_000.0, 1) : 0;
                foreach (UnicastIPAddressInformation ua in nic.GetIPProperties().UnicastAddresses)
                {
                    if (ua.Address.AddressFamily != AddressFamily.InterNetwork) continue;
                    string ip = ua.Address.ToString();
                    if (!NodeApplianceFormatting.IsTrustedClusterLanIp(ip, linkClass)) continue;
                    if (preferredMode == ClusterTransportMode.WifiLan && NodeApplianceFormatting.IsEthernetDirectLinkLocalIp(ip)) continue;

                    int score = preferredMode == ClusterTransportMode.WifiLan
                        ? 1000
                        : (linkClass == NodeLinkClass.WiredEthernet ? 1000 : 100);
                    if (preferredMode is ClusterTransportMode.EthernetDirect or ClusterTransportMode.EthernetSwitch or ClusterTransportMode.Auto or ClusterTransportMode.MixedLan
                        && linkClass == NodeLinkClass.WiredEthernet
                        && NodeApplianceFormatting.IsEthernetDirectLinkLocalIp(ip))
                    {
                        score += 500;
                    }
                    else if (NodeApplianceFormatting.IsRfc1918Ip(ip))
                    {
                        score += 200;
                    }
                    score += (int)Math.Min(speedMbps / 100.0, 200.0);
                    candidates.Add((linkClass, nic.Name, ip, speedMbps, score));
                }
            }

            if (candidates.Count > 0)
            {
                var best = candidates.OrderByDescending(c => c.Score).First();
                return new NodeNetworkInfo
                {
                    TransportMode = preferredMode,
                    LinkClass = best.Link,
                    AdapterName = best.Name,
                    LocalIp = best.Ip,
                    LinkSpeedMbps = best.SpeedMbps
                };
            }
        }
        catch
        {
            // Keep clean standby snapshot if OS network probe fails.
        }
        return fallback;
    }

    public async Task<NodeApplianceStatus> GetStatusAsync(CancellationToken ct = default)
    {
        try
        {
            using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            timeoutCts.CancelAfter(TimeSpan.FromSeconds(3));
            using var resp = await _http.GetAsync(StatusEndpointUrl, timeoutCts.Token).ConfigureAwait(false);
            if (resp.IsSuccessStatusCode)
            {
                string raw = await resp.Content.ReadAsStringAsync(timeoutCts.Token).ConfigureAwait(false);
                var parsed = JsonSerializer.Deserialize<NodeApplianceStatus>(raw, NodeJson.Options);
                if (parsed != null)
                {
                    parsed.DaemonOnline = true;
                    parsed.DaemonUrl = _baseUrl;
                    _preferredTransport = parsed.Network.TransportMode;
                    LastError = string.Empty;
                    return parsed;
                }
            }
            else
            {
                LastError = $"Status endpoint returned HTTP {(int)resp.StatusCode}";
            }
        }
        catch (Exception ex)
        {
            LastError = $"Daemon unreachable at {_baseUrl}: {ex.Message}";
            Trace.WriteLine($"[NodeSupervisorClient] GetStatusAsync failed: {ex.Message}");
        }

        var localNet = DetectLocalNetworkSnapshot(_preferredTransport);
        string? daemonPath = ResolveNodeDaemonPath();
        string standbyMsg = daemonPath != null
            ? $"oflo-node standby ({Path.GetFileName(daemonPath)} staged) — waiting for local daemon on {_baseUrl}"
            : $"oflo-node daemon offline — standby ready on {_baseUrl}";

        return NodeApplianceStatus.CreateDefaultStandby(_baseUrl, localNet, standbyMsg);
    }

    public async Task<NodeCommandResult> JoinCoordinatorAsync(
        string coordinatorIp,
        string pin,
        ClusterTransportMode transportMode,
        bool autoRejoin = true,
        CancellationToken ct = default)
    {
        string cleanIp = (coordinatorIp ?? string.Empty).Trim();
        string cleanPin = new string((pin ?? string.Empty).Where(char.IsDigit).ToArray());

        NodeLinkClass effectiveLink = transportMode is ClusterTransportMode.EthernetDirect or ClusterTransportMode.EthernetSwitch
            ? NodeLinkClass.WiredEthernet
            : DetectLocalNetworkSnapshot(transportMode).LinkClass;
        if (effectiveLink == NodeLinkClass.Unknown)
        {
            effectiveLink = NodeLinkClass.WiredEthernet;
        }

        if (!NodeApplianceFormatting.IsTrustedClusterLanIp(cleanIp, effectiveLink))
        {
            return new NodeCommandResult
            {
                Ok = false,
                ExitCode = 403,
                Message = $"Rejected Coordinator IP '{cleanIp}'. Must be RFC1918 private LAN or wired Ethernet Direct 169.254.0.0/16 (public/CGNAT rejected)."
            };
        }

        if (cleanPin.Length != 6)
        {
            return new NodeCommandResult
            {
                Ok = false,
                ExitCode = 400,
                Message = "Pairing PIN must be exactly 6 digits."
            };
        }

        var payload = new JoinCoordinatorRequest
        {
            Ip = cleanIp,
            Pin = cleanPin,
            TransportMode = transportMode,
            AutoRejoin = autoRejoin
        };
        return await PostCommandAsync("/oflo/node/join", payload, "Coordinator join request sent.", ct, TimeSpan.FromSeconds(60))
            .ConfigureAwait(false);
    }

    public async Task<NodeCommandResult> SetTransportModeAsync(ClusterTransportMode mode, CancellationToken ct = default)
    {
        _preferredTransport = mode;
        var res = await PostCommandAsync(
            "/oflo/node/transport",
            new TransportModeRequest { TransportMode = mode },
            $"Transport mode set to {mode}.",
            ct).ConfigureAwait(false);

        if (!res.Ok && res.ExitCode == -1)
        {
            return new NodeCommandResult
            {
                Ok = true,
                ExitCode = 0,
                Message = $"Transport mode staged locally as {mode} (daemon standby; will apply on connect)."
            };
        }
        return res;
    }

    public async Task<NodeCommandResult> ApplyAggressiveServerModeAsync(bool dryRun = false, CancellationToken ct = default)
    {
        var req = new ServerModeActionRequest
        {
            Action = "Apply",
            Level = "Aggressive",
            ClusterAppliance = true,
            DryRun = dryRun
        };
        var res = await PostCommandAsync("/oflo/node/server-mode/apply", req, "Aggressive Server Mode applied.", ct, TimeSpan.FromSeconds(90))
            .ConfigureAwait(false);
        if (res.Ok || res.ExitCode != -1) return res;

        return await InvokeLocalServerModeScriptAsync(
            "server-mode.ps1",
            $"-Action Apply -Level Aggressive -ClusterAppliance -ForceHost{(dryRun ? " -DryRun" : string.Empty)} -Json",
            dryRun,
            ct).ConfigureAwait(false);
    }

    public async Task<NodeCommandResult> SweepBackgroundProcessesAsync(bool dryRun = true, CancellationToken ct = default)
    {
        var req = new ServerModeActionRequest
        {
            Action = "SweepProcesses",
            Level = "Aggressive",
            ClusterAppliance = true,
            DryRun = dryRun
        };
        var res = await PostCommandAsync("/oflo/node/server-mode/sweep", req, "Background process sweep complete.", ct, TimeSpan.FromSeconds(90))
            .ConfigureAwait(false);
        if (res.Ok || res.ExitCode != -1) return res;

        return await InvokeLocalServerModeScriptAsync(
            "server-mode.ps1",
            $"-Action SweepProcesses -ClusterAppliance -ForceHost{(dryRun ? " -DryRun" : string.Empty)} -Json",
            dryRun,
            ct).ConfigureAwait(false);
    }

    public async Task<NodeCommandResult> RestoreDesktopBaselineAsync(
        bool revertBootTier = false,
        bool dryRun = false,
        CancellationToken ct = default)
    {
        var req = new ServerModeActionRequest
        {
            Action = "Restore",
            Level = "Desktop",
            ClusterAppliance = false,
            DryRun = dryRun,
            RevertBootTier = revertBootTier
        };
        var res = await PostCommandAsync("/oflo/node/server-mode/restore", req, "Desktop baseline restored.", ct, TimeSpan.FromSeconds(90))
            .ConfigureAwait(false);
        if (res.Ok || res.ExitCode != -1) return res;

        string bootArg = revertBootTier ? " -RevertBootTier" : string.Empty;
        string dryArg = dryRun ? " -DryRun" : string.Empty;
        return await InvokeLocalServerModeScriptAsync(
            "restore-server-mode.ps1",
            $"{bootArg}{dryArg} -Json".Trim(),
            dryRun,
            ct).ConfigureAwait(false);
    }

    private async Task<NodeCommandResult> PostCommandAsync<T>(
        string path,
        T payload,
        string defaultSuccessMsg,
        CancellationToken ct,
        TimeSpan? timeout = null)
    {
        try
        {
            using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            timeoutCts.CancelAfter(timeout ?? TimeSpan.FromSeconds(15));
            using var resp = await _http.PostAsJsonAsync($"{_baseUrl}{path}", payload, NodeJson.Options, timeoutCts.Token)
                .ConfigureAwait(false);
            string raw = await resp.Content.ReadAsStringAsync(timeoutCts.Token).ConfigureAwait(false);
            if (!string.IsNullOrWhiteSpace(raw))
            {
                try
                {
                    var parsed = JsonSerializer.Deserialize<NodeCommandResult>(raw, NodeJson.Options);
                    if (parsed != null)
                    {
                        if (string.IsNullOrWhiteSpace(parsed.Message))
                            parsed.Message = resp.IsSuccessStatusCode ? defaultSuccessMsg : $"HTTP {(int)resp.StatusCode}";
                        return parsed;
                    }
                }
                catch
                {
                    // Fall through to status-based result.
                }
            }

            return new NodeCommandResult
            {
                Ok = resp.IsSuccessStatusCode,
                ExitCode = (int)resp.StatusCode,
                Message = resp.IsSuccessStatusCode ? defaultSuccessMsg : $"Daemon returned HTTP {(int)resp.StatusCode}"
            };
        }
        catch (HttpRequestException)
        {
            return new NodeCommandResult
            {
                Ok = false,
                ExitCode = -1,
                Message = $"Local oflo-node daemon unreachable at {_baseUrl}."
            };
        }
        catch (TaskCanceledException)
        {
            return new NodeCommandResult
            {
                Ok = false,
                ExitCode = 408,
                Message = ct.IsCancellationRequested
                    ? $"Request to {_baseUrl}{path} was cancelled."
                    : $"Timed out waiting for local oflo-node daemon at {_baseUrl}{path}."
            };
        }
    }

    private static async Task<NodeCommandResult> InvokeLocalServerModeScriptAsync(
        string scriptName,
        string scriptArgs,
        bool dryRun,
        CancellationToken ct)
    {
        string? scriptPath = ResolveServerModeScriptPath(scriptName);
        if (string.IsNullOrWhiteSpace(scriptPath) || !File.Exists(scriptPath))
        {
            return new NodeCommandResult
            {
                Ok = false,
                ExitCode = 2,
                DryRun = dryRun,
                Message = $"server-mode/{scriptName} not found beside OfloNode.exe."
            };
        }

        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = "powershell.exe",
                Arguments = $"-NoProfile -NonInteractive -ExecutionPolicy Bypass -File \"{scriptPath}\" {scriptArgs}",
                WorkingDirectory = Path.GetDirectoryName(scriptPath) ?? AppContext.BaseDirectory,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            using var proc = Process.Start(psi);
            if (proc == null)
            {
                return new NodeCommandResult { Ok = false, ExitCode = 1, DryRun = dryRun, Message = "Failed to start PowerShell." };
            }

            Task<string> stdoutTask = proc.StandardOutput.ReadToEndAsync();
            Task<string> stderrTask = proc.StandardError.ReadToEndAsync();
            await proc.WaitForExitAsync(ct).ConfigureAwait(false);
            string stdout = await stdoutTask.ConfigureAwait(false);
            string stderr = await stderrTask.ConfigureAwait(false);

            return ParseServerModeScriptOutput(stdout, stderr, proc.ExitCode, dryRun);
        }
        catch (Exception ex)
        {
            return new NodeCommandResult
            {
                Ok = false,
                ExitCode = 1,
                DryRun = dryRun,
                Message = $"Server Mode invocation failed: {ex.Message}"
            };
        }
    }

    internal static NodeCommandResult ParseServerModeScriptOutput(string stdout, string stderr, int exitCode, bool dryRun)
    {
        var result = new NodeCommandResult
        {
            Ok = exitCode == 0,
            ExitCode = exitCode,
            DryRun = dryRun
        };

        int firstBrace = stdout.IndexOf('{');
        int lastBrace = stdout.LastIndexOf('}');
        if (firstBrace >= 0 && lastBrace > firstBrace)
        {
            string jsonSlice = stdout.Substring(firstBrace, lastBrace - firstBrace + 1);
            try
            {
                using var doc = JsonDocument.Parse(jsonSlice);
                var root = doc.RootElement;
                if (root.TryGetProperty("summary", out var sumEl) && sumEl.ValueKind == JsonValueKind.String)
                {
                    result.Message = sumEl.GetString() ?? string.Empty;
                }
                if (root.TryGetProperty("wouldKillCount", out var wkCountEl) && wkCountEl.TryGetInt32(out int wkCount))
                {
                    result.WouldKillCount = wkCount;
                }
                if (root.TryGetProperty("estimatedReclaimedMb", out var estEl) && estEl.TryGetDouble(out double estMb))
                {
                    result.EstimatedReclaimedMb = estMb;
                }

                JsonElement sweepListEl = default;
                bool hasList = false;
                if (root.TryGetProperty(dryRun ? "wouldKill" : "killed", out sweepListEl) &&
                    sweepListEl.ValueKind == JsonValueKind.Array)
                {
                    hasList = true;
                }
                else if (root.TryGetProperty("clusterSweep", out var csEl) && csEl.ValueKind == JsonValueKind.Object)
                {
                    if (csEl.TryGetProperty("wouldKillCount", out var cwk) && cwk.TryGetInt32(out int cwkVal))
                        result.WouldKillCount = cwkVal;
                    if (csEl.TryGetProperty("estimatedReclaimedMb", out var cest) && cest.TryGetDouble(out double cestVal))
                        result.EstimatedReclaimedMb = cestVal;
                    if (csEl.TryGetProperty(dryRun ? "wouldKill" : "killed", out sweepListEl) &&
                        sweepListEl.ValueKind == JsonValueKind.Array)
                    {
                        hasList = true;
                    }
                }

                if (hasList)
                {
                    foreach (var item in sweepListEl.EnumerateArray())
                    {
                        var entry = new SweptProcessEntry
                        {
                            Pid = item.TryGetProperty("pid", out var pidEl) && pidEl.TryGetInt32(out int pid) ? pid : 0,
                            Name = item.TryGetProperty("name", out var nameEl) ? (nameEl.GetString() ?? string.Empty) : string.Empty,
                            RamMb = item.TryGetProperty("ramMb", out var ramEl) && ramEl.TryGetDouble(out double ram) ? ram : 0,
                            VramMb = item.TryGetProperty("vramMb", out var vramEl) && vramEl.TryGetDouble(out double vram) ? vram : 0,
                            SweptAtUtc = DateTime.UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ")
                        };
                        result.SweptProcesses.Add(entry);
                    }
                }
            }
            catch
            {
                // Keep exit-code message below if output wasn't clean JSON.
            }
        }

        if (string.IsNullOrWhiteSpace(result.Message))
        {
            string trimmedErr = (stderr ?? string.Empty).Trim();
            result.Message = exitCode == 0
                ? (dryRun ? "Server Mode dry-run complete." : "Server Mode operation complete.")
                : (string.IsNullOrWhiteSpace(trimmedErr) ? $"Server Mode exited with code {exitCode}." : trimmedErr);
        }

        return result;
    }

    public void Dispose()
    {
        if (_ownsHttp)
        {
            _http.Dispose();
        }
    }
}
