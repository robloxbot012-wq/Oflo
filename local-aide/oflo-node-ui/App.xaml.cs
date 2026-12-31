using System.Runtime.InteropServices;
using System.Text.Json;
using System.Windows;
using OfloNode.Models;
using OfloNode.Services;
using Drawing = System.Drawing;
using Forms = System.Windows.Forms;

namespace OfloNode;

public static class NodeSelfTestRunner
{
    public static NodeSelfTestReport Run(bool includeWindowSmoke = false)
    {
        var defaultStatus = NodeApplianceStatus.CreateDefaultStandby();
        string json = JsonSerializer.Serialize(defaultStatus, NodeJson.Options);
        var roundTrip = JsonSerializer.Deserialize<NodeApplianceStatus>(json, NodeJson.Options);

        bool dtoOk = roundTrip != null
            && roundTrip.ServerMode.Enabled
            && roundTrip.ServerMode.Level.Equals("Aggressive", StringComparison.OrdinalIgnoreCase)
            && roundTrip.ServerMode.ClusterAppliance
            && roundTrip.Network.TransportMode == ClusterTransportMode.Auto
            && NodeApplianceFormatting.IsTrustedClusterLanIp("169.254.10.2", NodeLinkClass.WiredEthernet)
            && !NodeApplianceFormatting.IsTrustedClusterLanIp("169.254.10.2", NodeLinkClass.Wifi)
            && !NodeApplianceFormatting.IsTrustedClusterLanIp("100.64.0.1", NodeLinkClass.WiredEthernet)
            && !NodeApplianceFormatting.IsTrustedClusterLanIp("8.8.8.8", NodeLinkClass.WiredEthernet)
            && NodeApplianceFormatting.IsTrustedSupervisorEndpoint("http://169.254.42.10:11438")
            && !NodeApplianceFormatting.IsTrustedSupervisorEndpoint("http://100.64.0.1:11438")
            && !NodeApplianceFormatting.IsTrustedSupervisorEndpoint("http://8.8.8.8:11438")
            && VerifyRustBoolOfrpAndSmTrackParity();

        bool uiOk = !includeWindowSmoke;
        if (includeWindowSmoke)
        {
            using var client = new NodeSupervisorClient();
            var win = new NodeMainWindow(client, autoPoll: false);
            win.ApplyStatusSnapshot(defaultStatus);
            uiOk = !string.IsNullOrWhiteSpace(win.Title);
            win.ForceCloseForSelfTest();
        }

        string resolvedVersion = NodeAutoUpdateService.ResolveCurrentVersion();
        return new NodeSelfTestReport
        {
            Ok = dtoOk && uiOk,
            App = "OfloNode",
            Version = string.IsNullOrWhiteSpace(resolvedVersion) ? "8.1.1" : resolvedVersion,
            ServerModeDefault = defaultStatus.ServerMode.Level,
            ClusterApplianceDefault = defaultStatus.ServerMode.ClusterAppliance,
            TransportDefault = defaultStatus.Network.TransportMode.ToString(),
            SupportedTransports = Enum.GetNames<ClusterTransportMode>(),
            StatusEndpoint = $"{NodeSupervisorClient.DefaultBaseUrl}{NodeSupervisorClient.StatusEndpointPath}",
            UiVerified = uiOk,
            DtoParityVerified = dtoOk,
            CheckedAtUtc = DateTime.UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ")
        };
    }

    private static bool VerifyRustBoolOfrpAndSmTrackParity()
    {
        const string sample = @"{
            ""daemonOnline"": true,
            ""ofrpV2"": true,
            ""gpuCapabilities"": { ""smMajor"": 12, ""smMinor"": 0, ""smTrack"": ""sm120"", ""deviceName"": ""RTX 5080"", ""totalVramMb"": 16303, ""freeVramMb"": 15000 }
        }";
        var parsed = JsonSerializer.Deserialize<NodeApplianceStatus>(sample, NodeJson.Options);
        if (parsed == null) return false;
        return parsed.OfrpV2?.Supported == true
            && parsed.GpuCapabilities?.SmTrack == "sm120"
            && NodeApplianceFormatting.ResolveGpuTrack(parsed).Track == "sm120";
    }
}

public partial class App : Application
{
    private const string SingletonMutexName = "OfloNodeSingleton";
    private const string ShowWindowEventName = "OfloNodeShowEvent";

    private Mutex? _mutex;
    private EventWaitHandle? _showEvent;
    private RegisteredWaitHandle? _showWaitHandle;
    private Forms.NotifyIcon? _trayIcon;
    private Drawing.Icon? _iconReady;
    private Drawing.Icon? _iconStandby;
    private NodeSupervisorClient? _client;
    private NodeMainWindow? _mainWindow;
    private NodeAutoUpdateService? _autoUpdater;
    private NodeSelfHealSupervisor? _selfHealSupervisor;
    private bool _isExiting;
    private bool _isHeadlessMode;
    private bool _crashGuardsRegistered;
    private string _crashLogPath = string.Empty;

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool AttachConsole(int dwProcessId);

    [DllImport("user32.dll", SetLastError = true)]
    private static extern bool DestroyIcon(IntPtr hIcon);

    protected override void OnStartup(StartupEventArgs e)
    {
        base.OnStartup(e);

        string stateDir = System.IO.Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
            "local-aide", "state");
        bool isSelfTest = e.Args.Any(a => a.Equals("--self-test", StringComparison.OrdinalIgnoreCase));
        _isHeadlessMode = isSelfTest;
        RegisterGlobalCrashGuards(stateDir);

        if (isSelfTest)
        {
            RunSelfTestAndExit();
            return;
        }

        bool startMinimized = e.Args.Any(a => a.Equals("--minimized", StringComparison.OrdinalIgnoreCase));

        _mutex = new Mutex(true, SingletonMutexName, out bool createdNew);
        _showEvent = new EventWaitHandle(false, EventResetMode.AutoReset, ShowWindowEventName);
        if (!createdNew)
        {
            if (!startMinimized)
            {
                try { _showEvent.Set(); } catch { }
            }
            _showEvent.Dispose();
            _mutex.Dispose();
            Shutdown(0);
            return;
        }

        _showWaitHandle = ThreadPool.RegisterWaitForSingleObject(
            _showEvent,
            (_, _) => Dispatcher.BeginInvoke(new Action(ShowApplianceWindow)),
            null,
            Timeout.Infinite,
            false);

        _client = new NodeSupervisorClient();
        _client.TryEnsureDaemonRunning();

        _selfHealSupervisor = CreateNodeSelfHealSupervisor(_client);
        _selfHealSupervisor.Start();

        _mainWindow = new NodeMainWindow(_client, autoPoll: true, selfHealSupervisor: _selfHealSupervisor);
        _mainWindow.MinimizeToTrayRequested += HideToTray;
        _mainWindow.StatusRefreshed += UpdateTrayForStatus;

        SetupTrayIcon();

        _autoUpdater = new NodeAutoUpdateService(
            requestShutdown: () => Dispatcher.BeginInvoke(new Action(ExitApplication)));
        _autoUpdater.StartBackgroundLoop();

        _ = System.Threading.Tasks.Task.Run(() =>
        {
            try { EnsureNodeFirewallOnce(); }
            catch (Exception ex) { System.Diagnostics.Trace.WriteLine($"[OfloNode] Firewall check error: {ex.Message}"); }
        });

        if (!startMinimized)
        {
            ShowApplianceWindow();
        }
    }

    private void RunSelfTestAndExit()
    {
        if (!Console.IsOutputRedirected)
        {
            try { AttachConsole(-1); } catch { }
        }

        try
        {
            var report = NodeSelfTestRunner.Run(includeWindowSmoke: true);
            string json = JsonSerializer.Serialize(report, NodeJson.Options);
            Console.WriteLine(json);
            Console.Out.Flush();
            Environment.Exit(report.Ok ? 0 : 1);
        }
        catch (Exception ex)
        {
            var err = new { ok = false, app = "OfloNode", error = ex.Message };
            Console.Error.WriteLine(JsonSerializer.Serialize(err, NodeJson.Options));
            Console.Error.Flush();
            Environment.Exit(1);
        }
    }

    private void SetupTrayIcon()
    {
        _iconReady = CreatePixelTrayIcon(Drawing.Color.FromArgb(63, 224, 112));
        _iconStandby = CreatePixelTrayIcon(Drawing.Color.FromArgb(242, 168, 59));

        var menu = new Forms.ContextMenuStrip();
        menu.Items.Add("Open OfloNode Appliance", null, (_, _) => Dispatcher.BeginInvoke(new Action(ShowApplianceWindow)));
        menu.Items.Add(new Forms.ToolStripSeparator());
        menu.Items.Add("Server Mode: Apply Aggressive", null, (_, _) => Dispatcher.BeginInvoke(new Action(() =>
        {
            if (_mainWindow != null) _ = _mainWindow.TriggerApplyAggressiveFromTrayAsync();
        })));
        menu.Items.Add("Sweep Background Bloat (DryRun)", null, (_, _) => Dispatcher.BeginInvoke(new Action(() =>
        {
            ShowApplianceWindow();
            if (_mainWindow != null) _ = _mainWindow.TriggerSweepFromTrayAsync(dryRun: true);
        })));
        menu.Items.Add("Restore Desktop Baseline (Live)", null, (_, _) => Dispatcher.BeginInvoke(new Action(() =>
        {
            if (_mainWindow != null) _ = _mainWindow.TriggerRestoreFromTrayAsync(revertBootTier: false);
        })));
        menu.Items.Add(new Forms.ToolStripSeparator());
        menu.Items.Add("Exit OfloNode", null, (_, _) => Dispatcher.BeginInvoke(new Action(ExitApplication)));

        _trayIcon = new Forms.NotifyIcon
        {
            Icon = _iconStandby,
            Text = "OfloNode — Dedicated Cluster Appliance (Aggressive)",
            ContextMenuStrip = menu,
            Visible = true
        };
        _trayIcon.DoubleClick += (_, _) => Dispatcher.BeginInvoke(new Action(ShowApplianceWindow));
    }

    private void UpdateTrayForStatus(NodeApplianceStatus status)
    {
        if (_isExiting || _trayIcon == null || status == null) return;
        var roleInfo = NodeApplianceFormatting.ResolveClusterRole(status);
        bool active = status.DaemonOnline && roleInfo.IsHealthyActive && !roleInfo.IsErrorOrOffline;
        _trayIcon.Icon = active ? _iconReady : _iconStandby;

        string banner = NodeApplianceFormatting.FormatHeaderBanner(status);
        string tooltip = $"OfloNode ({roleInfo.BadgeText}) — {banner}";
        if (tooltip.Length > 63) tooltip = tooltip.Substring(0, 63);
        _trayIcon.Text = tooltip;
    }

    private void ShowApplianceWindow()
    {
        if (_mainWindow == null) return;
        if (!_mainWindow.IsVisible)
        {
            _mainWindow.Show();
        }
        if (_mainWindow.WindowState == WindowState.Minimized)
        {
            _mainWindow.WindowState = WindowState.Normal;
        }
        _mainWindow.Activate();
    }

    private void HideToTray()
    {
        _mainWindow?.Hide();
    }

    private void ExitApplication()
    {
        _isExiting = true;
        _mainWindow?.AllowRealClose();
        _mainWindow?.Close();
        Shutdown(0);
    }

    private void RegisterGlobalCrashGuards(string stateDir)
    {
        if (_crashGuardsRegistered) return;
        _crashGuardsRegistered = true;
        _crashLogPath = System.IO.Path.Combine(stateDir, "oflo-node-crash.log");

        DispatcherUnhandledException += (_, args) =>
        {
            if (NodeCrashGuard.TryHandleDispatcherException(args.Exception, _isHeadlessMode, _crashLogPath, out string summary))
            {
                args.Handled = true;
                _mainWindow?.ReportNonFatalError(summary);
            }
        };

        AppDomain.CurrentDomain.UnhandledException += (_, args) =>
        {
            NodeCrashGuard.AppendCrashLogEntry(
                _crashLogPath,
                "AppDomain.UnhandledException",
                args.ExceptionObject as Exception,
                isTerminating: args.IsTerminating,
                rawObject: args.ExceptionObject);
        };

        TaskScheduler.UnobservedTaskException += (_, args) =>
        {
            NodeCrashGuard.AppendCrashLogEntry(
                _crashLogPath,
                "TaskScheduler.UnobservedTaskException",
                args.Exception,
                isTerminating: false);
            args.SetObserved();
        };
    }

    private NodeSelfHealSupervisor CreateNodeSelfHealSupervisor(NodeSupervisorClient client)
    {
        var supervisor = new NodeSelfHealSupervisor();
        supervisor.RegisterTarget(new NodeSelfHealTarget(
            name: "oflo-node.exe",
            shouldSupervise: () => !_isExiting,
            probeHealthyAsync: async ct =>
            {
                var snap = await client.GetStatusAsync(ct).ConfigureAwait(false);
                return snap.DaemonOnline;
            },
            healAsync: async ct =>
            {
                var (ok, msg) = client.TryStartDaemonProcess();
                if (!ok) return (false, msg);
                try { await Task.Delay(TimeSpan.FromSeconds(2), ct).ConfigureAwait(false); }
                catch (OperationCanceledException) { return (false, "Canceled during daemon startup wait."); }
                var snap = await client.GetStatusAsync(ct).ConfigureAwait(false);
                return snap.DaemonOnline
                    ? (true, "oflo-node.exe restarted and responded healthy.")
                    : (false, "oflo-node.exe launched but did not respond to status probe yet.");
            }));
        supervisor.RegisterTarget(new NodeSelfHealTarget(
            name: "oflo-rpc.exe",
            shouldSupervise: () =>
            {
                if (_isExiting) return false;
                var latest = _mainWindow?.LatestStatus;
                return NodeApplianceFormatting.IsRpcDaemonExpected(latest);
            },
            probeHealthyAsync: _ => Task.FromResult(NodeSupervisorClient.IsProcessRunning("oflo-rpc")),
            healAsync: async ct =>
            {
                var latest = _mainWindow?.LatestStatus;
                int port = latest?.ActiveLease?.RpcPort is > 0 ? latest.ActiveLease.RpcPort : 50052;
                var (ok, msg) = client.TryStartRpcProcess(port);
                if (!ok) return (false, msg);
                try { await Task.Delay(TimeSpan.FromSeconds(1), ct).ConfigureAwait(false); }
                catch (OperationCanceledException) { return (false, "Canceled waiting for oflo-rpc.exe."); }
                return NodeSupervisorClient.IsProcessRunning("oflo-rpc")
                    ? (true, $"oflo-rpc.exe restarted on port {port}.")
                    : (false, "oflo-rpc.exe exited immediately after restart.");
            }));
        return supervisor;
    }

    protected override void OnExit(ExitEventArgs e)
    {
        _selfHealSupervisor?.Dispose();
        _autoUpdater?.Dispose();
        if (_trayIcon != null)
        {
            _trayIcon.Visible = false;
            _trayIcon.Dispose();
            _trayIcon = null;
        }
        _iconReady?.Dispose();
        _iconStandby?.Dispose();
        _showWaitHandle?.Unregister(null);
        _showEvent?.Dispose();
        _client?.Dispose();
        if (_mutex != null)
        {
            try { _mutex.ReleaseMutex(); } catch { }
            _mutex.Dispose();
        }
        base.OnExit(e);
    }

    private static Drawing.Icon CreatePixelTrayIcon(Drawing.Color accent)
    {
        using var bmp = new Drawing.Bitmap(16, 16);
        using (var g = Drawing.Graphics.FromImage(bmp))
        {
            g.Clear(Drawing.Color.FromArgb(8, 8, 9));
            using var borderPen = new Drawing.Pen(Drawing.Color.FromArgb(244, 244, 242), 1);
            g.DrawRectangle(borderPen, 1, 1, 13, 13);
            using var accentBrush = new Drawing.SolidBrush(accent);
            g.FillRectangle(accentBrush, 4, 4, 8, 8);
        }
        IntPtr hIcon = bmp.GetHicon();
        try
        {
            return (Drawing.Icon)Drawing.Icon.FromHandle(hIcon).Clone();
        }
        finally
        {
            DestroyIcon(hIcon);
        }
    }

    private static void EnsureNodeFirewallOnce()
    {
        try
        {
            string? exeDir = System.IO.Path.GetDirectoryName(Environment.ProcessPath);
            string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            string[] candidates =
            {
                string.IsNullOrWhiteSpace(exeDir) ? "" : System.IO.Path.Combine(exeDir, "scripts", "ensure-oflo-firewall.ps1"),
                string.IsNullOrWhiteSpace(exeDir) ? "" : System.IO.Path.Combine(exeDir, "ensure-oflo-firewall.ps1"),
                System.IO.Path.Combine(home, "local-aide", "scripts", "ensure-oflo-firewall.ps1"),
            };
            string? scriptPath = null;
            foreach (string c in candidates)
            {
                if (!string.IsNullOrWhiteSpace(c) && System.IO.File.Exists(c)) { scriptPath = c; break; }
            }
            if (string.IsNullOrWhiteSpace(scriptPath)) return;

            var checkPsi = new System.Diagnostics.ProcessStartInfo
            {
                FileName = "powershell.exe",
                Arguments = $"-NoProfile -ExecutionPolicy Bypass -File \"{scriptPath}\" -CheckOnly",
                UseShellExecute = false,
                CreateNoWindow = true
            };
            using (var checkProc = System.Diagnostics.Process.Start(checkPsi))
            {
                if (checkProc != null && checkProc.WaitForExit(10_000) && checkProc.ExitCode == 0)
                    return;
            }

            string rootArg = string.IsNullOrWhiteSpace(exeDir) ? "" : $" -InstallRoot \"{exeDir}\"";
            var elevPsi = new System.Diagnostics.ProcessStartInfo
            {
                FileName = "powershell.exe",
                Arguments = $"-NoProfile -ExecutionPolicy Bypass -File \"{scriptPath}\" -ElevateIfNeeded{rootArg}",
                UseShellExecute = true,
                Verb = "runas",
                WindowStyle = System.Diagnostics.ProcessWindowStyle.Hidden
            };
            using var elevProc = System.Diagnostics.Process.Start(elevPsi);
            elevProc?.WaitForExit(30_000);
        }
        catch { }
    }

    internal bool IsExiting => _isExiting;
}
