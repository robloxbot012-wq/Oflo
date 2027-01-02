using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Motion;
using LocalAideMonitor.Services;
using LocalAideMonitor.Services.Collectors;
using LocalAideMonitor.Theming;
using Drawing = System.Drawing;
using Forms = System.Windows.Forms;

namespace LocalAideMonitor;

public partial class App : System.Windows.Application
{
    public static App? Instance => Current as App;

    private Mutex? _mutex;
    private EventWaitHandle? _showEvent;
    private EventWaitHandle? _showAckEvent;
    private RegisteredWaitHandle? _showWaitHandle;
    private Forms.NotifyIcon? _trayIcon;
    private Drawing.Icon? _iconGreen;
    private Drawing.Icon? _iconAmber;
    private Drawing.Icon? _iconRed;
    private Forms.ToolStripMenuItem? _smHeaderItem;
    private Forms.ToolStripMenuItem? _smToggleItem;
    private Forms.ToolStripMenuItem? _smSafeProfileItem;
    private Forms.ToolStripMenuItem? _smDedicatedProfileItem;
    private Forms.ToolStripMenuItem? _smRestoreFullItem;
    private Forms.ToolStripMenuItem? _smRebootItem;
    private Forms.ToolStripMenuItem? _smHealthItem;
    private ServerModeProfile _preferredServerModeProfile = ServerModeProfile.DedicatedAI;
    private int _serverModeBusy;
    private ServerModeSnapshot? _lastServerModeSnap;

    private TelemetryStore? _store;
    private OfloConfigStore? _ofloStore;
    private Domain.GgufModelCatalog? _modelCatalog;
    private EngineOrchestratorService? _engineOrchestrator;
    private LanDiscoveryService? _lanDiscovery;
    private LanPairingManager? _pairingManager;
    private OfloControlClient? _controlClient;
    private HarnessRegistryService? _harnessRegistry;
    private TrainingOrchestratorService? _trainingOrchestrator;
    private ClusterDaemonService? _clusterDaemonService;
    private StatsPoller? _poller;
    private SettingsStore? _settingsStore;
    private Domain.ModelPricingService? _pricingService;
    private LiteLlmPricingCatalogService? _pricingCatalog;
    private EnvironmentDiscoveryService? _envDiscovery;
    private GitHubAuthService? _githubAuth;
    private CloudTelemetryCoordinator? _cloudCoord;
    private GitHubCollector? _githubCollector;
    private JStackWorkflowCoordinator? _workflowCoord;
    private AutoUpdateService? _autoUpdateService;
    private ProcessSelfHealSupervisor? _selfHealSupervisor;

    public Domain.ModelPricingService? PricingService => _pricingService;
    public LiteLlmPricingCatalogService? PricingCatalog => _pricingCatalog;
    public EnvironmentDiscoveryService? EnvironmentDiscovery => _envDiscovery;
    public GitHubAuthService? GitHubAuth => _githubAuth;
    public TrainingOrchestratorService? TrainingOrchestrator => _trainingOrchestrator;
    public EngineOrchestratorService? EngineOrchestrator => _engineOrchestrator;
    public ClusterDaemonService? ClusterDaemonService => _clusterDaemonService;
    public AutoUpdateService? AutoUpdateService => _autoUpdateService;
    public ProcessSelfHealSupervisor? SelfHealSupervisor => _selfHealSupervisor;
    public OfloConfigStore? OfloConfigStore => _ofloStore;
    public ServerModeController ServerModeController { get; } = new();
    public OfloControlClient? ControlClient => _controlClient;
    public OfloControlClient? OfloControlClient => _controlClient;
    public LanPairingManager? PairingManager => _pairingManager;
    public StatsPoller? StatsPoller => _poller;
    public HarnessRegistryService? HarnessRegistry => _harnessRegistry;
    public SettingsStore? SettingsStore => _settingsStore;

    private MainWindow? _mainWindow;
    private MiniBarWindow? _miniBar;

    private static readonly object CrashLogLock = new();
    private const long MaxCrashLogBytes = 512 * 1024;
    private string _crashLogPath = "";
    private bool _crashGuardsRegistered;
    private bool _isHeadlessMode;

    protected override async void OnStartup(StartupEventArgs e)
    {
        AutoUpdateService.SanitizeInheritedStandardHandles();
        var bootStateDir = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
            "local-aide", "state");
        RegisterGlobalCrashGuards(bootStateDir);

        try
        {
            base.OnStartup(e);
            await RunStartupCoreAsync(e, bootStateDir);
        }
        catch (Exception ex)
        {
            AppendCrashLogEntry(_crashLogPath, "App.OnStartup", ex, isTerminating: true);
            Trace.WriteLine($"[App] Fatal OnStartup error: {ex}");
            if (_isHeadlessMode)
            {
                try { Console.Error.WriteLine($"Oflo startup failed: {ex.Message}"); } catch { }
                Environment.Exit(1);
            }
            else
            {
                try { Shutdown(1); } catch { }
            }
        }
    }

    private async Task RunStartupCoreAsync(StartupEventArgs e, string bootStateDir)
    {
        // Multi-call single-EXE CLI dispatch (`Oflo.exe engine ...`, `Oflo.exe mcp ...`, etc.)
        int? cliExitCode = BundledBinariesService.TryRunCliSubcommand(e.Args);
        if (cliExitCode.HasValue)
        {
            Environment.Exit(cliExitCode.Value);
            return;
        }

        // Ensure all 7 merged native Rust binaries are extracted/up-to-date in `~/local-aide/bin`
        // (< 1 ms warm-boot fast path via manifest stamp) before any daemon/service probes them.
        try
        {
            BundledBinariesService.EnsureExtracted();
        }
        catch (Exception ex)
        {
            Trace.WriteLine($"[App] BundledBinariesService.EnsureExtracted warning: {ex.Message}");
        }

        string? captureDir = ParseArgValue(e.Args, "--capture-ui");
        bool isSelfTest = e.Args.Any(a => a.Equals("--self-test", StringComparison.OrdinalIgnoreCase));
        bool isVerifyUpdate = e.Args.Any(a => a.Equals("--verify-update", StringComparison.OrdinalIgnoreCase));
        bool isPushServerUpdate = e.Args.Any(a => a.Equals("--push-server-update", StringComparison.OrdinalIgnoreCase));
        bool isForcePush = e.Args.Any(a => a.Equals("--force", StringComparison.OrdinalIgnoreCase));
        _isHeadlessMode = !string.IsNullOrWhiteSpace(captureDir) || isSelfTest || isVerifyUpdate || isPushServerUpdate;

        FontBootstrap.InstallAndApply(this);

        if (!string.IsNullOrWhiteSpace(captureDir))
        {
            ThemeManager.Instance.Initialize(this, "dark");
            await RunCaptureUiAsync(captureDir);
            return;
        }

        if (isVerifyUpdate)
        {
            await RunVerifyUpdateAsync();
            return;
        }

        if (isSelfTest)
        {
            ThemeManager.Instance.Initialize(this, "dark");
            await RunSelfTestAsync();
            return;
        }

        if (isPushServerUpdate)
        {
            await RunPushServerUpdateAsync(bootStateDir, forcePush: isForcePush);
            return;
        }

        var bootSettings = new SettingsStore(bootStateDir).LoadSettings();
        ThemeManager.Instance.Initialize(this, bootSettings.ThemePreference, bootSettings.ReduceTransparency);

        bool startMinimized = e.Args.Any(a => a.Equals("--minimized", StringComparison.OrdinalIgnoreCase));

        _mutex = new Mutex(true, "OfloSingleton", out bool createdNew);
        _showEvent = new EventWaitHandle(false, EventResetMode.AutoReset, "OfloShowEvent");
        _showAckEvent = new EventWaitHandle(false, EventResetMode.AutoReset, "OfloShowAckEvent");
        if (!createdNew)
        {
            if (!startMinimized)
            {
                bool acked = false;
                try
                {
                    _showAckEvent.Reset();
                    _showEvent.Set();
                    acked = _showAckEvent.WaitOne(2500);
                }
                catch { }

                if (!acked)
                {
                    // Existing instance failed to respond on its UI thread — recover cleanly so the user can always open Oflo.
                    int selfPid = Environment.ProcessId;
                    foreach (var proc in Process.GetProcessesByName("Oflo"))
                    {
                        try
                        {
                            if (proc.Id != selfPid && !proc.HasExited)
                            {
                                proc.Kill(entireProcessTree: false);
                                proc.WaitForExit(1500);
                            }
                        }
                        catch { }
                        finally { proc.Dispose(); }
                    }

                    _mutex.Dispose();
                    _mutex = new Mutex(true, "OfloSingleton", out createdNew);
                    if (!createdNew)
                    {
                        try { createdNew = _mutex.WaitOne(1500); }
                        catch (AbandonedMutexException) { createdNew = true; }
                    }
                }
            }

            if (!createdNew)
            {
                _showAckEvent.Dispose();
                _showEvent.Dispose();
                _mutex.Dispose();
                Shutdown(0);
                return;
            }
        }

        _showWaitHandle = ThreadPool.RegisterWaitForSingleObject(
            _showEvent,
            (_, _) => Dispatcher.BeginInvoke(new Action(OpenDashboard)),
            null,
            Timeout.Infinite,
            false);

        var stateDir = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
            "local-aide", "state");

        _ofloStore = new OfloConfigStore(stateDir);
        _controlClient = new OfloControlClient(_ofloStore);
        _modelCatalog = new Domain.GgufModelCatalog(_ofloStore);
        _engineOrchestrator = new EngineOrchestratorService(_ofloStore, _modelCatalog);
        _lanDiscovery = new LanDiscoveryService();
        _pairingManager = new LanPairingManager(_ofloStore);
        _harnessRegistry = new HarnessRegistryService(_ofloStore);
        _ = Task.Run(() => _harnessRegistry.SyncConnectedHarnessesFromDisk());
        _clusterDaemonService = new ClusterDaemonService(_ofloStore);

        _store = new TelemetryStore(stateDir);
        _poller = new StatsPoller(_store, _ofloStore, _controlClient);
        _engineOrchestrator.EffectiveVramMbProvider = () =>
        {
            var srv = _poller?.HostServer;
            if (srv != null)
            {
                long pooled = srv.ResolveEffectiveContributingVramMb(_ofloStore.Load());
                if (pooled > 0) return pooled;
            }
            long pollerMb = _poller?.Latest?.Gpu?.Available == true ? _poller.Latest.Gpu.VramTotalMb : 0;
            return pollerMb > 0 ? pollerMb : Domain.GgufModelCatalog.ProbeLocalGpuTotalVramMb();
        };
        _trainingOrchestrator = new TrainingOrchestratorService(
            _ofloStore,
            gpuVramGbProvider: () =>
            {
                long mb = _poller?.Latest?.Gpu?.Available == true ? _poller.Latest.Gpu.VramTotalMb : 0;
                if (mb <= 0) mb = Domain.GgufModelCatalog.ProbeLocalGpuTotalVramMb();
                return mb > 0 ? Math.Round(mb / 1024.0, 2) : 0.0;
            });
        _trainingOrchestrator.RemoteApplyDelegate = async (selection, ct) =>
        {
            if (_controlClient == null) return (false, "Control client unavailable.");
            var res = await _controlClient.ApplyTrainingConfigAsync(selection, ct: ct);
            if (res.Ok && res.Data != null)
                return (res.Data.Ok, res.Data.Message);
            return (false, string.IsNullOrWhiteSpace(res.Error) ? $"HTTP {res.StatusCode}" : res.Error);
        };

        _poller.ConfigureHostServices(
            pairingManager: _pairingManager,
            modelCatalog: _modelCatalog,
            engineOrchestrator: _engineOrchestrator,
            trainingAdvisorOverride: _trainingOrchestrator.ComputeRecommendationForConfig,
            trainingApplyOverride: _trainingOrchestrator.ApplySelectionLocal);

        _ofloStore.ConfigChangedWithOrigin += (cfg, origin) =>
        {
            _poller?.ReloadOfloConfig();
            SyncLanDiscoveryForRole(cfg);
            SyncClusterDaemonForRole(cfg);
            if (origin == ConfigSaveOrigin.LocalUser
                && cfg.LanHost != null
                && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip))
            {
                _autoUpdateService?.TriggerPeerSyncSoon(2500);
            }
        };
        _pairingManager.PairingStateChanged += () =>
        {
            if (_ofloStore != null) SyncLanDiscoveryForRole(_ofloStore.Load());
        };
        var initialCfg = _ofloStore.Load();
        SyncLanDiscoveryForRole(initialCfg);
        SyncClusterDaemonForRole(initialCfg);
        if (initialCfg.Role == OfloRole.Host || initialCfg.Role == OfloRole.Cluster || initialCfg.Cluster?.Enabled == true)
        {
            _ = FirewallHelper.EnsureClusterFirewallOnceAsync();
        }

        _settingsStore = new SettingsStore(stateDir);
        var settings = _settingsStore.LoadSettings();
        _pricingService = new Domain.ModelPricingService(stateDir);
        _pricingCatalog = new LiteLlmPricingCatalogService(_pricingService);
        _envDiscovery = new EnvironmentDiscoveryService(_ofloStore, _harnessRegistry, ServerModeController);
        _githubAuth = new GitHubAuthService(_settingsStore);
        _cloudCoord = new CloudTelemetryCoordinator(
            _settingsStore,
            collectors: CloudTelemetryCoordinator.CreateDefaultCollectors(_settingsStore, _ofloStore, _pricingService),
            ofloConfigStore: _ofloStore);
        _githubCollector = new GitHubCollector(stateDir, settings.GitHubRefreshIntervalSeconds, _githubAuth);
        _workflowCoord = new JStackWorkflowCoordinator(_poller, _settingsStore, ofloConfigStore: _ofloStore);
        _poller.ForceRefreshRequested += () =>
        {
            if (_cloudCoord != null)
            {
                _ = _cloudCoord.RefreshAsync();
            }
        };
        _ = Task.Run(() => _pricingCatalog.RefreshIfStaleAsync());

        _mainWindow = new MainWindow(_poller, _settingsStore, _cloudCoord, _githubCollector, _workflowCoord);
        _mainWindow.ConfigureOflo(
            configStore: _ofloStore,
            discoveryService: _lanDiscovery,
            pairingManager: _pairingManager,
            controlClient: _controlClient,
            harnessRegistry: _harnessRegistry,
            modelCatalog: _modelCatalog,
            engineOrchestrator: _engineOrchestrator,
            trainingOrchestrator: _trainingOrchestrator,
            envDiscovery: _envDiscovery,
            pricingService: _pricingService,
            pricingCatalog: _pricingCatalog,
            serverModeController: ServerModeController,
            githubAuth: _githubAuth,
            clusterDaemonService: _clusterDaemonService);
        _miniBar = new MiniBarWindow(_poller, OpenDashboard, _cloudCoord);

        SetupTrayIcon();
        _poller.SnapshotUpdated += snap => Dispatcher.BeginInvoke(new Action(() => UpdateTray(snap)));
        _poller.Start();
        _cloudCoord.Start();
        _githubCollector.Start();
        _workflowCoord.Start();

        _autoUpdateService = new AutoUpdateService(
            stateDir: stateDir,
            isAutoUpdateEnabled: () => _settingsStore?.LoadSettings().AutoUpdateEnabled ?? true,
            isBusyDeferring: () =>
            {
                var ts = _poller?.Latest?.TrainingStatus;
                return ts != null && (ts.ClusterTrainingActive
                    || string.Equals(ts.State, "running", StringComparison.OrdinalIgnoreCase)
                    || string.Equals(ts.State, "training", StringComparison.OrdinalIgnoreCase));
            },
            requestAppShutdown: () => Dispatcher.BeginInvoke(new Action(ExitApp)),
            configStore: _ofloStore,
            controlClient: _controlClient,
            isPrereleaseEnabled: () => _settingsStore?.LoadSettings().IncludePrereleaseUpdates,
            activeServerIpProvider: () => _poller?.ActiveServerHost);
        _poller.ConfigureHostServices(autoUpdateService: _autoUpdateService);
        _autoUpdateService.StartBackgroundLoop();
        StartLocalProcessSelfHealSupervisor();
        DependencySetupService.TryAutoLaunchOnceOnFirstRun(stateDir, isHeadlessOrTest: _isHeadlessMode);

        if (!startMinimized)
        {
            OpenDashboard();
        }
    }

    private async Task RunPushServerUpdateAsync(string stateDir, bool forcePush)
    {
        int exitCode = 0;
        string statusPath = Path.Combine(stateDir, "last-server-push.json");
        try
        {
            Directory.CreateDirectory(stateDir);
            var cfgStore = new OfloConfigStore(stateDir);
            using var ctrlClient = new OfloControlClient(cfgStore);
            var settingsStore = new SettingsStore(stateDir);
            using var updater = new AutoUpdateService(
                stateDir: stateDir,
                configStore: cfgStore,
                controlClient: ctrlClient,
                isPrereleaseEnabled: () => settingsStore.LoadSettings().IncludePrereleaseUpdates);

            var res = await updater.SyncPairedServerUpdateAsync(forcePush: forcePush).ConfigureAwait(false);
            int nodesPushed = await updater.SyncPairedClusterNodesUpdateAsync(forcePush: forcePush).ConfigureAwait(false);
            var payload = new
            {
                ok = res.Ok,
                updatePushed = res.UpdatePushed,
                restartInitiated = res.RestartInitiated,
                deferred = res.Deferred,
                hostVersion = res.HostVersion,
                serverVersion = res.ServerVersion,
                serverLabel = res.ServerLabel,
                clusterNodesPushed = nodesPushed,
                message = nodesPushed > 0 ? $"{res.Message} (+ {nodesPushed} paired OfloNode PC(s) updated)" : res.Message,
                timestampUtc = DateTimeOffset.UtcNow.ToString("o")
            };
            File.WriteAllText(statusPath, JsonSerializer.Serialize(payload, new JsonSerializerOptions { WriteIndented = true }), new UTF8Encoding(false));
            exitCode = res.Ok ? 0 : 2;
        }
        catch (Exception ex)
        {
            try
            {
                File.WriteAllText(statusPath, JsonSerializer.Serialize(new
                {
                    ok = false,
                    updatePushed = false,
                    restartInitiated = false,
                    deferred = false,
                    message = ex.Message,
                    timestampUtc = DateTimeOffset.UtcNow.ToString("o")
                }, new JsonSerializerOptions { WriteIndented = true }), new UTF8Encoding(false));
            }
            catch { }
            exitCode = 2;
        }
        finally
        {
            Dispatcher.Invoke(() => Shutdown(exitCode));
        }
    }

    private void RegisterGlobalCrashGuards(string stateDir)
    {
        if (_crashGuardsRegistered) return;
        _crashGuardsRegistered = true;
        _crashLogPath = Path.Combine(stateDir, "oflo-crash.log");

        DispatcherUnhandledException += (_, args) =>
        {
            if (TryHandleDispatcherException(args.Exception, _isHeadlessMode, _crashLogPath, out string _))
            {
                args.Handled = true;
            }
        };

        AppDomain.CurrentDomain.UnhandledException += (_, args) =>
        {
            AppendCrashLogEntry(_crashLogPath, "AppDomain.UnhandledException", args.ExceptionObject as Exception, isTerminating: args.IsTerminating, rawObject: args.ExceptionObject);
        };

        TaskScheduler.UnobservedTaskException += (_, args) =>
        {
            AppendCrashLogEntry(_crashLogPath, "TaskScheduler.UnobservedTaskException", args.Exception, isTerminating: false);
            args.SetObserved();
        };
    }

    public static bool TryHandleDispatcherException(Exception? ex, bool isHeadless, string crashLogPath, out string summary)
    {
        bool fatal = IsCatastrophicException(ex);
        bool terminating = fatal || isHeadless;
        summary = FormatUnhandledExceptionSummary("DispatcherUnhandledException", ex, terminating);
        AppendCrashLogEntry(crashLogPath, "DispatcherUnhandledException", ex, isTerminating: terminating);
        Trace.WriteLine(summary);
        return !terminating;
    }

    public static string FormatUnhandledExceptionSummary(string source, Exception? ex, bool isTerminating)
    {
        string severity = isTerminating ? "FATAL" : "RECOVERED";
        string src = string.IsNullOrWhiteSpace(source) ? "Unknown" : source.Trim();
        if (ex == null)
            return $"[{severity}] {src}: unknown unhandled error";
        string typeName = ex.GetType().Name;
        string msg = string.IsNullOrWhiteSpace(ex.Message) ? "(no message)" : ex.Message.Replace("\r", " ").Replace("\n", " ").Trim();
        if (msg.Length > 240) msg = msg[..240] + "...";
        return $"[{severity}] {src}: {typeName}: {msg}";
    }

    private void StartLocalProcessSelfHealSupervisor()
    {
        if (_selfHealSupervisor != null || _ofloStore == null) return;
        // Hysteresis-guarded silent background self-healer: 3 consecutive unhealthy probes
        // (60s window) and exponential backoff (15s -> 30s -> 60s -> 120s) so it NEVER interrupts
        // an active cluster model load or creates a start/restart loop.
        _selfHealSupervisor = new ProcessSelfHealSupervisor(
            unhealthyProbesBeforeHeal: 3,
            baseBackoff: TimeSpan.FromSeconds(15),
            maxBackoff: TimeSpan.FromSeconds(120),
            pollInterval: TimeSpan.FromSeconds(20));
        _selfHealSupervisor.RegisterTarget(new SelfHealTargetDefinition(
            name: "oflo-control-plane+engine",
            shouldSupervise: () =>
            {
                if (_ofloStore == null) return false;
                var cfg = _ofloStore.Load();
                if (!Domain.ControlPlaneRoleExtensions.FromOfloConfig(cfg).OwnsLocalInference()) return false;
                var ts = _poller?.Latest?.TrainingStatus;
                if (ts != null && (ts.ClusterTrainingActive
                    || string.Equals(ts.State, "running", StringComparison.OrdinalIgnoreCase)
                    || string.Equals(ts.State, "training", StringComparison.OrdinalIgnoreCase)))
                    return false;
                return true;
            },
            probeHealthyAsync: async ct =>
            {
                // Delegate health authoritatively to Rust control plane :11438 (zero Ollama :11434/api/tags probe)
                if (_clusterDaemonService != null)
                {
                    var snap = await _clusterDaemonService.ProbeControlSnapshotAsync(ct).ConfigureAwait(false);
                    if (snap != null)
                        return snap.Readiness is Domain.InferenceReadiness.Ready or Domain.InferenceReadiness.Loading or Domain.InferenceReadiness.TrainingLocked;
                }
                return await OfloControlClient.ProbeInferenceRouterHealthAsync("127.0.0.1", 11434, ct).ConfigureAwait(false);
            },
            healAsync: async ct =>
            {
                if (_clusterDaemonService != null && _ofloStore != null)
                {
                    await _clusterDaemonService.EnsureDaemonForRoleAsync(_ofloStore.Load(), ct).ConfigureAwait(false);
                }
                if (_controlClient != null && _ofloStore != null)
                {
                    var cfg = _ofloStore.Load();
                    int port = cfg.Cluster?.CoordinatorPort is >= 1024 and <= 65535
                        ? cfg.Cluster.CoordinatorPort
                        : ClusterConfigDto.DefaultCoordinatorPort;
                    string tok = _ofloStore.EnsureHostAuthToken();
                    var res = await _controlClient.EnsureEngineAsync("127.0.0.1", port, tok, ct, runMicroProbe: true).ConfigureAwait(false);
                    if (res.Ok && res.Data?.Ok == true)
                        return (true, string.IsNullOrWhiteSpace(res.Data.Message) ? "Recovered local inference via :11438 micro-probe." : res.Data.Message);
                }
                var srv = _poller?.HostServer;
                if (srv == null) return (false, "Control plane (:11438) unreachable.");
                bool ok = await srv.TryAutoRecoverInferenceAsync(ct, bypassBackoff: true).ConfigureAwait(false);
                return ok
                    ? (true, "Recovered local inference runtime (oflo-engine/jstack-router).")
                    : (false, "Local inference recovery did not pass health probe.");
            }));
        _selfHealSupervisor.Start();
    }

    public static bool IsCatastrophicException(Exception? ex)
    {
        return IsCatastrophicExceptionCore(ex, depth: 0);
    }

    private static bool IsCatastrophicExceptionCore(Exception? ex, int depth)
    {
        if (ex == null || depth > 8) return false;
        if (ex is OutOfMemoryException or StackOverflowException or AccessViolationException) return true;
        if (ex is AggregateException agg)
        {
            foreach (var inner in agg.InnerExceptions)
            {
                if (IsCatastrophicExceptionCore(inner, depth + 1)) return true;
            }
        }
        return IsCatastrophicExceptionCore(ex.InnerException, depth + 1);
    }

    public static void AppendCrashLogEntry(string logPath, string source, Exception? ex, bool isTerminating, object? rawObject = null)
    {
        if (string.IsNullOrWhiteSpace(logPath)) return;
        try
        {
            lock (CrashLogLock)
            {
                string? dir = Path.GetDirectoryName(logPath);
                if (!string.IsNullOrWhiteSpace(dir))
                    Directory.CreateDirectory(dir);

                var fi = new FileInfo(logPath);
                if (fi.Exists && fi.Length >= MaxCrashLogBytes)
                {
                    string existing = File.ReadAllText(logPath, Encoding.UTF8);
                    int keepChars = Math.Min(existing.Length, 200_000);
                    int start = existing.Length - keepChars;
                    int nl = existing.IndexOf('\n', start);
                    if (nl > start && nl + 1 < existing.Length)
                        start = nl + 1;
                    File.WriteAllText(logPath, "[truncated older crash entries]\n" + existing.Substring(start), new UTF8Encoding(false));
                }

                var sb = new StringBuilder();
                sb.AppendLine("================================================================");
                sb.AppendLine($"timestamp_utc: {DateTimeOffset.UtcNow:o}");
                sb.AppendLine($"source: {source}");
                sb.AppendLine($"terminating: {isTerminating}");
                sb.AppendLine($"process_id: {Environment.ProcessId}");
                sb.AppendLine($"os: {Environment.OSVersion}");
                sb.AppendLine($"clr: {Environment.Version}");
                if (ex != null)
                {
                    sb.AppendLine($"exception_type: {ex.GetType().FullName}");
                    sb.AppendLine($"message: {ex.Message}");
                    sb.AppendLine("stack_trace:");
                    sb.AppendLine(ex.ToString());
                }
                else if (rawObject != null)
                {
                    sb.AppendLine($"exception_object: {rawObject}");
                }
                File.AppendAllText(logPath, sb.ToString(), new UTF8Encoding(false));
            }
        }
        catch { }
    }

    private void SyncClusterDaemonForRole(OfloConfig cfg)
    {
        if (_clusterDaemonService == null) return;
        var role = Domain.ControlPlaneRoleExtensions.FromOfloConfig(cfg);
        if (Domain.ControlPlaneRoleExtensions.RunsLocalControlDaemon(role))
        {
            _ = Task.Run(() => _clusterDaemonService.EnsureDaemonForRoleAsync(cfg));
        }
        else
        {
            _clusterDaemonService.Stop();
        }
    }

    private void SyncLanDiscoveryForRole(OfloConfig cfg)
    {
        if (_lanDiscovery == null || _ofloStore == null) return;
        try
        {
            if (cfg.Role == OfloRole.Host || OfloConfigStore.IsClusterServer(cfg))
            {
                _lanDiscovery.StopClientListener();
                if (!_lanDiscovery.IsHostBeaconing)
                {
                    _lanDiscovery.StartHostBeacon(_ofloStore, () =>
                    {
                        var snap = _poller?.Latest;
                        var cur = _ofloStore.Load();
                        string gpuName = snap?.Gpu?.Available == true ? snap.Gpu.Name : "";
                        int vramMb = snap?.Gpu?.Available == true ? (int)Math.Min(int.MaxValue, snap.Gpu.VramTotalMb) : 0;
                        string model = !string.IsNullOrWhiteSpace(cur.ActiveModel.Tag) ? cur.ActiveModel.Tag : "";
                        int slots = Math.Clamp(cur.Slots.ResolvedCount > 0 ? cur.Slots.ResolvedCount : (snap?.MaxSlots ?? 4), 1, 8);
                        bool pairingOpen = _pairingManager?.IsPairingOpen == true;
                        return (gpuName, vramMb, model, slots, pairingOpen);
                    });
                }
            }
            else if (cfg.Role == OfloRole.Client || OfloConfigStore.IsClusterConsumerHost(cfg))
            {
                _lanDiscovery.StopHostBeacon();
                if (!_lanDiscovery.IsClientListening)
                {
                    _lanDiscovery.StartClientListener(() =>
                    {
                        var cur = _ofloStore.Load();
                        return (OfloConfigStore.AllowsWiredLinkLocal(cur), OfloConfigStore.IsEthernetOnlyMode(cur));
                    });
                }
            }
            else
            {
                _lanDiscovery.Stop();
            }
        }
        catch { }
    }

    private static string? ParseArgValue(string[] args, string flag)
    {
        for (int i = 0; i < args.Length; i++)
        {
            string a = args[i] ?? "";
            if (a.Equals(flag, StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                return args[i + 1];
            if (a.StartsWith(flag + "=", StringComparison.OrdinalIgnoreCase))
                return a.Substring(flag.Length + 1);
        }
        return null;
    }

    /// <summary>
    /// Fast, 100% headless update verification (--verify-update) run by AutoUpdateService before
    /// replacing a running Oflo.exe. Validates single-file extraction, native Rust ABI, config/routing,
    /// and LanStatsServer on an ephemeral port (port 0) with zero WPF window creation so it never hangs
    /// or fails on headless, locked, or RDP-disconnected Server PCs.
    /// </summary>
    private async Task RunVerifyUpdateAsync()
    {
        string tempRoot = Path.Combine(Path.GetTempPath(), $"oflo-verifyupd-{Guid.NewGuid():N}");
        string stateDir = Path.Combine(tempRoot, "state");
        Directory.CreateDirectory(stateDir);
        try
        {
            var ofloStore = new OfloConfigStore(stateDir);
            var store = new TelemetryStore(stateDir);
            using var srv = new LanStatsServer(
                store,
                port: 0,
                enableBackgroundServices: false,
                ofloConfigStore: ofloStore);
            srv.Start();
            if (!srv.IsRunning || srv.BoundPort <= 0)
            {
                Console.Error.WriteLine("Oflo --verify-update failed: LanStatsServer did not bind ephemeral port.");
                Environment.Exit(2);
                return;
            }

            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(5) };
            var infoJson = await http.GetStringAsync($"http://127.0.0.1:{srv.BoundPort}/oflo/info");
            if (!infoJson.Contains("\"appVersion\":", StringComparison.OrdinalIgnoreCase))
            {
                Console.Error.WriteLine("Oflo --verify-update failed: /oflo/info missing appVersion.");
                Environment.Exit(3);
                return;
            }

            NativeGraphEngine.EnsureInitialized();
            if (!NativeGraphEngine.IsAvailable || NativeGraphEngine.AbiVersion != NativeGraphEngine.ExpectedAbiVersion)
            {
                Console.Error.WriteLine($"Oflo --verify-update failed: native engine unavailable ({NativeGraphEngine.LastLoadError}).");
                Environment.Exit(6);
                return;
            }

            Environment.Exit(0);
        }
        catch (Exception ex)
        {
            try { Console.Error.WriteLine($"Oflo --verify-update exception: {ex}"); } catch { }
            Environment.Exit(1);
        }
        finally
        {
            try { if (Directory.Exists(tempRoot)) Directory.Delete(tempRoot, recursive: true); } catch { }
        }
    }

    private async Task RunSelfTestAsync()
    {
        string tempRoot = Path.Combine(Path.GetTempPath(), $"oflo-selftest-{Guid.NewGuid():N}");
        string stateDir = Path.Combine(tempRoot, "state");
        Directory.CreateDirectory(stateDir);
        try
        {
            var ofloStore = new OfloConfigStore(stateDir);
            var modelCatalog = new Domain.GgufModelCatalog(ofloStore);
            var engineOrch = new EngineOrchestratorService(ofloStore, modelCatalog);
            var pairingMgr = new LanPairingManager(ofloStore);
            var harnessReg = new HarnessRegistryService(ofloStore);
            var trainOrch = new TrainingOrchestratorService(ofloStore, () => 24.0);
            using var controlClient = new OfloControlClient(ofloStore);
            using var lanDisc = new LanDiscoveryService();

            var store = new TelemetryStore(stateDir);
            using var srv = new LanStatsServer(
                store,
                port: 0,
                enableBackgroundServices: false,
                ofloConfigStore: ofloStore,
                pairingManager: pairingMgr,
                modelCatalog: modelCatalog,
                engineOrchestrator: engineOrch);
            srv.TrainingAdvisorOverride = trainOrch.ComputeRecommendationForConfig;
            srv.TrainingApplyOverride = trainOrch.ApplySelectionLocal;
            srv.Start();
            await Task.Delay(250);
            int stPort = srv.BoundPort;
            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(5) };
            var json = await http.GetStringAsync($"http://127.0.0.1:{stPort}/stats");
            if (!json.Contains("\"maxSlots\":"))
            {
                Environment.Exit(2);
                return;
            }
            var lhJson = await http.GetStringAsync($"http://127.0.0.1:{stPort}/train/loss-history");
            if (!lhJson.Contains("\"sessions\""))
            {
                Environment.Exit(3);
                return;
            }
            var smJson = await http.GetStringAsync($"http://127.0.0.1:{stPort}/server-mode/status");
            var smSnap = ServerModeController.ParseStateJson(smJson);
            if (smSnap.ParsedPhase == ServerModePhase.Unknown)
            {
                Environment.Exit(5);
                return;
            }

            // Exercise spring math convergence
            double p = 0, v = 0;
            bool settled = false;
            for (int i = 0; i < 400; i++)
            {
                var st = SpringSolver.Step(p, v, 100.0, 1.0 / 120.0, SpringSpec.UiDefault);
                p = st.Position; v = st.Velocity;
                if (st.IsSettled) { settled = true; break; }
            }
            if (!settled)
            {
                Environment.Exit(4);
                return;
            }

            // Exercise Rust native cdylib self-extraction & ABI v1 (Exit 6 on failure)
            NativeGraphEngine.EnsureInitialized();
            if (!NativeGraphEngine.IsAvailable || NativeGraphEngine.AbiVersion != NativeGraphEngine.ExpectedAbiVersion)
            {
                Environment.Exit(6);
                return;
            }
            string selfTestRepo = Path.Combine(tempRoot, "graph-repo");
            Directory.CreateDirectory(Path.Combine(selfTestRepo, "graphify-out"));
            File.WriteAllText(Path.Combine(selfTestRepo, "graphify-out", "graph.json"),
                "{\"nodes\":[{\"id\":\"n1\",\"label\":\"Main\",\"community\":1,\"community_name\":\"Core\",\"source_file\":\"Main.cs\"}],\"links\":[]}");
            using (var gh = NativeGraphEngine.OpenGraph(selfTestRepo))
            {
                if (gh == null) { Environment.Exit(6); return; }
                var proj = NativeGraphEngine.ProjectGraph(gh, new GraphProjectionRequestDto());
                if (!proj.Ok || proj.Status != "ready" || proj.Stats.TotalNodes != 1)
                {
                    Environment.Exit(6);
                    return;
                }
            }

            // Exercise Light, Dark, and HighContrast live theme swaps + all 5 views + 4 Settings tabs + pop-out window (Exit 7 on failure)
            try
            {
                ThemeManager.Instance.ApplyThemeOverrideForTest(AppAppearance.Light);
                ThemeManager.Instance.ApplyThemeOverrideForTest(AppAppearance.HighContrast);
                ThemeManager.Instance.ApplyThemeOverrideForTest(AppAppearance.Dark);
                ThemeManager.Instance.ApplyThemeOverrideForTest(null);

                using var poller = new StatsPoller(store, ofloStore, controlClient);
                poller.ConfigureHostServices(pairingMgr, modelCatalog, engineOrch, trainOrch.ComputeRecommendationForConfig, trainOrch.ApplySelectionLocal);
                var settingsStore = new SettingsStore(stateDir);
                var pricingService = new Domain.ModelPricingService(stateDir);
                using var pricingCatalog = new LiteLlmPricingCatalogService(pricingService);
                var envDiscovery = new EnvironmentDiscoveryService(ofloStore, harnessReg, ServerModeController);
                using var ghAuth = new GitHubAuthService(settingsStore)
                {
                    ProcessRunnerOverride = (_, _, _) => Task.FromResult((1, "", ""))
                };
                using var cloudCoord = new CloudTelemetryCoordinator(settingsStore, ofloConfigStore: ofloStore);
                using var ghCollector = new GitHubCollector(stateDir, authService: ghAuth);
                using var wfCoord = new JStackWorkflowCoordinator(poller, settingsStore, ofloConfigStore: ofloStore);

                _ofloStore = ofloStore;
                _controlClient = controlClient;
                _harnessRegistry = harnessReg;
                _trainingOrchestrator = trainOrch;
                _poller = poller;
                _settingsStore = settingsStore;
                _pricingService = pricingService;
                _pricingCatalog = pricingCatalog;
                _envDiscovery = envDiscovery;
                _githubAuth = ghAuth;

                var mw = new MainWindow(poller, settingsStore, cloudCoord, ghCollector, wfCoord);
                mw.ConfigureOflo(
                    ofloStore, lanDisc, pairingMgr, controlClient, harnessReg, modelCatalog, engineOrch, trainOrch,
                    () => 24576, envDiscovery, pricingService, pricingCatalog, ServerModeController, ghAuth);
                mw.NavigateTo(NavSection.Workflow);
                mw.NavigateTo(NavSection.Overview);
                mw.NavigateTo(NavSection.Local);
                mw.SetLocalSubView(LocalSubView.Training);
                mw.NavigateTo(NavSection.Cloud);
                mw.NavigateTo(NavSection.GitHub);
                mw.NavigateTo(NavSection.Workflow);
                mw.OpenSettings();
                mw.OpenSettings("network");
                mw.SelectSettingsTab("models");
                mw.SelectSettingsTab("harnesses");
                mw.SelectSettingsTab("training-server");
                mw.SelectSettingsTab("general");
                mw.SettingsModal.SetAdvancedMode(true, persist: false);
                mw.SelectSettingsTab("network");
                mw.SettingsModal.SetAdvancedMode(false, persist: false);
                mw.DismissSettings();

                var mb = new MiniBarWindow(poller, () => { }, cloudCoord);
                var lhw = new LossHistoryWindow(poller);

                mb.Close();
                lhw.Close();
                mw.Close();
            }
            catch (Exception ex)
            {
                try { Console.Error.WriteLine($"Oflo --self-test UI check failed: {ex}"); } catch { }
                Environment.Exit(7);
                return;
            }

            Environment.Exit(0);
        }
        catch (Exception ex)
        {
            var msg = $"[{DateTimeOffset.UtcNow:o}] Oflo --self-test failed:{Environment.NewLine}{ex}{Environment.NewLine}";
            try { Console.Error.WriteLine(msg); } catch { }
            Environment.Exit(1);
        }
        finally
        {
            try { if (Directory.Exists(tempRoot)) Directory.Delete(tempRoot, recursive: true); } catch { }
        }
    }

    private async Task RunCaptureUiAsync(string outputDir)
    {
        string captureRoot = CreateCleanCaptureRoot();
        string stateDir = Path.Combine(captureRoot, "state");
        string workspaceDir = Path.Combine(captureRoot, "workspace");
        string modelsDir = Path.Combine(captureRoot, "models");
        string trainDir = Path.Combine(captureRoot, "training");
        string homeDir = Path.Combine(captureRoot, "user");
        string appDataDir = Path.Combine(captureRoot, "roaming");
        string localAppDataDir = Path.Combine(captureRoot, "local");

        MainWindow? mw = null;
        try
        {
            Directory.CreateDirectory(outputDir);
            Directory.CreateDirectory(stateDir);
            Directory.CreateDirectory(workspaceDir);
            Directory.CreateDirectory(modelsDir);
            Directory.CreateDirectory(trainDir);
            Directory.CreateDirectory(homeDir);
            Directory.CreateDirectory(appDataDir);
            Directory.CreateDirectory(localAppDataDir);

            // Copy declarative contracts into isolated clean workspace so zero personal paths appear on screen
            string realRepoRoot = new OfloConfigStore(stateDir).ResolveRepoRoot();
            string srcHarnesses = Path.Combine(realRepoRoot, "harnesses.json");
            if (File.Exists(srcHarnesses))
                File.Copy(srcHarnesses, Path.Combine(workspaceDir, "harnesses.json"), overwrite: true);
            string srcPacks = Path.Combine(realRepoRoot, "local-aide", "training-staging", "training-packs.json");
            if (File.Exists(srcPacks))
            {
                string dstPacksDir = Path.Combine(workspaceDir, "local-aide", "training-staging");
                Directory.CreateDirectory(dstPacksDir);
                File.Copy(srcPacks, Path.Combine(dstPacksDir, "training-packs.json"), overwrite: true);
            }

            // Seed isolated GGUF fixtures so Models shows realistic selectable models & live VRAM math
            SeedCaptureGgufModels(modelsDir);

            // Seed isolated harness directories across 14-harness registry (multiple detected & connected)
            SeedCaptureHarnesses(homeDir, appDataDir, stateDir, workspaceDir);

            long vramMb = 24576;
            var ofloStore = new OfloConfigStore(stateDir, repoRootOverride: workspaceDir);
            var activeModel = new ActiveModelSelection(
                Tag: "gguf/qwen2.5-coder-14b-q4_k_m",
                Digest: "sha256:capture14b0000000000000000000000000000000000000000000000000001",
                Family: "qwen2",
                ParamSize: "14B",
                Quant: "Q4_K_M",
                SizeBytes: 8_990_000_000L,
                NativeContextLength: 32768,
                GgufPaths: Array.Empty<string>(),
                Capabilities: ModelCapabilityFlags.SafeDefault,
                EngineMode: "oflo-engine",
                Gguf: null);

            var captureSchedule = new TrainingScheduleConfig
            {
                Enabled = true,
                StartTimeLocal = "08:00",
                EndTimeLocal = "12:00",
                DaysOfWeek = new List<string> { "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun" },
                PauseOnActiveQuery = true
            };

            var initialCfg = OfloConfig.Default with
            {
                Role = OfloRole.Host,
                MachineName = "OFLO-GPU-01",
                ActiveModel = activeModel,
                Slots = new SlotConfig(SlotAllocationMode.Auto, 4, 4, 32768, 131072, "q8_0", VramFitStatus.FitsVram,
                    "24.0 GB VRAM - 8.4 GB model - 2.0 GB overhead = 13.60 GB KV; 4 slots @ 32k q8_0."),
                Training = new TrainingSelectionConfig(
                    TrainingMethod.Sft,
                    new List<DatasetPackSelection> { new("coding", 0.6), new("reasoning", 0.25), new("general", 0.15) },
                    "gguf/qwen2.5-coder-14b-q4_k_m",
                    activeModel.Digest,
                    null,
                    Schedule: captureSchedule,
                    AutoDatasetPacks: true,
                    AutoPackRationale: "Auto-selected 60% coding + 25% reasoning + 15% general from 142 recent local offload jobs."),
                GgufModelDirs = new List<string> { modelsDir },
                TrainingDir = trainDir,
                ConnectedHarnesses = new List<string> { "antigravity", "claude", "codex", "cursor", "vscode" }
            };
            ofloStore.Save(initialCfg, projectCompatFiles: false);

            var envMap = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
            {
                ["USERPROFILE"] = homeDir,
                ["APPDATA"] = appDataDir,
                ["LOCALAPPDATA"] = localAppDataDir,
                ["PATH"] = ""
            };

            var modelCatalog = new Domain.GgufModelCatalog(ofloStore) { ModelDirsOverride = new[] { modelsDir } };
            var engineOrch = new EngineOrchestratorService(ofloStore, modelCatalog);
            var pairingMgr = new LanPairingManager(ofloStore);
            pairingMgr.StartPairing();
            var harnessReg = new HarnessRegistryService(ofloStore, Path.Combine(workspaceDir, "harnesses.json"))
            {
                EnvVarOverride = k => envMap.TryGetValue(k, out string? v) ? v : null
            };
            var trainOrch = new TrainingOrchestratorService(ofloStore, () => vramMb / 1024.0);
            using var controlClient = new OfloControlClient(ofloStore);
            using var lanDisc = new LanDiscoveryService();

            var telemetryStore = new TelemetryStore(stateDir);
            using var poller = new StatsPoller(telemetryStore, ofloStore, controlClient);
            var settingsStore = new SettingsStore(stateDir);
            settingsStore.SaveSettings(AppSettings.Default with { ThemePreference = "dark" });
            settingsStore.SetProviderApiKey(CloudApiKeyProvider.Anthropic, "sk-ant-api03-capture-fixture-9f2c");
            settingsStore.SetProviderApiKey(CloudApiKeyProvider.Gemini, "AIzaSyCaptureFixtureKey000004b8d");
            settingsStore.SaveGitHubAuth("ghp_capture_token_0000000000000000", GitHubAuthMode.PersonalAccessToken, "oflo-dev");

            var pricingService = new Domain.ModelPricingService(stateDir);
            pricingService.IngestLiteLlmJson(
                "{\"claude-opus-4-6\":{\"input_cost_per_token\":0.000015,\"output_cost_per_token\":0.000075,\"cache_read_input_token_cost\":0.0000015}," +
                "\"claude-sonnet-4-6\":{\"input_cost_per_token\":0.000003,\"output_cost_per_token\":0.000015,\"cache_read_input_token_cost\":0.0000003}," +
                "\"gpt-5.3-codex\":{\"input_cost_per_token\":0.0000025,\"output_cost_per_token\":0.00001,\"cache_read_input_token_cost\":0.00000025}," +
                "\"gemini-2.5-pro\":{\"input_cost_per_token\":0.00000125,\"output_cost_per_token\":0.00001,\"cache_read_input_token_cost\":0.00000031}}",
                etag: "\"oflo-capture-etag\"",
                fetchedUtc: DateTimeOffset.UtcNow.AddMinutes(-18),
                persist: true);
            using var pricingCatalog = new LiteLlmPricingCatalogService(pricingService);
            var envDiscovery = new EnvironmentDiscoveryService(ofloStore, harnessReg, ServerModeController);
            using var ghAuth = new GitHubAuthService(settingsStore)
            {
                ProcessRunnerOverride = (_, _, _) => Task.FromResult((1, "", ""))
            };
            using var cloudCoord = new CloudTelemetryCoordinator(settingsStore, ofloConfigStore: ofloStore);
            using var ghCollector = new GitHubCollector(stateDir, authService: ghAuth);
            using var wfCoord = new JStackWorkflowCoordinator(poller, settingsStore, ofloConfigStore: ofloStore);

            // Wire App.Instance properties to isolated capture services (zero access to real user files)
            _ofloStore = ofloStore;
            _controlClient = controlClient;
            _harnessRegistry = harnessReg;
            _trainingOrchestrator = trainOrch;
            _poller = poller;
            _settingsStore = settingsStore;
            _pricingService = pricingService;
            _pricingCatalog = pricingCatalog;
            _envDiscovery = envDiscovery;
            _githubAuth = ghAuth;

            var captureServerMode = BuildCaptureServerModeSnapshot();

            mw = new MainWindow(poller, settingsStore, cloudCoord, ghCollector, wfCoord);
            mw.ConfigureOflo(
                ofloStore, lanDisc, pairingMgr, controlClient, harnessReg, modelCatalog, engineOrch, trainOrch,
                () => vramMb, envDiscovery, pricingService, pricingCatalog, ServerModeController, ghAuth);
            mw.SettingsModal.SetCaptureDiscoveryOverride(_ => BuildCaptureDiscoveryReport());
            mw.SettingsModal.NetworkClusterPanel.Configure(
                configStore: ofloStore,
                controlClient: controlClient,
                daemonService: null,
                discoveryService: lanDisc,
                pairingManager: pairingMgr,
                engineOrchestrator: engineOrch);
            mw.SettingsModal.ServerPanel.Configure(
                configStore: ofloStore,
                controlClient: controlClient,
                serverModeController: ServerModeController,
                statusOverrideAsync: _ => Task.FromResult<ServerModeSnapshot?>(captureServerMode));

            var sampleSnap = BuildCaptureSnapshot(vramMb, captureServerMode);
            var sampleCloudSnap = BuildCaptureCloudSnapshot();
            var sampleGhSignedIn = BuildCaptureGitHubSnapshot();

            mw.ApplySnapshotForRender(sampleSnap);
            mw.RenderWorkflowForCapture(BuildCaptureWorkflowFleet(vramMb));
            mw.RenderCloudAndGitHubForCapture(sampleCloudSnap, sampleGhSignedIn);

            ofloStore.Save(initialCfg with { GgufModelDirs = new List<string> { modelsDir }, TrainingDir = trainDir }, projectCompatFiles: false);

            mw.WindowStyle = WindowStyle.None;
            mw.ResizeMode = ResizeMode.NoResize;
            mw.Width = 1280;
            mw.Height = 800;
            mw.WindowStartupLocation = WindowStartupLocation.Manual;
            mw.Left = -20000;
            mw.Top = -20000;
            mw.ShowInTaskbar = false;
            mw.ShowActivated = false;
            ThemeManager.Instance.SetHeadlessCaptureMode(true);
            mw.Show();

            // 1. Workflow View — Floating Liquid Glass Sidebar & Vector Icons (Dark Glass)
            ThemeManager.Instance.ApplyReduceTransparencyOverrideForTest(false);
            ThemeManager.Instance.ApplyThemeOverrideForTest(AppAppearance.Dark);
            mw.NavigateTo(NavSection.Workflow);
            await Task.Delay(180);
            await CaptureWindowPngAsync(mw, Path.Combine(outputDir, "01-workflow-dark-glass.png"));

            // 2. Overview View (Dark Glass)
            mw.NavigateTo(NavSection.Overview);
            await Task.Delay(180);
            await CaptureWindowPngAsync(mw, Path.Combine(outputDir, "02-overview-dark-glass.png"));

            // 3. Local Inference View (Dark Glass)
            mw.NavigateTo(NavSection.Local);
            mw.SetLocalSubView(LocalSubView.Inference);
            await Task.Delay(180);
            await CaptureWindowPngAsync(mw, Path.Combine(outputDir, "03-local-inference-dark-glass.png"));

            // 4. Local Training View (Dark Glass)
            mw.SetLocalSubView(LocalSubView.Training);
            await Task.Delay(250);
            await CaptureWindowPngAsync(mw, Path.Combine(outputDir, "04-local-training-dark-glass.png"));

            // 5. Cloud Usage View (Dark Glass)
            mw.NavigateTo(NavSection.Cloud);
            await Task.Delay(180);
            await CaptureWindowPngAsync(mw, Path.Combine(outputDir, "05-cloud-dark-glass.png"));

            // 6. GitHub View (Dark Glass)
            mw.NavigateTo(NavSection.GitHub);
            await Task.Delay(180);
            await CaptureWindowPngAsync(mw, Path.Combine(outputDir, "06-github-dark-glass.png"));

            // 7. Workflow View (Light Glass)
            mw.NavigateTo(NavSection.Workflow);
            ThemeManager.Instance.ApplyThemeOverrideForTest(AppAppearance.Light);
            await Task.Delay(180);
            await CaptureWindowPngAsync(mw, Path.Combine(outputDir, "07-workflow-light-glass.png"));

            // 8. Workflow View (Dark Reduce Transparency)
            ThemeManager.Instance.ApplyThemeOverrideForTest(AppAppearance.Dark);
            ThemeManager.Instance.ApplyReduceTransparencyOverrideForTest(true);
            await Task.Delay(150);
            await CaptureWindowPngAsync(mw, Path.Combine(outputDir, "08-workflow-dark-reduced-transparency.png"));

            // 9. Workflow View (Light Reduce Transparency)
            ThemeManager.Instance.ApplyThemeOverrideForTest(AppAppearance.Light);
            await Task.Delay(150);
            await CaptureWindowPngAsync(mw, Path.Combine(outputDir, "09-workflow-light-reduced-transparency.png"));

            // 10. Workflow View — Collapsed Floating Sidebar (Dark Glass)
            ThemeManager.Instance.ApplyReduceTransparencyOverrideForTest(false);
            ThemeManager.Instance.ApplyThemeOverrideForTest(AppAppearance.Dark);
            mw.SetSidebarCollapsedForCapture(true);
            await Task.Delay(150);
            await CaptureWindowPngAsync(mw, Path.Combine(outputDir, "10-workflow-collapsed-sidebar-dark.png"));
            mw.SetSidebarCollapsedForCapture(false);

            // 11. Settings -> General (Basic, Dark Glass)
            mw.OpenSettings("general");
            mw.SettingsModal.SetAdvancedMode(false, persist: false);
            mw.SnapSettingsAnimationsImmediate();
            await Task.Delay(200);
            await CaptureWindowPngAsync(mw, Path.Combine(outputDir, "11-settings-general-basic-dark.png"));

            // 12. Settings -> General (Advanced, Dark Glass)
            mw.SettingsModal.SetAdvancedMode(true, persist: false);
            mw.SnapSettingsAnimationsImmediate();
            await Task.Delay(200);
            await CaptureWindowPngAsync(mw, Path.Combine(outputDir, "12-settings-general-advanced-dark.png"));

            // 13. Settings -> Models (Basic: Routing + Context Window with non-recommended tradeoff callout, Dark Glass)
            var captureRemoteModels = BuildCaptureRemoteModels(vramMb);
            ofloStore.Save(initialCfg with
            {
                Role = OfloRole.Host,
                Routing = new RoutingPolicyConfig { Mode = "aggressive", AutoEscalateOnFailure = true },
                Slots = SlotConfig.DefaultAuto with { ContextMode = ContextWindowMode.Manual, ManualContextTokens = 65536, KvCacheType = "auto", ResolvedKvCacheType = "q8_0" },
                GgufModelDirs = new List<string> { modelsDir },
                TrainingDir = trainDir
            }, projectCompatFiles: false);
            mw.SettingsModal.EnginePanel.Configure(
                configStore: ofloStore,
                catalog: modelCatalog,
                orchestrator: engineOrch,
                controlClient: controlClient,
                gpuVramMbProvider: () => vramMb);
            mw.SettingsModal.SetAdvancedMode(false, persist: false);
            mw.SelectSettingsTab("models");
            mw.SnapSettingsAnimationsImmediate();
            await Task.Delay(300);
            await CaptureWindowPngAsync(mw, Path.Combine(outputDir, "13-settings-models-basic-dark.png"));

            // 14. Settings -> Models (Advanced: Auto/Manual KV Cache + Slot Allocation + Tradeoffs, Dark Glass)
            ofloStore.Save(ofloStore.Load() with
            {
                Slots = SlotConfig.DefaultAuto with { Mode = SlotAllocationMode.Manual, ManualCount = 6, KvCacheType = "f16", ResolvedKvCacheType = "f16", ContextMode = ContextWindowMode.Manual, ManualContextTokens = 65536 }
            }, projectCompatFiles: false);
            mw.SettingsModal.SetAdvancedMode(true, persist: false);
            mw.SettingsModal.EnginePanel.RefreshView();
            mw.SnapSettingsAnimationsImmediate();
            await Task.Delay(300);
            await CaptureWindowPngAsync(mw, Path.Combine(outputDir, "14-settings-models-advanced-dark.png"));

            // 15. Settings -> Network & Cluster (Basic Main Server + Multi-Node Pool + Wi-Fi Tradeoff Callout, Dark Glass)
            ofloStore.Save(initialCfg with
            {
                Role = OfloRole.Cluster,
                NetworkLinkMode = ClusterNetworkLinkMode.Wifi,
                Cluster = ClusterConfigDto.Default with
                {
                    Enabled = true,
                    NodeMode = ClusterMachineRole.Server,
                    IsCoordinator = true,
                    NetworkLinkMode = ClusterNetworkLinkMode.Wifi,
                    TransportMode = ClusterTransportMode.WifiLan
                },
                GgufModelDirs = new List<string> { modelsDir },
                TrainingDir = trainDir
            }, projectCompatFiles: false);
            mw.SettingsModal.SetAdvancedMode(false, persist: false);
            mw.SelectSettingsTab("network");
            mw.SnapSettingsAnimationsImmediate();
            await Task.Delay(250);
            await CaptureWindowPngAsync(mw, Path.Combine(outputDir, "15-settings-network-basic-dark.png"));

            // 16. Settings -> Network & Cluster (Advanced: Transport Policy, Storage, Auto-Engine flags, Roofline, Dark Glass)
            mw.SettingsModal.SetAdvancedMode(true, persist: false);
            mw.SnapSettingsAnimationsImmediate();
            await Task.Delay(250);
            await CaptureWindowPngAsync(mw, Path.Combine(outputDir, "16-settings-network-advanced-dark.png"));

            // 17. Settings -> Harnesses (Basic, Dark Glass)
            ofloStore.Save(ofloStore.Load() with
            {
                ConnectedHarnesses = new List<string> { "antigravity", "codex", "cursor", "vscode" },
                OptedOutHarnesses = new List<string> { "claude" }
            }, projectCompatFiles: false);
            mw.SettingsModal.SetAdvancedMode(false, persist: false);
            mw.SelectSettingsTab("harnesses");
            mw.SnapSettingsAnimationsImmediate();
            await Task.Delay(200);
            await CaptureWindowPngAsync(mw, Path.Combine(outputDir, "17-settings-harnesses-dark.png"));

            // 18. Settings -> Training & Server (Basic, Dark Glass)
            mw.SelectSettingsTab("training-server");
            mw.SettingsModal.ServerPanel.ApplyCaptureSnapshot(captureServerMode, "Discrete GPU (24 GB)", pairedClients: 1);
            mw.SnapSettingsAnimationsImmediate();
            await Task.Delay(250);
            await CaptureWindowPngAsync(mw, Path.Combine(outputDir, "18-settings-training-server-dark.png"));

            // 19. Settings -> Network & Cluster (Light Glass)
            ThemeManager.Instance.ApplyThemeOverrideForTest(AppAppearance.Light);
            mw.SelectSettingsTab("network");
            mw.SnapSettingsAnimationsImmediate();
            await Task.Delay(200);
            await CaptureWindowPngAsync(mw, Path.Combine(outputDir, "19-settings-network-light-glass.png"));

            // 20. MiniBarWindow floating glass capsule (Dark Glass)
            mw.DismissSettings();
            ThemeManager.Instance.ApplyThemeOverrideForTest(AppAppearance.Dark);
            var mb = new MiniBarWindow(poller, () => { }, cloudCoord)
            {
                Left = -20000,
                Top = -20000,
                ShowActivated = false
            };
            mb.Show();
            await Task.Delay(150);
            await CaptureWindowPngAsync(mb, Path.Combine(outputDir, "20-minibar-dark-glass.png"));
            mb.Close();

            // 21. LossHistoryWindow (Dark Glass)
            var lhw = new LossHistoryWindow(poller)
            {
                WindowStyle = WindowStyle.None,
                ResizeMode = ResizeMode.NoResize,
                Width = 1080,
                Height = 680,
                WindowStartupLocation = WindowStartupLocation.Manual,
                Left = -20000,
                Top = -20000,
                ShowInTaskbar = false,
                ShowActivated = false
            };
            lhw.Show();
            await Task.Delay(200);
            await CaptureWindowPngAsync(lhw, Path.Combine(outputDir, "21-losshistory-dark-glass.png"));
            lhw.Close();

            ThemeManager.Instance.ApplyReduceTransparencyOverrideForTest(null);
            ThemeManager.Instance.ApplyThemeOverrideForTest(null);
            ThemeManager.Instance.SetHeadlessCaptureMode(false);
            mw.Close();
            mw = null;
            Environment.Exit(0);
        }
        catch (Exception ex)
        {
            try { Console.Error.WriteLine($"Oflo --capture-ui failed: {ex}"); } catch { }
            Environment.Exit(1);
        }
        finally
        {
            _ofloStore = null;
            _controlClient = null;
            _harnessRegistry = null;
            _trainingOrchestrator = null;
            _poller = null;
            _settingsStore = null;
            _pricingService = null;
            _pricingCatalog = null;
            _envDiscovery = null;
            _githubAuth = null;
            try { mw?.Close(); } catch { }
            try { if (Directory.Exists(captureRoot)) Directory.Delete(captureRoot, recursive: true); } catch { }
        }
    }

    private static string CreateCleanCaptureRoot()
    {
        string id = Guid.NewGuid().ToString("N").Substring(0, 8);
        string publicCandidate = Path.Combine(@"C:\Users\Public", "OfloCapture", id);
        try
        {
            Directory.CreateDirectory(publicCandidate);
            return publicCandidate;
        }
        catch
        {
            string fallback = Path.Combine(Path.GetTempPath(), $"oflo-capture-{id}");
            Directory.CreateDirectory(fallback);
            return fallback;
        }
    }

    private static void SeedCaptureGgufModels(string modelsDir)
    {
        Directory.CreateDirectory(modelsDir);
        var specs = new[]
        {
            ("qwen2.5-coder-14b-q4_k_m.gguf", "qwen2"),
            ("qwen2.5-32b-q4_k_m.gguf", "qwen2"),
            ("llama3.2-3b-q4_k_m.gguf", "llama")
        };

        foreach (var (fileName, arch) in specs)
        {
            using var fs = File.Create(Path.Combine(modelsDir, fileName));
            using var bw = new BinaryWriter(fs);
            bw.Write(0x46554747u); // GGUF
            bw.Write(3u);
            bw.Write(1UL);
            bw.Write(1UL);
            byte[] k = Encoding.UTF8.GetBytes("general.architecture");
            bw.Write((ulong)k.Length);
            bw.Write(k);
            bw.Write(8u);
            byte[] v = Encoding.UTF8.GetBytes(arch);
            bw.Write((ulong)v.Length);
            bw.Write(v);
            byte[] t = Encoding.UTF8.GetBytes("blk.0.attn_k.weight");
            bw.Write((ulong)t.Length);
            bw.Write(t);
            bw.Write(1u);
            bw.Write(16UL);
            bw.Write(0u);
            bw.Write(0UL);
        }
    }

    private static void SeedCaptureHarnesses(string homeDir, string appDataDir, string stateDir, string workspaceDir)
    {
        // Detected: Antigravity, Cursor (connected), Claude Code (connected), Codex CLI (connected), VS Code (connected), Windsurf
        Directory.CreateDirectory(Path.Combine(homeDir, ".gemini", "antigravity"));
        Directory.CreateDirectory(Path.Combine(homeDir, ".gemini", "config", "plugins", "jstack"));
        Directory.CreateDirectory(Path.Combine(homeDir, ".cursor"));
        Directory.CreateDirectory(Path.Combine(homeDir, ".claude"));
        Directory.CreateDirectory(Path.Combine(homeDir, ".codex"));
        Directory.CreateDirectory(Path.Combine(appDataDir, "Code", "User"));
        Directory.CreateDirectory(Path.Combine(homeDir, ".codeium", "windsurf"));

        string mcpScript = Path.Combine(workspaceDir, "local-aide", "scripts", "local-aide-mcp.mjs");
        string stdMcp = JsonSerializer.Serialize(new
        {
            mcpServers = new Dictionary<string, object>
            {
                ["local-aide"] = new { command = @"C:\Program Files\nodejs\node.exe", args = new[] { mcpScript } }
            }
        }, new JsonSerializerOptions { WriteIndented = true });

        File.WriteAllText(Path.Combine(homeDir, ".gemini", "config", "plugins", "jstack", "mcp_config.json"), stdMcp, new UTF8Encoding(false));
        File.WriteAllText(Path.Combine(homeDir, ".cursor", "mcp.json"), stdMcp, new UTF8Encoding(false));
        File.WriteAllText(Path.Combine(homeDir, ".claude.json"), stdMcp, new UTF8Encoding(false));
        File.WriteAllText(
            Path.Combine(homeDir, ".codex", "config.toml"),
            "# BEGIN OFLO MANAGED\n[mcp_servers.\"local-aide\"]\ncommand = \"C:\\\\Program Files\\\\nodejs\\\\node.exe\"\n# END OFLO MANAGED\n",
            new UTF8Encoding(false));

        string vscodeMcp = JsonSerializer.Serialize(new
        {
            servers = new Dictionary<string, object>
            {
                ["local-aide"] = new
                {
                    type = "stdio",
                    command = @"C:\Program Files\nodejs\node.exe",
                    args = new[] { mcpScript },
                    env = new Dictionary<string, string>
                    {
                        ["LOCAL_AIDE_PLATFORM"] = "vscode",
                        ["LOCAL_AIDE_STATE_DIR"] = stateDir,
                        ["OFLO_HOST"] = "127.0.0.1"
                    }
                }
            }
        }, new JsonSerializerOptions { WriteIndented = true });
        File.WriteAllText(Path.Combine(appDataDir, "Code", "User", "mcp.json"), vscodeMcp, new UTF8Encoding(false));
    }

    private static List<OllamaModelDescriptor> BuildCaptureRemoteModels(long vramMb)
    {
        var specs = new (string Tag, string Family, string Params, string Quant, long SizeBytes, int Ctx)[]
        {
            ("qwen2.5-coder:14b", "qwen2", "14B", "Q4_K_M", 8_990_000_000L, 32768),
            ("qwen2.5-coder:32b", "qwen2", "32B", "Q4_K_M", 19_800_000_000L, 32768),
            ("qwen2.5-coder:7b", "qwen2", "7B", "Q4_K_M", 4_680_000_000L, 32768),
            ("qwen2.5:14b", "qwen2", "14B", "Q4_K_M", 9_000_000_000L, 32768),
            ("qwen2.5:32b", "qwen2", "32B", "Q4_K_M", 19_800_000_000L, 32768),
            ("qwen3:8b", "qwen3", "8B", "Q4_K_M", 5_200_000_000L, 40960),
            ("qwen3:14b", "qwen3", "14B", "Q4_K_M", 9_300_000_000L, 40960),
            ("qwen3:32b", "qwen3", "32B", "Q4_K_M", 20_200_000_000L, 40960),
            ("deepseek-r1:14b", "qwen2", "14B", "Q4_K_M", 8_980_000_000L, 65536),
            ("deepseek-r1:32b", "qwen2", "32B", "Q4_K_M", 19_850_000_000L, 65536),
            ("deepseek-coder-v2:16b", "deepseek2", "16B", "Q4_0", 8_900_000_000L, 32768),
            ("llama3.3:70b", "llama", "70B", "Q4_K_M", 42_500_000_000L, 131072),
            ("llama3.2:3b", "llama", "3B", "Q4_K_M", 2_020_000_000L, 131072),
            ("llama3.1:8b", "llama", "8B", "Q4_K_M", 4_920_000_000L, 131072),
            ("gemma3:12b", "gemma3", "12B", "Q4_K_M", 8_150_000_000L, 131072),
            ("gemma3:27b", "gemma3", "27B", "Q4_K_M", 17_400_000_000L, 131072),
            ("mistral-small:24b", "llama", "24B", "Q4_K_M", 14_300_000_000L, 32768),
            ("codestral:22b", "llama", "22B", "Q4_0", 12_600_000_000L, 32768),
            ("devstral:24b", "llama", "24B", "Q4_K_M", 14_330_000_000L, 131072),
            ("phi4:14b", "phi3", "14B", "Q4_K_M", 9_050_000_000L, 16384),
            ("phi4-mini:3.8b", "phi3", "3.8B", "Q4_K_M", 2_490_000_000L, 131072),
            ("starcoder2:15b", "starcoder2", "15B", "Q4_0", 9_090_000_000L, 16384),
            ("command-r:35b", "command-r", "35B", "Q4_0", 20_400_000_000L, 131072),
            ("nomic-embed-text:latest", "nomic-bert", "137M", "F16", 274_000_000L, 8192),
            ("bge-m3:latest", "bert", "567M", "F16", 1_160_000_000L, 8192)
        };

        var list = new List<OllamaModelDescriptor>(specs.Length);
        for (int i = 0; i < specs.Length; i++)
        {
            var s = specs[i];
            string digest = $"sha256:capture{i:0000}" + new string('a', 53);
            var fit = Domain.StrataPlanClient.BuildPreviewSlotConfig(s.SizeBytes, null, vramMb, mode: SlotAllocationMode.Auto, manualCount: 4, kvCacheType: "q8_0");
            list.Add(new OllamaModelDescriptor(
                s.Tag, digest, s.Family, s.Params, s.Quant, s.SizeBytes, s.Ctx,
                Array.Empty<string>(), Array.Empty<string>(),
                ModelCapabilityFlags.SafeDefault, null, fit));
        }
        return list;
    }

    private static ServerModeSnapshot BuildCaptureServerModeSnapshot()
    {
        return new ServerModeSnapshot
        {
            SchemaVersion = 2,
            Phase = nameof(ServerModePhase.ServerModeSafe),
            Enabled = true,
            ActiveProfile = "Medium",
            ActiveLevel = "medium",
            BootTierApplied = false,
            RebootPending = false,
            RebootSafe = true,
            MachineName = "OFLO-GPU-01",
            HelperInstalled = true,
            RamReclaimedMb = 3840,
            BeforeRamUsedMb = 14200,
            AfterRamUsedMb = 10360,
            CpuDeltaPct = -14.2,
            GpuVramFreedMb = 620,
            GpuVramTotalMb = 24576,
            GpuVramUsedMb = 11264,
            GpuVramFreeMb = 13312,
            GpuTempC = 59,
            GpuUtilPct = 46,
            RamTotalGb = 64.0,
            RamFreeGb = 46.8,
            PairedClientCount = 1,
            StoppedServiceCount = 9,
            TrimmedProcessCount = 12,
            ProcessesTrimmedCount = 12,
            ServicesSuspendedCount = 9,
            ActivePowerPlan = "Ultimate Performance",
            Summary = new ServerModeSummary
            {
                RamFreedMb = 3840,
                RamReclaimedMb = 3840,
                BeforeRamUsedMb = 14200,
                AfterRamUsedMb = 10360,
                CpuDeltaPct = -14.2,
                GpuVramFreedMb = 620,
                ProcessesTrimmedCount = 12,
                ServicesSuspendedCount = 9,
                ActivePowerPlan = "Ultimate Performance"
            }
        };
    }

    private static EnvironmentDiscoveryReport BuildCaptureDiscoveryReport()
    {
        return new EnvironmentDiscoveryReport(
            GeneratedUtc: DateTimeOffset.UtcNow,
            Items: new[]
            {
                new DiscoveredPathItem("antigravity_brain", "Antigravity Brain", @"%USERPROFILE%\.gemini\antigravity\brain", DiscoveryStatus.Verified, "Verified Antigravity transcripts directory"),
                new DiscoveredPathItem("graphify_python", "Graphify Python", @"%LOCALAPPDATA%\Offload\graphify\.venv\Scripts\python.exe", DiscoveryStatus.Verified, "Verified Python interpreter with graphify module"),
                new DiscoveredPathItem("gguf_models", "GGUF Model Directories", @"%LOCALAPPDATA%\Offload\models", DiscoveryStatus.Verified, "Auto-detected local GGUF model folders"),
                new DiscoveredPathItem("oflo_engine", "Native Oflo Engine", @"%LOCALAPPDATA%\Offload\bin", DiscoveryStatus.Verified, "oflo-engine, oflo-rpc, jstack-router, oflo-mcp & fatbins ready"),
                new DiscoveredPathItem("training_dir", "Training Directory", @"%USERPROFILE%\oflo\training", DiscoveryStatus.AutoDetected, "Directory exists (opt-in training venv)"),
                new DiscoveredPathItem("server_mode_toolkit", "GPU Server Mode Toolkit", @"%ProgramData%\OfloServerMode\bin", DiscoveryStatus.Verified, "Verified elevated helper & server-mode.ps1")
            },
            DetectedHarnessesCount: 6,
            ConnectedHarnessesCount: 5);
    }

    private static StatsSnapshot BuildCaptureSnapshot(long vramMb, ServerModeSnapshot serverMode)
    {
        return new StatsSnapshot
        {
            Source = "oflo-gpu-host",
            SourceKind = SnapshotSourceKind.Local,
            ServerHost = "OFLO-GPU-01",
            ServerOnline = true,
            ActiveSlots = 2,
            MaxSlots = 4,
            CurrentTps = 52.4,
            AvgTps = 48.1,
            PeakTps = 58.6,
            TpsHistory = Enumerable.Range(0, 48).Select(i => Math.Round(42.0 + 11.0 * Math.Sin(i * 0.22) + 4.5 * Math.Cos(i * 0.47) + (i / 48.0) * 6.0, 1)).ToList(),
            GpuHistory = Enumerable.Range(0, 48).Select(i => Math.Round(38.0 + 16.0 * Math.Sin(i * 0.18 + 0.5) + 6.0 * Math.Cos(i * 0.41), 1)).ToList(),
            VramHistory = Enumerable.Range(0, 48).Select(i => Math.Round(45.5 + 1.2 * Math.Sin(i * 0.12), 1)).ToList(),
            TotalCalls = 142,
            TotalTokensSaved = 1_640_000,
            TodayTokensSaved = 318_000,
            ConfigVersion = 4,
            Gpu = new GpuInfo
            {
                Available = true,
                Name = "Local GPU (24 GB)",
                UtilizationPct = 46,
                TempC = 59,
                VramUsedMb = 11264,
                VramTotalMb = (int)Math.Min(int.MaxValue, vramMb)
            },
            LoadedModels = new List<OllamaModelInfo>
            {
                new() { Name = "qwen2.5-coder:14b", SizeVramMb = 9200, ContextLength = 32768 }
            },
            ContributingNodes = new List<ContributingGpuNodeDto>
            {
                new()
                {
                    NodeId = "server-main",
                    MachineName = "OFLO-SERVER",
                    Role = "server",
                    GpuName = "Primary GPU (32 GB)",
                    VramTotalMb = 32768,
                    VramUsedMb = 14848,
                    UtilPct = 58,
                    Online = true,
                    IsLocalMachine = true,
                    WorkerPhase = "active",
                    AssignedInferenceRole = "backbone",
                    LinkClass = "ethernetDirect",
                    EstimatedBandwidthMbps = 1000,
                    ThroughputMetric = 52.4
                },
                new()
                {
                    NodeId = "host-workstation",
                    MachineName = "WORKSTATION-01",
                    Role = "host",
                    GpuName = "Worker GPU (16 GB)",
                    VramTotalMb = 16384,
                    VramUsedMb = 7168,
                    UtilPct = 34,
                    Online = true,
                    IsLocalMachine = false,
                    WorkerPhase = "active",
                    AssignedInferenceRole = "draft",
                    LinkClass = "lanWifi",
                    EstimatedBandwidthMbps = 860,
                    ThroughputMetric = 31.8
                }
            },
            TrainingStatus = new TrainingStatus
            {
                State = "idle",
                Stage = "ready",
                Method = "sft",
                Datasets = new List<string> { "coding", "reasoning", "general" },
                BaseModelTag = "qwen2.5-coder:14b",
                BaseModelLabel = "qwen2.5-coder:14b",
                ActiveVersion = "v2-sft",
                CompletedRounds = 2,
                LastScore = 86.4,
                BestLoss = 0.68,
                LastResult = "Ready for scheduled window (08:00-12:00)"
            },
            ServerMode = serverMode
        };
    }

    private static WorkflowFleetSnapshot BuildCaptureWorkflowFleet(long vramMb)
    {
        var allTab = new ChatTabDescriptor(
            ChatId: ChatTabDescriptor.FleetChatId,
            Host: ChatHostKind.Fleet,
            HostBadge: "ALL",
            Title: "ALL CHATS",
            Preview: "2 concurrent harnesses offloading",
            WorkspaceRoot: "",
            TranscriptPath: "",
            ParentConversationId: "",
            NestingDepth: 0,
            StepCount: 7,
            IsActive: true,
            IsOpenPresence: true,
            IsPinned: true,
            LastModifiedUtc: DateTimeOffset.UtcNow,
            AgentName: "oflo",
            ChildSubagents: Array.Empty<ChildSubagentNode>(),
            HarnessId: "fleet",
            AccentColorDark: "#F4F4F2",
            AccentColorLight: "#111114");

        var agTab = new ChatTabDescriptor(
            ChatId: "chat-ag-01",
            Host: ChatHostKind.Antigravity,
            HostBadge: "AG",
            Title: "Refactor router slots",
            Preview: "Offloading AST scans to S1",
            WorkspaceRoot: @"D:\workspace\oflo-app",
            TranscriptPath: @"%USERPROFILE%\.gemini\antigravity\brain\chat-ag-01\transcript.jsonl",
            ParentConversationId: "",
            NestingDepth: 0,
            StepCount: 4,
            IsActive: true,
            IsOpenPresence: true,
            IsPinned: false,
            LastModifiedUtc: DateTimeOffset.UtcNow,
            AgentName: "antigravity",
            ChildSubagents: Array.Empty<ChildSubagentNode>(),
            HarnessId: "antigravity",
            AccentColorDark: "#4DA6FF",
            AccentColorLight: "#0057B8");

        var ccTab = new ChatTabDescriptor(
            ChatId: "chat-cc-02",
            Host: ChatHostKind.ClaudeCode,
            HostBadge: "CC",
            Title: "Add pricing catalog tests",
            Preview: "Running test triage on S2",
            WorkspaceRoot: @"D:\workspace\api-core",
            TranscriptPath: @"%USERPROFILE%\.claude\projects\api-core\chat-cc-02.jsonl",
            ParentConversationId: "",
            NestingDepth: 0,
            StepCount: 3,
            IsActive: true,
            IsOpenPresence: true,
            IsPinned: false,
            LastModifiedUtc: DateTimeOffset.UtcNow.AddSeconds(-8),
            AgentName: "claude",
            ChildSubagents: Array.Empty<ChildSubagentNode>(),
            HarnessId: "claude",
            AccentColorDark: "#FF9E5E",
            AccentColorLight: "#B34700");

        var supervisor = new SupervisorRailState(
            TotalHookBlocks: 22,
            BlocksByHook: new Dictionary<string, long> { ["guard-read"] = 14, ["guard-cmd"] = 8 },
            LastHookBlock: new HookBlockSummaryDto
            {
                Hook = "guard-read",
                Tool = "read_file",
                Reason = "Offloaded large source read to local GPU"
            },
            LastHookAgeSec: 38,
            LocalAideCircuit: new CircuitBreakerDto { State = "closed" },
            TrainingLockout: false,
            QuietHoursLockout: false,
            ServerOnline: true,
            ServerHost: "OFLO-GPU-01",
            ActiveLoraVersion: "v2-sft",
            TrainingState: "idle",
            RejectionStreak: "0/3",
            GpuSummary: $"GPU 46% · 59°C · 11.0/{vramMb / 1024.0:0.#}GB",
            RouterQueueDepth: 0,
            ToolCacheFiles: 41,
            ActiveAlert: null,
            OffloadedCallsToday: 48,
            SavedTokensToday: 318_400,
            AvoidedCloudUsdToday: 24.86m,
            ActiveModelDisplay: "qwen2.5-coder:14b",
            ActiveSlotsSummary: "2/4 busy · 52.4 t/s",
            RouterStatusLabel: "ONLINE",
            GraphifyAutoEnabled: true,
            GraphifyStatusLabel: "INDEXED",
            GraphifySummary: "412 nodes · 1,204 edges",
            ConnectedHarnessesSummary: "5 connected · 2 active");

        var activeLeads = new List<ActiveCloudLeadCard>
        {
            new(
                ChatId: agTab.ChatId,
                HarnessId: "antigravity",
                HarnessDisplayName: "Antigravity",
                ShortBadge: "AG",
                AccentColorDark: "#4DA6FF",
                AccentColorLight: "#0057B8",
                ModelDisplay: "Claude Opus 4.6",
                RawModelId: "claude-opus-4-6",
                CurrentFocus: "Delegating codebase skeleton & router diff triage to local GPU",
                CurrentStepTitle: "Inspecting slot scheduler",
                StepsDone: 3,
                StepsTotal: 4,
                InputTokens: 16200,
                CacheReadTokens: 78400,
                OutputTokens: 2850,
                Turns: 5,
                WorkspaceRoot: @"D:\workspace\oflo-app",
                RepoLabel: "oflo-app",
                IsRunning: true,
                AssignedSlotNumbers: new[] { 1 },
                ChildSubagents: Array.Empty<ChildSubagentNode>()),
            new(
                ChatId: ccTab.ChatId,
                HarnessId: "claude",
                HarnessDisplayName: "Claude Code",
                ShortBadge: "CC",
                AccentColorDark: "#FF9E5E",
                AccentColorLight: "#B34700",
                ModelDisplay: "Claude Sonnet 4.6",
                RawModelId: "claude-sonnet-4-6",
                CurrentFocus: "Offloading test fixture search & log compression to S2",
                CurrentStepTitle: "Verifying pricing assertions",
                StepsDone: 2,
                StepsTotal: 3,
                InputTokens: 11400,
                CacheReadTokens: 42900,
                OutputTokens: 1940,
                Turns: 4,
                WorkspaceRoot: @"D:\workspace\api-core",
                RepoLabel: "api-core",
                IsRunning: true,
                AssignedSlotNumbers: new[] { 2 },
                ChildSubagents: Array.Empty<ChildSubagentNode>())
        };

        var cloudLead = new CloudLeadState(
            ModelDisplay: "2 Active Cloud Leads",
            RawModelId: "claude-opus-4-6",
            CurrentFocus: "Antigravity + Claude Code offloading concurrently across S1 & S2",
            CurrentStepTitle: "Multi-harness local offload active",
            StepsDone: 5,
            StepsTotal: 7,
            InputTokens: 27600,
            CacheReadTokens: 121300,
            OutputTokens: 4790,
            Turns: 9,
            ActiveChatsCount: 2,
            HostSummary: "Antigravity · Claude Code",
            RepoLabel: "oflo-app",
            IsRunning: true,
            ChildSubagents: Array.Empty<ChildSubagentNode>());

        var slots = new List<LocalSlotCardState>
        {
            new(1, "S1", "RUNNING", true, false, "", "fast", true, "local_analyze",
                "[AG] Skeletonizing router.rs & engine_config.cs", 2, 4, 62.0, 52.4, 4,
                CorrelationConfidence.ExactId, "EXACT",
                new[] { "read_smart src/router.rs", "skeleton src/engine.cs" },
                Array.Empty<string>(), "job-capture-1"),
            new(2, "S2", "RUNNING", true, false, "", "fast", true, "local_triage",
                "[CC] Filtering pytest failures & pricing fixtures", 2, 3, 55.0, 46.8, 3,
                CorrelationConfidence.ExactId, "EXACT",
                new[] { "triage tests/pricing_test.py" },
                Array.Empty<string>(), "job-capture-2"),
            new(3, "S3", "IDLE", false, false, "", "fast", true, "ready", "Waiting for offload task", 0, 0, 0, 0, 0,
                CorrelationConfidence.FleetOnly, "", Array.Empty<string>(), Array.Empty<string>()),
            new(4, "S4", "IDLE", false, false, "", "fast", true, "ready", "Waiting for offload task", 0, 0, 0, 0, 0,
                CorrelationConfidence.FleetOnly, "", Array.Empty<string>(), Array.Empty<string>())
        };

        var zeroLlm = new ZeroLlmToolsState(
            ParserCalls: 48, ParserTokensSaved: 214000, SkeletonCalls: 22, RepomapCalls: 9,
            ReadSmartZeroLlmCalls: 17, FastDirectCalls: 31, TriageDirectCalls: 14,
            PostCompressCalls: 18, ToolCacheFiles: 41, CacheHits: 36, CacheHitPct: 87.8,
            GraphifyQueriedSessions: 7, GraphifyFullReads: 2, HookOffloads: 22);

        var verifyFooter = new ReturnVerifyState(
            StatusText: "4 slots online · 2 active harnesses · 318k cloud tokens saved today",
            FilesTouchedCount: 5,
            LocalTokensSaved: 318000,
            RepoRoot: @"D:\workspace\oflo-app",
            HasGraphifyGraph: false);

        var logs = new List<TerminalLogDto>
        {
            new()
            {
                TsUtc = DateTimeOffset.UtcNow.ToString("o"),
                Hhmmss = "10:14:02",
                Tier = "ROUTER",
                Actor = "jstack-router",
                Action = "ready",
                Target = ":11434",
                Detail = "4 parallel slots · qwen2.5-coder:14b",
                Severity = "normal",
                Host = "OFLO-GPU-01",
                ChatId = ChatTabDescriptor.FleetChatId
            },
            new()
            {
                TsUtc = DateTimeOffset.UtcNow.ToString("o"),
                Hhmmss = "10:14:05",
                Tier = "LOCAL",
                Actor = "S1",
                Action = "local_analyze",
                Target = "src/router.rs",
                Detail = "[AG] offloaded 14.2k tokens (52.4 tok/s)",
                Severity = "normal",
                Host = "OFLO-GPU-01",
                ChatId = agTab.ChatId
            },
            new()
            {
                TsUtc = DateTimeOffset.UtcNow.ToString("o"),
                Hhmmss = "10:14:08",
                Tier = "LOCAL",
                Actor = "S2",
                Action = "local_triage",
                Target = "tests/pricing_test.py",
                Detail = "[CC] compressed test log 9.6k -> 420 tokens (46.8 tok/s)",
                Severity = "normal",
                Host = "OFLO-GPU-01",
                ChatId = ccTab.ChatId
            }
        };

        var fleetSnap = new WorkflowChatSnapshot(
            Tab: allTab,
            Supervisor: supervisor,
            CloudLead: cloudLead,
            LocalSlots: slots,
            ZeroLlmTools: zeroLlm,
            VerifyFooter: verifyFooter,
            TouchedFiles: Array.Empty<TouchedFileInputDto>(),
            SessionLogs: logs,
            PromptBarCommand: "oflo --status --slots 4 --model qwen2.5-coder:14b",
            PromptBarStatus: "READY · 2 HARNESSES ACTIVE",
            ActiveCloudLeads: activeLeads);

        var agSnap = fleetSnap with { Tab = agTab, ActiveCloudLeads = new[] { activeLeads[0] } };
        var ccSnap = fleetSnap with { Tab = ccTab, ActiveCloudLeads = new[] { activeLeads[1] } };

        return new WorkflowFleetSnapshot(
            Revision: 1,
            GeneratedUtc: DateTimeOffset.UtcNow,
            EngineAvailable: true,
            EngineError: "",
            Supervisor: supervisor,
            Tabs: new[] { allTab, agTab, ccTab },
            ByChatId: new Dictionary<string, WorkflowChatSnapshot>(StringComparer.OrdinalIgnoreCase)
            {
                [allTab.ChatId] = fleetSnap,
                [agTab.ChatId] = agSnap,
                [ccTab.ChatId] = ccSnap
            });
    }

    private static CloudDashboardSnapshot BuildCaptureCloudSnapshot()
    {
        var now = DateTimeOffset.UtcNow;
        var today = DateOnly.FromDateTime(now.ToLocalTime().Date);

        var daily = new List<DailyUsagePoint>();
        long[] locPts = { 180_000, 240_000, 310_000, 290_000, 360_000, 410_000, 318_000 };
        long[] cldPts = { 120_000, 145_000, 160_000, 130_000, 175_000, 190_000, 142_000 };
        for (int i = 0; i < 7; i++)
        {
            var d = today.AddDays(-(6 - i));
            long inTok = (long)(cldPts[i] * 0.72);
            long outTok = cldPts[i] - inTok;
            daily.Add(new DailyUsagePoint(d, locPts[i], cldPts[i], inTok, cldPts[i] * 3, outTok, Math.Round((decimal)cldPts[i] * 0.000012m, 2)));
        }

        var toolSummaries = new List<ProviderSummary>
        {
            new(AiTool.LocalAide, "Local-Aide (Oflo GPU)", new TokenTotals(1_680_000, 920_000, 428_000, 142, 0m, false), DataProvenance.Exact, "Local GPU offload (zero cloud spend)", true, now, "local-aide"),
            new(AiTool.ClaudeCode, "Claude Code", new TokenTotals(284_000, 1_120_000, 74_000, 41, 8.64m, true), DataProvenance.Exact, "Exact JSONL session telemetry", true, now.AddMinutes(-4), "claude"),
            new(AiTool.Antigravity, "Antigravity", new TokenTotals(412_000, 1_840_000, 96_000, 58, 12.48m, true), DataProvenance.Exact, "Exact transcript token logs", true, now, "antigravity"),
            new(AiTool.Cursor, "Cursor", new TokenTotals(196_000, 620_000, 48_000, 29, 4.92m, true), DataProvenance.Exact, "Cursor state.vscdb telemetry", true, now.AddMinutes(-19), "cursor"),
            new(AiTool.CodexCli, "Codex CLI", new TokenTotals(148_000, 410_000, 39_000, 22, 3.15m, true), DataProvenance.Exact, "Codex CLI JSONL session logs", true, now.AddHours(-1), "codex")
        };

        var topModels = new List<LeaderboardEntry>
        {
            new("claude-opus-4-6", "Claude Opus 4.6", "Antigravity · Exact", ModelFamily.Claude, AiTool.Antigravity, 2_348_000, 412_000, 1_840_000, 96_000, 58, 12.48m, 39.2, DataProvenance.Exact, "antigravity"),
            new("claude-sonnet-4-6", "Claude Sonnet 4.6", "Claude Code · Exact", ModelFamily.Claude, AiTool.ClaudeCode, 1_478_000, 284_000, 1_120_000, 74_000, 41, 8.64m, 27.6, DataProvenance.Exact, "claude"),
            new("gemini-2.5-pro", "Gemini 2.5 Pro", "Cursor · Exact", ModelFamily.Gemini, AiTool.Cursor, 864_000, 196_000, 620_000, 48_000, 29, 4.92m, 18.8, DataProvenance.Exact, "cursor"),
            new("gpt-5.3-codex", "GPT-5.3 Codex", "Codex CLI · Exact", ModelFamily.OpenAi, AiTool.CodexCli, 597_000, 148_000, 410_000, 39_000, 22, 3.15m, 14.4, DataProvenance.Exact, "codex")
        };

        var topTools = new List<LeaderboardEntry>
        {
            new("antigravity", "Antigravity", "IDE · Exact", ModelFamily.Claude, AiTool.Antigravity, 2_348_000, 412_000, 1_840_000, 96_000, 58, 12.48m, 39.2, DataProvenance.Exact, "antigravity"),
            new("claude", "Claude Code", "CLI · Exact", ModelFamily.Claude, AiTool.ClaudeCode, 1_478_000, 284_000, 1_120_000, 74_000, 41, 8.64m, 27.6, DataProvenance.Exact, "claude"),
            new("cursor", "Cursor", "IDE · Exact", ModelFamily.Gemini, AiTool.Cursor, 864_000, 196_000, 620_000, 48_000, 29, 4.92m, 18.8, DataProvenance.Exact, "cursor"),
            new("codex", "Codex CLI", "CLI · Exact", ModelFamily.OpenAi, AiTool.CodexCli, 597_000, 148_000, 410_000, 39_000, 22, 3.15m, 14.4, DataProvenance.Exact, "codex")
        };

        var topProjects = new List<LeaderboardEntry>
        {
            new("oflo-app", "oflo-app", "oflo-dev/oflo", ModelFamily.Claude, AiTool.Antigravity, 2_120_000, 460_000, 1_540_000, 120_000, 74, 14.10m, 44.7, DataProvenance.Exact, "antigravity"),
            new("api-core", "api-core", "oflo-dev/local-router", ModelFamily.Claude, AiTool.ClaudeCode, 1_480_000, 340_000, 1_060_000, 80_000, 46, 9.25m, 32.4, DataProvenance.Exact, "claude"),
            new("ml-eval", "ml-eval", "oflo-dev/eval-bench", ModelFamily.Gemini, AiTool.Cursor, 820_000, 240_000, 523_000, 57_000, 30, 5.84m, 22.9, DataProvenance.Exact, "cursor")
        };

        var peaks = new[]
        {
            new PeakBucket("Mon", "Mon", 210_000, 420_000, 18),
            new PeakBucket("Tue", "Tue", 285_000, 590_000, 24),
            new PeakBucket("Wed", "Wed", 340_000, 710_000, 29),
            new PeakBucket("Thu", "Thu", 315_000, 640_000, 25),
            new PeakBucket("Fri", "Fri", 412_000, 880_000, 34)
        };

        var hourly = new long[24];
        hourly[9] = 120_000; hourly[10] = 280_000; hourly[11] = 240_000; hourly[14] = 310_000; hourly[15] = 260_000;

        var agg = new WindowAggregate(
            Window: TimeWindow.Days7,
            LocalTotals: new TokenTotals(1_680_000, 920_000, 428_000, 142, 0m, false),
            CloudTotals: new TokenTotals(1_040_000, 3_990_000, 257_000, 150, 29.19m, true),
            EstimatedCloudSavingsUsd: 24.86m,
            ToolSummaries: toolSummaries,
            TopModels: topModels,
            TopTools: topTools,
            TopProjects: topProjects,
            DailySeries: daily,
            HourlyActivity24: hourly,
            PeakHourLocal: 14,
            CurrentStreakDays: 9,
            LongestStreakDays: 18,
            OverallCloudProvenance: DataProvenance.Exact,
            PeakSeries: peaks,
            PeakTitle: "PEAK DAYS (7D)",
            PeakSummary: "Peak: Fri · 412k main tokens");

        var byWindow = new Dictionary<TimeWindow, WindowAggregate>();
        foreach (TimeWindow w in Enum.GetValues(typeof(TimeWindow)))
            byWindow[w] = agg with { Window = w };

        return new CloudDashboardSnapshot(now, byWindow, Array.Empty<UsageRecord>(), Array.Empty<string>(), 42);
    }

    private static GitHubSnapshot BuildCaptureGitHubSnapshot()
    {
        var now = DateTimeOffset.UtcNow;
        var today = DateOnly.FromDateTime(now.ToLocalTime().Date);

        var calendar = new List<GitHubCalendarDay>();
        for (int i = 180; i >= 0; i--)
        {
            int count = (i % 7 == 0) ? 0 : ((i * 5 + 3) % 9);
            calendar.Add(new GitHubCalendarDay(today.AddDays(-i), count));
        }

        var cadence = new List<DailyGitHubPoint>();
        for (int i = 6; i >= 0; i--)
        {
            cadence.Add(new DailyGitHubPoint(today.AddDays(-i), 4 + (i % 5), 2 + (i % 3), i % 2, i % 2));
        }

        var repos = new List<GitHubRepoStat>
        {
            new("oflo-dev/oflo", 28, 11, 5, 4, now.AddMinutes(-22)),
            new("oflo-dev/local-router", 16, 7, 3, 3, now.AddHours(-3)),
            new("oflo-dev/eval-bench", 9, 4, 2, 1, now.AddDays(-1))
        };

        var prs = new List<GitHubPrItem>
        {
            new("oflo-dev/oflo", 42, "Add multi-harness split Tier-1 workflow & 14-harness auto-connect", "MERGED", now.AddHours(-5), now.AddHours(-2), "https://github.com/oflo-dev/oflo/pull/42"),
            new("oflo-dev/local-router", 19, "Stream SSE control-plane events on :11438 unified daemon", "OPEN", now.AddHours(-9), null, "https://github.com/oflo-dev/local-router/pull/19")
        };

        var pushes = new List<GitHubPushItem>
        {
            new("oflo-dev/oflo", "main", 4, "feat: add 24h LiteLLM pricing catalog & DPAPI provider keys", now.AddMinutes(-22)),
            new("oflo-dev/local-router", "main", 3, "fix: preserve last known LAN host on client unpair", now.AddHours(-3))
        };

        var winStats = new GitHubWindowStats(TimeWindow.Days7, 22, 53, 10, 8, repos, cadence);
        var byWindow = new Dictionary<TimeWindow, GitHubWindowStats>();
        foreach (TimeWindow w in Enum.GetValues(typeof(TimeWindow)))
            byWindow[w] = winStats with { Window = w };

        return new GitHubSnapshot(
            AccountLogin: "oflo-dev",
            LastRefreshedUtc: now.AddMinutes(-3),
            IsFromCache: false,
            Error: null,
            ByWindow: byWindow,
            RecentPrs: prs,
            RecentPushes: pushes,
            ContributionCalendar: calendar,
            TotalYearContributions: calendar.Sum(d => d.Count));
    }

    private static async Task CaptureWindowPngAsync(Window mw, string pngPath)
    {
        int capW = (int)Math.Max(1, Math.Round(!double.IsNaN(mw.Width) && mw.Width > 0 ? mw.Width : 1280));
        int capH = (int)Math.Max(1, Math.Round(!double.IsNaN(mw.Height) && mw.Height > 0 ? mw.Height : 800));
        await Task.Delay(240);
        await mw.Dispatcher.InvokeAsync(() =>
        {
            mw.Measure(new System.Windows.Size(capW, capH));
            mw.Arrange(new Rect(0, 0, capW, capH));
            mw.UpdateLayout();
        }, DispatcherPriority.Render);
        await Task.Delay(100);

        await mw.Dispatcher.InvokeAsync(() =>
        {
            var rtb = new RenderTargetBitmap(capW, capH, 96, 96, PixelFormats.Pbgra32);
            if (mw.Content is Visual contentVisual)
            {
                var dv = new DrawingVisual();
                using (var dc = dv.RenderOpen())
                {
                    var bg = mw.AllowsTransparency
                        ? new SolidColorBrush(System.Windows.Media.Color.FromRgb(18, 18, 22))
                        : (mw.Background ?? System.Windows.Media.Brushes.Black);
                    dc.DrawRectangle(bg, null, new Rect(0, 0, capW, capH));
                    dc.DrawRectangle(new VisualBrush(contentVisual) { Stretch = Stretch.None, AlignmentX = AlignmentX.Left, AlignmentY = AlignmentY.Top }, null, new Rect(0, 0, capW, capH));
                }
                rtb.Render(dv);
            }
            else
            {
                rtb.Render(mw);
            }

            var encoder = new PngBitmapEncoder();
            encoder.Frames.Add(BitmapFrame.Create(rtb));
            using var fs = File.Create(pngPath);
            encoder.Save(fs);
        }, DispatcherPriority.Render);
    }

    private void SetupTrayIcon()
    {
        _iconGreen = BuildStatusIcon(Drawing.Color.FromArgb(63, 185, 80));
        _iconAmber = BuildStatusIcon(Drawing.Color.FromArgb(210, 153, 34));
        _iconRed = BuildStatusIcon(Drawing.Color.FromArgb(248, 81, 73));
        _trayIcon = new Forms.NotifyIcon
        {
            Icon = _iconGreen,
            Visible = true,
            Text = "Oflo — Starting..."
        };

        var menu = new Forms.ContextMenuStrip();
        menu.Items.Add("Open Dashboard", null, (_, _) => OpenDashboard());
        menu.Items.Add("Workflow Visualizer", null, (_, _) => OpenSection(NavSection.Workflow));
        menu.Items.Add("Overview", null, (_, _) => OpenSection(NavSection.Overview));
        menu.Items.Add("Local LLMs & Training", null, (_, _) => OpenSection(NavSection.Local));
        menu.Items.Add("Cloud AI Analytics", null, (_, _) => OpenSection(NavSection.Cloud));
        menu.Items.Add("GitHub Activity", null, (_, _) => OpenSection(NavSection.GitHub));
        menu.Items.Add(new Forms.ToolStripSeparator());

        // Single-tray Server Mode controls (zero second NotifyIcon)
        _smHeaderItem = new Forms.ToolStripMenuItem("Server Mode: Checking...") { Enabled = false };
        _smToggleItem = new Forms.ToolStripMenuItem("Enable Server Mode", null, async (_, _) => await OnToggleServerModeClickedAsync());

        var profileMenu = new Forms.ToolStripMenuItem("Server Mode Profile");
        _smSafeProfileItem = new Forms.ToolStripMenuItem("Safe (Live, No Reboot)", null, async (_, _) =>
        {
            _preferredServerModeProfile = ServerModeProfile.Safe;
            await ExecuteTrayServerModeAsync(ServerModeActionKind.ApplySafe);
        });
        _smDedicatedProfileItem = new Forms.ToolStripMenuItem("Dedicated AI (Max Tok/s, 1 Reboot)", null, async (_, _) =>
        {
            _preferredServerModeProfile = ServerModeProfile.DedicatedAI;
            await ExecuteTrayServerModeAsync(ServerModeActionKind.ApplyDedicatedAI);
        });
        profileMenu.DropDownItems.Add(_smSafeProfileItem);
        profileMenu.DropDownItems.Add(_smDedicatedProfileItem);

        _smRestoreFullItem = new Forms.ToolStripMenuItem("Restore Full Desktop (Revert Boot Tier)", null, async (_, _) =>
            await ExecuteTrayServerModeAsync(ServerModeActionKind.RestoreFull))
        { Visible = false };
        _smRebootItem = new Forms.ToolStripMenuItem("Reboot GPU Server to Apply Kernel Tweaks...", null, (_, _) => OnRebootHostPcClicked())
        { Visible = false };
        _smHealthItem = new Forms.ToolStripMenuItem("Run Server Mode Health Check", null, (_, _) => OnRunHealthCheckClicked());

        menu.Items.Add(_smHeaderItem);
        menu.Items.Add(_smToggleItem);
        menu.Items.Add(profileMenu);
        menu.Items.Add(_smRestoreFullItem);
        menu.Items.Add(_smRebootItem);
        menu.Items.Add(_smHealthItem);

        menu.Items.Add(new Forms.ToolStripSeparator());
        menu.Items.Add("Toggle Compact Mini-Bar", null, (_, _) => ToggleMiniBar());
        menu.Items.Add("Settings...", null, (_, _) => { OpenDashboard(); _mainWindow?.OpenSettings(); });
        menu.Items.Add("Refresh Now", null, async (_, _) =>
        {
            if (_poller != null) await _poller.RequestSyncAsync(forceRefresh: true);
            if (_cloudCoord != null) await _cloudCoord.RefreshAsync();
            if (_githubCollector != null) await _githubCollector.RefreshAsync();
            if (_workflowCoord != null) await _workflowCoord.PollOnceAsync();
        });
        menu.Items.Add(new Forms.ToolStripSeparator());
        menu.Items.Add("Exit", null, (_, _) => ExitApp());
        _trayIcon.ContextMenuStrip = menu;
        _trayIcon.MouseClick += (_, args) =>
        {
            if (args.Button == Forms.MouseButtons.Left) OpenDashboard();
        };
    }

    private void OpenSection(NavSection sec)
    {
        OpenDashboard();
        _mainWindow?.NavigateTo(sec);
    }

    private void UpdateTray(StatsSnapshot snap)
    {
        if (_trayIcon == null) return;
        Drawing.Icon? targetIcon = snap.ActiveLocked
            ? _iconAmber
            : (snap.ServerOnline ? _iconGreen : _iconRed);
        if (targetIcon != null && !ReferenceEquals(_trayIcon.Icon, targetIcon))
            _trayIcon.Icon = targetIcon;

        string state = snap.ActiveLocked
            ? "Training"
            : (snap.PausedForQuery ? "Paused (Query)" : (snap.ServerOnline ? "Online" : "Offline"));
        string tip = $"Oflo ({state}) | {snap.ActiveSlots}/{snap.MaxSlots} slots | {snap.CurrentTps:0.0} t/s";
        _trayIcon.Text = tip.Length > 63 ? tip[..63] : tip;
        UpdateServerModeMenu(snap.ServerMode);
    }

    private void UpdateServerModeMenu(ServerModeSnapshot? sm)
    {
        _lastServerModeSnap = sm;
        if (_smHeaderItem == null || _smToggleItem == null) return;

        bool busy = Interlocked.CompareExchange(ref _serverModeBusy, 0, 0) != 0;
        if (sm == null || sm.ParsedPhase == ServerModePhase.NotInstalled)
        {
            _smHeaderItem.Text = "Server Mode: Not Installed";
            _smToggleItem.Text = "Enable Server Mode";
            _smToggleItem.Checked = false;
            _smToggleItem.Enabled = false;
            if (_smRestoreFullItem != null) _smRestoreFullItem.Visible = false;
            if (_smRebootItem != null) _smRebootItem.Visible = false;
            return;
        }

        string hostLabel = string.IsNullOrWhiteSpace(sm.MachineName) ? "GPU Server" : sm.MachineName;
        string statusText = sm.ParsedPhase switch
        {
            ServerModePhase.ServerModeSafe                      => $"Server Mode ({hostLabel}): ON - Safe",
            ServerModePhase.ServerModeDedicatedAI_Active        => $"Server Mode ({hostLabel}): ON - Dedicated AI",
            ServerModePhase.ServerModeDedicatedAI_RebootPending => $"Server Mode ({hostLabel}): ON (Reboot Pending)",
            ServerModePhase.NormalDesktop_RebootPending         => $"Server Mode ({hostLabel}): OFF (Reboot Pending)",
            ServerModePhase.Applying                            => $"Server Mode ({hostLabel}): Applying...",
            ServerModePhase.Restoring                           => $"Server Mode ({hostLabel}): Restoring...",
            ServerModePhase.Degraded                            => $"Server Mode ({hostLabel}): Degraded",
            ServerModePhase.NormalDesktop                       => $"Server Mode ({hostLabel}): OFF",
            _                                                   => $"Server Mode ({hostLabel}): {sm.Phase}"
        };

        _smHeaderItem.Text = busy ? $"Server Mode ({hostLabel}): Switching..." : statusText;
        _smToggleItem.Enabled = !busy;
        _smToggleItem.Checked = sm.Enabled;
        _smToggleItem.Text = sm.Enabled
            ? "Disable Server Mode (Restore Live Desktop)"
            : $"Enable Server Mode ({_preferredServerModeProfile})";

        if (_smSafeProfileItem != null)
        {
            _smSafeProfileItem.Checked = string.Equals(sm.ActiveProfile, "Safe", StringComparison.OrdinalIgnoreCase);
            _smSafeProfileItem.Enabled = !busy;
        }
        if (_smDedicatedProfileItem != null)
        {
            _smDedicatedProfileItem.Checked = string.Equals(sm.ActiveProfile, "DedicatedAI", StringComparison.OrdinalIgnoreCase);
            _smDedicatedProfileItem.Enabled = !busy;
        }
        if (_smRestoreFullItem != null)
        {
            _smRestoreFullItem.Visible = sm.BootTierApplied;
            _smRestoreFullItem.Enabled = !busy;
        }
        if (_smRebootItem != null)
        {
            _smRebootItem.Visible = sm.RebootPending && (_poller?.IsServerHostMode == true);
            _smRebootItem.Enabled = !busy;
        }
    }

    private async Task OnToggleServerModeClickedAsync()
    {
        bool currentlyEnabled = _lastServerModeSnap?.Enabled == true;
        ServerModeActionKind action = currentlyEnabled
            ? ServerModeActionKind.RestoreLive
            : (_preferredServerModeProfile == ServerModeProfile.Safe
                ? ServerModeActionKind.ApplySafe
                : ServerModeActionKind.ApplyDedicatedAI);
        await ExecuteTrayServerModeAsync(action);
    }

    private async Task ExecuteTrayServerModeAsync(ServerModeActionKind action)
    {
        if (_poller == null) return;
        if (Interlocked.CompareExchange(ref _serverModeBusy, 1, 0) != 0) return;
        UpdateServerModeMenu(_lastServerModeSnap);
        try
        {
            var res = await _poller.ExecuteServerModeActionAsync(action);
            if (_poller != null) await _poller.PollOnceAsync();
            var icon = res.Ok ? Forms.ToolTipIcon.Info : (res.CancelledByUser ? Forms.ToolTipIcon.Warning : Forms.ToolTipIcon.Error);
            var title = res.Ok ? "Oflo Server Mode" : "Oflo Server Mode Warning";
            var msg = string.IsNullOrWhiteSpace(res.Summary) ? $"Action {action} finished (exit {res.ExitCode})." : res.Summary;
            _trayIcon?.ShowBalloonTip(4500, title, msg, icon);
        }
        catch (Exception ex)
        {
            _trayIcon?.ShowBalloonTip(4500, "Oflo Server Mode Error", ex.Message, Forms.ToolTipIcon.Error);
        }
        finally
        {
            Interlocked.Exchange(ref _serverModeBusy, 0);
            _ = Dispatcher.BeginInvoke(new Action(() => UpdateServerModeMenu(_poller?.Latest.ServerMode ?? _lastServerModeSnap)));
        }
    }

    private void OnRebootHostPcClicked()
    {
        if (_poller?.IsServerHostMode != true) return;
        var trainState = (_poller.Latest.TrainingStatus?.State ?? "").Trim().ToLowerInvariant();
        bool training = trainState == "running" || trainState == "evaluating";
        string warn = training
            ? "WARNING: Local training is currently running! Rebooting will interrupt training.\n\nReboot GPU Server now to finalize kernel/memory changes?"
            : "Reboot GPU Server now to finalize VBS/HVCI, Memory Compression, and Lock Pages changes?";
        var choice = System.Windows.MessageBox.Show(warn, "Reboot GPU Server", MessageBoxButton.YesNo, training ? MessageBoxImage.Warning : MessageBoxImage.Question);
        if (choice == MessageBoxResult.Yes)
        {
            try
            {
                Process.Start(new ProcessStartInfo("shutdown.exe", "/r /t 5 /c \"Oflo Server Mode kernel tier reboot\"") { UseShellExecute = false, CreateNoWindow = true });
            }
            catch (Exception ex)
            {
                _trayIcon?.ShowBalloonTip(4500, "Reboot Failed", ex.Message, Forms.ToolTipIcon.Error);
            }
        }
    }

    private void OnRunHealthCheckClicked()
    {
        if (_poller?.IsServerHostMode != true)
        {
            _ = _poller?.PollOnceAsync();
            return;
        }
        var (toolkitRoot, _, _) = ServerModeController.DiscoverPaths();
        if (string.IsNullOrWhiteSpace(toolkitRoot)) return;
        string healthScript = Path.Combine(toolkitRoot, "scripts", "server-health.ps1");
        if (!File.Exists(healthScript)) return;
        try
        {
            Process.Start(new ProcessStartInfo("powershell.exe", $"-NoProfile -NoExit -ExecutionPolicy Bypass -File \"{healthScript}\"") { UseShellExecute = true });
        }
        catch { }
    }

    [DllImport("user32.dll", SetLastError = true)]
    private static extern bool DestroyIcon(IntPtr hIcon);

    private static Drawing.Icon BuildStatusIcon(Drawing.Color accent)
    {
        using var bmp = new Drawing.Bitmap(32, 32);
        using var g = Drawing.Graphics.FromImage(bmp);
        g.SmoothingMode = System.Drawing.Drawing2D.SmoothingMode.None;
        g.Clear(Drawing.Color.Transparent);
        using var bg = new Drawing.SolidBrush(Drawing.Color.FromArgb(8, 8, 9));
        g.FillRectangle(bg, 2, 2, 28, 28);
        using var frame = new Drawing.Pen(Drawing.Color.FromArgb(244, 244, 242), 2f);
        g.DrawRectangle(frame, 3, 3, 26, 26);
        using var core = new Drawing.SolidBrush(accent);
        g.FillRectangle(core, 10, 10, 12, 12);
        IntPtr hIcon = bmp.GetHicon();
        try
        {
            using var tempIcon = Drawing.Icon.FromHandle(hIcon);
            return (Drawing.Icon)tempIcon.Clone();
        }
        finally
        {
            DestroyIcon(hIcon);
        }
    }

    public void OpenDashboard()
    {
        try { _showAckEvent?.Set(); } catch { }
        if (_mainWindow == null) return;
        if (!_mainWindow.IsVisible)
            _mainWindow.Show();
        if (_mainWindow.WindowState == WindowState.Minimized)
            _mainWindow.WindowState = WindowState.Normal;
        _mainWindow.Topmost = true;
        _mainWindow.Activate();
        _mainWindow.Topmost = false;
        _mainWindow.Focus();
        if (_poller != null)
            _ = _poller.PollOnceAsync();
    }

    public void ToggleMiniBar()
    {
        if (_miniBar == null) return;
        if (_miniBar.IsVisible) _miniBar.Hide();
        else _miniBar.Show();
    }

    private void ExitApp()
    {
        if (_trayIcon != null)
        {
            _trayIcon.Visible = false;
            _trayIcon.Dispose();
        }
        _iconGreen?.Dispose();
        _iconAmber?.Dispose();
        _iconRed?.Dispose();
        try { _miniBar?.Close(); } catch { }
        try
        {
            _mainWindow?.AllowRealClose();
            _mainWindow?.Close();
        }
        catch { }
        _selfHealSupervisor?.Dispose();
        _autoUpdateService?.Dispose();
        _clusterDaemonService?.Dispose();
        _lanDiscovery?.Dispose();
        _controlClient?.Dispose();
        _workflowCoord?.Dispose();
        _poller?.Dispose();
        _cloudCoord?.Dispose();
        _githubCollector?.Dispose();
        _githubAuth?.Dispose();
        _pricingCatalog?.Dispose();
        ThemeManager.Instance.Dispose();
        _showWaitHandle?.Unregister(null);
        _showEvent?.Dispose();
        _showAckEvent?.Dispose();
        try { _mutex?.ReleaseMutex(); } catch { }
        _mutex?.Dispose();
        try { Shutdown(0); } catch { }
        Environment.Exit(0);
    }
}
