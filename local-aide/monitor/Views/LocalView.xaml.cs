using System;
using System.Collections.Generic;
using System.Linq;
using System.Net.Http;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Theming;

namespace LocalAideMonitor.Views;

public partial class LocalView : UserControl
{
    private static readonly HttpClient _trainHttp = new() { Timeout = TimeSpan.FromSeconds(5) };

    private StatsPoller? _poller;
    private OfloConfigStore? _ofloConfigStore;
    private TrainingOrchestratorService? _trainingOrchestrator;
    private readonly LocalAgentStopService _agentStopper = new();
    private StatsSnapshot _lastSnap = new();
    private LossHistoryWindow? _lossHistoryWindow;
    private LocalSubView _subView = LocalSubView.Inference;
    private bool _trainRequestInFlight;
    private bool _wasTrainingActive;
    private string _lastAutoExportedDigest = "";
    private string _lastTrainingRunId = "";
    private bool _userOverrodeToInference;
    private bool _persistedContinuous;

    public event Action? OpenTrainingScheduleSettingsRequested;

    public LocalView()
    {
        InitializeComponent();
        SubViewSegmented.SetItems("Inference", "Training", "Loss Graph");
        SubViewSegmented.SelectionChanged += idx =>
        {
            var next = idx switch
            {
                1 => LocalSubView.Training,
                2 => LocalSubView.LossGraph,
                _ => LocalSubView.Inference
            };
            SetSubView(next, userInitiated: true);
        };
        TrainingPanel.PopOutLossGraphRequested += OpenPopOutLossGraph;
        TrainingPanel.ResetLossGraphRequested += () => _ = EmbeddedLossView.PromptAndResetAsync();
        InferencePanel.StopJobRequested += (jobId, slot) => _ = StopLocalAgentFromInferenceAsync(jobId, slot, stopAll: false);
        InferencePanel.StopAllJobsRequested += () => _ = StopLocalAgentFromInferenceAsync(null, null, stopAll: true);
        EmbeddedLossView.PopOutRequested += OpenPopOutLossGraph;
        EmbeddedLossView.ResetCompleted += () =>
        {
            _lossHistoryWindow?.NotifyLiveUpdate();
            TrainingPanel.Render(_lastSnap);
        };
        Loaded += (_, _) =>
        {
            ThemeManager.Instance.ThemeChanged -= OnThemeChanged;
            ThemeManager.Instance.ThemeChanged += OnThemeChanged;
            var cfgStore = _ofloConfigStore ?? App.Instance?.OfloConfigStore;
            if (cfgStore != null)
            {
                cfgStore.ConfigChanged -= OnOfloConfigChanged;
                cfgStore.ConfigChanged += OnOfloConfigChanged;
            }
            RenderSchedulePill();
        };
        Unloaded += (_, _) =>
        {
            ThemeManager.Instance.ThemeChanged -= OnThemeChanged;
            var cfgStore = _ofloConfigStore ?? App.Instance?.OfloConfigStore;
            if (cfgStore != null)
                cfgStore.ConfigChanged -= OnOfloConfigChanged;
        };
    }

    private void OnThemeChanged(AppAppearance _)
    {
        RenderSnapshot(_lastSnap);
    }

    private void OnOfloConfigChanged(OfloConfig _)
    {
        if (!Dispatcher.CheckAccess())
        {
            Dispatcher.BeginInvoke(new Action(RenderSchedulePill));
            return;
        }
        RenderSchedulePill();
    }

    private async System.Threading.Tasks.Task StopLocalAgentFromInferenceAsync(string? jobId, int? slot, bool stopAll)
    {
        try
        {
            if (stopAll)
                await _agentStopper.StopAllAsync(_poller);
            else
                await _agentStopper.StopSlotOrJobAsync(jobId, slot, _poller);

            if (_poller != null)
                await _poller.PollOnceAsync();
        }
        catch { }
    }

    public void AttachPoller(StatsPoller poller)
    {
        _poller = poller;
        EmbeddedLossView.AttachPoller(poller);
        _persistedContinuous = StatsPoller.LoadPersistedContinuousMode();
        if (_persistedContinuous)
        {
            _subView = LocalSubView.Training;
            SubViewSegmented.SelectIndex(1, raiseEvent: false);
        }
        ApplySubView();
    }

    public void ConfigureOflo(OfloConfigStore configStore, TrainingOrchestratorService orchestrator)
    {
        if (configStore == null) throw new ArgumentNullException(nameof(configStore));
        if (orchestrator == null) throw new ArgumentNullException(nameof(orchestrator));

        if (_ofloConfigStore != null)
            _ofloConfigStore.ConfigChanged -= OnOfloConfigChanged;

        _ofloConfigStore = configStore;
        _trainingOrchestrator = orchestrator;
        _ofloConfigStore.ConfigChanged += OnOfloConfigChanged;
        TrainingPanel.ConfigureOflo(configStore, orchestrator);
        RenderSchedulePill();
    }

    public void SetSubView(LocalSubView subView, bool userInitiated = false)
    {
        _subView = subView;
        if (userInitiated && subView == LocalSubView.Inference)
        {
            var tState = (_lastSnap.TrainingStatus?.State ?? "idle").Trim().ToLowerInvariant();
            if (tState == "running" || tState == "evaluating")
                _userOverrodeToInference = true;
        }
        else if (subView == LocalSubView.Training)
        {
            _userOverrodeToInference = false;
        }

        int idx = subView switch
        {
            LocalSubView.Training => 1,
            LocalSubView.LossGraph => 2,
            _ => 0
        };
        SubViewSegmented.SelectIndex(idx, raiseEvent: false);
        ApplySubView();

        if (subView == LocalSubView.Inference) InferencePanel.DrawCharts(_lastSnap);
        else if (subView == LocalSubView.Training) TrainingPanel.Render(_lastSnap);
        else
        {
            EmbeddedLossView.RenderFromStore();
            _ = EmbeddedLossView.RefreshFromServerAsync();
        }
    }

    public void RenderSnapshot(StatsSnapshot s)
    {
        _lastSnap = s;
        _trainingOrchestrator?.UpdateObservedTelemetry(s);
        EmbeddedLossView.NotifyLiveUpdate();
        _lossHistoryWindow?.NotifyLiveUpdate();

        var promoDigest = (s.TrainingStatus?.ActiveModelDigest ?? "").Trim();
        if (!string.IsNullOrEmpty(promoDigest))
        {
            if (string.IsNullOrEmpty(_lastAutoExportedDigest))
                _lastAutoExportedDigest = promoDigest;
            else if (!string.Equals(_lastAutoExportedDigest, promoDigest, StringComparison.Ordinal))
            {
                _lastAutoExportedDigest = promoDigest;
                string verTag = string.IsNullOrWhiteSpace(s.TrainingStatus?.ActiveVersion) ? "promoted" : s.TrainingStatus!.ActiveVersion;
                if (_lossHistoryWindow != null && _lossHistoryWindow.IsVisible)
                    _lossHistoryWindow.ExportPng(verTag);
                else if (EmbeddedLossView.IsVisible)
                    EmbeddedLossView.ExportPngToFile(verTag);
            }
        }

        var ts = s.TrainingStatus ?? new TrainingStatus();
        var tState = (ts.State ?? "idle").Trim().ToLowerInvariant();
        bool isActive = tState == "running" || tState == "evaluating";
        string runId = ts.StartedUtc ?? "";

        if (isActive)
        {
            bool isNewRun = !string.IsNullOrEmpty(runId) && !string.Equals(runId, _lastTrainingRunId, StringComparison.Ordinal);
            bool transitionedIntoActive = !_wasTrainingActive;
            if (isNewRun) { _lastTrainingRunId = runId; _userOverrodeToInference = false; }
            if ((transitionedIntoActive || isNewRun) && !_userOverrodeToInference && _subView != LocalSubView.LossGraph)
            {
                _subView = LocalSubView.Training;
                SubViewSegmented.SelectIndex(1, raiseEvent: false);
            }
        }
        else
        {
            _userOverrodeToInference = false;
            if (!string.IsNullOrEmpty(runId)) _lastTrainingRunId = runId;
        }
        _wasTrainingActive = isActive;
        ApplySubView();

        bool hostReachable = StatsPoller.IsRemoteHostSnapshot(s)
            || (s.Source ?? "").StartsWith("serverpc", StringComparison.OrdinalIgnoreCase);

        if (isActive || s.ActiveLocked)
        {
            StatusPill.Background = (Brush)FindResource("TintBlueBg");
            StatusDot.Fill = (Brush)FindResource("AccentPrimary");
            StatusLabel.Foreground = (Brush)FindResource("AccentPrimary");
            StatusLabel.Text = "Host Training";
        }
        else if (s.PausedForQuery && s.ServerOnline)
        {
            StatusPill.Background = (Brush)FindResource("TintWarningBg");
            StatusDot.Fill = (Brush)FindResource("SignalWarning");
            StatusLabel.Foreground = (Brush)FindResource("SignalWarning");
            StatusLabel.Text = "Training Paused (Query)";
        }
        else if (s.ServerOnline)
        {
            StatusPill.Background = (Brush)FindResource("TintLocalBg");
            StatusDot.Fill = (Brush)FindResource("SignalLocal");
            StatusLabel.Foreground = (Brush)FindResource("SignalLocal");
            StatusLabel.Text = "Host Online";
        }
        else if (hostReachable)
        {
            StatusPill.Background = (Brush)FindResource("TintWarningBg");
            StatusDot.Fill = (Brush)FindResource("SignalWarning");
            StatusLabel.Foreground = (Brush)FindResource("SignalWarning");
            StatusLabel.Text = "Engine Paused";
        }
        else
        {
            StatusPill.Background = (Brush)FindResource("TintDangerBg");
            StatusDot.Fill = (Brush)FindResource("SignalDanger");
            StatusLabel.Foreground = (Brush)FindResource("SignalDanger");
            StatusLabel.Text = "Host Offline";
        }

        string contribText = LocalInferenceView.FormatContributingNodesSummary(s.ContributingNodes, s.Gpu);
        string gpuName = !string.IsNullOrWhiteSpace(contribText)
            ? contribText
            : (s.Gpu.Available ? s.Gpu.Name : "GPU unavailable");
        string loadedStr = s.LoadedModels.Count > 0
            ? string.Join(", ", s.LoadedModels.Select(m => $"{m.Name} ({m.SizeVramMb / 1024.0:0.0}GB)"))
            : "Idle in VRAM";
        string sourceLabel = FormatSourceLabel(s.Source);
        SubtitleText.Text = $"{sourceLabel}  •  {gpuName}  •  {loadedStr}";

        RenderTrainingControls(ts);
        RenderSchedulePill();
        InferencePanel.Render(s);
        TrainingPanel.Render(s);
    }

    private void SchedulePillBtn_Click(object sender, RoutedEventArgs e)
    {
        OpenTrainingScheduleSettingsRequested?.Invoke();
    }

    private void RenderSchedulePill()
    {
        if (SchedulePillBtn == null || SchedulePillDot == null || SchedulePillLabel == null) return;

        var cfgStore = _ofloConfigStore ?? App.Instance?.OfloConfigStore;
        var orch = _trainingOrchestrator ?? App.Instance?.TrainingOrchestrator;
        var cfg = cfgStore?.Load() ?? OfloConfig.Default;
        var sched = cfg.Training?.EffectiveSchedule ?? TrainingScheduleConfig.Default;
        var status = orch != null
            ? orch.GetScheduleStatus(DateTime.Now, cfg)
            : TrainingScheduleEvaluator.EvaluateStatus(sched, DateTime.Now);

        string start = TrainingScheduleEvaluator.TryParseHhmm(sched.StartTimeLocal, out int sh, out int sm)
            ? $"{sh:00}:{sm:00}" : (sched.StartTimeLocal ?? "08:00").Trim();
        string end = TrainingScheduleEvaluator.TryParseHhmm(sched.EndTimeLocal, out int eh, out int em)
            ? $"{eh:00}:{em:00}" : (sched.EndTimeLocal ?? "12:00").Trim();

        if (sched.Enabled)
        {
            SchedulePillLabel.Text = $"[ SCHEDULE: {start}–{end} ]";
            SchedulePillBtn.Background = (Brush)FindResource("TintLocalBg");
            SchedulePillBtn.BorderBrush = (Brush)FindResource("SignalLocal");
            SchedulePillDot.Fill = (Brush)FindResource("SignalLocal");
            SchedulePillLabel.Foreground = (Brush)FindResource("SignalLocal");

            if (status.Active)
            {
                int remH = status.RemainingSeconds / 3600;
                int remM = (status.RemainingSeconds % 3600) / 60;
                SchedulePillBtn.ToolTip = $"Dedicated training window ACTIVE NOW ({remH:00}h {remM:00}m remaining · {start}–{end}).\nClick to adjust schedule in Settings -> TRAINING.";
            }
            else
            {
                SchedulePillBtn.ToolTip = $"Dedicated training schedule ON ({start}–{end}) · {status.NextStartLabel}.\nClick to adjust schedule in Settings -> TRAINING.";
            }
        }
        else
        {
            SchedulePillLabel.Text = "[ SET TRAIN WINDOW ]";
            SchedulePillBtn.Background = (Brush)FindResource("SurfaceControl");
            SchedulePillBtn.BorderBrush = (Brush)FindResource("BorderStrong");
            SchedulePillDot.Fill = (Brush)FindResource("TextTertiary");
            SchedulePillLabel.Foreground = (Brush)FindResource("TextSecondary");
            SchedulePillBtn.ToolTip = "Dedicated training schedule is OFF.\nClick to configure your daily training time frame in Settings -> TRAINING.";
        }
    }

    private void ApplySubView()
    {
        InferencePanel.Visibility = _subView == LocalSubView.Inference ? Visibility.Visible : Visibility.Collapsed;
        TrainingPanel.Visibility = _subView == LocalSubView.Training ? Visibility.Visible : Visibility.Collapsed;
        EmbeddedLossView.Visibility = _subView == LocalSubView.LossGraph ? Visibility.Visible : Visibility.Collapsed;
    }

    public void OpenPopOutLossGraph()
    {
        if (_poller == null) return;
        if (_lossHistoryWindow == null || !_lossHistoryWindow.IsLoaded)
        {
            _lossHistoryWindow = new LossHistoryWindow(_poller) { Owner = Window.GetWindow(this) };
            _lossHistoryWindow.ResetCompleted += () =>
            {
                EmbeddedLossView.NotifyLiveUpdate();
                TrainingPanel.Render(_lastSnap);
            };
            _lossHistoryWindow.Closed += (_, _) => _lossHistoryWindow = null;
            _lossHistoryWindow.Show();
        }
        else
        {
            if (_lossHistoryWindow.WindowState == WindowState.Minimized)
                _lossHistoryWindow.WindowState = WindowState.Normal;
            _lossHistoryWindow.Activate();
            _lossHistoryWindow.NotifyLiveUpdate();
        }
    }

    private async void TrainNowButton_Click(object sender, RoutedEventArgs e)
    {
        if (_poller == null || _trainRequestInFlight) return;
        _trainRequestInFlight = true;
        TrainNowButton.IsEnabled = false;
        try
        {
            var ts = _lastSnap.TrainingStatus;
            var state = (ts?.State ?? "idle").Trim().ToLowerInvariant();
            bool monitorConnected = _poller.IsServerHostMode
                || StatsPoller.IsRemoteHostSnapshot(_lastSnap)
                || (_lastSnap.Source ?? "").StartsWith("serverpc", StringComparison.OrdinalIgnoreCase);
            bool isRunning = state == "running" || state == "evaluating";
            bool isContinuousArmed = ts?.ContinuousEnabled == true || (!monitorConnected && _persistedContinuous);
            bool isFinalizing = ts?.StopRequested == true && isRunning;

            string endpoint;
            bool startingNew = false;
            bool nextPersisted = _persistedContinuous;

            if (isFinalizing) { endpoint = "/train/stop?force=1"; nextPersisted = false; }
            else if (isContinuousArmed || isRunning) { endpoint = "/train/stop"; nextPersisted = false; }
            else { endpoint = "/train/start"; startingNew = true; nextPersisted = true; _userOverrodeToInference = false; }

            _persistedContinuous = nextPersisted;
            StatsPoller.SavePersistedContinuousMode(nextPersisted);

            var cfgStore = _ofloConfigStore ?? new OfloConfigStore(System.IO.Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "local-aide", "state"));
            var cfg = cfgStore.Load();
            var secrets = cfgStore.LoadSecrets();
            int monitorPort = cfg.LanHost != null && cfg.LanHost.MonitorPort is >= 1 and <= 65535
                ? cfg.LanHost.MonitorPort
                : 11435;
            var hosts = ResolveTargetHosts(cfg);
            string? lastError = null;
            bool anyOk = false;

            if (_poller.IsServerHostMode)
            {
                if (_poller.TryLocalHostTrainAction(startingNew, isFinalizing, out var localErr)) anyOk = true;
                else lastError = localErr;
            }
            else
            {
                foreach (var host in hosts)
                {
                    try
                    {
                        bool isLoopback = host == "127.0.0.1" || host.Equals("localhost", StringComparison.OrdinalIgnoreCase);
                        int port = isLoopback ? 11435 : monitorPort;
                        using var req = new HttpRequestMessage(HttpMethod.Post, $"http://{host}:{port}{endpoint}");
                        string? token = isLoopback ? secrets.HostAuthToken : secrets.PairedHostToken;
                        if (!string.IsNullOrWhiteSpace(token))
                        {
                            req.Headers.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", token.Trim());
                            req.Headers.TryAddWithoutValidation("X-Local-Aide-Token", token.Trim());
                        }
                        using var resp = await _trainHttp.SendAsync(req);
                        if (resp.IsSuccessStatusCode || (int)resp.StatusCode == 409)
                        {
                            lastError = null;
                            anyOk = true;
                            // If this PC is a contributing Cluster Host (e.g. RTX 5080 paired with ServerPC),
                            // also engage/stop our local GPU as a DiLoCo worker so ALL cluster GPUs maximize training.
                            bool isContribHost = OfloConfigStore.IsClusterConsumerHost(cfg)
                                && (cfg.Cluster?.ContributeHostHardware ?? false)
                                && (cfg.Cluster?.Training?.IncludeContributingHost ?? true);
                            if (isContribHost && !isLoopback)
                            {
                                string coordUrl = $"http://{host}:11439";
                                _poller.TryLocalClusterWorkerAction(startingNew, isFinalizing, coordUrl, token, out _);
                            }
                            break;
                        }
                        string detail = $"HTTP {(int)resp.StatusCode}";
                        try
                        {
                            var body = await resp.Content.ReadAsStringAsync();
                            if (!string.IsNullOrWhiteSpace(body))
                            {
                                using var doc = System.Text.Json.JsonDocument.Parse(body);
                                if (doc.RootElement.TryGetProperty("error", out var errProp) && errProp.ValueKind == System.Text.Json.JsonValueKind.String)
                                    detail = $"{detail}: {errProp.GetString()}";
                            }
                        }
                        catch { }
                        lastError = $"{host}:{port} -> {detail}";
                    }
                    catch (Exception ex) { lastError = $"{host} -> {ex.Message}"; }
                }
            }

            if (lastError != null && !anyOk)
            {
                if (startingNew) { _persistedContinuous = false; StatsPoller.SavePersistedContinuousMode(false); }
                TrainNowButton.ToolTip = $"Request failed: {lastError}";
                SetSubView(LocalSubView.Training);
                TrainingPanel.ShowActionError($"Train Now failed ({lastError})");
            }
            else if (startingNew && anyOk)
            {
                SetSubView(LocalSubView.Training);
            }

            await _poller.PollOnceAsync();
        }
        finally
        {
            _trainRequestInFlight = false;
            TrainNowButton.IsEnabled = true;
        }
    }

    private List<string> ResolveTargetHosts(OfloConfig? cfg = null)
    {
        if (_poller != null && _poller.IsServerHostMode) return new List<string> { "127.0.0.1" };

        var hosts = new List<string>();
        var cfgStore = _ofloConfigStore ?? new OfloConfigStore(System.IO.Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "local-aide", "state"));
        cfg ??= cfgStore.Load();

        bool usesRemote = OfloConfigStore.UsesRemoteServerEngine(cfg);
        bool allowDirect = OfloConfigStore.IsClusterConsumerHost(cfg)
            && (cfg.Cluster ?? ClusterConfigDto.Default).TransportMode.AllowsWiredLinkLocal();

        if (usesRemote && cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip))
            hosts.Add(cfg.LanHost.Ip);

        var src = _lastSnap.Source ?? "";
        int openParen = src.IndexOf('(');
        int closeParen = src.IndexOf(')', openParen + 1);
        if (openParen >= 0 && closeParen > openParen + 1)
        {
            var parsed = src.Substring(openParen + 1, closeParen - openParen - 1).Trim();
            if (!string.IsNullOrWhiteSpace(parsed)
                && Domain.LanAddressPolicy.TryValidateClusterLanIp(parsed, allowDirect, out var norm, out _)
                && !hosts.Contains(norm))
                hosts.Add(norm);
        }

        if (cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip) && !hosts.Contains(cfg.LanHost.Ip))
            hosts.Add(cfg.LanHost.Ip);

        // Only fall back to local loopback when not running as a remote-engine Client / Cluster Host
        if (hosts.Count == 0 || !usesRemote)
        {
            if (!hosts.Contains("127.0.0.1")) hosts.Add("127.0.0.1");
        }
        return hosts;
    }

    private static string FormatSourceLabel(string? raw)
    {
        if (string.IsNullOrWhiteSpace(raw)) return "Host PC (Local)";
        string s = raw.Trim();
        if (s.Equals("serverpc-host", StringComparison.OrdinalIgnoreCase))
            return "Host PC (Local)";
        if (s.StartsWith("serverpc-lan", StringComparison.OrdinalIgnoreCase))
            return "Host LAN" + s.Substring("serverpc-lan".Length);
        if (s.StartsWith("serverpc-", StringComparison.OrdinalIgnoreCase))
            return "Host " + s.Substring("serverpc-".Length);
        return s;
    }

    private void RenderTrainingControls(TrainingStatus? ts)
    {
        if (_poller == null) return;
        var state = (ts?.State ?? "idle").Trim().ToLowerInvariant();
        var stage = (ts?.Stage ?? "").Trim();
        var activeVer = string.IsNullOrWhiteSpace(ts?.ActiveVersion) ? "base" : ts!.ActiveVersion;
        var lastResult = ts?.LastResult ?? "";
        var scoreStr = ts?.LastScore.HasValue == true ? $"{ts.LastScore.Value:0.##}" : "—";

        bool monitorConnected = _poller.IsServerHostMode
            || StatsPoller.IsRemoteHostSnapshot(_lastSnap)
            || (_lastSnap.Source ?? "").StartsWith("serverpc", StringComparison.OrdinalIgnoreCase);

        if (monitorConnected && ts != null)
        {
            _persistedContinuous = ts.ContinuousEnabled;
            StatsPoller.SavePersistedContinuousMode(ts.ContinuousEnabled);
        }

        bool isRunning = state == "running" || state == "evaluating";
        bool continuousArmed = (ts?.ContinuousEnabled == true) || (!monitorConnected && _persistedContinuous);
        bool isFinalizing = (ts?.StopRequested == true) && isRunning;

        if (isFinalizing)
        {
            StyleTrainBtn("Finalizing... (Force Stop)", "TintWarningBg", "SignalWarning");
            TrainingStagePill.Visibility = Visibility.Visible;
            TrainingStagePill.Background = (Brush)FindResource("TintWarningBg");
            TrainingStageDot.Fill = (Brush)FindResource("SignalWarning");
            TrainingStageLabel.Foreground = (Brush)FindResource("SignalWarning");
            TrainingStageLabel.Text = "Finalizing & Promoting...";
        }
        else if (continuousArmed || isRunning)
        {
            StyleTrainBtn("Stop Training", "TintDangerBg", "SignalDanger");
            TrainingStagePill.Visibility = Visibility.Visible;
            TrainingStageLabel.Text = isRunning ? LocalTrainingView.FormatTrainingStage(stage, state) : "Continuous Armed (Resuming...)";
            string bgKey = state == "evaluating" ? "TintPurpleBg" : "TintBlueBg";
            string fgKey = state == "evaluating" ? "SignalGitHub" : "AccentPrimary";
            TrainingStagePill.Background = (Brush)FindResource(bgKey);
            TrainingStageDot.Fill = (Brush)FindResource(fgKey);
            TrainingStageLabel.Foreground = (Brush)FindResource(fgKey);
        }
        else if (state == "promoted")
        {
            StyleTrainBtn("Train Now", "TintLocalBg", "SignalLocal");
            TrainingStagePill.Visibility = Visibility.Collapsed;
        }
        else if (state == "failed")
        {
            StyleTrainBtn("Failed - Retry", "TintWarningBg", "SignalWarning");
            TrainingStagePill.Visibility = Visibility.Visible;
            TrainingStagePill.Background = (Brush)FindResource("TintWarningBg");
            TrainingStageDot.Fill = (Brush)FindResource("SignalWarning");
            TrainingStageLabel.Foreground = (Brush)FindResource("SignalWarning");
            var errShort = string.IsNullOrWhiteSpace(lastResult) ? "Training failed" : lastResult.Replace("\r", " ").Replace("\n", " ");
            if (errShort.Length > 44) errShort = errShort[..41] + "...";
            TrainingStageLabel.Text = errShort;
        }
        else
        {
            StyleTrainBtn("Train Now", "TintBlueBg", "AccentPrimary");
            TrainingStagePill.Visibility = Visibility.Collapsed;
        }

        var tipLines = new List<string> { $"LoRA Training • State: {state} • Active: {activeVer} • Score: {scoreStr}" };
        if (!string.IsNullOrWhiteSpace(lastResult)) tipLines.Add(lastResult);
        TrainNowButton.ToolTip = string.Join("\n", tipLines);
    }

    private void StyleTrainBtn(string text, string bgKey, string fgKey)
    {
        TrainNowButton.Content = text;
        TrainNowButton.Background = (Brush)FindResource(bgKey);
        TrainNowButton.BorderBrush = (Brush)FindResource(fgKey);
        TrainNowButton.Foreground = (Brush)FindResource(fgKey);
    }
}
