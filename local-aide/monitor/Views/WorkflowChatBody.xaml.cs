using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.Linq;
using System.Net.Http;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Shapes;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Theming;
using LocalAideMonitor.Views.Settings;

namespace LocalAideMonitor.Views;

public partial class WorkflowChatBody : UserControl
{
    private static readonly HttpClient SharedPromptHttp = ClusterPromptStreamingClient.CreateStreamingHttpClient();

    private JStackWorkflowCoordinator? _coordinator;
    private StatsSnapshot? _lastStats;
    private bool _hasExplicitClusterGpus;

    private OfloConfigStore? _promptConfigStore;
    private OfloConfigStore? _subscribedConfigStore;
    private HttpClient? _promptHttpOverride;
    private ClusterPromptEndpoint _promptEndpoint = ClusterPromptRouter.ResolveEndpoint(null);
    private OfloPromptDiagnostic? _lastPromptError;
    private CancellationTokenSource? _promptActiveCts;
    private CancellationTokenSource? _promptProbeCts;
    private long _promptRequestSeq;
    private long _promptProbeSeq;
    private string _promptPrefixHash = Guid.NewGuid().ToString("N")[..16];
    private readonly List<Dictionary<string, string>> _promptHistory = new();
    private string _promptHistoryModel = "";
    private string _selectedPromptModel = "";
    private string _lastPromptAutoModel = "";
    private string _lastPromptFingerprint = "";
    private DateTime _lastPromptProbeUtc = DateTime.MinValue;
    private bool _suppressPickerSync;

    // Interactive Cluster Prompt Bar controls (attached dynamically so WorkflowChatBody.xaml stays clean)
    private TextBlock? _promptEndpointText;
    private TextBlock? _promptMetricsText;
    private ComboBox? _promptModelCombo;
    private TextBox? _promptInputBox;
    private Button? _promptSendBtn;
    private Button? _promptStopBtn;
    private Button? _promptSelfHealBtn;
    private Button? _promptClearBtn;
    private Border? _promptOutputBorder;
    private TextBox? _promptOutputBox;

    public event Action? OpenTrainingScheduleRequested;

    public WorkflowChatBody()
    {
        InitializeComponent();
        BuildInteractiveClusterPromptBar();

        SupervisorRail.OpenTrainingScheduleRequested += () => OpenTrainingScheduleRequested?.Invoke();
        WorkflowTree.StopSlotRequested += (jobId, slot) =>
        {
            if (_coordinator != null)
                _ = _coordinator.StopLocalAgentAsync(jobId, slot);
        };
        WorkflowTree.StopAllSlotsRequested += () =>
        {
            if (_coordinator != null)
                _ = _coordinator.StopAllLocalAgentsAsync();
        };
        Loaded += (_, _) =>
        {
            ThemeManager.Instance.ThemeChanged += OnThemeChanged;
            AttachPromptConfigStore();
            RefreshPromptEndpointFromConfig(triggerProbe: true);
            RedrawThroughputSparkline();
        };
        Unloaded += (_, _) =>
        {
            ThemeManager.Instance.ThemeChanged -= OnThemeChanged;
            DetachPromptConfigStore();
            CancelActivePrompt();
        };
    }

    private void OnThemeChanged(AppAppearance _) => RedrawThroughputSparkline();

    public void AttachCoordinator(JStackWorkflowCoordinator coordinator)
    {
        _coordinator = coordinator;
    }

    public void ConfigurePromptServices(OfloConfigStore? configStore, HttpClient? httpOverride = null)
    {
        DetachPromptConfigStore();
        _promptConfigStore = configStore;
        _promptHttpOverride = httpOverride;
        AttachPromptConfigStore();
        RefreshPromptEndpointFromConfig(triggerProbe: true);
    }

    public ClusterPromptEndpoint ResolveClusterPromptEndpoint()
    {
        var store = _promptConfigStore ?? App.Instance?.OfloConfigStore;
        return ClusterPromptRouter.ResolveLiveEndpoint(store);
    }

    public void CancelActivePrompt()
    {
        Interlocked.Increment(ref _promptRequestSeq);
        try { _promptActiveCts?.Cancel(); } catch { }
        try { _promptProbeCts?.Cancel(); } catch { }
    }

    public void SetExpandIdleSlots(bool expand) => WorkflowTree.SetExpandIdleSlots(expand);

    public void UpdateClusterGpus(
        IReadOnlyList<WorkflowClusterGpuCard> nodes,
        string? modeBadge = null,
        string? summaryText = null)
    {
        _hasExplicitClusterGpus = nodes is { Count: > 0 };
        SupervisorRail.UpdateClusterGpus(nodes, modeBadge, summaryText);
    }

    public void UpdateLiveStats(StatsSnapshot snap)
    {
        _lastStats = snap;
        double curTps = snap.CurrentTps;
        double peakTps = Math.Max(snap.PeakTps, snap.TpsHistory.Count > 0 ? snap.TpsHistory.Max() : 0.0);

        ThroughputReadoutText.Text = string.Create(CultureInfo.InvariantCulture, $"{curTps:0.0} tok/s");
        ThroughputPeakText.Text = string.Create(CultureInfo.InvariantCulture, $"Peak {peakTps:0.0} tok/s");
        ThroughputGpuSubText.Text = "";

        RedrawThroughputSparkline();

        string fp = $"{snap.ServerHost}|{snap.ServerOnline}|{snap.RouterStatus?.Engine}|{snap.LoadedModels.FirstOrDefault()?.Name}";
        if (!string.Equals(fp, _lastPromptFingerprint, StringComparison.Ordinal))
        {
            _lastPromptFingerprint = fp;
            bool shouldProbe = IsVisible && (DateTime.UtcNow - _lastPromptProbeUtc).TotalSeconds >= 12.0;
            RefreshPromptEndpointFromConfig(triggerProbe: shouldProbe);
        }
    }

    public static string FormatInferenceBannerMessage(
        bool engineAvailable,
        string? engineError,
        ConnectionHealthSnapshot? connHealth,
        ClusterPromptEndpoint? endpoint,
        OfloPromptDiagnostic? lastPromptError)
    {
        var messages = new List<string>(2);
        if (!engineAvailable && !string.IsNullOrWhiteSpace(engineError))
            messages.Add($"Rust graph engine unavailable ({engineError}) · Host PC stats remain live.");

        if (lastPromptError != null)
        {
            messages.Add(lastPromptError.FormatSingleLine());
        }
        else if (endpoint?.BlockDiagnostic != null)
        {
            messages.Add(endpoint.BlockDiagnostic.FormatSingleLine());
        }
        else if (connHealth != null)
        {
            if (connHealth.State == ClusterConnectionState.AuthRejected)
                messages.Add("[OFLO_ERR_AUTH_INVALID] Pairing token rejected by Main Server — re-pair in Settings → Network & Cluster.");
            else if (connHealth.State == ClusterConnectionState.Degraded && !connHealth.RouterReachable)
                messages.Add($"[OFLO_ERR_ENGINE_UNAVAILABLE] Control reachable ({connHealth.ActiveServerIp}), but inference port :{connHealth.ActiveRouterPort} is unreachable — check firewall or click Self-Heal.");
            else if (connHealth.State == ClusterConnectionState.Disconnected && !string.IsNullOrWhiteSpace(connHealth.ActiveServerIp))
                messages.Add($"[OFLO_ERR_RPC_DISCONNECTED] Main Server {connHealth.ActiveServerIp} unreachable — check Ethernet/LAN link.");
        }

        return string.Join("  |  ", messages);
    }

    public void Render(WorkflowChatSnapshot snap, bool engineAvailable, string engineError)
    {
        var connHealth = App.Instance?.StatsPoller?.LatestConnectionHealth;
        string bannerMsg = FormatInferenceBannerMessage(
            engineAvailable,
            engineError,
            connHealth,
            _promptEndpoint,
            _lastPromptError);

        if (!string.IsNullOrWhiteSpace(bannerMsg))
        {
            EngineWarningBanner.Visibility = Visibility.Visible;
            EngineWarningText.Text = bannerMsg;
        }
        else
        {
            EngineWarningBanner.Visibility = Visibility.Collapsed;
        }

        SupervisorRail.Render(snap.Supervisor);
        if (snap.GpuNodes.Count > 0 && !_hasExplicitClusterGpus)
            SupervisorRail.UpdateClusterGpus(snap.GpuNodes);
        WorkflowTree.Render(snap);
        LogStream.Render(snap.SessionLogs);
        PromptCmdText.Text = snap.PromptBarCommand;
        PromptStatusText.Text = snap.PromptBarStatus ?? "";
    }

    // ── Interactive Cluster Prompt Bar (Code-Behind Construction & Execution) ─

    private HttpClient ResolvePromptHttp() => _promptHttpOverride ?? SharedPromptHttp;

    private void AttachPromptConfigStore()
    {
        var store = _promptConfigStore ?? App.Instance?.OfloConfigStore;
        if (ReferenceEquals(_subscribedConfigStore, store)) return;
        DetachPromptConfigStore();
        if (store != null)
        {
            _subscribedConfigStore = store;
            _subscribedConfigStore.ConfigChanged += OnPromptConfigChanged;
        }
    }

    private void DetachPromptConfigStore()
    {
        if (_subscribedConfigStore != null)
        {
            _subscribedConfigStore.ConfigChanged -= OnPromptConfigChanged;
            _subscribedConfigStore = null;
        }
    }

    private void OnPromptConfigChanged(OfloConfig cfg)
    {
        _ = Dispatcher.BeginInvoke(new Action(() => RefreshPromptEndpointFromConfig(triggerProbe: true)));
    }

    private void BuildInteractiveClusterPromptBar()
    {
        if (WorkflowPane?.Parent is not Grid rootGrid) return;

        int rowIdx = rootGrid.RowDefinitions.Count;
        rootGrid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });

        var card = new Border
        {
            Padding = new Thickness(16, 12, 16, 12),
            Margin = new Thickness(0, 10, 0, 2)
        };
        card.SetResourceReference(StyleProperty, "AppleCardStyle");
        Grid.SetRow(card, rowIdx);

        var stack = new StackPanel();

        // Header Row: Title + Endpoint Caption | Live Metrics + Self-Heal + Refresh + Clear
        var header = new Grid { Margin = new Thickness(0, 0, 0, 8) };
        header.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        header.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        var titleStack = new StackPanel();
        var titleText = new TextBlock { Text = "Cluster Quick Prompt" };
        titleText.SetResourceReference(StyleProperty, "TypeHeadline");
        titleStack.Children.Add(titleText);

        _promptEndpointText = new TextBlock
        {
            Text = "Resolving active cluster inference endpoint...",
            Margin = new Thickness(0, 2, 0, 0),
            TextTrimming = TextTrimming.CharacterEllipsis
        };
        _promptEndpointText.SetResourceReference(StyleProperty, "TypeCaption");
        _promptEndpointText.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
        titleStack.Children.Add(_promptEndpointText);
        Grid.SetColumn(titleStack, 0);
        header.Children.Add(titleStack);

        var actions = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
        var metricsBorder = new Border
        {
            CornerRadius = new CornerRadius(8),
            Padding = new Thickness(10, 4, 10, 4),
            Margin = new Thickness(0, 0, 8, 0),
            VerticalAlignment = VerticalAlignment.Center
        };
        metricsBorder.SetResourceReference(Border.BackgroundProperty, "SurfaceControl");
        _promptMetricsText = new TextBlock
        {
            Text = "Ready",
            FontSize = 11
        };
        if (TryFindResource("MonoFontFamily") is FontFamily monoFont)
            _promptMetricsText.FontFamily = monoFont;
        _promptMetricsText.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
        metricsBorder.Child = _promptMetricsText;
        actions.Children.Add(metricsBorder);

        _promptSelfHealBtn = new Button
        {
            Content = "Self-Heal",
            Padding = new Thickness(10, 4, 10, 4),
            MinHeight = 26,
            Margin = new Thickness(0, 0, 6, 0),
            Visibility = Visibility.Collapsed,
            ToolTip = "Trigger /oflo/engine/ensure self-heal on target router"
        };
        _promptSelfHealBtn.SetResourceReference(StyleProperty, "AppleSecondaryButton");
        _promptSelfHealBtn.Click += async (_, _) => await TriggerSelfHealFromUiAsync();
        actions.Children.Add(_promptSelfHealBtn);

        var refreshBtn = new Button
        {
            Content = "Refresh",
            Padding = new Thickness(10, 4, 10, 4),
            MinHeight = 26,
            Margin = new Thickness(0, 0, 6, 0)
        };
        refreshBtn.SetResourceReference(StyleProperty, "AppleSecondaryButton");
        refreshBtn.Click += (_, _) => RefreshPromptEndpointFromConfig(triggerProbe: true);
        actions.Children.Add(refreshBtn);

        _promptClearBtn = new Button
        {
            Content = "Clear",
            Padding = new Thickness(10, 4, 10, 4),
            MinHeight = 26,
            Visibility = Visibility.Collapsed
        };
        _promptClearBtn.SetResourceReference(StyleProperty, "AppleSecondaryButton");
        _promptClearBtn.Click += (_, _) => ClearPromptFromUi();
        actions.Children.Add(_promptClearBtn);

        Grid.SetColumn(actions, 1);
        header.Children.Add(actions);
        stack.Children.Add(header);

        // Input Row: Model Picker | Prompt Box | Stop / Send
        var composer = new Grid();
        composer.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(250) });
        composer.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(8) });
        composer.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        composer.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        _promptModelCombo = new ComboBox
        {
            FontSize = 11.5,
            VerticalAlignment = VerticalAlignment.Center,
            ToolTip = "Reconciled cluster/host models (ActiveModel, /v1/models, /api/tags, synced catalog)"
        };
        if (TryFindResource("TerminalComboBoxStyle") is Style comboStyle)
            _promptModelCombo.Style = comboStyle;
        if (TryFindResource("MonoFontFamily") is FontFamily monoCombo)
            _promptModelCombo.FontFamily = monoCombo;
        _promptModelCombo.SelectionChanged += (_, _) =>
        {
            if (_suppressPickerSync) return;
            if (_promptModelCombo.SelectedItem is string s && !string.IsNullOrWhiteSpace(s))
                _selectedPromptModel = s.Trim();
        };
        Grid.SetColumn(_promptModelCombo, 0);
        composer.Children.Add(_promptModelCombo);

        _promptInputBox = new TextBox
        {
            AcceptsReturn = true,
            TextWrapping = TextWrapping.Wrap,
            MinHeight = 36,
            MaxHeight = 90,
            Padding = new Thickness(10, 7, 10, 7),
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
            ToolTip = "Run an interactive prompt against the active Solo, Host, or Cluster endpoint (Enter to send, Shift+Enter for newline)"
        };
        if (TryFindResource("TerminalInputStyle") is Style inputStyle)
            _promptInputBox.Style = inputStyle;
        _promptInputBox.SetResourceReference(Control.ForegroundProperty, "TextPrimary");
        _promptInputBox.SetResourceReference(TextBox.CaretBrushProperty, "TextPrimary");
        _promptInputBox.KeyDown += (_, e) =>
        {
            if (e.Key == Key.Enter && (Keyboard.Modifiers & ModifierKeys.Shift) == 0)
            {
                e.Handled = true;
                if (_promptActiveCts == null && _promptEndpoint.CanSendPrompts)
                    _ = SendInteractivePromptFromUiAsync();
            }
        };
        Grid.SetColumn(_promptInputBox, 2);
        composer.Children.Add(_promptInputBox);

        var sendGroup = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            VerticalAlignment = VerticalAlignment.Bottom,
            Margin = new Thickness(8, 0, 0, 0)
        };
        _promptStopBtn = new Button
        {
            Content = "Stop",
            Visibility = Visibility.Collapsed,
            Margin = new Thickness(0, 0, 6, 0)
        };
        _promptStopBtn.SetResourceReference(StyleProperty, "AppleSecondaryButton");
        _promptStopBtn.Click += (_, _) => _promptActiveCts?.Cancel();
        sendGroup.Children.Add(_promptStopBtn);

        _promptSendBtn = new Button { Content = "Send" };
        _promptSendBtn.SetResourceReference(StyleProperty, "ApplePrimaryButton");
        _promptSendBtn.Click += (_, _) => _ = SendInteractivePromptFromUiAsync();
        sendGroup.Children.Add(_promptSendBtn);

        Grid.SetColumn(sendGroup, 3);
        composer.Children.Add(sendGroup);
        stack.Children.Add(composer);

        // Collapsible High-Contrast Streaming Output Box
        _promptOutputBorder = new Border
        {
            Background = new SolidColorBrush(Color.FromRgb(0xFF, 0xFF, 0xFF)),
            BorderBrush = new SolidColorBrush(Color.FromRgb(0xCB, 0xD5, 0xE1)),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(10),
            Padding = new Thickness(12, 10, 12, 10),
            Margin = new Thickness(0, 10, 0, 0),
            Visibility = Visibility.Collapsed
        };
        _promptOutputBox = new TextBox
        {
            MinHeight = 60,
            MaxHeight = 200,
            Background = Brushes.Transparent,
            Foreground = new SolidColorBrush(Color.FromRgb(0x11, 0x18, 0x27)),
            CaretBrush = new SolidColorBrush(Color.FromRgb(0x11, 0x18, 0x27)),
            SelectionBrush = new SolidColorBrush(Color.FromRgb(0x93, 0xC5, 0xFD)),
            FontSize = 12,
            TextWrapping = TextWrapping.Wrap,
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
            HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled
        };
        _promptOutputBox.SetResourceReference(StyleProperty, "SelectableReadOnlyText");
        if (TryFindResource("MonoFontFamily") is FontFamily monoOut)
            _promptOutputBox.FontFamily = monoOut;
        _promptOutputBorder.Child = _promptOutputBox;
        stack.Children.Add(_promptOutputBorder);

        card.Child = stack;
        rootGrid.Children.Add(card);
    }

    private void RefreshPromptEndpointFromConfig(bool triggerProbe)
    {
        if (!IsInitialized) return;
        var store = _promptConfigStore ?? App.Instance?.OfloConfigStore;
        var cfg = store?.Load();
        _promptEndpoint = ClusterPromptRouter.ResolveLiveEndpoint(store);

        if (_promptSendBtn != null)
            _promptSendBtn.IsEnabled = _promptActiveCts == null && _promptEndpoint.CanSendPrompts;

        if (_promptEndpoint.BlockDiagnostic != null)
        {
            if (_promptEndpointText != null)
                _promptEndpointText.Text = $"{_promptEndpoint.RoleLabel} · {_promptEndpoint.BlockDiagnostic.Summary}";
            if (_promptMetricsText != null)
                _promptMetricsText.Text = _promptEndpoint.IsUnpaired ? "Unpaired" : "Blocked";
            if (_promptSelfHealBtn != null)
                _promptSelfHealBtn.Visibility = Visibility.Collapsed;
            return;
        }

        string cfgModel = _lastStats != null
            ? LocalInferenceView.ResolveDisplayedActiveModel(_lastStats, cfg)
            : (cfg?.ActiveModel?.Tag?.Trim() ?? "");
        if (!string.IsNullOrWhiteSpace(cfgModel) && !cfgModel.Equals("No model in VRAM", StringComparison.OrdinalIgnoreCase))
            EnsureModelInPicker(cfgModel);

        if (triggerProbe)
            _ = RefreshClusterModelsAsync();
        else if (_promptEndpointText != null && string.IsNullOrWhiteSpace(_promptEndpointText.Text))
            _promptEndpointText.Text = $"{_promptEndpoint.RoleLabel} · {_promptEndpoint.PrimaryInferenceUrl}";
    }

    private void EnsureModelInPicker(string modelTag)
    {
        if (_promptModelCombo == null || string.IsNullOrWhiteSpace(modelTag)) return;
        _suppressPickerSync = true;
        try
        {
            for (int i = 0; i < _promptModelCombo.Items.Count; i++)
            {
                if (string.Equals(_promptModelCombo.Items[i]?.ToString(), modelTag, StringComparison.OrdinalIgnoreCase))
                {
                    if (string.IsNullOrWhiteSpace(_selectedPromptModel)
                        || string.Equals(_selectedPromptModel, _lastPromptAutoModel, StringComparison.OrdinalIgnoreCase))
                    {
                        _promptModelCombo.SelectedIndex = i;
                        _selectedPromptModel = modelTag;
                        _lastPromptAutoModel = modelTag;
                    }
                    return;
                }
            }
            _promptModelCombo.Items.Insert(0, modelTag);
            if (string.IsNullOrWhiteSpace(_selectedPromptModel)
                || string.Equals(_selectedPromptModel, _lastPromptAutoModel, StringComparison.OrdinalIgnoreCase))
            {
                _promptModelCombo.SelectedIndex = 0;
                _selectedPromptModel = modelTag;
                _lastPromptAutoModel = modelTag;
            }
        }
        finally
        {
            _suppressPickerSync = false;
        }
    }

    private void PopulatePromptPicker(IReadOnlyList<string> models, string activeModel)
    {
        if (_promptModelCombo == null) return;
        _suppressPickerSync = true;
        try
        {
            _promptModelCombo.Items.Clear();
            foreach (var m in models)
                _promptModelCombo.Items.Add(m);

            string target = !string.IsNullOrWhiteSpace(_selectedPromptModel)
                && !string.Equals(_selectedPromptModel, _lastPromptAutoModel, StringComparison.OrdinalIgnoreCase)
                ? _selectedPromptModel
                : (!string.IsNullOrWhiteSpace(activeModel) ? activeModel : (models.Count > 0 ? models[0] : ""));

            if (!string.IsNullOrWhiteSpace(target))
            {
                int idx = -1;
                for (int i = 0; i < _promptModelCombo.Items.Count; i++)
                {
                    if (string.Equals(_promptModelCombo.Items[i]?.ToString(), target, StringComparison.OrdinalIgnoreCase))
                    {
                        idx = i;
                        break;
                    }
                }
                if (idx >= 0)
                    _promptModelCombo.SelectedIndex = idx;
                else
                {
                    _promptModelCombo.Items.Insert(0, target);
                    _promptModelCombo.SelectedIndex = 0;
                }
                _selectedPromptModel = target;
                _lastPromptAutoModel = activeModel;
            }
        }
        finally
        {
            _suppressPickerSync = false;
        }
    }

    public async Task<ClusterModelProbeResult?> RefreshClusterModelsAsync(CancellationToken ct = default)
    {
        _lastPromptProbeUtc = DateTime.UtcNow;
        var store = _promptConfigStore ?? App.Instance?.OfloConfigStore;
        var cfg = store?.Load();
        _promptEndpoint = ClusterPromptRouter.ResolveLiveEndpoint(store);
        if (!_promptEndpoint.CanSendPrompts) return null;

        long seq = Interlocked.Increment(ref _promptProbeSeq);
        try { _promptProbeCts?.Cancel(); } catch { }
        try { _promptProbeCts?.Dispose(); } catch { }
        var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        cts.CancelAfter(TimeSpan.FromSeconds(5));
        _promptProbeCts = cts;

        var endpoint = _promptEndpoint;
        Func<IReadOnlyList<string>>? localCatalog = !endpoint.IsRemote && store != null
            ? () => new OllamaCatalogService(store).ScanInstalledModels().Select(m => m.Tag).ToList()
            : null;

        ClusterModelProbeResult probe;
        try
        {
            probe = await ClusterModelCatalogReconciler.ProbeEndpointAndCatalogAsync(
                endpoint, cfg, ResolvePromptHttp(), localCatalog, cts.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            return null;
        }

        if (seq != Interlocked.Read(ref _promptProbeSeq)) return probe;

        await Dispatcher.InvokeAsync(() =>
        {
            if (seq != Interlocked.Read(ref _promptProbeSeq)) return;
            PopulatePromptPicker(probe.Models, probe.ActiveModel);
            string poolSuffix = !string.IsNullOrWhiteSpace(probe.PoolMode) ? $" · {probe.PoolMode}" : "";
            if (_promptEndpointText != null)
            {
                _promptEndpointText.Text = probe.EngineHealthy
                    ? $"Connected ({endpoint.RoleLabel}) · {probe.ResolvedBaseUrl}{(string.IsNullOrWhiteSpace(probe.ActiveModel) ? "" : $" · {probe.ActiveModel}")}{poolSuffix}"
                    : (probe.RpcReconfiguring
                        ? $"{endpoint.RoleLabel} ({probe.ResolvedBaseUrl}) · RPC pool reconfiguring..."
                        : $"{endpoint.RoleLabel} ({probe.ResolvedBaseUrl}) · {(probe.RouterReachable ? "Engine starting/offline" : "Unreachable")}");
            }
            if (_promptSelfHealBtn != null)
                _promptSelfHealBtn.Visibility = !probe.EngineHealthy && probe.Diagnostic?.Retryable == true
                    ? Visibility.Visible
                    : Visibility.Collapsed;
            if (probe.EngineHealthy)
                _lastPromptError = null;
        });

        return probe;
    }

    public async Task<ClusterPromptStreamResult> ExecuteClusterPromptAsync(
        string prompt,
        string? modelOverride = null,
        int maxTokens = 512,
        Action<string>? onToken = null,
        CancellationToken ct = default)
    {
        var store = _promptConfigStore ?? App.Instance?.OfloConfigStore;
        var endpoint = ClusterPromptRouter.ResolveLiveEndpoint(store);
        string model = !string.IsNullOrWhiteSpace(modelOverride)
            ? modelOverride.Trim()
            : (!string.IsNullOrWhiteSpace(_selectedPromptModel)
                ? _selectedPromptModel
                : (_lastStats != null
                    ? LocalInferenceView.ResolveDisplayedActiveModel(_lastStats, store?.Load())
                    : (store?.Load().ActiveModel.Tag?.Trim() ?? "default")));
        if (string.IsNullOrWhiteSpace(model) || model.Equals("No model in VRAM", StringComparison.OrdinalIgnoreCase))
            model = "default";

        var msgs = new List<Dictionary<string, string>>
        {
            new() { ["role"] = "user", ["content"] = (prompt ?? "").Trim() }
        };
        return await ClusterPromptStreamingClient.StreamChatAsync(
            endpoint: endpoint,
            model: model,
            messages: msgs,
            maxTokens: maxTokens,
            prefixHash: _promptPrefixHash,
            http: ResolvePromptHttp(),
            onToken: (piece, _) => onToken?.Invoke(piece),
            ct: ct).ConfigureAwait(false);
    }

    private async Task TriggerSelfHealFromUiAsync()
    {
        RefreshPromptEndpointFromConfig(triggerProbe: false);
        if (!_promptEndpoint.CanSendPrompts) return;
        if (_promptSelfHealBtn != null) _promptSelfHealBtn.IsEnabled = false;
        if (_promptMetricsText != null) _promptMetricsText.Text = "Self-healing...";
        try
        {
            var (ok, msg) = await ClusterPromptStreamingClient.TrySelfHealEndpointAsync(_promptEndpoint, ResolvePromptHttp(), CancellationToken.None);
            if (_promptMetricsText != null) _promptMetricsText.Text = ok ? "Self-healed" : "Heal failed";
            if (!ok)
            {
                _lastPromptError = new OfloPromptDiagnostic(
                    "OFLO_ERR_ENGINE_UNAVAILABLE",
                    $"Self-heal failed: {msg}",
                    "Verify monitor :11435 is running and paired bearer token is valid.",
                    Retryable: true);
                EngineWarningBanner.Visibility = Visibility.Visible;
                EngineWarningText.Text = _lastPromptError.FormatSingleLine();
            }
            else
            {
                _lastPromptError = null;
            }
            await RefreshClusterModelsAsync();
        }
        finally
        {
            if (_promptSelfHealBtn != null) _promptSelfHealBtn.IsEnabled = true;
        }
    }

    private void ClearPromptFromUi()
    {
        CancelActivePrompt();
        _promptHistory.Clear();
        _promptPrefixHash = Guid.NewGuid().ToString("N")[..16];
        _lastPromptError = null;
        if (_promptOutputBox != null) _promptOutputBox.Text = "";
        if (_promptOutputBorder != null) _promptOutputBorder.Visibility = Visibility.Collapsed;
        if (_promptClearBtn != null) _promptClearBtn.Visibility = Visibility.Collapsed;
        if (_promptMetricsText != null) _promptMetricsText.Text = "Ready";
    }

    private async Task SendInteractivePromptFromUiAsync()
    {
        string prompt = (_promptInputBox?.Text ?? "").Trim();
        if (string.IsNullOrEmpty(prompt) || _promptActiveCts != null) return;

        RefreshPromptEndpointFromConfig(triggerProbe: false);
        if (!_promptEndpoint.CanSendPrompts) return;

        string model = _promptModelCombo?.SelectedItem?.ToString()?.Trim()
            ?? (!string.IsNullOrWhiteSpace(_selectedPromptModel) ? _selectedPromptModel : "default");
        if (!string.IsNullOrEmpty(_promptHistoryModel) && !string.Equals(_promptHistoryModel, model, StringComparison.OrdinalIgnoreCase))
        {
            _promptHistory.Clear();
            _promptPrefixHash = Guid.NewGuid().ToString("N")[..16];
        }
        _promptHistoryModel = model;

        if (_promptInputBox != null) _promptInputBox.Text = "";
        var userTurn = new Dictionary<string, string> { ["role"] = "user", ["content"] = prompt };
        _promptHistory.Add(userTurn);
        while (_promptHistory.Count > 12) _promptHistory.RemoveAt(0);

        if (_promptOutputBorder != null) _promptOutputBorder.Visibility = Visibility.Visible;
        if (_promptClearBtn != null) _promptClearBtn.Visibility = Visibility.Visible;
        if (_promptOutputBox != null)
        {
            var sb = new StringBuilder(_promptOutputBox.Text ?? "");
            if (sb.Length > 0) sb.AppendLine().AppendLine();
            sb.AppendLine($"YOU: {prompt}").Append("MODEL: ");
            _promptOutputBox.Text = sb.ToString();
            _promptOutputBox.ScrollToEnd();
        }

        long reqId = Interlocked.Increment(ref _promptRequestSeq);
        if (_promptSendBtn != null) _promptSendBtn.IsEnabled = false;
        if (_promptStopBtn != null) _promptStopBtn.Visibility = Visibility.Visible;
        if (_promptMetricsText != null) _promptMetricsText.Text = "Connecting...";
        _lastPromptError = null;

        var cts = new CancellationTokenSource(TimeSpan.FromMinutes(10));
        _promptActiveCts = cts;

        var pendingUi = new StringBuilder();
        var uiSw = Stopwatch.StartNew();
        long lastFlushMs = 0;
        bool flushedFirst = false;
        var endpoint = _promptEndpoint;
        var historySnapshot = new List<Dictionary<string, string>>(_promptHistory);

        void FlushUi(bool force, ClusterPromptMetrics? metrics)
        {
            string delta;
            lock (pendingUi)
            {
                if (!force && pendingUi.Length == 0) return;
                delta = pendingUi.ToString();
                pendingUi.Clear();
            }
            var prio = !flushedFirst
                ? System.Windows.Threading.DispatcherPriority.Render
                : System.Windows.Threading.DispatcherPriority.Background;
            flushedFirst = true;
            _ = Dispatcher.BeginInvoke(new Action(() =>
            {
                if (reqId != Interlocked.Read(ref _promptRequestSeq)) return;
                if (!string.IsNullOrEmpty(delta) && _promptOutputBox != null)
                {
                    _promptOutputBox.AppendText(delta);
                    _promptOutputBox.ScrollToEnd();
                }
                if (metrics != null)
                {
                    if (_promptMetricsText != null) _promptMetricsText.Text = metrics.FormatBadge();
                    if (metrics.DecodeTokPerSec is double tps && tps > 0.05 && (_lastStats?.CurrentTps ?? 0.0) <= 0.05)
                        ThroughputReadoutText.Text = string.Create(CultureInfo.InvariantCulture, $"{tps:0.0} tok/s");
                }
            }), prio);
        }

        try
        {
            var result = await ClusterPromptStreamingClient.StreamChatAsync(
                endpoint: endpoint,
                model: model,
                messages: historySnapshot,
                maxTokens: 1024,
                prefixHash: _promptPrefixHash,
                http: ResolvePromptHttp(),
                onToken: (piece, m) =>
                {
                    lock (pendingUi) pendingUi.Append(piece);
                    long nowMs = uiSw.ElapsedMilliseconds;
                    if (!flushedFirst || nowMs - lastFlushMs >= 33)
                    {
                        lastFlushMs = nowMs;
                        FlushUi(false, m);
                    }
                },
                onStatus: st =>
                {
                    _ = Dispatcher.BeginInvoke(new Action(() =>
                    {
                        if (reqId == Interlocked.Read(ref _promptRequestSeq) && _promptMetricsText != null)
                            _promptMetricsText.Text = st;
                    }));
                },
                ct: cts.Token).ConfigureAwait(false);

            FlushUi(true, result.Metrics);

            await Dispatcher.InvokeAsync(() =>
            {
                if (reqId != Interlocked.Read(ref _promptRequestSeq)) return;
                if (result.Canceled)
                {
                    if (string.IsNullOrEmpty(result.AnswerText) && _promptHistory.Count > 0 && ReferenceEquals(_promptHistory[^1], userTurn))
                        _promptHistory.RemoveAt(_promptHistory.Count - 1);
                    _promptOutputBox?.AppendText(" [stopped]");
                    if (_promptMetricsText != null) _promptMetricsText.Text = "Stopped";
                    return;
                }
                if (result.Error != null)
                {
                    if (_promptHistory.Count > 0 && ReferenceEquals(_promptHistory[^1], userTurn))
                        _promptHistory.RemoveAt(_promptHistory.Count - 1);
                    _lastPromptError = result.Error;
                    _promptOutputBox?.AppendText($"\n{result.Error.FormatTranscriptBlock()}");
                    _promptOutputBox?.ScrollToEnd();
                    if (_promptMetricsText != null) _promptMetricsText.Text = result.Error.ErrorCode;
                    if (_promptSelfHealBtn != null) _promptSelfHealBtn.Visibility = result.Error.Retryable ? Visibility.Visible : Visibility.Collapsed;
                    EngineWarningBanner.Visibility = Visibility.Visible;
                    EngineWarningText.Text = result.Error.FormatSingleLine();
                    return;
                }
                string finalAssistant = !string.IsNullOrEmpty(result.AnswerText) ? result.AnswerText : result.ThinkingText;
                _promptHistory.Add(new Dictionary<string, string> { ["role"] = "assistant", ["content"] = finalAssistant });
                if (_promptMetricsText != null) _promptMetricsText.Text = result.Metrics.FormatBadge();
                if (_promptSelfHealBtn != null) _promptSelfHealBtn.Visibility = Visibility.Collapsed;
            });
        }
        catch (OperationCanceledException)
        {
            await Dispatcher.InvokeAsync(() =>
            {
                if (reqId != Interlocked.Read(ref _promptRequestSeq)) return;
                _promptOutputBox?.AppendText(" [stopped]");
                if (_promptMetricsText != null) _promptMetricsText.Text = "Stopped";
            });
        }
        catch (Exception ex)
        {
            var diag = ClusterPromptDiagnostics.ParseOrClassify(null, null, ex, endpoint.PrimaryInferenceUrl, endpoint.IsRemote);
            await Dispatcher.InvokeAsync(() =>
            {
                if (reqId != Interlocked.Read(ref _promptRequestSeq)) return;
                _lastPromptError = diag;
                _promptOutputBox?.AppendText($"\n{diag.FormatTranscriptBlock()}");
                _promptOutputBox?.ScrollToEnd();
                if (_promptMetricsText != null) _promptMetricsText.Text = diag.ErrorCode;
                if (_promptSelfHealBtn != null) _promptSelfHealBtn.Visibility = diag.Retryable ? Visibility.Visible : Visibility.Collapsed;
                EngineWarningBanner.Visibility = Visibility.Visible;
                EngineWarningText.Text = diag.FormatSingleLine();
            });
        }
        finally
        {
            await Dispatcher.InvokeAsync(() =>
            {
                if (ReferenceEquals(_promptActiveCts, cts))
                    _promptActiveCts = null;
                cts.Dispose();
                if (_promptSendBtn != null) _promptSendBtn.IsEnabled = _promptEndpoint.CanSendPrompts;
                if (_promptStopBtn != null) _promptStopBtn.Visibility = Visibility.Collapsed;
            });
        }
    }

    private void ThroughputSparkCanvas_SizeChanged(object sender, SizeChangedEventArgs e)
        => RedrawThroughputSparkline();

    private void RedrawThroughputSparkline()
    {
        if (ThroughputSparkCanvas == null) return;
        ThroughputSparkCanvas.Children.Clear();
        RenderOptions.SetEdgeMode(ThroughputSparkCanvas, EdgeMode.Unspecified);

        double w = ThroughputSparkCanvas.ActualWidth;
        double h = ThroughputSparkCanvas.ActualHeight;
        if (w < 60 || h < 28) return;

        const double padL = 2, padR = 8, padT = 6, padB = 4;
        double plotW = w - padL - padR;
        double plotH = h - padT - padB;
        if (plotW < 20 || plotH < 16) return;

        var gridBrush = TryFindResource("ChartGridStroke") as Brush
            ?? new SolidColorBrush(Color.FromArgb(32, 245, 245, 247));
        var labelBrush = TryFindResource("TextTertiary") as Brush
            ?? new SolidColorBrush(Color.FromRgb(169, 169, 180));

        foreach (double f in new[] { 0.0, 0.5 })
        {
            double y = padT + plotH * (1.0 - f);
            ThroughputSparkCanvas.Children.Add(new Line
            {
                X1 = padL,
                X2 = padL + plotW,
                Y1 = y,
                Y2 = y,
                Stroke = gridBrush,
                StrokeThickness = 1,
                Opacity = f == 0.0 ? 0.55 : 0.25
            });
        }

        var tps = _lastStats?.TpsHistory;
        if (tps == null || tps.Count < 2)
        {
            var waitLbl = new TextBlock
            {
                Text = "Waiting for live throughput samples...",
                FontSize = 11,
                Foreground = labelBrush
            };
            Canvas.SetLeft(waitLbl, padL + 2);
            Canvas.SetTop(waitLbl, padT + plotH / 2.0 - 8);
            ThroughputSparkCanvas.Children.Add(waitLbl);
            return;
        }

        var localColor = LocalChartRenderer.GetBrushColor(this, "SignalLocal", Color.FromRgb(110, 196, 136));

        {
            double yMax = Math.Max(20.0, Math.Ceiling((tps.Max() * 1.18) / 10.0) * 10.0);
            var tPts = MapSparkPoints(tps, padL, padT, plotW, plotH, yMax);

            var areaGeo = LocalChartRenderer.BuildMonotoneBezierPath(tPts, true, padT + plotH);
            var grad = new LinearGradientBrush { StartPoint = new Point(0, 0), EndPoint = new Point(0, 1) };
            grad.GradientStops.Add(new GradientStop(Color.FromArgb(72, localColor.R, localColor.G, localColor.B), 0.0));
            grad.GradientStops.Add(new GradientStop(Color.FromArgb(18, localColor.R, localColor.G, localColor.B), 0.72));
            grad.GradientStops.Add(new GradientStop(Color.FromArgb(0, localColor.R, localColor.G, localColor.B), 1.0));
            ThroughputSparkCanvas.Children.Add(new Path { Data = areaGeo, Fill = grad });

            var lineGeo = LocalChartRenderer.BuildMonotoneBezierPath(tPts, false, 0);
            ThroughputSparkCanvas.Children.Add(new Path
            {
                Data = lineGeo,
                Stroke = new SolidColorBrush(localColor),
                StrokeThickness = 2.1,
                StrokeLineJoin = PenLineJoin.Round,
                StrokeStartLineCap = PenLineCap.Round,
                StrokeEndLineCap = PenLineCap.Round
            });

            var lastPt = tPts[^1];
            var halo = new Ellipse
            {
                Width = 11,
                Height = 11,
                Fill = new SolidColorBrush(Color.FromArgb(62, localColor.R, localColor.G, localColor.B))
            };
            Canvas.SetLeft(halo, lastPt.X - 5.5);
            Canvas.SetTop(halo, lastPt.Y - 5.5);
            ThroughputSparkCanvas.Children.Add(halo);

            var dot = new Ellipse
            {
                Width = 6,
                Height = 6,
                Fill = new SolidColorBrush(localColor)
            };
            Canvas.SetLeft(dot, lastPt.X - 3);
            Canvas.SetTop(dot, lastPt.Y - 3);
            ThroughputSparkCanvas.Children.Add(dot);
        }
    }

    private static List<Point> MapSparkPoints(List<double> values, double padL, double padT, double plotW, double plotH, double yMax)
    {
        var pts = new List<Point>(values.Count);
        double denom = Math.Max(1, values.Count - 1);
        for (int i = 0; i < values.Count; i++)
        {
            double x = padL + i * (plotW / denom);
            double clamped = Math.Clamp(values[i], 0.0, yMax);
            double y = padT + plotH - (clamped / yMax) * plotH;
            pts.Add(new Point(x, y));
        }
        return pts;
    }
}
