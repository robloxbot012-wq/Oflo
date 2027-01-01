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
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Views.Settings;

namespace LocalAideMonitor.Controls;

/// <summary>
/// Single unified interactive prompt component embedded across ALL 3 prompt surfaces:
/// <c>Settings -> Quick Test</c>, <c>Local -> Inference</c>, and <c>Workflow -> Cluster Quick Prompt</c>.
/// Speaks pure local <c>/v1/chat/completions</c> SSE via <see cref="LocalInferenceClient"/>,
/// eliminates auto-sync lock-in (<see cref="_userExplicitModelId"/> == null follows active model),
/// disables incomplete multi-shard models with tooltips, switches models on <c>:11438</c> before dispatch,
/// and triggers micro-probe Self-Heal on both transport failure and HTTP 500.
/// </summary>
public partial class UnifiedPromptControl : UserControl
{
    public static readonly DependencyProperty ShowPresetsProperty = DependencyProperty.Register(
        nameof(ShowPresets), typeof(bool), typeof(UnifiedPromptControl),
        new PropertyMetadata(false, OnLayoutPropertyChanged));

    public static readonly DependencyProperty CompactModeProperty = DependencyProperty.Register(
        nameof(CompactMode), typeof(bool), typeof(UnifiedPromptControl),
        new PropertyMetadata(false, OnLayoutPropertyChanged));

    public static readonly DependencyProperty HeaderTitleProperty = DependencyProperty.Register(
        nameof(HeaderTitle), typeof(string), typeof(UnifiedPromptControl),
        new PropertyMetadata("Interactive Prompt", OnLayoutPropertyChanged));

    public bool ShowPresets
    {
        get => (bool)GetValue(ShowPresetsProperty);
        set => SetValue(ShowPresetsProperty, value);
    }

    public bool CompactMode
    {
        get => (bool)GetValue(CompactModeProperty);
        set => SetValue(CompactModeProperty, value);
    }

    public string HeaderTitle
    {
        get => (string)GetValue(HeaderTitleProperty);
        set => SetValue(HeaderTitleProperty, value);
    }

    private static readonly HttpClient SharedHttp = LocalInferenceClient.CreateStreamingHttpClient();

    private OfloConfigStore? _configStore;
    private OfloConfigStore? _subscribedStore;
    private StatsPoller? _subscribedPoller;
    private HttpClient? _httpOverride;
    private ClusterPromptEndpoint _endpoint = ClusterPromptRouter.ResolveEndpoint(null);
    private CancellationTokenSource? _activeCts;
    private CancellationTokenSource? _probeCts;
    private long _activeReqId;
    private long _probeSeq;
    private string _sessionPrefixHash = NewSessionHash();
    private readonly List<Dictionary<string, string>> _history = new();
    private string _historyModel = "";

    // Auto-sync invariant: null means "always follow active model"; non-null ONLY when user manually picks a different model.
    private string? _userExplicitModelId;
    private string _currentActiveModel = "";
    private readonly Dictionary<string, UnifiedModelEntry> _entriesByTag = new(StringComparer.OrdinalIgnoreCase);
    private bool _suppressPickerSync;
    private OfloPromptDiagnostic? _lastPromptError;

    public event Action<OfloPromptDiagnostic?>? PromptErrorChanged;
    public event Action<double>? LiveThroughputObserved;

    public OfloPromptDiagnostic? LastPromptError => _lastPromptError;
    public ClusterPromptEndpoint ResolvedEndpoint => _endpoint;
    internal string? UserExplicitModelId => _userExplicitModelId;

    private static string NewSessionHash() => Guid.NewGuid().ToString("N")[..16];

    public UnifiedPromptControl()
    {
        InitializeComponent();
        ApplyLayoutMode();

        Loaded += (_, _) =>
        {
            AttachSubscriptions();
            RefreshView();
        };
        Unloaded += (_, _) =>
        {
            DetachSubscriptions();
            CancelActive();
        };
    }

    private static void OnLayoutPropertyChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is UnifiedPromptControl ctrl)
            ctrl.ApplyLayoutMode();
    }

    private void ApplyLayoutMode()
    {
        if (!IsInitialized) return;
        if (HeaderTitleText != null)
            HeaderTitleText.Text = string.IsNullOrWhiteSpace(HeaderTitle) ? "Interactive Prompt" : HeaderTitle;
        if (PresetsPanel != null)
            PresetsPanel.Visibility = ShowPresets ? Visibility.Visible : Visibility.Collapsed;
        if (RootCard != null)
            RootCard.Padding = CompactMode ? new Thickness(16, 12, 16, 12) : new Thickness(20, 16, 20, 16);
        if (PickerCol != null)
            PickerCol.Width = CompactMode ? new GridLength(240) : new GridLength(260);
        if (TranscriptBox != null)
        {
            TranscriptBox.MinHeight = ShowPresets ? 200 : 64;
            TranscriptBox.MaxHeight = ShowPresets ? 280 : (CompactMode ? 190 : 220);
        }
        if (TranscriptBorder != null && ShowPresets)
        {
            TranscriptBorder.Visibility = Visibility.Visible;
            if (TranscriptBox != null && string.IsNullOrWhiteSpace(TranscriptBox.Text))
                TranscriptBox.Text = "Send a prompt below to test live local /v1/chat/completions SSE streaming.";
        }
    }

    public void Configure(OfloConfigStore? configStore, HttpClient? httpOverride = null)
    {
        DetachSubscriptions();
        _configStore = configStore;
        _httpOverride = httpOverride;
        AttachSubscriptions();
        if (IsInitialized)
            RefreshView();
    }

    public void CancelActive()
    {
        Interlocked.Increment(ref _activeReqId);
        try { _activeCts?.Cancel(); } catch { }
        try { _probeCts?.Cancel(); } catch { }
    }

    public void RefreshView(bool clearExplicitModelSelection = false)
    {
        if (clearExplicitModelSelection)
            _userExplicitModelId = null;
        ResolveTargetFromConfig();
        _ = ProbeEndpointAsync();
    }

    /// <summary>
    /// Pure selection-resolution policy that eliminates the auto-sync lock-in bug:
    /// when <paramref name="userExplicitModelId"/> is null, ALWAYS follow <paramref name="activeModel"/>
    /// (falling back to first selectable model only for display, without pinning).
    /// </summary>
    public static string ResolveEffectiveSelectedModel(
        string? userExplicitModelId,
        string? activeModel,
        IReadOnlyList<UnifiedModelEntry> entries)
    {
        if (!string.IsNullOrWhiteSpace(userExplicitModelId))
        {
            var match = entries.FirstOrDefault(e => e.Tag.Equals(userExplicitModelId.Trim(), StringComparison.OrdinalIgnoreCase) && e.IsSelectable);
            if (match != null) return match.Tag;
        }

        if (!string.IsNullOrWhiteSpace(activeModel))
        {
            var activeEntry = entries.FirstOrDefault(e => e.Tag.Equals(activeModel.Trim(), StringComparison.OrdinalIgnoreCase));
            if (activeEntry == null || activeEntry.IsSelectable)
                return activeModel.Trim();
        }

        var firstSelectable = entries.FirstOrDefault(e => e.IsSelectable);
        return firstSelectable?.Tag ?? "";
    }

    private HttpClient ResolveHttp() => _httpOverride ?? SharedHttp;

    private void AttachSubscriptions()
    {
        var store = _configStore ?? App.Instance?.OfloConfigStore;
        if (!ReferenceEquals(_subscribedStore, store))
        {
            if (_subscribedStore != null) _subscribedStore.ConfigChanged -= OnConfigChanged;
            _subscribedStore = store;
            if (_subscribedStore != null) _subscribedStore.ConfigChanged += OnConfigChanged;
        }

        var poller = App.Instance?.StatsPoller;
        if (!ReferenceEquals(_subscribedPoller, poller))
        {
            if (_subscribedPoller != null)
            {
                _subscribedPoller.ControlSnapshotUpdated -= OnControlSnapshotUpdated;
                _subscribedPoller.CatalogVersionChanged -= OnCatalogVersionChanged;
            }
            _subscribedPoller = poller;
            if (_subscribedPoller != null)
            {
                _subscribedPoller.ControlSnapshotUpdated += OnControlSnapshotUpdated;
                _subscribedPoller.CatalogVersionChanged += OnCatalogVersionChanged;
            }
        }
    }

    private void DetachSubscriptions()
    {
        if (_subscribedStore != null)
        {
            _subscribedStore.ConfigChanged -= OnConfigChanged;
            _subscribedStore = null;
        }
        if (_subscribedPoller != null)
        {
            _subscribedPoller.ControlSnapshotUpdated -= OnControlSnapshotUpdated;
            _subscribedPoller.CatalogVersionChanged -= OnCatalogVersionChanged;
            _subscribedPoller = null;
        }
    }

    private void OnConfigChanged(OfloConfig cfg)
        => _ = Dispatcher.BeginInvoke(new Action(() => RefreshView()));

    private void OnControlSnapshotUpdated(ControlPlaneSnapshot snap)
        => _ = Dispatcher.BeginInvoke(new Action(() => ApplyControlPlaneSnapshot(snap)));

    private void OnCatalogVersionChanged(ulong _ver)
        => _ = Dispatcher.BeginInvoke(new Action(() => _ = ProbeEndpointAsync()));

    private void ApplyControlPlaneSnapshot(ControlPlaneSnapshot snap)
    {
        if (!IsInitialized || snap == null) return;
        if (snap.Models is { Count: > 0 })
        {
            PopulateModelPicker(snap.Models, snap.ActiveModelId);
        }
        else if (!string.IsNullOrWhiteSpace(snap.ActiveModelId))
        {
            _currentActiveModel = snap.ActiveModelId.Trim();
            if (_userExplicitModelId == null)
                SelectTagInPicker(_currentActiveModel);
        }

        if (snap.Readiness == InferenceReadiness.Loading)
        {
            TargetEndpointText.Text = $"{_endpoint.RoleLabel} ({_endpoint.PrimaryInferenceUrl}) · Starting Engine...";
            HideDiagnostic();
        }
        else if (snap.Readiness == InferenceReadiness.Ready)
        {
            string modelSuffix = !string.IsNullOrWhiteSpace(snap.ActiveModelId) ? $" · {snap.ActiveModelId}" : "";
            TargetEndpointText.Text = $"Connected ({_endpoint.RoleLabel}) · {_endpoint.PrimaryInferenceUrl}{modelSuffix}";
            HideDiagnostic();
        }
    }

    private void ResolveTargetFromConfig()
    {
        var store = _configStore ?? App.Instance?.OfloConfigStore;
        var cfg = store?.Load();
        _endpoint = ClusterPromptRouter.ResolveLiveEndpoint(store);

        bool canSend = _activeCts == null && _endpoint.CanSendPrompts;
        SetSendControlsEnabled(canSend);

        if (_endpoint.BlockDiagnostic != null)
        {
            TargetEndpointText.Text = $"{_endpoint.RoleLabel} · {_endpoint.BlockDiagnostic.Summary}";
            MetricsBadgeText.Text = _endpoint.IsUnpaired ? "Unpaired" : "Blocked";
            ShowDiagnostic(_endpoint.BlockDiagnostic, showSelfHeal: false);
            return;
        }

        HideDiagnostic();
        string cfgModel = cfg?.ActiveModel?.Tag?.Trim() ?? "";
        if (!string.IsNullOrWhiteSpace(cfgModel))
            _currentActiveModel = cfgModel;

        // Immediately hydrate from live SSE ControlPlaneSnapshot if already present
        var liveCtrl = App.Instance?.StatsPoller?.LatestControlSnapshot;
        if (liveCtrl != null && !_endpoint.IsRemote)
            ApplyControlPlaneSnapshot(liveCtrl);
    }

    private void PopulateModelPicker(IReadOnlyList<UnifiedModelEntry> entries, string activeModel)
    {
        if (ModelPickerCombo == null) return;
        _suppressPickerSync = true;
        try
        {
            _currentActiveModel = (activeModel ?? "").Trim();
            _entriesByTag.Clear();
            ModelPickerCombo.Items.Clear();

            foreach (var entry in entries)
            {
                if (string.IsNullOrWhiteSpace(entry.Tag)) continue;
                _entriesByTag[entry.Tag] = entry;
                bool complete = entry.IsSelectable;
                string label = complete
                    ? entry.Tag
                    : $"{entry.Tag} · {entry.ShardState.FormatBadge()}";

                var item = new ComboBoxItem
                {
                    Content = label,
                    Tag = entry.Tag,
                    IsEnabled = complete,
                    ToolTip = complete
                        ? $"{entry.DisplayName} · {entry.FormatClassLabel()} · {entry.Quant}"
                        : entry.ShardState.FormatTooltip()
                };
                if (!complete)
                {
                    item.Opacity = 0.55;
                    item.SetResourceReference(Control.ForegroundProperty, "SignalWarning");
                }
                ModelPickerCombo.Items.Add(item);
            }

            string target = ResolveEffectiveSelectedModel(_userExplicitModelId, _currentActiveModel, entries);
            if (!string.IsNullOrWhiteSpace(target))
            {
                SelectTagInPicker(target);
            }
        }
        finally
        {
            _suppressPickerSync = false;
        }
    }

    private void SelectTagInPicker(string tag)
    {
        if (ModelPickerCombo == null || string.IsNullOrWhiteSpace(tag)) return;
        bool prev = _suppressPickerSync;
        _suppressPickerSync = true;
        try
        {
            for (int i = 0; i < ModelPickerCombo.Items.Count; i++)
            {
                if (ModelPickerCombo.Items[i] is ComboBoxItem cbi
                    && cbi.Tag is string t
                    && t.Equals(tag, StringComparison.OrdinalIgnoreCase))
                {
                    ModelPickerCombo.SelectedIndex = i;
                    return;
                }
            }
        }
        finally
        {
            _suppressPickerSync = prev;
        }
    }

    private string ResolveSelectedModelTag()
    {
        if (ModelPickerCombo?.SelectedItem is ComboBoxItem cbi && cbi.Tag is string t && !string.IsNullOrWhiteSpace(t))
            return t.Trim();
        if (!string.IsNullOrWhiteSpace(_userExplicitModelId))
            return _userExplicitModelId!;
        if (!string.IsNullOrWhiteSpace(_currentActiveModel))
            return _currentActiveModel;
        return "default";
    }

    private void ModelPickerCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_suppressPickerSync) return;
        if (ModelPickerCombo?.SelectedItem is ComboBoxItem cbi && cbi.Tag is string tag && !string.IsNullOrWhiteSpace(tag))
        {
            if (_entriesByTag.TryGetValue(tag, out var entry) && !entry.IsSelectable)
            {
                // Never allow selecting an incomplete multi-shard model
                SelectTagInPicker(_currentActiveModel);
                return;
            }
            // Pin ONLY when user chose a model different from active; picking active restores auto-follow
            _userExplicitModelId = tag.Equals(_currentActiveModel, StringComparison.OrdinalIgnoreCase)
                ? null
                : tag.Trim();
        }
    }

    private void ShowDiagnostic(OfloPromptDiagnostic diag, bool showSelfHeal)
    {
        _lastPromptError = diag;
        PromptErrorChanged?.Invoke(diag);
        if (DiagnosticBanner != null && DiagnosticBannerText != null)
        {
            DiagnosticBannerText.Text = diag.FormatSingleLine();
            DiagnosticBanner.Visibility = Visibility.Visible;
        }
        if (DiagnosticSelfHealBtn != null)
            DiagnosticSelfHealBtn.Visibility = showSelfHeal ? Visibility.Visible : Visibility.Collapsed;
        if (SelfHealBtn != null)
            SelfHealBtn.Visibility = showSelfHeal ? Visibility.Visible : Visibility.Collapsed;
    }

    private void HideDiagnostic()
    {
        _lastPromptError = null;
        PromptErrorChanged?.Invoke(null);
        if (DiagnosticBanner != null)
            DiagnosticBanner.Visibility = Visibility.Collapsed;
        if (SelfHealBtn != null)
            SelfHealBtn.Visibility = Visibility.Collapsed;
    }

    private void SetSendControlsEnabled(bool enabled)
    {
        if (SendBtn != null) SendBtn.IsEnabled = enabled;
        if (PresetPingBtn != null) PresetPingBtn.IsEnabled = enabled;
        if (PresetCodeBtn != null) PresetCodeBtn.IsEnabled = enabled;
        if (PresetMathBtn != null) PresetMathBtn.IsEnabled = enabled;
    }

    public async Task<ClusterModelProbeResult?> ProbeEndpointAsync(CancellationToken ct = default)
    {
        if (!IsInitialized) return null;
        ResolveTargetFromConfig();
        if (!_endpoint.CanSendPrompts) return null;

        long seq = Interlocked.Increment(ref _probeSeq);
        try { _probeCts?.Cancel(); } catch { }
        try { _probeCts?.Dispose(); } catch { }
        var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        cts.CancelAfter(TimeSpan.FromSeconds(5));
        _probeCts = cts;

        var endpoint = _endpoint;
        var store = _configStore ?? App.Instance?.OfloConfigStore;
        var cfg = store?.Load();
        TargetEndpointText.Text = $"Probing {endpoint.RoleLabel} ({endpoint.PrimaryInferenceUrl})...";

        Func<IReadOnlyList<UnifiedModelEntry>>? localUnifiedProvider = !endpoint.IsRemote && store != null
            ? () => new GgufModelCatalog(store).ScanUnifiedModels()
            : null;

        ClusterModelProbeResult probe;
        try
        {
            probe = await ClusterModelCatalogReconciler.ProbeEndpointAndCatalogAsync(
                endpoint, cfg, ResolveHttp(), localUnifiedProvider: localUnifiedProvider, ct: cts.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            return null;
        }

        if (seq != Interlocked.Read(ref _probeSeq) || cts.IsCancellationRequested) return probe;

        await Dispatcher.InvokeAsync(() =>
        {
            if (seq != Interlocked.Read(ref _probeSeq)) return;

            var unifiedList = probe.UnifiedModels is { Count: > 0 }
                ? probe.UnifiedModels
                : probe.Models.Select(m => new UnifiedModelEntry(
                    Id: m, Tag: m, DisplayName: m, Family: "", Quant: "GGUF",
                    TotalBytes: 0, ParamBillions: 0, NativeContextLength: 32768,
                    ShardState: GgufShardState.CompleteSingle(0),
                    ModelClass: ModelExecutionClass.Unknown,
                    ShardPaths: Array.Empty<string>())).ToList();

            PopulateModelPicker(unifiedList, probe.ActiveModel);

            string poolSuffix = !string.IsNullOrWhiteSpace(probe.PoolMode) ? $" · {probe.PoolMode}" : "";
            string countSuffix = unifiedList.Count > 0 ? $" · {unifiedList.Count} {(unifiedList.Count == 1 ? "model" : "models")}" : "";
            if (probe.TrainingLocked)
            {
                TargetEndpointText.Text = $"{endpoint.RoleLabel} ({probe.ResolvedBaseUrl}) · Paused (LoRA training active)";
                if (probe.Diagnostic != null) ShowDiagnostic(probe.Diagnostic, showSelfHeal: false);
            }
            else if (probe.RpcReconfiguring)
            {
                TargetEndpointText.Text = $"{endpoint.RoleLabel} ({probe.ResolvedBaseUrl}) · Starting Engine...";
                HideDiagnostic();
            }
            else if (probe.EngineHealthy)
            {
                TargetEndpointText.Text = !string.IsNullOrWhiteSpace(probe.ActiveModel)
                    ? $"Connected ({endpoint.RoleLabel}) · {probe.ResolvedBaseUrl} · {probe.ActiveModel}{poolSuffix}{countSuffix}"
                    : $"Connected ({endpoint.RoleLabel}) · {probe.ResolvedBaseUrl} · Ready{poolSuffix}{countSuffix}";
                if (probe.Diagnostic != null)
                    ShowDiagnostic(probe.Diagnostic, showSelfHeal: false);
                else
                    HideDiagnostic();
            }
            else if (probe.RouterReachable)
            {
                TargetEndpointText.Text = $"{endpoint.RoleLabel} ({probe.ResolvedBaseUrl}) · Starting Engine... ({(string.IsNullOrWhiteSpace(probe.ActiveModel) ? "no model" : probe.ActiveModel)})";
                if (probe.Diagnostic != null) ShowDiagnostic(probe.Diagnostic, showSelfHeal: true);
            }
            else
            {
                TargetEndpointText.Text = $"{endpoint.RoleLabel} ({probe.ResolvedBaseUrl}) · Inference endpoint unreachable";
                if (probe.Diagnostic != null) ShowDiagnostic(probe.Diagnostic, showSelfHeal: true);
            }
        });

        return probe;
    }

    public async Task<LocalInferenceStreamResult> ExecutePromptDirectAsync(
        string prompt,
        string? modelOverride = null,
        int maxTokens = 512,
        Action<string>? onToken = null,
        CancellationToken ct = default)
    {
        var store = _configStore ?? App.Instance?.OfloConfigStore;
        var cfg = store?.Load();
        var endpoint = ClusterPromptRouter.ResolveLiveEndpoint(store);
        string model = !string.IsNullOrWhiteSpace(modelOverride) ? modelOverride.Trim() : ResolveSelectedModelTag();
        var msgs = new List<Dictionary<string, string>>
        {
            new() { ["role"] = "user", ["content"] = (prompt ?? "").Trim() }
        };
        return await LocalInferenceClient.StreamChatAsync(
            endpoint: endpoint,
            model: model,
            messages: msgs,
            maxTokens: maxTokens,
            prefixHash: _sessionPrefixHash,
            http: ResolveHttp(),
            onToken: (piece, _) => onToken?.Invoke(piece),
            ct: ct,
            cfg: cfg).ConfigureAwait(false);
    }

    private void ProbeBtn_Click(object sender, RoutedEventArgs e)
        => RefreshView(clearExplicitModelSelection: true);

    private async void SelfHealBtn_Click(object sender, RoutedEventArgs e)
    {
        ResolveTargetFromConfig();
        if (!_endpoint.CanSendPrompts) return;

        if (SelfHealBtn != null) SelfHealBtn.IsEnabled = false;
        if (DiagnosticSelfHealBtn != null) DiagnosticSelfHealBtn.IsEnabled = false;
        MetricsBadgeText.Text = "Self-healing...";
        var cfg = (_configStore ?? App.Instance?.OfloConfigStore)?.Load();
        string ensureBase = LocalInferenceClient.ResolveControlPlaneEnsureBaseUrl(_endpoint, cfg);
        TargetEndpointText.Text = $"Running micro-probe Self-Heal on {ensureBase}/oflo/engine/ensure...";

        try
        {
            var (ok, msg) = await LocalInferenceClient.TrySelfHealEndpointAsync(_endpoint, ResolveHttp(), CancellationToken.None, cfg);
            MetricsBadgeText.Text = ok ? "Self-healed" : "Heal failed";
            if (!ok)
            {
                ShowDiagnostic(
                    new OfloPromptDiagnostic(
                        "OFLO_ERR_ENGINE_UNAVAILABLE",
                        $"Self-heal failed: {msg}",
                        "Verify control plane (:11438) is running and active GGUF model shards are complete.",
                        Retryable: true),
                    showSelfHeal: true);
            }
            await ProbeEndpointAsync();
        }
        finally
        {
            if (SelfHealBtn != null) SelfHealBtn.IsEnabled = true;
            if (DiagnosticSelfHealBtn != null) DiagnosticSelfHealBtn.IsEnabled = true;
        }
    }

    private void ClearBtn_Click(object sender, RoutedEventArgs e)
    {
        CancelActive();
        _history.Clear();
        _sessionPrefixHash = NewSessionHash();
        TranscriptBox.Text = ShowPresets ? "Send a prompt below to test live local /v1/chat/completions SSE streaming." : "";
        if (!ShowPresets && TranscriptBorder != null)
            TranscriptBorder.Visibility = Visibility.Collapsed;
        MetricsBadgeText.Text = "Ready";
        HideDiagnostic();
    }

    private void PresetPing_Click(object sender, RoutedEventArgs e)
        => _ = SendPromptAsync("Reply with OK and your model name in one short sentence.", 64, clearComposer: false);
    private void PresetCode_Click(object sender, RoutedEventArgs e)
        => _ = SendPromptAsync("Write a concise Python FizzBuzz function for 1..20.", 256, clearComposer: false);
    private void PresetMath_Click(object sender, RoutedEventArgs e)
        => _ = SendPromptAsync("What is 37 * 43? Show one short line of work.", 256, clearComposer: false);

    private void PromptBox_KeyDown(object sender, KeyEventArgs e)
    {
        if (e.Key == Key.Enter && (Keyboard.Modifiers & ModifierKeys.Shift) == 0)
        {
            e.Handled = true;
            if (_activeCts == null && _endpoint.CanSendPrompts)
                _ = SendPromptAsync(PromptBox.Text, 1024, clearComposer: true);
        }
    }

    private void SendBtn_Click(object sender, RoutedEventArgs e)
        => _ = SendPromptAsync(PromptBox.Text, 1024, clearComposer: true);

    private void StopBtn_Click(object sender, RoutedEventArgs e)
        => _activeCts?.Cancel();

    private async Task SendPromptAsync(string rawPrompt, int maxTokens, bool clearComposer)
    {
        string prompt = (rawPrompt ?? "").Trim();
        if (string.IsNullOrEmpty(prompt) || _activeCts != null) return;

        ResolveTargetFromConfig();
        if (!_endpoint.CanSendPrompts) return;

        string model = ResolveSelectedModelTag();
        if (_entriesByTag.TryGetValue(model, out var pickedEntry) && !pickedEntry.IsSelectable)
        {
            ShowDiagnostic(
                new OfloPromptDiagnostic(
                    "OFLO_CLI_ERR_INCOMPLETE_SHARDS",
                    $"Model '{model}' cannot run: {pickedEntry.ShardState.FormatBadge()}.",
                    pickedEntry.ShardState.FormatTooltip(),
                    Retryable: false),
                showSelfHeal: false);
            return;
        }

        if (!string.IsNullOrEmpty(_historyModel) && !string.Equals(_historyModel, model, StringComparison.OrdinalIgnoreCase))
        {
            _history.Clear();
            _sessionPrefixHash = NewSessionHash();
        }
        _historyModel = model;

        if (clearComposer) PromptBox.Text = "";
        var userTurn = new Dictionary<string, string> { ["role"] = "user", ["content"] = prompt };
        _history.Add(userTurn);
        while (_history.Count > 16)
            _history.RemoveAt(0);

        if (TranscriptBorder != null) TranscriptBorder.Visibility = Visibility.Visible;
        var sb = new StringBuilder(TranscriptBox.Text.StartsWith("Send a prompt", StringComparison.Ordinal) ? "" : TranscriptBox.Text);
        if (sb.Length > 0) sb.AppendLine().AppendLine();
        sb.AppendLine($"YOU: {prompt}").Append("MODEL: ");
        TranscriptBox.Text = sb.ToString();
        TranscriptBox.ScrollToEnd();

        long reqId = Interlocked.Increment(ref _activeReqId);
        SetSendControlsEnabled(false);
        StopBtn.Visibility = Visibility.Visible;
        MetricsBadgeText.Text = "Connecting...";
        HideDiagnostic();

        var cts = new CancellationTokenSource(TimeSpan.FromMinutes(10));
        _activeCts = cts;
        var cfg = (_configStore ?? App.Instance?.OfloConfigStore)?.Load();

        // Explicit model switch on :11438 BEFORE dispatch if user chose a different model from active
        if (!string.IsNullOrWhiteSpace(_userExplicitModelId)
            && !string.IsNullOrWhiteSpace(_currentActiveModel)
            && !_userExplicitModelId.Equals(_currentActiveModel, StringComparison.OrdinalIgnoreCase))
        {
            MetricsBadgeText.Text = "Switching model...";
            var (swOk, swMsg) = await LocalInferenceClient.SwitchModelBeforeDispatchAsync(
                _endpoint, _userExplicitModelId, ResolveHttp(), cts.Token, cfg);
            if (reqId != Interlocked.Read(ref _activeReqId)) return;
            if (!swOk)
            {
                if (_history.Count > 0 && ReferenceEquals(_history[^1], userTurn))
                    _history.RemoveAt(_history.Count - 1);
                var diag = new OfloPromptDiagnostic("OFLO_ERR_ENGINE_UNAVAILABLE", $"Model switch failed: {swMsg}", "Check Settings → Models or click Self-Heal.", Retryable: true);
                TranscriptBox.AppendText($"\n{diag.FormatTranscriptBlock()}");
                TranscriptBox.ScrollToEnd();
                MetricsBadgeText.Text = diag.ErrorCode;
                ShowDiagnostic(diag, showSelfHeal: true);
                FinishRequest(cts);
                return;
            }
            _currentActiveModel = _userExplicitModelId;
            _userExplicitModelId = null; // Now matches active model!
        }

        var pacer = new StreamTokenPacer();
        var uiSw = Stopwatch.StartNew();
        PromptExecutionMetrics? latestMetrics = null;
        var metricsGate = new object();
        var endpoint = _endpoint;
        var historySnapshot = new List<Dictionary<string, string>>(_history);

        void ApplyUiChunk(string delta, PromptExecutionMetrics? metrics)
        {
            if (reqId != Interlocked.Read(ref _activeReqId)) return;
            if (!string.IsNullOrEmpty(delta))
            {
                bool stickToBottom = TranscriptBox.ExtentHeight <= TranscriptBox.ViewportHeight + 24
                    || (TranscriptBox.VerticalOffset + TranscriptBox.ViewportHeight >= TranscriptBox.ExtentHeight - 32);
                TranscriptBox.AppendText(delta);
                if (stickToBottom)
                    TranscriptBox.ScrollToEnd();
            }
            if (metrics != null)
            {
                MetricsBadgeText.Text = metrics.FormatBadge();
                if (metrics.MetricsMeasured && metrics.DecodeTokPerSec is double tps && tps > 0.05)
                    LiveThroughputObserved?.Invoke(tps);
            }
        }

        // VSync-locked CompositionTarget.Rendering frame pacer (60/120/144/240 Hz native refresh)
        // eliminates WM_TIMER 15.6 ms quantization judder and glides tokens continuously across
        // MoE/NVMe arrival gaps without start-stop pauses.
        var drainDone = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        TimeSpan lastRenderTime = TimeSpan.MinValue;
        bool renderHooked = false;

        EventHandler? onRenderFrame = null;
        void StopRenderLoop()
        {
            if (!renderHooked) return;
            renderHooked = false;
            if (onRenderFrame != null)
                CompositionTarget.Rendering -= onRenderFrame;
            drainDone.TrySetResult(true);
        }

        onRenderFrame = (_, e) =>
        {
            if (e is RenderingEventArgs re)
            {
                if (re.RenderingTime == lastRenderTime) return;
                lastRenderTime = re.RenderingTime;
            }
            if (reqId != Interlocked.Read(ref _activeReqId))
            {
                StopRenderLoop();
                return;
            }
            string chunk = pacer.DequeueFrame(uiSw.Elapsed.TotalMilliseconds);
            PromptExecutionMetrics? snap;
            lock (metricsGate)
            {
                snap = latestMetrics;
                latestMetrics = null;
            }
            if (!string.IsNullOrEmpty(chunk) || snap != null)
                ApplyUiChunk(chunk, snap);

            if (pacer.IsCompleted && pacer.BufferedLength == 0)
                StopRenderLoop();
        };
        CompositionTarget.Rendering += onRenderFrame;
        renderHooked = true;

        try
        {
            var result = await LocalInferenceClient.StreamChatAsync(
                endpoint: endpoint,
                model: model,
                messages: historySnapshot,
                maxTokens: maxTokens,
                prefixHash: _sessionPrefixHash,
                http: ResolveHttp(),
                onToken: (piece, m) =>
                {
                    string immediate = pacer.Enqueue(piece, uiSw.Elapsed.TotalMilliseconds);
                    if (!string.IsNullOrEmpty(immediate))
                    {
                        _ = Dispatcher.BeginInvoke(
                            new Action(() => ApplyUiChunk(immediate, m)),
                            System.Windows.Threading.DispatcherPriority.Render);
                    }
                    else
                    {
                        lock (metricsGate) latestMetrics = m;
                    }
                },
                onStatus: st =>
                {
                    _ = Dispatcher.BeginInvoke(new Action(() =>
                    {
                        if (reqId == Interlocked.Read(ref _activeReqId))
                            MetricsBadgeText.Text = st;
                    }), System.Windows.Threading.DispatcherPriority.Render);
                },
                ct: cts.Token,
                cfg: cfg).ConfigureAwait(false);

            // On normal completion, let VSync glide the remaining tail smoothly (~110 ms,
            // hard-capped at 350 ms) instead of snapping it onto the screen in one abrupt dump.
            if (!result.Canceled && result.Error == null && pacer.BufferedLength > 0)
            {
                pacer.MarkCompleted();
                await Task.WhenAny(drainDone.Task, Task.Delay(350)).ConfigureAwait(false);
            }

            await Dispatcher.InvokeAsync(() =>
            {
                StopRenderLoop();
                if (reqId != Interlocked.Read(ref _activeReqId)) return;
                string tail = pacer.DrainAll();
                ApplyUiChunk(tail, result.Metrics);
                if (result.Canceled)
                {
                    if (string.IsNullOrEmpty(result.AnswerText) && _history.Count > 0 && ReferenceEquals(_history[^1], userTurn))
                        _history.RemoveAt(_history.Count - 1);
                    TranscriptBox.AppendText(" [stopped]");
                    MetricsBadgeText.Text = "Stopped";
                    return;
                }
                if (result.Error != null)
                {
                    if (_history.Count > 0 && ReferenceEquals(_history[^1], userTurn))
                        _history.RemoveAt(_history.Count - 1);
                    TranscriptBox.AppendText($"\n{result.Error.FormatTranscriptBlock()}");
                    TranscriptBox.ScrollToEnd();
                    MetricsBadgeText.Text = result.Error.ErrorCode;
                    ShowDiagnostic(result.Error, showSelfHeal: result.Error.Retryable);
                    return;
                }

                string finalAssistant = !string.IsNullOrEmpty(result.AnswerText) ? result.AnswerText : result.ThinkingText;
                _history.Add(new Dictionary<string, string> { ["role"] = "assistant", ["content"] = finalAssistant });
                MetricsBadgeText.Text = result.Metrics.FormatBadge();
                HideDiagnostic();
            });
        }
        catch (OperationCanceledException)
        {
            await Dispatcher.InvokeAsync(() =>
            {
                StopRenderLoop();
                if (reqId != Interlocked.Read(ref _activeReqId)) return;
                ApplyUiChunk(pacer.DrainAll(), null);
                TranscriptBox.AppendText(" [stopped]");
                MetricsBadgeText.Text = "Stopped";
            });
        }
        catch (Exception ex)
        {
            var diag = ClusterPromptDiagnostics.ParseOrClassify(null, null, ex, endpoint.PrimaryInferenceUrl, endpoint.IsRemote);
            await Dispatcher.InvokeAsync(() =>
            {
                StopRenderLoop();
                if (reqId != Interlocked.Read(ref _activeReqId)) return;
                ApplyUiChunk(pacer.DrainAll(), null);
                TranscriptBox.AppendText($"\n{diag.FormatTranscriptBlock()}");
                TranscriptBox.ScrollToEnd();
                MetricsBadgeText.Text = diag.ErrorCode;
                ShowDiagnostic(diag, showSelfHeal: diag.Retryable);
            });
        }
        finally
        {
            await Dispatcher.InvokeAsync(() =>
            {
                StopRenderLoop();
                FinishRequest(cts);
            });
        }
    }

    private void FinishRequest(CancellationTokenSource cts)
    {
        if (ReferenceEquals(_activeCts, cts))
            _activeCts = null;
        try { cts.Dispose(); } catch { }
        SetSendControlsEnabled(_endpoint.CanSendPrompts);
        StopBtn.Visibility = Visibility.Collapsed;
    }
}
