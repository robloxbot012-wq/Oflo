using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Threading;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;

namespace LocalAideMonitor.Views.Settings;

public partial class EngineSettingsPanel : UserControl
{
    private static readonly Regex PullPercentRx = new(@"(\d{1,3})\s*%", RegexOptions.Compiled);
    private static readonly string[] KvOptions = { "auto", "q8_0", "q4_0", "f16" };
    private static readonly int?[] ContextOptions = { null, 8192, 16384, 32768, 65536, 131072 };

    internal sealed class ModelChoiceItem
    {
        public OllamaModelDescriptor Descriptor { get; }
        public UnifiedModelEntry? Unified { get; }
        public string SourceLabel { get; }
        public string DisplayLabel { get; }
        public bool IsIncomplete => Unified != null && !Unified.IsSelectable;

        public ModelChoiceItem(OllamaModelDescriptor descriptor, UnifiedModelEntry? unified = null)
        {
            Descriptor = descriptor;
            Unified = unified;
            SourceLabel = GgufModelCatalog.ResolveModelSource(descriptor);
            string sizeText = FormatModelSizeLabel(unified?.TotalBytes > 0 ? unified.TotalBytes : descriptor.SizeBytes);
            string classLabel = unified != null && unified.ModelClass != ModelExecutionClass.Unknown
                ? $" · {unified.FormatClassLabel()}"
                : "";
            string shardSuffix = unified != null && !unified.IsSelectable
                ? $" · [{unified.ShardState.FormatBadge()}]"
                : (descriptor.ShardPaths != null && descriptor.ShardPaths.Length > 1
                    ? $" ({descriptor.ShardPaths.Length} shards)"
                    : "");
            DisplayLabel = $"{descriptor.Tag}   ·   {sizeText}   ·   {SourceLabel}{classLabel}{shardSuffix}";
        }

        private static string FormatModelSizeLabel(long sizeBytes)
        {
            if (sizeBytes <= 0) return "0.0 GB";
            double gb = sizeBytes / (1024.0 * 1024.0 * 1024.0);
            if (gb >= 0.1) return string.Format(CultureInfo.InvariantCulture, "{0:0.0} GB", gb);
            double mb = sizeBytes / (1024.0 * 1024.0);
            return string.Format(CultureInfo.InvariantCulture, "{0:0} MB", mb);
        }

        public override string ToString() => DisplayLabel;
    }

    internal sealed class HfQuantChoiceItem
    {
        public string RepoId { get; }
        public string QuantLabel { get; }
        public string? VariantId { get; }
        public List<string> Filenames { get; }
        public long TotalBytes { get; }
        public string DisplayLabel { get; }

        public HfQuantChoiceItem(string repoId, string quantLabel, List<string> filenames, long totalBytes, string? variantId = null)
        {
            RepoId = repoId;
            QuantLabel = quantLabel;
            VariantId = string.IsNullOrWhiteSpace(variantId) ? null : variantId;
            Filenames = filenames;
            TotalBytes = totalBytes;
            string shardText = filenames.Count > 1 ? $"{filenames.Count} shards" : "single file";
            DisplayLabel = $"{quantLabel}  ·  {FormatBytes(totalBytes)}  ·  {shardText}";
        }

        public override string ToString() => DisplayLabel;
    }

    private OfloConfigStore? _configStore;
    private OfloConfigStore? _subscribedStore;
    private StatsPoller? _subscribedPoller;
    private GgufModelCatalog? _catalog;
    private EngineOrchestratorService? _orchestrator;
    private OfloControlClient? _controlClient;
    private Func<long>? _gpuVramMbProvider;

    private Func<CancellationToken, Task<IReadOnlyList<OllamaModelDescriptor>>>? _remoteFetchModelsAsync;
    private Func<string, CancellationToken, Task<(bool Ok, string Message)>>? _remoteStartPullAsync;
    private Func<CancellationToken, Task<HfDownloadProgress?>>? _remoteGetDownloadStatusAsync;
    private Func<string?, SlotAllocationMode, int, string, CancellationToken, Task<EngineApplyResult>>? _remoteApplyEngineAsync;

    private readonly DispatcherTimer _pullTimer;
    private long _gpuTotalVramMb;
    private SlotAllocationMode _selectedMode = SlotAllocationMode.Auto;
    private int _selectedManualSlots = 4;
    private string _selectedKvType = "auto";
    private string _selectedStrataMode = "auto";
    private ContextWindowMode _selectedContextMode = ContextWindowMode.Auto;
    private int? _selectedManualContextTokens;
    private string _selectedRoutingMode = "medium";
    private bool _suppressUiEvents;
    private bool _hasPendingChanges;
    private int _loadModelsGeneration;
    private string _activeDownloadJobId = "";
    private readonly Dictionary<string, UnifiedModelEntry> _unifiedByTag = new(StringComparer.OrdinalIgnoreCase);
    private IReadOnlyList<OllamaModelDescriptor> _lastRemoteModels = Array.Empty<OllamaModelDescriptor>();
    private OfloRole? _lastObservedRole;
    private string? _lastObservedLanHostIp;
    private string? _lastObservedGgufDirsFp;
    private string? _lastObservedActiveModelTag;

    public bool HasPendingChanges => _hasPendingChanges;

    public event Action<OfloConfig>? ConfigUpdated;
    public event Action? GoToConnectRequested;
    public event Action<LanHostBinding>? ReconnectLastHostRequested;

    public EngineSettingsPanel()
    {
        InitializeComponent();
        ContextWindowSegmented.SetItems("Auto", "8K", "16K", "32K", "64K", "128K");
        StrataModeSegmented.SetItems("Auto", "Off");
        SlotModeSegmented.SetItems("Auto", "Manual");
        ManualSlotsSegmented.SetItems("1", "2", "3", "4", "5", "6", "7", "8");
        KvTypeSegmented.SetItems("Auto", "Q8_0", "Q4_0", "F16");

        StrataModeSegmented.SelectionChanged += idx =>
        {
            if (_suppressUiEvents) return;
            _selectedStrataMode = idx == 1 ? "off" : "auto";
            MarkPendingChanges();
            RecalculateVramPreview();
        };

        ContextWindowSegmented.SelectionChanged += idx =>
        {
            if (_suppressUiEvents) return;
            if (idx <= 0 || idx >= ContextOptions.Length)
            {
                _selectedContextMode = ContextWindowMode.Auto;
                _selectedManualContextTokens = null;
            }
            else
            {
                _selectedContextMode = ContextWindowMode.Manual;
                _selectedManualContextTokens = ContextOptions[idx];
            }
            MarkPendingChanges();
            RecalculateVramPreview();
        };

        SlotModeSegmented.SelectionChanged += idx =>
        {
            if (_suppressUiEvents) return;
            _selectedMode = idx == 1 ? SlotAllocationMode.Manual : SlotAllocationMode.Auto;
            UpdateManualRowState();
            MarkPendingChanges();
            RecalculateVramPreview();
        };

        ManualSlotsSegmented.SelectionChanged += idx =>
        {
            if (_suppressUiEvents) return;
            _selectedManualSlots = Math.Clamp(idx + 1, 1, 8);
            if (_selectedMode != SlotAllocationMode.Manual)
            {
                _selectedMode = SlotAllocationMode.Manual;
                _suppressUiEvents = true;
                SlotModeSegmented.SelectIndex(1, raiseEvent: false);
                _suppressUiEvents = false;
                UpdateManualRowState();
            }
            MarkPendingChanges();
            RecalculateVramPreview();
        };

        KvTypeSegmented.SelectionChanged += idx =>
        {
            if (_suppressUiEvents) return;
            _selectedKvType = (idx >= 0 && idx < KvOptions.Length) ? KvOptions[idx] : "auto";
            MarkPendingChanges();
            RecalculateVramPreview();
        };

        _pullTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(500) };
        _pullTimer.Tick += async (_, _) => await PollPullStatusAsync();
        Loaded += (_, _) =>
        {
            AttachConfigStoreSubscription();
            var store = ResolveConfigStore();
            if (store != null)
                ApplyRoutingPolicyToUi(store.Load().Routing);
        };
        Unloaded += (_, _) =>
        {
            StopTimers();
            DetachConfigStoreSubscription();
        };
        ApplyRoutingPolicyToUi(RoutingPolicyConfig.Default);
    }

    public void Configure(
        OfloConfigStore configStore,
        GgufModelCatalog? catalog = null,
        EngineOrchestratorService? orchestrator = null,
        OfloControlClient? controlClient = null,
        Func<long>? gpuVramMbProvider = null,
        Func<CancellationToken, Task<IReadOnlyList<OllamaModelDescriptor>>>? remoteFetchModelsAsync = null,
        Func<string, CancellationToken, Task<(bool Ok, string Message)>>? remoteStartPullAsync = null,
        Func<CancellationToken, Task<HfDownloadProgress?>>? remoteGetDownloadStatusAsync = null,
        Func<string?, SlotAllocationMode, int, string, CancellationToken, Task<EngineApplyResult>>? remoteApplyEngineAsync = null)
    {
        DetachConfigStoreSubscription();
        _configStore = configStore;
        _catalog = catalog ?? new GgufModelCatalog(configStore);
        _orchestrator = orchestrator ?? new EngineOrchestratorService(configStore, _catalog);
        _controlClient = controlClient;
        _gpuVramMbProvider = gpuVramMbProvider;
        _remoteFetchModelsAsync = remoteFetchModelsAsync;
        _remoteStartPullAsync = remoteStartPullAsync;
        _remoteGetDownloadStatusAsync = remoteGetDownloadStatusAsync;
        _remoteApplyEngineAsync = remoteApplyEngineAsync;
        AttachConfigStoreSubscription();
        RefreshView();
    }

    private OfloConfigStore? ResolveConfigStore() => _configStore ?? App.Instance?.OfloConfigStore;

    private void AttachConfigStoreSubscription()
    {
        var store = ResolveConfigStore();
        if (!ReferenceEquals(_subscribedStore, store))
        {
            if (_subscribedStore != null) _subscribedStore.ConfigChanged -= OnOfloConfigChanged;
            _subscribedStore = store;
            if (_subscribedStore != null) _subscribedStore.ConfigChanged += OnOfloConfigChanged;
        }

        var poller = App.Instance?.StatsPoller;
        if (!ReferenceEquals(_subscribedPoller, poller))
        {
            if (_subscribedPoller != null)
            {
                _subscribedPoller.CatalogVersionChanged -= OnCatalogVersionChanged;
                _subscribedPoller.DownloadProgressUpdated -= OnDownloadProgressUpdated;
            }
            _subscribedPoller = poller;
            if (_subscribedPoller != null)
            {
                _subscribedPoller.CatalogVersionChanged += OnCatalogVersionChanged;
                _subscribedPoller.DownloadProgressUpdated += OnDownloadProgressUpdated;
            }
        }
    }

    private void DetachConfigStoreSubscription()
    {
        if (_subscribedStore != null)
        {
            _subscribedStore.ConfigChanged -= OnOfloConfigChanged;
            _subscribedStore = null;
        }
        if (_subscribedPoller != null)
        {
            _subscribedPoller.CatalogVersionChanged -= OnCatalogVersionChanged;
            _subscribedPoller.DownloadProgressUpdated -= OnDownloadProgressUpdated;
            _subscribedPoller = null;
        }
    }

    private void OnCatalogVersionChanged(ulong _ver)
    {
        Dispatcher.BeginInvoke(new Action(() =>
        {
            if (!IsInitialized) return;
            _ = LoadModelsAsync(forceRefresh: true);
        }));
    }

    private void OnDownloadProgressUpdated(HfDownloadProgress progress)
    {
        Dispatcher.BeginInvoke(new Action(() =>
        {
            if (!IsInitialized || progress == null) return;
            if (!string.IsNullOrWhiteSpace(progress.JobId))
                _activeDownloadJobId = progress.JobId;
            PullProgressPanel.Visibility = Visibility.Visible;
            RenderDownloadProgress(progress);
            if (!progress.IsActive)
            {
                _pullTimer.Stop();
                PullModelBtn.IsEnabled = true;
                if (progress.IsCompleted)
                {
                    ShowApplyBanner("DOWNLOAD COMPLETE", $"Downloaded '{progress.RepoId}' cleanly (all shards verified).", isError: false);
                    _ = LoadModelsAsync(forceRefresh: true);
                }
                else
                {
                    bool cancelled = string.Equals(progress.Phase, "cancelled", StringComparison.OrdinalIgnoreCase);
                    ShowApplyBanner(
                        cancelled ? "DOWNLOAD CANCELLED" : "DOWNLOAD FAILED",
                        string.IsNullOrWhiteSpace(progress.Error) ? (string.IsNullOrWhiteSpace(progress.StatusText) ? $"Status: {progress.Phase}" : progress.StatusText) : progress.Error!,
                        isError: !cancelled);
                }
            }
        }));
    }

    private static string BuildGgufDirsFingerprint(OfloConfig cfg)
    {
        var dirs = cfg.GgufModelDirs ?? new List<string>();
        return string.Join("|", dirs) + "|" + (cfg.OllamaModelsDir ?? "");
    }

    private void MarkPendingChanges()
    {
        if (_suppressUiEvents) return;
        _hasPendingChanges = true;
        UpdatePendingChangesBar();
    }

    private void ClearPendingChanges()
    {
        _hasPendingChanges = false;
        UpdatePendingChangesBar();
    }

    private void UpdatePendingChangesBar()
    {
        if (PendingChangesBar == null) return;
        PendingChangesBar.Visibility = _hasPendingChanges ? Visibility.Visible : Visibility.Collapsed;
    }

    private void DiscardPending_Click(object sender, RoutedEventArgs e)
    {
        ClearPendingChanges();
        RefreshView();
    }

    private void OnOfloConfigChanged(OfloConfig cfg)
    {
        Dispatcher.BeginInvoke(new Action(() =>
        {
            if (!IsInitialized) return;
            ApplyRoutingPolicyToUi(cfg.Routing);

            string lanIp = cfg.LanHost?.Ip ?? "";
            string ggufDirsFp = BuildGgufDirsFingerprint(cfg);
            string activeTag = cfg.ActiveModel?.Tag ?? "";
            bool structuralChange = (_lastObservedRole.HasValue && _lastObservedRole.Value != cfg.Role)
                || (_lastObservedLanHostIp != null && !string.Equals(_lastObservedLanHostIp, lanIp, StringComparison.OrdinalIgnoreCase))
                || (_lastObservedGgufDirsFp != null && !string.Equals(_lastObservedGgufDirsFp, ggufDirsFp, StringComparison.OrdinalIgnoreCase));

            _lastObservedRole = cfg.Role;
            _lastObservedLanHostIp = lanIp;
            _lastObservedGgufDirsFp = ggufDirsFp;

            if (structuralChange)
            {
                _lastObservedActiveModelTag = activeTag;
                _lastRemoteModels = Array.Empty<OllamaModelDescriptor>();
                RefreshView();
                return;
            }

            if (!_suppressUiEvents && cfg.Slots != null)
            {
                _suppressUiEvents = true;
                try
                {
                    _selectedMode = cfg.Slots.Mode;
                    _selectedManualSlots = Math.Clamp(cfg.Slots.ManualCount, 1, 8);
                    _selectedKvType = StrataPlanClient.NormalizeKvCacheMode(cfg.Slots.KvCacheType);
                    _selectedStrataMode = StrataPlanClient.NormalizeStrataMode(cfg.StrataMode);
                    _selectedContextMode = cfg.Slots.ContextMode;
                    _selectedManualContextTokens = cfg.Slots.ContextMode == ContextWindowMode.Manual
                        ? (cfg.Slots.ManualContextTokens ?? cfg.Slots.KvPerSlotTokens)
                        : null;
                    ContextWindowSegmented.SelectIndex(ResolveContextSegmentIndex(_selectedContextMode, _selectedManualContextTokens), raiseEvent: false);
                    StrataModeSegmented.SelectIndex(_selectedStrataMode == "off" ? 1 : 0, raiseEvent: false);
                    SlotModeSegmented.SelectIndex(_selectedMode == SlotAllocationMode.Manual ? 1 : 0, raiseEvent: false);
                    ManualSlotsSegmented.SelectIndex(_selectedManualSlots - 1, raiseEvent: false);
                    int kvIdx = Array.FindIndex(KvOptions, k => k.Equals(_selectedKvType, StringComparison.OrdinalIgnoreCase));
                    KvTypeSegmented.SelectIndex(kvIdx >= 0 ? kvIdx : 0, raiseEvent: false);
                }
                finally { _suppressUiEvents = false; }

                if (!string.Equals(_lastObservedActiveModelTag, activeTag, StringComparison.OrdinalIgnoreCase))
                {
                    _lastObservedActiveModelTag = activeTag;
                    if (!string.IsNullOrWhiteSpace(activeTag))
                    {
                        bool inCombo = false;
                        for (int i = 0; i < ModelComboBox.Items.Count; i++)
                        {
                            if (ModelComboBox.Items[i] is ModelChoiceItem item
                                && item.Descriptor.Tag.Equals(activeTag, StringComparison.OrdinalIgnoreCase))
                            {
                                inCombo = true;
                                break;
                            }
                        }
                        if (inCombo)
                            SyncSelectedModelInCombo(activeTag);
                        else
                            _ = LoadModelsAsync(forceRefresh: false);
                    }
                }

                UpdateManualRowState();
                RecalculateVramPreview();
            }
        }));
    }

    private void ApplyRoutingPolicyToUi(RoutingPolicyConfig? policy)
    {
        if (!IsInitialized) return;
        var effective = policy ?? RoutingPolicyConfig.Default;
        string mode = RoutingPolicyConfig.NormalizeMode(effective.Mode);
        _selectedRoutingMode = mode;

        _suppressUiEvents = true;
        AutoEscalateOnFailureBox.IsChecked = effective.AutoEscalateOnFailure;
        _suppressUiEvents = false;

        ApplyRouteCardVisual(RouteLowCardBtn, RouteLowBadge, RouteLowBadgeText, RouteLowTagline,
            isActive: mode == "low", activeBrushKey: "SignalCloud", activeTintKey: "TintBlueBg");
        ApplyRouteCardVisual(RouteMedCardBtn, RouteMedBadge, RouteMedBadgeText, RouteMedTagline,
            isActive: mode == "medium", activeBrushKey: "SignalLocal", activeTintKey: "TintLocalBg");
        ApplyRouteCardVisual(RouteAggCardBtn, RouteAggBadge, RouteAggBadgeText, RouteAggTagline,
            isActive: mode == "aggressive", activeBrushKey: "SignalWarning", activeTintKey: "TintWarningBg");

        (string label, string fgKey, string bgKey) = mode switch
        {
            "low" => ("Low · Cloud-First", "SignalCloud", "TintBlueBg"),
            "aggressive" => ("Aggressive · Max Offload", "SignalWarning", "TintWarningBg"),
            _ => ("Medium · Recommended", "SignalLocal", "TintLocalBg")
        };
        RoutingModeStatusBadgeText.Text = label;
        RoutingModeStatusBadge.Background = System.Windows.Media.Brushes.Transparent;
        RoutingModeStatusBadge.BorderThickness = new Thickness(0);
        RoutingModeStatusBadgeText.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");

        var parsedRoute = RoutingPolicyConfig.ParseEnum(mode);
        RoutingTradeoffBanner.Content = OptionTradeoffCatalog.ForRoutingMode(parsedRoute);
        AutoEscalateTradeoffBanner.Content = OptionTradeoffCatalog.ForAutoEscalate(effective.AutoEscalateOnFailure);
    }

    private static void ApplyRouteCardVisual(
        Button cardBtn,
        Border badge,
        TextBlock badgeText,
        TextBlock tagline,
        bool isActive,
        string activeBrushKey,
        string activeTintKey)
    {
        _ = activeBrushKey;
        _ = activeTintKey;
        if (isActive)
        {
            cardBtn.SetResourceReference(Button.BackgroundProperty, "SurfaceGlassThumb");
            cardBtn.SetResourceReference(Button.BorderBrushProperty, "GlassSpecularBorder");
            cardBtn.BorderThickness = new Thickness(1);
            badge.Visibility = Visibility.Collapsed;
            badgeText.Text = "Active";
            tagline.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
        }
        else
        {
            cardBtn.SetResourceReference(Button.BackgroundProperty, "SurfaceControl");
            cardBtn.BorderBrush = System.Windows.Media.Brushes.Transparent;
            cardBtn.BorderThickness = new Thickness(1);
            badge.Visibility = Visibility.Collapsed;
            badgeText.Text = "Select";
            tagline.SetResourceReference(TextBlock.ForegroundProperty, "TextTertiary");
        }
    }

    private void RouteCard_Click(object sender, RoutedEventArgs e)
    {
        if (!IsInitialized || _suppressUiEvents || sender is not FrameworkElement fe || fe.Tag is not string rawTag)
            return;

        string nextMode = RoutingPolicyConfig.NormalizeMode(rawTag);
        SaveRoutingPolicyUpdate(nextMode, AutoEscalateOnFailureBox.IsChecked ?? true);
    }

    private void AutoEscalateOnFailureBox_Click(object sender, RoutedEventArgs e)
    {
        if (!IsInitialized || _suppressUiEvents)
            return;

        SaveRoutingPolicyUpdate(_selectedRoutingMode, AutoEscalateOnFailureBox.IsChecked ?? true);
    }

    private void SaveRoutingPolicyUpdate(string mode, bool autoEscalate)
    {
        var store = ResolveConfigStore();
        if (store == null)
        {
            ApplyRoutingPolicyToUi(new RoutingPolicyConfig { Mode = mode, AutoEscalateOnFailure = autoEscalate });
            return;
        }

        var current = store.Load();
        var curRouting = current.Routing ?? new RoutingPolicyConfig();
        var nextRouting = curRouting with
        {
            Mode = RoutingPolicyConfig.NormalizeMode(mode),
            AutoEscalateOnFailure = autoEscalate
        };

        var (saved, _) = store.SaveConfig(current with { Routing = nextRouting }, projectCompatFiles: true);
        ApplyRoutingPolicyToUi(saved.Routing);
        ConfigUpdated?.Invoke(saved);

        if (OfloConfigStore.UsesRemoteServerEngine(saved)
            && OfloConfigStore.ResolveEngineTargetMode(saved) == EngineTargetMode.ClientPaired)
        {
            RoutingSyncFeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "SignalCloud");
            RoutingSyncFeedbackText.Text = OfloConfigStore.IsClusterConsumerHost(saved)
                ? "Syncing to Main Server PC..."
                : "Syncing to GPU Server...";
            _ = SyncRoutingPolicyRemoteAsync(store, saved.Routing);
        }
        else
        {
            RoutingSyncFeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
            RoutingSyncFeedbackText.Text = $"Saved ({saved.Routing.Mode})";
        }
    }

    private async Task SyncRoutingPolicyRemoteAsync(OfloConfigStore store, RoutingPolicyConfig routing)
    {
        OfloControlClient? owned = null;
        try
        {
            var client = _controlClient ?? App.Instance?.OfloControlClient ?? (owned = new OfloControlClient(store));
            var res = await client.SetRoutingModeAsync(routing, ct: CancellationToken.None).ConfigureAwait(false);
            await Dispatcher.InvokeAsync(() =>
            {
                if (!IsInitialized) return;
                if (res.Ok)
                {
                    RoutingSyncFeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
                    RoutingSyncFeedbackText.Text = $"Synced ({routing.Mode})";
                }
                else
                {
                    RoutingSyncFeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "SignalWarning");
                    RoutingSyncFeedbackText.Text = "Saved locally (Host unreachable)";
                }
            });
        }
        catch
        {
            await Dispatcher.InvokeAsync(() =>
            {
                if (!IsInitialized) return;
                RoutingSyncFeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "SignalWarning");
                RoutingSyncFeedbackText.Text = "Saved locally (Host unreachable)";
            });
        }
        finally
        {
            owned?.Dispose();
        }
    }

    public void RefreshView()
    {
        var store = ResolveConfigStore();
        if (store == null) return;
        AttachConfigStoreSubscription();
        var cfg = store.Load();
        ApplyRoutingPolicyToUi(cfg.Routing);
        RoutingSyncFeedbackText.Text = "";
        var targetMode = OfloConfigStore.ResolveEngineTargetMode(cfg);

        // When a remote-engine PC (CLIENT PC or Cluster Host PC) is unpaired, short-circuit local
        // Ollama/GPU scanning completely so models are never duplicated locally on the wrong machine.
        if (targetMode == EngineTargetMode.ClientUnpaired)
        {
            StopTimers();
            HideDownloadProgressPanel();
            UnpairedClientGateCard.Visibility = Visibility.Visible;
            EngineControlsPanel.Visibility = Visibility.Collapsed;

            bool isClusterHost = OfloConfigStore.IsClusterConsumerHost(cfg);
            if (UnpairedGateBadgeText != null)
                UnpairedGateBadgeText.Text = isClusterHost ? "Cluster Host · Not Paired" : "Client PC · Not Paired";
            if (UnpairedGateTitleText != null)
                UnpairedGateTitleText.Text = isClusterHost ? "Pair With Your Main Server" : "Not Paired to Main Server";
            if (UnpairedGateBodyText != null)
                UnpairedGateBodyText.Text = isClusterHost
                    ? "Pair with your Main Server in Network & Cluster to browse and download models. Models and slots run on your Main Server so duplicate files are never downloaded locally."
                    : "Local GGUF models and GPU slots are hidden while this PC runs in Client mode so you never edit the wrong computer. Pair your Main Server over private LAN to manage models, context window, and slots.";

            if (cfg.LastKnownLanHost != null && !string.IsNullOrWhiteSpace(cfg.LastKnownLanHost.Ip))
            {
                UnpairedLastHostBox.Visibility = Visibility.Visible;
                string hostKind = isClusterHost ? "Main Server PC" : "GPU Server";
                UnpairedLastHostText.Text = $"Last known {hostKind}: {cfg.LastKnownLanHost.HostName} ({cfg.LastKnownLanHost.Ip})";
                ReconnectLastHostGateBtn.Visibility = Visibility.Visible;
            }
            else
            {
                UnpairedLastHostBox.Visibility = Visibility.Collapsed;
                ReconnectLastHostGateBtn.Visibility = Visibility.Collapsed;
            }
            return;
        }

        UnpairedClientGateCard.Visibility = Visibility.Collapsed;
        EngineControlsPanel.Visibility = Visibility.Visible;

        _suppressUiEvents = true;
        _selectedMode = cfg.Slots.Mode;
        _selectedManualSlots = Math.Clamp(cfg.Slots.ManualCount, 1, 8);
        _selectedKvType = StrataPlanClient.NormalizeKvCacheMode(cfg.Slots.KvCacheType);
        _selectedStrataMode = StrataPlanClient.NormalizeStrataMode(cfg.StrataMode);
        _selectedContextMode = cfg.Slots.ContextMode;
        _selectedManualContextTokens = cfg.Slots.ContextMode == ContextWindowMode.Manual
            ? (cfg.Slots.ManualContextTokens ?? cfg.Slots.KvPerSlotTokens)
            : null;

        ContextWindowSegmented.SelectIndex(ResolveContextSegmentIndex(_selectedContextMode, _selectedManualContextTokens), raiseEvent: false);
        StrataModeSegmented.SelectIndex(_selectedStrataMode == "off" ? 1 : 0, raiseEvent: false);
        SlotModeSegmented.SelectIndex(_selectedMode == SlotAllocationMode.Manual ? 1 : 0, raiseEvent: false);
        ManualSlotsSegmented.SelectIndex(_selectedManualSlots - 1, raiseEvent: false);
        int kvIdx = Array.FindIndex(KvOptions, k => k.Equals(_selectedKvType, StringComparison.OrdinalIgnoreCase));
        KvTypeSegmented.SelectIndex(kvIdx >= 0 ? kvIdx : 0, raiseEvent: false);
        _suppressUiEvents = false;

        UpdateManualRowState();
        UpdateTargetBadge(cfg, targetMode);
        ClearPendingChanges();
        _lastObservedRole = cfg.Role;
        _lastObservedLanHostIp = cfg.LanHost?.Ip ?? "";
        _lastObservedGgufDirsFp = BuildGgufDirsFingerprint(cfg);
        _lastObservedActiveModelTag = cfg.ActiveModel?.Tag ?? "";
        _ = LoadModelsAsync();
        _ = HydrateActiveDownloadsAsync();
    }

    private async Task HydrateActiveDownloadsAsync()
    {
        try
        {
            var latestSnap = App.Instance?.StatsPoller?.LatestControlSnapshot;
            var activeDl = latestSnap?.ActiveDownloads?.FirstOrDefault(d => d.IsActive);
            if (activeDl != null)
            {
                _activeDownloadJobId = activeDl.JobId;
                PullProgressPanel.Visibility = Visibility.Visible;
                PullModelBtn.IsEnabled = false;
                RenderDownloadProgress(activeDl);
                if (!_pullTimer.IsEnabled) _pullTimer.Start();
                return;
            }
            HideDownloadProgressPanel();
            var store = ResolveConfigStore();
            if (store == null) return;
            OfloControlClient? owned = null;
            try
            {
                var client = _controlClient ?? App.Instance?.OfloControlClient ?? (owned = new OfloControlClient(store));
                var res = await client.GetHfDownloadsAsync(ct: CancellationToken.None).ConfigureAwait(false);
                var running = res.Ok ? res.Data?.FirstOrDefault(d => d.IsActive) : null;
                if (running != null)
                {
                    await Dispatcher.InvokeAsync(() =>
                    {
                        _activeDownloadJobId = running.JobId;
                        PullProgressPanel.Visibility = Visibility.Visible;
                        PullModelBtn.IsEnabled = false;
                        RenderDownloadProgress(running);
                        if (!_pullTimer.IsEnabled) _pullTimer.Start();
                    });
                }
            }
            finally { owned?.Dispose(); }
        }
        catch { }
    }

    public void RenderDownloadProgressForPreview(HfDownloadProgress state)
    {
        if (state == null) return;
        PullTagBox.Text = state.RepoId;
        PullProgressPanel.Visibility = Visibility.Visible;
        RenderDownloadProgress(state);
    }

    public void StopTimers()
    {
        _pullTimer.Stop();
    }

    private void HideDownloadProgressPanel()
    {
        if (PullProgressPanel != null)
            PullProgressPanel.Visibility = Visibility.Collapsed;
        _activeDownloadJobId = "";
        if (PullModelBtn != null)
            PullModelBtn.IsEnabled = true;
        if (_pullTimer != null)
            _pullTimer.Stop();
    }

    private void GoToConnectTab_Click(object sender, RoutedEventArgs e)
    {
        GoToConnectRequested?.Invoke();
    }

    private void ReconnectLastHostGate_Click(object sender, RoutedEventArgs e)
    {
        var last = _configStore?.Load().LastKnownLanHost;
        if (last != null)
            ReconnectLastHostRequested?.Invoke(last);
        else
            GoToConnectRequested?.Invoke();
    }

    private void UpdateTargetBadge(OfloConfig cfg, EngineTargetMode targetMode)
    {
        EngineTargetBadge.SetResourceReference(Border.BackgroundProperty, "SurfaceControl");
        EngineTargetBadge.BorderBrush = Brushes.Transparent;
        EngineTargetBadge.BorderThickness = new Thickness(0);
        if (targetMode == EngineTargetMode.ClientPaired && cfg.LanHost != null)
        {
            if (OfloConfigStore.IsClusterConsumerHost(cfg))
            {
                EngineTargetBadgeText.Text = $"Server PC · {cfg.LanHost.Ip}";
                EngineTargetBadgeText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
            }
            else
            {
                EngineTargetBadgeText.Text = $"Paired Server · {cfg.LanHost.Ip}";
                EngineTargetBadgeText.SetResourceReference(TextBlock.ForegroundProperty, "SignalCloud");
            }
        }
        else if (OfloConfigStore.IsClusterServer(cfg))
        {
            EngineTargetBadgeText.Text = "Cluster Server";
            EngineTargetBadgeText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
        }
        else if (cfg.Role == OfloRole.Host)
        {
            EngineTargetBadgeText.Text = "GPU Server";
            EngineTargetBadgeText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
        }
        else
        {
            EngineTargetBadgeText.Text = "This PC";
            EngineTargetBadgeText.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
        }
    }

    private void UpdateManualRowState()
    {
        bool manual = _selectedMode == SlotAllocationMode.Manual;
        ManualSlotsSegmented.Opacity = manual ? 1.0 : 0.45;
        ManualSlotsLabel.Text = manual ? "Manual Slot Count (1..8)" : "Manual Slot Count (click to override Auto)";
    }

    /// <summary>
    /// Merges and deduplicates model descriptors across Host / Cluster / Ollama / Hugging Face / Local GGUF
    /// sources without dropping standalone <c>gguf/</c> models or active selections.
    /// </summary>
    internal static IReadOnlyList<OllamaModelDescriptor> MergeModelListsForDisplay(
        IReadOnlyList<OllamaModelDescriptor>? primaryModels,
        IReadOnlyList<OllamaModelDescriptor>? supplementalModels,
        ActiveModelSelection? activeModel,
        long gpuTotalVramMb = 0)
    {
        var byTag = new Dictionary<string, OllamaModelDescriptor>(StringComparer.OrdinalIgnoreCase);
        var byShardSig = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);

        static string ComputeShardSignature(OllamaModelDescriptor d)
        {
            if (d.ShardPaths == null || d.ShardPaths.Length == 0) return "";
            var norm = d.ShardPaths
                .Where(p => !string.IsNullOrWhiteSpace(p))
                .Select(p => p.Trim().Replace('/', '\\').ToLowerInvariant())
                .OrderBy(p => p, StringComparer.OrdinalIgnoreCase)
                .ToArray();
            return norm.Length > 0 ? string.Join("|", norm) : "";
        }

        static int RichnessScore(OllamaModelDescriptor d)
        {
            int score = 0;
            if (d.Gguf != null) score += 100;
            if (d.ShardPaths != null && d.ShardPaths.Length > 0) score += 40;
            if (d.SizeBytes > 0) score += 20;
            if (!string.IsNullOrWhiteSpace(d.Family) && !d.Family.Equals("unknown", StringComparison.OrdinalIgnoreCase)) score += 10;
            if (!string.IsNullOrWhiteSpace(d.Quant) && !d.Quant.Equals("GGUF", StringComparison.OrdinalIgnoreCase)) score += 10;
            if (d.Capabilities != null && d.Capabilities.CanStageForLlamaServer) score += 15;
            return score;
        }

        static OllamaModelDescriptor MergePair(OllamaModelDescriptor a, OllamaModelDescriptor b)
        {
            var preferred = RichnessScore(b) > RichnessScore(a) ? b : a;
            var secondary = ReferenceEquals(preferred, a) ? b : a;
            var gguf = preferred.Gguf ?? secondary.Gguf;
            var shards = (preferred.ShardPaths != null && preferred.ShardPaths.Length > 0)
                ? preferred.ShardPaths
                : (secondary.ShardPaths ?? Array.Empty<string>());
            var digests = (preferred.ShardDigests != null && preferred.ShardDigests.Length > 0)
                ? preferred.ShardDigests
                : (secondary.ShardDigests ?? Array.Empty<string>());
            long sizeBytes = preferred.SizeBytes > 0 ? preferred.SizeBytes : secondary.SizeBytes;
            string family = !string.IsNullOrWhiteSpace(preferred.Family) && !preferred.Family.Equals("unknown", StringComparison.OrdinalIgnoreCase)
                ? preferred.Family : secondary.Family;
            string paramSize = !string.IsNullOrWhiteSpace(preferred.ParamSize) && !preferred.ParamSize.Equals("unknown", StringComparison.OrdinalIgnoreCase)
                ? preferred.ParamSize : secondary.ParamSize;
            string quant = !string.IsNullOrWhiteSpace(preferred.Quant) && !preferred.Quant.Equals("GGUF", StringComparison.OrdinalIgnoreCase)
                ? preferred.Quant : secondary.Quant;
            int nativeCtx = preferred.NativeContextLength > 0 ? preferred.NativeContextLength : secondary.NativeContextLength;
            return preferred with
            {
                Family = family,
                ParamSize = paramSize,
                Quant = quant,
                SizeBytes = sizeBytes,
                NativeContextLength = nativeCtx,
                ShardPaths = shards,
                ShardDigests = digests,
                Gguf = gguf
            };
        }

        void AddOrMerge(OllamaModelDescriptor? model)
        {
            if (model == null || string.IsNullOrWhiteSpace(model.Tag)) return;
            string tag = model.Tag.Trim();
            string shardSig = ComputeShardSignature(model);

            if (byTag.TryGetValue(tag, out var existingByTag))
            {
                byTag[tag] = MergePair(existingByTag, model);
                return;
            }

            if (!string.IsNullOrEmpty(shardSig) && byShardSig.TryGetValue(shardSig, out string? existingTag)
                && byTag.TryGetValue(existingTag, out var existingByShard))
            {
                byTag[existingTag] = MergePair(existingByShard, model);
                return;
            }

            byTag[tag] = model;
            if (!string.IsNullOrEmpty(shardSig))
                byShardSig[shardSig] = tag;
        }

        if (primaryModels != null)
        {
            foreach (var m in primaryModels) AddOrMerge(m);
        }
        if (supplementalModels != null)
        {
            foreach (var m in supplementalModels) AddOrMerge(m);
        }

        // Preserve active model selection (including active standalone GGUF) if not already in the merged list
        if (activeModel != null && !string.IsNullOrWhiteSpace(activeModel.Tag) && !byTag.ContainsKey(activeModel.Tag.Trim()))
        {
            var autoSlot = StrataPlanClient.BuildPreviewSlotConfig(
                activeModel.SizeBytes,
                activeModel.Gguf,
                gpuTotalVramMb,
                mode: SlotAllocationMode.Auto,
                manualCount: 4,
                kvCacheType: "auto");
            var synthesized = new OllamaModelDescriptor(
                Tag: activeModel.Tag.Trim(),
                Digest: activeModel.Digest ?? "",
                Family: string.IsNullOrWhiteSpace(activeModel.Family) ? "unknown" : activeModel.Family,
                ParamSize: string.IsNullOrWhiteSpace(activeModel.ParamSize) ? "unknown" : activeModel.ParamSize,
                Quant: string.IsNullOrWhiteSpace(activeModel.Quant) ? "GGUF" : activeModel.Quant,
                SizeBytes: activeModel.SizeBytes,
                NativeContextLength: activeModel.NativeContextLength > 0 ? activeModel.NativeContextLength : (activeModel.Gguf?.ContextLength ?? 32768),
                ShardPaths: activeModel.GgufPaths ?? Array.Empty<string>(),
                ShardDigests: string.IsNullOrWhiteSpace(activeModel.Digest) ? Array.Empty<string>() : new[] { activeModel.Digest },
                Capabilities: activeModel.Capabilities ?? ModelCapabilityFlags.SafeDefault,
                Gguf: activeModel.Gguf,
                AutoSlotPreview: autoSlot);
            AddOrMerge(synthesized);
        }

        string activeTag = activeModel?.Tag?.Trim() ?? "";
        return byTag.Values
            .OrderByDescending(m => !string.IsNullOrEmpty(activeTag) && m.Tag.Equals(activeTag, StringComparison.OrdinalIgnoreCase))
            .ThenBy(m => m.Tag, StringComparer.OrdinalIgnoreCase)
            .ToList();
    }

    internal static string FormatModelCountSummary(IReadOnlyList<OllamaModelDescriptor> models)
    {
        if (models == null || models.Count == 0) return "";
        int hf = 0, localGguf = 0;
        foreach (var m in models)
        {
            string src = GgufModelCatalog.ResolveModelSource(m);
            if (src.Equals(GgufModelCatalog.SourceHuggingFace, StringComparison.OrdinalIgnoreCase)) hf++;
            else localGguf++;
        }
        var parts = new List<string>(2);
        if (hf > 0) parts.Add($"{hf} HuggingFace");
        if (localGguf > 0) parts.Add($"{localGguf} Local GGUF");
        return parts.Count > 0 ? $" ({string.Join(" · ", parts)})" : "";
    }

    private async Task LoadModelsAsync(bool forceRefresh = false)
    {
        if (_configStore == null || _catalog == null) return;
        var cfg = _configStore.Load();
        var targetMode = OfloConfigStore.ResolveEngineTargetMode(cfg);
        if (targetMode == EngineTargetMode.ClientUnpaired)
            return;

        int gen = Interlocked.Increment(ref _loadModelsGeneration);
        string? previouslySelectedTag = GetSelectedModel()?.Tag;
        RefreshModelsBtn.IsEnabled = false;
        try
        {
            IReadOnlyList<OllamaModelDescriptor> models;

            string? remoteFetchError = null;
            if (targetMode == EngineTargetMode.ClientPaired)
            {
                bool isClusterHost = OfloConfigStore.IsClusterConsumerHost(cfg);
                GpuVramHeaderText.Text = isClusterHost
                    ? $"Scanning GGUF models on Main Server PC {cfg.LanHost!.HostName} ({cfg.LanHost.Ip})..."
                    : $"Fetching GGUF models from {cfg.LanHost!.HostName} ({cfg.LanHost.Ip})...";
                if (_remoteFetchModelsAsync != null)
                {
                    var fetched = await _remoteFetchModelsAsync(CancellationToken.None);
                    long polledVram = App.Instance?.StatsPoller?.Latest?.Gpu is { Available: true, VramTotalMb: > 0 } lg ? lg.VramTotalMb : 0;
                    if (polledVram > 0 && gen == Volatile.Read(ref _loadModelsGeneration))
                        _gpuTotalVramMb = polledVram;
                    if (fetched.Count > 0) _lastRemoteModels = fetched;
                    models = MergeModelListsForDisplay(fetched, fetched.Count == 0 ? _lastRemoteModels : null, cfg.ActiveModel, _gpuTotalVramMb);
                }
                else
                {
                    var (remoteModels, remoteVramMb, fetchErr) = await DefaultRemoteFetchModelsAsync(cfg, forceRefresh, CancellationToken.None);
                    remoteFetchError = fetchErr;
                    if (remoteVramMb <= 0 && App.Instance?.StatsPoller?.Latest?.Gpu is { Available: true, VramTotalMb: > 0 } lg)
                        remoteVramMb = lg.VramTotalMb;
                    if (remoteVramMb > 0 && gen == Volatile.Read(ref _loadModelsGeneration))
                        _gpuTotalVramMb = remoteVramMb;
                    if (remoteModels.Count > 0) _lastRemoteModels = remoteModels;
                    // On transient remote error keep last known server models so standalone GGUFs/Ollama models don't vanish
                    var fallbackSupplemental = !string.IsNullOrWhiteSpace(fetchErr) && remoteModels.Count == 0
                        ? _lastRemoteModels
                        : null;
                    models = MergeModelListsForDisplay(remoteModels, fallbackSupplemental, cfg.ActiveModel, _gpuTotalVramMb);
                }
            }
            else if (!OfloConfigStore.UsesRemoteServerEngine(cfg))
            {
                GpuVramHeaderText.Text = forceRefresh
                    ? "Rescanning configured GGUF model folders..."
                    : "Scanning local GGUF models...";
                long probedVram = await Task.Run(() =>
                    _gpuVramMbProvider != null ? _gpuVramMbProvider() : GgufModelCatalog.ProbeLocalGpuTotalVramMb());
                if (gen != Volatile.Read(ref _loadModelsGeneration)) return;
                _gpuTotalVramMb = probedVram;
                var scanned = await Task.Run(() => _catalog.ScanInstalledModels(_gpuTotalVramMb, modelsDirOverride: null, forceRefresh: forceRefresh));
                var unifiedLocal = await Task.Run(() => _catalog.ScanUnifiedModels());
                _unifiedByTag.Clear();
                foreach (var u in unifiedLocal) _unifiedByTag[u.Tag] = u;
                var liveCtrlModels = App.Instance?.StatsPoller?.LatestControlSnapshot?.Models;
                if (liveCtrlModels != null)
                {
                    foreach (var u in liveCtrlModels) _unifiedByTag[u.Tag] = u;
                }
                models = MergeModelListsForDisplay(scanned, null, cfg.ActiveModel, _gpuTotalVramMb);
            }
            else
            {
                return;
            }

            if (gen != Volatile.Read(ref _loadModelsGeneration)) return;

            _suppressUiEvents = true;
            ModelComboBox.Items.Clear();
            int prevIdx = -1;
            int activeIdx = -1;
            for (int i = 0; i < models.Count; i++)
            {
                _unifiedByTag.TryGetValue(models[i].Tag, out var unifiedEntry);
                var item = new ModelChoiceItem(models[i], unifiedEntry);
                ModelComboBox.Items.Add(item);
                if (!string.IsNullOrWhiteSpace(previouslySelectedTag)
                    && models[i].Tag.Equals(previouslySelectedTag, StringComparison.OrdinalIgnoreCase))
                {
                    prevIdx = i;
                }
                if (!string.IsNullOrWhiteSpace(cfg.ActiveModel.Tag)
                    && models[i].Tag.Equals(cfg.ActiveModel.Tag, StringComparison.OrdinalIgnoreCase))
                {
                    activeIdx = i;
                }
            }
            if (ModelComboBox.Items.Count > 0)
            {
                ModelComboBox.SelectedIndex = prevIdx >= 0 ? prevIdx : (activeIdx >= 0 ? activeIdx : 0);
            }
            _suppressUiEvents = false;

            string vramLabel = _gpuTotalVramMb > 0 ? $"{_gpuTotalVramMb / 1024.0:0.0} GB VRAM" : "VRAM probe unavailable";
            string hostName = !string.IsNullOrWhiteSpace(cfg.LanHost?.HostName) ? cfg.LanHost!.HostName : (cfg.LanHost?.Ip ?? "Main Server");
            string breakdown = FormatModelCountSummary(models);
            if (!string.IsNullOrWhiteSpace(remoteFetchError) && models.Count == 0)
            {
                GpuVramHeaderText.Text = $"Could not fetch models from {hostName}: {remoteFetchError}";
            }
            else if (!string.IsNullOrWhiteSpace(remoteFetchError))
            {
                GpuVramHeaderText.Text = $"{models.Count} cached model{(models.Count == 1 ? "" : "s")}{breakdown} · {hostName} unreachable ({remoteFetchError})";
            }
            else if (OfloConfigStore.IsClusterConsumerHost(cfg))
            {
                GpuVramHeaderText.Text = $"{models.Count} unified model{(models.Count == 1 ? "" : "s")}{breakdown} · {vramLabel}";
            }
            else
            {
                GpuVramHeaderText.Text = targetMode == EngineTargetMode.ClientPaired
                    ? $"{models.Count} model{(models.Count == 1 ? "" : "s")} on {hostName}{breakdown} · {vramLabel}"
                    : $"{models.Count} local model{(models.Count == 1 ? "" : "s")}{breakdown} · {vramLabel}";
            }

            RecalculateVramPreview();
        }
        catch (Exception ex)
        {
            if (gen != Volatile.Read(ref _loadModelsGeneration)) return;
            GpuVramHeaderText.Text = $"Model scan failed: {ex.Message}";
            RecalculateVramPreview();
        }
        finally
        {
            if (gen == Volatile.Read(ref _loadModelsGeneration))
                RefreshModelsBtn.IsEnabled = true;
        }
    }

    /// <summary>
    /// Intentionally no longer silently commits on settings close; users explicitly Apply or Discard via <c>PendingChangesBar</c>.
    /// </summary>
    public void TryCommitPendingLocalChanges()
    {
        // Explicit Apply/Discard bar replaces silent close-to-save.
    }

    private void ModelComboBox_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_suppressUiEvents) return;
        MarkPendingChanges();
        var selected = GetSelectedModel();
        if (selected != null && _selectedMode == SlotAllocationMode.Manual && _selectedManualSlots > 1 && _gpuTotalVramMb > 0)
        {
            double modelMb = selected.SizeBytes / (1024.0 * 1024.0);
            if (modelMb > _gpuTotalVramMb * 0.90)
            {
                _selectedMode = SlotAllocationMode.Auto;
                _suppressUiEvents = true;
                try { SlotModeSegmented.SelectIndex(0, raiseEvent: false); UpdateManualRowState(); }
                finally { _suppressUiEvents = false; }
            }
        }
        RecalculateVramPreview();
    }

    private ModelChoiceItem? GetSelectedChoiceItem() => ModelComboBox.SelectedItem as ModelChoiceItem;
    private OllamaModelDescriptor? GetSelectedModel() => GetSelectedChoiceItem()?.Descriptor;

    private void SyncSelectedModelInCombo(string? tag)
    {
        if (ModelComboBox == null || string.IsNullOrWhiteSpace(tag)) return;
        string clean = tag.Trim();
        bool prev = _suppressUiEvents;
        _suppressUiEvents = true;
        try
        {
            for (int i = 0; i < ModelComboBox.Items.Count; i++)
            {
                if (ModelComboBox.Items[i] is ModelChoiceItem item
                    && item.Descriptor.Tag.Equals(clean, StringComparison.OrdinalIgnoreCase))
                {
                    if (ModelComboBox.SelectedIndex != i)
                        ModelComboBox.SelectedIndex = i;
                    return;
                }
            }
        }
        finally
        {
            _suppressUiEvents = prev;
        }
    }

    private static int ResolveContextSegmentIndex(ContextWindowMode mode, int? manualTokens)
    {
        if (mode != ContextWindowMode.Manual || !manualTokens.HasValue) return 0;
        int bestIdx = 1;
        int bestDiff = int.MaxValue;
        for (int i = 1; i < ContextOptions.Length; i++)
        {
            int diff = Math.Abs((ContextOptions[i] ?? 0) - manualTokens.Value);
            if (diff < bestDiff)
            {
                bestDiff = diff;
                bestIdx = i;
            }
        }
        return bestIdx;
    }

    private void RecalculateVramPreview()
    {
        var choice = GetSelectedChoiceItem();
        var selected = choice?.Descriptor;
        var unified = choice?.Unified;
        if (selected == null)
        {
            SelectedModelTitle.Text = "No local GGUF models detected";
            SelectedModelArchText.Text = "None";
            SelectedModelQuantText.Text = "—";
            SelectedModelContextText.Text = "—";
            if (SelectedModelSourceText != null)
            {
                SelectedModelSourceText.Text = "";
                SelectedModelSourceText.Visibility = Visibility.Collapsed;
            }
            if (IncompleteShardsBanner != null)
                IncompleteShardsBanner.Visibility = Visibility.Collapsed;
            if (ApplyEngineBtn != null)
                ApplyEngineBtn.IsEnabled = false;
            SelectedModelMeta.Text = "Download a HuggingFace GGUF model below or click Refresh after adding .gguf files.";
            ApplyFitBadgeStyle(SelectedModelFitBadge, SelectedModelFitText, VramFitStatus.UnknownHardware);
            ContextNativeLimitText.Text = "Auto · up to model max";
            VramSummaryHeaderText.Text = $"{_selectedManualSlots} slots · Pending model · {_selectedKvType.ToUpperInvariant()}";
            VramSummaryFitText.Text = "No Model";
            VramSummaryFitText.SetResourceReference(TextBlock.ForegroundProperty, "TextTertiary");
            VramEquationText.Text = "Install or select a local GGUF model to compute exact GQA / hybrid-layer KV cache math.";
            ContextTradeoffBanner.Content = OptionTradeoffCatalog.ForContextWindow(_selectedContextMode, _selectedManualContextTokens, 131072);
            KvTradeoffBanner.Content = OptionTradeoffCatalog.ForKvCacheType(_selectedKvType, "q8_0");
            SlotsTradeoffBanner.Content = OptionTradeoffCatalog.ForSlotAllocation(_selectedMode, _selectedManualSlots);
            return;
        }

        bool isIncomplete = unified != null && !unified.IsSelectable;
        if (IncompleteShardsBanner != null && IncompleteShardsBannerText != null)
        {
            if (isIncomplete && unified != null)
            {
                IncompleteShardsBannerText.Text = $"{unified.ShardState.FormatBadge()} — {unified.ShardState.FormatTooltip()}";
                IncompleteShardsBanner.Visibility = Visibility.Visible;
            }
            else
            {
                IncompleteShardsBanner.Visibility = Visibility.Collapsed;
            }
        }
        if (ApplyEngineBtn != null)
            ApplyEngineBtn.IsEnabled = !isIncomplete;
        if (ApplyPendingBtn != null)
            ApplyPendingBtn.IsEnabled = !isIncomplete;

        double gb = selected.SizeBytes / (1024.0 * 1024.0 * 1024.0);
        string sourceLabel = GgufModelCatalog.ResolveModelSource(selected);
        string? generalName = GgufModelCatalog.ResolveGeneralName(selected);
        int nativeMax = Math.Max(4096, selected.NativeContextLength > 0 ? selected.NativeContextLength : (selected.Gguf?.ContextLength ?? 32768));
        var capTags = new List<string>
        {
            sourceLabel,
            isIncomplete ? "incomplete shards" : "oflo-engine"
        };
        if (unified != null && unified.ModelClass != ModelExecutionClass.Unknown)
            capTags.Add(unified.FormatClassLabel());
        if (selected.ShardPaths != null && selected.ShardPaths.Length > 1)
            capTags.Add($"{selected.ShardPaths.Length} shards");
        if (selected.Capabilities.SupportsDraftMtp) capTags.Add("draft-mtp");
        else if (selected.Capabilities.CanStageForLlamaServer) capTags.Add("ngram-simple");
        if (selected.Capabilities.IsMoe) capTags.Add("MoE");
        if (selected.Gguf != null && selected.Gguf.KvLayerCount > 0 && selected.Gguf.KvLayerCount < selected.Gguf.BlockCount)
            capTags.Add($"hybrid {selected.Gguf.KvLayerCount}/{selected.Gguf.BlockCount} KV layers");

        SelectedModelTitle.Text = selected.Tag;
        SelectedModelArchText.Text = string.IsNullOrWhiteSpace(selected.ParamSize)
            ? selected.Family
            : $"{selected.Family} · {selected.ParamSize}";
        SelectedModelQuantText.Text = $"{selected.Quant} · {gb:0.0} GB";
        SelectedModelContextText.Text = selected.Capabilities.IsMoe
            ? $"{nativeMax / 1024}K · MoE"
            : $"{nativeMax / 1024}K";
        if (SelectedModelSourceText != null)
        {
            var srcParts = new List<string> { $"Source: {sourceLabel}" };
            if (!string.IsNullOrWhiteSpace(generalName)
                && !generalName.Equals(selected.Tag, StringComparison.OrdinalIgnoreCase))
            {
                srcParts.Add(generalName!);
            }
            if (selected.ShardPaths != null && selected.ShardPaths.Length > 1)
                srcParts.Add($"{selected.ShardPaths.Length} shards");
            SelectedModelSourceText.Text = string.Join(" · ", srcParts);
            SelectedModelSourceText.Visibility = Visibility.Visible;
        }
        SelectedModelMeta.Text = string.Join(" · ", capTags);

        var computed = StrataPlanClient.BuildPreviewSlotConfig(
            selected.SizeBytes,
            selected.Gguf,
            _gpuTotalVramMb,
            mode: _selectedMode,
            manualCount: _selectedManualSlots,
            kvCacheType: _selectedKvType,
            contextMode: _selectedContextMode,
            manualContextTokens: _selectedManualContextTokens,
            strataMode: _selectedStrataMode);

        ApplyFitBadgeStyle(SelectedModelFitBadge, SelectedModelFitText, computed.FitStatus);

        string modeTag = computed.Mode == SlotAllocationMode.Auto ? "Auto" : "Manual";
        string kvDisplay = computed.KvCacheType.Equals("auto", StringComparison.OrdinalIgnoreCase)
            ? $"Auto ({computed.EffectiveKvCacheType.ToUpperInvariant()})"
            : computed.EffectiveKvCacheType.ToUpperInvariant();
        string strataTag = _selectedStrataMode == "off"
            ? "Strata Off"
            : (computed.StrataSummary != null
                ? FormatStrataTelemetryTag(computed.StrataSummary)
                : "Strata Auto");
        ContextNativeLimitText.Text = _selectedContextMode == ContextWindowMode.Manual && _selectedManualContextTokens.HasValue
            ? $"Clamped to {computed.KvPerSlotTokens / 1024}K (model max {nativeMax / 1024}K)"
            : $"Auto ({computed.KvPerSlotTokens / 1024}K · model max {nativeMax / 1024}K)";
        KvResolvedHintText.Text = computed.KvCacheType.Equals("auto", StringComparison.OrdinalIgnoreCase)
            ? $"Auto resolved to {computed.EffectiveKvCacheType.ToUpperInvariant()} for current VRAM headroom."
            : $"Manual override locked to {computed.EffectiveKvCacheType.ToUpperInvariant()}.";

        VramSummaryHeaderText.Text = $"{modeTag} · {computed.ResolvedCount} slots · {computed.KvPerSlotTokens / 1024}K ctx/slot · {kvDisplay} · {strataTag}";
        VramSummaryFitText.Text = FormatFitBadge(computed.FitStatus);
        VramSummaryFitText.SetResourceReference(TextBlock.ForegroundProperty, FitForegroundKey(computed.FitStatus));
        VramEquationText.Text = computed.Rationale;

        ContextTradeoffBanner.Content = OptionTradeoffCatalog.ForContextWindow(
            _selectedContextMode, _selectedManualContextTokens, nativeMax, computed.FitStatus);
        KvTradeoffBanner.Content = OptionTradeoffCatalog.ForKvCacheType(
            _selectedKvType, computed.EffectiveKvCacheType, computed.FitStatus);
        SlotsTradeoffBanner.Content = OptionTradeoffCatalog.ForSlotAllocation(
            _selectedMode, _selectedManualSlots, computed.FitStatus);
    }

    private static string FormatStrataTelemetryTag(StrataPlanSummary s)
    {
        var parts = new List<string> { s.EffectiveBadge };
        if (s.PredictedDecodeTps > 0)
        {
            string tps = s.PredictedMtpTps > s.PredictedDecodeTps + 0.2
                ? $"~{s.PredictedDecodeTps:0.0}->{s.PredictedMtpTps:0.0} t/s"
                : $"~{s.PredictedDecodeTps:0.0} t/s";
            parts.Add(tps);
        }
        if (s.MeasuredNvmeDioGbps is > 0.1)
            parts.Add($"DIO {s.MeasuredNvmeDioGbps.Value:0.0} GB/s");
        if (s.DioQueueDepth is >= 4)
            parts.Add($"QD{s.DioQueueDepth.Value}");
        if (!string.IsNullOrWhiteSpace(s.SpecType) && !s.SpecType.Equals("none", StringComparison.OrdinalIgnoreCase))
            parts.Add(s.SpecType);
        if (s.OomBackoffStep > 0)
            parts.Add($"OOM-floor S{s.OomBackoffStep}");
        return string.Join(" · ", parts);
    }

    private async void RefreshModels_Click(object sender, RoutedEventArgs e)
    {
        var store = ResolveConfigStore();
        if (store != null)
        {
            OfloControlClient? owned = null;
            try
            {
                var client = _controlClient ?? App.Instance?.OfloControlClient ?? (owned = new OfloControlClient(store));
                await client.RescanModelsAsync(ct: CancellationToken.None).ConfigureAwait(false);
            }
            catch { }
            finally { owned?.Dispose(); }
        }
        await Dispatcher.InvokeAsync(() => _ = LoadModelsAsync(forceRefresh: true));
    }

    private async void InspectHf_Click(object sender, RoutedEventArgs e)
    {
        var store = ResolveConfigStore();
        if (store == null) return;
        string repoId = (PullTagBox.Text ?? "").Trim();
        if (string.IsNullOrWhiteSpace(repoId) || !repoId.Contains('/'))
        {
            ShowApplyBanner("INSPECT ERROR", "Enter a HuggingFace repository ID (e.g. bartowski/OLMoE-1B-7B-0924-Instruct-GGUF).", isError: true);
            return;
        }

        InspectHfBtn.IsEnabled = false;
        PullModelBtn.IsEnabled = false;
        ShowApplyBanner("INSPECTING HUGGINGFACE REPO...", $"Fetching GGUF files and shard sets for {repoId} via :11438...", isError: false, isProgress: true);
        OfloControlClient? owned = null;
        try
        {
            var client = _controlClient ?? App.Instance?.OfloControlClient ?? (owned = new OfloControlClient(store));
            var res = await client.InspectHfModelAsync(repoId, ct: CancellationToken.None);
            if (!res.Ok || res.Data == null || res.Data.Files == null || res.Data.Files.Count == 0)
            {
                ShowApplyBanner("INSPECT FAILED", string.IsNullOrWhiteSpace(res.Error) ? "No GGUF files found in repository." : res.Error, isError: true);
                return;
            }

            // Group shards by variantId / quant / stem so multi-shard models download as a complete atomic set
            var groups = res.Data.Files
                .Where(f => !string.IsNullOrWhiteSpace(f.Filename)
                    && (f.Filename.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)
                        || !string.IsNullOrWhiteSpace(f.VariantId)
                        || (f.Files != null && f.Files.Any(s => s.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)))))
                .GroupBy(f => !string.IsNullOrWhiteSpace(f.VariantId)
                    ? f.VariantId!
                    : (string.IsNullOrWhiteSpace(f.Quant) ? f.Filename : f.Quant), StringComparer.OrdinalIgnoreCase)
                .OrderBy(g => g.Sum(x => x.TotalBytes))
                .ToList();

            HfQuantPickerCombo.Items.Clear();
            int preferredIdx = 0;
            for (int i = 0; i < groups.Count; i++)
            {
                var g = groups[i];
                var files = g
                    .SelectMany(x => (x.Files != null && x.Files.Length > 0) ? x.Files : new[] { x.Filename })
                    .Where(s => !string.IsNullOrWhiteSpace(s))
                    .Distinct(StringComparer.OrdinalIgnoreCase)
                    .OrderBy(x => x, StringComparer.OrdinalIgnoreCase)
                    .ToList();
                long totalBytes = g.Sum(x => Math.Max(0L, x.TotalBytes));
                string? variantId = g.Select(x => x.VariantId).FirstOrDefault(v => !string.IsNullOrWhiteSpace(v));
                string quantLabel = g.Select(x => x.Quant).FirstOrDefault(q => !string.IsNullOrWhiteSpace(q)) ?? g.Key;
                HfQuantPickerCombo.Items.Add(new HfQuantChoiceItem(repoId, quantLabel, files, totalBytes, variantId));
                if (quantLabel.Contains("Q4_K_M", StringComparison.OrdinalIgnoreCase)
                    || g.Key.Contains("Q4_K_M", StringComparison.OrdinalIgnoreCase))
                    preferredIdx = i;
            }
            if (HfQuantPickerCombo.Items.Count > 0)
            {
                HfQuantPickerCombo.SelectedIndex = preferredIdx;
                HfQuantPickerRow.Visibility = Visibility.Visible;
                ShowApplyBanner("REPO INSPECTED", $"Found {groups.Count} GGUF quant variant(s) in {repoId}. Pick a quant and click Download.", isError: false);
            }
            else
            {
                ShowApplyBanner("NO GGUF FILES", $"No .gguf files found in {repoId}.", isError: true);
            }
        }
        catch (Exception ex)
        {
            ShowApplyBanner("INSPECT ERROR", ex.Message, isError: true);
        }
        finally
        {
            owned?.Dispose();
            InspectHfBtn.IsEnabled = true;
            PullModelBtn.IsEnabled = true;
        }
    }

    private async void PullModel_Click(object sender, RoutedEventArgs e)
    {
        var store = ResolveConfigStore();
        if (store == null) return;
        var cfg = store.Load();
        var targetMode = OfloConfigStore.ResolveEngineTargetMode(cfg);
        if (targetMode == EngineTargetMode.ClientUnpaired)
            return;

        string repoId = (PullTagBox.Text ?? "").Trim();
        if (string.IsNullOrWhiteSpace(repoId))
        {
            ShowApplyBanner("DOWNLOAD ERROR", "Enter a HuggingFace repo ID (e.g. bartowski/OLMoE-1B-7B-0924-Instruct-GGUF).", isError: true);
            return;
        }

        var selectedQuant = HfQuantPickerCombo?.SelectedItem as HfQuantChoiceItem;
        string? quant = selectedQuant != null && selectedQuant.RepoId.Equals(repoId, StringComparison.OrdinalIgnoreCase)
            ? selectedQuant.QuantLabel
            : null;
        string? variantId = selectedQuant != null && selectedQuant.RepoId.Equals(repoId, StringComparison.OrdinalIgnoreCase)
            ? (selectedQuant.VariantId ?? selectedQuant.QuantLabel)
            : null;
        string? primaryFile = selectedQuant != null && selectedQuant.RepoId.Equals(repoId, StringComparison.OrdinalIgnoreCase) && selectedQuant.Filenames.Count > 0
            ? selectedQuant.Filenames[0]
            : null;

        PullModelBtn.IsEnabled = false;
        PullProgressPanel.Visibility = Visibility.Visible;
        RenderDownloadProgress(new HfDownloadProgress(
            JobId: "",
            RepoId: repoId,
            Filename: primaryFile ?? "",
            Phase: "queued",
            StatusText: $"Starting HuggingFace GGUF download for {repoId}...",
            InProgress: true,
            TotalBytes: selectedQuant?.TotalBytes ?? 0,
            ShardsDone: 0,
            ShardsTotal: selectedQuant?.Filenames.Count ?? 1,
            UpdatedUtc: DateTimeOffset.UtcNow));

        bool started;
        string err = "";
        string jobId = "";
        if (_remoteStartPullAsync != null && targetMode == EngineTargetMode.ClientPaired)
        {
            var res = await _remoteStartPullAsync(repoId, CancellationToken.None);
            started = res.Ok;
            err = res.Ok ? "" : res.Message;
        }
        else
        {
            OfloControlClient? owned = null;
            try
            {
                var client = _controlClient ?? App.Instance?.OfloControlClient ?? (owned = new OfloControlClient(store));
                var req = new HfDownloadRequest(repoId, Filename: primaryFile, Quant: quant, VariantId: variantId);
                var res = await client.StartHfDownloadAsync(req, ct: CancellationToken.None);
                started = res.Ok && (res.Data == null || res.Data.Ok);
                err = started ? "" : (!string.IsNullOrWhiteSpace(res.Data?.Message) ? res.Data!.Message : (string.IsNullOrWhiteSpace(res.Error) ? $"HTTP {res.StatusCode}" : res.Error));
                jobId = res.Data?.Tag ?? "";
            }
            catch (Exception ex)
            {
                started = false;
                err = ex.Message;
            }
            finally { owned?.Dispose(); }
        }

        if (!started)
        {
            PullModelBtn.IsEnabled = true;
            PullStatusText.Text = err;
            PullPhaseText.Text = "ERROR";
            CancelPullBtn.Visibility = Visibility.Collapsed;
            ShowApplyBanner("DOWNLOAD REJECTED", err, isError: true);
            return;
        }

        if (!string.IsNullOrWhiteSpace(jobId))
            _activeDownloadJobId = jobId;
        _pullTimer.Start();
    }

    private async void CancelPull_Click(object sender, RoutedEventArgs e)
    {
        var store = ResolveConfigStore();
        if (store == null) return;
        string targetJobId = !string.IsNullOrWhiteSpace(_activeDownloadJobId)
            ? _activeDownloadJobId
            : (PullTagBox.Text ?? "").Trim();
        if (string.IsNullOrWhiteSpace(targetJobId))
            return;

        CancelPullBtn.IsEnabled = false;
        PullPhaseText.Text = "CANCELLING";
        PullStatusText.Text = "Cancelling active download...";

        OfloControlClient? owned = null;
        try
        {
            var client = _controlClient ?? App.Instance?.OfloControlClient ?? (owned = new OfloControlClient(store));
            var res = await client.CancelHfDownloadAsync(targetJobId, ct: CancellationToken.None);
            if (!res.Ok)
            {
                ShowApplyBanner("CANCEL FAILED", string.IsNullOrWhiteSpace(res.Error) ? $"HTTP {res.StatusCode}" : res.Error, isError: true);
                CancelPullBtn.IsEnabled = true;
            }
        }
        catch (Exception ex)
        {
            ShowApplyBanner("CANCEL ERROR", ex.Message, isError: true);
            CancelPullBtn.IsEnabled = true;
        }
        finally { owned?.Dispose(); }
    }

    private async Task PollPullStatusAsync()
    {
        var store = ResolveConfigStore();
        if (store == null) return;
        var cfg = store.Load();
        var targetMode = OfloConfigStore.ResolveEngineTargetMode(cfg);
        if (targetMode == EngineTargetMode.ClientUnpaired)
        {
            _pullTimer.Stop();
            return;
        }

        HfDownloadProgress? state = null;
        try
        {
            if (_remoteGetDownloadStatusAsync != null && targetMode == EngineTargetMode.ClientPaired)
            {
                state = await _remoteGetDownloadStatusAsync(CancellationToken.None);
            }
            else
            {
                OfloControlClient? owned = null;
                try
                {
                    var client = _controlClient ?? App.Instance?.OfloControlClient ?? (owned = new OfloControlClient(store));
                    var res = await client.GetHfDownloadsAsync(ct: CancellationToken.None);
                    if (res.Ok && res.Data != null && res.Data.Count > 0)
                    {
                        state = !string.IsNullOrWhiteSpace(_activeDownloadJobId)
                            ? res.Data.FirstOrDefault(d => d.JobId.Equals(_activeDownloadJobId, StringComparison.OrdinalIgnoreCase)) ?? res.Data[0]
                            : res.Data.FirstOrDefault(d => d.IsActive) ?? res.Data[^1];
                    }
                }
                finally { owned?.Dispose(); }
            }
        }
        catch { }

        if (state == null) return;
        if (!string.IsNullOrWhiteSpace(state.JobId))
            _activeDownloadJobId = state.JobId;

        RenderDownloadProgress(state);

        if (!state.IsActive)
        {
            _pullTimer.Stop();
            PullModelBtn.IsEnabled = true;
            if (state.IsCompleted)
            {
                ShowApplyBanner("DOWNLOAD COMPLETE", $"Downloaded '{state.RepoId}' cleanly (all shards verified).", isError: false);
                await LoadModelsAsync(forceRefresh: true);
            }
            else
            {
                bool cancelled = string.Equals(state.Phase, "cancelled", StringComparison.OrdinalIgnoreCase);
                ShowApplyBanner(
                    cancelled ? "DOWNLOAD CANCELLED" : "DOWNLOAD FAILED",
                    string.IsNullOrWhiteSpace(state.Error) ? (string.IsNullOrWhiteSpace(state.StatusText) ? $"Download {state.Phase}" : state.StatusText) : state.Error!,
                    isError: !cancelled);
            }
        }
    }

    private void RenderDownloadProgress(HfDownloadProgress state)
    {
        string shardInfo = state.ShardsTotal > 1
            ? $" (shard {Math.Min(state.ShardsTotal, state.ShardsDone + (state.InProgress ? 1 : 0))}/{state.ShardsTotal})"
            : "";
        PullStatusText.Text = !string.IsNullOrWhiteSpace(state.StatusText)
            ? state.StatusText
            : (!string.IsNullOrWhiteSpace(state.Filename)
                ? $"{state.RepoId} · {state.Filename}{shardInfo}"
                : $"{state.RepoId}{shardInfo}");

        string phase = string.IsNullOrWhiteSpace(state.Phase)
            ? (state.InProgress ? "DOWNLOADING" : (state.IsCompleted ? "COMPLETE" : "IDLE"))
            : state.Phase.Trim().ToUpperInvariant();
        PullPhaseText.Text = phase;

        double pct = state.IsCompleted ? 100.0 : state.ProgressPct;
        if (pct <= 0.0 && state.TotalBytes > 0)
            pct = Math.Clamp((state.CompletedBytes * 100.0) / state.TotalBytes, 0.0, 100.0);
        PullProgressBar.Value = Math.Clamp(pct, 0.0, 100.0);
        PullPctText.Text = $"{Math.Clamp(pct, 0.0, 100.0):0.0}%";

        if (state.TotalBytes > 0)
            PullBytesText.Text = $"{FormatBytes(state.CompletedBytes)} / {FormatBytes(state.TotalBytes)}";
        else if (state.CompletedBytes > 0)
            PullBytesText.Text = $"{FormatBytes(state.CompletedBytes)} downloaded";
        else
            PullBytesText.Text = state.IsActive ? "Negotiating HuggingFace shard manifest..." : "";

        PullSpeedText.Text = state.SpeedMbps > 0.01 ? $"{state.SpeedMbps:0.0} MB/s" : "";

        bool isErr = !state.IsActive && !state.IsCompleted && !string.Equals(phase, "CANCELLED", StringComparison.OrdinalIgnoreCase);
        bool isWarn = string.Equals(phase, "CANCELLED", StringComparison.OrdinalIgnoreCase);
        string barFg = isErr ? "SignalDanger" : (isWarn ? "SignalWarning" : "SignalLocal");
        PullProgressBar.SetResourceReference(ProgressBar.ForegroundProperty, barFg);
        PullPhaseBadge.SetResourceReference(Border.BorderBrushProperty, state.IsActive ? "SignalCloud" : barFg);
        PullPhaseText.SetResourceReference(TextBlock.ForegroundProperty, state.IsActive ? "SignalCloud" : barFg);

        // Cancel works on BOTH local and remote servers via :11438 / :11435!
        CancelPullBtn.Visibility = state.IsActive ? Visibility.Visible : Visibility.Collapsed;
        CancelPullBtn.IsEnabled = state.IsActive;
    }

    private static string FormatBytes(long bytes)
    {
        if (bytes < 0) bytes = 0;
        const double gb = 1024.0 * 1024.0 * 1024.0;
        const double mb = 1024.0 * 1024.0;
        if (bytes >= gb) return string.Format(CultureInfo.InvariantCulture, "{0:0.00} GB", bytes / gb);
        return string.Format(CultureInfo.InvariantCulture, "{0:0.0} MB", bytes / mb);
    }

    private async void ApplyEngine_Click(object sender, RoutedEventArgs e)
    {
        if (_configStore == null || _orchestrator == null) return;
        var cfg = _configStore.Load();
        var targetMode = OfloConfigStore.ResolveEngineTargetMode(cfg);
        if (targetMode == EngineTargetMode.ClientUnpaired)
            return;

        var choice = GetSelectedChoiceItem();
        var selected = choice?.Descriptor;
        if (choice?.IsIncomplete == true && choice.Unified != null)
        {
            ShowApplyBanner("INCOMPLETE MODEL SHARDS", choice.Unified.ShardState.FormatTooltip(), isError: true);
            return;
        }
        string? modelTag = selected?.Tag;

        ApplyEngineBtn.IsEnabled = false;
        RefreshModelsBtn.IsEnabled = false;
        ShowApplyBanner("APPLYING ENGINE CONFIG...", $"Staging {modelTag ?? "active model"} ({_selectedMode}, {_selectedKvType}, strata={_selectedStrataMode}) and probing :11434 health...", isError: false, isProgress: true);

        try
        {
            EngineApplyResult result;
            if (targetMode == EngineTargetMode.ClientPaired)
            {
                result = _remoteApplyEngineAsync != null
                    ? await _remoteApplyEngineAsync(modelTag, _selectedMode, _selectedManualSlots, _selectedKvType, CancellationToken.None)
                    : await DefaultRemoteApplyEngineAsync(cfg, modelTag, _selectedMode, _selectedManualSlots, _selectedKvType, _selectedContextMode, _selectedManualContextTokens, _selectedStrataMode, CancellationToken.None);
            }
            else
            {
                result = await _orchestrator.ApplyModelAndSlotsAsync(
                    modelTag: modelTag,
                    slotMode: _selectedMode,
                    manualSlots: _selectedManualSlots,
                    kvCacheType: _selectedKvType,
                    restartEngine: true,
                    ct: CancellationToken.None,
                    contextMode: _selectedContextMode,
                    manualContextTokens: _selectedManualContextTokens,
                    strataMode: _selectedStrataMode);
            }

            if (result.Ok)
            {
                ClearPendingChanges();
                ShowApplyBanner("ENGINE READY", result.Message, isError: false);
                SyncSelectedModelInCombo(result.Config?.ActiveModel?.Tag);
                RecalculateVramPreview();
                if (result.Config != null)
                    ConfigUpdated?.Invoke(result.Config);
            }
            else if (result.RolledBack)
            {
                string detail = string.IsNullOrWhiteSpace(result.ErrorDetail)
                    ? result.Message
                    : $"{result.Message} ({result.ErrorDetail})";
                ShowApplyBanner("AUTOMATIC ROLLBACK COMPLETED", detail, isError: true);
                RefreshView();
            }
            else
            {
                string detail = string.IsNullOrWhiteSpace(result.ErrorDetail)
                    ? result.Message
                    : $"{result.Message} — {result.ErrorDetail}";
                ShowApplyBanner("ENGINE SWITCH FAILED", detail, isError: true);
            }
        }
        catch (Exception ex)
        {
            ShowApplyBanner("ENGINE SWITCH ERROR", ex.Message, isError: true);
        }
        finally
        {
            ApplyEngineBtn.IsEnabled = true;
            RefreshModelsBtn.IsEnabled = true;
        }
    }

    private void ShowApplyBanner(string headline, string detail, bool isError, bool isProgress = false)
    {
        ApplyBanner.Visibility = Visibility.Visible;
        ApplyBannerHeadline.Text = headline;
        ApplyBannerDetail.Text = detail;

        if (isProgress)
        {
            ApplyBanner.SetResourceReference(Border.BackgroundProperty, "TintBlueBg");
            ApplyBanner.SetResourceReference(Border.BorderBrushProperty, "SignalCloud");
            ApplyBannerHeadline.SetResourceReference(TextBlock.ForegroundProperty, "SignalCloud");
        }
        else if (isError)
        {
            ApplyBanner.SetResourceReference(Border.BackgroundProperty, "TintDangerBg");
            ApplyBanner.SetResourceReference(Border.BorderBrushProperty, "SignalDanger");
            ApplyBannerHeadline.SetResourceReference(TextBlock.ForegroundProperty, "SignalDanger");
        }
        else
        {
            ApplyBanner.SetResourceReference(Border.BackgroundProperty, "TintLocalBg");
            ApplyBanner.SetResourceReference(Border.BorderBrushProperty, "SignalLocal");
            ApplyBannerHeadline.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
        }
    }

    private async Task<(IReadOnlyList<OllamaModelDescriptor> Models, long GpuVramMb, string? Error)> DefaultRemoteFetchModelsAsync(
        OfloConfig cfg,
        bool forceRefresh,
        CancellationToken ct)
    {
        if (_configStore == null) return (Array.Empty<OllamaModelDescriptor>(), 0, "Config store unavailable");

        if (forceRefresh && cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip))
        {
            bool allowDirect = OfloConfigStore.AllowsWiredLinkLocal(cfg);
            string? liveHost = App.Instance?.StatsPoller?.ActiveServerHost;
            var candidateIps = new List<string>(2);
            if (!string.IsNullOrWhiteSpace(liveHost)
                && !string.Equals(liveHost.Trim(), "127.0.0.1", StringComparison.Ordinal)
                && !string.Equals(liveHost.Trim(), "localhost", StringComparison.OrdinalIgnoreCase))
            {
                candidateIps.Add(liveHost.Trim());
            }
            if (!candidateIps.Contains(cfg.LanHost.Ip.Trim(), StringComparer.OrdinalIgnoreCase))
                candidateIps.Add(cfg.LanHost.Ip.Trim());

            string token = (_configStore.LoadSecrets().PairedHostToken ?? "").Trim();
            int monitorPort = cfg.LanHost.MonitorPort is >= 1 and <= 65535 ? cfg.LanHost.MonitorPort : LanStatsServer.DefaultPort;

            foreach (string rawIp in candidateIps)
            {
                if (!LanAddressPolicy.TryValidateClusterLanIp(rawIp, allowDirect, out string safeIp, out _))
                    continue;
                try
                {
                    using var http = OfloHttpClients.CreateLanClient(
                        timeout: TimeSpan.FromSeconds(20),
                        connectTimeout: TimeSpan.FromSeconds(3));
                    using var req = new System.Net.Http.HttpRequestMessage(
                        System.Net.Http.HttpMethod.Get,
                        $"http://{safeIp}:{monitorPort}/oflo/models?refresh=1");
                    if (!string.IsNullOrWhiteSpace(token))
                        req.Headers.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", token);
                    using var resp = await http.SendAsync(req, ct);
                    if (resp.IsSuccessStatusCode)
                    {
                        string json = await resp.Content.ReadAsStringAsync(ct);
                        var parsed = System.Text.Json.JsonSerializer.Deserialize<OfloModelsResponse>(
                            json,
                            new System.Text.Json.JsonSerializerOptions { PropertyNameCaseInsensitive = true });
                        if (parsed != null)
                            return (parsed.Models ?? new List<OllamaModelDescriptor>(), parsed.GpuVramTotalMb, null);
                    }
                }
                catch { }
            }
        }

        OfloControlClient? owned = null;
        try
        {
            var client = _controlClient ?? (owned = new OfloControlClient(_configStore));
            var res = await client.GetModelsAsync(ct: ct);
            if (res.Ok && res.Data != null)
            {
                return (res.Data.Models ?? new List<OllamaModelDescriptor>(), res.Data.GpuVramTotalMb, null);
            }
            string err = res.StatusCode == 401
                ? "HTTP 401 Unauthorized (re-pair Server PC in Network & Cluster)"
                : (!string.IsNullOrWhiteSpace(res.Error) ? res.Error : $"HTTP {res.StatusCode}");
            return (Array.Empty<OllamaModelDescriptor>(), 0, err);
        }
        finally
        {
            owned?.Dispose();
        }
    }

    private async Task<EngineApplyResult> DefaultRemoteApplyEngineAsync(
        OfloConfig cfg,
        string? modelTag,
        SlotAllocationMode mode,
        int manualSlots,
        string kvType,
        ContextWindowMode contextMode,
        int? manualContextTokens,
        string strataMode,
        CancellationToken ct)
    {
        if (_configStore == null)
            return new EngineApplyResult(false, "Config store unavailable.", cfg);

        OfloControlClient? owned = null;
        try
        {
            var client = _controlClient ?? (owned = new OfloControlClient(_configStore));
            OfloApiResult<EngineApplyResult> res;
            if (!string.IsNullOrWhiteSpace(modelTag))
            {
                res = await client.ApplyModelAsync(
                    tag: modelTag!,
                    slotMode: mode,
                    manualSlots: manualSlots,
                    kvCacheType: kvType,
                    restartEngine: true,
                    ct: ct,
                    contextMode: contextMode,
                    manualContextTokens: manualContextTokens,
                    strataMode: strataMode);
            }
            else
            {
                res = await client.ApplySlotsAsync(
                    mode: mode,
                    manualCount: manualSlots,
                    kvCacheType: kvType,
                    restartEngine: true,
                    ct: ct,
                    contextMode: contextMode,
                    manualContextTokens: manualContextTokens,
                    strataMode: strataMode);
            }

            if (res.Ok && res.Data != null)
            {
                if (res.Data.Ok && res.Data.Config != null)
                {
                    var remoteCfg = res.Data.Config;
                    var mergedTraining = !string.IsNullOrWhiteSpace(remoteCfg.Training?.BaseModelTag)
                        ? (cfg.Training ?? TrainingSelectionConfig.Default) with
                        {
                            BaseModelTag = remoteCfg.Training!.BaseModelTag,
                            BaseModelDigest = remoteCfg.Training!.BaseModelDigest ?? ""
                        }
                        : cfg.Training;
                    var (synced, _) = _configStore.SaveConfig(cfg with
                    {
                        ConfigVersion = Math.Max(cfg.ConfigVersion, remoteCfg.ConfigVersion),
                        ActiveModel = remoteCfg.ActiveModel,
                        Slots = remoteCfg.Slots,
                        Training = mergedTraining
                    }, projectCompatFiles: true);
                    return res.Data with { Config = synced };
                }
                return res.Data;
            }

            return new EngineApplyResult(false, string.IsNullOrWhiteSpace(res.Error) ? $"HTTP {res.StatusCode}" : res.Error, cfg);
        }
        finally
        {
            owned?.Dispose();
        }
    }

    private static string FormatFitBadge(VramFitStatus status) => status switch
    {
        VramFitStatus.FitsVram => "Fits VRAM",
        VramFitStatus.StrataTiered => "Strata Tiered",
        VramFitStatus.ClusterPooled => "Cluster Strata",
        VramFitStatus.TightReducedCtx => "Tight · Reduced Ctx",
        VramFitStatus.CpuOffloadRisk => "CPU Offload Risk",
        _ => "GPU Unknown"
    };

    private static string FitForegroundKey(VramFitStatus status) => status switch
    {
        VramFitStatus.FitsVram => "SignalLocal",
        VramFitStatus.StrataTiered => "SignalBlue",
        VramFitStatus.ClusterPooled => "SignalBlue",
        VramFitStatus.TightReducedCtx => "SignalWarning",
        VramFitStatus.CpuOffloadRisk => "SignalDanger",
        _ => "TextSecondary"
    };

    private static void ApplyFitBadgeStyle(Border badge, TextBlock text, VramFitStatus status)
    {
        text.Text = FormatFitBadge(status);
        badge.Background = System.Windows.Media.Brushes.Transparent;
        badge.BorderThickness = new Thickness(0);
        badge.Padding = new Thickness(0);
        switch (status)
        {
            case VramFitStatus.FitsVram:
                text.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
                break;
            case VramFitStatus.StrataTiered:
            case VramFitStatus.ClusterPooled:
                text.SetResourceReference(TextBlock.ForegroundProperty, "SignalBlue");
                break;
            case VramFitStatus.TightReducedCtx:
                text.SetResourceReference(TextBlock.ForegroundProperty, "SignalWarning");
                break;
            case VramFitStatus.CpuOffloadRisk:
                text.SetResourceReference(TextBlock.ForegroundProperty, "SignalDanger");
                break;
            default:
                text.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
                break;
        }
    }
}
