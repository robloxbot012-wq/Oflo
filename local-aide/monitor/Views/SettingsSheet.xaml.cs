using System;
using System.Globalization;
using System.Linq;
using System.Threading;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Motion;
using LocalAideMonitor.Services;
using LocalAideMonitor.Theming;
using LocalAideMonitor.Views.Settings;

namespace LocalAideMonitor.Views;

public partial class SettingsSheet : UserControl
{
    private static readonly string[] TabLabels = { "CONNECT", "HARNESSES", "MODELS & SLOTS", "TRAINING", "GENERAL" };

    private readonly SpringChannel _slideY;
    private SettingsStore? _settingsStore;
    private CloudTelemetryCoordinator? _cloudCoord;
    private OfloConfigStore? _ofloConfigStore;
    private LanDiscoveryService? _discoveryService;
    private LanPairingManager? _pairingManager;
    private OfloControlClient? _controlClient;
    private HarnessRegistryService? _harnessRegistry;
    private OllamaCatalogService? _ollamaCatalog;
    private EngineOrchestratorService? _engineOrchestrator;
    private TrainingOrchestratorService? _trainingOrchestrator;
    private EnvironmentDiscoveryService? _envDiscovery;
    private ModelPricingService? _pricingService;
    private LiteLlmPricingCatalogService? _pricingCatalog;
    private ServerModeController? _serverModeController;
    private Func<long>? _gpuVramMbProvider;
    private Func<AppSettings?, EnvironmentDiscoveryReport>? _discoveryOverride;
    private bool _ofloPanelsWired;

    private AppSettings _working = AppSettings.Default;
    private string _selectedThemePref = "dark";
    private string _originalThemePref = "dark";
    private int _activeTabIndex;

    public event Action? Closed;
    public event Action<AppSettings>? SettingsSaved;
    public event Action<OfloConfig>? OfloConfigChanged;
    public event Action? OpenTrainingDashboardRequested;

    public ConnectSettingsPanel ConnectPanel => ConnectTabPanel;
    public HarnessesSettingsPanel HarnessesPanel => HarnessesTabPanel;
    public EngineSettingsPanel EnginePanel => EngineTabPanel;
    public TrainingSettingsPanel TrainingPanel => TrainingTabPanel;

    public string ActiveTabName => (_activeTabIndex >= 0 && _activeTabIndex < TabLabels.Length)
        ? TabLabels[_activeTabIndex]
        : TabLabels[0];

    public SettingsSheet()
    {
        InitializeComponent();
        _slideY = new SpringChannel(20.0, y => SheetTranslate.Y = y, SpringSpec.UiDefault, 0.05, 0.05);

        SettingsTabs.SetItems(TabLabels);
        SettingsTabs.SelectionChanged += ApplyTabIndex;
        ApplyTabIndex(0);

        ThemeSegmented.SetItems("DARK", "PAPER", "SYS");
        ThemeSegmented.SelectionChanged += idx =>
        {
            _selectedThemePref = idx switch
            {
                1 => "light",
                2 => "system",
                _ => "dark"
            };
            ThemeManager.Instance.SetUserPreference(_selectedThemePref);
        };

        ConnectTabPanel.ConfigUpdated += cfg =>
        {
            HarnessesTabPanel.RefreshView();
            EngineTabPanel.RefreshView();
            TrainingTabPanel.RefreshFromConfig();
            OfloConfigChanged?.Invoke(cfg);
        };

        HarnessesTabPanel.HarnessesChanged += () =>
        {
            if (_cloudCoord != null)
            {
                _cloudCoord.ClearCache();
                _ = _cloudCoord.RefreshAsync();
            }
            if (_activeTabIndex == 4)
                RefreshEnvironmentDiscovery();
        };

        EngineTabPanel.ConfigUpdated += cfg =>
        {
            HarnessesTabPanel.RefreshView();
            TrainingTabPanel.RefreshFromConfig();
            OfloConfigChanged?.Invoke(cfg);
        };

        TrainingTabPanel.ConfigUpdated += cfg =>
        {
            OfloConfigChanged?.Invoke(cfg);
        };

        TrainingTabPanel.OpenFullDashboardRequested += () =>
        {
            Dismiss();
            OpenTrainingDashboardRequested?.Invoke();
        };

        EngineTabPanel.GoToConnectRequested += () => SelectTab("connect");
        EngineTabPanel.ReconnectLastHostRequested += _ =>
        {
            SelectTab("connect");
            ConnectTabPanel.TriggerReconnectLastHost();
        };

        Visibility = Visibility.Collapsed;
    }

    public void ConfigureOflo(
        OfloConfigStore configStore,
        LanDiscoveryService? discoveryService = null,
        LanPairingManager? pairingManager = null,
        OfloControlClient? controlClient = null,
        HarnessRegistryService? harnessRegistry = null,
        OllamaCatalogService? ollamaCatalog = null,
        EngineOrchestratorService? engineOrchestrator = null,
        Func<long>? gpuVramMbProvider = null,
        EnvironmentDiscoveryService? envDiscovery = null,
        ModelPricingService? pricingService = null,
        LiteLlmPricingCatalogService? pricingCatalog = null,
        ServerModeController? serverModeController = null,
        TrainingOrchestratorService? trainingOrchestrator = null)
    {
        _ofloConfigStore = configStore;
        _discoveryService = discoveryService;
        _pairingManager = pairingManager;
        _controlClient = controlClient;
        _harnessRegistry = harnessRegistry ?? new HarnessRegistryService(configStore);
        _ollamaCatalog = ollamaCatalog ?? new OllamaCatalogService(configStore);
        _engineOrchestrator = engineOrchestrator ?? new EngineOrchestratorService(configStore, _ollamaCatalog);
        _trainingOrchestrator = trainingOrchestrator ?? App.Instance?.TrainingOrchestrator ?? new TrainingOrchestratorService(configStore);
        _gpuVramMbProvider = gpuVramMbProvider;
        _envDiscovery = envDiscovery ?? App.Instance?.EnvironmentDiscovery ?? new EnvironmentDiscoveryService(configStore, _harnessRegistry);
        _pricingService = pricingService ?? App.Instance?.PricingService ?? new ModelPricingService(configStore.StateDir);
        _pricingCatalog = pricingCatalog ?? App.Instance?.PricingCatalog ?? new LiteLlmPricingCatalogService(_pricingService);
        _serverModeController = serverModeController ?? App.Instance?.ServerModeController ?? new ServerModeController();

        ConnectTabPanel.Configure(
            configStore: _ofloConfigStore,
            discoveryService: _discoveryService,
            pairingManager: _pairingManager,
            controlClient: _controlClient,
            serverModeController: _serverModeController);
        HarnessesTabPanel.Configure(_ofloConfigStore, _harnessRegistry);
        EngineTabPanel.Configure(
            configStore: _ofloConfigStore,
            catalog: _ollamaCatalog,
            orchestrator: _engineOrchestrator,
            controlClient: _controlClient,
            gpuVramMbProvider: _gpuVramMbProvider);
        TrainingTabPanel.Configure(
            configStore: _ofloConfigStore,
            orchestrator: _trainingOrchestrator,
            controlClient: _controlClient);
        _ofloPanelsWired = true;
    }

    public void SetCaptureDiscoveryOverride(Func<AppSettings?, EnvironmentDiscoveryReport>? discoveryOverride)
    {
        _discoveryOverride = discoveryOverride;
    }

    /// <summary>
    /// Selects one of the 5 settings tabs ("connect", "harnesses", "models &amp; slots" / "models" / "engine", "training" / "schedule", or "general").
    /// Used by interactive navigation and --capture-ui screenshot verification.
    /// </summary>
    public void SelectTab(string tabName)
    {
        string key = (tabName ?? "").Trim().ToLowerInvariant();
        int idx = key switch
        {
            "connect" or "lan" or "pairing" or "0" => 0,
            "harnesses" or "harness" or "mcp" or "1" => 1,
            "models & slots" or "models" or "slots" or "engine" or "models-slots" or "models_slots" or "2" => 2,
            "training" or "schedule" or "train" or "window" or "3" => 3,
            "general" or "preferences" or "4" => 4,
            _ => 0
        };
        SettingsTabs.SelectIndex(idx, raiseEvent: false);
        ApplyTabIndex(idx);
    }

    public void Open(SettingsStore store, CloudTelemetryCoordinator cloudCoord)
    {
        _settingsStore = store;
        _cloudCoord = cloudCoord;
        _working = store.LoadSettings();

        if (!_ofloPanelsWired)
        {
            ConfigureOflo(new OfloConfigStore(store.StateDir));
        }

        _originalThemePref = string.IsNullOrWhiteSpace(_working.ThemePreference) ? "dark" : _working.ThemePreference;
        _selectedThemePref = _originalThemePref;
        int themeIdx = _selectedThemePref.ToLowerInvariant() switch
        {
            "light" or "paper" => 1,
            "system" or "auto" => 2,
            _ => 0
        };
        ThemeSegmented.SelectIndex(themeIdx, raiseEvent: false);
        ExpandIdleSlotsBox.IsChecked = _working.ExpandIdleSlots;
        GraphifyAutoIndexBox.IsChecked = _working.GraphifyAutoIndexByDefault;
        GraphifyPythonBox.Text = _working.GraphifyPythonPath ?? "";
        AntigravityBrainPathBox.Text = _working.AntigravityBrainPath ?? "";
        ServerModeToolkitPathBox.Text = _working.ServerModeToolkitPath ?? "";

        if (_ofloConfigStore != null)
        {
            var ofloCfg = _ofloConfigStore.Load();
            OllamaModelsDirBox.Text = ofloCfg.OllamaModelsDir ?? "";
            TrainingDirBox.Text = ofloCfg.TrainingDir ?? "";
        }

        ClearAllApiKeyInputs();
        RefreshProviderKeyPreviews();
        RefreshEnvironmentDiscovery();
        RefreshPricingCatalogStatus();

        CloudIntervalBox.Text = _working.CloudRefreshIntervalSeconds.ToString(CultureInfo.InvariantCulture);
        GhIntervalBox.Text = _working.GitHubRefreshIntervalSeconds.ToString(CultureInfo.InvariantCulture);
        FeedbackText.Text = "";

        ConnectTabPanel.RefreshFromConfig();
        HarnessesTabPanel.RefreshView();
        EngineTabPanel.RefreshView();
        TrainingTabPanel.RefreshFromConfig();

        Visibility = Visibility.Visible;
        SheetScrollViewer.ScrollToHome();
        _slideY.SetImmediate(24.0);
        _slideY.SetTarget(0.0, SpringSpec.UiDefault);
    }

    public void Dismiss()
    {
        ConnectTabPanel.StopTimers();
        EngineTabPanel.StopTimers();
        TrainingTabPanel.StopTimers();
        Visibility = Visibility.Collapsed;
        Closed?.Invoke();
    }

    public void SnapAnimationsImmediate()
    {
        _slideY.SetImmediate(0.0);
    }

    private void ApplyTabIndex(int idx)
    {
        _activeTabIndex = Math.Clamp(idx, 0, TabLabels.Length - 1);
        ConnectTabPanel.Visibility = _activeTabIndex == 0 ? Visibility.Visible : Visibility.Collapsed;
        HarnessesTabPanel.Visibility = _activeTabIndex == 1 ? Visibility.Visible : Visibility.Collapsed;
        EngineTabPanel.Visibility = _activeTabIndex == 2 ? Visibility.Visible : Visibility.Collapsed;
        TrainingTabPanel.Visibility = _activeTabIndex == 3 ? Visibility.Visible : Visibility.Collapsed;
        GeneralTabPanel.Visibility = _activeTabIndex == 4 ? Visibility.Visible : Visibility.Collapsed;

        SheetScrollViewer?.ScrollToHome();

        if (_ofloPanelsWired)
        {
            if (_activeTabIndex == 0) ConnectTabPanel.RefreshFromConfig();
            else if (_activeTabIndex == 1) HarnessesTabPanel.RefreshView();
            else if (_activeTabIndex == 2) EngineTabPanel.RefreshView();
            else if (_activeTabIndex == 3) TrainingTabPanel.RefreshFromConfig();
            else if (_activeTabIndex == 4)
            {
                RefreshEnvironmentDiscovery();
                RefreshProviderKeyPreviews();
                RefreshPricingCatalogStatus();
            }
        }
    }

    // ── Environment Auto-Discovery (6 runtime paths) ─────────────────────────

    private void RefreshEnvironmentDiscovery()
    {
        var effectiveSettings = BuildDraftSettingsFromInputs();
        EnvironmentDiscoveryReport? report = null;
        try
        {
            if (_discoveryOverride != null)
            {
                report = _discoveryOverride(effectiveSettings);
            }
            else
            {
                var svc = _envDiscovery ?? App.Instance?.EnvironmentDiscovery;
                if (svc != null)
                    report = svc.Discover(effectiveSettings);
            }
        }
        catch { }

        EnvDiscoveryPanel.Children.Clear();
        if (report == null)
        {
            var fallback = new TextBlock { Text = "Environment discovery unavailable." };
            fallback.SetResourceReference(StyleProperty, "TypeCallout");
            EnvDiscoveryPanel.Children.Add(fallback);
            return;
        }

        int verified = report.Items.Count(i => i.Status == DiscoveryStatus.Verified);
        int autoDet = report.Items.Count(i => i.Status == DiscoveryStatus.AutoDetected);
        EnvDiscoverySummaryText.Text =
            $"{verified} verified · {autoDet} auto-detected · {report.DetectedHarnessesCount} harnesses found ({report.ConnectedHarnessesCount} connected)";

        for (int i = 0; i < report.Items.Count; i++)
        {
            var item = report.Items[i];
            var row = new DockPanel
            {
                Margin = new Thickness(0, i == 0 ? 0 : 4, 0, 0)
            };

            (string badgeText, string bgKey, string borderKey, string fgKey) = item.Status switch
            {
                DiscoveryStatus.Verified => ("[ VERIFIED ]", "TintLocalBg", "SignalLocal", "SignalLocal"),
                DiscoveryStatus.AutoDetected => ("[ AUTO-DETECTED ]", "TintBlueBg", "SignalCloud", "SignalCloud"),
                _ => ("[ NOT FOUND ]", "SurfaceCard", "BorderHairline", "TextTertiary")
            };

            var badge = new Border
            {
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(0),
                Padding = new Thickness(6, 1, 6, 1),
                VerticalAlignment = VerticalAlignment.Center,
                Margin = new Thickness(8, 0, 0, 0)
            };
            badge.SetResourceReference(Border.BackgroundProperty, bgKey);
            badge.SetResourceReference(Border.BorderBrushProperty, borderKey);
            var badgeTb = new TextBlock { Text = badgeText, FontSize = 9.5 };
            badgeTb.SetResourceReference(StyleProperty, "TypeCaption");
            badgeTb.SetResourceReference(TextBlock.ForegroundProperty, fgKey);
            badge.Child = badgeTb;
            DockPanel.SetDock(badge, Dock.Right);
            row.Children.Add(badge);

            var left = new StackPanel { VerticalAlignment = VerticalAlignment.Center };
            var lbl = new TextBlock
            {
                Text = item.Label,
                FontSize = 11,
                FontWeight = FontWeights.SemiBold
            };
            lbl.SetResourceReference(StyleProperty, "TypeBody");
            left.Children.Add(lbl);

            string sub = string.IsNullOrWhiteSpace(item.Path) ? item.Detail : $"{item.Path}  ·  {item.Detail}";
            var pathTb = new TextBlock
            {
                Text = sub,
                ToolTip = string.IsNullOrWhiteSpace(item.Path) ? item.Detail : $"{item.Path}\n{item.Detail}",
                FontSize = 10,
                TextTrimming = TextTrimming.CharacterEllipsis
            };
            pathTb.SetResourceReference(StyleProperty, "TypeCaption");
            left.Children.Add(pathTb);

            row.Children.Add(left);
            EnvDiscoveryPanel.Children.Add(row);
        }
    }

    private void AutoDetectAll_Click(object sender, RoutedEventArgs e)
    {
        // Clear manual override boxes so zero-config auto-discovery runs cleanly across all 6 paths
        AntigravityBrainPathBox.Text = "";
        GraphifyPythonBox.Text = "";
        OllamaModelsDirBox.Text = "";
        TrainingDirBox.Text = "";
        ServerModeToolkitPathBox.Text = "";

        RefreshEnvironmentDiscovery();
        FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
        FeedbackText.Text = "Auto-detected all 6 runtime paths (click [ DONE ] to persist cleared overrides).";
    }

    // ── 6-Provider DPAPI API Keys ────────────────────────────────────────────

    private (PasswordBox Box, TextBlock MaskLabel, string DisplayName) ResolveProviderControls(CloudApiKeyProvider provider) => provider switch
    {
        CloudApiKeyProvider.Anthropic => (AnthropicKeyBox, AnthropicKeyMaskText, "Anthropic"),
        CloudApiKeyProvider.OpenAi => (OpenAiKeyBox, OpenAiKeyMaskText, "OpenAI"),
        CloudApiKeyProvider.Gemini => (GeminiKeyBox, GeminiKeyMaskText, "Gemini"),
        CloudApiKeyProvider.Xai => (XaiKeyBox, XaiKeyMaskText, "xAI"),
        CloudApiKeyProvider.OpenRouter => (OpenRouterKeyBox, OpenRouterKeyMaskText, "OpenRouter"),
        CloudApiKeyProvider.DeepSeek => (DeepSeekKeyBox, DeepSeekKeyMaskText, "DeepSeek"),
        _ => (AnthropicKeyBox, AnthropicKeyMaskText, provider.ToString())
    };

    private void ClearAllApiKeyInputs()
    {
        AnthropicKeyBox.Password = "";
        OpenAiKeyBox.Password = "";
        GeminiKeyBox.Password = "";
        XaiKeyBox.Password = "";
        OpenRouterKeyBox.Password = "";
        DeepSeekKeyBox.Password = "";
    }

    private void RefreshProviderKeyPreviews()
    {
        var store = _settingsStore ?? App.Instance?.SettingsStore;
        foreach (CloudApiKeyProvider provider in Enum.GetValues(typeof(CloudApiKeyProvider)))
        {
            var (_, maskLabel, _) = ResolveProviderControls(provider);
            string masked = store?.GetMaskedProviderKey(provider) ?? "";
            if (!string.IsNullOrWhiteSpace(masked))
            {
                maskLabel.Text = $"[ SAVED: {masked} ]";
                maskLabel.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
            }
            else
            {
                maskLabel.Text = "[ NOT SET ]";
                maskLabel.SetResourceReference(TextBlock.ForegroundProperty, "TextTertiary");
            }
        }
    }

    private void SaveProviderKey_Click(object sender, RoutedEventArgs e)
    {
        var store = _settingsStore ?? App.Instance?.SettingsStore;
        if (store == null || sender is not FrameworkElement fe || fe.Tag is not string tag) return;
        if (!Enum.TryParse<CloudApiKeyProvider>(tag, ignoreCase: true, out var provider)) return;

        var (box, _, displayName) = ResolveProviderControls(provider);
        string raw = (box.Password ?? "").Trim();
        if (string.IsNullOrWhiteSpace(raw))
        {
            FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "SignalWarning");
            FeedbackText.Text = $"Enter a {displayName} API key first, or click [ CLEAR ] to remove an existing key.";
            return;
        }

        store.SetProviderApiKey(provider, raw);
        box.Password = "";
        RefreshProviderKeyPreviews();
        FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
        FeedbackText.Text = $"Saved {displayName} API key (Windows DPAPI encrypted).";
    }

    private void ClearProviderKey_Click(object sender, RoutedEventArgs e)
    {
        var store = _settingsStore ?? App.Instance?.SettingsStore;
        if (store == null || sender is not FrameworkElement fe || fe.Tag is not string tag) return;
        if (!Enum.TryParse<CloudApiKeyProvider>(tag, ignoreCase: true, out var provider)) return;

        var (box, _, displayName) = ResolveProviderControls(provider);
        store.ClearProviderApiKey(provider);
        box.Password = "";
        RefreshProviderKeyPreviews();
        FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
        FeedbackText.Text = $"Cleared {displayName} API key from DPAPI store.";
    }

    // ── LiteLLM 24h Pricing Catalog ──────────────────────────────────────────

    private void RefreshPricingCatalogStatus()
    {
        var pricing = _pricingService ?? App.Instance?.PricingService;
        if (pricing == null)
        {
            PricingCatalogStatusText.Text = "Pricing catalog service not initialized.";
            return;
        }

        int liteCount = pricing.LiteLlmModelCount;
        int baseCount = pricing.BaselineModelCount;
        var lastUtc = pricing.LiteLlmLastFetchedUtc;
        if (liteCount > 0 && lastUtc.HasValue)
        {
            string age = Formatters.FormatTimeAgo(lastUtc.Value, DateTimeOffset.UtcNow);
            PricingCatalogStatusText.Text = $"{liteCount:N0} LiteLLM models cached ({baseCount} baseline) · Updated {age}";
            PricingCatalogStatusText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
        }
        else
        {
            PricingCatalogStatusText.Text = $"{baseCount} embedded baseline models active · LiteLLM 24h cache not fetched yet";
            PricingCatalogStatusText.SetResourceReference(TextBlock.ForegroundProperty, "TextPrimary");
        }
    }

    private async void RefreshPricing_Click(object sender, RoutedEventArgs e)
    {
        var catalog = _pricingCatalog ?? App.Instance?.PricingCatalog;
        if (catalog == null)
        {
            FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "SignalWarning");
            FeedbackText.Text = "Pricing catalog service is unavailable.";
            return;
        }

        RefreshPricingBtn.IsEnabled = false;
        FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
        FeedbackText.Text = "Fetching latest LiteLLM model pricing catalog...";
        try
        {
            var res = await catalog.RefreshIfStaleAsync(force: true, CancellationToken.None);
            RefreshPricingCatalogStatus();
            FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, res.Ok ? "SignalLocal" : "SignalWarning");
            FeedbackText.Text = res.Message;
            if (res.Ok && _cloudCoord != null)
            {
                _cloudCoord.ClearCache();
                _ = _cloudCoord.RefreshAsync();
            }
        }
        catch (Exception ex)
        {
            FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "SignalDanger");
            FeedbackText.Text = $"Pricing refresh error: {ex.Message}";
        }
        finally
        {
            RefreshPricingBtn.IsEnabled = true;
        }
    }

    private void RebuildCache_Click(object sender, RoutedEventArgs e)
    {
        if (_cloudCoord == null) return;
        _cloudCoord.ClearCache();
        _ = _cloudCoord.RefreshAsync();
        FeedbackText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
        FeedbackText.Text = "Rebuilding cloud cache in background...";
    }

    private AppSettings BuildDraftSettingsFromInputs()
    {
        int.TryParse(CloudIntervalBox.Text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int cInt);
        int.TryParse(GhIntervalBox.Text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int gInt);
        return _working with
        {
            ThemePreference = _selectedThemePref,
            ExpandIdleSlots = ExpandIdleSlotsBox.IsChecked == true,
            GraphifyAutoIndexByDefault = GraphifyAutoIndexBox.IsChecked == true,
            GraphifyPythonPath = (GraphifyPythonBox.Text ?? "").Trim(),
            AntigravityBrainPath = (AntigravityBrainPathBox.Text ?? "").Trim(),
            ServerModeToolkitPath = (ServerModeToolkitPathBox.Text ?? "").Trim(),
            CloudRefreshIntervalSeconds = Math.Clamp(cInt > 0 ? cInt : _working.CloudRefreshIntervalSeconds, 15, 3600),
            GitHubRefreshIntervalSeconds = Math.Clamp(gInt > 0 ? gInt : _working.GitHubRefreshIntervalSeconds, 60, 7200)
        };
    }

    private void SaveAndClose_Click(object sender, RoutedEventArgs e)
    {
        TrainingTabPanel.TryCommitPendingLocalChanges();

        if (_settingsStore != null)
        {
            _working = BuildDraftSettingsFromInputs();
            _settingsStore.SaveSettings(_working);

            // Persist any newly typed provider API keys before dismissing
            foreach (CloudApiKeyProvider provider in Enum.GetValues(typeof(CloudApiKeyProvider)))
            {
                var (box, _, _) = ResolveProviderControls(provider);
                string typed = (box.Password ?? "").Trim();
                if (!string.IsNullOrWhiteSpace(typed))
                {
                    _settingsStore.SetProviderApiKey(provider, typed);
                    box.Password = "";
                }
            }

            if (_ofloConfigStore != null)
            {
                string nextOllamaDir = (OllamaModelsDirBox.Text ?? "").Trim();
                string nextTrainDir = (TrainingDirBox.Text ?? "").Trim();
                var curOflo = _ofloConfigStore.Load();
                if (!string.Equals(curOflo.OllamaModelsDir ?? "", nextOllamaDir, StringComparison.Ordinal)
                    || !string.Equals(curOflo.TrainingDir ?? "", nextTrainDir, StringComparison.Ordinal))
                {
                    var savedOflo = _ofloConfigStore.Save(curOflo with
                    {
                        OllamaModelsDir = nextOllamaDir,
                        TrainingDir = nextTrainDir
                    });
                    OfloConfigChanged?.Invoke(savedOflo);
                }
            }

            ThemeManager.Instance.SetUserPreference(_working.ThemePreference);
            SettingsSaved?.Invoke(_working);
            if (_cloudCoord != null) _ = _cloudCoord.RefreshAsync();
        }
        Dismiss();
    }

    private void Cancel_Click(object sender, RoutedEventArgs e)
    {
        ThemeManager.Instance.SetUserPreference(_originalThemePref);
        Dismiss();
    }

    private void Scrim_MouseLeftButtonDown(object sender, MouseButtonEventArgs e) => Cancel_Click(sender, e);
    private void SheetCard_MouseLeftButtonDown(object sender, MouseButtonEventArgs e) => e.Handled = true;
}
