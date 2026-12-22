using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;

namespace LocalAideMonitor.Views.Settings;

public partial class HarnessesSettingsPanel : UserControl
{
    private OfloConfigStore? _configStore;
    private HarnessRegistryService? _registry;
    private bool _busy;
    private int _lastTotalCount = 14;

    public event Action? HarnessesChanged;

    public HarnessesSettingsPanel()
    {
        InitializeComponent();
    }

    public void Configure(OfloConfigStore configStore, HarnessRegistryService? registryService = null)
    {
        _configStore = configStore;
        _registry = registryService ?? new HarnessRegistryService(configStore);
        RefreshView();
    }

    public void RefreshView()
    {
        if (_configStore == null || _registry == null) return;

        var cfg = _configStore.Load();
        var doc = _registry.LoadRegistry();
        var snippet = _registry.BuildUniversalSnippet(cfg);
        OpenAiUrlBox.Text = snippet.OpenAiBaseUrl;
        OllamaUrlBox.Text = snippet.OllamaBaseUrl;
        ApiKeyBox.Text = snippet.ApiKeyPlaceholder;
        UniversalMcpJsonBox.Text = snippet.McpJson;

        var (mcpCmd, _) = _registry.ResolveMcpCommandAndArgs(doc);
        bool isNativeRustMcp = Path.GetFileName(mcpCmd).Equals("oflo-mcp.exe", StringComparison.OrdinalIgnoreCase);
        McpTransportBadgeText.Text = isNativeRustMcp ? "NATIVE: oflo-mcp.exe" : "FALLBACK: node MCP";
        McpTransportBadge.SetResourceReference(Border.BackgroundProperty, isNativeRustMcp ? "TintLocalBg" : "SurfaceControl");
        McpTransportBadge.SetResourceReference(Border.BorderBrushProperty, isNativeRustMcp ? "SignalLocal" : "BorderHairline");
        McpTransportBadgeText.SetResourceReference(TextBlock.ForegroundProperty, isNativeRustMcp ? "SignalLocal" : "TextSecondary");
        McpTransportBadge.ToolTip = mcpCmd;

        var statuses = _registry.ScanHarnesses();
        _lastTotalCount = statuses.Count > 0 ? statuses.Count : 14;
        HarnessHeaderTitleText.Text = $"[ AI HARNESS AUTO-CONNECT — {_lastTotalCount} SUPPORTED TOOLS ]";
        RenderHarnessCards(statuses);

        int installed = statuses.Count(s => s.Installed);
        int connected = statuses.Count(s => s.Connected);
        HarnessSummaryText.Text = $"{installed} / {statuses.Count} detected · {connected} connected · Target {snippet.OllamaBaseUrl} · Backups saved automatically";
    }

    private void RenderHarnessCards(IReadOnlyList<HarnessStatus> statuses)
    {
        HarnessesListPanel.Children.Clear();
        for (int i = 0; i < statuses.Count; i++)
        {
            var h = statuses[i];
            bool leftCol = (i % 2) == 0;
            var card = new Border
            {
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(0),
                Padding = new Thickness(10, 7, 10, 7),
                Margin = leftCol ? new Thickness(0, 0, 4, 6) : new Thickness(4, 0, 0, 6),
                SnapsToDevicePixels = true
            };
            card.SetResourceReference(Border.BackgroundProperty, "SurfaceCard");
            card.SetResourceReference(Border.BorderBrushProperty, h.Connected ? "SignalLocal" : "BorderHairline");

            var body = new StackPanel();

            // Row 1: Display Name + [ VERIFY ] + [ CONNECT ] / [ DISCONNECT ]
            var topDock = new DockPanel();
            string harnessId = h.Id;

            var btnRow = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };

            var verifyBtn = new Button
            {
                Content = "[ VERIFY ]",
                VerticalAlignment = VerticalAlignment.Center,
                Padding = new Thickness(6, 2, 6, 2),
                MinHeight = 22,
                FontSize = 9.5,
                Margin = new Thickness(0, 0, 4, 0),
                IsEnabled = !_busy
            };
            verifyBtn.SetResourceReference(StyleProperty, "AppleSecondaryButton");
            verifyBtn.Click += async (_, _) => await RunVerifyActionAsync(harnessId);
            btnRow.Children.Add(verifyBtn);

            var actionBtn = new Button
            {
                Content = h.Connected ? "[ DISCONNECT ]" : "[ CONNECT ]",
                VerticalAlignment = VerticalAlignment.Center,
                Padding = new Thickness(7, 2, 7, 2),
                MinHeight = 22,
                MinWidth = 84,
                FontSize = 9.5,
                IsEnabled = !_busy
            };
            actionBtn.SetResourceReference(StyleProperty, (!h.Connected && h.Installed) ? "ApplePrimaryButton" : "AppleSecondaryButton");
            bool shouldDisconnect = h.Connected;
            actionBtn.Click += async (_, _) => await RunSingleActionAsync(harnessId, disconnect: shouldDisconnect);
            btnRow.Children.Add(actionBtn);

            DockPanel.SetDock(btnRow, Dock.Right);
            topDock.Children.Add(btnRow);

            var nameText = new TextBlock
            {
                Text = h.DisplayName,
                VerticalAlignment = VerticalAlignment.Center,
                TextTrimming = TextTrimming.CharacterEllipsis,
                Margin = new Thickness(0, 0, 6, 0)
            };
            nameText.SetResourceReference(StyleProperty, "TypeHeadline");
            topDock.Children.Add(nameText);
            body.Children.Add(topDock);

            // Row 2: Mode + Installed + Connected badges
            var badgeRow = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 4, 0, 3) };
            string modeLabel = (h.ConnectMode ?? "").Trim().ToLowerInvariant() switch
            {
                "jstack-full" => "J-STACK",
                "openai-env" => "MCP+API",
                "yaml-config" => "YAML",
                _ => "MCP"
            };
            badgeRow.Children.Add(CreateBadge(modeLabel, "SurfaceControl", "BorderHairline", "TextSecondary"));
            badgeRow.Children.Add(CreateBadge(
                h.Installed ? "INSTALLED" : "NOT FOUND",
                h.Installed ? "TintBlueBg" : "SurfaceWindow",
                h.Installed ? "SignalCloud" : "BorderHairline",
                h.Installed ? "SignalCloud" : "TextTertiary"));
            badgeRow.Children.Add(CreateBadge(
                h.Connected ? "CONNECTED" : "OFF",
                h.Connected ? "TintLocalBg" : "SurfaceWindow",
                h.Connected ? "SignalLocal" : "BorderHairline",
                h.Connected ? "SignalLocal" : "TextTertiary"));
            body.Children.Add(badgeRow);

            // Row 3: Real expanded OS config path (single-line truncated with full tooltip)
            var pathText = new TextBlock
            {
                Text = string.IsNullOrWhiteSpace(h.ResolvedConfigPath) ? h.StatusNote : h.ResolvedConfigPath,
                ToolTip = string.IsNullOrWhiteSpace(h.ResolvedConfigPath) ? h.StatusNote : $"{h.StatusNote}\n{h.ResolvedConfigPath}",
                TextTrimming = TextTrimming.CharacterEllipsis,
                FontSize = 10
            };
            pathText.SetResourceReference(StyleProperty, "TypeCaption");
            body.Children.Add(pathText);

            card.Child = body;
            HarnessesListPanel.Children.Add(card);
        }
    }

    private static Border CreateBadge(string text, string bgKey, string borderKey, string fgKey)
    {
        var border = new Border
        {
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(0),
            Padding = new Thickness(5, 1, 5, 1),
            Margin = new Thickness(0, 0, 5, 0),
            VerticalAlignment = VerticalAlignment.Center
        };
        border.SetResourceReference(Border.BackgroundProperty, bgKey);
        border.SetResourceReference(Border.BorderBrushProperty, borderKey);

        var tb = new TextBlock { Text = text, FontSize = 9.5 };
        tb.SetResourceReference(StyleProperty, "TypeCaption");
        tb.SetResourceReference(TextBlock.ForegroundProperty, fgKey);
        border.Child = tb;
        return border;
    }

    private async Task RunSingleActionAsync(string harnessId, bool disconnect)
    {
        if (_registry == null || _busy) return;
        SetBusy(true);
        SetStatus($"{(disconnect ? "Disconnecting" : "Connecting")} {harnessId}...", isError: false);
        try
        {
            var result = disconnect
                ? await Task.Run(() => _registry.DisconnectHarnessAsync(harnessId, CancellationToken.None))
                : await Task.Run(() => _registry.ConnectHarnessAsync(harnessId, CancellationToken.None));

            await Task.Run(() => _registry.SyncConnectedHarnessesFromDisk());
            SetStatus(result.Message, isError: !result.Ok);

            if (result.Ok)
            {
                NotifyHarnessesChanged();
            }
        }
        catch (Exception ex)
        {
            SetStatus($"Action failed for {harnessId}: {ex.Message}", isError: true);
        }
        finally
        {
            SetBusy(false);
            RefreshView();
        }
    }

    private async Task RunVerifyActionAsync(string harnessId)
    {
        if (_registry == null || _busy) return;
        SetBusy(true);
        SetStatus($"Verifying {harnessId}...", isError: false);
        try
        {
            var result = await Task.Run(() => _registry.VerifyHarnessAsync(harnessId, CancellationToken.None));
            SetStatus(result.Message, isError: !result.Ok);
        }
        catch (Exception ex)
        {
            SetStatus($"Verify failed for {harnessId}: {ex.Message}", isError: true);
        }
        finally
        {
            SetBusy(false);
            RefreshView();
        }
    }

    private void ScanHarnesses_Click(object sender, RoutedEventArgs e)
    {
        _registry?.SyncConnectedHarnessesFromDisk();
        RefreshView();
        SetStatus($"Rescanned all {_lastTotalCount} AI harnesses.", isError: false);
    }

    private async void ConnectAllInstalled_Click(object sender, RoutedEventArgs e)
    {
        if (_registry == null || _busy) return;
        SetBusy(true);
        SetStatus("Connecting all installed harnesses...", isError: false);
        try
        {
            var results = await Task.Run(() => _registry.ConnectAllInstalledAsync(CancellationToken.None));
            int okCount = results.Count(r => r.Ok);
            int failCount = results.Count - okCount;
            if (results.Count == 0)
            {
                SetStatus("No supported harnesses detected on this PC. Use the Universal MCP + OpenAI card below.", isError: false);
            }
            else if (failCount == 0)
            {
                SetStatus($"Connected {okCount} installed harness(es) cleanly.", isError: false);
            }
            else
            {
                string firstErr = results.First(r => !r.Ok).Message;
                SetStatus($"Connected {okCount}/{results.Count} harnesses ({failCount} failed: {firstErr}).", isError: true);
            }

            if (okCount > 0)
            {
                NotifyHarnessesChanged();
            }
        }
        catch (Exception ex)
        {
            SetStatus($"Connect-all failed: {ex.Message}", isError: true);
        }
        finally
        {
            SetBusy(false);
            RefreshView();
        }
    }

    private void NotifyHarnessesChanged()
    {
        (System.Windows.Application.Current as App)?.StatsPoller?.RequestSync(forceRefresh: true);
        HarnessesChanged?.Invoke();
    }

    private async void TestOpenAiEndpoint_Click(object sender, RoutedEventArgs e)
    {
        if (_registry == null) return;
        TestModelsBtn.IsEnabled = false;
        TestEndpointResultText.Visibility = Visibility.Visible;
        TestEndpointResultText.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
        TestEndpointResultText.Text = $"Probing {OpenAiUrlBox.Text}/models ...";
        try
        {
            var res = await _registry.TestOpenAiEndpointAsync(OpenAiUrlBox.Text, CancellationToken.None);
            TestEndpointResultText.SetResourceReference(TextBlock.ForegroundProperty, res.Ok ? "SignalLocal" : "SignalDanger");
            TestEndpointResultText.Text = res.Message;
        }
        catch (Exception ex)
        {
            TestEndpointResultText.SetResourceReference(TextBlock.ForegroundProperty, "SignalDanger");
            TestEndpointResultText.Text = $"Probe error: {ex.Message}";
        }
        finally
        {
            TestModelsBtn.IsEnabled = true;
        }
    }

    private void CopyOpenAiUrl_Click(object sender, RoutedEventArgs e) => CopyText(OpenAiUrlBox.Text, "Copied OpenAI Base URL to clipboard.");
    private void CopyOllamaUrl_Click(object sender, RoutedEventArgs e) => CopyText(OllamaUrlBox.Text, "Copied Ollama URL to clipboard.");
    private void CopyMcpJson_Click(object sender, RoutedEventArgs e) => CopyText(UniversalMcpJsonBox.Text, "Copied Universal MCP JSON to clipboard.");

    private void CopyText(string text, string confirmation)
    {
        try
        {
            System.Windows.Clipboard.SetText(text ?? "");
            SetStatus(confirmation, isError: false);
        }
        catch (Exception ex)
        {
            SetStatus($"Clipboard copy failed: {ex.Message}", isError: true);
        }
    }

    private void SetBusy(bool busy)
    {
        _busy = busy;
        ScanHarnessesBtn.IsEnabled = !busy;
        ConnectAllBtn.IsEnabled = !busy;
    }

    private void SetStatus(string text, bool isError)
    {
        StatusText.Text = text;
        StatusText.SetResourceReference(TextBlock.ForegroundProperty, isError ? "SignalDanger" : "SignalLocal");
    }
}
