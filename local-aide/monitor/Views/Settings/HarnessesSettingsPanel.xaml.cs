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
    private readonly Dictionary<string, bool> _verifiedStatus = new(StringComparer.OrdinalIgnoreCase);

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
        McpTransportBadgeText.Text = isNativeRustMcp ? "oflo-mcp.exe" : "node MCP";
        McpTransportBadgeText.SetResourceReference(TextBlock.ForegroundProperty, isNativeRustMcp ? "SignalLocal" : "TextSecondary");
        McpTransportBadge.ToolTip = mcpCmd;

        var statuses = _registry.ScanHarnesses();
        _lastTotalCount = statuses.Count > 0 ? statuses.Count : 14;
        HarnessHeaderTitleText.Text = "AI Harnesses";
        RenderHarnessCards(statuses);

        int installed = statuses.Count(s => s.Installed);
        int connected = statuses.Count(s => s.Connected && !s.IsOptedOut);
        HarnessSummaryText.Text = $"{connected} connected · {installed} detected · auto-verified";
        _ = AutoVerifyConnectedHarnessesAsync(statuses);
    }

    private async Task AutoVerifyConnectedHarnessesAsync(IReadOnlyList<HarnessStatus> statuses)
    {
        var reg = _registry;
        if (reg == null) return;
        var targets = statuses.Where(s => s.Connected && !s.IsOptedOut).Select(s => s.Id).ToList();
        if (targets.Count == 0) return;

        bool changed = false;
        foreach (string id in targets)
        {
            try
            {
                var res = await Task.Run(() => reg.VerifyHarnessAsync(id, CancellationToken.None)).ConfigureAwait(false);
                bool prev = _verifiedStatus.TryGetValue(id, out bool ok) && ok;
                if (prev != res.Ok || !_verifiedStatus.ContainsKey(id))
                {
                    _verifiedStatus[id] = res.Ok;
                    changed = true;
                }
            }
            catch { }
        }

        if (changed)
        {
            _ = Dispatcher.BeginInvoke(() =>
            {
                if (_registry != null)
                    RenderHarnessCards(_registry.ScanHarnesses());
            });
        }
    }

    private void RenderHarnessCards(IReadOnlyList<HarnessStatus> statuses)
    {
        HarnessesListPanel.Children.Clear();
        for (int i = 0; i < statuses.Count; i++)
        {
            var h = statuses[i];
            bool isOn = h.Connected && !h.IsOptedOut;
            bool isVerified = isOn && _verifiedStatus.TryGetValue(h.Id, out bool vOk) && vOk;

            var row = new Border
            {
                BorderThickness = new Thickness(0, i > 0 ? 1 : 0, 0, 0),
                Padding = new Thickness(16, 11, 16, 11),
                Background = System.Windows.Media.Brushes.Transparent,
                SnapsToDevicePixels = true,
                ToolTip = string.IsNullOrWhiteSpace(h.ResolvedConfigPath)
                    ? h.StatusNote
                    : $"{h.DisplayName}\n{h.ResolvedConfigPath}"
            };
            row.SetResourceReference(Border.BorderBrushProperty, "BorderHairline");
            row.Opacity = (!h.Installed && !isOn) ? 0.62 : 1.0;

            string harnessId = h.Id;
            var dock = new DockPanel();

            // Right: Single clean green iOS toggle switch (On = Connected, Off = Disconnected)
            var toggle = new CheckBox
            {
                IsChecked = isOn,
                IsEnabled = !_busy,
                VerticalAlignment = VerticalAlignment.Center,
                Margin = new Thickness(14, 0, 0, 0),
                ToolTip = isOn ? $"Disconnect {h.DisplayName}" : $"Connect {h.DisplayName}"
            };
            toggle.SetResourceReference(StyleProperty, "AppleToggleSwitchStyle");
            toggle.Click += async (_, _) =>
            {
                bool wantConnect = toggle.IsChecked == true;
                await RunSingleActionAsync(harnessId, disconnect: !wantConnect);
            };
            DockPanel.SetDock(toggle, Dock.Right);
            dock.Children.Add(toggle);

            // Right-aligned quiet status caption (no dots or word-pill boxes)
            string statusLabel = isOn
                ? (isVerified ? "Connected · Verified" : "Connected")
                : (h.Installed ? "Installed" : "Not Found");
            var statusTb = new TextBlock
            {
                Text = statusLabel,
                VerticalAlignment = VerticalAlignment.Center,
                Margin = new Thickness(12, 0, 4, 0)
            };
            statusTb.SetResourceReference(StyleProperty, "TypeCaption");
            statusTb.SetResourceReference(TextBlock.ForegroundProperty, isOn ? "SignalLocal" : "TextTertiary");
            DockPanel.SetDock(statusTb, Dock.Right);
            dock.Children.Add(statusTb);

            // Left: Harness name
            var nameText = new TextBlock
            {
                Text = h.DisplayName,
                VerticalAlignment = VerticalAlignment.Center,
                TextTrimming = TextTrimming.CharacterEllipsis
            };
            nameText.SetResourceReference(StyleProperty, "TypeBody");
            nameText.FontWeight = FontWeights.Medium;
            dock.Children.Add(nameText);

            row.Child = dock;
            HarnessesListPanel.Children.Add(row);
        }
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
            if (!disconnect && result.Ok)
            {
                var verify = await Task.Run(() => _registry.VerifyHarnessAsync(harnessId, CancellationToken.None));
                _verifiedStatus[harnessId] = verify.Ok;
                SetStatus(verify.Ok ? $"{harnessId} connected and verified." : verify.Message, isError: !verify.Ok);
            }
            else
            {
                _verifiedStatus.Remove(harnessId);
                SetStatus(result.Message, isError: !result.Ok);
            }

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

    public void SetAdvancedMode(bool isAdvanced)
    {
        if (!isAdvanced && TestEndpointResultText != null)
            TestEndpointResultText.Visibility = Visibility.Collapsed;
    }

    private void SetStatus(string text, bool isError)
    {
        StatusText.Text = text;
        StatusText.SetResourceReference(TextBlock.ForegroundProperty, isError ? "SignalDanger" : "SignalLocal");
    }
}
