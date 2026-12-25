using System;
using System.Collections.Generic;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Shapes;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;

namespace LocalAideMonitor.Views;

public partial class WorkflowView : UserControl
{
    private WorkflowFleetSnapshot _fleet = WorkflowFleetSnapshot.Empty;
    private string _selectedChatId = ChatTabDescriptor.FleetChatId;
    private string _lastTabSig = "";

    public event Action<ChatTabDescriptor>? PopOutRequested;
    public event Action? OpenTrainingScheduleRequested;

    public WorkflowView()
    {
        InitializeComponent();
        ChatBody.OpenTrainingScheduleRequested += () => OpenTrainingScheduleRequested?.Invoke();
    }

    public void AttachCoordinator(JStackWorkflowCoordinator coordinator)
    {
        ChatBody.AttachCoordinator(coordinator);
    }

    public void SetExpandIdleSlots(bool expand) => ChatBody.SetExpandIdleSlots(expand);

    public void UpdateClusterStatus(
        ClusterStatusSnapshot? status,
        GpuInfo? localFallbackGpu = null,
        string? localMachineName = null,
        int activeSlots = 0,
        int totalSlots = 0)
    {
        var cards = WorkflowClusterGpuCard.BuildFromClusterStatus(
            status,
            localFallbackGpu,
            localMachineName,
            activeSlots,
            totalSlots);
        string modeBadge = status != null
            ? ClusterTelemetryFormatter.FormatInferencePoolMode(status.InferencePoolMode)
            : "SOLO";
        string summary = status?.MeasuredTokPerSec is double tps && tps > 0
            ? $"{cards.Count} {(cards.Count == 1 ? "GPU" : "GPUs")} · {tps:0.#} tok/s"
            : "";
        ChatBody.UpdateClusterGpus(cards, modeBadge, summary);
    }

    public void SetViewMode(WorkflowViewMode mode) => ChatBody.SetViewMode(mode);

    public void RenderFleet(WorkflowFleetSnapshot fleet)
    {
        _fleet = fleet;

        if (!_fleet.ByChatId.ContainsKey(_selectedChatId))
        {
            _selectedChatId = _fleet.Tabs.FirstOrDefault()?.ChatId ?? ChatTabDescriptor.FleetChatId;
        }

        string tabSig = string.Join("|", _fleet.Tabs.Select(t => $"{t.ChatId}:{t.Host}:{t.HostBadge}:{t.HarnessId}:{t.IsActive}:{t.Title}:{t.IsPinned}")) + "::" + _selectedChatId;
        if (!string.Equals(tabSig, _lastTabSig, StringComparison.Ordinal))
        {
            _lastTabSig = tabSig;
            RebuildTabs(_fleet.Tabs);
        }

        if (_fleet.ByChatId.TryGetValue(_selectedChatId, out var chatSnap))
        {
            ChatBody.Render(chatSnap, _fleet.EngineAvailable, _fleet.EngineError);
            PopOutBtn.IsEnabled = true;
        }
        else
        {
            PopOutBtn.IsEnabled = false;
        }
    }

    private void RebuildTabs(IReadOnlyList<ChatTabDescriptor> tabs)
    {
        ChatTabsPanel.Children.Clear();
        foreach (var tab in tabs.Take(25))
        {
            bool selected = string.Equals(tab.ChatId, _selectedChatId, StringComparison.OrdinalIgnoreCase);
            string badge = !string.IsNullOrWhiteSpace(tab.HostBadge)
                ? tab.HostBadge.Trim().ToUpperInvariant()
                : ChatDiscoveryService.HostToBadge(tab.Host);
            string rawTitle = string.IsNullOrWhiteSpace(tab.Title)
                ? (tab.IsFleet ? "ALL CHATS" : tab.ChatId)
                : tab.Title;

            string tipHeader = tab.IsFleet ? rawTitle : $"[{badge}] {rawTitle}";
            var btn = new Button
            {
                Margin = new Thickness(0, 0, 5, 0),
                Padding = new Thickness(8, 3, 8, 3),
                MinHeight = 24,
                ToolTip = string.IsNullOrWhiteSpace(tab.WorkspaceRoot)
                    ? tipHeader
                    : $"{tipHeader}\n{tab.WorkspaceRoot}"
            };
            btn.SetResourceReference(Button.StyleProperty, "AppleSecondaryButton");
            btn.SetResourceReference(Button.BackgroundProperty, selected ? "TerminalInvertBg" : "SurfaceCard");
            btn.SetResourceReference(Button.ForegroundProperty, selected ? "TerminalInvertFg" : "TextPrimary");
            btn.SetResourceReference(Button.BorderBrushProperty, selected ? "BorderActive" : (tab.IsActive ? "SignalLocal" : "BorderHairline"));

            var sp = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
            var dot = new Rectangle
            {
                Width = 6,
                Height = 6,
                Margin = new Thickness(0, 0, 5, 0),
                VerticalAlignment = VerticalAlignment.Center
            };
            dot.SetResourceReference(Shape.FillProperty,
                tab.IsActive ? "SignalLocal" : (selected ? "TerminalInvertFg" : "TextTertiary"));
            sp.Children.Add(dot);

            string title = tab.IsFleet
                ? rawTitle
                : $"[{badge}] {(rawTitle.Length > 22 ? rawTitle[..21] + "…" : rawTitle)}";
            sp.Children.Add(new TextBlock
            {
                Text = title,
                FontSize = 11,
                FontWeight = selected ? FontWeights.Bold : FontWeights.SemiBold,
                VerticalAlignment = VerticalAlignment.Center
            });

            btn.Content = sp;
            string capturedId = tab.ChatId;
            btn.Click += (_, _) =>
            {
                _selectedChatId = capturedId;
                _lastTabSig = "";
                RenderFleet(_fleet);
            };
            ChatTabsPanel.Children.Add(btn);
        }
    }

    private void PopOut_Click(object sender, RoutedEventArgs e)
    {
        if (_fleet.ByChatId.TryGetValue(_selectedChatId, out var snap))
            PopOutRequested?.Invoke(snap.Tab);
    }
}
