using System;
using System.Windows;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Theming;

namespace LocalAideMonitor;

public partial class ChatVisualizerWindow : Window
{
    private readonly JStackWorkflowCoordinator _coordinator;
    private readonly string _chatId;
    private readonly Action<WorkflowFleetSnapshot> _handler;

    public string ChatId => _chatId;

    public ChatVisualizerWindow(
        JStackWorkflowCoordinator coordinator,
        ChatTabDescriptor initialTab,
        bool expandIdleSlots = false)
    {
        InitializeComponent();
        _coordinator = coordinator;
        _chatId = initialTab.ChatId;

        ThemeManager.Instance.RegisterWindow(this, BackdropKind.None);

        Title = $"Oflo Visualizer — [{initialTab.HostBadge}] {initialTab.Title}";
        ChatTitleText.Text = $"[{initialTab.HostBadge}] {initialTab.Title}";
        ChatSubtitleText.Text = string.IsNullOrWhiteSpace(initialTab.WorkspaceRoot)
            ? $"chat:{initialTab.ChatId}"
            : $"{initialTab.WorkspaceRoot} · chat:{initialTab.ChatId}";
        ChatBadgeText.Text = initialTab.IsActive ? "[■ LIVE]" : "[□ IDLE]";

        Body.AttachCoordinator(_coordinator);
        Body.SetExpandIdleSlots(expandIdleSlots);
        Body.SetViewMode(WorkflowViewMode.Split);

        _handler = snap => Dispatcher.BeginInvoke(new Action(() => RenderFromFleet(snap)));
        _coordinator.SnapshotUpdated += _handler;
        RenderFromFleet(_coordinator.Latest);

        Closed += (_, _) => _coordinator.SnapshotUpdated -= _handler;
    }

    private void RenderFromFleet(WorkflowFleetSnapshot fleet)
    {
        if (fleet.ByChatId.TryGetValue(_chatId, out var chatSnap))
        {
            ChatBadgeText.Text = chatSnap.Tab.IsActive ? "[■ LIVE]" : "[□ IDLE]";
            ChatBadgeText.SetResourceReference(System.Windows.Controls.TextBlock.ForegroundProperty,
                chatSnap.Tab.IsActive ? "SignalLocal" : "TextTertiary");
            Body.Render(chatSnap, fleet.EngineAvailable, fleet.EngineError);
        }
    }
}
