using System;
using System.Collections.Generic;
using System.Windows;
using System.Windows.Controls;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;

namespace LocalAideMonitor.Views;

public partial class WorkflowChatBody : UserControl
{
    private JStackWorkflowCoordinator? _coordinator;

    public event Action? OpenTrainingScheduleRequested;

    public WorkflowChatBody()
    {
        InitializeComponent();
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
    }

    public void AttachCoordinator(JStackWorkflowCoordinator coordinator)
    {
        _coordinator = coordinator;
    }

    public void SetExpandIdleSlots(bool expand) => WorkflowTree.SetExpandIdleSlots(expand);

    public void UpdateClusterGpus(
        IReadOnlyList<WorkflowClusterGpuCard> nodes,
        string? modeBadge = null,
        string? summaryText = null) => WorkflowTree.UpdateClusterGpus(nodes, modeBadge, summaryText);

    public void Render(WorkflowChatSnapshot snap, bool engineAvailable, string engineError)
    {
        if (!engineAvailable && !string.IsNullOrWhiteSpace(engineError))
        {
            EngineWarningBanner.Visibility = Visibility.Visible;
            EngineWarningText.Text = $"[RUST ENGINE UNAVAILABLE] {engineError} — Host PC stats remain live.";
        }
        else
        {
            EngineWarningBanner.Visibility = Visibility.Collapsed;
        }

        SupervisorRail.Render(snap.Supervisor);
        WorkflowTree.Render(snap);
        LogStream.Render(snap.SessionLogs);
        PromptCmdText.Text = snap.PromptBarCommand;
        PromptStatusText.Text = snap.PromptBarStatus ?? "";
    }
}
