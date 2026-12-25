using System;
using System.Collections.Generic;
using System.Windows;
using System.Windows.Controls;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;

namespace LocalAideMonitor.Views;

public partial class WorkflowChatBody : UserControl
{
    private WorkflowViewMode _mode = WorkflowViewMode.Workflow;
    private WorkflowChatSnapshot? _lastSnap;
    private JStackWorkflowCoordinator? _coordinator;

    public WorkflowViewMode ViewMode => _mode;

    public event Action? OpenTrainingScheduleRequested;

    public WorkflowChatBody()
    {
        InitializeComponent();
        SupervisorRail.OpenTrainingScheduleRequested += () => OpenTrainingScheduleRequested?.Invoke();
        WorkflowTree.OpenGraphifyRequested += () => SetViewMode(WorkflowViewMode.Split);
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
        ApplyViewMode();
    }

    public void AttachCoordinator(JStackWorkflowCoordinator coordinator)
    {
        _coordinator = coordinator;
        GraphifyCanvas.AttachCoordinator(coordinator);
    }

    public void SetExpandIdleSlots(bool expand) => WorkflowTree.SetExpandIdleSlots(expand);

    public void UpdateClusterGpus(
        IReadOnlyList<WorkflowClusterGpuCard> nodes,
        string? modeBadge = null,
        string? summaryText = null) => WorkflowTree.UpdateClusterGpus(nodes, modeBadge, summaryText);

    public void SetViewMode(WorkflowViewMode mode)
    {
        _mode = mode;
        ApplyViewMode();
        if (_lastSnap != null && (_mode == WorkflowViewMode.Graphify || _mode == WorkflowViewMode.Split))
        {
            GraphifyCanvas.SetContext(_lastSnap.VerifyFooter.RepoRoot, _lastSnap.TouchedFiles);
        }
    }

    public void Render(WorkflowChatSnapshot snap, bool engineAvailable, string engineError)
    {
        _lastSnap = snap;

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

        if (_mode == WorkflowViewMode.Graphify || _mode == WorkflowViewMode.Split)
        {
            GraphifyCanvas.SetContext(snap.VerifyFooter.RepoRoot, snap.TouchedFiles);
        }
    }

    private void ApplyViewMode()
    {
        switch (_mode)
        {
            case WorkflowViewMode.Workflow:
                WorkflowPane.Visibility = Visibility.Visible;
                GraphifyCanvas.Visibility = Visibility.Collapsed;
                GraphifyCanvas.Margin = new Thickness(0);
                SupervisorRailCol.MinWidth = 206;
                SupervisorRailCol.MaxWidth = 310;
                SupervisorRailCol.Width = new GridLength(21, GridUnitType.Star);
                WorkflowPaneCol.Width = new GridLength(1, GridUnitType.Star);
                GraphPaneCol.Width = new GridLength(0);
                break;

            case WorkflowViewMode.Graphify:
                WorkflowPane.Visibility = Visibility.Collapsed;
                GraphifyCanvas.Visibility = Visibility.Visible;
                GraphifyCanvas.Margin = new Thickness(0);
                WorkflowPaneCol.Width = new GridLength(0);
                GraphPaneCol.Width = new GridLength(1, GridUnitType.Star);
                break;

            case WorkflowViewMode.Split:
                WorkflowPane.Visibility = Visibility.Visible;
                GraphifyCanvas.Visibility = Visibility.Visible;
                GraphifyCanvas.Margin = new Thickness(8, 0, 0, 0);
                SupervisorRailCol.MinWidth = 178;
                SupervisorRailCol.MaxWidth = 240;
                SupervisorRailCol.Width = new GridLength(19, GridUnitType.Star);
                WorkflowPaneCol.Width = new GridLength(58, GridUnitType.Star);
                GraphPaneCol.Width = new GridLength(42, GridUnitType.Star);
                break;
        }

        HighlightModeButton(ModeWorkflowBtn, _mode == WorkflowViewMode.Workflow);
        HighlightModeButton(ModeGraphifyBtn, _mode == WorkflowViewMode.Graphify);
        HighlightModeButton(ModeSplitBtn, _mode == WorkflowViewMode.Split);
    }

    private static void HighlightModeButton(Button btn, bool active)
    {
        btn.SetResourceReference(Button.BackgroundProperty, active ? "TerminalInvertBg" : "SurfaceControl");
        btn.SetResourceReference(Button.ForegroundProperty, active ? "TerminalInvertFg" : "TextPrimary");
        btn.SetResourceReference(Button.BorderBrushProperty, active ? "BorderActive" : "BorderStrong");
    }

    private void ModeBtn_Click(object sender, RoutedEventArgs e)
    {
        if (sender is Button b && b.Tag is string tag && Enum.TryParse<WorkflowViewMode>(tag, out var m))
            SetViewMode(m);
    }
}
