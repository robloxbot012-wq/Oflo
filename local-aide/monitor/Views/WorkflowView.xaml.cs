using System;
using System.Linq;
using System.Windows.Controls;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;

namespace LocalAideMonitor.Views;

public partial class WorkflowView : UserControl
{
    private WorkflowFleetSnapshot _fleet = WorkflowFleetSnapshot.Empty;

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

    public void UpdateLiveStats(StatsSnapshot snap) => ChatBody.UpdateLiveStats(snap);

    public void UpdateClusterStatus(
        ClusterStatusSnapshot? status,
        GpuInfo? localFallbackGpu = null,
        string? localMachineName = null,
        int activeSlots = 0,
        int totalSlots = 0,
        System.Collections.Generic.IReadOnlyList<ContributingGpuNodeDto>? contributingNodes = null)
    {
        var cards = WorkflowClusterGpuCard.BuildFromClusterStatus(
            status,
            localFallbackGpu,
            localMachineName,
            activeSlots,
            totalSlots,
            fallbackContributingNodes: contributingNodes);
        string modeBadge = status != null
            ? ClusterTelemetryFormatter.FormatInferencePoolMode(status.InferencePoolMode)
            : "SOLO";
        string summary = status?.MeasuredTokPerSec is double tps && tps > 0
            ? $"{cards.Count} {(cards.Count == 1 ? "GPU" : "GPUs")} · {tps:0.#} tok/s"
            : "";
        ChatBody.UpdateClusterGpus(cards, modeBadge, summary);
    }

    public void RenderFleet(WorkflowFleetSnapshot fleet)
    {
        _fleet = fleet;

        if (_fleet.ByChatId.TryGetValue(ChatTabDescriptor.FleetChatId, out var fleetSnap))
        {
            ChatBody.Render(fleetSnap, _fleet.EngineAvailable, _fleet.EngineError);
            return;
        }

        var first = _fleet.ByChatId.Values.FirstOrDefault();
        if (first != null)
        {
            ChatBody.Render(first, _fleet.EngineAvailable, _fleet.EngineError);
        }
    }
}
