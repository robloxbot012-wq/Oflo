using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Net.Http;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Controls;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Views.Settings;

namespace LocalAideMonitor.Views;

public partial class WorkflowView : UserControl
{
    private WorkflowFleetSnapshot _fleet = WorkflowFleetSnapshot.Empty;
    private double _lastLiveTps;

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

    public void ConfigurePromptServices(OfloConfigStore? configStore, HttpClient? httpOverride = null)
        => ChatBody.ConfigurePromptServices(configStore, httpOverride);

    public ClusterPromptEndpoint ResolveClusterPromptEndpoint()
        => ChatBody.ResolveClusterPromptEndpoint();

    public Task<ClusterModelProbeResult?> RefreshClusterModelsAsync(CancellationToken ct = default)
        => ChatBody.RefreshClusterModelsAsync(ct);

    public Task<ClusterPromptStreamResult> ExecuteClusterPromptAsync(
        string prompt,
        string? modelOverride = null,
        int maxTokens = 512,
        Action<string>? onToken = null,
        CancellationToken ct = default)
        => ChatBody.ExecuteClusterPromptAsync(prompt, modelOverride, maxTokens, onToken, ct);

    public void CancelActivePrompt() => ChatBody.CancelActivePrompt();

    public void RefreshPromptNow() => ChatBody.RefreshPromptNow();

    public void SetExpandIdleSlots(bool expand) => ChatBody.SetExpandIdleSlots(expand);

    public void UpdateLiveStats(StatsSnapshot snap)
    {
        _lastLiveTps = snap?.CurrentTps ?? 0.0;
        ChatBody.UpdateLiveStats(snap ?? new StatsSnapshot());
    }

    public static string ResolveClusterModeBadge(
        ClusterStatusSnapshot? status,
        IReadOnlyList<WorkflowClusterGpuCard>? cards,
        IReadOnlyList<ContributingGpuNodeDto>? contributingNodes = null,
        OfloConfig? cfg = null)
    {
        if (status != null)
            return ClusterTelemetryFormatter.FormatInferencePoolMode(status.InferencePoolMode);

        int multiGpuCount = Math.Max(cards?.Count ?? 0, contributingNodes?.Count ?? 0);
        if (multiGpuCount > 1)
            return "CLUSTER";

        if (cfg?.Role == OfloRole.Cluster)
            return OfloConfigStore.IsClusterServer(cfg) ? "CLUSTER SERVER" : "CLUSTER";

        return "SOLO";
    }

    public void UpdateClusterStatus(
        ClusterStatusSnapshot? status,
        GpuInfo? localFallbackGpu = null,
        string? localMachineName = null,
        int activeSlots = 0,
        int totalSlots = 0,
        IReadOnlyList<ContributingGpuNodeDto>? contributingNodes = null)
    {
        var cards = WorkflowClusterGpuCard.BuildFromClusterStatus(
            status,
            localFallbackGpu,
            localMachineName,
            activeSlots,
            totalSlots,
            fallbackContributingNodes: contributingNodes);
        var cfg = App.Instance?.OfloConfigStore?.Load();
        string modeBadge = ResolveClusterModeBadge(status, cards, contributingNodes, cfg);
        double effectiveTps = status?.MeasuredTokPerSec is double mt && mt > 0.05
            ? mt
            : (_lastLiveTps > 0.05 ? _lastLiveTps : 0.0);
        string summary = effectiveTps > 0.05
            ? string.Create(CultureInfo.InvariantCulture, $"{cards.Count} {(cards.Count == 1 ? "GPU" : "GPUs")} · {effectiveTps:0.#} tok/s")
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
