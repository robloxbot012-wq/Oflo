using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Documents;
using System.Windows.Media;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;

namespace LocalAideMonitor.Controls;

public partial class SupervisorRailControl : UserControl
{
    private static readonly string[] RouteModes = { "low", "medium", "aggressive" };

    private OfloConfigStore? _subscribedStore;
    private SupervisorRailState? _lastRenderedState;
    public event Action? OpenTrainingScheduleRequested;

    public SupervisorRailControl()
    {
        InitializeComponent();
        RouteModeSegmented.SetItems("Low", "Med", "Agg");
        RouteModeSegmented.SelectionChanged += OnRouteModeSegmentChanged;
        Loaded += (_, _) =>
        {
            EnsureConfigStoreSubscription();
            UpdateRoutingModePills();
            UpdateTrainWindowStatus();
        };
        Unloaded += (_, _) => DetachConfigStoreSubscription();
        UpdateRoutingModePills();
        UpdateTrainWindowStatus();
    }

    public Point GetAlertAnchorPoint(Visual relativeTo)
    {
        try
        {
            if (!AlertBanner.IsVisible || AlertBanner.ActualWidth <= 0) return new Point(0, 0);
            return AlertBanner.TransformToVisual(relativeTo)
                .Transform(new Point(AlertBanner.ActualWidth, AlertBanner.ActualHeight / 2.0));
        }
        catch
        {
            return new Point(0, 0);
        }
    }

    private void SetTrainWindowBtn_Click(object sender, RoutedEventArgs e)
        => OpenTrainingScheduleRequested?.Invoke();

    private void EnsureConfigStoreSubscription()
    {
        var currentStore = App.Instance?.OfloConfigStore;
        if (ReferenceEquals(_subscribedStore, currentStore)) return;
        DetachConfigStoreSubscription();
        if (currentStore != null)
        {
            _subscribedStore = currentStore;
            _subscribedStore.ConfigChanged += OnOfloConfigChanged;
        }
    }

    private void DetachConfigStoreSubscription()
    {
        if (_subscribedStore != null)
        {
            _subscribedStore.ConfigChanged -= OnOfloConfigChanged;
            _subscribedStore = null;
        }
    }

    private void OnOfloConfigChanged(OfloConfig cfg)
    {
        Dispatcher.BeginInvoke(new Action(() =>
        {
            if (!IsInitialized) return;
            ApplyRoutingModeVisuals(cfg.Routing?.Mode);
            UpdateTrainWindowStatus();
        }));
    }

    private void UpdateRoutingModePills()
    {
        string mode = "medium";
        try
        {
            mode = App.Instance?.OfloConfigStore?.Load().Routing?.Mode ?? "medium";
        }
        catch { }
        ApplyRoutingModeVisuals(mode);
    }

    private void ApplyRoutingModeVisuals(string? rawMode)
    {
        if (!IsInitialized) return;
        string mode = RoutingPolicyConfig.NormalizeMode(rawMode);
        int idx = mode switch
        {
            "low" => 0,
            "aggressive" => 2,
            _ => 1
        };
        RouteModeSegmented.SelectIndex(idx, raiseEvent: false);
    }

    private void OnRouteModeSegmentChanged(int idx)
    {
        if (!IsInitialized || idx < 0 || idx >= RouteModes.Length) return;
        string mode = RoutingPolicyConfig.NormalizeMode(RouteModes[idx]);

        var store = App.Instance?.OfloConfigStore;
        if (store == null) return;

        EnsureConfigStoreSubscription();
        var current = store.Load();
        var curRouting = current.Routing ?? new RoutingPolicyConfig();
        var nextRouting = curRouting with { Mode = mode };
        var (saved, _) = store.SaveConfig(current with { Routing = nextRouting }, projectCompatFiles: true);

        if (OfloConfigStore.ResolveEngineTargetMode(saved) == EngineTargetMode.ClientPaired)
        {
            _ = SyncRoutingToPairedHostAsync(store, saved.Routing);
        }
    }

    private static async Task SyncRoutingToPairedHostAsync(OfloConfigStore store, RoutingPolicyConfig routing)
    {
        OfloControlClient? owned = null;
        try
        {
            var client = App.Instance?.OfloControlClient ?? (owned = new OfloControlClient(store));
            await client.SetRoutingModeAsync(routing, ct: CancellationToken.None).ConfigureAwait(false);
        }
        catch { }
        finally
        {
            owned?.Dispose();
        }
    }

    private static bool AreStatesEquivalent(SupervisorRailState? a, SupervisorRailState b)
    {
        if (a is null) return false;
        if (ReferenceEquals(a, b)) return true;
        if (a.TotalHookBlocks != b.TotalHookBlocks
            || a.LastHookAgeSec != b.LastHookAgeSec
            || !Equals(a.LastHookBlock, b.LastHookBlock)
            || !Equals(a.LocalAideCircuit, b.LocalAideCircuit)
            || a.TrainingLockout != b.TrainingLockout
            || a.QuietHoursLockout != b.QuietHoursLockout
            || a.ServerOnline != b.ServerOnline
            || !string.Equals(a.ServerHost, b.ServerHost, StringComparison.Ordinal)
            || !string.Equals(a.ActiveLoraVersion, b.ActiveLoraVersion, StringComparison.Ordinal)
            || !string.Equals(a.TrainingState, b.TrainingState, StringComparison.Ordinal)
            || !string.Equals(a.RejectionStreak, b.RejectionStreak, StringComparison.Ordinal)
            || !string.Equals(a.GpuSummary, b.GpuSummary, StringComparison.Ordinal)
            || a.RouterQueueDepth != b.RouterQueueDepth
            || a.ToolCacheFiles != b.ToolCacheFiles
            || !Equals(a.ActiveAlert, b.ActiveAlert)
            || a.OffloadedCallsToday != b.OffloadedCallsToday
            || a.SavedTokensToday != b.SavedTokensToday
            || a.AvoidedCloudUsdToday != b.AvoidedCloudUsdToday
            || !string.Equals(a.ActiveModelDisplay, b.ActiveModelDisplay, StringComparison.Ordinal)
            || !string.Equals(a.ActiveSlotsSummary, b.ActiveSlotsSummary, StringComparison.Ordinal)
            || !string.Equals(a.RouterStatusLabel, b.RouterStatusLabel, StringComparison.Ordinal)
            || a.GraphifyAutoEnabled != b.GraphifyAutoEnabled
            || !string.Equals(a.GraphifyStatusLabel, b.GraphifyStatusLabel, StringComparison.Ordinal)
            || !string.Equals(a.GraphifySummary, b.GraphifySummary, StringComparison.Ordinal)
            || !string.Equals(a.ConnectedHarnessesSummary, b.ConnectedHarnessesSummary, StringComparison.Ordinal)
            || !string.Equals(a.MtpSummary, b.MtpSummary, StringComparison.Ordinal))
        {
            return false;
        }
        if (ReferenceEquals(a.BlocksByHook, b.BlocksByHook)) return true;
        if (a.BlocksByHook.Count != b.BlocksByHook.Count) return false;
        foreach (var kv in a.BlocksByHook)
        {
            if (!b.BlocksByHook.TryGetValue(kv.Key, out var val) || val != kv.Value)
                return false;
        }
        return true;
    }

    public void Render(SupervisorRailState state)
    {
        EnsureConfigStoreSubscription();
        if (AreStatesEquivalent(_lastRenderedState, state))
            return;
        _lastRenderedState = state;
        UpdateRoutingModePills();

        // Section 1 — Offload Guard
        int calls = Math.Max(0, state.OffloadedCallsToday);
        OffloadedCallsText.Text = calls == 1 ? "1 Call" : $"{calls.ToString("N0", CultureInfo.InvariantCulture)} Calls";
        OffloadedCallsText.SetResourceReference(TextBlock.ForegroundProperty, calls > 0 ? "TextPrimary" : "TextSecondary");

        decimal avoidedUsd = Math.Max(0m, state.AvoidedCloudUsdToday);
        long savedTok = Math.Max(0L, state.SavedTokensToday);
        AvoidedUsdRun.Text = avoidedUsd > 0m
            ? $"~${avoidedUsd.ToString("F2", CultureInfo.InvariantCulture)}"
            : "$0.00";
        AvoidedUsdRun.SetResourceReference(TextElement.ForegroundProperty, avoidedUsd > 0m ? "SignalLocal" : "TextSecondary");
        SavedTokensRun.Text = $" · {FormatCompactTokens(savedTok)} Tok";
        SavedTokensRun.SetResourceReference(TextElement.ForegroundProperty, "TextSecondary");
        AvoidedSummaryText.ToolTip = $"Today: {AvoidedUsdRun.Text} equivalent cloud API value avoided · {savedTok:N0} tokens offloaded locally";

        string rawHarnesses = string.IsNullOrWhiteSpace(state.ConnectedHarnessesSummary)
            ? "0 Connected · 0 Active"
            : state.ConnectedHarnessesSummary.Trim();
        string compactHarnesses = rawHarnesses
            .Replace(" connected", " Conn", StringComparison.OrdinalIgnoreCase)
            .Replace(" conn", " Conn", StringComparison.OrdinalIgnoreCase)
            .Replace(" active", " Active", StringComparison.OrdinalIgnoreCase);
        HarnessesText.Text = compactHarnesses;
        HarnessesText.ToolTip = rawHarnesses;
        HarnessesText.SetResourceReference(TextBlock.ForegroundProperty,
            !compactHarnesses.StartsWith("0 ", StringComparison.Ordinal) ? "TextPrimary" : "TextSecondary");

        if (state.TotalHookBlocks > 0)
        {
            HookGuardsText.Text = state.LastHookAgeSec >= 0
                ? $"{state.TotalHookBlocks.ToString("N0", CultureInfo.InvariantCulture)} · {FormatAge(state.LastHookAgeSec)}"
                : $"{state.TotalHookBlocks.ToString("N0", CultureInfo.InvariantCulture)} Blocks";
            HookGuardsText.SetResourceReference(TextBlock.ForegroundProperty, "TextPrimary");

            var tipParts = new List<string>();
            if (state.BlocksByHook.Count > 0)
            {
                tipParts.Add(string.Join(", ", state.BlocksByHook
                    .OrderByDescending(kv => kv.Value)
                    .ThenBy(kv => kv.Key, StringComparer.Ordinal)
                    .Take(5)
                    .Select(kv => $"{kv.Key}: {kv.Value:N0}")));
            }
            if (state.LastHookBlock != null)
            {
                string reason = string.IsNullOrWhiteSpace(state.LastHookBlock.Reason)
                    ? state.LastHookBlock.Tool
                    : state.LastHookBlock.Reason;
                if (reason.Length > 72) reason = reason[..69] + "...";
                string age = state.LastHookAgeSec >= 0 ? $" ({FormatAge(state.LastHookAgeSec)})" : "";
                tipParts.Add($"Last: [{state.LastHookBlock.Hook}]{age} {reason}");
            }
            HookGuardsText.ToolTip = tipParts.Count > 0 ? string.Join("\n", tipParts) : $"{state.TotalHookBlocks:N0} hook guardrail redirects";
        }
        else
        {
            HookGuardsText.Text = "0 blocks";
            HookGuardsText.ToolTip = "No hook guardrail blocks recorded in window";
            HookGuardsText.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
        }

        // Section 2 — Engine & Router
        string routerLabel = string.IsNullOrWhiteSpace(state.RouterStatusLabel)
            ? (state.ServerOnline ? "Online" : "Offline")
            : FormatTitleToken(state.RouterStatusLabel);
        RouterLabelRun.Text = routerLabel;
        RouterLabelRun.SetResourceReference(TextElement.ForegroundProperty, routerLabel.ToUpperInvariant() switch
        {
            "ONLINE" => "SignalLocal",
            "UNPAIRED" => "SignalWarning",
            _ => "SignalDanger"
        });
        ApplyCircuitSuffix(CircuitStateRun, state.LocalAideCircuit);
        string hostNote = string.IsNullOrWhiteSpace(state.ServerHost) ? "" : $"Host: {state.ServerHost} · ";
        RouterStatusText.ToolTip = $"{hostNote}Router: {routerLabel} · Circuit: {FormatTitleToken(state.LocalAideCircuit?.State ?? "Unknown")} · Queue: {state.RouterQueueDepth}";

        string modelDisplay = string.IsNullOrWhiteSpace(state.ActiveModelDisplay)
            ? "None"
            : state.ActiveModelDisplay.Trim();
        string mtpBadge = string.IsNullOrWhiteSpace(state.MtpSummary) ? "" : $" · {state.MtpSummary.Trim()}";
        ActiveModelText.Text = string.Equals(modelDisplay, "none", StringComparison.OrdinalIgnoreCase)
            ? "None"
            : $"{modelDisplay}{mtpBadge}";
        ActiveModelText.ToolTip = string.IsNullOrWhiteSpace(mtpBadge)
            ? modelDisplay
            : $"{modelDisplay}\nMulti-Token Prediction: {state.MtpSummary.Trim()}";
        ActiveModelText.SetResourceReference(TextBlock.ForegroundProperty,
            string.Equals(modelDisplay, "none", StringComparison.OrdinalIgnoreCase) ? "TextSecondary" : "TextPrimary");

        string slotsSummary = string.IsNullOrWhiteSpace(state.ActiveSlotsSummary)
            ? "0/0 Idle"
            : state.ActiveSlotsSummary.Trim()
                .Replace(" busy", " Busy", StringComparison.OrdinalIgnoreCase)
                .Replace(" idle", " Idle", StringComparison.OrdinalIgnoreCase);
        ActiveSlotsText.Text = slotsSummary;
        ActiveSlotsText.ToolTip = $"Slots: {slotsSummary} · Router queue: {state.RouterQueueDepth}";
        ActiveSlotsText.SetResourceReference(TextBlock.ForegroundProperty,
            slotsSummary.Contains("busy", StringComparison.OrdinalIgnoreCase) ? "SignalLocal"
            : (slotsSummary.Contains("unpaired", StringComparison.OrdinalIgnoreCase) || slotsSummary.Contains("lock", StringComparison.OrdinalIgnoreCase)
                ? "SignalWarning"
                : "TextSecondary"));

        GpuPulseText.Text = string.IsNullOrWhiteSpace(state.GpuSummary) ? "GPU Unavailable" : state.GpuSummary.Trim();
        GpuPulseText.ToolTip = GpuPulseText.Text;

        // Section 3 — Graphify
        GraphifySectionHeader.Text = state.GraphifyAutoEnabled ? "Graphify (Default)" : "Graphify (Manual)";
        string gfStatus = string.IsNullOrWhiteSpace(state.GraphifyStatusLabel)
            ? "Standby"
            : FormatTitleToken(state.GraphifyStatusLabel);
        GraphifyStatusText.Text = gfStatus;
        GraphifyStatusText.SetResourceReference(TextBlock.ForegroundProperty, gfStatus.ToUpperInvariant() switch
        {
            "INDEXED" => "SignalLocal",
            "BUILDING" => "SignalCloud",
            "READY" => "TextPrimary",
            _ => "TextSecondary"
        });

        string gfSummary = string.IsNullOrWhiteSpace(state.GraphifySummary)
            ? "Auto-Index Ready"
            : state.GraphifySummary.Trim()
                .Replace(" nodes", " Nodes", StringComparison.OrdinalIgnoreCase)
                .Replace(" edges", " Edges", StringComparison.OrdinalIgnoreCase);
        GraphifySummaryText.Text = gfSummary;
        GraphifySummaryText.ToolTip = $"Graphify AST ({gfStatus}): {gfSummary}";
        GraphifySummaryText.SetResourceReference(TextBlock.ForegroundProperty,
            gfStatus.ToUpperInvariant() is "INDEXED" or "BUILDING" ? "TextPrimary" : "TextSecondary");

        // Section 4 — Training Schedule
        UpdateTrainWindowStatus();

        string trainStateRaw = string.IsNullOrWhiteSpace(state.TrainingState) ? "idle" : state.TrainingState.Trim().ToLowerInvariant();
        string trainStateDisplay = FormatTitleToken(trainStateRaw);
        string adapter = string.IsNullOrWhiteSpace(state.ActiveLoraVersion) ? "Base" : state.ActiveLoraVersion.Trim();
        TrainStateRun.Text = trainStateDisplay;
        TrainStateRun.SetResourceReference(TextElement.ForegroundProperty, trainStateRaw switch
        {
            "running" or "evaluating" => "SignalCloud",
            "paused_rejections" or "failed" => "SignalDanger",
            _ => "TextSecondary"
        });
        TrainAdapterRun.Text = $" · {adapter}";
        TrainAdapterRun.SetResourceReference(TextElement.ForegroundProperty,
            string.Equals(adapter, "base", StringComparison.OrdinalIgnoreCase) ? "TextSecondary" : "TextPrimary");
        TrainStateText.ToolTip = $"Training: {trainStateDisplay} · Active adapter: {adapter} · Rejects: {state.RejectionStreak}";

        // Alert Banner
        var effectiveAlert = state.ActiveAlert;
        if (effectiveAlert != null)
        {
            AlertTitleText.Text = $"◆ {effectiveAlert.Label}";
            AlertDetailText.Text = effectiveAlert.Detail;
            AlertDetailText.Visibility = string.IsNullOrWhiteSpace(effectiveAlert.Detail)
                ? Visibility.Collapsed
                : Visibility.Visible;

            bool isDanger = string.Equals(effectiveAlert.Severity, "danger", StringComparison.OrdinalIgnoreCase);
            AlertBanner.SetResourceReference(Border.BackgroundProperty, isDanger ? "TintDangerBg" : "TintWarningBg");
            AlertBanner.SetResourceReference(Border.BorderBrushProperty, isDanger ? "SignalDanger" : "SignalWarning");
            AlertTitleText.SetResourceReference(TextBlock.ForegroundProperty, isDanger ? "SignalDanger" : "SignalWarning");
            AlertDetailText.SetResourceReference(TextBlock.ForegroundProperty, "TextPrimary");
        }
        else if (string.Equals(routerLabel, "UNPAIRED", StringComparison.OrdinalIgnoreCase))
        {
            AlertTitleText.Text = "◇ client unpaired — open Connect";
            AlertDetailText.Text = "";
            AlertDetailText.Visibility = Visibility.Collapsed;
            AlertBanner.SetResourceReference(Border.BackgroundProperty, "TintWarningBg");
            AlertBanner.SetResourceReference(Border.BorderBrushProperty, "SignalWarning");
            AlertTitleText.SetResourceReference(TextBlock.ForegroundProperty, "SignalWarning");
        }
        else if (!state.ServerOnline && string.Equals(routerLabel, "OFFLINE", StringComparison.OrdinalIgnoreCase))
        {
            AlertTitleText.Text = "◇ engine offline — local standby";
            AlertDetailText.Text = "";
            AlertDetailText.Visibility = Visibility.Collapsed;
            AlertBanner.SetResourceReference(Border.BackgroundProperty, "SurfaceControl");
            AlertBanner.SetResourceReference(Border.BorderBrushProperty, "BorderHairline");
            AlertTitleText.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
        }
        else
        {
            AlertBanner.Visibility = Visibility.Collapsed;
            AlertTitleText.Text = "";
            AlertDetailText.Text = "";
            AlertDetailText.Visibility = Visibility.Collapsed;
        }
    }

    private void UpdateTrainWindowStatus()
    {
        TrainingScheduleStatus? schedule = null;
        try
        {
            schedule = App.Instance?.TrainingOrchestrator?.GetScheduleStatus();
        }
        catch
        {
            schedule = null;
        }

        if (schedule != null && schedule.Enabled)
        {
            string compact = (schedule.WindowLabel ?? "").Replace(" - ", "–").Trim();
            TrainWindowText.Text = string.IsNullOrWhiteSpace(compact) ? "ON" : compact;
            TrainWindowText.ToolTip = string.IsNullOrWhiteSpace(schedule.NextStartLabel)
                ? $"Training window: {TrainWindowText.Text}"
                : schedule.NextStartLabel;
            TrainWindowText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
        }
        else
        {
            TrainWindowText.Text = "OFF";
            TrainWindowText.ToolTip = "Scheduled training window disabled · click Set to configure";
            TrainWindowText.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
        }
    }

    private static void ApplyCircuitSuffix(Run run, CircuitBreakerDto? cb)
    {
        string st = (cb?.State ?? "").Trim().ToLowerInvariant();
        if (string.IsNullOrEmpty(st) || st == "unknown")
        {
            run.Text = "";
            return;
        }

        run.Text = st == "open" && cb!.RemainingSec > 0
            ? $" · Open ({cb.RemainingSec}s)"
            : (st == "half_open" ? " · Half-Open" : $" · {FormatTitleToken(st)}");
        run.SetResourceReference(TextElement.ForegroundProperty, st switch
        {
            "open" => "SignalDanger",
            "half_open" => "SignalWarning",
            _ => "TextSecondary"
        });
    }

    private static string FormatTitleToken(string? raw)
    {
        string s = (raw ?? "").Trim().Replace('_', ' ');
        if (string.IsNullOrEmpty(s)) return "";
        return string.Join(" ", s.Split(' ', StringSplitOptions.RemoveEmptyEntries)
            .Select(w => w.Length == 1 ? w.ToUpperInvariant() : char.ToUpperInvariant(w[0]) + w[1..].ToLowerInvariant()));
    }

    private static string FormatCompactTokens(long tokens)
    {
        if (tokens >= 1_000_000)
            return (tokens / 1_000_000.0).ToString("0.#", CultureInfo.InvariantCulture) + "M";
        if (tokens >= 10_000)
            return (tokens / 1_000.0).ToString("0", CultureInfo.InvariantCulture) + "k";
        if (tokens >= 1_000)
            return (tokens / 1_000.0).ToString("0.#", CultureInfo.InvariantCulture) + "k";
        return tokens.ToString("N0", CultureInfo.InvariantCulture);
    }

    private static string FormatAge(long sec)
    {
        if (sec < 60) return $"{sec}s ago";
        if (sec < 3600) return $"{sec / 60}m ago";
        return $"{sec / 3600}h ago";
    }
}
