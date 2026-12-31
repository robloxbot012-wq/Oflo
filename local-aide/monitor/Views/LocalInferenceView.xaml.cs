using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.Linq;
using System.Net.Http;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Documents;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Shapes;
using LocalAideMonitor.Controls;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Theming;
using LocalAideMonitor.Views.Settings;

namespace LocalAideMonitor.Views;

public partial class LocalInferenceView : UserControl
{
    private static readonly HttpClient SharedPromptHttp = ClusterPromptStreamingClient.CreateStreamingHttpClient();

    private StatsSnapshot _lastSnap = new();
    private string _lastActiveTasksFingerprint = "";
    private string _lastRecentJobsFingerprint = "";
    private readonly List<(string Ts, TextBox AgoBox)> _recentJobAgeBoxes = new();
    private string _lastWorkerCardsFingerprint = "";
    private ClusterGpuLayoutMode? _lastChartsLayoutMode;

    private OfloConfigStore? _promptConfigStore;
    private OfloConfigStore? _subscribedConfigStore;
    private HttpClient? _promptHttpOverride;
    private ClusterPromptEndpoint _promptEndpoint = ClusterPromptRouter.ResolveEndpoint(null);
    private CancellationTokenSource? _promptActiveCts;
    private CancellationTokenSource? _promptProbeCts;
    private long _promptRequestSeq;
    private long _promptProbeSeq;
    private string _promptPrefixHash = Guid.NewGuid().ToString("N")[..16];
    private readonly List<Dictionary<string, string>> _promptHistory = new();
    private string _promptHistoryModel = "";
    private string _selectedPromptModel = "";
    private string _lastPromptAutoModel = "";
    private string _lastPromptRefreshFingerprint = "";
    private DateTime _lastPromptProbeUtc = DateTime.MinValue;
    private bool _suppressModelPickerSync;

    public event Action<string, int>? StopJobRequested;
    public event Action? StopAllJobsRequested;

    public LocalInferenceView()
    {
        InitializeComponent();
        Loaded += (_, _) =>
        {
            ThemeManager.Instance.ThemeChanged += OnThemeChanged;
            AttachPromptConfigStore();
            RefreshPromptEndpointFromConfig(triggerProbe: true);
        };
        Unloaded += (_, _) =>
        {
            ThemeManager.Instance.ThemeChanged -= OnThemeChanged;
            DetachPromptConfigStore();
            CancelActivePrompt();
        };
        IsVisibleChanged += (_, _) =>
        {
            if (IsVisible)
            {
                DrawCharts(_lastSnap, includeGpuCharts: true);
                RefreshPromptEndpointFromConfig(triggerProbe: (DateTime.UtcNow - _lastPromptProbeUtc).TotalSeconds >= 15.0);
            }
        };
    }

    public void ConfigurePromptServices(OfloConfigStore? configStore, HttpClient? httpOverride = null)
    {
        DetachPromptConfigStore();
        _promptConfigStore = configStore;
        _promptHttpOverride = httpOverride;
        AttachPromptConfigStore();
        RefreshPromptEndpointFromConfig(triggerProbe: true);
    }

    public ClusterPromptEndpoint ResolveClusterPromptEndpoint()
    {
        var store = _promptConfigStore ?? App.Instance?.OfloConfigStore;
        return ClusterPromptRouter.ResolveLiveEndpoint(store);
    }

    public void CancelActivePrompt()
    {
        Interlocked.Increment(ref _promptRequestSeq);
        try { _promptActiveCts?.Cancel(); } catch { }
        try { _promptProbeCts?.Cancel(); } catch { }
    }

    public static string ResolveDisplayedActiveModel(StatsSnapshot s, OfloConfig? cfg = null)
    {
        string? loaded = s?.LoadedModels?.FirstOrDefault(m => !string.IsNullOrWhiteSpace(m?.Name))?.Name?.Trim();
        if (!string.IsNullOrWhiteSpace(loaded))
            return loaded;

        string? recentModel = s?.RecentJobs?.FirstOrDefault(j => !string.IsNullOrWhiteSpace(j?.Model))?.Model?.Trim();
        if (!string.IsNullOrWhiteSpace(recentModel)
            && !recentModel.Equals("auto", StringComparison.OrdinalIgnoreCase)
            && !recentModel.Equals("default", StringComparison.OrdinalIgnoreCase))
        {
            return recentModel;
        }

        string? cfgModel = cfg?.ActiveModel?.Tag?.Trim();
        if (!string.IsNullOrWhiteSpace(cfgModel))
            return cfgModel;

        string? trainBase = s?.TrainingStatus?.BaseModelTag?.Trim();
        if (!string.IsNullOrWhiteSpace(trainBase))
            return trainBase;

        return "No model in VRAM";
    }

    private void AttachPromptConfigStore()
    {
        var store = _promptConfigStore ?? App.Instance?.OfloConfigStore;
        if (ReferenceEquals(_subscribedConfigStore, store)) return;
        DetachPromptConfigStore();
        if (store != null)
        {
            _subscribedConfigStore = store;
            _subscribedConfigStore.ConfigChanged += OnPromptConfigChanged;
        }
    }

    private void DetachPromptConfigStore()
    {
        if (_subscribedConfigStore != null)
        {
            _subscribedConfigStore.ConfigChanged -= OnPromptConfigChanged;
            _subscribedConfigStore = null;
        }
    }

    private void OnPromptConfigChanged(OfloConfig cfg)
    {
        _ = Dispatcher.BeginInvoke(new Action(() => RefreshPromptEndpointFromConfig(triggerProbe: true)));
    }

    private void OnThemeChanged(AppAppearance _)
    {
        _lastActiveTasksFingerprint = "";
        _lastRecentJobsFingerprint = "";
        _lastWorkerCardsFingerprint = "";
        Render(_lastSnap);
    }

    public void Render(StatsSnapshot s)
    {
        _lastSnap = s;

        SetText(KpiTps, $"{s.CurrentTps:0.0}");
        double lastJobTps = s.RecentJobs.FirstOrDefault(r => r.TokensPerSec > 0.1)?.TokensPerSec ?? 0;
        SetText(KpiTpsSub, $"Last {lastJobTps:0.0} • Avg {s.AvgTps:0.0} • Peak {s.PeakTps:0.0}");
        var activeCfg = (_promptConfigStore ?? App.Instance?.OfloConfigStore)?.Load();
        SetText(KpiSlots, $"{s.ActiveSlots} / {s.MaxSlots}");
        SetText(KpiModelSub, ResolveDisplayedActiveModel(s, activeCfg));
        SetText(KpiSaved, Formatters.FormatCount(s.TotalTokensSaved));
        SetText(KpiSavedSub, $"Today: {Formatters.FormatCount(s.TodayTokensSaved)} • {s.TotalCalls} calls");

        double vramPct = (s.Gpu.Available && s.Gpu.VramTotalMb > 0) ? (s.Gpu.VramUsedMb * 100.0 / s.Gpu.VramTotalMb) : 0;
        var contribNodes = s.ContributingNodes ?? new List<ContributingGpuNodeDto>();
        if (KpiGpuTitle != null)
        {
            KpiGpuTitle.Text = contribNodes.Count > 1
                ? "Cluster GPU Pool"
                : (contribNodes.Count == 1
                   && string.Equals(contribNodes[0].Role, "server", StringComparison.OrdinalIgnoreCase)
                   && !contribNodes[0].IsLocalMachine
                    ? "Server GPU"
                    : "Host GPU");
        }
        SetText(KpiGpu, s.Gpu.Available ? $"{s.Gpu.UtilizationPct}%" : "—");
        SetText(KpiTemp, (s.Gpu.Available && s.Gpu.TempC > 0.1) ? $"{s.Gpu.TempC:0.0}°C" : "");
        string gpuStateTag = (s.Gpu.Available && s.Gpu.UtilizationPct == 0 && vramPct >= 40) ? " (VRAM idle)" : "";
        string contribSummary = FormatContributingNodesSummary(contribNodes, s.Gpu);
        if (s.Gpu.Available)
        {
            string nodeCountTag = contribNodes.Count > 1 ? $" • {contribNodes.Count} GPUs" : "";
            SetText(KpiGpuSub, $"VRAM {s.Gpu.VramUsedMb / 1024.0:0.0}/{s.Gpu.VramTotalMb / 1024.0:0.0}GB ({vramPct:0}%){nodeCountTag}{gpuStateTag}");
            KpiGpuSub.ToolTip = string.IsNullOrWhiteSpace(contribSummary) ? null : contribSummary;
        }
        else if (!string.IsNullOrWhiteSpace(s.Gpu.Name) && !string.Equals(s.Gpu.Name, "Unavailable", StringComparison.OrdinalIgnoreCase))
        {
            SetText(KpiGpuSub, s.Gpu.Name);
            KpiGpuSub.ToolTip = s.Gpu.Name;
        }
        else
        {
            SetText(KpiGpuSub, $"Cache hit: {s.CacheHitRatePct:0.0}%");
            KpiGpuSub.ToolTip = null;
        }

        TpsChartLabel.Text = $"Now {s.CurrentTps:0.0} • Peak {s.PeakTps:0.0} tok/s";
        var (_, gpuLayoutMode) = ClusterGpuCharts.UpdateSnapshot(s);
        ApplyChartsLayoutMode(gpuLayoutMode);

        RenderClusterTelemetryStrip(s);
        DrawCharts(s, includeGpuCharts: false);
        RenderActiveTasks(s);
        RenderModeBreakdown(s.ModeBreakdown);
        RenderRecentJobs(s.RecentJobs);

        string promptFp = $"{s.ServerHost}|{s.ServerOnline}|{s.RouterStatus?.Engine}|{s.LoadedModels.FirstOrDefault()?.Name}";
        if (!string.Equals(promptFp, _lastPromptRefreshFingerprint, StringComparison.Ordinal))
        {
            _lastPromptRefreshFingerprint = promptFp;
            bool shouldProbe = IsVisible && (DateTime.UtcNow - _lastPromptProbeUtc).TotalSeconds >= 12.0;
            RefreshPromptEndpointFromConfig(triggerProbe: shouldProbe);
        }
    }

    private void ApplyChartsLayoutMode(ClusterGpuLayoutMode mode)
    {
        if (_lastChartsLayoutMode == mode) return;
        _lastChartsLayoutMode = mode;
        switch (mode)
        {
            case ClusterGpuLayoutMode.ExpandedSideScroll:
                TpsChartCol.Width = new GridLength(1.05, GridUnitType.Star);
                GpuChartCol.Width = new GridLength(1.25, GridUnitType.Star);
                ChartsRow.Height = GridLength.Auto;
                ChartsRow.MinHeight = 360;
                if (GpuChartRow != null) GpuChartRow.MinHeight = 230;
                break;
            case ClusterGpuLayoutMode.Grid2To4:
                TpsChartCol.Width = new GridLength(1.20, GridUnitType.Star);
                GpuChartCol.Width = new GridLength(1.10, GridUnitType.Star);
                ChartsRow.Height = GridLength.Auto;
                ChartsRow.MinHeight = 340;
                if (GpuChartRow != null) GpuChartRow.MinHeight = 205;
                break;
            default:
                TpsChartCol.Width = new GridLength(1.45, GridUnitType.Star);
                GpuChartCol.Width = new GridLength(1.0, GridUnitType.Star);
                ChartsRow.Height = GridLength.Auto;
                ChartsRow.MinHeight = 310;
                if (GpuChartRow != null) GpuChartRow.MinHeight = 160;
                break;
        }
    }

    public static string FormatClusterTelemetrySummary(NetcodeTelemetryDto t)
    {
        return string.Create(
            CultureInfo.InvariantCulture,
            $"Live {t.LiveTps:0.0} / Pred {t.PredictedTps:0.0} tok/s • α {t.EmaAcceptanceAlpha * 100:0}% • Saguaro {t.PrespecHitRate * 100:0}% • k*={t.CurrentK} • {t.Rollbacks} rollbacks • {t.ActiveBackboneNodes} Backbone / {t.ActiveHelperNodes} Helpers");
    }

    public static string FormatContributingNodesSummary(
        IReadOnlyList<ContributingGpuNodeDto>? nodes,
        GpuInfo? gpu = null)
    {
        if (nodes != null && nodes.Count > 0)
        {
            var active = nodes.Where(n => n != null && n.Online).ToList();
            if (active.Count == 0)
                active = nodes.Where(n => n != null).ToList();

            var parts = new List<string>(active.Count);
            long totalVramMb = 0;
            foreach (var n in active)
            {
                string roleTag = (n.Role ?? "server").Trim().ToLowerInvariant() switch
                {
                    "host" => "[HOST]",
                    "node" => "[NODE]",
                    _ => "[SERVER]"
                };
                string label = !string.IsNullOrWhiteSpace(n.GpuName)
                    ? n.GpuName.Trim()
                    : (!string.IsNullOrWhiteSpace(n.MachineName) ? n.MachineName.Trim() : "GPU");
                string vram = n.VramTotalMb > 0
                    ? string.Create(CultureInfo.InvariantCulture, $" {n.VramTotalMb / 1024.0:0.#}GB")
                    : "";
                parts.Add($"{roleTag} {label}{vram}");
                totalVramMb += Math.Max(0L, n.VramTotalMb);
            }

            string joined = string.Join(" + ", parts);
            if (active.Count > 1 && totalVramMb > 0)
            {
                return string.Create(
                    CultureInfo.InvariantCulture,
                    $"{joined} ({totalVramMb / 1024.0:0.0} GB pooled)");
            }
            return joined;
        }

        if (gpu != null && !gpu.Available && !string.IsNullOrWhiteSpace(gpu.Name)
            && !string.Equals(gpu.Name, "Unavailable", StringComparison.OrdinalIgnoreCase))
        {
            return gpu.Name.Trim();
        }

        return "";
    }

    public static string FormatInferenceWorkerCardLine(ContributingGpuNodeDto node)
    {
        string roleTag = string.IsNullOrWhiteSpace(node.AssignedInferenceRole)
            ? node.Role.ToUpperInvariant()
            : ClusterTelemetryFormatter.FormatInferenceRoleBadge(node.AssignedInferenceRole);
        string phaseTag = ClusterTelemetryFormatter.FormatWorkerPhase(node.WorkerPhase);
        string linkTag = ClusterTelemetryFormatter.FormatLinkClassBadge(node.LinkClass, node.EstimatedBandwidthMbps);
        string vram = node.VramTotalMb > 0
            ? string.Create(CultureInfo.InvariantCulture, $"{node.VramUsedMb / 1024.0:0.0}/{node.VramTotalMb / 1024.0:0.0}G")
            : "0G";
        string tps = node.ThroughputMetric > 0.05
            ? string.Create(CultureInfo.InvariantCulture, $" · {node.ThroughputMetric:0.0} tok/s")
            : "";
        string linkPart = string.IsNullOrEmpty(linkTag) ? "" : $" · {linkTag}";
        return $"{node.MachineName} [{roleTag}] · {phaseTag}{linkPart} · GPU {node.UtilPct}% · VRAM {vram}{tps}";
    }

    private static string FormatCleanRolePill(ContributingGpuNodeDto node)
    {
        if (!string.IsNullOrWhiteSpace(node.AssignedInferenceRole))
        {
            string raw = ClusterTelemetryFormatter.FormatInferenceRoleBadge(node.AssignedInferenceRole);
            if (!string.IsNullOrWhiteSpace(raw))
            {
                return raw.ToUpperInvariant() switch
                {
                    "MAIN" => "Main",
                    "BACKBONE" => "Backbone",
                    "DRAFT" => "Draft",
                    "HELPER" => "Helper",
                    "SOLO" => "Solo",
                    _ => raw.Length > 1 ? char.ToUpperInvariant(raw[0]) + raw[1..].ToLowerInvariant() : raw
                };
            }
        }

        return (node.Role ?? "server").Trim().ToLowerInvariant() switch
        {
            "host" => "Host",
            "node" => "Node",
            _ => "Server"
        };
    }

    private static string FormatCleanPhaseLabel(string? workerPhase)
    {
        if (string.IsNullOrWhiteSpace(workerPhase)) return "";
        string raw = ClusterTelemetryFormatter.FormatWorkerPhase(workerPhase);
        if (string.IsNullOrWhiteSpace(raw) || raw.Equals("STANDBY", StringComparison.OrdinalIgnoreCase)) return "Standby";
        if (raw.Equals("IDLE", StringComparison.OrdinalIgnoreCase)) return "Idle";
        if (raw.Equals("ACTIVE", StringComparison.OrdinalIgnoreCase) || raw.Equals("INFERRING", StringComparison.OrdinalIgnoreCase)) return "Active";
        if (raw.Equals("TRAINING", StringComparison.OrdinalIgnoreCase)) return "Training";
        if (raw.Equals("ERROR", StringComparison.OrdinalIgnoreCase)) return "Error";
        return raw.Length > 1 ? char.ToUpperInvariant(raw[0]) + raw[1..].ToLowerInvariant() : raw;
    }

    private static string FormatCleanLinkLabel(ContributingGpuNodeDto node)
    {
        string raw = ClusterTelemetryFormatter.FormatLinkClassBadge(node.LinkClass, node.EstimatedBandwidthMbps);
        if (string.IsNullOrWhiteSpace(raw)) return "";
        return raw
            .Replace("ETH", "Eth", StringComparison.OrdinalIgnoreCase)
            .Replace("WI-FI", "Wi-Fi", StringComparison.OrdinalIgnoreCase)
            .Replace("WIFI", "Wi-Fi", StringComparison.OrdinalIgnoreCase)
            .Replace("DIRECT", "Direct", StringComparison.OrdinalIgnoreCase);
    }

    private static string CompactGpuDisplayName(string? gpuName)
    {
        if (string.IsNullOrWhiteSpace(gpuName)) return "GPU";
        return gpuName.Trim()
            .Replace("NVIDIA GeForce ", "", StringComparison.OrdinalIgnoreCase)
            .Replace("AMD Radeon ", "Radeon ", StringComparison.OrdinalIgnoreCase);
    }

    private void RenderInferenceWorkerCardsAndErrors(IReadOnlyList<ContributingGpuNodeDto> contribNodes, NetcodeTelemetryDto? cluster)
    {
        if (ClusterInferenceWorkerCards != null)
        {
            if (contribNodes.Count > 0)
            {
                string fp = string.Join("|", contribNodes.Select(n =>
                    $"{n.MachineName}:{n.Role}:{n.GpuName}:{n.UtilPct}:{n.VramUsedMb}:{n.VramTotalMb}:{n.Online}:{n.IsLocalMachine}:{n.WorkerPhase}:{n.AssignedInferenceRole}:{n.LinkClass}:{n.ThroughputMetric:0.0}:{n.WorkerError}"));
                if (fp != _lastWorkerCardsFingerprint)
                {
                    _lastWorkerCardsFingerprint = fp;
                    ClusterInferenceWorkerCards.Children.Clear();
                    ClusterInferenceWorkerCards.Columns = Math.Clamp(contribNodes.Count, 1, 4);
                    ClusterInferenceWorkerCards.Visibility = Visibility.Visible;

                    var uiFont = TryFindResource("UiFontFamily") as FontFamily ?? FontFamily;
                    foreach (var n in contribNodes)
                    {
                        bool rawErr = !string.IsNullOrWhiteSpace(n.WorkerError)
                            || string.Equals(n.WorkerPhase, "error", StringComparison.OrdinalIgnoreCase);
                        bool isErr = rawErr
                            && !ClusterTelemetryFormatter.IsTrainingDomainError(n.WorkerErrorDomain, n.WorkerError);
                        double vramPct = n.VramTotalMb > 0 ? Math.Clamp(n.VramUsedMb * 100.0 / n.VramTotalMb, 0, 100) : 0;
                        bool vramTight = !isErr && vramPct >= 90.0;

                        var card = new Border
                        {
                            BorderThickness = new Thickness(1),
                            CornerRadius = new CornerRadius(12),
                            Padding = new Thickness(14, 11, 14, 11),
                            Margin = new Thickness(5, 0, 5, 6),
                            SnapsToDevicePixels = true,
                            ToolTip = (!isErr || string.IsNullOrWhiteSpace(n.WorkerError))
                                ? FormatInferenceWorkerCardLine(n)
                                : $"{FormatInferenceWorkerCardLine(n)}\nError: {n.WorkerError}"
                        };
                        card.SetResourceReference(Border.BackgroundProperty, isErr ? "TintDangerBg" : "SurfaceWindow");
                        card.SetResourceReference(Border.BorderBrushProperty, isErr ? "SignalDanger" : "GlassCardBorder");

                        var root = new StackPanel();

                        // Row 1: Status dot + Machine Name | Clean Borderless Role Chip
                        var row1 = new Grid();
                        row1.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
                        row1.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

                        var nameGroup = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
                        var statusDot = new Ellipse
                        {
                            Width = 6,
                            Height = 6,
                            VerticalAlignment = VerticalAlignment.Center,
                            Margin = new Thickness(0, 1, 7, 0)
                        };
                        statusDot.SetResourceReference(Shape.FillProperty, isErr ? "SignalDanger" : (n.Online ? "SignalLocal" : "TextTertiary"));
                        nameGroup.Children.Add(statusDot);

                        string machineLabel = string.IsNullOrWhiteSpace(n.MachineName) ? "GPU Node" : n.MachineName.Trim();
                        var nameText = new TextBlock
                        {
                            Text = machineLabel,
                            FontFamily = uiFont,
                            FontSize = 13,
                            FontWeight = FontWeights.SemiBold,
                            TextTrimming = TextTrimming.CharacterEllipsis,
                            VerticalAlignment = VerticalAlignment.Center
                        };
                        nameText.SetResourceReference(TextBlock.ForegroundProperty, isErr ? "SignalDanger" : "TextPrimary");
                        nameGroup.Children.Add(nameText);
                        Grid.SetColumn(nameGroup, 0);
                        row1.Children.Add(nameGroup);

                        var roleChip = new Border
                        {
                            CornerRadius = new CornerRadius(6),
                            Padding = new Thickness(7, 2, 7, 2),
                            Margin = new Thickness(8, 0, 0, 0),
                            VerticalAlignment = VerticalAlignment.Center
                        };
                        roleChip.SetResourceReference(Border.BackgroundProperty, n.IsLocalMachine && !isErr ? "TintLocalBg" : "SurfaceControl");
                        var roleText = new TextBlock
                        {
                            Text = FormatCleanRolePill(n),
                            FontFamily = uiFont,
                            FontSize = 10.5,
                            FontWeight = FontWeights.SemiBold
                        };
                        roleText.SetResourceReference(TextBlock.ForegroundProperty, isErr ? "SignalDanger" : (n.IsLocalMachine ? "SignalLocal" : "TextSecondary"));
                        roleChip.Child = roleText;
                        Grid.SetColumn(roleChip, 1);
                        row1.Children.Add(roleChip);
                        root.Children.Add(row1);

                        // Row 2: GPU Name | Phase · Link
                        var row2 = new Grid { Margin = new Thickness(0, 4, 0, 10) };
                        row2.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
                        row2.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

                        var gpuText = new TextBlock
                        {
                            Text = CompactGpuDisplayName(n.GpuName),
                            FontFamily = uiFont,
                            FontSize = 11.5,
                            FontWeight = FontWeights.Normal,
                            TextTrimming = TextTrimming.CharacterEllipsis,
                            VerticalAlignment = VerticalAlignment.Center
                        };
                        gpuText.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
                        Grid.SetColumn(gpuText, 0);
                        row2.Children.Add(gpuText);

                        var metaParts = new List<string>(2);
                        string phaseLbl = FormatCleanPhaseLabel(n.WorkerPhase);
                        if (!string.IsNullOrEmpty(phaseLbl)) metaParts.Add(phaseLbl);
                        string linkLbl = FormatCleanLinkLabel(n);
                        if (!string.IsNullOrEmpty(linkLbl)) metaParts.Add(linkLbl);
                        if (metaParts.Count > 0)
                        {
                            var metaText = new TextBlock
                            {
                                Text = string.Join(" · ", metaParts),
                                FontFamily = uiFont,
                                FontSize = 10.5,
                                FontWeight = FontWeights.Medium,
                                VerticalAlignment = VerticalAlignment.Center,
                                Margin = new Thickness(8, 0, 0, 0)
                            };
                            metaText.SetResourceReference(TextBlock.ForegroundProperty, isErr ? "SignalDanger" : "TextTertiary");
                            Grid.SetColumn(metaText, 1);
                            row2.Children.Add(metaText);
                        }
                        root.Children.Add(row2);

                        // Row 3: Sleek Rounded 5px VRAM Progress Bar (Grid-proportioned, zero jagged WPF ProgressBar)
                        var barTrack = new Border
                        {
                            Height = 5,
                            CornerRadius = new CornerRadius(2.5),
                            ClipToBounds = true
                        };
                        barTrack.SetResourceReference(Border.BackgroundProperty, "SurfaceControl");
                        var barGrid = new Grid();
                        double fillPct = Math.Clamp(vramPct, 0.0, 100.0);
                        barGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(Math.Max(fillPct, 0.0001), GridUnitType.Star) });
                        barGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(Math.Max(100.0 - fillPct, 0.0001), GridUnitType.Star) });
                        if (fillPct > 0.2)
                        {
                            var barFill = new Border { CornerRadius = new CornerRadius(2.5) };
                            barFill.SetResourceReference(Border.BackgroundProperty, isErr ? "SignalDanger" : (vramTight ? "SignalWarning" : "SignalLocal"));
                            Grid.SetColumn(barFill, 0);
                            barGrid.Children.Add(barFill);
                        }
                        barTrack.Child = barGrid;
                        root.Children.Add(barTrack);

                        // Row 4: Orthographic Telemetry Footer (GPU % + tok/s left | VRAM GB right)
                        var row4 = new Grid { Margin = new Thickness(0, 8, 0, 0) };
                        row4.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
                        row4.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

                        var utilPanel = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
                        var utilText = new TextBlock
                        {
                            Text = $"GPU {n.UtilPct}%",
                            FontFamily = uiFont,
                            FontSize = 11.5,
                            FontWeight = FontWeights.SemiBold,
                            VerticalAlignment = VerticalAlignment.Center
                        };
                        Typography.SetNumeralAlignment(utilText, FontNumeralAlignment.Tabular);
                        utilText.SetResourceReference(TextBlock.ForegroundProperty, isErr ? "SignalDanger" : "TextPrimary");
                        utilPanel.Children.Add(utilText);

                        if (n.ThroughputMetric > 0.05)
                        {
                            var tpsText = new TextBlock
                            {
                                Text = string.Create(CultureInfo.InvariantCulture, $" · {n.ThroughputMetric:0.0} tok/s"),
                                FontFamily = uiFont,
                                FontSize = 11.5,
                                FontWeight = FontWeights.Medium,
                                VerticalAlignment = VerticalAlignment.Center
                            };
                            Typography.SetNumeralAlignment(tpsText, FontNumeralAlignment.Tabular);
                            tpsText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
                            utilPanel.Children.Add(tpsText);
                        }
                        Grid.SetColumn(utilPanel, 0);
                        row4.Children.Add(utilPanel);

                        string vramLabel = n.VramTotalMb > 0
                            ? string.Create(CultureInfo.InvariantCulture, $"{n.VramUsedMb / 1024.0:0.0} / {n.VramTotalMb / 1024.0:0.0} GB")
                            : "—";
                        var vramText = new TextBlock
                        {
                            Text = vramLabel,
                            FontFamily = uiFont,
                            FontSize = 11.5,
                            FontWeight = FontWeights.Medium,
                            VerticalAlignment = VerticalAlignment.Center,
                            Margin = new Thickness(8, 0, 0, 0)
                        };
                        Typography.SetNumeralAlignment(vramText, FontNumeralAlignment.Tabular);
                        vramText.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
                        Grid.SetColumn(vramText, 1);
                        row4.Children.Add(vramText);
                        root.Children.Add(row4);

                        card.Child = root;
                        ClusterInferenceWorkerCards.Children.Add(card);
                    }
                }
                else
                {
                    ClusterInferenceWorkerCards.Visibility = Visibility.Visible;
                }
            }
            else
            {
                _lastWorkerCardsFingerprint = "";
                ClusterInferenceWorkerCards.Children.Clear();
                ClusterInferenceWorkerCards.Visibility = Visibility.Collapsed;
            }
        }

        if (ClusterInferenceErrorBanner != null && ClusterInferenceErrorText != null)
        {
            string errBanner = ClusterTelemetryFormatter.FormatWorkerErrorBanner(
                contribNodes,
                !string.IsNullOrWhiteSpace(cluster?.DegradedReason) ? new[] { cluster!.DegradedReason! } : null,
                excludeDomain: "training");

            if (string.IsNullOrEmpty(errBanner))
            {
                var connHealth = App.Instance?.StatsPoller?.LatestConnectionHealth;
                if (connHealth != null)
                {
                    if (connHealth.State == ClusterConnectionState.AuthRejected)
                        errBanner = "[OFLO_ERR_AUTH_INVALID] Pairing token rejected by Main Server — re-pair in Settings → Network & Cluster.";
                    else if (connHealth.State == ClusterConnectionState.Degraded && !connHealth.RouterReachable)
                        errBanner = $"[OFLO_ERR_ENGINE_UNAVAILABLE] Control reachable ({connHealth.ActiveServerIp}), but inference port :{connHealth.ActiveRouterPort} is unreachable — check firewall or trigger Self-Heal.";
                    else if (connHealth.State == ClusterConnectionState.Disconnected && !string.IsNullOrWhiteSpace(connHealth.ActiveServerIp))
                        errBanner = $"[OFLO_ERR_RPC_DISCONNECTED] Main Server {connHealth.ActiveServerIp} unreachable — check LAN/Ethernet link.";
                }
            }

            if (!string.IsNullOrEmpty(errBanner))
            {
                SetText(ClusterInferenceErrorText, errBanner.StartsWith("[OFLO_ERR_", StringComparison.Ordinal) ? errBanner : $"Cluster Worker Error: {errBanner}");
                ClusterInferenceErrorBanner.Visibility = Visibility.Visible;
            }
            else
            {
                SetText(ClusterInferenceErrorText, "");
                ClusterInferenceErrorBanner.Visibility = Visibility.Collapsed;
            }
        }
    }

    private void RenderClusterTelemetryStrip(StatsSnapshot s)
    {
        if (ClusterTelemetryStrip == null) return;
        var cluster = s.Cluster;
        var contribNodes = s.ContributingNodes ?? new List<ContributingGpuNodeDto>();
        bool meshActive = cluster != null && cluster.Active;
        bool hasContrib = contribNodes.Count > 0;
        bool hasNodeErrors = !string.IsNullOrEmpty(
            ClusterTelemetryFormatter.FormatWorkerErrorBanner(contribNodes, excludeDomain: "training"));
        bool isClusterWaiting = !s.Gpu.Available
            && (s.Source ?? "").StartsWith("cluster-", StringComparison.OrdinalIgnoreCase);

        if (!meshActive && !hasContrib && !isClusterWaiting && !hasNodeErrors)
        {
            ClusterTelemetryStrip.Visibility = Visibility.Collapsed;
            return;
        }

        ClusterTelemetryStrip.Visibility = Visibility.Visible;
        RenderInferenceWorkerCardsAndErrors(contribNodes, cluster);
        if (meshActive && cluster != null)
        {
            bool degraded = !string.IsNullOrWhiteSpace(cluster.DegradedReason)
                && !ClusterTelemetryFormatter.IsTrainingDomainError(null, cluster.DegradedReason);
            ClusterStatusDot.SetResourceReference(Shape.FillProperty, degraded ? "SignalDanger" : "SignalLocal");
            ClusterMeshHeadlineText.Text = "LAN Cluster Mesh";
            ClusterMeshSubtitleText.Text = degraded
                ? $"Epoch {cluster.ClusterEpoch} · Degraded"
                : $"Epoch {cluster.ClusterEpoch} · {cluster.Phase}";
            ClusterVerifyBadgeText.Text = string.IsNullOrWhiteSpace(cluster.VerifyBackend) ? "oflo-verifyd" : cluster.VerifyBackend;
            ClusterVerifyBadgeText.SetResourceReference(TextBlock.ForegroundProperty, degraded ? "SignalDanger" : "SignalLocal");
            SetText(ClusterMeshMetricsText, FormatClusterTelemetrySummary(cluster));
            ClusterMeshMetricsText.Visibility = Visibility.Visible;

            if (degraded)
            {
                ClusterMeshDegradedText.Text = cluster.DegradedReason!;
                ClusterMeshDegradedText.Visibility = Visibility.Visible;
            }
            else
            {
                ClusterMeshDegradedText.Text = "";
                ClusterMeshDegradedText.Visibility = Visibility.Collapsed;
            }
            return;
        }

        if (hasContrib)
        {
            var onlineNodes = contribNodes.Where(n => n.Online).ToList();
            bool poolOnline = s.ServerOnline && onlineNodes.Count > 0;
            bool anyErr = hasNodeErrors;
            if (!poolOnline)
            {
                ClusterStatusDot.SetResourceReference(Shape.FillProperty, anyErr ? "SignalDanger" : "SignalWarning");
                ClusterMeshHeadlineText.Text = contribNodes.Count > 1
                    ? "Cluster Contributing GPU Pool"
                    : "Cluster GPU Pool";
                ClusterMeshSubtitleText.Text = !s.ServerOnline
                    ? "Server Offline"
                    : "0 GPUs Online";
                ClusterVerifyBadgeText.Text = "Offline";
                ClusterVerifyBadgeText.SetResourceReference(TextBlock.ForegroundProperty, anyErr ? "SignalDanger" : "SignalWarning");
                SetText(ClusterMeshMetricsText, "");
                ClusterMeshMetricsText.Visibility = Visibility.Collapsed;
                ClusterMeshDegradedText.Text = "";
                ClusterMeshDegradedText.Visibility = Visibility.Collapsed;
                return;
            }

            ClusterStatusDot.SetResourceReference(Shape.FillProperty, anyErr ? "SignalDanger" : "SignalLocal");
            ClusterMeshHeadlineText.Text = onlineNodes.Count > 1
                ? "Cluster Contributing GPU Pool"
                : (onlineNodes[0].IsLocalMachine
                    ? "Cluster GPU Pool"
                    : "Cluster Server GPU");
            ClusterMeshSubtitleText.Text = onlineNodes.Count > 1
                ? $"{onlineNodes.Count} GPUs Pooled"
                : (onlineNodes[0].IsLocalMachine ? "1 Active GPU" : "Server + Nodes Only");
            long sumVramMb = onlineNodes.Sum(n => Math.Max(0L, n.VramTotalMb));
            ClusterVerifyBadgeText.Text = sumVramMb > 0
                ? string.Create(CultureInfo.InvariantCulture, $"{sumVramMb / 1024.0:0.0} GB VRAM")
                : $"{onlineNodes.Count} GPU";
            ClusterVerifyBadgeText.SetResourceReference(TextBlock.ForegroundProperty, anyErr ? "SignalDanger" : "SignalLocal");
            SetText(ClusterMeshMetricsText, "");
            ClusterMeshMetricsText.Visibility = Visibility.Collapsed;
            ClusterMeshDegradedText.Text = "";
            ClusterMeshDegradedText.Visibility = Visibility.Collapsed;
            return;
        }

        // Unpaired / offline Cluster Host waiting for Main Server PC (zero local PC GPU leak)
        ClusterStatusDot.SetResourceReference(Shape.FillProperty, "SignalWarning");
        ClusterMeshHeadlineText.Text = "Cluster Host";
        ClusterMeshSubtitleText.Text = "Waiting for Main Server";
        ClusterVerifyBadgeText.Text = "Offline";
        ClusterVerifyBadgeText.SetResourceReference(TextBlock.ForegroundProperty, "SignalWarning");
        string offlineMsg = FormatContributingNodesSummary(contribNodes, s.Gpu);
        SetText(ClusterMeshMetricsText, offlineMsg);
        ClusterMeshMetricsText.Visibility = string.IsNullOrWhiteSpace(offlineMsg) ? Visibility.Collapsed : Visibility.Visible;
        ClusterMeshDegradedText.Text = "";
        ClusterMeshDegradedText.Visibility = Visibility.Collapsed;
    }

    public void DrawCharts(StatsSnapshot s, bool includeGpuCharts = true)
    {
        if (Visibility != Visibility.Visible || !IsVisible) return;

        double tpsMax = Math.Max(20, (s.TpsHistory.Count > 0 ? s.TpsHistory.Max() : 0) * 1.18);
        var green = LocalChartRenderer.GetBrushColor(this, "SignalLocal", Color.FromRgb(52, 208, 88));
        var blue = LocalChartRenderer.GetBrushColor(this, "AccentPrimary", Color.FromRgb(71, 163, 255));

        LocalChartRenderer.DrawHighFidelityChart(this, TpsCanvas, s.TpsHistory, null, tpsMax, green, blue, "t/s");
        if (includeGpuCharts)
            ClusterGpuCharts.RedrawCharts();
    }

    private void Charts_SizeChanged(object sender, SizeChangedEventArgs e) => DrawCharts(_lastSnap, includeGpuCharts: false);

    private void StopAllTasks_Click(object sender, RoutedEventArgs e)
    {
        StopAllTasksBtn.IsEnabled = false;
        StopAllJobsRequested?.Invoke();
    }

    private void RenderActiveTasks(StatsSnapshot s)
    {
        var jobs = s.ActiveJobs ?? new List<ActiveJob>();
        var ts = s.TrainingStatus;
        var trainState = (ts?.State ?? "idle").Trim().ToLowerInvariant();
        bool isTraining = s.ServerOnline
            && (s.PidAlive || s.ActiveLocked || (ts?.ClusterTrainingActive == true && (trainState == "running" || trainState == "evaluating")));

        int taskCount = jobs.Count + (isTraining ? 1 : 0);
        StopAllTasksBtn.Visibility = jobs.Count > 0 ? Visibility.Visible : Visibility.Collapsed;
        StopAllTasksBtn.IsEnabled = jobs.Count > 0;
        if (taskCount > 0)
        {
            CurrentTasksBadge.Text = isTraining && jobs.Count == 0 ? "Training active" : $"{taskCount} running";
            CurrentTasksBadge.SetResourceReference(TextBlock.ForegroundProperty, isTraining ? "AccentPrimary" : "SignalLocal");
        }
        else
        {
            CurrentTasksBadge.Text = "Idle";
            CurrentTasksBadge.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
        }

        string activeFp = $"{trainState}|{ts?.Stage}|{ts?.ElapsedSec}|{s.MaxSlots}|{(isTraining ? s.Gpu.UtilizationPct : 0)}|" +
            string.Join(";", jobs.Select(j => $"{j.JobId}:{j.LiveTps:0.0}:{j.ElapsedSec}:{j.Summary}"));
        if (activeFp == _lastActiveTasksFingerprint && ActiveTasksPanel.Children.Count > 0) return;
        _lastActiveTasksFingerprint = activeFp;

        ActiveTasksPanel.Children.Clear();
        var textSecondary = (Brush)FindResource("TextSecondary");
        var textPrimary = (Brush)FindResource("TextPrimary");
        var accentBlue = (Brush)FindResource("AccentPrimary");
        var accentGreen = (Brush)FindResource("SignalLocal");

        if (taskCount == 0)
        {
            ActiveTasksPanel.Children.Add(LocalChartRenderer.CreateSelectableBox(
                this, $"All {Math.Max(1, s.MaxSlots)} local worker slots are idle.", textSecondary, 12, margin: new Thickness(0, 6, 0, 0)));
            return;
        }

        if (isTraining && ts != null)
        {
            int elapsed = ts.ElapsedSec;
            if (elapsed <= 0 && DateTimeOffset.TryParse(ts.StartedUtc, out var dto))
                elapsed = Math.Max(0, (int)(DateTimeOffset.UtcNow - dto).TotalSeconds);
            string stageText = LocalTrainingView.FormatTrainingStage(ts.Stage ?? "", trainState);

            var tCard = new Border
            {
                Background = (Brush)FindResource("TintBlueBg"),
                BorderBrush = accentBlue,
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(10),
                Padding = new Thickness(12, 8, 12, 8),
                Margin = new Thickness(0, 0, 0, 6)
            };
            var tTop = new DockPanel();
            var tRight = LocalChartRenderer.CreateSelectableBox(
                this, $"GPU {s.Gpu.UtilizationPct}% • {Formatters.FormatDuration(elapsed)}", accentBlue, 11,
                fontFamily: new FontFamily("Cascadia Mono, Consolas"), hAlign: HorizontalAlignment.Right, margin: new Thickness(10, 0, 0, 0));
            DockPanel.SetDock(tRight, Dock.Right);
            tTop.Children.Add(tRight);
            tTop.Children.Add(LocalChartRenderer.CreateSelectableBox(
                this, $"TRAINING • Local Model — {stageText}", accentBlue, 12, fontWeight: FontWeights.SemiBold));
            tCard.Child = tTop;
            ActiveTasksPanel.Children.Add(tCard);
        }

        foreach (var j in jobs)
        {
            var card = new Border
            {
                Background = (Brush)FindResource("SurfaceCardElevated"),
                BorderBrush = (Brush)FindResource("BorderHairline"),
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(10),
                Padding = new Thickness(12, 8, 12, 8),
                Margin = new Thickness(0, 0, 0, 6)
            };
            var top = new DockPanel();
            string capturedJobId = j.JobId ?? "";
            int capturedSlot = j.Slot;
            var stopBtn = new Button
            {
                Content = "STOP",
                Padding = new Thickness(7, 1, 7, 1),
                MinHeight = 20,
                FontSize = 10,
                FontWeight = FontWeights.Bold,
                Margin = new Thickness(8, 0, 0, 0),
                VerticalAlignment = VerticalAlignment.Center,
                ToolTip = $"Stop local job on Slot {j.Slot}"
            };
            stopBtn.SetResourceReference(Button.StyleProperty, "AppleSecondaryButton");
            stopBtn.SetResourceReference(Button.BorderBrushProperty, "SignalDanger");
            stopBtn.SetResourceReference(Button.ForegroundProperty, "SignalDanger");
            stopBtn.Click += (_, _) =>
            {
                stopBtn.IsEnabled = false;
                stopBtn.Content = "...";
                StopJobRequested?.Invoke(capturedJobId, capturedSlot);
            };
            DockPanel.SetDock(stopBtn, Dock.Right);
            top.Children.Add(stopBtn);

            var right = LocalChartRenderer.CreateSelectableBox(
                this, j.LiveTps > 0.1 ? $"{j.LiveTps:0.0} t/s • {j.ElapsedSec}s" : $"prefill • {j.ElapsedSec}s",
                j.LiveTps > 0.1 ? accentGreen : accentBlue, 11,
                fontFamily: new FontFamily("Cascadia Mono, Consolas"), hAlign: HorizontalAlignment.Right, margin: new Thickness(10, 0, 0, 0));
            DockPanel.SetDock(right, Dock.Right);
            top.Children.Add(right);

            bool isLocalAgent = string.Equals(j.Mode, "local-agent", StringComparison.OrdinalIgnoreCase);
            string labelText = isLocalAgent
                ? $"Slot {j.Slot} • LOCAL AGENT • {j.Summary}"
                : $"Slot {j.Slot} • {j.Mode.ToUpperInvariant()} • {j.SourceHost} — {j.Summary}";
            top.Children.Add(LocalChartRenderer.CreateSelectableBox(
                this, labelText, isLocalAgent ? accentGreen : textPrimary, 12, tooltip: labelText));
            card.Child = top;
            ActiveTasksPanel.Children.Add(card);
        }
    }

    private void RenderModeBreakdown(List<ModeStat> modes)
    {
        ModeBreakdownPanel.Children.Clear();
        var textSecondary = (Brush)FindResource("TextSecondary");
        var textPrimary = (Brush)FindResource("TextPrimary");

        if (modes.Count == 0)
        {
            ModeBreakdownPanel.Children.Add(new TextBlock { Text = "No tool usage recorded yet.", Foreground = textSecondary, FontSize = 12 });
            return;
        }
        int maxCount = Math.Max(1, modes.Max(m => m.Count));
        foreach (var m in modes)
        {
            var block = new StackPanel { Margin = new Thickness(0, 0, 0, 9) };
            var header = new DockPanel();
            header.Children.Add(new TextBlock { Text = m.Mode, FontSize = 12, FontWeight = FontWeights.Medium, Foreground = textPrimary });
            var right = new TextBlock
            {
                Text = $"{m.Count} ({Formatters.FormatCount(m.TokensSaved)} tok)",
                FontFamily = new FontFamily("Cascadia Mono, Consolas"),
                FontSize = 11,
                Foreground = textSecondary,
                HorizontalAlignment = HorizontalAlignment.Right
            };
            DockPanel.SetDock(right, Dock.Right);
            header.Children.Add(right);
            block.Children.Add(header);

            var barBg = new Border { Background = (Brush)FindResource("SurfaceControl"), Height = 6, CornerRadius = new CornerRadius(3), Margin = new Thickness(0, 4, 0, 0) };
            var barFill = new Border
            {
                Background = (Brush)FindResource("AccentPrimary"),
                Height = 6,
                CornerRadius = new CornerRadius(3),
                HorizontalAlignment = HorizontalAlignment.Left,
                Width = Math.Max(8, 220.0 * m.Count / maxCount)
            };
            barBg.Child = barFill;
            block.Children.Add(barBg);
            ModeBreakdownPanel.Children.Add(block);
        }
    }

    private void RenderRecentJobs(List<TelemetryEvent> jobs)
    {
        var top25 = jobs.Take(25).ToList();
        var nowUtc = DateTimeOffset.UtcNow;
        var ages = top25.Select(ev => Formatters.FormatTimeAgo(ev.Ts, nowUtc)).ToList();
        string structFp = string.Join(";", top25.Select(ev => $"{ev.JobId}:{ev.Ts}:{ev.Status}:{ev.Caller}:{ev.Summary}:{ev.TokensPerSec:0.0}"));
        if (structFp == _lastRecentJobsFingerprint && RecentJobsPanel.Children.Count > 0 && _recentJobAgeBoxes.Count == top25.Count)
        {
            for (int i = 0; i < _recentJobAgeBoxes.Count; i++)
                SetText(_recentJobAgeBoxes[i].AgoBox, ages[i]);
            return;
        }
        _lastRecentJobsFingerprint = structFp;
        _recentJobAgeBoxes.Clear();

        RecentJobsPanel.Children.Clear();
        var textSecondary = (Brush)FindResource("TextSecondary");
        var textPrimary = (Brush)FindResource("TextPrimary");

        if (top25.Count == 0)
        {
            RecentJobsPanel.Children.Add(LocalChartRenderer.CreateSelectableBox(this, "No completed jobs yet.", textSecondary, 12));
            return;
        }

        var mono = new FontFamily("Cascadia Mono, Consolas");
        var redBrush = (Brush)FindResource("SignalDanger");
        var redBadgeBg = (Brush)FindResource("TintDangerBg");
        var warnBg = (Brush)FindResource("TintWarningBg");
        var blueBg = (Brush)FindResource("TintBlueBg");
        var cardAlt = (Brush)FindResource("SurfaceControl");
        var accentBrush = (Brush)FindResource("AccentPrimary");
        var cursorBrush = (Brush)FindResource("SignalCursor");
        var warnBrush = (Brush)FindResource("SignalWarning");

        for (int i = 0; i < top25.Count; i++)
        {
            var ev = top25[i];
            bool failed = IsFailedJobStatus(ev.Status);
            string ageText = ages[i];
            string exactLocal = DateTimeOffset.TryParse(ev.Ts, CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind, out var dto)
                ? dto.ToLocalTime().ToString("yyyy-MM-dd HH:mm:ss")
                : ev.Ts;

            var (callerLabel, callerBg, callerFg) = ResolveCallerBadge(ev.Caller, blueBg, accentBrush, warnBg, warnBrush, cardAlt, cursorBrush, textSecondary);

            var row = new Grid { Margin = new Thickness(0, 0, 0, 6) };
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(66) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(68) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(88) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(68) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(62) });

            var badge = new Border
            {
                Background = failed ? redBadgeBg : (ev.CacheHit ? warnBg : cardAlt),
                CornerRadius = new CornerRadius(9),
                Padding = new Thickness(7, 2, 7, 2),
                HorizontalAlignment = HorizontalAlignment.Left
            };
            badge.Child = new TextBlock
            {
                Text = failed ? "failed" : (ev.CacheHit ? "cache" : ev.Mode),
                FontFamily = mono,
                FontSize = 10.5,
                Foreground = failed ? redBrush : (ev.CacheHit ? warnBrush : accentBrush)
            };
            Grid.SetColumn(badge, 0);

            var callerBadge = new Border
            {
                Background = callerBg,
                CornerRadius = new CornerRadius(9),
                Padding = new Thickness(7, 2, 7, 2),
                Margin = new Thickness(4, 0, 0, 0),
                HorizontalAlignment = HorizontalAlignment.Left,
                ToolTip = $"Requested by: {callerLabel}"
            };
            callerBadge.Child = new TextBlock
            {
                Text = callerLabel,
                FontFamily = mono,
                FontSize = 10.0,
                FontWeight = FontWeights.SemiBold,
                Foreground = callerFg
            };
            Grid.SetColumn(callerBadge, 1);

            string rawSum = string.IsNullOrWhiteSpace(ev.Summary) ? $"{ev.Mode} ({ev.SourceHost})" : ev.Summary;
            string sumText = failed && !rawSum.StartsWith("[FAILED]", StringComparison.OrdinalIgnoreCase) ? $"[FAILED] {rawSum}" : rawSum;
            string tipText = failed
                ? $"Caller: {callerLabel}\nStatus: {ev.Status}\n{sumText}"
                : $"Caller: {callerLabel}\n{sumText}";
            var sum = LocalChartRenderer.CreateSelectableBox(this, sumText, failed ? redBrush : textPrimary, 12, margin: new Thickness(6, 0, 8, 0), tooltip: tipText);
            Grid.SetColumn(sum, 2);

            long savedTok = Math.Max(0, ev.PromptTokens + ev.CompletionTokens);
            string savedText = savedTok > 0 ? $"+{Formatters.FormatCount(savedTok)} saved" : "0 saved";
            var toks = LocalChartRenderer.CreateSelectableBox(this, savedText, failed ? redBrush : (savedTok > 0 ? (Brush)FindResource("SignalGitHub") : textSecondary), 11, fontFamily: mono, hAlign: HorizontalAlignment.Right);
            Grid.SetColumn(toks, 3);

            var spd = LocalChartRenderer.CreateSelectableBox(this, ev.TokensPerSec > 0.1 ? $"{ev.TokensPerSec:0.0} t/s" : $"{ev.DurationMs}ms", failed ? redBrush : (ev.TokensPerSec > 0.1 ? (Brush)FindResource("SignalLocal") : textSecondary), 11, fontFamily: mono, hAlign: HorizontalAlignment.Right);
            Grid.SetColumn(spd, 4);

            var ago = LocalChartRenderer.CreateSelectableBox(this, ageText, failed ? redBrush : textSecondary, 11, fontFamily: mono, hAlign: HorizontalAlignment.Right, tooltip: exactLocal);
            Grid.SetColumn(ago, 5);
            _recentJobAgeBoxes.Add((ev.Ts, ago));

            row.Children.Add(badge);
            row.Children.Add(callerBadge);
            row.Children.Add(sum);
            row.Children.Add(toks);
            row.Children.Add(spd);
            row.Children.Add(ago);
            RecentJobsPanel.Children.Add(row);
        }
    }

    private static (string Label, Brush Bg, Brush Fg) ResolveCallerBadge(
        string? caller,
        Brush blueBg, Brush accentBrush,
        Brush warnBg, Brush warnBrush,
        Brush cardAlt, Brush cursorBrush, Brush textSecondary)
    {
        var c = (caller ?? "").Trim().ToLowerInvariant();
        if (c == "gemini" || c == "antigravity" || c == "agy" || c.Contains("gemini") || c.Contains("antigravity"))
            return ("Gemini", blueBg, accentBrush);
        if (c == "grok" || c == "grok-build" || c == "grok_build" || c.Contains("grok") || c.Contains("xai"))
            return ("Grok", warnBg, warnBrush);
        if (c == "cursor" || c.Contains("cursor"))
        {
            Brush cyanBg = cursorBrush is SolidColorBrush scb
                ? new SolidColorBrush(Color.FromArgb(38, scb.Color.R, scb.Color.G, scb.Color.B))
                : cardAlt;
            return ("Cursor", cyanBg, cursorBrush);
        }
        if (c.Contains("claude"))
            return ("Claude", warnBg, warnBrush);
        if (c.Contains("codex"))
            return ("Codex", blueBg, accentBrush);
        if (c.Contains("vscode") || c.Contains("code"))
            return ("VS Code", blueBg, accentBrush);
        if (c.Contains("windsurf"))
            return ("Windsurf", cardAlt, cursorBrush);
        if (c.Contains("cline") || c.Contains("roo") || c.Contains("kilo") || c.Contains("opencode") || c.Contains("continue") || c.Contains("aider") || c.Contains("zed"))
            return (ModelNormalizer.HarnessDisplayName(c), cardAlt, accentBrush);
        return ("CLI", cardAlt, textSecondary);
    }

    private static bool IsFailedJobStatus(string? status)
    {
        if (string.IsNullOrWhiteSpace(status)) return false;
        var s = status.Trim().ToLowerInvariant();
        return s != "done" && s != "ok" && s != "success" && s != "completed";
    }

    private static void SetText(TextBox tb, string value)
    {
        if (!string.Equals(tb.Text, value, StringComparison.Ordinal)) tb.Text = value;
    }

    // ── Interactive Cluster Prompt Execution (Shared Dual-Protocol Client) ─────

    private HttpClient ResolvePromptHttp() => _promptHttpOverride ?? SharedPromptHttp;

    private void RefreshPromptEndpointFromConfig(bool triggerProbe)
    {
        if (!IsInitialized) return;
        var store = _promptConfigStore ?? App.Instance?.OfloConfigStore;
        var cfg = store?.Load();
        _promptEndpoint = ClusterPromptRouter.ResolveLiveEndpoint(store);

        if (LocalPromptSendBtn != null)
            LocalPromptSendBtn.IsEnabled = _promptActiveCts == null && _promptEndpoint.CanSendPrompts;

        if (_promptEndpoint.BlockDiagnostic != null)
        {
            if (LocalPromptEndpointText != null)
                LocalPromptEndpointText.Text = $"{_promptEndpoint.RoleLabel} · {_promptEndpoint.BlockDiagnostic.Summary}";
            if (LocalPromptMetricsText != null)
                LocalPromptMetricsText.Text = _promptEndpoint.IsUnpaired ? "Unpaired" : "Blocked";
            ShowPromptDiagnostic(_promptEndpoint.BlockDiagnostic, showSelfHeal: false);
            return;
        }

        string cfgModel = ResolveDisplayedActiveModel(_lastSnap, cfg);
        if (!string.IsNullOrWhiteSpace(cfgModel) && !cfgModel.Equals("No model in VRAM", StringComparison.OrdinalIgnoreCase))
            EnsureModelPresentInPicker(cfgModel);

        if (triggerProbe)
            _ = RefreshPromptCatalogAsync();
        else if (LocalPromptEndpointText != null && string.IsNullOrWhiteSpace(LocalPromptEndpointText.Text))
            LocalPromptEndpointText.Text = $"{_promptEndpoint.RoleLabel} · {_promptEndpoint.PrimaryInferenceUrl}";
    }

    private void EnsureModelPresentInPicker(string modelTag)
    {
        if (LocalModelPickerCombo == null || string.IsNullOrWhiteSpace(modelTag)) return;
        _suppressModelPickerSync = true;
        try
        {
            bool found = false;
            for (int i = 0; i < LocalModelPickerCombo.Items.Count; i++)
            {
                if (string.Equals(LocalModelPickerCombo.Items[i]?.ToString(), modelTag, StringComparison.OrdinalIgnoreCase))
                {
                    found = true;
                    if (string.IsNullOrWhiteSpace(_selectedPromptModel)
                        || string.Equals(_selectedPromptModel, _lastPromptAutoModel, StringComparison.OrdinalIgnoreCase))
                    {
                        LocalModelPickerCombo.SelectedIndex = i;
                        _selectedPromptModel = modelTag;
                        _lastPromptAutoModel = modelTag;
                    }
                    break;
                }
            }
            if (!found)
            {
                LocalModelPickerCombo.Items.Insert(0, modelTag);
                if (string.IsNullOrWhiteSpace(_selectedPromptModel)
                    || string.Equals(_selectedPromptModel, _lastPromptAutoModel, StringComparison.OrdinalIgnoreCase))
                {
                    LocalModelPickerCombo.SelectedIndex = 0;
                    _selectedPromptModel = modelTag;
                    _lastPromptAutoModel = modelTag;
                }
            }
        }
        finally
        {
            _suppressModelPickerSync = false;
        }
    }

    private void PopulateLocalPromptPicker(IReadOnlyList<string> models, string activeModel)
    {
        if (LocalModelPickerCombo == null) return;
        _suppressModelPickerSync = true;
        try
        {
            LocalModelPickerCombo.Items.Clear();
            foreach (var m in models)
                LocalModelPickerCombo.Items.Add(m);

            string target = !string.IsNullOrWhiteSpace(_selectedPromptModel)
                && !string.Equals(_selectedPromptModel, _lastPromptAutoModel, StringComparison.OrdinalIgnoreCase)
                ? _selectedPromptModel
                : (!string.IsNullOrWhiteSpace(activeModel) ? activeModel : (models.Count > 0 ? models[0] : ""));

            if (!string.IsNullOrWhiteSpace(target))
            {
                int idx = -1;
                for (int i = 0; i < LocalModelPickerCombo.Items.Count; i++)
                {
                    if (string.Equals(LocalModelPickerCombo.Items[i]?.ToString(), target, StringComparison.OrdinalIgnoreCase))
                    {
                        idx = i;
                        break;
                    }
                }
                if (idx >= 0)
                {
                    LocalModelPickerCombo.SelectedIndex = idx;
                }
                else
                {
                    LocalModelPickerCombo.Items.Insert(0, target);
                    LocalModelPickerCombo.SelectedIndex = 0;
                }
                _selectedPromptModel = target;
                _lastPromptAutoModel = activeModel;
            }
        }
        finally
        {
            _suppressModelPickerSync = false;
        }
    }

    private void ShowPromptDiagnostic(OfloPromptDiagnostic diag, bool showSelfHeal)
    {
        if (LocalPromptDiagBanner != null && LocalPromptDiagText != null)
        {
            SetText(LocalPromptDiagText, diag.FormatSingleLine());
            LocalPromptDiagBanner.Visibility = Visibility.Visible;
        }
        if (LocalPromptSelfHealBtn != null)
            LocalPromptSelfHealBtn.Visibility = showSelfHeal ? Visibility.Visible : Visibility.Collapsed;
    }

    private void HidePromptDiagnostic()
    {
        if (LocalPromptDiagBanner != null)
            LocalPromptDiagBanner.Visibility = Visibility.Collapsed;
        if (LocalPromptSelfHealBtn != null)
            LocalPromptSelfHealBtn.Visibility = Visibility.Collapsed;
    }

    public async Task<ClusterModelProbeResult?> RefreshPromptCatalogAsync(CancellationToken ct = default)
    {
        _lastPromptProbeUtc = DateTime.UtcNow;
        var store = _promptConfigStore ?? App.Instance?.OfloConfigStore;
        var cfg = store?.Load();
        _promptEndpoint = ClusterPromptRouter.ResolveLiveEndpoint(store);
        if (!_promptEndpoint.CanSendPrompts) return null;

        long seq = Interlocked.Increment(ref _promptProbeSeq);
        try { _promptProbeCts?.Cancel(); } catch { }
        try { _promptProbeCts?.Dispose(); } catch { }
        var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        cts.CancelAfter(TimeSpan.FromSeconds(5));
        _promptProbeCts = cts;

        var endpoint = _promptEndpoint;
        Func<IReadOnlyList<string>>? localCatalog = !endpoint.IsRemote && store != null
            ? () => new OllamaCatalogService(store).ScanInstalledModels().Select(m => m.Tag).ToList()
            : null;

        ClusterModelProbeResult probe;
        try
        {
            probe = await ClusterModelCatalogReconciler.ProbeEndpointAndCatalogAsync(
                endpoint, cfg, ResolvePromptHttp(), localCatalog, cts.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            return null;
        }

        if (seq != Interlocked.Read(ref _promptProbeSeq)) return probe;

        await Dispatcher.InvokeAsync(() =>
        {
            if (seq != Interlocked.Read(ref _promptProbeSeq)) return;
            PopulateLocalPromptPicker(probe.Models, probe.ActiveModel);
            string poolSuffix = !string.IsNullOrWhiteSpace(probe.PoolMode) ? $" · {probe.PoolMode}" : "";
            if (LocalPromptEndpointText != null)
            {
                LocalPromptEndpointText.Text = probe.EngineHealthy
                    ? $"Connected ({endpoint.RoleLabel}) · {probe.ResolvedBaseUrl}{(string.IsNullOrWhiteSpace(probe.ActiveModel) ? "" : $" · {probe.ActiveModel}")}{poolSuffix}"
                    : (probe.RpcReconfiguring
                        ? $"{endpoint.RoleLabel} ({probe.ResolvedBaseUrl}) · RPC pool reconfiguring..."
                        : $"{endpoint.RoleLabel} ({probe.ResolvedBaseUrl}) · {(probe.RouterReachable ? "Engine starting/offline" : "Unreachable")}");
            }
            if (probe.Diagnostic != null && !probe.EngineHealthy)
                ShowPromptDiagnostic(probe.Diagnostic, showSelfHeal: probe.Diagnostic.Retryable);
            else if (probe.Diagnostic != null)
                ShowPromptDiagnostic(probe.Diagnostic, showSelfHeal: false);
            else
                HidePromptDiagnostic();
        });

        return probe;
    }

    public async Task<ClusterPromptStreamResult> ExecuteClusterPromptAsync(
        string prompt,
        string? modelOverride = null,
        int maxTokens = 512,
        Action<string>? onToken = null,
        CancellationToken ct = default)
    {
        var store = _promptConfigStore ?? App.Instance?.OfloConfigStore;
        var endpoint = ClusterPromptRouter.ResolveLiveEndpoint(store);
        string model = !string.IsNullOrWhiteSpace(modelOverride)
            ? modelOverride.Trim()
            : (!string.IsNullOrWhiteSpace(_selectedPromptModel)
                ? _selectedPromptModel
                : ResolveDisplayedActiveModel(_lastSnap, store?.Load()));
        if (string.IsNullOrWhiteSpace(model) || model.Equals("No model in VRAM", StringComparison.OrdinalIgnoreCase))
            model = "default";

        var msgs = new List<Dictionary<string, string>>
        {
            new() { ["role"] = "user", ["content"] = (prompt ?? "").Trim() }
        };
        return await ClusterPromptStreamingClient.StreamChatAsync(
            endpoint: endpoint,
            model: model,
            messages: msgs,
            maxTokens: maxTokens,
            prefixHash: _promptPrefixHash,
            http: ResolvePromptHttp(),
            onToken: (piece, _) => onToken?.Invoke(piece),
            ct: ct).ConfigureAwait(false);
    }

    private void LocalModelPickerCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_suppressModelPickerSync) return;
        if (LocalModelPickerCombo?.SelectedItem is string s && !string.IsNullOrWhiteSpace(s))
            _selectedPromptModel = s.Trim();
    }

    private void LocalPromptRefreshBtn_Click(object sender, RoutedEventArgs e)
        => RefreshPromptEndpointFromConfig(triggerProbe: true);

    private async void LocalPromptSelfHealBtn_Click(object sender, RoutedEventArgs e)
    {
        RefreshPromptEndpointFromConfig(triggerProbe: false);
        if (!_promptEndpoint.CanSendPrompts) return;
        if (LocalPromptSelfHealBtn != null) LocalPromptSelfHealBtn.IsEnabled = false;
        if (LocalPromptMetricsText != null) LocalPromptMetricsText.Text = "Self-healing...";
        try
        {
            var (ok, msg) = await ClusterPromptStreamingClient.TrySelfHealEndpointAsync(_promptEndpoint, ResolvePromptHttp(), CancellationToken.None);
            if (LocalPromptMetricsText != null) LocalPromptMetricsText.Text = ok ? "Self-healed" : "Heal failed";
            if (!ok)
            {
                ShowPromptDiagnostic(
                    new OfloPromptDiagnostic("OFLO_ERR_ENGINE_UNAVAILABLE", $"Self-heal failed: {msg}", "Verify monitor :11435 is reachable and paired token is valid.", Retryable: true),
                    showSelfHeal: true);
            }
            await RefreshPromptCatalogAsync();
        }
        finally
        {
            if (LocalPromptSelfHealBtn != null) LocalPromptSelfHealBtn.IsEnabled = true;
        }
    }

    private void LocalPromptClearBtn_Click(object sender, RoutedEventArgs e)
    {
        CancelActivePrompt();
        _promptHistory.Clear();
        _promptPrefixHash = Guid.NewGuid().ToString("N")[..16];
        if (LocalPromptOutputBox != null) LocalPromptOutputBox.Text = "";
        if (LocalPromptOutputBorder != null) LocalPromptOutputBorder.Visibility = Visibility.Collapsed;
        if (LocalPromptClearBtn != null) LocalPromptClearBtn.Visibility = Visibility.Collapsed;
        if (LocalPromptMetricsText != null) LocalPromptMetricsText.Text = "Ready";
    }

    private void LocalPromptBox_KeyDown(object sender, KeyEventArgs e)
    {
        if (e.Key == Key.Enter && (Keyboard.Modifiers & ModifierKeys.Shift) == 0)
        {
            e.Handled = true;
            if (_promptActiveCts == null && _promptEndpoint.CanSendPrompts)
                _ = SendInteractivePromptFromUiAsync();
        }
    }

    private void LocalPromptSendBtn_Click(object sender, RoutedEventArgs e)
        => _ = SendInteractivePromptFromUiAsync();

    private void LocalPromptStopBtn_Click(object sender, RoutedEventArgs e)
        => _promptActiveCts?.Cancel();

    private async Task SendInteractivePromptFromUiAsync()
    {
        string prompt = (LocalPromptBox?.Text ?? "").Trim();
        if (string.IsNullOrEmpty(prompt) || _promptActiveCts != null) return;

        RefreshPromptEndpointFromConfig(triggerProbe: false);
        if (!_promptEndpoint.CanSendPrompts) return;

        string model = LocalModelPickerCombo?.SelectedItem?.ToString()?.Trim()
            ?? (!string.IsNullOrWhiteSpace(_selectedPromptModel) ? _selectedPromptModel : "default");
        if (!string.IsNullOrEmpty(_promptHistoryModel) && !string.Equals(_promptHistoryModel, model, StringComparison.OrdinalIgnoreCase))
        {
            _promptHistory.Clear();
            _promptPrefixHash = Guid.NewGuid().ToString("N")[..16];
        }
        _promptHistoryModel = model;

        if (LocalPromptBox != null) LocalPromptBox.Text = "";
        var userTurn = new Dictionary<string, string> { ["role"] = "user", ["content"] = prompt };
        _promptHistory.Add(userTurn);
        while (_promptHistory.Count > 12) _promptHistory.RemoveAt(0);

        if (LocalPromptOutputBorder != null) LocalPromptOutputBorder.Visibility = Visibility.Visible;
        if (LocalPromptClearBtn != null) LocalPromptClearBtn.Visibility = Visibility.Visible;
        if (LocalPromptOutputBox != null)
        {
            var sb = new StringBuilder(LocalPromptOutputBox.Text ?? "");
            if (sb.Length > 0) sb.AppendLine().AppendLine();
            sb.AppendLine($"YOU: {prompt}").Append("MODEL: ");
            LocalPromptOutputBox.Text = sb.ToString();
            LocalPromptOutputBox.ScrollToEnd();
        }

        long reqId = Interlocked.Increment(ref _promptRequestSeq);
        if (LocalPromptSendBtn != null) LocalPromptSendBtn.IsEnabled = false;
        if (LocalPromptStopBtn != null) LocalPromptStopBtn.Visibility = Visibility.Visible;
        if (LocalPromptMetricsText != null) LocalPromptMetricsText.Text = "Connecting...";
        HidePromptDiagnostic();

        var cts = new CancellationTokenSource(TimeSpan.FromMinutes(10));
        _promptActiveCts = cts;

        var pendingUi = new StringBuilder();
        var uiSw = Stopwatch.StartNew();
        long lastFlushMs = 0;
        bool flushedFirst = false;
        var endpoint = _promptEndpoint;
        var historySnapshot = new List<Dictionary<string, string>>(_promptHistory);

        void FlushUi(bool force, ClusterPromptMetrics? metrics)
        {
            string delta;
            lock (pendingUi)
            {
                if (!force && pendingUi.Length == 0) return;
                delta = pendingUi.ToString();
                pendingUi.Clear();
            }
            var prio = !flushedFirst
                ? System.Windows.Threading.DispatcherPriority.Render
                : System.Windows.Threading.DispatcherPriority.Background;
            flushedFirst = true;
            _ = Dispatcher.BeginInvoke(new Action(() =>
            {
                if (reqId != Interlocked.Read(ref _promptRequestSeq)) return;
                if (!string.IsNullOrEmpty(delta) && LocalPromptOutputBox != null)
                {
                    LocalPromptOutputBox.AppendText(delta);
                    LocalPromptOutputBox.ScrollToEnd();
                }
                if (metrics != null && LocalPromptMetricsText != null)
                    LocalPromptMetricsText.Text = metrics.FormatBadge();
            }), prio);
        }

        try
        {
            var result = await ClusterPromptStreamingClient.StreamChatAsync(
                endpoint: endpoint,
                model: model,
                messages: historySnapshot,
                maxTokens: 1024,
                prefixHash: _promptPrefixHash,
                http: ResolvePromptHttp(),
                onToken: (piece, m) =>
                {
                    lock (pendingUi) pendingUi.Append(piece);
                    long nowMs = uiSw.ElapsedMilliseconds;
                    if (!flushedFirst || nowMs - lastFlushMs >= 33)
                    {
                        lastFlushMs = nowMs;
                        FlushUi(false, m);
                    }
                },
                onStatus: st =>
                {
                    _ = Dispatcher.BeginInvoke(new Action(() =>
                    {
                        if (reqId == Interlocked.Read(ref _promptRequestSeq) && LocalPromptMetricsText != null)
                            LocalPromptMetricsText.Text = st;
                    }));
                },
                ct: cts.Token).ConfigureAwait(false);

            FlushUi(true, result.Metrics);

            await Dispatcher.InvokeAsync(() =>
            {
                if (reqId != Interlocked.Read(ref _promptRequestSeq)) return;
                if (result.Canceled)
                {
                    if (string.IsNullOrEmpty(result.AnswerText) && _promptHistory.Count > 0 && ReferenceEquals(_promptHistory[^1], userTurn))
                        _promptHistory.RemoveAt(_promptHistory.Count - 1);
                    LocalPromptOutputBox?.AppendText(" [stopped]");
                    if (LocalPromptMetricsText != null) LocalPromptMetricsText.Text = "Stopped";
                    return;
                }
                if (result.Error != null)
                {
                    if (_promptHistory.Count > 0 && ReferenceEquals(_promptHistory[^1], userTurn))
                        _promptHistory.RemoveAt(_promptHistory.Count - 1);
                    LocalPromptOutputBox?.AppendText($"\n{result.Error.FormatTranscriptBlock()}");
                    LocalPromptOutputBox?.ScrollToEnd();
                    if (LocalPromptMetricsText != null) LocalPromptMetricsText.Text = result.Error.ErrorCode;
                    ShowPromptDiagnostic(result.Error, showSelfHeal: result.Error.Retryable);
                    return;
                }
                string finalAssistant = !string.IsNullOrEmpty(result.AnswerText) ? result.AnswerText : result.ThinkingText;
                _promptHistory.Add(new Dictionary<string, string> { ["role"] = "assistant", ["content"] = finalAssistant });
                if (LocalPromptMetricsText != null) LocalPromptMetricsText.Text = result.Metrics.FormatBadge();
            });
        }
        catch (OperationCanceledException)
        {
            await Dispatcher.InvokeAsync(() =>
            {
                if (reqId != Interlocked.Read(ref _promptRequestSeq)) return;
                LocalPromptOutputBox?.AppendText(" [stopped]");
                if (LocalPromptMetricsText != null) LocalPromptMetricsText.Text = "Stopped";
            });
        }
        catch (Exception ex)
        {
            var diag = ClusterPromptDiagnostics.ParseOrClassify(null, null, ex, endpoint.PrimaryInferenceUrl, endpoint.IsRemote);
            await Dispatcher.InvokeAsync(() =>
            {
                if (reqId != Interlocked.Read(ref _promptRequestSeq)) return;
                LocalPromptOutputBox?.AppendText($"\n{diag.FormatTranscriptBlock()}");
                LocalPromptOutputBox?.ScrollToEnd();
                if (LocalPromptMetricsText != null) LocalPromptMetricsText.Text = diag.ErrorCode;
                ShowPromptDiagnostic(diag, showSelfHeal: diag.Retryable);
            });
        }
        finally
        {
            await Dispatcher.InvokeAsync(() =>
            {
                if (ReferenceEquals(_promptActiveCts, cts))
                    _promptActiveCts = null;
                cts.Dispose();
                if (LocalPromptSendBtn != null) LocalPromptSendBtn.IsEnabled = _promptEndpoint.CanSendPrompts;
                if (LocalPromptStopBtn != null) LocalPromptStopBtn.Visibility = Visibility.Collapsed;
            });
        }
    }
}
