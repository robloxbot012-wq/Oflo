using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Views;

namespace LocalAideMonitor.Controls;

public enum ClusterGpuLayoutMode
{
    Single,
    Grid2To4,
    ExpandedSideScroll
}

public sealed class NodeGpuChartCardState
{
    public string NodeKey { get; init; } = "";
    public string MachineName { get; set; } = "";
    public string Role { get; set; } = "server";
    public string GpuName { get; set; } = "";
    public long VramTotalMb { get; set; }
    public long VramUsedMb { get; set; }
    public int UtilPct { get; set; }
    public bool IsLocalMachine { get; set; }
    public string WorkerPhase { get; set; } = "";
    public string? WorkerError { get; set; }
    public string? WorkerErrorDomain { get; set; }
    public string AssignedTrainingTier { get; set; } = "";
    public string AssignedInferenceRole { get; set; } = "";
    public string LinkClass { get; set; } = "";
    public double ThroughputMetric { get; set; }
    public double EstimatedBandwidthMbps { get; set; }
    public double? LastRttMs { get; set; }
    public double? GoodputMbps { get; set; }
    public string? SyncCoupling { get; set; }
    public bool? AsyncReplica { get; set; }
    public int? LastStalenessTau { get; set; }
    public int? LeaseTtlSec { get; set; }
    public double? DeltaCompressionRatio { get; set; }
    public List<double> GpuHistory { get; } = new(128);
    public List<double> VramHistory { get; } = new(128);

    public double VramPct => VramTotalMb > 0
        ? Math.Clamp(VramUsedMb * 100.0 / VramTotalMb, 0.0, 100.0)
        : 0.0;
}

/// <summary>
/// Renders either a single real-time GPU &amp; VRAM usage chart (1 PC) or individual per-PC GPU &amp; VRAM
/// charts for every computer in a LAN Cluster (2-4 PCs side-by-side grid, 5+ PCs scrollable 2-column grid
/// so the parent view can move Training/Testing Loss or Tokens/sec to a dedicated side column).
/// </summary>
public partial class ClusterGpuChartsControl : UserControl
{
    private const int MaxSamples = 120;
    private const int MissGracePolls = 3;
    private static readonly TimeSpan MissGraceWindow = TimeSpan.FromSeconds(6);

    private readonly Dictionary<string, NodeGpuChartCardState> _seriesByNode = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, DateTime> _lastSeenUtcByKey = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, int> _missedPollsByKey = new(StringComparer.OrdinalIgnoreCase);
    private readonly List<string> _orderedKeys = new();
    private readonly List<(string Key, Border Card, Canvas Canvas, TextBlock TitleText, TextBlock StatText, TextBlock MetaText, ProgressBar VramBar, Border ErrorBanner, TextBlock ErrorText)> _cardVisuals = new();

    private StatsSnapshot _lastSnap = new();
    private string _cardStructureFingerprint = "";
    private ClusterGpuLayoutMode _layoutMode = ClusterGpuLayoutMode.Single;
    private bool _isRedrawingCharts;

    internal Func<DateTime>? UtcNowOverride { get; set; }
    internal Func<OfloConfig?>? OfloConfigOverride { get; set; }

    public ClusterGpuLayoutMode LayoutMode => _layoutMode;
    public int ActiveNodeCount => _orderedKeys.Count > 0 ? _orderedKeys.Count : 1;
    public IReadOnlyList<string> OrderedNodeKeys => _orderedKeys;
    public int CardVisualCount => _cardVisuals.Count;
    public string? ExcludeErrorDomain { get; set; }

    public ClusterGpuChartsControl()
    {
        InitializeComponent();
        IsVisibleChanged += (_, _) =>
        {
            if (IsVisible)
            {
                Dispatcher.BeginInvoke(
                    System.Windows.Threading.DispatcherPriority.Loaded,
                    new Action(RedrawCharts));
            }
        };
    }

    public static ClusterGpuLayoutMode ComputeLayoutMode(int nodeCount)
    {
        if (nodeCount <= 1) return ClusterGpuLayoutMode.Single;
        if (nodeCount <= 4) return ClusterGpuLayoutMode.Grid2To4;
        return ClusterGpuLayoutMode.ExpandedSideScroll;
    }

    private static bool IsLeaseExplicitlyInactive(ContributingGpuNodeDto node)
    {
        if (!node.Online) return true;
        string ls = (node.LeaseState ?? "").Trim().ToLowerInvariant();
        return ls is "expired" or "opted_out" or "optedout";
    }

    private OfloConfig? ResolveLocalOfloConfig()
    {
        try
        {
            if (OfloConfigOverride != null) return OfloConfigOverride();
            return App.Instance?.OfloConfigStore?.Load();
        }
        catch
        {
            return null;
        }
    }

    /// <summary>
    /// Records the latest per-PC GPU &amp; VRAM sample from <paramref name="snap"/>, deduplicates by
    /// canonical physical-machine identity, stabilizes cards against transient single-poll drops,
    /// updates individual PC cards, and returns the active node count and resolved layout mode.
    /// </summary>
    public (int NodeCount, ClusterGpuLayoutMode Mode) UpdateSnapshot(StatsSnapshot snap)
    {
        _lastSnap = snap ?? new StatsSnapshot();
        DateTime nowUtc = UtcNowOverride?.Invoke() ?? DateTime.UtcNow;

        var localCfg = ResolveLocalOfloConfig();
        bool localHostContributeDisabled = localCfg != null
            && OfloConfigStore.IsClusterConsumerHost(localCfg)
            && !(localCfg.Cluster ?? ClusterConfigDto.Default).ContributeHostHardware;
        string localMachineKey = localCfg != null
            ? ClusterTelemetryFormatter.StripNodeIdentityPrefix(
                !string.IsNullOrWhiteSpace(localCfg.MachineName) ? localCfg.MachineName : Environment.MachineName)
            : "";

        var rawNodes = _lastSnap.ContributingNodes?
            .Where(n => n != null)
            .ToList() ?? new List<ContributingGpuNodeDto>();

        var explicitlyInactiveKeys = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var activeCandidates = new List<ContributingGpuNodeDto>(rawNodes.Count);
        foreach (var n in rawNodes)
        {
            string canonKey = ClusterTelemetryFormatter.GetCanonicalMachineKey(n);
            if (IsLeaseExplicitlyInactive(n))
            {
                if (!string.IsNullOrEmpty(canonKey))
                    explicitlyInactiveKeys.Add(canonKey);
                continue;
            }

            if (n.VramTotalMb <= 0 && string.IsNullOrWhiteSpace(n.GpuName))
                continue;

            if (localHostContributeDisabled
                && !string.Equals(n.Role, "server", StringComparison.OrdinalIgnoreCase)
                && (n.IsLocalMachine
                    || (!string.IsNullOrEmpty(localMachineKey)
                        && string.Equals(canonKey, localMachineKey, StringComparison.OrdinalIgnoreCase))))
            {
                if (!string.IsNullOrEmpty(canonKey))
                    explicitlyInactiveKeys.Add(canonKey);
                continue;
            }

            activeCandidates.Add(n);
        }

        var nodes = ClusterTelemetryFormatter.DeduplicateContributingNodes(activeCandidates);
        var seenKeysThisPoll = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (var n in nodes)
        {
            string key = ClusterTelemetryFormatter.GetCanonicalMachineKey(n);
            if (string.IsNullOrEmpty(key)) continue;
            if (!seenKeysThisPoll.Add(key)) continue;

            explicitlyInactiveKeys.Remove(key);
            _lastSeenUtcByKey[key] = nowUtc;
            _missedPollsByKey[key] = 0;

            if (!_seriesByNode.TryGetValue(key, out var series))
            {
                series = new NodeGpuChartCardState { NodeKey = key };
                _seriesByNode[key] = series;
            }

            series.MachineName = string.IsNullOrWhiteSpace(n.MachineName) ? key : n.MachineName.Trim();
            series.Role = string.IsNullOrWhiteSpace(n.Role) ? "node" : n.Role.Trim();
            series.GpuName = n.GpuName ?? "";
            series.VramTotalMb = Math.Max(0L, n.VramTotalMb);
            series.VramUsedMb = Math.Clamp(n.VramUsedMb, 0L, series.VramTotalMb);
            series.UtilPct = Math.Clamp(n.UtilPct, 0, 100);
            series.IsLocalMachine = n.IsLocalMachine;
            series.WorkerPhase = n.WorkerPhase ?? "";
            series.WorkerError = string.IsNullOrWhiteSpace(n.WorkerError) ? null : n.WorkerError.Trim();
            series.WorkerErrorDomain = string.IsNullOrWhiteSpace(n.WorkerErrorDomain) ? null : n.WorkerErrorDomain.Trim();
            series.AssignedTrainingTier = n.AssignedTrainingTier ?? "";
            series.AssignedInferenceRole = n.AssignedInferenceRole ?? "";
            series.LinkClass = n.LinkClass ?? "";
            series.ThroughputMetric = n.ThroughputMetric;
            series.EstimatedBandwidthMbps = n.EstimatedBandwidthMbps;
            series.LastRttMs = n.LastRttMs;
            series.GoodputMbps = n.GoodputMbps;
            series.SyncCoupling = n.SyncCoupling;
            series.AsyncReplica = n.AsyncReplica;
            series.LastStalenessTau = n.LastStalenessTau;
            series.LeaseTtlSec = n.LeaseTtlSec;
            series.DeltaCompressionRatio = n.DeltaCompressionRatio;

            series.GpuHistory.Add(series.UtilPct);
            if (series.GpuHistory.Count > MaxSamples) series.GpuHistory.RemoveAt(0);
            series.VramHistory.Add(series.VramPct);
            if (series.VramHistory.Count > MaxSamples) series.VramHistory.RemoveAt(0);
        }

        // Anti-flicker eviction policy:
        // - Remove immediately if ContributeHostHardware is explicitly disabled or lease is offline/expired/opted-out.
        // - Otherwise allow a 3-poll / 6-second miss grace window before evicting from _seriesByNode.
        foreach (string existingKey in _seriesByNode.Keys.ToList())
        {
            if (seenKeysThisPoll.Contains(existingKey))
                continue;

            var st = _seriesByNode[existingKey];
            bool explicitlyDisabledLocal = localHostContributeDisabled
                && !string.Equals(st.Role, "server", StringComparison.OrdinalIgnoreCase)
                && (st.IsLocalMachine
                    || (!string.IsNullOrEmpty(localMachineKey)
                        && string.Equals(existingKey, localMachineKey, StringComparison.OrdinalIgnoreCase)));

            if (explicitlyDisabledLocal || explicitlyInactiveKeys.Contains(existingKey))
            {
                _seriesByNode.Remove(existingKey);
                _lastSeenUtcByKey.Remove(existingKey);
                _missedPollsByKey.Remove(existingKey);
                continue;
            }

            int misses = _missedPollsByKey.TryGetValue(existingKey, out int prevMisses) ? prevMisses + 1 : 1;
            _missedPollsByKey[existingKey] = misses;

            bool withinGrace = misses < MissGracePolls
                && _lastSeenUtcByKey.TryGetValue(existingKey, out var lastSeenUtc)
                && (nowUtc - lastSeenUtc) < MissGraceWindow;

            if (!withinGrace)
            {
                _seriesByNode.Remove(existingKey);
                _lastSeenUtcByKey.Remove(existingKey);
                _missedPollsByKey.Remove(existingKey);
            }
        }

        var stabilizedKeys = _seriesByNode.Keys.ToList();
        stabilizedKeys.Sort((ka, kb) =>
        {
            var a = _seriesByNode[ka];
            var b = _seriesByNode[kb];
            bool aServer = string.Equals(a.Role, "server", StringComparison.OrdinalIgnoreCase);
            bool bServer = string.Equals(b.Role, "server", StringComparison.OrdinalIgnoreCase);
            if (aServer != bServer) return aServer ? -1 : 1;

            int nameCmp = StringComparer.OrdinalIgnoreCase.Compare(
                string.IsNullOrWhiteSpace(a.MachineName) ? ka : a.MachineName.Trim(),
                string.IsNullOrWhiteSpace(b.MachineName) ? kb : b.MachineName.Trim());
            if (nameCmp != 0) return nameCmp;

            return StringComparer.OrdinalIgnoreCase.Compare(ka, kb);
        });

        if (stabilizedKeys.Count <= 1)
        {
            _orderedKeys.Clear();
            _layoutMode = ClusterGpuLayoutMode.Single;
            SingleGpuCanvas.Visibility = Visibility.Visible;
            MultiNodeScroller.Visibility = Visibility.Collapsed;
            NodeCountBadge.Visibility = Visibility.Collapsed;
            HeaderTitleText.Text = "GPU & VRAM · 2m";

            var g = _lastSnap.Gpu ?? new GpuInfo();
            double vramPct = (g.Available && g.VramTotalMb > 0) ? (g.VramUsedMb * 100.0 / g.VramTotalMb) : 0;
            SummaryMetricText.Text = g.Available
                ? string.Create(CultureInfo.InvariantCulture, $"GPU {g.UtilizationPct}% • VRAM {g.VramUsedMb / 1024.0:0.0}/{g.VramTotalMb / 1024.0:0.0} GB ({vramPct:0}%)")
                : "GPU 0% • VRAM 0%";

            RedrawCharts();
            return (1, ClusterGpuLayoutMode.Single);
        }

        _orderedKeys.Clear();
        _orderedKeys.AddRange(stabilizedKeys);

        _layoutMode = ComputeLayoutMode(_orderedKeys.Count);
        SingleGpuCanvas.Visibility = Visibility.Collapsed;
        MultiNodeScroller.Visibility = Visibility.Visible;
        NodeCountBadge.Visibility = Visibility.Visible;
        NodeCountBadgeText.Text = $"{_orderedKeys.Count} GPUs";
        HeaderTitleText.Text = "GPU & VRAM · Per PC";

        long pooledUsedMb = _orderedKeys.Sum(k => _seriesByNode.TryGetValue(k, out var st) ? Math.Max(0L, st.VramUsedMb) : 0L);
        long pooledTotalMb = _orderedKeys.Sum(k => _seriesByNode.TryGetValue(k, out var st) ? Math.Max(0L, st.VramTotalMb) : 0L);
        double pooledPct = pooledTotalMb > 0 ? Math.Clamp(pooledUsedMb * 100.0 / pooledTotalMb, 0.0, 100.0) : 0;
        SummaryMetricText.Text = string.Create(
            CultureInfo.InvariantCulture,
            $"Pooled {pooledUsedMb / 1024.0:0.0}/{pooledTotalMb / 1024.0:0.0} GB ({pooledPct:0}%)");

        RebuildMultiNodeCardsIfNeeded();
        UpdateCardHeaders();
        RedrawCharts();
        return (_orderedKeys.Count, _layoutMode);
    }

    private void RebuildMultiNodeCardsIfNeeded()
    {
        // Enforce strict uniqueness and series backing so _cardVisuals, _orderedKeys, and MultiNodeGrid.Children stay 1:1.
        var dedupedOrdered = new List<string>(_orderedKeys.Count);
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (string key in _orderedKeys)
        {
            if (string.IsNullOrWhiteSpace(key)) continue;
            if (!_seriesByNode.ContainsKey(key)) continue;
            if (seen.Add(key))
                dedupedOrdered.Add(key);
        }
        if (dedupedOrdered.Count != _orderedKeys.Count)
        {
            _orderedKeys.Clear();
            _orderedKeys.AddRange(dedupedOrdered);
        }

        string fp = $"{_layoutMode}|" + string.Join("|", _orderedKeys);
        if (fp == _cardStructureFingerprint
            && _cardVisuals.Count == _orderedKeys.Count
            && MultiNodeGrid.Children.Count == _orderedKeys.Count)
        {
            return;
        }

        _cardStructureFingerprint = fp;
        foreach (var existing in _cardVisuals)
            existing.Canvas.SizeChanged -= Charts_SizeChanged;
        _cardVisuals.Clear();
        MultiNodeGrid.Children.Clear();
        MultiNodeGrid.Columns = 2;

        bool isCompactScroll = _layoutMode == ClusterGpuLayoutMode.ExpandedSideScroll;
        MultiNodeScroller.VerticalScrollBarVisibility = ScrollBarVisibility.Auto;

        var uiFont = TryFindResource("UiFontFamily") as FontFamily ?? FontFamily;
        foreach (string key in _orderedKeys)
        {
            if (!_seriesByNode.TryGetValue(key, out var st)) continue;

            var card = new Border
            {
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(12),
                Padding = new Thickness(12, 10, 12, 10),
                Margin = new Thickness(4),
                MinHeight = isCompactScroll ? 124 : 132,
                Height = double.NaN,
                SnapsToDevicePixels = true
            };
            card.SetResourceReference(Border.BackgroundProperty, "SurfaceWindow");
            card.SetResourceReference(Border.BorderBrushProperty, "GlassCardBorder");

            var grid = new Grid();
            grid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            grid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            grid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            grid.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
            grid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });

            var hdr = new DockPanel { Margin = new Thickness(0, 0, 0, 3) };
            var statText = new TextBlock
            {
                FontFamily = uiFont,
                FontSize = 11,
                FontWeight = FontWeights.Medium,
                VerticalAlignment = VerticalAlignment.Center
            };
            System.Windows.Documents.Typography.SetNumeralAlignment(statText, FontNumeralAlignment.Tabular);
            statText.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
            DockPanel.SetDock(statText, Dock.Right);
            hdr.Children.Add(statText);

            var titleText = new TextBlock
            {
                FontFamily = uiFont,
                FontSize = 12,
                FontWeight = FontWeights.SemiBold,
                TextTrimming = TextTrimming.CharacterEllipsis,
                VerticalAlignment = VerticalAlignment.Center,
                Margin = new Thickness(0, 0, 8, 0)
            };
            titleText.SetResourceReference(TextBlock.ForegroundProperty, "TextPrimary");
            hdr.Children.Add(titleText);

            Grid.SetRow(hdr, 0);
            grid.Children.Add(hdr);

            var metaText = new TextBlock
            {
                FontFamily = uiFont,
                FontSize = 10.5,
                TextTrimming = TextTrimming.CharacterEllipsis,
                Margin = new Thickness(0, 0, 0, 5),
                Visibility = Visibility.Collapsed
            };
            metaText.SetResourceReference(TextBlock.ForegroundProperty, "TextTertiary");
            Grid.SetRow(metaText, 1);
            grid.Children.Add(metaText);

            var vramBar = new ProgressBar
            {
                Minimum = 0,
                Maximum = 100,
                Height = 4,
                Margin = new Thickness(0, 0, 0, 6),
                BorderThickness = new Thickness(0)
            };
            vramBar.SetResourceReference(ProgressBar.BackgroundProperty, "SurfaceControl");
            vramBar.SetResourceReference(ProgressBar.ForegroundProperty, "SignalLocal");
            Grid.SetRow(vramBar, 2);
            grid.Children.Add(vramBar);

            var canvas = new Canvas
            {
                ClipToBounds = true,
                MinHeight = 68
            };
            canvas.SizeChanged += Charts_SizeChanged;
            Grid.SetRow(canvas, 3);
            grid.Children.Add(canvas);

            var errText = new TextBlock
            {
                FontFamily = uiFont,
                FontSize = 10.5,
                TextWrapping = TextWrapping.NoWrap,
                TextTrimming = TextTrimming.CharacterEllipsis
            };
            errText.SetResourceReference(TextBlock.ForegroundProperty, "SignalDanger");
            var errBanner = new Border
            {
                BorderThickness = new Thickness(0),
                CornerRadius = new CornerRadius(8),
                Padding = new Thickness(8, 4, 8, 4),
                Margin = new Thickness(0, 6, 0, 0),
                Visibility = Visibility.Collapsed,
                Child = errText
            };
            errBanner.SetResourceReference(Border.BackgroundProperty, "TintDangerBg");
            Grid.SetRow(errBanner, 4);
            grid.Children.Add(errBanner);

            card.Child = grid;
            MultiNodeGrid.Children.Add(card);
            _cardVisuals.Add((key, card, canvas, titleText, statText, metaText, vramBar, errBanner, errText));
        }

        // Trigger a post-layout redraw so newly created canvases with ActualWidth == 0 paint on first frame.
        Dispatcher.BeginInvoke(
            System.Windows.Threading.DispatcherPriority.Loaded,
            new Action(RedrawCharts));
    }

    public static string FormatNodeTelemetryMetaLine(NodeGpuChartCardState st)
    {
        if (st == null) return "";
        return ClusterTelemetryFormatter.FormatNodePhaseAndRoleBadges(
            st.WorkerPhase,
            st.AssignedTrainingTier,
            st.AssignedInferenceRole,
            st.LinkClass,
            st.EstimatedBandwidthMbps,
            st.ThroughputMetric,
            st.LastRttMs,
            st.GoodputMbps,
            st.SyncCoupling,
            st.AsyncReplica,
            st.LastStalenessTau,
            st.LeaseTtlSec,
            st.DeltaCompressionRatio);
    }

    private void UpdateCardHeaders()
    {
        foreach (var (key, card, _, titleText, statText, metaText, vramBar, errBanner, errText) in _cardVisuals)
        {
            if (!_seriesByNode.TryGetValue(key, out var st)) continue;
            string roleTag = st.Role.ToLowerInvariant() switch
            {
                "server" => "Server",
                "node" => "Node",
                _ => "Host"
            };
            titleText.Text = string.IsNullOrWhiteSpace(st.MachineName) ? roleTag : st.MachineName;
            string baseTip = string.IsNullOrWhiteSpace(st.GpuName) ? $"{st.MachineName} · {roleTag}" : $"{st.MachineName} ({roleTag}) · {st.GpuName}";
            titleText.ToolTip = baseTip;
            statText.Text = string.Create(
                CultureInfo.InvariantCulture,
                $"{st.UtilPct}% · {st.VramUsedMb / 1024.0:0.0}/{st.VramTotalMb / 1024.0:0.0} GB");
            vramBar.Value = st.VramPct;

            string meta = FormatNodeTelemetryMetaLine(st);
            if (!string.IsNullOrEmpty(meta))
            {
                metaText.Text = meta;
                metaText.Visibility = Visibility.Visible;
            }
            else
            {
                metaText.Text = "";
                metaText.Visibility = Visibility.Collapsed;
            }

            bool excludeTrainingErr = string.Equals(ExcludeErrorDomain?.Trim(), "training", StringComparison.OrdinalIgnoreCase);
            bool rawHasErr = !string.IsNullOrWhiteSpace(st.WorkerError)
                || string.Equals(st.WorkerPhase, "error", StringComparison.OrdinalIgnoreCase);
            bool hasErr = rawHasErr
                && !(excludeTrainingErr && ClusterTelemetryFormatter.IsTrainingDomainError(st.WorkerErrorDomain, st.WorkerError));
            card.SetResourceReference(Border.BackgroundProperty, hasErr ? "TintDangerBg" : "SurfaceWindow");
            card.SetResourceReference(Border.BorderBrushProperty, hasErr ? "SignalDanger" : "GlassCardBorder");
            if (hasErr)
            {
                string conciseErr = !string.IsNullOrWhiteSpace(st.WorkerError)
                    ? st.WorkerError!.Trim()
                    : "Worker reported error phase";
                errText.Text = conciseErr;
                errText.ToolTip = conciseErr;
                errBanner.ToolTip = conciseErr;
                card.ToolTip = $"{baseTip}\nERROR: {conciseErr}";
                errBanner.Visibility = Visibility.Visible;
            }
            else
            {
                errText.Text = "";
                errText.ToolTip = null;
                errBanner.ToolTip = null;
                card.ToolTip = string.IsNullOrEmpty(meta) ? baseTip : $"{baseTip}\n{meta}";
                errBanner.Visibility = Visibility.Collapsed;
            }
        }
    }

    public void RedrawCharts()
    {
        if (Visibility != Visibility.Visible || !IsVisible || _isRedrawingCharts) return;
        _isRedrawingCharts = true;
        try
        {
            var blue = LocalChartRenderer.GetBrushColor(this, "AccentPrimary", Color.FromRgb(71, 163, 255));
            var purple = LocalChartRenderer.GetBrushColor(this, "SignalGitHub", Color.FromRgb(192, 132, 252));

            if (_layoutMode == ClusterGpuLayoutMode.Single)
            {
                List<double> gpuHist = _lastSnap.GpuHistory;
                List<double> vramHist = _lastSnap.VramHistory;
                if ((gpuHist == null || gpuHist.Count == 0) && _seriesByNode.Count == 1)
                {
                    var only = _seriesByNode.Values.First();
                    gpuHist = only.GpuHistory;
                    vramHist = only.VramHistory;
                }
                LocalChartRenderer.DrawHighFidelityChart(this, SingleGpuCanvas, gpuHist ?? new List<double>(), vramHist, 100.0, blue, purple, "%");
                return;
            }

            foreach (var (key, _, canvas, _, _, _, _, _, _) in _cardVisuals)
            {
                if (!_seriesByNode.TryGetValue(key, out var st)) continue;
                List<double> plotGpu = st.GpuHistory.Count == 1 ? new List<double> { st.GpuHistory[0], st.GpuHistory[0] } : st.GpuHistory;
                List<double> plotVram = st.VramHistory.Count == 1 ? new List<double> { st.VramHistory[0], st.VramHistory[0] } : st.VramHistory;
                LocalChartRenderer.DrawHighFidelityChart(this, canvas, plotGpu, plotVram, 100.0, blue, purple, "%");
            }
        }
        finally
        {
            _isRedrawingCharts = false;
        }
    }

    private void RedrawSingleCardCanvas(Canvas targetCanvas)
    {
        if (Visibility != Visibility.Visible || !IsVisible || _isRedrawingCharts || _layoutMode == ClusterGpuLayoutMode.Single)
            return;

        _isRedrawingCharts = true;
        try
        {
            var blue = LocalChartRenderer.GetBrushColor(this, "AccentPrimary", Color.FromRgb(71, 163, 255));
            var purple = LocalChartRenderer.GetBrushColor(this, "SignalGitHub", Color.FromRgb(192, 132, 252));

            foreach (var (key, _, canvas, _, _, _, _, _, _) in _cardVisuals)
            {
                if (!ReferenceEquals(canvas, targetCanvas)) continue;
                if (!_seriesByNode.TryGetValue(key, out var st)) break;
                List<double> plotGpu = st.GpuHistory.Count == 1 ? new List<double> { st.GpuHistory[0], st.GpuHistory[0] } : st.GpuHistory;
                List<double> plotVram = st.VramHistory.Count == 1 ? new List<double> { st.VramHistory[0], st.VramHistory[0] } : st.VramHistory;
                LocalChartRenderer.DrawHighFidelityChart(this, canvas, plotGpu, plotVram, 100.0, blue, purple, "%");
                break;
            }
        }
        finally
        {
            _isRedrawingCharts = false;
        }
    }

    private void Charts_SizeChanged(object sender, SizeChangedEventArgs e)
    {
        // Resize / windowing MUST ONLY redraw existing canvas polylines — never rebuild cards or append duplicate samples.
        if (sender is Canvas singleCanvas && ReferenceEquals(singleCanvas, SingleGpuCanvas))
        {
            if (_layoutMode == ClusterGpuLayoutMode.Single)
                RedrawCharts();
            return;
        }

        if (_layoutMode == ClusterGpuLayoutMode.Single)
            return;

        if (sender is Canvas cardCanvas)
        {
            RedrawSingleCardCanvas(cardCanvas);
            return;
        }

        RedrawCharts();
    }
}
