using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using LocalAideMonitor.Models;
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
    public string AssignedTrainingTier { get; set; } = "";
    public string AssignedInferenceRole { get; set; } = "";
    public string LinkClass { get; set; } = "";
    public double ThroughputMetric { get; set; }
    public double EstimatedBandwidthMbps { get; set; }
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

    private readonly Dictionary<string, NodeGpuChartCardState> _seriesByNode = new(StringComparer.OrdinalIgnoreCase);
    private readonly List<string> _orderedKeys = new();
    private readonly List<(string Key, Canvas Canvas, TextBlock TitleText, TextBlock StatText, TextBlock MetaText, ProgressBar VramBar, Border ErrorBanner, TextBlock ErrorText)> _cardVisuals = new();

    private StatsSnapshot _lastSnap = new();
    private string _cardStructureFingerprint = "";
    private ClusterGpuLayoutMode _layoutMode = ClusterGpuLayoutMode.Single;

    public ClusterGpuLayoutMode LayoutMode => _layoutMode;
    public int ActiveNodeCount => _orderedKeys.Count > 0 ? _orderedKeys.Count : 1;

    public ClusterGpuChartsControl()
    {
        InitializeComponent();
    }

    public static ClusterGpuLayoutMode ComputeLayoutMode(int nodeCount)
    {
        if (nodeCount <= 1) return ClusterGpuLayoutMode.Single;
        if (nodeCount <= 4) return ClusterGpuLayoutMode.Grid2To4;
        return ClusterGpuLayoutMode.ExpandedSideScroll;
    }

    /// <summary>
    /// Records the latest per-PC GPU &amp; VRAM sample from <paramref name="snap"/>, updates individual PC
    /// cards, and returns the active node count and resolved layout mode for parent grid accommodation.
    /// </summary>
    public (int NodeCount, ClusterGpuLayoutMode Mode) UpdateSnapshot(StatsSnapshot snap)
    {
        _lastSnap = snap ?? new StatsSnapshot();
        var nodes = _lastSnap.ContributingNodes?
            .Where(n => n != null && n.Online && (n.VramTotalMb > 0 || !string.IsNullOrWhiteSpace(n.GpuName)))
            .ToList() ?? new List<ContributingGpuNodeDto>();

        if (nodes.Count <= 1)
        {
            _orderedKeys.Clear();
            _layoutMode = ClusterGpuLayoutMode.Single;
            SingleGpuCanvas.Visibility = Visibility.Visible;
            MultiNodeScroller.Visibility = Visibility.Collapsed;
            NodeCountBadge.Visibility = Visibility.Collapsed;
            HeaderTitleText.Text = "GPU & VRAM USAGE (REAL-TIME • 2M)";

            var g = _lastSnap.Gpu ?? new GpuInfo();
            double vramPct = (g.Available && g.VramTotalMb > 0) ? (g.VramUsedMb * 100.0 / g.VramTotalMb) : 0;
            SummaryMetricText.Text = g.Available
                ? string.Create(CultureInfo.InvariantCulture, $"GPU {g.UtilizationPct}% • VRAM {g.VramUsedMb / 1024.0:0.0}/{g.VramTotalMb / 1024.0:0.0} GB ({vramPct:0}%)")
                : "GPU 0% • VRAM 0%";

            RedrawCharts();
            return (1, ClusterGpuLayoutMode.Single);
        }

        _layoutMode = ComputeLayoutMode(nodes.Count);
        SingleGpuCanvas.Visibility = Visibility.Collapsed;
        MultiNodeScroller.Visibility = Visibility.Visible;
        NodeCountBadge.Visibility = Visibility.Visible;
        NodeCountBadgeText.Text = $"{nodes.Count} PCS";
        HeaderTitleText.Text = "GPU & VRAM PER PC (REAL-TIME • 2M)";

        long pooledUsedMb = nodes.Sum(n => Math.Max(0L, n.VramUsedMb));
        long pooledTotalMb = nodes.Sum(n => Math.Max(0L, n.VramTotalMb));
        double pooledPct = pooledTotalMb > 0 ? Math.Clamp(pooledUsedMb * 100.0 / pooledTotalMb, 0.0, 100.0) : 0;
        SummaryMetricText.Text = string.Create(
            CultureInfo.InvariantCulture,
            $"POOLED {pooledUsedMb / 1024.0:0.0}/{pooledTotalMb / 1024.0:0.0} GB ({pooledPct:0}%)");

        _orderedKeys.Clear();
        foreach (var n in nodes)
        {
            string key = !string.IsNullOrWhiteSpace(n.NodeId)
                ? n.NodeId.Trim()
                : (!string.IsNullOrWhiteSpace(n.MachineName) ? n.MachineName.Trim() : $"node-{_orderedKeys.Count}");
            _orderedKeys.Add(key);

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
            series.AssignedTrainingTier = n.AssignedTrainingTier ?? "";
            series.AssignedInferenceRole = n.AssignedInferenceRole ?? "";
            series.LinkClass = n.LinkClass ?? "";
            series.ThroughputMetric = n.ThroughputMetric;
            series.EstimatedBandwidthMbps = n.EstimatedBandwidthMbps;

            series.GpuHistory.Add(series.UtilPct);
            if (series.GpuHistory.Count > MaxSamples) series.GpuHistory.RemoveAt(0);
            series.VramHistory.Add(series.VramPct);
            if (series.VramHistory.Count > MaxSamples) series.VramHistory.RemoveAt(0);
        }

        // Prune departed nodes from cache
        var activeSet = new HashSet<string>(_orderedKeys, StringComparer.OrdinalIgnoreCase);
        foreach (var stale in _seriesByNode.Keys.Where(k => !activeSet.Contains(k)).ToList())
            _seriesByNode.Remove(stale);

        RebuildMultiNodeCardsIfNeeded();
        UpdateCardHeaders();
        RedrawCharts();
        return (nodes.Count, _layoutMode);
    }

    private void RebuildMultiNodeCardsIfNeeded()
    {
        string fp = $"{_layoutMode}|" + string.Join("|", _orderedKeys);
        if (fp == _cardStructureFingerprint && _cardVisuals.Count == _orderedKeys.Count)
            return;

        _cardStructureFingerprint = fp;
        _cardVisuals.Clear();
        MultiNodeGrid.Children.Clear();
        MultiNodeGrid.Columns = 2;

        bool isCompactScroll = _layoutMode == ClusterGpuLayoutMode.ExpandedSideScroll;
        MultiNodeScroller.VerticalScrollBarVisibility = isCompactScroll ? ScrollBarVisibility.Auto : ScrollBarVisibility.Disabled;

        foreach (string key in _orderedKeys)
        {
            if (!_seriesByNode.TryGetValue(key, out var st)) continue;

            var card = new Border
            {
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(0),
                Padding = new Thickness(7, 5, 7, 5),
                Margin = new Thickness(3),
                MinHeight = isCompactScroll ? 104 : 84,
                Height = isCompactScroll ? 108 : double.NaN
            };
            card.SetResourceReference(Border.BackgroundProperty, "SurfaceWindow");
            card.SetResourceReference(Border.BorderBrushProperty, st.IsLocalMachine ? "SignalLocal" : "BorderHairline");

            var grid = new Grid();
            grid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            grid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            grid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            grid.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
            grid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });

            var hdr = new DockPanel { Margin = new Thickness(0, 0, 0, 2) };
            var statText = new TextBlock
            {
                FontFamily = (FontFamily)FindResource("MonoFontFamily"),
                FontSize = 9.5,
                VerticalAlignment = VerticalAlignment.Center
            };
            statText.SetResourceReference(TextBlock.ForegroundProperty, "AccentPrimary");
            DockPanel.SetDock(statText, Dock.Right);
            hdr.Children.Add(statText);

            var titleText = new TextBlock
            {
                FontFamily = (FontFamily)FindResource("MonoFontFamily"),
                FontSize = 10,
                FontWeight = FontWeights.SemiBold,
                TextTrimming = TextTrimming.CharacterEllipsis,
                VerticalAlignment = VerticalAlignment.Center,
                Margin = new Thickness(0, 0, 6, 0)
            };
            titleText.SetResourceReference(TextBlock.ForegroundProperty, "TextPrimary");
            hdr.Children.Add(titleText);

            Grid.SetRow(hdr, 0);
            grid.Children.Add(hdr);

            var metaText = new TextBlock
            {
                FontFamily = (FontFamily)FindResource("MonoFontFamily"),
                FontSize = 8.5,
                TextTrimming = TextTrimming.CharacterEllipsis,
                Margin = new Thickness(0, 0, 0, 2),
                Visibility = Visibility.Collapsed
            };
            metaText.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
            Grid.SetRow(metaText, 1);
            grid.Children.Add(metaText);

            var vramBar = new ProgressBar
            {
                Minimum = 0,
                Maximum = 100,
                Height = 3,
                Margin = new Thickness(0, 0, 0, 3),
                BorderThickness = new Thickness(0)
            };
            vramBar.SetResourceReference(ProgressBar.BackgroundProperty, "SurfaceControl");
            vramBar.SetResourceReference(ProgressBar.ForegroundProperty, "SignalLocal");
            Grid.SetRow(vramBar, 2);
            grid.Children.Add(vramBar);

            var canvas = new Canvas
            {
                ClipToBounds = true,
                MinHeight = isCompactScroll ? 54 : 44
            };
            canvas.SizeChanged += Charts_SizeChanged;
            Grid.SetRow(canvas, 3);
            grid.Children.Add(canvas);

            var errText = new TextBlock
            {
                FontFamily = (FontFamily)FindResource("MonoFontFamily"),
                FontSize = 8.5,
                TextWrapping = TextWrapping.Wrap
            };
            errText.SetResourceReference(TextBlock.ForegroundProperty, "SignalDanger");
            var errBanner = new Border
            {
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(0),
                Padding = new Thickness(4, 2, 4, 2),
                Margin = new Thickness(0, 3, 0, 0),
                Visibility = Visibility.Collapsed,
                Child = errText
            };
            errBanner.SetResourceReference(Border.BorderBrushProperty, "SignalDanger");
            errBanner.SetResourceReference(Border.BackgroundProperty, "SurfaceControl");
            Grid.SetRow(errBanner, 4);
            grid.Children.Add(errBanner);

            card.Child = grid;
            MultiNodeGrid.Children.Add(card);
            _cardVisuals.Add((key, canvas, titleText, statText, metaText, vramBar, errBanner, errText));
        }
    }

    public static string FormatNodeTelemetryMetaLine(NodeGpuChartCardState st)
    {
        var parts = new List<string>(4);
        if (!string.IsNullOrWhiteSpace(st.WorkerPhase))
            parts.Add(ClusterTelemetryFormatter.FormatWorkerPhase(st.WorkerPhase));
        string tier = ClusterTelemetryFormatter.FormatTrainingTierBadge(st.AssignedTrainingTier);
        string infRole = ClusterTelemetryFormatter.FormatInferenceRoleBadge(st.AssignedInferenceRole);
        if (!string.IsNullOrEmpty(tier) && !string.Equals(st.AssignedTrainingTier, "solo_excluded", StringComparison.OrdinalIgnoreCase))
            parts.Add(tier);
        else if (!string.IsNullOrEmpty(infRole) && !string.Equals(st.AssignedInferenceRole, "offline", StringComparison.OrdinalIgnoreCase))
            parts.Add(infRole);
        string link = ClusterTelemetryFormatter.FormatLinkClassBadge(st.LinkClass, st.EstimatedBandwidthMbps);
        if (!string.IsNullOrEmpty(link))
            parts.Add(link);
        if (st.ThroughputMetric > 0.05)
            parts.Add(string.Create(CultureInfo.InvariantCulture, $"{st.ThroughputMetric:0.0}/s"));
        return string.Join(" · ", parts);
    }

    private void UpdateCardHeaders()
    {
        foreach (var (key, _, titleText, statText, metaText, vramBar, errBanner, errText) in _cardVisuals)
        {
            if (!_seriesByNode.TryGetValue(key, out var st)) continue;
            string roleTag = st.Role.ToLowerInvariant() switch
            {
                "server" => "SRV",
                "node" => "NODE",
                _ => "HOST"
            };
            titleText.Text = $"{st.MachineName} [{roleTag}]";
            titleText.ToolTip = string.IsNullOrWhiteSpace(st.GpuName) ? st.MachineName : $"{st.MachineName} · {st.GpuName}";
            statText.Text = string.Create(
                CultureInfo.InvariantCulture,
                $"G {st.UtilPct}% · V {st.VramUsedMb / 1024.0:0.0}/{st.VramTotalMb / 1024.0:0.0}G");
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

            bool hasErr = !string.IsNullOrWhiteSpace(st.WorkerError)
                || string.Equals(st.WorkerPhase, "error", StringComparison.OrdinalIgnoreCase);
            if (hasErr)
            {
                errText.Text = !string.IsNullOrWhiteSpace(st.WorkerError)
                    ? $"ERR: {st.WorkerError}"
                    : "ERR: Worker reported error phase";
                errBanner.Visibility = Visibility.Visible;
            }
            else
            {
                errText.Text = "";
                errBanner.Visibility = Visibility.Collapsed;
            }
        }
    }

    public void RedrawCharts()
    {
        if (Visibility != Visibility.Visible) return;
        var blue = LocalChartRenderer.GetBrushColor(this, "AccentPrimary", Color.FromRgb(71, 163, 255));
        var purple = LocalChartRenderer.GetBrushColor(this, "SignalGitHub", Color.FromRgb(192, 132, 252));

        if (_layoutMode == ClusterGpuLayoutMode.Single)
        {
            LocalChartRenderer.DrawHighFidelityChart(this, SingleGpuCanvas, _lastSnap.GpuHistory, _lastSnap.VramHistory, 100.0, blue, purple, "%");
            return;
        }

        foreach (var (key, canvas, _, _, _, _, _, _) in _cardVisuals)
        {
            if (!_seriesByNode.TryGetValue(key, out var st)) continue;
            List<double> plotGpu = st.GpuHistory.Count == 1 ? new List<double> { st.GpuHistory[0], st.GpuHistory[0] } : st.GpuHistory;
            List<double> plotVram = st.VramHistory.Count == 1 ? new List<double> { st.VramHistory[0], st.VramHistory[0] } : st.VramHistory;
            LocalChartRenderer.DrawHighFidelityChart(this, canvas, plotGpu, plotVram, 100.0, blue, purple, "%");
        }
    }

    private void Charts_SizeChanged(object sender, SizeChangedEventArgs e) => RedrawCharts();
}
