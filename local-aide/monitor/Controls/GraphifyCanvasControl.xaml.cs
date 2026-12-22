using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Threading;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Theming;

namespace LocalAideMonitor.Controls;

public partial class GraphifyCanvasControl : UserControl
{
    private sealed class FiveLayerVisualHost : FrameworkElement
    {
        private readonly VisualCollection _children;
        public readonly DrawingVisual GridLayer = new();
        public readonly DrawingVisual EdgesLayer = new();
        public readonly DrawingVisual NodesLayer = new();
        public readonly DrawingVisual HighlightsLayer = new();
        public readonly DrawingVisual HudLayer = new();

        public FiveLayerVisualHost()
        {
            _children = new VisualCollection(this) { GridLayer, EdgesLayer, NodesLayer, HighlightsLayer, HudLayer };
            foreach (DrawingVisual v in new[] { GridLayer, EdgesLayer, NodesLayer, HighlightsLayer, HudLayer })
                RenderOptions.SetEdgeMode(v, EdgeMode.Aliased);
        }

        protected override int VisualChildrenCount => _children.Count;
        protected override Visual GetVisualChild(int index) => _children[index];
    }

    private readonly FiveLayerVisualHost _host = new();
    private readonly GraphInteractionState _state = new();
    private readonly DispatcherTimer _searchDebounce;
    private readonly Dictionary<int, Rect> _commScreenRects = new();
    private readonly Dictionary<string, Rect> _symScreenRects = new();

    private JStackWorkflowCoordinator? _coordinator;
    private string _repoRoot = "";
    private IReadOnlyList<TouchedFileInputDto> _touchedFiles = Array.Empty<TouchedFileInputDto>();
    private GraphProjectionDto _projection = GraphProjectionDto.Empty("no_repo");
    private CancellationTokenSource? _projCts;

    private bool _isDragging;
    private Point _dragStart;
    private double _dragPanStartX;
    private double _dragPanStartY;
    private int _labeledHubCount;
    private int _minorDotCount;
    private bool _dragMoved;
    private string _lastTouchedHash = "";

    public GraphifyCanvasControl()
    {
        InitializeComponent();
        CanvasHostGrid.Children.Insert(0, _host);

        _searchDebounce = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(85) };
        _searchDebounce.Tick += (_, _) =>
        {
            _searchDebounce.Stop();
            _state.SearchQuery = SearchBox.Text ?? "";
            _ = RequestProjectionAsync(forceReload: false);
        };

        CanvasViewport.SizeChanged += (_, _) => RedrawAllLayers();
        CanvasViewport.MouseLeftButtonDown += Viewport_MouseDown;
        CanvasViewport.MouseMove += Viewport_MouseMove;
        CanvasViewport.MouseLeftButtonUp += Viewport_MouseUp;
        CanvasViewport.MouseWheel += Viewport_MouseWheel;
        ThemeManager.Instance.ThemeChanged += _ => Dispatcher.BeginInvoke(new Action(RedrawAllLayers));
    }

    public void AttachCoordinator(JStackWorkflowCoordinator coordinator)
    {
        _coordinator = coordinator;
    }

    public void SetContext(string repoRoot, IReadOnlyList<TouchedFileInputDto> touchedFiles)
    {
        string norm = ChatDiscoveryService.NormalizePath(repoRoot);
        string touchedSig = string.Join("|", (touchedFiles ?? Array.Empty<TouchedFileInputDto>())
            .OrderBy(t => t.Path, StringComparer.OrdinalIgnoreCase)
            .Select(t => $"{t.Path}:{t.Kind}"));

        bool repoChanged = !string.Equals(_repoRoot, norm, StringComparison.OrdinalIgnoreCase);
        bool touchedChanged = !string.Equals(_lastTouchedHash, touchedSig, StringComparison.Ordinal);

        if (!repoChanged && !touchedChanged && _projection.Status == "ready")
            return;

        _repoRoot = norm;
        _touchedFiles = touchedFiles ?? Array.Empty<TouchedFileInputDto>();
        _lastTouchedHash = touchedSig;

        if (repoChanged)
        {
            _state.ExpandedCommunities.Clear();
            _state.SelectedCommunityId = null;
            _state.SelectedSymbolId = null;
            _state.PanX = 0;
            _state.PanY = 0;
            _state.Zoom = 1.0;
            CloseInspector();
        }

        _ = RequestProjectionAsync(forceReload: false);
    }

    public async Task RequestProjectionAsync(bool forceReload)
    {
        _projCts?.Cancel();
        var cts = new CancellationTokenSource();
        _projCts = cts;

        if (_coordinator == null || string.IsNullOrWhiteSpace(_repoRoot))
        {
            ApplyProjection(GraphProjectionDto.Empty("no_repo"));
            return;
        }

        var req = new GraphProjectionRequestDto
        {
            ExpandedCommunities = _state.ExpandedCommunities.ToList(),
            SearchQuery = _state.SearchQuery,
            TouchedFiles = _touchedFiles.ToList(),
            TouchedOnly = _state.TouchedOnly,
            ForceReload = forceReload,
            MaxSymbolsPerCommunity = 160
        };

        try
        {
            var dto = await _coordinator.ProjectGraphAsync(_repoRoot, req, cts.Token);
            if (cts.IsCancellationRequested) return;
            await Dispatcher.InvokeAsync(() => ApplyProjection(dto));
        }
        catch (OperationCanceledException) { }
        catch (Exception ex)
        {
            await Dispatcher.InvokeAsync(() => ApplyProjection(GraphProjectionDto.Empty("error", ex.Message, _repoRoot)));
        }
    }

    private void ApplyProjection(GraphProjectionDto dto)
    {
        _projection = dto;
        OpenHtmlBtn.IsEnabled = dto.GraphHtmlExists;

        if (dto.Status == "ready")
        {
            EmptyStatePanel.Visibility = Visibility.Collapsed;
            RepoHeaderText.Text = $"GRAPHIFY · {dto.RepoName.ToUpperInvariant()}";
            StatsBadgeText.Text = $"rev {dto.Revision} · {dto.Stats.TotalNodes:N0}n / {dto.Stats.TotalEdges:N0}e / {dto.Stats.TotalCommunities}c · {dto.ComputeMs:0.0}ms"
                                + (dto.TouchedNodeCount > 0 ? $" · {dto.TouchedNodeCount} touched" : "")
                                + (dto.MatchedCount > 0 ? $" · {dto.MatchedCount} hits" : "");
            DeltaSummaryText.Text = string.IsNullOrWhiteSpace(dto.DeltaSummary)
                ? "Click any community cluster to expand symbols · drag to pan · scroll to zoom"
                : dto.DeltaSummary;
        }
        else if (dto.Status == "no_repo")
        {
            RepoHeaderText.Text = "GRAPHIFY AST MAP";
            StatsBadgeText.Text = "no workspace linked";
            DeltaSummaryText.Text = "";
            EmptyStatePanel.Visibility = Visibility.Visible;
            EmptyTitleText.Text = "[ NO WORKSPACE REPO LINKED ]";
            EmptyBodyText.Text = "This chat has no local repository workspace attached yet. Select a repo-backed chat tab or open a workspace in Antigravity / Cursor.";
            BuildGraphBtn.Visibility = Visibility.Collapsed;
        }
        else if (dto.Status == "missing")
        {
            RepoHeaderText.Text = $"GRAPHIFY · {dto.RepoName.ToUpperInvariant()}";
            StatsBadgeText.Text = "index missing";
            DeltaSummaryText.Text = dto.RepoRoot;
            EmptyStatePanel.Visibility = Visibility.Visible;
            EmptyTitleText.Text = "[ NO GRAPHIFY INDEX FOUND ]";
            EmptyBodyText.Text = $"Checked: {dto.RepoRoot}\\graphify-out\\graph.json\nClick below to run zero-LLM AST extraction.";
            BuildGraphBtn.Visibility = Visibility.Visible;
        }
        else
        {
            RepoHeaderText.Text = "GRAPHIFY ENGINE STATUS";
            StatsBadgeText.Text = "error";
            EmptyStatePanel.Visibility = Visibility.Visible;
            EmptyTitleText.Text = "[ GRAPHIFY ERROR ]";
            EmptyBodyText.Text = dto.Error ?? "Unable to project graph.";
            BuildGraphBtn.Visibility = Visibility.Collapsed;
        }

        RedrawAllLayers();
        UpdateInspectorIfOpen();
    }

    private Point WorldToScreen(double wx, double wy, double viewW, double viewH)
    {
        double padX = Math.Min(56.0, viewW * 0.08);
        double padY = Math.Min(26.0, viewH * 0.07);
        double spanX = Math.Max(180.0, viewW - padX * 2.0);
        double spanY = Math.Max(140.0, viewH - padY * 2.0);
        double cx = viewW / 2.0;
        double cy = viewH / 2.0;
        double sx = (padX + wx * spanX - cx) * _state.Zoom + cx + _state.PanX;
        double sy = (padY + wy * spanY - cy) * _state.Zoom + cy + _state.PanY;
        return new Point(Math.Round(sx), Math.Round(sy));
    }

    private void RedrawAllLayers()
    {
        double w = CanvasViewport.ActualWidth;
        double h = CanvasViewport.ActualHeight;
        if (w <= 20 || h <= 20) return;

        DrawGridLayer(w, h);
        _commScreenRects.Clear();
        _symScreenRects.Clear();

        if (_projection.Status != "ready")
        {
            ClearLayer(_host.EdgesLayer);
            ClearLayer(_host.NodesLayer);
            ClearLayer(_host.HighlightsLayer);
            ClearLayer(_host.HudLayer);
            return;
        }

        DrawEdgesLayer(w, h);
        DrawNodesLayer(w, h);
        DrawHighlightsLayer(w, h);
        DrawHudLayer(w, h);
    }

    private static void ClearLayer(DrawingVisual v)
    {
        using var dc = v.RenderOpen();
    }

    private void DrawGridLayer(double w, double h)
    {
        var gridBrush = TryFindResource("ChartGridStroke") as Brush ?? Brushes.DimGray;
        var pen = new Pen(gridBrush, 1.0);
        pen.Freeze();

        using var dc = _host.GridLayer.RenderOpen();
        double step = Math.Clamp(40.0 * _state.Zoom, 24.0, 96.0);
        double ox = ((_state.PanX % step) + step) % step;
        double oy = ((_state.PanY % step) + step) % step;
        for (double x = ox; x < w; x += step)
            dc.DrawLine(pen, new Point(Math.Round(x) + 0.5, 0), new Point(Math.Round(x) + 0.5, h));
        for (double y = oy; y < h; y += step)
            dc.DrawLine(pen, new Point(0, Math.Round(y) + 0.5), new Point(w, Math.Round(y) + 0.5));
    }

    private void DrawEdgesLayer(double w, double h)
    {
        var edgeBrush = TryFindResource("GraphEdgeStroke") as Brush ?? Brushes.DimGray;
        var touchedBrush = TryFindResource("GraphEdgeTouchedStroke") as Brush ?? Brushes.White;
        var normalPen = new Pen(edgeBrush, 1.0);
        var touchedPen = new Pen(touchedBrush, 1.25);
        var dashedPen = new Pen(edgeBrush, 1.0) { DashStyle = new DashStyle(new[] { 3.0, 3.0 }, 0) };
        normalPen.Freeze();
        touchedPen.Freeze();
        dashedPen.Freeze();

        var commPos = _projection.Communities.ToDictionary(c => c.Id, c => WorldToScreen(c.X, c.Y, w, h));
        var symPos = _projection.ExpandedNodes.ToDictionary(s => s.Id, s => WorldToScreen(s.X, s.Y, w, h));

        using var dc = _host.EdgesLayer.RenderOpen();

        foreach (var ce in _projection.CommunityEdges)
        {
            if (!commPos.TryGetValue(ce.SourceId, out var p1) || !commPos.TryGetValue(ce.TargetId, out var p2))
                continue;
            if (!IsSegmentNearViewport(p1, p2, w, h)) continue;
            dc.DrawLine(ce.Touched ? touchedPen : normalPen, p1, p2);
        }

        foreach (var se in _projection.ExpandedEdges)
        {
            if (!symPos.TryGetValue(se.SourceId, out var p1) || !symPos.TryGetValue(se.TargetId, out var p2))
                continue;
            if (!IsSegmentNearViewport(p1, p2, w, h)) continue;
            Pen p = se.Touched
                ? touchedPen
                : (string.Equals(se.Relation, "imports", StringComparison.OrdinalIgnoreCase) ? dashedPen : normalPen);
            dc.DrawLine(p, p1, p2);
        }
    }

    private void DrawNodesLayer(double w, double h)
    {
        var fill = TryFindResource("GraphNodeFill") as Brush ?? Brushes.Black;
        var stroke = TryFindResource("GraphNodeStroke") as Brush ?? Brushes.Gray;
        var textPrimary = TryFindResource("TextPrimary") as Brush ?? Brushes.White;
        var textSec = TryFindResource("TextSecondary") as Brush ?? Brushes.LightGray;
        var invertBg = TryFindResource("TerminalInvertBg") as Brush ?? Brushes.White;
        var invertFg = TryFindResource("TerminalInvertFg") as Brush ?? Brushes.Black;
        var borderActive = TryFindResource("BorderActive") as Brush ?? Brushes.White;

        var monoTypeface = new Typeface(new FontFamily("Cascadia Mono, Consolas, Courier New"), FontStyles.Normal, FontWeights.SemiBold, FontStretches.Normal);
        double dpi = VisualTreeHelper.GetDpi(this).PixelsPerDip;
        bool hasSearch = !string.IsNullOrWhiteSpace(_state.SearchQuery);

        var normalPen = new Pen(stroke, 1.0);
        var activePen = new Pen(borderActive, 2.0);
        normalPen.Freeze();
        activePen.Freeze();

        using var dc = _host.NodesLayer.RenderOpen();

        // 1. L0 Communities: strict two-pass Z-ordering so minor background pixel dots
        //    NEVER draw on top of or obscure foreground labeled hub boxes.
        var orderedComms = _projection.Communities
            .OrderByDescending(c => c.Expanded)
            .ThenByDescending(c => c.TouchedByChat)
            .ThenByDescending(c => c.SearchMatched)
            .ThenByDescending(c => c.NodeCount)
            .ToList();

        int maxFullLabels = _state.Zoom >= 1.85 ? 140 : (_state.Zoom >= 1.3 ? 64 : 38);
        var placedLabelRects = new List<Rect>(Math.Min(maxFullLabels, orderedComms.Count));
        var minorDraws = new List<(CommunityNodeDto Comm, Rect Rect, bool Dim)>();
        var majorDraws = new List<(CommunityNodeDto Comm, Rect Rect, string Label, bool Dim)>();
        var expandedDraws = new List<(CommunityNodeDto Comm, Point Pt)>();

        foreach (var c in orderedComms)
        {
            var pt = WorldToScreen(c.X, c.Y, w, h);
            if (pt.X < -120 || pt.X > w + 120 || pt.Y < -60 || pt.Y > h + 60)
                continue;

            if (c.Expanded)
            {
                expandedDraws.Add((c, pt));
                continue;
            }

            bool dim = hasSearch && !c.SearchMatched;
            string label = $"{Truncate(c.Name, 15)} [{c.NodeCount}]";
            double boxW = Math.Clamp(Math.Round(label.Length * 6.4 + 14), 60, 162);
            double boxH = 22;
            var fullRect = new Rect(Math.Round(pt.X - boxW / 2), Math.Round(pt.Y - boxH / 2), boxW, boxH);
            var padded = new Rect(fullRect.Left - 5, fullRect.Top - 5, fullRect.Width + 10, fullRect.Height + 10);

            bool mustShowLabel = c.TouchedByChat || c.SearchMatched;
            bool overlaps = placedLabelRects.Any(r => r.IntersectsWith(padded));
            bool underCap = majorDraws.Count < maxFullLabels;

            if ((mustShowLabel && !overlaps) || (underCap && !overlaps))
            {
                placedLabelRects.Add(fullRect);
                majorDraws.Add((c, fullRect, label, dim));
            }
            else if (mustShowLabel)
            {
                // Even if crowded, keep touched/search-matched visible cleanly with a slight vertical nudge
                placedLabelRects.Add(fullRect);
                majorDraws.Add((c, fullRect, label, dim));
            }
            else
            {
                double sz = Math.Clamp(Math.Round(5 + Math.Sqrt(c.NodeCount) * 0.7), 6, 9);
                var tileRect = new Rect(Math.Round(pt.X - sz / 2), Math.Round(pt.Y - sz / 2), sz, sz);
                minorDraws.Add((c, tileRect, dim));
            }
        }

        // Pass 1A: Subtle minor community tiles (background layer — never obscures hub labels)
        var minorPen = new Pen(stroke, 1.0);
        minorPen.Freeze();
        foreach (var (c, tileRect, dim) in minorDraws)
        {
            _commScreenRects[c.Id] = tileRect;
            dc.PushOpacity(dim ? 0.16 : 0.48);
            dc.DrawRectangle(fill, minorPen, tileRect);
            dc.Pop();
        }

        // Pass 1B: Expanded community pockets
        foreach (var (c, pt) in expandedDraws)
        {
            double pocketPx = Math.Max(80.0, c.Radius * 2.4 * Math.Min(w, h) * _state.Zoom);
            var pocketRect = new Rect(Math.Round(pt.X - pocketPx), Math.Round(pt.Y - pocketPx), Math.Round(pocketPx * 2), Math.Round(pocketPx * 2));
            var pocketPen = new Pen(stroke, 1.0) { DashStyle = new DashStyle(new[] { 4.0, 3.0 }, 0) };
            pocketPen.Freeze();
            dc.DrawRectangle(null, pocketPen, pocketRect);

            var hdrRect = new Rect(pocketRect.Left, pocketRect.Top - 18, Math.Min(pocketRect.Width, 190), 18);
            _commScreenRects[c.Id] = hdrRect;
            dc.DrawRectangle(invertBg, activePen, hdrRect);
            DrawCrispText(dc, $"[-] {Truncate(c.Name, 18)} [{c.NodeCount}]", monoTypeface, 10.0, invertFg, new Point(hdrRect.Left + 4, hdrRect.Top + 2), dpi);
        }

        // Pass 1C: Crisp non-overlapping foreground labeled community cards (drawn LAST on top)
        foreach (var (c, fullRect, label, dim) in majorDraws)
        {
            _commScreenRects[c.Id] = fullRect;
            if (dim) dc.PushOpacity(0.25);

            Brush bg = c.SearchMatched ? invertBg : fill;
            Brush fg = c.SearchMatched ? invertFg : textPrimary;
            Pen pen = c.TouchedByChat ? activePen : normalPen;
            dc.DrawRectangle(bg, pen, fullRect);

            if (c.TouchedByChat)
            {
                var pipBrush = ResolveTouchBrush(c.TouchKind);
                dc.DrawRectangle(pipBrush, null, new Rect(fullRect.Right - 6, fullRect.Top + 2, 4, 4));
            }
            DrawCrispText(dc, label, monoTypeface, 9.5, fg, new Point(fullRect.Left + 5, fullRect.Top + 4), dpi);

            if (dim) dc.Pop();
        }
        _labeledHubCount = majorDraws.Count;
        _minorDotCount = minorDraws.Count;

        // 2. L1 Expanded Symbols
        foreach (var s in _projection.ExpandedNodes)
        {
            var pt = WorldToScreen(s.X, s.Y, w, h);
            double sw = Math.Clamp(Math.Round(72 * Math.Sqrt(_state.Zoom)), 46, 130);
            double sh = 18;
            var rect = new Rect(Math.Round(pt.X - sw / 2), Math.Round(pt.Y - sh / 2), sw, sh);
            _symScreenRects[s.Id] = rect;
            if (rect.Right < -20 || rect.Left > w + 20 || rect.Bottom < -20 || rect.Top > h + 20)
                continue;

            bool dim = hasSearch && !s.SearchMatched;
            if (dim) dc.PushOpacity(0.25);

            Brush bg = s.SearchMatched ? invertBg : fill;
            Brush fg = s.SearchMatched ? invertFg : (s.TouchedByChat ? textPrimary : textSec);
            Pen pen = s.TouchedByChat ? activePen : normalPen;
            dc.DrawRectangle(bg, pen, rect);

            if (s.TouchedByChat)
            {
                dc.DrawRectangle(ResolveTouchBrush(s.TouchKind), null, new Rect(rect.Right - 5, rect.Top + 2, 3, 3));
            }

            string prefix = s.Callable ? "ƒ " : "";
            DrawCrispText(dc, Truncate(prefix + s.Label, 14), monoTypeface, 9.5, fg, new Point(rect.Left + 3, rect.Top + 2), dpi);
            if (dim) dc.Pop();
        }
    }

    private void DrawHighlightsLayer(double w, double h)
    {
        var borderActive = TryFindResource("BorderActive") as Brush ?? Brushes.White;
        var hoverPen = new Pen(borderActive, 2.0);
        hoverPen.Freeze();

        using var dc = _host.HighlightsLayer.RenderOpen();

        if (_state.SelectedCommunityId.HasValue && _commScreenRects.TryGetValue(_state.SelectedCommunityId.Value, out var selCR))
            dc.DrawRectangle(null, hoverPen, Rect.Inflate(selCR, 2, 2));
        if (_state.SelectedSymbolId != null && _symScreenRects.TryGetValue(_state.SelectedSymbolId, out var selSR))
            dc.DrawRectangle(null, hoverPen, Rect.Inflate(selSR, 2, 2));

        if (_state.HoveredCommunityId.HasValue && _commScreenRects.TryGetValue(_state.HoveredCommunityId.Value, out var hovCR))
            dc.DrawRectangle(null, hoverPen, Rect.Inflate(hovCR, 1, 1));
        if (_state.HoveredSymbolId != null && _symScreenRects.TryGetValue(_state.HoveredSymbolId, out var hovSR))
            dc.DrawRectangle(null, hoverPen, Rect.Inflate(hovSR, 1, 1));
    }

    private void DrawHudLayer(double w, double h)
    {
        using var dc = _host.HudLayer.RenderOpen();
        HoverStatusText.Text = BuildHoverText();
    }

    private string BuildHoverText()
    {
        if (_state.HoveredSymbolId != null)
        {
            var sym = _projection.ExpandedNodes.FirstOrDefault(s => s.Id == _state.HoveredSymbolId);
            if (sym != null)
                return $"{sym.Label} · {sym.SourceFile}:{sym.SourceLocation} · deg {sym.Degree} · zoom {_state.Zoom * 100:0}%";
        }
        if (_state.HoveredCommunityId.HasValue)
        {
            var comm = _projection.Communities.FirstOrDefault(c => c.Id == _state.HoveredCommunityId.Value);
            if (comm != null)
                return $"cluster {comm.Name} ({comm.NodeCount} nodes, {comm.FileCount} files) · click to {(comm.Expanded ? "collapse" : "expand")} · zoom {_state.Zoom * 100:0}%";
        }
        return $"{_labeledHubCount} hubs · {_minorDotCount} minor · zoom {_state.Zoom * 100:0}% · {_state.ExpandedCommunities.Count} expanded";
    }

    private Brush ResolveTouchBrush(string kind) => (TryFindResource(kind switch
    {
        "edit" => "SignalLocal",
        "read" => "SignalCloud",
        "blocked" => "SignalWarning",
        "search" => "SignalGemini",
        _ => "GraphNodeTouchedStroke"
    }) as Brush) ?? Brushes.LimeGreen;

    private static bool IsSegmentNearViewport(Point a, Point b, double w, double h)
        => !(Math.Max(a.X, b.X) < -40 || Math.Min(a.X, b.X) > w + 40 || Math.Max(a.Y, b.Y) < -40 || Math.Min(a.Y, b.Y) > h + 40);

    private static void DrawCrispText(DrawingContext dc, string text, Typeface tf, double size, Brush brush, Point pt, double dpi)
    {
        var ft = new FormattedText(text, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, tf, size, brush, dpi);
        dc.DrawText(ft, new Point(Math.Round(pt.X), Math.Round(pt.Y)));
    }

    private static string Truncate(string s, int max) => s.Length <= max ? s : s[..(max - 1)] + "…";

    private (int? CommId, string? SymId) HitTestScreen(Point p)
    {
        foreach (var kv in _symScreenRects)
            if (kv.Value.Contains(p)) return (null, kv.Key);
        foreach (var kv in _commScreenRects)
            if (kv.Value.Contains(p)) return (kv.Key, null);
        return (null, null);
    }

    private void Viewport_MouseDown(object sender, MouseButtonEventArgs e)
    {
        _isDragging = true;
        _dragMoved = false;
        _dragStart = e.GetPosition(CanvasViewport);
        _dragPanStartX = _state.PanX;
        _dragPanStartY = _state.PanY;
        CanvasViewport.CaptureMouse();
    }

    private void Viewport_MouseMove(object sender, MouseEventArgs e)
    {
        var p = e.GetPosition(CanvasViewport);
        if (_isDragging)
        {
            double dx = p.X - _dragStart.X;
            double dy = p.Y - _dragStart.Y;
            if (Math.Abs(dx) > 3 || Math.Abs(dy) > 3) _dragMoved = true;
            _state.PanX = _dragPanStartX + dx;
            _state.PanY = _dragPanStartY + dy;
            RedrawAllLayers();
            return;
        }

        var (cid, sid) = HitTestScreen(p);
        if (cid != _state.HoveredCommunityId || sid != _state.HoveredSymbolId)
        {
            _state.HoveredCommunityId = cid;
            _state.HoveredSymbolId = sid;
            DrawHighlightsLayer(CanvasViewport.ActualWidth, CanvasViewport.ActualHeight);
            DrawHudLayer(CanvasViewport.ActualWidth, CanvasViewport.ActualHeight);
        }
    }

    private void Viewport_MouseUp(object sender, MouseButtonEventArgs e)
    {
        if (!_isDragging) return;
        _isDragging = false;
        CanvasViewport.ReleaseMouseCapture();

        if (!_dragMoved)
        {
            var p = e.GetPosition(CanvasViewport);
            var (cid, sid) = HitTestScreen(p);
            if (sid != null)
            {
                _state.SelectedSymbolId = sid;
                _state.SelectedCommunityId = null;
                ShowSymbolInspector(sid);
                DrawHighlightsLayer(CanvasViewport.ActualWidth, CanvasViewport.ActualHeight);
            }
            else if (cid.HasValue)
            {
                _state.SelectedCommunityId = cid.Value;
                _state.SelectedSymbolId = null;
                if (_state.ExpandedCommunities.Contains(cid.Value))
                    _state.ExpandedCommunities.Remove(cid.Value);
                else
                    _state.ExpandedCommunities.Add(cid.Value);
                ShowCommunityInspector(cid.Value);
                _ = RequestProjectionAsync(forceReload: false);
            }
        }
    }

    private void Viewport_MouseWheel(object sender, MouseWheelEventArgs e)
    {
        double factor = e.Delta > 0 ? 1.15 : (1.0 / 1.15);
        double nextZoom = Math.Clamp(_state.Zoom * factor, 0.30, 5.5);
        var p = e.GetPosition(CanvasViewport);
        double cx = CanvasViewport.ActualWidth / 2.0;
        double cy = CanvasViewport.ActualHeight / 2.0;
        double scale = nextZoom / _state.Zoom;
        _state.PanX = (p.X - cx) - scale * (p.X - cx - _state.PanX);
        _state.PanY = (p.Y - cy) - scale * (p.Y - cy - _state.PanY);
        _state.Zoom = nextZoom;
        RedrawAllLayers();
    }

    private void ShowCommunityInspector(int cid)
    {
        var comm = _projection.Communities.FirstOrDefault(c => c.Id == cid);
        if (comm == null) return;
        InspectorCol.Width = new GridLength(240);
        InspectorPanel.Visibility = Visibility.Visible;
        InspectorKindText.Text = $"[ CLUSTER #{comm.Id} ]";
        InspectorTitleText.Text = comm.Name;
        InspectorPathText.Text = $"{comm.NodeCount} symbols · {comm.FileCount} files";
        InspectorMetaText.Text = comm.TouchedByChat
            ? $"Touched by chat ({comm.TouchedCount} nodes, kind: {comm.TouchKind})"
            : "Not touched by active chat";
        InspectorListText.Text = comm.TopFiles.Count > 0 ? string.Join("\n", comm.TopFiles) : "(no source files)";
        ExpandToggleInspectorBtn.Visibility = Visibility.Visible;
        ExpandToggleInspectorBtn.Content = _state.ExpandedCommunities.Contains(cid) ? "[ COLLAPSE CLUSTER ]" : "[ EXPAND SYMBOLS ]";
        CopyDefCmdBtn.Visibility = Visibility.Collapsed;
    }

    private void ShowSymbolInspector(string sid)
    {
        var sym = _projection.ExpandedNodes.FirstOrDefault(s => s.Id == sid);
        if (sym == null) return;
        InspectorCol.Width = new GridLength(240);
        InspectorPanel.Visibility = Visibility.Visible;
        InspectorKindText.Text = sym.Callable ? "[ CALLABLE SYMBOL ]" : "[ SYMBOL ]";
        InspectorTitleText.Text = sym.Label;
        InspectorPathText.Text = string.IsNullOrWhiteSpace(sym.SourceLocation) ? sym.SourceFile : $"{sym.SourceFile}:{sym.SourceLocation}";
        InspectorMetaText.Text = $"Cluster #{sym.CommunityId} · degree {sym.Degree} · {(sym.TouchedByChat ? $"touched ({sym.TouchKind})" : "untouched")}";
        var rels = _projection.ExpandedEdges
            .Where(e => e.SourceId == sid || e.TargetId == sid)
            .Take(12)
            .Select(e => e.SourceId == sid ? $"-> [{e.Relation}] {ShortSym(e.TargetId)}" : $"<- [{e.Relation}] {ShortSym(e.SourceId)}")
            .ToList();
        InspectorListText.Text = rels.Count > 0 ? string.Join("\n", rels) : "(no visible intra-cluster edges)";
        ExpandToggleInspectorBtn.Visibility = Visibility.Collapsed;
        CopyDefCmdBtn.Visibility = Visibility.Visible;
    }

    private void UpdateInspectorIfOpen()
    {
        if (InspectorPanel.Visibility != Visibility.Visible) return;
        if (_state.SelectedSymbolId != null) ShowSymbolInspector(_state.SelectedSymbolId);
        else if (_state.SelectedCommunityId.HasValue) ShowCommunityInspector(_state.SelectedCommunityId.Value);
    }

    private void CloseInspector()
    {
        InspectorCol.Width = new GridLength(0);
        InspectorPanel.Visibility = Visibility.Collapsed;
    }

    private string ShortSym(string id)
    {
        var n = _projection.ExpandedNodes.FirstOrDefault(s => s.Id == id);
        return n != null ? n.Label : (id.Length > 20 ? id[^20..] : id);
    }

    private void SearchBox_TextChanged(object sender, TextChangedEventArgs e)
    {
        _searchDebounce.Stop();
        _searchDebounce.Start();
    }

    private void TouchedOnly_Click(object sender, RoutedEventArgs e)
    {
        _state.TouchedOnly = !_state.TouchedOnly;
        TouchedOnlyBtn.SetResourceReference(Button.BackgroundProperty, _state.TouchedOnly ? "TerminalInvertBg" : "SurfaceControl");
        TouchedOnlyBtn.SetResourceReference(Button.ForegroundProperty, _state.TouchedOnly ? "TerminalInvertFg" : "TextPrimary");
        _ = RequestProjectionAsync(forceReload: false);
    }

    private void FitCamera_Click(object sender, RoutedEventArgs e)
    {
        _state.PanX = 0;
        _state.PanY = 0;
        _state.Zoom = 1.0;
        RedrawAllLayers();
    }

    private void CollapseAll_Click(object sender, RoutedEventArgs e)
    {
        _state.ExpandedCommunities.Clear();
        _state.SelectedSymbolId = null;
        _ = RequestProjectionAsync(forceReload: false);
    }

    private async void RefreshAst_Click(object sender, RoutedEventArgs e)
    {
        if (_coordinator == null || string.IsNullOrWhiteSpace(_repoRoot)) return;
        RefreshAstBtn.IsEnabled = false;
        DeltaSummaryText.Text = "Running python -m graphify auto refresh...";
        var (ok, msg) = await _coordinator.RefreshGraphifyAstAsync(_repoRoot);
        RefreshAstBtn.IsEnabled = true;
        DeltaSummaryText.Text = ok ? msg : $"Refresh failed: {msg}";
        await RequestProjectionAsync(forceReload: true);
    }

    private void OpenHtml_Click(object sender, RoutedEventArgs e)
    {
        if (_projection.GraphHtmlExists)
            JStackWorkflowCoordinator.OpenGraphHtml(_projection.GraphHtmlPath);
    }

    private void CloseInspector_Click(object sender, RoutedEventArgs e) => CloseInspector();

    private void ExpandSelectedCommunity_Click(object sender, RoutedEventArgs e)
    {
        if (!_state.SelectedCommunityId.HasValue) return;
        int cid = _state.SelectedCommunityId.Value;
        if (_state.ExpandedCommunities.Contains(cid)) _state.ExpandedCommunities.Remove(cid);
        else _state.ExpandedCommunities.Add(cid);
        _ = RequestProjectionAsync(forceReload: false);
    }

    private void CopyDefCmd_Click(object sender, RoutedEventArgs e)
    {
        if (_state.SelectedSymbolId == null || _coordinator == null) return;
        var sym = _projection.ExpandedNodes.FirstOrDefault(s => s.Id == _state.SelectedSymbolId);
        if (sym == null) return;
        string py = _coordinator.ResolveGraphifyPythonPath();
        try { Clipboard.SetText($"\"{py}\" -m graphify def {sym.Label}"); } catch { }
        HoverStatusText.Text = $"Copied: -m graphify def {sym.Label}";
    }
}
