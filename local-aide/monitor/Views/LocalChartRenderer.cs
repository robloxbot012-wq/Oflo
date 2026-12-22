using System;
using System.Collections.Generic;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Shapes;

namespace LocalAideMonitor.Views;

internal static class LocalChartRenderer
{
    public static void DrawTestingLossOverlay(
        Canvas canvas,
        List<double> testHist,
        List<int>? stepIndices,
        int trainPointCount,
        double yMax,
        Color testColor)
    {
        if (testHist.Count == 0) return;
        RenderOptions.SetEdgeMode(canvas, EdgeMode.Aliased);
        double totalW = canvas.ActualWidth;
        double totalH = canvas.ActualHeight;
        if (totalW < 60 || totalH < 40) return;

        const double padL = 38, padR = 8, padT = 8, padB = 18;
        double plotW = totalW - padL - padR;
        double plotH = totalH - padT - padB;
        if (plotW < 20 || plotH < 20) return;

        var pts = new List<Point>(testHist.Count);
        bool useStepMap = stepIndices != null && stepIndices.Count == testHist.Count && trainPointCount >= 2;
        for (int i = 0; i < testHist.Count; i++)
        {
            double fracX = useStepMap
                ? Math.Clamp(stepIndices![i] / Math.Max(1.0, trainPointCount - 1.0), 0.0, 1.0)
                : (testHist.Count == 1 ? 0.5 : (double)i / (testHist.Count - 1));
            double normY = yMax > 0 ? Math.Clamp(testHist[i] / yMax, 0.0, 1.0) : 0.0;
            pts.Add(new Point(padL + fracX * plotW, padT + (1.0 - normY) * plotH));
        }

        if (pts.Count >= 2)
        {
            var geo = BuildSmoothPath(pts, false, 0);
            canvas.Children.Add(new Path
            {
                Data = geo,
                Stroke = new SolidColorBrush(Color.FromArgb(220, testColor.R, testColor.G, testColor.B)),
                StrokeThickness = 2.0,
                StrokeDashArray = new DoubleCollection { 5, 3 }
            });
        }

        var fillBrush = new SolidColorBrush(testColor);
        foreach (var pt in pts)
        {
            var marker = new Rectangle { Width = 6, Height = 6, Fill = fillBrush };
            Canvas.SetLeft(marker, Math.Round(pt.X - 3));
            Canvas.SetTop(marker, Math.Round(pt.Y - 3));
            canvas.Children.Add(marker);
        }
    }

    public static void DrawHighFidelityChart(
        FrameworkElement resourceOwner,
        Canvas canvas,
        List<double> primary,
        List<double>? secondary,
        double yMax,
        Color primaryColor,
        Color secondaryColor,
        string unit,
        bool fitToWidth = false,
        (double frac, string text)[]? customXTicks = null,
        string? emptyMessage = null)
    {
        canvas.Children.Clear();
        RenderOptions.SetEdgeMode(canvas, EdgeMode.Aliased);
        double totalW = canvas.ActualWidth;
        double totalH = canvas.ActualHeight;
        if (totalW < 60 || totalH < 40) return;

        const double padL = 38, padR = 8, padT = 8, padB = 18;
        double plotW = totalW - padL - padR;
        double plotH = totalH - padT - padB;
        if (plotW < 20 || plotH < 20) return;

        var gridStroke = resourceOwner.TryFindResource("ChartGridStroke") as Brush
            ?? new SolidColorBrush(Color.FromArgb(38, 139, 148, 158));
        var labelBrush = resourceOwner.TryFindResource("TextSecondary") as Brush
            ?? new SolidColorBrush(Color.FromRgb(139, 148, 158));

        double[] yFracs = { 0.0, 0.5, 1.0 };
        foreach (double f in yFracs)
        {
            double y = padT + plotH * (1.0 - f);
            canvas.Children.Add(new Line
            {
                X1 = padL, X2 = padL + plotW, Y1 = y, Y2 = y,
                Stroke = gridStroke, StrokeThickness = 1,
                StrokeDashArray = f == 0 ? null : new DoubleCollection { 3, 4 }
            });
            double val = yMax * f;
            string yLabel = unit switch
            {
                "%" => $"{val:0}%",
                "loss" => yMax >= 10 ? $"{val:0.0}" : $"{val:0.00}",
                _ => $"{val:0}"
            };
            var lbl = new TextBlock
            {
                Text = yLabel,
                FontFamily = new FontFamily("Cascadia Mono, Consolas"),
                FontSize = 10.5,
                Foreground = labelBrush,
                Width = padL - 5,
                TextAlignment = TextAlignment.Right
            };
            Canvas.SetLeft(lbl, 0);
            Canvas.SetTop(lbl, y - 6);
            canvas.Children.Add(lbl);
        }

        var xTicks = customXTicks ?? new[] { (0.0, "-2m"), (0.5, "-1m"), (1.0, "now") };
        foreach (var (frac, text) in xTicks)
        {
            double x = padL + plotW * frac;
            if (frac > 0 && frac < 1)
            {
                canvas.Children.Add(new Line
                {
                    X1 = x, X2 = x, Y1 = padT, Y2 = padT + plotH,
                    Stroke = gridStroke, StrokeThickness = 1,
                    StrokeDashArray = new DoubleCollection { 2, 4 }
                });
            }
            var xl = new TextBlock
            {
                Text = text,
                FontFamily = new FontFamily("Cascadia Mono, Consolas"),
                FontSize = 10.5,
                Foreground = labelBrush
            };
            if (frac >= 0.99)
            {
                xl.Width = 64;
                xl.TextAlignment = TextAlignment.Right;
                Canvas.SetLeft(xl, x - 64);
            }
            else if (frac <= 0.01)
            {
                Canvas.SetLeft(xl, x);
            }
            else
            {
                xl.Width = 64;
                xl.TextAlignment = TextAlignment.Center;
                Canvas.SetLeft(xl, x - 32);
            }
            Canvas.SetTop(xl, padT + plotH + 3);
            canvas.Children.Add(xl);
        }

        if (secondary != null && secondary.Count >= 2)
        {
            var secPts = MapPoints(secondary, padL, padT, plotW, plotH, yMax, fitToWidth);
            var secGeo = BuildSmoothPath(secPts, false, 0);
            canvas.Children.Add(new Path
            {
                Data = secGeo,
                Stroke = new SolidColorBrush(Color.FromArgb(180, secondaryColor.R, secondaryColor.G, secondaryColor.B)),
                StrokeThickness = 1.4,
                StrokeDashArray = new DoubleCollection { 4, 3 }
            });
        }

        if (primary == null || primary.Count < 2)
        {
            string msg = emptyMessage ?? (primary == null || primary.Count == 0
                ? "Waiting for real samples..."
                : $"Collecting real samples ({primary.Count}s)...");
            var waitLbl = new TextBlock
            {
                Text = msg,
                Foreground = labelBrush,
                FontSize = 11.5
            };
            Canvas.SetLeft(waitLbl, padL + 8);
            Canvas.SetTop(waitLbl, padT + plotH / 2 - 8);
            canvas.Children.Add(waitLbl);
            return;
        }

        var pts = MapPoints(primary, padL, padT, plotW, plotH, yMax, fitToWidth);

        var areaGeo = BuildSmoothPath(pts, true, padT + plotH);
        var grad = new LinearGradientBrush { StartPoint = new Point(0, 0), EndPoint = new Point(0, 1) };
        grad.GradientStops.Add(new GradientStop(Color.FromArgb(95, primaryColor.R, primaryColor.G, primaryColor.B), 0.0));
        grad.GradientStops.Add(new GradientStop(Color.FromArgb(20, primaryColor.R, primaryColor.G, primaryColor.B), 0.75));
        grad.GradientStops.Add(new GradientStop(Color.FromArgb(0, primaryColor.R, primaryColor.G, primaryColor.B), 1.0));
        canvas.Children.Add(new Path { Data = areaGeo, Fill = grad });

        var lineGeo = BuildSmoothPath(pts, false, 0);
        canvas.Children.Add(new Path
        {
            Data = lineGeo,
            Stroke = new SolidColorBrush(primaryColor),
            StrokeThickness = 2.0,
            StrokeLineJoin = PenLineJoin.Miter,
            StrokeStartLineCap = PenLineCap.Flat,
            StrokeEndLineCap = PenLineCap.Flat
        });

        var lastPt = pts[^1];
        var halo = new Rectangle
        {
            Width = 10, Height = 10,
            Fill = new SolidColorBrush(Color.FromArgb(80, primaryColor.R, primaryColor.G, primaryColor.B))
        };
        Canvas.SetLeft(halo, Math.Round(lastPt.X - 5));
        Canvas.SetTop(halo, Math.Round(lastPt.Y - 5));
        canvas.Children.Add(halo);

        var dot = new Rectangle
        {
            Width = 6, Height = 6,
            Fill = new SolidColorBrush(primaryColor)
        };
        Canvas.SetLeft(dot, Math.Round(lastPt.X - 3));
        Canvas.SetTop(dot, Math.Round(lastPt.Y - 3));
        canvas.Children.Add(dot);
    }

    private static List<Point> MapPoints(List<double> values, double padL, double padT, double plotW, double plotH, double yMax, bool fitToWidth)
    {
        var pts = new List<Point>(values.Count);
        if (values.Count == 0) return pts;

        if (fitToWidth)
        {
            double denom = Math.Max(1, values.Count - 1);
            for (int i = 0; i < values.Count; i++)
            {
                double x = padL + i * (plotW / denom);
                double clamped = Math.Max(0, Math.Min(yMax, values[i]));
                double y = padT + plotH - (clamped / yMax) * plotH;
                pts.Add(new Point(x, y));
            }
            return pts;
        }

        const int windowSize = 120;
        int offset = Math.Max(0, windowSize - values.Count);
        for (int i = 0; i < values.Count; i++)
        {
            double x = padL + (offset + i) * (plotW / (windowSize - 1));
            double clamped = Math.Max(0, Math.Min(yMax, values[i]));
            double y = padT + plotH - (clamped / yMax) * plotH;
            pts.Add(new Point(x, y));
        }
        return pts;
    }

    private static PathGeometry BuildSmoothPath(List<Point> pts, bool closedArea, double baselineY)
    {
        var start = new Point(Math.Round(pts[0].X), Math.Round(pts[0].Y));
        var fig = new PathFigure { StartPoint = start, IsClosed = closedArea };
        var segPts = new PointCollection(pts.Count);
        for (int i = 1; i < pts.Count; i++)
        {
            segPts.Add(new Point(Math.Round(pts[i].X), Math.Round(pts[i].Y)));
        }
        fig.Segments.Add(new PolyLineSegment(segPts, true));
        if (closedArea)
        {
            double by = Math.Round(baselineY);
            fig.Segments.Add(new LineSegment(new Point(Math.Round(pts[^1].X), by), false));
            fig.Segments.Add(new LineSegment(new Point(start.X, by), false));
        }
        var geo = new PathGeometry();
        geo.Figures.Add(fig);
        return geo;
    }

    public static Color GetBrushColor(FrameworkElement owner, string key, Color fallback)
        => (owner.TryFindResource(key) as SolidColorBrush)?.Color ?? fallback;

    public static TextBox CreateSelectableBox(
        FrameworkElement owner,
        string text,
        Brush foreground,
        double fontSize,
        FontFamily? fontFamily = null,
        FontWeight? fontWeight = null,
        HorizontalAlignment hAlign = HorizontalAlignment.Left,
        TextWrapping wrap = TextWrapping.NoWrap,
        Thickness? margin = null,
        string? tooltip = null)
    {
        var tb = new TextBox
        {
            Style = owner.TryFindResource("SelectableReadOnlyText") as Style,
            Text = text,
            Foreground = foreground,
            FontSize = fontSize,
            HorizontalAlignment = hAlign,
            VerticalAlignment = VerticalAlignment.Center,
            TextWrapping = wrap,
            Margin = margin ?? new Thickness(0),
            ToolTip = string.IsNullOrEmpty(tooltip) ? null : tooltip
        };
        if (fontFamily != null) tb.FontFamily = fontFamily;
        if (fontWeight.HasValue) tb.FontWeight = fontWeight.Value;
        return tb;
    }
}
