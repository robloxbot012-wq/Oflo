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
        RenderOptions.SetEdgeMode(canvas, EdgeMode.Unspecified);
        double totalW = canvas.ActualWidth;
        double totalH = canvas.ActualHeight;
        if (totalW < 48 || totalH < 32) return;

        bool compact = totalH < 72;
        double padL = 38, padR = 8, padT = compact ? 4 : 8, padB = compact ? 14 : 18;
        double plotW = totalW - padL - padR;
        double plotH = totalH - padT - padB;
        if (plotW < 16 || plotH < (compact ? 14 : 20)) return;
        if (!double.IsFinite(yMax) || yMax <= 0) yMax = 1.0;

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
            var geo = BuildMonotoneBezierPath(pts, false, 0);
            canvas.Children.Add(new Path
            {
                Data = geo,
                Stroke = new SolidColorBrush(Color.FromArgb(230, testColor.R, testColor.G, testColor.B)),
                StrokeThickness = 2.0,
                StrokeLineJoin = PenLineJoin.Round,
                StrokeStartLineCap = PenLineCap.Round,
                StrokeEndLineCap = PenLineCap.Round,
                StrokeDashArray = new DoubleCollection { 4, 3 }
            });
        }

        var fillBrush = new SolidColorBrush(testColor);
        foreach (var pt in pts)
        {
            var marker = new Ellipse { Width = 6.5, Height = 6.5, Fill = fillBrush };
            Canvas.SetLeft(marker, pt.X - 3.25);
            Canvas.SetTop(marker, pt.Y - 3.25);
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
        RenderOptions.SetEdgeMode(canvas, EdgeMode.Unspecified);
        double totalW = canvas.ActualWidth;
        double totalH = canvas.ActualHeight;
        if (totalW < 48 || totalH < 32) return;

        bool compact = totalH < 72;
        double padL = 38, padR = 8, padT = compact ? 4 : 8, padB = compact ? 14 : 18;
        double plotW = totalW - padL - padR;
        double plotH = totalH - padT - padB;
        if (plotW < 16 || plotH < (compact ? 14 : 20)) return;
        if (!double.IsFinite(yMax) || yMax <= 0) yMax = 1.0;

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
                Opacity = f == 0 ? 0.65 : 0.35
            });
            double val = yMax * f;
            string yLabel = unit switch
            {
                "%" => $"{val:0}%",
                "loss" => yMax >= 10 ? $"{val:0.0}" : $"{val:0.00}",
                _ => $"{val:0}"
            };
            var uiFont = Application.Current?.TryFindResource("UiFontFamily") as FontFamily ?? new FontFamily("Segoe UI Variable, Segoe UI");
            var lbl = new TextBlock
            {
                Text = yLabel,
                FontFamily = uiFont,
                FontSize = 10.5,
                Foreground = labelBrush,
                Width = padL - 6,
                TextAlignment = TextAlignment.Right
            };
            Canvas.SetLeft(lbl, 0);
            Canvas.SetTop(lbl, y - 6);
            canvas.Children.Add(lbl);
        }

        var xTicks = customXTicks ?? new[] { (0.0, "-2m"), (0.5, "-1m"), (1.0, "now") };
        var xFont = Application.Current?.TryFindResource("UiFontFamily") as FontFamily ?? new FontFamily("Segoe UI Variable, Segoe UI");
        foreach (var (frac, text) in xTicks)
        {
            double x = padL + plotW * frac;
            var xl = new TextBlock
            {
                Text = text,
                FontFamily = xFont,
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
            var secGeo = BuildMonotoneBezierPath(secPts, false, 0);
            secGeo.Freeze();
            var secStroke = new SolidColorBrush(Color.FromArgb(165, secondaryColor.R, secondaryColor.G, secondaryColor.B));
            secStroke.Freeze();
            canvas.Children.Add(new Path
            {
                Data = secGeo,
                Stroke = secStroke,
                StrokeThickness = 1.6,
                StrokeLineJoin = PenLineJoin.Round,
                StrokeStartLineCap = PenLineCap.Round,
                StrokeEndLineCap = PenLineCap.Round,
                StrokeDashArray = new DoubleCollection { 4, 3 }
            });
        }

        if (primary == null || primary.Count == 0)
        {
            string msg = emptyMessage ?? "Waiting for real samples...";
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

        var plotPrimary = primary.Count == 1 ? new List<double> { primary[0], primary[0] } : primary;
        var pts = MapPoints(plotPrimary, padL, padT, plotW, plotH, yMax, fitToWidth);

        var areaGeo = BuildMonotoneBezierPath(pts, true, padT + plotH);
        areaGeo.Freeze();
        var grad = new LinearGradientBrush { StartPoint = new Point(0, 0), EndPoint = new Point(0, 1) };
        grad.GradientStops.Add(new GradientStop(Color.FromArgb(82, primaryColor.R, primaryColor.G, primaryColor.B), 0.0));
        grad.GradientStops.Add(new GradientStop(Color.FromArgb(24, primaryColor.R, primaryColor.G, primaryColor.B), 0.65));
        grad.GradientStops.Add(new GradientStop(Color.FromArgb(0, primaryColor.R, primaryColor.G, primaryColor.B), 1.0));
        grad.Freeze();
        canvas.Children.Add(new Path { Data = areaGeo, Fill = grad });

        var lineGeo = BuildMonotoneBezierPath(pts, false, 0);
        lineGeo.Freeze();
        var primaryBrush = new SolidColorBrush(primaryColor);
        primaryBrush.Freeze();
        canvas.Children.Add(new Path
        {
            Data = lineGeo,
            Stroke = primaryBrush,
            StrokeThickness = 2.25,
            StrokeLineJoin = PenLineJoin.Round,
            StrokeStartLineCap = PenLineCap.Round,
            StrokeEndLineCap = PenLineCap.Round
        });

        var lastPt = pts[^1];
        var haloBrush = new SolidColorBrush(Color.FromArgb(64, primaryColor.R, primaryColor.G, primaryColor.B));
        haloBrush.Freeze();
        var halo = new Ellipse
        {
            Width = 12, Height = 12,
            Fill = haloBrush
        };
        Canvas.SetLeft(halo, lastPt.X - 6);
        Canvas.SetTop(halo, lastPt.Y - 6);
        canvas.Children.Add(halo);

        var dot = new Ellipse
        {
            Width = 6.5, Height = 6.5,
            Fill = primaryBrush
        };
        Canvas.SetLeft(dot, lastPt.X - 3.25);
        Canvas.SetTop(dot, lastPt.Y - 3.25);
        canvas.Children.Add(dot);
    }

    private static List<Point> MapPoints(List<double> values, double padL, double padT, double plotW, double plotH, double yMax, bool fitToWidth)
    {
        var pts = new List<Point>(values.Count);
        if (values.Count == 0) return pts;
        double safeYMax = double.IsFinite(yMax) && yMax > 0 ? yMax : 1.0;

        if (fitToWidth)
        {
            double denom = Math.Max(1, values.Count - 1);
            for (int i = 0; i < values.Count; i++)
            {
                double x = padL + i * (plotW / denom);
                double raw = double.IsFinite(values[i]) ? values[i] : 0.0;
                double clamped = Math.Max(0, Math.Min(safeYMax, raw));
                double y = padT + plotH - (clamped / safeYMax) * plotH;
                pts.Add(new Point(x, y));
            }
            return pts;
        }

        const int windowSize = 120;
        int offset = Math.Max(0, windowSize - values.Count);
        for (int i = 0; i < values.Count; i++)
        {
            double x = padL + (offset + i) * (plotW / (windowSize - 1));
            double raw = double.IsFinite(values[i]) ? values[i] : 0.0;
            double clamped = Math.Max(0, Math.Min(safeYMax, raw));
            double y = padT + plotH - (clamped / safeYMax) * plotH;
            pts.Add(new Point(x, y));
        }
        return pts;
    }

    public static PathGeometry BuildMonotoneBezierPath(List<Point> pts, bool closedArea, double baselineY)
    {
        var geo = new PathGeometry();
        if (pts == null || pts.Count == 0) return geo;

        var start = pts[0];
        var fig = new PathFigure { StartPoint = start, IsClosed = closedArea };
        int n = pts.Count;

        if (n == 2)
        {
            fig.Segments.Add(new LineSegment(pts[1], true));
        }
        else if (n > 2)
        {
            var dx = new double[n - 1];
            var m = new double[n - 1];
            for (int i = 0; i < n - 1; i++)
            {
                dx[i] = pts[i + 1].X - pts[i].X;
                m[i] = Math.Abs(dx[i]) > 1e-6 ? (pts[i + 1].Y - pts[i].Y) / dx[i] : 0.0;
            }

            var t = new double[n];
            t[0] = m[0];
            t[n - 1] = m[n - 2];
            for (int i = 1; i < n - 1; i++)
            {
                if (m[i - 1] * m[i] <= 0.0)
                    t[i] = 0.0;
                else
                    t[i] = (m[i - 1] + m[i]) * 0.5;
            }

            // Fritsch-Carlson monotonicity clamp prevents any overshoot past data bounds.
            for (int i = 0; i < n - 1; i++)
            {
                if (Math.Abs(m[i]) < 1e-6)
                {
                    t[i] = 0.0;
                    t[i + 1] = 0.0;
                    continue;
                }
                double a = t[i] / m[i];
                double b = t[i + 1] / m[i];
                double normSq = a * a + b * b;
                if (normSq > 9.0)
                {
                    double tau = 3.0 / Math.Sqrt(normSq);
                    t[i] = tau * a * m[i];
                    t[i + 1] = tau * b * m[i];
                }
            }

            for (int i = 0; i < n - 1; i++)
            {
                double step = dx[i] / 3.0;
                var cp1 = new Point(pts[i].X + step, pts[i].Y + t[i] * step);
                var cp2 = new Point(pts[i + 1].X - step, pts[i + 1].Y - t[i + 1] * step);
                fig.Segments.Add(new BezierSegment(cp1, cp2, pts[i + 1], true));
            }
        }

        if (closedArea)
        {
            fig.Segments.Add(new LineSegment(new Point(pts[^1].X, baselineY), false));
            fig.Segments.Add(new LineSegment(new Point(start.X, baselineY), false));
        }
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
