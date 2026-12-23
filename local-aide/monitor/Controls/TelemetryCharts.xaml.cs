using System;
using System.Collections.Generic;
using System.Linq;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Shapes;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Theming;

namespace LocalAideMonitor.Controls;

public partial class TelemetryCharts : UserControl
{
    private enum ChartMode { None, DailyTokens, PeakBuckets, GitHubCadence, CacheEfficiency }

    private const double PadLeft = 44.0;
    private const double PadRight = 8.0;
    private const double PadTop = 16.0;
    private const double PadBottom = 22.0;

    private ChartMode _mode = ChartMode.None;
    private IReadOnlyList<DailyUsagePoint> _daily = Array.Empty<DailyUsagePoint>();
    private IReadOnlyList<PeakBucket> _peaks = Array.Empty<PeakBucket>();
    private IReadOnlyList<DailyGitHubPoint> _ghDaily = Array.Empty<DailyGitHubPoint>();
    private string _defaultReadout = "";
    private int _hoverIndex = -1;

    public TelemetryCharts()
    {
        InitializeComponent();
        Loaded += (_, _) => ThemeManager.Instance.ThemeChanged += OnThemeChanged;
        Unloaded += (_, _) => ThemeManager.Instance.ThemeChanged -= OnThemeChanged;
    }

    private void OnThemeChanged(AppAppearance _) => Redraw();

    public void SetDailyTokenSeries(string title, IReadOnlyList<DailyUsagePoint> series, string summaryHint)
    {
        _mode = ChartMode.DailyTokens;
        _daily = series;
        _hoverIndex = -1;
        _defaultReadout = summaryHint;
        TitleText.Text = title;
        HoverReadout.Text = summaryHint;
        SetLegend(("Cloud Main", "SignalCloud"), ("Local Main", "SignalLocal"));
        AutomationProperties.SetName(PlotCanvas, $"{title}. {summaryHint}");
        Redraw();
    }

    public void SetPeakSeries(string title, IReadOnlyList<PeakBucket> buckets, string summaryHint)
    {
        _mode = ChartMode.PeakBuckets;
        _peaks = buckets;
        _hoverIndex = -1;
        _defaultReadout = summaryHint;
        TitleText.Text = title;
        HoverReadout.Text = summaryHint;
        SetLegend(("Peak", "SignalWarning"), ("Main Tokens", "AccentPrimary"));
        AutomationProperties.SetName(PlotCanvas, $"{title}. {summaryHint}");
        Redraw();
    }

    public void SetGitHubCadence(string title, IReadOnlyList<DailyGitHubPoint> cadence, string summaryHint)
    {
        _mode = ChartMode.GitHubCadence;
        _ghDaily = cadence;
        _hoverIndex = -1;
        _defaultReadout = summaryHint;
        TitleText.Text = title;
        HoverReadout.Text = summaryHint;
        SetLegend(("Commits", "SignalGitHub"), ("PRs", "SignalLocal"));
        AutomationProperties.SetName(PlotCanvas, $"{title}. {summaryHint}");
        Redraw();
    }

    public void SetCacheEfficiencySeries(string title, IReadOnlyList<DailyUsagePoint> series, string summaryHint)
    {
        _mode = ChartMode.CacheEfficiency;
        _daily = series;
        _hoverIndex = -1;
        _defaultReadout = summaryHint;
        TitleText.Text = title;
        HoverReadout.Text = summaryHint;
        SetLegend(("Cache Hit %", "SignalGemini"), ("API Value ($)", "SignalWarning"));
        AutomationProperties.SetName(PlotCanvas, $"{title}. {summaryHint}");
        Redraw();
    }

    public static double ComputeDailyBarWidth(double plotW, int pointCount)
    {
        if (pointCount <= 0 || plotW <= 0) return 4.0;
        double slotW = plotW / pointCount;
        if (pointCount == 1)
            return Math.Clamp(plotW * 0.58, 96.0, Math.Max(96.0, plotW * 0.68));
        if (pointCount <= 7)
            return Math.Clamp(slotW * 0.68, 18.0, 80.0);
        return Math.Clamp(slotW * 0.62, 6.0, 44.0);
    }

    private void SetLegend(params (string Label, string BrushKey)[] items)
    {
        LegendPanel.Children.Clear();
        foreach (var (label, key) in items)
        {
            var sp = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 0, 10, 0), VerticalAlignment = VerticalAlignment.Center };
            sp.Children.Add(new Border
            {
                Width = 8,
                Height = 8,
                CornerRadius = new CornerRadius(0),
                Background = Res(key, Color.FromRgb(71, 163, 255)),
                Margin = new Thickness(0, 0, 4, 0),
                VerticalAlignment = VerticalAlignment.Center
            });
            sp.Children.Add(new TextBlock
            {
                Text = label,
                Style = (Style)FindResource("TypeCaption"),
                VerticalAlignment = VerticalAlignment.Center
            });
            LegendPanel.Children.Add(sp);
        }
    }

    private void PlotCanvas_SizeChanged(object sender, SizeChangedEventArgs e) => Redraw();

    private void PlotCanvas_MouseLeave(object sender, MouseEventArgs e)
    {
        _hoverIndex = -1;
        HoverReadout.Text = _defaultReadout;
        Redraw();
    }

    private void PlotCanvas_MouseMove(object sender, MouseEventArgs e)
    {
        double plotW = PlotCanvas.ActualWidth - PadLeft - PadRight;
        if (plotW <= 20) return;
        double relX = e.GetPosition(PlotCanvas).X - PadLeft;
        if (relX < 0 || relX > plotW)
        {
            if (_hoverIndex != -1)
            {
                _hoverIndex = -1;
                HoverReadout.Text = _defaultReadout;
                Redraw();
            }
            return;
        }

        int count = _mode switch
        {
            ChartMode.DailyTokens => _daily.Count,
            ChartMode.CacheEfficiency => _daily.Count,
            ChartMode.PeakBuckets => _peaks.Count,
            ChartMode.GitHubCadence => _ghDaily.Count,
            _ => 0
        };
        if (count <= 0) return;

        int idx = Math.Clamp((int)(relX / (plotW / count)), 0, count - 1);
        if (idx != _hoverIndex)
        {
            _hoverIndex = idx;
            Redraw();
        }

        if (_mode == ChartMode.DailyTokens)
        {
            var p = _daily[idx];
            HoverReadout.Text = $"{p.LocalDate:MMM dd}: Cloud {Formatters.FormatCount(p.CloudTokens)} · Local {Formatters.FormatCount(p.LocalTokens)} · Cache {Formatters.FormatCount(p.CacheReadTokens)}";
        }
        else if (_mode == ChartMode.CacheEfficiency)
        {
            var p = _daily[idx];
            long totalIn = p.InputTokens + p.CacheReadTokens;
            double hitPct = totalIn > 0 ? Math.Clamp(p.CacheReadTokens * 100.0 / totalIn, 0.0, 100.0) : 0.0;
            HoverReadout.Text = $"{p.LocalDate:MMM dd}: {hitPct:0.0}% cache hit · Cache {Formatters.FormatCount(p.CacheReadTokens)} · In {Formatters.FormatCount(p.InputTokens)} · {Formatters.FormatCost(p.CostUsd, false)}";
        }
        else if (_mode == ChartMode.PeakBuckets)
        {
            var b = _peaks[idx];
            HoverReadout.Text = $"{b.DetailLabel}: {Formatters.FormatCount(b.MainTokens)} main · {b.Requests:N0} req";
        }
        else if (_mode == ChartMode.GitHubCadence)
        {
            var g = _ghDaily[idx];
            int prs = g.PrsOpened + g.PrsMerged;
            HoverReadout.Text = $"{g.LocalDate:MMM dd}: {g.Commits} commits · {g.Pushes} pushes · {prs} PR events";
        }
    }

    private void Redraw()
    {
        if (PlotCanvas == null) return;
        RenderOptions.SetEdgeMode(PlotCanvas, EdgeMode.Aliased);
        PlotCanvas.Children.Clear();
        double w = PlotCanvas.ActualWidth;
        double h = PlotCanvas.ActualHeight;
        if (w < PadLeft + 40 || h < PadTop + PadBottom + 24) return;

        double plotW = w - PadLeft - PadRight;
        double plotH = h - PadTop - PadBottom;

        var labelBrush = Res("TextTertiary", Color.FromRgb(142, 142, 152));
        var gridBrush = Res("ChartGridStroke", Color.FromArgb(40, 142, 142, 152));

        switch (_mode)
        {
            case ChartMode.DailyTokens:
                DrawDailyTokens(plotW, plotH, labelBrush, gridBrush);
                break;
            case ChartMode.CacheEfficiency:
                DrawCacheEfficiency(plotW, plotH, labelBrush, gridBrush);
                break;
            case ChartMode.PeakBuckets:
                DrawPeakBuckets(plotW, plotH, labelBrush, gridBrush);
                break;
            case ChartMode.GitHubCadence:
                DrawGitHubCadence(plotW, plotH, labelBrush, gridBrush);
                break;
        }
    }

    private void DrawDailyTokens(double plotW, double plotH, Brush labelBrush, Brush gridBrush)
    {
        if (_daily.Count == 0) return;
        long maxVal = Math.Max(1L, _daily.Max(d => d.LocalTokens + d.CloudTokens));
        DrawYAxisAndGrid(plotW, plotH, maxVal, Formatters.FormatCount, labelBrush, gridBrush);

        var cloudBrush = Res("SignalCloud", Color.FromRgb(71, 163, 255));
        var localBrush = Res("SignalLocal", Color.FromRgb(52, 208, 88));

        double slotW = plotW / _daily.Count;
        double barW = ComputeDailyBarWidth(plotW, _daily.Count);
        bool showTopLabels = _daily.Count <= 10;

        for (int i = 0; i < _daily.Count; i++)
        {
            double slotX = PadLeft + i * slotW;
            if (i == _hoverIndex)
                DrawHoverBand(slotX, slotW, plotH);

            var d = _daily[i];
            long mainTot = d.LocalTokens + d.CloudTokens;
            double x = slotX + (slotW - barW) / 2.0;

            if (mainTot > 0)
            {
                double totalH = Math.Max(4.0, (mainTot / (double)maxVal) * plotH);
                double hLocal = d.LocalTokens > 0 ? Math.Max(2.0, totalH * (d.LocalTokens / (double)mainTot)) : 0.0;
                double hCloud = Math.Max(0.0, totalH - hLocal);

                double y = PadTop + plotH;
                if (hLocal > 0.5)
                {
                    y -= hLocal;
                    AddBar(x, y, barW, hLocal, localBrush, 2.5);
                }
                if (hCloud > 0.5)
                {
                    y -= hCloud;
                    AddBar(x, y, barW, hCloud, cloudBrush, 2.5);
                }

                if (showTopLabels)
                {
                    string topLabel = _daily.Count == 1
                        ? $"{Formatters.FormatCount(mainTot)} main (Cloud {Formatters.FormatCount(d.CloudTokens)} · Local {Formatters.FormatCount(d.LocalTokens)})"
                        : Formatters.FormatCount(mainTot);
                    AddTopValueLabel(slotX, slotW, y - 14, topLabel, labelBrush);
                }
            }
            else
            {
                AddBar(x, PadTop + plotH - 2, barW, 2, gridBrush, 1);
            }

            if (ShouldShowXLabel(i, _daily.Count))
                AddXLabel(slotX, slotW, PadTop + plotH + 4, d.LocalDate.ToString(_daily.Count == 1 ? "ddd MMM dd" : (_daily.Count <= 7 ? "ddd dd" : "MM/dd")), labelBrush);
        }
    }

    private void DrawCacheEfficiency(double plotW, double plotH, Brush labelBrush, Brush gridBrush)
    {
        if (_daily.Count == 0) return;
        DrawYAxisAndGrid(plotW, plotH, 100L, v => $"{v}%", labelBrush, gridBrush);

        var cacheBrush = Res("SignalGemini", Color.FromRgb(167, 139, 250));
        var costBrush = Res("SignalWarning", Color.FromRgb(255, 179, 64));

        double slotW = plotW / _daily.Count;
        double barW = ComputeDailyBarWidth(plotW, _daily.Count);
        bool showTopLabels = _daily.Count <= 10;
        decimal maxCost = _daily.Max(d => d.CostUsd);

        for (int i = 0; i < _daily.Count; i++)
        {
            double slotX = PadLeft + i * slotW;
            if (i == _hoverIndex)
                DrawHoverBand(slotX, slotW, plotH);

            var d = _daily[i];
            long totalIn = d.InputTokens + d.CacheReadTokens;
            double hitPct = totalIn > 0 ? Math.Clamp(d.CacheReadTokens * 100.0 / totalIn, 0.0, 100.0) : 0.0;
            double x = slotX + (slotW - barW) / 2.0;

            if (totalIn > 0 && hitPct > 0.1)
            {
                double h = Math.Max(4.0, (hitPct / 100.0) * plotH);
                double y = PadTop + plotH - h;
                AddBar(x, y, barW, h, cacheBrush, 2.5);

                // Overlay a crisp API-cost cap strip at the top of the bar proportional to spend intensity
                if (d.CostUsd > 0m && maxCost > 0m)
                {
                    double capW = Math.Max(4.0, barW * (double)(d.CostUsd / maxCost));
                    double capX = x + (barW - capW) / 2.0;
                    AddBar(capX, Math.Max(PadTop, y - 3.0), capW, 3.0, costBrush, 0);
                }

                if (showTopLabels)
                {
                    string lbl = _daily.Count == 1
                        ? $"{hitPct:0.0}% cache hit ({Formatters.FormatCount(d.CacheReadTokens)} cached · {Formatters.FormatCost(d.CostUsd, false)})"
                        : $"{hitPct:0}%";
                    AddTopValueLabel(slotX, slotW, y - 16, lbl, labelBrush);
                }
            }
            else
            {
                AddBar(x, PadTop + plotH - 2, barW, 2, gridBrush, 1);
            }

            if (ShouldShowXLabel(i, _daily.Count))
                AddXLabel(slotX, slotW, PadTop + plotH + 4, d.LocalDate.ToString(_daily.Count == 1 ? "ddd MMM dd" : (_daily.Count <= 7 ? "ddd dd" : "MM/dd")), labelBrush);
        }
    }

    private void DrawPeakBuckets(double plotW, double plotH, Brush labelBrush, Brush gridBrush)
    {
        if (_peaks.Count == 0) return;
        long maxVal = Math.Max(1L, _peaks.Max(b => b.MainTokens));
        int peakIdx = -1;
        long peakMax = 0;
        for (int i = 0; i < _peaks.Count; i++)
        {
            if (_peaks[i].MainTokens > peakMax)
            {
                peakMax = _peaks[i].MainTokens;
                peakIdx = i;
            }
        }

        DrawYAxisAndGrid(plotW, plotH, maxVal, Formatters.FormatCount, labelBrush, gridBrush);

        var normalBrush = Res("AccentPrimary", Color.FromRgb(71, 163, 255));
        var peakBrush = Res("SignalWarning", Color.FromRgb(255, 179, 64));

        double slotW = plotW / _peaks.Count;
        double barW = Math.Clamp(slotW * 0.60, 4.0, 38.0);
        bool showTopLabels = _peaks.Count <= 12;

        for (int i = 0; i < _peaks.Count; i++)
        {
            double slotX = PadLeft + i * slotW;
            if (i == _hoverIndex)
                DrawHoverBand(slotX, slotW, plotH);

            var b = _peaks[i];
            double x = slotX + (slotW - barW) / 2.0;
            if (b.MainTokens > 0)
            {
                double barH = Math.Max(4.0, (b.MainTokens / (double)maxVal) * plotH);
                double y = PadTop + plotH - barH;
                AddBar(x, y, barW, barH, i == peakIdx ? peakBrush : normalBrush, 3.0);

                if (showTopLabels)
                    AddTopValueLabel(slotX, slotW, y - 14, Formatters.FormatCount(b.MainTokens), i == peakIdx ? peakBrush : labelBrush);
            }
            else
            {
                AddBar(x, PadTop + plotH - 2, barW, 2, gridBrush, 1);
            }

            if (ShouldShowXLabel(i, _peaks.Count))
                AddXLabel(slotX, slotW, PadTop + plotH + 4, b.Label, labelBrush);
        }
    }

    private void DrawGitHubCadence(double plotW, double plotH, Brush labelBrush, Brush gridBrush)
    {
        if (_ghDaily.Count == 0) return;
        int maxCount = Math.Max(1, _ghDaily.Max(g => Math.Max(g.Commits, g.PrsOpened + g.PrsMerged)));
        DrawYAxisAndGrid(plotW, plotH, maxCount, v => v.ToString("N0"), labelBrush, gridBrush);

        var commitBrush = Res("SignalGitHub", Color.FromRgb(192, 132, 252));
        var prBrush = Res("SignalLocal", Color.FromRgb(52, 208, 88));

        double slotW = plotW / _ghDaily.Count;
        double groupW = ComputeDailyBarWidth(plotW, _ghDaily.Count);
        bool isTodaySingle = _ghDaily.Count == 1;
        double barGap = isTodaySingle ? 12.0 : 2.0;
        double singleW = Math.Max(2.5, (groupW - barGap) / 2.0);
        bool showTopLabels = _ghDaily.Count <= 10;

        for (int i = 0; i < _ghDaily.Count; i++)
        {
            double slotX = PadLeft + i * slotW;
            if (i == _hoverIndex)
                DrawHoverBand(slotX, slotW, plotH);

            var g = _ghDaily[i];
            int prs = g.PrsOpened + g.PrsMerged;
            double gx = slotX + (slotW - groupW) / 2.0;

            if (isTodaySingle && prs == 0)
            {
                // Today with commits only: render one bold fat bar matching Overview/Cloud Today style
                if (g.Commits > 0)
                {
                    double bh = Math.Max(4.0, (g.Commits / (double)maxCount) * plotH);
                    double y = PadTop + plotH - bh;
                    AddBar(gx, y, groupW, bh, commitBrush, 2.5);
                    AddTopValueLabel(slotX, slotW, y - 14, $"{g.Commits:N0} commits · 0 PRs", labelBrush);
                }
                else
                {
                    AddBar(gx, PadTop + plotH - 2, groupW, 2, gridBrush, 1);
                }
            }
            else
            {
                if (g.Commits > 0)
                {
                    double bh = Math.Max(4.0, (g.Commits / (double)maxCount) * plotH);
                    double y = PadTop + plotH - bh;
                    AddBar(gx, y, singleW, bh, commitBrush, isTodaySingle ? 2.5 : 2.0);
                    if (showTopLabels)
                        AddTopValueLabel(gx - 4, singleW + 8, y - 14, isTodaySingle ? $"{g.Commits:N0} commits" : g.Commits.ToString(), labelBrush);
                }
                else
                {
                    AddBar(gx, PadTop + plotH - 2, singleW, 2, gridBrush, 1);
                }

                double px = gx + singleW + barGap;
                if (prs > 0)
                {
                    double ph = Math.Max(4.0, (prs / (double)maxCount) * plotH);
                    double py = PadTop + plotH - ph;
                    AddBar(px, py, singleW, ph, prBrush, isTodaySingle ? 2.5 : 2.0);
                    if (isTodaySingle)
                        AddTopValueLabel(px - 4, singleW + 8, py - 14, $"{prs:N0} PRs", labelBrush);
                }
                else
                {
                    AddBar(px, PadTop + plotH - 2, singleW, 2, gridBrush, 1);
                }
            }

            if (ShouldShowXLabel(i, _ghDaily.Count))
                AddXLabel(slotX, slotW, PadTop + plotH + 4, g.LocalDate.ToString(isTodaySingle ? "ddd MMM dd" : (_ghDaily.Count <= 7 ? "ddd dd" : "MM/dd")), labelBrush);
        }
    }

    private void DrawYAxisAndGrid(double plotW, double plotH, long maxVal, Func<long, string> format, Brush labelBrush, Brush gridBrush)
    {
        for (int step = 0; step <= 2; step++)
        {
            double frac = step / 2.0;
            double y = PadTop + plotH * (1.0 - frac);
            long tickVal = step == 0 ? 0 : (step == 2 ? maxVal : maxVal / 2);

            PlotCanvas.Children.Add(new Line
            {
                X1 = PadLeft,
                Y1 = y,
                X2 = PadLeft + plotW,
                Y2 = y,
                Stroke = gridBrush,
                StrokeThickness = 1,
                StrokeDashArray = step == 0 ? null : new DoubleCollection { 3, 3 }
            });

            var tb = new TextBlock
            {
                Text = format(tickVal),
                FontSize = 10,
                Foreground = labelBrush,
                Width = PadLeft - 6,
                TextAlignment = TextAlignment.Right
            };
            Canvas.SetLeft(tb, 0);
            Canvas.SetTop(tb, y - 7);
            PlotCanvas.Children.Add(tb);
        }
    }

    private void DrawHoverBand(double slotX, double slotW, double plotH)
    {
        var rect = new Rectangle
        {
            Width = Math.Max(4, Math.Round(slotW)),
            Height = Math.Round(plotH + 4),
            RadiusX = 0,
            RadiusY = 0,
            Fill = Res("SurfaceControl", Color.FromArgb(30, 255, 255, 255)),
            Opacity = 0.55
        };
        Canvas.SetLeft(rect, Math.Round(slotX));
        Canvas.SetTop(rect, Math.Round(PadTop - 2));
        PlotCanvas.Children.Add(rect);
    }

    private void AddTopValueLabel(double slotX, double slotW, double y, string text, Brush brush)
    {
        var tb = new TextBlock
        {
            Text = text,
            FontSize = 9.5,
            FontWeight = FontWeights.SemiBold,
            Foreground = brush,
            Width = Math.Max(34, slotW),
            TextAlignment = TextAlignment.Center
        };
        Canvas.SetLeft(tb, slotX + (slotW - tb.Width) / 2.0);
        Canvas.SetTop(tb, Math.Max(0, y));
        PlotCanvas.Children.Add(tb);
    }

    private void AddXLabel(double slotX, double slotW, double y, string text, Brush brush)
    {
        var tb = new TextBlock
        {
            Text = text,
            FontSize = 10,
            Foreground = brush,
            Width = Math.Max(42, slotW),
            TextAlignment = TextAlignment.Center
        };
        Canvas.SetLeft(tb, Math.Clamp(slotX + (slotW - tb.Width) / 2.0, PadLeft - 6, Math.Max(PadLeft, PlotCanvas.ActualWidth - tb.Width)));
        Canvas.SetTop(tb, y);
        PlotCanvas.Children.Add(tb);
    }

    private static bool ShouldShowXLabel(int i, int count)
    {
        if (count <= 10) return true;
        if (count == 24) return i % 4 == 0 || i == 23;
        int stride = Math.Max(1, count / 6);
        return i == 0 || i == count - 1 || i % stride == 0;
    }

    private void AddBar(double x, double y, double w, double h, Brush fill, double radius)
    {
        _ = radius;
        var rect = new Rectangle { Width = Math.Max(2, Math.Round(w)), Height = Math.Max(2, Math.Round(h)), Fill = fill, RadiusX = 0, RadiusY = 0 };
        Canvas.SetLeft(rect, Math.Round(x));
        Canvas.SetTop(rect, Math.Round(y));
        PlotCanvas.Children.Add(rect);
    }

    private Brush Res(string key, Color fallback)
        => TryFindResource(key) as Brush ?? new SolidColorBrush(fallback);
}
