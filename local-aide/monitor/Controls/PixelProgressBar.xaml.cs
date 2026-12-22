using System;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Shapes;

namespace LocalAideMonitor.Controls;

public partial class PixelProgressBar : UserControl
{
    public static readonly DependencyProperty RatioProperty = DependencyProperty.Register(
        nameof(Ratio), typeof(double), typeof(PixelProgressBar),
        new PropertyMetadata(0.0, (d, _) => ((PixelProgressBar)d).Redraw()));

    public static readonly DependencyProperty FillResourceKeyProperty = DependencyProperty.Register(
        nameof(FillResourceKey), typeof(string), typeof(PixelProgressBar),
        new PropertyMetadata("PixelBlockFilled", (d, _) => ((PixelProgressBar)d).Redraw()));

    public static readonly DependencyProperty BarHeightProperty = DependencyProperty.Register(
        nameof(BarHeight), typeof(double), typeof(PixelProgressBar),
        new PropertyMetadata(8.0, (d, e) =>
        {
            var bar = (PixelProgressBar)d;
            bar.BarCanvas.Height = Math.Max(4.0, (double)e.NewValue);
            bar.Redraw();
        }));

    public double Ratio
    {
        get => (double)GetValue(RatioProperty);
        set => SetValue(RatioProperty, value);
    }

    public string FillResourceKey
    {
        get => (string)GetValue(FillResourceKeyProperty);
        set => SetValue(FillResourceKeyProperty, value);
    }

    public double BarHeight
    {
        get => (double)GetValue(BarHeightProperty);
        set => SetValue(BarHeightProperty, value);
    }

    public PixelProgressBar()
    {
        InitializeComponent();
        Loaded += (_, _) => Redraw();
    }

    private void OnControlSizeChanged(object sender, SizeChangedEventArgs e) => Redraw();

    public void SetProgress(double ratio, string? fillResourceKey = null)
    {
        Ratio = Math.Clamp(ratio, 0.0, 1.0);
        if (!string.IsNullOrWhiteSpace(fillResourceKey))
            FillResourceKey = fillResourceKey;
        Redraw();
    }

    public void Redraw()
    {
        BarCanvas.Children.Clear();
        double w = BarCanvas.ActualWidth;
        double h = BarCanvas.Height;
        if (w <= 4 || h <= 2) return;

        const double cellW = 5.0;
        const double gap = 2.0;
        int cells = Math.Max(1, (int)Math.Floor((w + gap) / (cellW + gap)));
        int filled = (int)Math.Round(Math.Clamp(Ratio, 0.0, 1.0) * cells);

        var fillBrush = TryFindResource(FillResourceKey) as Brush
                        ?? TryFindResource("PixelBlockFilled") as Brush
                        ?? Brushes.White;
        var emptyBrush = TryFindResource("PixelBlockEmpty") as Brush ?? Brushes.DimGray;

        for (int i = 0; i < cells; i++)
        {
            var rect = new Rectangle
            {
                Width = cellW,
                Height = h,
                Fill = i < filled ? fillBrush : emptyBrush,
                SnapsToDevicePixels = true
            };
            Canvas.SetLeft(rect, i * (cellW + gap));
            Canvas.SetTop(rect, 0);
            BarCanvas.Children.Add(rect);
        }
    }
}
