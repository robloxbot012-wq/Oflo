using System.Runtime.CompilerServices;
using System.Windows;
using System.Windows.Input;
using System.Windows.Media;

namespace LocalAideMonitor.Motion;

public static class FluidBehaviors
{
    public static readonly DependencyProperty PressScaleEnabledProperty =
        DependencyProperty.RegisterAttached(
            "PressScaleEnabled",
            typeof(bool),
            typeof(FluidBehaviors),
            new PropertyMetadata(false, OnPressScaleChanged));

    private static readonly ConditionalWeakTable<FrameworkElement, SpringChannel> ScaleChannels = new();

    public static bool GetPressScaleEnabled(DependencyObject obj) => (bool)obj.GetValue(PressScaleEnabledProperty);
    public static void SetPressScaleEnabled(DependencyObject obj, bool value) => obj.SetValue(PressScaleEnabledProperty, value);

    private static void OnPressScaleChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is not FrameworkElement fe) return;
        if ((bool)e.NewValue)
        {
            fe.PreviewMouseLeftButtonDown += Fe_PreviewMouseLeftButtonDown;
            fe.PreviewMouseLeftButtonUp += Fe_Release;
            fe.MouseLeave += Fe_Release;
            fe.LostMouseCapture += Fe_Release;
        }
        else
        {
            fe.PreviewMouseLeftButtonDown -= Fe_PreviewMouseLeftButtonDown;
            fe.PreviewMouseLeftButtonUp -= Fe_Release;
            fe.MouseLeave -= Fe_Release;
            fe.LostMouseCapture -= Fe_Release;
        }
    }

    private static void Fe_PreviewMouseLeftButtonDown(object sender, MouseButtonEventArgs e)
    {
        if (sender is FrameworkElement fe)
            GetOrCreateScaleChannel(fe).SetTarget(0.97, SpringSpec.PressFeedback);
    }

    private static void Fe_Release(object sender, RoutedEventArgs e)
    {
        if (sender is FrameworkElement fe)
            GetOrCreateScaleChannel(fe).SetTarget(1.0, SpringSpec.PressFeedback);
    }

    private static SpringChannel GetOrCreateScaleChannel(FrameworkElement fe)
    {
        if (ScaleChannels.TryGetValue(fe, out var existing))
            return existing;

        fe.RenderTransformOrigin = new Point(0.5, 0.5);
        ScaleTransform st;
        if (fe.RenderTransform is ScaleTransform s)
        {
            st = s;
        }
        else if (fe.RenderTransform is TransformGroup tg)
        {
            st = new ScaleTransform(1.0, 1.0);
            tg.Children.Add(st);
        }
        else
        {
            st = new ScaleTransform(1.0, 1.0);
            fe.RenderTransform = st;
        }

        var ch = new SpringChannel(
            1.0,
            val =>
            {
                st.ScaleX = val;
                st.ScaleY = val;
            },
            SpringSpec.PressFeedback,
            positionEpsilon: 0.0005,
            velocityEpsilon: 0.005);

        ScaleChannels.Add(fe, ch);
        return ch;
    }
}
