using System.Windows;
using System.Windows.Input;

namespace LocalAideMonitor.Motion;

/// <summary>
/// Hit-test-safe press feedback for interactive controls.
/// Uses pure opacity response rather than shrinking ScaleTransform bounds so edge clicks never miss.
/// </summary>
public static class FluidBehaviors
{
    public static readonly DependencyProperty PressScaleEnabledProperty =
        DependencyProperty.RegisterAttached(
            "PressScaleEnabled",
            typeof(bool),
            typeof(FluidBehaviors),
            new PropertyMetadata(false, OnPressScaleChanged));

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
            fe.Opacity = 0.84;
    }

    private static void Fe_Release(object sender, RoutedEventArgs e)
    {
        if (sender is FrameworkElement fe)
            fe.Opacity = 1.0;
    }
}
