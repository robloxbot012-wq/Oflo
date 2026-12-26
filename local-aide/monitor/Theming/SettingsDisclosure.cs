using System.Windows;

namespace LocalAideMonitor.Theming;

/// <summary>
/// Declarative Basic/Advanced disclosure for static, role-independent settings elements.
/// Role-conditional sections (such as Network &amp; Cluster and Server Mode) manage visibility
/// via pure view-state functions rather than combining this attached property with imperative writes.
/// </summary>
public static class SettingsDisclosure
{
    public static readonly DependencyProperty ShowAdvancedProperty =
        DependencyProperty.RegisterAttached(
            "ShowAdvanced",
            typeof(bool),
            typeof(SettingsDisclosure),
            new FrameworkPropertyMetadata(
                false,
                FrameworkPropertyMetadataOptions.Inherits,
                OnDisclosureChanged));

    public static readonly DependencyProperty IsAdvancedProperty =
        DependencyProperty.RegisterAttached(
            "IsAdvanced",
            typeof(bool),
            typeof(SettingsDisclosure),
            new FrameworkPropertyMetadata(false, OnDisclosureChanged));

    public static bool GetShowAdvanced(DependencyObject element) => (bool)element.GetValue(ShowAdvancedProperty);
    public static void SetShowAdvanced(DependencyObject element, bool value) => element.SetValue(ShowAdvancedProperty, value);

    public static bool GetIsAdvanced(DependencyObject element) => (bool)element.GetValue(IsAdvancedProperty);
    public static void SetIsAdvanced(DependencyObject element, bool value) => element.SetValue(IsAdvancedProperty, value);

    private static void OnDisclosureChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is UIElement ui && GetIsAdvanced(d))
        {
            ui.Visibility = GetShowAdvanced(d) ? Visibility.Visible : Visibility.Collapsed;
        }
    }
}
