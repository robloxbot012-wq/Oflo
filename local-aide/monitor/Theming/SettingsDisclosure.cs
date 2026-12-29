using System.Collections;
using System.Collections.Generic;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;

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

    public static void SetShowAdvanced(DependencyObject element, bool value)
    {
        element.SetValue(ShowAdvancedProperty, value);
        SyncSubtree(element, value);
    }

    public static bool GetIsAdvanced(DependencyObject element) => (bool)element.GetValue(IsAdvancedProperty);
    public static void SetIsAdvanced(DependencyObject element, bool value) => element.SetValue(IsAdvancedProperty, value);

    public static void SyncSubtree(DependencyObject? root, bool showAdvanced)
    {
        if (root == null) return;
        var visited = new HashSet<DependencyObject>();
        var stack = new Stack<DependencyObject>();
        stack.Push(root);

        while (stack.Count > 0)
        {
            var cur = stack.Pop();
            if (!visited.Add(cur)) continue;

            if (cur is UIElement ui && GetIsAdvanced(cur))
            {
                ApplyElementVisibility(ui, showAdvanced);
            }

            IEnumerable logicalChildren = LogicalTreeHelper.GetChildren(cur);
            foreach (object childObj in logicalChildren)
            {
                if (childObj is DependencyObject childDep && !visited.Contains(childDep))
                    stack.Push(childDep);
            }

            if (cur is Visual || cur is System.Windows.Media.Media3D.Visual3D)
            {
                int count = VisualTreeHelper.GetChildrenCount(cur);
                for (int i = 0; i < count; i++)
                {
                    var vChild = VisualTreeHelper.GetChild(cur, i);
                    if (vChild != null && !visited.Contains(vChild))
                        stack.Push(vChild);
                }
            }
        }
    }

    private static void ApplyElementVisibility(UIElement ui, bool showAdvanced)
    {
        ui.Visibility = showAdvanced ? Visibility.Visible : Visibility.Collapsed;
        if (!showAdvanced && ui is Expander expander)
            expander.IsExpanded = false;
    }

    private static void OnDisclosureChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is UIElement ui && GetIsAdvanced(d))
        {
            ApplyElementVisibility(ui, GetShowAdvanced(d));
        }
    }
}
