using System;
using System.Collections.Generic;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Media;
using LocalAideMonitor.Motion;

namespace LocalAideMonitor.Controls;

public partial class SegmentedControl : UserControl
{
    private readonly List<Button> _buttons = new();
    private readonly SpringChannel _thumbX;
    private readonly SpringChannel _thumbW;
    private int _selectedIndex;
    private bool _hasPositionedOnce;

    public event Action<int>? SelectionChanged;

    public SegmentedControl()
    {
        InitializeComponent();
        _thumbX = new SpringChannel(0.0, x => ThumbTranslate.X = x, SpringSpec.Indicator, 0.05, 0.05);
        _thumbW = new SpringChannel(0.0, w => ThumbBorder.Width = Math.Max(0.0, w), SpringSpec.Indicator, 0.05, 0.05);
    }

    public int SelectedIndex
    {
        get => _selectedIndex;
        set
        {
            if (value < 0 || value >= _buttons.Count) return;
            _selectedIndex = value;
            UpdateVisualSelection(animate: _hasPositionedOnce);
        }
    }

    public void SetItems(params string[] labels)
    {
        ItemsPanel.Children.Clear();
        _buttons.Clear();
        ItemsPanel.Columns = Math.Max(1, labels.Length);

        for (int i = 0; i < labels.Length; i++)
        {
            int idx = i;
            var btn = new Button
            {
                Content = labels[i],
                Background = Brushes.Transparent,
                BorderThickness = new Thickness(0),
                Padding = new Thickness(12, 4, 12, 4),
                MinHeight = 28,
                FontSize = 12,
                FontWeight = FontWeights.Medium,
                Cursor = System.Windows.Input.Cursors.Hand,
                Focusable = true
            };
            btn.SetResourceReference(Control.FocusVisualStyleProperty, "AppleFocusVisual");
            AutomationProperties.SetName(btn, labels[i]);
            FluidBehaviors.SetPressScaleEnabled(btn, true);

            // Minimal transparent template so hover doesn't paint opaque box over sliding thumb
            var tpl = new ControlTemplate(typeof(Button));
            var bd = new FrameworkElementFactory(typeof(Border));
            bd.SetValue(Border.BackgroundProperty, Brushes.Transparent);
            bd.SetValue(Border.PaddingProperty, new TemplateBindingExtension(Control.PaddingProperty));
            var cp = new FrameworkElementFactory(typeof(ContentPresenter));
            cp.SetValue(HorizontalAlignmentProperty, HorizontalAlignment.Center);
            cp.SetValue(VerticalAlignmentProperty, VerticalAlignment.Center);
            bd.AppendChild(cp);
            tpl.VisualTree = bd;
            btn.Template = tpl;

            btn.Click += (_, _) => SelectIndex(idx, raiseEvent: true);
            _buttons.Add(btn);
            ItemsPanel.Children.Add(btn);
        }

        if (_selectedIndex >= _buttons.Count) _selectedIndex = 0;
        UpdateVisualSelection(animate: false);
    }

    public void SelectIndex(int index, bool raiseEvent = false)
    {
        if (index < 0 || index >= _buttons.Count) return;
        bool changed = _selectedIndex != index;
        _selectedIndex = index;
        UpdateVisualSelection(animate: _hasPositionedOnce);
        if (changed && raiseEvent)
            SelectionChanged?.Invoke(index);
    }

    private void RootGrid_SizeChanged(object sender, SizeChangedEventArgs e)
    {
        UpdateVisualSelection(animate: false);
    }

    private void UpdateVisualSelection(bool animate)
    {
        for (int i = 0; i < _buttons.Count; i++)
        {
            bool active = i == _selectedIndex;
            _buttons[i].FontWeight = active ? FontWeights.SemiBold : FontWeights.Medium;
            _buttons[i].SetResourceReference(
                Control.ForegroundProperty,
                active ? "TextPrimary" : "TextSecondary");
        }

        double totalW = RootGrid.ActualWidth;
        if (totalW <= 0 || _buttons.Count == 0) return;

        double segW = totalW / _buttons.Count;
        double targetX = _selectedIndex * segW;

        if (!animate || !_hasPositionedOnce)
        {
            _thumbX.SetImmediate(targetX);
            _thumbW.SetImmediate(segW);
            _hasPositionedOnce = true;
        }
        else
        {
            _thumbX.SetTarget(targetX, SpringSpec.Indicator);
            _thumbW.SetTarget(segW, SpringSpec.Indicator);
        }
    }
}
