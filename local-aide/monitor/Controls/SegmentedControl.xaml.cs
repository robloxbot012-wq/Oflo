using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using LocalAideMonitor.Motion;

namespace LocalAideMonitor.Controls;

public partial class SegmentedControl : UserControl
{
    private const double ScrubDragThresholdPx = 18.0;

    private readonly List<Button> _buttons = new();
    private readonly FluidGlassLensController _lens;
    private int _selectedIndex;
    private int _scrubHoverIndex = -1;
    private bool _hasPositionedOnce;

    // Reliable click + wide-drag scrubbing state
    private bool _pointerDown;
    private bool _isScrubbing;
    private int _downIndex = -1;
    private Point _downPoint;
    private double _lastScrubX;
    private double _scrubVelocity;
    private long _lastScrubTimestamp;

    public event Action<int>? SelectionChanged;

    public SegmentedControl()
    {
        InitializeComponent();
        _lens = new FluidGlassLensController(ThumbBorder, FluidLensAxis.Horizontal, animateWidth: false);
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
                Padding = new Thickness(7, 4, 7, 4),
                MinHeight = 26,
                FontSize = 11.5,
                FontWeight = FontWeights.Medium,
                Cursor = Cursors.Hand,
                Focusable = false,
                FocusVisualStyle = null,
                IsHitTestVisible = false
            };
            AutomationProperties.SetName(btn, labels[i]);

            // Minimal transparent template so hover doesn't paint opaque box over the HLSL glass lens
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

            _buttons.Add(btn);
            ItemsPanel.Children.Add(btn);
        }

        RootGrid.Cursor = Cursors.Hand;

        if (_selectedIndex >= _buttons.Count) _selectedIndex = 0;
        _scrubHoverIndex = -1;
        UpdateVisualSelection(animate: false);
    }

    public void SelectIndex(int index, bool raiseEvent = false)
    {
        if (index < 0 || index >= _buttons.Count) return;
        bool changed = _selectedIndex != index;
        if (!changed && _hasPositionedOnce)
            return;
        _selectedIndex = index;
        _scrubHoverIndex = -1;
        UpdateVisualSelection(animate: _hasPositionedOnce);
        if (changed && raiseEvent)
            SelectionChanged?.Invoke(index);
    }

    public void ClearSelection()
    {
        _selectedIndex = -1;
        _scrubHoverIndex = -1;
        ThumbBorder.Visibility = Visibility.Collapsed;
        UpdateLabelHighlights(-1);
    }

    private void RootGrid_SizeChanged(object sender, SizeChangedEventArgs e)
    {
        if (_selectedIndex < 0 || _selectedIndex >= _buttons.Count) return;
        double totalW = RootGrid.ActualWidth;
        if (totalW <= 0 || _buttons.Count == 0) return;

        double segW = totalW / _buttons.Count;
        double targetX = _selectedIndex * segW;
        ThumbBorder.Width = Math.Max(0.0, segW);

        // Preserve active glide if content below resized/toggled a scrollbar during transition
        if (_hasPositionedOnce && _lens.IsAnimating)
            _lens.RetargetWhileAnimating(targetX, segW);
        else
            UpdateVisualSelection(animate: false);
    }

    private void RootGrid_PreviewMouseLeftButtonDown(object sender, MouseButtonEventArgs e)
    {
        if (_buttons.Count == 0 || RootGrid.ActualWidth <= 0) return;
        _pointerDown = true;
        _isScrubbing = false;
        _downPoint = e.GetPosition(RootGrid);
        double segW = RootGrid.ActualWidth / _buttons.Count;
        _downIndex = Math.Clamp((int)Math.Floor(_downPoint.X / segW), 0, _buttons.Count - 1);
        _lastScrubX = _downPoint.X;
        _scrubVelocity = 0.0;
        _lastScrubTimestamp = Stopwatch.GetTimestamp();
        RootGrid.CaptureMouse();
        e.Handled = true;
    }

    private void RootGrid_PreviewMouseMove(object sender, MouseEventArgs e)
    {
        if (!_pointerDown || e.LeftButton != MouseButtonState.Pressed || _buttons.Count <= 1) return;

        double totalW = RootGrid.ActualWidth;
        if (totalW <= 0) return;

        var pos = e.GetPosition(RootGrid);
        if (!_isScrubbing && Math.Abs(pos.X - _downPoint.X) > ScrubDragThresholdPx)
        {
            _isScrubbing = true;
        }

        if (!_isScrubbing) return;

        double segW = totalW / _buttons.Count;
        double maxLeft = totalW - segW;
        double rawLeft = pos.X - (segW * 0.5);

        // Apple Rubber-Banding past the left & right boundaries of the glass trough
        double visualLeft;
        if (rawLeft < 0.0)
            visualLeft = SpringSolver.RubberBand(rawLeft, segW * 0.65);
        else if (rawLeft > maxLeft)
            visualLeft = maxLeft + SpringSolver.RubberBand(rawLeft - maxLeft, segW * 0.65);
        else
            visualLeft = rawLeft;

        long now = Stopwatch.GetTimestamp();
        double dt = (now - _lastScrubTimestamp) / (double)Stopwatch.Frequency;
        if (dt > 0.001)
        {
            double instVel = (pos.X - _lastScrubX) / dt;
            _scrubVelocity = (_scrubVelocity * 0.6) + (instVel * 0.4);
            _lastScrubX = pos.X;
            _lastScrubTimestamp = now;
        }

        ThumbBorder.Width = Math.Max(0.0, segW);
        _lens.ScrubTo(visualLeft, _scrubVelocity, liftScale: 1.045);

        int hoverIdx = Math.Clamp((int)Math.Floor(pos.X / segW), 0, _buttons.Count - 1);
        if (hoverIdx != _scrubHoverIndex)
        {
            _scrubHoverIndex = hoverIdx;
            UpdateLabelHighlights(hoverIdx);
        }
        e.Handled = true;
    }

    private void RootGrid_PreviewMouseLeftButtonUp(object sender, MouseButtonEventArgs e)
    {
        if (!_pointerDown) return;
        bool wasScrubbing = _isScrubbing;
        _pointerDown = false;
        _isScrubbing = false;

        if (RootGrid.IsMouseCaptured)
            RootGrid.ReleaseMouseCapture();

        double totalW = RootGrid.ActualWidth;
        if (totalW > 0 && _buttons.Count > 0)
        {
            double segW = totalW / _buttons.Count;
            var pos = e.GetPosition(RootGrid);
            int targetIdx = wasScrubbing
                ? Math.Clamp((int)Math.Floor(pos.X / segW), 0, _buttons.Count - 1)
                : (_downIndex >= 0 ? _downIndex : Math.Clamp((int)Math.Floor(pos.X / segW), 0, _buttons.Count - 1));
            bool changed = _selectedIndex != targetIdx;
            _selectedIndex = targetIdx;
            _scrubHoverIndex = -1;
            UpdateLabelHighlights(_selectedIndex);
            _lens.GlideTo(_selectedIndex * segW, segW, initialVelocity: wasScrubbing ? _scrubVelocity * 0.5 : null);
            if (changed)
                SelectionChanged?.Invoke(targetIdx);
        }
        _downIndex = -1;
        e.Handled = true;
    }

    private void RootGrid_LostMouseCapture(object sender, MouseEventArgs e)
    {
        if (!_isScrubbing && !_pointerDown) return;
        _pointerDown = false;
        _isScrubbing = false;
        _downIndex = -1;
        _scrubHoverIndex = -1;
        UpdateVisualSelection(animate: true);
    }

    private void UpdateLabelHighlights(int activeIndex)
    {
        for (int i = 0; i < _buttons.Count; i++)
        {
            bool active = i == activeIndex;
            _buttons[i].FontWeight = active ? FontWeights.Bold : FontWeights.Medium;
            _buttons[i].SetResourceReference(
                Control.ForegroundProperty,
                active ? "TextPrimary" : "TextSecondary");
        }
    }

    private void UpdateVisualSelection(bool animate)
    {
        UpdateLabelHighlights(_selectedIndex);

        if (_selectedIndex < 0 || _selectedIndex >= _buttons.Count)
        {
            ThumbBorder.Visibility = Visibility.Collapsed;
            return;
        }

        ThumbBorder.Visibility = Visibility.Visible;

        double totalW = RootGrid.ActualWidth;
        if (totalW <= 0 || _buttons.Count == 0) return;

        double segW = totalW / _buttons.Count;
        double targetX = _selectedIndex * segW;
        ThumbBorder.Width = Math.Max(0.0, segW);

        if (!animate || !_hasPositionedOnce)
        {
            _lens.SnapImmediate(targetX, segW);
            _hasPositionedOnce = true;
            return;
        }

        _lens.GlideTo(targetX, segW);
    }
}
