using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Windows;
using System.Windows.Input;
using System.Windows.Media;
using Forms = System.Windows.Forms;

namespace LocalAideMonitor.Motion;

public sealed class MiniBarDragController : IDisposable
{
    private const double DragHysteresisDip = 4.0;
    private const double EdgeMarginDip = 16.0;
    private const double RubberBandDimension = 220.0;

    private readonly Window _window;
    private readonly SpringChannel _xChannel;
    private readonly SpringChannel _yChannel;
    private readonly Action? _onClickWithoutDrag;
    private readonly List<(Point ScreenDip, double TimeSec)> _samples = new(10);
    private readonly Stopwatch _timer = Stopwatch.StartNew();

    private bool _pointerDown;
    private bool _isDragging;
    private Point _downScreenDip;
    private Point _grabOffsetDip;

    public MiniBarDragController(Window window, Action? onClickWithoutDrag = null)
    {
        _window = window;
        _onClickWithoutDrag = onClickWithoutDrag;
        _xChannel = new SpringChannel(window.Left, x => _window.Left = x, SpringSpec.MomentumSnap, 0.25, 0.5);
        _yChannel = new SpringChannel(window.Top, y => _window.Top = y, SpringSpec.MomentumSnap, 0.25, 0.5);

        _window.PreviewMouseLeftButtonDown += OnPointerDown;
        _window.PreviewMouseMove += OnPointerMove;
        _window.PreviewMouseLeftButtonUp += OnPointerUp;
        _window.LostMouseCapture += OnLostCapture;
    }

    public bool IsSnappedToBottomHalf
    {
        get
        {
            var area = GetWorkAreaDip(_window.Left + _window.Width / 2, _window.Top + _window.Height / 2);
            return (_window.Top + _window.Height / 2) >= (area.Top + area.Height / 2);
        }
    }

    public void SyncPositionImmediate(double left, double top)
    {
        _xChannel.SetImmediate(left);
        _yChannel.SetImmediate(top);
    }

    public void AnimateTo(double left, double top, SpringSpec? spec = null)
    {
        _xChannel.SetTarget(left, spec ?? SpringSpec.UiDefault);
        _yChannel.SetTarget(top, spec ?? SpringSpec.UiDefault);
    }

    private void OnPointerDown(object sender, MouseButtonEventArgs e)
    {
        if (e.ClickCount >= 2) return;
        var screenDip = GetCursorScreenDip();
        _pointerDown = true;
        _isDragging = false;
        _downScreenDip = screenDip;

        // Interrupt mid-flight snap cleanly from live presentation position
        _xChannel.SetImmediate(_window.Left);
        _yChannel.SetImmediate(_window.Top);
        _grabOffsetDip = new Point(screenDip.X - _window.Left, screenDip.Y - _window.Top);

        _samples.Clear();
        _samples.Add((screenDip, _timer.Elapsed.TotalSeconds));
        _window.CaptureMouse();
    }

    private void OnPointerMove(object sender, MouseEventArgs e)
    {
        if (!_pointerDown || e.LeftButton != MouseButtonState.Pressed) return;

        var screenDip = GetCursorScreenDip();
        if (!_isDragging)
        {
            double dx = screenDip.X - _downScreenDip.X;
            double dy = screenDip.Y - _downScreenDip.Y;
            if ((dx * dx + dy * dy) < (DragHysteresisDip * DragHysteresisDip))
                return;
            _isDragging = true;
        }

        double rawX = screenDip.X - _grabOffsetDip.X;
        double rawY = screenDip.Y - _grabOffsetDip.Y;
        var area = GetWorkAreaDip(screenDip.X, screenDip.Y);

        double minX = area.Left + EdgeMarginDip;
        double maxX = Math.Max(minX, area.Right - _window.Width - EdgeMarginDip);
        double minY = area.Top + EdgeMarginDip;
        double maxY = Math.Max(minY, area.Bottom - _window.Height - EdgeMarginDip);

        double clampedX = ApplyEdgeRubberBand(rawX, minX, maxX);
        double clampedY = ApplyEdgeRubberBand(rawY, minY, maxY);

        _window.Left = clampedX;
        _window.Top = clampedY;

        double nowSec = _timer.Elapsed.TotalSeconds;
        _samples.Add((screenDip, nowSec));
        if (_samples.Count > 8) _samples.RemoveAt(0);
    }

    private void OnPointerUp(object sender, MouseButtonEventArgs e)
    {
        if (!_pointerDown) return;
        bool wasDragging = _isDragging;
        _pointerDown = false;
        _isDragging = false;
        if (_window.IsMouseCaptured) _window.ReleaseMouseCapture();

        if (!wasDragging)
        {
            _onClickWithoutDrag?.Invoke();
            return;
        }

        SnapWithMomentum();
    }

    private void OnLostCapture(object sender, MouseEventArgs e)
    {
        if (!_pointerDown) return;
        bool wasDragging = _isDragging;
        _pointerDown = false;
        _isDragging = false;
        if (wasDragging) SnapWithMomentum();
    }

    private void SnapWithMomentum()
    {
        var (vx, vy) = ComputeReleaseVelocityDipPerSec();
        double projX = _window.Left + SpringSolver.ProjectMomentum(vx, 0.995);
        double projY = _window.Top + SpringSolver.ProjectMomentum(vy, 0.995);

        var anchor = FindNearestWorkAreaAnchor(projX, projY);
        _xChannel.SetImmediate(_window.Left, vx);
        _yChannel.SetImmediate(_window.Top, vy);
        _xChannel.SetTarget(anchor.X, SpringSpec.MomentumSnap, vx);
        _yChannel.SetTarget(anchor.Y, SpringSpec.MomentumSnap, vy);
    }

    private (double Vx, double Vy) ComputeReleaseVelocityDipPerSec()
    {
        if (_samples.Count < 2) return (0.0, 0.0);
        double latestT = _samples[^1].TimeSec;
        int startIdx = _samples.Count - 1;
        while (startIdx > 0 && (latestT - _samples[startIdx - 1].TimeSec) <= 0.080)
            startIdx--;

        if (startIdx == _samples.Count - 1) startIdx = _samples.Count - 2;
        double dt = _samples[^1].TimeSec - _samples[startIdx].TimeSec;
        if (dt <= 0.002) return (0.0, 0.0);

        double vx = (_samples[^1].ScreenDip.X - _samples[startIdx].ScreenDip.X) / dt;
        double vy = (_samples[^1].ScreenDip.Y - _samples[startIdx].ScreenDip.Y) / dt;
        return (Math.Clamp(vx, -3600.0, 3600.0), Math.Clamp(vy, -3600.0, 3600.0));
    }

    private Point FindNearestWorkAreaAnchor(double projX, double projY)
    {
        double bestDistSq = double.MaxValue;
        Point best = new(projX, projY);
        Span<double> xs = stackalloc double[3];
        Span<double> ys = stackalloc double[2];

        foreach (var screen in Forms.Screen.AllScreens)
        {
            var area = RectFromPixels(screen.WorkingArea);
            double leftX = area.Left + EdgeMarginDip;
            double centerX = area.Left + (area.Width - _window.Width) / 2.0;
            double rightX = Math.Max(leftX, area.Right - _window.Width - EdgeMarginDip);
            double topY = area.Top + EdgeMarginDip;
            double bottomY = Math.Max(topY, area.Bottom - _window.Height - EdgeMarginDip);

            xs[0] = leftX; xs[1] = centerX; xs[2] = rightX;
            ys[0] = topY; ys[1] = bottomY;

            for (int yi = 0; yi < ys.Length; yi++)
            {
                for (int xi = 0; xi < xs.Length; xi++)
                {
                    double dx = xs[xi] - projX;
                    double dy = ys[yi] - projY;
                    double dSq = dx * dx + dy * dy;
                    if (dSq < bestDistSq)
                    {
                        bestDistSq = dSq;
                        best = new Point(xs[xi], ys[yi]);
                    }
                }
            }
        }

        return best;
    }

    private static double ApplyEdgeRubberBand(double raw, double min, double max)
    {
        if (raw < min) return min - SpringSolver.RubberBand(min - raw, RubberBandDimension);
        if (raw > max) return max + SpringSolver.RubberBand(raw - max, RubberBandDimension);
        return raw;
    }

    private Rect GetWorkAreaDip(double screenDipX, double screenDipY)
    {
        var dpi = VisualTreeHelper.GetDpi(_window);
        int px = (int)Math.Round(screenDipX * dpi.DpiScaleX);
        int py = (int)Math.Round(screenDipY * dpi.DpiScaleY);
        var screen = Forms.Screen.FromPoint(new System.Drawing.Point(px, py));
        return RectFromPixels(screen.WorkingArea);
    }

    private Rect RectFromPixels(System.Drawing.Rectangle r)
    {
        var dpi = VisualTreeHelper.GetDpi(_window);
        return new Rect(
            r.Left / dpi.DpiScaleX,
            r.Top / dpi.DpiScaleY,
            r.Width / dpi.DpiScaleX,
            r.Height / dpi.DpiScaleY);
    }

    private Point GetCursorScreenDip()
    {
        var pos = Forms.Control.MousePosition;
        var dpi = VisualTreeHelper.GetDpi(_window);
        return new Point(pos.X / dpi.DpiScaleX, pos.Y / dpi.DpiScaleY);
    }

    public void Dispose()
    {
        _window.PreviewMouseLeftButtonDown -= OnPointerDown;
        _window.PreviewMouseMove -= OnPointerMove;
        _window.PreviewMouseLeftButtonUp -= OnPointerUp;
        _window.LostMouseCapture -= OnLostCapture;
    }
}
