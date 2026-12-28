using System;
using System.Runtime.CompilerServices;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Shapes;
using LocalAideMonitor.Effects;
using LocalAideMonitor.Theming;

namespace LocalAideMonitor.Motion;

/// <summary>
/// Apple Liquid Glass optical physics:
/// 1) GPU-only cursor-reactive specular sheen (single frozen RadialGradientBrush Ellipse moved via TranslateTransform —
///    zero per-frame brush mutations, zero path re-tessellation, zero MilCore stalls, 0% idle CPU via SpringClock).
/// 2) Hydrodynamic droplet lens controller with velocity-coupled squash &amp; stretch, lift, and drag-scrubbing.
/// Respects Reduce Motion and Reduce Transparency automatically.
/// </summary>
public static class LiquidGlassBehaviors
{
    public static readonly DependencyProperty FluidSpecularEnabledProperty =
        DependencyProperty.RegisterAttached(
            "FluidSpecularEnabled",
            typeof(bool),
            typeof(LiquidGlassBehaviors),
            new PropertyMetadata(false, OnFluidSpecularEnabledChanged));

    public static readonly DependencyProperty SpecularCornerRadiusProperty =
        DependencyProperty.RegisterAttached(
            "SpecularCornerRadius",
            typeof(CornerRadius),
            typeof(LiquidGlassBehaviors),
            new PropertyMetadata(new CornerRadius(16)));

    public static readonly DependencyProperty SpecularIntensityProperty =
        DependencyProperty.RegisterAttached(
            "SpecularIntensity",
            typeof(double),
            typeof(LiquidGlassBehaviors),
            new PropertyMetadata(1.0));

    private static readonly ConditionalWeakTable<Panel, SpecularSurfaceHost> SpecularHosts = new();

    public static bool GetFluidSpecularEnabled(DependencyObject obj) => (bool)obj.GetValue(FluidSpecularEnabledProperty);
    public static void SetFluidSpecularEnabled(DependencyObject obj, bool value) => obj.SetValue(FluidSpecularEnabledProperty, value);

    public static CornerRadius GetSpecularCornerRadius(DependencyObject obj) => (CornerRadius)obj.GetValue(SpecularCornerRadiusProperty);
    public static void SetSpecularCornerRadius(DependencyObject obj, CornerRadius value) => obj.SetValue(SpecularCornerRadiusProperty, value);

    public static double GetSpecularIntensity(DependencyObject obj) => (double)obj.GetValue(SpecularIntensityProperty);
    public static void SetSpecularIntensity(DependencyObject obj, double value) => obj.SetValue(SpecularIntensityProperty, value);

    private static void OnFluidSpecularEnabledChanged(DependencyObject d, DependencyPropertyChangedEventArgs e)
    {
        if (d is not Panel panel) return;
        if ((bool)e.NewValue)
        {
            if (!SpecularHosts.TryGetValue(panel, out _))
            {
                var host = new SpecularSurfaceHost(panel);
                SpecularHosts.Add(panel, host);
            }
        }
        else if (SpecularHosts.TryGetValue(panel, out var existing))
        {
            existing.Detach();
            SpecularHosts.Remove(panel);
        }
    }

    /// <summary>
    /// Lightweight GPU-only optical specular spot. Uses ONE frozen RadialGradientBrush Ellipse
    /// translated by a TranslateTransform on a single coalesced SpringClock tick.
    /// Never mutates brush stops or borders per frame.
    /// </summary>
    private sealed class SpecularSurfaceHost : ISpringTickable
    {
        private readonly Panel _panel;
        private readonly Canvas _clipCanvas;
        private readonly Ellipse _spot;
        private readonly TranslateTransform _spotTranslate;
        private readonly double _cornerRadius;
        private readonly double _intensityScale;

        private double _x, _vx, _targetX;
        private double _y, _vy, _targetY;
        private double _op, _vop, _targetOp;
        private Point _lastPointer = new(-9999, -9999);
        private bool _attached;
        private bool _isActive;

        private const double SpotDiameter = 220.0;
        private const double SpotRadius = SpotDiameter * 0.5;

        public SpecularSurfaceHost(Panel panel)
        {
            _panel = panel;
            _intensityScale = Math.Clamp(GetSpecularIntensity(panel), 0.2, 1.5);
            var cr = GetSpecularCornerRadius(panel);
            _cornerRadius = Math.Max(cr.TopLeft, Math.Max(cr.TopRight, Math.Max(cr.BottomLeft, cr.BottomRight)));

            _spotTranslate = new TranslateTransform(-SpotRadius, -SpotRadius);
            _spot = new Ellipse
            {
                Width = SpotDiameter,
                Height = SpotDiameter,
                IsHitTestVisible = false,
                Opacity = 0.0,
                RenderTransform = _spotTranslate,
                CacheMode = new BitmapCache()
            };

            _clipCanvas = new Canvas
            {
                IsHitTestVisible = false,
                ClipToBounds = true,
                Background = Brushes.Transparent
            };
            _clipCanvas.Children.Add(_spot);

            if (_panel is Grid g)
            {
                int rows = Math.Max(1, g.RowDefinitions.Count);
                int cols = Math.Max(1, g.ColumnDefinitions.Count);
                Grid.SetRowSpan(_clipCanvas, rows);
                Grid.SetColumnSpan(_clipCanvas, cols);
            }
            Panel.SetZIndex(_clipCanvas, 90);

            _panel.Children.Add(_clipCanvas);
            _panel.SizeChanged += OnPanelSizeChanged;
            _panel.PreviewMouseMove += OnPreviewMouseMove;
            _panel.MouseEnter += OnMouseEnter;
            _panel.MouseLeave += OnMouseLeave;
            _panel.Unloaded += OnUnloaded;
            ThemeManager.Instance.ThemeChanged += OnThemeChanged;
            _attached = true;

            RebuildFrozenSpotBrush();
            UpdateClip();
        }

        private void RebuildFrozenSpotBrush()
        {
            if (ThemeManager.Instance.EffectiveReduceTransparency)
            {
                _clipCanvas.Visibility = Visibility.Collapsed;
                return;
            }
            _clipCanvas.Visibility = Visibility.Visible;

            bool isDark = ThemeManager.Instance.IsDark;
            byte coreA = isDark
                ? (byte)Math.Clamp(Math.Round(26.0 * _intensityScale), 0, 42)
                : (byte)Math.Clamp(Math.Round(68.0 * _intensityScale), 0, 96);
            byte midA = isDark
                ? (byte)Math.Clamp(Math.Round(9.0 * _intensityScale), 0, 18)
                : (byte)Math.Clamp(Math.Round(22.0 * _intensityScale), 0, 36);

            var brush = new RadialGradientBrush
            {
                Center = new Point(0.5, 0.5),
                GradientOrigin = new Point(0.5, 0.5),
                RadiusX = 0.5,
                RadiusY = 0.5,
                GradientStops = new GradientStopCollection
                {
                    new GradientStop(Color.FromArgb(coreA, 255, 255, 255), 0.0),
                    new GradientStop(Color.FromArgb(midA, 240, 246, 255), 0.45),
                    new GradientStop(Colors.Transparent, 1.0)
                }
            };
            brush.Freeze();
            _spot.Fill = brush;
        }

        private void UpdateClip()
        {
            double w = _panel.ActualWidth;
            double h = _panel.ActualHeight;
            if (w <= 0 || h <= 0) return;
            double r = Math.Min(_cornerRadius, Math.Min(w, h) * 0.5);
            var geo = new RectangleGeometry(new Rect(0, 0, w, h), r, r);
            geo.Freeze();
            _clipCanvas.Clip = geo;
        }

        private void OnPanelSizeChanged(object sender, SizeChangedEventArgs e) => UpdateClip();

        private void OnThemeChanged(AppAppearance _)
        {
            if (!_attached) return;
            _panel.Dispatcher.BeginInvoke(new Action(RebuildFrozenSpotBrush));
        }

        private void OnMouseEnter(object sender, MouseEventArgs e)
        {
            if (ShouldSuspend()) return;
            var pt = e.GetPosition(_panel);
            _x = _targetX = pt.X;
            _y = _targetY = pt.Y;
            _vx = _vy = 0.0;
            _targetOp = 1.0;
            _lastPointer = pt;
            _spotTranslate.X = _x - SpotRadius;
            _spotTranslate.Y = _y - SpotRadius;
            ActivateClock();
        }

        private void OnPreviewMouseMove(object sender, MouseEventArgs e)
        {
            if (ShouldSuspend()) return;
            var pt = e.GetPosition(_panel);
            if (Math.Abs(pt.X - _lastPointer.X) < 3.0 && Math.Abs(pt.Y - _lastPointer.Y) < 3.0)
                return;
            _lastPointer = pt;
            _targetX = pt.X;
            _targetY = pt.Y;
            _targetOp = 1.0;
            ActivateClock();
        }

        private void OnMouseLeave(object sender, MouseEventArgs e)
        {
            if (ShouldSuspend()) return;
            _targetOp = 0.0;
            _lastPointer = new Point(-9999, -9999);
            ActivateClock();
        }

        private void OnUnloaded(object sender, RoutedEventArgs e)
        {
            SpringClock.Instance.Deactivate(this);
            _isActive = false;
            _op = _targetOp = _vop = 0.0;
            _spot.Opacity = 0.0;
        }

        private static bool ShouldSuspend()
            => ThemeManager.Instance.IsReducedMotion || ThemeManager.Instance.EffectiveReduceTransparency || ThemeManager.Instance.IsHeadlessCapture;

        private void ActivateClock()
        {
            if (!_isActive)
            {
                _isActive = true;
                SpringClock.Instance.Activate(this);
            }
        }

        public bool Step(double dtSeconds)
        {
            var sx = SpringSolver.Step(_x, _vx, _targetX, dtSeconds, SpringSpec.LiquidLight, 0.5, 1.0);
            var sy = SpringSolver.Step(_y, _vy, _targetY, dtSeconds, SpringSpec.LiquidLight, 0.5, 1.0);
            var so = SpringSolver.Step(_op, _vop, _targetOp, dtSeconds, SpringSpec.LiquidLight, 0.005, 0.01);

            _x = sx.Position; _vx = sx.Velocity;
            _y = sy.Position; _vy = sy.Velocity;
            _op = so.Position; _vop = so.Velocity;

            _spotTranslate.X = _x - SpotRadius;
            _spotTranslate.Y = _y - SpotRadius;
            _spot.Opacity = Math.Clamp(_op, 0.0, 1.0);

            bool allSettled = sx.IsSettled && sy.IsSettled && so.IsSettled;
            if (allSettled)
                _isActive = false;
            return !allSettled;
        }

        public void Detach()
        {
            if (!_attached) return;
            _attached = false;
            SpringClock.Instance.Deactivate(this);
            _isActive = false;
            _panel.SizeChanged -= OnPanelSizeChanged;
            _panel.PreviewMouseMove -= OnPreviewMouseMove;
            _panel.MouseEnter -= OnMouseEnter;
            _panel.MouseLeave -= OnMouseLeave;
            _panel.Unloaded -= OnUnloaded;
            ThemeManager.Instance.ThemeChanged -= OnThemeChanged;
            _panel.Children.Remove(_clipCanvas);
        }
    }
}

public enum FluidLensAxis
{
    Horizontal,
    Vertical
}

/// <summary>
/// Hydrodynamic Liquid Glass lens controller for sliding pills (sidebar nav, segmented controls,
/// variable-width harness tabs, and settings nav). Drives closed-form spring glide, velocity-coupled
/// volume-conserving squash &amp; stretch, gel lift on scrub, and dynamic meniscus glare brightening.
/// </summary>
public sealed class FluidGlassLensController
{
    private readonly FrameworkElement _lensElement;
    private readonly FluidLensAxis _axis;
    private readonly ScaleTransform _scaleTransform;
    private readonly TranslateTransform _translateTransform;
    private readonly FrameworkElement? _glareElement;
    private LiquidGlassLensEffect? _shaderEffect;

    private readonly SpringChannel _posSpring;
    private readonly SpringChannel? _widthSpring;
    private readonly SpringChannel _liftSpring;

    private double _manualVelocity;
    private bool _isManualDragging;
    private bool _hasInitialized;

    public FluidGlassLensController(
        FrameworkElement lensElement,
        FluidLensAxis axis,
        bool animateWidth = false,
        FrameworkElement? glareElement = null)
    {
        _lensElement = lensElement ?? throw new ArgumentNullException(nameof(lensElement));
        _axis = axis;
        _glareElement = glareElement;

        _lensElement.RenderTransformOrigin = new Point(0.5, 0.5);
        _scaleTransform = new ScaleTransform(1.0, 1.0);
        _translateTransform = new TranslateTransform(0.0, 0.0);

        var group = new TransformGroup();
        group.Children.Add(_scaleTransform);
        group.Children.Add(_translateTransform);
        _lensElement.RenderTransform = group;

        _posSpring = new SpringChannel(0.0, _ => ApplyTransforms(), SpringSpec.LiquidGlass, positionEpsilon: 0.08, velocityEpsilon: 0.4);
        if (animateWidth)
            _widthSpring = new SpringChannel(0.0, w =>
            {
                _lensElement.Width = Math.Max(0.0, w);
                SyncShaderGeometry();
            }, SpringSpec.LiquidGlass, positionEpsilon: 0.08, velocityEpsilon: 0.4);

        _liftSpring = new SpringChannel(1.0, _ => ApplyTransforms(), SpringSpec.LiquidLift, positionEpsilon: 0.001, velocityEpsilon: 0.005);
        AttachHlslGlassShader();
    }

    private void AttachHlslGlassShader()
    {
        try
        {
            _shaderEffect = new LiquidGlassLensEffect();
            _lensElement.SizeChanged += (_, _) => SyncShaderGeometry();
            ThemeManager.Instance.ThemeChanged += _ => _lensElement.Dispatcher.BeginInvoke(new Action(SyncShaderTheme));
            SyncShaderTheme();
            SyncShaderGeometry();
        }
        catch
        {
            _shaderEffect = null;
        }
    }

    private void SyncShaderTheme()
    {
        if (_shaderEffect == null) return;
        if (ThemeManager.Instance.EffectiveReduceTransparency || ThemeManager.Instance.IsHighContrast)
        {
            _lensElement.Effect = null;
            return;
        }

        bool isLight = !ThemeManager.Instance.IsDark;
        _shaderEffect.LightMode = isLight ? 1.0 : 0.0;
        _shaderEffect.RefractionStrength = 1.0;
        _shaderEffect.ChromaticAberration = isLight ? 0.85 : 1.15;
        _shaderEffect.BlurRadius = 0.010;
        _shaderEffect.Brightness = isLight ? 1.02 : 1.02;
        _shaderEffect.TintColor = isLight
            ? Color.FromArgb(44, 255, 255, 255)
            : Color.FromArgb(24, 212, 226, 248);

        if (!ReferenceEquals(_lensElement.Effect, _shaderEffect))
            _lensElement.Effect = _shaderEffect;
    }

    private void SyncShaderGeometry()
    {
        if (_shaderEffect == null) return;
        double w = _lensElement.ActualWidth > 0 ? _lensElement.ActualWidth : (!double.IsNaN(_lensElement.Width) ? _lensElement.Width : 90.0);
        double h = _lensElement.ActualHeight > 0 ? _lensElement.ActualHeight : (!double.IsNaN(_lensElement.Height) ? _lensElement.Height : 28.0);
        if (w > 1.0 && h > 1.0)
        {
            _shaderEffect.AspectRatio = Math.Clamp(w / h, 1.0, 14.0);
            _shaderEffect.CornerRadiusNorm = Math.Clamp(11.0 / h, 0.22, 0.48);
        }
    }

    public double CurrentPosition => _posSpring.Value;
    public double CurrentVelocity => _isManualDragging ? _manualVelocity : _posSpring.Velocity;
    public bool HasInitialized => _hasInitialized;
    public bool IsAnimating => _posSpring.IsActive || (_widthSpring?.IsActive ?? false);

    public void RetargetWhileAnimating(double targetPosition, double? targetWidth = null)
    {
        if (!IsAnimating)
        {
            SnapImmediate(targetPosition, targetWidth);
            return;
        }
        _posSpring.SetTarget(targetPosition, SpringSpec.LiquidGlass);
        if (targetWidth.HasValue)
        {
            if (_widthSpring != null) _widthSpring.SetTarget(targetWidth.Value, SpringSpec.LiquidGlass);
            else _lensElement.Width = Math.Max(0.0, targetWidth.Value);
            SyncShaderGeometry();
        }
    }

    public void SnapImmediate(double position, double? width = null)
    {
        _isManualDragging = false;
        _manualVelocity = 0.0;
        _hasInitialized = true;
        _posSpring.SetImmediate(position, 0.0);
        if (width.HasValue)
        {
            if (_widthSpring != null) _widthSpring.SetImmediate(width.Value, 0.0);
            else _lensElement.Width = Math.Max(0.0, width.Value);
            SyncShaderGeometry();
        }
        _liftSpring.SetImmediate(1.0, 0.0);
        ApplyTransforms();
    }

    public void GlideTo(double targetPosition, double? targetWidth = null, double? initialVelocity = null)
    {
        _isManualDragging = false;
        _manualVelocity = 0.0;

        bool instant = !_hasInitialized || ThemeManager.Instance.IsReducedMotion || ThemeManager.Instance.IsHeadlessCapture;
        if (instant)
        {
            SnapImmediate(targetPosition, targetWidth);
            return;
        }

        _posSpring.SetTarget(targetPosition, SpringSpec.LiquidGlass, initialVelocity);
        if (targetWidth.HasValue)
        {
            if (_widthSpring != null) _widthSpring.SetTarget(targetWidth.Value, SpringSpec.LiquidGlass);
            else _lensElement.Width = Math.Max(0.0, targetWidth.Value);
        }
        _liftSpring.SetTarget(1.0, SpringSpec.LiquidLift);
    }

    /// <summary>
    /// Direct fluid pointer scrubbing (iOS 26 Liquid Glass segmented lens drag):
    /// lifts the glass droplet, tracks pointer directly with velocity-coupled elongation.
    /// </summary>
    public void ScrubTo(double position, double velocityPxPerSec, double liftScale = 1.045)
    {
        _hasInitialized = true;
        _isManualDragging = true;
        _manualVelocity = velocityPxPerSec;
        _posSpring.SetImmediate(position, velocityPxPerSec);
        _liftSpring.SetTarget(liftScale, SpringSpec.LiquidLift);
        ApplyTransforms();
    }

    public void SetPressScale(double targetScale)
    {
        if (ThemeManager.Instance.IsReducedMotion || ThemeManager.Instance.IsHeadlessCapture)
        {
            _liftSpring.SetImmediate(1.0);
            return;
        }
        _liftSpring.SetTarget(targetScale, SpringSpec.LiquidLift);
    }

    private void ApplyTransforms()
    {
        double pos = _posSpring.Value;
        double vel = _isManualDragging ? _manualVelocity : _posSpring.Velocity;
        double lift = _liftSpring.Value;

        if (_axis == FluidLensAxis.Horizontal)
        {
            _translateTransform.X = pos;
            _translateTransform.Y = 0.0;
        }
        else
        {
            _translateTransform.X = 0.0;
            _translateTransform.Y = pos;
        }

        if (ThemeManager.Instance.IsReducedMotion || ThemeManager.Instance.IsHeadlessCapture)
        {
            _scaleTransform.ScaleX = 1.0;
            _scaleTransform.ScaleY = 1.0;
            if (_shaderEffect != null) _shaderEffect.FlowBoost = 0.0;
            if (_glareElement != null) _glareElement.Opacity = 0.0;
            return;
        }

        var (major, minor) = SpringSolver.ComputeHydrodynamicDeformation(vel);
        if (_axis == FluidLensAxis.Horizontal)
        {
            _scaleTransform.ScaleX = lift * major;
            _scaleTransform.ScaleY = lift * minor;
        }
        else
        {
            _scaleTransform.ScaleX = lift * minor;
            _scaleTransform.ScaleY = lift * major;
        }

        if (_shaderEffect != null)
        {
            double boost = Math.Clamp((Math.Abs(vel) / 1800.0) + Math.Max(0.0, (lift - 1.0) * 6.0), 0.0, 1.0);
            _shaderEffect.FlowBoost = boost;
        }
    }
}
