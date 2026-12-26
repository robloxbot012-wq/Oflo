using System;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Effects;

namespace LocalAideMonitor.Effects;

/// <summary>
/// WPF ShaderEffect wrapper for the compiled HLSL Liquid Glass shader ported from
/// dragosniamtu/WPF-Liquid-Glass-Effect (rounded-box SDF, spherical curvature 1 - sqrt(1 - d^2),
/// RGB chromatic dispersion, and dynamic Gaussian blur — borderless with zero white outlines).
/// </summary>
public sealed class LiquidGlassLensEffect : ShaderEffect
{
    private static readonly PixelShader SharedPixelShader = CreateShader();

    private static PixelShader CreateShader()
    {
        var ps = new PixelShader
        {
            UriSource = new Uri("pack://application:,,,/Oflo;component/Shaders/LiquidGlassLens.ps", UriKind.Absolute)
        };
        ps.Freeze();
        return ps;
    }

    public static readonly DependencyProperty InputProperty =
        RegisterPixelShaderSamplerProperty(nameof(Input), typeof(LiquidGlassLensEffect), 0);

    public static readonly DependencyProperty AspectRatioProperty =
        DependencyProperty.Register(nameof(AspectRatio), typeof(double), typeof(LiquidGlassLensEffect),
            new UIPropertyMetadata(3.0, PixelShaderConstantCallback(0)));

    public static readonly DependencyProperty CornerRadiusNormProperty =
        DependencyProperty.Register(nameof(CornerRadiusNorm), typeof(double), typeof(LiquidGlassLensEffect),
            new UIPropertyMetadata(0.36, PixelShaderConstantCallback(1)));

    public static readonly DependencyProperty RefractionStrengthProperty =
        DependencyProperty.Register(nameof(RefractionStrength), typeof(double), typeof(LiquidGlassLensEffect),
            new UIPropertyMetadata(1.0, PixelShaderConstantCallback(2)));

    public static readonly DependencyProperty ChromaticAberrationProperty =
        DependencyProperty.Register(nameof(ChromaticAberration), typeof(double), typeof(LiquidGlassLensEffect),
            new UIPropertyMetadata(1.0, PixelShaderConstantCallback(3)));

    public static readonly DependencyProperty BlurRadiusProperty =
        DependencyProperty.Register(nameof(BlurRadius), typeof(double), typeof(LiquidGlassLensEffect),
            new UIPropertyMetadata(0.010, PixelShaderConstantCallback(4)));

    public static readonly DependencyProperty BrightnessProperty =
        DependencyProperty.Register(nameof(Brightness), typeof(double), typeof(LiquidGlassLensEffect),
            new UIPropertyMetadata(1.06, PixelShaderConstantCallback(5)));

    public static readonly DependencyProperty LightModeProperty =
        DependencyProperty.Register(nameof(LightMode), typeof(double), typeof(LiquidGlassLensEffect),
            new UIPropertyMetadata(0.0, PixelShaderConstantCallback(6)));

    public static readonly DependencyProperty FlowBoostProperty =
        DependencyProperty.Register(nameof(FlowBoost), typeof(double), typeof(LiquidGlassLensEffect),
            new UIPropertyMetadata(0.0, PixelShaderConstantCallback(7)));

    public static readonly DependencyProperty TintColorProperty =
        DependencyProperty.Register(nameof(TintColor), typeof(Color), typeof(LiquidGlassLensEffect),
            new UIPropertyMetadata(Color.FromArgb(46, 226, 234, 246), PixelShaderConstantCallback(8)));

    public LiquidGlassLensEffect()
    {
        PixelShader = SharedPixelShader;
        UpdateShaderValue(InputProperty);
        UpdateShaderValue(AspectRatioProperty);
        UpdateShaderValue(CornerRadiusNormProperty);
        UpdateShaderValue(RefractionStrengthProperty);
        UpdateShaderValue(ChromaticAberrationProperty);
        UpdateShaderValue(BlurRadiusProperty);
        UpdateShaderValue(BrightnessProperty);
        UpdateShaderValue(LightModeProperty);
        UpdateShaderValue(FlowBoostProperty);
        UpdateShaderValue(TintColorProperty);
    }

    public Brush Input
    {
        get => (Brush)GetValue(InputProperty);
        set => SetValue(InputProperty, value);
    }

    public double AspectRatio
    {
        get => (double)GetValue(AspectRatioProperty);
        set => SetValue(AspectRatioProperty, value);
    }

    public double CornerRadiusNorm
    {
        get => (double)GetValue(CornerRadiusNormProperty);
        set => SetValue(CornerRadiusNormProperty, value);
    }

    public double RefractionStrength
    {
        get => (double)GetValue(RefractionStrengthProperty);
        set => SetValue(RefractionStrengthProperty, value);
    }

    public double ChromaticAberration
    {
        get => (double)GetValue(ChromaticAberrationProperty);
        set => SetValue(ChromaticAberrationProperty, value);
    }

    public double BlurRadius
    {
        get => (double)GetValue(BlurRadiusProperty);
        set => SetValue(BlurRadiusProperty, value);
    }

    public double Brightness
    {
        get => (double)GetValue(BrightnessProperty);
        set => SetValue(BrightnessProperty, value);
    }

    public double LightMode
    {
        get => (double)GetValue(LightModeProperty);
        set => SetValue(LightModeProperty, value);
    }

    public double FlowBoost
    {
        get => (double)GetValue(FlowBoostProperty);
        set => SetValue(FlowBoostProperty, value);
    }

    public Color TintColor
    {
        get => (Color)GetValue(TintColorProperty);
        set => SetValue(TintColorProperty, value);
    }
}
