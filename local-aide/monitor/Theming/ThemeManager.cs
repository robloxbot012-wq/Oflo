using System;
using System.Collections.Generic;
using System.Windows;
using System.Windows.Media;
using Microsoft.Win32;

namespace LocalAideMonitor.Theming;

public enum AppAppearance
{
    Light,
    Dark,
    HighContrast
}

public sealed class ThemeManager : IDisposable
{
    private readonly List<WeakReference<Window>> _trackedWindows = new();
    private readonly Dictionary<IntPtr, BackdropKind> _windowBackdrops = new();
    private ResourceDictionary? _activePalette;
    private AppAppearance? _testOverride;
    private bool? _reduceTransparencyOverride;
    private bool _isHeadlessCapture;
    private bool _userReduceTransparency;
    private string _userPreference = "dark";
    private bool _subscribed;

    public static ThemeManager Instance { get; } = new();

    public AppAppearance CurrentAppearance { get; private set; } = AppAppearance.Dark;
    public string UserPreference => _userPreference;
    public bool UserReduceTransparency => _userReduceTransparency;
    public bool EffectiveReduceTransparency { get; private set; }
    public bool IsDark => CurrentAppearance == AppAppearance.Dark;
    public bool IsHighContrast { get; private set; }
    public bool IsTransparencyEnabled { get; private set; }
    public bool IsReducedMotion { get; private set; }
    public bool IsHeadlessCapture => _isHeadlessCapture;

    public event Action<AppAppearance>? ThemeChanged;

    public void Initialize(System.Windows.Application app, string? userPreference = null, bool reduceTransparency = false)
    {
        if (!string.IsNullOrWhiteSpace(userPreference))
            _userPreference = NormalizePreference(userPreference);
        _userReduceTransparency = reduceTransparency;

        if (!_subscribed)
        {
            SystemEvents.UserPreferenceChanged += OnUserPreferenceChanged;
            _subscribed = true;
        }
        ApplyCurrentSystemTheme(app);
    }

    public void SetUserPreference(string? preference)
    {
        _userPreference = NormalizePreference(preference);
        if (System.Windows.Application.Current != null)
            ApplyCurrentSystemTheme(System.Windows.Application.Current);
    }

    public void SetReduceTransparency(bool reduceTransparency)
    {
        _userReduceTransparency = reduceTransparency;
        if (System.Windows.Application.Current != null)
            ApplyCurrentSystemTheme(System.Windows.Application.Current);
    }

    public void SetHeadlessCaptureMode(bool isHeadless)
    {
        _isHeadlessCapture = isHeadless;
        if (System.Windows.Application.Current != null)
            ApplyCurrentSystemTheme(System.Windows.Application.Current);
    }

    public void RegisterWindow(Window window, BackdropKind preferredBackdrop)
    {
        if (window == null) return;
        _trackedWindows.Add(new WeakReference<Window>(window));
        void Apply()
        {
            var handle = new System.Windows.Interop.WindowInteropHelper(window).Handle;
            if (handle != IntPtr.Zero)
                _windowBackdrops[handle] = preferredBackdrop;
            DwmBackdrop.ApplyToWindow(window, IsDark, IsTransparencyEnabled, preferredBackdrop);
        }

        if (window.IsLoaded) Apply();
        else window.SourceInitialized += (_, _) => Apply();
    }

    public void ApplyThemeOverrideForTest(AppAppearance? appearanceOverride)
    {
        _testOverride = appearanceOverride;
        if (System.Windows.Application.Current != null)
            ApplyCurrentSystemTheme(System.Windows.Application.Current);
    }

    public void ApplyReduceTransparencyOverrideForTest(bool? reduceTransparencyOverride)
    {
        _reduceTransparencyOverride = reduceTransparencyOverride;
        if (System.Windows.Application.Current != null)
            ApplyCurrentSystemTheme(System.Windows.Application.Current);
    }

    public void RefreshPreferences()
    {
        if (System.Windows.Application.Current != null)
            ApplyCurrentSystemTheme(System.Windows.Application.Current);
    }

    private void OnUserPreferenceChanged(object? sender, UserPreferenceChangedEventArgs e)
    {
        if (System.Windows.Application.Current == null) return;
        System.Windows.Application.Current.Dispatcher.BeginInvoke(new Action(() =>
        {
            ApplyCurrentSystemTheme(System.Windows.Application.Current);
        }));
    }

    private static string NormalizePreference(string? pref)
    {
        return (pref ?? "dark").Trim().ToLowerInvariant() switch
        {
            "light" or "paper" => "light",
            "system" or "auto" => "system",
            _ => "dark"
        };
    }

    private static readonly (string BrushKey, string OpaqueColorKey)[] OpaqueSurfaceOverrides =
    {
        ("SurfaceWindow", "SurfaceWindowOpaqueColor"),
        ("SurfaceSidebar", "SurfaceSidebarOpaqueColor"),
        ("SurfaceGlassSidebar", "SurfaceSidebarOpaqueColor"),
        ("SurfaceCard", "SurfaceCardOpaqueColor"),
        ("SurfaceGlassFloating", "SurfaceSidebarOpaqueColor"),
        ("SurfaceCardElevated", "SurfaceCardElevatedOpaqueColor"),
        ("SurfaceControl", "SurfaceControlOpaqueColor"),
        ("SurfaceControlHover", "SurfaceControlHoverOpaqueColor"),
        ("MiniBarBackground", "MiniBarBackgroundOpaqueColor"),
        ("TintWarningBg", "TintWarningBgOpaqueColor"),
        ("TintDangerBg", "TintDangerBgOpaqueColor"),
        ("BgCanvas", "SurfaceWindowOpaqueColor"),
        ("BgCard", "SurfaceCardOpaqueColor"),
        ("BgCardAlt", "SurfaceCardElevatedOpaqueColor")
    };

    private static void ApplyOpaqueOverrides(ResourceDictionary dict)
    {
        foreach (var (brushKey, colorKey) in OpaqueSurfaceOverrides)
        {
            if (dict[colorKey] is Color opaqueColor)
            {
                var brush = new SolidColorBrush(opaqueColor);
                brush.Freeze();
                dict[brushKey] = brush;
            }
        }

        if (dict["BorderHairlineOpaqueColor"] is Color borderCol)
        {
            var borderBrush = new SolidColorBrush(borderCol);
            borderBrush.Freeze();
            dict["GlassSpecularBorder"] = borderBrush;
            dict["GlassLensBorder"] = borderBrush;
            dict["GlassCardBorder"] = borderBrush;
            dict["BorderHairline"] = borderBrush;
        }

        dict["GlassMeniscusGlare"] = Brushes.Transparent;
        dict["GlassShadowOpacity"] = 0.0;
    }

    private void ApplyCurrentSystemTheme(System.Windows.Application app)
    {
        bool highContrast = SystemParameters.HighContrast;
        bool appsLight = ReadRegistryBool(@"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize", "AppsUseLightTheme", defaultValue: false);
        bool systemTransparency = ReadRegistryBool(@"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize", "EnableTransparency", defaultValue: true);
        bool reducedMotion = !SystemParameters.ClientAreaAnimation;

        AppAppearance nextAppearance = _testOverride ?? (highContrast
            ? AppAppearance.HighContrast
            : _userPreference switch
            {
                "light" => AppAppearance.Light,
                "system" => appsLight ? AppAppearance.Light : AppAppearance.Dark,
                _ => AppAppearance.Dark
            });

        IsHighContrast = nextAppearance == AppAppearance.HighContrast;
        bool reduceTransparency = _reduceTransparencyOverride ?? (_userReduceTransparency || !systemTransparency);
        EffectiveReduceTransparency = IsHighContrast || reduceTransparency || !DwmBackdrop.IsWindows11BackdropSupported();
        IsTransparencyEnabled = !EffectiveReduceTransparency && !_isHeadlessCapture;
        IsReducedMotion = reducedMotion;
        CurrentAppearance = nextAppearance;

        string uriPath = nextAppearance switch
        {
            AppAppearance.Light => "Themes/Colors.Light.xaml",
            AppAppearance.HighContrast => "Themes/HighContrastTheme.xaml",
            _ => "Themes/Colors.Dark.xaml"
        };

        var nextDict = new ResourceDictionary { Source = new Uri(uriPath, UriKind.Relative) };
        if (!IsHighContrast && (EffectiveReduceTransparency || _isHeadlessCapture && _reduceTransparencyOverride == true))
        {
            ApplyOpaqueOverrides(nextDict);
        }

        var merged = app.Resources.MergedDictionaries;
        for (int i = merged.Count - 1; i >= 0; i--)
        {
            var src = merged[i].Source?.OriginalString ?? "";
            if (merged[i] == _activePalette ||
                src.EndsWith("Colors.Dark.xaml", StringComparison.OrdinalIgnoreCase) ||
                src.EndsWith("Colors.Light.xaml", StringComparison.OrdinalIgnoreCase) ||
                src.EndsWith("HighContrastTheme.xaml", StringComparison.OrdinalIgnoreCase))
            {
                merged.RemoveAt(i);
            }
        }
        merged.Insert(0, nextDict);
        _activePalette = nextDict;

        ReapplyWindowBackdrops();
        ThemeChanged?.Invoke(nextAppearance);
    }

    private void ReapplyWindowBackdrops()
    {
        for (int i = _trackedWindows.Count - 1; i >= 0; i--)
        {
            if (!_trackedWindows[i].TryGetTarget(out var w))
            {
                _trackedWindows.RemoveAt(i);
                continue;
            }
            var handle = new System.Windows.Interop.WindowInteropHelper(w).Handle;
            var preferred = (handle != IntPtr.Zero && _windowBackdrops.TryGetValue(handle, out var kind))
                ? kind
                : BackdropKind.None;
            DwmBackdrop.ApplyToWindow(w, IsDark, IsTransparencyEnabled, preferred);
        }
    }

    private static bool ReadRegistryBool(string subKey, string valueName, bool defaultValue)
    {
        try
        {
            using var key = Registry.CurrentUser.OpenSubKey(subKey);
            if (key?.GetValue(valueName) is int i)
                return i != 0;
        }
        catch
        {
        }
        return defaultValue;
    }

    public void Dispose()
    {
        if (_subscribed)
        {
            SystemEvents.UserPreferenceChanged -= OnUserPreferenceChanged;
            _subscribed = false;
        }
    }
}
