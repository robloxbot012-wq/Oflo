using System;
using System.Collections.Generic;
using System.Windows;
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
    private string _userPreference = "dark";
    private bool _subscribed;

    public static ThemeManager Instance { get; } = new();

    public AppAppearance CurrentAppearance { get; private set; } = AppAppearance.Dark;
    public string UserPreference => _userPreference;
    public bool IsDark => CurrentAppearance == AppAppearance.Dark;
    public bool IsHighContrast { get; private set; }
    public bool IsTransparencyEnabled { get; private set; }
    public bool IsReducedMotion { get; private set; }

    public event Action<AppAppearance>? ThemeChanged;

    public void Initialize(System.Windows.Application app, string? userPreference = null)
    {
        if (!string.IsNullOrWhiteSpace(userPreference))
            _userPreference = NormalizePreference(userPreference);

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

    public void RegisterWindow(Window window, BackdropKind preferredBackdrop)
    {
        if (window == null) return;
        _trackedWindows.Add(new WeakReference<Window>(window));
        void Apply()
        {
            var handle = new System.Windows.Interop.WindowInteropHelper(window).Handle;
            if (handle != IntPtr.Zero)
                _windowBackdrops[handle] = BackdropKind.None;
            DwmBackdrop.ApplyToWindow(window, IsDark, transparencyEnabled: false, BackdropKind.None);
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

    private void ApplyCurrentSystemTheme(System.Windows.Application app)
    {
        bool highContrast = SystemParameters.HighContrast;
        bool appsLight = ReadRegistryBool(@"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize", "AppsUseLightTheme", defaultValue: false);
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
        IsTransparencyEnabled = false;
        IsReducedMotion = reducedMotion;
        CurrentAppearance = nextAppearance;

        string uriPath = nextAppearance switch
        {
            AppAppearance.Light => "Themes/Colors.Light.xaml",
            AppAppearance.HighContrast => "Themes/HighContrastTheme.xaml",
            _ => "Themes/Colors.Dark.xaml"
        };

        var nextDict = new ResourceDictionary { Source = new Uri(uriPath, UriKind.Relative) };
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
            DwmBackdrop.ApplyToWindow(w, IsDark, transparencyEnabled: false, BackdropKind.None);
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
