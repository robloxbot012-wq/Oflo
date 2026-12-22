using System;
using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Interop;

namespace LocalAideMonitor.Theming;

public enum BackdropKind
{
    None = 1,
    Mica = 2,
    Acrylic = 3,
    Tabbed = 4
}

public static class DwmBackdrop
{
    private const int DWMWA_USE_IMMERSIVE_DARK_MODE = 20;
    private const int DWMWA_WINDOW_CORNER_PREFERENCE = 33;
    private const int DWMWA_BORDER_COLOR = 34;
    private const int DWMWA_CAPTION_COLOR = 35;
    private const int DWMWA_SYSTEMBACKDROP_TYPE = 38;
    private const int DWMWCP_DONOTROUND = 1;

    [DllImport("dwmapi.dll")]
    private static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int attrValue, int attrSize);

    public static bool IsWindows11BackdropSupported()
        => Environment.OSVersion.Version.Major >= 10 && Environment.OSVersion.Version.Build >= 22621;

    private static int ToColorRef(byte r, byte g, byte b) => r | (g << 8) | (b << 16);

    public static void ApplyToWindow(Window window, bool isDark, bool transparencyEnabled, BackdropKind kind)
    {
        if (window == null) return;
        var helper = new WindowInteropHelper(window);
        if (helper.Handle == IntPtr.Zero) return;

        try
        {
            int darkVal = isDark ? 1 : 0;
            _ = DwmSetWindowAttribute(helper.Handle, DWMWA_USE_IMMERSIVE_DARK_MODE, ref darkVal, sizeof(int));

            int cornerVal = DWMWCP_DONOTROUND;
            _ = DwmSetWindowAttribute(helper.Handle, DWMWA_WINDOW_CORNER_PREFERENCE, ref cornerVal, sizeof(int));

            int captionColor = isDark ? ToColorRef(0x08, 0x08, 0x09) : ToColorRef(0xF4, 0xF4, 0xF0);
            _ = DwmSetWindowAttribute(helper.Handle, DWMWA_CAPTION_COLOR, ref captionColor, sizeof(int));

            int borderColor = isDark ? ToColorRef(0x5A, 0x5A, 0x64) : ToColorRef(0x3E, 0x3E, 0x44);
            _ = DwmSetWindowAttribute(helper.Handle, DWMWA_BORDER_COLOR, ref borderColor, sizeof(int));

            if (IsWindows11BackdropSupported())
            {
                int backdropVal = (int)BackdropKind.None;
                _ = DwmSetWindowAttribute(helper.Handle, DWMWA_SYSTEMBACKDROP_TYPE, ref backdropVal, sizeof(int));
            }
        }
        catch
        {
        }
    }
}
