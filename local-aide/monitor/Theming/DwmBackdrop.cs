using System;
using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Interop;
using System.Windows.Media;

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
    private const int DWMWCP_ROUND = 2;
    private const int DWMWA_COLOR_NONE = unchecked((int)0xFFFFFFFE);

    [StructLayout(LayoutKind.Sequential)]
    private struct MARGINS
    {
        public int cxLeftWidth;
        public int cxRightWidth;
        public int cyTopHeight;
        public int cyBottomHeight;
    }

    [DllImport("dwmapi.dll")]
    private static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int attrValue, int attrSize);

    [DllImport("dwmapi.dll")]
    private static extern int DwmExtendFrameIntoClientArea(IntPtr hwnd, ref MARGINS pMarInset);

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

            int cornerVal = DWMWCP_ROUND;
            _ = DwmSetWindowAttribute(helper.Handle, DWMWA_WINDOW_CORNER_PREFERENCE, ref cornerVal, sizeof(int));

            bool useSystemBackdrop = transparencyEnabled
                && kind != BackdropKind.None
                && IsWindows11BackdropSupported()
                && !window.AllowsTransparency;

            int borderColor = isDark ? ToColorRef(0x38, 0x38, 0x40) : ToColorRef(0xC8, 0xC8, 0xD0);
            _ = DwmSetWindowAttribute(helper.Handle, DWMWA_BORDER_COLOR, ref borderColor, sizeof(int));

            if (useSystemBackdrop)
            {
                int captionColor = DWMWA_COLOR_NONE;
                _ = DwmSetWindowAttribute(helper.Handle, DWMWA_CAPTION_COLOR, ref captionColor, sizeof(int));

                var margins = new MARGINS { cxLeftWidth = -1, cxRightWidth = -1, cyTopHeight = -1, cyBottomHeight = -1 };
                _ = DwmExtendFrameIntoClientArea(helper.Handle, ref margins);

                var src = HwndSource.FromHwnd(helper.Handle);
                if (src?.CompositionTarget != null)
                    src.CompositionTarget.BackgroundColor = Colors.Transparent;

                int backdropVal = (int)kind;
                _ = DwmSetWindowAttribute(helper.Handle, DWMWA_SYSTEMBACKDROP_TYPE, ref backdropVal, sizeof(int));
            }
            else
            {
                if (!window.AllowsTransparency)
                {
                    int captionColor = isDark ? ToColorRef(0x11, 0x11, 0x14) : ToColorRef(0xF2, 0xF2, 0xF5);
                    _ = DwmSetWindowAttribute(helper.Handle, DWMWA_CAPTION_COLOR, ref captionColor, sizeof(int));

                    var margins = new MARGINS { cxLeftWidth = 0, cxRightWidth = 0, cyTopHeight = 0, cyBottomHeight = 0 };
                    _ = DwmExtendFrameIntoClientArea(helper.Handle, ref margins);

                    var src = HwndSource.FromHwnd(helper.Handle);
                    if (src?.CompositionTarget != null)
                    {
                        src.CompositionTarget.BackgroundColor = isDark
                            ? Color.FromRgb(0x11, 0x11, 0x14)
                            : Color.FromRgb(0xF2, 0xF2, 0xF5);
                    }
                }

                if (IsWindows11BackdropSupported())
                {
                    int backdropVal = (int)BackdropKind.None;
                    _ = DwmSetWindowAttribute(helper.Handle, DWMWA_SYSTEMBACKDROP_TYPE, ref backdropVal, sizeof(int));
                }
            }
        }
        catch
        {
        }
    }
}
