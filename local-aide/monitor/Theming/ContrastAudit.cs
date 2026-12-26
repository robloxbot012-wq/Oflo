using System;
using System.Globalization;

namespace LocalAideMonitor.Theming;

public static class ContrastAudit
{
    public static (byte A, byte R, byte G, byte B) ParseArgb(string hex)
    {
        string clean = hex.Trim().TrimStart('#');
        if (clean.Length == 6)
        {
            byte r = byte.Parse(clean[..2], NumberStyles.HexNumber, CultureInfo.InvariantCulture);
            byte g = byte.Parse(clean[2..4], NumberStyles.HexNumber, CultureInfo.InvariantCulture);
            byte b = byte.Parse(clean[4..6], NumberStyles.HexNumber, CultureInfo.InvariantCulture);
            return (255, r, g, b);
        }
        if (clean.Length == 8)
        {
            byte a = byte.Parse(clean[..2], NumberStyles.HexNumber, CultureInfo.InvariantCulture);
            byte r = byte.Parse(clean[2..4], NumberStyles.HexNumber, CultureInfo.InvariantCulture);
            byte g = byte.Parse(clean[4..6], NumberStyles.HexNumber, CultureInfo.InvariantCulture);
            byte b = byte.Parse(clean[6..8], NumberStyles.HexNumber, CultureInfo.InvariantCulture);
            return (a, r, g, b);
        }
        throw new FormatException($"Expected 6 or 8 hex digits, got '{hex}'.");
    }

    public static (byte R, byte G, byte B) ParseHex(string hex)
    {
        var (_, r, g, b) = ParseArgb(hex);
        return (r, g, b);
    }

    public static string CompositeOver(string argbForegroundHex, string opaqueBackdropHex)
    {
        var (a, fr, fg, fb) = ParseArgb(argbForegroundHex);
        if (a == 255)
            return $"#{fr:X2}{fg:X2}{fb:X2}";
        var (_, br, bg, bb) = ParseArgb(opaqueBackdropHex);
        double alpha = a / 255.0;
        byte r = (byte)Math.Clamp((int)Math.Round(alpha * fr + (1.0 - alpha) * br), 0, 255);
        byte g = (byte)Math.Clamp((int)Math.Round(alpha * fg + (1.0 - alpha) * bg), 0, 255);
        byte b = (byte)Math.Clamp((int)Math.Round(alpha * fb + (1.0 - alpha) * bb), 0, 255);
        return $"#{r:X2}{g:X2}{b:X2}";
    }

    public static double RelativeLuminance(string hex)
    {
        var (r, g, b) = ParseHex(hex);
        static double Linearize(byte c)
        {
            double s = c / 255.0;
            return s <= 0.04045 ? s / 12.92 : Math.Pow((s + 0.055) / 1.055, 2.4);
        }
        return 0.2126 * Linearize(r) + 0.7152 * Linearize(g) + 0.0722 * Linearize(b);
    }

    public static double ContrastRatio(string foregroundHex, string backgroundHex)
    {
        double l1 = RelativeLuminance(foregroundHex);
        double l2 = RelativeLuminance(backgroundHex);
        double lighter = Math.Max(l1, l2);
        double darker = Math.Min(l1, l2);
        return (lighter + 0.05) / (darker + 0.05);
    }

    public static double WorstCaseContrastRatio(string foregroundHex, string surfaceArgbHex, params string[] backdrops)
    {
        if (backdrops == null || backdrops.Length == 0)
            return ContrastRatio(foregroundHex, surfaceArgbHex);

        double minCr = double.MaxValue;
        foreach (string backdrop in backdrops)
        {
            string composited = CompositeOver(surfaceArgbHex, backdrop);
            double cr = ContrastRatio(foregroundHex, composited);
            if (cr < minCr) minCr = cr;
        }
        return minCr;
    }
}
