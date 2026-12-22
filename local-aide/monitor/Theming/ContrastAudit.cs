using System;
using System.Globalization;

namespace LocalAideMonitor.Theming;

public static class ContrastAudit
{
    public static (byte R, byte G, byte B) ParseHex(string hex)
    {
        string clean = hex.Trim().TrimStart('#');
        if (clean.Length == 8)
            clean = clean[2..];
        if (clean.Length != 6)
            throw new FormatException($"Expected 6 or 8 hex digits, got '{hex}'.");

        byte r = byte.Parse(clean[..2], NumberStyles.HexNumber, CultureInfo.InvariantCulture);
        byte g = byte.Parse(clean[2..4], NumberStyles.HexNumber, CultureInfo.InvariantCulture);
        byte b = byte.Parse(clean[4..6], NumberStyles.HexNumber, CultureInfo.InvariantCulture);
        return (r, g, b);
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
}
