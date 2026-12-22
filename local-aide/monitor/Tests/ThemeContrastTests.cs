using System;
using System.Collections.Generic;
using System.IO;
using System.Xml.Linq;
using LocalAideMonitor.Theming;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class ThemeContrastTests
{
    private static readonly string[] Surfaces = { "SurfaceCard", "SurfaceWindow", "SurfaceSidebar", "SurfaceCardElevated" };

    private static readonly string[] ForegroundTokens =
    {
        "TextPrimary", "TextSecondary", "TextTertiary", "AccentPrimary",
        "SignalLocal", "SignalCloud", "SignalGemini", "SignalGrok",
        "SignalCursor", "SignalGitHub", "SignalWarning", "SignalDanger",
        "FitHealthy", "FitOverfit", "FitUnderfit", "FitPlateau", "FitWarming"
    };

    [Theory]
    [InlineData("Colors.Light.xaml")]
    [InlineData("Colors.Dark.xaml")]
    public void AllForegroundAndSignalColors_PassWcagAA_AcrossAllSurfaces(string filename)
    {
        string themePath = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "Themes", filename));
        Assert.True(File.Exists(themePath), $"Missing theme dictionary at {themePath}");

        var colors = ParseSolidBrushHexes(themePath);

        foreach (string fg in ForegroundTokens)
        {
            Assert.True(colors.TryGetValue(fg, out string? fgHex), $"Missing {fg} in {filename}");
            foreach (string bg in Surfaces)
            {
                Assert.True(colors.TryGetValue(bg, out string? bgHex), $"Missing {bg} in {filename}");
                double cr = ContrastAudit.ContrastRatio(fgHex!, bgHex!);
                Assert.True(cr >= 4.5, $"{filename}: {fg} ({fgHex}) vs {bg} ({bgHex}) CR={cr:F2} < 4.50");
            }
        }

        double ctaCr = ContrastAudit.ContrastRatio(colors["OnAccentText"], colors["AccentButtonBg"]);
        Assert.True(ctaCr >= 4.5, $"{filename}: OnAccentText vs AccentButtonBg CR={ctaCr:F2} < 4.50");

        double invCr = ContrastAudit.ContrastRatio(colors["TerminalInvertFg"], colors["TerminalInvertBg"]);
        Assert.True(invCr >= 4.5, $"{filename}: TerminalInvertFg vs TerminalInvertBg CR={invCr:F2} < 4.50");
    }

    private static Dictionary<string, string> ParseSolidBrushHexes(string xamlPath)
    {
        var doc = XDocument.Load(xamlPath);
        XNamespace wpfx = "http://schemas.microsoft.com/winfx/2006/xaml";
        XNamespace wpfn = "http://schemas.microsoft.com/winfx/2006/xaml/presentation";

        var rawColors = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var el in doc.Descendants(wpfn + "Color"))
        {
            string? key = el.Attribute(wpfx + "Key")?.Value;
            if (!string.IsNullOrEmpty(key))
                rawColors[key] = el.Value.Trim();
        }

        var brushes = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var el in doc.Descendants(wpfn + "SolidColorBrush"))
        {
            string? key = el.Attribute(wpfx + "Key")?.Value;
            string? col = el.Attribute("Color")?.Value;
            if (string.IsNullOrEmpty(key) || string.IsNullOrEmpty(col)) continue;

            if (col.StartsWith("{StaticResource ", StringComparison.Ordinal))
            {
                string refKey = col["{StaticResource ".Length..].TrimEnd('}');
                if (rawColors.TryGetValue(refKey, out string? resolved))
                    col = resolved;
            }
            if (col.StartsWith("#", StringComparison.Ordinal))
                brushes[key] = col;
        }
        return brushes;
    }
}
