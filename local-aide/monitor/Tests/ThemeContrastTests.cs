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
    private static readonly string[] OpaqueSurfaceKeys =
    {
        "SurfaceCardOpaqueColor",
        "SurfaceWindowOpaqueColor",
        "SurfaceSidebarOpaqueColor",
        "SurfaceCardElevatedOpaqueColor"
    };

    private static readonly string[] ForegroundTokens =
    {
        "TextPrimary", "TextSecondary", "TextTertiary", "AccentPrimary",
        "SignalLocal", "SignalCloud", "SignalGemini", "SignalGrok",
        "SignalCursor", "SignalGitHub", "SignalWarning", "SignalDanger",
        "FitHealthy", "FitOverfit", "FitUnderfit", "FitPlateau", "FitWarming"
    };

    [Theory]
    [InlineData("Colors.Light.xaml", "#FFFFFF", "#B4B4BE", "#000000")]
    [InlineData("Colors.Dark.xaml", "#08080A", "#52525C", "#FFFFFF")]
    public void AllForegroundAndSignalColors_PassWcagAA_AcrossGlassAndOpaqueSurfaces(
        string filename,
        string typicalBackdrop,
        string worstMicaBackdrop,
        string extremeBackdrop)
    {
        string themePath = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "Themes", filename));
        Assert.True(File.Exists(themePath), $"Missing theme dictionary at {themePath}");

        var (rawColors, brushes) = ParseThemeColors(themePath);

        foreach (string fg in ForegroundTokens)
        {
            Assert.True(brushes.TryGetValue(fg, out string? fgHex), $"Missing {fg} in {filename}");
            foreach (string bg in Surfaces)
            {
                Assert.True(brushes.TryGetValue(bg, out string? bgHex), $"Missing {bg} in {filename}");
                double worstCr = ContrastAudit.WorstCaseContrastRatio(fgHex!, bgHex!, typicalBackdrop, worstMicaBackdrop, extremeBackdrop);
                Assert.True(worstCr >= 4.5, $"{filename} (Glass): {fg} ({fgHex}) vs {bg} ({bgHex}) worst-case CR={worstCr:F2} < 4.50");
            }

            foreach (string opaqueBgKey in OpaqueSurfaceKeys)
            {
                Assert.True(rawColors.TryGetValue(opaqueBgKey, out string? opaqueBgHex), $"Missing {opaqueBgKey} in {filename}");
                double opaqueCr = ContrastAudit.ContrastRatio(fgHex!, opaqueBgHex!);
                Assert.True(opaqueCr >= 4.5, $"{filename} (Reduce Transparency): {fg} ({fgHex}) vs {opaqueBgKey} ({opaqueBgHex}) CR={opaqueCr:F2} < 4.50");
            }
        }

        double ctaCr = ContrastAudit.ContrastRatio(brushes["OnAccentText"], brushes["AccentButtonBg"]);
        Assert.True(ctaCr >= 4.5, $"{filename}: OnAccentText vs AccentButtonBg CR={ctaCr:F2} < 4.50");

        double invCr = ContrastAudit.ContrastRatio(brushes["TerminalInvertFg"], brushes["TerminalInvertBg"]);
        Assert.True(invCr >= 4.5, $"{filename}: TerminalInvertFg vs TerminalInvertBg CR={invCr:F2} < 4.50");

        double warnGlassCr = ContrastAudit.WorstCaseContrastRatio(
            brushes["SignalWarning"], brushes["TintWarningBg"], typicalBackdrop, worstMicaBackdrop);
        Assert.True(warnGlassCr >= 4.5, $"{filename} (Glass): SignalWarning vs TintWarningBg CR={warnGlassCr:F2} < 4.50");

        double warnOpaqueCr = ContrastAudit.ContrastRatio(
            brushes["SignalWarning"], rawColors["TintWarningBgOpaqueColor"]);
        Assert.True(warnOpaqueCr >= 4.5, $"{filename} (Opaque): SignalWarning vs TintWarningBgOpaqueColor CR={warnOpaqueCr:F2} < 4.50");
    }

    private static (Dictionary<string, string> RawColors, Dictionary<string, string> Brushes) ParseThemeColors(string xamlPath)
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
        return (rawColors, brushes);
    }
}
