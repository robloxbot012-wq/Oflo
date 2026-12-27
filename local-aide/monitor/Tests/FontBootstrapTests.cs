using System;
using System.IO;
using System.Linq;
using System.Windows;
using System.Windows.Media;
using LocalAideMonitor.Theming;
using Xunit;

namespace Oflo.Tests;

public sealed class FontBootstrapTests
{
    [Fact]
    public void TypographyXaml_NeverUsesPackUriFontResources()
    {
        string dir = AppContext.BaseDirectory;
        string? repoRoot = null;
        for (int i = 0; i < 8 && !string.IsNullOrEmpty(dir); i++)
        {
            if (File.Exists(Path.Combine(dir, "local-aide", "monitor", "Themes", "Typography.xaml")))
            {
                repoRoot = dir;
                break;
            }
            dir = Directory.GetParent(dir)?.FullName ?? "";
        }
        Assert.NotNull(repoRoot);

        string typo = File.ReadAllText(Path.Combine(repoRoot!, "local-aide", "monitor", "Themes", "Typography.xaml"));
        Assert.DoesNotContain("pack://application:,,,", typo, StringComparison.OrdinalIgnoreCase);

        string csproj = File.ReadAllText(Path.Combine(repoRoot!, "local-aide", "monitor", "Oflo.csproj"));
        Assert.Contains("<EmbeddedResource Include=\"Assets\\Fonts\\*.otf\"", csproj);
        Assert.DoesNotContain("<Resource Include=\"Assets\\Fonts\\*.otf\"", csproj);
    }

    [Fact]
    public void FontBootstrap_ExtractsSfProOtfFilesAndResolvesLocalFileGlyphTypefaces()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "oflo-font-test-" + Guid.NewGuid().ToString("N")[..8]);
        try
        {
            string extracted = FontBootstrap.EnsureExtracted(tmpDir);
            var otfs = Directory.GetFiles(extracted, "*.otf");
            Assert.True(otfs.Length >= 7, $"Expected 7 SF Pro OTF files, found {otfs.Length}");

            var uiFont = FontBootstrap.CreateUiFontFamily(tmpDir);
            var displayFont = FontBootstrap.CreateDisplayFontFamily(tmpDir);

            Assert.DoesNotContain("pack://", uiFont.Source, StringComparison.OrdinalIgnoreCase);
            Assert.DoesNotContain("pack://", displayFont.Source, StringComparison.OrdinalIgnoreCase);

            var uiTypeface = new Typeface(uiFont, FontStyles.Normal, FontWeights.Normal, FontStretches.Normal);
            Assert.True(uiTypeface.TryGetGlyphTypeface(out var uiGlyph));
            Assert.True(uiGlyph.FontUri.IsFile, $"Expected local file:// FontUri, got {uiGlyph.FontUri}");
            Assert.Contains(uiGlyph.FamilyNames.Values, v => v.Contains("SF Pro Text", StringComparison.OrdinalIgnoreCase));

            var dispTypeface = new Typeface(displayFont, FontStyles.Normal, FontWeights.SemiBold, FontStretches.Normal);
            Assert.True(dispTypeface.TryGetGlyphTypeface(out var dispGlyph));
            Assert.True(dispGlyph.FontUri.IsFile, $"Expected local file:// FontUri, got {dispGlyph.FontUri}");
            Assert.Contains(dispGlyph.FamilyNames.Values, v => v.Contains("SF Pro Display", StringComparison.OrdinalIgnoreCase));
        }
        finally
        {
            try { Directory.Delete(tmpDir, recursive: true); } catch { }
        }
    }
}
