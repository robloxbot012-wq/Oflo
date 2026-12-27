using System;
using System.IO;
using System.Reflection;
using System.Windows;
using System.Windows.Media;

namespace LocalAideMonitor.Theming;

/// <summary>
/// Extracts embedded Apple SF Pro OTF fonts to %LOCALAPPDATA%\Oflo\Fonts once and exposes
/// local file:/// FontFamily instances so WPF/DirectWrite uses OS memory-mapped files
/// (IDWriteLocalFontFileLoader) instead of pack:// PackWebResponse streams, which leak
/// O(N^2) CPU and gigabytes of RAM in PackagePart.CleanUpRequestedStreamsList on .NET 6.
/// </summary>
public static class FontBootstrap
{
    private const string ResourceMarker = ".Assets.Fonts.";
    private static readonly object Sync = new();
    private static string? _extractedDir;
    private static FontFamily? _uiFont;
    private static FontFamily? _displayFont;

    public static string DefaultFontDirectory =>
        Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Oflo", "Fonts");

    public static string EnsureExtracted(string? targetDir = null)
    {
        lock (Sync)
        {
            string dir = string.IsNullOrWhiteSpace(targetDir) ? DefaultFontDirectory : targetDir;
            if (targetDir == null && _extractedDir != null && Directory.Exists(_extractedDir))
                return _extractedDir;

            Directory.CreateDirectory(dir);
            var asm = typeof(FontBootstrap).Assembly;
            foreach (string resName in asm.GetManifestResourceNames())
            {
                if (!resName.EndsWith(".otf", StringComparison.OrdinalIgnoreCase)) continue;
                int idx = resName.IndexOf(ResourceMarker, StringComparison.OrdinalIgnoreCase);
                string fileName = idx >= 0 ? resName[(idx + ResourceMarker.Length)..] : resName;
                if (string.IsNullOrWhiteSpace(fileName)) continue;

                using var stream = asm.GetManifestResourceStream(resName);
                if (stream == null) continue;

                string dest = Path.Combine(dir, fileName);
                try
                {
                    if (File.Exists(dest) && new FileInfo(dest).Length == stream.Length)
                        continue;

                    string tmp = dest + "." + Guid.NewGuid().ToString("N")[..8] + ".tmp";
                    using (var fs = new FileStream(tmp, FileMode.Create, FileAccess.Write, FileShare.None))
                        stream.CopyTo(fs);
                    try { File.Move(tmp, dest, overwrite: true); }
                    catch (IOException) { try { File.Delete(tmp); } catch { } }
                }
                catch { }
            }

            if (targetDir == null) _extractedDir = dir;
            return dir;
        }
    }

    public static FontFamily CreateUiFontFamily(string? targetDir = null)
    {
        if (targetDir == null && _uiFont != null) return _uiFont;
        string baseUri = ToDirectoryFileUri(EnsureExtracted(targetDir));
        var family = new FontFamily($"{baseUri}#SF Pro Text, Segoe UI, Arial");
        if (targetDir == null) _uiFont = family;
        return family;
    }

    public static FontFamily CreateDisplayFontFamily(string? targetDir = null)
    {
        if (targetDir == null && _displayFont != null) return _displayFont;
        string baseUri = ToDirectoryFileUri(EnsureExtracted(targetDir));
        var family = new FontFamily($"{baseUri}#SF Pro Display, {baseUri}#SF Pro Text, Segoe UI, Arial");
        if (targetDir == null) _displayFont = family;
        return family;
    }

    public static void InstallAndApply(Application app)
    {
        if (app == null) return;
        try
        {
            var ui = CreateUiFontFamily();
            var display = CreateDisplayFontFamily();
            app.Resources["UiFontFamily"] = ui;
            app.Resources["DisplayFontFamily"] = display;
            foreach (var dict in app.Resources.MergedDictionaries)
            {
                if (dict.Contains("UiFontFamily")) dict["UiFontFamily"] = ui;
                if (dict.Contains("DisplayFontFamily")) dict["DisplayFontFamily"] = display;
            }
        }
        catch { }
    }

    private static string ToDirectoryFileUri(string dir)
    {
        string full = Path.GetFullPath(dir);
        if (!full.EndsWith(Path.DirectorySeparatorChar))
            full += Path.DirectorySeparatorChar;
        return new Uri(full, UriKind.Absolute).AbsoluteUri;
    }
}
