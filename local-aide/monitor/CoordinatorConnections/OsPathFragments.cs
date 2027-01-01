using System;
using System.IO;

namespace LocalAideMonitor.Services;

/// <summary>
/// Matches Windows-style <c>\fragment</c> path guards against OS-normalized paths so
/// coordinator auto-graphify and transcript workspace filters work on macOS/Linux.
/// </summary>
public static class OsPathFragments
{
    public static string ToOsSeparator(string windowsStyleFragment)
    {
        if (string.IsNullOrEmpty(windowsStyleFragment)) return "";
        return windowsStyleFragment
            .Replace('\\', Path.DirectorySeparatorChar)
            .Replace('/', Path.DirectorySeparatorChar);
    }

    public static bool ContainsWindowsStyleFragment(string? normalizedPath, string? windowsStyleFragment)
    {
        if (string.IsNullOrEmpty(normalizedPath) || string.IsNullOrEmpty(windowsStyleFragment))
            return false;
        string haystack = normalizedPath.Replace('\\', '/').ToLowerInvariant();
        string needle = windowsStyleFragment.Replace('\\', '/').ToLowerInvariant();
        return haystack.Contains(needle, StringComparison.Ordinal);
    }
}
