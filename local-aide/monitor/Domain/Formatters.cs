using System;
using System.Globalization;

namespace LocalAideMonitor.Domain;

public static class Formatters
{
    public static string FormatCount(long n)
    {
        if (n >= 1_000_000_000) return (n / 1_000_000_000.0).ToString("0.00", CultureInfo.InvariantCulture) + "B";
        if (n >= 1_000_000) return (n / 1_000_000.0).ToString("0.00", CultureInfo.InvariantCulture) + "M";
        if (n >= 10_000) return (n / 1_000.0).ToString("0.0", CultureInfo.InvariantCulture) + "k";
        if (n >= 1_000) return (n / 1_000.0).ToString("0.00", CultureInfo.InvariantCulture) + "k";
        return n.ToString("N0", CultureInfo.InvariantCulture);
    }

    public static string FormatCost(decimal usd, bool isEstimated = false)
    {
        string prefix = isEstimated ? "~$" : "$";
        if (usd >= 100m) return prefix + usd.ToString("0.0", CultureInfo.InvariantCulture);
        if (usd >= 1m) return prefix + usd.ToString("0.00", CultureInfo.InvariantCulture);
        if (usd >= 0.01m) return prefix + usd.ToString("0.00", CultureInfo.InvariantCulture);
        if (usd > 0m) return prefix + usd.ToString("0.000", CultureInfo.InvariantCulture);
        return "$0.00";
    }

    public static string FormatDuration(int? seconds)
    {
        if (seconds is null or < 0) return "--";
        int s = seconds.Value;
        int h = s / 3600;
        int m = (s % 3600) / 60;
        int sec = s % 60;
        if (h > 0) return $"{h}h {m}m";
        if (m > 0) return $"{m}m {sec}s";
        return $"{sec}s";
    }

    public static string FormatTimeAgo(DateTimeOffset utcTime, DateTimeOffset nowUtc)
    {
        if (utcTime == DateTimeOffset.MinValue) return "never";
        var diff = nowUtc - utcTime;
        if (diff.TotalSeconds < 10) return "just now";
        if (diff.TotalSeconds < 60) return $"{(int)diff.TotalSeconds}s ago";
        if (diff.TotalMinutes < 60) return $"{(int)diff.TotalMinutes}m ago";
        if (diff.TotalHours < 24) return $"{(int)diff.TotalHours}h ago";
        return $"{(int)diff.TotalDays}d ago";
    }

    public static string FormatTimeAgo(string ts, DateTimeOffset nowUtc)
    {
        if (!DateTimeOffset.TryParse(ts, CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal, out var parsed))
            return ts;
        return FormatTimeAgo(parsed, nowUtc);
    }
}
