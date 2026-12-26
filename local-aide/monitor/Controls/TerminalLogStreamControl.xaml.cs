using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Controls;

public partial class TerminalLogStreamControl : UserControl
{
    private static readonly string[] FilterTags = { "ALL", "LOCAL", "CLOUD", "HOOK", "0-LLM" };

    private string _activeFilter = "ALL";
    private bool _paused;
    private IReadOnlyList<TerminalLogDto> _latest = Array.Empty<TerminalLogDto>();

    private sealed record ActivityRowVm(
        string Hhmmss,
        Brush DotBrush,
        Brush BadgeBgBrush,
        Geometry? IconData,
        string Category,
        string Title,
        string Summary,
        string RawLine);

    public TerminalLogStreamControl()
    {
        InitializeComponent();
        ActivityFilterSegmented.SetItems("All", "Local", "Cloud", "Hooks", "0-LLM");
        ActivityFilterSegmented.SelectIndex(0, raiseEvent: false);
        ActivityFilterSegmented.SelectionChanged += idx =>
        {
            if (idx >= 0 && idx < FilterTags.Length)
            {
                _activeFilter = FilterTags[idx];
                ApplyFilteredItems();
            }
        };
    }

    public void Render(IReadOnlyList<TerminalLogDto> logs)
    {
        _latest = logs ?? Array.Empty<TerminalLogDto>();
        if (_paused) return;
        ApplyFilteredItems();
    }

    private void ApplyFilteredItems()
    {
        var filtered = _activeFilter == "ALL"
            ? _latest
            : _latest.Where(l => MatchesFilter(l, _activeFilter)).ToList();

        if (_paused)
        {
            HeaderLabel.Text = "Paused";
        }
        else if (_activeFilter == "ALL")
        {
            HeaderLabel.Text = filtered.Count == 1 ? "1 Event" : $"{filtered.Count} Events";
        }
        else
        {
            HeaderLabel.Text = $"{filtered.Count} of {_latest.Count}";
        }

        var vms = filtered.Take(80).Select(l =>
        {
            string tier = (l.Tier ?? "").Trim().ToUpperInvariant();
            string dotKey = l.Severity switch
            {
                "danger" => "SignalDanger",
                "warning" => "SignalWarning",
                _ => tier switch
                {
                    "LOCAL" or "ROUTER" => "SignalLocal",
                    "CLOUD" => "SignalCloud",
                    "HOOK" => "SignalWarning",
                    _ => "TextSecondary"
                }
            };
            string bgKey = l.Severity switch
            {
                "danger" => "TintDangerBg",
                "warning" => "TintWarningBg",
                _ => tier switch
                {
                    "LOCAL" or "ROUTER" => "TintLocalBg",
                    "CLOUD" => "TintBlueBg",
                    "HOOK" => "TintWarningBg",
                    _ => "SurfaceControl"
                }
            };
            string iconKey = tier switch
            {
                "CLOUD" => "IconNavCloud",
                "HOOK" => "IconShield",
                "0-LLM" => "IconBolt",
                _ => "IconNavLocal"
            };
            string category = tier switch
            {
                "LOCAL" => "Local",
                "ROUTER" => "Router",
                "CLOUD" => "Cloud",
                "HOOK" => "Guard",
                "0-LLM" => "0-LLM",
                _ => "System"
            };

            var dotBrush = TryFindResource(dotKey) as Brush ?? Brushes.Gray;
            var badgeBg = TryFindResource(bgKey) as Brush ?? Brushes.Transparent;
            var iconData = TryFindResource(iconKey) as Geometry;

            string actor = FormatActorLabel(l.Actor);
            string action = FormatActionLabel(l.Action);
            string title = string.IsNullOrWhiteSpace(action)
                ? actor
                : (string.IsNullOrWhiteSpace(actor) ? action : $"{actor} · {action}");

            string target = (l.Target ?? "").Trim().TrimStart('-', '>').Trim();
            string detail = (l.Detail ?? "").Trim();
            string summary = string.IsNullOrWhiteSpace(target)
                ? detail
                : (string.IsNullOrWhiteSpace(detail) ? target : $"{target} · {detail}");

            string localTime = FormatLocalTimestamp(l);
            return new ActivityRowVm(
                localTime,
                dotBrush,
                badgeBg,
                iconData,
                category,
                title,
                summary,
                $"{localTime} {title} {summary}");
        }).ToList();

        LogListBox.ItemsSource = vms;
        EmptyStateText.Visibility = vms.Count == 0 ? Visibility.Visible : Visibility.Collapsed;
    }

    private static string FormatActorLabel(string? rawActor)
    {
        string a = (rawActor ?? "").Trim();
        if (string.Equals(a, "jstack-router", StringComparison.OrdinalIgnoreCase))
            return "Router";
        return a;
    }

    private static string FormatActionLabel(string? rawAction)
    {
        string a = (rawAction ?? "").Trim().Replace('_', ' ');
        if (string.IsNullOrEmpty(a)) return "";
        return string.Join(" ", a.Split(' ', StringSplitOptions.RemoveEmptyEntries)
            .Select(w => w.Length == 1 ? w.ToUpperInvariant() : char.ToUpperInvariant(w[0]) + w[1..].ToLowerInvariant()));
    }

    private static string FormatLocalTimestamp(TerminalLogDto l)
    {
        if (!string.IsNullOrWhiteSpace(l.TsUtc) &&
            DateTimeOffset.TryParse(
                l.TsUtc,
                CultureInfo.InvariantCulture,
                DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal,
                out var parsed))
        {
            return parsed.ToLocalTime().ToString("HH:mm:ss", CultureInfo.InvariantCulture);
        }
        return string.IsNullOrWhiteSpace(l.Hhmmss) ? "--:--:--" : l.Hhmmss;
    }

    private static bool MatchesFilter(TerminalLogDto l, string filter)
    {
        if (string.Equals(l.Tier, filter, StringComparison.OrdinalIgnoreCase))
            return true;
        if (string.Equals(filter, "LOCAL", StringComparison.OrdinalIgnoreCase))
        {
            return string.Equals(l.Tier, "ROUTER", StringComparison.OrdinalIgnoreCase)
                || ((string.Equals(l.Tier, "LOCKOUT", StringComparison.OrdinalIgnoreCase)
                     || string.Equals(l.Tier, "FALLBACK", StringComparison.OrdinalIgnoreCase))
                    && string.Equals(l.Actor, "local-aide", StringComparison.OrdinalIgnoreCase));
        }
        return false;
    }

    private void Pause_Click(object sender, RoutedEventArgs e)
    {
        _paused = !_paused;
        PauseBtn.Content = _paused ? "Resume" : "Pause";
        ApplyFilteredItems();
    }

    private void LogListBox_DoubleClick(object sender, MouseButtonEventArgs e)
    {
        if (LogListBox.SelectedItem is ActivityRowVm vm)
        {
            try { Clipboard.SetText(vm.RawLine); } catch { }
        }
    }
}
