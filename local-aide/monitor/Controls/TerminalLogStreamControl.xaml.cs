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
    private string _activeFilter = "ALL";
    private bool _paused;
    private IReadOnlyList<TerminalLogDto> _latest = Array.Empty<TerminalLogDto>();

    private sealed record LogRowVm(string Hhmmss, string TierBadge, Brush TierBrush, string Actor, string Action, string Summary, string RawLine);

    public TerminalLogStreamControl()
    {
        InitializeComponent();
        UpdateFilterButtonHighlight();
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

        HeaderLabel.Text = $"session log ({filtered.Count} / {_latest.Count} events){(_paused ? " [PAUSED]" : "")}";

        var vms = filtered.Take(80).Select(l =>
        {
            string brushKey = l.Severity switch
            {
                "danger" => "SignalDanger",
                "warning" => "SignalWarning",
                "accent" => l.Tier == "CLOUD" ? "SignalCloud" : "SignalLocal",
                _ => "TextSecondary"
            };
            var brush = TryFindResource(brushKey) as Brush ?? Brushes.LightGray;
            string sum = string.IsNullOrWhiteSpace(l.Target)
                ? l.Detail
                : (string.IsNullOrWhiteSpace(l.Detail) ? $"-> {l.Target}" : $"-> {l.Target}  {l.Detail}");
            string localTime = FormatLocalTimestamp(l);
            return new LogRowVm(
                localTime,
                $"[{l.Tier}]",
                brush,
                l.Actor,
                l.Action,
                sum,
                $"{localTime} [{l.Tier}] {l.Actor} {l.Action} {sum}");
        }).ToList();

        LogListBox.ItemsSource = vms;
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
            return (string.Equals(l.Tier, "LOCKOUT", StringComparison.OrdinalIgnoreCase)
                    || string.Equals(l.Tier, "FALLBACK", StringComparison.OrdinalIgnoreCase))
                && string.Equals(l.Actor, "local-aide", StringComparison.OrdinalIgnoreCase);
        }
        return false;
    }

    private void Filter_Click(object sender, RoutedEventArgs e)
    {
        if (sender is Button b && b.Tag is string tag)
        {
            _activeFilter = tag;
            UpdateFilterButtonHighlight();
            ApplyFilteredItems();
        }
    }

    private void Pause_Click(object sender, RoutedEventArgs e)
    {
        _paused = !_paused;
        PauseBtn.Content = _paused ? "RESUME" : "PAUSE";
        if (!_paused) ApplyFilteredItems();
        else HeaderLabel.Text = "session log [PAUSED]";
    }

    private void LogListBox_DoubleClick(object sender, MouseButtonEventArgs e)
    {
        if (LogListBox.SelectedItem is LogRowVm vm)
        {
            try { Clipboard.SetText(vm.RawLine); } catch { }
        }
    }

    private void UpdateFilterButtonHighlight()
    {
        var btns = new[] { FilterAllBtn, FilterHookBtn, FilterLocalBtn, FilterZeroBtn, FilterCloudBtn };
        foreach (var btn in btns)
        {
            bool active = string.Equals(btn.Tag as string, _activeFilter, StringComparison.OrdinalIgnoreCase);
            btn.SetResourceReference(Button.BackgroundProperty, active ? "TerminalInvertBg" : "SurfaceControl");
            btn.SetResourceReference(Button.ForegroundProperty, active ? "TerminalInvertFg" : "TextPrimary");
        }
    }
}
