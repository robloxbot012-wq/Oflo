using System;
using System.Collections.Generic;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Shapes;
using LocalAideMonitor.Models;
using LocalAideMonitor.Theming;

namespace LocalAideMonitor.Controls;

public partial class GitHubContributionCalendar : UserControl
{
    private const double PadLeft = 30.0;
    private const double PadTop = 18.0;

    private IReadOnlyList<GitHubCalendarDay> _days = Array.Empty<GitHubCalendarDay>();
    private string _defaultHover = "Hover any square for daily count";
    private readonly List<(Rect Bounds, GitHubCalendarDay Day)> _hitCells = new();

    public GitHubContributionCalendar()
    {
        InitializeComponent();
        Loaded += (_, _) =>
        {
            ThemeManager.Instance.ThemeChanged += OnThemeChanged;
            Redraw();
        };
        Unloaded += (_, _) => ThemeManager.Instance.ThemeChanged -= OnThemeChanged;
    }

    private void OnThemeChanged(AppAppearance _) => Redraw();

    public void Update(IReadOnlyList<GitHubCalendarDay> days, int totalYearContributions)
    {
        _days = days;
        int activeDays = days.Count(d => d.Count > 0);
        HeaderText.Text = $"{totalYearContributions:N0} CONTRIBUTIONS IN THE LAST YEAR";
        _defaultHover = $"{activeDays} active day{(activeDays == 1 ? "" : "s")} · hover any square";
        HoverText.Text = _defaultHover;
        Redraw();
    }

    private void CalendarCanvas_SizeChanged(object sender, SizeChangedEventArgs e) => Redraw();
    private void CalendarCanvas_MouseLeave(object sender, MouseEventArgs e) => HoverText.Text = _defaultHover;

    private void CalendarCanvas_MouseMove(object sender, MouseEventArgs e)
    {
        var pt = e.GetPosition(CalendarCanvas);
        foreach (var (bounds, day) in _hitCells)
        {
            if (bounds.Contains(pt))
            {
                string noun = day.Count == 1 ? "contribution" : "contributions";
                HoverText.Text = $"{day.Count:N0} {noun} on {day.Date:ddd, MMM dd, yyyy}";
                return;
            }
        }
        HoverText.Text = _defaultHover;
    }

    private void Redraw()
    {
        if (CalendarCanvas == null) return;
        RenderOptions.SetEdgeMode(CalendarCanvas, EdgeMode.Aliased);
        CalendarCanvas.Children.Clear();
        _hitCells.Clear();

        var palette = GetLevelBrushes();
        Legend0.Background = palette[0];
        Legend1.Background = palette[1];
        Legend2.Background = palette[2];
        Legend3.Background = palette[3];
        Legend4.Background = palette[4];

        double w = CalendarCanvas.ActualWidth;
        if (w < PadLeft + 100) return;

        // Build full 53-week (371-day) grid ending today so empty days still render cleanly
        var countMap = _days.ToDictionary(d => d.Date, d => d.Count);
        var today = _days.Count > 0 ? _days[^1].Date : DateOnly.FromDateTime(DateTime.Today);
        var start = today.AddDays(-364);
        // Align start back to Sunday so row 0 = Sun .. row 6 = Sat (matches GitHub exactly)
        int offsetToSun = (int)start.DayOfWeek;
        var gridStart = start.AddDays(-offsetToSun);
        int totalDays = today.DayNumber - gridStart.DayNumber + 1;
        int numWeeks = Math.Max(1, (totalDays + 6) / 7);

        double availW = w - PadLeft - 4;
        double step = Math.Clamp(availW / numWeeks, 7.0, 15.0);
        double gap = Math.Max(1.5, Math.Round(step * 0.22));
        double cell = Math.Max(4.5, step - gap);

        CalendarCanvas.Height = PadTop + 7 * step + 4;

        var labelBrush = TryFindResource("TextTertiary") as Brush ?? new SolidColorBrush(Color.FromRgb(142, 142, 152));

        // Weekday row labels (Mon, Wed, Fri)
        string[] dayLabels = { "", "Mon", "", "Wed", "", "Fri", "" };
        for (int row = 0; row < 7; row++)
        {
            if (string.IsNullOrEmpty(dayLabels[row])) continue;
            var tb = new TextBlock { Text = dayLabels[row], FontSize = 9.5, Foreground = labelBrush };
            Canvas.SetLeft(tb, 0);
            Canvas.SetTop(tb, PadTop + row * step + Math.Max(0, (cell - 12) / 2.0));
            CalendarCanvas.Children.Add(tb);
        }

        // Dynamic thresholds based on max daily count
        int maxCount = _days.Count > 0 ? Math.Max(1, _days.Max(d => d.Count)) : 1;
        int lastMonthShown = -1;
        double lastMonthLabelX = -100;

        for (int wk = 0; wk < numWeeks; wk++)
        {
            double x = PadLeft + wk * step;
            var wkStart = gridStart.AddDays(wk * 7);
            if (wkStart.Month != lastMonthShown && x - lastMonthLabelX >= 28)
            {
                lastMonthShown = wkStart.Month;
                lastMonthLabelX = x;
                var mLbl = new TextBlock { Text = wkStart.ToString("MMM"), FontSize = 9.5, Foreground = labelBrush };
                Canvas.SetLeft(mLbl, x);
                Canvas.SetTop(mLbl, 1);
                CalendarCanvas.Children.Add(mLbl);
            }

            for (int dow = 0; dow < 7; dow++)
            {
                var date = gridStart.AddDays(wk * 7 + dow);
                if (date > today) continue;

                countMap.TryGetValue(date, out int cnt);
                int level = ComputeLevel(cnt, maxCount);
                double y = PadTop + dow * step;

                double rx = Math.Round(x);
                double ry = Math.Round(y);
                double rCell = Math.Max(4.0, Math.Round(cell));
                var rect = new Rectangle
                {
                    Width = rCell,
                    Height = rCell,
                    RadiusX = 0,
                    RadiusY = 0,
                    Fill = palette[level]
                };
                Canvas.SetLeft(rect, rx);
                Canvas.SetTop(rect, ry);
                CalendarCanvas.Children.Add(rect);
                _hitCells.Add((new Rect(x, y, step, step), new GitHubCalendarDay(date, cnt)));
            }
        }
    }

    private static int ComputeLevel(int count, int maxCount)
    {
        if (count <= 0) return 0;
        if (maxCount <= 4) return Math.Min(4, count);
        double ratio = count / (double)maxCount;
        if (ratio <= 0.25) return 1;
        if (ratio <= 0.50) return 2;
        if (ratio <= 0.75) return 3;
        return 4;
    }

    private Brush[] GetLevelBrushes()
    {
        bool isDark = ThemeManager.Instance.CurrentAppearance == AppAppearance.Dark;
        if (isDark)
        {
            return new Brush[]
            {
                new SolidColorBrush(Color.FromRgb(28, 33, 40)),   // Level 0 (empty)
                new SolidColorBrush(Color.FromRgb(14, 68, 41)),   // Level 1
                new SolidColorBrush(Color.FromRgb(0, 109, 50)),   // Level 2
                new SolidColorBrush(Color.FromRgb(38, 166, 65)),  // Level 3
                new SolidColorBrush(Color.FromRgb(57, 211, 83))   // Level 4
            };
        }
        return new Brush[]
        {
            new SolidColorBrush(Color.FromRgb(235, 237, 240)),    // Level 0
            new SolidColorBrush(Color.FromRgb(155, 233, 168)),    // Level 1
            new SolidColorBrush(Color.FromRgb(64, 196, 99)),      // Level 2
            new SolidColorBrush(Color.FromRgb(48, 161, 78)),      // Level 3
            new SolidColorBrush(Color.FromRgb(33, 110, 57))       // Level 4
        };
    }
}
