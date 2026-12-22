using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Domain;

public enum ScheduleSupervisorAction
{
    Noop,
    StartTraining,
    StopTrainingAndRestoreInference,
    PauseForQuery,
    ResumeFromQuery
}

/// <summary>
/// Pure deterministic evaluator for user-configurable local training schedule windows.
/// Supports both same-day windows (e.g. 08:00-12:00) and overnight midnight-wrapping windows
/// (e.g. 22:00-06:00). Start is inclusive, end is exclusive. For the post-midnight half of an
/// overnight window, the previous day's weekday filter is checked.
/// </summary>
public static class TrainingScheduleEvaluator
{
    private static readonly DayOfWeek[] WeekOrder =
    {
        DayOfWeek.Monday, DayOfWeek.Tuesday, DayOfWeek.Wednesday, DayOfWeek.Thursday,
        DayOfWeek.Friday, DayOfWeek.Saturday, DayOfWeek.Sunday
    };

    public static bool TryParseHhmm(string? raw, out int hour, out int minute)
    {
        hour = 0;
        minute = 0;
        if (string.IsNullOrWhiteSpace(raw)) return false;
        var parts = raw.Trim().Split(':');
        if (parts.Length != 2) return false;
        if (!int.TryParse(parts[0].Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out hour)) return false;
        if (!int.TryParse(parts[1].Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out minute)) return false;
        return hour is >= 0 and < 24 && minute is >= 0 and < 60;
    }

    public static int? MinutesSinceMidnight(string? hhmm)
        => TryParseHhmm(hhmm, out int h, out int m) ? (h * 60 + m) : null;

    public static bool TryNormalizeWeekday(string? raw, out DayOfWeek day)
    {
        day = DayOfWeek.Monday;
        if (string.IsNullOrWhiteSpace(raw)) return false;
        switch (raw.Trim().ToLowerInvariant())
        {
            case "mon": case "monday": case "m": day = DayOfWeek.Monday; return true;
            case "tue": case "tues": case "tuesday": day = DayOfWeek.Tuesday; return true;
            case "wed": case "wednesday": case "w": day = DayOfWeek.Wednesday; return true;
            case "thu": case "thur": case "thurs": case "thursday": day = DayOfWeek.Thursday; return true;
            case "fri": case "friday": case "f": day = DayOfWeek.Friday; return true;
            case "sat": case "saturday": day = DayOfWeek.Saturday; return true;
            case "sun": case "sunday": day = DayOfWeek.Sunday; return true;
            default: return false;
        }
    }

    public static string ShortDayLabel(DayOfWeek day) => day switch
    {
        DayOfWeek.Monday => "Mon",
        DayOfWeek.Tuesday => "Tue",
        DayOfWeek.Wednesday => "Wed",
        DayOfWeek.Thursday => "Thu",
        DayOfWeek.Friday => "Fri",
        DayOfWeek.Saturday => "Sat",
        DayOfWeek.Sunday => "Sun",
        _ => "Mon"
    };

    public static List<string> NormalizeDaysList(IEnumerable<string>? days)
    {
        if (days == null) return new List<string> { "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun" };
        var set = new HashSet<DayOfWeek>();
        foreach (var d in days)
        {
            if (TryNormalizeWeekday(d, out var parsed))
                set.Add(parsed);
        }
        return WeekOrder.Where(d => set.Contains(d)).Select(ShortDayLabel).ToList();
    }

    private static bool IsDayEnabled(TrainingScheduleConfig cfg, DayOfWeek day)
    {
        if (cfg.DaysOfWeek == null || cfg.DaysOfWeek.Count == 0)
            return false;
        foreach (var item in cfg.DaysOfWeek)
        {
            if (TryNormalizeWeekday(item, out var parsed) && parsed == day)
                return true;
        }
        return false;
    }

    private static DayOfWeek PreviousDay(DayOfWeek day) => (DayOfWeek)(((int)day + 6) % 7);

    public static bool IsWithinWindow(TrainingScheduleConfig? cfg, DateTime localNow)
    {
        if (cfg == null || !cfg.Enabled) return false;
        int? startOpt = MinutesSinceMidnight(cfg.StartTimeLocal);
        int? endOpt = MinutesSinceMidnight(cfg.EndTimeLocal);
        if (startOpt == null || endOpt == null) return false;

        int startMin = startOpt.Value;
        int endMin = endOpt.Value;
        int curMin = localNow.Hour * 60 + localNow.Minute;
        var today = localNow.DayOfWeek;

        if (startMin == endMin)
            return IsDayEnabled(cfg, today);

        if (startMin < endMin)
        {
            // Same-day window [startMin, endMin)
            return curMin >= startMin && curMin < endMin && IsDayEnabled(cfg, today);
        }

        // Overnight midnight-wrapping window:
        // [startMin, 1440) belongs to today; [0, endMin) belongs to previous day
        if (curMin >= startMin)
            return IsDayEnabled(cfg, today);
        if (curMin < endMin)
            return IsDayEnabled(cfg, PreviousDay(today));
        return false;
    }

    public static TrainingScheduleStatus EvaluateStatus(TrainingScheduleConfig? cfg, DateTime localNow)
    {
        cfg ??= TrainingScheduleConfig.Default;
        string windowLabel = $"{(cfg.StartTimeLocal ?? "08:00").Trim()} - {(cfg.EndTimeLocal ?? "12:00").Trim()}";
        if (!cfg.Enabled)
        {
            return new TrainingScheduleStatus(
                Enabled: false,
                Active: false,
                RemainingSeconds: 0,
                NextStartLabel: "Schedule off",
                WindowLabel: windowLabel);
        }

        int? startOpt = MinutesSinceMidnight(cfg.StartTimeLocal);
        int? endOpt = MinutesSinceMidnight(cfg.EndTimeLocal);
        if (startOpt == null || endOpt == null)
        {
            return new TrainingScheduleStatus(
                Enabled: true,
                Active: false,
                RemainingSeconds: 0,
                NextStartLabel: "Invalid schedule time",
                WindowLabel: windowLabel);
        }

        int startMin = startOpt.Value;
        int endMin = endOpt.Value;
        int curSec = localNow.Hour * 3600 + localNow.Minute * 60 + localNow.Second;
        bool active = IsWithinWindow(cfg, localNow);

        if (active)
        {
            int endSec = endMin * 60;
            int remaining;
            if (startMin == endMin)
            {
                remaining = 86400 - curSec;
            }
            else if (startMin < endMin)
            {
                remaining = Math.Max(0, endSec - curSec);
            }
            else
            {
                // Overnight: either before midnight (ends tomorrow at endSec) or after midnight (ends today at endSec)
                remaining = (localNow.Hour * 60 + localNow.Minute >= startMin)
                    ? Math.Max(0, (86400 - curSec) + endSec)
                    : Math.Max(0, endSec - curSec);
            }

            string remHuman = FormatDurationHuman(remaining);
            return new TrainingScheduleStatus(
                Enabled: true,
                Active: true,
                RemainingSeconds: remaining,
                NextStartLabel: $"Active now ({remHuman} left)",
                WindowLabel: windowLabel);
        }

        // Find next scheduled start within next 7 days
        for (int offsetDays = 0; offsetDays <= 7; offsetDays++)
        {
            var candidateDate = localNow.Date.AddDays(offsetDays);
            if (!IsDayEnabled(cfg, candidateDate.DayOfWeek))
                continue;
            var candidateStart = candidateDate.AddMinutes(startMin);
            if (candidateStart <= localNow)
                continue;

            int untilSec = (int)Math.Max(0, (candidateStart - localNow).TotalSeconds);
            string dayPrefix = offsetDays == 0 ? "Today"
                : offsetDays == 1 ? "Tomorrow"
                : ShortDayLabel(candidateDate.DayOfWeek);
            string nextLabel = $"Next: {dayPrefix} {(cfg.StartTimeLocal ?? "08:00").Trim()} (in {FormatDurationHuman(untilSec)})";

            return new TrainingScheduleStatus(
                Enabled: true,
                Active: false,
                RemainingSeconds: 0,
                NextStartLabel: nextLabel,
                WindowLabel: windowLabel);
        }

        return new TrainingScheduleStatus(
            Enabled: true,
            Active: false,
            RemainingSeconds: 0,
            NextStartLabel: "No days selected",
            WindowLabel: windowLabel);
    }

    private static string FormatDurationHuman(int totalSeconds)
    {
        if (totalSeconds <= 0) return "0m";
        int hours = totalSeconds / 3600;
        int mins = (totalSeconds % 3600) / 60;
        if (hours >= 24)
        {
            int days = hours / 24;
            int remH = hours % 24;
            return remH > 0 ? $"{days}d {remH}h" : $"{days}d";
        }
        if (hours > 0) return mins > 0 ? $"{hours}h {mins}m" : $"{hours}h";
        return $"{Math.Max(1, mins)}m";
    }
}

/// <summary>
/// Stateful transition supervisor deciding whether scheduled training should start, stop,
/// pause for an active inference query, or resume once the query completes.
/// </summary>
public sealed class TrainingScheduleSupervisor
{
    private bool _wasInWindow;
    private bool _pausedByQuery;

    public bool PausedByQuery => _pausedByQuery;

    public ScheduleSupervisorAction EvaluateTick(
        TrainingScheduleConfig? cfg,
        DateTime localNow,
        bool trainingRunning,
        bool hasActiveInferenceQuery)
    {
        if (cfg == null || !cfg.Enabled)
        {
            _wasInWindow = false;
            _pausedByQuery = false;
            return ScheduleSupervisorAction.Noop;
        }

        bool inWindow = TrainingScheduleEvaluator.IsWithinWindow(cfg, localNow);
        bool prevInWindow = _wasInWindow;
        _wasInWindow = inWindow;

        if (!inWindow)
        {
            _pausedByQuery = false;
            if (trainingRunning && prevInWindow)
                return ScheduleSupervisorAction.StopTrainingAndRestoreInference;
            return ScheduleSupervisorAction.Noop;
        }

        // Inside the active scheduled window
        if (cfg.PauseOnActiveQuery && hasActiveInferenceQuery)
        {
            if (trainingRunning && !_pausedByQuery)
            {
                _pausedByQuery = true;
                return ScheduleSupervisorAction.PauseForQuery;
            }
            return ScheduleSupervisorAction.Noop;
        }

        if (_pausedByQuery && !hasActiveInferenceQuery)
        {
            _pausedByQuery = false;
            return ScheduleSupervisorAction.ResumeFromQuery;
        }

        if (!trainingRunning)
        {
            return ScheduleSupervisorAction.StartTraining;
        }

        return ScheduleSupervisorAction.Noop;
    }

    public void Reset()
    {
        _wasInWindow = false;
        _pausedByQuery = false;
    }
}
