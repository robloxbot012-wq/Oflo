use crate::models::{TrainingScheduleConfig, TrainingScheduleStatus};
use chrono::{DateTime, Datelike, Local, NaiveDateTime, Timelike, Weekday};

/// Parses `"HH:mm"` (24h local time) into `(hour, minute)` with `0 <= hour < 24` and `0 <= minute < 60`.
pub fn parse_hhmm(raw: &str) -> Option<(u32, u32)> {
    let trimmed = raw.trim();
    let (h_str, m_str) = trimmed.split_once(':')?;
    let h: u32 = h_str.trim().parse().ok()?;
    let m: u32 = m_str.trim().parse().ok()?;
    if h < 24 && m < 60 {
        Some((h, m))
    } else {
        None
    }
}

pub fn minutes_since_midnight(hhmm: &str) -> Option<u32> {
    parse_hhmm(hhmm).map(|(h, m)| h * 60 + m)
}

pub fn normalize_weekday(raw: &str) -> Option<Weekday> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "mon" | "monday" | "m" => Some(Weekday::Mon),
        "tue" | "tues" | "tuesday" => Some(Weekday::Tue),
        "wed" | "wednesday" | "w" => Some(Weekday::Wed),
        "thu" | "thur" | "thurs" | "thursday" => Some(Weekday::Thu),
        "fri" | "friday" | "f" => Some(Weekday::Fri),
        "sat" | "saturday" => Some(Weekday::Sat),
        "sun" | "sunday" => Some(Weekday::Sun),
        _ => None,
    }
}

pub fn weekday_short_label(day: Weekday) -> &'static str {
    match day {
        Weekday::Mon => "Mon",
        Weekday::Tue => "Tue",
        Weekday::Wed => "Wed",
        Weekday::Thu => "Thu",
        Weekday::Fri => "Fri",
        Weekday::Sat => "Sat",
        Weekday::Sun => "Sun",
    }
}

fn day_enabled(cfg: &TrainingScheduleConfig, day: Weekday) -> bool {
    if cfg.days_of_week.is_empty() {
        return false;
    }
    cfg.days_of_week
        .iter()
        .filter_map(|d| normalize_weekday(d))
        .any(|w| w == day)
}

/// Evaluates whether a local `DateTime<Local>` falls within the configured training schedule window.
/// - Start time is inclusive (`now >= start`), end time is exclusive (`now < end`).
/// - Supports same-day windows (e.g. `08:00`–`12:00`) AND overnight midnight-wrapping windows (e.g. `22:00`–`06:00`).
/// - For the post-midnight half (`00:00`..`end`) of an overnight window, checks the PREVIOUS day's
///   enabled status in `days_of_week` (e.g. a Friday `22:00`–`06:00` window runs into Saturday `05:59`).
pub fn is_within_window(cfg: &TrainingScheduleConfig, now: DateTime<Local>) -> bool {
    is_within_window_naive(cfg, now.naive_local())
}

pub fn is_within_window_naive(cfg: &TrainingScheduleConfig, now: NaiveDateTime) -> bool {
    if !cfg.enabled {
        return false;
    }
    let Some(start_min) = minutes_since_midnight(&cfg.start_time_local) else {
        return false;
    };
    let Some(end_min) = minutes_since_midnight(&cfg.end_time_local) else {
        return false;
    };

    let cur_min = now.hour() * 60 + now.minute();
    let today = now.weekday();

    if start_min == end_min {
        return day_enabled(cfg, today);
    }

    if start_min < end_min {
        // Same-day window: [start_min, end_min)
        cur_min >= start_min && cur_min < end_min && day_enabled(cfg, today)
    } else {
        // Overnight midnight-wrapping window:
        // Evening half: [start_min, 1440) on `today`
        // Post-midnight half: [0, end_min) belongs to `today.pred()`
        if cur_min >= start_min {
            day_enabled(cfg, today)
        } else if cur_min < end_min {
            day_enabled(cfg, today.pred())
        } else {
            false
        }
    }
}

pub fn schedule_status(cfg: &TrainingScheduleConfig, now: DateTime<Local>) -> TrainingScheduleStatus {
    schedule_status_naive(cfg, now.naive_local())
}

pub fn schedule_status_naive(
    cfg: &TrainingScheduleConfig,
    now: NaiveDateTime,
) -> TrainingScheduleStatus {
    let window_label = format!(
        "{} - {}",
        cfg.start_time_local.trim(),
        cfg.end_time_local.trim()
    );
    if !cfg.enabled {
        return TrainingScheduleStatus {
            enabled: false,
            active: false,
            remaining_secs: 0,
            next_start_label: "Schedule off".to_string(),
            window_label,
        };
    }

    let (Some(start_min), Some(end_min)) = (
        minutes_since_midnight(&cfg.start_time_local),
        minutes_since_midnight(&cfg.end_time_local),
    ) else {
        return TrainingScheduleStatus {
            enabled: true,
            active: false,
            remaining_secs: 0,
            next_start_label: "Invalid HH:mm".to_string(),
            window_label,
        };
    };

    let active = is_within_window_naive(cfg, now);
    let cur_secs = (now.hour() * 3600 + now.minute() * 60 + now.second()) as i64;
    let start_secs = (start_min * 60) as i64;
    let end_secs = (end_min * 60) as i64;

    if active {
        let remaining_secs = if start_min == end_min {
            86_400 - cur_secs
        } else if start_min < end_min {
            (end_secs - cur_secs).max(0)
        } else if cur_secs >= start_secs {
            (86_400 - cur_secs) + end_secs
        } else {
            (end_secs - cur_secs).max(0)
        };
        return TrainingScheduleStatus {
            enabled: true,
            active: true,
            remaining_secs,
            next_start_label: "Active now".to_string(),
            window_label,
        };
    }

    // Find next enabled start time within the next 7 days
    let today = now.weekday();
    for offset in 0..=7u32 {
        let candidate_day = advance_weekday(today, offset);
        if !day_enabled(cfg, candidate_day) {
            continue;
        }
        if offset == 0 && cur_secs >= start_secs {
            continue;
        }
        let label = if offset == 0 {
            format!("Today {}", cfg.start_time_local.trim())
        } else if offset == 1 {
            format!("Tomorrow {}", cfg.start_time_local.trim())
        } else {
            format!(
                "{} {}",
                weekday_short_label(candidate_day),
                cfg.start_time_local.trim()
            )
        };
        return TrainingScheduleStatus {
            enabled: true,
            active: false,
            remaining_secs: 0,
            next_start_label: label,
            window_label,
        };
    }

    TrainingScheduleStatus {
        enabled: true,
        active: false,
        remaining_secs: 0,
        next_start_label: "No days selected".to_string(),
        window_label,
    }
}

fn advance_weekday(mut day: Weekday, steps: u32) -> Weekday {
    for _ in 0..(steps % 7) {
        day = day.succ();
    }
    day
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScheduleAction {
    Noop,
    StartTraining,
    StopTrainingAndRestoreInference,
    PauseForQuery,
    ResumeFromQuery,
}

/// Deterministic supervisor state machine driving automated Training Schedule Window transitions.
#[derive(Debug, Default)]
pub struct ScheduleSupervisor {
    last_in_window: Option<bool>,
    paused_for_query_by_supervisor: bool,
    started_by_schedule: bool,
}

impl ScheduleSupervisor {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn tick(
        &mut self,
        cfg: &TrainingScheduleConfig,
        now: NaiveDateTime,
        is_training_running: bool,
        is_query_busy: bool,
    ) -> ScheduleAction {
        if !cfg.enabled {
            self.last_in_window = Some(false);
            self.paused_for_query_by_supervisor = false;
            self.started_by_schedule = false;
            return ScheduleAction::Noop;
        }

        let in_window = is_within_window_naive(cfg, now);
        let was_in_window = self.last_in_window.unwrap_or(false);
        self.last_in_window = Some(in_window);

        if in_window {
            if is_query_busy && cfg.pause_on_active_query {
                if is_training_running {
                    self.paused_for_query_by_supervisor = true;
                    return ScheduleAction::PauseForQuery;
                }
                return ScheduleAction::Noop;
            }

            if self.paused_for_query_by_supervisor && !is_training_running {
                self.paused_for_query_by_supervisor = false;
                self.started_by_schedule = true;
                return ScheduleAction::ResumeFromQuery;
            }

            if !is_training_running && (!was_in_window || !self.started_by_schedule) {
                self.started_by_schedule = true;
                return ScheduleAction::StartTraining;
            }

            ScheduleAction::Noop
        } else {
            self.paused_for_query_by_supervisor = false;
            if is_training_running && (was_in_window || self.started_by_schedule) {
                self.started_by_schedule = false;
                return ScheduleAction::StopTrainingAndRestoreInference;
            }
            self.started_by_schedule = false;
            ScheduleAction::Noop
        }
    }
}
