use crate::harnesses::embedded_registry;
use crate::models::{
    CloudDashboardSnapshot, DailyUsagePoint, DataProvenance, HarnessRegistryDocument,
    HarnessUsageSummary, LeaderboardEntry, ModelFamily, PeakBucket, PricingMatchKind, TimeWindow,
    TokenTotals, UsageRecord, WindowAggregate,
};
use chrono::{DateTime, Datelike, Duration, Local, NaiveDate, Timelike, Utc};
use std::collections::{BTreeMap, BTreeSet};

pub fn is_date_in_window(local_date: NaiveDate, today_local: NaiveDate, window: TimeWindow) -> bool {
    match window {
        TimeWindow::Today => local_date == today_local,
        TimeWindow::Days7 => local_date >= today_local - Duration::days(6) && local_date <= today_local,
        TimeWindow::Days30 => {
            local_date >= today_local - Duration::days(29) && local_date <= today_local
        }
        TimeWindow::AllTime => true,
    }
}

/// Aggregates canonical `UsageRecord`s keyed by open `harness_id: String` (zero closed 5-tool enum!)
/// across all 4 `TimeWindow`s (`Today`, `Days7`, `Days30`, `AllTime`), computing per-harness
/// summaries for every connected harness + real stamped delegated USD savings.
pub fn aggregate_dashboard(
    records: &[UsageRecord],
    connected_harnesses: &[String],
    registry: Option<&HarnessRegistryDocument>,
    warnings: Vec<String>,
    scan_duration_ms: u64,
    now_utc: DateTime<Utc>,
) -> CloudDashboardSnapshot {
    let default_reg;
    let reg = match registry {
        Some(r) => r,
        None => {
            default_reg = embedded_registry();
            &default_reg
        }
    };
    let today_local = now_utc.with_timezone(&Local).date_naive();

    let mut by_window = BTreeMap::new();
    for w in TimeWindow::ALL {
        by_window.insert(
            w,
            build_window_aggregate(records, connected_harnesses, reg, w, today_local),
        );
    }

    let mut sample: Vec<UsageRecord> = records.to_vec();
    sample.sort_by(|a, b| b.timestamp_utc.cmp(&a.timestamp_utc));
    sample.truncate(200);

    CloudDashboardSnapshot {
        generated_utc: now_utc,
        by_window,
        filtered_records_sample: sample,
        warnings,
        last_scan_duration_ms: scan_duration_ms,
    }
}

fn build_window_aggregate(
    records: &[UsageRecord],
    connected_harnesses: &[String],
    reg: &HarnessRegistryDocument,
    window: TimeWindow,
    today_local: NaiveDate,
) -> WindowAggregate {
    let filtered: Vec<&UsageRecord> = records
        .iter()
        .filter(|r| {
            let d = r.timestamp_utc.with_timezone(&Local).date_naive();
            is_date_in_window(d, today_local, window)
        })
        .collect();

    let mut local_totals = TokenTotals::default();
    let mut cloud_totals = TokenTotals::default();
    let mut delegated_savings_usd = 0.0;
    let mut hourly_24 = vec![0i64; 24];
    let mut active_dates: BTreeSet<NaiveDate> = BTreeSet::new();
    let mut saw_exact = false;
    let mut saw_estimated = false;

    #[derive(Default)]
    struct HarnessAcc {
        totals: TokenTotals,
        delegated_usd: f64,
        saw_exact: bool,
        saw_est: bool,
        last_ts: Option<DateTime<Utc>>,
    }
    let mut by_harness: BTreeMap<String, HarnessAcc> = BTreeMap::new();

    #[derive(Default)]
    struct GroupAcc {
        display: String,
        subtitle: String,
        family: ModelFamily,
        primary_harness: String,
        in_tok: i64,
        cache_tok: i64,
        out_tok: i64,
        reqs: i32,
        cost: f64,
        avoided: f64,
        prov: DataProvenance,
        match_kind: PricingMatchKind,
    }
    let mut by_model: BTreeMap<String, GroupAcc> = BTreeMap::new();
    let mut by_project: BTreeMap<String, GroupAcc> = BTreeMap::new();
    let mut by_day: BTreeMap<NaiveDate, DailyUsagePoint> = BTreeMap::new();

    for r in &filtered {
        let local_dt = r.timestamp_utc.with_timezone(&Local);
        let d = local_dt.date_naive();
        let hr = local_dt.hour() as usize;
        active_dates.insert(d);
        if hr < 24 {
            hourly_24[hr] += r.total_tokens();
        }

        let eff_cost = r.effective_cost_usd();
        let day_pt = by_day.entry(d).or_insert_with(|| DailyUsagePoint {
            local_date: d,
            local_tokens: 0,
            cloud_tokens: 0,
            input_tokens: 0,
            cache_read_tokens: 0,
            output_tokens: 0,
            cost_usd: 0.0,
            avoided_cloud_usd: 0.0,
        });
        day_pt.input_tokens += r.uncached_input_tokens;
        day_pt.cache_read_tokens += r.cache_read_tokens;
        day_pt.output_tokens += r.output_tokens;
        day_pt.cost_usd += eff_cost;
        day_pt.avoided_cloud_usd += r.avoided_cloud_usd;

        if r.is_local() {
            add_totals(&mut local_totals, r, 0.0);
            delegated_savings_usd += r.avoided_cloud_usd;
            day_pt.local_tokens += r.total_tokens();
        } else {
            add_totals(&mut cloud_totals, r, eff_cost);
            day_pt.cloud_tokens += r.total_tokens();
            match r.provenance {
                DataProvenance::Exact => saw_exact = true,
                DataProvenance::Estimated | DataProvenance::Hybrid => saw_estimated = true,
                DataProvenance::Unavailable => {}
            }
        }

        let hid = r.harness_id.to_ascii_lowercase();
        let h_acc = by_harness.entry(hid.clone()).or_default();
        add_totals(&mut h_acc.totals, r, eff_cost);
        h_acc.delegated_usd += r.avoided_cloud_usd;
        match r.provenance {
            DataProvenance::Exact => h_acc.saw_exact = true,
            DataProvenance::Estimated | DataProvenance::Hybrid => h_acc.saw_est = true,
            DataProvenance::Unavailable => {}
        }
        if h_acc.last_ts.is_none_or(|prev| r.timestamp_utc > prev) {
            h_acc.last_ts = Some(r.timestamp_utc);
        }

        let m_key = format!("{}:{}", r.canonical_model_name.to_ascii_lowercase(), hid);
        let m_acc = by_model.entry(m_key).or_insert_with(|| GroupAcc {
            display: r.canonical_model_name.clone(),
            subtitle: hid.clone(),
            family: r.family,
            primary_harness: hid.clone(),
            prov: r.provenance,
            match_kind: r.pricing_match_kind,
            ..Default::default()
        });
        m_acc.in_tok += r.uncached_input_tokens;
        m_acc.cache_tok += r.cache_read_tokens;
        m_acc.out_tok += r.output_tokens;
        m_acc.reqs += r.request_count;
        m_acc.cost += eff_cost;
        m_acc.avoided += r.avoided_cloud_usd;

        let p_key = r.project_name.to_ascii_lowercase();
        let p_acc = by_project.entry(p_key).or_insert_with(|| GroupAcc {
            display: r.project_name.clone(),
            subtitle: hid.clone(),
            family: r.family,
            primary_harness: hid.clone(),
            prov: r.provenance,
            match_kind: r.pricing_match_kind,
            ..Default::default()
        });
        p_acc.in_tok += r.uncached_input_tokens;
        p_acc.cache_tok += r.cache_read_tokens;
        p_acc.out_tok += r.output_tokens;
        p_acc.reqs += r.request_count;
        p_acc.cost += eff_cost;
        p_acc.avoided += r.avoided_cloud_usd;
    }

    // Build HarnessUsageSummary for every connected harness AND every harness that had records
    let mut harness_ids: BTreeSet<String> = BTreeSet::new();
    for ch in connected_harnesses {
        let norm = ch.trim().to_ascii_lowercase();
        if !norm.is_empty() {
            harness_ids.insert(norm);
        }
    }
    for k in by_harness.keys() {
        harness_ids.insert(k.clone());
    }

    let mut harness_summaries = Vec::new();
    for hid in &harness_ids {
        let desc = reg.harnesses.iter().find(|h| h.id.eq_ignore_ascii_case(hid));
        let display_name = desc
            .map(|d| d.display_name.clone())
            .unwrap_or_else(|| {
                if hid == "local-aide" {
                    "Local GPU Offload".to_string()
                } else {
                    hid.clone()
                }
            });
        let short_badge = desc
            .map(|d| d.short_badge.clone())
            .unwrap_or_else(|| {
                if hid == "local-aide" {
                    "LO".to_string()
                } else {
                    hid.chars().take(2).collect::<String>().to_ascii_uppercase()
                }
            });
        let default_note = desc
            .and_then(|d| d.usage_sources.first())
            .and_then(|u| u.note.clone())
            .unwrap_or_default();

        if let Some(acc) = by_harness.get(hid) {
            let prov = match (acc.saw_exact, acc.saw_est) {
                (true, true) => DataProvenance::Hybrid,
                (true, false) => DataProvenance::Exact,
                (false, true) => DataProvenance::Estimated,
                (false, false) => DataProvenance::Unavailable,
            };
            harness_summaries.push(HarnessUsageSummary {
                harness_id: hid.clone(),
                display_name,
                short_badge,
                totals: acc.totals.clone(),
                delegated_savings_usd: round4(acc.delegated_usd),
                provenance: prov,
                provenance_note: default_note,
                is_available: true,
                last_activity_utc: acc.last_ts,
            });
        } else {
            harness_summaries.push(HarnessUsageSummary {
                harness_id: hid.clone(),
                display_name,
                short_badge,
                totals: TokenTotals::default(),
                delegated_savings_usd: 0.0,
                provenance: DataProvenance::Unavailable,
                provenance_note: if default_note.is_empty() {
                    "Connected — no usage events in window yet.".to_string()
                } else {
                    default_note
                },
                is_available: false,
                last_activity_utc: None,
            });
        }
    }
    harness_summaries.sort_by(|a, b| {
        b.totals
            .total_tokens()
            .cmp(&a.totals.total_tokens())
            .then_with(|| a.harness_id.cmp(&b.harness_id))
    });

    let total_all_tokens = (local_totals.total_tokens() + cloud_totals.total_tokens()).max(1) as f64;

    let mut top_models: Vec<LeaderboardEntry> = by_model
        .into_iter()
        .map(|(k, g)| {
            let tot = g.in_tok + g.cache_tok + g.out_tok;
            LeaderboardEntry {
                key: k,
                display_name: g.display,
                subtitle: g.subtitle,
                family: g.family,
                primary_harness_id: g.primary_harness,
                total_tokens: tot,
                input_tokens: g.in_tok,
                cache_read_tokens: g.cache_tok,
                output_tokens: g.out_tok,
                request_count: g.reqs,
                effective_cost_usd: round4(g.cost),
                avoided_cloud_usd: round4(g.avoided),
                share_pct: ((tot as f64 / total_all_tokens) * 1000.0).round() / 10.0,
                provenance: g.prov,
                pricing_match_kind: g.match_kind,
            }
        })
        .collect();
    top_models.sort_by(|a, b| b.total_tokens.cmp(&a.total_tokens));
    top_models.truncate(16);

    let mut top_projects: Vec<LeaderboardEntry> = by_project
        .into_iter()
        .map(|(k, g)| {
            let tot = g.in_tok + g.cache_tok + g.out_tok;
            LeaderboardEntry {
                key: k,
                display_name: g.display,
                subtitle: g.subtitle,
                family: g.family,
                primary_harness_id: g.primary_harness,
                total_tokens: tot,
                input_tokens: g.in_tok,
                cache_read_tokens: g.cache_tok,
                output_tokens: g.out_tok,
                request_count: g.reqs,
                effective_cost_usd: round4(g.cost),
                avoided_cloud_usd: round4(g.avoided),
                share_pct: ((tot as f64 / total_all_tokens) * 1000.0).round() / 10.0,
                provenance: g.prov,
                pricing_match_kind: g.match_kind,
            }
        })
        .collect();
    top_projects.sort_by(|a, b| b.total_tokens.cmp(&a.total_tokens));
    top_projects.truncate(16);

    let top_harnesses: Vec<LeaderboardEntry> = harness_summaries
        .iter()
        .map(|hs| {
            let tot = hs.totals.total_tokens();
            LeaderboardEntry {
                key: hs.harness_id.clone(),
                display_name: hs.display_name.clone(),
                subtitle: hs.short_badge.clone(),
                family: if hs.harness_id == "local-aide" {
                    ModelFamily::Local
                } else {
                    ModelFamily::Other
                },
                primary_harness_id: hs.harness_id.clone(),
                total_tokens: tot,
                input_tokens: hs.totals.uncached_input_tokens,
                cache_read_tokens: hs.totals.cache_read_tokens,
                output_tokens: hs.totals.output_tokens,
                request_count: hs.totals.request_count,
                effective_cost_usd: round4(hs.totals.effective_cost_usd),
                avoided_cloud_usd: round4(hs.delegated_savings_usd),
                share_pct: ((tot as f64 / total_all_tokens) * 1000.0).round() / 10.0,
                provenance: hs.provenance,
                pricing_match_kind: PricingMatchKind::Exact,
            }
        })
        .collect();

    let days_count = match window {
        TimeWindow::Today => 1,
        TimeWindow::Days7 => 7,
        TimeWindow::Days30 => 30,
        TimeWindow::AllTime => 30,
    };
    let mut daily_series = Vec::with_capacity(days_count);
    for i in (0..days_count).rev() {
        let d = today_local - Duration::days(i as i64);
        daily_series.push(
            by_day
                .get(&d)
                .cloned()
                .unwrap_or(DailyUsagePoint {
                    local_date: d,
                    local_tokens: 0,
                    cloud_tokens: 0,
                    input_tokens: 0,
                    cache_read_tokens: 0,
                    output_tokens: 0,
                    cost_usd: 0.0,
                    avoided_cloud_usd: 0.0,
                }),
        );
    }

    let peak_hour_local = hourly_24
        .iter()
        .enumerate()
        .max_by_key(|(_, &v)| v)
        .map(|(idx, _)| idx)
        .unwrap_or(0);

    let (current_streak_days, longest_streak_days) = compute_streaks(&active_dates, today_local);

    let overall_cloud_provenance = match (saw_exact, saw_estimated) {
        (true, true) => DataProvenance::Hybrid,
        (true, false) => DataProvenance::Exact,
        (false, true) => DataProvenance::Estimated,
        (false, false) => DataProvenance::Unavailable,
    };

    let (peak_title, peak_series, peak_summary) = match window {
        TimeWindow::Today => {
            let series: Vec<PeakBucket> = (0..24)
                .map(|hr| PeakBucket {
                    label: format!("{hr:02}"),
                    detail_label: format!("{hr:02}:00 - {hr:02}:59"),
                    main_tokens: hourly_24[hr],
                    cache_read_tokens: 0,
                    requests: 0,
                })
                .collect();
            let summary = if hourly_24[peak_hour_local] > 0 {
                format!(
                    "Peak {:02}:00 ({})",
                    peak_hour_local,
                    format_compact_tokens(hourly_24[peak_hour_local])
                )
            } else {
                "No activity".to_string()
            };
            ("PEAK HOURS".to_string(), series, summary)
        }
        TimeWindow::Days7 => {
            let series: Vec<PeakBucket> = daily_series
                .iter()
                .map(|d| PeakBucket {
                    label: d.local_date.format("%a").to_string(),
                    detail_label: d.local_date.format("%a %b %d").to_string(),
                    main_tokens: d.local_tokens + d.cloud_tokens,
                    cache_read_tokens: d.cache_read_tokens,
                    requests: 0,
                })
                .collect();
            let summary = series
                .iter()
                .max_by_key(|b| b.main_tokens)
                .filter(|b| b.main_tokens > 0)
                .map(|b| {
                    format!(
                        "Peak: {} ({})",
                        b.detail_label,
                        format_compact_tokens(b.main_tokens)
                    )
                })
                .unwrap_or_else(|| "No activity".to_string());
            ("PEAK DAY (7D)".to_string(), series, summary)
        }
        TimeWindow::Days30 | TimeWindow::AllTime => {
            let mut wd_totals = [0i64; 7];
            for d in &daily_series {
                let idx = d.local_date.weekday().num_days_from_sunday() as usize;
                wd_totals[idx] += d.local_tokens + d.cloud_tokens;
            }
            let wd_names = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
            let series: Vec<PeakBucket> = (0..7)
                .map(|i| PeakBucket {
                    label: wd_names[i].to_string(),
                    detail_label: wd_names[i].to_string(),
                    main_tokens: wd_totals[i],
                    cache_read_tokens: 0,
                    requests: 0,
                })
                .collect();
            let summary = series
                .iter()
                .max_by_key(|b| b.main_tokens)
                .filter(|b| b.main_tokens > 0)
                .map(|b| {
                    format!(
                        "Peak: {} ({})",
                        b.label,
                        format_compact_tokens(b.main_tokens)
                    )
                })
                .unwrap_or_else(|| "No activity".to_string());
            let title = if window == TimeWindow::Days30 {
                "PEAK DAY (30D)".to_string()
            } else {
                "PEAK DAY".to_string()
            };
            (title, series, summary)
        }
    };

    WindowAggregate {
        window,
        local_totals,
        cloud_totals,
        estimated_cloud_savings_usd: round4(delegated_savings_usd),
        harness_summaries,
        top_models,
        top_harnesses,
        top_projects,
        daily_series,
        hourly_activity_24: hourly_24,
        peak_hour_local,
        current_streak_days,
        longest_streak_days,
        overall_cloud_provenance,
        peak_series,
        peak_title,
        peak_summary,
    }
}

fn format_compact_tokens(n: i64) -> String {
    let abs = n.abs() as f64;
    if abs >= 1_000_000_000.0 {
        format!("{:.2}B", n as f64 / 1_000_000_000.0)
    } else if abs >= 1_000_000.0 {
        format!("{:.2}M", n as f64 / 1_000_000.0)
    } else if abs >= 1_000.0 {
        format!("{:.1}K", n as f64 / 1_000.0)
    } else {
        format!("{n}")
    }
}

fn add_totals(t: &mut TokenTotals, r: &UsageRecord, eff_cost: f64) {
    t.uncached_input_tokens += r.uncached_input_tokens;
    t.cache_read_tokens += r.cache_read_tokens;
    t.output_tokens += r.output_tokens;
    t.request_count += r.request_count;
    t.effective_cost_usd += eff_cost;
    if r.exact_cost_usd.is_none() && r.estimated_cost_usd > 0.0 {
        t.has_estimated_cost = true;
    }
}

fn compute_streaks(dates: &BTreeSet<NaiveDate>, today: NaiveDate) -> (i32, i32) {
    if dates.is_empty() {
        return (0, 0);
    }
    let mut current = 0;
    let mut cursor = today;
    while dates.contains(&cursor) {
        current += 1;
        cursor = cursor - Duration::days(1);
    }
    if current == 0 {
        let yesterday = today - Duration::days(1);
        cursor = yesterday;
        while dates.contains(&cursor) {
            current += 1;
            cursor = cursor - Duration::days(1);
        }
    }

    let mut longest = 0;
    let mut run = 0;
    let mut prev: Option<NaiveDate> = None;
    for &d in dates {
        if let Some(p) = prev {
            if d.num_days_from_ce() == p.num_days_from_ce() + 1 {
                run += 1;
            } else {
                run = 1;
            }
        } else {
            run = 1;
        }
        longest = longest.max(run);
        prev = Some(d);
    }
    (current, longest)
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}
