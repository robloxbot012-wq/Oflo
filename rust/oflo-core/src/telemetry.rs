use crate::models::{ActiveJob, GpuInfo, ModeStat, OllamaModelInfo, StatsSnapshot, TelemetryEvent};
use crate::pricing::ModelPricingService;
use crate::resilience::strip_utf8_bom;
use chrono::{DateTime, Local, Utc};
use rustc_hash::{FxHashMap, FxHashSet};
use serde::Deserialize;
use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

const SERIES_CAPACITY: usize = 120;

struct TelemetryState {
    active_jobs: FxHashMap<String, ActiveJob>,
    events: Vec<TelemetryEvent>,
    seen_keys: FxHashSet<String>,
    tps_series: VecDeque<f64>,
    gpu_series: VecDeque<f64>,
    vram_series: VecDeque<f64>,
    last_file_len: Option<u64>,
}

/// Thread-safe telemetry & active-job store.
///
/// **Bug 6 fix:** Copies `caller` (fallback `caller_harness`), `caller_model`, AND `caller_chat_id`
/// onto `ActiveJob` in `record_start`, `record_tick`, AND `build_snapshot` so concurrent chats
/// across same or different harnesses attribute GPU slots cleanly!
pub struct TelemetryStore {
    state_dir: PathBuf,
    telemetry_path: PathBuf,
    slots_dir: PathBuf,
    pricing: Arc<ModelPricingService>,
    inner: Mutex<TelemetryState>,
}

impl TelemetryStore {
    pub fn new(state_dir: impl Into<PathBuf>, pricing: Option<Arc<ModelPricingService>>) -> Self {
        let state_dir = state_dir.into();
        let _ = fs::create_dir_all(&state_dir);
        let pricing = pricing.unwrap_or_else(|| Arc::new(ModelPricingService::new(&state_dir)));
        let store = Self {
            telemetry_path: state_dir.join("telemetry.jsonl"),
            slots_dir: state_dir.join("slots"),
            state_dir,
            pricing,
            inner: Mutex::new(TelemetryState {
                active_jobs: FxHashMap::default(),
                events: Vec::new(),
                seen_keys: FxHashSet::default(),
                tps_series: VecDeque::with_capacity(SERIES_CAPACITY),
                gpu_series: VecDeque::with_capacity(SERIES_CAPACITY),
                vram_series: VecDeque::with_capacity(SERIES_CAPACITY),
                last_file_len: None,
            }),
        };
        store.reload_from_disk();
        store
    }

    pub fn state_dir(&self) -> &Path {
        &self.state_dir
    }

    pub fn pricing(&self) -> &Arc<ModelPricingService> {
        &self.pricing
    }

    pub fn active_job_count(&self) -> usize {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let now = Utc::now();
        guard
            .active_jobs
            .values()
            .filter(|j| now.signed_duration_since(j.started_utc).num_minutes() <= 15)
            .count()
    }

    pub fn record_start(&self, mut ev: TelemetryEvent) {
        if ev.job_id.trim().is_empty() {
            ev.job_id = uuid::Uuid::new_v4().simple().to_string()[..12].to_string();
        }
        let caller = resolve_caller(&ev);
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.active_jobs.insert(
            ev.job_id.clone(),
            ActiveJob {
                job_id: ev.job_id,
                slot: if ev.slot > 0 { ev.slot } else { 1 },
                source_host: if ev.source_host.trim().is_empty() {
                    default_machine_name()
                } else {
                    ev.source_host
                },
                caller,
                caller_model: ev.caller_model,
                caller_chat_id: ev.caller_chat_id,
                mode: if ev.mode.trim().is_empty() {
                    "prompt".to_string()
                } else {
                    ev.mode
                },
                summary: if ev.summary.trim().is_empty() {
                    "Running local task...".to_string()
                } else {
                    ev.summary
                },
                started_utc: Utc::now(),
                elapsed_sec: 0,
                live_tps: 0.0,
            },
        );
    }

    pub fn record_tick(&self, ev: TelemetryEvent) {
        if ev.job_id.trim().is_empty() {
            return;
        }
        let caller = resolve_caller(&ev);
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let job = guard
            .active_jobs
            .entry(ev.job_id.clone())
            .or_insert_with(|| ActiveJob {
                job_id: ev.job_id.clone(),
                slot: if ev.slot > 0 { ev.slot } else { 1 },
                source_host: if ev.source_host.trim().is_empty() {
                    default_machine_name()
                } else {
                    ev.source_host.clone()
                },
                caller: caller.clone(),
                caller_model: ev.caller_model.clone(),
                caller_chat_id: ev.caller_chat_id.clone(),
                mode: if ev.mode.trim().is_empty() {
                    "prompt".to_string()
                } else {
                    ev.mode.clone()
                },
                summary: if ev.summary.trim().is_empty() {
                    "Running local task...".to_string()
                } else {
                    ev.summary.clone()
                },
                started_utc: Utc::now(),
                elapsed_sec: 0,
                live_tps: 0.0,
            });
        job.live_tps = (ev.tokens_per_sec.max(0.0) * 10.0).round() / 10.0;
        if !ev.summary.trim().is_empty() {
            job.summary = ev.summary;
        }
        if ev.slot > 0 {
            job.slot = ev.slot;
        }
        if !caller.is_empty() {
            job.caller = caller;
        }
        if !ev.caller_model.trim().is_empty() {
            job.caller_model = ev.caller_model;
        }
        if !ev.caller_chat_id.trim().is_empty() {
            job.caller_chat_id = ev.caller_chat_id;
        }
    }

    pub fn record_finish(&self, mut ev: TelemetryEvent, persist_to_disk: bool) {
        if ev.ts.trim().is_empty() {
            ev.ts = Utc::now().to_rfc3339();
        }
        if ev.job_id.trim().is_empty() {
            ev.job_id = uuid::Uuid::new_v4().simple().to_string()[..12].to_string();
        }
        if ev.caller_harness.trim().is_empty() && !ev.caller.trim().is_empty() {
            ev.caller_harness = ev.caller.clone();
        }
        self.pricing.stamp_telemetry_event(&mut ev);
        if !is_countable_for_savings(&ev) {
            ev.net_cloud_tokens_saved = Some(0);
            ev.avoided_cloud_usd = Some(0.0);
        }

        let serialized_line = if persist_to_disk {
            serde_json::to_string(&ev).ok()
        } else {
            None
        };

        let inserted = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.active_jobs.remove(&ev.job_id);
            let key = format!("{}|{}|{}", ev.job_id, ev.ts, ev.mode);
            if guard.seen_keys.insert(key) {
                guard.events.push(ev);
                true
            } else {
                false
            }
        };

        // Blocking disk append stays strictly outside `self.inner.lock()`.
        if inserted {
            if let Some(line) = serialized_line {
                let _ = append_line_utf8(&self.telemetry_path, &(line + "\n"));
            }
        }
    }

    pub fn sample_tick(&self, gpu: &GpuInfo) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let now = Utc::now();
        let mut live_tps: f64 = guard.active_jobs.values().map(|j| j.live_tps).sum();
        if live_tps <= 0.05 {
            if let Some(last) = guard.events.iter().rev().find(|e| e.tokens_per_sec > 0.1) {
                if let Ok(dt) = DateTime::parse_from_rfc3339(&last.ts) {
                    if now.signed_duration_since(dt.with_timezone(&Utc)).num_milliseconds() <= 2500
                    {
                        live_tps = last.tokens_per_sec;
                    }
                }
            }
        }
        push_capped(&mut guard.tps_series, (live_tps * 10.0).round() / 10.0);
        push_capped(
            &mut guard.gpu_series,
            if gpu.available {
                gpu.utilization_pct as f64
            } else {
                0.0
            },
        );
        let vram_pct = if gpu.available && gpu.vram_total_mb > 0 {
            ((gpu.vram_used_mb as f64 * 100.0 / gpu.vram_total_mb as f64) * 10.0).round() / 10.0
        } else {
            0.0
        };
        push_capped(&mut guard.vram_series, vram_pct);
    }

    /// Incrementally reloads newly appended events from `telemetry.jsonl` starting at `prev_len`
    /// (resetting to byte 0 on file truncation), performing all blocking disk I/O outside `self.inner.lock()`.
    pub fn reload_from_disk(&self) {
        let Ok(meta) = fs::metadata(&self.telemetry_path) else {
            return;
        };
        let file_len = meta.len();

        let prev_len = {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if guard.last_file_len == Some(file_len) {
                return;
            }
            guard.last_file_len
        };

        // Seek incrementally from `prev_len` when file grew; reset to 0 on truncation/rotation.
        let start_offset = match prev_len {
            Some(prev) if file_len >= prev => prev,
            _ => 0,
        };

        let Ok(mut file) = File::open(&self.telemetry_path) else {
            return;
        };
        if start_offset > 0 && file.seek(SeekFrom::Start(start_offset)).is_err() {
            return;
        }

        let mut reader = BufReader::new(file);
        let mut cursor = start_offset;
        let mut line = String::new();
        let mut parsed: Vec<(String, TelemetryEvent)> = Vec::new();

        loop {
            line.clear();
            let Ok(bytes_read) = reader.read_line(&mut line) else {
                break;
            };
            if bytes_read == 0 {
                break;
            }
            let has_newline = line.ends_with('\n');
            let trimmed = strip_utf8_bom(&line).trim();
            if trimmed.is_empty() {
                if has_newline {
                    cursor = cursor.saturating_add(bytes_read as u64);
                }
                continue;
            }
            if let Ok(ev) = serde_json::from_str::<TelemetryEvent>(trimmed) {
                let key = format!("{}|{}|{}", ev.job_id, ev.ts, ev.mode);
                parsed.push((key, ev));
                cursor = cursor.saturating_add(bytes_read as u64);
            } else if has_newline {
                // Advance past complete malformed lines so we never re-scan them forever.
                cursor = cursor.saturating_add(bytes_read as u64);
            } else {
                // Incomplete trailing line without '\n' — leave cursor before it so next tick retries.
                break;
            }
        }

        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        for (key, ev) in parsed {
            if guard.seen_keys.insert(key) {
                guard.events.push(ev);
            }
        }
        guard.last_file_len = Some(cursor);
    }

    pub fn all_events(&self) -> Vec<TelemetryEvent> {
        self.reload_from_disk();
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.events.clone()
    }

    pub fn build_snapshot(
        &self,
        source: &str,
        server_host: &str,
        server_online: bool,
        gpu: GpuInfo,
        loaded_models: Vec<OllamaModelInfo>,
    ) -> StatsSnapshot {
        self.reload_from_disk();
        // Perform filesystem reads strictly outside `self.inner.lock()`.
        let lock_count = fs::read_dir(&self.slots_dir)
            .ok()
            .map(|rd| {
                rd.flatten()
                    .filter(|e| {
                        let name = e.file_name().to_string_lossy().to_string();
                        name.starts_with("slot-") && name.ends_with(".lock")
                    })
                    .count()
            })
            .unwrap_or(0);
        let configured_max_slots = self.resolve_configured_max_slots();

        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let now = Utc::now();

        guard
            .active_jobs
            .retain(|_, j| now.signed_duration_since(j.started_utc).num_minutes() <= 15);

        let mut active_list: Vec<ActiveJob> = guard
            .active_jobs
            .values()
            .map(|j| ActiveJob {
                job_id: j.job_id.clone(),
                slot: j.slot,
                source_host: j.source_host.clone(),
                caller: j.caller.clone(),
                caller_model: j.caller_model.clone(),
                caller_chat_id: j.caller_chat_id.clone(),
                mode: j.mode.clone(),
                summary: j.summary.clone(),
                started_utc: j.started_utc,
                elapsed_sec: now.signed_duration_since(j.started_utc).num_seconds().max(0),
                live_tps: j.live_tps,
            })
            .collect();
        active_list.sort_by_key(|j| j.slot);

        let real_events: Vec<&TelemetryEvent> =
            guard.events.iter().filter(|e| !e.synthetic).collect();
        let tps_events: Vec<&TelemetryEvent> = real_events
            .iter()
            .copied()
            .filter(|e| e.tokens_per_sec > 0.1)
            .collect();

        let tps_history: Vec<f64> = guard.tps_series.iter().copied().collect();
        let gpu_history: Vec<f64> = guard.gpu_series.iter().copied().collect();
        let vram_history: Vec<f64> = guard.vram_series.iter().copied().collect();

        let streaming_tps: f64 = active_list.iter().map(|j| j.live_tps).sum();
        let last_tps = tps_events
            .last()
            .map(|e| (e.tokens_per_sec * 10.0).round() / 10.0)
            .unwrap_or(0.0);
        let recently_active = tps_events.last().is_some_and(|e| {
            DateTime::parse_from_rfc3339(&e.ts).is_ok_and(|dt| {
                now.signed_duration_since(dt.with_timezone(&Utc))
                    .num_milliseconds()
                    <= 2500
            })
        });
        let current_tps = if streaming_tps > 0.1 {
            (streaming_tps * 10.0).round() / 10.0
        } else if recently_active {
            last_tps
        } else {
            0.0
        };
        // Weighted average throughput: sum(completion_tokens) / sum(eval_seconds),
        // avoiding short-prompt skew; falls back to per-event mean only when token counts are absent.
        let avg_tps = if !tps_events.is_empty() {
            let mut sum_tokens = 0.0f64;
            let mut sum_eval_secs = 0.0f64;
            for ev in &tps_events {
                if ev.completion_tokens > 0 && ev.tokens_per_sec > 0.05 {
                    let toks = ev.completion_tokens as f64;
                    sum_tokens += toks;
                    sum_eval_secs += toks / ev.tokens_per_sec;
                }
            }
            if sum_eval_secs > 0.001 && sum_tokens > 0.0 {
                ((sum_tokens / sum_eval_secs) * 10.0).round() / 10.0
            } else {
                let sum: f64 = tps_events.iter().map(|e| e.tokens_per_sec).sum();
                ((sum / tps_events.len() as f64) * 10.0).round() / 10.0
            }
        } else {
            0.0
        };
        let peak_ev = tps_events
            .iter()
            .map(|e| e.tokens_per_sec)
            .fold(0.0f64, f64::max);
        let peak_hist = tps_history.iter().copied().fold(0.0f64, f64::max);
        let peak_tps = (peak_ev.max(peak_hist) * 10.0).round() / 10.0;

        let today_local = now.with_timezone(&Local).date_naive();
        let mut today_saved = 0i64;
        let mut total_saved = 0i64;
        let mut total_avoided_usd = 0.0f64;
        let mut cache_hits = 0usize;
        let mut mode_map: FxHashMap<String, (usize, i64)> = FxHashMap::default();

        for ev in &real_events {
            let countable = is_countable_for_savings(ev);
            let saved = if countable {
                compute_net_cloud_tokens_saved(ev)
            } else {
                0
            };
            total_saved += saved;
            if countable {
                total_avoided_usd += ev.avoided_cloud_usd.unwrap_or(0.0).max(0.0);
            }
            if ev.cache_hit && countable {
                cache_hits += 1;
            }
            if saved > 0 {
                if let Ok(dt) = DateTime::parse_from_rfc3339(&ev.ts) {
                    if dt.with_timezone(&Local).date_naive() == today_local {
                        today_saved += saved;
                    }
                }
            }
            let m = if ev.mode.trim().is_empty() {
                "prompt".to_string()
            } else {
                ev.mode.clone()
            };
            let entry = mode_map.entry(m).or_insert((0, 0));
            entry.0 += 1;
            entry.1 += saved;
        }

        let total_calls = real_events.len();
        let hit_rate = if total_calls > 0 {
            ((cache_hits as f64 * 100.0 / total_calls as f64) * 10.0).round() / 10.0
        } else {
            0.0
        };

        let mut mode_breakdown: Vec<ModeStat> = mode_map
            .into_iter()
            .map(|(mode, (count, tokens_saved))| ModeStat {
                mode,
                count,
                tokens_saved,
            })
            .collect();
        mode_breakdown.sort_by_key(|a| std::cmp::Reverse(a.count));
        mode_breakdown.truncate(8);

        let recent_jobs: Vec<TelemetryEvent> =
            real_events.iter().rev().take(40).map(|e| (*e).clone()).collect();

        StatsSnapshot {
            generated_utc: now,
            source: source.to_string(),
            server_online,
            quiet_hours: false,
            active_locked: false,
            pid_alive: false,
            paused_for_query: false,
            server_host: server_host.to_string(),
            max_slots: configured_max_slots,
            active_slots: active_list.len().max(lock_count) as i32,
            current_tps,
            avg_tps,
            peak_tps,
            tps_history,
            gpu_history,
            vram_history,
            total_calls,
            cache_hits,
            cache_hit_rate_pct: hit_rate,
            today_tokens_saved: today_saved,
            total_tokens_saved: total_saved,
            total_avoided_cloud_usd: (total_avoided_usd * 10_000.0).round() / 10_000.0,
            gpu,
            loaded_models,
            active_jobs: active_list,
            mode_breakdown,
            recent_jobs,
            ..StatsSnapshot::default()
        }
    }

    fn resolve_configured_max_slots(&self) -> i32 {
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct SlotsOnly {
            resolved_count: Option<i64>,
            manual_count: Option<i64>,
        }
        #[derive(Deserialize)]
        struct ConfigSlotsOnly {
            slots: Option<SlotsOnly>,
        }

        let cfg_path = self.state_dir.join("oflo-config.json");
        if let Ok(raw) = fs::read_to_string(cfg_path) {
            if let Ok(cfg) = serde_json::from_str::<ConfigSlotsOnly>(strip_utf8_bom(&raw)) {
                if let Some(slots) = cfg.slots {
                    if let Some(rc) = slots.resolved_count {
                        if (1..=8).contains(&rc) {
                            return rc as i32;
                        }
                    }
                    if let Some(mc) = slots.manual_count {
                        if (1..=8).contains(&mc) {
                            return mc as i32;
                        }
                    }
                }
            }
        }
        5
    }
}

const NON_COUNTABLE_SAVINGS_MODES: &[&str] = &[
    "prompt-translator",
    "prompt_translator",
    "route",
    "routing",
    "triage-decision",
    "classify",
    "calibration",
    "health-probe",
    "auto-route",
    "project_guide",
    "project-guide",
    "graphify-enrich",
    "cues-enrich",
    "cues-sidecar",
    "graphify-index",
    "session-track",
    "self-test",
    "bench",
    "eval-ab",
];

const NON_COUNTABLE_STATUS_PATTERNS: &[&str] = &[
    "error",
    "fail",
    "fallback",
    "timeout",
    "cancel",
    "escalat",
    "oscillat",
    "stopped",
    "bypass",
    "skipped",
];

pub fn is_countable_for_savings(ev: &TelemetryEvent) -> bool {
    if ev.plugin_overhead || ev.synthetic {
        return false;
    }
    if ev.model.trim().eq_ignore_ascii_case("triage-direct") {
        return false;
    }
    let mode = ev.mode.trim().to_ascii_lowercase();
    if NON_COUNTABLE_SAVINGS_MODES.contains(&mode.as_str()) {
        return false;
    }
    let status = ev.status.trim().to_ascii_lowercase();
    if status.is_empty() {
        return true;
    }
    if NON_COUNTABLE_STATUS_PATTERNS
        .iter()
        .any(|pat| status.contains(pat))
    {
        return false;
    }
    true
}

pub fn compute_net_cloud_tokens_saved(ev: &TelemetryEvent) -> i64 {
    if !is_countable_for_savings(ev) {
        return 0;
    }
    if let Some(net) = ev.net_cloud_tokens_saved {
        return net.max(0);
    }
    let has_v2 = ev.schema_version >= 2
        || ev.unique_context_tokens.is_some()
        || ev.returned_cloud_tokens.is_some()
        || ev.raw_prompt_tokens.is_some()
        || ev.cached_kv_tokens.is_some();

    if has_v2 {
        let unique_ctx = if let Some(u) = ev.unique_context_tokens {
            u.max(0)
        } else if let Some(raw_p) = ev.raw_prompt_tokens {
            (raw_p - ev.cached_kv_tokens.unwrap_or(0).max(0)).max(0)
        } else {
            (ev.prompt_tokens - ev.cached_kv_tokens.unwrap_or(0).max(0)).max(0)
        };
        let returned = ev.returned_cloud_tokens.unwrap_or(ev.completion_tokens).max(0);
        return (unique_ctx - returned).max(0);
    }
    (ev.prompt_tokens - ev.completion_tokens.max(0)).max(0)
}

fn resolve_caller(ev: &TelemetryEvent) -> String {
    if !ev.caller_harness.trim().is_empty() {
        ev.caller_harness.trim().to_string()
    } else {
        ev.caller.trim().to_string()
    }
}

fn push_capped(q: &mut VecDeque<f64>, val: f64) {
    if q.len() >= SERIES_CAPACITY {
        q.pop_front();
    }
    q.push_back(val);
}

fn append_line_utf8(path: &Path, line: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    f.write_all(line.as_bytes())?;
    f.flush()
}

/// Returns the live host local timezone offset from UTC in seconds (zero hardcoded offsets).
pub fn local_utc_offset_sec() -> i32 {
    Local::now().offset().local_minus_utc()
}

fn default_machine_name() -> String {
    std::env::var("COMPUTERNAME")
        .or_else(|_| std::env::var("HOSTNAME"))
        .unwrap_or_else(|_| "oflo-pc".to_string())
}

#[cfg(test)]
mod a09_tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn telemetry_reload_seeks_incrementally_and_resets_on_truncation() {
        let tmp = TempDir::new().unwrap();
        let store = TelemetryStore::new(tmp.path(), None);

        let ev1 = TelemetryEvent {
            job_id: "job-1".into(),
            ts: Utc::now().to_rfc3339(),
            mode: "edit_file".into(),
            prompt_tokens: 1000,
            completion_tokens: 100,
            ..TelemetryEvent::default()
        };
        let ev2 = TelemetryEvent {
            job_id: "job-2".into(),
            ts: Utc::now().to_rfc3339(),
            mode: "edit_file".into(),
            prompt_tokens: 1200,
            completion_tokens: 120,
            ..TelemetryEvent::default()
        };
        let ev3 = TelemetryEvent {
            job_id: "job-3".into(),
            ts: Utc::now().to_rfc3339(),
            mode: "edit_file".into(),
            prompt_tokens: 900,
            completion_tokens: 80,
            ..TelemetryEvent::default()
        };

        let path = tmp.path().join("telemetry.jsonl");
        append_line_utf8(&path, &(serde_json::to_string(&ev1).unwrap() + "\n")).unwrap();
        assert_eq!(store.all_events().len(), 1);
        let len_after_1 = fs::metadata(&path).unwrap().len();
        assert_eq!(
            store.inner.lock().unwrap().last_file_len,
            Some(len_after_1)
        );

        // Append second line -> incremental seek picks up ONLY ev2
        append_line_utf8(&path, &(serde_json::to_string(&ev2).unwrap() + "\n")).unwrap();
        assert_eq!(store.all_events().len(), 2);

        // Truncate file to a single shorter event -> resets seek offset to 0 and ingests ev3
        fs::write(&path, serde_json::to_string(&ev3).unwrap() + "\n").unwrap();
        let all = store.all_events();
        assert_eq!(all.len(), 3);
        assert!(all.iter().any(|e| e.job_id == "job-3"));
    }

    #[test]
    fn cache_hit_rate_ignores_uncountable_error_events() {
        let tmp = TempDir::new().unwrap();
        let store = TelemetryStore::new(tmp.path(), None);
        store.record_finish(
            TelemetryEvent {
                job_id: "ok-hit".into(),
                ts: Utc::now().to_rfc3339(),
                mode: "files".into(),
                status: "done".into(),
                cache_hit: true,
                prompt_tokens: 100,
                completion_tokens: 10,
                ..TelemetryEvent::default()
            },
            false,
        );
        store.record_finish(
            TelemetryEvent {
                job_id: "err-hit".into(),
                ts: Utc::now().to_rfc3339(),
                mode: "files".into(),
                status: "error".into(),
                cache_hit: true,
                prompt_tokens: 100,
                completion_tokens: 10,
                ..TelemetryEvent::default()
            },
            false,
        );
        let snap = store.build_snapshot("test", "localhost", true, GpuInfo::default(), Vec::new());
        assert_eq!(snap.cache_hits, 1);
        assert_eq!(snap.total_calls, 2);
    }
}
