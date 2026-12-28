use crate::config::with_file_lock;
use crate::resilience::{read_json_or_restore_backup, CachedJsonFile};
use crate::routing_profile::TaskClass;
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const CALIBRATION_SCHEMA_VERSION: u32 = 1;
pub const DEFAULT_DECAY_GAMMA: f64 = 0.95;
pub const DEFAULT_PRIOR_STRENGTH_KAPPA: f64 = 6.0;
pub const DEFAULT_LCB_Z: f64 = 1.0;
pub const DEFAULT_OSCILLATION_WINDOW_SECS: i64 = 300;
pub const MAX_OSCILLATION_RING_LEN: usize = 8;

const CALIBRATION_FILE_NAME: &str = "routing-calibration.json";
const CALIBRATION_LOCK_NAME: &str = "routing-calibration.lock";
const OSCILLATION_FILE_NAME: &str = "routing-oscillations.json";
const OSCILLATION_LOCK_NAME: &str = "routing-oscillations.lock";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CalibrationBucket {
    pub alpha: f64,
    pub beta: f64,
    pub observations: u64,
    pub transport_errors: u64,
    pub avg_realized_saved_tokens: f64,
    pub last_updated_utc: DateTime<Utc>,
}

impl CalibrationBucket {
    pub fn from_prior(prior_p: f64, kappa: f64, now: DateTime<Utc>) -> Self {
        let p = prior_p.clamp(0.02, 0.98);
        let k = kappa.max(0.5);
        Self {
            alpha: k * p,
            beta: k * (1.0 - p),
            observations: 0,
            transport_errors: 0,
            avg_realized_saved_tokens: 0.0,
            last_updated_utc: now,
        }
    }

    pub fn posterior_mean(&self) -> f64 {
        (self.alpha / (self.alpha + self.beta).max(1e-6)).clamp(0.0, 1.0)
    }

    pub fn posterior_lcb(&self, z: f64) -> f64 {
        let mu = self.posterior_mean();
        let total = self.alpha + self.beta;
        let lcb = mu - z.max(0.0) * (mu * (1.0 - mu) / (total + 1.0)).sqrt();
        lcb.clamp(0.0, 1.0)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CalibrationSnapshot {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(default = "default_decay_gamma")]
    pub decay_gamma: f64,
    #[serde(default = "default_prior_strength_kappa")]
    pub prior_strength_kappa: f64,
    #[serde(default)]
    pub buckets: BTreeMap<String, CalibrationBucket>,
}

fn default_schema_version() -> u32 {
    CALIBRATION_SCHEMA_VERSION
}

fn default_decay_gamma() -> f64 {
    DEFAULT_DECAY_GAMMA
}

fn default_prior_strength_kappa() -> f64 {
    DEFAULT_PRIOR_STRENGTH_KAPPA
}

impl Default for CalibrationSnapshot {
    fn default() -> Self {
        Self {
            schema_version: CALIBRATION_SCHEMA_VERSION,
            decay_gamma: DEFAULT_DECAY_GAMMA,
            prior_strength_kappa: DEFAULT_PRIOR_STRENGTH_KAPPA,
            buckets: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct CalibrationStore {
    file_path: PathBuf,
    lock_path: PathBuf,
    cache: CachedJsonFile<CalibrationSnapshot>,
    decay_gamma: f64,
    prior_strength_kappa: f64,
}

impl CalibrationStore {
    pub fn new(state_dir: impl Into<PathBuf>) -> Self {
        let dir = state_dir.into();
        let file_path = dir.join(CALIBRATION_FILE_NAME);
        let cache = CachedJsonFile::new(&file_path);
        Self {
            file_path,
            lock_path: dir.join(CALIBRATION_LOCK_NAME),
            cache,
            decay_gamma: DEFAULT_DECAY_GAMMA,
            prior_strength_kappa: DEFAULT_PRIOR_STRENGTH_KAPPA,
        }
    }

    pub fn with_params(mut self, decay_gamma: f64, prior_strength_kappa: f64) -> Self {
        self.decay_gamma = decay_gamma.clamp(0.50, 0.999);
        self.prior_strength_kappa = prior_strength_kappa.clamp(0.5, 100.0);
        self
    }

    pub fn file_path(&self) -> &Path {
        &self.file_path
    }

    pub fn decay_gamma(&self) -> f64 {
        self.decay_gamma
    }

    pub fn prior_strength_kappa(&self) -> f64 {
        self.prior_strength_kappa
    }

    pub fn load_snapshot(&self) -> CalibrationSnapshot {
        self.cache.load_or_restore().unwrap_or_default()
    }

    pub fn posterior_mean_and_lcb(
        &self,
        model_fingerprint: &str,
        class: TaskClass,
        prior_p: f64,
        z: f64,
    ) -> (f64, f64, u64) {
        let fp = if model_fingerprint.is_empty() {
            "default"
        } else {
            model_fingerprint
        };
        let key = format!("{fp}::{}", class.as_str());
        let snapshot = self.load_snapshot();
        let now = Utc::now();
        let bucket = snapshot
            .buckets
            .get(&key)
            .cloned()
            .unwrap_or_else(|| CalibrationBucket::from_prior(prior_p, self.prior_strength_kappa, now));
        (bucket.posterior_mean(), bucket.posterior_lcb(z), bucket.observations)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_outcome(
        &self,
        model_fingerprint: &str,
        class: TaskClass,
        prior_p: f64,
        succeeded: bool,
        realized_saved_tokens: i64,
        prompt_tokens: u64,
        completion_tokens: u64,
        is_transport_error: bool,
    ) -> CalibrationBucket {
        self.record_outcome_at(
            model_fingerprint,
            class,
            prior_p,
            succeeded,
            realized_saved_tokens,
            prompt_tokens,
            completion_tokens,
            is_transport_error,
            Utc::now(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_outcome_at(
        &self,
        model_fingerprint: &str,
        class: TaskClass,
        prior_p: f64,
        succeeded: bool,
        realized_saved_tokens: i64,
        prompt_tokens: u64,
        completion_tokens: u64,
        is_transport_error: bool,
        now: DateTime<Utc>,
    ) -> CalibrationBucket {
        let decay_gamma = self.decay_gamma;
        let prior_strength_kappa = self.prior_strength_kappa;

        with_file_lock(&self.lock_path, || {
            let mut snapshot: CalibrationSnapshot =
                read_json_or_restore_backup(&self.file_path).unwrap_or_default();

            let fp = if model_fingerprint.is_empty() {
                "default"
            } else {
                model_fingerprint
            };
            let key = format!("{fp}::{}", class.as_str());

            let prior_bucket = snapshot
                .buckets
                .get(&key)
                .cloned()
                .unwrap_or_else(|| CalibrationBucket::from_prior(prior_p, prior_strength_kappa, now));

            let is_transport_fault =
                is_transport_error || (!succeeded && prompt_tokens == 0 && completion_tokens == 0);

            let bucket = if is_transport_fault {
                CalibrationBucket {
                    transport_errors: prior_bucket.transport_errors.saturating_add(1),
                    last_updated_utc: now,
                    ..prior_bucket
                }
            } else {
                let y = if succeeded { 1.0 } else { 0.0 };
                let p = prior_p.clamp(0.02, 0.98);
                let alpha0 = prior_strength_kappa * p;
                let beta0 = prior_strength_kappa * (1.0 - p);
                let new_alpha = decay_gamma * prior_bucket.alpha + (1.0 - decay_gamma) * alpha0 + y;
                let new_beta =
                    decay_gamma * prior_bucket.beta + (1.0 - decay_gamma) * beta0 + (1.0 - y);
                let new_obs = prior_bucket.observations.saturating_add(1);
                let saved = realized_saved_tokens.max(0) as f64;
                let new_avg = if new_obs == 1 {
                    saved
                } else {
                    0.85 * prior_bucket.avg_realized_saved_tokens + 0.15 * saved
                };
                CalibrationBucket {
                    alpha: new_alpha,
                    beta: new_beta,
                    observations: new_obs,
                    transport_errors: prior_bucket.transport_errors,
                    avg_realized_saved_tokens: new_avg,
                    last_updated_utc: now,
                }
            };

            snapshot.schema_version = CALIBRATION_SCHEMA_VERSION;
            snapshot.decay_gamma = decay_gamma;
            snapshot.prior_strength_kappa = prior_strength_kappa;
            snapshot.buckets.insert(key, bucket.clone());
            let _ = self.cache.save_with_backup(&snapshot);
            bucket
        })
    }
}

// ============================================================================
// 3-Rule Oscillation Detector (Sliding 300s Window, Ring Buffer <= 8)
// ============================================================================

/// Triggered oscillation failure mode causing automatic escalation to Cloud.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OscillationReason {
    /// File/workspace state cycled back to an earlier hash (`A -> B -> A`).
    StatePingPong,
    /// Same normalized error signature repeated within the sliding window.
    IdenticalErrorRepeat,
    /// Excessive cumulative patch churn across repeated edits in the window.
    HighPatchChurn,
}

impl OscillationReason {
    pub fn as_str(self) -> &'static str {
        match self {
            OscillationReason::StatePingPong => "state_ping_pong",
            OscillationReason::IdenticalErrorRepeat => "identical_error_repeat",
            OscillationReason::HighPatchChurn => "high_patch_churn",
        }
    }
}

impl std::fmt::Display for OscillationReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Single step recorded in the bounded ring buffer (`<= 8` samples, `300s` sliding window).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OscillationSample {
    pub ts_utc: DateTime<Utc>,
    #[serde(default)]
    pub state_hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_signature: Option<String>,
    #[serde(default)]
    pub lines_changed: usize,
}

/// Per-(chat, key) bounded oscillation ring buffer persisted inside `EscalationTracker` or standalone.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OscillationHistory {
    #[serde(default)]
    pub samples: Vec<OscillationSample>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triggered: Option<OscillationReason>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_updated_utc: Option<DateTime<Utc>>,
}

impl OscillationHistory {
    pub fn prune(&mut self, now: DateTime<Utc>, window_secs: i64) {
        let cutoff = now - Duration::seconds(window_secs.max(1));
        self.samples.retain(|s| s.ts_utc >= cutoff);
        if self.samples.len() > MAX_OSCILLATION_RING_LEN {
            let excess = self.samples.len() - MAX_OSCILLATION_RING_LEN;
            self.samples.drain(0..excess);
        }
        if self.samples.is_empty() {
            self.triggered = None;
        }
    }

    pub fn push_and_evaluate(
        &mut self,
        sample: OscillationSample,
        now: DateTime<Utc>,
        window_secs: i64,
    ) -> Option<OscillationReason> {
        self.prune(now, window_secs);
        self.samples.push(sample);
        if self.samples.len() > MAX_OSCILLATION_RING_LEN {
            let excess = self.samples.len() - MAX_OSCILLATION_RING_LEN;
            self.samples.drain(0..excess);
        }
        self.last_updated_utc = Some(now);
        let reason = evaluate_oscillation_samples(&self.samples, now, window_secs);
        if reason.is_some() {
            self.triggered = reason;
        }
        self.triggered
    }

    pub fn active_reason(&self, now: DateTime<Utc>, window_secs: i64) -> Option<OscillationReason> {
        let cutoff = now - Duration::seconds(window_secs.max(1));
        if let Some(last) = self.last_updated_utc {
            if last < cutoff {
                return None;
            }
        }
        evaluate_oscillation_samples(&self.samples, now, window_secs)
    }
}

/// Pure 3-rule oscillation evaluator over a slice of samples within `window_secs` (default 300s).
pub fn evaluate_oscillation_samples(
    samples: &[OscillationSample],
    now: DateTime<Utc>,
    window_secs: i64,
) -> Option<OscillationReason> {
    let cutoff = now - Duration::seconds(window_secs.max(1));
    let recent: Vec<&OscillationSample> = samples.iter().filter(|s| s.ts_utc >= cutoff).collect();
    if recent.len() < 2 {
        return None;
    }

    // Rule 1: StatePingPong (A -> B -> A cycle on non-empty state_hash)
    if recent.len() >= 3 {
        for i in 0..recent.len() {
            let h_i = recent[i].state_hash.trim();
            if h_i.is_empty() {
                continue;
            }
            for k in (i + 2)..recent.len() {
                let h_k = recent[k].state_hash.trim();
                if h_i == h_k {
                    let saw_different_between = recent[(i + 1)..k]
                        .iter()
                        .any(|m| !m.state_hash.trim().is_empty() && m.state_hash.trim() != h_i);
                    if saw_different_between {
                        return Some(OscillationReason::StatePingPong);
                    }
                }
            }
        }
    }

    // Rule 2: IdenticalErrorRepeat (same non-empty normalized error signature >= 2 times)
    let mut err_counts: BTreeMap<String, usize> = BTreeMap::new();
    for s in &recent {
        if let Some(ref sig) = s.error_signature {
            let norm = sig.trim().to_ascii_lowercase();
            if !norm.is_empty() {
                let c = err_counts.entry(norm).or_insert(0);
                *c += 1;
                if *c >= 2 {
                    return Some(OscillationReason::IdenticalErrorRepeat);
                }
            }
        }
    }

    // Rule 3: HighPatchChurn (>=3 edits with >=120 cumulative lines changed, OR >=4 edits with >=80 lines)
    let edit_steps = recent.iter().filter(|s| s.lines_changed > 0).count();
    let total_lines: usize = recent.iter().map(|s| s.lines_changed).sum();
    if (edit_steps >= 3 && total_lines >= 120) || (edit_steps >= 4 && total_lines >= 80) {
        return Some(OscillationReason::HighPatchChurn);
    }

    None
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct OscillationStoreFile {
    #[serde(default)]
    entries: BTreeMap<String, OscillationHistory>,
}

fn oscillation_composite_key(chat_id: &str, key: &str) -> String {
    let norm_chat = {
        let c = chat_id.trim().to_ascii_lowercase();
        if c.is_empty() {
            "global".to_string()
        } else {
            c
        }
    };
    let norm_key = key.trim().replace('\\', "/").to_ascii_lowercase();
    format!("{norm_chat}::{norm_key}")
}

/// Standalone cross-process-locked file-backed 3-rule `OscillationDetector`.
#[derive(Debug, Clone)]
pub struct OscillationDetector {
    file_path: PathBuf,
    lock_path: PathBuf,
    cache: CachedJsonFile<OscillationStoreFile>,
    window_secs: i64,
}

impl OscillationDetector {
    pub fn new(state_dir: impl Into<PathBuf>) -> Self {
        let dir = state_dir.into();
        let file_path = dir.join(OSCILLATION_FILE_NAME);
        let cache = CachedJsonFile::new(&file_path);
        Self {
            file_path,
            lock_path: dir.join(OSCILLATION_LOCK_NAME),
            cache,
            window_secs: DEFAULT_OSCILLATION_WINDOW_SECS,
        }
    }

    pub fn with_window_secs(mut self, window_secs: i64) -> Self {
        self.window_secs = window_secs.max(1);
        self
    }

    pub fn file_path(&self) -> &Path {
        &self.file_path
    }

    pub fn record_step(
        &self,
        chat_id: &str,
        key: &str,
        state_hash: &str,
        error_signature: Option<&str>,
        lines_changed: usize,
    ) -> Option<OscillationReason> {
        self.record_step_at(
            chat_id,
            key,
            state_hash,
            error_signature,
            lines_changed,
            Utc::now(),
        )
    }

    pub fn record_step_at(
        &self,
        chat_id: &str,
        key: &str,
        state_hash: &str,
        error_signature: Option<&str>,
        lines_changed: usize,
        now: DateTime<Utc>,
    ) -> Option<OscillationReason> {
        with_file_lock(&self.lock_path, || {
            let mut store = self.load_fresh_under_lock();
            for h in store.entries.values_mut() {
                h.prune(now, self.window_secs);
            }
            store.entries.retain(|_, h| !h.samples.is_empty());

            let composite = oscillation_composite_key(chat_id, key);
            let hist = store.entries.entry(composite).or_default();
            let sample = OscillationSample {
                ts_utc: now,
                state_hash: state_hash.trim().to_string(),
                error_signature: error_signature
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
                lines_changed,
            };
            let reason = hist.push_and_evaluate(sample, now, self.window_secs);
            self.save_unlocked(&store);
            reason
        })
    }

    pub fn active_oscillation(&self, chat_id: &str, key: &str) -> Option<OscillationReason> {
        self.active_oscillation_at(chat_id, key, Utc::now())
    }

    pub fn active_oscillation_at(
        &self,
        chat_id: &str,
        key: &str,
        now: DateTime<Utc>,
    ) -> Option<OscillationReason> {
        let store = self.load_unlocked();
        let composite = oscillation_composite_key(chat_id, key);
        store
            .entries
            .get(&composite)
            .and_then(|h| h.active_reason(now, self.window_secs))
    }

    pub fn clear(&self, chat_id: &str, key: &str) {
        with_file_lock(&self.lock_path, || {
            let mut store = self.load_fresh_under_lock();
            let composite = oscillation_composite_key(chat_id, key);
            if store.entries.remove(&composite).is_some() {
                self.save_unlocked(&store);
            }
        });
    }

    fn load_unlocked(&self) -> OscillationStoreFile {
        self.cache.load_or_restore().unwrap_or_default()
    }

    fn load_fresh_under_lock(&self) -> OscillationStoreFile {
        read_json_or_restore_backup(&self.file_path).unwrap_or_default()
    }

    fn save_unlocked(&self, store: &OscillationStoreFile) {
        let _ = self.cache.save_with_backup(store);
    }
}

#[cfg(test)]
mod a09_tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn calibration_store_caches_and_recovers_from_bom_or_corrupt_primary() {
        let tmp = TempDir::new().unwrap();
        let store = CalibrationStore::new(tmp.path());
        let t0 = Utc::now();

        // Two outcomes so v1 rotates to .bak
        store.record_outcome_at("fp-1", TaskClass::LocalizedVerifiedEdit, 0.8, true, 500, 100, 50, false, t0);
        store.record_outcome_at("fp-1", TaskClass::LocalizedVerifiedEdit, 0.8, true, 600, 120, 60, false, t0);

        let snap = store.load_snapshot();
        assert_eq!(snap.buckets["fp-1::localized_verified_edit"].observations, 2);

        // Corrupt primary -> restores .bak (1 observation) cleanly
        fs::write(store.file_path(), "{corrupt-calibration").unwrap();
        let restored = store.load_snapshot();
        assert_eq!(restored.buckets["fp-1::localized_verified_edit"].observations, 1);

        // UTF-8 BOM-prefixed file loads cleanly
        let raw = fs::read_to_string(store.file_path()).unwrap();
        fs::write(store.file_path(), format!("\u{feff}{raw}")).unwrap();
        let bom_snap = store.load_snapshot();
        assert_eq!(bom_snap.buckets["fp-1::localized_verified_edit"].observations, 1);
    }
}
