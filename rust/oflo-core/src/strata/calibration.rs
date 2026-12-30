//! Closed-loop EWMA calibration store with strict anomaly isolation and bounded
//! `±0.05` `moe_cache_cpu_share` hill-climbing applied only on natural cold-start boundaries.

use crate::resilience::{
    is_valid_json_bytes, read_json_or_restore_backup, write_atomic_with_backup,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// On-disk schema version for `strata-calibration.json`.
pub const CALIBRATION_SCHEMA_VERSION: u32 = 2;
/// Maximum persisted OOM backoff step before locking onto the conservative stock VRAM floor.
pub const MAX_OOM_BACKOFF_STEP: u32 = 3;

const CALIBRATION_FILENAME: &str = "strata-calibration.json";
const EWMA_ALPHA: f64 = 0.25;
const MIN_PREDICTED_TOKENS: u32 = 16;
const CPU_SHARE_MIN: f32 = 0.15;
const CPU_SHARE_MAX: f32 = 0.85;
const CPU_SHARE_STEP: f32 = 0.05;

/// Deterministic 64-bit FNV-1a hash helper for compact `Copy` telemetry keys.
pub fn fnv1a_hash_str(input: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in input.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Compact `Copy` sample emitted from `jstack-router`'s non-blocking `/metrics` scraper.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StrataTelemetrySample {
    pub model_fingerprint_hash: u64,
    pub topology_fingerprint_hash: u64,
    pub predicted_tokens: u32,
    pub decode_tok_per_sec: f64,
    pub prompt_tok_per_sec: f64,
    pub cpu_share_used: f32,
    /// Native Prometheus MoE cache hit rate in `[0.0, 1.0]`, or negative / NaN when unavailable.
    pub moe_cache_hit_rate: f64,
    pub http_status: u16,
    pub timed_out: bool,
}

/// Per-(model, topology) calibrated EWMA throughput, empirical VRAM reserve floor,
/// measured NVMe DirectIO speed, speculative acceptance rate, and next cold-start `moe_cache_cpu_share`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StrataCalibrationEntry {
    pub key: String,
    pub sample_count: u64,
    pub ewma_decode_tps: f64,
    pub ewma_prompt_tps: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ewma_vram_hit_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibrated_zipf_s: Option<f64>,
    pub last_cpu_share: f32,
    pub best_cpu_share: f32,
    pub best_decode_tps: f64,
    pub next_cpu_share: f32,
    pub hill_climb_direction: i8,
    pub last_updated_unix_sec: u64,
    /// Empirical per-device VRAM reserve floor (MiB), indexed by `[CUDA0, RPC0, RPC1, ...]`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub safe_vram_reserve_mb_per_dev: Vec<u64>,
    /// Persisted OOM backoff step (`0` = tight 92–94% pack, `1..=2` = stepped reserve, `3` = conservative floor).
    #[serde(default)]
    pub oom_backoff_step: u32,
    /// Live measured NVMe DirectIO throughput (GB/s) observed during MoE uploads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_nvme_dio_gbps: Option<f64>,
    /// Measured QD=16 overlapped DirectIO drive benchmark throughput (GB/s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_nvme_qd16_gbps: Option<f64>,
    /// Live EWMA speculative decoding acceptance rate in `[0.0, 1.0]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_spec_accept_rate: Option<f64>,
}

/// Inverts the Zipf harmonic ratio `H(cache_slots, s) / H(total_experts, s) == observed_hit_rate`
/// via bounded bisection in `[0.40, 1.80]`. Returns `None` for degenerate inputs.
pub fn invert_zipf_s(
    observed_hit_rate: f64,
    cache_fraction: f64,
    total_experts: u32,
) -> Option<f64> {
    if !observed_hit_rate.is_finite()
        || !cache_fraction.is_finite()
        || total_experts < 4
        || cache_fraction <= 0.01
        || cache_fraction >= 0.99
        || observed_hit_rate <= 0.01
        || observed_hit_rate >= 0.995
    {
        return None;
    }
    let n = total_experts as f64;
    let k = (n * cache_fraction).clamp(1.0, n - 0.5);
    let mut lo = 0.40_f64;
    let mut hi = 1.80_f64;
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        let denom = crate::strata::roofline::zipf_harmonic(n, mid);
        let hit = if denom > 0.0 {
            crate::strata::roofline::zipf_harmonic(k, mid) / denom
        } else {
            cache_fraction
        };
        if hit < observed_hit_rate {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(((lo + hi) * 0.5 * 1000.0).round() / 1000.0)
}

/// Persistent atomic store serialized to `<state_dir>/strata-calibration.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StrataCalibrationStore {
    pub schema_version: u32,
    #[serde(default)]
    pub entries: BTreeMap<String, StrataCalibrationEntry>,
}

impl Default for StrataCalibrationStore {
    fn default() -> Self {
        Self::new()
    }
}

impl StrataCalibrationStore {
    pub fn new() -> Self {
        Self {
            schema_version: CALIBRATION_SCHEMA_VERSION,
            entries: BTreeMap::new(),
        }
    }

    pub fn store_path(state_dir: &Path) -> PathBuf {
        state_dir.join(CALIBRATION_FILENAME)
    }

    pub fn entry_key(model_fingerprint_hash: u64, topology_fingerprint_hash: u64) -> String {
        format!("{model_fingerprint_hash:016x}:{topology_fingerprint_hash:016x}")
    }

    pub fn get(
        &self,
        model_fingerprint_hash: u64,
        topology_fingerprint_hash: u64,
    ) -> Option<&StrataCalibrationEntry> {
        let key = Self::entry_key(model_fingerprint_hash, topology_fingerprint_hash);
        self.entries.get(&key)
    }

    pub fn get_by_key(&self, key: &str) -> Option<&StrataCalibrationEntry> {
        self.entries.get(key)
    }

    /// Loads `strata-calibration.json` with automatic `.bak` restore and Schema v1 -> v2 migration.
    pub fn load(state_dir: &Path) -> Self {
        let path = Self::store_path(state_dir);
        match read_json_or_restore_backup::<Self>(&path) {
            Some(mut store)
                if store.schema_version == 1
                    || store.schema_version == CALIBRATION_SCHEMA_VERSION =>
            {
                store.schema_version = CALIBRATION_SCHEMA_VERSION;
                store
            }
            _ => Self::new(),
        }
    }

    /// Atomically writes `strata-calibration.json` with backup rotation via `resilience`.
    pub fn save(&self, state_dir: &Path) -> io::Result<Option<PathBuf>> {
        let path = Self::store_path(state_dir);
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
        let payload = format!("{json}\n");
        write_atomic_with_backup(&path, payload.as_bytes(), is_valid_json_bytes)
    }

    /// Records a telemetry sample if and only if it passes strict anomaly isolation:
    /// rejects timeouts, HTTP `>= 400` errors, short bursts (`predicted_tokens < 16`), and
    /// non-finite/non-positive throughput readings.
    ///
    /// Returns `true` if the sample updated the store, `false` if filtered out.
    pub fn record_sample(&mut self, sample: StrataTelemetrySample) -> bool {
        if sample.timed_out
            || sample.http_status >= 400
            || sample.predicted_tokens < MIN_PREDICTED_TOKENS
            || !sample.decode_tok_per_sec.is_finite()
            || sample.decode_tok_per_sec <= 0.0
        {
            return false;
        }

        let key = Self::entry_key(
            sample.model_fingerprint_hash,
            sample.topology_fingerprint_hash,
        );
        let now_sec = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let clamped_share = if sample.cpu_share_used.is_finite() {
            sample.cpu_share_used.clamp(CPU_SHARE_MIN, CPU_SHARE_MAX)
        } else {
            0.50
        };
        let valid_prompt =
            sample.prompt_tok_per_sec.is_finite() && sample.prompt_tok_per_sec > 0.0;
        let valid_hit = sample.moe_cache_hit_rate.is_finite()
            && (0.0..=1.0).contains(&sample.moe_cache_hit_rate);

        match self.entries.get_mut(&key) {
            None => {
                let dir: i8 = if clamped_share + CPU_SHARE_STEP <= CPU_SHARE_MAX {
                    1
                } else {
                    -1
                };
                let next_share = round_two_decimals(
                    (clamped_share + (dir as f32) * CPU_SHARE_STEP)
                        .clamp(CPU_SHARE_MIN, CPU_SHARE_MAX),
                );
                self.entries.insert(
                    key.clone(),
                    StrataCalibrationEntry {
                        key,
                        sample_count: 1,
                        ewma_decode_tps: sample.decode_tok_per_sec,
                        ewma_prompt_tps: if valid_prompt {
                            sample.prompt_tok_per_sec
                        } else {
                            0.0
                        },
                        ewma_vram_hit_rate: if valid_hit {
                            Some(sample.moe_cache_hit_rate)
                        } else {
                            None
                        },
                        calibrated_zipf_s: None,
                        last_cpu_share: clamped_share,
                        best_cpu_share: clamped_share,
                        best_decode_tps: sample.decode_tok_per_sec,
                        next_cpu_share: next_share,
                        hill_climb_direction: dir,
                        last_updated_unix_sec: now_sec,
                        safe_vram_reserve_mb_per_dev: Vec::new(),
                        oom_backoff_step: 0,
                        measured_nvme_dio_gbps: None,
                        measured_nvme_qd16_gbps: None,
                        measured_spec_accept_rate: None,
                    },
                );
            }
            Some(entry) => {
                entry.sample_count = entry.sample_count.saturating_add(1);
                entry.ewma_decode_tps = EWMA_ALPHA * sample.decode_tok_per_sec
                    + (1.0 - EWMA_ALPHA) * entry.ewma_decode_tps;
                if valid_prompt {
                    entry.ewma_prompt_tps = if entry.ewma_prompt_tps > 0.0 {
                        EWMA_ALPHA * sample.prompt_tok_per_sec
                            + (1.0 - EWMA_ALPHA) * entry.ewma_prompt_tps
                    } else {
                        sample.prompt_tok_per_sec
                    };
                }
                if valid_hit {
                    entry.ewma_vram_hit_rate = Some(match entry.ewma_vram_hit_rate {
                        Some(prev) => EWMA_ALPHA * sample.moe_cache_hit_rate + (1.0 - EWMA_ALPHA) * prev,
                        None => sample.moe_cache_hit_rate,
                    });
                }

                // Bounded ±0.05 hill-climb for the next natural cold-start boundary.
                let improved = entry.ewma_decode_tps > entry.best_decode_tps * 1.005;
                let regressed = entry.ewma_decode_tps < entry.best_decode_tps * 0.99;

                if improved {
                    entry.best_decode_tps = entry.ewma_decode_tps;
                    entry.best_cpu_share = clamped_share;
                    let mut dir = if entry.hill_climb_direction == 0 {
                        1
                    } else {
                        entry.hill_climb_direction
                    };
                    let mut candidate = clamped_share + (dir as f32) * CPU_SHARE_STEP;
                    if !(CPU_SHARE_MIN..=CPU_SHARE_MAX).contains(&candidate) {
                        dir = -dir;
                        candidate = clamped_share + (dir as f32) * CPU_SHARE_STEP;
                    }
                    entry.hill_climb_direction = dir;
                    entry.next_cpu_share =
                        round_two_decimals(candidate.clamp(CPU_SHARE_MIN, CPU_SHARE_MAX));
                } else if regressed {
                    let dir = if entry.hill_climb_direction >= 0 { -1 } else { 1 };
                    entry.hill_climb_direction = dir;
                    let delta = (entry.best_cpu_share - clamped_share)
                        .clamp(-CPU_SHARE_STEP, CPU_SHARE_STEP);
                    let target = if delta.abs() > 0.005 {
                        clamped_share + delta
                    } else {
                        clamped_share + (dir as f32) * CPU_SHARE_STEP
                    };
                    entry.next_cpu_share =
                        round_two_decimals(target.clamp(CPU_SHARE_MIN, CPU_SHARE_MAX));
                } else {
                    let dir = if entry.hill_climb_direction == 0 {
                        1
                    } else {
                        entry.hill_climb_direction
                    };
                    let target = (entry.best_cpu_share
                        + (clamped_share - entry.best_cpu_share)
                            .clamp(-CPU_SHARE_STEP, CPU_SHARE_STEP))
                    .clamp(clamped_share - CPU_SHARE_STEP, clamped_share + CPU_SHARE_STEP);
                    entry.hill_climb_direction = dir;
                    entry.next_cpu_share =
                        round_two_decimals(target.clamp(CPU_SHARE_MIN, CPU_SHARE_MAX));
                }

                entry.last_cpu_share = clamped_share;
                entry.last_updated_unix_sec = now_sec;
            }
        }
        true
    }

    /// Persists a bounded OOM backoff step (`0 -> 1 -> 2 -> 3`) and optional per-device reserve floor
    /// so repeated starts converge immediately without crash-looping.
    pub fn record_oom_backoff(
        &mut self,
        model_fingerprint_hash: u64,
        topology_fingerprint_hash: u64,
        dev_index: Option<usize>,
        floor_reserve_mb: Option<u64>,
    ) -> u32 {
        let key = Self::entry_key(model_fingerprint_hash, topology_fingerprint_hash);
        let now_sec = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let entry = self
            .entries
            .entry(key.clone())
            .or_insert_with(|| StrataCalibrationEntry {
                key,
                sample_count: 0,
                ewma_decode_tps: 0.0,
                ewma_prompt_tps: 0.0,
                ewma_vram_hit_rate: None,
                calibrated_zipf_s: None,
                last_cpu_share: 0.35,
                best_cpu_share: 0.35,
                best_decode_tps: 0.0,
                next_cpu_share: 0.35,
                hill_climb_direction: 1,
                last_updated_unix_sec: now_sec,
                safe_vram_reserve_mb_per_dev: Vec::new(),
                oom_backoff_step: 0,
                measured_nvme_dio_gbps: None,
                measured_nvme_qd16_gbps: None,
                measured_spec_accept_rate: None,
            });
        entry.oom_backoff_step = entry
            .oom_backoff_step
            .saturating_add(1)
            .min(MAX_OOM_BACKOFF_STEP);
        if let (Some(idx), Some(floor_mb)) = (dev_index, floor_reserve_mb) {
            if entry.safe_vram_reserve_mb_per_dev.len() <= idx {
                entry.safe_vram_reserve_mb_per_dev.resize(idx + 1, 0);
            }
            entry.safe_vram_reserve_mb_per_dev[idx] =
                entry.safe_vram_reserve_mb_per_dev[idx].max(floor_mb);
        }
        entry.last_updated_unix_sec = now_sec;
        entry.oom_backoff_step
    }

    /// Updates empirical DirectIO throughput, speculative accept rate, and inverted Zipf `s`
    /// on an existing or newly initialized calibration entry.
    #[allow(clippy::too_many_arguments)]
    pub fn record_runtime_observations(
        &mut self,
        model_fingerprint_hash: u64,
        topology_fingerprint_hash: u64,
        nvme_dio_gbps: Option<f64>,
        nvme_qd16_gbps: Option<f64>,
        spec_accept_rate: Option<f64>,
        cache_fraction: Option<f64>,
        total_experts: Option<u32>,
    ) {
        let key = Self::entry_key(model_fingerprint_hash, topology_fingerprint_hash);
        let now_sec = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let entry = self
            .entries
            .entry(key.clone())
            .or_insert_with(|| StrataCalibrationEntry {
                key,
                sample_count: 0,
                ewma_decode_tps: 0.0,
                ewma_prompt_tps: 0.0,
                ewma_vram_hit_rate: None,
                calibrated_zipf_s: None,
                last_cpu_share: 0.35,
                best_cpu_share: 0.35,
                best_decode_tps: 0.0,
                next_cpu_share: 0.35,
                hill_climb_direction: 1,
                last_updated_unix_sec: now_sec,
                safe_vram_reserve_mb_per_dev: Vec::new(),
                oom_backoff_step: 0,
                measured_nvme_dio_gbps: None,
                measured_nvme_qd16_gbps: None,
                measured_spec_accept_rate: None,
            });
        if let Some(v) = nvme_dio_gbps.filter(|v| v.is_finite() && *v > 0.05) {
            entry.measured_nvme_dio_gbps = Some(match entry.measured_nvme_dio_gbps {
                Some(prev) => EWMA_ALPHA * v + (1.0 - EWMA_ALPHA) * prev,
                None => v,
            });
        }
        if let Some(v) = nvme_qd16_gbps.filter(|v| v.is_finite() && *v > 0.05) {
            entry.measured_nvme_qd16_gbps = Some(v);
        }
        if let Some(v) = spec_accept_rate.filter(|v| v.is_finite() && (0.0..=1.0).contains(v)) {
            entry.measured_spec_accept_rate = Some(match entry.measured_spec_accept_rate {
                Some(prev) => EWMA_ALPHA * v + (1.0 - EWMA_ALPHA) * prev,
                None => v,
            });
        }
        if let (Some(hit), Some(frac), Some(n_exp)) =
            (entry.ewma_vram_hit_rate, cache_fraction, total_experts)
        {
            if let Some(z) = invert_zipf_s(hit, frac, n_exp) {
                entry.calibrated_zipf_s = Some(match entry.calibrated_zipf_s {
                    Some(prev) => EWMA_ALPHA * z + (1.0 - EWMA_ALPHA) * prev,
                    None => z,
                });
            }
        }
        entry.last_updated_unix_sec = now_sec;
    }
}

fn round_two_decimals(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn sample(
        decode_tps: f64,
        cpu_share: f32,
        predicted_tokens: u32,
        http_status: u16,
        timed_out: bool,
    ) -> StrataTelemetrySample {
        StrataTelemetrySample {
            model_fingerprint_hash: fnv1a_hash_str("deepseek-v4.1-flash-1214:ud-iq1_s"),
            topology_fingerprint_hash: fnv1a_hash_str("server24-host16"),
            predicted_tokens,
            decode_tok_per_sec: decode_tps,
            prompt_tok_per_sec: 400.0,
            cpu_share_used: cpu_share,
            moe_cache_hit_rate: 0.62,
            http_status,
            timed_out,
        }
    }

    #[test]
    fn telemetry_sample_is_copy_and_filters_timeouts_5xx_and_short_bursts() {
        let mut store = StrataCalibrationStore::new();
        let s_timeout = sample(1.2, 0.52, 64, 200, true);
        let s_copy = s_timeout; // compile-time proof of Copy
        assert!(!store.record_sample(s_copy));
        assert!(!store.record_sample(sample(15.0, 0.52, 64, 503, false)));
        assert!(!store.record_sample(sample(15.0, 0.52, 64, 429, false)));
        assert!(!store.record_sample(sample(15.0, 0.52, 15, 200, false)));
        assert!(!store.record_sample(sample(0.0, 0.52, 64, 200, false)));
        assert!(!store.record_sample(sample(f64::NAN, 0.52, 64, 200, false)));
        assert!(store.entries.is_empty());

        assert!(store.record_sample(sample(24.0, 0.52, 16, 200, false)));
        assert_eq!(store.entries.len(), 1);
    }

    #[test]
    fn calibration_ewma_and_bounded_hill_climb_respect_bounds_and_atomic_roundtrip() {
        let mut store = StrataCalibrationStore::new();
        let mh = fnv1a_hash_str("deepseek-v4.1-flash-1214:ud-iq1_s");
        let th = fnv1a_hash_str("server24-host16");

        assert!(store.record_sample(sample(20.0, 0.52, 128, 200, false)));
        let e1 = store.get(mh, th).unwrap().clone();
        assert_eq!(e1.sample_count, 1);
        assert!((e1.ewma_decode_tps - 20.0).abs() < 1e-6);
        assert!((e1.next_cpu_share - 0.57).abs() < 1e-4);

        // Faster run at 0.57 -> climbs again by at most +0.05
        assert!(store.record_sample(sample(26.0, e1.next_cpu_share, 128, 200, false)));
        let e2 = store.get(mh, th).unwrap().clone();
        assert_eq!(e2.sample_count, 2);
        // EWMA: 0.25 * 26.0 + 0.75 * 20.0 = 21.5
        assert!((e2.ewma_decode_tps - 21.5).abs() < 1e-6);
        assert!((e2.next_cpu_share - e1.next_cpu_share).abs() <= 0.050_1);
        assert!((0.15..=0.85).contains(&e2.next_cpu_share));

        // Regressing run near upper clamp reverses direction and stays in [0.15, 0.85]
        assert!(store.record_sample(sample(10.0, 0.85, 128, 200, false)));
        let e3 = store.get(mh, th).unwrap().clone();
        assert!((0.15..=0.85).contains(&e3.next_cpu_share));
        assert!((e3.next_cpu_share - 0.85).abs() <= 0.050_1);
        assert!(e3.next_cpu_share < 0.85);

        // Atomic disk roundtrip via resilience
        let dir = TempDir::new().unwrap();
        store.save(dir.path()).unwrap();
        let reloaded = StrataCalibrationStore::load(dir.path());
        assert_eq!(reloaded, store);
    }

    #[test]
    fn schema_v1_migrates_to_v2_and_oom_backoff_and_zipf_inversion_converge() {
        let dir = TempDir::new().unwrap();
        // Write a legacy Schema v1 file on disk and verify automatic migration to v2.
        let legacy_json = r#"{
  "schemaVersion": 1,
  "entries": {
    "0000000000000001:0000000000000002": {
      "key": "0000000000000001:0000000000000002",
      "sampleCount": 4,
      "ewmaDecodeTps": 12.5,
      "ewmaPromptTps": 210.0,
      "ewmaVramHitRate": 0.47,
      "lastCpuShare": 0.35,
      "bestCpuShare": 0.35,
      "bestDecodeTps": 12.5,
      "nextCpuShare": 0.40,
      "hillClimbDirection": 1,
      "lastUpdatedUnixSec": 1700000000
    }
  }
}"#;
        std::fs::write(StrataCalibrationStore::store_path(dir.path()), legacy_json).unwrap();
        let mut migrated = StrataCalibrationStore::load(dir.path());
        assert_eq!(migrated.schema_version, CALIBRATION_SCHEMA_VERSION);
        let entry = migrated
            .get_by_key("0000000000000001:0000000000000002")
            .expect("v1 entry must survive migration");
        assert_eq!(entry.oom_backoff_step, 0);

        // OOM backoff steps monotonically 0 -> 1 -> 2 -> 3 and caps at MAX_OOM_BACKOFF_STEP.
        let mh = fnv1a_hash_str("model-a");
        let th = fnv1a_hash_str("topo-a");
        assert_eq!(migrated.record_oom_backoff(mh, th, Some(0), Some(1800)), 1);
        assert_eq!(migrated.record_oom_backoff(mh, th, Some(0), Some(2400)), 2);
        assert_eq!(migrated.record_oom_backoff(mh, th, Some(1), Some(2200)), 3);
        assert_eq!(migrated.record_oom_backoff(mh, th, Some(0), None), 3);
        let e = migrated.get(mh, th).unwrap();
        assert_eq!(e.safe_vram_reserve_mb_per_dev, vec![2400, 2200]);

        // Zipf s inversion recovers higher skew for higher hit rate at fixed cache fraction.
        let s_low = invert_zipf_s(0.25, 0.12, 256).expect("valid low skew");
        let s_high = invert_zipf_s(0.65, 0.12, 256).expect("valid high skew");
        assert!(s_high > s_low, "expected s_high ({s_high}) > s_low ({s_low})");
    }
}
