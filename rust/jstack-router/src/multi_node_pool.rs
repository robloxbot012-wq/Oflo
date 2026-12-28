//! Dual-mode multi-node cluster inference slot pool for `jstack-router`.
//!
//! Responsibilities:
//! - Atomic backend pool updates (`POST /internal/cluster/backends`) without interrupting
//!   in-flight streams.
//! - Weighted least-loaded backend selection across `primary` + all healthy `workers`
//!   with sticky `X-Aide-Prefix-Hash` affinity across `(node_id, id_slot)`.
//! - Worker `Authorization: Bearer <authToken>` forwarding.
//! - Pre-first-token transparent retry onto `primary` on remote worker connect/5xx/timeout/empty-EOF
//!   errors with instant circuit-open degradation (0 dropped HTTP requests).
//! - Post-first-token hard disconnect handling: clean structured SSE/NDJSON error termination
//!   + immediate backend eviction/degradation so the next request routes cleanly to `primary`.
//! - Bounded 15-second (`15_000 ms`) `rpcReconfiguring` hold queue that wakes all waiting
//!   requests immediately when `rpcReconfiguring` transitions from `true` -> `false`.

use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use oflo_core::{
    compute_effective_army_capacity, ArmyConfig, BackpressureGate, BackpressureState, EngineKind,
    ModelTier, NodeCapabilitySnapshot, ResolvedMemoryTier,
};
use reqwest::header::{HeaderMap as ReqwestHeaderMap, AUTHORIZATION};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::{HashMap, HashSet},
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokio::sync::{watch, Notify};

pub const DEFAULT_RECONFIG_HOLD_TIMEOUT: Duration = Duration::from_millis(15_000);
pub const MAX_HOLD_QUEUE_DEPTH: usize = 256;
pub const DEFAULT_CIRCUIT_COOLDOWN: Duration = Duration::from_secs(30);
pub const DEFAULT_WORKER_FIRST_BYTE_TIMEOUT: Duration = Duration::from_secs(20);
const MAX_PREFIX_AFFINITY_ENTRIES: usize = 2048;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolMode {
    #[default]
    Solo,
    WiredRpc,
    SpeculativeDraft,
    ParallelSlots,
    Hybrid,
}

fn default_weight() -> f64 {
    1.0
}

fn default_link_class() -> String {
    "lan".to_string()
}

fn default_one_u32() -> u32 {
    1
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BackendSpec {
    pub node_id: String,
    pub base_url: String,
    pub max_slots: usize,
    #[serde(default = "default_weight")]
    pub weight: f64,
    #[serde(default)]
    pub auth_token: Option<String>,
    #[serde(default = "default_link_class")]
    pub link_class: String,
    #[serde(default)]
    pub engine_kind: EngineKind,
    #[serde(default)]
    pub model_id: String,
    #[serde(default)]
    pub tier: ModelTier,
    #[serde(default = "default_one_u32")]
    pub mgpu_device_count: u32,
    #[serde(default)]
    pub kv_occupancy_pct: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_free_mb: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClusterBackendsUpdate {
    pub cluster_epoch: u64,
    #[serde(default)]
    pub pool_mode: PoolMode,
    #[serde(default)]
    pub rpc_reconfiguring: bool,
    #[serde(default)]
    pub rpc_reconfig_hold_timeout_ms: Option<u64>,
    pub primary: BackendSpec,
    #[serde(default)]
    pub workers: Vec<BackendSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BackendStatsDto {
    pub node_id: String,
    pub base_url: String,
    pub is_primary: bool,
    pub max_slots: usize,
    pub active_slots: usize,
    pub queued_requests: usize,
    #[serde(default = "default_weight")]
    pub weight: f64,
    pub rolling_tok_per_sec: f64,
    pub error_count: u64,
    pub healthy: bool,
    pub circuit_open: bool,
    pub link_class: String,
    #[serde(default)]
    pub pool_mode: PoolMode,
    #[serde(default)]
    pub engine_kind: EngineKind,
    #[serde(default)]
    pub model_id: String,
    #[serde(default)]
    pub tier: ModelTier,
    #[serde(default = "default_one_u32")]
    pub mgpu_device_count: u32,
    #[serde(default)]
    pub kv_occupancy_pct: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_free_mb: Option<u64>,
    #[serde(default)]
    pub backpressure: BackpressureState,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PoolStatsDto {
    pub cluster_epoch: u64,
    pub pool_mode: PoolMode,
    pub rpc_reconfiguring: bool,
    #[serde(default)]
    pub total_active_slots: usize,
    #[serde(default)]
    pub bridge_active_slots: usize,
    #[serde(default)]
    pub measured_tok_per_sec: f64,
    #[serde(default)]
    pub total_healthy_slots: usize,
    #[serde(default)]
    pub fast_tier_healthy_slots: usize,
    #[serde(default)]
    pub heavy_tier_healthy_slots: usize,
    #[serde(default)]
    pub effective_max_parallel_agents: usize,
    #[serde(default)]
    pub army_upper_cap: usize,
    #[serde(default)]
    pub any_backpressure: bool,
    #[serde(default)]
    pub all_shed: bool,
    pub backends: Vec<BackendStatsDto>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PoolSlotStatusDto {
    pub id: usize,
    pub busy: bool,
    pub lane: Option<String>,
    pub has_prefix: bool,
}

#[derive(Debug, Clone)]
struct SlotEntry {
    id: usize,
    busy: bool,
    lane: Option<String>,
    last_prefix_hash: Option<String>,
    last_used_ms: u64,
}

#[derive(Debug, Clone)]
struct BackendMeta {
    weight: f64,
    auth_token: Option<String>,
    link_class: String,
    engine_kind: EngineKind,
    model_id: String,
    tier: ModelTier,
    mgpu_device_count: u32,
    kv_occupancy_pct: f32,
    vram_free_mb: Option<u64>,
    resolved_memory_tier: Option<ResolvedMemoryTier>,
    backpressure: BackpressureState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CircuitState {
    Closed,
    Open { opened_at: Instant },
    HalfOpen { probe_in_flight: bool },
}

#[derive(Debug, Clone)]
struct BackendHealth {
    circuit: CircuitState,
    error_count: u64,
    rolling_tok_per_sec: f64,
}

impl Default for BackendHealth {
    fn default() -> Self {
        Self {
            circuit: CircuitState::Closed,
            error_count: 0,
            rolling_tok_per_sec: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
struct PrefixAffinityEntry {
    node_id: String,
    last_touch_seq: u64,
}

#[derive(Debug, Default)]
struct PrefixAffinityTable {
    entries: HashMap<String, PrefixAffinityEntry>,
    touch_seq: u64,
}

impl PrefixAffinityTable {
    fn next_seq(&mut self) -> u64 {
        self.touch_seq = self.touch_seq.wrapping_add(1);
        self.touch_seq
    }

    fn get_and_touch(&mut self, prefix_hash: &str) -> Option<String> {
        let seq = self.next_seq();
        let entry = self.entries.get_mut(prefix_hash)?;
        entry.last_touch_seq = seq;
        Some(entry.node_id.clone())
    }

    fn insert_bounded(&mut self, prefix_hash: &str, node_id: &str, max_entries: usize) {
        let seq = self.next_seq();
        if let Some(existing) = self.entries.get_mut(prefix_hash) {
            if existing.node_id != node_id {
                existing.node_id.clear();
                existing.node_id.push_str(node_id);
            }
            existing.last_touch_seq = seq;
            return;
        }
        if self.entries.len() >= max_entries && max_entries > 0 {
            let evict_count = (max_entries / 10).max(1).min(self.entries.len());
            let mut seqs: Vec<u64> = self.entries.values().map(|e| e.last_touch_seq).collect();
            let nth = evict_count.saturating_sub(1);
            let (_, &mut cutoff, _) = seqs.select_nth_unstable(nth);
            let mut removed = 0usize;
            self.entries.retain(|_, entry| {
                if entry.last_touch_seq <= cutoff && removed < evict_count {
                    removed += 1;
                    false
                } else {
                    true
                }
            });
        }
        self.entries.insert(
            prefix_hash.to_string(),
            PrefixAffinityEntry {
                node_id: node_id.to_string(),
                last_touch_seq: seq,
            },
        );
    }

    fn prune_node(&mut self, node_id: &str) {
        self.entries.retain(|_, entry| entry.node_id != node_id);
    }

    fn retain_nodes(&mut self, valid_ids: &HashSet<String>) {
        self.entries
            .retain(|_, entry| valid_ids.contains(&entry.node_id));
    }
}

pub struct BackendRuntime {
    node_id: String,
    base_url: String,
    is_primary: bool,
    max_slots: usize,
    meta: Mutex<BackendMeta>,
    weight_bits: AtomicU64,
    slots: Mutex<Vec<SlotEntry>>,
    active_slots: AtomicUsize,
    health: Mutex<BackendHealth>,
    prefix_affinity: Arc<Mutex<PrefixAffinityTable>>,
    queued_requests: AtomicUsize,
    dispatch_seq: AtomicU64,
    pool_notify: Arc<Notify>,
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn normalize_base_url(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return Err("backend baseUrl must not be empty".to_string());
    }
    if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
        return Err(format!(
            "backend baseUrl must start with http:// or https://: {trimmed}"
        ));
    }
    Ok(trimmed.to_string())
}

fn sanitize_weight(w: f64) -> f64 {
    if w.is_finite() && w > 0.0 {
        w
    } else {
        1.0
    }
}

impl BackendRuntime {
    fn new(
        spec: &BackendSpec,
        is_primary: bool,
        pool_notify: Arc<Notify>,
        prefix_affinity: Arc<Mutex<PrefixAffinityTable>>,
    ) -> Result<Arc<Self>, String> {
        let base_url = normalize_base_url(&spec.base_url)?;
        let node_id = if spec.node_id.trim().is_empty() {
            if is_primary {
                "primary".to_string()
            } else {
                base_url.clone()
            }
        } else {
            spec.node_id.trim().to_string()
        };
        let max_slots = spec.max_slots.max(1);
        let slots = (0..max_slots)
            .map(|id| SlotEntry {
                id,
                busy: false,
                lane: None,
                last_prefix_hash: None,
                last_used_ms: 0,
            })
            .collect();
        let auth_token = spec
            .auth_token
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        let link_class = if spec.link_class.trim().is_empty() {
            if is_primary {
                "loopback".to_string()
            } else {
                "lan".to_string()
            }
        } else {
            spec.link_class.trim().to_string()
        };
        let sanitized_weight = sanitize_weight(spec.weight);
        let initial_bp = BackpressureGate::default().evaluate(
            BackpressureState::Open,
            max_slots,
            spec.kv_occupancy_pct,
            spec.vram_free_mb,
        );
        Ok(Arc::new(Self {
            node_id,
            base_url,
            is_primary,
            max_slots,
            meta: Mutex::new(BackendMeta {
                weight: sanitized_weight,
                auth_token,
                link_class,
                engine_kind: spec.engine_kind,
                model_id: spec.model_id.clone(),
                tier: spec.tier,
                mgpu_device_count: spec.mgpu_device_count.max(1),
                kv_occupancy_pct: spec.kv_occupancy_pct.clamp(0.0, 100.0),
                vram_free_mb: spec.vram_free_mb,
                resolved_memory_tier: None,
                backpressure: initial_bp,
            }),
            weight_bits: AtomicU64::new(sanitized_weight.to_bits()),
            slots: Mutex::new(slots),
            active_slots: AtomicUsize::new(0),
            health: Mutex::new(BackendHealth::default()),
            prefix_affinity,
            queued_requests: AtomicUsize::new(0),
            dispatch_seq: AtomicU64::new(0),
            pool_notify,
        }))
    }

    fn update_mutable_meta(&self, spec: &BackendSpec, reset_circuit: bool) {
        let sanitized_weight = sanitize_weight(spec.weight);
        let mut meta = self.meta.lock().unwrap_or_else(|e| e.into_inner());
        meta.weight = sanitized_weight;
        meta.engine_kind = spec.engine_kind;
        if !spec.model_id.trim().is_empty() {
            meta.model_id = spec.model_id.clone();
        }
        meta.tier = spec.tier;
        meta.mgpu_device_count = spec.mgpu_device_count.max(1);
        meta.kv_occupancy_pct = spec.kv_occupancy_pct.clamp(0.0, 100.0);
        meta.vram_free_mb = spec.vram_free_mb;
        meta.backpressure = BackpressureGate::default().evaluate(
            meta.backpressure,
            self.max_slots,
            meta.kv_occupancy_pct,
            meta.vram_free_mb,
        );
        meta.auth_token = spec
            .auth_token
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        if !spec.link_class.trim().is_empty() {
            meta.link_class = spec.link_class.trim().to_string();
        }
        drop(meta);
        self.weight_bits
            .store(sanitized_weight.to_bits(), Ordering::Relaxed);

        if reset_circuit {
            let mut h = self.health.lock().unwrap_or_else(|e| e.into_inner());
            h.circuit = CircuitState::Closed;
        }
    }

    pub fn node_id(&self) -> &str {
        &self.node_id
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn is_primary(&self) -> bool {
        self.is_primary
    }

    pub fn auth_token(&self) -> Option<String> {
        self.meta
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .auth_token
            .clone()
    }

    #[inline]
    fn weight(&self) -> f64 {
        f64::from_bits(self.weight_bits.load(Ordering::Relaxed))
    }

    fn is_eligible(&self, now: Instant, circuit_cooldown: Duration) -> bool {
        if self.is_primary {
            return true;
        }
        let h = self.health.lock().unwrap_or_else(|e| e.into_inner());
        match h.circuit {
            CircuitState::Closed => true,
            CircuitState::Open { opened_at } => now.duration_since(opened_at) >= circuit_cooldown,
            CircuitState::HalfOpen { probe_in_flight } => !probe_in_flight,
        }
    }

    #[inline]
    fn active_slots(&self) -> usize {
        self.active_slots.load(Ordering::Relaxed)
    }

    fn has_free_prefix_slot(&self, prefix_hash: &str) -> bool {
        self.slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|s| !s.busy && s.last_prefix_hash.as_deref() == Some(prefix_hash))
    }

    fn try_acquire_slot(
        self: &Arc<Self>,
        lane: &str,
        prefix_hash: Option<&str>,
        now: Instant,
        circuit_cooldown: Duration,
    ) -> Option<BackendSlotGuard> {
        let is_half_open_probe = if self.is_primary {
            false
        } else {
            let mut h = self.health.lock().unwrap_or_else(|e| e.into_inner());
            match h.circuit {
                CircuitState::Closed => false,
                CircuitState::Open { opened_at } => {
                    if now.duration_since(opened_at) >= circuit_cooldown {
                        h.circuit = CircuitState::HalfOpen {
                            probe_in_flight: true,
                        };
                        true
                    } else {
                        return None;
                    }
                }
                CircuitState::HalfOpen {
                    probe_in_flight: false,
                } => {
                    h.circuit = CircuitState::HalfOpen {
                        probe_in_flight: true,
                    };
                    true
                }
                CircuitState::HalfOpen {
                    probe_in_flight: true,
                } => return None,
            }
        };

        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let Some(slot_id) = Self::pick_free_slot(&slots, lane, prefix_hash) else {
            drop(slots);
            if is_half_open_probe {
                let mut h = self.health.lock().unwrap_or_else(|e| e.into_inner());
                if matches!(
                    h.circuit,
                    CircuitState::HalfOpen {
                        probe_in_flight: true
                    }
                ) {
                    h.circuit = CircuitState::HalfOpen {
                        probe_in_flight: false,
                    };
                }
            }
            return None;
        };
        let s = &mut slots[slot_id];
        s.busy = true;
        s.lane = Some(lane.to_string());
        if let Some(ph) = prefix_hash {
            if s.last_prefix_hash.as_deref() != Some(ph) {
                s.last_prefix_hash = Some(ph.to_string());
            }
        }
        s.last_used_ms = now_ms();
        self.active_slots.fetch_add(1, Ordering::AcqRel);
        drop(slots);

        Some(BackendSlotGuard {
            backend: Arc::clone(self),
            slot_id,
            released: false,
            is_half_open_probe,
            probe_settled: AtomicBool::new(false),
        })
    }

    fn pick_free_slot(slots: &[SlotEntry], lane: &str, prefix_hash: Option<&str>) -> Option<usize> {
        if let Some(ph) = prefix_hash {
            if let Some(exact) = slots
                .iter()
                .find(|s| !s.busy && s.last_prefix_hash.as_deref() == Some(ph))
            {
                return Some(exact.id);
            }
        }
        if lane == "interactive" {
            if let Some(s0) = slots.iter().find(|s| !s.busy && s.id == 0) {
                return Some(s0.id);
            }
        } else if let Some(best_nz) = slots
            .iter()
            .filter(|s| !s.busy && s.id != 0)
            .min_by_key(|s| s.last_used_ms)
        {
            return Some(best_nz.id);
        }
        slots
            .iter()
            .filter(|s| !s.busy)
            .min_by_key(|s| s.last_used_ms)
            .map(|s| s.id)
    }

    fn release_slot(&self, slot_id: usize) {
        {
            let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            if slot_id < slots.len() && slots[slot_id].busy {
                slots[slot_id].busy = false;
                slots[slot_id].lane = None;
                slots[slot_id].last_used_ms = now_ms();
                self.active_slots.fetch_sub(1, Ordering::AcqRel);
            }
        }
        self.pool_notify.notify_waiters();
    }

    fn release_unsettled_half_open_probe(&self) {
        let reopened = {
            let mut h = self.health.lock().unwrap_or_else(|e| e.into_inner());
            if matches!(
                h.circuit,
                CircuitState::HalfOpen {
                    probe_in_flight: true
                }
            ) {
                h.circuit = CircuitState::Open {
                    opened_at: Instant::now(),
                };
                true
            } else {
                false
            }
        };
        if reopened {
            self.prefix_affinity
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .prune_node(&self.node_id);
            self.pool_notify.notify_waiters();
        }
    }

    pub fn mark_degraded(&self) {
        let circuit_opened = {
            let mut h = self.health.lock().unwrap_or_else(|e| e.into_inner());
            h.error_count = h.error_count.saturating_add(1);
            if !self.is_primary {
                h.circuit = CircuitState::Open {
                    opened_at: Instant::now(),
                };
                true
            } else {
                false
            }
        };
        if circuit_opened {
            self.prefix_affinity
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .prune_node(&self.node_id);
        }
        self.pool_notify.notify_waiters();
    }

    pub fn mark_healthy(&self) {
        let recovered = {
            let mut h = self.health.lock().unwrap_or_else(|e| e.into_inner());
            let was_non_closed = !matches!(h.circuit, CircuitState::Closed);
            h.circuit = CircuitState::Closed;
            was_non_closed
        };
        if recovered {
            self.pool_notify.notify_waiters();
        }
    }

    pub fn record_tok_per_sec(&self, tok_per_sec: f64) {
        if !tok_per_sec.is_finite() || tok_per_sec <= 0.0 {
            return;
        }
        let recovered = {
            let mut h = self.health.lock().unwrap_or_else(|e| e.into_inner());
            if h.rolling_tok_per_sec <= 0.0 {
                h.rolling_tok_per_sec = tok_per_sec;
            } else {
                h.rolling_tok_per_sec = 0.7 * h.rolling_tok_per_sec + 0.3 * tok_per_sec;
            }
            let was_non_closed = !matches!(h.circuit, CircuitState::Closed);
            h.circuit = CircuitState::Closed;
            was_non_closed
        };
        if recovered {
            self.pool_notify.notify_waiters();
        }
    }

    fn current_tier(&self) -> ModelTier {
        self.meta.lock().unwrap_or_else(|e| e.into_inner()).tier
    }

    fn current_backpressure(&self) -> BackpressureState {
        self.current_backpressure_with_cfg(&ArmyConfig::default())
    }

    fn current_backpressure_with_cfg(&self, army_cfg: &ArmyConfig) -> BackpressureState {
        let mut meta = self.meta.lock().unwrap_or_else(|e| e.into_inner());
        let slot_pct = if self.max_slots > 0 {
            (self.active_slots() as f32 / self.max_slots as f32) * 100.0
        } else {
            0.0
        };
        let eff_kv = meta.kv_occupancy_pct.max(slot_pct * 0.5);
        meta.backpressure =
            BackpressureGate::for_memory_tier(army_cfg, meta.resolved_memory_tier, None).evaluate(
                meta.backpressure,
                self.max_slots,
                eff_kv,
                meta.vram_free_mb,
            );
        meta.backpressure
    }

    fn update_telemetry(
        &self,
        kv_occupancy_pct: f32,
        vram_free_mb: Option<u64>,
        resolved_tier: Option<ResolvedMemoryTier>,
        army_cfg: &ArmyConfig,
    ) {
        let mut meta = self.meta.lock().unwrap_or_else(|e| e.into_inner());
        meta.kv_occupancy_pct = kv_occupancy_pct.clamp(0.0, 100.0);
        if vram_free_mb.is_some() {
            meta.vram_free_mb = vram_free_mb;
        }
        if resolved_tier.is_some() {
            meta.resolved_memory_tier = resolved_tier;
        }
        meta.backpressure =
            BackpressureGate::for_memory_tier(army_cfg, meta.resolved_memory_tier, None).evaluate(
                meta.backpressure,
                self.max_slots,
                meta.kv_occupancy_pct,
                meta.vram_free_mb,
            );
    }

    fn effective_slot_limit(&self) -> usize {
        match self.current_backpressure() {
            BackpressureState::Open => self.max_slots,
            BackpressureState::SoftThrottle { admit_limit } => admit_limit.min(self.max_slots),
            BackpressureState::Shed => 0,
        }
    }

    fn stats(&self, pool_mode: PoolMode) -> BackendStatsDto {
        let bp = self.current_backpressure();
        let meta = self.meta.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let active_slots = self.active_slots();
        let h = self.health.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let rounded_tps = (h.rolling_tok_per_sec * 100.0).round() / 100.0;
        let healthy = matches!(h.circuit, CircuitState::Closed);
        let circuit_open = matches!(h.circuit, CircuitState::Open { .. });
        BackendStatsDto {
            node_id: self.node_id.clone(),
            base_url: self.base_url.clone(),
            is_primary: self.is_primary,
            max_slots: self.max_slots,
            active_slots,
            queued_requests: self.queued_requests.load(Ordering::Relaxed),
            weight: meta.weight,
            rolling_tok_per_sec: rounded_tps,
            error_count: h.error_count,
            healthy,
            circuit_open,
            link_class: meta.link_class,
            pool_mode,
            engine_kind: meta.engine_kind,
            model_id: meta.model_id,
            tier: meta.tier,
            mgpu_device_count: meta.mgpu_device_count,
            kv_occupancy_pct: meta.kv_occupancy_pct,
            vram_free_mb: meta.vram_free_mb,
            backpressure: bp,
        }
    }

    fn slot_snapshot(&self) -> (usize, usize, Vec<PoolSlotStatusDto>) {
        let slots = self
            .slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|s| PoolSlotStatusDto {
                id: s.id,
                busy: s.busy,
                lane: s.lane.clone(),
                has_prefix: s.last_prefix_hash.is_some(),
            })
            .collect();
        (
            self.max_slots,
            self.queued_requests.load(Ordering::Relaxed),
            slots,
        )
    }
}

pub struct BackendSlotGuard {
    backend: Arc<BackendRuntime>,
    slot_id: usize,
    released: bool,
    is_half_open_probe: bool,
    probe_settled: AtomicBool,
}

impl BackendSlotGuard {
    pub fn slot_id(&self) -> usize {
        self.slot_id
    }

    pub fn node_id(&self) -> &str {
        self.backend.node_id()
    }

    pub fn base_url(&self) -> &str {
        self.backend.base_url()
    }

    pub fn is_primary(&self) -> bool {
        self.backend.is_primary()
    }

    pub fn auth_token(&self) -> Option<String> {
        self.backend.auth_token()
    }

    pub fn mark_degraded(&self) {
        self.probe_settled.store(true, Ordering::Release);
        self.backend.mark_degraded();
    }

    pub fn mark_healthy(&self) {
        self.probe_settled.store(true, Ordering::Release);
        self.backend.mark_healthy();
    }

    pub fn record_tok_per_sec(&self, tok_per_sec: f64) {
        self.probe_settled.store(true, Ordering::Release);
        self.backend.record_tok_per_sec(tok_per_sec);
    }
}

impl Drop for BackendSlotGuard {
    fn drop(&mut self) {
        if !self.released {
            self.released = true;
            if self.is_half_open_probe && !self.probe_settled.load(Ordering::Acquire) {
                self.backend.release_unsettled_half_open_probe();
            }
            self.backend.release_slot(self.slot_id);
        }
    }
}

struct QueuedCounterGuard {
    backend: Arc<BackendRuntime>,
}

impl QueuedCounterGuard {
    fn enter(backend: Arc<BackendRuntime>) -> Self {
        backend.queued_requests.fetch_add(1, Ordering::Relaxed);
        Self { backend }
    }
}

impl Drop for QueuedCounterGuard {
    fn drop(&mut self) {
        self.backend.queued_requests.fetch_sub(1, Ordering::Relaxed);
    }
}

struct HoldQueueGuard<'a> {
    counter: &'a AtomicUsize,
}

impl<'a> Drop for HoldQueueGuard<'a> {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

struct PoolInner {
    cluster_epoch: u64,
    pool_mode: PoolMode,
    rpc_reconfiguring: bool,
    primary: Arc<BackendRuntime>,
    workers: Vec<Arc<BackendRuntime>>,
    dispatch_counter: u64,
    army_config: ArmyConfig,
}

#[derive(Debug, Clone)]
pub enum PoolDispatchError {
    ReconfigHoldTimeout,
    ReconfigHoldQueueFull,
    BackpressureShed,
    PrimaryUnavailable(String),
}

impl PoolDispatchError {
    pub fn detail(&self) -> String {
        match self {
            Self::ReconfigHoldTimeout => {
                "cluster RPC reconfiguration did not complete within 15000ms".to_string()
            }
            Self::ReconfigHoldQueueFull => {
                "cluster RPC reconfiguration hold queue is full".to_string()
            }
            Self::BackpressureShed => {
                "all eligible local backends are shedding under KV/VRAM backpressure".to_string()
            }
            Self::PrimaryUnavailable(msg) => msg.clone(),
        }
    }

    pub fn code(&self) -> &'static str {
        match self {
            Self::ReconfigHoldTimeout => "rpc_reconfiguring_timeout",
            Self::ReconfigHoldQueueFull => "rpc_reconfiguring_queue_full",
            Self::BackpressureShed => "backpressure_shed",
            Self::PrimaryUnavailable(_) => "engine_restarting",
        }
    }
}

impl std::fmt::Display for PoolDispatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.detail())
    }
}

pub type UpstreamByteStream =
    Pin<Box<dyn Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static>>;

pub enum PoolUpstreamResponse {
    Buffered {
        guard: BackendSlotGuard,
        status: reqwest::StatusCode,
        headers: ReqwestHeaderMap,
        body: Bytes,
        elapsed: Duration,
    },
    Stream {
        guard: BackendSlotGuard,
        status: reqwest::StatusCode,
        headers: ReqwestHeaderMap,
        first_chunk: Option<Bytes>,
        stream: UpstreamByteStream,
        started_at: Instant,
    },
}

pub struct MultiNodeSlotPool {
    inner: Mutex<PoolInner>,
    prefix_affinity: Arc<Mutex<PrefixAffinityTable>>,
    pool_notify: Arc<Notify>,
    reconfig_tx: watch::Sender<bool>,
    reconfig_hold_timeout_ms: AtomicU64,
    held_requests: AtomicUsize,
    circuit_cooldown: Duration,
    worker_first_byte_timeout: Duration,
}

fn is_retryable_worker_status(status: reqwest::StatusCode) -> bool {
    status.is_server_error()
        || status == reqwest::StatusCode::UNAUTHORIZED
        || status == reqwest::StatusCode::FORBIDDEN
        || status == reqwest::StatusCode::REQUEST_TIMEOUT
        || status == reqwest::StatusCode::TOO_MANY_REQUESTS
}

impl MultiNodeSlotPool {
    pub fn new_solo(engine_host: &str, engine_port: u16, max_slots: usize) -> Arc<Self> {
        let pool_notify = Arc::new(Notify::new());
        let prefix_affinity = Arc::new(Mutex::new(PrefixAffinityTable::default()));
        let primary_spec = BackendSpec {
            node_id: "primary".to_string(),
            base_url: format!("http://{engine_host}:{engine_port}"),
            max_slots: max_slots.max(1),
            weight: 1.0,
            auth_token: None,
            link_class: "loopback".to_string(),
            ..BackendSpec::default()
        };
        let primary = BackendRuntime::new(
            &primary_spec,
            true,
            Arc::clone(&pool_notify),
            Arc::clone(&prefix_affinity),
        )
        .expect("solo primary spec must be valid");
        let (reconfig_tx, _) = watch::channel(false);
        Arc::new(Self {
            inner: Mutex::new(PoolInner {
                cluster_epoch: 0,
                pool_mode: PoolMode::Solo,
                rpc_reconfiguring: false,
                primary,
                workers: Vec::new(),
                dispatch_counter: 0,
                army_config: ArmyConfig::default(),
            }),
            prefix_affinity,
            pool_notify,
            reconfig_tx,
            reconfig_hold_timeout_ms: AtomicU64::new(DEFAULT_RECONFIG_HOLD_TIMEOUT.as_millis() as u64),
            held_requests: AtomicUsize::new(0),
            circuit_cooldown: DEFAULT_CIRCUIT_COOLDOWN,
            worker_first_byte_timeout: DEFAULT_WORKER_FIRST_BYTE_TIMEOUT,
        })
    }

    pub fn update_backends(&self, update: ClusterBackendsUpdate) -> Result<PoolStatsDto, String> {
        let primary_url = normalize_base_url(&update.primary.base_url)?;
        let mut normalized_workers = Vec::with_capacity(update.workers.len());
        for w in &update.workers {
            let url = normalize_base_url(&w.base_url)?;
            normalized_workers.push((w, url));
        }

        let stats = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if update.cluster_epoch < inner.cluster_epoch {
                return Err(format!(
                    "stale_cluster_epoch: received {} < current {}",
                    update.cluster_epoch, inner.cluster_epoch
                ));
            }
            let epoch_advanced = update.cluster_epoch > inner.cluster_epoch;

            let new_primary = if inner.primary.node_id == update.primary.node_id.trim()
                && inner.primary.base_url == primary_url
                && inner.primary.max_slots == update.primary.max_slots.max(1)
            {
                inner
                    .primary
                    .update_mutable_meta(&update.primary, epoch_advanced);
                Arc::clone(&inner.primary)
            } else {
                BackendRuntime::new(
                    &update.primary,
                    true,
                    Arc::clone(&self.pool_notify),
                    Arc::clone(&self.prefix_affinity),
                )?
            };

            let mut new_workers = Vec::with_capacity(normalized_workers.len());
            for (spec, norm_url) in &normalized_workers {
                let target_id = if spec.node_id.trim().is_empty() {
                    norm_url.as_str()
                } else {
                    spec.node_id.trim()
                };
                let target_slots = spec.max_slots.max(1);
                if let Some(existing) = inner.workers.iter().find(|w| {
                    w.node_id == target_id && w.base_url == *norm_url && w.max_slots == target_slots
                }) {
                    existing.update_mutable_meta(spec, epoch_advanced);
                    new_workers.push(Arc::clone(existing));
                } else {
                    new_workers.push(BackendRuntime::new(
                        spec,
                        false,
                        Arc::clone(&self.pool_notify),
                        Arc::clone(&self.prefix_affinity),
                    )?);
                }
            }

            let mut valid_ids: HashSet<String> = HashSet::with_capacity(1 + new_workers.len());
            valid_ids.insert(new_primary.node_id.clone());
            for w in &new_workers {
                valid_ids.insert(w.node_id.clone());
            }
            self.prefix_affinity
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain_nodes(&valid_ids);

            inner.cluster_epoch = update.cluster_epoch;
            inner.pool_mode = update.pool_mode;
            inner.rpc_reconfiguring = update.rpc_reconfiguring;
            inner.primary = new_primary;
            inner.workers = new_workers;

            Self::build_stats(&inner)
        };

        if let Some(ms) = update.rpc_reconfig_hold_timeout_ms {
            self.reconfig_hold_timeout_ms
                .store(ms.clamp(1_000, 60_000), Ordering::Release);
        }

        // Atomically publish new rpc_reconfiguring state; true -> false wakes all held requests immediately.
        self.reconfig_tx.send_replace(update.rpc_reconfiguring);
        self.pool_notify.notify_waiters();

        Ok(stats)
    }

    pub fn set_reconfiguring(&self, reconfiguring: bool, hold_timeout_ms: Option<u64>) -> PoolStatsDto {
        if let Some(ms) = hold_timeout_ms {
            self.reconfig_hold_timeout_ms
                .store(ms.clamp(1_000, 60_000), Ordering::Release);
        }
        let stats = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.rpc_reconfiguring = reconfiguring;
            Self::build_stats(&inner)
        };
        self.reconfig_tx.send_replace(reconfiguring);
        self.pool_notify.notify_waiters();
        stats
    }

    pub fn set_army_config(&self, cfg: ArmyConfig) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.army_config = cfg.sanitized();
    }

    pub fn update_primary_telemetry(
        &self,
        kv_occupancy_pct: f32,
        vram_free_mb: Option<u64>,
        resolved_tier: Option<ResolvedMemoryTier>,
    ) {
        let (primary, cfg) = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            (Arc::clone(&inner.primary), inner.army_config.clone())
        };
        primary.update_telemetry(kv_occupancy_pct, vram_free_mb, resolved_tier, &cfg);
    }

    pub fn stats(&self) -> PoolStatsDto {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Self::build_stats(&inner)
    }

    /// Returns `(node_id, base_url, auth_token)` for primary and all live cluster worker backends
    /// so `/router/status` can aggregate live MTP Prometheus counters across every GPU in the pool.
    pub fn backend_endpoints(&self) -> Vec<(String, String, Option<String>)> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::with_capacity(1 + inner.workers.len());
        out.push((
            inner.primary.node_id.clone(),
            inner.primary.base_url.clone(),
            inner.primary.auth_token(),
        ));
        for w in &inner.workers {
            out.push((w.node_id.clone(), w.base_url.clone(), w.auth_token()));
        }
        out
    }

    pub fn primary_slot_snapshot(&self) -> (usize, usize, Vec<PoolSlotStatusDto>) {
        let primary = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            Arc::clone(&inner.primary)
        };
        primary.slot_snapshot()
    }

    fn build_stats(inner: &PoolInner) -> PoolStatsDto {
        let mut backends = Vec::with_capacity(1 + inner.workers.len());
        backends.push(inner.primary.stats(inner.pool_mode));
        for w in &inner.workers {
            backends.push(w.stats(inner.pool_mode));
        }
        let total_active_slots: usize = backends.iter().map(|b| b.active_slots).sum();
        let measured_tok_per_sec: f64 = backends
            .iter()
            .filter(|b| b.rolling_tok_per_sec > 0.0)
            .map(|b| b.rolling_tok_per_sec)
            .sum();
        let cap_nodes: Vec<NodeCapabilitySnapshot> = backends
            .iter()
            .map(|b| NodeCapabilitySnapshot {
                node_id: b.node_id.clone(),
                base_url: b.base_url.clone(),
                is_primary: b.is_primary,
                engine_kind: b.engine_kind,
                model_id: b.model_id.clone(),
                tier: b.tier,
                mgpu_device_count: b.mgpu_device_count,
                max_slots: b.max_slots,
                healthy_slots: if b.healthy && !b.circuit_open { b.max_slots } else { 0 },
                active_slots: b.active_slots,
                queued_requests: b.queued_requests,
                kv_occupancy_pct: b.kv_occupancy_pct,
                vram_free_mb: b.vram_free_mb,
                backpressure: b.backpressure,
                rolling_tok_per_sec: b.rolling_tok_per_sec,
                healthy: b.healthy,
                circuit_open: b.circuit_open,
                link_class: b.link_class.clone(),
            })
            .collect();
        let snap = compute_effective_army_capacity(inner.cluster_epoch, cap_nodes, &inner.army_config);
        PoolStatsDto {
            cluster_epoch: inner.cluster_epoch,
            pool_mode: inner.pool_mode,
            rpc_reconfiguring: inner.rpc_reconfiguring,
            total_active_slots,
            bridge_active_slots: 0,
            measured_tok_per_sec: (measured_tok_per_sec * 100.0).round() / 100.0,
            total_healthy_slots: snap.total_healthy_slots,
            fast_tier_healthy_slots: snap.fast_tier_healthy_slots,
            heavy_tier_healthy_slots: snap.heavy_tier_healthy_slots,
            effective_max_parallel_agents: snap.effective_max_parallel_agents,
            army_upper_cap: snap.army_upper_cap,
            any_backpressure: snap.any_backpressure,
            all_shed: snap.all_shed,
            backends,
        }
    }

    fn try_enter_hold_queue(&self) -> Result<HoldQueueGuard<'_>, PoolDispatchError> {
        let mut cur = self.held_requests.load(Ordering::Acquire);
        loop {
            if cur >= MAX_HOLD_QUEUE_DEPTH {
                return Err(PoolDispatchError::ReconfigHoldQueueFull);
            }
            match self.held_requests.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Ok(HoldQueueGuard {
                        counter: &self.held_requests,
                    })
                }
                Err(actual) => cur = actual,
            }
        }
    }

    pub async fn wait_if_reconfiguring(&self) -> Result<(), PoolDispatchError> {
        let mut rx = self.reconfig_tx.subscribe();
        if !*rx.borrow_and_update() {
            return Ok(());
        }
        let _hold_guard = self.try_enter_hold_queue()?;
        let hold_timeout = Duration::from_millis(
            self.reconfig_hold_timeout_ms
                .load(Ordering::Acquire)
                .clamp(1_000, 60_000),
        );
        let res = tokio::time::timeout(hold_timeout, async {
            rx.wait_for(|reconfiguring| !*reconfiguring)
                .await
                .map(|_| ())
        })
        .await;
        match res {
            Ok(Ok(())) | Ok(Err(_)) => Ok(()),
            Err(_) => Err(PoolDispatchError::ReconfigHoldTimeout),
        }
    }

    fn try_acquire_once_tiered(
        &self,
        lane: &str,
        prefix_hash: Option<&str>,
        requested_tier: ModelTier,
    ) -> Result<BackendSlotGuard, Result<Arc<BackendRuntime>, PoolDispatchError>> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();

        let all_eligible: Vec<Arc<BackendRuntime>> = std::iter::once(&inner.primary)
            .chain(inner.workers.iter())
            .filter(|b| b.is_eligible(now, self.circuit_cooldown))
            .cloned()
            .collect();

        // Filter non-shed backends; if any eligible backends exist and ALL are shedding, fail fast.
        let non_shed: Vec<Arc<BackendRuntime>> = all_eligible
            .iter()
            .filter(|b| !b.current_backpressure().is_shed())
            .cloned()
            .collect();
        if !all_eligible.is_empty() && non_shed.is_empty() {
            return Err(Err(PoolDispatchError::BackpressureShed));
        }

        // Tier filter with graceful homogeneous fallback:
        // prefer exact tier match -> Auto tier -> all non-shed eligible backends.
        let tier_candidates: Vec<Arc<BackendRuntime>> = match requested_tier {
            ModelTier::Auto => non_shed.clone(),
            want => {
                let exact: Vec<Arc<BackendRuntime>> = non_shed
                    .iter()
                    .filter(|b| b.current_tier() == want)
                    .cloned()
                    .collect();
                if !exact.is_empty() {
                    exact
                } else {
                    let auto_set: Vec<Arc<BackendRuntime>> = non_shed
                        .iter()
                        .filter(|b| b.current_tier() == ModelTier::Auto)
                        .cloned()
                        .collect();
                    if !auto_set.is_empty() {
                        auto_set
                    } else {
                        non_shed.clone()
                    }
                }
            }
        };

        // 1. Sticky prefix affinity within the allowed tier candidates.
        if let Some(ph) = prefix_hash {
            let aff_node = self
                .prefix_affinity
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_and_touch(ph);
            if let Some(aff_node) = aff_node {
                let matched = tier_candidates
                    .iter()
                    .find(|b| {
                        b.node_id == aff_node
                            && b.active_slots() < b.effective_slot_limit()
                            && b.has_free_prefix_slot(ph)
                    })
                    .cloned();
                if let Some(b) = matched {
                    if let Some(guard) =
                        b.try_acquire_slot(lane, Some(ph), now, self.circuit_cooldown)
                    {
                        inner.dispatch_counter = inner.dispatch_counter.wrapping_add(1);
                        b.dispatch_seq
                            .store(inner.dispatch_counter, Ordering::Relaxed);
                        return Ok(guard);
                    }
                }
            }
        }

        // 2. Weighted least-loaded selection preferring Open over SoftThrottle.
        struct CandidateScore<'a> {
            pressured: bool,
            load: f64,
            weight: f64,
            is_primary: bool,
            seq: u64,
            backend: &'a Arc<BackendRuntime>,
        }
        let mut best: Option<CandidateScore<'_>> = None;
        for b in &tier_candidates {
            let limit = b.effective_slot_limit();
            let active = b.active_slots();
            if active >= limit {
                continue;
            }
            let pressured = b.current_backpressure().is_pressured();
            let w = b.weight().max(0.05);
            let load = (active as f64) / (limit.max(1) as f64 * w);
            let seq = b.dispatch_seq.load(Ordering::Relaxed);
            let is_better = match &best {
                None => true,
                Some(prev) => {
                    if pressured != prev.pressured {
                        !pressured
                    } else if (load - prev.load).abs() > 1e-9 {
                        load < prev.load
                    } else if (w - prev.weight).abs() > 1e-9 {
                        w > prev.weight
                    } else if b.is_primary != prev.is_primary {
                        b.is_primary
                    } else {
                        seq < prev.seq
                    }
                }
            };
            if is_better {
                best = Some(CandidateScore {
                    pressured,
                    load,
                    weight: w,
                    is_primary: b.is_primary,
                    seq,
                    backend: b,
                });
            }
        }

        if let Some(chosen_cand) = best {
            let chosen = Arc::clone(chosen_cand.backend);
            if let Some(guard) =
                chosen.try_acquire_slot(lane, prefix_hash, now, self.circuit_cooldown)
            {
                inner.dispatch_counter = inner.dispatch_counter.wrapping_add(1);
                chosen
                    .dispatch_seq
                    .store(inner.dispatch_counter, Ordering::Relaxed);
                if let Some(ph) = prefix_hash {
                    self.prefix_affinity
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert_bounded(ph, &chosen.node_id, MAX_PREFIX_AFFINITY_ENTRIES);
                }
                return Ok(guard);
            }
        }

        // 3. All tier candidates are currently full: pick least-loaded target to wait on.
        let mut target: Arc<BackendRuntime> = tier_candidates
            .first()
            .cloned()
            .unwrap_or_else(|| Arc::clone(&inner.primary));
        let mut target_score = f64::INFINITY;
        for b in &tier_candidates {
            let active = b.active_slots() + b.queued_requests.load(Ordering::Relaxed);
            let w = b.weight().max(0.05);
            let score = (active as f64) / (b.effective_slot_limit().max(1) as f64 * w);
            if score < target_score {
                target_score = score;
                target = Arc::clone(b);
            }
        }
        Err(Ok(target))
    }

    pub async fn acquire_tiered(
        &self,
        lane: &str,
        prefix_hash: Option<&str>,
        requested_tier: ModelTier,
    ) -> Result<BackendSlotGuard, PoolDispatchError> {
        loop {
            let notified = self.pool_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            let target = match self.try_acquire_once_tiered(lane, prefix_hash, requested_tier) {
                Ok(guard) => return Ok(guard),
                Err(Ok(t)) => t,
                Err(Err(err)) => return Err(err),
            };

            let _q_guard = QueuedCounterGuard::enter(target);
            let _ = tokio::time::timeout(Duration::from_millis(250), notified).await;
        }
    }

    #[allow(dead_code)]
    pub async fn acquire(&self, lane: &str, prefix_hash: Option<&str>) -> BackendSlotGuard {
        self.acquire_tiered(lane, prefix_hash, ModelTier::Auto)
            .await
            .expect("Auto acquire should not shed unless all backends shed")
    }

    pub async fn acquire_primary(
        &self,
        lane: &str,
        prefix_hash: Option<&str>,
    ) -> BackendSlotGuard {
        loop {
            let notified = self.pool_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            let primary = {
                let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                Arc::clone(&inner.primary)
            };
            if let Some(guard) =
                primary.try_acquire_slot(lane, prefix_hash, Instant::now(), self.circuit_cooldown)
            {
                return guard;
            }
            let _q_guard = QueuedCounterGuard::enter(primary);
            let _ = tokio::time::timeout(Duration::from_millis(250), notified).await;
        }
    }

    #[allow(dead_code)]
    pub async fn dispatch_upstream<F>(
        &self,
        client: &reqwest::Client,
        lane: &str,
        prefix_hash: Option<&str>,
        upstream_path: &str,
        want_stream: bool,
        build_payload: F,
    ) -> Result<PoolUpstreamResponse, PoolDispatchError>
    where
        F: Fn(usize) -> Value,
    {
        self.dispatch_upstream_tiered(
            client,
            lane,
            prefix_hash,
            ModelTier::Auto,
            upstream_path,
            want_stream,
            build_payload,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn dispatch_upstream_tiered<F>(
        &self,
        client: &reqwest::Client,
        lane: &str,
        prefix_hash: Option<&str>,
        requested_tier: ModelTier,
        upstream_path: &str,
        want_stream: bool,
        build_payload: F,
    ) -> Result<PoolUpstreamResponse, PoolDispatchError>
    where
        F: Fn(usize) -> Value,
    {
        self.wait_if_reconfiguring().await?;

        let guard = self.acquire_tiered(lane, prefix_hash, requested_tier).await?;
        if !guard.is_primary() {
            match self
                .try_remote_worker(
                    client,
                    guard,
                    upstream_path,
                    want_stream,
                    &build_payload,
                )
                .await
            {
                Ok(resp) => return Ok(resp),
                Err(()) => {
                    // Remote worker failed pre-first-token (connect/5xx/401/403/timeout/empty-EOF).
                    // Worker is already degraded & circuit-opened; wait if primary is reconfiguring,
                    // then transparently retry on ServerPC primary.
                    self.wait_if_reconfiguring().await?;
                    let primary_guard = self.acquire_primary(lane, prefix_hash).await;
                    return self
                        .send_to_primary(
                            client,
                            primary_guard,
                            upstream_path,
                            want_stream,
                            &build_payload,
                        )
                        .await;
                }
            }
        }

        self.send_to_primary(client, guard, upstream_path, want_stream, &build_payload)
            .await
    }

    async fn try_remote_worker<F>(
        &self,
        client: &reqwest::Client,
        guard: BackendSlotGuard,
        upstream_path: &str,
        want_stream: bool,
        build_payload: &F,
    ) -> Result<PoolUpstreamResponse, ()>
    where
        F: Fn(usize) -> Value,
    {
        let started_at = Instant::now();
        let payload = build_payload(guard.slot_id());
        let url = format!("{}{}", guard.base_url(), upstream_path);
        let mut req = client.post(&url).json(&payload);
        if let Some(tok) = guard.auth_token() {
            req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
        }

        let header_timeout = if want_stream {
            self.worker_first_byte_timeout
        } else {
            self.worker_first_byte_timeout.saturating_mul(3)
        };
        let up_res = match tokio::time::timeout(header_timeout, req.send()).await {
            Ok(Ok(r)) => r,
            Ok(Err(_)) | Err(_) => {
                guard.mark_degraded();
                drop(guard);
                return Err(());
            }
        };

        let status = up_res.status();
        if is_retryable_worker_status(status) {
            guard.mark_degraded();
            drop(guard);
            return Err(());
        }

        let headers = up_res.headers().clone();

        if !status.is_success() || !want_stream {
            match up_res.bytes().await {
                Ok(body) => {
                    if status.is_success() && body.is_empty() {
                        guard.mark_degraded();
                        drop(guard);
                        return Err(());
                    }
                    if status.is_success() {
                        guard.mark_healthy();
                    }
                    return Ok(PoolUpstreamResponse::Buffered {
                        guard,
                        status,
                        headers,
                        body,
                        elapsed: started_at.elapsed(),
                    });
                }
                Err(_) => {
                    guard.mark_degraded();
                    drop(guard);
                    return Err(());
                }
            }
        }

        // Streaming response from remote worker: peek first non-empty chunk BEFORE committing
        // HTTP 200 headers to the client so any pre-first-token disconnect retries cleanly on primary.
        let mut stream: UpstreamByteStream = Box::pin(up_res.bytes_stream());
        let first_chunk = loop {
            let remaining = self
                .worker_first_byte_timeout
                .saturating_sub(started_at.elapsed());
            if remaining.is_zero() {
                guard.mark_degraded();
                drop(guard);
                return Err(());
            }
            match tokio::time::timeout(remaining, stream.next()).await {
                Ok(Some(Ok(chunk))) if chunk.is_empty() => continue,
                Ok(Some(Ok(chunk))) => break chunk,
                Ok(Some(Err(_))) | Ok(None) | Err(_) => {
                    guard.mark_degraded();
                    drop(guard);
                    return Err(());
                }
            }
        };

        guard.mark_healthy();
        Ok(PoolUpstreamResponse::Stream {
            guard,
            status,
            headers,
            first_chunk: Some(first_chunk),
            stream,
            started_at,
        })
    }

    async fn send_to_primary<F>(
        &self,
        client: &reqwest::Client,
        guard: BackendSlotGuard,
        upstream_path: &str,
        want_stream: bool,
        build_payload: &F,
    ) -> Result<PoolUpstreamResponse, PoolDispatchError>
    where
        F: Fn(usize) -> Value,
    {
        let started_at = Instant::now();
        let payload = build_payload(guard.slot_id());
        let url = format!("{}{}", guard.base_url(), upstream_path);
        let auth_header = guard.auth_token().map(|tok| format!("Bearer {tok}"));

        let up_res = match crate::send_upstream_with_retry(|| {
            let mut req = client.post(&url).json(&payload);
            if let Some(ref auth) = auth_header {
                req = req.header(AUTHORIZATION, auth.as_str());
            }
            req
        })
        .await
        {
            Ok(r) => r,
            Err(e) => {
                guard.mark_degraded();
                return Err(PoolDispatchError::PrimaryUnavailable(e.to_string()));
            }
        };

        let status = up_res.status();
        let headers = up_res.headers().clone();

        if !status.is_success() || !want_stream {
            match up_res.bytes().await {
                Ok(body) => {
                    if status.is_success() {
                        guard.mark_healthy();
                    }
                    return Ok(PoolUpstreamResponse::Buffered {
                        guard,
                        status,
                        headers,
                        body,
                        elapsed: started_at.elapsed(),
                    });
                }
                Err(e) => {
                    guard.mark_degraded();
                    return Err(PoolDispatchError::PrimaryUnavailable(e.to_string()));
                }
            }
        }

        guard.mark_healthy();
        let stream: UpstreamByteStream = Box::pin(up_res.bytes_stream());
        Ok(PoolUpstreamResponse::Stream {
            guard,
            status,
            headers,
            first_chunk: None,
            stream,
            started_at,
        })
    }
}

/// Extract measured tokens/sec from a JSON inference response (OpenAI or llama.cpp `timings`/`usage`).
pub fn extract_tok_per_sec_from_json(val: &Value, elapsed: Duration) -> Option<f64> {
    if let Some(tps) = val
        .get("timings")
        .and_then(|t| t.get("predicted_per_second"))
        .and_then(Value::as_f64)
    {
        if tps.is_finite() && tps > 0.0 {
            return Some(tps);
        }
    }
    let completion_tokens = val
        .get("usage")
        .and_then(|u| u.get("completion_tokens"))
        .and_then(Value::as_u64)
        .or_else(|| {
            val.get("timings")
                .and_then(|t| t.get("predicted_n"))
                .and_then(Value::as_u64)
        })
        .unwrap_or(0);
    let secs = elapsed.as_secs_f64();
    if completion_tokens > 0 && secs > 1e-4 {
        Some(completion_tokens as f64 / secs)
    } else {
        None
    }
}

/// Build a clean structured OpenAI SSE termination/error payload when a backend disconnects post-first-token.
pub fn format_post_first_token_sse_error(node_id: &str, detail: &str) -> Bytes {
    let payload = serde_json::json!({
        "error": {
            "message": format!("backend_disconnected ({node_id}): {detail}"),
            "type": "server_error",
            "code": "backend_disconnected",
            "nodeId": node_id,
            "retryable": true
        }
    });
    Bytes::from(format!("data: {payload}\n\ndata: [DONE]\n\n"))
}

/// Build a clean structured Ollama NDJSON error termination line when a backend disconnects post-first-token.
pub fn format_post_first_token_ollama_error(
    model: &str,
    created_at: &str,
    node_id: &str,
    detail: &str,
) -> Bytes {
    let payload = serde_json::json!({
        "model": model,
        "created_at": created_at,
        "error": format!("backend_disconnected ({node_id}): {detail}"),
        "done": true,
        "done_reason": "error"
    });
    let mut line = serde_json::to_string(&payload).unwrap_or_default();
    line.push('\n');
    Bytes::from(line)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        body::Body,
        http::{header, HeaderMap, StatusCode},
        response::Response,
        routing::post,
        Json, Router,
    };
    use serde_json::json;

    #[tokio::test]
    async fn worker_join_weighted_dispatch_and_worker_leave_zero_drop_fallback() {
        let primary_hits = Arc::new(AtomicUsize::new(0));
        let p_hits = Arc::clone(&primary_hits);
        let primary_app = Router::new().route(
            "/v1/chat/completions",
            post(move |Json(payload): Json<Value>| {
                let p_hits = Arc::clone(&p_hits);
                async move {
                    p_hits.fetch_add(1, Ordering::SeqCst);
                    let want_stream = payload.get("stream").and_then(Value::as_bool).unwrap_or(false);
                    if want_stream {
                        let sse = concat!(
                            "data: {\"id\":\"p1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"primary-fallback-stream\"}}]}\n\n",
                            "data: [DONE]\n\n"
                        );
                        return Response::builder()
                            .status(StatusCode::OK)
                            .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                            .body(Body::from(sse))
                            .unwrap();
                    }
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(
                            json!({
                                "id": "p-ok",
                                "choices": [{ "message": { "role": "assistant", "content": "served-by-primary" } }]
                            })
                            .to_string(),
                        ))
                        .unwrap()
                }
            }),
        );
        let p_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_addr = p_listener.local_addr().unwrap();
        let p_srv = tokio::spawn(async move {
            let _ = axum::serve(p_listener, primary_app).await;
        });

        // Controllable remote SlotWorker (gate lets us hold in-flight requests during worker leave!)
        let worker_hits = Arc::new(AtomicUsize::new(0));
        let worker_entered = Arc::new(Notify::new());
        let worker_release = Arc::new(Notify::new());
        let w_hits = Arc::clone(&worker_hits);
        let w_entered = Arc::clone(&worker_entered);
        let w_release = Arc::clone(&worker_release);
        let worker_app = Router::new().route(
            "/v1/chat/completions",
            post(move |headers: HeaderMap| {
                let w_hits = Arc::clone(&w_hits);
                let w_entered = Arc::clone(&w_entered);
                let w_release = Arc::clone(&w_release);
                async move {
                    let auth = headers
                        .get(header::AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("");
                    if auth != "Bearer host-secret" {
                        return Response::builder()
                            .status(StatusCode::UNAUTHORIZED)
                            .body(Body::from("unauthorized"))
                            .unwrap();
                    }
                    w_hits.fetch_add(1, Ordering::SeqCst);
                    w_entered.notify_waiters();
                    w_release.notified().await;
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(
                            json!({
                                "id": "w-ok",
                                "choices": [{ "message": { "role": "assistant", "content": "served-by-worker" } }]
                            })
                            .to_string(),
                        ))
                        .unwrap()
                }
            }),
        );
        let w_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let w_addr = w_listener.local_addr().unwrap();
        let w_srv = tokio::spawn(async move {
            let _ = axum::serve(w_listener, worker_app).await;
        });

        let pool = MultiNodeSlotPool::new_solo("127.0.0.1", p_addr.port(), 2);
        let init_stats = pool.stats();
        assert_eq!(init_stats.pool_mode, PoolMode::Solo);
        assert_eq!(init_stats.backends.len(), 1);
        assert_eq!(init_stats.backends[0].weight, 1.0);
        assert_eq!(init_stats.backends[0].pool_mode, PoolMode::Solo);
        assert_eq!(init_stats.backends[0].max_slots, 2);
        assert_eq!(init_stats.backends[0].active_slots, 0);
        assert!(init_stats.backends[0].healthy);

        // 1. Worker joins atomically with higher weight (3.0 vs primary 1.0)
        let joined_stats = pool
            .update_backends(ClusterBackendsUpdate {
                cluster_epoch: 1,
                pool_mode: PoolMode::ParallelSlots,
                rpc_reconfiguring: false,
                rpc_reconfig_hold_timeout_ms: None,
                primary: BackendSpec {
                    node_id: "server-1".into(),
                    base_url: format!("http://{p_addr}"),
                    max_slots: 2,
                    weight: 1.0,
                    auth_token: None,
                    link_class: "loopback".into(),
                    ..BackendSpec::default()
                },
                workers: vec![BackendSpec {
                    node_id: "host-1".into(),
                    base_url: format!("http://{w_addr}"),
                    max_slots: 2,
                    weight: 3.0,
                    auth_token: Some("host-secret".into()),
                    link_class: "ethernetDirect".into(),
                    ..BackendSpec::default()
                }],
            })
            .expect("worker join update succeeds");
        assert_eq!(joined_stats.pool_mode, PoolMode::ParallelSlots);
        assert_eq!(joined_stats.backends.len(), 2);
        assert_eq!(joined_stats.backends[0].weight, 1.0);
        assert_eq!(joined_stats.backends[0].pool_mode, PoolMode::ParallelSlots);
        assert_eq!(joined_stats.backends[1].node_id, "host-1");
        assert_eq!(joined_stats.backends[1].weight, 3.0);
        assert_eq!(joined_stats.backends[1].max_slots, 2);
        assert_eq!(joined_stats.backends[1].pool_mode, PoolMode::ParallelSlots);
        assert!(joined_stats.backends[1].healthy);

        // 2. Weighted dispatch: idle first request picks higher-weight host-1 (3.0 > 1.0);
        //    keep it in-flight while verifying live activeSlots and then removing host-1 (entering training)!
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(2))
            .tcp_nodelay(true)
            .build()
            .unwrap();

        let pool_in_flight = Arc::clone(&pool);
        let client_in_flight = client.clone();
        let in_flight_task = tokio::spawn(async move {
            pool_in_flight
                .dispatch_upstream(
                    &client_in_flight,
                    "interactive",
                    None,
                    "/v1/chat/completions",
                    false,
                    |slot_id| json!({ "id_slot": slot_id, "stream": false }),
                )
                .await
        });

        tokio::time::timeout(Duration::from_secs(2), worker_entered.notified())
            .await
            .expect("weighted dispatch must route first request to higher-weight host-1");

        let live_stats = pool.stats();
        let host_live = live_stats
            .backends
            .iter()
            .find(|b| b.node_id == "host-1")
            .unwrap();
        assert_eq!(host_live.active_slots, 1, "live stats must show activeSlots=1 on host-1");
        assert_eq!(host_live.max_slots, 2);
        assert_eq!(host_live.weight, 3.0);
        assert_eq!(host_live.pool_mode, PoolMode::ParallelSlots);
        assert!(host_live.healthy);

        // 3. Worker leaves / enters training WHILE in-flight request is still running on host-1!
        let left_stats = pool
            .update_backends(ClusterBackendsUpdate {
                cluster_epoch: 2,
                pool_mode: PoolMode::Solo,
                rpc_reconfiguring: false,
                rpc_reconfig_hold_timeout_ms: None,
                primary: BackendSpec {
                    node_id: "server-1".into(),
                    base_url: format!("http://{p_addr}"),
                    max_slots: 2,
                    weight: 1.0,
                    auth_token: None,
                    link_class: "loopback".into(),
                    ..BackendSpec::default()
                },
                workers: vec![],
            })
            .expect("worker leave update succeeds");
        assert_eq!(left_stats.pool_mode, PoolMode::Solo);
        assert_eq!(left_stats.backends.len(), 1);
        assert_eq!(left_stats.backends[0].node_id, "server-1");

        // Release in-flight worker request -> MUST finish cleanly with zero drop!
        worker_release.notify_waiters();
        let in_flight_resp = in_flight_task
            .await
            .unwrap()
            .expect("in-flight request on leaving worker must complete without drop");
        match in_flight_resp {
            PoolUpstreamResponse::Buffered { guard, status, body, .. } => {
                assert_eq!(guard.node_id(), "host-1");
                assert_eq!(status, reqwest::StatusCode::OK);
                assert!(String::from_utf8_lossy(&body).contains("served-by-worker"));
            }
            PoolUpstreamResponse::Stream { .. } => panic!("expected buffered response"),
        }

        // Next request after worker left routes straight to ServerPC primary
        let solo_resp = pool
            .dispatch_upstream(
                &client,
                "interactive",
                None,
                "/v1/chat/completions",
                false,
                |slot_id| json!({ "id_slot": slot_id, "stream": false }),
            )
            .await
            .expect("solo request routes to primary");
        match solo_resp {
            PoolUpstreamResponse::Buffered { guard, status, body, .. } => {
                assert_eq!(guard.node_id(), "server-1");
                assert_eq!(status, reqwest::StatusCode::OK);
                assert!(String::from_utf8_lossy(&body).contains("served-by-primary"));
            }
            PoolUpstreamResponse::Stream { .. } => panic!("expected buffered response"),
        }

        // 4. Pre-first-token retry fallback when remote SlotWorker stops (401 auth mismatch + hard stop)
        pool.update_backends(ClusterBackendsUpdate {
            cluster_epoch: 3,
            pool_mode: PoolMode::ParallelSlots,
            rpc_reconfiguring: false,
            rpc_reconfig_hold_timeout_ms: None,
            primary: BackendSpec {
                node_id: "server-1".into(),
                base_url: format!("http://{p_addr}"),
                max_slots: 2,
                weight: 1.0,
                auth_token: None,
                link_class: "loopback".into(),
                ..BackendSpec::default()
            },
            workers: vec![BackendSpec {
                node_id: "host-1".into(),
                base_url: format!("http://{w_addr}"),
                max_slots: 2,
                weight: 5.0,
                auth_token: Some("stale-token".into()),
                link_class: "ethernetDirect".into(),
                ..BackendSpec::default()
            }],
        })
        .unwrap();

        let auth_fallback = pool
            .dispatch_upstream(
                &client,
                "interactive",
                None,
                "/v1/chat/completions",
                false,
                |slot_id| json!({ "id_slot": slot_id, "stream": false }),
            )
            .await
            .expect("401 from remote worker must transparently fall back to ServerPC primary");
        match auth_fallback {
            PoolUpstreamResponse::Buffered { guard, status, body, .. } => {
                assert_eq!(guard.node_id(), "server-1");
                assert_eq!(status, reqwest::StatusCode::OK);
                assert!(String::from_utf8_lossy(&body).contains("served-by-primary"));
            }
            PoolUpstreamResponse::Stream { .. } => panic!("expected buffered response"),
        }
        let stats_after_401 = pool.stats();
        let w_401 = stats_after_401
            .backends
            .iter()
            .find(|b| b.node_id == "host-1")
            .unwrap();
        assert!(!w_401.healthy);
        assert!(w_401.circuit_open);

        // Hard-stop worker server and re-enable at epoch 4 -> streaming request MUST fall back to primary!
        w_srv.abort();
        pool.update_backends(ClusterBackendsUpdate {
            cluster_epoch: 4,
            pool_mode: PoolMode::ParallelSlots,
            rpc_reconfiguring: false,
            rpc_reconfig_hold_timeout_ms: None,
            primary: BackendSpec {
                node_id: "server-1".into(),
                base_url: format!("http://{p_addr}"),
                max_slots: 2,
                weight: 1.0,
                auth_token: None,
                link_class: "loopback".into(),
                ..BackendSpec::default()
            },
            workers: vec![BackendSpec {
                node_id: "host-1".into(),
                base_url: format!("http://{w_addr}"),
                max_slots: 2,
                weight: 5.0,
                auth_token: Some("host-secret".into()),
                link_class: "ethernetDirect".into(),
                ..BackendSpec::default()
            }],
        })
        .unwrap();

        let stream_fallback = pool
            .dispatch_upstream(
                &client,
                "interactive",
                None,
                "/v1/chat/completions",
                true,
                |slot_id| json!({ "id_slot": slot_id, "stream": true }),
            )
            .await
            .expect("stopped remote SlotWorker must fall back cleanly to ServerPC primary");
        match stream_fallback {
            PoolUpstreamResponse::Stream {
                guard,
                status,
                first_chunk,
                mut stream,
                ..
            } => {
                assert_eq!(guard.node_id(), "server-1");
                assert_eq!(status, reqwest::StatusCode::OK);
                let mut collected = String::new();
                if let Some(fc) = first_chunk {
                    collected.push_str(&String::from_utf8_lossy(&fc));
                }
                while let Some(chunk) = stream.next().await {
                    collected.push_str(&String::from_utf8_lossy(&chunk.unwrap()));
                }
                assert!(collected.contains("primary-fallback-stream"));
            }
            PoolUpstreamResponse::Buffered { .. } => panic!("expected streaming response"),
        }

        let final_stats = pool.stats();
        let dead_worker = final_stats
            .backends
            .iter()
            .find(|b| b.node_id == "host-1")
            .unwrap();
        assert!(!dead_worker.healthy);
        assert!(dead_worker.circuit_open);
        assert!(primary_hits.load(Ordering::SeqCst) >= 3);
        assert_eq!(worker_hits.load(Ordering::SeqCst), 1);

        p_srv.abort();
    }

    #[tokio::test]
    async fn set_reconfiguring_holds_and_releases_and_fastest_gpu_wins_idle_tiebreak() {
        let pool = MultiNodeSlotPool::new_solo("127.0.0.1", 11436, 4);
        pool.update_backends(ClusterBackendsUpdate {
            cluster_epoch: 1,
            pool_mode: PoolMode::ParallelSlots,
            rpc_reconfiguring: false,
            rpc_reconfig_hold_timeout_ms: Some(10_000),
            primary: BackendSpec {
                node_id: "server-672".into(),
                base_url: "http://127.0.0.1:11436".into(),
                max_slots: 4,
                weight: 1.34,
                auth_token: None,
                link_class: "lan".into(),
                ..BackendSpec::default()
            },
            workers: vec![BackendSpec {
                node_id: "host-960".into(),
                base_url: "http://192.168.1.20:11442".into(),
                max_slots: 4,
                weight: 1.92,
                auth_token: Some("tok".into()),
                link_class: "lan".into(),
                ..BackendSpec::default()
            }],
        })
        .unwrap();

        // Idle single-stream tie-break must pick higher-bandwidth GPU (host-960) first!
        let g1 = pool.acquire("interactive", None).await;
        assert_eq!(g1.node_id(), "host-960");
        drop(g1);

        // set_reconfiguring(true) holds wait_if_reconfiguring until set_reconfiguring(false)
        let armed = pool.set_reconfiguring(true, Some(5_000));
        assert!(armed.rpc_reconfiguring);
        let pool_c = Arc::clone(&pool);
        let waiter = tokio::spawn(async move { pool_c.wait_if_reconfiguring().await });
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert!(!waiter.is_finished());
        let released = pool.set_reconfiguring(false, None);
        assert!(!released.rpc_reconfiguring);
        waiter.await.unwrap().expect("wait_if_reconfiguring should wake cleanly");
    }

    #[tokio::test]
    async fn half_open_single_probe_gate_and_circuit_transitions() {
        let pool_notify = Arc::new(Notify::new());
        let prefix_affinity = Arc::new(Mutex::new(PrefixAffinityTable::default()));
        let primary = BackendRuntime::new(
            &BackendSpec {
                node_id: "primary".into(),
                base_url: "http://127.0.0.1:11436".into(),
                max_slots: 2,
                weight: 1.0,
                auth_token: None,
                link_class: "loopback".into(),
                ..BackendSpec::default()
            },
            true,
            Arc::clone(&pool_notify),
            Arc::clone(&prefix_affinity),
        )
        .unwrap();
        let worker = BackendRuntime::new(
            &BackendSpec {
                node_id: "worker-1".into(),
                base_url: "http://192.168.1.30:11442".into(),
                max_slots: 2,
                weight: 5.0,
                auth_token: None,
                link_class: "lan".into(),
                ..BackendSpec::default()
            },
            false,
            Arc::clone(&pool_notify),
            Arc::clone(&prefix_affinity),
        )
        .unwrap();
        let (reconfig_tx, _) = watch::channel(false);
        let pool = MultiNodeSlotPool {
            inner: Mutex::new(PoolInner {
                cluster_epoch: 1,
                pool_mode: PoolMode::ParallelSlots,
                rpc_reconfiguring: false,
                primary,
                workers: vec![Arc::clone(&worker)],
                dispatch_counter: 0,
                army_config: ArmyConfig::default(),
            }),
            prefix_affinity,
            pool_notify,
            reconfig_tx,
            reconfig_hold_timeout_ms: AtomicU64::new(15_000),
            held_requests: AtomicUsize::new(0),
            circuit_cooldown: Duration::from_millis(35),
            worker_first_byte_timeout: DEFAULT_WORKER_FIRST_BYTE_TIMEOUT,
        };

        // 1. Degrade worker -> circuit opens; requests route to primary during cooldown.
        let g0 = pool.acquire("interactive", None).await;
        assert_eq!(g0.node_id(), "worker-1");
        g0.mark_degraded();
        drop(g0);

        let g_during_open = pool.acquire("interactive", None).await;
        assert_eq!(g_during_open.node_id(), "primary");
        drop(g_during_open);

        // 2. After cooldown expires, exactly ONE probe request enters HalfOpen on worker-1.
        tokio::time::sleep(Duration::from_millis(50)).await;
        let probe1 = pool.acquire("interactive", None).await;
        assert_eq!(probe1.node_id(), "worker-1");
        assert!(probe1.is_half_open_probe);

        // Occupy 1 slot on primary (load=0.5) so worker-1 (load=0.1) would normally win by weight.
        // While probe1 is in flight, a third concurrent request MUST still route to primary
        // (strict single-probe gate in HalfOpen { probe_in_flight: true }).
        let p_slot1 = pool.acquire("interactive", None).await;
        assert_eq!(p_slot1.node_id(), "primary");
        let p_slot2 = pool.acquire("interactive", None).await;
        assert_eq!(p_slot2.node_id(), "primary");
        drop(p_slot2);
        drop(p_slot1);

        // 3. Dropping an unsettled HalfOpen probe auto-reopens the circuit.
        drop(probe1);
        let after_unsettled_drop = pool.acquire("interactive", None).await;
        assert_eq!(after_unsettled_drop.node_id(), "primary");
        drop(after_unsettled_drop);

        // 4. After another cooldown, a probe that calls `mark_healthy()` closes the circuit
        //    and restores full multi-slot concurrency on worker-1.
        tokio::time::sleep(Duration::from_millis(50)).await;
        let probe2 = pool.acquire("interactive", None).await;
        assert_eq!(probe2.node_id(), "worker-1");
        probe2.mark_healthy();

        // First acquire takes idle primary (load 0.0 < worker 0.1), second takes worker-1 (load 0.1 < primary 0.5).
        let primary_slot = pool.acquire("interactive", None).await;
        assert_eq!(primary_slot.node_id(), "primary");
        let second_worker_slot = pool.acquire("interactive", None).await;
        assert_eq!(second_worker_slot.node_id(), "worker-1");
        assert_eq!(worker.active_slots(), 2);
        drop(second_worker_slot);
        drop(primary_slot);
        drop(probe2);
        assert_eq!(worker.active_slots(), 0);
    }

    #[test]
    fn prefix_affinity_bounded_eviction_and_circuit_open_pruning() {
        let mut table = PrefixAffinityTable::default();
        let cap = 20usize;
        for i in 0..cap {
            let node = if i % 2 == 0 { "worker-a" } else { "worker-b" };
            table.insert_bounded(&format!("prefix-{i}"), node, cap);
        }
        assert_eq!(table.entries.len(), cap);

        // Touch the earliest two entries so they become hot and must survive oldest-10% eviction.
        assert_eq!(table.get_and_touch("prefix-0").as_deref(), Some("worker-a"));
        assert_eq!(table.get_and_touch("prefix-1").as_deref(), Some("worker-b"));

        // Inserting one more entry at capacity evicts oldest 10% (2 entries: prefix-2 and prefix-3),
        // preserving ~90% of hot entries instead of wiping the table.
        table.insert_bounded("prefix-new", "worker-a", cap);
        assert_eq!(table.entries.len(), cap - 2 + 1);
        assert!(table.entries.contains_key("prefix-0"));
        assert!(table.entries.contains_key("prefix-1"));
        assert!(table.entries.contains_key("prefix-new"));
        assert!(!table.entries.contains_key("prefix-2"));
        assert!(!table.entries.contains_key("prefix-3"));

        // Circuit-open pruning removes every entry bound to the degraded worker while keeping others.
        table.prune_node("worker-a");
        assert!(table.entries.values().all(|e| e.node_id == "worker-b"));
        assert!(!table.entries.is_empty());
    }

    #[tokio::test]
    async fn tiered_army_pool_aggregates_past_five_routes_by_tier_and_sheds_under_backpressure() {
        let pool = MultiNodeSlotPool::new_solo("127.0.0.1", 11436, 4);
        let stats = pool
            .update_backends(ClusterBackendsUpdate {
                cluster_epoch: 7,
                pool_mode: PoolMode::ParallelSlots,
                rpc_reconfiguring: false,
                rpc_reconfig_hold_timeout_ms: None,
                primary: BackendSpec {
                    node_id: "heavy-primary".into(),
                    base_url: "http://127.0.0.1:11436".into(),
                    max_slots: 4,
                    weight: 1.0,
                    engine_kind: EngineKind::LlamaServer,
                    model_id: "qwen3.8-flash-next".into(),
                    tier: ModelTier::Heavy,
                    mgpu_device_count: 2,
                    kv_occupancy_pct: 20.0,
                    vram_free_mb: Some(12000),
                    ..BackendSpec::default()
                },
                workers: vec![BackendSpec {
                    node_id: "fast-worker-1".into(),
                    base_url: "http://192.168.1.50:11442".into(),
                    max_slots: 6,
                    weight: 1.0,
                    engine_kind: EngineKind::LlamaServer,
                    model_id: "qwen4-35b-a3b:iq4xs".into(),
                    tier: ModelTier::Fast,
                    mgpu_device_count: 1,
                    kv_occupancy_pct: 15.0,
                    vram_free_mb: Some(9000),
                    ..BackendSpec::default()
                }],
            })
            .expect("update_backends should succeed");

        assert_eq!(stats.total_healthy_slots, 10);
        assert_eq!(stats.heavy_tier_healthy_slots, 4);
        assert_eq!(stats.fast_tier_healthy_slots, 6);
        assert_eq!(stats.effective_max_parallel_agents, 10);
        assert!(!stats.any_backpressure);

        // Heavy request pins to heavy-primary; Fast request pins to fast-worker-1.
        let g_heavy = pool
            .acquire_tiered("interactive", Some("pref-h"), ModelTier::Heavy)
            .await
            .unwrap();
        assert_eq!(g_heavy.node_id(), "heavy-primary");

        let g_fast = pool
            .acquire_tiered("interactive", Some("pref-f"), ModelTier::Fast)
            .await
            .unwrap();
        assert_eq!(g_fast.node_id(), "fast-worker-1");
        drop(g_heavy);
        drop(g_fast);

        // Push both backends above 92% KV -> BackpressureShed.
        let shed_stats = pool
            .update_backends(ClusterBackendsUpdate {
                cluster_epoch: 8,
                pool_mode: PoolMode::ParallelSlots,
                rpc_reconfiguring: false,
                rpc_reconfig_hold_timeout_ms: None,
                primary: BackendSpec {
                    node_id: "heavy-primary".into(),
                    base_url: "http://127.0.0.1:11436".into(),
                    max_slots: 4,
                    weight: 1.0,
                    engine_kind: EngineKind::LlamaServer,
                    tier: ModelTier::Heavy,
                    kv_occupancy_pct: 95.0,
                    vram_free_mb: Some(400),
                    ..BackendSpec::default()
                },
                workers: vec![BackendSpec {
                    node_id: "fast-worker-1".into(),
                    base_url: "http://192.168.1.50:11442".into(),
                    max_slots: 6,
                    weight: 1.0,
                    engine_kind: EngineKind::LlamaServer,
                    tier: ModelTier::Fast,
                    kv_occupancy_pct: 96.0,
                    vram_free_mb: Some(300),
                    ..BackendSpec::default()
                }],
            })
            .unwrap();
        assert!(shed_stats.all_shed);
        assert_eq!(shed_stats.effective_max_parallel_agents, 0);

        let err = pool
            .acquire_tiered("interactive", None, ModelTier::Heavy)
            .await
            .err()
            .expect("must shed when all backends exceed 92% KV");
        assert!(matches!(err, PoolDispatchError::BackpressureShed));
    }
}
