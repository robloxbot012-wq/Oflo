//! jstack-router — Zero-GC native Rust 5-slot HTTP streaming gateway for llama-server.
//! Drop-in replacement for local-aide/engine/llama-router.mjs:
//! - Priority Lane 0 (interactive with work-stealing) + sticky X-Aide-Prefix-Hash -> id_slot affinity
//! - RAII SlotGuard guarantees instant slot release and upstream abort on client disconnect
//! - 100% Ollama-compatible /api/chat, /api/generate, /api/ps, /api/tags, /api/show, /api/version
//! - Zero-copy streaming /v1/* + /slots + /metrics + /health + /props pass-through
//! - Honest 503 during OS-verified active LoRA training (no static quiet-hours blackout)
//! - In-memory LRU response cache (512 entries, 128 MiB cap) keyed by activeModelDigest + prompt / X-Aide-Cache-Key

mod cluster_proxy;
mod embedded_engine;
mod lock_state;
mod multi_node_pool;
mod ollama_compat;
#[allow(dead_code)]
mod prefix_prewarmer;
#[allow(dead_code)]
mod pressure_steering;
#[allow(dead_code)]
mod radix_affinity;
#[allow(dead_code)]
mod swarm_microbatch;

use crate::cluster_proxy::{
    ClusterEndpointKind, ClusterRouterBridge, ClusterRuntimeConfig,
};
use crate::embedded_engine::EmbeddedOfloEngine;
use crate::lock_state::get_quiet_or_training_lock;
#[cfg(test)]
use crate::lock_state::{check_training_lock_paths, is_pid_alive};
use crate::ollama_compat::{
    convert_tool_calls_to_ollama, iso_now, ollama_timing_fields,
    translate_openai_sse_to_ollama_ndjson,
};
use crate::multi_node_pool::{
    extract_tok_per_sec_from_json, format_post_first_token_ollama_error,
    format_post_first_token_sse_error, ClusterBackendsUpdate, MultiNodeSlotPool,
    PoolDispatchError, PoolUpstreamResponse,
};
use axum::{
    body::Body,
    extract::{ConnectInfo, Request, State},
    http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode},
    response::{IntoResponse, Response},
    routing::{any, get, post},
    Router,
};
use bytes::Bytes;
use chrono::Utc;
use futures_util::StreamExt;
use oflo_core::{OfloConfig, OfloConfigStore, OfloRole, RoutingMode};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    env,
    fs,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokio::sync::{mpsc, oneshot};

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct EngineConfig {
    #[serde(default = "default_model_tag")]
    model_tag: String,
    #[serde(default = "default_model_family")]
    model_family: String,
    #[serde(default = "default_model_param_size")]
    model_param_size: String,
    #[serde(default = "default_model_quant")]
    model_quant: String,
    #[serde(default = "default_engine_host")]
    engine_host: String,
    #[serde(default = "default_engine_port")]
    engine_port: u16,
    #[serde(default = "default_router_host")]
    router_host: String,
    #[serde(default = "default_router_port")]
    router_port: u16,
    #[serde(default = "default_n_parallel")]
    n_parallel: usize,
    #[serde(default = "default_ctx_total")]
    ctx_total: u64,
    #[serde(default = "default_kv_unified_per_slot")]
    kv_unified_per_slot: Option<u64>,
    #[serde(default = "default_active_model_file")]
    active_model_file: String,
    #[serde(default = "default_ollama_blobs_dir")]
    ollama_blobs_dir: String,
    #[serde(default = "default_load_mode")]
    load_mode: String,
    #[serde(default)]
    cache_ram_mib: i64,
    #[serde(default)]
    spec_type: String,
    #[serde(default)]
    moe_cache_cpu_share: f32,
    #[serde(default)]
    topology_fingerprint: String,
    #[serde(default)]
    engine_mode: String,
    #[serde(default)]
    model_path: String,
    #[serde(default)]
    cluster: Option<ClusterRuntimeConfig>,
}

fn default_model_tag() -> String {
    env::var("LOCAL_AIDE_MODEL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "auto".to_string())
}
fn default_model_family() -> String { "gguf".to_string() }
fn default_model_param_size() -> String { "unknown".to_string() }
fn default_model_quant() -> String { "GGUF".to_string() }
fn default_engine_host() -> String { "127.0.0.1".to_string() }
fn default_engine_port() -> u16 { 11436 }
fn default_router_host() -> String { "0.0.0.0".to_string() }
fn default_router_port() -> u16 { 11434 }
fn default_n_parallel() -> usize { 5 }
fn default_ctx_total() -> u64 { 163840 }
fn default_kv_unified_per_slot() -> Option<u64> { Some(131072) }
fn default_active_model_file() -> String {
    let home = env::var("USERPROFILE").unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join("local-aide").join("state").join("active-model.json").to_string_lossy().into_owned()
}
fn default_ollama_blobs_dir() -> String {
    let home = env::var("USERPROFILE").unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join(".ollama").join("models").join("blobs").to_string_lossy().into_owned()
}
fn default_load_mode() -> String { "none".to_string() }

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            model_tag: default_model_tag(),
            model_family: default_model_family(),
            model_param_size: default_model_param_size(),
            model_quant: default_model_quant(),
            engine_host: default_engine_host(),
            engine_port: default_engine_port(),
            router_host: default_router_host(),
            router_port: default_router_port(),
            n_parallel: default_n_parallel(),
            ctx_total: default_ctx_total(),
            kv_unified_per_slot: default_kv_unified_per_slot(),
            active_model_file: default_active_model_file(),
            ollama_blobs_dir: default_ollama_blobs_dir(),
            load_mode: default_load_mode(),
            cache_ram_mib: 0,
            spec_type: String::new(),
            moe_cache_cpu_share: 0.0,
            topology_fingerprint: String::new(),
            engine_mode: String::new(),
            model_path: String::new(),
            cluster: None,
        }
    }
}

#[derive(Debug, Clone, Default)]
struct ParsedMtpCounters {
    draft_tokens: u64,
    accepted_tokens: u64,
    draft_steps: u64,
    pos0_accepted: u64,
    tokens_predicted_total: u64,
    tokens_predicted_seconds_total: f64,
    prompt_tokens_total: u64,
    prompt_seconds_total: f64,
    moe_cache_hits_total: u64,
    moe_cache_misses_total: u64,
    moe_cache_bytes_uploaded_total: u64,
    moe_cache_dio_bytes_total: u64,
}

#[derive(Debug, Clone, Default)]
struct StrataMetricsPrev {
    tokens_predicted: u64,
    tokens_predicted_secs: f64,
    prompt_tokens: u64,
    prompt_secs: f64,
    moe_cache_hits: u64,
    moe_cache_misses: u64,
    moe_cache_dio_bytes: u64,
}

/// Internal calibration message sent from `/metrics` scraper to the async persistence task.
#[derive(Debug, Clone, Copy)]
struct StrataCalMsg {
    sample: oflo_core::strata::StrataTelemetrySample,
    nvme_dio_gbps: Option<f64>,
    spec_accept_rate: Option<f64>,
    cache_fraction: Option<f64>,
    total_experts: Option<u32>,
}
#[derive(Debug, Clone)]
struct MtpTelemetryCache {
    fetched_at: Instant,
    payload: Value,
}

fn parse_prometheus_mtp_metrics(raw: &str) -> ParsedMtpCounters {
    let mut out = ParsedMtpCounters::default();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(metric) = parts.next() else { continue };
        let Some(val_str) = parts.next() else { continue };
        let Ok(val_f) = val_str.parse::<f64>() else { continue };
        if !val_f.is_finite() || val_f < 0.0 {
            continue;
        }
        let val = val_f.round() as u64;
        if metric == "llamacpp:spec_decode_num_draft_tokens_total"
            || metric == "oflo:spec_decode_num_draft_tokens_total"
        {
            out.draft_tokens = val;
        } else if metric == "llamacpp:spec_decode_num_accepted_tokens_total"
            || metric == "oflo:spec_decode_num_accepted_tokens_total"
        {
            out.accepted_tokens = val;
        } else if metric == "llamacpp:spec_decode_num_drafts_total"
            || metric == "oflo:spec_decode_num_drafts_total"
        {
            out.draft_steps = val;
        } else if (metric.starts_with("llamacpp:spec_decode_num_accepted_tokens_per_pos_total")
            || metric.starts_with("oflo:spec_decode_num_accepted_tokens_per_pos_total"))
            && metric.contains("position=\"0\"")
        {
            out.pos0_accepted = val;
        } else if metric == "llamacpp:tokens_predicted_total"
            || metric == "oflo:tokens_predicted_total"
        {
            out.tokens_predicted_total = val;
        } else if metric == "llamacpp:tokens_predicted_seconds_total"
            || metric == "oflo:tokens_predicted_seconds_total"
        {
            out.tokens_predicted_seconds_total = val_f;
        } else if metric == "llamacpp:prompt_tokens_total" || metric == "oflo:prompt_tokens_total" {
            out.prompt_tokens_total = val;
        } else if metric == "llamacpp:prompt_seconds_total"
            || metric == "oflo:prompt_seconds_total"
        {
            out.prompt_seconds_total = val_f;
        } else if metric == "llamacpp:moe_cache_hits_total"
            || metric == "oflo:moe_cache_hits_total"
        {
            out.moe_cache_hits_total = val;
        } else if metric == "llamacpp:moe_cache_misses_total"
            || metric == "oflo:moe_cache_misses_total"
        {
            out.moe_cache_misses_total = val;
        } else if metric == "llamacpp:moe_cache_bytes_uploaded_total"
            || metric == "oflo:moe_cache_bytes_uploaded_total"
        {
            out.moe_cache_bytes_uploaded_total = val;
        } else if metric == "llamacpp:moe_cache_dio_bytes_total"
            || metric == "oflo:moe_cache_dio_bytes_total"
        {
            out.moe_cache_dio_bytes_total = val;
        }
    }
    out
}

#[derive(Debug, Clone)]
struct SlotInfo {
    id: usize,
    busy: bool,
    lane: Option<String>,
    last_prefix_hash: Option<String>,
    last_used_ms: u64,
}

struct Waiter {
    lane: String,
    prefix_hash: Option<String>,
    tx: oneshot::Sender<usize>,
}

struct SchedulerInner {
    slots: Vec<SlotInfo>,
    wait_queue: VecDeque<Waiter>,
}

struct SlotScheduler {
    inner: Mutex<SchedulerInner>,
}

struct SlotGuard {
    scheduler: Arc<SlotScheduler>,
    slot_id: usize,
    released: bool,
}

impl SlotGuard {
    fn slot_id(&self) -> usize {
        self.slot_id
    }
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        if !self.released {
            self.released = true;
            self.scheduler.release(self.slot_id);
        }
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

impl SlotScheduler {
    fn new(max_slots: usize) -> Arc<Self> {
        let count = max_slots.max(1);
        let slots = (0..count)
            .map(|id| SlotInfo {
                id,
                busy: false,
                lane: None,
                last_prefix_hash: None,
                last_used_ms: 0,
            })
            .collect();
        Arc::new(Self {
            inner: Mutex::new(SchedulerInner {
                slots,
                wait_queue: VecDeque::new(),
            }),
        })
    }

    async fn acquire(self: &Arc<Self>, lane: &str, prefix_hash: Option<String>) -> SlotGuard {
        let rx_opt = {
            let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(slot_id) = Self::pick_free_slot(&st.slots, lane, prefix_hash.as_deref()) {
                let s = &mut st.slots[slot_id];
                s.busy = true;
                s.lane = Some(lane.to_string());
                if let Some(ph) = prefix_hash {
                    if s.last_prefix_hash.as_deref() != Some(ph.as_str()) {
                        s.last_prefix_hash = Some(ph);
                    }
                }
                s.last_used_ms = now_ms();
                return SlotGuard {
                    scheduler: Arc::clone(self),
                    slot_id,
                    released: false,
                };
            }
            let (tx, rx) = oneshot::channel();
            let waiter = Waiter {
                lane: lane.to_string(),
                prefix_hash,
                tx,
            };
            if lane == "interactive" {
                let pos = st
                    .wait_queue
                    .iter()
                    .position(|w| w.lane != "interactive")
                    .unwrap_or(st.wait_queue.len());
                st.wait_queue.insert(pos, waiter);
            } else {
                st.wait_queue.push_back(waiter);
            }
            Some(rx)
        };

        struct WaiterRxGuard {
            scheduler: Arc<SlotScheduler>,
            rx: Option<oneshot::Receiver<usize>>,
        }
        impl Drop for WaiterRxGuard {
            fn drop(&mut self) {
                if let Some(mut rx) = self.rx.take() {
                    rx.close();
                    if let Ok(slot_id) = rx.try_recv() {
                        self.scheduler.release(slot_id);
                    }
                }
            }
        }

        let mut rx_guard = WaiterRxGuard {
            scheduler: Arc::clone(self),
            rx: rx_opt,
        };
        let slot_id = rx_guard.rx.as_mut().unwrap().await.unwrap_or(0);
        rx_guard.rx = None;
        SlotGuard {
            scheduler: Arc::clone(self),
            slot_id,
            released: false,
        }
    }

    fn pick_free_slot(slots: &[SlotInfo], lane: &str, prefix_hash: Option<&str>) -> Option<usize> {
        if let Some(ph) = prefix_hash {
            if let Some(exact) = slots
                .iter()
                .find(|s| !s.busy && s.last_prefix_hash.as_deref() == Some(ph))
            {
                return Some(exact.id);
            }
        }
        if lane == "interactive" {
            if let Some(cold0) = slots
                .iter()
                .find(|s| !s.busy && s.id == 0 && s.last_prefix_hash.is_none())
            {
                return Some(cold0.id);
            }
            if let Some(cold_any) = slots
                .iter()
                .find(|s| !s.busy && s.last_prefix_hash.is_none())
            {
                return Some(cold_any.id);
            }
        } else {
            if let Some(cold_nz) = slots
                .iter()
                .find(|s| !s.busy && s.id != 0 && s.last_prefix_hash.is_none())
            {
                return Some(cold_nz.id);
            }
            if let Some(best_nz) = slots
                .iter()
                .filter(|s| !s.busy && s.id != 0)
                .min_by_key(|s| s.last_used_ms)
            {
                return Some(best_nz.id);
            }
        }
        slots
            .iter()
            .filter(|s| !s.busy)
            .min_by_key(|s| s.last_used_ms)
            .map(|s| s.id)
    }

    fn release(&self, slot_id: usize) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if slot_id >= st.slots.len() {
            return;
        }
        st.slots[slot_id].busy = false;
        st.slots[slot_id].lane = None;
        st.slots[slot_id].last_used_ms = now_ms();

        let last_prefix = st.slots[slot_id].last_prefix_hash.clone();
        while !st.wait_queue.is_empty() {
            let top_lane = st.wait_queue[0].lane.clone();
            let mut idx = 0usize;
            if let Some(ref lp) = last_prefix {
                if let Some(match_idx) = st
                    .wait_queue
                    .iter()
                    .position(|w| w.lane == top_lane && w.prefix_hash.as_deref() == Some(lp.as_str()))
                {
                    idx = match_idx;
                }
            }
            if let Some(next) = st.wait_queue.remove(idx) {
                st.slots[slot_id].busy = true;
                st.slots[slot_id].lane = Some(next.lane);
                if let Some(ph) = next.prefix_hash {
                    st.slots[slot_id].last_prefix_hash = Some(ph);
                }
                st.slots[slot_id].last_used_ms = now_ms();
                if next.tx.send(slot_id).is_ok() {
                    return;
                }
                // Receiver dropped before waking; undo assignment and try next waiter
                st.slots[slot_id].busy = false;
                st.slots[slot_id].lane = None;
            }
        }
    }

    fn snapshot(&self) -> (usize, usize, Vec<SlotStatusDto>) {
        let st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let slots = st
            .slots
            .iter()
            .map(|s| SlotStatusDto {
                id: s.id,
                busy: s.busy,
                lane: s.lane.clone(),
                has_prefix: s.last_prefix_hash.is_some(),
            })
            .collect();
        (st.slots.len(), st.wait_queue.len(), slots)
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SlotStatusDto {
    id: usize,
    busy: bool,
    lane: Option<String>,
    has_prefix: bool,
}

const CACHE_MAX_ENTRIES: usize = 512;
const CACHE_MAX_BYTES: usize = 128 * 1024 * 1024;
const CACHE_MAX_ENTRY_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone)]
struct CachedResponse {
    content_type: String,
    body: Bytes,
}

struct LruCacheInner {
    seq: u64,
    total_bytes: usize,
    entries: HashMap<String, (u64, CachedResponse)>,
    order: BTreeMap<u64, String>,
}

struct ResponseCache {
    inner: Mutex<LruCacheInner>,
    max_entries: usize,
    max_bytes: usize,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl ResponseCache {
    fn new(max_entries: usize, max_bytes: usize) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(LruCacheInner {
                seq: 0,
                total_bytes: 0,
                entries: HashMap::new(),
                order: BTreeMap::new(),
            }),
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(1024),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        })
    }

    fn get(&self, key: &str) -> Option<CachedResponse> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let next_seq = inner.seq.wrapping_add(1);
        if let Some((old_seq, resp)) = inner.entries.get_mut(key) {
            let prev = *old_seq;
            *old_seq = next_seq;
            let cloned = resp.clone();
            inner.seq = next_seq;
            inner.order.remove(&prev);
            inner.order.insert(next_seq, key.to_string());
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Some(cloned);
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    fn put(&self, key: String, resp: CachedResponse) {
        let entry_bytes = resp.body.len() + resp.content_type.len() + key.len();
        if entry_bytes > self.max_bytes || resp.body.len() > CACHE_MAX_ENTRY_BYTES {
            return;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((old_seq, old_resp)) = inner.entries.remove(&key) {
            inner.order.remove(&old_seq);
            let old_bytes = old_resp.body.len() + old_resp.content_type.len() + key.len();
            inner.total_bytes = inner.total_bytes.saturating_sub(old_bytes);
        }
        while (inner.entries.len() >= self.max_entries || inner.total_bytes + entry_bytes > self.max_bytes)
            && !inner.order.is_empty()
        {
            if let Some((_, oldest_key)) = inner.order.pop_first() {
                if let Some((_, old_resp)) = inner.entries.remove(&oldest_key) {
                    let old_bytes = old_resp.body.len() + old_resp.content_type.len() + oldest_key.len();
                    inner.total_bytes = inner.total_bytes.saturating_sub(old_bytes);
                }
            }
        }
        inner.seq = inner.seq.wrapping_add(1);
        let seq = inner.seq;
        inner.total_bytes += entry_bytes;
        inner.order.insert(seq, key.clone());
        inner.entries.insert(key, (seq, resp));
    }

    fn stats(&self) -> (u64, u64, usize, usize) {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
            inner.entries.len(),
            inner.total_bytes,
        )
    }
}

struct VramCache {
    bytes: u64,
    sampled_at: Instant,
}

struct RoutingModeCache {
    mtime: Option<SystemTime>,
    len: Option<u64>,
    mode: RoutingMode,
}

impl Default for RoutingModeCache {
    fn default() -> Self {
        Self {
            mtime: None,
            len: None,
            mode: RoutingMode::Medium,
        }
    }
}

struct ActiveModelCache {
    manifest_mtime: Option<SystemTime>,
    manifest_len: Option<u64>,
    active_mtime: Option<SystemTime>,
    active_len: Option<u64>,
    digest: String,
    version: String,
    size_bytes: u64,
}

struct AppState {
    cfg: EngineConfig,
    config_dir: PathBuf,
    oflo_store: OfloConfigStore,
    engine_host: String,
    engine_port: u16,
    max_slots: usize,
    slot_ctx_cap: u64,
    scheduler: Arc<SlotScheduler>,
    multi_node_pool: Arc<MultiNodeSlotPool>,
    client: reqwest::Client,
    vram_cache: Mutex<Option<VramCache>>,
    routing_cache: Mutex<RoutingModeCache>,
    active_model_cache: Mutex<Option<ActiveModelCache>>,
    mtp_cache: Mutex<Option<MtpTelemetryCache>>,
    strata_metrics_prev: Mutex<StrataMetricsPrev>,
    strata_cal_tx: Option<tokio::sync::mpsc::Sender<StrataCalMsg>>,
    response_cache: Arc<ResponseCache>,
    cluster_bridge: Arc<ClusterRouterBridge>,
    embedded_engine: Option<Arc<EmbeddedOfloEngine>>,
    radix_affinity: Arc<radix_affinity::RadixAffinityRouter>,
    local_pressure: Arc<pressure_steering::AtomicEnginePressure>,
    prewarm_guard: Arc<prefix_prewarmer::ForegroundActivityGuard>,
    confidence_probe_cfg: oflo_core::confidence_escalation::ConfidenceProbeConfig,
    engine_watchdog: Arc<oflo_core::CrashWatchdog>,
}

#[derive(Debug, Clone)]
struct EffectiveModelMeta {
    tag: String,
    family: String,
    param_size: String,
    quant: String,
    digest: String,
    size_bytes: u64,
}

impl AppState {
    fn load_live_oflo_config(&self) -> Option<OfloConfig> {
        if self.oflo_store.config_path().is_file() {
            Some(self.oflo_store.load())
        } else {
            None
        }
    }

    /// Reads active `OfloConfig.routing.mode` cheaply using cached `(mtime, len)` metadata,
    /// reloading from disk only when `oflo-config.json` changes.
    fn effective_routing_mode(&self) -> RoutingMode {
        if let Ok(raw) = env::var("OFLO_ROUTING_MODE") {
            if let Some(m) = RoutingMode::parse_loose(&raw) {
                return m;
            }
        }
        let meta = fs::metadata(self.oflo_store.config_path()).ok();
        let mtime = meta.as_ref().and_then(|m| m.modified().ok());
        let len = meta.as_ref().map(|m| m.len());
        let mut cache = self.routing_cache.lock().unwrap_or_else(|e| e.into_inner());
        if cache.mtime == mtime && cache.len == len && (mtime.is_some() || len.is_none()) {
            return cache.mode;
        }
        let mode = self
            .load_live_oflo_config()
            .map(|c| c.routing.mode)
            .unwrap_or(RoutingMode::Medium);
        cache.mtime = mtime;
        cache.len = len;
        cache.mode = mode;
        mode
    }

    /// Force-refreshes cached `OfloConfig.routing.mode` (called on `/router/status` & `/router/health`).
    fn refresh_routing_mode(&self) -> RoutingMode {
        if let Ok(raw) = env::var("OFLO_ROUTING_MODE") {
            if let Some(m) = RoutingMode::parse_loose(&raw) {
                return m;
            }
        }
        let meta = fs::metadata(self.oflo_store.config_path()).ok();
        let mtime = meta.as_ref().and_then(|m| m.modified().ok());
        let len = meta.as_ref().map(|m| m.len());
        let mode = self
            .load_live_oflo_config()
            .map(|c| c.routing.mode)
            .unwrap_or(RoutingMode::Medium);
        let mut cache = self.routing_cache.lock().unwrap_or_else(|e| e.into_inner());
        cache.mtime = mtime;
        cache.len = len;
        cache.mode = mode;
        mode
    }

    fn effective_role(&self) -> String {
        if let Ok(explicit) = env::var("LOCAL_AIDE_ROUTER_ROLE") {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() {
                return trimmed.to_ascii_lowercase();
            }
        }
        if let Some(cfg) = self.load_live_oflo_config() {
            return match cfg.role {
                OfloRole::Host => "host".to_string(),
                OfloRole::Standalone => "standalone".to_string(),
                OfloRole::Client => "client".to_string(),
                OfloRole::Cluster => "cluster".to_string(),
            };
        }
        "host".to_string()
    }

    fn effective_model_meta(&self) -> EffectiveModelMeta {
        let info = read_active_model_info(self);
        let mut tag = self.cfg.model_tag.clone();
        let mut family = self.cfg.model_family.clone();
        let mut param_size = self.cfg.model_param_size.clone();
        let mut quant = self.cfg.model_quant.clone();
        let mut digest = info.digest;
        let mut size_bytes = info.size_bytes;

        if let Some(oflo) = self.load_live_oflo_config() {
            let live_tag = oflo.active_model.tag.trim();
            if !live_tag.is_empty() {
                let tag_changed = !live_tag.eq_ignore_ascii_case(&tag);
                tag = live_tag.to_string();
                if !oflo.active_model.family.trim().is_empty() {
                    family = oflo.active_model.family.trim().to_string();
                }
                if !oflo.active_model.param_size.trim().is_empty() {
                    param_size = oflo.active_model.param_size.trim().to_string();
                }
                if !oflo.active_model.quant.trim().is_empty() {
                    quant = oflo.active_model.quant.trim().to_string();
                }
                let live_digest = oflo
                    .active_model
                    .digest
                    .trim()
                    .trim_start_matches("sha256:");
                if !live_digest.is_empty()
                    && (digest.is_empty()
                        || tag_changed
                        || live_tag.to_ascii_lowercase().starts_with("gguf/"))
                {
                    digest = live_digest.to_string();
                }
                if oflo.active_model.size_bytes > 0
                    && (size_bytes == 0
                        || tag_changed
                        || live_tag.to_ascii_lowercase().starts_with("gguf/"))
                {
                    size_bytes = oflo.active_model.size_bytes as u64;
                }
            }
        }

        EffectiveModelMeta {
            tag,
            family,
            param_size,
            quant,
            digest,
            size_bytes,
        }
    }

    fn effective_request_model(&self, body: &Value) -> String {
        if let Some(req) = body
            .get("model")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
        {
            return req.to_string();
        }
        let meta = self.effective_model_meta();
        if !meta.tag.trim().is_empty() {
            meta.tag
        } else {
            self.cfg.model_tag.clone()
        }
    }

    fn effective_cache_digest(&self) -> String {
        let meta = self.effective_model_meta();
        format!("{}:{}", meta.tag.to_ascii_lowercase(), meta.digest)
    }
}

fn normalize_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn build_cache_key(
    endpoint: &str,
    headers: &HeaderMap,
    body: &Value,
    active_digest: &str,
    want_stream: bool,
) -> Option<String> {
    if headers
        .get("x-aide-no-cache")
        .and_then(|h| h.to_str().ok())
        .map(|s| s.trim() == "1" || s.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
    {
        return None;
    }
    if let Some(cc) = headers.get(header::CACHE_CONTROL).and_then(|h| h.to_str().ok()) {
        let low = cc.to_ascii_lowercase();
        if low.contains("no-store") || low.contains("no-cache") {
            return None;
        }
    }

    let mut hasher = Sha256::new();
    hasher.update(endpoint.as_bytes());
    hasher.update(b"|");
    hasher.update(if want_stream { b"stream".as_slice() } else { b"sync".as_slice() });
    hasher.update(b"|");
    hasher.update(active_digest.as_bytes());
    hasher.update(b"|");

    if let Some(explicit) = headers
        .get("x-aide-cache-key")
        .and_then(|h| h.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        hasher.update(b"explicit:");
        hasher.update(explicit.as_bytes());
        return Some(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect());
    }

    let temp = body
        .get("temperature")
        .and_then(Value::as_f64)
        .or_else(|| body.get("options").and_then(|o| o.get("temperature")).and_then(Value::as_f64))?;
    if temp > 0.2 {
        return None;
    }

    let model = body.get("model").and_then(Value::as_str).unwrap_or("");
    hasher.update(model.as_bytes());
    hasher.update(b"|");
    if let Some(msgs) = body.get("messages").and_then(Value::as_array) {
        if msgs.is_empty() {
            return None;
        }
        for m in msgs {
            if m.get("tool_calls")
                .is_some_and(|v| !v.is_null() && v.as_array().is_none_or(|a| !a.is_empty()))
            {
                return None;
            }
            let role = m.get("role").and_then(Value::as_str).unwrap_or("");
            let content = match m.get("content") {
                Some(Value::String(s)) => s.as_str(),
                None | Some(Value::Null) => "",
                Some(_) => return None,
            };
            hasher.update(role.as_bytes());
            hasher.update(b":");
            hasher.update(normalize_ws(content).as_bytes());
            hasher.update(b"\n");
        }
    } else {
        let prompt = body.get("prompt").and_then(Value::as_str)?;
        if prompt.trim().is_empty() {
            return None;
        }
        let sys = body.get("system").and_then(Value::as_str).unwrap_or("");
        hasher.update(normalize_ws(sys).as_bytes());
        hasher.update(b"\n");
        hasher.update(normalize_ws(prompt).as_bytes());
    }

    let max_tok = body
        .get("max_tokens")
        .or_else(|| body.get("max_completion_tokens"))
        .or_else(|| body.get("options").and_then(|o| o.get("num_predict")))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    hasher.update(format!("|t={temp:.3}|max={max_tok}").as_bytes());
    if let Some(fmt) = body.get("format").or_else(|| body.get("response_format")) {
        hasher.update(b"|fmt=");
        hasher.update(fmt.to_string().as_bytes());
    }
    if let Some(think) = body
        .get("think")
        .or_else(|| body.get("enable_thinking"))
        .or_else(|| body.get("chat_template_kwargs"))
    {
        hasher.update(b"|think=");
        hasher.update(think.to_string().as_bytes());
    }
    if let Some(tools) = body.get("tools") {
        hasher.update(b"|tools=");
        hasher.update(tools.to_string().as_bytes());
    }
    Some(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

fn cached_http_response(resp: CachedResponse) -> Response {
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, resp.content_type)
        .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
        .header("X-Aide-Cache", "HIT")
        .body(Body::from(resp.body))
        .unwrap()
}

struct ActiveModelInfo {
    digest: String,
    version: String,
    size_bytes: u64,
}

fn read_active_model_info(state: &AppState) -> ActiveModelInfo {
    let manifest_path = state.config_dir.join("active-shards.manifest.json");
    let manifest_meta = fs::metadata(&manifest_path).ok();
    let manifest_mtime = manifest_meta.as_ref().and_then(|m| m.modified().ok());
    let manifest_len = manifest_meta.as_ref().map(|m| m.len());

    let default_am = default_active_model_file();
    let active_path_str = if !state.cfg.active_model_file.is_empty() {
        state.cfg.active_model_file.as_str()
    } else {
        default_am.as_str()
    };
    let active_meta = if !active_path_str.is_empty() {
        fs::metadata(active_path_str).ok()
    } else {
        None
    };
    let active_mtime = active_meta.as_ref().and_then(|m| m.modified().ok());
    let active_len = active_meta.as_ref().map(|m| m.len());

    {
        let cache = state
            .active_model_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(ref c) = *cache {
            if c.manifest_mtime == manifest_mtime
                && c.manifest_len == manifest_len
                && c.active_mtime == active_mtime
                && c.active_len == active_len
            {
                return ActiveModelInfo {
                    digest: c.digest.clone(),
                    version: c.version.clone(),
                    size_bytes: c.size_bytes,
                };
            }
        }
    }

    let resolved = (|| {
        if let Ok(raw) = fs::read_to_string(&manifest_path) {
            if let Ok(m) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) {
                let digest = m
                    .get("digest")
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .trim_start_matches("sha256:")
                    .trim()
                    .to_string();
                if !digest.is_empty() {
                    let size_bytes = m
                        .get("totalBytes")
                        .and_then(|x| x.as_u64())
                        .filter(|&n| n > 0)
                        .unwrap_or(21_474_836_480);
                    let version = m
                        .get("version")
                        .and_then(|x| x.as_str())
                        .unwrap_or("active")
                        .to_string();
                    return ActiveModelInfo {
                        digest,
                        version,
                        size_bytes,
                    };
                }
            }
        }
        let candidates = [state.cfg.active_model_file.as_str(), default_am.as_str()];
        for p in candidates {
            if p.is_empty() {
                continue;
            }
            if let Ok(raw) = fs::read_to_string(p) {
                if let Ok(j) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) {
                    let digest = j
                        .get("digest")
                        .and_then(|x| x.as_str())
                        .unwrap_or("")
                        .trim_start_matches("sha256:")
                        .trim()
                        .to_string();
                    if digest.is_empty() {
                        continue;
                    }
                    let blob =
                        Path::new(&state.cfg.ollama_blobs_dir).join(format!("sha256-{digest}"));
                    let size_bytes = fs::metadata(&blob)
                        .map(|m| m.len())
                        .unwrap_or(21_474_836_480);
                    let version = j
                        .get("version")
                        .and_then(|x| x.as_str())
                        .unwrap_or("active")
                        .to_string();
                    return ActiveModelInfo {
                        digest,
                        version,
                        size_bytes,
                    };
                }
            }
        }
        ActiveModelInfo {
            digest: String::new(),
            version: "unknown".to_string(),
            size_bytes: 0,
        }
    })();

    let mut cache = state
        .active_model_cache
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    *cache = Some(ActiveModelCache {
        manifest_mtime,
        manifest_len,
        active_mtime,
        active_len,
        digest: resolved.digest.clone(),
        version: resolved.version.clone(),
        size_bytes: resolved.size_bytes,
    });
    resolved
}

fn sample_vram_bytes(state: &AppState) -> u64 {
    if let Ok(guard) = state.vram_cache.lock() {
        if let Some(ref cached) = *guard {
            if cached.sampled_at.elapsed() < Duration::from_secs(2) {
                return cached.bytes;
            }
        }
    }
    let (total_mb, free_mb, _, _) = oflo_core::cluster::profiler::probe_live_gpu_telemetry();
    let used_mb = total_mb.saturating_sub(free_mb);
    let bytes = used_mb.saturating_mul(1024 * 1024);
    if let Ok(mut guard) = state.vram_cache.lock() {
        *guard = Some(VramCache {
            bytes,
            sampled_at: Instant::now(),
        });
    }
    bytes
}

fn extract_message_text_into(msg: &Value, dst: &mut String, max_chars: usize, current_chars: &mut usize) {
    if *current_chars >= max_chars {
        return;
    }
    if let Some(c) = msg.get("content").and_then(|c| c.as_str()) {
        if !dst.is_empty() && !c.is_empty() {
            dst.push('\n');
        }
        let rem = max_chars.saturating_sub(*current_chars);
        for ch in c.chars().take(rem) {
            dst.push(ch);
            *current_chars += 1;
        }
    } else if let Some(arr) = msg.get("content").and_then(|c| c.as_array()) {
        for part in arr {
            if *current_chars >= max_chars {
                break;
            }
            if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                if !dst.is_empty() && !t.is_empty() {
                    dst.push('\n');
                }
                let rem = max_chars.saturating_sub(*current_chars);
                for ch in t.chars().take(rem) {
                    dst.push(ch);
                    *current_chars += 1;
                }
            }
        }
    }
}

fn compute_prefix_hash(headers: &HeaderMap, messages: Option<&[Value]>) -> Option<String> {
    if let Some(v) = headers.get("x-aide-prefix-hash").and_then(|h| h.to_str().ok()) {
        let trimmed = v.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.chars().take(64).collect());
        }
    }
    let msgs = messages?;
    if msgs.is_empty() {
        return None;
    }
    // Hash stable system/developer prompt content (string or array parts) so multi-turn chats
    // stick to their warm KV slot. For system-less chats (e.g. Quick Test / CLI), hash the
    // invariant first message (`messages[0]`) so Turn 2+ reuses Turn 1's slot & KV cache.
    let mut anchor = String::new();
    let mut char_count = 0usize;
    for m in msgs {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
        if role == "system" || role == "developer" {
            extract_message_text_into(m, &mut anchor, 8192, &mut char_count);
        }
    }
    if anchor.trim().is_empty() && msgs.len() >= 2 {
        extract_message_text_into(&msgs[0], &mut anchor, 2048, &mut char_count);
    }
    if !anchor.trim().is_empty() {
        let mut h = Sha256::new();
        h.update(anchor.as_bytes());
        let hex: String = h.finalize().iter().take(8).map(|b| format!("{b:02x}")).collect();
        return Some(hex);
    }
    None
}

fn resolve_lane(headers: &HeaderMap, max_tokens: u64) -> &'static str {
    let hdr = headers
        .get("x-aide-priority")
        .and_then(|h| h.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    if matches!(hdr.as_str(), "interactive" | "high" | "0") {
        return "interactive";
    }
    if matches!(hdr.as_str(), "swarm" | "batch") {
        return "swarm";
    }
    if max_tokens > 0 && max_tokens <= 64 {
        return "interactive";
    }
    "swarm"
}

fn json_response(status: StatusCode, val: Value) -> Response {
    let mut resp = (status, axum::Json(val)).into_response();
    resp.headers_mut()
        .insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, HeaderValue::from_static("*"));
    resp
}

fn extract_task_tier_header(headers: &HeaderMap) -> String {
    headers
        .get("x-oflo-task-tier")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| {
            !s.is_empty()
                && s.len() <= 32
                && s.chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        })
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| "routine".to_string())
}

fn stamp_routing_headers(resp: &mut Response, mode: RoutingMode, task_tier: &str) {
    let hdrs = resp.headers_mut();
    hdrs.insert(
        HeaderName::from_static("x-oflo-route-mode"),
        HeaderValue::from_static(mode.as_str()),
    );
    if let Ok(tv) = HeaderValue::from_str(task_tier) {
        hdrs.insert(HeaderName::from_static("x-oflo-task-tier"), tv);
    }
}

#[cfg(test)]
fn build_llama_payload_from_ollama(o_body: &Value, slot_id: usize, state: &AppState) -> Value {
    build_llama_payload_from_ollama_opt(o_body, Some(slot_id), state)
}

fn build_llama_payload_from_ollama_opt(
    o_body: &Value,
    slot_id: Option<usize>,
    state: &AppState,
) -> Value {
    let opts = o_body.get("options").and_then(|v| v.as_object());
    let stream = o_body.get("stream").and_then(|v| v.as_bool()).unwrap_or(true);
    let model = state.effective_request_model(o_body);
    let messages = o_body
        .get("messages")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    let mut payload = Map::new();
    payload.insert("model".to_string(), json!(model));
    payload.insert("messages".to_string(), Value::Array(messages));
    payload.insert("stream".to_string(), json!(stream));
    payload.insert("cache_prompt".to_string(), json!(true));
    if let Some(sid) = slot_id {
        payload.insert("id_slot".to_string(), json!(sid));
    }

    if let Some(o) = opts {
        if let Some(temp) = o.get("temperature").and_then(|v| v.as_f64()) {
            payload.insert("temperature".to_string(), json!(temp));
            if temp == 0.0 {
                payload.insert("top_p".to_string(), json!(o.get("top_p").and_then(|v| v.as_f64()).unwrap_or(1.0)));
                payload.insert("top_k".to_string(), json!(o.get("top_k").and_then(|v| v.as_i64()).unwrap_or(0)));
                payload.insert("repeat_penalty".to_string(), json!(o.get("repeat_penalty").and_then(|v| v.as_f64()).unwrap_or(1.0)));
                payload.insert("min_p".to_string(), json!(o.get("min_p").and_then(|v| v.as_f64()).unwrap_or(0.0)));
            }
        }
        if let Some(v) = o.get("top_p").and_then(|v| v.as_f64()) { payload.insert("top_p".to_string(), json!(v)); }
        if let Some(v) = o.get("top_k").and_then(|v| v.as_i64()) { payload.insert("top_k".to_string(), json!(v)); }
        if let Some(v) = o.get("repeat_penalty").and_then(|v| v.as_f64()) { payload.insert("repeat_penalty".to_string(), json!(v)); }
        if let Some(v) = o.get("min_p").and_then(|v| v.as_f64()) { payload.insert("min_p".to_string(), json!(v)); }
        if let Some(v) = o.get("seed").and_then(|v| v.as_i64()) { payload.insert("seed".to_string(), json!(v)); }
        if let Some(np) = o.get("num_predict").and_then(|v| v.as_i64()) {
            if np > 0 {
                payload.insert("max_tokens".to_string(), json!((np as u64).min(state.slot_ctx_cap)));
            }
        }
        if let Some(stop) = o.get("stop").and_then(|v| v.as_array()) {
            if !stop.is_empty() {
                payload.insert("stop".to_string(), Value::Array(stop.clone()));
            }
        }
    }

    if let Some(tools) = o_body.get("tools").and_then(|v| v.as_array()) {
        if !tools.is_empty() {
            payload.insert("tools".to_string(), Value::Array(tools.clone()));
        }
    }
    if let Some(fmt) = o_body.get("format") {
        if fmt.as_str() == Some("json") {
            payload.insert("response_format".to_string(), json!({ "type": "json_object" }));
        } else if fmt.is_object() {
            payload.insert(
                "response_format".to_string(),
                json!({ "type": "json_schema", "json_schema": { "name": "schema", "schema": fmt } }),
            );
        }
    }
    if let Some(think) = o_body.get("think").and_then(|v| v.as_bool()) {
        payload.insert("chat_template_kwargs".to_string(), json!({ "enable_thinking": think }));
    }
    if stream {
        payload.insert("stream_options".to_string(), json!({ "include_usage": true }));
    }
    Value::Object(payload)
}

const UPSTREAM_RETRY_DELAYS_MS: [u64; 3] = [0, 25, 150];

fn build_upstream_client() -> reqwest::Client {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .read_timeout(Duration::from_secs(90))
        .pool_idle_timeout(Duration::from_secs(90))
        .pool_max_idle_per_host(32)
        .http1_only()
        .tcp_nodelay(true)
        .tcp_keepalive(Some(Duration::from_secs(30)))
        .no_proxy()
        .build()
        .expect("failed to construct reqwest client")
}

fn is_retryable_upstream_error(err: &reqwest::Error) -> bool {
    err.is_connect() || err.is_request()
}

pub(crate) async fn send_upstream_with_retry<F>(
    mut build_req: F,
) -> Result<reqwest::Response, reqwest::Error>
where
    F: FnMut() -> reqwest::RequestBuilder,
{
    let mut attempt = 0usize;
    loop {
        match build_req().send().await {
            Ok(resp) => return Ok(resp),
            Err(err) if is_retryable_upstream_error(&err) && attempt < UPSTREAM_RETRY_DELAYS_MS.len() => {
                tokio::time::sleep(Duration::from_millis(UPSTREAM_RETRY_DELAYS_MS[attempt])).await;
                attempt += 1;
            }
            Err(err) => return Err(err),
        }
    }
}

fn engine_unavailable_ollama_with_code(code: &str, detail: &str) -> Response {
    json_response(
        StatusCode::SERVICE_UNAVAILABLE,
        json!({
            "error": "engine_unavailable",
            "code": code,
            "errorCode": oflo_core::OfloErrorCode::EngineUnavailable.as_str(),
            "message": format!("oflo-engine unavailable or restarting: {detail}"),
            "hint": oflo_core::OfloErrorCode::EngineUnavailable.default_hint(),
            "retryable": true
        }),
    )
}

fn engine_unavailable_openai_with_code(code: &str, detail: &str) -> Response {
    json_response(
        StatusCode::SERVICE_UNAVAILABLE,
        json!({
            "error": {
                "message": format!("oflo-engine unavailable or restarting: {detail}"),
                "type": "service_unavailable",
                "code": code,
                "errorCode": oflo_core::OfloErrorCode::EngineUnavailable.as_str(),
                "hint": oflo_core::OfloErrorCode::EngineUnavailable.default_hint()
            },
            "errorCode": oflo_core::OfloErrorCode::EngineUnavailable.as_str(),
            "hint": oflo_core::OfloErrorCode::EngineUnavailable.default_hint(),
            "retryable": true
        }),
    )
}

fn engine_unavailable_openai_response(detail: &str) -> Response {
    engine_unavailable_openai_with_code("engine_restarting", detail)
}

async fn fetch_upstream_model_ids(state: &AppState) -> Vec<String> {
    let Ok(val) = fetch_engine_json(state, "/v1/models", 1200).await else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if let Some(arr) = val.get("data").and_then(Value::as_array) {
        for item in arr {
            if let Some(id) = item.get("id").and_then(Value::as_str).map(str::trim) {
                if !id.is_empty() && !out.iter().any(|x: &String| x.eq_ignore_ascii_case(id)) {
                    out.push(id.to_string());
                }
            }
        }
    }
    if out.is_empty() {
        if let Some(arr) = val.get("models").and_then(Value::as_array) {
            for item in arr {
                if let Some(id) = item
                    .get("name")
                    .or_else(|| item.get("model"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                {
                    if !id.is_empty() && !out.iter().any(|x: &String| x.eq_ignore_ascii_case(id)) {
                        out.push(id.to_string());
                    }
                }
            }
        }
    }
    out
}

async fn fetch_engine_json(state: &AppState, path: &str, timeout_ms: u64) -> Result<Value, String> {
    let url = format!("http://{}:{}{}", state.engine_host, state.engine_port, path);
    let res = state
        .client
        .get(&url)
        .timeout(Duration::from_millis(timeout_ms))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let status = res.status();
    if !status.is_success() {
        return Err(format!("Engine HTTP {}", status.as_u16()));
    }
    res.json::<Value>().await.map_err(|e| e.to_string())
}

async fn handle_api_version(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let tier = extract_task_tier_header(&headers);
    let mut resp = json_response(StatusCode::OK, json!({ "version": "0.40.22-jstack-router" }));
    stamp_routing_headers(&mut resp, state.effective_routing_mode(), &tier);
    resp
}

async fn handle_openai_models(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let tier = extract_task_tier_header(&headers);
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let meta = state.effective_model_meta();
    let mut ids: Vec<String> = Vec::new();
    if !meta.tag.trim().is_empty() {
        ids.push(meta.tag.clone());
    }
    for up_id in fetch_upstream_model_ids(&state).await {
        if !ids.iter().any(|x| x.eq_ignore_ascii_case(&up_id)) {
            ids.push(up_id);
        }
    }
    let data: Vec<Value> = ids
        .into_iter()
        .enumerate()
        .map(|(idx, id)| {
            json!({
                "id": id,
                "object": "model",
                "created": created,
                "owned_by": if idx == 0 { "oflo" } else { "llama-server" }
            })
        })
        .collect();
    let mut resp = json_response(
        StatusCode::OK,
        json!({
            "object": "list",
            "data": data
        }),
    );
    stamp_routing_headers(&mut resp, state.effective_routing_mode(), &tier);
    resp
}

async fn handle_api_tags(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let tier = extract_task_tier_header(&headers);
    let meta = state.effective_model_meta();
    let now = iso_now();
    let mut models: Vec<Value> = Vec::new();
    let mut seen: Vec<String> = Vec::new();

    if !meta.tag.trim().is_empty() {
        seen.push(meta.tag.clone());
        models.push(json!({
            "name": meta.tag,
            "model": meta.tag,
            "modified_at": now,
            "size": meta.size_bytes,
            "digest": meta.digest,
            "details": {
                "format": "gguf",
                "family": meta.family,
                "parameter_size": meta.param_size,
                "quantization_level": meta.quant
            }
        }));
    }

    for up_id in fetch_upstream_model_ids(&state).await {
        if !seen.iter().any(|x| x.eq_ignore_ascii_case(&up_id)) {
            seen.push(up_id.clone());
            models.push(json!({
                "name": up_id,
                "model": up_id,
                "modified_at": now,
                "size": meta.size_bytes,
                "digest": meta.digest,
                "details": {
                    "format": "gguf",
                    "family": meta.family,
                    "parameter_size": meta.param_size,
                    "quantization_level": meta.quant
                }
            }));
        }
    }

    let mut resp = json_response(StatusCode::OK, json!({ "models": models }));
    stamp_routing_headers(&mut resp, state.effective_routing_mode(), &tier);
    resp
}

async fn handle_api_ps(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let tier = extract_task_tier_header(&headers);
    let routing_mode = state.effective_routing_mode();
    let mut resp = handle_api_ps_inner(&state).await;
    stamp_routing_headers(&mut resp, routing_mode, &tier);
    resp
}

async fn handle_api_ps_inner(state: &Arc<AppState>) -> Response {
    let lock = get_quiet_or_training_lock(&state.oflo_store);
    if lock.locked {
        return json_response(StatusCode::OK, json!({ "models": [] }));
    }
    let health = match fetch_engine_json(state, "/health", 3000).await {
        Ok(h) => h,
        Err(_) => return json_response(StatusCode::OK, json!({ "models": [] })),
    };
    if health.get("status").and_then(|v| v.as_str()) != Some("ok") {
        return json_response(StatusCode::OK, json!({ "models": [] }));
    }
    let live_slots = fetch_engine_json(state, "/slots", 3000)
        .await
        .ok()
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default();
    let meta = state.effective_model_meta();
    let vram = sample_vram_bytes(state);
    let vram_bytes = if vram > 0 { vram } else { meta.size_bytes };
    let ctx_len = if !live_slots.is_empty() {
        let per = live_slots[0]
            .get("n_ctx")
            .and_then(|v| v.as_u64())
            .unwrap_or(state.slot_ctx_cap);
        per * (live_slots.len() as u64)
    } else {
        state.cfg.ctx_total
    };
    let expires = (Utc::now() + chrono::Duration::hours(1))
        .to_rfc3339_opts(chrono::SecondsFormat::Millis, true);
    json_response(
        StatusCode::OK,
        json!({
            "models": [{
                "name": meta.tag,
                "model": meta.tag,
                "size": meta.size_bytes,
                "digest": meta.digest,
                "size_vram": vram_bytes,
                "context_length": ctx_len,
                "expires_at": expires,
                "details": {
                    "format": "gguf",
                    "family": meta.family,
                    "parameter_size": meta.param_size,
                    "quantization_level": meta.quant
                }
            }]
        }),
    )
}

async fn handle_api_show(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let tier = extract_task_tier_header(&headers);
    let meta = state.effective_model_meta();
    let mut resp = json_response(
        StatusCode::OK,
        json!({
            "details": {
                "format": "gguf",
                "family": meta.family,
                "parameter_size": meta.param_size,
                "quantization_level": meta.quant
            },
            "parameters": format!("num_ctx {}\nnum_parallel {}", state.cfg.ctx_total, state.max_slots),
            "model_info": {
                "general.architecture": meta.family,
                "local_aide.engine": "llama-server",
                "local_aide.router": "jstack-router-rust",
                "local_aide.digest": meta.digest
            }
        }),
    );
    stamp_routing_headers(&mut resp, state.effective_routing_mode(), &tier);
    resp
}

async fn handle_router_health(State(state): State<Arc<AppState>>) -> Response {
    let lock = get_quiet_or_training_lock(&state.oflo_store);
    let role = state.effective_role();
    let routing_mode = state.refresh_routing_mode();
    let cluster_active = state.cluster_bridge.is_active();
    let (total_slots, free_slots) = if cluster_active {
        let (total, _q, slots) = state.scheduler.snapshot();
        (total, slots.iter().filter(|s| !s.busy).count())
    } else {
        let (total, _q, slots) = state.multi_node_pool.primary_slot_snapshot();
        (total, slots.iter().filter(|s| !s.busy).count())
    };
    let (cache_hits, cache_misses, cache_entries, cache_bytes) = state.response_cache.stats();
    let cluster_json = state.cluster_bridge.telemetry_json();
    if cluster_active {
        let info = read_active_model_info(&state);
        let meta = state.effective_model_meta();
        let degraded = cluster_json
            .get("degradedReason")
            .and_then(Value::as_str)
            .is_some();
        return json_response(
            if lock.locked { StatusCode::SERVICE_UNAVAILABLE } else { StatusCode::OK },
            json!({
                "ok": !lock.locked,
                "engine": "oflo-netcode-cluster",
                "router": "rust",
                "role": role,
                "routingMode": routing_mode.as_str(),
                "model": meta.tag,
                "upstream": format!("{}:{}", state.engine_host, state.engine_port),
                "digest": meta.digest,
                "version": info.version,
                "freeSlots": free_slots,
                "totalSlots": total_slots,
                "slotCtxCap": state.slot_ctx_cap,
                "locked": lock.locked,
                "lockReason": lock.reason,
                "trainingPid": lock.training_pid,
                "trainingPidAlive": lock.training_pid_alive,
                "cacheHits": cache_hits,
                "cacheMisses": cache_misses,
                "cacheEntries": cache_entries,
                "cacheBytes": cache_bytes,
                "clusterActive": true,
                "clusterDegraded": degraded,
                "cluster": cluster_json
            }),
        );
    }
    if let Some(ref embedded) = state.embedded_engine {
        let info = read_active_model_info(&state);
        let meta = state.effective_model_meta();
        return json_response(
            if lock.locked { StatusCode::SERVICE_UNAVAILABLE } else { StatusCode::OK },
            json!({
                "ok": !lock.locked,
                "engine": "oflo-engine-in-process-v8",
                "router": "rust",
                "role": role,
                "routingMode": routing_mode.as_str(),
                "model": meta.tag,
                "arch": embedded.engine().plan.hyper.raw_arch_name,
                "upstream": "in-process-v8",
                "digest": meta.digest,
                "version": info.version,
                "freeSlots": free_slots,
                "totalSlots": total_slots,
                "slotCtxCap": state.slot_ctx_cap,
                "locked": lock.locked,
                "lockReason": lock.reason,
                "trainingPid": lock.training_pid,
                "trainingPidAlive": lock.training_pid_alive,
                "cacheHits": cache_hits,
                "cacheMisses": cache_misses,
                "cacheEntries": cache_entries,
                "cacheBytes": cache_bytes,
                "clusterActive": false,
                "cluster": cluster_json
            }),
        );
    }
    match fetch_engine_json(&state, "/health", 2500).await {
        Ok(h) => {
            let ok = h.get("status").and_then(|v| v.as_str()) == Some("ok")
                || h.get("ok").and_then(|v| v.as_bool()) == Some(true);
            let info = read_active_model_info(&state);
            let meta = state.effective_model_meta();
            let pool_stats = state.multi_node_pool.stats();
            let pool_clustered = !matches!(
                pool_stats.pool_mode,
                crate::multi_node_pool::PoolMode::Solo
            );
            json_response(
                if ok { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE },
                json!({
                    "ok": ok,
                    "engine": if pool_clustered { "oflo-cluster-pool" } else { "llama-server" },
                    "router": "rust",
                    "role": role,
                    "routingMode": routing_mode.as_str(),
                    "model": meta.tag,
                    "upstream": format!("{}:{}", state.engine_host, state.engine_port),
                    "digest": meta.digest,
                    "version": info.version,
                    "freeSlots": free_slots,
                    "totalSlots": total_slots,
                    "slotCtxCap": state.slot_ctx_cap,
                    "locked": lock.locked,
                    "lockReason": lock.reason,
                    "trainingPid": lock.training_pid,
                    "trainingPidAlive": lock.training_pid_alive,
                    "cacheHits": cache_hits,
                    "cacheMisses": cache_misses,
                    "cacheEntries": cache_entries,
                    "cacheBytes": cache_bytes,
                    "clusterActive": pool_clustered,
                    "poolMode": pool_stats.pool_mode,
                    "cluster": cluster_json,
                    "watchdog": state.engine_watchdog.snapshot()
                }),
            )
        }
        Err(e) => json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({
                "ok": false,
                "engine": "oflo-engine",
                "router": "rust",
                "role": role,
                "routingMode": routing_mode.as_str(),
                "freeSlots": free_slots,
                "totalSlots": total_slots,
                "slotCtxCap": state.slot_ctx_cap,
                "locked": lock.locked,
                "lockReason": lock.reason,
                "trainingPid": lock.training_pid,
                "trainingPidAlive": lock.training_pid_alive,
                "cacheHits": cache_hits,
                "cacheMisses": cache_misses,
                "clusterActive": false,
                "cluster": cluster_json,
                "watchdog": state.engine_watchdog.snapshot(),
                "error": e,
                "errorCode": oflo_core::OfloErrorCode::EngineUnavailable.as_str(),
                "hint": oflo_core::OfloErrorCode::EngineUnavailable.default_hint()
            }),
        ),
    }
}

async fn scrape_pool_mtp_telemetry(state: &AppState) -> Value {
    {
        let cache = state.mtp_cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref c) = *cache {
            if c.fetched_at.elapsed() < Duration::from_secs(2) {
                return c.payload.clone();
            }
        }
    }
    let endpoints = state.multi_node_pool.backend_endpoints();
    let total_backends = endpoints.len();
    let mut futs = Vec::with_capacity(total_backends);
    for (node_id, base_url, auth_token) in endpoints {
        let client = state.client.clone();
        futs.push(async move {
            let url = format!("{}/metrics", base_url.trim_end_matches('/'));
            let mut req = client.get(&url).timeout(Duration::from_millis(350));
            if let Some(tok) = auth_token {
                if !tok.trim().is_empty() {
                    req = req.bearer_auth(tok);
                }
            }
            match req.send().await {
                Ok(resp) if resp.status().is_success() => match resp.text().await {
                    Ok(body) => (node_id, Some(parse_prometheus_mtp_metrics(&body))),
                    Err(_) => (node_id, None),
                },
                _ => (node_id, None),
            }
        });
    }
    let results = futures_util::future::join_all(futs).await;
    let mut draft_tokens: u64 = 0;
    let mut accepted_tokens: u64 = 0;
    let mut draft_steps: u64 = 0;
    let mut pos0_accepted: u64 = 0;
    let mut pred_tokens_total: u64 = 0;
    let mut pred_seconds_total: f64 = 0.0;
    let mut prompt_tokens_total: u64 = 0;
    let mut prompt_seconds_total: f64 = 0.0;
    let mut moe_cache_hits_total: u64 = 0;
    let mut moe_cache_misses_total: u64 = 0;
    let mut moe_cache_bytes_uploaded_total: u64 = 0;
    let mut moe_cache_dio_bytes_total: u64 = 0;
    let mut backends_with_mtp: usize = 0;
    for (_, parsed_opt) in results {
        if let Some(c) = parsed_opt {
            if c.draft_steps > 0 || c.draft_tokens > 0 {
                backends_with_mtp += 1;
            }
            draft_tokens = draft_tokens.saturating_add(c.draft_tokens);
            accepted_tokens = accepted_tokens.saturating_add(c.accepted_tokens);
            draft_steps = draft_steps.saturating_add(c.draft_steps);
            pos0_accepted = pos0_accepted.saturating_add(c.pos0_accepted);
            pred_tokens_total = pred_tokens_total.saturating_add(c.tokens_predicted_total);
            pred_seconds_total += c.tokens_predicted_seconds_total;
            prompt_tokens_total = prompt_tokens_total.saturating_add(c.prompt_tokens_total);
            prompt_seconds_total += c.prompt_seconds_total;
            moe_cache_hits_total = moe_cache_hits_total.saturating_add(c.moe_cache_hits_total);
            moe_cache_misses_total = moe_cache_misses_total.saturating_add(c.moe_cache_misses_total);
            moe_cache_bytes_uploaded_total =
                moe_cache_bytes_uploaded_total.saturating_add(c.moe_cache_bytes_uploaded_total);
            moe_cache_dio_bytes_total =
                moe_cache_dio_bytes_total.saturating_add(c.moe_cache_dio_bytes_total);
        }
    }
    // Read live engine-config.json Strata fields (canonical topologyFingerprint & active moeCacheCpuShare),
    // checking both startup config_dir and Oflo's authoritative engine_dir.
    let live_eng_cfg = fs::read_to_string(state.config_dir.join("engine-config.json"))
        .or_else(|_| {
            fs::read_to_string(
                state
                    .oflo_store
                    .resolve_engine_dir()
                    .join("engine-config.json"),
            )
        })
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(s.trim_start_matches('\u{feff}')).ok());
    let fallback_cpu_share = if state.cfg.moe_cache_cpu_share > 0.0 {
        state.cfg.moe_cache_cpu_share
    } else {
        0.0
    };
    let active_cpu_share = live_eng_cfg
        .as_ref()
        .and_then(|v| v.get("moeCacheCpuShare").and_then(Value::as_f64))
        .map(|f| f as f32)
        .filter(|f| f.is_finite() && (0.0..=1.0).contains(f))
        .unwrap_or(fallback_cpu_share);
    let active_topo_fp = live_eng_cfg
        .as_ref()
        .and_then(|v| v.get("topologyFingerprint").and_then(Value::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            let s = state.cfg.topology_fingerprint.trim();
            (!s.is_empty()).then(|| s.to_string())
        })
        .unwrap_or_else(|| format!("backends={}:slots={}", total_backends, state.max_slots));
    let live_spec_type = live_eng_cfg
        .as_ref()
        .and_then(|v| v.get("specType").and_then(Value::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let (delta_decode_tps, delta_prompt_tps, moe_hit_rate, delta_dio_gbps) = {
        let mut prev = state.strata_metrics_prev.lock().unwrap_or_else(|e| e.into_inner());
        let d_pred_toks = pred_tokens_total.saturating_sub(prev.tokens_predicted);
        let d_pred_secs = (pred_seconds_total - prev.tokens_predicted_secs).max(0.0);
        let d_prompt_toks = prompt_tokens_total.saturating_sub(prev.prompt_tokens);
        let d_prompt_secs = (prompt_seconds_total - prev.prompt_secs).max(0.0);
        let d_hits = moe_cache_hits_total.saturating_sub(prev.moe_cache_hits);
        let d_misses = moe_cache_misses_total.saturating_sub(prev.moe_cache_misses);
        let d_dio_bytes = moe_cache_dio_bytes_total.saturating_sub(prev.moe_cache_dio_bytes);

        let dec_tps = if d_pred_toks >= 16 && d_pred_secs > 0.01 {
            (d_pred_toks as f64) / d_pred_secs
        } else if pred_tokens_total > 0 && pred_seconds_total > 0.01 {
            (pred_tokens_total as f64) / pred_seconds_total
        } else {
            0.0
        };
        let prm_tps = if d_prompt_toks >= 16 && d_prompt_secs > 0.005 {
            (d_prompt_toks as f64) / d_prompt_secs
        } else if prompt_tokens_total > 0 && prompt_seconds_total > 0.005 {
            (prompt_tokens_total as f64) / prompt_seconds_total
        } else {
            0.0
        };
        let hit_rate = if d_hits + d_misses > 0 {
            (d_hits as f64) / ((d_hits + d_misses) as f64)
        } else if moe_cache_hits_total + moe_cache_misses_total > 0 {
            (moe_cache_hits_total as f64)
                / ((moe_cache_hits_total + moe_cache_misses_total) as f64)
        } else {
            -1.0
        };
        let dio_gbps = if d_dio_bytes > 0 && d_pred_secs > 0.05 {
            Some((d_dio_bytes as f64) / 1e9 / d_pred_secs)
        } else {
            None
        };

        if d_pred_toks >= 16 && d_pred_secs > 0.01 {
            if let Some(ref tx) = state.strata_cal_tx {
                let meta = state.effective_model_meta();
                let model_key = if !meta.digest.is_empty() {
                    meta.digest.as_str()
                } else {
                    meta.tag.as_str()
                };
                let sample = oflo_core::strata::StrataTelemetrySample {
                    model_fingerprint_hash: oflo_core::strata::calibration::fnv1a_hash_str(model_key),
                    topology_fingerprint_hash: oflo_core::strata::calibration::fnv1a_hash_str(&active_topo_fp),
                    predicted_tokens: d_pred_toks.min(u32::MAX as u64) as u32,
                    decode_tok_per_sec: (d_pred_toks as f64) / d_pred_secs,
                    prompt_tok_per_sec: if d_prompt_toks >= 16 && d_prompt_secs > 0.005 {
                        (d_prompt_toks as f64) / d_prompt_secs
                    } else {
                        0.0
                    },
                    cpu_share_used: active_cpu_share,
                    moe_cache_hit_rate: hit_rate,
                    http_status: 200,
                    timed_out: false,
                };
                let spec_accept_rate = if draft_tokens > 0 {
                    Some((accepted_tokens as f64) / (draft_tokens as f64))
                } else {
                    None
                };
                let (cache_fraction, total_experts) = state
                    .load_live_oflo_config()
                    .and_then(|c| {
                        let g = c.active_model.gguf?;
                        let exp = g.expert_count.max(0) as u32;
                        let routed_mb = g.routed_expert_bytes / (1024 * 1024);
                        let cache_mb = live_eng_cfg
                            .as_ref()
                            .and_then(|v| v.get("moeCacheMiB").and_then(Value::as_u64))
                            .unwrap_or(0);
                        if exp > 1 && routed_mb > 0 && cache_mb > 0 {
                            Some(((cache_mb as f64 / routed_mb as f64).clamp(0.01, 0.99), exp))
                        } else {
                            None
                        }
                    })
                    .map(|(f, e)| (Some(f), Some(e)))
                    .unwrap_or((None, None));
                let _ = tx.try_send(StrataCalMsg {
                    sample,
                    nvme_dio_gbps: dio_gbps,
                    spec_accept_rate,
                    cache_fraction,
                    total_experts,
                });
            }
            prev.tokens_predicted = pred_tokens_total;
            prev.tokens_predicted_secs = pred_seconds_total;
            prev.prompt_tokens = prompt_tokens_total;
            prev.prompt_secs = prompt_seconds_total;
            prev.moe_cache_hits = moe_cache_hits_total;
            prev.moe_cache_misses = moe_cache_misses_total;
            prev.moe_cache_dio_bytes = moe_cache_dio_bytes_total;
        } else if pred_tokens_total < prev.tokens_predicted {
            // Engine restarted: reset delta baseline cleanly.
            *prev = StrataMetricsPrev {
                tokens_predicted: pred_tokens_total,
                tokens_predicted_secs: pred_seconds_total,
                prompt_tokens: prompt_tokens_total,
                prompt_secs: prompt_seconds_total,
                moe_cache_hits: moe_cache_hits_total,
                moe_cache_misses: moe_cache_misses_total,
                moe_cache_dio_bytes: moe_cache_dio_bytes_total,
            };
        }
        (
            (dec_tps * 100.0).round() / 100.0,
            (prm_tps * 100.0).round() / 100.0,
            if hit_rate >= 0.0 { Some((hit_rate * 1000.0).round() / 1000.0) } else { None },
            dio_gbps.map(|v| (v * 100.0).round() / 100.0),
        )
    };
    let configured_spec = live_spec_type.unwrap_or_else(|| state.cfg.spec_type.trim().to_string());
    let spec_type = if !configured_spec.is_empty() && configured_spec != "none" {
        configured_spec
    } else if draft_steps > 0
        || state
            .load_live_oflo_config()
            .is_some_and(|c| c.active_model.capabilities.supports_draft_mtp)
    {
        "draft-mtp".to_string()
    } else {
        "ngram-simple".to_string()
    };
    let active = spec_type != "none" || draft_steps > 0;
    let accept_rate_pct = if draft_tokens > 0 {
        ((accepted_tokens as f64 / draft_tokens as f64) * 1000.0).round() / 10.0
    } else {
        0.0
    };
    let tokens_per_step = if draft_steps > 0 {
        (((1.0 + (accepted_tokens as f64 / draft_steps as f64)) * 100.0).round()) / 100.0
    } else {
        0.0
    };
    let pos0_accept_pct = if draft_steps > 0 {
        ((pos0_accepted as f64 / draft_steps as f64) * 1000.0).round() / 10.0
    } else {
        0.0
    };
    let payload = json!({
        "active": active,
        "specType": spec_type,
        "draftTokensTotal": draft_tokens,
        "acceptedTokensTotal": accepted_tokens,
        "draftStepsTotal": draft_steps,
        "acceptRatePct": accept_rate_pct,
        "tokensPerStep": tokens_per_step,
        "pos0AcceptPct": pos0_accept_pct,
        "backendsWithMtp": backends_with_mtp,
        "totalBackends": total_backends,
        "strataDecodeTps": delta_decode_tps,
        "strataPromptTps": delta_prompt_tps,
        "strataMoeCacheHitRate": moe_hit_rate,
        "moeCacheHitsTotal": moe_cache_hits_total,
        "moeCacheMissesTotal": moe_cache_misses_total,
        "moeCacheBytesUploadedTotal": moe_cache_bytes_uploaded_total,
        "moeCacheDioBytesTotal": moe_cache_dio_bytes_total,
        "strataDioThroughputGbps": delta_dio_gbps,
        "activeCpuShare": active_cpu_share,
        "topologyFingerprint": active_topo_fp,
    });
    let mut cache = state.mtp_cache.lock().unwrap_or_else(|e| e.into_inner());
    *cache = Some(MtpTelemetryCache {
        fetched_at: Instant::now(),
        payload: payload.clone(),
    });
    payload
}

async fn handle_router_status(State(state): State<Arc<AppState>>) -> Response {
    let lock = get_quiet_or_training_lock(&state.oflo_store);
    let role = state.effective_role();
    let routing_mode = state.refresh_routing_mode();
    let meta = state.effective_model_meta();
    let cluster_active = state.cluster_bridge.is_active();
    let pool_stats = state.multi_node_pool.stats();
    let multi_node_active = pool_stats.backends.len() > 1;
    let (max_slots, queue_depth, free_slots, slots_json) = if cluster_active {
        let (max_s, q, slots) = state.scheduler.snapshot();
        let free = slots.iter().filter(|s| !s.busy).count();
        (max_s, q, free, json!(slots))
    } else if multi_node_active {
        let total_s: usize = pool_stats.backends.iter().map(|b| b.max_slots).sum();
        let busy_s: usize = pool_stats.backends.iter().map(|b| b.active_slots).sum();
        let q: usize = pool_stats.backends.iter().map(|b| b.queued_requests).sum();
        let (_p_max, _p_q, slots) = state.multi_node_pool.primary_slot_snapshot();
        (total_s.max(1), q, total_s.saturating_sub(busy_s), json!(slots))
    } else {
        let (max_s, q, slots) = state.multi_node_pool.primary_slot_snapshot();
        let free = slots.iter().filter(|s| !s.busy).count();
        (max_s, q, free, json!(slots))
    };
    let (cache_hits, cache_misses, cache_entries, cache_bytes) = state.response_cache.stats();
    let cluster_json = state.cluster_bridge.telemetry_json();
    let mtp_json = scrape_pool_mtp_telemetry(&state).await;
    let live_load_mode = fs::read_to_string(state.config_dir.join("engine-config.json"))
        .or_else(|_| {
            fs::read_to_string(
                state
                    .oflo_store
                    .resolve_engine_dir()
                    .join("engine-config.json"),
            )
        })
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(s.trim_start_matches('\u{feff}')).ok())
        .and_then(|v| v.get("loadMode").and_then(Value::as_str).map(str::to_string))
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| state.cfg.load_mode.clone());
    let embedded_active = state.embedded_engine.is_some();
    json_response(
        StatusCode::OK,
        json!({
            "engine": if cluster_active {
                "oflo-netcode-cluster"
            } else if embedded_active {
                "oflo-engine-in-process-v8"
            } else {
                "llama-server"
            },
            "engineMode": if embedded_active { "in-process-v8" } else { "external-http" },
            "inProcessVerifyReady": state.cluster_bridge.has_in_process_verify_backend(),
            "router": "rust",
            "role": role,
            "routingMode": routing_mode.as_str(),
            "model": meta.tag,
            "upstream": format!("{}:{}", state.engine_host, state.engine_port),
            "locked": lock.locked,
            "lockReason": lock.reason,
            "trainingPid": lock.training_pid,
            "trainingPidAlive": lock.training_pid_alive,
            "freeSlots": free_slots,
            "totalSlots": max_slots,
            "maxSlots": max_slots,
            "slotCtxCap": state.slot_ctx_cap,
            "queueDepth": queue_depth,
            "slots": slots_json,
            "loadMode": live_load_mode,
            "cacheRamMiB": state.cfg.cache_ram_mib,
            "cacheHits": cache_hits,
            "cacheMisses": cache_misses,
            "cacheEntries": cache_entries,
            "cacheBytes": cache_bytes,
            "clusterActive": cluster_active || multi_node_active,
            "poolMode": pool_stats.pool_mode,
            "poolBackends": pool_stats.backends,
            "mtp": mtp_json,
            "cluster": cluster_json,
            "routingAccel": {
                "radixIndexedSlots": state.radix_affinity.index().len(),
                "pressure": state.local_pressure.load(),
                "prewarmActiveForeground": state.prewarm_guard.active_foreground_requests(),
                "prewarmIdle": state.prewarm_guard.is_idle(),
                "confidenceEscalationEnabled": state.confidence_probe_cfg.enabled,
                "confidenceEntropyBitsThreshold": state.confidence_probe_cfg.entropy_bits_threshold
            }
        }),
    )
}

fn is_loopback_peer(req: &Request) -> bool {
    req.extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ci| oflo_core::lan_policy::is_loopback(ci.0.ip()))
        .unwrap_or(false)
}

async fn handle_internal_cluster_backends(
    State(state): State<Arc<AppState>>,
    req: Request,
) -> Response {
    if !is_loopback_peer(&req) {
        return json_response(
            StatusCode::FORBIDDEN,
            json!({ "ok": false, "error": "loopback_only" }),
        );
    }
    let body_bytes = match axum::body::to_bytes(req.into_body(), 512 * 1024).await {
        Ok(b) => b,
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                json!({ "ok": false, "error": e.to_string() }),
            )
        }
    };
    let update: ClusterBackendsUpdate = match serde_json::from_slice(&body_bytes) {
        Ok(u) => u,
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                json!({ "ok": false, "error": format!("invalid cluster backends payload: {e}") }),
            )
        }
    };
    match state.multi_node_pool.update_backends(update) {
        Ok(stats) => json_response(
            StatusCode::OK,
            json!({
                "ok": true,
                "clusterEpoch": stats.cluster_epoch,
                "poolMode": stats.pool_mode,
                "rpcReconfiguring": stats.rpc_reconfiguring,
                "backends": stats.backends
            }),
        ),
        Err(e) => json_response(
            StatusCode::BAD_REQUEST,
            json!({ "ok": false, "error": e }),
        ),
    }
}

async fn handle_internal_cluster_reconfiguring(
    State(state): State<Arc<AppState>>,
    req: Request,
) -> Response {
    if !is_loopback_peer(&req) {
        return json_response(
            StatusCode::FORBIDDEN,
            json!({ "ok": false, "error": "loopback_only" }),
        );
    }
    let body_bytes = match axum::body::to_bytes(req.into_body(), 64 * 1024).await {
        Ok(b) => b,
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                json!({ "ok": false, "error": e.to_string() }),
            )
        }
    };
    let parsed: Value = match serde_json::from_slice(&body_bytes) {
        Ok(v) => v,
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                json!({ "ok": false, "error": format!("invalid json: {e}") }),
            )
        }
    };
    let Some(reconfiguring) = parsed.get("rpcReconfiguring").and_then(Value::as_bool) else {
        return json_response(
            StatusCode::BAD_REQUEST,
            json!({ "ok": false, "error": "missing boolean field rpcReconfiguring" }),
        );
    };
    let hold_timeout_ms = parsed.get("holdTimeoutMs").and_then(Value::as_u64);
    let stats = state
        .multi_node_pool
        .set_reconfiguring(reconfiguring, hold_timeout_ms);
    let (_, _, sched_slots) = state.scheduler.snapshot();
    let bridge_active = sched_slots.iter().filter(|s| s.busy).count();
    json_response(
        StatusCode::OK,
        json!({
            "ok": true,
            "rpcReconfiguring": stats.rpc_reconfiguring,
            "totalActiveSlots": stats.total_active_slots.saturating_add(bridge_active),
            "bridgeActiveSlots": bridge_active,
            "poolMode": stats.pool_mode
        }),
    )
}

async fn handle_internal_cluster_pool_stats(
    State(state): State<Arc<AppState>>,
    req: Request,
) -> Response {
    if !is_loopback_peer(&req) {
        return json_response(
            StatusCode::FORBIDDEN,
            json!({ "ok": false, "error": "loopback_only" }),
        );
    }
    let mut stats = state.multi_node_pool.stats();
    let (_, _, sched_slots) = state.scheduler.snapshot();
    let bridge_active = sched_slots.iter().filter(|s| s.busy).count();
    stats.bridge_active_slots = bridge_active;
    stats.total_active_slots = stats.total_active_slots.saturating_add(bridge_active);
    json_response(StatusCode::OK, json!(stats))
}

async fn handle_router_cluster_config(
    State(state): State<Arc<AppState>>,
    req: Request,
) -> Response {
    if !is_loopback_peer(&req) {
        return json_response(
            StatusCode::FORBIDDEN,
            json!({ "ok": false, "error": "loopback_only" }),
        );
    }
    let body_bytes = match axum::body::to_bytes(req.into_body(), 256 * 1024).await {
        Ok(b) => b,
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                json!({ "ok": false, "error": e.to_string() }),
            )
        }
    };
    let cfg: ClusterRuntimeConfig = match serde_json::from_slice(&body_bytes) {
        Ok(c) => c,
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                json!({ "ok": false, "error": format!("invalid cluster runtime config: {e}") }),
            )
        }
    };
    let daemon_url = cfg.cluster_daemon_url.clone();
    let res = if cfg.use_in_process_verify_backend
        && state.cluster_bridge.has_in_process_verify_backend()
        && cfg.verifyd_url.is_none()
        && cfg.fallback_upstream_url.is_none()
    {
        state.cluster_bridge.flip_speculative_mode_live(
            cfg.active,
            cfg.helpers,
            cfg.initial_k,
            cfg.max_k,
            cfg.cluster_epoch,
        )
    } else {
        state.cluster_bridge.apply_runtime_config(cfg)
    };
    if let Err(e) = res {
        return json_response(
            StatusCode::BAD_REQUEST,
            json!({ "ok": false, "error": e }),
        );
    }
    if let Some(url) = daemon_url {
        let _ = state.cluster_bridge.sync_from_daemon_url(&state.client, &url).await;
    }
    json_response(
        StatusCode::OK,
        json!({
            "ok": true,
            "clusterActive": state.cluster_bridge.is_active(),
            "cluster": state.cluster_bridge.telemetry_json()
        }),
    )
}

async fn handle_ollama_chat(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    handle_ollama_common(state, headers, body, false).await
}

async fn handle_ollama_generate(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    handle_ollama_common(state, headers, body, true).await
}

async fn handle_ollama_common(
    state: Arc<AppState>,
    headers: HeaderMap,
    raw_body: Bytes,
    is_generate: bool,
) -> Response {
    let tier = extract_task_tier_header(&headers);
    let routing_mode = state.effective_routing_mode();
    let mut resp = handle_ollama_common_inner(state, headers, raw_body, is_generate).await;
    stamp_routing_headers(&mut resp, routing_mode, &tier);
    resp
}

async fn handle_ollama_common_inner(
    state: Arc<AppState>,
    headers: HeaderMap,
    raw_body: Bytes,
    is_generate: bool,
) -> Response {
    let lock = get_quiet_or_training_lock(&state.oflo_store);
    if lock.locked {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({
                "error": "training_active",
                "code": "training_active",
                "reason": lock.reason,
                "retryable": true
            }),
        );
    }
    let mut body: Value = if raw_body.is_empty() {
        json!({})
    } else {
        match serde_json::from_slice(&raw_body) {
            Ok(v) => v,
            Err(_) => return json_response(StatusCode::BAD_REQUEST, json!({ "error": "invalid JSON body" })),
        }
    };

    let req_model = state.effective_request_model(&body);

    // Empty prewarm request on /api/generate
    if is_generate {
        let prompt = body.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
        if prompt.is_empty() {
            if state.embedded_engine.is_some() || state.cluster_bridge.is_active() {
                return json_response(
                    StatusCode::OK,
                    json!({
                        "model": req_model,
                        "created_at": iso_now(),
                        "response": "",
                        "done": true,
                        "done_reason": "load"
                    }),
                );
            }
            return match fetch_engine_json(&state, "/health", 3000).await {
                Ok(_) => json_response(
                    StatusCode::OK,
                    json!({
                        "model": req_model,
                        "created_at": iso_now(),
                        "response": "",
                        "done": true,
                        "done_reason": "load"
                    }),
                ),
                Err(_) => json_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    json!({
                        "error": "oflo-engine offline",
                        "errorCode": oflo_core::OfloErrorCode::EngineUnavailable.as_str(),
                        "hint": oflo_core::OfloErrorCode::EngineUnavailable.default_hint(),
                        "retryable": true
                    }),
                ),
            };
        }
        let mut msgs = Vec::new();
        if let Some(sys) = body.get("system").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
            msgs.push(json!({ "role": "system", "content": sys }));
        }
        msgs.push(json!({ "role": "user", "content": prompt }));
        if let Some(obj) = body.as_object_mut() {
            obj.insert("messages".to_string(), Value::Array(msgs));
        }
    }

    let want_stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(true);
    let active_digest = state.effective_cache_digest();
    let endpoint_tag = if is_generate { "ollama_generate" } else { "ollama_chat" };
    let cache_key = build_cache_key(endpoint_tag, &headers, &body, &active_digest, want_stream);
    if let Some(ref ck) = cache_key {
        if let Some(hit) = state.response_cache.get(ck) {
            return cached_http_response(hit);
        }
    }

    let max_tokens = body
        .get("options")
        .and_then(|o| o.get("num_predict"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let lane = resolve_lane(&headers, max_tokens);
    let prefix_hash = compute_prefix_hash(&headers, body.get("messages").and_then(|m| m.as_array()).map(|v| v.as_slice()));

    if state.cluster_bridge.is_active() {
        if let Err(err) = state.multi_node_pool.wait_if_reconfiguring().await {
            return json_response(
                StatusCode::SERVICE_UNAVAILABLE,
                json!({ "error": err.code(), "message": err.to_string() }),
            );
        }
        let slot_guard = state.scheduler.acquire(lane, prefix_hash).await;
        let slot_id = slot_guard.slot_id();
        let cache_arc = Arc::clone(&state.response_cache);
        let cache_cb = cache_key.map(|ck| {
            move |ct: String, bytes: Bytes| {
                cache_arc.put(ck, CachedResponse { content_type: ct, body: bytes });
            }
        });
        let kind = if is_generate {
            ClusterEndpointKind::OllamaGenerate
        } else {
            ClusterEndpointKind::OllamaChat
        };
        return state
            .cluster_bridge
            .handle_cluster_inference(
                kind,
                &body,
                raw_body,
                &headers,
                req_model,
                want_stream,
                state.slot_ctx_cap as usize,
                slot_id,
                slot_guard,
                &state.client,
                cache_cb,
            )
            .await;
    }

    if let Some(ref embedded) = state.embedded_engine {
        let _slot_guard = state.scheduler.acquire(lane, prefix_hash).await;
        return embedded
            .dispatch_ollama(&body, is_generate, want_stream, &req_model, max_tokens as usize)
            .await;
    }

    let has_sticky_prefix = prefix_hash.is_some();
    let t0 = Instant::now();
    let dispatch_res = state
        .multi_node_pool
        .dispatch_upstream(
            &state.client,
            lane,
            prefix_hash.as_deref(),
            "/v1/chat/completions",
            want_stream,
            |slot_id| {
                build_llama_payload_from_ollama_opt(
                    &body,
                    has_sticky_prefix.then_some(slot_id),
                    &state,
                )
            },
        )
        .await;

    let up = match dispatch_res {
        Ok(u) => u,
        Err(e) => return engine_unavailable_ollama_with_code(e.code(), &e.detail()),
    };

    match up {
        PoolUpstreamResponse::Buffered {
            guard,
            status,
            body: resp_bytes,
            elapsed,
            ..
        } => {
            if !status.is_success() {
                drop(guard);
                let err_text = String::from_utf8_lossy(&resp_bytes);
                let trimmed: String = err_text.chars().take(500).collect();
                return json_response(
                    StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
                    json!({ "error": trimmed }),
                );
            }
            let node_id = guard.node_id().to_string();
            let j: Value = match serde_json::from_slice(&resp_bytes) {
                Ok(v) => v,
                Err(e) => {
                    drop(guard);
                    return json_response(
                        StatusCode::BAD_GATEWAY,
                        json!({ "error": format!("Upstream parse error: {e}") }),
                    );
                }
            };
            if let Some(tps) = extract_tok_per_sec_from_json(&j, elapsed) {
                guard.record_tok_per_sec(tps);
            }
            drop(guard);

            let choice = j.get("choices").and_then(|c| c.get(0)).cloned().unwrap_or_else(|| json!({}));
            let msg = choice.get("message").cloned().unwrap_or_else(|| json!({}));
            let total_ns = t0.elapsed().as_nanos() as u64;
            let mut out = ollama_timing_fields(j.get("timings"), j.get("usage"), total_ns);
            out.insert("model".to_string(), json!(req_model));
            out.insert("created_at".to_string(), json!(iso_now()));
            out.insert("done".to_string(), json!(true));
            out.insert(
                "done_reason".to_string(),
                json!(choice.get("finish_reason").and_then(|v| v.as_str()).unwrap_or("stop")),
            );
            if is_generate {
                out.insert("response".to_string(), json!(msg.get("content").and_then(|v| v.as_str()).unwrap_or("")));
            } else {
                let mut out_msg = Map::new();
                out_msg.insert("role".to_string(), json!(msg.get("role").and_then(|v| v.as_str()).unwrap_or("assistant")));
                out_msg.insert("content".to_string(), json!(msg.get("content").and_then(|v| v.as_str()).unwrap_or("")));
                if let Some(think) = msg.get("reasoning_content").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                    out_msg.insert("thinking".to_string(), json!(think));
                }
                if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()).and_then(|a| convert_tool_calls_to_ollama(a)) {
                    out_msg.insert("tool_calls".to_string(), tcs);
                }
                out.insert("message".to_string(), Value::Object(out_msg));
            }
            let out_val = Value::Object(out);
            if let Some(ck) = cache_key {
                if let Ok(bytes) = serde_json::to_vec(&out_val) {
                    state.response_cache.put(
                        ck,
                        CachedResponse {
                            content_type: "application/json; charset=utf-8".to_string(),
                            body: Bytes::from(bytes),
                        },
                    );
                }
            }
            let mut resp = json_response(StatusCode::OK, out_val);
            resp.headers_mut().insert("X-Aide-Cache", HeaderValue::from_static("MISS"));
            if let Ok(hv) = HeaderValue::from_str(&node_id) {
                resp.headers_mut().insert("X-Oflo-Backend-Node", hv);
            }
            resp
        }
        PoolUpstreamResponse::Stream {
            guard,
            first_chunk,
            stream,
            started_at,
            ..
        } => {
            let node_id = guard.node_id().to_string();
            // Streaming SSE -> Ollama NDJSON via shared translator; dropping receiver cancels task & drops BackendSlotGuard immediately!
            let (tx, mut rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(32);
            let cache_arc = Arc::clone(&state.response_cache);
            tokio::spawn(async move {
                let summary = translate_openai_sse_to_ollama_ndjson(
                    stream,
                    first_chunk,
                    &req_model,
                    is_generate,
                    t0,
                    cache_key.as_ref().map(|_| CACHE_MAX_ENTRY_BYTES),
                    &tx,
                )
                .await;

                if let Some(err_detail) = summary.stream_err {
                    guard.mark_degraded();
                    let err_line = format_post_first_token_ollama_error(
                        &req_model,
                        &iso_now(),
                        guard.node_id(),
                        &err_detail,
                    );
                    let _ = tx.send(Ok(err_line)).await;
                    return;
                }

                let elapsed = started_at.elapsed();
                if let Some(tps) = summary
                    .last_timings
                    .as_ref()
                    .and_then(|t| t.get("predicted_per_second"))
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .or_else(|| {
                        let toks = summary
                            .last_usage
                            .as_ref()
                            .and_then(|u| u.get("completion_tokens"))
                            .and_then(Value::as_u64)
                            .unwrap_or(summary.token_events);
                        let secs = elapsed.as_secs_f64();
                        (toks > 0 && secs > 1e-4).then_some(toks as f64 / secs)
                    })
                {
                    guard.record_tok_per_sec(tps);
                }

                if let (Some(ck), Some(cached_bytes)) = (cache_key, summary.cached_bytes) {
                    cache_arc.put(
                        ck,
                        CachedResponse {
                            content_type: "application/x-ndjson; charset=utf-8".to_string(),
                            body: Bytes::from(cached_bytes),
                        },
                    );
                }
                drop(guard);
            });

            let stream = futures_util::stream::poll_fn(move |cx| rx.poll_recv(cx));
            let mut builder = Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "application/x-ndjson; charset=utf-8")
                .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
                .header("X-Aide-Cache", "MISS");
            if let Ok(hv) = HeaderValue::from_str(&node_id) {
                builder = builder.header("X-Oflo-Backend-Node", hv);
            }
            builder.body(Body::from_stream(stream)).unwrap_or_else(|e| {
                engine_unavailable_ollama_with_code("response_build_error", &e.to_string())
            })
        }
    }
}

fn forward_openai_pool_response(
    state: &Arc<AppState>,
    dispatch_res: Result<PoolUpstreamResponse, PoolDispatchError>,
    cache_key: Option<String>,
) -> Response {
    let up = match dispatch_res {
        Ok(u) => u,
        Err(e) => return engine_unavailable_openai_with_code(e.code(), &e.detail()),
    };

    match up {
        PoolUpstreamResponse::Buffered {
            guard,
            status,
            headers,
            body,
            elapsed,
        } => {
            let status_code = StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::OK);
            let resp_ct = headers
                .get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("application/json; charset=utf-8")
                .to_string();
            if status_code == StatusCode::OK {
                if let Ok(val) = serde_json::from_slice::<Value>(&body) {
                    if let Some(tps) = extract_tok_per_sec_from_json(&val, elapsed) {
                        guard.record_tok_per_sec(tps);
                    }
                }
                if let Some(ck) = cache_key {
                    if !body.is_empty() && body.len() <= CACHE_MAX_ENTRY_BYTES {
                        state.response_cache.put(
                            ck,
                            CachedResponse {
                                content_type: resp_ct,
                                body: body.clone(),
                            },
                        );
                    }
                }
            }
            let node_id = guard.node_id().to_string();
            let slot_id_hdr = guard.slot_id().to_string();
            drop(guard);

            let mut builder = Response::builder()
                .status(status_code)
                .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
                .header("X-Aide-Cache", "MISS")
                .header("X-Aide-Slot", slot_id_hdr);
            if let Ok(hv) = HeaderValue::from_str(&node_id) {
                builder = builder.header("X-Oflo-Backend-Node", hv);
            }
            for (k, v) in &headers {
                let kl = k.as_str().to_ascii_lowercase();
                if kl == "transfer-encoding"
                    || kl == "connection"
                    || kl == "access-control-allow-origin"
                    || kl == "content-length"
                {
                    continue;
                }
                builder = builder.header(k.as_str(), v.as_bytes());
            }
            builder.body(Body::from(body)).unwrap_or_else(|e| {
                engine_unavailable_openai_with_code("response_build_error", &e.to_string())
            })
        }
        PoolUpstreamResponse::Stream {
            guard,
            status,
            headers,
            first_chunk,
            mut stream,
            started_at,
        } => {
            let status_code = StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::OK);
            let resp_ct = headers
                .get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("text/event-stream; charset=utf-8")
                .to_string();
            let node_id = guard.node_id().to_string();
            let slot_id_hdr = guard.slot_id().to_string();
            let mut builder = Response::builder()
                .status(status_code)
                .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
                .header("X-Aide-Cache", "MISS")
                .header("X-Aide-Slot", slot_id_hdr)
                .header("X-Accel-Buffering", "no");
            if let Ok(hv) = HeaderValue::from_str(&node_id) {
                builder = builder.header("X-Oflo-Backend-Node", hv);
            }
            for (k, v) in &headers {
                let kl = k.as_str().to_ascii_lowercase();
                if kl == "transfer-encoding"
                    || kl == "connection"
                    || kl == "access-control-allow-origin"
                    || kl == "content-length"
                {
                    continue;
                }
                builder = builder.header(k.as_str(), v.as_bytes());
            }

            let (tx, mut rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(32);
            let cache_arc = Arc::clone(&state.response_cache);
            let cacheable_status = status_code == StatusCode::OK;
            tokio::spawn(async move {
                let mut cache_buf: Vec<u8> = Vec::new();
                let mut cache_overflow = !cacheable_status || cache_key.is_none();
                let mut clean_eof = true;
                let mut sse_buf = String::new();
                let mut sse_token_chunks: u64 = 0;
                let mut measured_tps: Option<f64> = None;
                let mut reported_completion_tokens: Option<u64> = None;

                let mut inspect_sse = |bytes: &Bytes| {
                    sse_buf.push_str(&String::from_utf8_lossy(bytes));
                    let mut consumed = 0usize;
                    while let Some(rel_nl) = sse_buf[consumed..].find('\n') {
                        let line_end = consumed + rel_nl;
                        let line = sse_buf[consumed..line_end].trim();
                        consumed = line_end + 1;
                        let Some(data) = line.strip_prefix("data:") else {
                            continue;
                        };
                        let data = data.trim();
                        if data.is_empty() || data == "[DONE]" {
                            continue;
                        }
                        sse_token_chunks += 1;
                        // Fast-path: skip full JSON DOM parse on token chunks (~99% of lines)
                        // unless timings/usage metadata is present!
                        if data.contains("\"timings\"") || data.contains("\"usage\"") {
                            if let Ok(evt) = serde_json::from_str::<Value>(data) {
                                if let Some(tps) = evt
                                    .get("timings")
                                    .and_then(|t| t.get("predicted_per_second"))
                                    .and_then(Value::as_f64)
                                    .filter(|v| v.is_finite() && *v > 0.0)
                                {
                                    measured_tps = Some(tps);
                                }
                                if let Some(ct) = evt
                                    .get("usage")
                                    .and_then(|u| u.get("completion_tokens"))
                                    .and_then(Value::as_u64)
                                {
                                    reported_completion_tokens = Some(ct);
                                }
                            }
                        }
                    }
                    if consumed > 0 {
                        sse_buf.drain(..consumed);
                    }
                };

                let mut pending_first = first_chunk;
                loop {
                    let next_chunk = if let Some(first) = pending_first.take() {
                        Ok(first)
                    } else {
                        match stream.next().await {
                            Some(res) => res,
                            None => break,
                        }
                    };
                    match next_chunk {
                        Ok(b) => {
                            // Push chunk downstream FIRST (O(1) Bytes refcount clone) so the first
                            // token reaches the client before SSE metrics parsing runs.
                            if tx.send(Ok(b.clone())).await.is_err() {
                                clean_eof = false;
                                break;
                            }
                            inspect_sse(&b);
                            if !cache_overflow {
                                if cache_buf.len() + b.len() <= CACHE_MAX_ENTRY_BYTES {
                                    cache_buf.extend_from_slice(&b);
                                } else {
                                    cache_overflow = true;
                                    cache_buf.clear();
                                }
                            }
                        }
                        Err(e) => {
                            clean_eof = false;
                            guard.mark_degraded();
                            let err_sse =
                                format_post_first_token_sse_error(guard.node_id(), &e.to_string());
                            let _ = tx.send(Ok(err_sse)).await;
                            break;
                        }
                    }
                }
                if clean_eof {
                    let secs = started_at.elapsed().as_secs_f64();
                    let tps = measured_tps.or_else(|| {
                        let toks = reported_completion_tokens.unwrap_or(sse_token_chunks);
                        (toks > 0 && secs > 1e-4).then_some(toks as f64 / secs)
                    });
                    if let Some(v) = tps {
                        guard.record_tok_per_sec(v);
                    }
                    if !cache_overflow && !cache_buf.is_empty() {
                        if let Some(ck) = cache_key {
                            cache_arc.put(
                                ck,
                                CachedResponse {
                                    content_type: resp_ct,
                                    body: Bytes::from(cache_buf),
                                },
                            );
                        }
                    }
                }
                drop(guard);
            });
            let stream = futures_util::stream::poll_fn(move |cx| rx.poll_recv(cx));
            builder.body(Body::from_stream(stream)).unwrap_or_else(|e| {
                engine_unavailable_ollama_with_code("response_build_error", &e.to_string())
            })
        }
    }
}

async fn handle_openai_chat(State(state): State<Arc<AppState>>, headers: HeaderMap, raw_body: Bytes) -> Response {
    let tier = extract_task_tier_header(&headers);
    let routing_mode = state.effective_routing_mode();
    let mut resp = handle_openai_chat_inner(state, headers, raw_body).await;
    stamp_routing_headers(&mut resp, routing_mode, &tier);
    resp
}

async fn handle_openai_chat_inner(state: Arc<AppState>, headers: HeaderMap, raw_body: Bytes) -> Response {
    let lock = get_quiet_or_training_lock(&state.oflo_store);
    if lock.locked {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({
                "error": {
                    "message": format!("training_active: {}", lock.reason.unwrap_or_default()),
                    "type": "service_unavailable",
                    "code": "training_active"
                },
                "retryable": true
            }),
        );
    }
    let body: Value = match serde_json::from_slice(&raw_body) {
        Ok(v) => v,
        Err(_) => return json_response(StatusCode::BAD_REQUEST, json!({ "error": "invalid JSON body" })),
    };
    let want_stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let active_digest = state.effective_cache_digest();
    let cache_key = build_cache_key("openai_chat", &headers, &body, &active_digest, want_stream);
    if let Some(ref ck) = cache_key {
        if let Some(hit) = state.response_cache.get(ck) {
            return cached_http_response(hit);
        }
    }

    let max_tokens = body
        .get("max_tokens")
        .or_else(|| body.get("max_completion_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let lane = resolve_lane(&headers, max_tokens);
    let prefix_hash = compute_prefix_hash(&headers, body.get("messages").and_then(|m| m.as_array()).map(|v| v.as_slice()));

    if state.cluster_bridge.is_active() {
        if let Err(err) = state.multi_node_pool.wait_if_reconfiguring().await {
            return json_response(
                StatusCode::SERVICE_UNAVAILABLE,
                json!({ "error": err.code(), "message": err.to_string() }),
            );
        }
        let slot_guard = state.scheduler.acquire(lane, prefix_hash).await;
        let slot_id = slot_guard.slot_id();
        let req_model = state.effective_request_model(&body);
        let cache_arc = Arc::clone(&state.response_cache);
        let cache_cb = cache_key.map(|ck| {
            move |ct: String, bytes: Bytes| {
                cache_arc.put(ck, CachedResponse { content_type: ct, body: bytes });
            }
        });
        return state
            .cluster_bridge
            .handle_cluster_inference(
                ClusterEndpointKind::OpenAiChat,
                &body,
                raw_body,
                &headers,
                req_model,
                want_stream,
                state.slot_ctx_cap as usize,
                slot_id,
                slot_guard,
                &state.client,
                cache_cb,
            )
            .await;
    }

    if let Some(ref embedded) = state.embedded_engine {
        let _slot_guard = state.scheduler.acquire(lane, prefix_hash).await;
        let req_model = state.effective_request_model(&body);
        return embedded
            .dispatch_openai(&body, true, want_stream, &req_model, max_tokens as usize)
            .await;
    }

    let has_sticky_prefix = prefix_hash.is_some();
    let slot_ctx_cap = state.slot_ctx_cap;
    let resolved_model = state.effective_request_model(&body);
    let dispatch_res = state
        .multi_node_pool
        .dispatch_upstream(
            &state.client,
            lane,
            prefix_hash.as_deref(),
            "/v1/chat/completions",
            want_stream,
            |slot_id| {
                let mut payload = body.clone();
                if let Some(obj) = payload.as_object_mut() {
                    if obj
                        .get("model")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .is_none_or(|s| s.is_empty() || s.eq_ignore_ascii_case("auto"))
                    {
                        obj.insert("model".to_string(), json!(resolved_model));
                    }
                    obj.insert("cache_prompt".to_string(), json!(true));
                    if has_sticky_prefix && !obj.get("id_slot").map(|v| v.is_number()).unwrap_or(false) {
                        obj.insert("id_slot".to_string(), json!(slot_id));
                    }
                    if max_tokens > slot_ctx_cap {
                        obj.insert("max_tokens".to_string(), json!(slot_ctx_cap));
                    }
                }
                payload
            },
        )
        .await;

    forward_openai_pool_response(&state, dispatch_res, cache_key)
}

async fn handle_openai_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let tier = extract_task_tier_header(&headers);
    let routing_mode = state.effective_routing_mode();
    let mut resp = handle_openai_completions_inner(state, headers, raw_body).await;
    stamp_routing_headers(&mut resp, routing_mode, &tier);
    resp
}

async fn handle_openai_completions_inner(
    state: Arc<AppState>,
    headers: HeaderMap,
    raw_body: Bytes,
) -> Response {
    let lock = get_quiet_or_training_lock(&state.oflo_store);
    if lock.locked {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({
                "error": {
                    "message": format!("training_active: {}", lock.reason.unwrap_or_default()),
                    "type": "service_unavailable",
                    "code": "training_active"
                },
                "retryable": true
            }),
        );
    }

    let body: Value = match serde_json::from_slice(&raw_body) {
        Ok(v) => v,
        Err(_) => return json_response(StatusCode::BAD_REQUEST, json!({ "error": "invalid JSON body" })),
    };
    let want_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let active_digest = state.effective_cache_digest();
    let cache_key = build_cache_key("openai_completions", &headers, &body, &active_digest, want_stream);
    if let Some(ref ck) = cache_key {
        if let Some(hit) = state.response_cache.get(ck) {
            return cached_http_response(hit);
        }
    }

    let max_tokens = body.get("max_tokens").and_then(Value::as_u64).unwrap_or(0);
    let lane = resolve_lane(&headers, max_tokens);
    let prefix_hash = compute_prefix_hash(&headers, None);

    if state.cluster_bridge.is_active() {
        if let Err(err) = state.multi_node_pool.wait_if_reconfiguring().await {
            return json_response(
                StatusCode::SERVICE_UNAVAILABLE,
                json!({ "error": err.code(), "message": err.to_string() }),
            );
        }
        let slot_guard = state.scheduler.acquire(lane, prefix_hash).await;
        let slot_id = slot_guard.slot_id();
        let req_model = state.effective_request_model(&body);
        let cache_arc = Arc::clone(&state.response_cache);
        let cache_cb = cache_key.map(|ck| {
            move |ct: String, bytes: Bytes| {
                cache_arc.put(ck, CachedResponse { content_type: ct, body: bytes });
            }
        });
        return state
            .cluster_bridge
            .handle_cluster_inference(
                ClusterEndpointKind::OpenAiCompletions,
                &body,
                raw_body,
                &headers,
                req_model,
                want_stream,
                state.slot_ctx_cap as usize,
                slot_id,
                slot_guard,
                &state.client,
                cache_cb,
            )
            .await;
    }

    if let Some(ref embedded) = state.embedded_engine {
        let _slot_guard = state.scheduler.acquire(lane, prefix_hash).await;
        let req_model = state.effective_request_model(&body);
        return embedded
            .dispatch_openai(&body, false, want_stream, &req_model, max_tokens as usize)
            .await;
    }

    let has_sticky_prefix = prefix_hash.is_some();
    let resolved_model = state.effective_request_model(&body);
    let dispatch_res = state
        .multi_node_pool
        .dispatch_upstream(
            &state.client,
            lane,
            prefix_hash.as_deref(),
            "/v1/completions",
            want_stream,
            |slot_id| {
                let mut payload = body.clone();
                if let Some(obj) = payload.as_object_mut() {
                    if obj
                        .get("model")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .is_none_or(|s| s.is_empty() || s.eq_ignore_ascii_case("auto"))
                    {
                        obj.insert("model".to_string(), json!(resolved_model));
                    }
                    obj.insert("cache_prompt".to_string(), json!(true));
                    if has_sticky_prefix && !obj.get("id_slot").map(|v| v.is_number()).unwrap_or(false) {
                        obj.insert("id_slot".to_string(), json!(slot_id));
                    }
                }
                payload
            },
        )
        .await;

    forward_openai_pool_response(&state, dispatch_res, cache_key)
}

async fn handle_fallback(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let method = req.method().clone();
    if method == Method::OPTIONS {
        return Response::builder()
            .status(StatusCode::NO_CONTENT)
            .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
            .header(header::ACCESS_CONTROL_ALLOW_METHODS, "GET,POST,OPTIONS")
            .header(header::ACCESS_CONTROL_ALLOW_HEADERS, "*")
            .body(Body::empty())
            .unwrap();
    }
    let path_and_query = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str().to_string())
        .unwrap_or_else(|| "/".to_string());
    let pathname = req.uri().path().to_string();
    let tier = extract_task_tier_header(req.headers());
    let stamp_proxied = pathname.starts_with("/v1/") || pathname.starts_with("/api/");
    let allow_passthrough = pathname.starts_with("/v1/")
        || matches!(
            pathname.as_str(),
            "/slots" | "/metrics" | "/health" | "/props" | "/lora-adapters"
        );
    if !allow_passthrough {
        return json_response(StatusCode::NOT_FOUND, json!({ "error": "not found" }));
    }

    if let Some(ref embedded) = state.embedded_engine {
        if pathname == "/metrics" {
            let body = embedded.render_prometheus_metrics();
            return Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")
                .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
                .body(Body::from(body))
                .unwrap();
        }
        if pathname == "/health" {
            return json_response(
                StatusCode::OK,
                json!({
                    "status": "ok",
                    "engine": "oflo-engine-in-process-v8",
                    "model": embedded.model_tag(),
                    "arch": embedded.engine().plan.hyper.raw_arch_name,
                }),
            );
        }
    }

    let url = format!("http://{}:{}{}", state.engine_host, state.engine_port, path_and_query);
    let req_method = reqwest::Method::from_bytes(method.as_str().as_bytes()).unwrap_or(reqwest::Method::GET);
    let mut forward_headers: Vec<(String, String)> = Vec::new();
    for (k, v) in req.headers() {
        let kl = k.as_str().to_ascii_lowercase();
        if kl == "host" || kl == "connection" || kl == "content-length" {
            continue;
        }
        if let Ok(val) = v.to_str() {
            forward_headers.push((k.as_str().to_string(), val.to_string()));
        }
    }
    let body_bytes = axum::body::to_bytes(req.into_body(), 16 * 1024 * 1024)
        .await
        .unwrap_or_default();

    let up_res = match send_upstream_with_retry(|| {
        let mut up_builder = state.client.request(req_method.clone(), &url);
        for (k, v) in &forward_headers {
            up_builder = up_builder.header(k.as_str(), v.as_str());
        }
        if !body_bytes.is_empty() {
            up_builder = up_builder.body(body_bytes.clone());
        }
        up_builder
    })
    .await
    {
        Ok(r) => r,
        Err(e) => {
            let mut err_resp = engine_unavailable_openai_response(&e.to_string());
            if stamp_proxied {
                stamp_routing_headers(&mut err_resp, state.effective_routing_mode(), &tier);
            }
            return err_resp;
        }
    };

    let status = StatusCode::from_u16(up_res.status().as_u16()).unwrap_or(StatusCode::OK);
    let mut builder = Response::builder()
        .status(status)
        .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*");
    for (k, v) in up_res.headers() {
        let kl = k.as_str().to_ascii_lowercase();
        if kl == "transfer-encoding" || kl == "connection" || kl == "access-control-allow-origin" {
            continue;
        }
        if let (Ok(hn), Ok(hv)) = (HeaderName::from_bytes(k.as_str().as_bytes()), HeaderValue::from_bytes(v.as_bytes())) {
            builder = builder.header(hn, hv);
        }
    }
    let stream = up_res.bytes_stream().map(|res| res.map_err(|e| std::io::Error::other(e.to_string())));
    let mut resp = builder.body(Body::from_stream(stream)).unwrap_or_else(|e| {
        engine_unavailable_openai_with_code("response_build_error", &e.to_string())
    });
    if stamp_proxied {
        stamp_routing_headers(&mut resp, state.effective_routing_mode(), &tier);
    }
    resp
}

fn load_config() -> (EngineConfig, PathBuf) {
    let config_path = env::var("LOCAL_AIDE_ENGINE_CONFIG")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(|d| d.join("engine-config.json")))
                .unwrap_or_else(|| PathBuf::from("engine-config.json"))
        });
    let config_dir = config_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let cfg = fs::read_to_string(&config_path)
        .ok()
        .and_then(|s| serde_json::from_str::<EngineConfig>(s.trim_start_matches('\u{feff}')).ok())
        .unwrap_or_default();
    (cfg, config_dir)
}

pub(crate) fn resolve_router_bind_host(
    oflo_cfg: &oflo_core::OfloConfig,
    env_host: Option<&str>,
    engine_cfg_host: &str,
) -> String {
    let raw = env_host
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(engine_cfg_host);
    oflo_core::engine::effective_router_bind_host(oflo_cfg, Some(raw))
}

#[tokio::main]
async fn main() {
    let (cfg, config_dir) = load_config();
    let oflo_store = OfloConfigStore::new(OfloConfigStore::default_state_dir(), None);
    let live_oflo_cfg = oflo_store.load();
    let engine_host = env::var("LOCAL_AIDE_ENGINE_HOST")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| cfg.engine_host.clone());
    let engine_port: u16 = env::var("LOCAL_AIDE_ENGINE_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(cfg.engine_port);
    let env_router_host = env::var("LOCAL_AIDE_ROUTER_HOST").ok();
    let router_host = resolve_router_bind_host(
        &live_oflo_cfg,
        env_router_host.as_deref(),
        &cfg.router_host,
    );
    let router_port: u16 = env::var("LOCAL_AIDE_ROUTER_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(cfg.router_port);
    let max_slots: usize = env::var("LOCAL_AIDE_MAX_SLOTS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(cfg.n_parallel)
        .max(1);
    let slot_ctx_cap = cfg
        .kv_unified_per_slot
        .unwrap_or_else(|| (cfg.ctx_total / max_slots as u64).max(1024));

    let client = build_upstream_client();
    let cluster_bridge = match cfg.cluster.as_ref() {
        Some(c_cfg) => ClusterRouterBridge::from_runtime_config(c_cfg)
            .unwrap_or_else(|_| ClusterRouterBridge::inactive()),
        None => ClusterRouterBridge::inactive(),
    };

    let (strata_cal_tx, mut strata_cal_rx) =
        tokio::sync::mpsc::channel::<StrataCalMsg>(32);
    let cal_state_dir = oflo_store.state_dir().to_path_buf();
    tokio::spawn(async move {
        let mut store = oflo_core::strata::StrataCalibrationStore::load(&cal_state_dir);
        let mut last_flush = Instant::now() - Duration::from_secs(10);
        while let Some(msg) = strata_cal_rx.recv().await {
            let updated = store.record_sample(msg.sample);
            if updated {
                store.record_runtime_observations(
                    msg.sample.model_fingerprint_hash,
                    msg.sample.topology_fingerprint_hash,
                    msg.nvme_dio_gbps,
                    None,
                    msg.spec_accept_rate,
                    msg.cache_fraction,
                    msg.total_experts,
                );
            }
            if updated && last_flush.elapsed() >= Duration::from_secs(5) {
                let _ = store.save(&cal_state_dir);
                last_flush = Instant::now();
            }
        }
    });

    let want_in_process_v8 = cfg.engine_mode.eq_ignore_ascii_case("in-process-v8")
        || env::var("OFLO_ROUTER_IN_PROCESS_V8")
            .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "on"));
    let embedded_engine = if want_in_process_v8 {
        let model_path = env::var("OFLO_ROUTER_MODEL_PATH")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| cfg.model_path.clone());
        if !model_path.trim().is_empty() && Path::new(&model_path).exists() {
            match EmbeddedOfloEngine::load_from_gguf(Path::new(&model_path), cfg.model_tag.clone())
            {
                Ok(eng) => {
                    cluster_bridge
                        .attach_in_process_verify_backend(eng.verify_backend(), eng.token_decoder());
                    Some(eng)
                }
                Err(e) => {
                    eprintln!("[jstack-router] in-process-v8 load failed (falling back to external HTTP): {e}");
                    None
                }
            }
        } else {
            None
        }
    } else {
        None
    };

    let state = Arc::new(AppState {
        cfg,
        config_dir,
        oflo_store,
        engine_host: engine_host.clone(),
        engine_port,
        max_slots,
        slot_ctx_cap,
        scheduler: SlotScheduler::new(max_slots),
        multi_node_pool: MultiNodeSlotPool::new_solo(&engine_host, engine_port, max_slots),
        client,
        vram_cache: Mutex::new(None),
        routing_cache: Mutex::new(RoutingModeCache::default()),
        active_model_cache: Mutex::new(None),
        mtp_cache: Mutex::new(None),
        strata_metrics_prev: Mutex::new(StrataMetricsPrev::default()),
        strata_cal_tx: Some(strata_cal_tx),
        response_cache: ResponseCache::new(CACHE_MAX_ENTRIES, CACHE_MAX_BYTES),
        cluster_bridge,
        embedded_engine,
        radix_affinity: Arc::new(radix_affinity::RadixAffinityRouter::new(Arc::new(
            radix_affinity::RadixAffinityIndex::new(),
        ))),
        local_pressure: Arc::new(pressure_steering::AtomicEnginePressure::default()),
        prewarm_guard: Arc::new(prefix_prewarmer::ForegroundActivityGuard::new()),
        confidence_probe_cfg: oflo_core::confidence_escalation::ConfidenceProbeConfig::default(),
        engine_watchdog: Arc::new(oflo_core::CrashWatchdog::new(
            "jstack-router/engine",
            oflo_core::CrashWatchdogConfig::default(),
        )),
    });

    let app = build_router_app(state);

    let bind_addr = format!("{router_host}:{router_port}");
    let sock_addr: SocketAddr = match bind_addr.parse() {
        Ok(addr) => addr,
        Err(_) => tokio::net::lookup_host(&bind_addr)
            .await
            .unwrap_or_else(|e| panic!("jstack-router failed to resolve {bind_addr}: {e}"))
            .next()
            .unwrap_or_else(|| panic!("jstack-router resolved no addresses for {bind_addr}")),
    };
    let listener = oflo_core::bind_tuned_tcp_listener(sock_addr, Some(256 * 1024))
        .unwrap_or_else(|e| panic!("jstack-router failed to bind {sock_addr}: {e}"));
    let actual_addr = listener.local_addr().unwrap_or(sock_addr);
    println!(
        "[jstack-router] listening on http://{actual_addr} -> http://{engine_host}:{engine_port} (slots={max_slots})"
    );
    use axum::serve::ListenerExt;
    let tuned = listener.tap_io(|stream| {
        let _ = stream.set_nodelay(true);
    });
    axum::serve(
        tuned,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .await
    .expect("axum serve failed");
}

fn build_router_app(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/api/version", get(handle_api_version))
        .route("/api/tags", get(handle_api_tags))
        .route("/api/ps", get(handle_api_ps))
        .route("/api/show", post(handle_api_show))
        .route("/api/chat", post(handle_ollama_chat))
        .route("/api/generate", post(handle_ollama_generate))
        .route("/v1/models", get(handle_openai_models))
        .route("/v1/chat/completions", post(handle_openai_chat))
        .route("/v1/completions", post(handle_openai_completions))
        .route("/router/health", get(handle_router_health))
        .route("/router/status", get(handle_router_status))
        .route("/router/cluster/config", post(handle_router_cluster_config))
        .route("/internal/cluster/backends", post(handle_internal_cluster_backends))
        .route("/internal/cluster/reconfiguring", post(handle_internal_cluster_reconfiguring))
        .route("/internal/cluster/pool-stats", get(handle_internal_cluster_pool_stats))
        .fallback(any(handle_fallback))
        .with_state(state)
}

#[cfg(test)]
#[path = "router_tests.rs"]
mod tests;
