//! jstack-router — Zero-GC native Rust 5-slot HTTP streaming gateway for llama-server.
//! Drop-in replacement for local-aide/engine/llama-router.mjs:
//! - Priority Lane 0 (interactive with work-stealing) + sticky X-Aide-Prefix-Hash -> id_slot affinity
//! - RAII SlotGuard guarantees instant slot release and upstream abort on client disconnect
//! - 100% Ollama-compatible /api/chat, /api/generate, /api/ps, /api/tags, /api/show, /api/version
//! - Zero-copy streaming /v1/* + /slots + /metrics + /health + /props pass-through
//! - Honest 503 during OS-verified active LoRA training (no static quiet-hours blackout)
//! - In-memory LRU response cache (512 entries, 128 MiB cap) keyed by activeModelDigest + prompt / X-Aide-Cache-Key

mod cluster_proxy;
mod multi_node_pool;

use crate::cluster_proxy::{
    ClusterEndpointKind, ClusterRouterBridge, ClusterRuntimeConfig,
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
    process::Command,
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
}

#[derive(Debug, Clone, Default)]
struct StrataMetricsPrev {
    tokens_predicted: u64,
    tokens_predicted_secs: f64,
    prompt_tokens: u64,
    prompt_secs: f64,
    moe_cache_hits: u64,
    moe_cache_misses: u64,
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
        if metric == "llamacpp:spec_decode_num_draft_tokens_total" {
            out.draft_tokens = val;
        } else if metric == "llamacpp:spec_decode_num_accepted_tokens_total" {
            out.accepted_tokens = val;
        } else if metric == "llamacpp:spec_decode_num_drafts_total" {
            out.draft_steps = val;
        } else if metric.starts_with("llamacpp:spec_decode_num_accepted_tokens_per_pos_total")
            && metric.contains("position=\"0\"")
        {
            out.pos0_accepted = val;
        } else if metric == "llamacpp:tokens_predicted_total" {
            out.tokens_predicted_total = val;
        } else if metric == "llamacpp:tokens_predicted_seconds_total" {
            out.tokens_predicted_seconds_total = val_f;
        } else if metric == "llamacpp:prompt_tokens_total" {
            out.prompt_tokens_total = val;
        } else if metric == "llamacpp:prompt_seconds_total" {
            out.prompt_seconds_total = val_f;
        } else if metric == "llamacpp:moe_cache_hits_total" {
            out.moe_cache_hits_total = val;
        } else if metric == "llamacpp:moe_cache_misses_total" {
            out.moe_cache_misses_total = val;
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
            let mut st = self.inner.lock().unwrap();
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

    fn release(&self, slot_id: usize) {
        let mut st = self.inner.lock().unwrap();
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
        let st = self.inner.lock().unwrap();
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
        let mut inner = self.inner.lock().unwrap();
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
        let mut inner = self.inner.lock().unwrap();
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
        let inner = self.inner.lock().unwrap();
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
    strata_cal_tx: Option<tokio::sync::mpsc::Sender<oflo_core::strata::StrataTelemetrySample>>,
    response_cache: Arc<ResponseCache>,
    cluster_bridge: Arc<ClusterRouterBridge>,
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
            if !oflo.active_model.tag.trim().is_empty() {
                tag = oflo.active_model.tag.trim().to_string();
                if !oflo.active_model.family.trim().is_empty() {
                    family = oflo.active_model.family.trim().to_string();
                }
                if !oflo.active_model.param_size.trim().is_empty() {
                    param_size = oflo.active_model.param_size.trim().to_string();
                }
                if !oflo.active_model.quant.trim().is_empty() {
                    quant = oflo.active_model.quant.trim().to_string();
                }
                if digest.is_empty() && !oflo.active_model.digest.trim().is_empty() {
                    digest = oflo
                        .active_model
                        .digest
                        .trim()
                        .trim_start_matches("sha256:")
                        .to_string();
                }
                if size_bytes == 0 && oflo.active_model.size_bytes > 0 {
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
}

#[derive(Debug, Clone)]
struct LockState {
    locked: bool,
    reason: Option<String>,
    training_pid: u32,
    training_pid_alive: bool,
}

#[cfg(windows)]
fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const STILL_ACTIVE: u32 = 259;
    const ERROR_ACCESS_DENIED: u32 = 5;
    #[link(name = "kernel32")]
    extern "system" {
        fn OpenProcess(desired_access: u32, inherit_handle: i32, process_id: u32) -> *mut core::ffi::c_void;
        fn GetExitCodeProcess(process: *mut core::ffi::c_void, exit_code: *mut u32) -> i32;
        fn CloseHandle(object: *mut core::ffi::c_void) -> i32;
        fn GetLastError() -> u32;
    }
    unsafe {
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if h.is_null() {
            return GetLastError() == ERROR_ACCESS_DENIED;
        }
        let mut code: u32 = 0;
        let ok = GetExitCodeProcess(h, &mut code);
        let _ = CloseHandle(h);
        ok != 0 && code == STILL_ACTIVE
    }
}

#[cfg(not(windows))]
fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    Path::new(&format!("/proc/{pid}")).exists()
}

fn check_training_lock_paths(training_file: &Path, run_lock_file: &Path) -> LockState {
    let mut observed_pid: u32 = 0;

    if !run_lock_file.as_os_str().is_empty() {
        if let Ok(raw) = fs::read_to_string(run_lock_file) {
            if let Ok(v) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) {
                let pid = v.get("pid").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
                if pid > 0 {
                    observed_pid = pid;
                    if is_pid_alive(pid) {
                        return LockState {
                            locked: true,
                            reason: Some(format!("lora_run_lock_pid_{pid}")),
                            training_pid: pid,
                            training_pid_alive: true,
                        };
                    }
                }
            }
        }
    }

    if !training_file.as_os_str().is_empty() {
        if let Ok(raw) = fs::read_to_string(training_file) {
            if let Ok(v) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) {
                let st = v
                    .get("state")
                    .or_else(|| v.get("status"))
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let pid = v.get("pid").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
                let child_pid = v.get("childPid").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
                let effective_pid = if pid > 0 { pid } else { child_pid };
                if effective_pid > 0 {
                    observed_pid = effective_pid;
                }
                if matches!(st.as_str(), "running" | "evaluating" | "training") {
                    let pid_alive = (pid > 0 && is_pid_alive(pid)) || (child_pid > 0 && is_pid_alive(child_pid));
                    if pid_alive {
                        return LockState {
                            locked: true,
                            reason: Some(format!("lora_training_{st}")),
                            training_pid: effective_pid,
                            training_pid_alive: true,
                        };
                    }
                }
            }
        }
    }

    LockState {
        locked: false,
        reason: None,
        training_pid: observed_pid,
        training_pid_alive: false,
    }
}

fn get_quiet_or_training_lock(oflo_store: &OfloConfigStore) -> LockState {
    if env::var("LOCAL_AIDE_FORCE_TRAINING").ok().as_deref() == Some("1") {
        return LockState {
            locked: true,
            reason: Some("forced_training_test".to_string()),
            training_pid: 0,
            training_pid_alive: false,
        };
    }
    if env::var("LOCAL_AIDE_FORCE_QUIET").ok().as_deref() == Some("1") {
        return LockState {
            locked: true,
            reason: Some("forced_quiet_test".to_string()),
            training_pid: 0,
            training_pid_alive: false,
        };
    }
    let training_env = env::var("LOCAL_AIDE_TRAINING_STATUS_FILE")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let default_state_dir = {
        let cfg = oflo_store.load();
        oflo_store.resolve_training_dir(Some(&cfg)).join("state")
    };
    let training_path = training_env
        .clone()
        .map(PathBuf::from)
        .unwrap_or_else(|| default_state_dir.join("training-status.json"));
    let run_lock_path = env::var("LOCAL_AIDE_RUN_LOCK_FILE")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            if training_env.is_some() {
                training_path
                    .parent()
                    .map(|p| p.join("run-lock.json"))
                    .unwrap_or_else(|| PathBuf::from("run-lock.json"))
            } else {
                default_state_dir.join("run-lock.json")
            }
        });
    check_training_lock_paths(&training_path, &run_lock_path)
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
    if let Some(think) = body.get("think").or_else(|| body.get("chat_template_kwargs")) {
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
    let mut bytes = 0u64;
    if let Ok(out) = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .output()
    {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            if let Some(first) = text.lines().next() {
                if let Ok(mib) = first.trim().parse::<f64>() {
                    if mib > 0.0 {
                        bytes = (mib * 1024.0 * 1024.0).round() as u64;
                    }
                }
            }
        }
    }
    if let Ok(mut guard) = state.vram_cache.lock() {
        *guard = Some(VramCache {
            bytes,
            sampled_at: Instant::now(),
        });
    }
    bytes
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
    let sys_content: String = msgs
        .iter()
        .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("system"))
        .and_then(|m| m.get("content").and_then(|c| c.as_str()))
        .unwrap_or("")
        .chars()
        .take(4096)
        .collect();
    let usr_content: String = msgs
        .iter()
        .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
        .and_then(|m| m.get("content").and_then(|c| c.as_str()))
        .unwrap_or("")
        .chars()
        .take(4096)
        .collect();
    let combined = format!("{sys_content}\n---\n{usr_content}");
    if combined.len() >= 64 {
        let mut h = Sha256::new();
        h.update(combined.as_bytes());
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

fn iso_now() -> String {
    Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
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

fn build_llama_payload_from_ollama(o_body: &Value, slot_id: usize, state: &AppState) -> Value {
    let opts = o_body.get("options").and_then(|v| v.as_object());
    let stream = o_body.get("stream").and_then(|v| v.as_bool()).unwrap_or(true);
    let model = o_body
        .get("model")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(&state.cfg.model_tag);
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
    payload.insert("id_slot".to_string(), json!(slot_id));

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

fn ollama_timing_fields(timings: Option<&Value>, usage: Option<&Value>, total_ns: u64) -> Map<String, Value> {
    let cached_prompt = timings.and_then(|t| t.get("cache_n")).and_then(|v| v.as_u64()).unwrap_or(0);
    let uncached_prompt = timings.and_then(|t| t.get("prompt_n")).and_then(|v| v.as_u64()).unwrap_or(0);
    let usage_prompt = usage.and_then(|u| u.get("prompt_tokens")).and_then(|v| v.as_u64()).unwrap_or(0);
    let prompt_count = usage_prompt.max(cached_prompt + uncached_prompt);
    let eval_count = timings
        .and_then(|t| t.get("predicted_n"))
        .and_then(|v| v.as_u64())
        .or_else(|| usage.and_then(|u| u.get("completion_tokens")).and_then(|v| v.as_u64()))
        .unwrap_or(0);
    let prompt_ns = (timings.and_then(|t| t.get("prompt_ms")).and_then(|v| v.as_f64()).unwrap_or(0.0) * 1e6).round() as u64;
    let eval_ns = (timings.and_then(|t| t.get("predicted_ms")).and_then(|v| v.as_f64()).unwrap_or(0.0) * 1e6).round() as u64;

    let mut m = Map::new();
    m.insert("total_duration".to_string(), json!(total_ns.max(prompt_ns + eval_ns)));
    m.insert("load_duration".to_string(), json!(0));
    m.insert("prompt_eval_count".to_string(), json!(prompt_count));
    m.insert("prompt_cached_count".to_string(), json!(cached_prompt));
    m.insert("prompt_eval_duration".to_string(), json!(prompt_ns));
    m.insert("eval_count".to_string(), json!(eval_count));
    m.insert("eval_duration".to_string(), json!(eval_ns));
    m
}

fn convert_tool_calls_to_ollama(tool_calls: &[Value]) -> Option<Value> {
    if tool_calls.is_empty() {
        return None;
    }
    let out: Vec<Value> = tool_calls
        .iter()
        .map(|tc| {
            let func = tc.get("function");
            let name = func.and_then(|f| f.get("name")).and_then(|v| v.as_str()).unwrap_or("");
            let args_val = match func.and_then(|f| f.get("arguments")) {
                Some(Value::String(s)) => serde_json::from_str::<Value>(s).unwrap_or_else(|_| json!({ "raw": s })),
                Some(other) => other.clone(),
                None => json!({}),
            };
            json!({
                "id": tc.get("id").cloned().unwrap_or(Value::Null),
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": args_val
                }
            })
        })
        .collect();
    Some(Value::Array(out))
}

const UPSTREAM_RETRY_DELAYS_MS: [u64; 2] = [150, 300];

fn build_upstream_client() -> reqwest::Client {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .read_timeout(Duration::from_secs(90))
        .pool_idle_timeout(Duration::from_secs(90))
        .pool_max_idle_per_host(32)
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
            "message": format!("llama-server unavailable or restarting: {detail}"),
            "retryable": true
        }),
    )
}

fn engine_unavailable_openai_with_code(code: &str, detail: &str) -> Response {
    json_response(
        StatusCode::SERVICE_UNAVAILABLE,
        json!({
            "error": {
                "message": format!("llama-server unavailable or restarting: {detail}"),
                "type": "service_unavailable",
                "code": code
            },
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
    match fetch_engine_json(&state, "/health", 2500).await {
        Ok(h) => {
            let ok = h.get("status").and_then(|v| v.as_str()) == Some("ok");
            let info = read_active_model_info(&state);
            let meta = state.effective_model_meta();
            json_response(
                if ok { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE },
                json!({
                    "ok": ok,
                    "engine": "llama-server",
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
                    "clusterActive": false,
                    "cluster": cluster_json
                }),
            )
        }
        Err(e) => json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({
                "ok": false,
                "engine": "llama-server",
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
                "error": e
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
        }
    }
    let (delta_decode_tps, delta_prompt_tps, moe_hit_rate) = {
        let mut prev = state.strata_metrics_prev.lock().unwrap_or_else(|e| e.into_inner());
        let d_pred_toks = pred_tokens_total.saturating_sub(prev.tokens_predicted);
        let d_pred_secs = (pred_seconds_total - prev.tokens_predicted_secs).max(0.0);
        let d_prompt_toks = prompt_tokens_total.saturating_sub(prev.prompt_tokens);
        let d_prompt_secs = (prompt_seconds_total - prev.prompt_secs).max(0.0);
        let d_hits = moe_cache_hits_total.saturating_sub(prev.moe_cache_hits);
        let d_misses = moe_cache_misses_total.saturating_sub(prev.moe_cache_misses);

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

        if d_pred_toks >= 16 && d_pred_secs > 0.01 {
            if let Some(ref tx) = state.strata_cal_tx {
                let meta = state.effective_model_meta();
                let model_key = if !meta.digest.is_empty() {
                    meta.digest.as_str()
                } else {
                    meta.tag.as_str()
                };
                let topo_key = format!("backends={}:slots={}", total_backends, state.max_slots);
                let sample = oflo_core::strata::StrataTelemetrySample {
                    model_fingerprint_hash: oflo_core::strata::calibration::fnv1a_hash_str(model_key),
                    topology_fingerprint_hash: oflo_core::strata::calibration::fnv1a_hash_str(&topo_key),
                    predicted_tokens: d_pred_toks.min(u32::MAX as u64) as u32,
                    decode_tok_per_sec: (d_pred_toks as f64) / d_pred_secs,
                    prompt_tok_per_sec: if d_prompt_toks >= 16 && d_prompt_secs > 0.005 {
                        (d_prompt_toks as f64) / d_prompt_secs
                    } else {
                        0.0
                    },
                    cpu_share_used: 0.52,
                    moe_cache_hit_rate: hit_rate,
                    http_status: 200,
                    timed_out: false,
                };
                let _ = tx.try_send(sample);
            }
            prev.tokens_predicted = pred_tokens_total;
            prev.tokens_predicted_secs = pred_seconds_total;
            prev.prompt_tokens = prompt_tokens_total;
            prev.prompt_secs = prompt_seconds_total;
            prev.moe_cache_hits = moe_cache_hits_total;
            prev.moe_cache_misses = moe_cache_misses_total;
        } else if pred_tokens_total < prev.tokens_predicted {
            // Engine restarted: reset delta baseline cleanly.
            *prev = StrataMetricsPrev {
                tokens_predicted: pred_tokens_total,
                tokens_predicted_secs: pred_seconds_total,
                prompt_tokens: prompt_tokens_total,
                prompt_secs: prompt_seconds_total,
                moe_cache_hits: moe_cache_hits_total,
                moe_cache_misses: moe_cache_misses_total,
            };
        }
        (
            (dec_tps * 100.0).round() / 100.0,
            (prm_tps * 100.0).round() / 100.0,
            if hit_rate >= 0.0 { Some((hit_rate * 1000.0).round() / 1000.0) } else { None },
        )
    };
    let configured_spec = state.cfg.spec_type.trim().to_string();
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
    json_response(
        StatusCode::OK,
        json!({
            "engine": if cluster_active { "oflo-netcode-cluster" } else { "llama-server" },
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
            "loadMode": state.cfg.load_mode,
            "cacheRamMiB": state.cfg.cache_ram_mib,
            "cacheHits": cache_hits,
            "cacheMisses": cache_misses,
            "cacheEntries": cache_entries,
            "cacheBytes": cache_bytes,
            "clusterActive": cluster_active || multi_node_active,
            "poolMode": pool_stats.pool_mode,
            "poolBackends": pool_stats.backends,
            "mtp": mtp_json,
            "cluster": cluster_json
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
    json_response(
        StatusCode::OK,
        json!({
            "ok": true,
            "rpcReconfiguring": stats.rpc_reconfiguring,
            "totalActiveSlots": stats.total_active_slots,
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
    if let Err(e) = state.cluster_bridge.apply_runtime_config(cfg) {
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

    let req_model = body
        .get("model")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(&state.cfg.model_tag)
        .to_string();

    // Empty prewarm request on /api/generate
    if is_generate {
        let prompt = body.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
        if prompt.is_empty() {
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
                Err(_) => json_response(StatusCode::SERVICE_UNAVAILABLE, json!({ "error": "llama-server offline" })),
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
    let active_digest = read_active_model_info(&state).digest;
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

    let t0 = Instant::now();
    let dispatch_res = state
        .multi_node_pool
        .dispatch_upstream(
            &state.client,
            lane,
            prefix_hash.as_deref(),
            "/v1/chat/completions",
            want_stream,
            |slot_id| build_llama_payload_from_ollama(&body, slot_id, &state),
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
            mut stream,
            started_at,
            ..
        } => {
            let node_id = guard.node_id().to_string();
            // Streaming SSE -> Ollama NDJSON with channel backpressure; dropping receiver cancels task & drops BackendSlotGuard immediately!
            let (tx, mut rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(32);
            let cache_arc = Arc::clone(&state.response_cache);
            tokio::spawn(async move {
                let mut buf = String::new();
                let mut cache_buf: Vec<u8> = Vec::new();
                let mut cache_overflow = cache_key.is_none();
                let mut last_timings: Option<Value> = None;
                let mut last_usage: Option<Value> = None;
                let mut finish_reason = "stop".to_string();
                let mut tool_tok_pending: u32 = 0;
                let mut token_events: u64 = 0;
                let mut acc_tool_calls: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
                let mut stream_err: Option<String> = None;

                let mut pending_first = first_chunk;
                loop {
                    let chunk = if let Some(first) = pending_first.take() {
                        first
                    } else {
                        match stream.next().await {
                            Some(Ok(c)) => c,
                            Some(Err(e)) => {
                                stream_err = Some(e.to_string());
                                break;
                            }
                            None => break,
                        }
                    };
                    buf.push_str(&String::from_utf8_lossy(&chunk));
                    let mut consumed = 0usize;
                    while let Some(rel_nl) = buf[consumed..].find('\n') {
                        let raw_line = buf[consumed..consumed + rel_nl].trim();
                        consumed += rel_nl + 1;
                        let Some(data) = raw_line.strip_prefix("data:") else {
                            continue;
                        };
                        let data = data.trim();
                        if data.is_empty() || data == "[DONE]" {
                            continue;
                        }
                        let Ok(evt) = serde_json::from_str::<Value>(data) else {
                            continue;
                        };
                        if let Some(t) = evt.get("timings") {
                            last_timings = Some(t.clone());
                        }
                        if let Some(u) = evt.get("usage") {
                            last_usage = Some(u.clone());
                        }
                        let Some(ch) = evt.get("choices").and_then(|c| c.get(0)) else {
                            continue;
                        };
                        if let Some(fr) = ch.get("finish_reason").and_then(|v| v.as_str()) {
                            if !fr.is_empty() {
                                finish_reason = fr.to_string();
                            }
                        }
                        let delta = ch.get("delta");
                        if let Some(tcs) = delta.and_then(|d| d.get("tool_calls")).and_then(|v| v.as_array()) {
                            for tc in tcs {
                                let idx = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                                let entry = acc_tool_calls
                                    .entry(idx)
                                    .or_insert_with(|| (format!("call_{idx}"), String::new(), String::new()));
                                if let Some(id) = tc.get("id").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                                    entry.0 = id.to_string();
                                }
                                if let Some(f) = tc.get("function") {
                                    if let Some(n) = f.get("name").and_then(|v| v.as_str()) {
                                        entry.1.push_str(n);
                                    }
                                    if let Some(a) = f.get("arguments").and_then(|v| v.as_str()) {
                                        entry.2.push_str(a);
                                    }
                                }
                            }
                            tool_tok_pending += 1;
                            token_events += 1;
                        }
                        let text_piece = delta.and_then(|d| d.get("content")).and_then(|v| v.as_str()).unwrap_or("");
                        let think_piece = delta.and_then(|d| d.get("reasoning_content")).and_then(|v| v.as_str()).unwrap_or("");
                        if !text_piece.is_empty() || !think_piece.is_empty() {
                            token_events += 1;
                            let out = if is_generate {
                                json!({
                                    "model": req_model,
                                    "created_at": iso_now(),
                                    "response": text_piece,
                                    "done": false
                                })
                            } else {
                                let mut m = Map::new();
                                m.insert("role".to_string(), json!("assistant"));
                                m.insert("content".to_string(), json!(text_piece));
                                if !think_piece.is_empty() {
                                    m.insert("thinking".to_string(), json!(think_piece));
                                }
                                json!({
                                    "model": req_model,
                                    "created_at": iso_now(),
                                    "message": Value::Object(m),
                                    "done": false
                                })
                            };
                            let mut line = serde_json::to_string(&out).unwrap_or_default();
                            line.push('\n');
                            if !cache_overflow {
                                if cache_buf.len() + line.len() <= CACHE_MAX_ENTRY_BYTES {
                                    cache_buf.extend_from_slice(line.as_bytes());
                                } else {
                                    cache_overflow = true;
                                    cache_buf.clear();
                                }
                            }
                            if tx.send(Ok(Bytes::from(line))).await.is_err() {
                                return;
                            }
                        } else if !is_generate && tool_tok_pending >= 4 {
                            let hb = json!({
                                "model": req_model,
                                "created_at": iso_now(),
                                "message": { "role": "assistant", "content": "" },
                                "_tool_tokens": tool_tok_pending,
                                "done": false
                            });
                            tool_tok_pending = 0;
                            let mut line = serde_json::to_string(&hb).unwrap_or_default();
                            line.push('\n');
                            if tx.send(Ok(Bytes::from(line))).await.is_err() {
                                return;
                            }
                        }
                    }
                    if consumed > 0 {
                        buf.drain(..consumed);
                    }
                }

                if let Some(err_detail) = stream_err {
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
                if let Some(tps) = last_timings
                    .as_ref()
                    .and_then(|t| t.get("predicted_per_second"))
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .or_else(|| {
                        let toks = last_usage
                            .as_ref()
                            .and_then(|u| u.get("completion_tokens"))
                            .and_then(Value::as_u64)
                            .unwrap_or(token_events);
                        let secs = elapsed.as_secs_f64();
                        (toks > 0 && secs > 1e-4).then_some(toks as f64 / secs)
                    })
                {
                    guard.record_tok_per_sec(tps);
                }

                let total_ns = t0.elapsed().as_nanos() as u64;
                let mut done_obj = ollama_timing_fields(last_timings.as_ref(), last_usage.as_ref(), total_ns);
                done_obj.insert("model".to_string(), json!(req_model));
                done_obj.insert("created_at".to_string(), json!(iso_now()));
                done_obj.insert("done".to_string(), json!(true));
                done_obj.insert("done_reason".to_string(), json!(finish_reason));
                if is_generate {
                    done_obj.insert("response".to_string(), json!(""));
                } else {
                    let mut final_msg = Map::new();
                    final_msg.insert("role".to_string(), json!("assistant"));
                    final_msg.insert("content".to_string(), json!(""));
                    if !acc_tool_calls.is_empty() {
                        let raw_tcs: Vec<Value> = acc_tool_calls
                            .into_values()
                            .map(|(id, name, args)| {
                                json!({ "id": id, "type": "function", "function": { "name": name, "arguments": args } })
                            })
                            .collect();
                        if let Some(converted) = convert_tool_calls_to_ollama(&raw_tcs) {
                            final_msg.insert("tool_calls".to_string(), converted);
                        }
                    }
                    done_obj.insert("message".to_string(), Value::Object(final_msg));
                }
                let mut final_line = serde_json::to_string(&Value::Object(done_obj)).unwrap_or_default();
                final_line.push('\n');
                if !cache_overflow {
                    if let Some(ck) = cache_key {
                        if cache_buf.len() + final_line.len() <= CACHE_MAX_ENTRY_BYTES {
                            cache_buf.extend_from_slice(final_line.as_bytes());
                            cache_arc.put(
                                ck,
                                CachedResponse {
                                    content_type: "application/x-ndjson; charset=utf-8".to_string(),
                                    body: Bytes::from(cache_buf),
                                },
                            );
                        }
                    }
                }
                let _ = tx.send(Ok(Bytes::from(final_line))).await;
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
            builder.body(Body::from_stream(stream)).unwrap()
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
            drop(guard);

            let mut builder = Response::builder()
                .status(status_code)
                .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
                .header("X-Aide-Cache", "MISS");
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
            builder.body(Body::from(body)).unwrap()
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
            let mut builder = Response::builder()
                .status(status_code)
                .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
                .header("X-Aide-Cache", "MISS");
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
                            inspect_sse(&b);
                            if !cache_overflow {
                                if cache_buf.len() + b.len() <= CACHE_MAX_ENTRY_BYTES {
                                    cache_buf.extend_from_slice(&b);
                                } else {
                                    cache_overflow = true;
                                    cache_buf.clear();
                                }
                            }
                            if tx.send(Ok(b)).await.is_err() {
                                clean_eof = false;
                                break;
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
            builder.body(Body::from_stream(stream)).unwrap()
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
    let active_digest = read_active_model_info(&state).digest;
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
        let req_model = body
            .get("model")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(&state.cfg.model_tag)
            .to_string();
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

    let slot_ctx_cap = state.slot_ctx_cap;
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
                    obj.insert("cache_prompt".to_string(), json!(true));
                    if !obj.get("id_slot").map(|v| v.is_number()).unwrap_or(false) {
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
    let active_digest = read_active_model_info(&state).digest;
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
        let req_model = body
            .get("model")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(&state.cfg.model_tag)
            .to_string();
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
                    obj.insert("cache_prompt".to_string(), json!(true));
                    if !obj.get("id_slot").map(|v| v.is_number()).unwrap_or(false) {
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
    let mut resp = builder.body(Body::from_stream(stream)).unwrap();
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

#[tokio::main]
async fn main() {
    let (cfg, config_dir) = load_config();
    let engine_host = env::var("LOCAL_AIDE_ENGINE_HOST")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| cfg.engine_host.clone());
    let engine_port: u16 = env::var("LOCAL_AIDE_ENGINE_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(cfg.engine_port);
    let router_host = env::var("LOCAL_AIDE_ROUTER_HOST")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| cfg.router_host.clone());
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

    let oflo_store = OfloConfigStore::new(OfloConfigStore::default_state_dir(), None);
    let client = build_upstream_client();
    let cluster_bridge = match cfg.cluster.as_ref() {
        Some(c_cfg) => ClusterRouterBridge::from_runtime_config(c_cfg)
            .unwrap_or_else(|_| ClusterRouterBridge::inactive()),
        None => ClusterRouterBridge::inactive(),
    };

    let (strata_cal_tx, mut strata_cal_rx) =
        tokio::sync::mpsc::channel::<oflo_core::strata::StrataTelemetrySample>(32);
    let cal_state_dir = oflo_store.state_dir().to_path_buf();
    tokio::spawn(async move {
        let mut store = oflo_core::strata::StrataCalibrationStore::load(&cal_state_dir);
        let mut last_flush = Instant::now() - Duration::from_secs(10);
        while let Some(sample) = strata_cal_rx.recv().await {
            if store.record_sample(sample) && last_flush.elapsed() >= Duration::from_secs(5) {
                let _ = store.save(&cal_state_dir);
                last_flush = Instant::now();
            }
        }
    });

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
    let actual_addr = listener.local_addr().unwrap();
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
mod tests {
    use super::*;

    #[tokio::test]
    async fn slot_scheduler_priority_and_affinity() {
        let sched = SlotScheduler::new(3);
        // Swarm skips slot 0 when slots 1..2 are free
        let g1 = sched.acquire("swarm", Some("prefixA".into())).await;
        assert_ne!(g1.slot_id(), 0);
        // Interactive gets slot 0
        let g0 = sched.acquire("interactive", Some("prefix0".into())).await;
        assert_eq!(g0.slot_id(), 0);
        // Release g1, then re-acquire with same prefixA -> sticky affinity hits same slot
        let id1 = g1.slot_id();
        drop(g1);
        let g1_again = sched.acquire("swarm", Some("prefixA".into())).await;
        assert_eq!(g1_again.slot_id(), id1);
        drop(g0);
        drop(g1_again);
    }

    fn test_state(cfg: EngineConfig, engine_port: u16, state_dir: PathBuf) -> Arc<AppState> {
        Arc::new(AppState {
            cfg,
            config_dir: state_dir.clone(),
            oflo_store: OfloConfigStore::new(state_dir, None),
            engine_host: "127.0.0.1".into(),
            engine_port,
            max_slots: 4,
            slot_ctx_cap: 32768,
            scheduler: SlotScheduler::new(4),
            multi_node_pool: MultiNodeSlotPool::new_solo("127.0.0.1", engine_port, 4),
            client: build_upstream_client(),
            vram_cache: Mutex::new(None),
            routing_cache: Mutex::new(RoutingModeCache::default()),
            active_model_cache: Mutex::new(None),
            mtp_cache: Mutex::new(None),
            strata_metrics_prev: Mutex::new(StrataMetricsPrev::default()),
            strata_cal_tx: None,
            response_cache: ResponseCache::new(CACHE_MAX_ENTRIES, CACHE_MAX_BYTES),
            cluster_bridge: ClusterRouterBridge::inactive(),
        })
    }

    #[test]
    fn parse_prometheus_mtp_metrics_extracts_counters_and_pos0() {
        let sample = "\
# HELP llamacpp:spec_decode_num_draft_tokens_total Speculative: Total draft tokens generated
llamacpp:spec_decode_num_draft_tokens_total 260
llamacpp:spec_decode_num_accepted_tokens_total 163
llamacpp:spec_decode_num_drafts_total 87
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\"0\"} 82
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\"1\"} 55
llamacpp:tokens_predicted_total 1288
llamacpp:tokens_predicted_seconds_total 18.21
llamacpp:prompt_tokens_total 4096
llamacpp:prompt_seconds_total 8.10
llamacpp:moe_cache_hits_total 912
llamacpp:moe_cache_misses_total 288
";
        let c = parse_prometheus_mtp_metrics(sample);
        assert_eq!(c.draft_tokens, 260);
        assert_eq!(c.accepted_tokens, 163);
        assert_eq!(c.draft_steps, 87);
        assert_eq!(c.pos0_accepted, 82);
        assert_eq!(c.tokens_predicted_total, 1288);
        assert!((c.tokens_predicted_seconds_total - 18.21).abs() < 1e-6);
        assert_eq!(c.prompt_tokens_total, 4096);
        assert!((c.prompt_seconds_total - 8.10).abs() < 1e-6);
        assert_eq!(c.moe_cache_hits_total, 912);
        assert_eq!(c.moe_cache_misses_total, 288);
    }

    #[test]
    fn ollama_payload_maps_zero_temp_and_think() {
        let tmp = env::temp_dir().join(format!("jstack-router-payload-{}", std::process::id()));
        let state = test_state(EngineConfig::default(), 11436, tmp);
        assert_eq!(state.cfg.kv_unified_per_slot, Some(131072));
        let body = json!({
            "model": "qwen4-35b-a3b:iq4xs",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": false,
            "think": false,
            "options": { "temperature": 0, "num_predict": 256 }
        });
        let p = build_llama_payload_from_ollama(&body, 2, &state);
        assert_eq!(p["id_slot"], 2);
        assert_eq!(p["max_tokens"], 256);
        assert_eq!(p["top_k"], 0);
        assert_eq!(p["chat_template_kwargs"]["enable_thinking"], false);
    }

    #[test]
    fn pid_verified_training_lock_distinguishes_live_dead_and_paused() {
        let tmp = env::temp_dir().join(format!("jstack-router-pidtest-{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp);
        let ts_path = tmp.join("training-status.json");
        let rl_path = tmp.join("run-lock.json");

        // 1. Live current PID in training-status.json -> locked
        let my_pid = std::process::id();
        assert!(is_pid_alive(my_pid));
        fs::write(&ts_path, json!({ "state": "running", "pid": my_pid }).to_string()).unwrap();
        let st1 = check_training_lock_paths(&ts_path, &rl_path);
        assert!(st1.locked);
        assert_eq!(st1.training_pid, my_pid);
        assert!(st1.training_pid_alive);

        // 2. Dead/stale PID in training-status.json -> unlocked
        fs::write(&ts_path, json!({ "state": "running", "pid": 999_999_991u32 }).to_string()).unwrap();
        let st2 = check_training_lock_paths(&ts_path, &rl_path);
        assert!(!st2.locked);
        assert!(!st2.training_pid_alive);

        // 3. paused_for_query with pid=0 -> unlocked
        fs::write(&ts_path, json!({ "state": "paused_for_query", "pid": 0 }).to_string()).unwrap();
        let st3 = check_training_lock_paths(&ts_path, &rl_path);
        assert!(!st3.locked);

        // 4. Live run-lock.json overrides idle status -> locked
        fs::write(&rl_path, json!({ "pid": my_pid }).to_string()).unwrap();
        let st4 = check_training_lock_paths(&ts_path, &rl_path);
        assert!(st4.locked);
        assert_eq!(st4.training_pid, my_pid);
        assert!(st4.training_pid_alive);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn lru_response_cache_evicts_by_count_and_tracks_hits_misses() {
        let cache = ResponseCache::new(2, 1024 * 1024);
        assert!(cache.get("k1").is_none());
        cache.put(
            "k1".into(),
            CachedResponse { content_type: "application/json".into(), body: Bytes::from_static(b"{\"a\":1}") },
        );
        cache.put(
            "k2".into(),
            CachedResponse { content_type: "application/json".into(), body: Bytes::from_static(b"{\"a\":2}") },
        );
        // Touch k1 so k2 becomes LRU
        assert!(cache.get("k1").is_some());
        cache.put(
            "k3".into(),
            CachedResponse { content_type: "application/json".into(), body: Bytes::from_static(b"{\"a\":3}") },
        );
        assert!(cache.get("k2").is_none(), "k2 should have been evicted as LRU");
        assert!(cache.get("k1").is_some());
        assert!(cache.get("k3").is_some());
        let (hits, misses, entries, _) = cache.stats();
        assert_eq!(hits, 3);
        assert_eq!(misses, 2);
        assert_eq!(entries, 2);

        // Cache key invalidates when active model digest changes
        let hdrs = HeaderMap::new();
        let body_no_temp = json!({ "model": "qwen4", "messages": [{ "role": "user", "content": "hello world" }] });
        assert!(build_cache_key("ollama_chat", &hdrs, &body_no_temp, "digest_v1", false).is_none());
        let body = json!({ "model": "qwen4", "temperature": 0.0, "messages": [{ "role": "user", "content": "hello   world" }] });
        let k_a = build_cache_key("ollama_chat", &hdrs, &body, "digest_v1", false).unwrap();
        let k_b = build_cache_key("ollama_chat", &hdrs, &body, "digest_v2", false).unwrap();
        assert_ne!(k_a, k_b);
        let body2 = json!({ "model": "qwen4", "temperature": 0.0, "messages": [{ "role": "user", "content": "hello world" }] });
        let k_a2 = build_cache_key("ollama_chat", &hdrs, &body2, "digest_v1", false).unwrap();
        assert_eq!(k_a, k_a2, "whitespace-normalized prompts must share cache key");
    }

    #[tokio::test]
    async fn openai_models_and_tags_merge_oflo_config_and_upstream_models() {
        // Spawn a lightweight mock llama-server serving /v1/models
        let mock_app = Router::new().route(
            "/v1/models",
            get(|| async {
                axum::Json(json!({
                    "object": "list",
                    "data": [
                        { "id": "qwen2.5-coder:14b", "object": "model" },
                        { "id": "upstream-gguf-model", "object": "model" }
                    ]
                }))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, mock_app).await;
        });

        let tmp = env::temp_dir().join(format!("jstack-router-models-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        // Save OfloConfig dynamically into isolated state dir
        let store = OfloConfigStore::new(&tmp, None);
        let mut oflo_cfg = OfloConfig {
            role: OfloRole::Host,
            ..OfloConfig::default()
        };
        oflo_cfg.active_model.tag = "qwen2.5-coder:14b".into();
        oflo_cfg.active_model.family = "qwen2".into();
        oflo_cfg.active_model.param_size = "14B".into();
        oflo_cfg.active_model.quant = "Q4_K_M".into();
        store.save(oflo_cfg, false).unwrap();

        let state = test_state(EngineConfig::default(), addr.port(), tmp.clone());

        let models_resp = handle_openai_models(State(state.clone()), HeaderMap::new()).await;
        assert_eq!(models_resp.status(), StatusCode::OK);
        let models_bytes = axum::body::to_bytes(models_resp.into_body(), 64 * 1024).await.unwrap();
        let models_json: Value = serde_json::from_slice(&models_bytes).unwrap();
        assert_eq!(models_json["object"], "list");
        assert_eq!(models_json["data"].as_array().unwrap().len(), 2);
        assert_eq!(models_json["data"][0]["id"], "qwen2.5-coder:14b");
        assert_eq!(models_json["data"][0]["owned_by"], "oflo");
        assert_eq!(models_json["data"][1]["id"], "upstream-gguf-model");
        assert_eq!(models_json["data"][1]["owned_by"], "llama-server");

        let tags_resp = handle_api_tags(State(state.clone()), HeaderMap::new()).await;
        assert_eq!(tags_resp.status(), StatusCode::OK);
        let tags_bytes = axum::body::to_bytes(tags_resp.into_body(), 64 * 1024).await.unwrap();
        let tags_json: Value = serde_json::from_slice(&tags_bytes).unwrap();
        assert_eq!(tags_json["models"].as_array().unwrap().len(), 2);
        assert_eq!(tags_json["models"][0]["name"], "qwen2.5-coder:14b");
        assert_eq!(tags_json["models"][0]["details"]["family"], "qwen2");
        assert_eq!(tags_json["models"][0]["details"]["parameter_size"], "14B");
        assert_eq!(tags_json["models"][0]["details"]["quantization_level"], "Q4_K_M");
        assert_eq!(tags_json["models"][1]["name"], "upstream-gguf-model");

        assert_eq!(state.effective_role(), "host");

        srv.abort();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn send_upstream_with_retry_recovers_after_two_transient_drops() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let attempts = Arc::new(AtomicU64::new(0));
        let attempts_server = Arc::clone(&attempts);

        let server_task = tokio::spawn(async move {
            for _ in 0..3 {
                let (mut stream, _) = listener.accept().await.unwrap();
                let n = attempts_server.fetch_add(1, Ordering::SeqCst) + 1;
                if n <= 2 {
                    // Simulate llama-server resetting twice while restarting
                    drop(stream);
                    continue;
                }
                let mut req_buf = [0u8; 4096];
                let _ = stream.read(&mut req_buf).await;
                let body = r#"{"ok":true,"recovered":true}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                stream.write_all(resp.as_bytes()).await.unwrap();
                let _ = stream.shutdown().await;
            }
        });

        let client = build_upstream_client();
        let url = format!("http://{addr}/v1/chat/completions");
        let payload = json!({ "model": "test", "messages": [{ "role": "user", "content": "ping" }] });

        let resp = send_upstream_with_retry(|| client.post(&url).json(&payload))
            .await
            .expect("third attempt should succeed transparently after 2 retries");

        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        let json_body: Value = resp.json().await.unwrap();
        assert_eq!(json_body["ok"], true);
        assert_eq!(json_body["recovered"], true);
        assert_eq!(attempts.load(Ordering::SeqCst), 3);
        server_task.await.unwrap();
    }

    #[tokio::test]
    async fn returns_structured_json_503_when_upstream_llama_server_is_restarting() {
        // Reserve and immediately close an ephemeral port so connections are guaranteed refused
        let probe = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let closed_port = probe.local_addr().unwrap().port();
        drop(probe);

        let tmp = env::temp_dir().join(format!("jstack-router-503-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let state = test_state(EngineConfig::default(), closed_port, tmp.clone());

        let ollama_body = Bytes::from(
            json!({ "model": "qwen4", "messages": [{ "role": "user", "content": "hi" }], "stream": false })
                .to_string(),
        );
        let ollama_resp = handle_ollama_chat(State(state.clone()), HeaderMap::new(), ollama_body).await;
        assert_eq!(ollama_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        let obytes = axum::body::to_bytes(ollama_resp.into_body(), 64 * 1024).await.unwrap();
        let ojson: Value = serde_json::from_slice(&obytes).unwrap();
        assert_eq!(ojson["error"], "engine_unavailable");
        assert_eq!(ojson["code"], "engine_restarting");
        assert_eq!(ojson["retryable"], true);

        let oai_body = Bytes::from(
            json!({ "model": "qwen4", "messages": [{ "role": "user", "content": "hi" }], "stream": false })
                .to_string(),
        );
        let oai_resp = handle_openai_chat(State(state), HeaderMap::new(), oai_body).await;
        assert_eq!(oai_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        let abytes = axum::body::to_bytes(oai_resp.into_body(), 64 * 1024).await.unwrap();
        let ajson: Value = serde_json::from_slice(&abytes).unwrap();
        assert_eq!(ajson["error"]["type"], "service_unavailable");
        assert_eq!(ajson["error"]["code"], "engine_restarting");
        assert_eq!(ajson["retryable"], true);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn router_status_health_and_proxy_responses_expose_routing_mode_and_tier_headers() {
        let mock_app = Router::new()
            .route("/health", get(|| async { axum::Json(json!({ "status": "ok" })) }))
            .route(
                "/v1/chat/completions",
                post(|| async {
                    axum::Json(json!({
                        "id": "chatcmpl-route-test",
                        "choices": [{
                            "index": 0,
                            "finish_reason": "stop",
                            "message": { "role": "assistant", "content": "ok" }
                        }],
                        "usage": { "prompt_tokens": 10, "completion_tokens": 2 }
                    }))
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, mock_app).await;
        });

        let tmp = env::temp_dir().join(format!("jstack-router-route-mode-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let store = OfloConfigStore::new(&tmp, None);
        let mut oflo_cfg = OfloConfig::default();
        oflo_cfg.routing.mode = RoutingMode::Aggressive;
        store.save(oflo_cfg.clone(), false).unwrap();

        let state = test_state(EngineConfig::default(), addr.port(), tmp.clone());

        // 1. /router/status & /router/health expose routingMode == "aggressive"
        let st_resp = handle_router_status(State(state.clone())).await;
        assert_eq!(st_resp.status(), StatusCode::OK);
        let st_json: Value = serde_json::from_slice(
            &axum::body::to_bytes(st_resp.into_body(), 64 * 1024).await.unwrap(),
        )
        .unwrap();
        assert_eq!(st_json["routingMode"], "aggressive");

        let h_resp = handle_router_health(State(state.clone())).await;
        assert_eq!(h_resp.status(), StatusCode::OK);
        let h_json: Value = serde_json::from_slice(
            &axum::body::to_bytes(h_resp.into_body(), 64 * 1024).await.unwrap(),
        )
        .unwrap();
        assert_eq!(h_json["routingMode"], "aggressive");

        // 2. /api/chat stamps X-Oflo-Route-Mode + default X-Oflo-Task-Tier ("routine")
        let chat_body = Bytes::from(
            json!({ "model": "qwen4", "messages": [{ "role": "user", "content": "hello" }], "stream": false })
                .to_string(),
        );
        let chat_resp = handle_ollama_chat(State(state.clone()), HeaderMap::new(), chat_body).await;
        assert_eq!(chat_resp.status(), StatusCode::OK);
        assert_eq!(
            chat_resp.headers().get("x-oflo-route-mode").and_then(|v| v.to_str().ok()),
            Some("aggressive")
        );
        assert_eq!(
            chat_resp.headers().get("x-oflo-task-tier").and_then(|v| v.to_str().ok()),
            Some("routine")
        );

        // 3. Switch config to "low" & pass custom X-Oflo-Task-Tier: complex on /v1/chat/completions
        oflo_cfg.routing.mode = RoutingMode::Low;
        store.save(oflo_cfg, false).unwrap();
        // Refresh via /router/status
        let st_low = handle_router_status(State(state.clone())).await;
        let st_low_json: Value = serde_json::from_slice(
            &axum::body::to_bytes(st_low.into_body(), 64 * 1024).await.unwrap(),
        )
        .unwrap();
        assert_eq!(st_low_json["routingMode"], "low");

        let mut req_headers = HeaderMap::new();
        req_headers.insert("x-oflo-task-tier", HeaderValue::from_static("complex"));
        req_headers.insert("x-aide-no-cache", HeaderValue::from_static("1"));
        let oai_body = Bytes::from(
            json!({ "model": "qwen4", "messages": [{ "role": "user", "content": "refactor" }], "stream": false })
                .to_string(),
        );
        let oai_resp = handle_openai_chat(State(state), req_headers, oai_body).await;
        assert_eq!(oai_resp.status(), StatusCode::OK);
        assert_eq!(
            oai_resp.headers().get("x-oflo-route-mode").and_then(|v| v.to_str().ok()),
            Some("low")
        );
        assert_eq!(
            oai_resp.headers().get("x-oflo-task-tier").and_then(|v| v.to_str().ok()),
            Some("complex")
        );

        srv.abort();
        let _ = fs::remove_dir_all(&tmp);
    }

    fn test_state_with_cluster(
        engine_port: u16,
        state_dir: PathBuf,
        cluster_bridge: Arc<ClusterRouterBridge>,
    ) -> Arc<AppState> {
        Arc::new(AppState {
            cfg: EngineConfig::default(),
            config_dir: state_dir.clone(),
            oflo_store: OfloConfigStore::new(state_dir, None),
            engine_host: "127.0.0.1".into(),
            engine_port,
            max_slots: 4,
            slot_ctx_cap: 32768,
            scheduler: SlotScheduler::new(4),
            multi_node_pool: MultiNodeSlotPool::new_solo("127.0.0.1", engine_port, 4),
            client: build_upstream_client(),
            vram_cache: Mutex::new(None),
            routing_cache: Mutex::new(RoutingModeCache::default()),
            active_model_cache: Mutex::new(None),
            mtp_cache: Mutex::new(None),
            strata_metrics_prev: Mutex::new(StrataMetricsPrev::default()),
            strata_cal_tx: None,
            response_cache: ResponseCache::new(CACHE_MAX_ENTRIES, CACHE_MAX_BYTES),
            cluster_bridge,
        })
    }

    struct FailingBackboneVerifyBackend {
        fail_on_tokenize: bool,
    }

    impl oflo_core::cluster::netcode::transport::VerifyBackend for FailingBackboneVerifyBackend {
        fn backend_name(&self) -> &'static str {
            "failing-backbone-verifyd"
        }

        fn prefill<'a>(
            &'a self,
            _session_id: &'a str,
            _prompt_tokens: &'a [u32],
            _sampler_cfg: &'a oflo_core::cluster::netcode::state::SamplerConfig,
        ) -> oflo_core::cluster::netcode::transport::BoxFuture<
            'a,
            Result<
                oflo_core::cluster::netcode::transport::PrefillOutput,
                oflo_core::cluster::netcode::transport::NetcodeError,
            >,
        > {
            Box::pin(async move {
                Err(oflo_core::cluster::netcode::transport::NetcodeError::BackendUnavailable(
                    "backbone node rpc link dropped before token 0".to_string(),
                ))
            })
        }

        fn spec_verify<'a>(
            &'a self,
            _req: oflo_core::cluster::netcode::transport::SpecVerifyRequest,
        ) -> oflo_core::cluster::netcode::transport::BoxFuture<
            'a,
            Result<
                oflo_core::cluster::netcode::state::VerifyVerdict,
                oflo_core::cluster::netcode::transport::NetcodeError,
            >,
        > {
            Box::pin(async move {
                Err(oflo_core::cluster::netcode::transport::NetcodeError::BackendUnavailable(
                    "backbone lost".to_string(),
                ))
            })
        }

        fn kv_rollback<'a>(
            &'a self,
            _session_id: &'a str,
            _new_kv_len: usize,
        ) -> oflo_core::cluster::netcode::transport::BoxFuture<
            'a,
            Result<(), oflo_core::cluster::netcode::transport::NetcodeError>,
        > {
            Box::pin(async { Ok(()) })
        }

        fn tokenize<'a>(
            &'a self,
            _text: &'a str,
        ) -> oflo_core::cluster::netcode::transport::BoxFuture<
            'a,
            Result<Vec<u32>, oflo_core::cluster::netcode::transport::NetcodeError>,
        > {
            let fail = self.fail_on_tokenize;
            Box::pin(async move {
                if fail {
                    Err(oflo_core::cluster::netcode::transport::NetcodeError::BackendUnavailable(
                        "backbone tokenize unreachable".to_string(),
                    ))
                } else {
                    Ok(vec![11, 22, 33, 44])
                }
            })
        }

        fn tokenizer_fingerprint<'a>(
            &'a self,
        ) -> oflo_core::cluster::netcode::transport::BoxFuture<
            'a,
            Result<
                oflo_core::cluster::netcode::transport::TokenizerFingerprint,
                oflo_core::cluster::netcode::transport::NetcodeError,
            >,
        > {
            Box::pin(async {
                Ok(oflo_core::cluster::netcode::transport::TokenizerFingerprint {
                    tokenizer_sha256: "sim-tok-v1".to_string(),
                    vocab_size: 128,
                })
            })
        }
    }

    fn decode_tokens(tokens: &[u32]) -> String {
        let dec = crate::cluster_proxy::default_token_decoder();
        tokens.iter().map(|&t| (dec)(t)).collect()
    }

    fn parse_openai_chat_sse(raw: &str) -> (String, bool, bool) {
        let mut out = String::new();
        let mut saw_role = false;
        let mut saw_done = false;
        for line in raw.lines() {
            let trimmed = line.trim();
            let Some(data) = trimmed.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data == "[DONE]" {
                saw_done = true;
                continue;
            }
            if let Ok(v) = serde_json::from_str::<Value>(data) {
                if let Some(delta) = v
                    .get("choices")
                    .and_then(|c| c.get(0))
                    .and_then(|c| c.get("delta"))
                {
                    if delta.get("role").and_then(Value::as_str) == Some("assistant") {
                        saw_role = true;
                    }
                    if let Some(c) = delta.get("content").and_then(Value::as_str) {
                        out.push_str(c);
                    }
                }
            }
        }
        (out, saw_role, saw_done)
    }

    fn parse_openai_completions_sse(raw: &str) -> (String, bool) {
        let mut out = String::new();
        let mut saw_done = false;
        for line in raw.lines() {
            let trimmed = line.trim();
            let Some(data) = trimmed.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data == "[DONE]" {
                saw_done = true;
                continue;
            }
            if let Ok(v) = serde_json::from_str::<Value>(data) {
                if let Some(txt) = v
                    .get("choices")
                    .and_then(|c| c.get(0))
                    .and_then(|c| c.get("text"))
                    .and_then(Value::as_str)
                {
                    out.push_str(txt);
                }
            }
        }
        (out, saw_done)
    }

    fn parse_ollama_ndjson(raw: &str, is_generate: bool) -> (String, bool) {
        let mut out = String::new();
        let mut saw_done = false;
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let v: Value = serde_json::from_str(trimmed).expect("valid Ollama NDJSON line");
            if is_generate {
                if let Some(r) = v.get("response").and_then(Value::as_str) {
                    out.push_str(r);
                }
            } else if let Some(c) = v
                .get("message")
                .and_then(|m| m.get("content"))
                .and_then(Value::as_str)
            {
                out.push_str(c);
            }
            if v.get("done").and_then(Value::as_bool) == Some(true) {
                saw_done = true;
            }
        }
        (out, saw_done)
    }

    #[tokio::test]
    async fn cluster_openai_sse_and_ollama_ndjson_exact_lossless_streaming() {
        use oflo_core::cluster::netcode::{
            engram_prefetch::OsEngramPrefetcher,
            state::SamplerConfig,
            transport::{
                DraftBackend, LocalNgramDraftBackend, SimRttDraftBackend, SimRttProfile,
                SimRttVerifyBackend, SimTargetModel, VerifyBackend,
            },
            NetcodeCoordinatorConfig,
        };

        let model = SimTargetModel::new(128, 0xC105_7E41);
        let verify: Arc<dyn VerifyBackend> = Arc::new(SimRttVerifyBackend::new(
            model.clone(),
            SimRttProfile::zero_latency(),
        ));
        let helper: Arc<dyn DraftBackend> = Arc::new(SimRttDraftBackend::new(
            "helper-1",
            model.clone(),
            SimRttProfile::zero_latency(),
            0.85,
        ));
        let ngram: Arc<dyn DraftBackend> = Arc::new(LocalNgramDraftBackend::new(128, "sim-tok-v1"));
        let engram = Arc::new(OsEngramPrefetcher::metadata_only(16 * 1024, 4096));

        let coord_cfg = NetcodeCoordinatorConfig {
            cluster_epoch: 7,
            initial_k: 4,
            max_k: 8,
            predicted_tps: 38.0,
            ..NetcodeCoordinatorConfig::default()
        };
        let bridge = ClusterRouterBridge::with_backends(
            Arc::clone(&verify),
            vec![helper],
            ngram,
            engram,
            crate::cluster_proxy::default_token_decoder(),
            None,
            coord_cfg,
            2,
        );

        let tmp = env::temp_dir().join(format!("jstack-cluster-stream-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let state = test_state_with_cluster(11436, tmp.clone(), bridge);
        let app = build_router_app(Arc::clone(&state));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                app.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await;
        });

        let client = build_upstream_client();
        let greedy = SamplerConfig::greedy();

        // 1. OpenAI /v1/chat/completions SSE stream + exact lossless check + ResponseCache HIT
        let chat_prompt = "user: explain speculative rollback";
        let chat_prompt_toks = verify.tokenize(chat_prompt).await.unwrap();
        let (ref_chat_toks, _) = model.generate_reference_greedy(&chat_prompt_toks, 24, &greedy);
        let ref_chat_text = decode_tokens(&ref_chat_toks);

        let chat_payload = json!({
            "model": "qwen4-35b-a3b:iq4xs",
            "messages": [{ "role": "user", "content": "explain speculative rollback" }],
            "temperature": 0.0,
            "max_tokens": 24,
            "stream": true
        });
        let resp1 = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .header("x-oflo-task-tier", "complex")
            .json(&chat_payload)
            .send()
            .await
            .unwrap();
        assert_eq!(resp1.status(), reqwest::StatusCode::OK);
        assert_eq!(
            resp1.headers().get("x-aide-cache").and_then(|v| v.to_str().ok()),
            Some("MISS")
        );
        assert_eq!(
            resp1.headers().get("x-oflo-task-tier").and_then(|v| v.to_str().ok()),
            Some("complex")
        );
        let ct1 = resp1
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(ct1.contains("text/event-stream"), "unexpected content-type: {ct1}");
        let raw_sse = resp1.text().await.unwrap();
        let (chat_out, saw_role, saw_done) = parse_openai_chat_sse(&raw_sse);
        assert!(saw_role, "first SSE chunk must carry assistant role");
        assert!(saw_done, "OpenAI SSE stream must terminate with data: [DONE]");
        assert_eq!(
            chat_out, ref_chat_text,
            "OpenAI chat SSE tokens must be 100% lossless bit-identical to target reference"
        );

        // Repeat exact deterministic request -> ResponseCache HIT preserves lossless bytes
        let resp1_cached = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&chat_payload)
            .send()
            .await
            .unwrap();
        assert_eq!(resp1_cached.status(), reqwest::StatusCode::OK);
        assert_eq!(
            resp1_cached
                .headers()
                .get("x-aide-cache")
                .and_then(|v| v.to_str().ok()),
            Some("HIT")
        );
        assert_eq!(resp1_cached.text().await.unwrap(), raw_sse);

        // 2. OpenAI /v1/completions SSE stream + exact lossless check
        let comp_prompt = "fn verify_lossless() {";
        let comp_prompt_toks = verify.tokenize(comp_prompt).await.unwrap();
        let (ref_comp_toks, _) = model.generate_reference_greedy(&comp_prompt_toks, 18, &greedy);
        let ref_comp_text = decode_tokens(&ref_comp_toks);

        let resp2 = client
            .post(format!("http://{addr}/v1/completions"))
            .json(&json!({
                "model": "qwen4-35b-a3b:iq4xs",
                "prompt": comp_prompt,
                "temperature": 0.0,
                "max_tokens": 18,
                "stream": true
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp2.status(), reqwest::StatusCode::OK);
        let (comp_out, comp_done) = parse_openai_completions_sse(&resp2.text().await.unwrap());
        assert!(comp_done);
        assert_eq!(comp_out, ref_comp_text);

        // 3. Ollama /api/chat NDJSON stream + exact lossless check
        let ochat_prompt = "user: stream ollama chat cleanly";
        let ochat_toks = verify.tokenize(ochat_prompt).await.unwrap();
        let (ref_ochat_toks, _) = model.generate_reference_greedy(&ochat_toks, 20, &greedy);
        let ref_ochat_text = decode_tokens(&ref_ochat_toks);

        let resp3 = client
            .post(format!("http://{addr}/api/chat"))
            .json(&json!({
                "model": "qwen4-35b-a3b:iq4xs",
                "messages": [{ "role": "user", "content": "stream ollama chat cleanly" }],
                "stream": true,
                "options": { "temperature": 0.0, "num_predict": 20 }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp3.status(), reqwest::StatusCode::OK);
        let ct3 = resp3
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(ct3.contains("application/x-ndjson"), "unexpected content-type: {ct3}");
        let (ochat_out, ochat_done) = parse_ollama_ndjson(&resp3.text().await.unwrap(), false);
        assert!(ochat_done);
        assert_eq!(ochat_out, ref_ochat_text);

        // 4. Ollama /api/generate NDJSON stream + exact lossless check
        let ogen_prompt = "user: stream ollama generate cleanly";
        let ogen_toks = verify.tokenize(ogen_prompt).await.unwrap();
        let (ref_ogen_toks, _) = model.generate_reference_greedy(&ogen_toks, 16, &greedy);
        let ref_ogen_text = decode_tokens(&ref_ogen_toks);

        let resp4 = client
            .post(format!("http://{addr}/api/generate"))
            .json(&json!({
                "model": "qwen4-35b-a3b:iq4xs",
                "prompt": "stream ollama generate cleanly",
                "stream": true,
                "options": { "temperature": 0.0, "num_predict": 16 }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp4.status(), reqwest::StatusCode::OK);
        let (ogen_out, ogen_done) = parse_ollama_ndjson(&resp4.text().await.unwrap(), true);
        assert!(ogen_done);
        assert_eq!(ogen_out, ref_ogen_text);

        // 5. All SlotScheduler slots released cleanly after streams finish
        let (_, _, slots) = state.scheduler.snapshot();
        assert!(
            slots.iter().all(|s| !s.busy),
            "every SlotGuard must be released upon stream completion"
        );

        srv.abort();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn cluster_mid_stream_helper_kill_during_active_openai_sse_returns_200_lossless() {
        use oflo_core::cluster::netcode::{
            engram_prefetch::NoopEngramPrefetcher,
            state::SamplerConfig,
            transport::{
                DraftBackend, LocalNgramDraftBackend, SimRttDraftBackend, SimRttProfile,
                SimRttVerifyBackend, SimTargetModel, VerifyBackend,
            },
            NetcodeCoordinatorConfig,
        };

        let model = SimTargetModel::new(128, 0x57AE_4001);
        let verify_profile = SimRttProfile {
            rtt_ms: 0.0,
            jitter_ms: 0.0,
            compute_base_ms: 8.0,
            compute_per_tok_ms: 0.5,
        };
        let helper_profile = SimRttProfile {
            rtt_ms: 14.0,
            jitter_ms: 0.0,
            compute_base_ms: 4.0,
            compute_per_tok_ms: 0.2,
        };
        let verify: Arc<dyn VerifyBackend> =
            Arc::new(SimRttVerifyBackend::new(model.clone(), verify_profile));
        let h1 = Arc::new(SimRttDraftBackend::new(
            "wifi-helper-1",
            model.clone(),
            helper_profile,
            0.85,
        ));
        let h2 = Arc::new(SimRttDraftBackend::new(
            "wifi-helper-2",
            model.clone(),
            helper_profile,
            0.80,
        ));
        let kill1 = h1.kill_switch();
        let kill2 = h2.kill_switch();
        let helpers: Vec<Arc<dyn DraftBackend>> = vec![h1, h2];
        let ngram: Arc<dyn DraftBackend> = Arc::new(LocalNgramDraftBackend::new(128, "sim-tok-v1"));

        let coord_cfg = NetcodeCoordinatorConfig {
            cluster_epoch: 3,
            initial_k: 4,
            max_k: 8,
            ..NetcodeCoordinatorConfig::default()
        };
        let bridge = ClusterRouterBridge::with_backends(
            Arc::clone(&verify),
            helpers,
            ngram,
            Arc::new(NoopEngramPrefetcher),
            crate::cluster_proxy::default_token_decoder(),
            None,
            coord_cfg,
            2,
        );

        let tmp = env::temp_dir().join(format!("jstack-cluster-kill-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let state = test_state_with_cluster(11436, tmp.clone(), bridge);
        let app = build_router_app(Arc::clone(&state));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                app.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await;
        });

        let greedy = SamplerConfig::greedy();
        let prompt_toks = verify
            .tokenize("user: survive mid-stream wifi helper death")
            .await
            .unwrap();
        let (ref_toks, _) = model.generate_reference_greedy(&prompt_toks, 32, &greedy);
        let ref_text = decode_tokens(&ref_toks);

        let client = build_upstream_client();
        let resp = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .header("x-aide-no-cache", "1")
            .json(&json!({
                "model": "qwen4-35b-a3b:iq4xs",
                "messages": [{ "role": "user", "content": "survive mid-stream wifi helper death" }],
                "temperature": 0.0,
                "max_tokens": 32,
                "stream": true
            }))
            .send()
            .await
            .unwrap();

        assert_eq!(resp.status(), reqwest::StatusCode::OK);

        let mut byte_stream = resp.bytes_stream();
        let mut raw_sse = String::new();
        let mut killed_mid_stream = false;

        while let Some(chunk_res) = byte_stream.next().await {
            let chunk = chunk_res.expect("SSE stream must never error when helpers die mid-stream");
            raw_sse.push_str(&String::from_utf8_lossy(&chunk));
            if !killed_mid_stream && raw_sse.contains("data:") {
                // Kill BOTH remote Elastic Helpers while the OpenAI SSE stream is live!
                kill1.store(true, Ordering::SeqCst);
                kill2.store(true, Ordering::SeqCst);
                killed_mid_stream = true;
            }
        }
        assert!(killed_mid_stream, "must have received live SSE data and killed helpers mid-stream");

        let (streamed_text, saw_role, saw_done) = parse_openai_chat_sse(&raw_sse);
        assert!(saw_role);
        assert!(saw_done);
        assert_eq!(
            streamed_text, ref_text,
            "mid-stream Elastic Helper kill must preserve 100% exact lossless tokens"
        );

        let status_json: Value = client
            .get(format!("http://{addr}/router/status"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(status_json["clusterActive"], true);
        assert_eq!(status_json["cluster"]["activeHelperNodes"], 0);
        let degraded = status_json["cluster"]["degradedReason"]
            .as_str()
            .unwrap_or("");
        assert!(
            degraded.contains("N-gram"),
            "expected local N-gram degradedReason after all helpers killed, got: {degraded}"
        );

        srv.abort();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn cluster_backbone_drop_fail_open_fallback_local_and_structured_503() {
        use oflo_core::cluster::netcode::{
            engram_prefetch::NoopEngramPrefetcher,
            transport::{DraftBackend, LocalNgramDraftBackend, VerifyBackend},
            NetcodeCoordinatorConfig,
        };

        // 1. Healthy local fallback upstream (simulating single-host llama-server :11436,
        // supporting both non-stream JSON and OpenAI SSE streaming on /v1/chat/completions)
        let fallback_app = Router::new()
            .route("/health", get(|| async { axum::Json(json!({ "status": "ok" })) }))
            .route(
                "/v1/chat/completions",
                post(|axum::Json(req_body): axum::Json<Value>| async move {
                    if req_body.get("stream").and_then(Value::as_bool) == Some(true) {
                        let sse = concat!(
                            "data: {\"id\":\"chatcmpl-fb\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"fallback \"},\"finish_reason\":null}]}\n\n",
                            "data: {\"id\":\"chatcmpl-fb\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"stream ok\"},\"finish_reason\":null}]}\n\n",
                            "data: {\"id\":\"chatcmpl-fb\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2}}\n\n",
                            "data: [DONE]\n\n"
                        );
                        Response::builder()
                            .status(StatusCode::OK)
                            .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                            .body(Body::from(sse))
                            .unwrap()
                    } else {
                        axum::Json(json!({
                            "id": "chatcmpl-fallback-local",
                            "object": "chat.completion",
                            "choices": [{
                                "index": 0,
                                "message": { "role": "assistant", "content": "fallback-local-ok" },
                                "finish_reason": "stop"
                            }],
                            "usage": { "prompt_tokens": 4, "completion_tokens": 3 }
                        }))
                        .into_response()
                    }
                }),
            )
            .route(
                "/v1/completions",
                post(|| async {
                    axum::Json(json!({
                        "id": "cmpl-fallback-local",
                        "object": "text_completion",
                        "choices": [{
                            "index": 0,
                            "text": "fallback-completions-ok",
                            "finish_reason": "stop"
                        }]
                    }))
                }),
            );
        let fb_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let fb_addr = fb_listener.local_addr().unwrap();
        let fb_srv = tokio::spawn(async move {
            let _ = axum::serve(fb_listener, fallback_app).await;
        });

        let tmp = env::temp_dir().join(format!("jstack-cluster-failopen-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        // Case A: Backbone drops before token 0 WITH healthy fallback -> transparent HTTP 200 + X-Oflo-Cluster-Failover: fallback-local
        let failing_verify: Arc<dyn VerifyBackend> =
            Arc::new(FailingBackboneVerifyBackend { fail_on_tokenize: false });
        let ngram: Arc<dyn DraftBackend> = Arc::new(LocalNgramDraftBackend::new(128, "sim-tok-v1"));
        let bridge_with_fb = ClusterRouterBridge::with_backends(
            failing_verify,
            vec![],
            ngram,
            Arc::new(NoopEngramPrefetcher),
            crate::cluster_proxy::default_token_decoder(),
            Some(format!("http://{fb_addr}")),
            NetcodeCoordinatorConfig::default(),
            2,
        );
        let state_a = test_state_with_cluster(fb_addr.port(), tmp.clone(), bridge_with_fb);
        let listener_a = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr_a = listener_a.local_addr().unwrap();
        let srv_a = tokio::spawn(async move {
            let _ = axum::serve(
                listener_a,
                build_router_app(state_a).into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await;
        });

        let client = build_upstream_client();
        let resp_chat = client
            .post(format!("http://{addr_a}/v1/chat/completions"))
            .json(&json!({
                "model": "qwen4-35b-a3b:iq4xs",
                "messages": [{ "role": "user", "content": "hello fallback" }],
                "stream": false
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp_chat.status(), reqwest::StatusCode::OK);
        assert_eq!(
            resp_chat
                .headers()
                .get("x-oflo-cluster-failover")
                .and_then(|v| v.to_str().ok()),
            Some("fallback-local")
        );
        let fb_json: Value = resp_chat.json().await.unwrap();
        assert_eq!(fb_json["choices"][0]["message"]["content"], "fallback-local-ok");

        let resp_comp = client
            .post(format!("http://{addr_a}/v1/completions"))
            .json(&json!({
                "model": "qwen4-35b-a3b:iq4xs",
                "prompt": "hello fallback completions",
                "stream": false
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp_comp.status(), reqwest::StatusCode::OK);
        assert_eq!(
            resp_comp
                .headers()
                .get("x-oflo-cluster-failover")
                .and_then(|v| v.to_str().ok()),
            Some("fallback-local")
        );
        let fb_comp_json: Value = resp_comp.json().await.unwrap();
        assert_eq!(fb_comp_json["choices"][0]["text"], "fallback-completions-ok");

        // Ollama /api/chat (non-stream) fail-open MUST translate OpenAI response -> native Ollama JSON!
        let resp_ochat_sync = client
            .post(format!("http://{addr_a}/api/chat"))
            .header("x-aide-no-cache", "1")
            .json(&json!({
                "model": "qwen4-35b-a3b:iq4xs",
                "messages": [{ "role": "user", "content": "ollama chat fallback sync" }],
                "stream": false
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp_ochat_sync.status(), reqwest::StatusCode::OK);
        assert_eq!(
            resp_ochat_sync
                .headers()
                .get("x-oflo-cluster-failover")
                .and_then(|v| v.to_str().ok()),
            Some("fallback-local")
        );
        let ochat_sync_json: Value = resp_ochat_sync.json().await.unwrap();
        assert!(ochat_sync_json.get("choices").is_none(), "must NOT leak raw OpenAI choices to Ollama client");
        assert_eq!(ochat_sync_json["message"]["role"], "assistant");
        assert_eq!(ochat_sync_json["message"]["content"], "fallback-local-ok");
        assert_eq!(ochat_sync_json["done"], true);

        // Ollama /api/chat (streaming) fail-open MUST translate OpenAI SSE -> native Ollama NDJSON!
        let resp_ochat_stream = client
            .post(format!("http://{addr_a}/api/chat"))
            .header("x-aide-no-cache", "1")
            .json(&json!({
                "model": "qwen4-35b-a3b:iq4xs",
                "messages": [{ "role": "user", "content": "ollama chat fallback stream" }],
                "stream": true
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp_ochat_stream.status(), reqwest::StatusCode::OK);
        assert_eq!(
            resp_ochat_stream
                .headers()
                .get("x-oflo-cluster-failover")
                .and_then(|v| v.to_str().ok()),
            Some("fallback-local")
        );
        let ochat_ct = resp_ochat_stream
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(
            ochat_ct.contains("application/x-ndjson"),
            "streaming Ollama fail-open must emit NDJSON, got: {ochat_ct}"
        );
        let (ochat_stream_txt, ochat_stream_done) =
            parse_ollama_ndjson(&resp_ochat_stream.text().await.unwrap(), false);
        assert!(ochat_stream_done);
        assert_eq!(ochat_stream_txt, "fallback stream ok");

        // Ollama /api/generate (non-stream) fail-open MUST return Ollama `response` + `done: true`!
        let resp_ogen_sync = client
            .post(format!("http://{addr_a}/api/generate"))
            .header("x-aide-no-cache", "1")
            .json(&json!({
                "model": "qwen4-35b-a3b:iq4xs",
                "prompt": "ollama generate fallback sync",
                "stream": false
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp_ogen_sync.status(), reqwest::StatusCode::OK);
        assert_eq!(
            resp_ogen_sync
                .headers()
                .get("x-oflo-cluster-failover")
                .and_then(|v| v.to_str().ok()),
            Some("fallback-local")
        );
        let ogen_sync_json: Value = resp_ogen_sync.json().await.unwrap();
        assert!(ogen_sync_json.get("choices").is_none());
        assert_eq!(ogen_sync_json["response"], "fallback-local-ok");
        assert_eq!(ogen_sync_json["done"], true);

        // Case B: Backbone drops before token 0 with NO fallback -> structured 503 + X-Oflo-Cluster-Failover: backbone-lost
        let failing_verify_b: Arc<dyn VerifyBackend> =
            Arc::new(FailingBackboneVerifyBackend { fail_on_tokenize: false });
        let ngram_b: Arc<dyn DraftBackend> = Arc::new(LocalNgramDraftBackend::new(128, "sim-tok-v1"));
        let bridge_no_fb = ClusterRouterBridge::with_backends(
            failing_verify_b,
            vec![],
            ngram_b,
            Arc::new(NoopEngramPrefetcher),
            crate::cluster_proxy::default_token_decoder(),
            None,
            NetcodeCoordinatorConfig::default(),
            2,
        );
        let state_b = test_state_with_cluster(fb_addr.port(), tmp.clone(), bridge_no_fb);
        let listener_b = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr_b = listener_b.local_addr().unwrap();
        let srv_b = tokio::spawn(async move {
            let _ = axum::serve(
                listener_b,
                build_router_app(state_b).into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await;
        });

        let resp_503 = client
            .post(format!("http://{addr_b}/v1/chat/completions"))
            .json(&json!({
                "model": "qwen4-35b-a3b:iq4xs",
                "messages": [{ "role": "user", "content": "backbone gone" }],
                "stream": false
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp_503.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            resp_503
                .headers()
                .get("x-oflo-cluster-failover")
                .and_then(|v| v.to_str().ok()),
            Some("backbone-lost")
        );
        let err_json: Value = resp_503.json().await.unwrap();
        assert_eq!(err_json["error"]["code"], "cluster_backbone_degraded");
        assert_eq!(err_json["error"]["retryable"], true);
        assert!(!err_json["error"]["message"].as_str().unwrap_or("").is_empty());

        // Also check Backbone tokenize failure with unreachable fallback port -> structured 503 backbone-lost
        let dead_probe = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let dead_port = dead_probe.local_addr().unwrap().port();
        drop(dead_probe);
        let failing_verify_c: Arc<dyn VerifyBackend> =
            Arc::new(FailingBackboneVerifyBackend { fail_on_tokenize: true });
        let ngram_c: Arc<dyn DraftBackend> = Arc::new(LocalNgramDraftBackend::new(128, "sim-tok-v1"));
        let bridge_dead_fb = ClusterRouterBridge::with_backends(
            failing_verify_c,
            vec![],
            ngram_c,
            Arc::new(NoopEngramPrefetcher),
            crate::cluster_proxy::default_token_decoder(),
            Some(format!("http://127.0.0.1:{dead_port}")),
            NetcodeCoordinatorConfig::default(),
            2,
        );
        let state_c = test_state_with_cluster(dead_port, tmp.clone(), bridge_dead_fb);
        let resp_dead = handle_openai_chat(
            State(state_c),
            HeaderMap::new(),
            Bytes::from(
                json!({
                    "model": "qwen4-35b-a3b:iq4xs",
                    "messages": [{ "role": "user", "content": "dead fallback" }],
                    "stream": false
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(resp_dead.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            resp_dead
                .headers()
                .get("x-oflo-cluster-failover")
                .and_then(|v| v.to_str().ok()),
            Some("backbone-lost")
        );

        srv_a.abort();
        srv_b.abort();
        fb_srv.abort();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn cluster_telemetry_status_health_loopback_admin_and_training_lock_503() {
        use oflo_core::cluster::netcode::{
            engram_prefetch::OsEngramPrefetcher,
            transport::{
                DraftBackend, LocalNgramDraftBackend, SimRttDraftBackend, SimRttProfile,
                SimRttVerifyBackend, SimTargetModel, VerifyBackend,
            },
            NetcodeCoordinatorConfig,
        };

        let model = SimTargetModel::new(128, 0x7E1E_9901);
        let verify: Arc<dyn VerifyBackend> = Arc::new(SimRttVerifyBackend::new(
            model.clone(),
            SimRttProfile::zero_latency(),
        ));
        let helper: Arc<dyn DraftBackend> = Arc::new(SimRttDraftBackend::new(
            "helper-telemetry",
            model,
            SimRttProfile::zero_latency(),
            0.85,
        ));
        let ngram: Arc<dyn DraftBackend> = Arc::new(LocalNgramDraftBackend::new(128, "sim-tok-v1"));
        let engram = Arc::new(OsEngramPrefetcher::metadata_only(16 * 1024, 4096));

        let coord_cfg = NetcodeCoordinatorConfig {
            cluster_epoch: 11,
            initial_k: 4,
            max_k: 8,
            predicted_tps: 42.5,
            ..NetcodeCoordinatorConfig::default()
        };
        let bridge = ClusterRouterBridge::with_backends(
            verify,
            vec![helper],
            ngram,
            engram,
            crate::cluster_proxy::default_token_decoder(),
            None,
            coord_cfg,
            2,
        );

        let tmp = env::temp_dir().join(format!("jstack-cluster-tel-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let training_dir = tmp.join("training");
        fs::create_dir_all(training_dir.join("state")).unwrap();

        let store = OfloConfigStore::new(&tmp, None);
        let oflo_cfg = OfloConfig {
            role: OfloRole::Cluster,
            training_dir: training_dir.to_string_lossy().to_string(),
            ..OfloConfig::default()
        };
        store.save(oflo_cfg, false).unwrap();

        let state = test_state_with_cluster(11436, tmp.clone(), bridge);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let state_for_srv = Arc::clone(&state);
        let srv = tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                build_router_app(state_for_srv)
                    .into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await;
        });

        let client = build_upstream_client();

        // 1. Run one live non-stream cluster request to populate NetcodeTelemetry
        let gen_resp = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&json!({
                "model": "qwen4-35b-a3b:iq4xs",
                "messages": [{ "role": "user", "content": "populate telemetry metrics" }],
                "temperature": 0.0,
                "max_tokens": 16,
                "stream": false
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(gen_resp.status(), reqwest::StatusCode::OK);

        // 2. Verify ALL 11 required NetcodeTelemetry keys on BOTH /router/status and /router/health
        for path in ["/router/status", "/router/health"] {
            let resp = client
                .get(format!("http://{addr}{path}"))
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), reqwest::StatusCode::OK, "{path} should be 200 OK");
            let v: Value = resp.json().await.unwrap();
            assert_eq!(v["clusterActive"], true);
            assert_eq!(v["role"], "cluster");
            let c = &v["cluster"];
            assert_eq!(c["clusterActive"], true);
            assert_eq!(c["verifyMode"], "sim-verifyd");
            assert!(c["liveTokPerSec"].as_f64().unwrap_or(0.0) > 0.0);
            assert!((c["predictedTokPerSec"].as_f64().unwrap_or(0.0) - 42.5).abs() < 1e-6);
            assert!(c["acceptanceRate"].is_number());
            assert!(c["prespecHitRate"].is_number());
            assert!(c["dynamicK"].is_number());
            assert!(c["rollbacksTotal"].is_number());
            assert!(c["helperFailoversTotal"].is_number());
            assert!(c["engramPrefetchHits"].as_u64().unwrap_or(0) > 0);
            assert!(c.as_object().unwrap().contains_key("degradedReason"));
        }

        // 3. Active LoRA training lock takes mutual-exclusion precedence -> HTTP 503 training_active
        let run_lock_path = training_dir.join("state").join("run-lock.json");
        fs::write(&run_lock_path, json!({ "pid": std::process::id() }).to_string()).unwrap();

        let locked_chat = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .header("x-aide-no-cache", "1")
            .json(&json!({
                "model": "qwen4-35b-a3b:iq4xs",
                "messages": [{ "role": "user", "content": "blocked by training" }],
                "stream": false
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(locked_chat.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
        let locked_json: Value = locked_chat.json().await.unwrap();
        assert_eq!(locked_json["error"]["code"], "training_active");

        let locked_health = client
            .get(format!("http://{addr}/router/health"))
            .send()
            .await
            .unwrap();
        assert_eq!(locked_health.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
        let _ = fs::remove_file(&run_lock_path);

        // 4. POST /router/cluster/config rejects non-loopback peers (403) and accepts loopback (200)
        let mut non_loopback_req = Request::builder()
            .method(Method::POST)
            .uri("/router/cluster/config")
            .body(Body::from(json!({ "active": false }).to_string()))
            .unwrap();
        non_loopback_req
            .extensions_mut()
            .insert(ConnectInfo("192.168.1.77:51234".parse::<SocketAddr>().unwrap()));
        let forbidden = handle_router_cluster_config(State(Arc::clone(&state)), non_loopback_req).await;
        assert_eq!(forbidden.status(), StatusCode::FORBIDDEN);

        // Loopback deactivate -> clusterActive flips false cleanly
        let disable_resp = client
            .post(format!("http://{addr}/router/cluster/config"))
            .json(&json!({ "active": false }))
            .send()
            .await
            .unwrap();
        assert_eq!(disable_resp.status(), reqwest::StatusCode::OK);
        let disable_json: Value = disable_resp.json().await.unwrap();
        assert_eq!(disable_json["clusterActive"], false);
        assert_eq!(disable_json["cluster"]["verifyMode"], "inactive");

        // Loopback re-enable via config (with stockLlamaPort fallback)
        let enable_resp = client
            .post(format!("http://{addr}/router/cluster/config"))
            .json(&json!({
                "active": true,
                "clusterEpoch": 12,
                "stockLlamaPort": 11436,
                "predictedTps": 29.0,
                "activeBackboneNodes": 2
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(enable_resp.status(), reqwest::StatusCode::OK);
        let enable_json: Value = enable_resp.json().await.unwrap();
        assert_eq!(enable_json["clusterActive"], true);
        assert_eq!(enable_json["cluster"]["verifyMode"], "stock-llama-fallback");

        // Verify EngineConfig parses optional `cluster` section cleanly
        let parsed_cfg: EngineConfig = serde_json::from_value(json!({
            "modelTag": "qwen4-35b-a3b:iq4xs",
            "cluster": {
                "active": true,
                "clusterEpoch": 5,
                "verifydUrl": "http://127.0.0.1:11441",
                "fallbackUpstreamUrl": "http://127.0.0.1:11436",
                "predictedTps": 31.5
            }
        }))
        .expect("EngineConfig must deserialize optional cluster section");
        assert!(parsed_cfg.cluster.as_ref().is_some_and(|c| c.active));

        srv.abort();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn cluster_live_http_detokenize_and_stop_sequences_parsed_and_enforced() {
        use oflo_core::cluster::netcode::{
            engram_prefetch::NoopEngramPrefetcher,
            state::SamplerConfig,
            transport::{
                BoxFuture, DraftBackend, LocalNgramDraftBackend, NetcodeError, PrefillOutput,
                SimRttProfile, SimRttVerifyBackend, SimTargetModel, SpecVerifyRequest,
                TokenizerFingerprint, VerifyBackend,
            },
            NetcodeCoordinatorConfig,
        };

        // 1. Unit check: OpenAI `stop` (string / array) + Ollama `options.stop` parsing & dedup
        assert_eq!(
            crate::cluster_proxy::extract_stop_strings(&json!({ "stop": "\n\n" })),
            vec!["\n\n".to_string()]
        );
        assert_eq!(
            crate::cluster_proxy::extract_stop_strings(&json!({
                "stop": ["</s>", "\nUser:"],
                "options": { "stop": ["\nUser:", "###"] }
            })),
            vec!["</s>".to_string(), "\nUser:".to_string(), "###".to_string()]
        );

        // 2. Mock local llama-server exposing POST /detokenize (`{"tokens":[...]}` -> `{"content":"..."}`)
        let detok_calls = Arc::new(AtomicU64::new(0));
        let detok_calls_srv = Arc::clone(&detok_calls);
        let detok_app = Router::new().route(
            "/detokenize",
            post(move |axum::Json(payload): axum::Json<Value>| {
                let calls = Arc::clone(&detok_calls_srv);
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    let toks: Vec<u64> = payload
                        .get("tokens")
                        .and_then(Value::as_array)
                        .map(|a| a.iter().filter_map(Value::as_u64).collect())
                        .unwrap_or_default();
                    let decoded: String = toks.iter().map(|t| format!("[tok:{t}]")).collect();
                    axum::Json(json!({ "content": decoded }))
                }
            }),
        );
        let detok_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let detok_addr = detok_listener.local_addr().unwrap();
        let detok_srv = tokio::spawn(async move {
            let _ = axum::serve(detok_listener, detok_app).await;
        });

        // 3. Wrap SimRttVerifyBackend so `tokenize("<EARLY_STOP>")` resolves to the exact 4th
        // generated token of our deterministic reference sequence!
        let model = SimTargetModel::new(128, 0xDE70_0001);
        let inner_verify = Arc::new(SimRttVerifyBackend::new(
            model.clone(),
            SimRttProfile::zero_latency(),
        ));
        let prompt_toks = inner_verify
            .tokenize("user: test live detokenize and stop")
            .await
            .unwrap();
        let (full_ref_toks, _) =
            model.generate_reference_greedy(&prompt_toks, 20, &SamplerConfig::greedy());
        let early_stop_tok = full_ref_toks[3]; // 4th generated token -> sequence should stop at len 4!

        struct StopAwareVerify {
            inner: Arc<SimRttVerifyBackend>,
            stop_tok: u32,
        }

        impl VerifyBackend for StopAwareVerify {
            fn backend_name(&self) -> &'static str {
                "sim-verifyd-stop"
            }
            fn prefill<'a>(
                &'a self,
                session_id: &'a str,
                prompt_tokens: &'a [u32],
                sampler_cfg: &'a SamplerConfig,
            ) -> BoxFuture<'a, Result<PrefillOutput, NetcodeError>> {
                self.inner.prefill(session_id, prompt_tokens, sampler_cfg)
            }
            fn spec_verify<'a>(
                &'a self,
                req: SpecVerifyRequest,
            ) -> BoxFuture<'a, Result<oflo_core::cluster::netcode::state::VerifyVerdict, NetcodeError>>
            {
                self.inner.spec_verify(req)
            }
            fn kv_rollback<'a>(
                &'a self,
                session_id: &'a str,
                new_kv_len: usize,
            ) -> BoxFuture<'a, Result<(), NetcodeError>> {
                self.inner.kv_rollback(session_id, new_kv_len)
            }
            fn tokenize<'a>(&'a self, text: &'a str) -> BoxFuture<'a, Result<Vec<u32>, NetcodeError>> {
                let stop_tok = self.stop_tok;
                Box::pin(async move {
                    if text == "<EARLY_STOP>" {
                        Ok(vec![stop_tok])
                    } else {
                        self.inner.tokenize(text).await
                    }
                })
            }
            fn tokenizer_fingerprint<'a>(
                &'a self,
            ) -> BoxFuture<'a, Result<TokenizerFingerprint, NetcodeError>> {
                self.inner.tokenizer_fingerprint()
            }
        }

        let verify: Arc<dyn VerifyBackend> = Arc::new(StopAwareVerify {
            inner: inner_verify,
            stop_tok: early_stop_tok,
        });
        let ngram: Arc<dyn DraftBackend> = Arc::new(LocalNgramDraftBackend::new(128, "sim-tok-v1"));
        let bridge = ClusterRouterBridge::with_backends(
            verify,
            vec![],
            ngram,
            Arc::new(NoopEngramPrefetcher),
            crate::cluster_proxy::default_token_decoder(),
            Some(format!("http://{detok_addr}")),
            NetcodeCoordinatorConfig::default(),
            1,
        );

        let tmp = env::temp_dir().join(format!("jstack-cluster-detok-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let state = test_state_with_cluster(detok_addr.port(), tmp.clone(), bridge);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                build_router_app(state).into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await;
        });

        let client = build_upstream_client();
        let expected_stopped_text: String = full_ref_toks[..4]
            .iter()
            .map(|t| format!("[tok:{t}]"))
            .collect();

        // A. OpenAI /v1/chat/completions streaming with `"stop": "<EARLY_STOP>"`
        let resp_sse = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .header("x-aide-no-cache", "1")
            .json(&json!({
                "model": "qwen4-35b-a3b:iq4xs",
                "messages": [{ "role": "user", "content": "test live detokenize and stop" }],
                "temperature": 0.0,
                "max_tokens": 20,
                "stop": "<EARLY_STOP>",
                "stream": true
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp_sse.status(), reqwest::StatusCode::OK);
        let raw_sse = resp_sse.text().await.unwrap();
        let (sse_text, _, sse_done) = parse_openai_chat_sse(&raw_sse);
        assert!(sse_done);
        assert_eq!(
            sse_text, expected_stopped_text,
            "streaming OpenAI must use live HTTP /detokenize and stop cleanly at `<EARLY_STOP>`"
        );
        assert!(
            raw_sse.contains("\"finish_reason\":\"stop\""),
            "stop sequence hit must emit finish_reason=stop"
        );
        assert!(
            !sse_text.contains(" t"),
            "must NOT emit literal fallback ` t{{tok}}` when /detokenize is live"
        );

        // B. Ollama /api/chat non-streaming with `options.stop: ["<EARLY_STOP>"]`
        let resp_ollama = client
            .post(format!("http://{addr}/api/chat"))
            .header("x-aide-no-cache", "1")
            .json(&json!({
                "model": "qwen4-35b-a3b:iq4xs",
                "messages": [{ "role": "user", "content": "test live detokenize and stop" }],
                "stream": false,
                "options": {
                    "temperature": 0.0,
                    "num_predict": 20,
                    "stop": ["<EARLY_STOP>"]
                }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp_ollama.status(), reqwest::StatusCode::OK);
        let ollama_json: Value = resp_ollama.json().await.unwrap();
        assert_eq!(ollama_json["message"]["content"], expected_stopped_text);
        assert_eq!(ollama_json["done"], true);
        assert_eq!(ollama_json["done_reason"], "stop");
        assert!(
            detok_calls.load(Ordering::SeqCst) >= 2,
            "live HTTP /detokenize endpoint must have been called for both streaming and sync requests"
        );

        srv.abort();
        detok_srv.abort();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn multi_node_pool_saturates_two_backends_concurrently_with_auth_and_affinity() {
        use std::sync::atomic::AtomicUsize;

        let primary_inflight = Arc::new(AtomicUsize::new(0));
        let primary_peak = Arc::new(AtomicUsize::new(0));
        let primary_total = Arc::new(AtomicUsize::new(0));
        let primary_auth_seen = Arc::new(Mutex::new(Vec::<Option<String>>::new()));

        let worker_inflight = Arc::new(AtomicUsize::new(0));
        let worker_peak = Arc::new(AtomicUsize::new(0));
        let worker_total = Arc::new(AtomicUsize::new(0));
        let worker_auth_seen = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
        let recorded_slots = Arc::new(Mutex::new(Vec::<(String, i64)>::new()));

        let p_in = Arc::clone(&primary_inflight);
        let p_pk = Arc::clone(&primary_peak);
        let p_tot = Arc::clone(&primary_total);
        let p_auth = Arc::clone(&primary_auth_seen);
        let p_slots = Arc::clone(&recorded_slots);
        let primary_app = Router::new().route(
            "/v1/chat/completions",
            post(move |headers: HeaderMap, axum::Json(payload): axum::Json<Value>| {
                let p_in = Arc::clone(&p_in);
                let p_pk = Arc::clone(&p_pk);
                let p_tot = Arc::clone(&p_tot);
                let p_auth = Arc::clone(&p_auth);
                let p_slots = Arc::clone(&p_slots);
                async move {
                    let cur = p_in.fetch_add(1, Ordering::SeqCst) + 1;
                    p_pk.fetch_max(cur, Ordering::SeqCst);
                    p_tot.fetch_add(1, Ordering::SeqCst);
                    let auth = headers
                        .get(header::AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .map(ToOwned::to_owned);
                    p_auth.lock().unwrap().push(auth);
                    let slot = payload.get("id_slot").and_then(Value::as_i64).unwrap_or(-1);
                    p_slots.lock().unwrap().push(("server-1".to_string(), slot));
                    tokio::time::sleep(Duration::from_millis(140)).await;
                    p_in.fetch_sub(1, Ordering::SeqCst);
                    axum::Json(json!({
                        "id": "chatcmpl-primary",
                        "choices": [{
                            "index": 0,
                            "finish_reason": "stop",
                            "message": { "role": "assistant", "content": format!("primary-slot-{slot}") }
                        }],
                        "timings": { "predicted_per_second": 124.5, "predicted_n": 16 },
                        "usage": { "prompt_tokens": 8, "completion_tokens": 16 }
                    }))
                }
            }),
        );

        let w_in = Arc::clone(&worker_inflight);
        let w_pk = Arc::clone(&worker_peak);
        let w_tot = Arc::clone(&worker_total);
        let w_auth = Arc::clone(&worker_auth_seen);
        let w_slots = Arc::clone(&recorded_slots);
        let worker_app = Router::new().route(
            "/v1/chat/completions",
            post(move |headers: HeaderMap, axum::Json(payload): axum::Json<Value>| {
                let w_in = Arc::clone(&w_in);
                let w_pk = Arc::clone(&w_pk);
                let w_tot = Arc::clone(&w_tot);
                let w_auth = Arc::clone(&w_auth);
                let w_slots = Arc::clone(&w_slots);
                async move {
                    let cur = w_in.fetch_add(1, Ordering::SeqCst) + 1;
                    w_pk.fetch_max(cur, Ordering::SeqCst);
                    w_tot.fetch_add(1, Ordering::SeqCst);
                    let auth = headers
                        .get(header::AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .map(ToOwned::to_owned);
                    w_auth.lock().unwrap().push(auth);
                    let slot = payload.get("id_slot").and_then(Value::as_i64).unwrap_or(-1);
                    w_slots.lock().unwrap().push(("host-1".to_string(), slot));
                    tokio::time::sleep(Duration::from_millis(140)).await;
                    w_in.fetch_sub(1, Ordering::SeqCst);
                    axum::Json(json!({
                        "id": "chatcmpl-worker",
                        "choices": [{
                            "index": 0,
                            "finish_reason": "stop",
                            "message": { "role": "assistant", "content": format!("worker-slot-{slot}") }
                        }],
                        "timings": { "predicted_per_second": 98.25, "predicted_n": 16 },
                        "usage": { "prompt_tokens": 8, "completion_tokens": 16 }
                    }))
                }
            }),
        );

        let p_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_addr = p_listener.local_addr().unwrap();
        let p_srv = tokio::spawn(async move {
            let _ = axum::serve(p_listener, primary_app).await;
        });

        let w_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let w_addr = w_listener.local_addr().unwrap();
        let w_srv = tokio::spawn(async move {
            let _ = axum::serve(w_listener, worker_app).await;
        });

        let tmp = env::temp_dir().join(format!("jstack-router-pool-sat-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let state = test_state(EngineConfig::default(), p_addr.port(), tmp.clone());

        let router_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let router_addr = router_listener.local_addr().unwrap();
        let router_app = build_router_app(Arc::clone(&state));
        let router_srv = tokio::spawn(async move {
            let _ = axum::serve(
                router_listener,
                router_app.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await;
        });

        let client = reqwest::Client::new();
        let cfg_resp = client
            .post(format!("http://{router_addr}/internal/cluster/backends"))
            .json(&json!({
                "clusterEpoch": 14,
                "poolMode": "parallel_slots",
                "rpcReconfiguring": false,
                "primary": {
                    "nodeId": "server-1",
                    "baseUrl": format!("http://{p_addr}"),
                    "maxSlots": 4,
                    "weight": 1.0,
                    "authToken": null,
                    "linkClass": "loopback"
                },
                "workers": [{
                    "nodeId": "host-1",
                    "baseUrl": format!("http://{w_addr}"),
                    "maxSlots": 3,
                    "weight": 0.75,
                    "authToken": "worker-secret-tok",
                    "linkClass": "ethernetDirect"
                }]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(cfg_resp.status(), reqwest::StatusCode::OK);

        // Fire 6 concurrent requests and prove BOTH backends saturate simultaneously.
        let mut handles = Vec::new();
        for i in 0..6usize {
            let c = client.clone();
            let url = format!("http://{router_addr}/v1/chat/completions");
            handles.push(tokio::spawn(async move {
                let resp = c
                    .post(&url)
                    .header("x-aide-no-cache", "1")
                    .json(&json!({
                        "model": "qwen4",
                        "messages": [{ "role": "user", "content": format!("concurrent prompt {i}") }],
                        "stream": false
                    }))
                    .send()
                    .await
                    .unwrap();
                assert_eq!(resp.status(), reqwest::StatusCode::OK);
                let node = resp
                    .headers()
                    .get("x-oflo-backend-node")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                let body: Value = resp.json().await.unwrap();
                (node, body)
            }));
        }

        // Mid-burst snapshot of GET /internal/cluster/pool-stats must show activeSlots > 0 on both.
        tokio::time::sleep(Duration::from_millis(45)).await;
        let mid_stats: Value = client
            .get(format!("http://{router_addr}/internal/cluster/pool-stats"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(mid_stats["clusterEpoch"], 14);
        assert_eq!(mid_stats["poolMode"], "parallel_slots");
        assert_eq!(mid_stats["rpcReconfiguring"], false);
        let mid_backends = mid_stats["backends"].as_array().unwrap();
        assert_eq!(mid_backends.len(), 2);
        assert!(
            mid_backends.iter().all(|b| b["activeSlots"].as_u64().unwrap_or(0) >= 1),
            "both backends must be actively serving concurrent slots mid-burst: {mid_stats}"
        );

        let mut served_nodes = Vec::new();
        for h in handles {
            let (node, _body) = h.await.unwrap();
            served_nodes.push(node);
        }

        assert!(
            primary_total.load(Ordering::SeqCst) >= 2 && worker_total.load(Ordering::SeqCst) >= 2,
            "6 concurrent requests must split across both backends (primary={}, worker={})",
            primary_total.load(Ordering::SeqCst),
            worker_total.load(Ordering::SeqCst)
        );
        assert!(
            primary_peak.load(Ordering::SeqCst) >= 2 && worker_peak.load(Ordering::SeqCst) >= 2,
            "both backends must serve concurrent load simultaneously (primary_peak={}, worker_peak={})",
            primary_peak.load(Ordering::SeqCst),
            worker_peak.load(Ordering::SeqCst)
        );
        assert!(
            worker_auth_seen
                .lock()
                .unwrap()
                .iter()
                .all(|a| a.as_deref() == Some("Bearer worker-secret-tok")),
            "worker requests must attach Authorization: Bearer <authToken>"
        );
        assert!(
            primary_auth_seen.lock().unwrap().iter().all(|a| a.is_none()),
            "primary with null authToken must not receive Authorization header"
        );

        // Verify sticky X-Aide-Prefix-Hash affinity across sequential requests -> exact (backend, id_slot).
        recorded_slots.lock().unwrap().clear();
        for n in 0..2 {
            let r = client
                .post(format!("http://{router_addr}/v1/chat/completions"))
                .header("x-aide-no-cache", "1")
                .header("x-aide-prefix-hash", "sticky-prefix-42")
                .json(&json!({
                    "model": "qwen4",
                    "messages": [{ "role": "user", "content": format!("sticky turn {n}") }],
                    "stream": false
                }))
                .send()
                .await
                .unwrap();
            assert_eq!(r.status(), reqwest::StatusCode::OK);
        }
        let sticky_log = recorded_slots.lock().unwrap().clone();
        assert_eq!(sticky_log.len(), 2);
        assert_eq!(
            sticky_log[0], sticky_log[1],
            "sequential requests with identical X-Aide-Prefix-Hash must hit the same (backend, id_slot)"
        );

        // Post-burst stats must report 0 activeSlots and positive rollingTokPerSec on both backends.
        let post_stats: Value = client
            .get(format!("http://{router_addr}/internal/cluster/pool-stats"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        for b in post_stats["backends"].as_array().unwrap() {
            assert_eq!(b["activeSlots"], 0);
            assert_eq!(b["healthy"], true);
            assert_eq!(b["circuitOpen"], false);
            assert!(
                b["rollingTokPerSec"].as_f64().unwrap_or(0.0) > 0.0,
                "rollingTokPerSec must update after requests: {b}"
            );
        }

        router_srv.abort();
        p_srv.abort();
        w_srv.abort();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn multi_node_pool_mid_burst_remote_kill_has_zero_dropped_requests() {
        use std::sync::atomic::AtomicUsize;

        let primary_hits = Arc::new(AtomicUsize::new(0));
        let p_hits = Arc::clone(&primary_hits);
        let primary_app = Router::new()
            .route(
                "/v1/chat/completions",
                post(move |axum::Json(payload): axum::Json<Value>| {
                    let p_hits = Arc::clone(&p_hits);
                    async move {
                        p_hits.fetch_add(1, Ordering::SeqCst);
                        let is_stream = payload.get("stream").and_then(Value::as_bool).unwrap_or(false);
                        if is_stream {
                            let sse = concat!(
                                "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"primary-stream\"}}]}\n\n",
                                "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"timings\":{\"predicted_per_second\":110.0}}\n\n",
                                "data: [DONE]\n\n"
                            );
                            return Response::builder()
                                .status(StatusCode::OK)
                                .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                                .body(Body::from(sse))
                                .unwrap();
                        }
                        json_response(
                            StatusCode::OK,
                            json!({
                                "id": "chatcmpl-primary-ok",
                                "choices": [{
                                    "index": 0,
                                    "finish_reason": "stop",
                                    "message": { "role": "assistant", "content": "primary-ok" }
                                }],
                                "timings": { "predicted_per_second": 110.0, "predicted_n": 4 },
                                "usage": { "prompt_tokens": 4, "completion_tokens": 4 }
                            }),
                        )
                    }
                }),
            )
            .route(
                "/v1/completions",
                post(|| async {
                    json_response(
                        StatusCode::OK,
                        json!({
                            "id": "cmpl-primary-ok",
                            "choices": [{ "index": 0, "text": "primary-cmpl", "finish_reason": "stop" }],
                            "usage": { "prompt_tokens": 3, "completion_tokens": 3 }
                        }),
                    )
                }),
            );

        let p_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_addr = p_listener.local_addr().unwrap();
        let p_srv = tokio::spawn(async move {
            let _ = axum::serve(p_listener, primary_app).await;
        });

        // Remote worker 1: returns 503 on first call, then gets killed mid-burst -> all must retry to primary.
        let worker_calls = Arc::new(AtomicUsize::new(0));
        let wc = Arc::clone(&worker_calls);
        let worker_app = Router::new()
            .route(
                "/v1/chat/completions",
                post(move || {
                    let wc = Arc::clone(&wc);
                    async move {
                        wc.fetch_add(1, Ordering::SeqCst);
                        tokio::time::sleep(Duration::from_millis(30)).await;
                        json_response(StatusCode::SERVICE_UNAVAILABLE, json!({ "error": "worker_dying" }))
                    }
                }),
            )
            .route(
                "/v1/completions",
                post(|| async {
                    json_response(StatusCode::BAD_GATEWAY, json!({ "error": "worker_502" }))
                }),
            );
        let w_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let w_addr = w_listener.local_addr().unwrap();
        let w_srv = tokio::spawn(async move {
            let _ = axum::serve(w_listener, worker_app).await;
        });

        let tmp = env::temp_dir().join(format!("jstack-router-pool-failover-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let state = test_state(EngineConfig::default(), p_addr.port(), tmp.clone());

        let router_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let router_addr = router_listener.local_addr().unwrap();
        let router_app = build_router_app(Arc::clone(&state));
        let router_srv = tokio::spawn(async move {
            let _ = axum::serve(
                router_listener,
                router_app.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await;
        });

        let client = reqwest::Client::new();
        let upd = client
            .post(format!("http://{router_addr}/internal/cluster/backends"))
            .json(&json!({
                "clusterEpoch": 15,
                "poolMode": "parallel_slots",
                "rpcReconfiguring": false,
                "primary": {
                    "nodeId": "server-1",
                    "baseUrl": format!("http://{p_addr}"),
                    "maxSlots": 4,
                    "weight": 1.0,
                    "authToken": null,
                    "linkClass": "loopback"
                },
                "workers": [{
                    "nodeId": "host-1",
                    "baseUrl": format!("http://{w_addr}"),
                    "maxSlots": 4,
                    "weight": 2.0,
                    "authToken": "tok-1",
                    "linkClass": "ethernetDirect"
                }]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(upd.status(), reqwest::StatusCode::OK);

        // Fire 8 concurrent requests across OpenAI chat (sync + SSE), OpenAI completions, and Ollama chat/generate
        // while hard-killing the remote worker mid-burst.
        let mut handles = Vec::new();
        for i in 0..8usize {
            let c = client.clone();
            let base = format!("http://{router_addr}");
            handles.push(tokio::spawn(async move {
                if i == 2 {
                    tokio::time::sleep(Duration::from_millis(15)).await;
                }
                let resp = match i % 4 {
                    0 => {
                        c.post(format!("{base}/v1/chat/completions"))
                            .header("x-aide-no-cache", "1")
                            .json(&json!({
                                "model": "qwen4",
                                "messages": [{ "role": "user", "content": format!("burst chat {i}") }],
                                "stream": false
                            }))
                            .send()
                            .await
                            .unwrap()
                    }
                    1 => {
                        c.post(format!("{base}/v1/chat/completions"))
                            .header("x-aide-no-cache", "1")
                            .json(&json!({
                                "model": "qwen4",
                                "messages": [{ "role": "user", "content": format!("burst sse {i}") }],
                                "stream": true
                            }))
                            .send()
                            .await
                            .unwrap()
                    }
                    2 => {
                        c.post(format!("{base}/v1/completions"))
                            .header("x-aide-no-cache", "1")
                            .json(&json!({
                                "model": "qwen4",
                                "prompt": format!("burst cmpl {i}"),
                                "stream": false
                            }))
                            .send()
                            .await
                            .unwrap()
                    }
                    _ => {
                        c.post(format!("{base}/api/chat"))
                            .header("x-aide-no-cache", "1")
                            .json(&json!({
                                "model": "qwen4",
                                "messages": [{ "role": "user", "content": format!("burst ollama {i}") }],
                                "stream": false
                            }))
                            .send()
                            .await
                            .unwrap()
                    }
                };
                let status = resp.status();
                let text = resp.text().await.unwrap();
                (i, status, text)
            }));
        }

        // Kill remote worker mid-burst!
        tokio::time::sleep(Duration::from_millis(10)).await;
        w_srv.abort();

        for h in handles {
            let (i, status, text) = h.await.unwrap();
            assert_eq!(
                status,
                reqwest::StatusCode::OK,
                "request {i} failed during mid-burst worker kill (must be 0 dropped requests): {text}"
            );
            assert!(!text.is_empty(), "request {i} returned empty body");
        }

        // Worker must now be degraded / circuitOpen in GET /internal/cluster/pool-stats.
        let stats: Value = client
            .get(format!("http://{router_addr}/internal/cluster/pool-stats"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let worker_stat = stats["backends"]
            .as_array()
            .unwrap()
            .iter()
            .find(|b| b["nodeId"] == "host-1")
            .unwrap();
        assert_eq!(worker_stat["healthy"], false, "dead worker must be marked unhealthy");
        assert_eq!(worker_stat["circuitOpen"], true, "dead worker circuit must be open");
        assert!(
            worker_stat["errorCount"].as_u64().unwrap_or(0) >= 1,
            "dead worker must record errorCount >= 1"
        );

        // Part B: Post-first-token hard disconnect emits clean structured SSE error + [DONE]
        // and immediately degrades worker so the very next request routes cleanly to primary.
        let drop_worker_app = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                let (tx, mut rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(4);
                tokio::spawn(async move {
                    let _ = tx
                        .send(Ok(Bytes::from(
                            "data: {\"id\":\"s1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"first-tok\"}}]}\n\n",
                        )))
                        .await;
                    tokio::time::sleep(Duration::from_millis(60)).await;
                    let _ = tx
                        .send(Err(std::io::Error::other("simulated ethernet unplug")))
                        .await;
                });
                let s = futures_util::stream::poll_fn(move |cx| rx.poll_recv(cx));
                Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                    .body(Body::from_stream(s))
                    .unwrap()
            }),
        );
        let dw_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let dw_addr = dw_listener.local_addr().unwrap();
        let dw_srv = tokio::spawn(async move {
            let _ = axum::serve(dw_listener, drop_worker_app).await;
        });

        // New epoch with high-weight worker so the streaming request lands on it first.
        let upd2 = client
            .post(format!("http://{router_addr}/internal/cluster/backends"))
            .json(&json!({
                "clusterEpoch": 16,
                "poolMode": "parallel_slots",
                "rpcReconfiguring": false,
                "primary": {
                    "nodeId": "server-1",
                    "baseUrl": format!("http://{p_addr}"),
                    "maxSlots": 4,
                    "weight": 1.0,
                    "authToken": null,
                    "linkClass": "loopback"
                },
                "workers": [{
                    "nodeId": "host-drop",
                    "baseUrl": format!("http://{dw_addr}"),
                    "maxSlots": 4,
                    "weight": 5.0,
                    "authToken": "tok-drop",
                    "linkClass": "ethernetDirect"
                }]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(upd2.status(), reqwest::StatusCode::OK);

        let sse_resp = client
            .post(format!("http://{router_addr}/v1/chat/completions"))
            .header("x-aide-no-cache", "1")
            .json(&json!({
                "model": "qwen4",
                "messages": [{ "role": "user", "content": "trigger post-first-token drop" }],
                "stream": true
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(sse_resp.status(), reqwest::StatusCode::OK);
        let sse_body = sse_resp.text().await.unwrap();
        assert!(
            sse_body.contains("first-tok"),
            "must deliver first token before disconnect: {sse_body}"
        );
        assert!(
            sse_body.contains("backend_disconnected"),
            "must emit clean structured SSE error chunk on post-first-token disconnect: {sse_body}"
        );
        assert!(
            sse_body.contains("data: [DONE]"),
            "must terminate SSE stream cleanly with data: [DONE]: {sse_body}"
        );

        let stats_after_drop: Value = client
            .get(format!("http://{router_addr}/internal/cluster/pool-stats"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let drop_stat = stats_after_drop["backends"]
            .as_array()
            .unwrap()
            .iter()
            .find(|b| b["nodeId"] == "host-drop")
            .unwrap();
        assert_eq!(drop_stat["healthy"], false);
        assert_eq!(drop_stat["circuitOpen"], true);

        // Very next request must route straight to primary and succeed 200 OK.
        let next_resp = client
            .post(format!("http://{router_addr}/v1/chat/completions"))
            .header("x-aide-no-cache", "1")
            .json(&json!({
                "model": "qwen4",
                "messages": [{ "role": "user", "content": "after drop route to primary" }],
                "stream": false
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(next_resp.status(), reqwest::StatusCode::OK);
        assert_eq!(
            next_resp
                .headers()
                .get("x-oflo-backend-node")
                .and_then(|v| v.to_str().ok()),
            Some("server-1")
        );

        assert!(primary_hits.load(Ordering::SeqCst) >= 6);
        router_srv.abort();
        p_srv.abort();
        dw_srv.abort();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn multi_node_pool_rpc_reconfiguring_hold_queue_releases_on_clear() {
        use std::sync::atomic::AtomicUsize;

        let primary_hits = Arc::new(AtomicUsize::new(0));
        let p_hits = Arc::clone(&primary_hits);
        let primary_app = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let p_hits = Arc::clone(&p_hits);
                async move {
                    p_hits.fetch_add(1, Ordering::SeqCst);
                    json_response(
                        StatusCode::OK,
                        json!({
                            "id": "chatcmpl-after-reconfig",
                            "choices": [{
                                "index": 0,
                                "finish_reason": "stop",
                                "message": { "role": "assistant", "content": "resumed-ok" }
                            }],
                            "usage": { "prompt_tokens": 5, "completion_tokens": 4 }
                        }),
                    )
                }
            }),
        );

        let p_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let p_addr = p_listener.local_addr().unwrap();
        let p_srv = tokio::spawn(async move {
            let _ = axum::serve(p_listener, primary_app).await;
        });

        let tmp = env::temp_dir().join(format!("jstack-router-pool-hold-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let state = test_state(EngineConfig::default(), p_addr.port(), tmp.clone());

        let router_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let router_addr = router_listener.local_addr().unwrap();
        let router_app = build_router_app(Arc::clone(&state));
        let router_srv = tokio::spawn(async move {
            let _ = axum::serve(
                router_listener,
                router_app.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await;
        });

        let client = reqwest::Client::new();
        // Enter rpcReconfiguring = true.
        let enter_resp = client
            .post(format!("http://{router_addr}/internal/cluster/backends"))
            .json(&json!({
                "clusterEpoch": 20,
                "poolMode": "wired_rpc",
                "rpcReconfiguring": true,
                "primary": {
                    "nodeId": "server-1",
                    "baseUrl": format!("http://{p_addr}"),
                    "maxSlots": 4,
                    "weight": 1.0,
                    "authToken": null,
                    "linkClass": "loopback"
                },
                "workers": []
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(enter_resp.status(), reqwest::StatusCode::OK);

        let t0 = Instant::now();
        // Fire 4 concurrent requests across /v1/chat/completions and /api/chat while rpcReconfiguring=true.
        let mut handles = Vec::new();
        for i in 0..4usize {
            let c = client.clone();
            let base = format!("http://{router_addr}");
            handles.push(tokio::spawn(async move {
                let resp = if i % 2 == 0 {
                    c.post(format!("{base}/v1/chat/completions"))
                        .header("x-aide-no-cache", "1")
                        .json(&json!({
                            "model": "qwen4",
                            "messages": [{ "role": "user", "content": format!("held openai {i}") }],
                            "stream": false
                        }))
                        .send()
                        .await
                        .unwrap()
                } else {
                    c.post(format!("{base}/api/chat"))
                        .header("x-aide-no-cache", "1")
                        .json(&json!({
                            "model": "qwen4",
                            "messages": [{ "role": "user", "content": format!("held ollama {i}") }],
                            "stream": false
                        }))
                        .send()
                        .await
                        .unwrap()
                };
                (resp.status(), resp.text().await.unwrap())
            }));
        }

        // Hold for 2 seconds; confirm none reached primary prematurely.
        tokio::time::sleep(Duration::from_secs(2)).await;
        assert_eq!(
            primary_hits.load(Ordering::SeqCst),
            0,
            "incoming requests must be held while rpcReconfiguring == true"
        );

        // Flip rpcReconfiguring = false -> must release all waiting requests immediately.
        let clear_resp = client
            .post(format!("http://{router_addr}/internal/cluster/backends"))
            .json(&json!({
                "clusterEpoch": 20,
                "poolMode": "wired_rpc",
                "rpcReconfiguring": false,
                "primary": {
                    "nodeId": "server-1",
                    "baseUrl": format!("http://{p_addr}"),
                    "maxSlots": 4,
                    "weight": 1.0,
                    "authToken": null,
                    "linkClass": "loopback"
                },
                "workers": []
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(clear_resp.status(), reqwest::StatusCode::OK);

        for h in handles {
            let (status, body) = h.await.unwrap();
            assert_eq!(status, reqwest::StatusCode::OK, "held request failed: {body}");
            assert!(body.contains("resumed-ok"));
        }

        let elapsed = t0.elapsed();
        assert!(
            elapsed >= Duration::from_millis(1900),
            "requests must have been held for ~2s, elapsed={elapsed:?}"
        );
        assert!(
            elapsed < Duration::from_secs(6),
            "requests must release immediately on clear, elapsed={elapsed:?}"
        );
        assert_eq!(primary_hits.load(Ordering::SeqCst), 4);

        router_srv.abort();
        p_srv.abort();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn internal_cluster_backends_and_pool_stats_reject_non_loopback_with_403() {
        let tmp = env::temp_dir().join(format!("jstack-router-pool-loopback-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let state = test_state(EngineConfig::default(), 11436, tmp.clone());

        let valid_payload = json!({
            "clusterEpoch": 14,
            "poolMode": "parallel_slots",
            "rpcReconfiguring": false,
            "primary": {
                "nodeId": "server-1",
                "baseUrl": "http://127.0.0.1:11436",
                "maxSlots": 4,
                "weight": 1.0,
                "authToken": null,
                "linkClass": "loopback"
            },
            "workers": [{
                "nodeId": "host-1",
                "baseUrl": "http://192.168.137.2:11442",
                "maxSlots": 3,
                "weight": 0.75,
                "authToken": "tok",
                "linkClass": "ethernetDirect"
            }]
        });

        // Non-loopback POST /internal/cluster/backends -> 403 Forbidden
        let mut non_lb_post = Request::builder()
            .method(Method::POST)
            .uri("/internal/cluster/backends")
            .body(Body::from(valid_payload.to_string()))
            .unwrap();
        non_lb_post
            .extensions_mut()
            .insert(ConnectInfo("192.168.137.2:54321".parse::<SocketAddr>().unwrap()));
        let post_403 = handle_internal_cluster_backends(State(Arc::clone(&state)), non_lb_post).await;
        assert_eq!(post_403.status(), StatusCode::FORBIDDEN);

        // Non-loopback GET /internal/cluster/pool-stats -> 403 Forbidden
        let mut non_lb_get = Request::builder()
            .method(Method::GET)
            .uri("/internal/cluster/pool-stats")
            .body(Body::empty())
            .unwrap();
        non_lb_get
            .extensions_mut()
            .insert(ConnectInfo("10.0.0.5:43210".parse::<SocketAddr>().unwrap()));
        let get_403 = handle_internal_cluster_pool_stats(State(Arc::clone(&state)), non_lb_get).await;
        assert_eq!(get_403.status(), StatusCode::FORBIDDEN);

        // Loopback POST + GET -> 200 OK with exact canonical JSON contract
        let mut lb_post = Request::builder()
            .method(Method::POST)
            .uri("/internal/cluster/backends")
            .body(Body::from(valid_payload.to_string()))
            .unwrap();
        lb_post
            .extensions_mut()
            .insert(ConnectInfo("127.0.0.1:50001".parse::<SocketAddr>().unwrap()));
        let post_ok = handle_internal_cluster_backends(State(Arc::clone(&state)), lb_post).await;
        assert_eq!(post_ok.status(), StatusCode::OK);

        let mut lb_get = Request::builder()
            .method(Method::GET)
            .uri("/internal/cluster/pool-stats")
            .body(Body::empty())
            .unwrap();
        lb_get
            .extensions_mut()
            .insert(ConnectInfo("127.0.0.1:50002".parse::<SocketAddr>().unwrap()));
        let get_ok = handle_internal_cluster_pool_stats(State(Arc::clone(&state)), lb_get).await;
        assert_eq!(get_ok.status(), StatusCode::OK);

        let stats_json: Value = serde_json::from_slice(
            &axum::body::to_bytes(get_ok.into_body(), 64 * 1024).await.unwrap(),
        )
        .unwrap();
        assert_eq!(stats_json["clusterEpoch"], 14);
        assert_eq!(stats_json["poolMode"], "parallel_slots");
        assert_eq!(stats_json["rpcReconfiguring"], false);
        let backends = stats_json["backends"].as_array().unwrap();
        assert_eq!(backends.len(), 2);
        assert_eq!(backends[0]["nodeId"], "server-1");
        assert_eq!(backends[0]["baseUrl"], "http://127.0.0.1:11436");
        assert_eq!(backends[0]["isPrimary"], true);
        assert_eq!(backends[0]["maxSlots"], 4);
        assert_eq!(backends[0]["activeSlots"], 0);
        assert_eq!(backends[0]["queuedRequests"], 0);
        assert_eq!(backends[0]["weight"], 1.0);
        assert_eq!(backends[0]["poolMode"], "parallel_slots");
        assert!(backends[0]["rollingTokPerSec"].is_number());
        assert_eq!(backends[0]["errorCount"], 0);
        assert_eq!(backends[0]["healthy"], true);
        assert_eq!(backends[0]["circuitOpen"], false);
        assert_eq!(backends[0]["linkClass"], "loopback");

        assert_eq!(backends[1]["nodeId"], "host-1");
        assert_eq!(backends[1]["baseUrl"], "http://192.168.137.2:11442");
        assert_eq!(backends[1]["isPrimary"], false);
        assert_eq!(backends[1]["maxSlots"], 3);
        assert_eq!(backends[1]["weight"], 0.75);
        assert_eq!(backends[1]["poolMode"], "parallel_slots");
        assert_eq!(backends[1]["healthy"], true);
        assert_eq!(backends[1]["linkClass"], "ethernetDirect");

        // Dual-stack Windows IPv4-mapped IPv6 loopback (::ffff:127.0.0.1) is allowed,
        // while IPv4-mapped non-loopback (::ffff:192.168.137.2) is rejected with 403.
        let mut mapped_lb_get = Request::builder()
            .method(Method::GET)
            .uri("/internal/cluster/pool-stats")
            .body(Body::empty())
            .unwrap();
        mapped_lb_get
            .extensions_mut()
            .insert(ConnectInfo("[::ffff:127.0.0.1]:50003".parse::<SocketAddr>().unwrap()));
        let mapped_ok = handle_internal_cluster_pool_stats(State(Arc::clone(&state)), mapped_lb_get).await;
        assert_eq!(mapped_ok.status(), StatusCode::OK);

        let mut mapped_lan_get = Request::builder()
            .method(Method::GET)
            .uri("/internal/cluster/pool-stats")
            .body(Body::empty())
            .unwrap();
        mapped_lan_get
            .extensions_mut()
            .insert(ConnectInfo("[::ffff:192.168.137.2]:50004".parse::<SocketAddr>().unwrap()));
        let mapped_403 = handle_internal_cluster_pool_stats(State(Arc::clone(&state)), mapped_lan_get).await;
        assert_eq!(mapped_403.status(), StatusCode::FORBIDDEN);

        let _ = fs::remove_dir_all(&tmp);
    }
}
