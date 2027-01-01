//! In-process `oflo-netcode` cluster routing bridge for `jstack-router` (`:11434`).
//!
//! - Zero-overhead atomic fast-path bypass when cluster mode is inactive.
//! - Hardened zero-downtime `flip_speculative_mode_live` Elastic Helper attach/detach with
//!   atomic pre-validation, monotonic `cluster_epoch` fencing, stop-token cache reuse, and
//!   preserved cumulative telemetry while in-flight requests drain cleanly.
//! - Wait-free lock-free atomic telemetry reads (`AtomicNetcodeTelemetry`) feeding status,
//!   health, and dual Prometheus / `StrataCalibrationStore` pipelines.
//! - Zero-DOM `BytesMut` slab streaming (`StreamFrameEncoder`) with immediate Poll #1
//!   first-token SSE/NDJSON flush across `/v1/chat/completions`, `/v1/completions`,
//!   `/api/chat`, and `/api/generate`.
//! - Pre-first-token Backbone drop fails open transparently to a healthy fallback upstream
//!   (`X-Oflo-Cluster-Failover: fallback-local`, HTTP 200) or returns structured HTTP 503
//!   `cluster_backbone_degraded` (`X-Oflo-Cluster-Failover: backbone-lost`).

use crate::wire_frame::{
    encode_non_stream_bytes, extract_message_content, extract_prompt_field, StreamFrameEncoder,
    StreamWireKind,
};
use axum::{
    body::Body,
    http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode},
    response::Response,
};
use bytes::Bytes;
use oflo_core::cluster::models::{LinkClass, NetcodeTelemetry, SessionPhase};
use oflo_core::cluster::netcode::{
    engram_prefetch::{EngramPrefetchHook, NoopEngramPrefetcher, OsEngramPrefetcher},
    state::SamplerConfig,
    transport::{
        BoxFuture, DraftBackend, HttpDraftHelperBackend, HttpVerifydBackend,
        LocalNgramDraftBackend, NetcodeError, PrefillOutput, SpecVerifyRequest,
        StockLlamaFallbackBackend, TokenizerFingerprint, VerifyBackend,
    },
    NetcodeCoordinator, NetcodeCoordinatorConfig,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering},
    Arc, Mutex, RwLock,
};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, oneshot};

pub const HEADER_CLUSTER_FAILOVER: &str = "x-oflo-cluster-failover";

const BACKEND_TAG_EMPTY: u8 = 0;
const BACKEND_TAG_IN_PROCESS: u8 = 1;
const BACKEND_TAG_VERIFYD: u8 = 2;
const BACKEND_TAG_STOCK_LLAMA: u8 = 3;
const BACKEND_TAG_SIM_VERIFYD: u8 = 4;
const BACKEND_TAG_CUSTOM: u8 = 255;

/// Strictly validates a loopback-only HTTP base URL using `reqwest::Url::parse`.
/// Enforces `scheme == "http"`, empty credentials (`username`/`password`), no path/query/fragment
/// smuggling, and a strictly loopback host (`127.0.0.0/8`, `[::1]`, `[::ffff:127.0.0.1]`, or `"localhost"`).
pub(crate) fn validate_loopback_http_url(raw: &str, label: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    let url = reqwest::Url::parse(trimmed)
        .map_err(|e| format!("{label} URL '{trimmed}' is invalid: {e}"))?;
    if url.scheme() != "http" {
        return Err(format!(
            "{label} URL must use http:// scheme (got '{}')",
            url.scheme()
        ));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(format!("{label} URL must not contain credentials"));
    }
    if url.query().is_some()
        || url.fragment().is_some()
        || (url.path() != "/" && !url.path().is_empty())
    {
        return Err(format!(
            "{label} URL must be a bare origin without path, query, or fragment"
        ));
    }
    let host = url
        .host_str()
        .ok_or_else(|| format!("{label} URL missing host"))?;
    let unbracketed = host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host);
    let is_allowed = match unbracketed.parse::<IpAddr>() {
        Ok(ip) => oflo_core::lan_policy::is_loopback(ip),
        Err(_) => unbracketed.eq_ignore_ascii_case("localhost"),
    };
    if !is_allowed {
        return Err(format!("{label} URL must be loopback: '{trimmed}'"));
    }
    Ok(url.as_str().trim_end_matches('/').to_string())
}

/// Strictly validates a fallback upstream HTTP base URL using `reqwest::Url::parse`.
/// Enforces `scheme == "http"`, empty credentials (`username`/`password`), bare origin, and a host
/// permitted by `oflo_core::lan_policy::is_trusted_lan_or_loopback` (loopback, `[::1]`, `"localhost"`,
/// or RFC1918 private LAN; strictly rejecting Tailscale `100.64.0.0/10`, cloud metadata `169.254/16`,
/// and all public IPs/domains).
pub(crate) fn validate_fallback_upstream_url(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    let url = reqwest::Url::parse(trimmed)
        .map_err(|e| format!("fallbackUpstreamUrl '{trimmed}' is invalid: {e}"))?;
    if url.scheme() != "http" {
        return Err(format!(
            "fallbackUpstreamUrl must use http:// scheme (got '{}')",
            url.scheme()
        ));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err("fallbackUpstreamUrl must not contain credentials".to_string());
    }
    if url.query().is_some()
        || url.fragment().is_some()
        || (url.path() != "/" && !url.path().is_empty())
    {
        return Err(
            "fallbackUpstreamUrl must be a bare origin without path, query, or fragment"
                .to_string(),
        );
    }
    let host = url
        .host_str()
        .ok_or_else(|| "fallbackUpstreamUrl missing host".to_string())?;
    let unbracketed = host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host);
    let is_allowed = match unbracketed.parse::<IpAddr>() {
        Ok(ip) => oflo_core::lan_policy::is_trusted_lan_or_loopback(ip),
        Err(_) => unbracketed.eq_ignore_ascii_case("localhost"),
    };
    if !is_allowed {
        return Err(format!(
            "fallbackUpstreamUrl host '{host}' is outside trusted loopback/RFC1918 LAN allowlist"
        ));
    }
    Ok(url.as_str().trim_end_matches('/').to_string())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClusterHelperEndpoint {
    pub helper_id: String,
    pub ip: String,
    #[serde(default = "default_helper_port")]
    pub port: u16,
    #[serde(default)]
    pub link_class: LinkClass,
    #[serde(default)]
    pub api_key: String,
}

fn default_helper_port() -> u16 {
    11440
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ClusterRuntimeConfig {
    #[serde(default)]
    pub active: bool,
    #[serde(default)]
    pub cluster_epoch: u64,
    #[serde(default)]
    pub use_in_process_verify_backend: bool,
    #[serde(default)]
    pub verifyd_url: Option<String>,
    #[serde(default)]
    pub stock_llama_port: Option<u16>,
    #[serde(default)]
    pub fallback_upstream_url: Option<String>,
    #[serde(default)]
    pub cluster_daemon_url: Option<String>,
    #[serde(default)]
    pub helpers: Vec<ClusterHelperEndpoint>,
    #[serde(default)]
    pub initial_k: Option<usize>,
    #[serde(default)]
    pub max_k: Option<usize>,
    #[serde(default)]
    pub manual_k_override: Option<usize>,
    #[serde(default)]
    pub predicted_tps: f64,
    #[serde(default)]
    pub active_backbone_nodes: usize,
    #[serde(default)]
    pub engram_bytes: usize,
    #[serde(default)]
    pub vocab_size: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClusterEndpointKind {
    OpenAiChat,
    OpenAiCompletions,
}

impl ClusterEndpointKind {
    pub fn upstream_path(self) -> &'static str {
        match self {
            ClusterEndpointKind::OpenAiChat => "/v1/chat/completions",
            ClusterEndpointKind::OpenAiCompletions => "/v1/completions",
        }
    }

    pub fn is_openai(self) -> bool {
        matches!(
            self,
            ClusterEndpointKind::OpenAiChat | ClusterEndpointKind::OpenAiCompletions
        )
    }

    #[inline]
    fn wire_kind(self) -> StreamWireKind {
        match self {
            ClusterEndpointKind::OpenAiChat => StreamWireKind::OpenAiChat,
            ClusterEndpointKind::OpenAiCompletions => StreamWireKind::OpenAiCompletions,
        }
    }
}

pub type TokenDecoderFn = Arc<dyn Fn(u32) -> String + Send + Sync>;

// ============================================================================
// Lock-Free Atomic Netcode Telemetry Store (Zero Mutexes on Hot Reads)
// ============================================================================

#[inline]
fn encode_phase(p: SessionPhase) -> u8 {
    match p {
        SessionPhase::Idle => 0,
        SessionPhase::Prefill => 1,
        SessionPhase::Speculating => 2,
        SessionPhase::Verifying => 3,
        SessionPhase::Rollback => 4,
        SessionPhase::DegradedFallback => 5,
        SessionPhase::Complete => 6,
    }
}

#[inline]
fn decode_phase(tag: u8) -> SessionPhase {
    match tag {
        1 => SessionPhase::Prefill,
        2 => SessionPhase::Speculating,
        3 => SessionPhase::Verifying,
        4 => SessionPhase::Rollback,
        5 => SessionPhase::DegradedFallback,
        6 => SessionPhase::Complete,
        _ => SessionPhase::Idle,
    }
}

#[inline]
fn encode_known_backend(name: &str) -> Option<u8> {
    match name {
        "" => Some(BACKEND_TAG_EMPTY),
        "oflo-engine-inprocess-v8" => Some(BACKEND_TAG_IN_PROCESS),
        "oflo-verifyd" => Some(BACKEND_TAG_VERIFYD),
        "stock-llama-fallback" => Some(BACKEND_TAG_STOCK_LLAMA),
        "sim-verifyd" => Some(BACKEND_TAG_SIM_VERIFYD),
        _ => None,
    }
}

#[inline]
fn decode_known_backend(tag: u8) -> Option<&'static str> {
    match tag {
        BACKEND_TAG_EMPTY => Some(""),
        BACKEND_TAG_IN_PROCESS => Some("oflo-engine-inprocess-v8"),
        BACKEND_TAG_VERIFYD => Some("oflo-verifyd"),
        BACKEND_TAG_STOCK_LLAMA => Some("stock-llama-fallback"),
        BACKEND_TAG_SIM_VERIFYD => Some("sim-verifyd"),
        _ => None,
    }
}

/// Wait-free atomic telemetry backing `ClusterRouterBridge::telemetry_snapshot()` and
/// `telemetry_json()`. All numeric counters & known backend names are read with zero locks.
struct AtomicNetcodeTelemetry {
    cluster_epoch: AtomicU64,
    phase: AtomicU8,
    verify_backend_tag: AtomicU8,
    custom_verify_backend: RwLock<Arc<str>>,
    active_backbone_nodes: AtomicUsize,
    active_helper_nodes: AtomicUsize,
    current_k: AtomicUsize,
    ema_acceptance_alpha_bits: AtomicU64,
    ema_verify_ms_bits: AtomicU64,
    helper_timeout_ms: AtomicU64,
    prespec_hits: AtomicU64,
    prespec_misses: AtomicU64,
    prespec_hit_rate_bits: AtomicU64,
    committed_tokens: AtomicU64,
    accepted_draft_tokens: AtomicU64,
    rejected_draft_tokens: AtomicU64,
    rollbacks: AtomicU64,
    helper_timeouts: AtomicU64,
    helper_failovers: AtomicU64,
    engram_prefetches: AtomicU64,
    live_tps_bits: AtomicU64,
    predicted_tps_bits: AtomicU64,
    has_degraded_reason: AtomicBool,
    degraded_reason: RwLock<Option<Arc<str>>>,
    live_flips_total: AtomicU64,
    in_flight_requests: AtomicU64,
    last_ttft_us: AtomicU64,
}

impl Default for AtomicNetcodeTelemetry {
    fn default() -> Self {
        let def = NetcodeTelemetry::default();
        Self {
            cluster_epoch: AtomicU64::new(def.cluster_epoch),
            phase: AtomicU8::new(encode_phase(def.phase)),
            verify_backend_tag: AtomicU8::new(BACKEND_TAG_EMPTY),
            custom_verify_backend: RwLock::new(Arc::from("")),
            active_backbone_nodes: AtomicUsize::new(def.active_backbone_nodes),
            active_helper_nodes: AtomicUsize::new(def.active_helper_nodes),
            current_k: AtomicUsize::new(def.current_k),
            ema_acceptance_alpha_bits: AtomicU64::new(def.ema_acceptance_alpha.to_bits()),
            ema_verify_ms_bits: AtomicU64::new(def.ema_verify_ms.to_bits()),
            helper_timeout_ms: AtomicU64::new(def.helper_timeout_ms),
            prespec_hits: AtomicU64::new(def.prespec_hits),
            prespec_misses: AtomicU64::new(def.prespec_misses),
            prespec_hit_rate_bits: AtomicU64::new(def.prespec_hit_rate.to_bits()),
            committed_tokens: AtomicU64::new(def.committed_tokens),
            accepted_draft_tokens: AtomicU64::new(def.accepted_draft_tokens),
            rejected_draft_tokens: AtomicU64::new(def.rejected_draft_tokens),
            rollbacks: AtomicU64::new(def.rollbacks),
            helper_timeouts: AtomicU64::new(def.helper_timeouts),
            helper_failovers: AtomicU64::new(def.helper_failovers),
            engram_prefetches: AtomicU64::new(def.engram_prefetches),
            live_tps_bits: AtomicU64::new(def.live_tps.to_bits()),
            predicted_tps_bits: AtomicU64::new(def.predicted_tps.to_bits()),
            has_degraded_reason: AtomicBool::new(false),
            degraded_reason: RwLock::new(None),
            live_flips_total: AtomicU64::new(0),
            in_flight_requests: AtomicU64::new(0),
            last_ttft_us: AtomicU64::new(0),
        }
    }
}

impl AtomicNetcodeTelemetry {
    #[inline]
    fn set_verify_backend(&self, name: &str) {
        if let Some(tag) = encode_known_backend(name) {
            self.verify_backend_tag.store(tag, Ordering::Release);
        } else {
            *self
                .custom_verify_backend
                .write()
                .unwrap_or_else(|e| e.into_inner()) = Arc::from(name);
            self.verify_backend_tag
                .store(BACKEND_TAG_CUSTOM, Ordering::Release);
        }
    }

    #[inline]
    fn load_verify_backend(&self) -> String {
        let tag = self.verify_backend_tag.load(Ordering::Acquire);
        if let Some(known) = decode_known_backend(tag) {
            known.to_string()
        } else {
            self.custom_verify_backend
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .to_string()
        }
    }

    #[inline]
    fn set_degraded_reason(&self, reason: Option<String>) {
        match reason {
            None => {
                if self.has_degraded_reason.swap(false, Ordering::AcqRel) {
                    *self
                        .degraded_reason
                        .write()
                        .unwrap_or_else(|e| e.into_inner()) = None;
                }
            }
            Some(msg) => {
                *self
                    .degraded_reason
                    .write()
                    .unwrap_or_else(|e| e.into_inner()) = Some(Arc::from(msg));
                self.has_degraded_reason.store(true, Ordering::Release);
            }
        }
    }

    #[inline]
    fn load_degraded_reason(&self) -> Option<String> {
        if !self.has_degraded_reason.load(Ordering::Acquire) {
            return None;
        }
        self.degraded_reason
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_deref()
            .map(ToOwned::to_owned)
    }

    fn store_full(&self, tel: &NetcodeTelemetry) {
        self.cluster_epoch
            .store(tel.cluster_epoch, Ordering::Relaxed);
        self.phase
            .store(encode_phase(tel.phase), Ordering::Relaxed);
        self.set_verify_backend(&tel.verify_backend);
        self.active_backbone_nodes
            .store(tel.active_backbone_nodes, Ordering::Relaxed);
        self.active_helper_nodes
            .store(tel.active_helper_nodes, Ordering::Relaxed);
        self.current_k.store(tel.current_k, Ordering::Relaxed);
        self.ema_acceptance_alpha_bits
            .store(tel.ema_acceptance_alpha.to_bits(), Ordering::Relaxed);
        self.ema_verify_ms_bits
            .store(tel.ema_verify_ms.to_bits(), Ordering::Relaxed);
        self.helper_timeout_ms
            .store(tel.helper_timeout_ms, Ordering::Relaxed);
        self.prespec_hits.store(tel.prespec_hits, Ordering::Relaxed);
        self.prespec_misses
            .store(tel.prespec_misses, Ordering::Relaxed);
        self.prespec_hit_rate_bits
            .store(tel.prespec_hit_rate.to_bits(), Ordering::Relaxed);
        self.committed_tokens
            .store(tel.committed_tokens, Ordering::Relaxed);
        self.accepted_draft_tokens
            .store(tel.accepted_draft_tokens, Ordering::Relaxed);
        self.rejected_draft_tokens
            .store(tel.rejected_draft_tokens, Ordering::Relaxed);
        self.rollbacks.store(tel.rollbacks, Ordering::Relaxed);
        self.helper_timeouts
            .store(tel.helper_timeouts, Ordering::Relaxed);
        self.helper_failovers
            .store(tel.helper_failovers, Ordering::Relaxed);
        self.engram_prefetches
            .store(tel.engram_prefetches, Ordering::Relaxed);
        self.live_tps_bits
            .store(tel.live_tps.to_bits(), Ordering::Relaxed);
        self.predicted_tps_bits
            .store(tel.predicted_tps.to_bits(), Ordering::Relaxed);
        self.set_degraded_reason(tel.degraded_reason.clone());
    }

    /// Updates only topology/window fields during a zero-downtime live helper attach/detach,
    /// preserving all cumulative token/rollback/failover/prespec counters monotonically!
    #[allow(clippy::too_many_arguments)]
    fn update_topology_preserving_cumulative(
        &self,
        cluster_epoch: u64,
        verify_backend: &str,
        active_backbone_nodes: usize,
        active_helper_nodes: usize,
        current_k: usize,
        predicted_tps: f64,
    ) {
        self.cluster_epoch.store(cluster_epoch, Ordering::Relaxed);
        self.phase
            .store(encode_phase(SessionPhase::Idle), Ordering::Relaxed);
        self.set_verify_backend(verify_backend);
        self.active_backbone_nodes
            .store(active_backbone_nodes, Ordering::Relaxed);
        self.active_helper_nodes
            .store(active_helper_nodes, Ordering::Relaxed);
        self.current_k.store(current_k, Ordering::Relaxed);
        if predicted_tps > 0.0 && predicted_tps.is_finite() {
            self.predicted_tps_bits
                .store(predicted_tps.to_bits(), Ordering::Relaxed);
        }
        self.set_degraded_reason(None);
    }

    fn reset_inactive(&self) {
        self.store_full(&NetcodeTelemetry::default());
    }

    fn record_generation_delta(&self, next: NetcodeTelemetry, active_backbone_nodes: usize) {
        let cum_rollbacks = self.rollbacks.fetch_add(next.rollbacks, Ordering::Relaxed)
            .saturating_add(next.rollbacks);
        let _ = cum_rollbacks;
        self.helper_failovers
            .fetch_add(next.helper_failovers, Ordering::Relaxed);
        self.engram_prefetches
            .fetch_max(next.engram_prefetches, Ordering::Relaxed);
        self.committed_tokens
            .fetch_add(next.committed_tokens, Ordering::Relaxed);
        self.accepted_draft_tokens
            .fetch_add(next.accepted_draft_tokens, Ordering::Relaxed);
        self.rejected_draft_tokens
            .fetch_add(next.rejected_draft_tokens, Ordering::Relaxed);
        let cum_hits = self
            .prespec_hits
            .fetch_add(next.prespec_hits, Ordering::Relaxed)
            .saturating_add(next.prespec_hits);
        let cum_misses = self
            .prespec_misses
            .fetch_add(next.prespec_misses, Ordering::Relaxed)
            .saturating_add(next.prespec_misses);
        let hit_rate = if cum_hits + cum_misses > 0 {
            cum_hits as f64 / (cum_hits + cum_misses) as f64
        } else {
            next.prespec_hit_rate
        };
        self.prespec_hit_rate_bits
            .store(hit_rate.to_bits(), Ordering::Relaxed);
        self.cluster_epoch
            .store(next.cluster_epoch, Ordering::Relaxed);
        self.phase
            .store(encode_phase(next.phase), Ordering::Relaxed);
        self.set_verify_backend(&next.verify_backend);
        self.active_backbone_nodes
            .store(active_backbone_nodes, Ordering::Relaxed);
        self.active_helper_nodes
            .store(next.active_helper_nodes, Ordering::Relaxed);
        self.current_k.store(next.current_k, Ordering::Relaxed);
        self.ema_acceptance_alpha_bits
            .store(next.ema_acceptance_alpha.to_bits(), Ordering::Relaxed);
        self.ema_verify_ms_bits
            .store(next.ema_verify_ms.to_bits(), Ordering::Relaxed);
        self.helper_timeout_ms
            .store(next.helper_timeout_ms, Ordering::Relaxed);
        self.helper_timeouts
            .store(next.helper_timeouts, Ordering::Relaxed);
        self.live_tps_bits
            .store(next.live_tps.to_bits(), Ordering::Relaxed);
        self.predicted_tps_bits
            .store(next.predicted_tps.to_bits(), Ordering::Relaxed);
        self.set_degraded_reason(next.degraded_reason);
    }

    fn snapshot(&self, active: bool) -> NetcodeTelemetry {
        NetcodeTelemetry {
            active,
            cluster_epoch: self.cluster_epoch.load(Ordering::Relaxed),
            phase: decode_phase(self.phase.load(Ordering::Relaxed)),
            verify_backend: self.load_verify_backend(),
            active_backbone_nodes: self.active_backbone_nodes.load(Ordering::Relaxed),
            active_helper_nodes: self.active_helper_nodes.load(Ordering::Relaxed),
            current_k: self.current_k.load(Ordering::Relaxed),
            ema_acceptance_alpha: f64::from_bits(
                self.ema_acceptance_alpha_bits.load(Ordering::Relaxed),
            ),
            ema_verify_ms: f64::from_bits(self.ema_verify_ms_bits.load(Ordering::Relaxed)),
            helper_timeout_ms: self.helper_timeout_ms.load(Ordering::Relaxed),
            prespec_hits: self.prespec_hits.load(Ordering::Relaxed),
            prespec_misses: self.prespec_misses.load(Ordering::Relaxed),
            prespec_hit_rate: f64::from_bits(self.prespec_hit_rate_bits.load(Ordering::Relaxed)),
            committed_tokens: self.committed_tokens.load(Ordering::Relaxed),
            accepted_draft_tokens: self.accepted_draft_tokens.load(Ordering::Relaxed),
            rejected_draft_tokens: self.rejected_draft_tokens.load(Ordering::Relaxed),
            rollbacks: self.rollbacks.load(Ordering::Relaxed),
            helper_timeouts: self.helper_timeouts.load(Ordering::Relaxed),
            helper_failovers: self.helper_failovers.load(Ordering::Relaxed),
            engram_prefetches: self.engram_prefetches.load(Ordering::Relaxed),
            live_tps: f64::from_bits(self.live_tps_bits.load(Ordering::Relaxed)),
            predicted_tps: f64::from_bits(self.predicted_tps_bits.load(Ordering::Relaxed)),
            degraded_reason: self.load_degraded_reason(),
        }
    }
}

struct InFlightGuard(Arc<ClusterRouterBridge>);

impl InFlightGuard {
    #[inline]
    fn enter(bridge: &Arc<ClusterRouterBridge>) -> Self {
        bridge
            .telemetry
            .in_flight_requests
            .fetch_add(1, Ordering::Relaxed);
        Self(Arc::clone(bridge))
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0
            .telemetry
            .in_flight_requests
            .fetch_sub(1, Ordering::Relaxed);
    }
}

struct ActiveClusterRuntime {
    verify_backend: Arc<dyn VerifyBackend>,
    helpers: Vec<Arc<dyn DraftBackend>>,
    fallback_ngram: Arc<dyn DraftBackend>,
    engram_hook: Arc<dyn EngramPrefetchHook>,
    token_decoder: TokenDecoderFn,
    fallback_upstream_url: Option<String>,
    verifyd_base_url: Option<String>,
    detokenize_base_url: Option<String>,
    coordinator_cfg: NetcodeCoordinatorConfig,
    active_backbone_nodes: usize,
    stop_token_cache: Arc<Mutex<HashMap<String, Vec<u32>>>>,
}

/// Validates and constructs all Elastic Helper backends atomically BEFORE mutating live state.
/// Deduplicates by trimmed `helper_id` (latest entry wins), rejecting empty IDs, port `0`,
/// invalid IP strings, and untrusted non-LAN IPs.
fn validate_and_build_helpers(
    endpoints: &[ClusterHelperEndpoint],
) -> Result<Vec<Arc<dyn DraftBackend>>, String> {
    let mut dedup_order: Vec<String> = Vec::with_capacity(endpoints.len());
    let mut by_id: HashMap<String, &ClusterHelperEndpoint> = HashMap::with_capacity(endpoints.len());
    for h in endpoints {
        let id = h.helper_id.trim();
        if id.is_empty() {
            return Err("elastic helper_id cannot be empty".to_string());
        }
        if h.port == 0 {
            return Err(format!("elastic helper '{id}' port must be > 0"));
        }
        let id_owned = id.to_string();
        if !by_id.contains_key(&id_owned) {
            dedup_order.push(id_owned.clone());
        }
        by_id.insert(id_owned, h);
    }

    let mut helpers: Vec<Arc<dyn DraftBackend>> = Vec::with_capacity(dedup_order.len());
    for id in dedup_order {
        let h = by_id[&id];
        let ip: IpAddr = h
            .ip
            .trim()
            .parse()
            .map_err(|e| format!("invalid helper IP '{}' for '{id}': {e}", h.ip))?;
        let link_class = if matches!(h.link_class, LinkClass::Unknown) {
            if ip.is_loopback() {
                LinkClass::Loopback
            } else if oflo_core::lan_policy::is_rfc3927_link_local(ip)
                && ip != IpAddr::V4(std::net::Ipv4Addr::new(169, 254, 169, 254))
                && oflo_core::lan_policy::get_local_cluster_interfaces(
                    oflo_core::ClusterTransportMode::EthernetDirect,
                    None,
                )
                .iter()
                .any(|c| c.is_link_local && c.iface.link_class == LinkClass::WiredEthernet)
            {
                LinkClass::WiredEthernet
            } else {
                LinkClass::Wifi
            }
        } else {
            h.link_class
        };
        let backend = HttpDraftHelperBackend::new(id, ip, h.port, link_class, h.api_key.clone())
            .map_err(|e| e.to_string())?;
        helpers.push(Arc::new(backend));
    }
    Ok(helpers)
}

/// Live in-process cluster routing bridge attached to `jstack-router`'s `AppState`.
pub struct ClusterRouterBridge {
    active: AtomicBool,
    in_process_verify_ready: AtomicBool,
    live_epoch: AtomicU64,
    config_write_lock: Mutex<()>,
    runtime: RwLock<Option<Arc<ActiveClusterRuntime>>>,
    in_process_verify: RwLock<Option<(Arc<dyn VerifyBackend>, TokenDecoderFn)>>,
    telemetry: AtomicNetcodeTelemetry,
    session_seq: AtomicU64,
}

impl ClusterRouterBridge {
    pub fn inactive() -> Arc<Self> {
        Arc::new(Self {
            active: AtomicBool::new(false),
            in_process_verify_ready: AtomicBool::new(false),
            live_epoch: AtomicU64::new(0),
            config_write_lock: Mutex::new(()),
            runtime: RwLock::new(None),
            in_process_verify: RwLock::new(None),
            telemetry: AtomicNetcodeTelemetry::default(),
            session_seq: AtomicU64::new(1),
        })
    }

    /// Registers an embedded `InProcessVerifyBackend` so speculative mode flips happen live
    /// with zero engine kill+reload and zero localhost HTTP hops.
    #[allow(dead_code)]
    pub fn attach_in_process_verify_backend(
        &self,
        backend: Arc<dyn VerifyBackend>,
        token_decoder: TokenDecoderFn,
    ) {
        *self
            .in_process_verify
            .write()
            .unwrap_or_else(|e| e.into_inner()) = Some((backend, token_decoder));
        self.in_process_verify_ready.store(true, Ordering::Release);
    }

    /// Wait-free atomic check indicating whether an in-process `OfloEngine` verify backend is attached.
    #[inline]
    pub fn has_in_process_verify_backend(&self) -> bool {
        self.in_process_verify_ready.load(Ordering::Acquire)
    }

    /// Hardened zero-downtime live speculative mode flip & Elastic Helper attach/detach using the
    /// attached `InProcessVerifyBackend`:
    /// - Enforces monotonic `cluster_epoch` fencing (rejecting stale out-of-order flips; `0` auto-bumps).
    /// - Pre-validates all helper endpoints atomically before mutating live state (failed attach
    ///   leaves the currently running cluster & helpers 100% untouched).
    /// - Preserves cumulative telemetry and `stop_token_cache` across hot helper attach/detach while
    ///   in-flight requests drain cleanly on their held `Arc<ActiveClusterRuntime>`.
    pub fn flip_speculative_mode_live(
        &self,
        active: bool,
        helpers: Vec<ClusterHelperEndpoint>,
        initial_k: Option<usize>,
        max_k: Option<usize>,
        cluster_epoch: u64,
    ) -> Result<(), String> {
        let _write_guard = self
            .config_write_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        let cur_epoch = self.live_epoch.load(Ordering::Acquire);
        if cluster_epoch > 0 && cluster_epoch < cur_epoch {
            return Err(format!(
                "stale cluster_epoch {cluster_epoch} < active epoch {cur_epoch}"
            ));
        }
        let effective_epoch = if cluster_epoch == 0 {
            cur_epoch.saturating_add(1).max(1)
        } else {
            cluster_epoch
        };

        if active && !self.has_in_process_verify_backend() {
            return Err("no InProcessVerifyBackend attached to ClusterRouterBridge".to_string());
        }

        self.apply_runtime_config_locked(
            ClusterRuntimeConfig {
                active,
                cluster_epoch: effective_epoch,
                use_in_process_verify_backend: true,
                helpers,
                initial_k,
                max_k,
                ..ClusterRuntimeConfig::default()
            },
            true,
        )?;
        self.live_epoch.store(effective_epoch, Ordering::Release);
        self.telemetry
            .live_flips_total
            .fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    pub fn from_runtime_config(cfg: &ClusterRuntimeConfig) -> Result<Arc<Self>, String> {
        let bridge = Self::inactive();
        if cfg.active {
            bridge.apply_runtime_config(cfg.clone())?;
        }
        Ok(bridge)
    }

    /// Directly installs custom backends (used for tests and programmatic wiring).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn with_backends(
        verify_backend: Arc<dyn VerifyBackend>,
        helpers: Vec<Arc<dyn DraftBackend>>,
        fallback_ngram: Arc<dyn DraftBackend>,
        engram_hook: Arc<dyn EngramPrefetchHook>,
        token_decoder: TokenDecoderFn,
        fallback_upstream_url: Option<String>,
        coordinator_cfg: NetcodeCoordinatorConfig,
        active_backbone_nodes: usize,
    ) -> Arc<Self> {
        let verify_name = verify_backend.backend_name().to_string();
        let helper_count = helpers.len();
        let init_k = if coordinator_cfg.enable_speculation {
            coordinator_cfg
                .manual_k_override
                .unwrap_or(coordinator_cfg.initial_k)
        } else {
            0
        };
        let init_tel = NetcodeTelemetry {
            active: true,
            cluster_epoch: coordinator_cfg.cluster_epoch,
            phase: SessionPhase::Idle,
            verify_backend: verify_name,
            active_backbone_nodes: active_backbone_nodes.max(1),
            active_helper_nodes: helper_count,
            current_k: init_k,
            predicted_tps: coordinator_cfg.predicted_tps,
            ..NetcodeTelemetry::default()
        };

        let detokenize_base_url = fallback_upstream_url.clone();
        let epoch = coordinator_cfg.cluster_epoch;
        let rt = Arc::new(ActiveClusterRuntime {
            verify_backend,
            helpers,
            fallback_ngram,
            engram_hook,
            token_decoder,
            fallback_upstream_url,
            verifyd_base_url: None,
            detokenize_base_url,
            coordinator_cfg,
            active_backbone_nodes: active_backbone_nodes.max(1),
            stop_token_cache: Arc::new(Mutex::new(HashMap::new())),
        });

        let atomic_tel = AtomicNetcodeTelemetry::default();
        atomic_tel.store_full(&init_tel);

        Arc::new(Self {
            active: AtomicBool::new(true),
            in_process_verify_ready: AtomicBool::new(false),
            live_epoch: AtomicU64::new(epoch),
            config_write_lock: Mutex::new(()),
            runtime: RwLock::new(Some(rt)),
            in_process_verify: RwLock::new(None),
            telemetry: atomic_tel,
            session_seq: AtomicU64::new(1),
        })
    }

    /// Lock-free fast-path check so inactive single-host mode pays zero overhead.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    pub fn apply_runtime_config(&self, cfg: ClusterRuntimeConfig) -> Result<(), String> {
        let _write_guard = self
            .config_write_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let epoch = cfg.cluster_epoch;
        self.apply_runtime_config_locked(cfg, false)?;
        if epoch > 0 {
            self.live_epoch.fetch_max(epoch, Ordering::AcqRel);
        }
        Ok(())
    }

    fn apply_runtime_config_locked(
        &self,
        cfg: ClusterRuntimeConfig,
        preserve_cumulative_on_hot_swap: bool,
    ) -> Result<(), String> {
        if !cfg.active {
            // Flip `active` false FIRST so new requests immediately bypass to zero-hop local mode
            // while any in-flight streams drain cleanly on their cloned `Arc<ActiveClusterRuntime>`.
            self.active.store(false, Ordering::Release);
            *self.runtime.write().unwrap_or_else(|e| e.into_inner()) = None;
            self.telemetry.reset_inactive();
            return Ok(());
        }

        // 1. Validate ALL URLs and helper endpoints BEFORE mutating any live state.
        let resolved_fallback = match cfg.fallback_upstream_url {
            Some(ref s) => {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(validate_fallback_upstream_url(trimmed)?)
                }
            }
            None => cfg.stock_llama_port.map(|p| format!("http://127.0.0.1:{p}")),
        };

        let helpers = validate_and_build_helpers(&cfg.helpers)?;

        let attached_in_process = self
            .in_process_verify
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();

        let (verify_backend, token_decoder_override): (
            Arc<dyn VerifyBackend>,
            Option<TokenDecoderFn>,
        ) = if let Some((in_proc, dec)) = attached_in_process.filter(|_| {
            cfg.use_in_process_verify_backend
                || cfg
                    .verifyd_url
                    .as_deref()
                    .is_none_or(|u| u.trim().is_empty())
        }) {
            (in_proc, Some(dec))
        } else if let Some(ref url) = cfg.verifyd_url {
            let trimmed = url.trim();
            if !trimmed.is_empty() {
                (
                    Arc::new(
                        HttpVerifydBackend::from_loopback_url(trimmed)
                            .map_err(|e| e.to_string())?,
                    ),
                    None,
                )
            } else {
                (
                    Arc::new(
                        StockLlamaFallbackBackend::new(cfg.stock_llama_port.unwrap_or(11436))
                            .map_err(|e| e.to_string())?,
                    ),
                    None,
                )
            }
        } else {
            (
                Arc::new(
                    StockLlamaFallbackBackend::new(cfg.stock_llama_port.unwrap_or(11436))
                        .map_err(|e| e.to_string())?,
                ),
                None,
            )
        };

        let vocab_size = cfg.vocab_size.unwrap_or(32_000).max(64);
        let fallback_ngram: Arc<dyn DraftBackend> =
            Arc::new(LocalNgramDraftBackend::new(vocab_size, "cluster-runtime"));
        let engram_hook: Arc<dyn EngramPrefetchHook> = if cfg.engram_bytes >= 4096 {
            Arc::new(OsEngramPrefetcher::metadata_only(cfg.engram_bytes, 4096))
        } else {
            Arc::new(NoopEngramPrefetcher)
        };

        let max_k = cfg.max_k.unwrap_or(10).clamp(1, 32);
        let initial_k = cfg.initial_k.unwrap_or(5).clamp(1, max_k);
        let manual_k_override = cfg.manual_k_override.map(|k| k.min(max_k));
        let epoch = cfg.cluster_epoch.max(1);

        let coordinator_cfg = NetcodeCoordinatorConfig {
            cluster_epoch: epoch,
            initial_k,
            max_k,
            manual_k_override,
            predicted_tps: cfg.predicted_tps,
            ..NetcodeCoordinatorConfig::default()
        };

        let verify_name = verify_backend.backend_name().to_string();
        let helper_count = helpers.len();
        let backbone_nodes = cfg.active_backbone_nodes.max(1);
        let init_k = coordinator_cfg
            .manual_k_override
            .unwrap_or(coordinator_cfg.initial_k);

        let verifyd_base_url = cfg
            .verifyd_url
            .as_deref()
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty());

        let detokenize_base_url = verifyd_base_url
            .clone()
            .or_else(|| resolved_fallback.clone())
            .or_else(|| cfg.stock_llama_port.map(|p| format!("http://127.0.0.1:{p}")));

        // Reuse the warm stop-token cache when hot-swapping helpers on the same live backend.
        let (was_active, reused_stop_cache) = {
            let cur = self.runtime.read().unwrap_or_else(|e| e.into_inner());
            let prev_cache = cur
                .as_ref()
                .filter(|prev| prev.verify_backend.backend_name() == verify_name)
                .map(|prev| Arc::clone(&prev.stop_token_cache));
            (self.is_active(), prev_cache)
        };

        let rt = Arc::new(ActiveClusterRuntime {
            verify_backend,
            helpers,
            fallback_ngram,
            engram_hook,
            token_decoder: token_decoder_override.unwrap_or_else(default_token_decoder),
            fallback_upstream_url: resolved_fallback,
            verifyd_base_url,
            detokenize_base_url,
            coordinator_cfg,
            active_backbone_nodes: backbone_nodes,
            stop_token_cache: reused_stop_cache
                .unwrap_or_else(|| Arc::new(Mutex::new(HashMap::new()))),
        });

        // 2. Atomic commit: swap runtime pointer, update lock-free telemetry, flip `active` true.
        *self.runtime.write().unwrap_or_else(|e| e.into_inner()) = Some(rt);
        if preserve_cumulative_on_hot_swap && was_active {
            self.telemetry.update_topology_preserving_cumulative(
                epoch,
                &verify_name,
                backbone_nodes,
                helper_count,
                init_k,
                cfg.predicted_tps,
            );
        } else {
            self.telemetry.store_full(&NetcodeTelemetry {
                active: true,
                cluster_epoch: epoch,
                phase: SessionPhase::Idle,
                verify_backend: verify_name,
                active_backbone_nodes: backbone_nodes,
                active_helper_nodes: helper_count,
                current_k: init_k,
                predicted_tps: cfg.predicted_tps,
                ..NetcodeTelemetry::default()
            });
        }
        self.active.store(true, Ordering::Release);
        Ok(())
    }

    /// Best-effort sync of live cluster topology snapshot from `oflo-mcp cluster-daemon` (`:11438`).
    pub async fn sync_from_daemon_url(
        &self,
        client: &reqwest::Client,
        daemon_url: &str,
    ) -> Result<bool, String> {
        let base = validate_loopback_http_url(daemon_url, "cluster-daemon")?;
        let resp = client
            .get(format!("{base}/oflo/cluster/status"))
            .timeout(Duration::from_millis(1200))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        if !resp.status().is_success() {
            return Err(format!("cluster-daemon returned HTTP {}", resp.status()));
        }
        let val: Value = resp.json().await.map_err(|e| e.to_string())?;
        let active = val.get("active").and_then(Value::as_bool).unwrap_or(false);
        if !active {
            if self.is_active() {
                self.apply_runtime_config(ClusterRuntimeConfig::default())?;
            }
            return Ok(false);
        }
        if let Some(tel_val) = val.get("telemetry") {
            if let Ok(parsed) = serde_json::from_value::<NetcodeTelemetry>(tel_val.clone()) {
                self.telemetry.store_full(&parsed);
            }
        }
        Ok(true)
    }

    /// Wait-free lock-free telemetry snapshot (zero mutexes acquired).
    #[inline]
    pub fn telemetry_snapshot(&self) -> NetcodeTelemetry {
        self.telemetry.snapshot(self.is_active())
    }

    /// Emits unified telemetry JSON exposing BOTH the canonical `NetcodeTelemetry` fields AND
    /// the router/WPF status surface keys (`clusterActive`, `verifyMode`, `liveTokPerSec`,
    /// `predictedTokPerSec`, `acceptanceRate`, `prespecHitRate`, `dynamicK`, `rollbacksTotal`,
    /// `helperFailoversTotal`, `engramPrefetchHits`, `degradedReason`, plus lock-free live flip
    /// and TTFT diagnostics).
    pub fn telemetry_json(&self) -> Value {
        let t = self.telemetry_snapshot();
        let verify_mode = if !t.active {
            "inactive".to_string()
        } else if t.verify_backend.is_empty() {
            "oflo-verifyd".to_string()
        } else {
            t.verify_backend.clone()
        };
        let live_flips = self.telemetry.live_flips_total.load(Ordering::Relaxed);
        let in_flight = self.telemetry.in_flight_requests.load(Ordering::Relaxed);
        let last_ttft_us = self.telemetry.last_ttft_us.load(Ordering::Relaxed);
        json!({
            // Required router status/health surface keys
            "clusterActive": t.active,
            "verifyMode": verify_mode,
            "liveTokPerSec": t.live_tps,
            "predictedTokPerSec": t.predicted_tps,
            "acceptanceRate": t.ema_acceptance_alpha,
            "prespecHitRate": t.prespec_hit_rate,
            "dynamicK": t.current_k,
            "rollbacksTotal": t.rollbacks,
            "helperFailoversTotal": t.helper_failovers,
            "engramPrefetchHits": t.engram_prefetches,
            "degradedReason": t.degraded_reason,
            // Lock-free router bridge diagnostics
            "liveFlipsTotal": live_flips,
            "inFlightRequests": in_flight,
            "lastTtftUs": last_ttft_us,
            // Canonical oflo-core NetcodeTelemetry fields (zero key collisions)
            "active": t.active,
            "clusterEpoch": t.cluster_epoch,
            "phase": t.phase,
            "verifyBackend": t.verify_backend,
            "activeBackboneNodes": t.active_backbone_nodes,
            "activeHelperNodes": t.active_helper_nodes,
            "currentK": t.current_k,
            "emaAcceptanceAlpha": t.ema_acceptance_alpha,
            "emaVerifyMs": t.ema_verify_ms,
            "helperTimeoutMs": t.helper_timeout_ms,
            "prespecHits": t.prespec_hits,
            "prespecMisses": t.prespec_misses,
            "committedTokens": t.committed_tokens,
            "acceptedDraftTokens": t.accepted_draft_tokens,
            "rejectedDraftTokens": t.rejected_draft_tokens,
            "rollbacks": t.rollbacks,
            "helperTimeouts": t.helper_timeouts,
            "helperFailovers": t.helper_failovers,
            "engramPrefetches": t.engram_prefetches,
            "liveTps": t.live_tps,
            "predictedTps": t.predicted_tps,
        })
    }

    fn record_telemetry_update(&self, next: NetcodeTelemetry, active_backbone_nodes: usize) {
        self.telemetry
            .record_generation_delta(next, active_backbone_nodes);
    }

    fn record_backbone_degraded(&self, reason: String) {
        self.telemetry
            .phase
            .store(encode_phase(SessionPhase::DegradedFallback), Ordering::Relaxed);
        self.telemetry.set_degraded_reason(Some(reason));
    }

    /// Executes an OpenAI or Ollama inference request through `NetcodeCoordinator` with:
    /// - True progressive token streaming (zero-DOM `BytesMut` slab SSE / NDJSON) with
    ///   immediate Poll #1 first-token flush
    /// - Pre-first-token Backbone failure detection -> transparent 1-fail `fallback-local`
    ///   proxy OR structured 503 `cluster_backbone_degraded` (`backbone-lost`)
    /// - `SlotGuard` & `InFlightGuard` held for exact stream lifetime
    /// - Optional cache callback invoked on clean EOF (zero cache copying when uncached)
    #[allow(clippy::too_many_arguments)]
    pub async fn handle_cluster_inference<G, FC>(
        self: &Arc<Self>,
        kind: ClusterEndpointKind,
        body: &Value,
        raw_request_body: Bytes,
        req_headers: &HeaderMap,
        model_name: String,
        want_stream: bool,
        max_tokens_cap: usize,
        slot_id: usize,
        slot_guard: G,
        http_client: &reqwest::Client,
        on_cache_complete: Option<FC>,
    ) -> Response
    where
        G: Send + 'static,
        FC: FnOnce(String, Bytes) + Send + 'static,
    {
        let rt_opt = self
            .runtime
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let Some(rt) = rt_opt else {
            return backbone_degraded_response(kind, "cluster runtime not initialized");
        };
        let dispatch_start = Instant::now();
        let in_flight_guard = InFlightGuard::enter(self);

        let prompt_text =
            format_prompt_for_request(http_client, rt.verifyd_base_url.as_deref(), body).await;
        let mut sampler_cfg = parse_sampler_config(body);
        let requested_max = extract_max_tokens(body)
            .unwrap_or(rt.coordinator_cfg.max_new_tokens)
            .clamp(1, max_tokens_cap.max(1));

        // 1. Tokenize prompt on Backbone; failure here happens BEFORE first token -> 1-fail fail-open!
        let mut prompt_tokens = match rt.verify_backend.tokenize(&prompt_text).await {
            Ok(toks) => toks,
            Err(err) => {
                let msg = format!("backbone tokenize failed: {err}");
                self.record_backbone_degraded(msg.clone());
                drop(in_flight_guard);
                return self
                    .fail_open_before_first_token(
                        kind,
                        rt.fallback_upstream_url.as_deref(),
                        body,
                        raw_request_body,
                        req_headers,
                        &model_name,
                        want_stream,
                        max_tokens_cap,
                        slot_id,
                        slot_guard,
                        http_client,
                        dispatch_start,
                        &msg,
                    )
                    .await;
            }
        };
        if prompt_tokens.is_empty() {
            prompt_tokens.push(1);
        }
        let prompt_token_count = prompt_tokens.len() as u64;

        // Resolve OpenAI `stop` and Ollama `options.stop` strings into exact token stop sequences,
        // using the per-runtime stop-token cache (shared across live helper hot-swaps).
        for stop_str in extract_stop_strings(body) {
            let cached = rt
                .stop_token_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&stop_str)
                .cloned();
            let resolved = match cached {
                Some(toks) => Some(toks),
                None => match rt.verify_backend.tokenize(&stop_str).await {
                    Ok(toks) if !toks.is_empty() => {
                        let mut map = rt
                            .stop_token_cache
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        if map.len() >= 128 {
                            map.clear();
                        }
                        map.insert(stop_str, toks.clone());
                        Some(toks)
                    }
                    _ => None,
                },
            };
            if let Some(stop_toks) = resolved {
                if !stop_toks.is_empty() && !sampler_cfg.stop_sequences.contains(&stop_toks) {
                    sampler_cfg.stop_sequences.push(stop_toks);
                }
            }
        }

        let seq = self.session_seq.fetch_add(1, Ordering::Relaxed);
        let session_id = format!("cluster-slot{slot_id}-req{seq}");
        let mut coord_cfg = rt.coordinator_cfg.clone();
        coord_cfg.max_new_tokens = requested_max;

        let (first_tx, first_rx) = oneshot::channel::<Result<u32, NetcodeError>>();
        let (delta_tx, mut delta_rx) = mpsc::channel::<Vec<u32>>(64);
        let (done_tx, done_rx) = oneshot::channel::<
            Result<oflo_core::cluster::netcode::NetcodeGenerationResult, NetcodeError>,
        >();

        let tapped_verify: Arc<dyn VerifyBackend> = Arc::new(StreamingVerifyTap::new(
            Arc::clone(&rt.verify_backend),
            first_tx,
            delta_tx,
        ));
        let helpers = rt.helpers.clone();
        let fallback_ngram = Arc::clone(&rt.fallback_ngram);
        let engram_hook = Arc::clone(&rt.engram_hook);
        let prompt_clone = prompt_tokens;
        let sampler_clone = sampler_cfg;
        let session_clone = session_id;

        struct AbortOnDrop(Option<tokio::task::JoinHandle<()>>);
        impl AbortOnDrop {
            fn disarm(&mut self) {
                self.0 = None;
            }
            fn abort(&mut self) {
                if let Some(h) = self.0.take() {
                    h.abort();
                }
            }
        }
        impl Drop for AbortOnDrop {
            fn drop(&mut self) {
                self.abort();
            }
        }

        let mut gen_handle = AbortOnDrop(Some(tokio::spawn(async move {
            let coord = NetcodeCoordinator::new(coord_cfg);
            let res = coord
                .generate(
                    &session_clone,
                    &prompt_clone,
                    &sampler_clone,
                    tapped_verify,
                    helpers,
                    fallback_ngram,
                    engram_hook,
                )
                .await;
            let _ = done_tx.send(res);
        })));

        let t0 = Instant::now();
        let dispatch_us = dispatch_start.elapsed().as_micros() as u64;

        // 2. Await first token (prefill result) BEFORE committing HTTP 200 status headers!
        // If Backbone drops before first token, seamlessly escalate to fallback upstream or 503.
        let first_token = match first_rx.await {
            Ok(Ok(tok)) => tok,
            Ok(Err(err)) => {
                gen_handle.abort();
                let msg = format!("backbone prefill failed before first token: {err}");
                self.record_backbone_degraded(msg.clone());
                drop(in_flight_guard);
                return self
                    .fail_open_before_first_token(
                        kind,
                        rt.fallback_upstream_url.as_deref(),
                        body,
                        raw_request_body,
                        req_headers,
                        &model_name,
                        want_stream,
                        max_tokens_cap,
                        slot_id,
                        slot_guard,
                        http_client,
                        dispatch_start,
                        &msg,
                    )
                    .await;
            }
            Err(_) => {
                let err_detail = match done_rx.await {
                    Ok(Err(e)) => format!("backbone failed before first token: {e}"),
                    _ => "backbone task terminated before first token".to_string(),
                };
                gen_handle.abort();
                self.record_backbone_degraded(err_detail.clone());
                drop(in_flight_guard);
                return self
                    .fail_open_before_first_token(
                        kind,
                        rt.fallback_upstream_url.as_deref(),
                        body,
                        raw_request_body,
                        req_headers,
                        &model_name,
                        want_stream,
                        max_tokens_cap,
                        slot_id,
                        slot_guard,
                        http_client,
                        dispatch_start,
                        &err_detail,
                    )
                    .await;
            }
        };

        let ttft_us = t0.elapsed().as_micros() as u64;
        self.telemetry
            .last_ttft_us
            .store(ttft_us, Ordering::Relaxed);

        let decoder = Arc::clone(&rt.token_decoder);
        let detok_base = rt.detokenize_base_url.clone();
        let detok_client = http_client.clone();
        let bridge = Arc::clone(self);
        let backbone_nodes = rt.active_backbone_nodes;
        let completion_id = format!("chatcmpl-cluster-{seq}");
        let created_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let wire_kind = kind.wire_kind();

        // 3. Non-streaming path: wait for full lossless result and encode zero-DOM JSON response.
        if !want_stream {
            drop(delta_rx);
            let res = match done_rx.await {
                Ok(Ok(r)) => {
                    gen_handle.disarm();
                    r
                }
                Ok(Err(e)) => {
                    gen_handle.disarm();
                    self.record_backbone_degraded(e.to_string());
                    drop(slot_guard);
                    drop(in_flight_guard);
                    return backbone_degraded_response(kind, &e.to_string());
                }
                Err(_) => {
                    gen_handle.disarm();
                    self.record_backbone_degraded("cluster coordinator dropped".into());
                    drop(slot_guard);
                    drop(in_flight_guard);
                    return backbone_degraded_response(kind, "cluster coordinator dropped");
                }
            };
            drop(slot_guard);
            drop(in_flight_guard);

            let full_text = detokenize_tokens(
                &detok_client,
                detok_base.as_deref(),
                &decoder,
                &res.generated_tokens,
            )
            .await;
            let eval_count = res.generated_tokens.len() as u64;
            let finish_reason = if res.eog_hit { "stop" } else { "length" };
            let total_ns = t0.elapsed().as_nanos() as u64;
            let total_ms = (total_ns as f64) / 1_000_000.0;
            bridge.record_telemetry_update(res.telemetry, backbone_nodes);

            let body_bytes = encode_non_stream_bytes(
                wire_kind,
                &completion_id,
                created_unix,
                &model_name,
                &full_text,
                finish_reason,
                prompt_token_count,
                eval_count,
                ttft_us as f64 / 1000.0,
                total_ms,
                total_ns,
            );
            if let Some(cache_cb) = on_cache_complete {
                cache_cb(
                    "application/json; charset=utf-8".to_string(),
                    body_bytes.clone(),
                );
            }
            let server_timing = format!(
                "router;dur={:.3}, cluster_ttft;dur={:.3}",
                dispatch_us as f64 / 1000.0,
                ttft_us as f64 / 1000.0
            );
            return Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "application/json; charset=utf-8")
                .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
                .header("X-Aide-Cache", "MISS")
                .header("X-Oflo-Cluster-Active", "1")
                .header("x-oflo-ttft-us", ttft_us.to_string())
                .header("x-oflo-router-dispatch-us", dispatch_us.to_string())
                .header("server-timing", server_timing)
                .body(Body::from(body_bytes))
                .unwrap();
        }

        // 4. Streaming path: encode token 0 into our zero-copy slab NOW so Poll #1 flushes
        // immediately without waiting for a spawned task schedule round-trip!
        let content_type = wire_kind.stream_content_type();
        let mut encoder = StreamFrameEncoder::new(wire_kind, &completion_id, created_unix, &model_name);
        let want_cache = on_cache_complete.is_some();
        let mut cache_buf: Vec<u8> = if want_cache {
            Vec::with_capacity(4096)
        } else {
            Vec::new()
        };
        let mut emitted_count: usize = 0;
        let first_frame_opt: Option<Bytes> = if emitted_count < requested_max {
            emitted_count += 1;
            let piece = detokenize_tokens(
                &detok_client,
                detok_base.as_deref(),
                &decoder,
                &[first_token],
            )
            .await;
            let frame = encoder.encode_chunk(&piece, true);
            if want_cache && cache_buf.len() + frame.len() <= 4 * 1024 * 1024 {
                cache_buf.extend_from_slice(&frame);
            }
            Some(frame)
        } else {
            None
        };

        let (tx, mut rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);
        let ct_for_cache = content_type.to_string();

        tokio::spawn(async move {
            let _guard = slot_guard;
            let _in_flight = in_flight_guard;

            // Stream each verified speculative delta batch live (coalescing queued batches
            // into a single detokenize call whenever the consumer lags behind).
            while let Some(mut batch) = delta_rx.recv().await {
                while let Ok(more) = delta_rx.try_recv() {
                    batch.extend(more);
                }
                let remaining = requested_max.saturating_sub(emitted_count);
                if remaining == 0 || batch.is_empty() {
                    continue;
                }
                let take_n = batch.len().min(remaining);
                let slice = &batch[..take_n];
                emitted_count += take_n;
                let piece = detokenize_tokens(
                    &detok_client,
                    detok_base.as_deref(),
                    &decoder,
                    slice,
                )
                .await;
                let frame = encoder.encode_chunk(&piece, false);
                if want_cache && cache_buf.len() + frame.len() <= 4 * 1024 * 1024 {
                    cache_buf.extend_from_slice(&frame);
                }
                if tx.send(Ok(frame)).await.is_err() {
                    gen_handle.abort();
                    return;
                }
            }

            let (finish_reason, clean_eof) = match done_rx.await {
                Ok(Ok(res)) => {
                    gen_handle.disarm();
                    let fr = if res.eog_hit { "stop" } else { "length" };
                    bridge.record_telemetry_update(res.telemetry, backbone_nodes);
                    (fr, true)
                }
                Ok(Err(err)) => {
                    gen_handle.disarm();
                    bridge.record_backbone_degraded(err.to_string());
                    ("error", false)
                }
                Err(_) => {
                    gen_handle.disarm();
                    bridge.record_backbone_degraded("cluster coordinator stopped".into());
                    ("error", false)
                }
            };

            let total_ns = t0.elapsed().as_nanos() as u64;
            let total_ms = (total_ns as f64) / 1_000_000.0;
            let final_frame = encoder.encode_done(
                finish_reason,
                prompt_token_count,
                emitted_count as u64,
                ttft_us as f64 / 1000.0,
                total_ms,
                total_ns,
            );
            if clean_eof && want_cache && cache_buf.len() + final_frame.len() <= 4 * 1024 * 1024 {
                cache_buf.extend_from_slice(&final_frame);
                if let Some(cache_cb) = on_cache_complete {
                    cache_cb(ct_for_cache, Bytes::from(cache_buf));
                }
            }
            let _ = tx.send(Ok(final_frame)).await;
        });

        let mut first_opt = first_frame_opt;
        let stream = futures_util::stream::poll_fn(move |cx| {
            if let Some(first) = first_opt.take() {
                return std::task::Poll::Ready(Some(Ok(first)));
            }
            rx.poll_recv(cx)
        });
        let server_timing = format!(
            "router;dur={:.3}, cluster_ttft;dur={:.3}",
            dispatch_us as f64 / 1000.0,
            ttft_us as f64 / 1000.0
        );
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, content_type)
            .header(header::CACHE_CONTROL, "no-cache")
            .header("x-accel-buffering", "no")
            .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
            .header("X-Aide-Cache", "MISS")
            .header("X-Oflo-Cluster-Active", "1")
            .header("x-oflo-ttft-us", ttft_us.to_string())
            .header("x-oflo-router-dispatch-us", dispatch_us.to_string())
            .header("server-timing", server_timing)
            .body(Body::from_stream(stream))
            .unwrap()
    }

    #[allow(clippy::too_many_arguments)]
    async fn fail_open_before_first_token<G>(
        &self,
        kind: ClusterEndpointKind,
        fallback_base: Option<&str>,
        body: &Value,
        raw_request_body: Bytes,
        req_headers: &HeaderMap,
        model_name: &str,
        want_stream: bool,
        max_tokens_cap: usize,
        slot_id: usize,
        slot_guard: G,
        http_client: &reqwest::Client,
        dispatch_start: Instant,
        reason: &str,
    ) -> Response
    where
        G: Send + 'static,
    {
        let Some(base_url) = fallback_base.map(str::trim).filter(|s| !s.is_empty()) else {
            return backbone_degraded_response(kind, reason);
        };

        // Forward directly to the fallback upstream without a redundant pre-flight `/health` RTT;
        // any connect failure or non-2xx status below degrades cleanly to `backbone_degraded_response`.
        let t0 = Instant::now();
        let target_url = format!("{base_url}{}", kind.upstream_path());
        let mut req_builder = http_client.post(&target_url);
        for (k, v) in req_headers {
            let kl = k.as_str().to_ascii_lowercase();
            if kl == "host" || kl == "connection" || kl == "content-length" {
                continue;
            }
            if let Ok(val) = v.to_str() {
                req_builder = req_builder.header(k.as_str(), val);
            }
        }

        let body_max_tokens = extract_max_tokens(body).unwrap_or(0) as u64;
        let has_header_prefix = req_headers
            .get("x-aide-prefix-hash")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .is_some_and(|s| !s.is_empty());
        let fast_path_mode = crate::classify_dispatch_payload_mode(
            body.get("model").and_then(Value::as_str),
            has_header_prefix,
            body.get("id_slot").is_some_and(Value::is_number),
            body_max_tokens,
            max_tokens_cap as u64,
        );
        let used_fast_path = !raw_request_body.is_empty()
            && fast_path_mode == crate::DispatchPayloadMode::FastPath;
        let forward_body: Bytes = if used_fast_path {
            // Zero-copy O(1) refcount bump when no DOM mutation is required.
            raw_request_body
        } else {
            let mut mutated = body.clone();
            if let Some(obj) = mutated.as_object_mut() {
                if obj
                    .get("model")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .is_none_or(|s| s.is_empty() || s.eq_ignore_ascii_case("auto"))
                    && !model_name.trim().is_empty()
                {
                    obj.insert("model".to_string(), json!(model_name));
                }
                if has_header_prefix && !obj.get("id_slot").is_some_and(Value::is_number) {
                    obj.insert("id_slot".to_string(), json!(slot_id));
                }
                if body_max_tokens > max_tokens_cap as u64 && max_tokens_cap > 0 {
                    obj.insert("max_tokens".to_string(), json!(max_tokens_cap));
                }
            }
            Bytes::from(serde_json::to_vec(&mutated).unwrap_or_default())
        };
        let dispatch_us = dispatch_start.elapsed().as_micros() as u64;

        let up_res = match req_builder
            .header(header::CONTENT_TYPE, "application/json")
            .body(forward_body)
            .send()
            .await
        {
            Ok(r) if r.status().is_success() => r,
            _ => return backbone_degraded_response(kind, reason),
        };

        // Pure /v1/* endpoints stream directly from fallback `oflo-engine` with failover header.
        let status = StatusCode::from_u16(up_res.status().as_u16()).unwrap_or(StatusCode::OK);
        let mut builder = Response::builder()
            .status(status)
            .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
            .header(
                HeaderName::from_static(HEADER_CLUSTER_FAILOVER),
                HeaderValue::from_static("fallback-local"),
            );
        for (k, v) in up_res.headers() {
            let kl = k.as_str().to_ascii_lowercase();
            if kl == "transfer-encoding"
                || kl == "connection"
                || kl == "access-control-allow-origin"
            {
                continue;
            }
            if let (Ok(hn), Ok(hv)) = (
                HeaderName::from_bytes(k.as_str().as_bytes()),
                HeaderValue::from_bytes(v.as_bytes()),
            ) {
                builder = builder.header(hn, hv);
            }
        }
        let mut guard_opt = Some(slot_guard);
        let mut inner_stream = Box::pin(up_res.bytes_stream());
        let stream = futures_util::stream::poll_fn(move |cx| {
            match futures_util::Stream::poll_next(inner_stream.as_mut(), cx) {
                std::task::Poll::Ready(Some(res)) => std::task::Poll::Ready(Some(
                    res.map_err(|e| std::io::Error::other(e.to_string())),
                )),
                std::task::Poll::Ready(None) => {
                    guard_opt.take();
                    std::task::Poll::Ready(None)
                }
                std::task::Poll::Pending => std::task::Poll::Pending,
            }
        });
        let _ = (want_stream, t0);
        let mut resp = builder.body(Body::from_stream(stream)).unwrap();
        crate::stamp_dispatch_timing_headers(&mut resp, dispatch_us, used_fast_path);
        resp
    }
}

/// Asynchronously detokenizes a committed batch of token IDs via a live `llama-server`
/// `POST <base>/detokenize` (`{"tokens": [...]}` -> `{"content": "..."}`), falling back
/// cleanly to `fallback_decoder` when no live HTTP detokenizer is configured or reachable.
async fn detokenize_tokens(
    client: &reqwest::Client,
    detokenize_base: Option<&str>,
    fallback_decoder: &TokenDecoderFn,
    tokens: &[u32],
) -> String {
    if tokens.is_empty() {
        return String::new();
    }
    if let Some(base) = detokenize_base {
        let url = format!("{base}/detokenize");
        if let Ok(resp) = client
            .post(&url)
            .timeout(Duration::from_millis(800))
            .json(&json!({ "tokens": tokens }))
            .send()
            .await
        {
            if resp.status().is_success() {
                if let Ok(val) = resp.json::<Value>().await {
                    if let Some(content) = val.get("content").and_then(Value::as_str) {
                        return content.to_string();
                    }
                }
            }
        }
    }
    if tokens.len() == 1 {
        return (fallback_decoder)(tokens[0]);
    }
    let mut out = String::with_capacity(tokens.len() * 4);
    for &t in tokens {
        out.push_str(&(fallback_decoder)(t));
    }
    out
}

/// Transparent pass-through wrapper over any `VerifyBackend` that notifies the HTTP streaming
/// layer immediately on prefill (token 0) and on every verified speculative batch delta.
struct StreamingVerifyTap {
    inner: Arc<dyn VerifyBackend>,
    first_tx: Mutex<Option<oneshot::Sender<Result<u32, NetcodeError>>>>,
    delta_tx: mpsc::Sender<Vec<u32>>,
}

impl StreamingVerifyTap {
    fn new(
        inner: Arc<dyn VerifyBackend>,
        first_tx: oneshot::Sender<Result<u32, NetcodeError>>,
        delta_tx: mpsc::Sender<Vec<u32>>,
    ) -> Self {
        Self {
            inner,
            first_tx: Mutex::new(Some(first_tx)),
            delta_tx,
        }
    }
}

impl VerifyBackend for StreamingVerifyTap {
    fn backend_name(&self) -> &'static str {
        self.inner.backend_name()
    }

    fn prefill<'a>(
        &'a self,
        session_id: &'a str,
        prompt_tokens: &'a [u32],
        sampler_cfg: &'a SamplerConfig,
    ) -> BoxFuture<'a, Result<PrefillOutput, NetcodeError>> {
        Box::pin(async move {
            let res = self.inner.prefill(session_id, prompt_tokens, sampler_cfg).await;
            if let Some(tx) = self
                .first_tx
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
            {
                match &res {
                    Ok(out) => {
                        let _ = tx.send(Ok(out.first_token));
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e.clone()));
                    }
                }
            }
            res
        })
    }

    fn spec_verify<'a>(
        &'a self,
        req: SpecVerifyRequest,
    ) -> BoxFuture<'a, Result<oflo_core::cluster::netcode::state::VerifyVerdict, NetcodeError>> {
        Box::pin(async move {
            let res = self.inner.spec_verify(req).await;
            if let Ok(ref verdict) = res {
                if !verdict.committed_delta.is_empty() {
                    let delta = verdict.committed_delta.clone();
                    if let Err(mpsc::error::TrySendError::Full(unsent)) =
                        self.delta_tx.try_send(delta)
                    {
                        let _ = self.delta_tx.send(unsent).await;
                    }
                }
            }
            res
        })
    }

    fn kv_rollback<'a>(
        &'a self,
        session_id: &'a str,
        new_kv_len: usize,
    ) -> BoxFuture<'a, Result<(), NetcodeError>> {
        self.inner.kv_rollback(session_id, new_kv_len)
    }

    fn tokenize<'a>(&'a self, text: &'a str) -> BoxFuture<'a, Result<Vec<u32>, NetcodeError>> {
        self.inner.tokenize(text)
    }

    fn tokenizer_fingerprint<'a>(
        &'a self,
    ) -> BoxFuture<'a, Result<TokenizerFingerprint, NetcodeError>> {
        self.inner.tokenizer_fingerprint()
    }
}

pub fn default_token_decoder() -> TokenDecoderFn {
    Arc::new(|tok: u32| format!(" t{tok}"))
}

pub fn backbone_degraded_response(kind: ClusterEndpointKind, detail: &str) -> Response {
    let payload = if kind.is_openai() {
        json!({
            "error": {
                "code": "cluster_backbone_degraded",
                "type": "service_unavailable",
                "retryable": true,
                "message": format!("LAN Cluster Backbone unavailable: {detail}")
            },
            "retryable": true
        })
    } else {
        json!({
            "error": {
                "code": "cluster_backbone_degraded",
                "retryable": true,
                "message": format!("LAN Cluster Backbone unavailable: {detail}")
            },
            "code": "cluster_backbone_degraded",
            "retryable": true
        })
    };
    Response::builder()
        .status(StatusCode::SERVICE_UNAVAILABLE)
        .header(header::CONTENT_TYPE, "application/json; charset=utf-8")
        .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
        .header(
            HeaderName::from_static(HEADER_CLUSTER_FAILOVER),
            HeaderValue::from_static("backbone-lost"),
        )
        .body(Body::from(serde_json::to_vec(&payload).unwrap_or_default()))
        .unwrap()
}

async fn format_prompt_for_request(
    client: &reqwest::Client,
    verifyd_base: Option<&str>,
    body: &Value,
) -> String {
    if let (Some(base), Some(msgs)) = (verifyd_base, body.get("messages").and_then(Value::as_array))
    {
        let mut wire_msgs = Vec::with_capacity(msgs.len());
        for m in msgs {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
            let mut content = String::new();
            extract_message_content(m.get("content"), &mut content);
            wire_msgs.push(json!({ "role": role, "content": content }));
        }
        let url = format!("{base}/v1/format-chat");
        if let Ok(resp) = client
            .post(&url)
            .timeout(Duration::from_millis(800))
            .json(&json!({
                "messages": wire_msgs,
                "addGenerationPrompt": true
            }))
            .send()
            .await
        {
            if resp.status().is_success() {
                if let Ok(val) = resp.json::<Value>().await {
                    if let Some(prompt) = val.get("prompt").and_then(Value::as_str) {
                        if !prompt.is_empty() {
                            return prompt.to_string();
                        }
                    }
                }
            }
        }
        // Standard ChatML fallback when live verifyd is configured.
        let mut out = String::new();
        for m in msgs {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
            out.push_str("<|im_start|>");
            out.push_str(role);
            out.push('\n');
            extract_message_content(m.get("content"), &mut out);
            out.push_str("<|im_end|>\n");
        }
        out.push_str("<|im_start|>assistant\n");
        return out;
    }
    extract_prompt_text(body)
}

fn extract_prompt_text(body: &Value) -> String {
    if let Some(msgs) = body.get("messages").and_then(Value::as_array) {
        let mut out = String::new();
        for m in msgs {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(role);
            out.push_str(": ");
            extract_message_content(m.get("content"), &mut out);
        }
        return out;
    }
    let sys = body.get("system").and_then(Value::as_str).unwrap_or("");
    let prompt = extract_prompt_field(body);
    if sys.is_empty() {
        prompt.to_string()
    } else {
        format!("{sys}\n{prompt}")
    }
}

fn extract_max_tokens(body: &Value) -> Option<usize> {
    body.get("max_tokens")
        .or_else(|| body.get("max_completion_tokens"))
        .or_else(|| body.get("options").and_then(|o| o.get("num_predict")))
        .and_then(Value::as_u64)
        .filter(|&n| n > 0)
        .map(|n| n as usize)
}

pub fn extract_stop_strings(body: &Value) -> Vec<String> {
    let mut out = Vec::new();
    let mut push_val = |v: &Value| {
        if let Some(s) = v.as_str() {
            if !s.is_empty() && !out.iter().any(|existing: &String| existing == s) {
                out.push(s.to_string());
            }
        } else if let Some(arr) = v.as_array() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    if !s.is_empty() && !out.iter().any(|existing: &String| existing == s) {
                        out.push(s.to_string());
                    }
                }
            }
        }
    };
    if let Some(s) = body.get("stop") {
        push_val(s);
    }
    if let Some(s) = body.get("options").and_then(|o| o.get("stop")) {
        push_val(s);
    }
    out
}

fn parse_sampler_config(body: &Value) -> SamplerConfig {
    let opts = body.get("options");
    let get_f32 = |key: &str, default: f32| -> f32 {
        body.get(key)
            .or_else(|| opts.and_then(|o| o.get(key)))
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .unwrap_or(default)
    };
    let get_usize = |key: &str, default: usize| -> usize {
        body.get(key)
            .or_else(|| opts.and_then(|o| o.get(key)))
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(default)
    };
    let seed = body
        .get("seed")
        .or_else(|| opts.and_then(|o| o.get("seed")))
        .and_then(Value::as_u64)
        .unwrap_or(SamplerConfig::default().seed);

    let eog_tokens: Vec<u32> = body
        .get("eog_tokens")
        .or_else(|| opts.and_then(|o| o.get("eog_tokens")))
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_u64().map(|n| n as u32))
                .collect()
        })
        .unwrap_or_default();

    let stop_sequences: Vec<Vec<u32>> = body
        .get("stop_sequences")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|seq| {
                    seq.as_array().map(|toks| {
                        toks.iter()
                            .filter_map(|v| v.as_u64().map(|n| n as u32))
                            .collect::<Vec<u32>>()
                    })
                })
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();

    SamplerConfig {
        temperature: get_f32("temperature", 0.0),
        // Never silently clamp top_k == 0 (strictly lossless full vocabulary).
        top_k: get_usize("top_k", 0),
        top_p: get_f32("top_p", 1.0),
        min_p: get_f32("min_p", 0.0),
        repeat_penalty: get_f32("repeat_penalty", 1.0),
        repeat_last_n: get_usize("repeat_last_n", 64),
        frequency_penalty: get_f32("frequency_penalty", 0.0),
        presence_penalty: get_f32("presence_penalty", 0.0),
        eog_tokens,
        stop_sequences,
        seed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oflo_core::cluster::netcode::transport::{
        SimRttProfile, SimRttVerifyBackend, SimTargetModel,
    };

    #[test]
    fn loopback_and_fallback_url_validators_reject_ssrf_and_allow_safe_origins() {
        // Valid loopback origins (IPv4, IPv6 [::1], localhost)
        assert_eq!(
            validate_loopback_http_url("http://127.0.0.1:11438/", "cluster-daemon").unwrap(),
            "http://127.0.0.1:11438"
        );
        assert_eq!(
            validate_loopback_http_url("http://[::1]:11438", "cluster-daemon").unwrap(),
            "http://[::1]:11438"
        );
        assert_eq!(
            validate_loopback_http_url("http://localhost:11438", "cluster-daemon").unwrap(),
            "http://localhost:11438"
        );

        // SSRF bypasses that raw `starts_with("http://127.0.0.1:")` previously allowed!
        assert!(
            validate_loopback_http_url("http://127.0.0.1:11438@evil.com", "cluster-daemon")
                .is_err()
        );
        assert!(validate_loopback_http_url(
            "http://localhost:11438@169.254.169.254",
            "cluster-daemon"
        )
        .is_err());
        assert!(
            validate_loopback_http_url("http://user:pass@127.0.0.1:11438", "cluster-daemon")
                .is_err()
        );
        assert!(
            validate_loopback_http_url("http://localhost.evil.com:11438", "cluster-daemon")
                .is_err()
        );
        assert!(validate_loopback_http_url("https://127.0.0.1:11438", "cluster-daemon").is_err());
        assert!(
            validate_loopback_http_url("http://192.168.1.20:11438", "cluster-daemon").is_err()
        );
        assert!(validate_loopback_http_url("http://100.64.0.5:11438", "cluster-daemon").is_err());
        assert!(
            validate_loopback_http_url("http://127.0.0.1:11438/smuggled?x=1", "cluster-daemon")
                .is_err()
        );

        // Fallback upstream validator allows loopback + RFC1918 LAN, rejects SSRF/Tailscale/public/metadata.
        assert_eq!(
            validate_fallback_upstream_url("http://127.0.0.1:11436/").unwrap(),
            "http://127.0.0.1:11436"
        );
        assert_eq!(
            validate_fallback_upstream_url("http://[::1]:11436").unwrap(),
            "http://[::1]:11436"
        );
        assert_eq!(
            validate_fallback_upstream_url("http://192.168.1.40:11436").unwrap(),
            "http://192.168.1.40:11436"
        );
        assert!(validate_fallback_upstream_url("http://169.254.169.254").is_err());
        assert!(validate_fallback_upstream_url("http://100.64.10.20:11436").is_err());
        assert!(validate_fallback_upstream_url("http://8.8.8.8:11436").is_err());
        assert!(validate_fallback_upstream_url("http://127.0.0.1:11436@evil.com").is_err());
        assert!(validate_fallback_upstream_url("https://192.168.1.40:11436").is_err());
        assert!(validate_fallback_upstream_url("http://evil.example.com:11436").is_err());

        // apply_runtime_config rejects untrusted fallback_upstream_url.
        let bridge = ClusterRouterBridge::inactive();
        let err = bridge
            .apply_runtime_config(ClusterRuntimeConfig {
                active: true,
                stock_llama_port: Some(11436),
                fallback_upstream_url: Some("http://169.254.169.254".to_string()),
                ..Default::default()
            })
            .expect_err("metadata SSRF fallback URL must be rejected");
        assert!(err.contains("allowlist") || err.contains("fallbackUpstreamUrl"));
    }

    #[tokio::test]
    async fn hardened_live_spec_flip_helper_attach_detach_epoch_fencing_and_lockfree_reads() {
        let model = SimTargetModel::new(128, 0xF119_5003);
        let verify: Arc<dyn VerifyBackend> = Arc::new(SimRttVerifyBackend::new(
            model,
            SimRttProfile::zero_latency(),
        ));
        let bridge = ClusterRouterBridge::inactive();
        bridge.attach_in_process_verify_backend(verify, default_token_decoder());
        assert!(bridge.has_in_process_verify_backend());

        // 1. Live flip ON with 0 helpers (epoch 2)
        bridge
            .flip_speculative_mode_live(true, vec![], Some(4), Some(8), 2)
            .expect("flip ON epoch 2");
        assert!(bridge.is_active());
        assert_eq!(bridge.telemetry_snapshot().active_helper_nodes, 0);
        assert_eq!(bridge.telemetry_snapshot().current_k, 4);

        // Simulate prior cumulative telemetry that MUST survive live helper attach/detach!
        bridge.record_telemetry_update(
            NetcodeTelemetry {
                active: true,
                cluster_epoch: 2,
                phase: SessionPhase::Complete,
                verify_backend: "sim-verifyd".to_string(),
                active_backbone_nodes: 1,
                active_helper_nodes: 0,
                current_k: 4,
                committed_tokens: 120,
                accepted_draft_tokens: 80,
                rejected_draft_tokens: 10,
                rollbacks: 2,
                helper_failovers: 1,
                engram_prefetches: 16,
                prespec_hits: 9,
                prespec_misses: 1,
                prespec_hit_rate: 0.9,
                live_tps: 68.5,
                predicted_tps: 72.0,
                ..NetcodeTelemetry::default()
            },
            1,
        );

        // 2. Hot attach 2 LAN Elastic Helpers (with duplicate helper_id deduplicated!) at epoch 3
        bridge
            .flip_speculative_mode_live(
                true,
                vec![
                    ClusterHelperEndpoint {
                        helper_id: "lan-helper-a".to_string(),
                        ip: "192.168.1.51".to_string(),
                        port: 11440,
                        link_class: LinkClass::WiredEthernet,
                        api_key: String::new(),
                    },
                    ClusterHelperEndpoint {
                        helper_id: "lan-helper-a".to_string(),
                        ip: "192.168.1.52".to_string(),
                        port: 11440,
                        link_class: LinkClass::WiredEthernet,
                        api_key: String::new(),
                    },
                    ClusterHelperEndpoint {
                        helper_id: "loopback-helper-b".to_string(),
                        ip: "127.0.0.1".to_string(),
                        port: 11441,
                        link_class: LinkClass::Loopback,
                        api_key: String::new(),
                    },
                ],
                Some(12), // deliberately > max_k -> clamped to max_k=6
                Some(6),
                3,
            )
            .expect("hot attach 2 deduped helpers epoch 3");
        let snap3 = bridge.telemetry_snapshot();
        assert_eq!(snap3.active_helper_nodes, 2);
        assert_eq!(snap3.current_k, 6, "initial_k must clamp to max_k");
        assert_eq!(snap3.committed_tokens, 120, "cumulative counters must survive hot attach");
        assert_eq!(snap3.accepted_draft_tokens, 80);
        assert_eq!(snap3.rollbacks, 2);
        assert_eq!(snap3.engram_prefetches, 16);

        // 3. Atomic failure isolation: invalid helper (untrusted public IP / port 0 / stale epoch)
        // MUST fail cleanly WITHOUT disturbing active epoch 3 or its 2 live helpers!
        let bad_ip = bridge.flip_speculative_mode_live(
            true,
            vec![ClusterHelperEndpoint {
                helper_id: "evil-helper".to_string(),
                ip: "8.8.8.8".to_string(),
                port: 11440,
                link_class: LinkClass::Wifi,
                api_key: String::new(),
            }],
            Some(4),
            Some(8),
            4,
        );
        assert!(bad_ip.is_err());

        let bad_port = bridge.flip_speculative_mode_live(
            true,
            vec![ClusterHelperEndpoint {
                helper_id: "zero-port".to_string(),
                ip: "127.0.0.1".to_string(),
                port: 0,
                link_class: LinkClass::Loopback,
                api_key: String::new(),
            }],
            Some(4),
            Some(8),
            4,
        );
        assert!(bad_port.is_err());

        let stale_epoch = bridge.flip_speculative_mode_live(true, vec![], Some(2), Some(4), 2);
        assert!(
            stale_epoch.is_err(),
            "stale cluster_epoch < active epoch must be rejected"
        );

        // Verify live runtime stayed completely untouched after all 3 rejected mutations!
        assert!(bridge.is_active());
        assert_eq!(bridge.telemetry_snapshot().cluster_epoch, 3);
        assert_eq!(bridge.telemetry_snapshot().active_helper_nodes, 2);

        // 4. Hot detach 1 helper (auto-bumped epoch 0 -> 4) while concurrent lock-free readers poll
        let reader_bridge = Arc::clone(&bridge);
        let reader_task = tokio::spawn(async move {
            let t0 = Instant::now();
            for _ in 0..2000 {
                let s = reader_bridge.telemetry_snapshot();
                assert!(s.cluster_epoch <= 10);
            }
            t0.elapsed().as_secs_f64() * 1_000_000.0 / 2000.0
        });

        bridge
            .flip_speculative_mode_live(
                true,
                vec![ClusterHelperEndpoint {
                    helper_id: "loopback-helper-b".to_string(),
                    ip: "127.0.0.1".to_string(),
                    port: 11441,
                    link_class: LinkClass::Loopback,
                    api_key: String::new(),
                }],
                Some(3),
                Some(6),
                0,
            )
            .expect("hot detach to 1 helper with auto-epoch");
        let snap4 = bridge.telemetry_snapshot();
        assert_eq!(snap4.cluster_epoch, 4);
        assert_eq!(snap4.active_helper_nodes, 1);
        assert_eq!(snap4.committed_tokens, 120);

        let avg_read_us = reader_task.await.expect("reader task");
        eprintln!("[W5-S03 bench] lockfree_telemetry_snapshot={avg_read_us:.3} us/read");
        assert!(
            avg_read_us < 20.0,
            "lock-free atomic telemetry_snapshot() must be sub-20us, measured {avg_read_us:.3} us"
        );

        // 5. Hot flip OFF (epoch 5) and live re-enable (epoch 6) without reloading verify backend
        bridge
            .flip_speculative_mode_live(false, vec![], None, None, 5)
            .expect("flip OFF epoch 5");
        assert!(!bridge.is_active());
        assert!(bridge.has_in_process_verify_backend());
        assert_eq!(bridge.telemetry_json()["verifyMode"], "inactive");

        bridge
            .flip_speculative_mode_live(true, vec![], Some(4), Some(8), 6)
            .expect("re-enable epoch 6 zero-reload");
        assert!(bridge.is_active());
        assert_eq!(bridge.telemetry_snapshot().cluster_epoch, 6);
        assert!(bridge.telemetry_json()["liveFlipsTotal"].as_u64().unwrap_or(0) >= 5);
    }

    #[tokio::test]
    async fn zero_downtime_live_flip_during_active_cluster_stream_completes_losslessly() {
        let model = SimTargetModel::new(128, 0xCAFE_5003);
        let verify: Arc<dyn VerifyBackend> = Arc::new(SimRttVerifyBackend::new(
            model.clone(),
            SimRttProfile {
                rtt_ms: 0.0,
                jitter_ms: 0.0,
                compute_base_ms: 3.0,
                compute_per_tok_ms: 0.2,
            },
        ));
        let bridge = ClusterRouterBridge::inactive();
        bridge.attach_in_process_verify_backend(Arc::clone(&verify), default_token_decoder());
        bridge
            .flip_speculative_mode_live(true, vec![], Some(3), Some(6), 1)
            .expect("initial activate");

        let prompt = "user: stream across live helper flip";
        let prompt_toks = verify.tokenize(prompt).await.unwrap();
        let (ref_toks, _) = model.generate_reference_greedy(&prompt_toks, 12, &SamplerConfig::greedy());
        let expected: String = ref_toks.iter().map(|t| format!(" t{t}")).collect();

        let body = json!({
            "model": "qwen4-35b-a3b:iq4xs",
            "messages": [{
                "role": "user",
                "content": [{ "type": "text", "text": "stream across live helper flip" }]
            }],
            "temperature": 0.0,
            "max_tokens": 12,
            "stream": true
        });
        let client = reqwest::Client::new();
        let resp = bridge
            .handle_cluster_inference(
                ClusterEndpointKind::OpenAiChat,
                &body,
                Bytes::new(),
                &HeaderMap::new(),
                "qwen4-35b-a3b:iq4xs".to_string(),
                true,
                256,
                0,
                (),
                &client,
                None::<fn(String, Bytes)>,
            )
            .await;
        assert_eq!(resp.status(), StatusCode::OK);

        // Flip speculative mode OFF mid-stream! In-flight stream MUST drain cleanly and losslessly!
        bridge
            .flip_speculative_mode_live(false, vec![], None, None, 2)
            .expect("mid-stream flip OFF");
        assert!(!bridge.is_active());

        let raw = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let sse = String::from_utf8_lossy(&raw);
        let mut out = String::new();
        let mut saw_done = false;
        for line in sse.lines() {
            if let Some(p) = line.strip_prefix("data: ") {
                if p == "[DONE]" {
                    saw_done = true;
                } else {
                    let v: Value = serde_json::from_str(p).expect("valid SSE json");
                    if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
                        out.push_str(c);
                    }
                }
            }
        }
        assert!(saw_done);
        assert_eq!(out, expected);
        assert_eq!(
            bridge.telemetry.in_flight_requests.load(Ordering::Acquire),
            0,
            "in_flight_requests must return to 0 after draining stream"
        );
    }

    #[test]
    fn cached_training_lock_enforces_250ms_ttl_zero_disk_io_and_refreshes_after_ttl() {
        let tmp = std::env::temp_dir().join(format!(
            "jstack-cached-lock-ttl-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let training_dir = tmp.join("training");
        std::fs::create_dir_all(training_dir.join("state")).unwrap();

        let store = oflo_core::OfloConfigStore::new(&tmp, None);
        let oflo_cfg = oflo_core::OfloConfig {
            training_dir: training_dir.to_string_lossy().to_string(),
            ..oflo_core::OfloConfig::default()
        };
        store.save(oflo_cfg, false).unwrap();

        let lock_cache = crate::CachedTrainingLock::new(crate::TRAINING_LOCK_CACHE_TTL);
        assert!(!lock_cache.get(&store).locked);

        // Write active run-lock.json immediately; within 250 ms TTL, cache MUST return unlocked
        // without performing disk I/O.
        let run_lock_path = training_dir.join("state").join("run-lock.json");
        std::fs::write(
            &run_lock_path,
            json!({ "pid": std::process::id() }).to_string(),
        )
        .unwrap();
        assert!(
            !lock_cache.get(&store).locked,
            "within 250 ms TTL, CachedTrainingLock must serve cached unlocked state without disk I/O"
        );

        // Explicit invalidation forces an immediate refresh observing the lock.
        lock_cache.invalidate();
        assert!(lock_cache.get(&store).locked);

        // Removing lock file within TTL stays cached locked until TTL expires.
        let _ = std::fs::remove_file(&run_lock_path);
        assert!(lock_cache.get(&store).locked);

        std::thread::sleep(Duration::from_millis(270));
        assert!(
            !lock_cache.get(&store).locked,
            "after 250 ms TTL expiry, CachedTrainingLock must refresh from disk"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn fast_path_invariants_and_server_timing_merging_across_dom_and_raw_modes() {
        use axum::{routing::post, Router};

        assert_eq!(
            crate::classify_dispatch_payload_mode(Some("qwen4"), false, false, 512, 32768),
            crate::DispatchPayloadMode::FastPath
        );
        assert_eq!(
            crate::classify_dispatch_payload_mode(Some("qwen4"), true, true, 512, 32768),
            crate::DispatchPayloadMode::FastPath
        );
        assert_eq!(
            crate::classify_dispatch_payload_mode(None, false, false, 512, 32768),
            crate::DispatchPayloadMode::DomMutate
        );
        assert_eq!(
            crate::classify_dispatch_payload_mode(Some("auto"), false, false, 512, 32768),
            crate::DispatchPayloadMode::DomMutate
        );
        assert_eq!(
            crate::classify_dispatch_payload_mode(Some("qwen4"), true, false, 512, 32768),
            crate::DispatchPayloadMode::DomMutate
        );
        assert_eq!(
            crate::classify_dispatch_payload_mode(Some("qwen4"), false, false, 65536, 32768),
            crate::DispatchPayloadMode::DomMutate
        );

        // Live mock upstream echoing raw bytes + Server-Timing header from oflo-engine.
        let captured_bodies: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
        let cap_for_srv = Arc::clone(&captured_bodies);
        let mock_app = Router::new().route(
            "/v1/chat/completions",
            post(move |raw: Bytes| {
                let cap = Arc::clone(&cap_for_srv);
                async move {
                    cap.lock().unwrap().push(raw.to_vec());
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "application/json")
                        .header("server-timing", "tokenize;dur=0.200, prefill;dur=3.500")
                        .body(Body::from(
                            json!({
                                "id": "chatcmpl-fp-test",
                                "choices": [{
                                    "index": 0,
                                    "finish_reason": "stop",
                                    "message": { "role": "assistant", "content": "ok" }
                                }],
                                "usage": { "prompt_tokens": 8, "completion_tokens": 1 }
                            })
                            .to_string(),
                        ))
                        .unwrap()
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, mock_app).await;
        });

        let tmp = std::env::temp_dir().join(format!(
            "jstack-fastpath-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let state = Arc::new(crate::AppState {
            cfg: crate::EngineConfig {
                model_tag: "resolved-model".to_string(),
                ..crate::EngineConfig::default()
            },
            config_dir: tmp.clone(),
            oflo_store: oflo_core::OfloConfigStore::new(&tmp, None),
            engine_host: "127.0.0.1".into(),
            engine_port: addr.port(),
            daemon_epoch: 1,
            max_slots: 4,
            slot_ctx_cap: 1024,
            scheduler: crate::SlotScheduler::new(4),
            multi_node_pool: crate::multi_node_pool::MultiNodeSlotPool::new_solo(
                "127.0.0.1",
                addr.port(),
                4,
            ),
            client: crate::build_upstream_client(),
            routing_cache: Mutex::new(crate::RoutingModeCache::default()),
            active_model_cache: Mutex::new(None),
            mtp_cache: Mutex::new(None),
            strata_metrics_prev: Mutex::new(crate::StrataMetricsPrev::default()),
            strata_cal_tx: None,
            response_cache: crate::ResponseCache::new(64, 1024 * 1024),
            cluster_bridge: ClusterRouterBridge::inactive(),
            radix_affinity: Arc::new(crate::radix_affinity::RadixAffinityRouter::new(Arc::new(
                crate::radix_affinity::RadixAffinityIndex::new(),
            ))),
            local_pressure: Arc::new(crate::pressure_steering::AtomicEnginePressure::default()),
            prewarm_guard: Arc::new(crate::prefix_prewarmer::ForegroundActivityGuard::new()),
            confidence_probe_cfg:
                oflo_core::confidence_escalation::ConfidenceProbeConfig::default(),
            engine_watchdog: Arc::new(oflo_core::CrashWatchdog::new(
                "jstack-router/test",
                oflo_core::CrashWatchdogConfig::default(),
            )),
        });

        // 1. Invariant-safe FastPath request -> raw bytes forwarded verbatim + merged Server-Timing!
        let exact_raw = Bytes::from_static(
            br#"{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"max_tokens":64,"temperature":0.7,"stream":false}"#,
        );
        let resp_fp = crate::handle_openai_chat(
            axum::extract::State(Arc::clone(&state)),
            HeaderMap::new(),
            exact_raw.clone(),
        )
        .await;
        assert_eq!(resp_fp.status(), StatusCode::OK);
        assert_eq!(
            resp_fp
                .headers()
                .get("x-oflo-router-fastpath")
                .and_then(|v| v.to_str().ok()),
            Some("1")
        );
        assert!(resp_fp.headers().get("x-oflo-router-dispatch-us").is_some());
        let st_hdr = resp_fp
            .headers()
            .get("server-timing")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(st_hdr.contains("router;dur="), "missing router dur in {st_hdr}");
        assert!(
            st_hdr.contains("tokenize;dur=0.200") && st_hdr.contains("prefill;dur=3.500"),
            "must preserve upstream Server-Timing: {st_hdr}"
        );
        assert_eq!(
            captured_bodies.lock().unwrap()[0],
            exact_raw.as_ref(),
            "FastPath must forward raw Bytes verbatim without DOM re-serialization"
        );

        // 2. Mutation-required request (`model: "auto"`, `max_tokens > slot_ctx_cap`) -> DOM fallback!
        let dom_raw = Bytes::from_static(
            br#"{"model":"auto","messages":[{"role":"user","content":"hi"}],"max_tokens":9999,"temperature":0.7,"stream":false}"#,
        );
        let resp_dom = crate::handle_openai_chat(
            axum::extract::State(Arc::clone(&state)),
            HeaderMap::new(),
            dom_raw,
        )
        .await;
        assert_eq!(resp_dom.status(), StatusCode::OK);
        assert_eq!(
            resp_dom
                .headers()
                .get("x-oflo-router-fastpath")
                .and_then(|v| v.to_str().ok()),
            Some("0")
        );
        let forwarded_dom: Value =
            serde_json::from_slice(&captured_bodies.lock().unwrap()[1]).unwrap();
        assert_eq!(forwarded_dom["model"], "resolved-model");
        assert_eq!(forwarded_dom["max_tokens"], 1024);

        srv.abort();
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
