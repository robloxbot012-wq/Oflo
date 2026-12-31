//! Zero-allocation OpenAI + Ollama + Prometheus HTTP server for `oflo-engine.exe`.
//!
//! Endpoints:
//! - `GET  /health` — returns HTTP `503 Service Unavailable` (`"Loading model"`) while loading
//!   (matching `jstack-router/src/multi_node_pool.rs`) and cached zero-alloc HTTP `200 OK` once ready.
//! - `GET  /metrics` — lock-free atomic Prometheus ring exporter emitting BOTH `oflo:*` counters
//!   (including wait-free TTFT & SSE framing latency rings) AND backward-compatible
//!   `llamacpp:moe_cache_*` + `llamacpp:spec_decode_*` + `llamacpp:tokens_*` + `llamacpp:requests_processing`.
//! - `GET  /v1/models` — OpenAI model list.
//! - `POST /v1/chat/completions` — zero-alloc pre-sized SSE streaming & non-streaming JSON
//!   (with OpenAI tool-call streaming parity, immediate first-token flush, `timings` + `usage`).
//! - `POST /v1/completions` — zero-alloc pre-sized SSE streaming & non-streaming text completions.
//! - `POST /tokenize` & `POST /v1/tokenize` — zero-DOM integer array serializer.
//! - `POST /detokenize` & `POST /v1/detokenize` — zero-DOM JSON response serializer.
//! - `POST /api/chat`, `POST /api/generate`, `GET /api/tags` — Ollama NDJSON streaming & JSON
//!   drop-in compatibility (including Ollama `tool_calls` parity).

use crate::sampler::SamplerConfig;
use crate::spec_mtp::{SpecDecodeMetrics, MAX_MTP_K};
use axum::body::Body;
use axum::extract::rejection::JsonRejection;
use axum::extract::{FromRequest, Request, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::{BufMut, Bytes, BytesMut};
use futures_util::Stream;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;

/// Number of slots in each lock-free wait-free telemetry sample ring (must be a power of two).
pub const METRICS_RING_CAPACITY: usize = 64;

/// Pre-sized per-stream slab carved via zero-copy `BytesMut::split().freeze()`.
const SSE_SLAB_BYTES: usize = 64 * 1024;

/// Maximum already-queued events coalesced in a single steady-state poll after token 1 flushes.
const MAX_COALESCE_EVENTS: usize = 16;

/// Soft byte budget for coalescing already-queued steady-state frames before flushing to TCP.
const MAX_COALESCE_BYTES: usize = 4096;

/// Pre-sized Prometheus render buffer capacity (fits full dual `oflo:*` + `llamacpp:*` exposition).
const PROMETHEUS_RENDER_CAP: usize = 4096;

/// Static HTTP 503 payload matching `jstack-router/src/multi_node_pool.rs` and `LanStatsServer.cs`
/// while providing structured diagnostic error fields (`code`, `message`, `remediation`, `retryable`).
const LOADING_503_BODY: &[u8] = br#"{"error":{"code":"OFLO_ERR_MODEL_LOADING","message":"Loading model","type":"unavailable_error","remediation":"Wait for model initialization to complete and retry after the Retry-After interval.","retryable":true,"http_status":503},"status":"loading model"}"#;

/// Maximum allowed `max_tokens` per single HTTP generation request.
const MAX_REQUEST_TOKENS: usize = 1_048_576;

/// Structured diagnostic JSON error payload returned on HTTP 400 / 422 / 503 / 500 responses.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructuredApiError {
    pub code: &'static str,
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: &'static str,
    pub remediation: &'static str,
    pub retryable: bool,
    pub http_status: u16,
}

#[inline]
fn structured_error_response(
    status: StatusCode,
    code: &'static str,
    error_type: &'static str,
    message: impl Into<String>,
    remediation: &'static str,
    retryable: bool,
) -> Response {
    let payload = StructuredApiError {
        code,
        message: message.into(),
        error_type,
        remediation,
        retryable,
        http_status: status.as_u16(),
    };
    (status, Json(json!({ "error": payload }))).into_response()
}

/// Hardened Axum JSON extractor that converts malformed JSON (`400`) and schema/type mismatches
/// (`422`) into structured JSON error responses instead of opaque plain-text strings.
struct ValidatedJson<T>(T);

impl<S, T> FromRequest<S> for ValidatedJson<T>
where
    S: Send + Sync,
    T: serde::de::DeserializeOwned,
{
    type Rejection = Response;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        match Json::<T>::from_request(req, state).await {
            Ok(Json(value)) => Ok(Self(value)),
            Err(JsonRejection::JsonDataError(err)) => Err(structured_error_response(
                StatusCode::UNPROCESSABLE_ENTITY,
                "OFLO_ERR_UNPROCESSABLE_ENTITY",
                "invalid_request_error",
                format!("Request JSON schema/type validation failed: {err}"),
                "Verify field names and value types match the OpenAI/Ollama API schema.",
                false,
            )),
            Err(JsonRejection::JsonSyntaxError(err)) => Err(structured_error_response(
                StatusCode::BAD_REQUEST,
                "OFLO_ERR_INVALID_JSON",
                "invalid_request_error",
                format!("Malformed JSON syntax in request body: {err}"),
                "Ensure the request body is valid UTF-8 JSON.",
                false,
            )),
            Err(JsonRejection::MissingJsonContentType(err)) => Err(structured_error_response(
                StatusCode::BAD_REQUEST,
                "OFLO_ERR_MISSING_CONTENT_TYPE",
                "invalid_request_error",
                format!("Missing or invalid Content-Type header: {err}"),
                "Set the HTTP header `Content-Type: application/json`.",
                false,
            )),
            Err(err) => Err(structured_error_response(
                StatusCode::BAD_REQUEST,
                "OFLO_ERR_INVALID_REQUEST_BODY",
                "invalid_request_error",
                format!("Failed to read JSON request body: {err}"),
                "Send a complete, well-formed JSON request body within payload size limits.",
                false,
            )),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_sampling_params(
    temperature: Option<f32>,
    top_p: Option<f32>,
    min_p: Option<f32>,
    repeat_penalty: Option<f32>,
    max_tokens: Option<usize>,
) -> Result<(), Response> {
    if let Some(t) = temperature {
        if !t.is_finite() || !(0.0..=10.0).contains(&t) {
            return Err(structured_error_response(
                StatusCode::UNPROCESSABLE_ENTITY,
                "OFLO_ERR_INVALID_SAMPLING_PARAMS",
                "invalid_request_error",
                format!("Invalid temperature {t}: must be finite and within [0.0, 10.0]."),
                "Set `temperature` between 0.0 (greedy) and 2.0 (creative).",
                false,
            ));
        }
    }
    if let Some(p) = top_p {
        if !p.is_finite() || p <= 0.0 || p > 1.0 {
            return Err(structured_error_response(
                StatusCode::UNPROCESSABLE_ENTITY,
                "OFLO_ERR_INVALID_SAMPLING_PARAMS",
                "invalid_request_error",
                format!("Invalid top_p {p}: must be finite and within (0.0, 1.0]."),
                "Set `top_p` to a value in (0.0, 1.0], e.g. 0.9 or 1.0.",
                false,
            ));
        }
    }
    if let Some(p) = min_p {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(structured_error_response(
                StatusCode::UNPROCESSABLE_ENTITY,
                "OFLO_ERR_INVALID_SAMPLING_PARAMS",
                "invalid_request_error",
                format!("Invalid min_p {p}: must be finite and within [0.0, 1.0]."),
                "Set `min_p` to a value in [0.0, 1.0], e.g. 0.05 or 0.0.",
                false,
            ));
        }
    }
    if let Some(rp) = repeat_penalty {
        if !rp.is_finite() || rp <= 0.0 || rp > 10.0 {
            return Err(structured_error_response(
                StatusCode::UNPROCESSABLE_ENTITY,
                "OFLO_ERR_INVALID_SAMPLING_PARAMS",
                "invalid_request_error",
                format!("Invalid repeat_penalty {rp}: must be finite and within (0.0, 10.0]."),
                "Set `repeat_penalty` to a positive value such as 1.0 or 1.1.",
                false,
            ));
        }
    }
    if let Some(mt) = max_tokens {
        if mt > MAX_REQUEST_TOKENS {
            return Err(structured_error_response(
                StatusCode::UNPROCESSABLE_ENTITY,
                "OFLO_ERR_MAX_TOKENS_EXCEEDED",
                "invalid_request_error",
                format!("Requested max_tokens {mt} exceeds engine limit {MAX_REQUEST_TOKENS}."),
                "Reduce `max_tokens` to fit within the model context window.",
                false,
            ));
        }
    }
    Ok(())
}

fn is_transient_backend_error(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("timeout")
        || lower.contains("busy")
        || lower.contains("temporarily")
        || lower.contains("try again")
        || lower.contains("out of memory")
        || lower.contains("out_of_memory")
}

const SSE_CONTENT_TYPE: &str = "text/event-stream; charset=utf-8";
const NDJSON_CONTENT_TYPE: &str = "application/x-ndjson; charset=utf-8";
const JSON_CONTENT_TYPE: &str = "application/json";
const PROMETHEUS_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

const OPEN_TOOL_TAG: &str = "<tool_call>";
const CLOSE_TOOL_TAG: &str = "</tool_call>";

static NEXT_REQ_SEQ: AtomicU64 = AtomicU64::new(1);

/// Lock-free, wait-free fixed-size power-of-two ring buffer of atomic `u64` telemetry samples.
#[derive(Debug)]
pub struct AtomicMetricsRing {
    slots: [AtomicU64; METRICS_RING_CAPACITY],
    write_count: AtomicU64,
}

impl Default for AtomicMetricsRing {
    fn default() -> Self {
        Self {
            slots: std::array::from_fn(|_| AtomicU64::new(0)),
            write_count: AtomicU64::new(0),
        }
    }
}

impl AtomicMetricsRing {
    /// Records one sample in O(1) with zero locks and zero heap allocations.
    #[inline]
    pub fn push(&self, sample: u64) {
        let seq = self.write_count.fetch_add(1, Ordering::Relaxed);
        self.slots[(seq as usize) & (METRICS_RING_CAPACITY - 1)].store(sample, Ordering::Relaxed);
    }

    /// Returns total samples recorded since process start.
    #[inline]
    pub fn count(&self) -> u64 {
        self.write_count.load(Ordering::Relaxed)
    }

    /// Returns the most recently pushed sample, or `0` if empty.
    #[inline]
    pub fn latest(&self) -> u64 {
        let count = self.write_count.load(Ordering::Relaxed);
        if count == 0 {
            0
        } else {
            self.slots[((count - 1) as usize) & (METRICS_RING_CAPACITY - 1)].load(Ordering::Relaxed)
        }
    }

    /// Computes `(total_samples, p50, p99)` across the active window using a stack-only sort.
    pub fn percentiles(&self) -> (u64, u64, u64) {
        let count = self.write_count.load(Ordering::Relaxed);
        if count == 0 {
            return (0, 0, 0);
        }
        let n = (count as usize).min(METRICS_RING_CAPACITY);
        let mut buf = [0u64; METRICS_RING_CAPACITY];
        for (dst, slot) in buf.iter_mut().take(n).zip(self.slots.iter()) {
            *dst = slot.load(Ordering::Relaxed);
        }
        buf[..n].sort_unstable();
        let p50 = buf[(n - 1) / 2];
        let p99 = buf[((n - 1) * 99) / 100];
        (count, p50, p99)
    }
}

/// Atomic runtime telemetry exposed via `/metrics` and in-process `jstack-router`.
#[derive(Debug, Default)]
pub struct EngineTelemetry {
    pub prompt_tokens_total: AtomicU64,
    pub prompt_time_us_total: AtomicU64,
    pub tokens_predicted_total: AtomicU64,
    pub tokens_predicted_time_us_total: AtomicU64,
    pub moe_cache_hits_total: AtomicU64,
    pub moe_cache_misses_total: AtomicU64,
    pub moe_cache_bytes_uploaded_total: AtomicU64,
    pub moe_cache_dio_bytes_total: AtomicU64,
    pub radix_prefix_hits_total: AtomicU64,
    pub radix_cached_tokens_total: AtomicU64,
    pub wddm_nonlocal_spill_bytes: AtomicU64,
    pub last_ttft_us: AtomicU64,
    pub spec_decode: SpecDecodeMetrics,
    pub requests_processing: AtomicU64,
    pub requests_total: AtomicU64,
    pub sse_chunks_total: AtomicU64,
    pub sse_bytes_total: AtomicU64,
    pub tool_calls_total: AtomicU64,
    pub ttft_us_ring: AtomicMetricsRing,
    pub sse_frame_ns_ring: AtomicMetricsRing,
}

impl EngineTelemetry {
    pub fn record_prefill(&self, tokens: u64, elapsed_us: u64, cached_tokens: u64) {
        self.prompt_tokens_total.fetch_add(tokens, Ordering::Relaxed);
        self.prompt_time_us_total
            .fetch_add(elapsed_us, Ordering::Relaxed);
        self.last_ttft_us.store(elapsed_us, Ordering::Relaxed);
        self.ttft_us_ring.push(elapsed_us);
        if cached_tokens > 0 {
            self.radix_prefix_hits_total.fetch_add(1, Ordering::Relaxed);
            self.radix_cached_tokens_total
                .fetch_add(cached_tokens, Ordering::Relaxed);
        }
    }

    pub fn record_decode(&self, tokens: u64, elapsed_us: u64) {
        self.tokens_predicted_total
            .fetch_add(tokens, Ordering::Relaxed);
        self.tokens_predicted_time_us_total
            .fetch_add(elapsed_us, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_sse_frame(&self, bytes: u64, elapsed_ns: u64) {
        self.sse_chunks_total.fetch_add(1, Ordering::Relaxed);
        self.sse_bytes_total.fetch_add(bytes, Ordering::Relaxed);
        self.sse_frame_ns_ring.push(elapsed_ns);
    }

    #[inline]
    pub fn record_tool_call(&self) {
        self.tool_calls_total.fetch_add(1, Ordering::Relaxed);
    }

    /// Serializes Prometheus text exposition containing BOTH native `oflo:*` counters (including
    /// lock-free ring percentiles) AND backward-compatible `llamacpp:*` aliases directly into `dst`
    /// without `std::fmt` overhead.
    pub fn render_prometheus_into(&self, dst: &mut BytesMut) {
        let prompt_toks = self.prompt_tokens_total.load(Ordering::Relaxed);
        let prompt_us = self.prompt_time_us_total.load(Ordering::Relaxed);
        let pred_toks = self.tokens_predicted_total.load(Ordering::Relaxed);
        let pred_us = self.tokens_predicted_time_us_total.load(Ordering::Relaxed);
        let moe_hits = self.moe_cache_hits_total.load(Ordering::Relaxed);
        let moe_misses = self.moe_cache_misses_total.load(Ordering::Relaxed);
        let moe_up = self.moe_cache_bytes_uploaded_total.load(Ordering::Relaxed);
        let moe_dio = self.moe_cache_dio_bytes_total.load(Ordering::Relaxed);
        let radix_hits = self.radix_prefix_hits_total.load(Ordering::Relaxed);
        let radix_toks = self.radix_cached_tokens_total.load(Ordering::Relaxed);
        let wddm_spill = self.wddm_nonlocal_spill_bytes.load(Ordering::Relaxed);
        let last_ttft_us = self.last_ttft_us.load(Ordering::Relaxed);
        let req_proc = self.requests_processing.load(Ordering::Relaxed);
        let req_total = self.requests_total.load(Ordering::Relaxed);
        let sse_chunks = self.sse_chunks_total.load(Ordering::Relaxed);
        let sse_bytes = self.sse_bytes_total.load(Ordering::Relaxed);
        let tool_calls = self.tool_calls_total.load(Ordering::Relaxed);
        let (_, ttft_p50_us, ttft_p99_us) = self.ttft_us_ring.percentiles();
        let (_, frame_p50_ns, frame_p99_ns) = self.sse_frame_ns_ring.percentiles();
        let spec = self.spec_decode.snapshot();

        dst.reserve(PROMETHEUS_RENDER_CAP);

        // Native oflo:* counters + wait-free ring latency gauges.
        dst.extend_from_slice(b"# TYPE oflo:prompt_tokens_total counter\n");
        push_prom_u64(dst, b"oflo:prompt_tokens_total", prompt_toks);
        push_prom_fixed(dst, b"oflo:prompt_seconds_total", prompt_us, 1_000_000, 6);
        push_prom_u64(dst, b"oflo:tokens_predicted_total", pred_toks);
        push_prom_fixed(
            dst,
            b"oflo:tokens_predicted_seconds_total",
            pred_us,
            1_000_000,
            6,
        );
        push_prom_u64(dst, b"oflo:requests_processing", req_proc);
        push_prom_u64(dst, b"oflo:requests_total", req_total);
        push_prom_fixed(dst, b"oflo:ttft_ms_last", last_ttft_us, 1_000, 3);
        push_prom_fixed(dst, b"oflo:ttft_ms_p50", ttft_p50_us, 1_000, 3);
        push_prom_fixed(dst, b"oflo:ttft_ms_p99", ttft_p99_us, 1_000, 3);
        push_prom_fixed(dst, b"oflo:sse_frame_us_p50", frame_p50_ns, 1_000, 3);
        push_prom_fixed(dst, b"oflo:sse_frame_us_p99", frame_p99_ns, 1_000, 3);
        push_prom_u64(dst, b"oflo:sse_chunks_total", sse_chunks);
        push_prom_u64(dst, b"oflo:sse_bytes_total", sse_bytes);
        push_prom_u64(dst, b"oflo:tool_calls_total", tool_calls);
        push_prom_u64(dst, b"oflo:moe_cache_hits_total", moe_hits);
        push_prom_u64(dst, b"oflo:moe_cache_misses_total", moe_misses);
        push_prom_u64(dst, b"oflo:moe_cache_bytes_uploaded_total", moe_up);
        push_prom_u64(dst, b"oflo:moe_cache_dio_bytes_total", moe_dio);
        push_prom_u64(dst, b"oflo:radix_prefix_hits_total", radix_hits);
        push_prom_u64(dst, b"oflo:radix_cached_tokens_total", radix_toks);
        push_prom_u64(dst, b"oflo:wddm_nonlocal_spill_bytes", wddm_spill);
        push_prom_u64(
            dst,
            b"oflo:spec_decode_num_drafts_total",
            spec.num_drafts_total,
        );
        push_prom_u64(
            dst,
            b"oflo:spec_decode_num_draft_tokens_total",
            spec.num_draft_tokens_total,
        );
        push_prom_u64(
            dst,
            b"oflo:spec_decode_num_accepted_tokens_total",
            spec.num_accepted_tokens_total,
        );
        for pos in 0..MAX_MTP_K {
            dst.extend_from_slice(b"oflo:spec_decode_num_accepted_tokens_per_pos_total{position=\"");
            push_u64_bytes(dst, pos as u64);
            dst.extend_from_slice(b"\"} ");
            push_u64_bytes(dst, spec.accepted_per_pos[pos]);
            dst.put_u8(b'\n');
        }

        // Backward-compatible llamacpp:* counters parsed by jstack-router & Oflo.exe LanStatsServer.
        push_prom_u64(dst, b"llamacpp:prompt_tokens_total", prompt_toks);
        push_prom_fixed(
            dst,
            b"llamacpp:prompt_seconds_total",
            prompt_us,
            1_000_000,
            6,
        );
        push_prom_u64(dst, b"llamacpp:tokens_predicted_total", pred_toks);
        push_prom_fixed(
            dst,
            b"llamacpp:tokens_predicted_seconds_total",
            pred_us,
            1_000_000,
            6,
        );
        push_prom_u64(dst, b"llamacpp:requests_processing", req_proc);
        push_prom_u64(dst, b"llamacpp:moe_cache_hits_total", moe_hits);
        push_prom_u64(dst, b"llamacpp:moe_cache_misses_total", moe_misses);
        push_prom_u64(dst, b"llamacpp:moe_cache_bytes_uploaded_total", moe_up);
        push_prom_u64(dst, b"llamacpp:moe_cache_dio_bytes_total", moe_dio);
        push_prom_u64(
            dst,
            b"llamacpp:spec_decode_num_drafts_total",
            spec.num_drafts_total,
        );
        push_prom_u64(
            dst,
            b"llamacpp:spec_decode_num_draft_tokens_total",
            spec.num_draft_tokens_total,
        );
        push_prom_u64(
            dst,
            b"llamacpp:spec_decode_num_accepted_tokens_total",
            spec.num_accepted_tokens_total,
        );
        for pos in 0..MAX_MTP_K {
            dst.extend_from_slice(
                b"llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\"",
            );
            push_u64_bytes(dst, pos as u64);
            dst.extend_from_slice(b"\"} ");
            push_u64_bytes(dst, spec.accepted_per_pos[pos]);
            dst.put_u8(b'\n');
        }
    }

    /// Renders Prometheus text directly to a single pre-sized [`Bytes`] buffer (zero UTF-8 re-check).
    pub fn render_prometheus_bytes(&self) -> Bytes {
        let mut buf = BytesMut::with_capacity(PROMETHEUS_RENDER_CAP);
        self.render_prometheus_into(&mut buf);
        buf.freeze()
    }

    /// Formats Prometheus text exposition containing BOTH native `oflo:*` counters AND
    /// backward-compatible `llamacpp:*` aliases read by Oflo v7 `jstack-router` and `Oflo.exe`.
    pub fn render_prometheus(&self) -> String {
        let bytes = self.render_prometheus_bytes();
        String::from_utf8(bytes.to_vec()).unwrap_or_default()
    }
}

/// RAII guard tracking active in-flight generation requests (including dropped SSE streams).
struct ActiveRequestGuard {
    telemetry: Arc<EngineTelemetry>,
}

impl ActiveRequestGuard {
    #[inline]
    fn enter(telemetry: Arc<EngineTelemetry>) -> Self {
        telemetry
            .requests_processing
            .fetch_add(1, Ordering::Relaxed);
        telemetry.requests_total.fetch_add(1, Ordering::Relaxed);
        Self { telemetry }
    }
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        self.telemetry
            .requests_processing
            .fetch_sub(1, Ordering::Relaxed);
    }
}

/// Request handed from the HTTP layer to [`HttpEngineBackend`].
#[derive(Debug, Clone)]
pub struct GenerationRequest {
    pub prompt: String,
    pub already_has_bos: bool,
    pub max_tokens: usize,
    pub sampler: SamplerConfig,
    pub stream: bool,
}

/// Single streamed generation event produced by [`HttpEngineBackend`].
#[derive(Debug, Clone)]
pub enum GenerationEvent {
    Token {
        token_id: u32,
        text: String,
    },
    Done {
        finish_reason: String,
        prompt_tokens: usize,
        cached_prompt_tokens: usize,
        completion_tokens: usize,
        prompt_ms: f64,
        predicted_ms: f64,
    },
    Error(String),
}

/// Backend contract implemented by `OfloEngine` for [`build_http_router`].
pub trait HttpEngineBackend: Send + Sync + 'static {
    fn model_id(&self) -> String;
    fn is_ready(&self) -> bool;
    fn telemetry(&self) -> Arc<EngineTelemetry>;
    fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<u32>, String>;
    fn detokenize(&self, tokens: &[u32]) -> Result<String, String>;
    fn format_chat(&self, messages: &[ChatMessage]) -> String;
    fn format_chat_with_options(
        &self,
        messages: &[ChatMessage],
        _enable_thinking: Option<bool>,
    ) -> oflo_gguf::FormattedPrompt {
        oflo_gguf::FormattedPrompt {
            text: self.format_chat(messages),
            already_has_bos: false,
        }
    }
    fn eog_tokens(&self) -> Vec<u32> {
        Vec::new()
    }
    fn start_generation(&self, req: GenerationRequest) -> mpsc::Receiver<GenerationEvent>;
    fn start_generation_arc(
        self: Arc<Self>,
        req: GenerationRequest,
    ) -> mpsc::Receiver<GenerationEvent> {
        self.start_generation(req)
    }
}

/// Shared Axum state holding the engine backend, explicit readiness gate, and pre-rendered
/// zero-alloc JSON templates for hot utility endpoints (`/health`, `/v1/models`, `/api/tags`).
#[derive(Clone)]
pub struct HttpServerState {
    pub backend: Arc<dyn HttpEngineBackend>,
    pub ready_override: Arc<AtomicBool>,
    model_id_json: Bytes,
    health_ok_body: Bytes,
    ollama_tags_body: Bytes,
}

impl HttpServerState {
    pub fn new(backend: Arc<dyn HttpEngineBackend>) -> Self {
        let init_ready = backend.is_ready();
        let model = backend.model_id();

        let mut model_json = BytesMut::with_capacity(model.len() + 8);
        push_json_escaped_bytes(&mut model_json, &model);
        let model_id_json = model_json.freeze();

        let mut health_buf = BytesMut::with_capacity(model_id_json.len() + 96);
        health_buf
            .extend_from_slice(br#"{"status":"ok","engine":"oflo-engine","version":"8.2.2-test.3","model":"#);
        health_buf.extend_from_slice(&model_id_json);
        health_buf.put_u8(b'}');
        let health_ok_body = health_buf.freeze();

        let mut tags_buf = BytesMut::with_capacity(model_id_json.len() * 2 + 96);
        tags_buf.extend_from_slice(br#"{"models":[{"name":"#);
        tags_buf.extend_from_slice(&model_id_json);
        tags_buf.extend_from_slice(br#","model":"#);
        tags_buf.extend_from_slice(&model_id_json);
        tags_buf.extend_from_slice(br#","details":{"family":"oflo-v8"}}]}"#);
        let ollama_tags_body = tags_buf.freeze();

        Self {
            backend,
            ready_override: Arc::new(AtomicBool::new(init_ready)),
            model_id_json,
            health_ok_body,
            ollama_tags_body,
        }
    }

    pub fn set_ready(&self, ready: bool) {
        self.ready_override.store(ready, Ordering::Release);
    }

    pub fn is_ready(&self) -> bool {
        self.ready_override.load(Ordering::Acquire) && self.backend.is_ready()
    }
}

/// Builds the full OpenAI + Ollama + Prometheus Axum [`Router`].
pub fn build_http_router(state: HttpServerState) -> Router {
    Router::new()
        .route("/health", get(handle_health))
        .route("/metrics", get(handle_metrics))
        .route("/v1/models", get(handle_models))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .route("/v1/completions", post(handle_completions))
        .route("/tokenize", post(handle_tokenize))
        .route("/v1/tokenize", post(handle_tokenize))
        .route("/detokenize", post(handle_detokenize))
        .route("/v1/detokenize", post(handle_detokenize))
        .route("/api/tags", get(handle_ollama_tags))
        .route("/api/chat", post(handle_ollama_chat))
        .route("/api/generate", post(handle_ollama_generate))
        .with_state(state)
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Value,
}

impl ChatMessage {
    pub fn text_content(&self) -> String {
        match &self.content {
            Value::String(s) => s.clone(),
            Value::Array(parts) => parts
                .iter()
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join(""),
            Value::Null => String::new(),
            other => other.to_string(),
        }
    }
}

/// Extended OpenAI/Ollama message deserializer supporting multi-turn `tool_calls`, `tool_call_id`,
/// and `name` while converting cleanly into [`ChatMessage`] without breaking its public schema.
#[derive(Debug, Deserialize)]
struct IncomingChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Value,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

impl IncomingChatMessage {
    fn into_chat_message(self) -> ChatMessage {
        let base_text = match &self.content {
            Value::String(s) => s.clone(),
            Value::Array(parts) => parts
                .iter()
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join(""),
            Value::Null => String::new(),
            other => other.to_string(),
        };

        if let Some(tcs) = self.tool_calls.filter(|v| !v.is_empty()) {
            let mut rendered = base_text;
            for tc in tcs {
                let func = tc.get("function");
                let name = func
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let args = match func.and_then(|f| f.get("arguments")) {
                    Some(Value::String(s)) => s.clone(),
                    Some(v) => v.to_string(),
                    None => "{}".to_string(),
                };
                if !rendered.is_empty() {
                    rendered.push('\n');
                }
                rendered.push_str("<tool_call>\n{\"name\":");
                let mut tmp = BytesMut::with_capacity(name.len() + 4);
                push_json_escaped_bytes(&mut tmp, name);
                rendered.push_str(std::str::from_utf8(&tmp).unwrap_or("\"\""));
                rendered.push_str(",\"arguments\":");
                rendered.push_str(&args);
                rendered.push_str("}\n</tool_call>");
            }
            return ChatMessage {
                role: self.role,
                content: Value::String(rendered),
            };
        }

        if self.role == "tool" && (self.tool_call_id.is_some() || self.name.is_some()) {
            let mut rendered = String::with_capacity(base_text.len() + 48);
            rendered.push_str("<tool_response>");
            if let Some(ref name) = self.name {
                rendered.push_str(name);
                rendered.push_str(": ");
            }
            rendered.push_str(&base_text);
            rendered.push_str("</tool_response>");
            return ChatMessage {
                role: self.role,
                content: Value::String(rendered),
            };
        }

        ChatMessage {
            role: self.role,
            content: self.content,
        }
    }
}

#[derive(Debug, Deserialize)]
struct ChatCompletionsRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    messages: Vec<IncomingChatMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repeat_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
    #[serde(default)]
    enable_thinking: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct CompletionsRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    prompt: Value,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repeat_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stop: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct TokenizeRequest {
    #[serde(default)]
    content: String,
    #[serde(default)]
    text: String,
    #[serde(default)]
    add_special: bool,
}

#[derive(Debug, Deserialize)]
struct DetokenizeRequest {
    #[serde(default)]
    tokens: Vec<u32>,
}

#[derive(Debug, Default, Deserialize)]
struct OllamaOptions {
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repeat_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    num_predict: Option<i64>,
    #[serde(default)]
    stop: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct OllamaChatRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    messages: Vec<IncomingChatMessage>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    think: Option<bool>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    options: Option<OllamaOptions>,
}

#[derive(Debug, Deserialize)]
struct OllamaGenerateRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    system: Option<String>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    options: Option<OllamaOptions>,
}

// ============================================================================
// Low-level zero-alloc formatting primitives (stack buffers -> BytesMut)
// ============================================================================

#[inline]
fn unix_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[inline]
fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Formats a UTC millisecond timestamp as RFC-3339 (`YYYY-MM-DDTHH:MM:SS.mmmZ`) into a stack array.
fn format_unix_millis_rfc3339(unix_ms: u64) -> [u8; 24] {
    let secs = (unix_ms / 1000) as i64;
    let millis = (unix_ms % 1000) as u32;
    let days = secs.div_euclid(86_400);
    let secs_of_day = secs.rem_euclid(86_400) as u32;
    let hour = secs_of_day / 3600;
    let minute = (secs_of_day % 3600) / 60;
    let second = secs_of_day % 60;

    // Howard Hinnant's civil_from_days (days since 1970-01-01).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let year = (if m <= 2 { y + 1 } else { y }).clamp(0, 9999) as u32;

    let mut out = [0u8; 24];
    out[0] = b'0' + ((year / 1000) % 10) as u8;
    out[1] = b'0' + ((year / 100) % 10) as u8;
    out[2] = b'0' + ((year / 10) % 10) as u8;
    out[3] = b'0' + (year % 10) as u8;
    out[4] = b'-';
    out[5] = b'0' + ((m / 10) % 10) as u8;
    out[6] = b'0' + (m % 10) as u8;
    out[7] = b'-';
    out[8] = b'0' + ((d / 10) % 10) as u8;
    out[9] = b'0' + (d % 10) as u8;
    out[10] = b'T';
    out[11] = b'0' + ((hour / 10) % 10) as u8;
    out[12] = b'0' + (hour % 10) as u8;
    out[13] = b':';
    out[14] = b'0' + ((minute / 10) % 10) as u8;
    out[15] = b'0' + (minute % 10) as u8;
    out[16] = b':';
    out[17] = b'0' + ((second / 10) % 10) as u8;
    out[18] = b'0' + (second % 10) as u8;
    out[19] = b'.';
    out[20] = b'0' + ((millis / 100) % 10) as u8;
    out[21] = b'0' + ((millis / 10) % 10) as u8;
    out[22] = b'0' + (millis % 10) as u8;
    out[23] = b'Z';
    out
}

/// Writes an unsigned 64-bit integer in base-10 directly into `dst` via a stack buffer.
#[inline]
fn push_u64_bytes(dst: &mut BytesMut, mut v: u64) {
    if v == 0 {
        dst.put_u8(b'0');
        return;
    }
    let mut tmp = [0u8; 20];
    let mut pos = tmp.len();
    while v > 0 {
        pos -= 1;
        tmp[pos] = b'0' + (v % 10) as u8;
        v /= 10;
    }
    dst.extend_from_slice(&tmp[pos..]);
}

/// Writes fixed-point `num / scale` with exact `frac_digits` decimal places (no float formatting).
#[inline]
fn push_fixed_u64_bytes(dst: &mut BytesMut, num: u64, scale: u64, frac_digits: usize) {
    let whole = num / scale;
    let mut frac = num % scale;
    push_u64_bytes(dst, whole);
    dst.put_u8(b'.');
    let mut tmp = [b'0'; 9];
    let n = frac_digits.min(tmp.len());
    for i in (0..n).rev() {
        tmp[i] = b'0' + (frac % 10) as u8;
        frac /= 10;
    }
    dst.extend_from_slice(&tmp[..n]);
}

/// Writes a non-negative `f64` millisecond timing with 3 fractional digits directly into `dst`.
#[inline]
fn push_ms_f64_bytes(dst: &mut BytesMut, ms: f64) {
    if !ms.is_finite() || ms <= 0.0 {
        dst.extend_from_slice(b"0.000");
        return;
    }
    let scaled = (ms * 1000.0).round() as u64;
    push_fixed_u64_bytes(dst, scaled, 1000, 3);
}

#[inline]
fn push_prom_u64(dst: &mut BytesMut, name: &[u8], val: u64) {
    dst.extend_from_slice(name);
    dst.put_u8(b' ');
    push_u64_bytes(dst, val);
    dst.put_u8(b'\n');
}

#[inline]
fn push_prom_fixed(dst: &mut BytesMut, name: &[u8], num: u64, scale: u64, frac_digits: usize) {
    dst.extend_from_slice(name);
    dst.put_u8(b' ');
    push_fixed_u64_bytes(dst, num, scale, frac_digits);
    dst.put_u8(b'\n');
}

/// Appends a JSON-quoted & escaped UTF-8 string directly into `dst` using slice-copying fast path.
#[inline]
fn push_json_escaped_bytes(dst: &mut BytesMut, s: &str) {
    dst.put_u8(b'"');
    let bytes = s.as_bytes();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b < 0x20 || b == b'"' || b == b'\\' {
            if i > start {
                dst.extend_from_slice(&bytes[start..i]);
            }
            match b {
                b'"' => dst.extend_from_slice(br#"\""#),
                b'\\' => dst.extend_from_slice(br#"\\"#),
                b'\n' => dst.extend_from_slice(br#"\n"#),
                b'\r' => dst.extend_from_slice(br#"\r"#),
                b'\t' => dst.extend_from_slice(br#"\t"#),
                0x08 => dst.extend_from_slice(br#"\b"#),
                0x0c => dst.extend_from_slice(br#"\f"#),
                c => {
                    const HEX: &[u8; 16] = b"0123456789abcdef";
                    let esc = [
                        b'\\',
                        b'u',
                        b'0',
                        b'0',
                        HEX[(c >> 4) as usize],
                        HEX[(c & 0x0f) as usize],
                    ];
                    dst.extend_from_slice(&esc);
                }
            }
            start = i + 1;
        }
    }
    if start < bytes.len() {
        dst.extend_from_slice(&bytes[start..]);
    }
    dst.put_u8(b'"');
}

/// Ensures at least `needed` spare bytes exist in the reusable slab before appending a frame.
/// Because previously frozen `Bytes` slices are dropped after Hyper flushes them, `BytesMut::reserve`
/// reclaims the existing 64 KiB buffer in-place in steady state with zero heap allocations.
#[inline]
fn ensure_slab_spare(slab: &mut BytesMut, needed: usize) {
    if slab.capacity().saturating_sub(slab.len()) < needed {
        slab.reserve(needed.max(SSE_SLAB_BYTES));
    }
}

fn next_request_id(prefix: &str, created: u64) -> String {
    let seq = NEXT_REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut buf = BytesMut::with_capacity(prefix.len() + 32);
    buf.extend_from_slice(prefix.as_bytes());
    push_u64_bytes(&mut buf, created);
    buf.put_u8(b'-');
    push_u64_bytes(&mut buf, seq);
    String::from_utf8(buf.to_vec()).unwrap_or_default()
}

fn parse_stop_strings(val: Option<&Value>) -> Vec<String> {
    match val {
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect(),
        _ => Vec::new(),
    }
}

#[inline]
fn extract_enable_thinking(
    top_level: Option<bool>,
    chat_template_kwargs: Option<&Value>,
) -> Option<bool> {
    top_level.or_else(|| {
        chat_template_kwargs
            .and_then(|v| v.get("enable_thinking"))
            .and_then(Value::as_bool)
    })
}

#[inline]
fn merge_eog_tokens(target: &mut Vec<u32>, backend_eog: Vec<u32>) {
    for tok in backend_eog {
        if !target.contains(&tok) {
            target.push(tok);
        }
    }
}

/// Streaming stop-string filter with a zero-overhead fast path when `stop_strings` is empty.
///
/// Buffers trailing partial prefixes of configured stop strings across token boundaries so partial
/// prefixes never leak before stopping, and flushes any non-matching buffered tail cleanly on
/// stream completion (`finish`). Fully UTF-8 char-boundary safe for multi-byte stop strings.
struct StopStringStreamFilter {
    stops: Vec<String>,
    pending: String,
    stopped: bool,
}

impl StopStringStreamFilter {
    fn new(stop_strings: Vec<String>) -> Self {
        let stops: Vec<String> = stop_strings
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
        Self {
            stops,
            pending: String::new(),
            stopped: false,
        }
    }

    #[inline]
    fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Processes a decoded UTF-8 token chunk, invoking `emit` for every safe non-matching slice.
    /// Returns `true` once a stop string has been matched.
    #[inline]
    fn push_text<F>(&mut self, text: &str, mut emit: F) -> bool
    where
        F: FnMut(&str),
    {
        if self.stopped {
            return true;
        }
        if text.is_empty() {
            return false;
        }
        if self.stops.is_empty() {
            emit(text);
            return false;
        }
        self.push_text_slow(text, &mut emit)
    }

    fn push_text_slow<F>(&mut self, text: &str, emit: &mut F) -> bool
    where
        F: FnMut(&str),
    {
        if self.pending.is_empty() {
            if let Some(match_pos) = find_earliest_stop(text, &self.stops) {
                if match_pos > 0 {
                    emit(&text[..match_pos]);
                }
                self.stopped = true;
                return true;
            }
            let safe = safe_prefix_before_any_stop(text, &self.stops);
            if safe > 0 {
                emit(&text[..safe]);
            }
            if safe < text.len() {
                self.pending.push_str(&text[safe..]);
            }
            return false;
        }

        self.pending.push_str(text);
        if let Some(match_pos) = find_earliest_stop(&self.pending, &self.stops) {
            if match_pos > 0 {
                emit(&self.pending[..match_pos]);
            }
            self.pending.clear();
            self.stopped = true;
            return true;
        }
        let safe = safe_prefix_before_any_stop(&self.pending, &self.stops);
        if safe > 0 {
            emit(&self.pending[..safe]);
            self.pending.drain(..safe);
        }
        false
    }

    /// Flushes any buffered non-matching tail at stream completion (no-op if already stopped).
    fn finish<F>(&mut self, mut emit: F)
    where
        F: FnMut(&str),
    {
        if !self.stopped && !self.pending.is_empty() {
            let tail = std::mem::take(&mut self.pending);
            emit(&tail);
        } else {
            self.pending.clear();
        }
    }
}

#[inline]
fn find_earliest_stop(text: &str, stops: &[String]) -> Option<usize> {
    let mut earliest: Option<usize> = None;
    for stop in stops {
        if let Some(pos) = text.find(stop.as_str()) {
            earliest = Some(earliest.map_or(pos, |cur| cur.min(pos)));
        }
    }
    earliest
}

/// Returns the smallest valid UTF-8 byte index `pos <= s.len()` such that `s[pos..]` is a
/// non-empty prefix of at least one stop string in `stops` (or `s.len()` if none).
#[inline]
fn safe_prefix_before_any_stop(s: &str, stops: &[String]) -> usize {
    let bytes = s.as_bytes();
    let mut safe = bytes.len();
    for stop in stops {
        let stop_bytes = stop.as_bytes();
        let max_partial = stop_bytes.len().saturating_sub(1);
        if max_partial == 0 {
            continue;
        }
        let mut search_start = bytes.len().saturating_sub(max_partial);
        while search_start < bytes.len() && !s.is_char_boundary(search_start) {
            search_start += 1;
        }
        let limit = safe.min(bytes.len());
        let mut pos = search_start;
        while pos < limit {
            if s.is_char_boundary(pos)
                && bytes[pos] == stop_bytes[0]
                && stop_bytes.starts_with(&bytes[pos..])
            {
                safe = pos;
                break;
            }
            pos += 1;
        }
    }
    safe
}

fn build_ollama_sampler(opts: Option<&OllamaOptions>) -> (SamplerConfig, usize) {
    let Some(o) = opts else {
        return (SamplerConfig::greedy(), 1024);
    };
    let max_tokens = o
        .num_predict
        .filter(|&n| n > 0)
        .map(|n| (n as usize).min(32_768))
        .unwrap_or(1024);
    let sampler = SamplerConfig {
        temperature: o.temperature.unwrap_or(0.0),
        top_k: o.top_k.unwrap_or(0),
        top_p: o.top_p.unwrap_or(1.0),
        min_p: o.min_p.unwrap_or(0.0),
        repeat_penalty: o.repeat_penalty.unwrap_or(1.0),
        stop_strings: parse_stop_strings(o.stop.as_ref()),
        seed: o.seed.unwrap_or(0x517c_c1b7_2722_0a95),
        ..SamplerConfig::default()
    };
    (sampler, max_tokens)
}

fn should_enable_tool_parsing(tools: Option<&[Value]>, tool_choice: Option<&Value>) -> bool {
    let has_tools = tools.is_some_and(|t| !t.is_empty());
    if !has_tools {
        return false;
    }
    !matches!(tool_choice, Some(Value::String(s)) if s.eq_ignore_ascii_case("none"))
}

/// Converts incoming OpenAI/Ollama messages into [`ChatMessage`]s, injecting tool declarations
/// cleanly when `tools` are provided and not already declared in the system prompt.
fn prepare_chat_messages(
    incoming: Vec<IncomingChatMessage>,
    tools: Option<&[Value]>,
    enable_tools: bool,
) -> Vec<ChatMessage> {
    let mut messages: Vec<ChatMessage> = incoming
        .into_iter()
        .map(IncomingChatMessage::into_chat_message)
        .collect();
    if enable_tools {
        if let Some(tool_defs) = tools {
            let already_has_tool_prompt = messages
                .first()
                .is_some_and(|m| m.role == "system" && m.text_content().contains("<tool_call>"));
            if !already_has_tool_prompt {
                let tools_json = serde_json::to_string(tool_defs).unwrap_or_else(|_| "[]".into());
                let instr = format!(
                    "Available tools (invoke with <tool_call>{{\"name\":\"...\",\"arguments\":{{...}}}}</tool_call>):\n{tools_json}"
                );
                if let Some(first) = messages.first_mut().filter(|m| m.role == "system") {
                    let mut combined = first.text_content();
                    if !combined.is_empty() {
                        combined.push_str("\n\n");
                    }
                    combined.push_str(&instr);
                    first.content = Value::String(combined);
                } else {
                    messages.insert(
                        0,
                        ChatMessage {
                            role: "system".to_string(),
                            content: Value::String(instr),
                        },
                    );
                }
            }
        }
    }
    messages
}

// ============================================================================
// Incremental streaming tool-call parser (OpenAI + Ollama parity)
// ============================================================================

#[derive(Debug, Clone)]
struct ParsedToolCall {
    id: String,
    name: String,
    arguments_json: String,
}

enum ToolStreamAction<'a> {
    Content(&'a str),
    ToolStart {
        index: usize,
        id: &'a str,
        name: &'a str,
    },
    ToolArgsDelta {
        index: usize,
        delta: &'a str,
    },
    ToolComplete {
        index: usize,
        id: &'a str,
        name: &'a str,
        arguments_json: &'a str,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolParserState {
    Normal,
    InToolCall,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolBodyMode {
    Header,
    StreamingArgs {
        depth: usize,
        in_string: bool,
        escape: bool,
    },
    ArgsDone,
    BufferedFallback,
}

/// Zero-overhead incremental parser extracting `<tool_call>...</tool_call>` blocks across arbitrary
/// token boundaries for both OpenAI SSE incremental `delta.tool_calls` and Ollama `message.tool_calls`.
struct ToolCallStreamParser {
    enabled: bool,
    state: ToolParserState,
    body_mode: ToolBodyMode,
    tag_buf: String,
    call_buf: String,
    scan_pos: usize,
    active_id: String,
    active_name: String,
    active_args: String,
    next_index: usize,
    emitted_tool_calls: usize,
}

impl ToolCallStreamParser {
    fn new(enabled: bool) -> Self {
        Self {
            enabled,
            state: ToolParserState::Normal,
            body_mode: ToolBodyMode::Header,
            tag_buf: String::new(),
            call_buf: String::new(),
            scan_pos: 0,
            active_id: String::new(),
            active_name: String::new(),
            active_args: String::new(),
            next_index: 0,
            emitted_tool_calls: 0,
        }
    }

    #[inline]
    fn has_tool_calls(&self) -> bool {
        self.emitted_tool_calls > 0
    }

    /// Processes an incoming token slice. On the hot non-tool fast path, executes a single byte
    /// scan and invokes `emit(Content(text))` with zero copies and zero heap allocations.
    #[inline]
    fn push_text<F>(&mut self, text: &str, mut emit: F)
    where
        F: FnMut(ToolStreamAction<'_>),
    {
        if text.is_empty() {
            return;
        }
        if !self.enabled {
            emit(ToolStreamAction::Content(text));
            return;
        }
        if self.state == ToolParserState::Normal
            && self.tag_buf.is_empty()
            && !text.as_bytes().contains(&b'<')
        {
            emit(ToolStreamAction::Content(text));
            return;
        }
        self.push_text_slow(text, &mut emit);
    }

    fn push_text_slow<F>(&mut self, text: &str, emit: &mut F)
    where
        F: FnMut(ToolStreamAction<'_>),
    {
        let mut rem = text;
        while !rem.is_empty() {
            match self.state {
                ToolParserState::Normal => {
                    if !self.tag_buf.is_empty() {
                        // Combine buffered partial open tag with the minimal needed bytes of `rem`.
                        let need = OPEN_TOOL_TAG.len().saturating_sub(self.tag_buf.len());
                        let take = rem.len().min(need);
                        // Find a valid UTF-8 char boundary >= take (or <= take if ASCII).
                        let take = floor_char_boundary(rem, take);
                        let take = if take == 0 {
                            rem.chars().next().map_or(0, char::len_utf8)
                        } else {
                            take
                        };
                        self.tag_buf.push_str(&rem[..take]);
                        rem = &rem[take..];

                        if self.tag_buf == OPEN_TOOL_TAG {
                            self.tag_buf.clear();
                            self.enter_tool_call();
                            continue;
                        }
                        if OPEN_TOOL_TAG.starts_with(self.tag_buf.as_str()) {
                            continue;
                        }
                        // Mismatch: flush prefix up to any nested partial `<tool_call>` suffix.
                        let combined = std::mem::take(&mut self.tag_buf);
                        let safe = safe_prefix_before_tag(&combined, OPEN_TOOL_TAG);
                        if safe > 0 {
                            emit(ToolStreamAction::Content(&combined[..safe]));
                        }
                        if safe < combined.len() {
                            self.tag_buf.push_str(&combined[safe..]);
                        }
                    } else if let Some(open_pos) = rem.find(OPEN_TOOL_TAG) {
                        if open_pos > 0 {
                            emit(ToolStreamAction::Content(&rem[..open_pos]));
                        }
                        rem = &rem[open_pos + OPEN_TOOL_TAG.len()..];
                        self.enter_tool_call();
                    } else {
                        let safe = safe_prefix_before_tag(rem, OPEN_TOOL_TAG);
                        if safe > 0 {
                            emit(ToolStreamAction::Content(&rem[..safe]));
                        }
                        if safe < rem.len() {
                            self.tag_buf.push_str(&rem[safe..]);
                        }
                        break;
                    }
                }
                ToolParserState::InToolCall => {
                    self.call_buf.push_str(rem);
                    rem = "";
                    let leftover = self.advance_in_tool_call(emit);
                    if !leftover.is_empty() {
                        // Process trailing bytes after `</tool_call>` in `Normal` mode.
                        self.push_text_slow(&leftover, emit);
                    }
                }
            }
        }
    }

    fn enter_tool_call(&mut self) {
        self.state = ToolParserState::InToolCall;
        self.body_mode = ToolBodyMode::Header;
        self.call_buf.clear();
        self.scan_pos = 0;
        self.active_id.clear();
        self.active_name.clear();
        self.active_args.clear();
    }

    /// Advances incremental parsing of `self.call_buf`. Returns any bytes trailing `</tool_call>`.
    fn advance_in_tool_call<F>(&mut self, emit: &mut F) -> String
    where
        F: FnMut(ToolStreamAction<'_>),
    {
        // Determine whether a closing `</tool_call>` is present outside an active JSON string.
        let close_pos = self.find_tool_close_tag();
        let safe_end = match close_pos {
            Some(pos) => pos,
            None => safe_prefix_before_tag(&self.call_buf, CLOSE_TOOL_TAG),
        };

        if self.body_mode == ToolBodyMode::Header {
            let trimmed_start = self.call_buf[..safe_end]
                .bytes()
                .position(|b| !b.is_ascii_whitespace());
            if let Some(first_idx) = trimmed_start {
                let first_byte = self.call_buf.as_bytes()[first_idx];
                if first_byte == b'<' {
                    // Qwen XML `<function=name><parameter=k>v</parameter></function>` format.
                    self.body_mode = ToolBodyMode::BufferedFallback;
                } else if first_byte == b'{' {
                    if let Some((name, args_offset, args_first_byte)) =
                        try_locate_json_tool_header(&self.call_buf[first_idx..safe_end])
                    {
                        if args_first_byte == b'{' || args_first_byte == b'[' {
                            let idx = self.next_index;
                            self.active_id = format!("call_oflo_{idx}");
                            self.active_name = name;
                            self.active_args.clear();
                            self.emitted_tool_calls += 1;
                            emit(ToolStreamAction::ToolStart {
                                index: idx,
                                id: &self.active_id,
                                name: &self.active_name,
                            });
                            self.scan_pos = first_idx + args_offset;
                            self.body_mode = ToolBodyMode::StreamingArgs {
                                depth: 0,
                                in_string: false,
                                escape: false,
                            };
                        } else {
                            // String-encoded or primitive arguments: parse cleanly on close tag.
                            self.body_mode = ToolBodyMode::BufferedFallback;
                        }
                    }
                } else {
                    self.body_mode = ToolBodyMode::BufferedFallback;
                }
            }
        }

        if let ToolBodyMode::StreamingArgs {
            mut depth,
            mut in_string,
            mut escape,
        } = self.body_mode
        {
            if self.scan_pos < safe_end {
                let bytes = self.call_buf.as_bytes();
                let start = self.scan_pos;
                let mut end = safe_end;
                let mut completed = false;
                for (i, &b) in bytes.iter().enumerate().take(safe_end).skip(start) {
                    if in_string {
                        if escape {
                            escape = false;
                        } else if b == b'\\' {
                            escape = true;
                        } else if b == b'"' {
                            in_string = false;
                        }
                    } else {
                        match b {
                            b'"' => in_string = true,
                            b'{' | b'[' => depth += 1,
                            b'}' | b']' => {
                                depth = depth.saturating_sub(1);
                                if depth == 0 {
                                    end = i + 1;
                                    completed = true;
                                    break;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                if end > start {
                    let delta = &self.call_buf[start..end];
                    self.active_args.push_str(delta);
                    emit(ToolStreamAction::ToolArgsDelta {
                        index: self.next_index,
                        delta,
                    });
                    self.scan_pos = end;
                }
                if completed {
                    self.body_mode = ToolBodyMode::ArgsDone;
                } else {
                    self.body_mode = ToolBodyMode::StreamingArgs {
                        depth,
                        in_string,
                        escape,
                    };
                }
            }
        }

        // Re-check for closing tag in case `StreamingArgs` just transitioned to `ArgsDone`.
        let close_pos = self.find_tool_close_tag();
        if let Some(pos) = close_pos {
            let body = self.call_buf[..pos].to_string();
            let trailing = self.call_buf[pos + CLOSE_TOOL_TAG.len()..].to_string();
            self.finish_current_tool_call(&body, emit);
            self.state = ToolParserState::Normal;
            self.body_mode = ToolBodyMode::Header;
            self.call_buf.clear();
            self.scan_pos = 0;
            return trailing;
        }
        String::new()
    }

    fn find_tool_close_tag(&self) -> Option<usize> {
        match self.body_mode {
            ToolBodyMode::StreamingArgs {
                depth, in_string, ..
            } if in_string || depth > 0 => {
                // Only look past `scan_pos`; avoid cutting off a literal `</tool_call>` inside a JSON string.
                let mut d = depth;
                let mut in_str = in_string;
                let mut esc = false;
                let bytes = self.call_buf.as_bytes();
                for (i, &b) in bytes.iter().enumerate().skip(self.scan_pos) {
                    if in_str {
                        if esc {
                            esc = false;
                        } else if b == b'\\' {
                            esc = true;
                        } else if b == b'"' {
                            in_str = false;
                        }
                    } else {
                        match b {
                            b'"' => in_str = true,
                            b'{' | b'[' => d += 1,
                            b'}' | b']' => d = d.saturating_sub(1),
                            b'<' if d == 0
                                && self.call_buf[i..].starts_with(CLOSE_TOOL_TAG) =>
                            {
                                return Some(i);
                            }
                            _ => {}
                        }
                    }
                }
                None
            }
            _ => self.call_buf.find(CLOSE_TOOL_TAG),
        }
    }

    fn finish_current_tool_call<F>(&mut self, raw_body: &str, emit: &mut F)
    where
        F: FnMut(ToolStreamAction<'_>),
    {
        match self.body_mode {
            ToolBodyMode::ArgsDone => {
                let idx = self.next_index;
                self.next_index += 1;
                emit(ToolStreamAction::ToolComplete {
                    index: idx,
                    id: &self.active_id,
                    name: &self.active_name,
                    arguments_json: &self.active_args,
                });
            }
            ToolBodyMode::StreamingArgs { .. } => {
                // Streamed partial args; finalize whatever was accumulated cleanly.
                let idx = self.next_index;
                self.next_index += 1;
                let args = if self.active_args.is_empty() {
                    "{}"
                } else {
                    self.active_args.as_str()
                };
                emit(ToolStreamAction::ToolComplete {
                    index: idx,
                    id: &self.active_id,
                    name: &self.active_name,
                    arguments_json: args,
                });
            }
            ToolBodyMode::Header | ToolBodyMode::BufferedFallback => {
                if let Some((name, args_json)) = parse_tool_call_body(raw_body) {
                    let idx = self.next_index;
                    self.next_index += 1;
                    self.emitted_tool_calls += 1;
                    let id = format!("call_oflo_{idx}");
                    emit(ToolStreamAction::ToolStart {
                        index: idx,
                        id: &id,
                        name: &name,
                    });
                    emit(ToolStreamAction::ToolArgsDelta {
                        index: idx,
                        delta: &args_json,
                    });
                    emit(ToolStreamAction::ToolComplete {
                        index: idx,
                        id: &id,
                        name: &name,
                        arguments_json: &args_json,
                    });
                } else if !raw_body.is_empty() {
                    // Unparseable block: preserve raw text so no model output is lost.
                    let mut fallback = String::with_capacity(
                        OPEN_TOOL_TAG.len() + raw_body.len() + CLOSE_TOOL_TAG.len(),
                    );
                    fallback.push_str(OPEN_TOOL_TAG);
                    fallback.push_str(raw_body);
                    fallback.push_str(CLOSE_TOOL_TAG);
                    emit(ToolStreamAction::Content(&fallback));
                }
            }
        }
    }

    /// Flushes any buffered partial tags or unclosed tool call at end-of-stream.
    fn finish<F>(&mut self, mut emit: F)
    where
        F: FnMut(ToolStreamAction<'_>),
    {
        if !self.tag_buf.is_empty() {
            let leftover = std::mem::take(&mut self.tag_buf);
            emit(ToolStreamAction::Content(&leftover));
        }
        if self.state == ToolParserState::InToolCall {
            let body = std::mem::take(&mut self.call_buf);
            if self.body_mode == ToolBodyMode::ArgsDone
                || matches!(self.body_mode, ToolBodyMode::StreamingArgs { .. })
            {
                self.finish_current_tool_call(&body, &mut emit);
            } else if let Some((name, args_json)) = parse_tool_call_body(&body) {
                let idx = self.next_index;
                self.next_index += 1;
                self.emitted_tool_calls += 1;
                let id = format!("call_oflo_{idx}");
                emit(ToolStreamAction::ToolStart {
                    index: idx,
                    id: &id,
                    name: &name,
                });
                emit(ToolStreamAction::ToolArgsDelta {
                    index: idx,
                    delta: &args_json,
                });
                emit(ToolStreamAction::ToolComplete {
                    index: idx,
                    id: &id,
                    name: &name,
                    arguments_json: &args_json,
                });
            } else {
                let mut raw = String::with_capacity(OPEN_TOOL_TAG.len() + body.len());
                raw.push_str(OPEN_TOOL_TAG);
                raw.push_str(&body);
                emit(ToolStreamAction::Content(&raw));
            }
            self.state = ToolParserState::Normal;
        }
    }
}

/// Returns the largest byte index `k <= s.len()` such that no non-empty suffix `s[k..]`
/// is a prefix of `tag` (where `tag` is ASCII starting with `'<'`).
#[inline]
fn safe_prefix_before_tag(s: &str, tag: &str) -> usize {
    let bytes = s.as_bytes();
    let tag_bytes = tag.as_bytes();
    let max_partial = tag_bytes.len().saturating_sub(1);
    let search_start = bytes.len().saturating_sub(max_partial);
    for pos in search_start..bytes.len() {
        if bytes[pos] == tag_bytes[0] && tag_bytes.starts_with(&bytes[pos..]) {
            return pos;
        }
    }
    bytes.len()
}

#[inline]
fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

/// Parses a JSON string literal starting at `bytes[pos] == b'"'`, returning `(unescaped, next_pos)`.
fn parse_json_string_at(s: &str, pos: usize) -> Option<(String, usize)> {
    let bytes = s.as_bytes();
    if bytes.get(pos) != Some(&b'"') {
        return None;
    }
    let mut i = pos + 1;
    let mut has_escape = false;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => {
                has_escape = true;
                i += 2;
            }
            b'"' => {
                let raw = &s[pos..=i];
                if !has_escape {
                    return Some((s[pos + 1..i].to_string(), i + 1));
                }
                let decoded = serde_json::from_str::<String>(raw).ok()?;
                return Some((decoded, i + 1));
            }
            _ => i += 1,
        }
    }
    None
}

/// Scans a streaming JSON tool-call header (`{"name":"...","arguments":{...`) for the function
/// name and the byte offset + opening byte of the `arguments`/`parameters` value.
fn try_locate_json_tool_header(s: &str) -> Option<(String, usize, u8)> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'{') {
        return None;
    }
    let mut i = 1usize;
    let mut found_name: Option<String> = None;

    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'"' {
            return None;
        }
        let (key, next_i) = parse_json_string_at(s, i)?;
        i = next_i;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if bytes.get(i) != Some(&b':') {
            return None;
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            return None;
        }

        if key == "name" {
            let (name, after_name) = parse_json_string_at(s, i)?;
            found_name = Some(name);
            i = after_name;
        } else if key == "arguments" || key == "parameters" {
            let name = found_name?;
            return Some((name, i, bytes[i]));
        } else {
            // Skip unknown simple header key (e.g. `"id"` or `"type"`).
            if bytes[i] == b'"' {
                let (_, after_val) = parse_json_string_at(s, i)?;
                i = after_val;
            } else {
                return None;
            }
        }
    }
    None
}

/// Parses a complete `<tool_call>` body in either JSON (`{"name":...,"arguments":...}`) or
/// Qwen XML (`<function=name><parameter=k>v</parameter></function>`) format.
fn parse_tool_call_body(raw: &str) -> Option<(String, String)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.starts_with('{') {
        let val: Value = serde_json::from_str(trimmed).ok()?;
        let name = val.get("name")?.as_str()?.to_string();
        let args_val = val.get("arguments").or_else(|| val.get("parameters"));
        let args_json = match args_val {
            Some(Value::String(s)) => s.clone(),
            Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
            None => "{}".to_string(),
        };
        return Some((name, args_json));
    }
    // Qwen XML format: `<function=NAME><parameter=KEY>VALUE</parameter></function>`
    if let Some(after_fn) = trimmed.strip_prefix("<function=") {
        let gt = after_fn.find('>')?;
        let name = after_fn[..gt].trim().to_string();
        if name.is_empty() {
            return None;
        }
        let body = &after_fn[gt + 1..];
        let body = body.split("</function>").next().unwrap_or(body);
        let mut map = serde_json::Map::new();
        let mut cur = body;
        while let Some(p_start) = cur.find("<parameter=") {
            let after_p = &cur[p_start + "<parameter=".len()..];
            let Some(p_gt) = after_p.find('>') else {
                break;
            };
            let key = after_p[..p_gt].trim().to_string();
            let val_rest = &after_p[p_gt + 1..];
            let (raw_val, next_cur) = match val_rest.find("</parameter>") {
                Some(end) => (&val_rest[..end], &val_rest[end + "</parameter>".len()..]),
                None => (val_rest, ""),
            };
            let val_trimmed = raw_val.trim();
            let parsed_val = serde_json::from_str::<Value>(val_trimmed)
                .unwrap_or_else(|_| Value::String(val_trimmed.to_string()));
            map.insert(key, parsed_val);
            cur = next_cur;
        }
        let args_json = serde_json::to_string(&Value::Object(map)).unwrap_or_else(|_| "{}".into());
        return Some((name, args_json));
    }
    None
}

// ============================================================================
// Zero-alloc pre-sized SSE & NDJSON serializers (OpenAI + Ollama)
// ============================================================================

/// Completion summary passed to SSE/NDJSON finalizers.
#[derive(Debug, Clone, Copy)]
struct DoneStats<'a> {
    finish_reason: &'a str,
    prompt_tokens: usize,
    cached_prompt_tokens: usize,
    completion_tokens: usize,
    prompt_ms: f64,
    predicted_ms: f64,
}

/// Pre-computed per-request SSE envelope for `/v1/chat/completions` so every steady-state token
/// frames with three slice copies and zero heap allocations.
struct OpenAiChatSseTemplate {
    first_content_prefix: Bytes,
    content_prefix: Bytes,
    delta_prefix: Bytes,
    usage_prefix: Bytes,
}

impl OpenAiChatSseTemplate {
    fn new(req_id: &str, created: u64, model: &str) -> Self {
        let mut header_base = BytesMut::with_capacity(req_id.len() + model.len() + 96);
        header_base.extend_from_slice(br#"data: {"id":"#);
        push_json_escaped_bytes(&mut header_base, req_id);
        header_base.extend_from_slice(br#","object":"chat.completion.chunk","created":"#);
        push_u64_bytes(&mut header_base, created);
        header_base.extend_from_slice(br#","model":"#);
        push_json_escaped_bytes(&mut header_base, model);

        let mut first_content = BytesMut::with_capacity(header_base.len() + 64);
        first_content.extend_from_slice(&header_base);
        first_content
            .extend_from_slice(br#","choices":[{"index":0,"delta":{"role":"assistant","content":"#);

        let mut content = BytesMut::with_capacity(header_base.len() + 48);
        content.extend_from_slice(&header_base);
        content.extend_from_slice(br#","choices":[{"index":0,"delta":{"content":"#);

        let mut delta = BytesMut::with_capacity(header_base.len() + 36);
        delta.extend_from_slice(&header_base);
        delta.extend_from_slice(br#","choices":[{"index":0,"delta":{"#);

        let mut usage = BytesMut::with_capacity(header_base.len() + 32);
        usage.extend_from_slice(&header_base);
        usage.extend_from_slice(br#","choices":[],"usage":{"prompt_tokens":"#);

        Self {
            first_content_prefix: first_content.freeze(),
            content_prefix: content.freeze(),
            delta_prefix: delta.freeze(),
            usage_prefix: usage.freeze(),
        }
    }

    #[inline]
    fn write_content_delta(&self, slab: &mut BytesMut, text: &str, include_role: bool) {
        let prefix = if include_role {
            &self.first_content_prefix
        } else {
            &self.content_prefix
        };
        let est = prefix.len() + text.len().saturating_mul(6) + 40;
        ensure_slab_spare(slab, est);
        slab.extend_from_slice(prefix);
        push_json_escaped_bytes(slab, text);
        slab.extend_from_slice(br#"},"finish_reason":null}]}"#);
        slab.extend_from_slice(b"\n\n");
    }

    fn write_tool_start(
        &self,
        slab: &mut BytesMut,
        index: usize,
        id: &str,
        name: &str,
        include_role: bool,
    ) {
        let est = self.delta_prefix.len() + id.len() + name.len() * 2 + 128;
        ensure_slab_spare(slab, est);
        slab.extend_from_slice(&self.delta_prefix);
        if include_role {
            slab.extend_from_slice(br#""role":"assistant","#);
        }
        slab.extend_from_slice(br#""tool_calls":[{"index":"#);
        push_u64_bytes(slab, index as u64);
        slab.extend_from_slice(br#","id":"#);
        push_json_escaped_bytes(slab, id);
        slab.extend_from_slice(br#","type":"function","function":{"name":"#);
        push_json_escaped_bytes(slab, name);
        slab.extend_from_slice(br#","arguments":""}}]},"finish_reason":null}]}"#);
        slab.extend_from_slice(b"\n\n");
    }

    fn write_tool_args_delta(&self, slab: &mut BytesMut, index: usize, delta: &str) {
        let est = self.delta_prefix.len() + delta.len().saturating_mul(6) + 96;
        ensure_slab_spare(slab, est);
        slab.extend_from_slice(&self.delta_prefix);
        slab.extend_from_slice(br#""tool_calls":[{"index":"#);
        push_u64_bytes(slab, index as u64);
        slab.extend_from_slice(br#","function":{"arguments":"#);
        push_json_escaped_bytes(slab, delta);
        slab.extend_from_slice(br#"}}]},"finish_reason":null}]}"#);
        slab.extend_from_slice(b"\n\n");
    }

    fn write_done(&self, slab: &mut BytesMut, stats: DoneStats<'_>) {
        let est =
            self.delta_prefix.len() + self.usage_prefix.len() + stats.finish_reason.len() + 256;
        ensure_slab_spare(slab, est);

        // Final choice delta carrying finish_reason.
        slab.extend_from_slice(&self.delta_prefix);
        slab.extend_from_slice(br#"},"finish_reason":"#);
        push_json_escaped_bytes(slab, stats.finish_reason);
        slab.extend_from_slice(b"}]}\n\n");

        // Usage + timings chunk followed by `[DONE]`.
        slab.extend_from_slice(&self.usage_prefix);
        push_u64_bytes(slab, stats.prompt_tokens as u64);
        slab.extend_from_slice(br#","completion_tokens":"#);
        push_u64_bytes(slab, stats.completion_tokens as u64);
        slab.extend_from_slice(br#","total_tokens":"#);
        push_u64_bytes(
            slab,
            (stats.prompt_tokens + stats.completion_tokens) as u64,
        );
        slab.extend_from_slice(br#"},"timings":{"cache_n":"#);
        push_u64_bytes(slab, stats.cached_prompt_tokens as u64);
        slab.extend_from_slice(br#","prompt_n":"#);
        push_u64_bytes(
            slab,
            stats
                .prompt_tokens
                .saturating_sub(stats.cached_prompt_tokens) as u64,
        );
        slab.extend_from_slice(br#","prompt_ms":"#);
        push_ms_f64_bytes(slab, stats.prompt_ms);
        slab.extend_from_slice(br#","predicted_n":"#);
        push_u64_bytes(slab, stats.completion_tokens as u64);
        slab.extend_from_slice(br#","predicted_ms":"#);
        push_ms_f64_bytes(slab, stats.predicted_ms);
        slab.extend_from_slice(b"}}\n\ndata: [DONE]\n\n");
    }

    fn write_error(slab: &mut BytesMut, err: &str) {
        ensure_slab_spare(slab, err.len().saturating_mul(6) + 48);
        slab.extend_from_slice(br#"data: {"error":"#);
        push_json_escaped_bytes(slab, err);
        slab.extend_from_slice(b"}\n\ndata: [DONE]\n\n");
    }
}

/// Pre-computed per-request SSE envelope for `/v1/completions`.
struct OpenAiCompletionSseTemplate {
    text_prefix: Bytes,
    usage_prefix: Bytes,
}

impl OpenAiCompletionSseTemplate {
    fn new(req_id: &str, created: u64, model: &str) -> Self {
        let mut header_base = BytesMut::with_capacity(req_id.len() + model.len() + 96);
        header_base.extend_from_slice(br#"data: {"id":"#);
        push_json_escaped_bytes(&mut header_base, req_id);
        header_base.extend_from_slice(br#","object":"text_completion","created":"#);
        push_u64_bytes(&mut header_base, created);
        header_base.extend_from_slice(br#","model":"#);
        push_json_escaped_bytes(&mut header_base, model);

        let mut text = BytesMut::with_capacity(header_base.len() + 36);
        text.extend_from_slice(&header_base);
        text.extend_from_slice(br#","choices":[{"index":0,"text":"#);

        let mut usage = BytesMut::with_capacity(header_base.len() + 36);
        usage.extend_from_slice(&header_base);
        usage.extend_from_slice(br#","choices":[],"usage":{"prompt_tokens":"#);

        Self {
            text_prefix: text.freeze(),
            usage_prefix: usage.freeze(),
        }
    }

    #[inline]
    fn write_text_delta(&self, slab: &mut BytesMut, text: &str) {
        let est = self.text_prefix.len() + text.len().saturating_mul(6) + 48;
        ensure_slab_spare(slab, est);
        slab.extend_from_slice(&self.text_prefix);
        push_json_escaped_bytes(slab, text);
        slab.extend_from_slice(br#","logprobs":null,"finish_reason":null}]}"#);
        slab.extend_from_slice(b"\n\n");
    }

    fn write_done(&self, slab: &mut BytesMut, stats: DoneStats<'_>) {
        let est =
            self.text_prefix.len() + self.usage_prefix.len() + stats.finish_reason.len() + 256;
        ensure_slab_spare(slab, est);

        slab.extend_from_slice(&self.text_prefix);
        slab.extend_from_slice(br#""","logprobs":null,"finish_reason":"#);
        push_json_escaped_bytes(slab, stats.finish_reason);
        slab.extend_from_slice(b"}]}\n\n");

        slab.extend_from_slice(&self.usage_prefix);
        push_u64_bytes(slab, stats.prompt_tokens as u64);
        slab.extend_from_slice(br#","completion_tokens":"#);
        push_u64_bytes(slab, stats.completion_tokens as u64);
        slab.extend_from_slice(br#","total_tokens":"#);
        push_u64_bytes(
            slab,
            (stats.prompt_tokens + stats.completion_tokens) as u64,
        );
        slab.extend_from_slice(br#"},"timings":{"cache_n":"#);
        push_u64_bytes(slab, stats.cached_prompt_tokens as u64);
        slab.extend_from_slice(br#","prompt_n":"#);
        push_u64_bytes(
            slab,
            stats
                .prompt_tokens
                .saturating_sub(stats.cached_prompt_tokens) as u64,
        );
        slab.extend_from_slice(br#","prompt_ms":"#);
        push_ms_f64_bytes(slab, stats.prompt_ms);
        slab.extend_from_slice(br#","predicted_n":"#);
        push_u64_bytes(slab, stats.completion_tokens as u64);
        slab.extend_from_slice(br#","predicted_ms":"#);
        push_ms_f64_bytes(slab, stats.predicted_ms);
        slab.extend_from_slice(b"}}\n\ndata: [DONE]\n\n");
    }
}

/// Pre-computed per-request NDJSON envelope for Ollama `/api/chat` and `/api/generate`.
struct OllamaNdjsonTemplate {
    is_generate: bool,
    header_prefix: Bytes,
    token_prefix: Bytes,
}

impl OllamaNdjsonTemplate {
    fn new(model: &str, created_at: &[u8; 24], is_generate: bool) -> Self {
        let mut header = BytesMut::with_capacity(model.len() + 64);
        header.extend_from_slice(br#"{"model":"#);
        push_json_escaped_bytes(&mut header, model);
        header.extend_from_slice(br#","created_at":""#);
        header.extend_from_slice(created_at);
        header.put_u8(b'"');

        let mut token = BytesMut::with_capacity(header.len() + 48);
        token.extend_from_slice(&header);
        if is_generate {
            token.extend_from_slice(br#","response":"#);
        } else {
            token.extend_from_slice(br#","message":{"role":"assistant","content":"#);
        }

        Self {
            is_generate,
            header_prefix: header.freeze(),
            token_prefix: token.freeze(),
        }
    }

    #[inline]
    fn write_token(&self, slab: &mut BytesMut, text: &str) {
        let est = self.token_prefix.len() + text.len().saturating_mul(6) + 24;
        ensure_slab_spare(slab, est);
        slab.extend_from_slice(&self.token_prefix);
        push_json_escaped_bytes(slab, text);
        if self.is_generate {
            slab.extend_from_slice(b",\"done\":false}\n");
        } else {
            slab.extend_from_slice(b"},\"done\":false}\n");
        }
    }

    /// Emits an Ollama `/api/chat` NDJSON tool-call chunk with JSON-object `function.arguments`.
    fn write_tool_call(&self, slab: &mut BytesMut, index: usize, id: &str, name: &str, args_json: &str) {
        let args_obj_json = normalize_ollama_tool_args_json(args_json);
        let est = self.header_prefix.len() + id.len() + name.len() * 2 + args_obj_json.len() + 144;
        ensure_slab_spare(slab, est);
        slab.extend_from_slice(&self.header_prefix);
        slab.extend_from_slice(
            br#","message":{"role":"assistant","content":"","tool_calls":[{"id":"#,
        );
        push_json_escaped_bytes(slab, id);
        slab.extend_from_slice(br#","type":"function","function":{"index":"#);
        push_u64_bytes(slab, index as u64);
        slab.extend_from_slice(br#","name":"#);
        push_json_escaped_bytes(slab, name);
        slab.extend_from_slice(br#","arguments":"#);
        slab.extend_from_slice(args_obj_json.as_bytes());
        slab.extend_from_slice(b"}}]},\"done\":false}\n");
    }

    fn write_done(&self, slab: &mut BytesMut, total_ns: u64, stats: DoneStats<'_>) {
        let prompt_ns = (stats.prompt_ms.max(0.0) * 1e6).round() as u64;
        let eval_ns = (stats.predicted_ms.max(0.0) * 1e6).round() as u64;
        let total = total_ns.max(prompt_ns.saturating_add(eval_ns));

        let est = self.header_prefix.len() + stats.finish_reason.len() + 280;
        ensure_slab_spare(slab, est);
        slab.extend_from_slice(&self.header_prefix);
        if self.is_generate {
            slab.extend_from_slice(b",\"response\":\"\"");
        } else {
            slab.extend_from_slice(br#","message":{"role":"assistant","content":""}"#);
        }
        slab.extend_from_slice(br#","done":true,"done_reason":"#);
        push_json_escaped_bytes(slab, stats.finish_reason);
        slab.extend_from_slice(br#","total_duration":"#);
        push_u64_bytes(slab, total);
        slab.extend_from_slice(br#","load_duration":0,"prompt_eval_count":"#);
        push_u64_bytes(slab, stats.prompt_tokens as u64);
        slab.extend_from_slice(br#","prompt_cached_count":"#);
        push_u64_bytes(slab, stats.cached_prompt_tokens as u64);
        slab.extend_from_slice(br#","prompt_eval_duration":"#);
        push_u64_bytes(slab, prompt_ns);
        slab.extend_from_slice(br#","eval_count":"#);
        push_u64_bytes(slab, stats.completion_tokens as u64);
        slab.extend_from_slice(br#","eval_duration":"#);
        push_u64_bytes(slab, eval_ns);
        slab.extend_from_slice(b"}\n");
    }

    fn write_error(slab: &mut BytesMut, err: &str) {
        ensure_slab_spare(slab, err.len().saturating_mul(6) + 32);
        slab.extend_from_slice(br#"{"error":"#);
        push_json_escaped_bytes(slab, err);
        slab.extend_from_slice(b"}\n");
    }
}

/// Ensures Ollama `function.arguments` is always a valid JSON object (matching `ollama_compat.rs`).
fn normalize_ollama_tool_args_json(raw: &str) -> String {
    match serde_json::from_str::<Value>(raw) {
        Ok(Value::Object(map)) => serde_json::to_string(&Value::Object(map)).unwrap_or_else(|_| "{}".into()),
        Ok(Value::String(inner)) => match serde_json::from_str::<Value>(&inner) {
            Ok(Value::Object(map)) => serde_json::to_string(&Value::Object(map)).unwrap_or_else(|_| "{}".into()),
            _ => json!({ "raw": inner }).to_string(),
        },
        Ok(other) => json!({ "value": other }).to_string(),
        Err(_) => json!({ "raw": raw }).to_string(),
    }
}

// ============================================================================
// Direct-poll zero-backpressure streams with immediate first-token flush
// ============================================================================

struct OpenAiChatSseStream {
    rx: mpsc::Receiver<GenerationEvent>,
    template: OpenAiChatSseTemplate,
    stop_filter: StopStringStreamFilter,
    parser: ToolCallStreamParser,
    slab: BytesMut,
    telemetry: Arc<EngineTelemetry>,
    _guard: ActiveRequestGuard,
    role_sent: bool,
    first_flushed: bool,
    done: bool,
}

impl OpenAiChatSseStream {
    fn new(
        rx: mpsc::Receiver<GenerationEvent>,
        req_id: &str,
        created: u64,
        model: &str,
        enable_tools: bool,
        stop_strings: Vec<String>,
        telemetry: Arc<EngineTelemetry>,
    ) -> Self {
        let guard = ActiveRequestGuard::enter(Arc::clone(&telemetry));
        Self {
            rx,
            template: OpenAiChatSseTemplate::new(req_id, created, model),
            stop_filter: StopStringStreamFilter::new(stop_strings),
            parser: ToolCallStreamParser::new(enable_tools),
            slab: BytesMut::with_capacity(SSE_SLAB_BYTES),
            telemetry,
            _guard: guard,
            role_sent: false,
            first_flushed: false,
            done: false,
        }
    }

    fn handle_event(&mut self, ev: GenerationEvent) {
        let t0 = Instant::now();
        let before = self.slab.len();
        match ev {
            GenerationEvent::Token { text, .. } => {
                if self.stop_filter.is_stopped() {
                    return;
                }
                let template = &self.template;
                let slab = &mut self.slab;
                let role_sent = &mut self.role_sent;
                let telemetry = &self.telemetry;
                let parser = &mut self.parser;
                self.stop_filter.push_text(&text, |safe_chunk| {
                    parser.push_text(safe_chunk, |action| match action {
                        ToolStreamAction::Content(piece) => {
                            let include_role = !*role_sent;
                            *role_sent = true;
                            template.write_content_delta(slab, piece, include_role);
                        }
                        ToolStreamAction::ToolStart { index, id, name } => {
                            let include_role = !*role_sent;
                            *role_sent = true;
                            telemetry.record_tool_call();
                            template.write_tool_start(slab, index, id, name, include_role);
                        }
                        ToolStreamAction::ToolArgsDelta { index, delta } => {
                            template.write_tool_args_delta(slab, index, delta);
                        }
                        ToolStreamAction::ToolComplete { .. } => {}
                    });
                });
            }
            GenerationEvent::Done {
                finish_reason,
                prompt_tokens,
                cached_prompt_tokens,
                completion_tokens,
                prompt_ms,
                predicted_ms,
            } => {
                let template = &self.template;
                let slab = &mut self.slab;
                let role_sent = &mut self.role_sent;
                let telemetry = &self.telemetry;
                let parser = &mut self.parser;
                self.stop_filter.finish(|tail| {
                    parser.push_text(tail, |action| match action {
                        ToolStreamAction::Content(piece) => {
                            let include_role = !*role_sent;
                            *role_sent = true;
                            template.write_content_delta(slab, piece, include_role);
                        }
                        ToolStreamAction::ToolStart { index, id, name } => {
                            let include_role = !*role_sent;
                            *role_sent = true;
                            telemetry.record_tool_call();
                            template.write_tool_start(slab, index, id, name, include_role);
                        }
                        ToolStreamAction::ToolArgsDelta { index, delta } => {
                            template.write_tool_args_delta(slab, index, delta);
                        }
                        ToolStreamAction::ToolComplete { .. } => {}
                    });
                });
                parser.finish(|action| match action {
                    ToolStreamAction::Content(piece) => {
                        let include_role = !*role_sent;
                        *role_sent = true;
                        template.write_content_delta(slab, piece, include_role);
                    }
                    ToolStreamAction::ToolStart { index, id, name } => {
                        let include_role = !*role_sent;
                        *role_sent = true;
                        telemetry.record_tool_call();
                        template.write_tool_start(slab, index, id, name, include_role);
                    }
                    ToolStreamAction::ToolArgsDelta { index, delta } => {
                        template.write_tool_args_delta(slab, index, delta);
                    }
                    ToolStreamAction::ToolComplete { .. } => {}
                });
                let effective_reason = if self.parser.has_tool_calls() {
                    "tool_calls"
                } else if self.stop_filter.is_stopped() {
                    "stop"
                } else {
                    finish_reason.as_str()
                };
                self.template.write_done(
                    &mut self.slab,
                    DoneStats {
                        finish_reason: effective_reason,
                        prompt_tokens,
                        cached_prompt_tokens,
                        completion_tokens,
                        prompt_ms,
                        predicted_ms,
                    },
                );
                self.done = true;
            }
            GenerationEvent::Error(e) => {
                OpenAiChatSseTemplate::write_error(&mut self.slab, &e);
                self.done = true;
            }
        }
        let produced = self.slab.len().saturating_sub(before) as u64;
        if produced > 0 {
            self.telemetry
                .record_sse_frame(produced, t0.elapsed().as_nanos() as u64);
        }
    }
}

impl Stream for OpenAiChatSseStream {
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.done {
            return Poll::Ready(None);
        }

        loop {
            match this.rx.poll_recv(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Some(ev)) => {
                    this.handle_event(ev);
                    if !this.first_flushed {
                        if !this.slab.is_empty() {
                            this.first_flushed = true;
                            return Poll::Ready(Some(Ok(this.slab.split().freeze())));
                        }
                        if this.done {
                            return Poll::Ready(None);
                        }
                        continue;
                    }
                    // Steady-state non-blocking burst drain for 2,000+ tok/s with zero backpressure.
                    let mut coalesced = 1usize;
                    while !this.done
                        && coalesced < MAX_COALESCE_EVENTS
                        && this.slab.len() < MAX_COALESCE_BYTES
                    {
                        match this.rx.try_recv() {
                            Ok(next_ev) => {
                                this.handle_event(next_ev);
                                coalesced += 1;
                            }
                            Err(_) => break,
                        }
                    }
                    if !this.slab.is_empty() {
                        return Poll::Ready(Some(Ok(this.slab.split().freeze())));
                    }
                    if this.done {
                        return Poll::Ready(None);
                    }
                }
                Poll::Ready(None) => {
                    let template = &this.template;
                    let slab = &mut this.slab;
                    let role_sent = &mut this.role_sent;
                    let telemetry = &this.telemetry;
                    let parser = &mut this.parser;
                    this.stop_filter.finish(|tail| {
                        parser.push_text(tail, |action| match action {
                            ToolStreamAction::Content(piece) => {
                                let include_role = !*role_sent;
                                *role_sent = true;
                                template.write_content_delta(slab, piece, include_role);
                            }
                            ToolStreamAction::ToolStart { index, id, name } => {
                                let include_role = !*role_sent;
                                *role_sent = true;
                                telemetry.record_tool_call();
                                template.write_tool_start(slab, index, id, name, include_role);
                            }
                            ToolStreamAction::ToolArgsDelta { index, delta } => {
                                template.write_tool_args_delta(slab, index, delta);
                            }
                            ToolStreamAction::ToolComplete { .. } => {}
                        });
                    });
                    parser.finish(|action| match action {
                        ToolStreamAction::Content(piece) => {
                            let include_role = !*role_sent;
                            *role_sent = true;
                            template.write_content_delta(slab, piece, include_role);
                        }
                        ToolStreamAction::ToolStart { index, id, name } => {
                            let include_role = !*role_sent;
                            *role_sent = true;
                            telemetry.record_tool_call();
                            template.write_tool_start(slab, index, id, name, include_role);
                        }
                        ToolStreamAction::ToolArgsDelta { index, delta } => {
                            template.write_tool_args_delta(slab, index, delta);
                        }
                        ToolStreamAction::ToolComplete { .. } => {}
                    });
                    ensure_slab_spare(&mut this.slab, 16);
                    this.slab.extend_from_slice(b"data: [DONE]\n\n");
                    this.done = true;
                    return Poll::Ready(Some(Ok(this.slab.split().freeze())));
                }
            }
        }
    }
}

struct OpenAiCompletionSseStream {
    rx: mpsc::Receiver<GenerationEvent>,
    template: OpenAiCompletionSseTemplate,
    stop_filter: StopStringStreamFilter,
    slab: BytesMut,
    telemetry: Arc<EngineTelemetry>,
    _guard: ActiveRequestGuard,
    first_flushed: bool,
    done: bool,
}

impl OpenAiCompletionSseStream {
    fn new(
        rx: mpsc::Receiver<GenerationEvent>,
        req_id: &str,
        created: u64,
        model: &str,
        stop_strings: Vec<String>,
        telemetry: Arc<EngineTelemetry>,
    ) -> Self {
        let guard = ActiveRequestGuard::enter(Arc::clone(&telemetry));
        Self {
            rx,
            template: OpenAiCompletionSseTemplate::new(req_id, created, model),
            stop_filter: StopStringStreamFilter::new(stop_strings),
            slab: BytesMut::with_capacity(SSE_SLAB_BYTES),
            telemetry,
            _guard: guard,
            first_flushed: false,
            done: false,
        }
    }

    fn handle_event(&mut self, ev: GenerationEvent) {
        let t0 = Instant::now();
        let before = self.slab.len();
        match ev {
            GenerationEvent::Token { text, .. } => {
                if self.stop_filter.is_stopped() {
                    return;
                }
                let template = &self.template;
                let slab = &mut self.slab;
                self.stop_filter.push_text(&text, |piece| {
                    if !piece.is_empty() {
                        template.write_text_delta(slab, piece);
                    }
                });
            }
            GenerationEvent::Done {
                finish_reason,
                prompt_tokens,
                cached_prompt_tokens,
                completion_tokens,
                prompt_ms,
                predicted_ms,
            } => {
                let template = &self.template;
                let slab = &mut self.slab;
                self.stop_filter.finish(|tail| {
                    if !tail.is_empty() {
                        template.write_text_delta(slab, tail);
                    }
                });
                let effective_reason = if self.stop_filter.is_stopped() {
                    "stop"
                } else {
                    finish_reason.as_str()
                };
                self.template.write_done(
                    &mut self.slab,
                    DoneStats {
                        finish_reason: effective_reason,
                        prompt_tokens,
                        cached_prompt_tokens,
                        completion_tokens,
                        prompt_ms,
                        predicted_ms,
                    },
                );
                self.done = true;
            }
            GenerationEvent::Error(e) => {
                OpenAiChatSseTemplate::write_error(&mut self.slab, &e);
                self.done = true;
            }
        }
        let produced = self.slab.len().saturating_sub(before) as u64;
        if produced > 0 {
            self.telemetry
                .record_sse_frame(produced, t0.elapsed().as_nanos() as u64);
        }
    }
}

impl Stream for OpenAiCompletionSseStream {
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.done {
            return Poll::Ready(None);
        }
        loop {
            match this.rx.poll_recv(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Some(ev)) => {
                    this.handle_event(ev);
                    if !this.first_flushed {
                        if !this.slab.is_empty() {
                            this.first_flushed = true;
                            return Poll::Ready(Some(Ok(this.slab.split().freeze())));
                        }
                        if this.done {
                            return Poll::Ready(None);
                        }
                        continue;
                    }
                    let mut coalesced = 1usize;
                    while !this.done
                        && coalesced < MAX_COALESCE_EVENTS
                        && this.slab.len() < MAX_COALESCE_BYTES
                    {
                        match this.rx.try_recv() {
                            Ok(next_ev) => {
                                this.handle_event(next_ev);
                                coalesced += 1;
                            }
                            Err(_) => break,
                        }
                    }
                    if !this.slab.is_empty() {
                        return Poll::Ready(Some(Ok(this.slab.split().freeze())));
                    }
                    if this.done {
                        return Poll::Ready(None);
                    }
                }
                Poll::Ready(None) => {
                    let template = &this.template;
                    let slab = &mut this.slab;
                    this.stop_filter.finish(|tail| {
                        if !tail.is_empty() {
                            template.write_text_delta(slab, tail);
                        }
                    });
                    ensure_slab_spare(&mut this.slab, 16);
                    this.slab.extend_from_slice(b"data: [DONE]\n\n");
                    this.done = true;
                    return Poll::Ready(Some(Ok(this.slab.split().freeze())));
                }
            }
        }
    }
}

struct OllamaNdjsonStream {
    rx: mpsc::Receiver<GenerationEvent>,
    template: OllamaNdjsonTemplate,
    stop_filter: StopStringStreamFilter,
    parser: ToolCallStreamParser,
    slab: BytesMut,
    started_at: Instant,
    telemetry: Arc<EngineTelemetry>,
    _guard: ActiveRequestGuard,
    first_flushed: bool,
    done: bool,
}

impl OllamaNdjsonStream {
    fn new(
        rx: mpsc::Receiver<GenerationEvent>,
        model: &str,
        is_generate: bool,
        enable_tools: bool,
        stop_strings: Vec<String>,
        started_at: Instant,
        telemetry: Arc<EngineTelemetry>,
    ) -> Self {
        let guard = ActiveRequestGuard::enter(Arc::clone(&telemetry));
        let created_at = format_unix_millis_rfc3339(unix_millis());
        Self {
            rx,
            template: OllamaNdjsonTemplate::new(model, &created_at, is_generate),
            stop_filter: StopStringStreamFilter::new(stop_strings),
            parser: ToolCallStreamParser::new(enable_tools && !is_generate),
            slab: BytesMut::with_capacity(SSE_SLAB_BYTES),
            started_at,
            telemetry,
            _guard: guard,
            first_flushed: false,
            done: false,
        }
    }

    fn handle_event(&mut self, ev: GenerationEvent) {
        let t0 = Instant::now();
        let before = self.slab.len();
        match ev {
            GenerationEvent::Token { text, .. } => {
                if self.stop_filter.is_stopped() {
                    return;
                }
                let template = &self.template;
                let slab = &mut self.slab;
                let telemetry = &self.telemetry;
                let parser = &mut self.parser;
                self.stop_filter.push_text(&text, |safe_chunk| {
                    parser.push_text(safe_chunk, |action| match action {
                        ToolStreamAction::Content(piece) => {
                            template.write_token(slab, piece);
                        }
                        ToolStreamAction::ToolComplete {
                            index,
                            id,
                            name,
                            arguments_json,
                        } => {
                            telemetry.record_tool_call();
                            template.write_tool_call(slab, index, id, name, arguments_json);
                        }
                        ToolStreamAction::ToolStart { .. }
                        | ToolStreamAction::ToolArgsDelta { .. } => {}
                    });
                });
            }
            GenerationEvent::Done {
                finish_reason,
                prompt_tokens,
                cached_prompt_tokens,
                completion_tokens,
                prompt_ms,
                predicted_ms,
            } => {
                let template = &self.template;
                let slab = &mut self.slab;
                let telemetry = &self.telemetry;
                let parser = &mut self.parser;
                self.stop_filter.finish(|tail| {
                    parser.push_text(tail, |action| match action {
                        ToolStreamAction::Content(piece) => {
                            template.write_token(slab, piece);
                        }
                        ToolStreamAction::ToolComplete {
                            index,
                            id,
                            name,
                            arguments_json,
                        } => {
                            telemetry.record_tool_call();
                            template.write_tool_call(slab, index, id, name, arguments_json);
                        }
                        ToolStreamAction::ToolStart { .. }
                        | ToolStreamAction::ToolArgsDelta { .. } => {}
                    });
                });
                parser.finish(|action| match action {
                    ToolStreamAction::Content(piece) => {
                        template.write_token(slab, piece);
                    }
                    ToolStreamAction::ToolComplete {
                        index,
                        id,
                        name,
                        arguments_json,
                    } => {
                        telemetry.record_tool_call();
                        template.write_tool_call(slab, index, id, name, arguments_json);
                    }
                    ToolStreamAction::ToolStart { .. }
                    | ToolStreamAction::ToolArgsDelta { .. } => {}
                });
                let effective_reason = if self.parser.has_tool_calls() {
                    "tool_calls"
                } else if self.stop_filter.is_stopped() {
                    "stop"
                } else {
                    finish_reason.as_str()
                };
                self.template.write_done(
                    &mut self.slab,
                    self.started_at.elapsed().as_nanos() as u64,
                    DoneStats {
                        finish_reason: effective_reason,
                        prompt_tokens,
                        cached_prompt_tokens,
                        completion_tokens,
                        prompt_ms,
                        predicted_ms,
                    },
                );
                self.done = true;
            }
            GenerationEvent::Error(e) => {
                OllamaNdjsonTemplate::write_error(&mut self.slab, &e);
                self.done = true;
            }
        }
        let produced = self.slab.len().saturating_sub(before) as u64;
        if produced > 0 {
            self.telemetry
                .record_sse_frame(produced, t0.elapsed().as_nanos() as u64);
        }
    }
}

impl Stream for OllamaNdjsonStream {
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.done {
            return Poll::Ready(None);
        }
        loop {
            match this.rx.poll_recv(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Some(ev)) => {
                    this.handle_event(ev);
                    if !this.first_flushed {
                        if !this.slab.is_empty() {
                            this.first_flushed = true;
                            return Poll::Ready(Some(Ok(this.slab.split().freeze())));
                        }
                        if this.done {
                            return Poll::Ready(None);
                        }
                        continue;
                    }
                    let mut coalesced = 1usize;
                    while !this.done
                        && coalesced < MAX_COALESCE_EVENTS
                        && this.slab.len() < MAX_COALESCE_BYTES
                    {
                        match this.rx.try_recv() {
                            Ok(next_ev) => {
                                this.handle_event(next_ev);
                                coalesced += 1;
                            }
                            Err(_) => break,
                        }
                    }
                    if !this.slab.is_empty() {
                        return Poll::Ready(Some(Ok(this.slab.split().freeze())));
                    }
                    if this.done {
                        return Poll::Ready(None);
                    }
                }
                Poll::Ready(None) => {
                    let template = &this.template;
                    let slab = &mut this.slab;
                    let telemetry = &this.telemetry;
                    let parser = &mut this.parser;
                    this.stop_filter.finish(|tail| {
                        parser.push_text(tail, |action| match action {
                            ToolStreamAction::Content(piece) => template.write_token(slab, piece),
                            ToolStreamAction::ToolComplete {
                                index,
                                id,
                                name,
                                arguments_json,
                            } => {
                                telemetry.record_tool_call();
                                template.write_tool_call(slab, index, id, name, arguments_json);
                            }
                            ToolStreamAction::ToolStart { .. }
                            | ToolStreamAction::ToolArgsDelta { .. } => {}
                        });
                    });
                    parser.finish(|action| match action {
                        ToolStreamAction::Content(piece) => template.write_token(slab, piece),
                        ToolStreamAction::ToolComplete {
                            index,
                            id,
                            name,
                            arguments_json,
                        } => {
                            telemetry.record_tool_call();
                            template.write_tool_call(slab, index, id, name, arguments_json);
                        }
                        ToolStreamAction::ToolStart { .. }
                        | ToolStreamAction::ToolArgsDelta { .. } => {}
                    });
                    let reason = if this.parser.has_tool_calls() {
                        "tool_calls"
                    } else {
                        "stop"
                    };
                    this.template.write_done(
                        &mut this.slab,
                        this.started_at.elapsed().as_nanos() as u64,
                        DoneStats {
                            finish_reason: reason,
                            prompt_tokens: 0,
                            cached_prompt_tokens: 0,
                            completion_tokens: 0,
                            prompt_ms: 0.0,
                            predicted_ms: 0.0,
                        },
                    );
                    this.done = true;
                    return Poll::Ready(Some(Ok(this.slab.split().freeze())));
                }
            }
        }
    }
}

// ============================================================================
// HTTP route handlers
// ============================================================================

#[inline]
fn loading_503_response() -> Response {
    Response::builder()
        .status(StatusCode::SERVICE_UNAVAILABLE)
        .header(header::CONTENT_TYPE, JSON_CONTENT_TYPE)
        .header(header::RETRY_AFTER, "1")
        .body(Body::from(Bytes::from_static(LOADING_503_BODY)))
        .unwrap_or_else(|_| StatusCode::SERVICE_UNAVAILABLE.into_response())
}

#[inline]
fn json_bytes_response(status: StatusCode, body: Bytes) -> Response {
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, JSON_CONTENT_TYPE)
        .body(Body::from(body))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

#[inline]
fn streaming_response<S>(content_type: &'static str, stream: S) -> Response
where
    S: Stream<Item = Result<Bytes, std::io::Error>> + Send + 'static,
{
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, content_type)
        .header(header::CACHE_CONTROL, "no-cache, no-transform")
        .header("x-accel-buffering", "no")
        .body(Body::from_stream(stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

async fn handle_health(State(state): State<HttpServerState>) -> Response {
    if !state.is_ready() {
        return loading_503_response();
    }
    json_bytes_response(StatusCode::OK, state.health_ok_body.clone())
}

async fn handle_metrics(State(state): State<HttpServerState>) -> Response {
    let body = state.backend.telemetry().render_prometheus_bytes();
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, PROMETHEUS_CONTENT_TYPE)
        .header(header::CACHE_CONTROL, "no-store")
        .body(Body::from(body))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

async fn handle_models(State(state): State<HttpServerState>) -> Response {
    let created = unix_secs();
    let mut buf = BytesMut::with_capacity(state.model_id_json.len() + 112);
    buf.extend_from_slice(br#"{"object":"list","data":[{"id":"#);
    buf.extend_from_slice(&state.model_id_json);
    buf.extend_from_slice(br#","object":"model","created":"#);
    push_u64_bytes(&mut buf, created);
    buf.extend_from_slice(br#","owned_by":"oflo-engine"}]}"#);
    json_bytes_response(StatusCode::OK, buf.freeze())
}

async fn handle_tokenize(
    State(state): State<HttpServerState>,
    ValidatedJson(req): ValidatedJson<TokenizeRequest>,
) -> Response {
    if !state.is_ready() {
        return loading_503_response();
    }
    let input = if !req.content.is_empty() {
        &req.content
    } else {
        &req.text
    };
    match state.backend.tokenize(input, req.add_special) {
        Ok(tokens) => {
            let mut buf = BytesMut::with_capacity(tokens.len().saturating_mul(7) + 16);
            buf.extend_from_slice(br#"{"tokens":["#);
            for (i, &tok) in tokens.iter().enumerate() {
                if i > 0 {
                    buf.put_u8(b',');
                }
                push_u64_bytes(&mut buf, u64::from(tok));
            }
            buf.extend_from_slice(b"]}");
            json_bytes_response(StatusCode::OK, buf.freeze())
        }
        Err(e) => structured_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "OFLO_ERR_TOKENIZATION_FAILED",
            "server_error",
            e,
            "Verify the loaded model includes valid GGUF tokenizer metadata and retry.",
            false,
        ),
    }
}

async fn handle_detokenize(
    State(state): State<HttpServerState>,
    ValidatedJson(req): ValidatedJson<DetokenizeRequest>,
) -> Response {
    if !state.is_ready() {
        return loading_503_response();
    }
    match state.backend.detokenize(&req.tokens) {
        Ok(content) => {
            let mut buf = BytesMut::with_capacity(content.len().saturating_mul(2) + 32);
            buf.extend_from_slice(br#"{"content":"#);
            push_json_escaped_bytes(&mut buf, &content);
            buf.extend_from_slice(br#","text":"#);
            push_json_escaped_bytes(&mut buf, &content);
            buf.put_u8(b'}');
            json_bytes_response(StatusCode::OK, buf.freeze())
        }
        Err(e) => structured_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "OFLO_ERR_DETOKENIZATION_FAILED",
            "server_error",
            e,
            "Verify all token IDs are within the loaded model's vocabulary range.",
            false,
        ),
    }
}

async fn handle_chat_completions(
    State(state): State<HttpServerState>,
    ValidatedJson(req): ValidatedJson<ChatCompletionsRequest>,
) -> Response {
    if !state.is_ready() {
        return loading_503_response();
    }
    if req.messages.is_empty() {
        return structured_error_response(
            StatusCode::UNPROCESSABLE_ENTITY,
            "OFLO_ERR_EMPTY_MESSAGES",
            "invalid_request_error",
            "Request `messages` array must contain at least one message.",
            "Include at least one message object with `role` and `content` in `messages`.",
            false,
        );
    }
    let requested_max = req.max_completion_tokens.or(req.max_tokens);
    if let Err(resp) = validate_sampling_params(
        req.temperature,
        req.top_p,
        req.min_p,
        req.repeat_penalty,
        requested_max,
    ) {
        return resp;
    }
    let model = req.model.unwrap_or_else(|| state.backend.model_id());
    let enable_tools =
        should_enable_tool_parsing(req.tools.as_deref(), req.tool_choice.as_ref());
    let enable_thinking =
        extract_enable_thinking(req.enable_thinking, req.chat_template_kwargs.as_ref());
    let messages = prepare_chat_messages(req.messages, req.tools.as_deref(), enable_tools);
    let formatted = state
        .backend
        .format_chat_with_options(&messages, enable_thinking);
    let max_tokens = requested_max.unwrap_or(1024);
    let stop_strings = parse_stop_strings(req.stop.as_ref());
    let mut sampler = SamplerConfig {
        temperature: req.temperature.unwrap_or(0.0),
        top_k: req.top_k.unwrap_or(0),
        top_p: req.top_p.unwrap_or(1.0),
        min_p: req.min_p.unwrap_or(0.0),
        repeat_penalty: req.repeat_penalty.unwrap_or(1.0),
        frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
        presence_penalty: req.presence_penalty.unwrap_or(0.0),
        stop_strings: stop_strings.clone(),
        seed: req.seed.unwrap_or(0x517c_c1b7_2722_0a95),
        ..SamplerConfig::default()
    };
    merge_eog_tokens(&mut sampler.eog_tokens, state.backend.eog_tokens());

    let telemetry = state.backend.telemetry();
    let rx = Arc::clone(&state.backend).start_generation_arc(GenerationRequest {
        prompt: formatted.text,
        already_has_bos: formatted.already_has_bos,
        max_tokens,
        sampler,
        stream: req.stream,
    });
    let created = unix_secs();
    let req_id = next_request_id("chatcmpl-oflo-", created);

    if req.stream {
        let stream = OpenAiChatSseStream::new(
            rx,
            &req_id,
            created,
            &model,
            enable_tools,
            stop_strings,
            telemetry,
        );
        return streaming_response(SSE_CONTENT_TYPE, stream);
    }

    let _guard = ActiveRequestGuard::enter(Arc::clone(&telemetry));
    let mut rx = rx;
    let mut stop_filter = StopStringStreamFilter::new(stop_strings);
    let mut parser = ToolCallStreamParser::new(enable_tools);
    let mut content = String::new();
    let mut tool_calls: Vec<ParsedToolCall> = Vec::new();
    let mut finish_reason = "stop".to_string();
    let mut prompt_tokens = 0usize;
    let mut cached_prompt = 0usize;
    let mut completion_tokens = 0usize;
    let mut prompt_ms = 0.0_f64;
    let mut predicted_ms = 0.0_f64;

    while let Some(ev) = rx.recv().await {
        match ev {
            GenerationEvent::Token { text, .. } => {
                if !stop_filter.is_stopped() {
                    stop_filter.push_text(&text, |safe_chunk| {
                        parser.push_text(safe_chunk, |action| match action {
                            ToolStreamAction::Content(piece) => content.push_str(piece),
                            ToolStreamAction::ToolComplete {
                                id,
                                name,
                                arguments_json,
                                ..
                            } => {
                                telemetry.record_tool_call();
                                tool_calls.push(ParsedToolCall {
                                    id: id.to_string(),
                                    name: name.to_string(),
                                    arguments_json: arguments_json.to_string(),
                                });
                            }
                            ToolStreamAction::ToolStart { .. }
                            | ToolStreamAction::ToolArgsDelta { .. } => {}
                        });
                    });
                }
            }
            GenerationEvent::Done {
                finish_reason: fr,
                prompt_tokens: pt,
                cached_prompt_tokens: cp,
                completion_tokens: ct,
                prompt_ms: pm,
                predicted_ms: dm,
            } => {
                finish_reason = fr;
                prompt_tokens = pt;
                cached_prompt = cp;
                completion_tokens = ct;
                prompt_ms = pm;
                predicted_ms = dm;
                break;
            }
            GenerationEvent::Error(err) => {
                let retryable = is_transient_backend_error(&err);
                return structured_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "OFLO_ERR_GENERATION_FAILED",
                    "server_error",
                    err,
                    if retryable {
                        "Retry the request with backoff or reduce batch/context length."
                    } else {
                        "Inspect oflo-engine stderr logs and verify model integrity."
                    },
                    retryable,
                );
            }
        }
    }
    stop_filter.finish(|tail| {
        parser.push_text(tail, |action| match action {
            ToolStreamAction::Content(piece) => content.push_str(piece),
            ToolStreamAction::ToolComplete {
                id,
                name,
                arguments_json,
                ..
            } => {
                telemetry.record_tool_call();
                tool_calls.push(ParsedToolCall {
                    id: id.to_string(),
                    name: name.to_string(),
                    arguments_json: arguments_json.to_string(),
                });
            }
            ToolStreamAction::ToolStart { .. } | ToolStreamAction::ToolArgsDelta { .. } => {}
        });
    });
    parser.finish(|action| match action {
        ToolStreamAction::Content(piece) => content.push_str(piece),
        ToolStreamAction::ToolComplete {
            id,
            name,
            arguments_json,
            ..
        } => {
            telemetry.record_tool_call();
            tool_calls.push(ParsedToolCall {
                id: id.to_string(),
                name: name.to_string(),
                arguments_json: arguments_json.to_string(),
            });
        }
        ToolStreamAction::ToolStart { .. } | ToolStreamAction::ToolArgsDelta { .. } => {}
    });

    if !tool_calls.is_empty() {
        finish_reason = "tool_calls".to_string();
    } else if stop_filter.is_stopped() {
        finish_reason = "stop".to_string();
    }

    let mut message = serde_json::Map::new();
    message.insert("role".to_string(), json!("assistant"));
    if content.is_empty() && !tool_calls.is_empty() {
        message.insert("content".to_string(), Value::Null);
    } else {
        message.insert("content".to_string(), Value::String(content));
    }
    if !tool_calls.is_empty() {
        let arr: Vec<Value> = tool_calls
            .into_iter()
            .map(|tc| {
                json!({
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments_json,
                    }
                })
            })
            .collect();
        message.insert("tool_calls".to_string(), Value::Array(arr));
    }

    (
        StatusCode::OK,
        Json(json!({
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": Value::Object(message),
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "timings": {
                "cache_n": cached_prompt,
                "prompt_n": prompt_tokens.saturating_sub(cached_prompt),
                "prompt_ms": prompt_ms,
                "predicted_n": completion_tokens,
                "predicted_ms": predicted_ms,
            }
        })),
    )
        .into_response()
}

async fn handle_completions(
    State(state): State<HttpServerState>,
    ValidatedJson(req): ValidatedJson<CompletionsRequest>,
) -> Response {
    if !state.is_ready() {
        return loading_503_response();
    }
    if let Err(resp) = validate_sampling_params(
        req.temperature,
        req.top_p,
        req.min_p,
        req.repeat_penalty,
        req.max_tokens,
    ) {
        return resp;
    }
    let model = req.model.unwrap_or_else(|| state.backend.model_id());
    let prompt = match req.prompt {
        Value::String(s) => s,
        Value::Array(arr) => arr
            .first()
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        _ => String::new(),
    };
    let stop_strings = parse_stop_strings(req.stop.as_ref());
    let mut sampler = SamplerConfig {
        temperature: req.temperature.unwrap_or(0.0),
        top_k: req.top_k.unwrap_or(0),
        top_p: req.top_p.unwrap_or(1.0),
        min_p: req.min_p.unwrap_or(0.0),
        repeat_penalty: req.repeat_penalty.unwrap_or(1.0),
        frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
        presence_penalty: req.presence_penalty.unwrap_or(0.0),
        stop_strings: stop_strings.clone(),
        seed: req.seed.unwrap_or(0x517c_c1b7_2722_0a95),
        ..SamplerConfig::default()
    };
    merge_eog_tokens(&mut sampler.eog_tokens, state.backend.eog_tokens());
    let telemetry = state.backend.telemetry();
    let rx = Arc::clone(&state.backend).start_generation_arc(GenerationRequest {
        prompt,
        already_has_bos: false,
        max_tokens: req.max_tokens.unwrap_or(256),
        sampler,
        stream: req.stream,
    });
    let created = unix_secs();
    let req_id = next_request_id("cmpl-oflo-", created);

    if req.stream {
        let stream = OpenAiCompletionSseStream::new(
            rx,
            &req_id,
            created,
            &model,
            stop_strings,
            telemetry,
        );
        return streaming_response(SSE_CONTENT_TYPE, stream);
    }

    let _guard = ActiveRequestGuard::enter(telemetry);
    let mut rx = rx;
    let mut stop_filter = StopStringStreamFilter::new(stop_strings);
    let mut text = String::new();
    let mut finish_reason = "stop".to_string();
    let mut prompt_tokens = 0usize;
    let mut cached_prompt = 0usize;
    let mut completion_tokens = 0usize;
    let mut prompt_ms = 0.0_f64;
    let mut predicted_ms = 0.0_f64;
    while let Some(ev) = rx.recv().await {
        match ev {
            GenerationEvent::Token { text: t, .. } => {
                if !stop_filter.is_stopped() {
                    stop_filter.push_text(&t, |piece| text.push_str(piece));
                }
            }
            GenerationEvent::Done {
                finish_reason: fr,
                prompt_tokens: pt,
                cached_prompt_tokens: cp,
                completion_tokens: ct,
                prompt_ms: pm,
                predicted_ms: dm,
            } => {
                finish_reason = fr;
                prompt_tokens = pt;
                cached_prompt = cp;
                completion_tokens = ct;
                prompt_ms = pm;
                predicted_ms = dm;
                break;
            }
            GenerationEvent::Error(e) => {
                let retryable = is_transient_backend_error(&e);
                return structured_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "OFLO_ERR_GENERATION_FAILED",
                    "server_error",
                    e,
                    if retryable {
                        "Retry the request with backoff or reduce prompt/max_tokens."
                    } else {
                        "Inspect oflo-engine stderr logs and verify model integrity."
                    },
                    retryable,
                );
            }
        }
    }
    stop_filter.finish(|tail| text.push_str(tail));
    if stop_filter.is_stopped() {
        finish_reason = "stop".to_string();
    }

    (
        StatusCode::OK,
        Json(json!({
            "id": req_id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "text": text,
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "timings": {
                "cache_n": cached_prompt,
                "prompt_n": prompt_tokens.saturating_sub(cached_prompt),
                "prompt_ms": prompt_ms,
                "predicted_n": completion_tokens,
                "predicted_ms": predicted_ms,
            }
        })),
    )
        .into_response()
}

async fn handle_ollama_tags(State(state): State<HttpServerState>) -> Response {
    json_bytes_response(StatusCode::OK, state.ollama_tags_body.clone())
}

async fn handle_ollama_chat(
    State(state): State<HttpServerState>,
    ValidatedJson(req): ValidatedJson<OllamaChatRequest>,
) -> Response {
    if !state.is_ready() {
        return loading_503_response();
    }
    if req.messages.is_empty() {
        return structured_error_response(
            StatusCode::UNPROCESSABLE_ENTITY,
            "OFLO_ERR_EMPTY_MESSAGES",
            "invalid_request_error",
            "Request `messages` array must contain at least one message.",
            "Include at least one message object with `role` and `content` in `messages`.",
            false,
        );
    }
    if let Some(ref opts) = req.options {
        if let Err(resp) = validate_sampling_params(
            opts.temperature,
            opts.top_p,
            opts.min_p,
            opts.repeat_penalty,
            opts.num_predict.filter(|&n| n > 0).map(|n| n as usize),
        ) {
            return resp;
        }
    }
    let t0 = Instant::now();
    let model = req.model.unwrap_or_else(|| state.backend.model_id());
    let want_stream = req.stream.unwrap_or(true);
    let enable_tools = should_enable_tool_parsing(req.tools.as_deref(), None);
    let messages = prepare_chat_messages(req.messages, req.tools.as_deref(), enable_tools);
    let formatted = state
        .backend
        .format_chat_with_options(&messages, req.think);
    let (mut sampler, max_tokens) = build_ollama_sampler(req.options.as_ref());
    merge_eog_tokens(&mut sampler.eog_tokens, state.backend.eog_tokens());
    let stop_strings = sampler.stop_strings.clone();
    let telemetry = state.backend.telemetry();
    let rx = Arc::clone(&state.backend).start_generation_arc(GenerationRequest {
        prompt: formatted.text,
        already_has_bos: formatted.already_has_bos,
        max_tokens,
        sampler,
        stream: want_stream,
    });

    if want_stream {
        let stream = OllamaNdjsonStream::new(
            rx,
            &model,
            false,
            enable_tools,
            stop_strings,
            t0,
            telemetry,
        );
        return streaming_response(NDJSON_CONTENT_TYPE, stream);
    }

    let _guard = ActiveRequestGuard::enter(Arc::clone(&telemetry));
    let mut rx = rx;
    let mut stop_filter = StopStringStreamFilter::new(stop_strings);
    let mut parser = ToolCallStreamParser::new(enable_tools);
    let mut content = String::new();
    let mut tool_calls: Vec<ParsedToolCall> = Vec::new();
    let mut finish_reason = "stop".to_string();
    let mut prompt_tokens = 0usize;
    let mut cached_prompt = 0usize;
    let mut completion_tokens = 0usize;
    let mut prompt_ms = 0.0_f64;
    let mut predicted_ms = 0.0_f64;
    while let Some(ev) = rx.recv().await {
        match ev {
            GenerationEvent::Token { text, .. } => {
                if !stop_filter.is_stopped() {
                    stop_filter.push_text(&text, |safe_chunk| {
                        parser.push_text(safe_chunk, |action| match action {
                            ToolStreamAction::Content(piece) => content.push_str(piece),
                            ToolStreamAction::ToolComplete {
                                id,
                                name,
                                arguments_json,
                                ..
                            } => {
                                telemetry.record_tool_call();
                                tool_calls.push(ParsedToolCall {
                                    id: id.to_string(),
                                    name: name.to_string(),
                                    arguments_json: arguments_json.to_string(),
                                });
                            }
                            ToolStreamAction::ToolStart { .. }
                            | ToolStreamAction::ToolArgsDelta { .. } => {}
                        });
                    });
                }
            }
            GenerationEvent::Done {
                finish_reason: fr,
                prompt_tokens: pt,
                cached_prompt_tokens: cp,
                completion_tokens: ct,
                prompt_ms: pm,
                predicted_ms: dm,
            } => {
                finish_reason = fr;
                prompt_tokens = pt;
                cached_prompt = cp;
                completion_tokens = ct;
                prompt_ms = pm;
                predicted_ms = dm;
                break;
            }
            GenerationEvent::Error(e) => {
                let retryable = is_transient_backend_error(&e);
                return structured_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "OFLO_ERR_GENERATION_FAILED",
                    "server_error",
                    e,
                    if retryable {
                        "Retry the request with backoff or reduce context length."
                    } else {
                        "Inspect oflo-engine stderr logs and verify model integrity."
                    },
                    retryable,
                );
            }
        }
    }
    stop_filter.finish(|tail| {
        parser.push_text(tail, |action| match action {
            ToolStreamAction::Content(piece) => content.push_str(piece),
            ToolStreamAction::ToolComplete {
                id,
                name,
                arguments_json,
                ..
            } => {
                telemetry.record_tool_call();
                tool_calls.push(ParsedToolCall {
                    id: id.to_string(),
                    name: name.to_string(),
                    arguments_json: arguments_json.to_string(),
                });
            }
            ToolStreamAction::ToolStart { .. } | ToolStreamAction::ToolArgsDelta { .. } => {}
        });
    });
    parser.finish(|action| match action {
        ToolStreamAction::Content(piece) => content.push_str(piece),
        ToolStreamAction::ToolComplete {
            id,
            name,
            arguments_json,
            ..
        } => {
            telemetry.record_tool_call();
            tool_calls.push(ParsedToolCall {
                id: id.to_string(),
                name: name.to_string(),
                arguments_json: arguments_json.to_string(),
            });
        }
        ToolStreamAction::ToolStart { .. } | ToolStreamAction::ToolArgsDelta { .. } => {}
    });

    if !tool_calls.is_empty() {
        finish_reason = "tool_calls".to_string();
    } else if stop_filter.is_stopped() {
        finish_reason = "stop".to_string();
    }

    let created_at_bytes = format_unix_millis_rfc3339(unix_millis());
    let created_at = std::str::from_utf8(&created_at_bytes).unwrap_or("1970-01-01T00:00:00.000Z");
    let prompt_ns = (prompt_ms.max(0.0) * 1e6).round() as u64;
    let eval_ns = (predicted_ms.max(0.0) * 1e6).round() as u64;
    let total_ns = (t0.elapsed().as_nanos() as u64).max(prompt_ns.saturating_add(eval_ns));

    let mut message = serde_json::Map::new();
    message.insert("role".to_string(), json!("assistant"));
    message.insert("content".to_string(), Value::String(content));
    if !tool_calls.is_empty() {
        let arr: Vec<Value> = tool_calls
            .into_iter()
            .enumerate()
            .map(|(idx, tc)| {
                let args_val: Value =
                    serde_json::from_str(&normalize_ollama_tool_args_json(&tc.arguments_json))
                        .unwrap_or_else(|_| json!({}));
                json!({
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "index": idx,
                        "name": tc.name,
                        "arguments": args_val,
                    }
                })
            })
            .collect();
        message.insert("tool_calls".to_string(), Value::Array(arr));
    }

    (
        StatusCode::OK,
        Json(json!({
            "model": model,
            "created_at": created_at,
            "message": Value::Object(message),
            "done": true,
            "done_reason": finish_reason,
            "total_duration": total_ns,
            "load_duration": 0,
            "prompt_eval_count": prompt_tokens,
            "prompt_cached_count": cached_prompt,
            "prompt_eval_duration": prompt_ns,
            "eval_count": completion_tokens,
            "eval_duration": eval_ns,
        })),
    )
        .into_response()
}

async fn handle_ollama_generate(
    State(state): State<HttpServerState>,
    ValidatedJson(req): ValidatedJson<OllamaGenerateRequest>,
) -> Response {
    if !state.is_ready() {
        return loading_503_response();
    }
    if let Some(ref opts) = req.options {
        if let Err(resp) = validate_sampling_params(
            opts.temperature,
            opts.top_p,
            opts.min_p,
            opts.repeat_penalty,
            opts.num_predict.filter(|&n| n > 0).map(|n| n as usize),
        ) {
            return resp;
        }
    }
    let t0 = Instant::now();
    let model = req.model.unwrap_or_else(|| state.backend.model_id());
    let want_stream = req.stream.unwrap_or(true);
    let prompt = match req.system.filter(|s| !s.is_empty()) {
        Some(sys) => format!("{sys}\n\n{}", req.prompt),
        None => req.prompt,
    };
    let (mut sampler, max_tokens) = build_ollama_sampler(req.options.as_ref());
    merge_eog_tokens(&mut sampler.eog_tokens, state.backend.eog_tokens());
    let stop_strings = sampler.stop_strings.clone();
    let telemetry = state.backend.telemetry();
    let rx = Arc::clone(&state.backend).start_generation_arc(GenerationRequest {
        prompt,
        already_has_bos: false,
        max_tokens,
        sampler,
        stream: want_stream,
    });

    if want_stream {
        let stream =
            OllamaNdjsonStream::new(rx, &model, true, false, stop_strings, t0, telemetry);
        return streaming_response(NDJSON_CONTENT_TYPE, stream);
    }

    let _guard = ActiveRequestGuard::enter(telemetry);
    let mut rx = rx;
    let mut stop_filter = StopStringStreamFilter::new(stop_strings);
    let mut response = String::new();
    let mut finish_reason = "stop".to_string();
    let mut prompt_tokens = 0usize;
    let mut cached_prompt = 0usize;
    let mut completion_tokens = 0usize;
    let mut prompt_ms = 0.0_f64;
    let mut predicted_ms = 0.0_f64;
    while let Some(ev) = rx.recv().await {
        match ev {
            GenerationEvent::Token { text, .. } => {
                if !stop_filter.is_stopped() {
                    stop_filter.push_text(&text, |piece| response.push_str(piece));
                }
            }
            GenerationEvent::Done {
                finish_reason: fr,
                prompt_tokens: pt,
                cached_prompt_tokens: cp,
                completion_tokens: ct,
                prompt_ms: pm,
                predicted_ms: dm,
            } => {
                finish_reason = fr;
                prompt_tokens = pt;
                cached_prompt = cp;
                completion_tokens = ct;
                prompt_ms = pm;
                predicted_ms = dm;
                break;
            }
            GenerationEvent::Error(e) => {
                let retryable = is_transient_backend_error(&e);
                return structured_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "OFLO_ERR_GENERATION_FAILED",
                    "server_error",
                    e,
                    if retryable {
                        "Retry the request with backoff or reduce context length."
                    } else {
                        "Inspect oflo-engine stderr logs and verify model integrity."
                    },
                    retryable,
                );
            }
        }
    }
    stop_filter.finish(|tail| response.push_str(tail));
    if stop_filter.is_stopped() {
        finish_reason = "stop".to_string();
    }

    let created_at_bytes = format_unix_millis_rfc3339(unix_millis());
    let created_at = std::str::from_utf8(&created_at_bytes).unwrap_or("1970-01-01T00:00:00.000Z");
    let prompt_ns = (prompt_ms.max(0.0) * 1e6).round() as u64;
    let eval_ns = (predicted_ms.max(0.0) * 1e6).round() as u64;
    let total_ns = (t0.elapsed().as_nanos() as u64).max(prompt_ns.saturating_add(eval_ns));

    (
        StatusCode::OK,
        Json(json!({
            "model": model,
            "created_at": created_at,
            "response": response,
            "done": true,
            "done_reason": finish_reason,
            "total_duration": total_ns,
            "load_duration": 0,
            "prompt_eval_count": prompt_tokens,
            "prompt_cached_count": cached_prompt,
            "prompt_eval_duration": prompt_ns,
            "eval_count": completion_tokens,
            "eval_duration": eval_ns,
        })),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;
    use tokio::net::TcpListener;
    use tokio::sync::Notify;

    struct TestHttpBackend {
        ready: AtomicBool,
        telemetry: Arc<EngineTelemetry>,
    }

    impl HttpEngineBackend for TestHttpBackend {
        fn model_id(&self) -> String {
            "Qwen4-35B-A3B".to_string()
        }
        fn is_ready(&self) -> bool {
            self.ready.load(Ordering::Acquire)
        }
        fn telemetry(&self) -> Arc<EngineTelemetry> {
            Arc::clone(&self.telemetry)
        }
        fn tokenize(&self, text: &str, _add_special: bool) -> Result<Vec<u32>, String> {
            Ok(text.bytes().map(u32::from).collect())
        }
        fn detokenize(&self, tokens: &[u32]) -> Result<String, String> {
            Ok(tokens.iter().map(|&t| (t as u8) as char).collect())
        }
        fn format_chat(&self, messages: &[ChatMessage]) -> String {
            messages
                .iter()
                .map(|m| format!("<|{}:{}|>", m.role, m.text_content()))
                .collect::<Vec<_>>()
                .join("\n")
        }
        fn start_generation(&self, _req: GenerationRequest) -> mpsc::Receiver<GenerationEvent> {
            let (tx, rx) = mpsc::channel(8);
            let tel = Arc::clone(&self.telemetry);
            tokio::spawn(async move {
                tel.record_prefill(12, 1500, 4);
                tel.record_decode(2, 2000);
                tel.moe_cache_hits_total.fetch_add(16, Ordering::Relaxed);
                tel.spec_decode.record_step(3, 2);
                let _ = tx
                    .send(GenerationEvent::Token {
                        token_id: 1,
                        text: "hello".to_string(),
                    })
                    .await;
                let _ = tx
                    .send(GenerationEvent::Token {
                        token_id: 2,
                        text: " world".to_string(),
                    })
                    .await;
                let _ = tx
                    .send(GenerationEvent::Done {
                        finish_reason: "stop".to_string(),
                        prompt_tokens: 12,
                        cached_prompt_tokens: 4,
                        completion_tokens: 2,
                        prompt_ms: 1.5,
                        predicted_ms: 2.0,
                    })
                    .await;
            });
            rx
        }
    }

    struct ScriptedBackend {
        telemetry: Arc<EngineTelemetry>,
        tokens: Vec<String>,
        gate_after_first: Option<Arc<Notify>>,
    }

    impl HttpEngineBackend for ScriptedBackend {
        fn model_id(&self) -> String {
            "Qwen4-35B-A3B".to_string()
        }
        fn is_ready(&self) -> bool {
            true
        }
        fn telemetry(&self) -> Arc<EngineTelemetry> {
            Arc::clone(&self.telemetry)
        }
        fn tokenize(&self, text: &str, _add_special: bool) -> Result<Vec<u32>, String> {
            Ok(text.bytes().map(u32::from).collect())
        }
        fn detokenize(&self, tokens: &[u32]) -> Result<String, String> {
            Ok(tokens.iter().map(|&t| (t as u8) as char).collect())
        }
        fn format_chat(&self, messages: &[ChatMessage]) -> String {
            messages
                .iter()
                .map(|m| format!("{}:{}", m.role, m.text_content()))
                .collect::<Vec<_>>()
                .join("\n")
        }
        fn start_generation(&self, _req: GenerationRequest) -> mpsc::Receiver<GenerationEvent> {
            let cap = self.tokens.len().clamp(16, 4096);
            let (tx, rx) = mpsc::channel(cap);
            let tokens = self.tokens.clone();
            let gate = self.gate_after_first.clone();
            let tel = Arc::clone(&self.telemetry);
            tokio::spawn(async move {
                let count = tokens.len();
                tel.record_prefill(64, 1200, 16);
                for (i, text) in tokens.into_iter().enumerate() {
                    if tx
                        .send(GenerationEvent::Token {
                            token_id: (i + 1) as u32,
                            text,
                        })
                        .await
                        .is_err()
                    {
                        return;
                    }
                    if i == 0 {
                        if let Some(ref notify) = gate {
                            notify.notified().await;
                        }
                    }
                }
                tel.record_decode(count as u64, 5000);
                let _ = tx
                    .send(GenerationEvent::Done {
                        finish_reason: "stop".to_string(),
                        prompt_tokens: 64,
                        cached_prompt_tokens: 16,
                        completion_tokens: count,
                        prompt_ms: 1.2,
                        predicted_ms: 5.0,
                    })
                    .await;
            });
            rx
        }
    }

    async fn spawn_test_server(
        backend: Arc<dyn HttpEngineBackend>,
    ) -> (std::net::SocketAddr, HttpServerState, tokio::task::JoinHandle<()>) {
        let state = HttpServerState::new(backend);
        let app = build_http_router(state.clone());
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (addr, state, handle)
    }

    #[tokio::test]
    async fn health_returns_503_during_load_then_200_and_metrics_emit_dual_counters() {
        let backend = Arc::new(TestHttpBackend {
            ready: AtomicBool::new(false),
            telemetry: Arc::new(EngineTelemetry::default()),
        });
        let (addr, state, server_task) = spawn_test_server(backend.clone()).await;

        let client = reqwest::Client::new();
        // 1. Loading phase -> HTTP 503 matching multi_node_pool.rs.
        let r503 = client
            .get(format!("http://{addr}/health"))
            .send()
            .await
            .expect("health 503");
        assert_eq!(r503.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(r503.headers().get(header::RETRY_AFTER).unwrap(), "1");
        let body503 = r503.text().await.expect("503 text");
        assert!(body503.contains("Loading model"));
        assert!(body503.contains("unavailable_error"));

        // 2. Flip ready -> HTTP 200.
        backend.ready.store(true, Ordering::Release);
        state.set_ready(true);
        let r200 = client
            .get(format!("http://{addr}/health"))
            .send()
            .await
            .expect("health 200");
        assert_eq!(r200.status(), StatusCode::OK);
        let health_json: Value = r200.json().await.expect("health json");
        assert_eq!(health_json["status"], "ok");
        assert_eq!(health_json["model"], "Qwen4-35B-A3B");

        // 3. Chat completion + SSE stream.
        let chat = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&json!({
                "model": "Qwen4-35B-A3B",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": false
            }))
            .send()
            .await
            .expect("chat");
        assert_eq!(chat.status(), StatusCode::OK);
        let body: Value = chat.json().await.expect("json");
        assert_eq!(body["choices"][0]["message"]["content"], "hello world");

        // 4. Metrics must emit both oflo:* and llamacpp:* counters (including requests_processing).
        let metrics_txt = client
            .get(format!("http://{addr}/metrics"))
            .send()
            .await
            .expect("metrics")
            .text()
            .await
            .expect("text");
        assert!(metrics_txt.contains("oflo:moe_cache_hits_total 16"));
        assert!(metrics_txt.contains("llamacpp:moe_cache_hits_total 16"));
        assert!(metrics_txt.contains("llamacpp:spec_decode_num_draft_tokens_total 3"));
        assert!(metrics_txt.contains("llamacpp:spec_decode_num_accepted_tokens_total 2"));
        assert!(metrics_txt.contains("llamacpp:requests_processing 0"));
        assert!(metrics_txt.contains("oflo:ttft_ms_p50 1.500"));

        // 5. Streaming SSE chat completion + /v1/models + /tokenize + /detokenize + Ollama /api/tags.
        let sse_resp = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&json!({
                "model": "Qwen4-35B-A3B",
                "messages": [{"role": "user", "content": "stream"}],
                "stream": true
            }))
            .send()
            .await
            .expect("sse");
        assert_eq!(
            sse_resp.headers().get("x-accel-buffering").unwrap(),
            "no"
        );
        let sse_body = sse_resp.text().await.expect("sse text");
        assert!(sse_body.contains("\"content\":\"hello\""));
        assert!(sse_body.contains("\"content\":\" world\""));
        assert!(sse_body.contains("data: [DONE]"));

        // Verify every SSE JSON frame is valid JSON.
        for line in sse_body.lines() {
            if let Some(payload) = line.strip_prefix("data: ") {
                if payload != "[DONE]" {
                    let _: Value =
                        serde_json::from_str(payload).expect("valid SSE JSON chunk");
                }
            }
        }

        let models: Value = client
            .get(format!("http://{addr}/v1/models"))
            .send()
            .await
            .expect("models")
            .json()
            .await
            .expect("models json");
        assert_eq!(models["data"][0]["id"], "Qwen4-35B-A3B");

        let tok_res: Value = client
            .post(format!("http://{addr}/tokenize"))
            .json(&json!({ "content": "hi" }))
            .send()
            .await
            .expect("tokenize")
            .json()
            .await
            .expect("tok json");
        assert_eq!(tok_res["tokens"], json!([104, 105]));

        let detok_res: Value = client
            .post(format!("http://{addr}/detokenize"))
            .json(&json!({ "tokens": [104, 105] }))
            .send()
            .await
            .expect("detokenize")
            .json()
            .await
            .expect("detok json");
        assert_eq!(detok_res["content"], "hi");

        let tags: Value = client
            .get(format!("http://{addr}/api/tags"))
            .send()
            .await
            .expect("tags")
            .json()
            .await
            .expect("tags json");
        assert_eq!(tags["models"][0]["name"], "Qwen4-35B-A3B");

        server_task.abort();
    }

    #[tokio::test]
    async fn sse_zero_alloc_framing_under_50us_and_over_2000_tok_per_sec() {
        // 1. Direct pre-sized slab framing micro-benchmark across 10,000 tokens.
        let template = OpenAiChatSseTemplate::new("chatcmpl-bench-1", 1_735_689_600, "Qwen4-35B-A3B");
        let mut slab = BytesMut::with_capacity(SSE_SLAB_BYTES);
        let n_tokens = 10_000usize;
        let sample_toks = [" fn", " main", "()", " {\n", "    println!(\"", "hello\\world", "\");\n", "}"];

        let t0 = Instant::now();
        let mut total_bytes = 0usize;
        for i in 0..n_tokens {
            template.write_content_delta(&mut slab, sample_toks[i % sample_toks.len()], i == 0);
            let frozen = slab.split().freeze();
            total_bytes += frozen.len();
            drop(frozen);
        }
        let elapsed = t0.elapsed();
        let us_per_tok = (elapsed.as_secs_f64() * 1e6) / (n_tokens as f64);
        assert!(total_bytes > n_tokens * 100);
        assert!(
            us_per_tok < 50.0,
            "SSE framing must be < 50 us/tok, measured {us_per_tok:.3} us/tok"
        );
        eprintln!(
            "[W5-S06 bench] zero-alloc SSE framing: {us_per_tok:.3} us/tok ({:.0} tok/s capacity, {total_bytes} bytes)",
            1e6 / us_per_tok.max(1e-6)
        );

        // 2. Live HTTP loopback burst of 2,500 tokens proving > 2,000 tok/s with zero backpressure.
        let tokens: Vec<String> = (0..2500).map(|i| format!(" t{i}")).collect();
        let backend = Arc::new(ScriptedBackend {
            telemetry: Arc::new(EngineTelemetry::default()),
            tokens,
            gate_after_first: None,
        });
        let (addr, _state, server_task) = spawn_test_server(backend.clone()).await;
        let client = reqwest::Client::new();

        let stream_t0 = Instant::now();
        let resp = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&json!({
                "model": "Qwen4-35B-A3B",
                "messages": [{"role": "user", "content": "burst"}],
                "stream": true
            }))
            .send()
            .await
            .expect("burst req");
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.text().await.expect("burst body");
        let stream_elapsed = stream_t0.elapsed();
        let tok_per_sec = 2500.0 / stream_elapsed.as_secs_f64().max(1e-6);

        let mut content_frames = 0usize;
        for line in body.lines() {
            if let Some(payload) = line.strip_prefix("data: ") {
                if payload == "[DONE]" {
                    continue;
                }
                let v: Value = serde_json::from_str(payload).expect("valid JSON");
                if v["choices"][0]["delta"]["content"].as_str().is_some() {
                    content_frames += 1;
                }
            }
        }
        assert_eq!(content_frames, 2500);
        assert!(
            tok_per_sec > 2_000.0,
            "live HTTP SSE throughput must exceed 2,000 tok/s, measured {tok_per_sec:.1} tok/s"
        );
        eprintln!(
            "[W5-S06 bench] live HTTP SSE 2500-tok burst: {tok_per_sec:.0} tok/s ({:.2} ms)",
            stream_elapsed.as_secs_f64() * 1e3
        );
        server_task.abort();
    }

    #[tokio::test]
    async fn immediate_first_token_flush_arrives_before_second_token_is_generated() {
        let gate = Arc::new(Notify::new());
        let backend = Arc::new(ScriptedBackend {
            telemetry: Arc::new(EngineTelemetry::default()),
            tokens: vec!["FIRST".to_string(), " SECOND".to_string()],
            gate_after_first: Some(Arc::clone(&gate)),
        });
        let (addr, _state, server_task) = spawn_test_server(backend).await;
        let client = reqwest::Client::new();

        let resp = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&json!({
                "model": "Qwen4-35B-A3B",
                "messages": [{"role": "user", "content": "ttft"}],
                "stream": true
            }))
            .send()
            .await
            .expect("ttft req");
        assert_eq!(resp.status(), StatusCode::OK);

        let mut byte_stream = resp.bytes_stream();
        // Token 2 is blocked on `gate` until we explicitly notify it — chunk 1 MUST arrive now!
        let first_chunk = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            byte_stream.next(),
        )
        .await
        .expect("first token must flush immediately without waiting for token 2")
        .expect("stream item")
        .expect("bytes");
        let first_text = String::from_utf8_lossy(&first_chunk);
        assert!(first_text.contains("\"role\":\"assistant\""));
        assert!(first_text.contains("\"content\":\"FIRST\""));

        // Release token 2 and drain rest of stream.
        gate.notify_one();
        let mut rest = String::new();
        while let Some(item) = byte_stream.next().await {
            rest.push_str(&String::from_utf8_lossy(&item.expect("bytes")));
        }
        assert!(rest.contains("\"content\":\" SECOND\""));
        assert!(rest.contains("data: [DONE]"));

        server_task.abort();
    }

    #[tokio::test]
    async fn openai_and_ollama_tool_call_streaming_and_non_streaming_parity() {
        // Split across hostile token boundaries: partial `<tool`, split JSON keys, multiple calls,
        // and a non-tool `<` comparison before the tool calls.
        let scripted_tokens = vec![
            "Check a < b ".to_string(),
            "<tool".to_string(),
            "_call>{\"name\":\"read_".to_string(),
            "file\",\"arguments\":{\"path\":\"src/".to_string(),
            "lib.rs\",\"lines\":42}}</to".to_string(),
            "ol_call>\n<tool_call><function=list_dir><parameter=dir>src</parameter></function></tool_call>".to_string(),
        ];
        let backend = Arc::new(ScriptedBackend {
            telemetry: Arc::new(EngineTelemetry::default()),
            tokens: scripted_tokens,
            gate_after_first: None,
        });
        let (addr, _state, server_task) = spawn_test_server(backend.clone()).await;
        let client = reqwest::Client::new();
        let tools_spec = json!([{
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
            }
        }]);

        // 1. OpenAI SSE streaming tool calls.
        let sse = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&json!({
                "model": "Qwen4-35B-A3B",
                "messages": [{"role": "user", "content": "read lib.rs"}],
                "tools": tools_spec,
                "stream": true
            }))
            .send()
            .await
            .expect("openai sse tools")
            .text()
            .await
            .expect("sse text");

        let mut acc_content = String::new();
        let mut acc_calls: std::collections::BTreeMap<usize, (String, String, String)> =
            std::collections::BTreeMap::new();
        let mut finish_reason = String::new();
        for line in sse.lines() {
            let Some(payload) = line.strip_prefix("data: ") else {
                continue;
            };
            if payload == "[DONE]" {
                continue;
            }
            let evt: Value = serde_json::from_str(payload).expect("valid tool SSE json");
            let Some(choice) = evt["choices"].get(0) else {
                continue;
            };
            if let Some(fr) = choice["finish_reason"].as_str() {
                finish_reason = fr.to_string();
            }
            if let Some(c) = choice["delta"]["content"].as_str() {
                acc_content.push_str(c);
            }
            if let Some(tcs) = choice["delta"]["tool_calls"].as_array() {
                for tc in tcs {
                    let idx = tc["index"].as_u64().unwrap_or(0) as usize;
                    let entry = acc_calls.entry(idx).or_default();
                    if let Some(id) = tc["id"].as_str() {
                        entry.0 = id.to_string();
                    }
                    if let Some(name) = tc["function"]["name"].as_str() {
                        entry.1.push_str(name);
                    }
                    if let Some(args) = tc["function"]["arguments"].as_str() {
                        entry.2.push_str(args);
                    }
                }
            }
        }
        assert_eq!(acc_content.trim(), "Check a < b");
        assert_eq!(finish_reason, "tool_calls");
        assert_eq!(acc_calls.len(), 2);
        assert_eq!(acc_calls[&0].1, "read_file");
        let args0: Value = serde_json::from_str(&acc_calls[&0].2).expect("valid args0 json");
        assert_eq!(args0, json!({"path": "src/lib.rs", "lines": 42}));
        assert_eq!(acc_calls[&1].1, "list_dir");
        let args1: Value = serde_json::from_str(&acc_calls[&1].2).expect("valid args1 json");
        assert_eq!(args1, json!({"dir": "src"}));

        // 2. OpenAI non-streaming tool calls.
        let oai_json: Value = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&json!({
                "model": "Qwen4-35B-A3B",
                "messages": [{"role": "user", "content": "read lib.rs"}],
                "tools": tools_spec,
                "stream": false
            }))
            .send()
            .await
            .expect("openai json tools")
            .json()
            .await
            .expect("json");
        assert_eq!(oai_json["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(
            oai_json["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "read_file"
        );
        assert_eq!(
            oai_json["choices"][0]["message"]["tool_calls"][1]["function"]["name"],
            "list_dir"
        );

        // 3. Ollama NDJSON streaming `/api/chat` tool calls (arguments MUST be JSON objects!).
        let ndjson = client
            .post(format!("http://{addr}/api/chat"))
            .json(&json!({
                "model": "Qwen4-35B-A3B",
                "messages": [{"role": "user", "content": "read lib.rs"}],
                "tools": tools_spec,
                "stream": true
            }))
            .send()
            .await
            .expect("ollama chat stream")
            .text()
            .await
            .expect("ndjson");

        let mut ollama_tcs: Vec<Value> = Vec::new();
        let mut saw_done = false;
        let mut done_reason = String::new();
        for line in ndjson.lines().filter(|l| !l.trim().is_empty()) {
            let v: Value = serde_json::from_str(line).expect("valid ndjson line");
            if let Some(arr) = v["message"]["tool_calls"].as_array() {
                ollama_tcs.extend(arr.iter().cloned());
            }
            if v["done"].as_bool() == Some(true) {
                saw_done = true;
                done_reason = v["done_reason"].as_str().unwrap_or("").to_string();
            }
        }
        assert!(saw_done);
        assert_eq!(done_reason, "tool_calls");
        assert_eq!(ollama_tcs.len(), 2);
        assert_eq!(ollama_tcs[0]["function"]["name"], "read_file");
        assert_eq!(
            ollama_tcs[0]["function"]["arguments"],
            json!({"path": "src/lib.rs", "lines": 42})
        );
        assert_eq!(ollama_tcs[1]["function"]["name"], "list_dir");
        assert_eq!(ollama_tcs[1]["function"]["arguments"], json!({"dir": "src"}));

        // 4. Ollama non-streaming `/api/chat` tool calls.
        let ollama_json: Value = client
            .post(format!("http://{addr}/api/chat"))
            .json(&json!({
                "model": "Qwen4-35B-A3B",
                "messages": [{"role": "user", "content": "read lib.rs"}],
                "tools": tools_spec,
                "stream": false
            }))
            .send()
            .await
            .expect("ollama chat json")
            .json()
            .await
            .expect("json");
        assert_eq!(ollama_json["done"], true);
        assert_eq!(ollama_json["done_reason"], "tool_calls");
        assert_eq!(
            ollama_json["message"]["tool_calls"][0]["function"]["arguments"]["path"],
            "src/lib.rs"
        );

        server_task.abort();
    }

    #[tokio::test]
    async fn completions_and_ollama_generate_support_streaming_and_non_streaming() {
        let backend = Arc::new(ScriptedBackend {
            telemetry: Arc::new(EngineTelemetry::default()),
            tokens: vec!["fn ".to_string(), "add(a: i32) -> i32".to_string()],
            gate_after_first: None,
        });
        let (addr, _state, server_task) = spawn_test_server(backend).await;
        let client = reqwest::Client::new();

        // 1. /v1/completions streaming SSE.
        let cmpl_sse = client
            .post(format!("http://{addr}/v1/completions"))
            .json(&json!({
                "model": "Qwen4-35B-A3B",
                "prompt": "write rust",
                "stream": true
            }))
            .send()
            .await
            .expect("cmpl sse")
            .text()
            .await
            .expect("text");
        let mut cmpl_text = String::new();
        for line in cmpl_sse.lines() {
            if let Some(payload) = line.strip_prefix("data: ") {
                if payload == "[DONE]" {
                    continue;
                }
                let v: Value = serde_json::from_str(payload).expect("valid cmpl sse json");
                if let Some(t) = v["choices"][0]["text"].as_str() {
                    cmpl_text.push_str(t);
                }
            }
        }
        assert_eq!(cmpl_text, "fn add(a: i32) -> i32");
        assert!(cmpl_sse.contains("data: [DONE]"));

        // 2. /v1/completions non-streaming JSON.
        let cmpl_json: Value = client
            .post(format!("http://{addr}/v1/completions"))
            .json(&json!({
                "model": "Qwen4-35B-A3B",
                "prompt": "write rust",
                "stream": false
            }))
            .send()
            .await
            .expect("cmpl json")
            .json()
            .await
            .expect("json");
        assert_eq!(cmpl_json["choices"][0]["text"], "fn add(a: i32) -> i32");

        // 3. /api/generate streaming NDJSON (default stream=true when omitted).
        let gen_ndjson = client
            .post(format!("http://{addr}/api/generate"))
            .json(&json!({
                "model": "Qwen4-35B-A3B",
                "prompt": "write rust",
                "options": { "temperature": 0.0, "num_predict": 32 }
            }))
            .send()
            .await
            .expect("gen stream")
            .text()
            .await
            .expect("ndjson");
        let mut gen_text = String::new();
        let mut saw_done = false;
        for line in gen_ndjson.lines().filter(|l| !l.trim().is_empty()) {
            let v: Value = serde_json::from_str(line).expect("valid generate ndjson");
            if let Some(r) = v["response"].as_str() {
                gen_text.push_str(r);
            }
            if v["done"].as_bool() == Some(true) {
                saw_done = true;
                assert_eq!(v["eval_count"], 2);
                assert_eq!(v["prompt_eval_count"], 64);
                assert_eq!(v["prompt_cached_count"], 16);
            }
        }
        assert!(saw_done);
        assert_eq!(gen_text, "fn add(a: i32) -> i32");

        // 4. /api/generate non-streaming JSON.
        let gen_json: Value = client
            .post(format!("http://{addr}/api/generate"))
            .json(&json!({
                "model": "Qwen4-35B-A3B",
                "prompt": "write rust",
                "stream": false
            }))
            .send()
            .await
            .expect("gen json")
            .json()
            .await
            .expect("json");
        assert_eq!(gen_json["response"], "fn add(a: i32) -> i32");
        assert_eq!(gen_json["done"], true);

        server_task.abort();
    }

    #[test]
    fn lock_free_prometheus_metrics_ring_and_rfc3339_formatting() {
        assert_eq!(
            std::str::from_utf8(&format_unix_millis_rfc3339(0)).unwrap(),
            "1970-01-01T00:00:00.000Z"
        );
        assert_eq!(
            std::str::from_utf8(&format_unix_millis_rfc3339(1_735_689_600_123)).unwrap(),
            "2025-01-01T00:00:00.123Z"
        );

        let tel = Arc::new(EngineTelemetry::default());
        let mut handles = Vec::new();
        for t in 0..4u64 {
            let tel_c = Arc::clone(&tel);
            handles.push(std::thread::spawn(move || {
                for i in 1..=32u64 {
                    let _g = ActiveRequestGuard::enter(Arc::clone(&tel_c));
                    tel_c.record_prefill(16, 1000 + t * 100 + i, 4);
                    tel_c.record_decode(8, 2000);
                    tel_c.record_sse_frame(180, 350 + i);
                    tel_c.moe_cache_hits_total.fetch_add(4, Ordering::Relaxed);
                    tel_c.moe_cache_misses_total.fetch_add(1, Ordering::Relaxed);
                    tel_c.spec_decode.record_step(2, 1);
                }
            }));
        }
        for h in handles {
            h.join().expect("thread join");
        }

        let t0 = Instant::now();
        let mut render_bytes = 0usize;
        for _ in 0..1000 {
            let b = tel.render_prometheus_bytes();
            render_bytes = b.len();
        }
        let prom_us = (t0.elapsed().as_secs_f64() * 1e6) / 1000.0;
        assert!(render_bytes > 800);
        eprintln!("[W5-S06 bench] lock-free Prometheus render: {prom_us:.3} us/scrape ({render_bytes} bytes)");

        let text = tel.render_prometheus();
        assert!(text.contains("oflo:requests_processing 0\n"));
        assert!(text.contains("llamacpp:requests_processing 0\n"));
        assert!(text.contains("oflo:requests_total 128\n"));
        assert!(text.contains("oflo:moe_cache_hits_total 512\n"));
        assert!(text.contains("llamacpp:moe_cache_hits_total 512\n"));
        assert!(text.contains("oflo:moe_cache_misses_total 128\n"));
        assert!(text.contains("llamacpp:moe_cache_misses_total 128\n"));
        assert!(text.contains("oflo:spec_decode_num_drafts_total 128\n"));
        assert!(text.contains("llamacpp:spec_decode_num_drafts_total 128\n"));
        assert!(text.contains("oflo:spec_decode_num_accepted_tokens_per_pos_total{position=\"0\"} 128\n"));
        assert!(text.contains("llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\"0\"} 128\n"));
        assert!(text.contains("oflo:ttft_ms_p50 "));
        assert!(text.contains("oflo:sse_frame_us_p99 "));
    }

    #[test]
    fn json_escaping_handles_control_chars_quotes_backslashes_and_utf8() {
        let mut buf = BytesMut::new();
        push_json_escaped_bytes(&mut buf, "a\"b\\c\nd\re\tf\x08g\x0ch\x01🚀");
        let parsed: String = serde_json::from_slice(&buf).expect("valid escaped JSON string");
        assert_eq!(parsed, "a\"b\\c\nd\re\tf\x08g\x0ch\x01🚀");
    }

    #[test]
    fn tool_call_parser_handles_reversed_keys_string_args_and_unclosed_fallback() {
        let mut parser = ToolCallStreamParser::new(true);
        let mut completed: Vec<(String, String)> = Vec::new();
        let mut content = String::new();

        // Reversed keys (`arguments` before `name`), string-encoded arguments, and truncated tail.
        let chunks = [
            "pre ",
            "<tool_call>{\"arguments\":{\"k\":\"v\"},\"name\":\"rev_fn\"}</tool_call>",
            "<tool_call>{\"name\":\"str_fn\",\"arguments\":\"{\\\"a\\\":1}\"}</tool_call>",
            "<tool_call>not-valid-json",
        ];
        for c in chunks {
            parser.push_text(c, |act| match act {
                ToolStreamAction::Content(s) => content.push_str(s),
                ToolStreamAction::ToolComplete {
                    name,
                    arguments_json,
                    ..
                } => completed.push((name.to_string(), arguments_json.to_string())),
                _ => {}
            });
        }
        parser.finish(|act| match act {
            ToolStreamAction::Content(s) => content.push_str(s),
            ToolStreamAction::ToolComplete {
                name,
                arguments_json,
                ..
            } => completed.push((name.to_string(), arguments_json.to_string())),
            _ => {}
        });

        assert_eq!(completed.len(), 2);
        assert_eq!(completed[0].0, "rev_fn");
        assert_eq!(
            serde_json::from_str::<Value>(&completed[0].1).unwrap(),
            json!({"k": "v"})
        );
        assert_eq!(completed[1].0, "str_fn");
        assert_eq!(
            serde_json::from_str::<Value>(&completed[1].1).unwrap(),
            json!({"a": 1})
        );
        assert_eq!(content, "pre <tool_call>not-valid-json");
    }

    #[tokio::test]
    async fn loading_503_gates_all_inference_and_tokenizer_routes() {
        let backend = Arc::new(TestHttpBackend {
            ready: AtomicBool::new(false),
            telemetry: Arc::new(EngineTelemetry::default()),
        });
        let (addr, _state, server_task) = spawn_test_server(backend).await;
        let client = reqwest::Client::new();

        for (path, payload) in [
            ("/v1/chat/completions", json!({"messages": [{"role":"user","content":"x"}]})),
            ("/v1/completions", json!({"prompt": "x"})),
            ("/v1/tokenize", json!({"text": "hello"})),
            ("/v1/detokenize", json!({"tokens": [104]})),
            ("/api/chat", json!({"messages": [{"role":"user","content":"x"}]})),
            ("/api/generate", json!({"prompt": "x"})),
        ] {
            let resp = client
                .post(format!("http://{addr}{path}"))
                .json(&payload)
                .send()
                .await
                .expect("503 route");
            assert_eq!(
                resp.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "route {path} must return 503 while loading"
            );
            let err_json: Value = resp.json().await.expect("structured 503 json");
            assert_eq!(err_json["error"]["code"], "OFLO_ERR_MODEL_LOADING");
            assert_eq!(err_json["error"]["retryable"], true);
            assert!(err_json["error"]["remediation"].as_str().is_some_and(|s| !s.is_empty()));
        }

        server_task.abort();
    }

    struct FailingHttpBackend {
        telemetry: Arc<EngineTelemetry>,
        err_msg: String,
    }

    impl HttpEngineBackend for FailingHttpBackend {
        fn model_id(&self) -> String {
            "Qwen4-35B-A3B".to_string()
        }
        fn is_ready(&self) -> bool {
            true
        }
        fn telemetry(&self) -> Arc<EngineTelemetry> {
            Arc::clone(&self.telemetry)
        }
        fn tokenize(&self, _text: &str, _add_special: bool) -> Result<Vec<u32>, String> {
            Err("tokenizer table missing".to_string())
        }
        fn detokenize(&self, _tokens: &[u32]) -> Result<String, String> {
            Err("token id out of vocab range".to_string())
        }
        fn format_chat(&self, _messages: &[ChatMessage]) -> String {
            "prompt".to_string()
        }
        fn start_generation(&self, _req: GenerationRequest) -> mpsc::Receiver<GenerationEvent> {
            let (tx, rx) = mpsc::channel(4);
            let msg = self.err_msg.clone();
            tokio::spawn(async move {
                let _ = tx.send(GenerationEvent::Error(msg)).await;
            });
            rx
        }
    }

    #[tokio::test]
    async fn structured_json_errors_for_400_422_and_500_responses() {
        let backend = Arc::new(FailingHttpBackend {
            telemetry: Arc::new(EngineTelemetry::default()),
            err_msg: "CUDA out of memory during decode".to_string(),
        });
        let (addr, _state, server_task) = spawn_test_server(backend).await;
        let client = reqwest::Client::new();

        // 1. 400 Bad Request on malformed JSON syntax
        let r400 = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .header(header::CONTENT_TYPE, JSON_CONTENT_TYPE)
            .body("{not valid json")
            .send()
            .await
            .expect("400 req");
        assert_eq!(r400.status(), StatusCode::BAD_REQUEST);
        let j400: Value = r400.json().await.expect("400 json");
        assert_eq!(j400["error"]["code"], "OFLO_ERR_INVALID_JSON");
        assert_eq!(j400["error"]["retryable"], false);
        assert_eq!(j400["error"]["http_status"], 400);
        assert!(j400["error"]["remediation"].as_str().is_some_and(|s| !s.is_empty()));

        // 2. 422 Unprocessable Entity on empty messages
        let r422_empty = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&json!({"messages": []}))
            .send()
            .await
            .expect("422 empty");
        assert_eq!(r422_empty.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let j422_empty: Value = r422_empty.json().await.expect("422 empty json");
        assert_eq!(j422_empty["error"]["code"], "OFLO_ERR_EMPTY_MESSAGES");
        assert_eq!(j422_empty["error"]["retryable"], false);

        // 3. 422 Unprocessable Entity on invalid sampling params
        let r422_temp = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&json!({
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": -1.5
            }))
            .send()
            .await
            .expect("422 temp");
        assert_eq!(r422_temp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let j422_temp: Value = r422_temp.json().await.expect("422 temp json");
        assert_eq!(j422_temp["error"]["code"], "OFLO_ERR_INVALID_SAMPLING_PARAMS");

        // 4. 422 Unprocessable Entity on JSON type mismatch
        let r422_type = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&json!({"messages": "not-an-array"}))
            .send()
            .await
            .expect("422 type");
        assert_eq!(r422_type.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let j422_type: Value = r422_type.json().await.expect("422 type json");
        assert_eq!(j422_type["error"]["code"], "OFLO_ERR_UNPROCESSABLE_ENTITY");

        // 5. 500 Internal Server Error on backend generation failure (transient OOM -> retryable=true)
        let r500 = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&json!({
                "messages": [{"role": "user", "content": "hi"}],
                "stream": false
            }))
            .send()
            .await
            .expect("500 gen");
        assert_eq!(r500.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let j500: Value = r500.json().await.expect("500 json");
        assert_eq!(j500["error"]["code"], "OFLO_ERR_GENERATION_FAILED");
        assert_eq!(j500["error"]["retryable"], true);
        assert_eq!(j500["error"]["http_status"], 500);

        // 6. 500 Internal Server Error on tokenize failure (non-transient -> retryable=false)
        let r500_tok = client
            .post(format!("http://{addr}/tokenize"))
            .json(&json!({"content": "hello"}))
            .send()
            .await
            .expect("500 tok");
        assert_eq!(r500_tok.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let j500_tok: Value = r500_tok.json().await.expect("500 tok json");
        assert_eq!(j500_tok["error"]["code"], "OFLO_ERR_TOKENIZATION_FAILED");
        assert_eq!(j500_tok["error"]["retryable"], false);

        server_task.abort();
    }

    struct CapturingBackend {
        telemetry: Arc<EngineTelemetry>,
        eog: Vec<u32>,
        captured_requests: std::sync::Mutex<Vec<GenerationRequest>>,
        captured_thinking: std::sync::Mutex<Vec<Option<bool>>>,
    }

    impl HttpEngineBackend for CapturingBackend {
        fn model_id(&self) -> String {
            "DeepSeek-V4.1-Test".to_string()
        }
        fn is_ready(&self) -> bool {
            true
        }
        fn telemetry(&self) -> Arc<EngineTelemetry> {
            Arc::clone(&self.telemetry)
        }
        fn tokenize(&self, text: &str, _add_special: bool) -> Result<Vec<u32>, String> {
            Ok(text.bytes().map(u32::from).collect())
        }
        fn detokenize(&self, tokens: &[u32]) -> Result<String, String> {
            Ok(tokens.iter().map(|&t| (t as u8) as char).collect())
        }
        fn format_chat(&self, messages: &[ChatMessage]) -> String {
            self.format_chat_with_options(messages, None).text
        }
        fn format_chat_with_options(
            &self,
            messages: &[ChatMessage],
            enable_thinking: Option<bool>,
        ) -> oflo_gguf::FormattedPrompt {
            self.captured_thinking
                .lock()
                .unwrap()
                .push(enable_thinking);
            let mut text = String::from("<|begin_of_text|>");
            for m in messages {
                text.push_str(&format!("<|{}|>{}", m.role, m.text_content()));
            }
            if enable_thinking == Some(false) {
                text.push_str("<think>\n\n</think>\n\n");
            } else if enable_thinking == Some(true) {
                text.push_str("<think>\n");
            }
            oflo_gguf::FormattedPrompt {
                text,
                already_has_bos: true,
            }
        }
        fn eog_tokens(&self) -> Vec<u32> {
            self.eog.clone()
        }
        fn start_generation(&self, req: GenerationRequest) -> mpsc::Receiver<GenerationEvent> {
            self.captured_requests.lock().unwrap().push(req);
            let (tx, rx) = mpsc::channel(4);
            tokio::spawn(async move {
                let _ = tx
                    .send(GenerationEvent::Token {
                        token_id: 10,
                        text: "ok".to_string(),
                    })
                    .await;
                let _ = tx
                    .send(GenerationEvent::Done {
                        finish_reason: "stop".to_string(),
                        prompt_tokens: 4,
                        cached_prompt_tokens: 0,
                        completion_tokens: 1,
                        prompt_ms: 1.0,
                        predicted_ms: 1.0,
                    })
                    .await;
            });
            rx
        }
    }

    #[tokio::test]
    async fn formatted_prompt_already_has_bos_enable_thinking_and_eog_tokens_wiring() {
        let backend = Arc::new(CapturingBackend {
            telemetry: Arc::new(EngineTelemetry::default()),
            eog: vec![151_643, 151_645],
            captured_requests: std::sync::Mutex::new(Vec::new()),
            captured_thinking: std::sync::Mutex::new(Vec::new()),
        });
        let (addr, _state, server_task) = spawn_test_server(backend.clone()).await;
        let client = reqwest::Client::new();

        // 1. /v1/chat/completions with chat_template_kwargs.enable_thinking = false
        let r1 = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&json!({
                "messages": [{"role": "user", "content": "2+2?"}],
                "chat_template_kwargs": { "enable_thinking": false },
                "stream": false
            }))
            .send()
            .await
            .expect("chat kwargs");
        assert_eq!(r1.status(), StatusCode::OK);

        // 2. /v1/chat/completions with top-level enable_thinking = true
        let r2 = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&json!({
                "messages": [{"role": "user", "content": "prove it"}],
                "enable_thinking": true,
                "stream": false
            }))
            .send()
            .await
            .expect("chat top-level");
        assert_eq!(r2.status(), StatusCode::OK);

        // 3. Ollama /api/chat with think = false
        let r3 = client
            .post(format!("http://{addr}/api/chat"))
            .json(&json!({
                "messages": [{"role": "user", "content": "hi"}],
                "think": false,
                "stream": false
            }))
            .send()
            .await
            .expect("ollama chat think");
        assert_eq!(r3.status(), StatusCode::OK);

        // 4. Raw /v1/completions -> already_has_bos = false, still receives backend eog_tokens
        let r4 = client
            .post(format!("http://{addr}/v1/completions"))
            .json(&json!({
                "prompt": "fn main() {",
                "stream": false
            }))
            .send()
            .await
            .expect("completions");
        assert_eq!(r4.status(), StatusCode::OK);

        // 5. Raw /api/generate -> already_has_bos = false, still receives backend eog_tokens
        let r5 = client
            .post(format!("http://{addr}/api/generate"))
            .json(&json!({
                "prompt": "fn main() {",
                "stream": false
            }))
            .send()
            .await
            .expect("ollama generate");
        assert_eq!(r5.status(), StatusCode::OK);

        let thinking = backend.captured_thinking.lock().unwrap().clone();
        assert_eq!(thinking, vec![Some(false), Some(true), Some(false)]);

        let reqs = backend.captured_requests.lock().unwrap().clone();
        assert_eq!(reqs.len(), 5);
        assert!(reqs[0].already_has_bos);
        assert!(reqs[0].prompt.contains("<think>\n\n</think>\n\n"));
        assert_eq!(reqs[0].sampler.eog_tokens, vec![151_643, 151_645]);

        assert!(reqs[1].already_has_bos);
        assert!(reqs[1].prompt.ends_with("<think>\n"));
        assert_eq!(reqs[1].sampler.eog_tokens, vec![151_643, 151_645]);

        assert!(reqs[2].already_has_bos);
        assert!(reqs[2].prompt.contains("<think>\n\n</think>\n\n"));
        assert_eq!(reqs[2].sampler.eog_tokens, vec![151_643, 151_645]);

        assert!(!reqs[3].already_has_bos);
        assert_eq!(reqs[3].sampler.eog_tokens, vec![151_643, 151_645]);

        assert!(!reqs[4].already_has_bos);
        assert_eq!(reqs[4].sampler.eog_tokens, vec![151_643, 151_645]);

        server_task.abort();
    }

    #[tokio::test]
    async fn streaming_and_non_streaming_cross_chunk_stop_strings_and_utf8_tail_flush() {
        // 1. Cross-chunk ASCII stop string (`\nUser:`) across token boundaries must not leak `\n` or `User`.
        let backend_stop = Arc::new(ScriptedBackend {
            telemetry: Arc::new(EngineTelemetry::default()),
            tokens: vec![
                "Hello ".to_string(),
                "world".to_string(),
                "\n".to_string(),
                "User".to_string(),
                ": trailing ignored".to_string(),
            ],
            gate_after_first: None,
        });
        let (addr, _state, server_task) = spawn_test_server(backend_stop).await;
        let client = reqwest::Client::new();

        // Streaming OpenAI chat SSE
        let sse = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&json!({
                "messages": [{"role": "user", "content": "hi"}],
                "stop": ["\nUser:"],
                "stream": true
            }))
            .send()
            .await
            .expect("stop sse")
            .text()
            .await
            .expect("sse text");
        let mut sse_content = String::new();
        let mut finish_reason = String::new();
        for line in sse.lines() {
            let Some(payload) = line.strip_prefix("data: ") else {
                continue;
            };
            if payload == "[DONE]" {
                continue;
            }
            let v: Value = serde_json::from_str(payload).expect("valid sse json");
            if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
                sse_content.push_str(c);
            }
            if let Some(fr) = v["choices"][0]["finish_reason"].as_str() {
                finish_reason = fr.to_string();
            }
        }
        assert_eq!(sse_content, "Hello world");
        assert_eq!(finish_reason, "stop");

        // Non-streaming OpenAI chat JSON
        let non_stream: Value = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&json!({
                "messages": [{"role": "user", "content": "hi"}],
                "stop": ["\nUser:"],
                "stream": false
            }))
            .send()
            .await
            .expect("stop json")
            .json()
            .await
            .expect("json");
        assert_eq!(non_stream["choices"][0]["message"]["content"], "Hello world");
        assert_eq!(non_stream["choices"][0]["finish_reason"], "stop");

        // Streaming Ollama /api/chat NDJSON
        let ndjson = client
            .post(format!("http://{addr}/api/chat"))
            .json(&json!({
                "messages": [{"role": "user", "content": "hi"}],
                "options": { "stop": ["\nUser:"] },
                "stream": true
            }))
            .send()
            .await
            .expect("ollama stop ndjson")
            .text()
            .await
            .expect("ndjson");
        let mut ollama_content = String::new();
        for line in ndjson.lines().filter(|l| !l.trim().is_empty()) {
            let v: Value = serde_json::from_str(line).expect("valid ndjson");
            if let Some(c) = v["message"]["content"].as_str() {
                ollama_content.push_str(c);
            }
        }
        assert_eq!(ollama_content, "Hello world");
        server_task.abort();

        // 2. Multi-byte UTF-8 stop strings (`—END—`, `停止`) + empty detokenizer-buffer chunks on /v1/completions SSE
        let backend_utf8 = Arc::new(ScriptedBackend {
            telemetry: Arc::new(EngineTelemetry::default()),
            tokens: vec![
                "".to_string(),
                "回答：".to_string(),
                "42 🚀".to_string(),
                "—".to_string(),
                "EN".to_string(),
                "D—extra".to_string(),
            ],
            gate_after_first: None,
        });
        let (addr2, _state2, server_task2) = spawn_test_server(backend_utf8).await;
        let cmpl_sse = client
            .post(format!("http://{addr2}/v1/completions"))
            .json(&json!({
                "prompt": "calc",
                "stop": ["—END—", "停止"],
                "stream": true
            }))
            .send()
            .await
            .expect("utf8 stop sse")
            .text()
            .await
            .expect("text");
        let mut cmpl_text = String::new();
        for line in cmpl_sse.lines() {
            let Some(payload) = line.strip_prefix("data: ") else {
                continue;
            };
            if payload == "[DONE]" {
                continue;
            }
            let v: Value = serde_json::from_str(payload).expect("valid utf8 sse json");
            if let Some(t) = v["choices"][0]["text"].as_str() {
                cmpl_text.push_str(t);
            }
        }
        assert_eq!(cmpl_text, "回答：42 🚀");
        server_task2.abort();

        // 3. Buffered non-matching partial stop prefix MUST flush cleanly on Done!
        let backend_tail = Arc::new(ScriptedBackend {
            telemetry: Arc::new(EngineTelemetry::default()),
            tokens: vec!["hi ".to_string(), "🚀".to_string(), "<|im_".to_string()],
            gate_after_first: None,
        });
        let (addr3, _state3, server_task3) = spawn_test_server(backend_tail).await;
        let tail_sse = client
            .post(format!("http://{addr3}/v1/chat/completions"))
            .json(&json!({
                "messages": [{"role": "user", "content": "hi"}],
                "stop": ["<|im_end|>"],
                "stream": true
            }))
            .send()
            .await
            .expect("tail sse")
            .text()
            .await
            .expect("text");
        let mut tail_content = String::new();
        for line in tail_sse.lines() {
            let Some(payload) = line.strip_prefix("data: ") else {
                continue;
            };
            if payload == "[DONE]" {
                continue;
            }
            let v: Value = serde_json::from_str(payload).expect("valid tail sse json");
            if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
                tail_content.push_str(c);
            }
        }
        assert_eq!(tail_content, "hi 🚀<|im_");
        server_task3.abort();
    }
}
