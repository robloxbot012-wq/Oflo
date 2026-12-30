//! Zero-allocation OpenAI + Ollama + Prometheus HTTP server for `oflo-engine.exe`.
//!
//! Endpoints:
//! - `GET  /health` — returns HTTP `503 Service Unavailable` while loading (matching
//!   `jstack-router/src/multi_node_pool.rs`) and HTTP `200 OK` once ready.
//! - `GET  /metrics` — exports BOTH `oflo:*` counters AND backward-compatible
//!   `llamacpp:moe_cache_*` + `llamacpp:spec_decode_*` + `llamacpp:tokens_*` Prometheus metrics.
//! - `GET  /v1/models` — OpenAI model list.
//! - `POST /v1/chat/completions` — OpenAI streaming SSE & non-streaming JSON (with `timings` + `usage`).
//! - `POST /v1/completions` — OpenAI text completions (streaming SSE & non-streaming JSON).
//! - `POST /tokenize` & `POST /v1/tokenize`
//! - `POST /detokenize` & `POST /v1/detokenize`
//! - `POST /api/chat`, `POST /api/generate`, `GET /api/tags` — Ollama drop-in compatibility.

use crate::sampler::SamplerConfig;
use crate::spec_mtp::{SpecDecodeMetrics, MAX_MTP_K};
use axum::body::Body;
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;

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
}

impl EngineTelemetry {
    pub fn record_prefill(&self, tokens: u64, elapsed_us: u64, cached_tokens: u64) {
        self.prompt_tokens_total.fetch_add(tokens, Ordering::Relaxed);
        self.prompt_time_us_total
            .fetch_add(elapsed_us, Ordering::Relaxed);
        self.last_ttft_us.store(elapsed_us, Ordering::Relaxed);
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

    /// Formats Prometheus text exposition containing BOTH native `oflo:*` counters AND
    /// backward-compatible `llamacpp:*` aliases read by Oflo v7 `jstack-router` and `Oflo.exe`.
    pub fn render_prometheus(&self) -> String {
        let prompt_toks = self.prompt_tokens_total.load(Ordering::Relaxed);
        let prompt_sec = (self.prompt_time_us_total.load(Ordering::Relaxed) as f64) / 1e6;
        let pred_toks = self.tokens_predicted_total.load(Ordering::Relaxed);
        let pred_sec = (self.tokens_predicted_time_us_total.load(Ordering::Relaxed) as f64) / 1e6;
        let moe_hits = self.moe_cache_hits_total.load(Ordering::Relaxed);
        let moe_misses = self.moe_cache_misses_total.load(Ordering::Relaxed);
        let moe_up = self.moe_cache_bytes_uploaded_total.load(Ordering::Relaxed);
        let moe_dio = self.moe_cache_dio_bytes_total.load(Ordering::Relaxed);
        let radix_hits = self.radix_prefix_hits_total.load(Ordering::Relaxed);
        let radix_toks = self.radix_cached_tokens_total.load(Ordering::Relaxed);
        let wddm_spill = self.wddm_nonlocal_spill_bytes.load(Ordering::Relaxed);
        let ttft_ms = (self.last_ttft_us.load(Ordering::Relaxed) as f64) / 1000.0;
        let spec = self.spec_decode.snapshot();

        let mut out = String::with_capacity(2048);
        let _ = writeln!(out, "# TYPE oflo:prompt_tokens_total counter");
        let _ = writeln!(out, "oflo:prompt_tokens_total {prompt_toks}");
        let _ = writeln!(out, "oflo:prompt_seconds_total {prompt_sec:.6}");
        let _ = writeln!(out, "oflo:tokens_predicted_total {pred_toks}");
        let _ = writeln!(out, "oflo:tokens_predicted_seconds_total {pred_sec:.6}");
        let _ = writeln!(out, "oflo:ttft_ms_last {ttft_ms:.3}");
        let _ = writeln!(out, "oflo:moe_cache_hits_total {moe_hits}");
        let _ = writeln!(out, "oflo:moe_cache_misses_total {moe_misses}");
        let _ = writeln!(out, "oflo:moe_cache_bytes_uploaded_total {moe_up}");
        let _ = writeln!(out, "oflo:moe_cache_dio_bytes_total {moe_dio}");
        let _ = writeln!(out, "oflo:radix_prefix_hits_total {radix_hits}");
        let _ = writeln!(out, "oflo:radix_cached_tokens_total {radix_toks}");
        let _ = writeln!(out, "oflo:wddm_nonlocal_spill_bytes {wddm_spill}");
        let _ = writeln!(
            out,
            "oflo:spec_decode_num_drafts_total {}",
            spec.num_drafts_total
        );
        let _ = writeln!(
            out,
            "oflo:spec_decode_num_draft_tokens_total {}",
            spec.num_draft_tokens_total
        );
        let _ = writeln!(
            out,
            "oflo:spec_decode_num_accepted_tokens_total {}",
            spec.num_accepted_tokens_total
        );
        for pos in 0..MAX_MTP_K {
            let _ = writeln!(
                out,
                "oflo:spec_decode_num_accepted_tokens_per_pos_total{{position=\"{pos}\"}} {}",
                spec.accepted_per_pos[pos]
            );
        }

        // Backward-compatible llamacpp:* counters parsed by jstack-router & Oflo.exe monitor.
        let _ = writeln!(out, "llamacpp:prompt_tokens_total {prompt_toks}");
        let _ = writeln!(out, "llamacpp:prompt_seconds_total {prompt_sec:.6}");
        let _ = writeln!(out, "llamacpp:tokens_predicted_total {pred_toks}");
        let _ = writeln!(
            out,
            "llamacpp:tokens_predicted_seconds_total {pred_sec:.6}"
        );
        let _ = writeln!(out, "llamacpp:moe_cache_hits_total {moe_hits}");
        let _ = writeln!(out, "llamacpp:moe_cache_misses_total {moe_misses}");
        let _ = writeln!(out, "llamacpp:moe_cache_bytes_uploaded_total {moe_up}");
        let _ = writeln!(out, "llamacpp:moe_cache_dio_bytes_total {moe_dio}");
        let _ = writeln!(
            out,
            "llamacpp:spec_decode_num_drafts_total {}",
            spec.num_drafts_total
        );
        let _ = writeln!(
            out,
            "llamacpp:spec_decode_num_draft_tokens_total {}",
            spec.num_draft_tokens_total
        );
        let _ = writeln!(
            out,
            "llamacpp:spec_decode_num_accepted_tokens_total {}",
            spec.num_accepted_tokens_total
        );
        for pos in 0..MAX_MTP_K {
            let _ = writeln!(
                out,
                "llamacpp:spec_decode_num_accepted_tokens_per_pos_total{{position=\"{pos}\"}} {}",
                spec.accepted_per_pos[pos]
            );
        }
        out
    }
}

/// Request handed from the HTTP layer to [`HttpEngineBackend`].
#[derive(Debug, Clone)]
pub struct GenerationRequest {
    pub prompt: String,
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
    fn start_generation(&self, req: GenerationRequest) -> mpsc::Receiver<GenerationEvent>;
}

/// Shared Axum state holding the engine backend and explicit readiness gate.
#[derive(Clone)]
pub struct HttpServerState {
    pub backend: Arc<dyn HttpEngineBackend>,
    pub ready_override: Arc<AtomicBool>,
}

impl HttpServerState {
    pub fn new(backend: Arc<dyn HttpEngineBackend>) -> Self {
        let init_ready = backend.is_ready();
        Self {
            backend,
            ready_override: Arc::new(AtomicBool::new(init_ready)),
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

#[derive(Debug, Deserialize)]
struct ChatCompletionsRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    messages: Vec<ChatMessage>,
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

#[derive(Debug, Deserialize)]
struct OllamaChatRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    messages: Vec<ChatMessage>,
    #[serde(default)]
    stream: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct OllamaGenerateRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    stream: Option<bool>,
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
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

fn loading_503_response() -> Response {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(json!({
            "error": {
                "message": "Loading model",
                "type": "unavailable_error",
                "code": 503
            },
            "status": "loading model"
        })),
    )
        .into_response()
}

async fn handle_health(State(state): State<HttpServerState>) -> Response {
    if !state.is_ready() {
        return loading_503_response();
    }
    (
        StatusCode::OK,
        Json(json!({
            "status": "ok",
            "engine": "oflo-engine",
            "version": "8.0.0",
            "model": state.backend.model_id(),
        })),
    )
        .into_response()
}

async fn handle_metrics(State(state): State<HttpServerState>) -> Response {
    let body = state.backend.telemetry().render_prometheus();
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")],
        body,
    )
        .into_response()
}

async fn handle_models(State(state): State<HttpServerState>) -> Response {
    let id = state.backend.model_id();
    let created = unix_secs();
    (
        StatusCode::OK,
        Json(json!({
            "object": "list",
            "data": [{
                "id": id,
                "object": "model",
                "created": created,
                "owned_by": "oflo-engine",
            }]
        })),
    )
        .into_response()
}

async fn handle_tokenize(
    State(state): State<HttpServerState>,
    Json(req): Json<TokenizeRequest>,
) -> Response {
    if !state.is_ready() {
        return loading_503_response();
    }
    let input = if !req.content.is_empty() {
        req.content
    } else {
        req.text
    };
    match state.backend.tokenize(&input, req.add_special) {
        Ok(tokens) => (StatusCode::OK, Json(json!({ "tokens": tokens }))).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e })),
        )
            .into_response(),
    }
}

async fn handle_detokenize(
    State(state): State<HttpServerState>,
    Json(req): Json<DetokenizeRequest>,
) -> Response {
    if !state.is_ready() {
        return loading_503_response();
    }
    match state.backend.detokenize(&req.tokens) {
        Ok(content) => (
            StatusCode::OK,
            Json(json!({ "content": content, "text": content })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": e })),
        )
            .into_response(),
    }
}

/// Formats an OpenAI chat SSE chunk into a reusable scratch `String` (zero intermediate serde
/// DOM allocations on the hot token streaming path).
fn format_chat_sse_chunk(
    buf: &mut String,
    req_id: &str,
    created: u64,
    model: &str,
    delta_text: &str,
    finish_reason: Option<&str>,
) {
    buf.clear();
    let _ = write!(
        buf,
        "data: {{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":"
    );
    push_json_escaped(buf, model);
    buf.push_str(",\"choices\":[{\"index\":0,\"delta\":{");
    if !delta_text.is_empty() {
        buf.push_str("\"content\":");
        push_json_escaped(buf, delta_text);
    }
    buf.push_str("},\"finish_reason\":");
    match finish_reason {
        Some(r) => push_json_escaped(buf, r),
        None => buf.push_str("null"),
    }
    buf.push_str("}]}\n\n");
}

fn push_json_escaped(dst: &mut String, s: &str) {
    dst.push('"');
    for ch in s.chars() {
        match ch {
            '"' => dst.push_str("\\\""),
            '\\' => dst.push_str("\\\\"),
            '\n' => dst.push_str("\\n"),
            '\r' => dst.push_str("\\r"),
            '\t' => dst.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(dst, "\\u{:04x}", c as u32);
            }
            c => dst.push(c),
        }
    }
    dst.push('"');
}

async fn handle_chat_completions(
    State(state): State<HttpServerState>,
    Json(req): Json<ChatCompletionsRequest>,
) -> Response {
    if !state.is_ready() {
        return loading_503_response();
    }
    let model = req.model.unwrap_or_else(|| state.backend.model_id());
    let prompt = state.backend.format_chat(&req.messages);
    let max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(1024);
    let sampler = SamplerConfig {
        temperature: req.temperature.unwrap_or(0.0),
        top_k: req.top_k.unwrap_or(0),
        top_p: req.top_p.unwrap_or(1.0),
        min_p: req.min_p.unwrap_or(0.0),
        repeat_penalty: req.repeat_penalty.unwrap_or(1.0),
        frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
        presence_penalty: req.presence_penalty.unwrap_or(0.0),
        stop_strings: parse_stop_strings(req.stop.as_ref()),
        seed: req.seed.unwrap_or(0x517c_c1b7_2722_0a95),
        ..SamplerConfig::default()
    };

    let mut rx = state.backend.start_generation(GenerationRequest {
        prompt,
        max_tokens,
        sampler,
        stream: req.stream,
    });
    let created = unix_secs();
    let req_id = format!("chatcmpl-oflo-{created}");

    if req.stream {
        let stream = async_stream_sse(rx, req_id, created, model);
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream")
            .header(header::CACHE_CONTROL, "no-cache")
            .body(Body::from_stream(stream))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    }

    let mut content = String::new();
    let mut finish_reason = "stop".to_string();
    let mut prompt_tokens = 0usize;
    let mut cached_prompt = 0usize;
    let mut completion_tokens = 0usize;
    let mut prompt_ms = 0.0_f64;
    let mut predicted_ms = 0.0_f64;

    while let Some(ev) = rx.recv().await {
        match ev {
            GenerationEvent::Token { text, .. } => content.push_str(&text),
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
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": { "message": err } })),
                )
                    .into_response();
            }
        }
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
                "message": { "role": "assistant", "content": content },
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

fn async_stream_sse(
    rx: mpsc::Receiver<GenerationEvent>,
    req_id: String,
    created: u64,
    model: String,
) -> impl futures_util::Stream<Item = Result<Bytes, std::io::Error>> {
    futures_util::stream::unfold(
        (rx, String::with_capacity(512), false, req_id, created, model),
        |(mut rx, mut scratch, done, req_id, created, model)| async move {
            if done {
                return None;
            }
            match rx.recv().await {
                Some(GenerationEvent::Token { text, .. }) => {
                    format_chat_sse_chunk(&mut scratch, &req_id, created, &model, &text, None);
                    let chunk = Bytes::copy_from_slice(scratch.as_bytes());
                    Some((Ok(chunk), (rx, scratch, false, req_id, created, model)))
                }
                Some(GenerationEvent::Done {
                    finish_reason,
                    prompt_tokens,
                    cached_prompt_tokens,
                    completion_tokens,
                    prompt_ms,
                    predicted_ms,
                }) => {
                    format_chat_sse_chunk(
                        &mut scratch,
                        &req_id,
                        created,
                        &model,
                        "",
                        Some(&finish_reason),
                    );
                    let _ = write!(
                        scratch,
                        "data: {{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"choices\":[],\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{completion_tokens},\"total_tokens\":{}}},\"timings\":{{\"cache_n\":{cached_prompt_tokens},\"prompt_n\":{},\"prompt_ms\":{prompt_ms:.3},\"predicted_n\":{completion_tokens},\"predicted_ms\":{predicted_ms:.3}}}}}\n\ndata: [DONE]\n\n",
                        prompt_tokens + completion_tokens,
                        prompt_tokens.saturating_sub(cached_prompt_tokens),
                    );
                    let chunk = Bytes::copy_from_slice(scratch.as_bytes());
                    Some((Ok(chunk), (rx, scratch, true, req_id, created, model)))
                }
                Some(GenerationEvent::Error(e)) => {
                    scratch.clear();
                    scratch.push_str("data: {\"error\":");
                    push_json_escaped(&mut scratch, &e);
                    scratch.push_str("}\n\ndata: [DONE]\n\n");
                    let chunk = Bytes::copy_from_slice(scratch.as_bytes());
                    Some((Ok(chunk), (rx, scratch, true, req_id, created, model)))
                }
                None => {
                    let chunk = Bytes::from_static(b"data: [DONE]\n\n");
                    Some((Ok(chunk), (rx, scratch, true, req_id, created, model)))
                }
            }
        },
    )
}

async fn handle_completions(
    State(state): State<HttpServerState>,
    Json(req): Json<CompletionsRequest>,
) -> Response {
    if !state.is_ready() {
        return loading_503_response();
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
    let sampler = SamplerConfig {
        temperature: req.temperature.unwrap_or(0.0),
        top_k: req.top_k.unwrap_or(0),
        top_p: req.top_p.unwrap_or(1.0),
        min_p: req.min_p.unwrap_or(0.0),
        stop_strings: parse_stop_strings(req.stop.as_ref()),
        seed: req.seed.unwrap_or(0x517c_c1b7_2722_0a95),
        ..SamplerConfig::default()
    };
    let mut rx = state.backend.start_generation(GenerationRequest {
        prompt,
        max_tokens: req.max_tokens.unwrap_or(256),
        sampler,
        stream: req.stream,
    });
    let created = unix_secs();
    let req_id = format!("cmpl-oflo-{created}");

    let mut text = String::new();
    let mut finish_reason = "stop".to_string();
    let mut prompt_tokens = 0usize;
    let mut cached_prompt = 0usize;
    let mut completion_tokens = 0usize;
    let mut prompt_ms = 0.0_f64;
    let mut predicted_ms = 0.0_f64;
    while let Some(ev) = rx.recv().await {
        match ev {
            GenerationEvent::Token { text: t, .. } => text.push_str(&t),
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
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": { "message": e } })),
                )
                    .into_response();
            }
        }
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
    let model = state.backend.model_id();
    (
        StatusCode::OK,
        Json(json!({
            "models": [{
                "name": model,
                "model": model,
                "details": { "family": "oflo-v8" }
            }]
        })),
    )
        .into_response()
}

async fn handle_ollama_chat(
    State(state): State<HttpServerState>,
    Json(req): Json<OllamaChatRequest>,
) -> Response {
    if !state.is_ready() {
        return loading_503_response();
    }
    let t0 = Instant::now();
    let model = req.model.unwrap_or_else(|| state.backend.model_id());
    let prompt = state.backend.format_chat(&req.messages);
    let _stream = req.stream.unwrap_or(false);
    let mut rx = state.backend.start_generation(GenerationRequest {
        prompt,
        max_tokens: 1024,
        sampler: SamplerConfig::greedy(),
        stream: false,
    });
    let mut content = String::new();
    let mut prompt_tokens = 0usize;
    let mut completion_tokens = 0usize;
    while let Some(ev) = rx.recv().await {
        match ev {
            GenerationEvent::Token { text, .. } => content.push_str(&text),
            GenerationEvent::Done {
                prompt_tokens: pt,
                completion_tokens: ct,
                ..
            } => {
                prompt_tokens = pt;
                completion_tokens = ct;
                break;
            }
            GenerationEvent::Error(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": e })),
                )
                    .into_response();
            }
        }
    }
    (
        StatusCode::OK,
        Json(json!({
            "model": model,
            "message": { "role": "assistant", "content": content },
            "done": true,
            "total_duration": t0.elapsed().as_nanos() as u64,
            "prompt_eval_count": prompt_tokens,
            "eval_count": completion_tokens,
        })),
    )
        .into_response()
}

async fn handle_ollama_generate(
    State(state): State<HttpServerState>,
    Json(req): Json<OllamaGenerateRequest>,
) -> Response {
    if !state.is_ready() {
        return loading_503_response();
    }
    let t0 = Instant::now();
    let model = req.model.unwrap_or_else(|| state.backend.model_id());
    let _stream = req.stream.unwrap_or(false);
    let mut rx = state.backend.start_generation(GenerationRequest {
        prompt: req.prompt,
        max_tokens: 1024,
        sampler: SamplerConfig::greedy(),
        stream: false,
    });
    let mut response = String::new();
    let mut prompt_tokens = 0usize;
    let mut completion_tokens = 0usize;
    while let Some(ev) = rx.recv().await {
        match ev {
            GenerationEvent::Token { text, .. } => response.push_str(&text),
            GenerationEvent::Done {
                prompt_tokens: pt,
                completion_tokens: ct,
                ..
            } => {
                prompt_tokens = pt;
                completion_tokens = ct;
                break;
            }
            GenerationEvent::Error(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": e })),
                )
                    .into_response();
            }
        }
    }
    (
        StatusCode::OK,
        Json(json!({
            "model": model,
            "response": response,
            "done": true,
            "total_duration": t0.elapsed().as_nanos() as u64,
            "prompt_eval_count": prompt_tokens,
            "eval_count": completion_tokens,
        })),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::TcpListener;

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

    #[tokio::test]
    async fn health_returns_503_during_load_then_200_and_metrics_emit_dual_counters() {
        let backend = Arc::new(TestHttpBackend {
            ready: AtomicBool::new(false),
            telemetry: Arc::new(EngineTelemetry::default()),
        });
        let state = HttpServerState::new(backend.clone());
        let app = build_http_router(state.clone());

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        // 1. Loading phase -> HTTP 503 matching multi_node_pool.rs.
        let r503 = client
            .get(format!("http://{addr}/health"))
            .send()
            .await
            .expect("health 503");
        assert_eq!(r503.status(), StatusCode::SERVICE_UNAVAILABLE);

        // 2. Flip ready -> HTTP 200.
        backend.ready.store(true, Ordering::Release);
        state.set_ready(true);
        let r200 = client
            .get(format!("http://{addr}/health"))
            .send()
            .await
            .expect("health 200");
        assert_eq!(r200.status(), StatusCode::OK);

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

        // 4. Metrics must emit both oflo:* and llamacpp:* counters.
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

        // 5. Streaming SSE chat completion + /v1/models + /tokenize + /detokenize + Ollama /api/tags.
        let sse_body = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&json!({
                "model": "Qwen4-35B-A3B",
                "messages": [{"role": "user", "content": "stream"}],
                "stream": true
            }))
            .send()
            .await
            .expect("sse")
            .text()
            .await
            .expect("sse text");
        assert!(sse_body.contains("\"content\":\"hello\""));
        assert!(sse_body.contains("data: [DONE]"));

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
}
