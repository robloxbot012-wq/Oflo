//! In-process embedded `oflo_engine::OfloEngine` runtime (`engineMode: "in-process-v8"`)
//! and zero-downtime [`InProcessVerifyBackend`] for `jstack-router`.
//!
//! Architecture (Wave 5 Slice W5-S03):
//! - True token-by-token zero-hop streaming across `/v1/chat/completions`, `/v1/completions`,
//!   `/api/chat`, and `/api/generate` with immediate Poll #1 first-token SSE/NDJSON flush.
//! - Pre-baked `BytesMut` slab wire encoder (`StreamFrameEncoder`) eliminating per-token
//!   `serde_json::Value` DOM allocations, `format!` copies, and intermediate relay tasks
//!   (`< 0.08 ms/tok` router overhead).
//! - Lock-free `AtomicU64` sequence slot leases (`1..=64`) preventing KV slot fragmentation
//!   under concurrent harness traffic, plus instant client-disconnect cancellation.
//! - Lock-free atomic router telemetry (`AtomicRouterTelemetry`) and non-blocking atomic
//!   delta `StrataCalibrationStore` bridge (`AtomicStrataCalibrator`) feeding dual
//!   `oflo:*` / `llamacpp:*` Prometheus counters for both local and speculative traffic.

use axum::{
    body::Body,
    http::{header, StatusCode},
    response::Response,
};
use bytes::{BufMut, Bytes, BytesMut};
use chrono::Utc;
use oflo_core::cluster::netcode::{
    state::{
        DraftTokenDist as NetcodeDraftTokenDist, SamplerConfig as NetcodeSamplerConfig,
        VerifyVerdict,
    },
    transport::{
        BoxFuture, NetcodeError, PrefillOutput, SpecVerifyRequest, TokenizerFingerprint,
        VerifyBackend,
    },
};
use oflo_core::strata::{
    calibration::fnv1a_hash_str, StrataCalibrationStore, StrataTelemetrySample,
};
use oflo_core::OfloConfigStore;
use oflo_engine::{
    verify_adapter::{sample_first_token_zero_copy, simd_argmax_f32, AlignedVerifyScratch},
    ActiveSamplerState, DraftTokenDist as EngineDraftTokenDist, EngineTelemetry,
    HardwareBudgetSpec, InProcessSpecVerifyRequest, InProcessVerifyAdapter, OfloEngine,
    SamplerConfig as EngineSamplerConfig,
};
use oflo_gguf::{
    format_chat_prompt_with_options, ChatMessage as GgufChatMessage, FormattedPrompt,
    StreamingUtf8Detokenizer,
};
use serde_json::Value;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, oneshot};

const STREAM_SLAB_BYTES: usize = 8192;
const STOP_CACHE_LIMIT: usize = 128;

// ============================================================================
// Zero-DOM, Zero-Copy Slab JSON / SSE / NDJSON Wire Encoder (shared w/ cluster_proxy)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StreamWireKind {
    OpenAiChat,
    OpenAiCompletions,
    OllamaChat,
    OllamaGenerate,
}

impl StreamWireKind {
    #[inline]
    pub(crate) fn is_openai(self) -> bool {
        matches!(self, Self::OpenAiChat | Self::OpenAiCompletions)
    }

    #[inline]
    pub(crate) fn stream_content_type(self) -> &'static str {
        if self.is_openai() {
            "text/event-stream; charset=utf-8"
        } else {
            "application/x-ndjson; charset=utf-8"
        }
    }
}

/// Fast ASCII-run RFC 8259 JSON string escaping directly into a `BytesMut` slab.
/// Clean ASCII/UTF-8 runs copy via a single `extend_from_slice` memcpy with zero per-char
/// formatting overhead.
#[inline]
pub(crate) fn push_json_escaped_bytes(dst: &mut BytesMut, s: &str) {
    let bytes = s.as_bytes();
    dst.put_u8(b'"');
    let mut run_start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let esc: Option<&[u8]> = match b {
            b'"' => Some(b"\\\""),
            b'\\' => Some(b"\\\\"),
            b'\n' => Some(b"\\n"),
            b'\r' => Some(b"\\r"),
            b'\t' => Some(b"\\t"),
            0x00..=0x1f => None,
            _ => continue,
        };
        if i > run_start {
            dst.extend_from_slice(&bytes[run_start..i]);
        }
        if let Some(seq) = esc {
            dst.extend_from_slice(seq);
        } else {
            const HEX: &[u8; 16] = b"0123456789abcdef";
            let buf = [
                b'\\',
                b'u',
                b'0',
                b'0',
                HEX[(b >> 4) as usize],
                HEX[(b & 0x0f) as usize],
            ];
            dst.extend_from_slice(&buf);
        }
        run_start = i + 1;
    }
    if run_start < bytes.len() {
        dst.extend_from_slice(&bytes[run_start..]);
    }
    dst.put_u8(b'"');
}

/// Fast stack-buffered unsigned integer serialization directly into `BytesMut`.
#[inline]
pub(crate) fn push_u64_bytes(dst: &mut BytesMut, mut v: u64) {
    if v == 0 {
        dst.put_u8(b'0');
        return;
    }
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    while v > 0 {
        i -= 1;
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
    }
    dst.extend_from_slice(&buf[i..]);
}

/// Fast finite fixed-3-decimal float serialization directly into `BytesMut` (NaN/neg safe).
#[inline]
pub(crate) fn push_f64_fixed3(dst: &mut BytesMut, v: f64) {
    if !v.is_finite() || v <= 0.0 {
        dst.extend_from_slice(b"0.000");
        return;
    }
    let clamped = v.min(9_000_000_000_000.0);
    let scaled = (clamped * 1000.0).round() as u64;
    let whole = scaled / 1000;
    let frac = (scaled % 1000) as usize;
    push_u64_bytes(dst, whole);
    let frac_bytes = [
        b'.',
        b'0' + (frac / 100) as u8,
        b'0' + ((frac / 10) % 10) as u8,
        b'0' + (frac % 10) as u8,
    ];
    dst.extend_from_slice(&frac_bytes);
}

#[inline]
fn iso_now_utc() -> String {
    Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

/// Pre-baked wire frame encoder backed by a reusable `BytesMut` slab.
/// Calling `encode_chunk` splits a zero-copy refcounted `Bytes` slice from the slab with
/// zero `serde_json::Value` DOM construction and zero intermediate `String` formatting.
pub(crate) struct StreamFrameEncoder {
    kind: StreamWireKind,
    first_prefix: Vec<u8>,
    delta_prefix: Vec<u8>,
    done_prefix: Vec<u8>,
    slab: BytesMut,
}

impl StreamFrameEncoder {
    pub(crate) fn new(
        kind: StreamWireKind,
        req_id: &str,
        created_unix: u64,
        model: &str,
    ) -> Self {
        let mut esc_id = BytesMut::with_capacity(req_id.len() + 4);
        push_json_escaped_bytes(&mut esc_id, req_id);
        let mut esc_model = BytesMut::with_capacity(model.len() + 4);
        push_json_escaped_bytes(&mut esc_model, model);

        let mut first_prefix = Vec::with_capacity(192);
        let mut delta_prefix = Vec::with_capacity(176);
        let mut done_prefix = Vec::with_capacity(176);

        match kind {
            StreamWireKind::OpenAiChat => {
                let mut hdr = BytesMut::with_capacity(128);
                hdr.extend_from_slice(b"data: {\"id\":");
                hdr.extend_from_slice(&esc_id);
                hdr.extend_from_slice(b",\"object\":\"chat.completion.chunk\",\"created\":");
                push_u64_bytes(&mut hdr, created_unix);
                hdr.extend_from_slice(b",\"model\":");
                hdr.extend_from_slice(&esc_model);
                hdr.extend_from_slice(b",\"choices\":[{\"index\":0,\"delta\":{");

                first_prefix.extend_from_slice(&hdr);
                first_prefix.extend_from_slice(b"\"role\":\"assistant\",\"content\":");

                delta_prefix.extend_from_slice(&hdr);
                delta_prefix.extend_from_slice(b"\"content\":");

                done_prefix.extend_from_slice(&hdr);
                done_prefix.extend_from_slice(b"},\"finish_reason\":");
            }
            StreamWireKind::OpenAiCompletions => {
                let mut hdr = BytesMut::with_capacity(128);
                hdr.extend_from_slice(b"data: {\"id\":");
                hdr.extend_from_slice(&esc_id);
                hdr.extend_from_slice(b",\"object\":\"text_completion\",\"created\":");
                push_u64_bytes(&mut hdr, created_unix);
                hdr.extend_from_slice(b",\"model\":");
                hdr.extend_from_slice(&esc_model);
                hdr.extend_from_slice(b",\"choices\":[{\"index\":0,\"text\":");

                first_prefix.extend_from_slice(&hdr);
                delta_prefix.extend_from_slice(&hdr);

                done_prefix.extend_from_slice(&hdr);
                done_prefix.extend_from_slice(b"\"\",\"finish_reason\":");
            }
            StreamWireKind::OllamaChat => {
                let iso = iso_now_utc();
                let mut hdr = BytesMut::with_capacity(128);
                hdr.extend_from_slice(b"{\"model\":");
                hdr.extend_from_slice(&esc_model);
                hdr.extend_from_slice(b",\"created_at\":\"");
                hdr.extend_from_slice(iso.as_bytes());
                hdr.extend_from_slice(b"\",\"message\":{\"role\":\"assistant\",\"content\":");

                first_prefix.extend_from_slice(&hdr);
                delta_prefix.extend_from_slice(&hdr);

                done_prefix.extend_from_slice(&hdr);
                done_prefix.extend_from_slice(b"\"\"},\"done\":true,\"done_reason\":");
            }
            StreamWireKind::OllamaGenerate => {
                let iso = iso_now_utc();
                let mut hdr = BytesMut::with_capacity(128);
                hdr.extend_from_slice(b"{\"model\":");
                hdr.extend_from_slice(&esc_model);
                hdr.extend_from_slice(b",\"created_at\":\"");
                hdr.extend_from_slice(iso.as_bytes());
                hdr.extend_from_slice(b"\",\"response\":");

                first_prefix.extend_from_slice(&hdr);
                delta_prefix.extend_from_slice(&hdr);

                done_prefix.extend_from_slice(&hdr);
                done_prefix.extend_from_slice(b"\"\",\"done\":true,\"done_reason\":");
            }
        }

        Self {
            kind,
            first_prefix,
            delta_prefix,
            done_prefix,
            slab: BytesMut::with_capacity(STREAM_SLAB_BYTES),
        }
    }

    #[inline]
    fn ensure_slab(&mut self, needed: usize) {
        if self.slab.capacity().saturating_sub(self.slab.len()) < needed {
            self.slab.reserve(needed.max(STREAM_SLAB_BYTES));
        }
    }

    /// Encodes a single streamed token/delta chunk directly into the slab and returns a
    /// zero-copy `Bytes` slice.
    #[inline]
    pub(crate) fn encode_chunk(&mut self, piece: &str, is_first: bool) -> Bytes {
        let prefix_len = if is_first {
            self.first_prefix.len()
        } else {
            self.delta_prefix.len()
        };
        self.ensure_slab(prefix_len + piece.len().saturating_mul(2) + 48);
        if is_first {
            self.slab.extend_from_slice(&self.first_prefix);
        } else {
            self.slab.extend_from_slice(&self.delta_prefix);
        }
        push_json_escaped_bytes(&mut self.slab, piece);
        match self.kind {
            StreamWireKind::OpenAiChat => {
                self.slab
                    .extend_from_slice(b"},\"finish_reason\":null}]}\n\n");
            }
            StreamWireKind::OpenAiCompletions => {
                self.slab
                    .extend_from_slice(b",\"finish_reason\":null}]}\n\n");
            }
            StreamWireKind::OllamaChat => {
                self.slab.extend_from_slice(b"},\"done\":false}\n");
            }
            StreamWireKind::OllamaGenerate => {
                self.slab.extend_from_slice(b",\"done\":false}\n");
            }
        }
        self.slab.split().freeze()
    }

    /// Encodes the terminal chunk (including `usage`/`timings` + `data: [DONE]\n\n` for OpenAI,
    /// or `done: true` + nanosecond durations for Ollama).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_done(
        &mut self,
        finish_reason: &str,
        prompt_tokens: u64,
        completion_tokens: u64,
        prompt_ms: f64,
        predicted_ms: f64,
        total_ns: u64,
    ) -> Bytes {
        self.ensure_slab(self.done_prefix.len() + 320);
        self.slab.extend_from_slice(&self.done_prefix);
        push_json_escaped_bytes(&mut self.slab, finish_reason);
        match self.kind {
            StreamWireKind::OpenAiChat => {
                let pred_tps = if predicted_ms > 0.0 && predicted_ms.is_finite() {
                    (completion_tokens as f64) / (predicted_ms / 1000.0)
                } else {
                    0.0
                };
                self.slab
                    .extend_from_slice(b"}],\"usage\":{\"prompt_tokens\":");
                push_u64_bytes(&mut self.slab, prompt_tokens);
                self.slab.extend_from_slice(b",\"completion_tokens\":");
                push_u64_bytes(&mut self.slab, completion_tokens);
                self.slab.extend_from_slice(b",\"total_tokens\":");
                push_u64_bytes(
                    &mut self.slab,
                    prompt_tokens.saturating_add(completion_tokens),
                );
                self.slab.extend_from_slice(b"},\"timings\":{\"prompt_n\":");
                push_u64_bytes(&mut self.slab, prompt_tokens);
                self.slab.extend_from_slice(b",\"prompt_ms\":");
                push_f64_fixed3(&mut self.slab, prompt_ms);
                self.slab.extend_from_slice(b",\"predicted_n\":");
                push_u64_bytes(&mut self.slab, completion_tokens);
                self.slab.extend_from_slice(b",\"predicted_ms\":");
                push_f64_fixed3(&mut self.slab, predicted_ms);
                self.slab.extend_from_slice(b",\"predicted_per_second\":");
                push_f64_fixed3(&mut self.slab, pred_tps);
                self.slab.extend_from_slice(b"}}\n\ndata: [DONE]\n\n");
            }
            StreamWireKind::OpenAiCompletions => {
                self.slab
                    .extend_from_slice(b"}],\"usage\":{\"prompt_tokens\":");
                push_u64_bytes(&mut self.slab, prompt_tokens);
                self.slab.extend_from_slice(b",\"completion_tokens\":");
                push_u64_bytes(&mut self.slab, completion_tokens);
                self.slab.extend_from_slice(b",\"total_tokens\":");
                push_u64_bytes(
                    &mut self.slab,
                    prompt_tokens.saturating_add(completion_tokens),
                );
                self.slab.extend_from_slice(b"}}\n\ndata: [DONE]\n\n");
            }
            StreamWireKind::OllamaChat | StreamWireKind::OllamaGenerate => {
                let prompt_ns = if prompt_ms.is_finite() && prompt_ms > 0.0 {
                    (prompt_ms * 1_000_000.0).round() as u64
                } else {
                    0
                };
                let eval_ns = if predicted_ms.is_finite() && predicted_ms > 0.0 {
                    (predicted_ms * 1_000_000.0).round() as u64
                } else {
                    total_ns
                };
                self.slab.extend_from_slice(b",\"total_duration\":");
                push_u64_bytes(&mut self.slab, total_ns);
                self.slab
                    .extend_from_slice(b",\"load_duration\":0,\"prompt_eval_count\":");
                push_u64_bytes(&mut self.slab, prompt_tokens);
                self.slab.extend_from_slice(b",\"prompt_eval_duration\":");
                push_u64_bytes(&mut self.slab, prompt_ns);
                self.slab.extend_from_slice(b",\"eval_count\":");
                push_u64_bytes(&mut self.slab, completion_tokens);
                self.slab.extend_from_slice(b",\"eval_duration\":");
                push_u64_bytes(&mut self.slab, eval_ns);
                self.slab.extend_from_slice(b"}\n");
            }
        }
        self.slab.split().freeze()
    }
}

/// Zero-DOM non-streaming JSON encoder for OpenAI & Ollama endpoints.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_non_stream_bytes(
    kind: StreamWireKind,
    req_id: &str,
    created_unix: u64,
    model: &str,
    content: &str,
    finish_reason: &str,
    prompt_tokens: u64,
    completion_tokens: u64,
    prompt_ms: f64,
    predicted_ms: f64,
    total_ns: u64,
) -> Bytes {
    let mut dst = BytesMut::with_capacity(content.len() + 384);
    match kind {
        StreamWireKind::OpenAiChat => {
            let pred_tps = if predicted_ms > 0.0 && predicted_ms.is_finite() {
                (completion_tokens as f64) / (predicted_ms / 1000.0)
            } else {
                0.0
            };
            dst.extend_from_slice(b"{\"id\":");
            push_json_escaped_bytes(&mut dst, req_id);
            dst.extend_from_slice(b",\"object\":\"chat.completion\",\"created\":");
            push_u64_bytes(&mut dst, created_unix);
            dst.extend_from_slice(b",\"model\":");
            push_json_escaped_bytes(&mut dst, model);
            dst.extend_from_slice(
                b",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":",
            );
            push_json_escaped_bytes(&mut dst, content);
            dst.extend_from_slice(b"},\"finish_reason\":");
            push_json_escaped_bytes(&mut dst, finish_reason);
            dst.extend_from_slice(b"}],\"usage\":{\"prompt_tokens\":");
            push_u64_bytes(&mut dst, prompt_tokens);
            dst.extend_from_slice(b",\"completion_tokens\":");
            push_u64_bytes(&mut dst, completion_tokens);
            dst.extend_from_slice(b",\"total_tokens\":");
            push_u64_bytes(&mut dst, prompt_tokens.saturating_add(completion_tokens));
            dst.extend_from_slice(b"},\"timings\":{\"prompt_n\":");
            push_u64_bytes(&mut dst, prompt_tokens);
            dst.extend_from_slice(b",\"prompt_ms\":");
            push_f64_fixed3(&mut dst, prompt_ms);
            dst.extend_from_slice(b",\"predicted_n\":");
            push_u64_bytes(&mut dst, completion_tokens);
            dst.extend_from_slice(b",\"predicted_ms\":");
            push_f64_fixed3(&mut dst, predicted_ms);
            dst.extend_from_slice(b",\"predicted_per_second\":");
            push_f64_fixed3(&mut dst, pred_tps);
            dst.extend_from_slice(b"}}");
        }
        StreamWireKind::OpenAiCompletions => {
            dst.extend_from_slice(b"{\"id\":");
            push_json_escaped_bytes(&mut dst, req_id);
            dst.extend_from_slice(b",\"object\":\"text_completion\",\"created\":");
            push_u64_bytes(&mut dst, created_unix);
            dst.extend_from_slice(b",\"model\":");
            push_json_escaped_bytes(&mut dst, model);
            dst.extend_from_slice(b",\"choices\":[{\"index\":0,\"text\":");
            push_json_escaped_bytes(&mut dst, content);
            dst.extend_from_slice(b",\"finish_reason\":");
            push_json_escaped_bytes(&mut dst, finish_reason);
            dst.extend_from_slice(b"}],\"usage\":{\"prompt_tokens\":");
            push_u64_bytes(&mut dst, prompt_tokens);
            dst.extend_from_slice(b",\"completion_tokens\":");
            push_u64_bytes(&mut dst, completion_tokens);
            dst.extend_from_slice(b",\"total_tokens\":");
            push_u64_bytes(&mut dst, prompt_tokens.saturating_add(completion_tokens));
            dst.extend_from_slice(b"}}");
        }
        StreamWireKind::OllamaChat => {
            let iso = iso_now_utc();
            let prompt_ns = if prompt_ms.is_finite() && prompt_ms > 0.0 {
                (prompt_ms * 1_000_000.0).round() as u64
            } else {
                0
            };
            let eval_ns = if predicted_ms.is_finite() && predicted_ms > 0.0 {
                (predicted_ms * 1_000_000.0).round() as u64
            } else {
                total_ns
            };
            dst.extend_from_slice(b"{\"model\":");
            push_json_escaped_bytes(&mut dst, model);
            dst.extend_from_slice(b",\"created_at\":\"");
            dst.extend_from_slice(iso.as_bytes());
            dst.extend_from_slice(b"\",\"message\":{\"role\":\"assistant\",\"content\":");
            push_json_escaped_bytes(&mut dst, content);
            dst.extend_from_slice(b"},\"done\":true,\"done_reason\":");
            push_json_escaped_bytes(&mut dst, finish_reason);
            dst.extend_from_slice(b",\"total_duration\":");
            push_u64_bytes(&mut dst, total_ns);
            dst.extend_from_slice(b",\"load_duration\":0,\"prompt_eval_count\":");
            push_u64_bytes(&mut dst, prompt_tokens);
            dst.extend_from_slice(b",\"prompt_eval_duration\":");
            push_u64_bytes(&mut dst, prompt_ns);
            dst.extend_from_slice(b",\"eval_count\":");
            push_u64_bytes(&mut dst, completion_tokens);
            dst.extend_from_slice(b",\"eval_duration\":");
            push_u64_bytes(&mut dst, eval_ns);
            dst.put_u8(b'}');
        }
        StreamWireKind::OllamaGenerate => {
            let iso = iso_now_utc();
            let prompt_ns = if prompt_ms.is_finite() && prompt_ms > 0.0 {
                (prompt_ms * 1_000_000.0).round() as u64
            } else {
                0
            };
            let eval_ns = if predicted_ms.is_finite() && predicted_ms > 0.0 {
                (predicted_ms * 1_000_000.0).round() as u64
            } else {
                total_ns
            };
            dst.extend_from_slice(b"{\"model\":");
            push_json_escaped_bytes(&mut dst, model);
            dst.extend_from_slice(b",\"created_at\":\"");
            dst.extend_from_slice(iso.as_bytes());
            dst.extend_from_slice(b"\",\"response\":");
            push_json_escaped_bytes(&mut dst, content);
            dst.extend_from_slice(b",\"done\":true,\"done_reason\":");
            push_json_escaped_bytes(&mut dst, finish_reason);
            dst.extend_from_slice(b",\"total_duration\":");
            push_u64_bytes(&mut dst, total_ns);
            dst.extend_from_slice(b",\"load_duration\":0,\"prompt_eval_count\":");
            push_u64_bytes(&mut dst, prompt_tokens);
            dst.extend_from_slice(b",\"prompt_eval_duration\":");
            push_u64_bytes(&mut dst, prompt_ns);
            dst.extend_from_slice(b",\"eval_count\":");
            push_u64_bytes(&mut dst, completion_tokens);
            dst.extend_from_slice(b",\"eval_duration\":");
            push_u64_bytes(&mut dst, eval_ns);
            dst.put_u8(b'}');
        }
    }
    dst.freeze()
}

/// Extracts text content from OpenAI/Ollama message `"content"` across all 14 coding harnesses:
/// supports plain string `"content"`, structured multimodal array `[{"type":"text","text":"..."}]`,
/// and `null` (tool-call-only assistant messages).
pub(crate) fn extract_message_content(val: Option<&Value>, out: &mut String) {
    match val {
        Some(Value::String(s)) => out.push_str(s),
        Some(Value::Array(parts)) => {
            let total: usize = parts
                .iter()
                .map(|p| {
                    p.get("text")
                        .and_then(Value::as_str)
                        .or_else(|| p.as_str())
                        .map_or(0, str::len)
                })
                .sum();
            out.reserve(total);
            for part in parts {
                if let Some(t) = part.get("text").and_then(Value::as_str) {
                    out.push_str(t);
                } else if let Some(s) = part.as_str() {
                    out.push_str(s);
                }
            }
        }
        _ => {}
    }
}

/// Extracts OpenAI `/v1/completions` `"prompt"` supporting both string and string-array forms.
pub(crate) fn extract_prompt_field(body: &Value) -> &str {
    match body.get("prompt") {
        Some(Value::String(s)) => s.as_str(),
        Some(Value::Array(arr)) => arr.first().and_then(Value::as_str).unwrap_or(""),
        _ => "",
    }
}

// ============================================================================
// Lock-Free Atomic Router Telemetry & Non-Blocking StrataCalibrationStore Bridge
// ============================================================================

/// Wait-free atomic telemetry counters for zero-hop in-process routing.
#[derive(Debug, Default)]
pub struct AtomicRouterTelemetry {
    pub requests_total: AtomicU64,
    pub streaming_requests_total: AtomicU64,
    pub active_streams: AtomicU64,
    pub tokens_streamed_total: AtomicU64,
    pub first_token_flushes_total: AtomicU64,
    pub last_ttft_us: AtomicU64,
    pub ttft_us_sum: AtomicU64,
    pub router_overhead_ns_total: AtomicU64,
    pub router_overhead_tokens_total: AtomicU64,
    pub client_disconnects_total: AtomicU64,
    pub strata_samples_recorded_total: AtomicU64,
}

impl AtomicRouterTelemetry {
    #[inline]
    pub fn avg_overhead_us_per_tok(&self) -> f64 {
        let toks = self.router_overhead_tokens_total.load(Ordering::Relaxed);
        if toks == 0 {
            0.0
        } else {
            (self.router_overhead_ns_total.load(Ordering::Relaxed) as f64) / (toks as f64 * 1000.0)
        }
    }

    pub fn append_prometheus(&self, out: &mut String) {
        let reqs = self.requests_total.load(Ordering::Relaxed);
        let stream_reqs = self.streaming_requests_total.load(Ordering::Relaxed);
        let active = self.active_streams.load(Ordering::Relaxed);
        let toks = self.tokens_streamed_total.load(Ordering::Relaxed);
        let flushes = self.first_token_flushes_total.load(Ordering::Relaxed);
        let ttft_last = self.last_ttft_us.load(Ordering::Relaxed);
        let overhead_us = self.avg_overhead_us_per_tok();
        let disconnects = self.client_disconnects_total.load(Ordering::Relaxed);
        let strata_samples = self.strata_samples_recorded_total.load(Ordering::Relaxed);

        let _ = writeln!(out, "oflo:router_requests_total {reqs}");
        let _ = writeln!(out, "oflo:router_streaming_requests_total {stream_reqs}");
        let _ = writeln!(out, "oflo:router_active_streams {active}");
        let _ = writeln!(out, "oflo:router_tokens_streamed_total {toks}");
        let _ = writeln!(out, "oflo:router_first_token_flushes_total {flushes}");
        let _ = writeln!(out, "oflo:router_ttft_us_last {ttft_last}");
        let _ = writeln!(out, "oflo:router_overhead_us_per_tok {overhead_us:.3}");
        let _ = writeln!(out, "oflo:router_client_disconnects_total {disconnects}");
        let _ = writeln!(out, "oflo:router_strata_samples_total {strata_samples}");
    }
}

/// Compact `Copy` calibration delta sent asynchronously to `StrataCalibrationStore`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StrataCalibrationObservation {
    pub sample: StrataTelemetrySample,
    pub nvme_dio_gbps: Option<f64>,
    pub spec_accept_rate: Option<f64>,
    pub cache_fraction: Option<f64>,
    pub total_experts: Option<u32>,
}

/// Lock-free atomic delta tracker converting `EngineTelemetry` atomics into
/// `StrataCalibrationStore` updates with zero hot-path locks and zero blocking disk I/O.
pub(crate) struct AtomicStrataCalibrator {
    model_fingerprint_hash: u64,
    topology_fingerprint_hash: u64,
    total_experts: u32,
    cache_fraction_bits: AtomicU64,
    cpu_share_bits: AtomicU32,
    prev_pred_tokens: AtomicU64,
    prev_pred_us: AtomicU64,
    prev_prompt_tokens: AtomicU64,
    prev_prompt_us: AtomicU64,
    prev_moe_hits: AtomicU64,
    prev_moe_misses: AtomicU64,
    prev_moe_dio_bytes: AtomicU64,
    prev_spec_drafts: AtomicU64,
    prev_spec_accepted: AtomicU64,
    sink_tx: OnceLock<mpsc::Sender<StrataCalibrationObservation>>,
}

impl AtomicStrataCalibrator {
    pub(crate) fn new(
        model_key: &str,
        topology_key: &str,
        total_experts: u32,
        cache_fraction: f64,
        cpu_share: f32,
    ) -> Arc<Self> {
        Arc::new(Self {
            model_fingerprint_hash: fnv1a_hash_str(model_key),
            topology_fingerprint_hash: fnv1a_hash_str(topology_key),
            total_experts,
            cache_fraction_bits: AtomicU64::new(cache_fraction.clamp(0.0, 1.0).to_bits()),
            cpu_share_bits: AtomicU32::new(cpu_share.clamp(0.0, 1.0).to_bits()),
            prev_pred_tokens: AtomicU64::new(0),
            prev_pred_us: AtomicU64::new(0),
            prev_prompt_tokens: AtomicU64::new(0),
            prev_prompt_us: AtomicU64::new(0),
            prev_moe_hits: AtomicU64::new(0),
            prev_moe_misses: AtomicU64::new(0),
            prev_moe_dio_bytes: AtomicU64::new(0),
            prev_spec_drafts: AtomicU64::new(0),
            prev_spec_accepted: AtomicU64::new(0),
            sink_tx: OnceLock::new(),
        })
    }

    pub(crate) fn attach_state_dir(&self, dir: PathBuf) {
        if self.sink_tx.get().is_some() {
            return;
        }
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let (tx, mut rx) = mpsc::channel::<StrataCalibrationObservation>(32);
        if self.sink_tx.set(tx).is_ok() {
            handle.spawn(async move {
                let mut store = StrataCalibrationStore::load(&dir);
                let mut last_flush = Instant::now() - Duration::from_secs(10);
                while let Some(obs) = rx.recv().await {
                    if Self::apply_observation(&mut store, &obs)
                        && last_flush.elapsed() >= Duration::from_secs(5)
                    {
                        let _ = store.save(&dir);
                        last_flush = Instant::now();
                    }
                }
            });
        }
    }

    pub(crate) fn apply_observation(
        store: &mut StrataCalibrationStore,
        obs: &StrataCalibrationObservation,
    ) -> bool {
        let updated = store.record_sample(obs.sample);
        if updated {
            store.record_runtime_observations(
                obs.sample.model_fingerprint_hash,
                obs.sample.topology_fingerprint_hash,
                obs.nvme_dio_gbps,
                None,
                obs.spec_accept_rate,
                obs.cache_fraction,
                obs.total_experts,
            );
        }
        updated
    }

    /// Reads `EngineTelemetry` purely via lock-free atomic loads; when at least 16 new
    /// predicted tokens have accrued, atomically claims the delta window via CAS and
    /// enqueues a non-blocking `StrataCalibrationStore` observation.
    pub(crate) fn observe_engine_telemetry(
        &self,
        tel: &EngineTelemetry,
        router_tel: Option<&AtomicRouterTelemetry>,
    ) -> Option<StrataCalibrationObservation> {
        let pred_toks = tel.tokens_predicted_total.load(Ordering::Relaxed);
        let prev_toks = self.prev_pred_tokens.load(Ordering::Acquire);
        let d_pred_toks = pred_toks.saturating_sub(prev_toks);
        if d_pred_toks < 16 {
            return None;
        }
        if self
            .prev_pred_tokens
            .compare_exchange(prev_toks, pred_toks, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return None;
        }

        let pred_us = tel.tokens_predicted_time_us_total.load(Ordering::Relaxed);
        let prompt_toks = tel.prompt_tokens_total.load(Ordering::Relaxed);
        let prompt_us = tel.prompt_time_us_total.load(Ordering::Relaxed);
        let moe_hits = tel.moe_cache_hits_total.load(Ordering::Relaxed);
        let moe_misses = tel.moe_cache_misses_total.load(Ordering::Relaxed);
        let moe_dio = tel.moe_cache_dio_bytes_total.load(Ordering::Relaxed);
        let spec = tel.spec_decode.snapshot();

        let d_pred_us = pred_us.saturating_sub(self.prev_pred_us.swap(pred_us, Ordering::AcqRel));
        let d_prompt_toks =
            prompt_toks.saturating_sub(self.prev_prompt_tokens.swap(prompt_toks, Ordering::AcqRel));
        let d_prompt_us =
            prompt_us.saturating_sub(self.prev_prompt_us.swap(prompt_us, Ordering::AcqRel));
        let d_hits = moe_hits.saturating_sub(self.prev_moe_hits.swap(moe_hits, Ordering::AcqRel));
        let d_misses =
            moe_misses.saturating_sub(self.prev_moe_misses.swap(moe_misses, Ordering::AcqRel));
        let d_dio =
            moe_dio.saturating_sub(self.prev_moe_dio_bytes.swap(moe_dio, Ordering::AcqRel));
        let d_drafts = spec.num_draft_tokens_total.saturating_sub(
            self.prev_spec_drafts
                .swap(spec.num_draft_tokens_total, Ordering::AcqRel),
        );
        let d_accepted = spec.num_accepted_tokens_total.saturating_sub(
            self.prev_spec_accepted
                .swap(spec.num_accepted_tokens_total, Ordering::AcqRel),
        );

        let d_pred_secs = (d_pred_us as f64) / 1_000_000.0;
        if d_pred_secs <= 1e-6 {
            return None;
        }
        let decode_tps = (d_pred_toks as f64) / d_pred_secs;
        let prompt_tps = if d_prompt_toks >= 1 && d_prompt_us > 0 {
            (d_prompt_toks as f64) / ((d_prompt_us as f64) / 1_000_000.0)
        } else {
            0.0
        };
        let hit_rate = if d_hits + d_misses > 0 {
            (d_hits as f64) / ((d_hits + d_misses) as f64)
        } else {
            -1.0
        };
        let nvme_dio_gbps = if d_dio > 0 && d_pred_secs > 1e-4 {
            Some((d_dio as f64) / 1e9 / d_pred_secs)
        } else {
            None
        };
        let spec_accept_rate = if d_drafts > 0 {
            Some(((d_accepted as f64) / (d_drafts as f64)).clamp(0.0, 1.0))
        } else {
            None
        };
        let cache_frac = f64::from_bits(self.cache_fraction_bits.load(Ordering::Relaxed));
        let cpu_share = f32::from_bits(self.cpu_share_bits.load(Ordering::Relaxed));

        let obs = StrataCalibrationObservation {
            sample: StrataTelemetrySample {
                model_fingerprint_hash: self.model_fingerprint_hash,
                topology_fingerprint_hash: self.topology_fingerprint_hash,
                predicted_tokens: d_pred_toks.min(u32::MAX as u64) as u32,
                decode_tok_per_sec: decode_tps,
                prompt_tok_per_sec: prompt_tps,
                cpu_share_used: cpu_share,
                moe_cache_hit_rate: hit_rate,
                http_status: 200,
                timed_out: false,
            },
            nvme_dio_gbps,
            spec_accept_rate,
            cache_fraction: (cache_frac > 0.01 && cache_frac < 0.99).then_some(cache_frac),
            total_experts: (self.total_experts > 1).then_some(self.total_experts),
        };
        if let Some(rt) = router_tel {
            rt.strata_samples_recorded_total
                .fetch_add(1, Ordering::Relaxed);
        }
        if let Some(tx) = self.sink_tx.get() {
            let _ = tx.try_send(obs);
        }
        Some(obs)
    }
}

// ============================================================================
// Zero-Copy In-Process VerifyBackend Bridge
// ============================================================================

fn convert_sampler_cfg_ref(cfg: &NetcodeSamplerConfig) -> EngineSamplerConfig {
    EngineSamplerConfig {
        temperature: cfg.temperature,
        top_k: cfg.top_k,
        top_p: cfg.top_p,
        min_p: cfg.min_p,
        repeat_penalty: cfg.repeat_penalty,
        repeat_last_n: cfg.repeat_last_n,
        frequency_penalty: cfg.frequency_penalty,
        presence_penalty: cfg.presence_penalty,
        eog_tokens: cfg.eog_tokens.clone(),
        stop_sequences: cfg.stop_sequences.clone(),
        stop_strings: Vec::new(),
        seed: cfg.seed,
    }
}

fn convert_sampler_cfg_owned(cfg: NetcodeSamplerConfig) -> EngineSamplerConfig {
    EngineSamplerConfig {
        temperature: cfg.temperature,
        top_k: cfg.top_k,
        top_p: cfg.top_p,
        min_p: cfg.min_p,
        repeat_penalty: cfg.repeat_penalty,
        repeat_last_n: cfg.repeat_last_n,
        frequency_penalty: cfg.frequency_penalty,
        presence_penalty: cfg.presence_penalty,
        eog_tokens: cfg.eog_tokens,
        stop_sequences: cfg.stop_sequences,
        stop_strings: Vec::new(),
        seed: cfg.seed,
    }
}

/// Zero-copy owned move of `NetcodeDraftTokenDist` -> `EngineDraftTokenDist`
/// (eliminates full-vocab `Vec<f32>` clones on every speculative verification step).
#[inline]
fn convert_draft_dist_owned(dist: NetcodeDraftTokenDist) -> EngineDraftTokenDist {
    match dist {
        NetcodeDraftTokenDist::Full { probs } => EngineDraftTokenDist::Full { probs },
        NetcodeDraftTokenDist::SparseTopM { entries, tail_mass } => {
            EngineDraftTokenDist::SparseTopM { entries, tail_mass }
        }
        NetcodeDraftTokenDist::GreedyOneHot { token } => {
            EngineDraftTokenDist::GreedyOneHot { token }
        }
    }
}

/// Zero-hop in-process implementation of `oflo_core::cluster::netcode::transport::VerifyBackend`
/// backed directly by `Arc<InProcessVerifyAdapter>` with live atomic telemetry forwarding to
/// dual `oflo:*`/`llamacpp:*` Prometheus counters and `StrataCalibrationStore`.
pub struct InProcessVerifyBackend {
    adapter: Arc<InProcessVerifyAdapter>,
    engine_telemetry: Option<Arc<EngineTelemetry>>,
    router_telemetry: Option<Arc<AtomicRouterTelemetry>>,
    strata_cal: Option<Arc<AtomicStrataCalibrator>>,
}

impl InProcessVerifyBackend {
    fn with_telemetry(
        adapter: Arc<InProcessVerifyAdapter>,
        engine_telemetry: Arc<EngineTelemetry>,
        router_telemetry: Arc<AtomicRouterTelemetry>,
        strata_cal: Arc<AtomicStrataCalibrator>,
    ) -> Self {
        Self {
            adapter,
            engine_telemetry: Some(engine_telemetry),
            router_telemetry: Some(router_telemetry),
            strata_cal: Some(strata_cal),
        }
    }
}

impl VerifyBackend for InProcessVerifyBackend {
    fn backend_name(&self) -> &'static str {
        self.adapter.backend_name()
    }

    fn prefill<'a>(
        &'a self,
        session_id: &'a str,
        prompt_tokens: &'a [u32],
        sampler_cfg: &'a NetcodeSamplerConfig,
    ) -> BoxFuture<'a, Result<PrefillOutput, NetcodeError>> {
        let adapter = Arc::clone(&self.adapter);
        let engine_tel = self.engine_telemetry.clone();
        let router_tel = self.router_telemetry.clone();
        let sid = session_id.to_string();
        let toks = prompt_tokens.to_vec();
        let prompt_len = toks.len() as u64;
        let cfg = convert_sampler_cfg_ref(sampler_cfg);
        Box::pin(async move {
            let out = tokio::task::spawn_blocking(move || adapter.prefill(&sid, &toks, &cfg))
                .await
                .map_err(|e| NetcodeError::Transport(format!("in-process prefill join: {e}")))?
                .map_err(NetcodeError::Transport)?;
            let prefill_us = ((out.prefill_ms * 1000.0).round() as u64).max(1);
            if let Some(tel) = engine_tel {
                tel.record_prefill(prompt_len, prefill_us, 0);
            }
            if let Some(rt) = router_tel {
                rt.last_ttft_us.store(prefill_us, Ordering::Relaxed);
                rt.ttft_us_sum.fetch_add(prefill_us, Ordering::Relaxed);
                rt.first_token_flushes_total.fetch_add(1, Ordering::Relaxed);
            }
            Ok(PrefillOutput {
                first_token: out.first_token,
                kv_len: out.kv_len,
                next_top_candidates: out.next_top_candidates,
                prefill_ms: out.prefill_ms,
            })
        })
    }

    fn spec_verify<'a>(
        &'a self,
        req: SpecVerifyRequest,
    ) -> BoxFuture<'a, Result<VerifyVerdict, NetcodeError>> {
        let adapter = Arc::clone(&self.adapter);
        let engine_tel = self.engine_telemetry.clone();
        let router_tel = self.router_telemetry.clone();
        let strata_cal = self.strata_cal.clone();
        let drafted_len = req.draft_tokens.len();
        let engine_req = InProcessSpecVerifyRequest {
            session_id: req.session_id,
            kv_pos: req.kv_pos,
            anchor_token: req.anchor_token,
            draft_tokens: req.draft_tokens,
            draft_dists: req
                .draft_dists
                .into_iter()
                .map(convert_draft_dist_owned)
                .collect(),
            sampler_cfg: convert_sampler_cfg_owned(req.sampler_cfg),
            sampler_state_tokens: req.sampler_state_tokens,
            seed: req.seed,
        };
        Box::pin(async move {
            let v = tokio::task::spawn_blocking(move || adapter.spec_verify(&engine_req))
                .await
                .map_err(|e| NetcodeError::Transport(format!("in-process verify join: {e}")))?
                .map_err(NetcodeError::Transport)?;
            let committed_n = v.committed_delta.len() as u64;
            let verify_us = ((v.verify_latency_ms * 1000.0).round() as u64).max(1);
            if let Some(ref tel) = engine_tel {
                if drafted_len > 0 {
                    tel.spec_decode.record_step(drafted_len, v.accepted_len);
                }
                if committed_n > 0 {
                    tel.record_decode(committed_n, verify_us);
                }
                if let Some(ref cal) = strata_cal {
                    cal.observe_engine_telemetry(tel, router_tel.as_deref());
                }
            }
            if let Some(ref rt) = router_tel {
                rt.tokens_streamed_total
                    .fetch_add(committed_n, Ordering::Relaxed);
            }
            Ok(VerifyVerdict {
                accepted_len: v.accepted_len,
                bonus_token: v.bonus_token,
                committed_delta: v.committed_delta,
                new_kv_len: v.new_kv_len,
                rolled_back: v.rolled_back,
                eog_hit: v.eog_hit,
                verify_latency_ms: v.verify_latency_ms,
                next_top_candidates: v.next_top_candidates,
            })
        })
    }

    fn kv_rollback<'a>(
        &'a self,
        session_id: &'a str,
        new_kv_len: usize,
    ) -> BoxFuture<'a, Result<(), NetcodeError>> {
        let adapter = Arc::clone(&self.adapter);
        let sid = session_id.to_string();
        Box::pin(async move {
            tokio::task::spawn_blocking(move || adapter.kv_rollback(&sid, new_kv_len))
                .await
                .map_err(|e| NetcodeError::Transport(format!("in-process rollback join: {e}")))?
                .map_err(NetcodeError::Transport)
        })
    }

    fn tokenize<'a>(&'a self, text: &'a str) -> BoxFuture<'a, Result<Vec<u32>, NetcodeError>> {
        let res = self.adapter.tokenize(text).map_err(NetcodeError::Transport);
        Box::pin(async move { res })
    }

    fn tokenizer_fingerprint<'a>(
        &'a self,
    ) -> BoxFuture<'a, Result<TokenizerFingerprint, NetcodeError>> {
        let fp = self.adapter.tokenizer_fingerprint();
        Box::pin(async move {
            Ok(TokenizerFingerprint {
                tokenizer_sha256: fp.tokenizer_sha256,
                vocab_size: fp.vocab_size,
            })
        })
    }
}

// ============================================================================
// Lock-Free Sequence Slot Lease & Incremental UTF-8 Detokenizer
// ============================================================================

/// Lock-free 64-slot sequence ID bitmap (`1..=64`) preventing KV slot fragmentation in
/// `OfloEngine`, overflowing cleanly to `65..=900` if >64 concurrent streams run simultaneously.
struct SeqLeaseGuard {
    slot_mask: Arc<AtomicU64>,
    seq_id: u32,
    leased_bit: Option<u32>,
}

impl SeqLeaseGuard {
    fn acquire(slot_mask: &Arc<AtomicU64>, overflow_counter: &AtomicU64) -> Self {
        let mut cur = slot_mask.load(Ordering::Relaxed);
        while cur != u64::MAX {
            let bit = cur.trailing_ones();
            let next = cur | (1u64 << bit);
            match slot_mask.compare_exchange_weak(cur, next, Ordering::Acquire, Ordering::Relaxed) {
                Ok(_) => {
                    return Self {
                        slot_mask: Arc::clone(slot_mask),
                        seq_id: bit + 1,
                        leased_bit: Some(bit),
                    };
                }
                Err(actual) => cur = actual,
            }
        }
        let id = overflow_counter.fetch_add(1, Ordering::Relaxed);
        Self {
            slot_mask: Arc::clone(slot_mask),
            seq_id: 65 + (id % 835) as u32,
            leased_bit: None,
        }
    }

    #[inline]
    fn seq_id(&self) -> u32 {
        self.seq_id
    }
}

impl Drop for SeqLeaseGuard {
    fn drop(&mut self) {
        if let Some(bit) = self.leased_bit {
            self.slot_mask
                .fetch_and(!(1u64 << bit), Ordering::Release);
        }
    }
}

/// Active-stream counter RAII guard ensuring `active_streams` stays exact on disconnect/panic.
struct ActiveStreamGuard(Arc<AtomicRouterTelemetry>);

impl ActiveStreamGuard {
    #[inline]
    fn enter(tel: &Arc<AtomicRouterTelemetry>) -> Self {
        tel.active_streams.fetch_add(1, Ordering::Relaxed);
        Self(Arc::clone(tel))
    }
}

impl Drop for ActiveStreamGuard {
    fn drop(&mut self) {
        self.0.active_streams.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Incremental UTF-8 detokenizer reusing a scratch `String` on the hot decode loop.
struct FastIncrementalDetok {
    streaming: StreamingUtf8Detokenizer,
    scratch: String,
}

impl FastIncrementalDetok {
    #[inline]
    fn new() -> Self {
        Self {
            streaming: StreamingUtf8Detokenizer::new(),
            scratch: String::with_capacity(64),
        }
    }

    /// Decodes `token_id` into `&str` with zero heap allocations on both real `GgufTokenizer`
    /// (`push_token_str`) and synthetic fixtures, preserving multi-byte UTF-8 boundary buffering.
    #[inline]
    fn push<'a>(&'a mut self, eng: &'a OfloEngine, token_id: u32) -> &'a str {
        if let Some(ref tok) = eng.gguf_tokenizer {
            return self.streaming.push_token_str(tok, token_id as i32);
        }
        if let Some(piece) = eng.vocab_tokens.get(token_id as usize) {
            if !piece.contains('\u{2581}') && !piece.contains('\u{0120}') {
                return piece.as_str();
            }
            self.scratch.clear();
            for ch in piece.chars() {
                if ch == '\u{2581}' || ch == '\u{0120}' {
                    self.scratch.push(' ');
                } else {
                    self.scratch.push(ch);
                }
            }
            return &self.scratch;
        }
        self.scratch.clear();
        let _ = write!(self.scratch, "<{token_id}>");
        &self.scratch
    }

    #[inline]
    fn flush_tail(&mut self, eng: &OfloEngine) -> &'static str {
        if eng.gguf_tokenizer.is_some() {
            self.streaming.flush_lossy_str()
        } else {
            ""
        }
    }
}

/// Evaluates last-token logits into reusable `step_logits`, hitting `try_forward_chunk_gpu_resident_into`
/// directly on non-PLE/Engram models to eliminate per-token `VirtualAlloc` page faults, while
/// delegating PLE/Engram models (`Qwen4-35B-A3B` / `DeepSeek`) to `forward_tokens_last_logits_local`
/// so `OfloEngine`'s n-gram token history stays 100% bit-exact.
#[inline]
fn eval_last_logits_into(
    eng: &OfloEngine,
    seq_id: u32,
    start_pos: usize,
    tokens: &[u32],
    allow_direct_gpu_into: bool,
    step_logits: &mut Vec<f32>,
) -> Result<(), String> {
    if allow_direct_gpu_into
        && tokens.len() <= eng.plan.prefill_ubatch_tokens.max(1)
        && eng.backend.try_forward_chunk_gpu_resident_into(
            seq_id,
            start_pos,
            tokens,
            None,
            eng.plan.vram_cache_fraction,
            true,
            false,
            false,
            &eng.telemetry,
            step_logits,
        )?
    {
        return Ok(());
    }
    let out = eng.forward_tokens_last_logits_local(seq_id, start_pos, tokens)?;
    *step_logits = out;
    Ok(())
}

#[inline]
fn sample_step_token(
    logits: &[f32],
    history: &[u32],
    sampler: &EngineSamplerConfig,
    step_idx: usize,
    verify_scratch: &mut Option<AlignedVerifyScratch>,
) -> u32 {
    if sampler.is_greedy() && !sampler.has_penalties() {
        return simd_argmax_f32(logits);
    }
    let scratch = verify_scratch.get_or_insert_with(|| AlignedVerifyScratch::with_vocab(logits.len()));
    let mut step_cfg = sampler.clone();
    step_cfg.seed = sampler
        .seed
        .wrapping_add((step_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    sample_first_token_zero_copy(logits, history, &step_cfg, scratch).0
}

// ============================================================================
// EmbeddedOfloEngine: Zero-Hop Fast Path Host
// ============================================================================

/// Embedded in-process Oflo v8 engine hosted directly inside `jstack-router`.
pub struct EmbeddedOfloEngine {
    engine: Arc<OfloEngine>,
    model_tag: String,
    verify_adapter: Arc<InProcessVerifyAdapter>,
    seq_slot_mask: Arc<AtomicU64>,
    overflow_seq_id: AtomicU64,
    req_seq: AtomicU64,
    stop_token_cache: Arc<Mutex<HashMap<String, Vec<u32>>>>,
    router_telemetry: Arc<AtomicRouterTelemetry>,
    strata_cal: Arc<AtomicStrataCalibrator>,
}

impl EmbeddedOfloEngine {
    /// Loads a real single-file or multi-shard GGUF model in-process inside `jstack-router`,
    /// automatically wiring non-blocking `StrataCalibrationStore` persistence.
    pub fn load_from_gguf(model_path: &Path, model_tag: String) -> Result<Arc<Self>, String> {
        let budget = HardwareBudgetSpec::detect_local();
        let engine = OfloEngine::load_from_gguf(model_path, &budget, &[])?;
        let embedded = Self::from_engine(Arc::new(engine), model_tag);
        embedded
            .strata_cal
            .attach_state_dir(OfloConfigStore::default_state_dir());
        Ok(embedded)
    }

    /// Wraps an existing `Arc<OfloEngine>` for zero-hop serving and live speculative verification.
    pub fn from_engine(engine: Arc<OfloEngine>, model_tag: String) -> Arc<Self> {
        // Uses `InProcessVerifyAdapter::new_from_engine` which routes prefill through
        // `forward_tokens_last_logits_local` (1-row LM head instead of [prompt_len, vocab])!
        let verify_adapter = Arc::new(InProcessVerifyAdapter::new_from_engine(Arc::clone(&engine)));
        let topo_key = format!(
            "in-process-v8:{}:vram={:.2}",
            engine.plan.hyper.raw_arch_name, engine.plan.vram_cache_fraction
        );
        let strata_cal = AtomicStrataCalibrator::new(
            &model_tag,
            &topo_key,
            engine.plan.hyper.expert_count as u32,
            f64::from(engine.plan.vram_cache_fraction),
            (1.0 - engine.plan.vram_cache_fraction).clamp(0.15, 0.85),
        );
        Arc::new(Self {
            engine,
            model_tag,
            verify_adapter,
            seq_slot_mask: Arc::new(AtomicU64::new(0)),
            overflow_seq_id: AtomicU64::new(1),
            req_seq: AtomicU64::new(1),
            stop_token_cache: Arc::new(Mutex::new(HashMap::new())),
            router_telemetry: Arc::new(AtomicRouterTelemetry::default()),
            strata_cal,
        })
    }

    pub fn engine(&self) -> &Arc<OfloEngine> {
        &self.engine
    }

    pub fn model_tag(&self) -> &str {
        &self.model_tag
    }

    /// Creates a zero-hop `InProcessVerifyBackend` sharing this engine's KV/SSM/weights and
    /// atomic telemetry/calibration sinks.
    pub fn verify_backend(&self) -> Arc<dyn VerifyBackend> {
        Arc::new(InProcessVerifyBackend::with_telemetry(
            Arc::clone(&self.verify_adapter),
            Arc::clone(&self.engine.telemetry),
            Arc::clone(&self.router_telemetry),
            Arc::clone(&self.strata_cal),
        ))
    }

    /// Creates a direct in-process token decoder closure for `ClusterRouterBridge`.
    pub fn token_decoder(&self) -> crate::cluster_proxy::TokenDecoderFn {
        let eng = Arc::clone(&self.engine);
        Arc::new(move |tok: u32| eng.detokenize_ids(&[tok]))
    }

    /// Renders dual Prometheus metrics (`oflo:*` + `llamacpp:moe_cache_*` + `llamacpp:spec_decode_*`
    /// + lock-free `oflo:router_*` TTFT & dispatch overhead counters).
    pub fn render_prometheus_metrics(&self) -> String {
        let mut out = self.engine.telemetry.render_prometheus();
        out.reserve(512);
        self.router_telemetry.append_prometheus(&mut out);
        out
    }

    fn extract_sampler(body: &Value) -> EngineSamplerConfig {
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
            .unwrap_or(42);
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
        let stop_strings = crate::cluster_proxy::extract_stop_strings(body);
        EngineSamplerConfig {
            temperature: get_f32("temperature", 0.0),
            top_k: get_usize("top_k", 0),
            top_p: get_f32("top_p", 1.0),
            min_p: get_f32("min_p", 0.0),
            repeat_penalty: get_f32("repeat_penalty", 1.0),
            repeat_last_n: get_usize("repeat_last_n", 64),
            frequency_penalty: get_f32("frequency_penalty", 0.0),
            presence_penalty: get_f32("presence_penalty", 0.0),
            eog_tokens,
            stop_sequences: Vec::new(),
            stop_strings,
            seed,
        }
    }

    fn extract_enable_thinking(body: &Value) -> Option<bool> {
        body.get("enable_thinking")
            .and_then(Value::as_bool)
            .or_else(|| {
                body.get("chat_template_kwargs")
                    .and_then(|v| v.get("enable_thinking"))
                    .and_then(Value::as_bool)
            })
            .or_else(|| body.get("think").and_then(Value::as_bool))
    }

    fn merge_engine_eog_tokens(&self, sampler: &mut EngineSamplerConfig) {
        for &tok in self.engine.eog_tokens() {
            if !sampler.eog_tokens.contains(&tok) {
                sampler.eog_tokens.push(tok);
            }
        }
        if let Some(ref tok) = self.engine.gguf_tokenizer {
            for eog in tok.eog_token_ids_u32() {
                if !sampler.eog_tokens.contains(&eog) {
                    sampler.eog_tokens.push(eog);
                }
            }
        }
        if !sampler.eog_tokens.contains(&self.engine.eos_token_id) {
            sampler.eog_tokens.push(self.engine.eos_token_id);
        }
    }

    fn extract_sampler_for_engine(&self, body: &Value) -> EngineSamplerConfig {
        let mut sampler = Self::extract_sampler(body);
        self.merge_engine_eog_tokens(&mut sampler);
        sampler
    }

    fn format_prompt_from_body(&self, body: &Value, is_chat: bool) -> FormattedPrompt {
        let enable_thinking = Self::extract_enable_thinking(body);
        if is_chat {
            if let Some(arr) = body.get("messages").and_then(Value::as_array) {
                let mut msgs = Vec::with_capacity(arr.len());
                for m in arr {
                    let role = m
                        .get("role")
                        .and_then(Value::as_str)
                        .unwrap_or("user")
                        .to_string();
                    let mut content = String::new();
                    extract_message_content(m.get("content"), &mut content);
                    msgs.push(GgufChatMessage { role, content });
                }
                return format_chat_prompt_with_options(
                    self.engine.chat_template,
                    &msgs,
                    true,
                    enable_thinking,
                );
            }
            // Direct Ollama /api/generate call with optional `system` + `prompt`
            if let Some(sys) = body
                .get("system")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                let prompt = extract_prompt_field(body);
                let msgs = [
                    GgufChatMessage {
                        role: "system".to_string(),
                        content: sys.to_string(),
                    },
                    GgufChatMessage {
                        role: "user".to_string(),
                        content: prompt.to_string(),
                    },
                ];
                return format_chat_prompt_with_options(
                    self.engine.chat_template,
                    &msgs,
                    true,
                    enable_thinking,
                );
            }
        }
        FormattedPrompt {
            text: extract_prompt_field(body).to_string(),
            already_has_bos: false,
        }
    }

    fn resolve_stop_sequences(
        eng: &OfloEngine,
        stop_cache: &Mutex<HashMap<String, Vec<u32>>>,
        stop_strings: &[String],
        dst: &mut Vec<Vec<u32>>,
    ) {
        if stop_strings.is_empty() {
            return;
        }
        for s in stop_strings {
            if s.is_empty() {
                continue;
            }
            let cached = stop_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(s)
                .cloned();
            let toks = match cached {
                Some(t) => t,
                None => {
                    let t = eng.tokenize_text(s, false);
                    if !t.is_empty() {
                        let mut guard = stop_cache.lock().unwrap_or_else(|e| e.into_inner());
                        if guard.len() >= STOP_CACHE_LIMIT {
                            guard.clear();
                        }
                        guard.insert(s.clone(), t.clone());
                    }
                    t
                }
            };
            if !toks.is_empty() && !dst.contains(&toks) {
                dst.push(toks);
            }
        }
    }

    async fn dispatch_wire(
        &self,
        kind: StreamWireKind,
        body: &Value,
        use_chat_template: bool,
        want_stream: bool,
        req_model: &str,
        max_tokens: usize,
    ) -> Response {
        let t_dispatch = Instant::now();
        self.router_telemetry
            .requests_total
            .fetch_add(1, Ordering::Relaxed);
        if want_stream {
            self.router_telemetry
                .streaming_requests_total
                .fetch_add(1, Ordering::Relaxed);
        }

        let t_parse0 = Instant::now();
        let formatted_prompt = self.format_prompt_from_body(body, use_chat_template);
        let mut sampler = self.extract_sampler_for_engine(body);
        let max_ctx_cap = self.engine.plan.hyper.context_length.max(4096);
        let cap = if max_tokens == 0 {
            body.get("max_completion_tokens")
                .or_else(|| body.get("max_tokens"))
                .or_else(|| body.get("options").and_then(|o| o.get("num_predict")))
                .and_then(Value::as_u64)
                .filter(|&n| n > 0)
                .map(|n| n as usize)
                .unwrap_or(256)
        } else {
            max_tokens
        }
        .clamp(1, max_ctx_cap);
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let seq_n = self.req_seq.fetch_add(1, Ordering::Relaxed);
        let req_id = if kind == StreamWireKind::OpenAiCompletions {
            format!("cmpl-oflo-v8-{created}-{seq_n}")
        } else {
            format!("chatcmpl-oflo-v8-{created}-{seq_n}")
        };
        let parse_ns = t_parse0.elapsed().as_nanos() as u64;

        let eng = Arc::clone(&self.engine);
        let seq_lease = SeqLeaseGuard::acquire(&self.seq_slot_mask, &self.overflow_seq_id);
        let stop_cache = Arc::clone(&self.stop_token_cache);
        let router_tel = Arc::clone(&self.router_telemetry);
        let strata_cal = Arc::clone(&self.strata_cal);
        let model_owned = req_model.to_string();

        if !want_stream {
            let res = tokio::task::spawn_blocking(move || {
                let _lease = seq_lease;
                let seq_id = _lease.seq_id();
                Self::resolve_stop_sequences(
                    &eng,
                    &stop_cache,
                    &sampler.stop_strings,
                    &mut sampler.stop_sequences,
                );
                let mut prompt_tokens = eng.tokenize_text(
                    &formatted_prompt.text,
                    !formatted_prompt.already_has_bos,
                );
                if prompt_tokens.is_empty() {
                    prompt_tokens.push(eng.bos_token_id);
                }
                let prompt_len = prompt_tokens.len() as u64;
                let (mut tokens, _logits, prefill_ms, decode_ms) =
                    eng.generate_tokens_sync(seq_id, &prompt_tokens, cap, &sampler)?;
                let mut hit_eos = false;
                if let Some(&last) = tokens.last() {
                    if last == eng.eos_token_id || sampler.eog_tokens.contains(&last) {
                        tokens.pop();
                        hit_eos = true;
                    }
                }
                let t_enc0 = Instant::now();
                let content = eng.detokenize_ids(&tokens);
                let finish_reason = if hit_eos || tokens.len() < cap {
                    "stop"
                } else {
                    "length"
                };
                let total_ns = t_dispatch.elapsed().as_nanos() as u64;
                let bytes = encode_non_stream_bytes(
                    kind,
                    &req_id,
                    created,
                    &model_owned,
                    &content,
                    finish_reason,
                    prompt_len,
                    tokens.len() as u64,
                    prefill_ms,
                    decode_ms,
                    total_ns,
                );
                let enc_ns = t_enc0.elapsed().as_nanos() as u64;
                let ttft_us = ((prefill_ms * 1000.0).round() as u64).max(1);
                router_tel.last_ttft_us.store(ttft_us, Ordering::Relaxed);
                router_tel.ttft_us_sum.fetch_add(ttft_us, Ordering::Relaxed);
                router_tel
                    .router_overhead_ns_total
                    .fetch_add(parse_ns.saturating_add(enc_ns), Ordering::Relaxed);
                router_tel
                    .router_overhead_tokens_total
                    .fetch_add(tokens.len().max(1) as u64, Ordering::Relaxed);
                strata_cal.observe_engine_telemetry(&eng.telemetry, Some(&router_tel));
                Ok::<(Bytes, u64), String>((bytes, ttft_us))
            })
            .await
            .map_err(|e| format!("embedded generation join error: {e}"))
            .and_then(|inner| inner);

            return match res {
                Ok((body_bytes, ttft_us)) => Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "application/json; charset=utf-8")
                    .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
                    .header("x-oflo-engine-mode", "in-process-v8")
                    .header("x-oflo-ttft-us", ttft_us.to_string())
                    .body(Body::from(body_bytes))
                    .unwrap(),
                Err(e) => error_response(kind, &e),
            };
        }

        // True zero-hop progressive streaming path:
        // - `first_tx` delivers token 0's pre-encoded `Bytes` frame IMMEDIATELY after prefill
        //   so Axum commits HTTP 200 and flushes token 0 on Poll #1!
        // - `stream_tx` streams tokens 1..cap + terminal `[DONE]` frame zero-copy directly from
        //   the blocking worker's `BytesMut` slab (ZERO intermediate async task, ZERO second channel).
        let (first_tx, first_rx) = oneshot::channel::<Result<(Bytes, u64), String>>();
        let (stream_tx, mut stream_rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);
        let active_guard = ActiveStreamGuard::enter(&router_tel);

        tokio::task::spawn_blocking(move || {
            let _lease = seq_lease;
            let _active = active_guard;
            let seq_id = _lease.seq_id();

            let t_setup0 = Instant::now();
            let mut encoder = StreamFrameEncoder::new(kind, &req_id, created, &model_owned);
            Self::resolve_stop_sequences(
                &eng,
                &stop_cache,
                &sampler.stop_strings,
                &mut sampler.stop_sequences,
            );
            let mut overhead_ns = parse_ns.saturating_add(t_setup0.elapsed().as_nanos() as u64);

            let mut prompt_tokens = eng.tokenize_text(
                &formatted_prompt.text,
                !formatted_prompt.already_has_bos,
            );
            if prompt_tokens.is_empty() {
                prompt_tokens.push(eng.bos_token_id);
            }
            let prompt_len = prompt_tokens.len();

            // Check if explicit env MTP speculative decode is requested; otherwise run direct
            // zero-latency token-by-token streaming with immediate token-0 flush!
            let env_mtp_k: usize = std::env::var("OFLO_MTP_DRAFT_TOKENS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0);
            if env_mtp_k > 0 {
                let res = eng.generate_tokens_mtp_sync(
                    seq_id,
                    &prompt_tokens,
                    cap,
                    &sampler,
                    env_mtp_k,
                );
                let (mut toks, _logits, prefill_ms, decode_ms) = match res {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = first_tx.send(Err(e));
                        return;
                    }
                };
                let mut hit_eos = false;
                if let Some(&last) = toks.last() {
                    if last == eng.eos_token_id || sampler.eog_tokens.contains(&last) {
                        toks.pop();
                        hit_eos = true;
                    }
                }
                let mut detok = FastIncrementalDetok::new();
                let ttft_us = t_dispatch.elapsed().as_micros() as u64;
                let mut first_tx_opt = Some(first_tx);
                let mut streamed = 0u64;
                for (idx, &tok) in toks.iter().enumerate() {
                    let t_f0 = Instant::now();
                    let piece = detok.push(&eng, tok);
                    let frame = encoder.encode_chunk(piece, idx == 0);
                    overhead_ns = overhead_ns.saturating_add(t_f0.elapsed().as_nanos() as u64);
                    streamed += 1;
                    if let Some(ftx) = first_tx_opt.take() {
                        router_tel.last_ttft_us.store(ttft_us, Ordering::Relaxed);
                        router_tel.ttft_us_sum.fetch_add(ttft_us, Ordering::Relaxed);
                        router_tel
                            .first_token_flushes_total
                            .fetch_add(1, Ordering::Relaxed);
                        if ftx.send(Ok((frame, ttft_us))).is_err() {
                            router_tel
                                .client_disconnects_total
                                .fetch_add(1, Ordering::Relaxed);
                            return;
                        }
                    } else if stream_tx.blocking_send(Ok(frame)).is_err() {
                        router_tel
                            .client_disconnects_total
                            .fetch_add(1, Ordering::Relaxed);
                        return;
                    }
                }
                let tail = detok.flush_tail(&eng);
                if !tail.is_empty() {
                    let frame = encoder.encode_chunk(tail, first_tx_opt.is_some());
                    if let Some(ftx) = first_tx_opt.take() {
                        let _ = ftx.send(Ok((frame, ttft_us)));
                    } else if stream_tx.blocking_send(Ok(frame)).is_err() {
                        return;
                    }
                }
                let finish_reason = if hit_eos || toks.len() < cap {
                    "stop"
                } else {
                    "length"
                };
                let done_frame = encoder.encode_done(
                    finish_reason,
                    prompt_len as u64,
                    streamed,
                    prefill_ms,
                    decode_ms,
                    t_dispatch.elapsed().as_nanos() as u64,
                );
                if let Some(ftx) = first_tx_opt.take() {
                    let _ = ftx.send(Ok((done_frame, ttft_us)));
                } else {
                    let _ = stream_tx.blocking_send(Ok(done_frame));
                }
                router_tel
                    .tokens_streamed_total
                    .fetch_add(streamed, Ordering::Relaxed);
                router_tel
                    .router_overhead_ns_total
                    .fetch_add(overhead_ns, Ordering::Relaxed);
                router_tel
                    .router_overhead_tokens_total
                    .fetch_add(streamed.max(1), Ordering::Relaxed);
                strata_cal.observe_engine_telemetry(&eng.telemetry, Some(&router_tel));
                return;
            }

            if let Err(e) = eng.rollback_sequence(seq_id, 0, None) {
                let _ = first_tx.send(Err(e));
                return;
            }

            let vocab = eng.plan.hyper.vocab_size;
            let allow_direct_gpu_into =
                eng.plan.hyper.ple.is_none() && eng.plan.hyper.engram.is_none();
            let need_history = !sampler.is_greedy() || sampler.has_penalties();
            let need_stop_state = !sampler.stop_sequences.is_empty();
            let mut history = if need_history {
                let mut h = Vec::with_capacity(prompt_len + cap);
                h.extend_from_slice(&prompt_tokens);
                h
            } else {
                Vec::new()
            };
            let mut stop_state = need_stop_state.then(|| {
                ActiveSamplerState::new(0, &prompt_tokens, &sampler.stop_sequences)
            });
            let mut verify_scratch: Option<AlignedVerifyScratch> = None;
            let mut step_logits = Vec::with_capacity(vocab);

            // Step 0: Prefill -> sample token 0 -> IMMEDIATE SSE/NDJSON first-token flush!
            let t_pre = Instant::now();
            if let Err(e) = eval_last_logits_into(
                &eng,
                seq_id,
                0,
                &prompt_tokens,
                allow_direct_gpu_into,
                &mut step_logits,
            ) {
                let _ = first_tx.send(Err(e));
                return;
            }
            let prefill_us = (t_pre.elapsed().as_micros() as u64).max(1);
            let prefill_ms = prefill_us as f64 / 1000.0;
            eng.telemetry.record_prefill(prompt_len as u64, prefill_us, 0);

            let first_tok =
                sample_step_token(&step_logits, &history, &sampler, 0, &mut verify_scratch);
            let is_eog = |t: u32| t == eng.eos_token_id || sampler.eog_tokens.contains(&t);

            if is_eog(first_tok) {
                let t_f0 = Instant::now();
                let done_frame = encoder.encode_done(
                    "stop",
                    prompt_len as u64,
                    0,
                    prefill_ms,
                    0.0,
                    t_dispatch.elapsed().as_nanos() as u64,
                );
                overhead_ns = overhead_ns.saturating_add(t_f0.elapsed().as_nanos() as u64);
                let ttft_us = t_dispatch.elapsed().as_micros() as u64;
                router_tel.last_ttft_us.store(ttft_us, Ordering::Relaxed);
                router_tel.ttft_us_sum.fetch_add(ttft_us, Ordering::Relaxed);
                router_tel
                    .first_token_flushes_total
                    .fetch_add(1, Ordering::Relaxed);
                router_tel
                    .router_overhead_ns_total
                    .fetch_add(overhead_ns, Ordering::Relaxed);
                router_tel
                    .router_overhead_tokens_total
                    .fetch_add(1, Ordering::Relaxed);
                let _ = first_tx.send(Ok((done_frame, ttft_us)));
                return;
            }

            if need_history {
                history.push(first_tok);
            }
            let mut stopped = false;
            if let Some(ref mut st) = stop_state {
                st.push_token(first_tok);
                if st.check_stop_after_push(&sampler, first_tok) {
                    stopped = true;
                }
            }

            let mut detok = FastIncrementalDetok::new();
            let t_f0 = Instant::now();
            let first_piece = detok.push(&eng, first_tok);
            let first_frame = encoder.encode_chunk(first_piece, true);
            overhead_ns = overhead_ns.saturating_add(t_f0.elapsed().as_nanos() as u64);
            let ttft_us = t_dispatch.elapsed().as_micros() as u64;
            router_tel.last_ttft_us.store(ttft_us, Ordering::Relaxed);
            router_tel.ttft_us_sum.fetch_add(ttft_us, Ordering::Relaxed);
            router_tel
                .first_token_flushes_total
                .fetch_add(1, Ordering::Relaxed);
            if first_tx.send(Ok((first_frame, ttft_us))).is_err() {
                router_tel
                    .client_disconnects_total
                    .fetch_add(1, Ordering::Relaxed);
                return;
            }

            let mut emitted: usize = 1;
            let mut cur_tok = first_tok;
            let mut kv_pos = prompt_len;
            let mut finish_reason = if stopped { "stop" } else { "length" };

            // Step 1..cap: Pipelined single-token decode overlapping GPU execution with
            // Axum socket writes, aborting immediately on client disconnect!
            let t_dec = Instant::now();
            if !stopped {
                while emitted < cap {
                    if let Err(_e) = eval_last_logits_into(
                        &eng,
                        seq_id,
                        kv_pos,
                        &[cur_tok],
                        allow_direct_gpu_into,
                        &mut step_logits,
                    ) {
                        finish_reason = "error";
                        break;
                    }
                    kv_pos += 1;
                    let next_tok = sample_step_token(
                        &step_logits,
                        &history,
                        &sampler,
                        emitted,
                        &mut verify_scratch,
                    );
                    if is_eog(next_tok) {
                        finish_reason = "stop";
                        break;
                    }
                    if need_history {
                        history.push(next_tok);
                    }
                    let mut hit_stop = false;
                    if let Some(ref mut st) = stop_state {
                        st.push_token(next_tok);
                        if st.check_stop_after_push(&sampler, next_tok) {
                            hit_stop = true;
                        }
                    }

                    let t_fn = Instant::now();
                    let piece = detok.push(&eng, next_tok);
                    let frame_opt = if !piece.is_empty() {
                        Some(encoder.encode_chunk(piece, false))
                    } else {
                        None
                    };
                    overhead_ns = overhead_ns.saturating_add(t_fn.elapsed().as_nanos() as u64);

                    emitted += 1;
                    cur_tok = next_tok;

                    if let Some(frame) = frame_opt {
                        if stream_tx.blocking_send(Ok(frame)).is_err() {
                            router_tel
                                .client_disconnects_total
                                .fetch_add(1, Ordering::Relaxed);
                            let dec_us = (t_dec.elapsed().as_micros() as u64).max(1);
                            eng.telemetry.record_decode(emitted as u64, dec_us);
                            router_tel
                                .tokens_streamed_total
                                .fetch_add(emitted as u64, Ordering::Relaxed);
                            router_tel
                                .router_overhead_ns_total
                                .fetch_add(overhead_ns, Ordering::Relaxed);
                            router_tel
                                .router_overhead_tokens_total
                                .fetch_add(emitted as u64, Ordering::Relaxed);
                            strata_cal.observe_engine_telemetry(&eng.telemetry, Some(&router_tel));
                            return;
                        }
                    }

                    if hit_stop {
                        finish_reason = "stop";
                        break;
                    }
                }
            }

            let dec_us = (t_dec.elapsed().as_micros() as u64).max(1);
            let dec_ms = dec_us as f64 / 1000.0;
            eng.telemetry.record_decode(emitted as u64, dec_us);

            let t_tail = Instant::now();
            let tail = detok.flush_tail(&eng);
            if !tail.is_empty() {
                let tail_frame = encoder.encode_chunk(tail, false);
                if stream_tx.blocking_send(Ok(tail_frame)).is_err() {
                    router_tel
                        .client_disconnects_total
                        .fetch_add(1, Ordering::Relaxed);
                    return;
                }
            }
            let done_frame = encoder.encode_done(
                finish_reason,
                prompt_len as u64,
                emitted as u64,
                prefill_ms,
                dec_ms,
                t_dispatch.elapsed().as_nanos() as u64,
            );
            overhead_ns = overhead_ns.saturating_add(t_tail.elapsed().as_nanos() as u64);

            router_tel
                .tokens_streamed_total
                .fetch_add(emitted as u64, Ordering::Relaxed);
            router_tel
                .router_overhead_ns_total
                .fetch_add(overhead_ns, Ordering::Relaxed);
            router_tel
                .router_overhead_tokens_total
                .fetch_add(emitted.max(1) as u64, Ordering::Relaxed);
            strata_cal.observe_engine_telemetry(&eng.telemetry, Some(&router_tel));
            let _ = stream_tx.blocking_send(Ok(done_frame));
        });

        let (first_frame, ttft_us) = match first_rx.await {
            Ok(Ok(pair)) => pair,
            Ok(Err(e)) => return error_response(kind, &e),
            Err(_) => return error_response(kind, "embedded generation worker terminated"),
        };

        let mut first_opt = Some(first_frame);
        let stream = futures_util::stream::poll_fn(move |cx| {
            if let Some(first) = first_opt.take() {
                return std::task::Poll::Ready(Some(Ok(first)));
            }
            stream_rx.poll_recv(cx)
        });

        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, kind.stream_content_type())
            .header(header::CACHE_CONTROL, "no-cache")
            .header("x-accel-buffering", "no")
            .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
            .header("x-oflo-engine-mode", "in-process-v8")
            .header("x-oflo-ttft-us", ttft_us.to_string())
            .body(Body::from_stream(stream))
            .unwrap()
    }

    /// Zero-hop OpenAI `/v1/chat/completions` or `/v1/completions` dispatch (streaming SSE or JSON).
    pub async fn dispatch_openai(
        &self,
        body: &Value,
        is_chat: bool,
        want_stream: bool,
        req_model: &str,
        max_tokens: usize,
    ) -> Response {
        let kind = if is_chat {
            StreamWireKind::OpenAiChat
        } else {
            StreamWireKind::OpenAiCompletions
        };
        self.dispatch_wire(kind, body, is_chat, want_stream, req_model, max_tokens)
            .await
    }

    /// Zero-hop Ollama `/api/chat` or `/api/generate` dispatch (NDJSON stream or JSON).
    pub async fn dispatch_ollama(
        &self,
        body: &Value,
        is_generate: bool,
        want_stream: bool,
        req_model: &str,
        max_tokens: usize,
    ) -> Response {
        let kind = if is_generate {
            StreamWireKind::OllamaGenerate
        } else {
            StreamWireKind::OllamaChat
        };
        let use_chat_template = !is_generate || body.get("messages").is_some();
        self.dispatch_wire(
            kind,
            body,
            use_chat_template,
            want_stream,
            req_model,
            max_tokens,
        )
        .await
    }
}

fn error_response(kind: StreamWireKind, msg: &str) -> Response {
    let mut dst = BytesMut::with_capacity(msg.len() + 96);
    if kind.is_openai() {
        dst.extend_from_slice(b"{\"error\":{\"message\":");
        push_json_escaped_bytes(&mut dst, msg);
        dst.extend_from_slice(b",\"type\":\"oflo_v8_error\"}}");
    } else {
        dst.extend_from_slice(b"{\"error\":");
        push_json_escaped_bytes(&mut dst, msg);
        dst.put_u8(b'}');
    }
    Response::builder()
        .status(StatusCode::INTERNAL_SERVER_ERROR)
        .header(header::CONTENT_TYPE, "application/json; charset=utf-8")
        .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
        .body(Body::from(dst.freeze()))
        .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster_proxy::ClusterRouterBridge;
    use futures_util::StreamExt;
    use oflo_engine::{
        arch::{ModelArchKind, ModelHyperParams},
        compile_execution_plan, HardwareBudgetSpec, LoadPhase, ReferenceCpuBackend, StartupProgress,
    };
    use serde_json::json;

    fn synthetic_embedded_engine() -> Arc<EmbeddedOfloEngine> {
        let hyper = ModelHyperParams {
            arch: ModelArchKind::Qwen4Exp,
            raw_arch_name: "qwen4exp".to_string(),
            model_name: "qwen4-test".to_string(),
            vocab_size: 64,
            block_count: 2,
            backbone_blocks: 2,
            nextn_predict_layers: 0,
            context_length: 512,
            embedding_length: 64,
            head_count: 4,
            head_count_kv: 2,
            key_length: 16,
            value_length: 16,
            feed_forward_length: 128,
            expert_count: 4,
            expert_used_count: 2,
            expert_ffn_length: 64,
            shared_ffn_length: 64,
            rope_dim: 16,
            rope_freq_base: 10_000.0,
            rope_sections: [4, 4, 4, 4],
            rms_eps: 1e-6,
            ssm_conv_kernel: 4,
            ssm_state_size: 16,
            ssm_group_count: 2,
            ssm_time_step_rank: 2,
            ssm_inner_size: 32,
            recurrent_layers: vec![true, false],
            full_attention_interval: 2,
            indexer_head_count: 0,
            indexer_key_length: 0,
            indexer_top_k: 0,
            compress_ratios: Vec::new(),
            kv_lora_rank: 0,
            q_lora_rank: 0,
            leading_dense_blocks: 0,
            hyper_connection: None,
            ple: None,
            engram: None,
        };
        let budget = HardwareBudgetSpec::default();
        let plan = compile_execution_plan(hyper, &budget, &[]);
        let backend = Arc::new(ReferenceCpuBackend::from_plan(&plan));
        let vocab: Vec<String> = (0..64)
            .map(|i| match i {
                0 => "<bos>".to_string(),
                1 => "<eos>".to_string(),
                2 => "hello".to_string(),
                3 => " world".to_string(),
                _ => format!(" w{i}"),
            })
            .collect();
        let startup = Arc::new(StartupProgress::new());
        startup.set(LoadPhase::Ready);
        let engine = Arc::new(OfloEngine::with_backend(plan, backend, vocab, 0, 1, startup));
        EmbeddedOfloEngine::from_engine(engine, "qwen4-test-v8".to_string())
    }

    #[tokio::test]
    async fn embedded_engine_zero_hop_sse_dual_metrics_and_live_spec_flip() {
        let embedded = synthetic_embedded_engine();

        // 1. Zero-hop OpenAI SSE streaming (with structured multi-part harness content!)
        let req_body = json!({
            "model": "qwen4-test-v8",
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "text", "text": "hello " },
                    { "type": "text", "text": "world" }
                ]
            }],
            "stream": true,
            "max_tokens": 4
        });
        let resp = embedded
            .dispatch_openai(&req_body, true, true, "qwen4-test-v8", 4)
            .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers().get("x-oflo-engine-mode").unwrap(),
            "in-process-v8"
        );
        assert_eq!(resp.headers().get("x-accel-buffering").unwrap(), "no");
        assert!(resp.headers().get("x-oflo-ttft-us").is_some());

        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let sse = String::from_utf8_lossy(&bytes);
        assert!(sse.contains("\"role\":\"assistant\""));
        assert!(sse.contains("data: [DONE]"));
        for line in sse.lines() {
            if let Some(payload) = line.strip_prefix("data: ") {
                if payload != "[DONE]" {
                    let parsed: Value = serde_json::from_str(payload)
                        .unwrap_or_else(|e| panic!("invalid SSE JSON '{payload}': {e}"));
                    assert_eq!(parsed["object"], "chat.completion.chunk");
                }
            }
        }

        // 2. Dual Prometheus metrics (oflo:* + llamacpp:moe_cache_* aliases + router TTFT counters)
        let metrics = embedded.render_prometheus_metrics();
        assert!(metrics.contains("oflo:moe_cache_hits_total"));
        assert!(metrics.contains("llamacpp:moe_cache_hits_total"));
        assert!(metrics.contains("oflo:tokens_predicted_total"));
        assert!(metrics.contains("llamacpp:tokens_predicted_total"));
        assert!(metrics.contains("oflo:router_overhead_us_per_tok"));
        assert!(metrics.contains("oflo:router_first_token_flushes_total 1"));

        // 3. Zero-downtime live speculative mode flip via InProcessVerifyBackend (no engine reload!)
        let bridge = ClusterRouterBridge::inactive();
        bridge.attach_in_process_verify_backend(
            embedded.verify_backend(),
            embedded.token_decoder(),
        );
        assert!(bridge.has_in_process_verify_backend());
        assert!(!bridge.is_active());

        bridge
            .flip_speculative_mode_live(true, Vec::new(), Some(4), Some(8), 2)
            .expect("live flip ON");
        assert!(bridge.is_active());
        assert_eq!(
            bridge.telemetry_json()["verifyBackend"],
            "oflo-engine-inprocess-v8"
        );

        bridge
            .flip_speculative_mode_live(false, Vec::new(), None, None, 3)
            .expect("live flip OFF");
        assert!(!bridge.is_active());
    }

    #[tokio::test]
    async fn embedded_engine_all_four_wire_formats_stream_and_sync_plus_disconnect_abort() {
        let embedded = synthetic_embedded_engine();

        // 1. OpenAI /v1/completions streaming
        let comp_resp = embedded
            .dispatch_openai(
                &json!({ "model": "qwen4-test-v8", "prompt": "hello", "stream": true }),
                false,
                true,
                "qwen4-test-v8",
                5,
            )
            .await;
        assert_eq!(comp_resp.status(), StatusCode::OK);
        let comp_txt = String::from_utf8(
            axum::body::to_bytes(comp_resp.into_body(), 1024 * 1024)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert!(comp_txt.contains("data: [DONE]"));
        for line in comp_txt.lines() {
            if let Some(p) = line.strip_prefix("data: ") {
                if p != "[DONE]" {
                    let v: Value = serde_json::from_str(p).expect("valid completion SSE json");
                    assert_eq!(v["object"], "text_completion");
                }
            }
        }

        // 2. Ollama /api/chat NDJSON streaming
        let ochat_resp = embedded
            .dispatch_ollama(
                &json!({
                    "model": "qwen4-test-v8",
                    "messages": [{ "role": "user", "content": "hello world" }],
                    "stream": true
                }),
                false,
                true,
                "qwen4-test-v8",
                5,
            )
            .await;
        assert_eq!(ochat_resp.status(), StatusCode::OK);
        let ochat_txt = String::from_utf8(
            axum::body::to_bytes(ochat_resp.into_body(), 1024 * 1024)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        let mut saw_done = false;
        for line in ochat_txt.lines().filter(|l| !l.is_empty()) {
            let v: Value = serde_json::from_str(line).expect("valid ollama chat ndjson");
            assert_eq!(v["model"], "qwen4-test-v8");
            if v["done"] == true {
                saw_done = true;
            }
        }
        assert!(saw_done);

        // 3. Ollama /api/generate NDJSON + non-streaming JSON
        let ogen_resp = embedded
            .dispatch_ollama(
                &json!({
                    "model": "qwen4-test-v8",
                    "system": "be concise",
                    "prompt": "hello",
                    "stream": true
                }),
                true,
                true,
                "qwen4-test-v8",
                4,
            )
            .await;
        assert_eq!(ogen_resp.status(), StatusCode::OK);
        let ogen_txt = String::from_utf8(
            axum::body::to_bytes(ogen_resp.into_body(), 1024 * 1024)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert!(ogen_txt.lines().any(|l| {
            serde_json::from_str::<Value>(l)
                .map(|v| v["done"] == true && v["response"].is_string())
                .unwrap_or(false)
        }));

        let sync_chat = embedded
            .dispatch_openai(
                &json!({
                    "model": "qwen4-test-v8",
                    "messages": [{ "role": "user", "content": "hello" }],
                    "stream": false
                }),
                true,
                false,
                "qwen4-test-v8",
                4,
            )
            .await;
        assert_eq!(sync_chat.status(), StatusCode::OK);
        let sync_json: Value = serde_json::from_slice(
            &axum::body::to_bytes(sync_chat.into_body(), 1024 * 1024)
                .await
                .unwrap(),
        )
        .expect("valid sync chat json");
        assert_eq!(sync_json["object"], "chat.completion");
        assert!(sync_json["timings"]["prompt_n"].as_u64().unwrap_or(0) >= 1);

        // 4. Immediate first-token flush + client disconnect cancels stream cleanly & frees seq slot
        let stream_resp = embedded
            .dispatch_openai(
                &json!({
                    "model": "qwen4-test-v8",
                    "messages": [{ "role": "user", "content": "hello world" }],
                    "stream": true
                }),
                true,
                true,
                "qwen4-test-v8",
                32,
            )
            .await;
        assert_eq!(stream_resp.status(), StatusCode::OK);
        let mut data_stream = stream_resp.into_body().into_data_stream();
        let first_chunk = data_stream
            .next()
            .await
            .expect("first SSE chunk must flush immediately")
            .expect("chunk ok");
        assert!(String::from_utf8_lossy(&first_chunk).starts_with("data: "));
        // Drop stream early -> worker aborts cleanly and releases seq_slot_mask bit!
        drop(data_stream);
        tokio::time::sleep(Duration::from_millis(25)).await;
        assert_eq!(
            embedded.seq_slot_mask.load(Ordering::Acquire),
            0,
            "all sequence slot leases must be released after completion/disconnect"
        );
    }

    #[tokio::test]
    async fn embedded_engine_sub_80us_per_tok_framing_and_strata_calibration_feed() {
        // 1. Direct wire-encoder throughput microbenchmark across all 4 formats
        let mut total_tokens = 0usize;
        let t0 = Instant::now();
        for kind in [
            StreamWireKind::OpenAiChat,
            StreamWireKind::OpenAiCompletions,
            StreamWireKind::OllamaChat,
            StreamWireKind::OllamaGenerate,
        ] {
            let mut enc = StreamFrameEncoder::new(kind, "chatcmpl-bench-1", 1_700_000_000, "qwen4-35b-a3b:iq4xs");
            for i in 0..500usize {
                let piece = if i % 7 == 0 {
                    "fn \"fast\"\n\t\\ok"
                } else {
                    " token"
                };
                let frame = enc.encode_chunk(piece, i == 0);
                assert!(!frame.is_empty());
                total_tokens += 1;
            }
            let done = enc.encode_done("stop", 128, 500, 12.5, 450.0, 462_500_000);
            assert!(!done.is_empty());
        }
        let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        let us_per_tok = elapsed_us / (total_tokens as f64);
        assert!(
            us_per_tok < 80.0,
            "zero-copy slab framing overhead must stay < 80 us/tok (< 0.08 ms/tok), measured {us_per_tok:.3} us/tok"
        );

        // 2. End-to-end embedded streaming router overhead + lock-free StrataCalibrationStore feed
        let embedded = synthetic_embedded_engine();
        let resp = embedded
            .dispatch_openai(
                &json!({
                    "model": "qwen4-test-v8",
                    "messages": [{ "role": "user", "content": "hello world" }],
                    "stream": true
                }),
                true,
                true,
                "qwen4-test-v8",
                24,
            )
            .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let _ = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();

        let router_overhead_us = embedded.router_telemetry.avg_overhead_us_per_tok();
        eprintln!(
            "[W5-S03 bench] slab_framing={us_per_tok:.3} us/tok, embedded_dispatch_overhead={router_overhead_us:.3} us/tok"
        );
        assert!(
            router_overhead_us < 80.0,
            "embedded router dispatch overhead must stay < 80 us/tok, measured {router_overhead_us:.3} us/tok"
        );

        // Verify lock-free atomic telemetry feeds StrataCalibrationStore cleanly (with disk save/reload)
        let cal = AtomicStrataCalibrator::new("qwen4-test-v8", "in-process-v8:qwen4exp", 256, 0.68, 0.32);
        let base_hits = embedded.engine.telemetry.moe_cache_hits_total.load(Ordering::Relaxed);
        let base_misses = embedded.engine.telemetry.moe_cache_misses_total.load(Ordering::Relaxed);
        embedded.engine.telemetry.moe_cache_hits_total.fetch_add(180, Ordering::Relaxed);
        embedded.engine.telemetry.moe_cache_misses_total.fetch_add(20, Ordering::Relaxed);
        embedded.engine.telemetry.spec_decode.record_step(4, 3);
        let expected_hit_rate = (base_hits + 180) as f64 / (base_hits + base_misses + 200) as f64;
        let obs = cal
            .observe_engine_telemetry(&embedded.engine.telemetry, Some(&embedded.router_telemetry))
            .expect("expected >= 16 predicted tokens to emit lock-free Strata observation");
        let mut store = StrataCalibrationStore::new();
        assert!(AtomicStrataCalibrator::apply_observation(&mut store, &obs));
        let entry = store
            .get(
                obs.sample.model_fingerprint_hash,
                obs.sample.topology_fingerprint_hash,
            )
            .expect("StrataCalibrationStore must record embedded telemetry entry");
        assert_eq!(entry.sample_count, 1);
        assert!(entry.ewma_decode_tps > 0.0);
        assert!(
            (entry.ewma_vram_hit_rate.unwrap_or(0.0) - expected_hit_rate).abs() < 1e-6,
            "expected hit_rate={expected_hit_rate:.6}, got {:?}",
            entry.ewma_vram_hit_rate
        );
        assert!((entry.measured_spec_accept_rate.unwrap_or(0.0) - 0.75).abs() < 1e-6);

        // Also test async non-blocking StrataCalibrationStore persistence via attach_state_dir
        let tmp_dir = std::env::temp_dir().join(format!(
            "w5-s03-strata-cal-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let async_cal = AtomicStrataCalibrator::new("qwen4-test-v8", "in-process-v8:async", 256, 0.68, 0.32);
        async_cal.attach_state_dir(tmp_dir.clone());
        let async_obs = async_cal
            .observe_engine_telemetry(&embedded.engine.telemetry, None)
            .expect("async Strata observation");
        tokio::time::sleep(Duration::from_millis(60)).await;
        let reloaded = StrataCalibrationStore::load(&tmp_dir);
        assert!(
            reloaded
                .get(
                    async_obs.sample.model_fingerprint_hash,
                    async_obs.sample.topology_fingerprint_hash,
                )
                .is_some(),
            "async StrataCalibrationStore writer must persist calibration entry"
        );
        let _ = std::fs::remove_dir_all(&tmp_dir);

        // Verify InProcessVerifyBackend spec_verify feeds dual Prometheus spec_decode counters lock-free
        let v_backend = embedded.verify_backend();
        let pre = v_backend
            .prefill("sess-prom", &[0, 2, 3], &NetcodeSamplerConfig::default())
            .await
            .expect("in-process prefill");
        let _verdict = v_backend
            .spec_verify(SpecVerifyRequest {
                session_id: "sess-prom".to_string(),
                kv_pos: pre.kv_len,
                anchor_token: pre.first_token,
                draft_tokens: vec![2, 3],
                draft_dists: vec![
                    NetcodeDraftTokenDist::GreedyOneHot { token: 2 },
                    NetcodeDraftTokenDist::GreedyOneHot { token: 3 },
                ],
                sampler_cfg: NetcodeSamplerConfig::default(),
                sampler_state_tokens: vec![0, 2, 3, pre.first_token],
                seed: 42,
            })
            .await
            .expect("in-process spec_verify");
        let prom = embedded.render_prometheus_metrics();
        assert!(prom.contains("oflo:spec_decode_num_draft_tokens_total 6"));
        assert!(prom.contains("llamacpp:spec_decode_num_draft_tokens_total 6"));
    }

    #[test]
    fn embedded_engine_enable_thinking_bos_and_eog_tokens_wiring() {
        let embedded = synthetic_embedded_engine();

        // 1. enable_thinking extraction across OpenAI chat_template_kwargs, top-level, and Ollama think
        assert_eq!(
            EmbeddedOfloEngine::extract_enable_thinking(&json!({
                "chat_template_kwargs": { "enable_thinking": false }
            })),
            Some(false)
        );
        assert_eq!(
            EmbeddedOfloEngine::extract_enable_thinking(&json!({ "enable_thinking": true })),
            Some(true)
        );
        assert_eq!(
            EmbeddedOfloEngine::extract_enable_thinking(&json!({ "think": false })),
            Some(false)
        );
        assert_eq!(
            EmbeddedOfloEngine::extract_enable_thinking(&json!({ "messages": [] })),
            None
        );

        // 2. ChatML formatting forwards enable_thinking=false and reports already_has_bos=false
        let formatted_chatml = embedded.format_prompt_from_body(
            &json!({
                "messages": [{ "role": "user", "content": "What is 2+2?" }],
                "chat_template_kwargs": { "enable_thinking": false }
            }),
            true,
        );
        assert!(!formatted_chatml.already_has_bos);
        assert!(formatted_chatml.text.contains("<think>\n\n</think>\n\n"));

        // 3. DeepSeekV4Think sets already_has_bos=true and honors Ollama `think: false` (ZERO Double-BOS)
        {
            let hyper = embedded.engine.plan.hyper.clone();
            let budget = HardwareBudgetSpec::default();
            let plan = compile_execution_plan(hyper, &budget, &[]);
            let backend = Arc::new(ReferenceCpuBackend::from_plan(&plan));
            let vocab = embedded.engine.vocab_tokens.clone();
            let startup = Arc::new(StartupProgress::new());
            startup.set(LoadPhase::Ready);
            let mut eng = OfloEngine::with_backend(plan, backend, vocab, 0, 1, startup);
            eng.chat_template = oflo_gguf::ChatTemplateKind::DeepSeekV4Think;
            let ds_embedded =
                EmbeddedOfloEngine::from_engine(Arc::new(eng), "deepseek-v41-test".to_string());
            let ds_formatted = ds_embedded.format_prompt_from_body(
                &json!({
                    "messages": [{ "role": "user", "content": "37 * 43?" }],
                    "think": false
                }),
                true,
            );
            assert!(
                ds_formatted.already_has_bos,
                "DeepSeekV4Think must report already_has_bos=true so tokenize_text receives add_bos=false"
            );
            assert!(ds_formatted.text.starts_with("<｜begin▁of▁sentence｜>"));
            assert!(ds_formatted.text.ends_with("<｜Assistant｜></think>"));
        }

        // 4. Raw prompt reports already_has_bos=false
        let formatted_raw = embedded.format_prompt_from_body(&json!({ "prompt": "hello" }), false);
        assert!(!formatted_raw.already_has_bos);
        assert_eq!(formatted_raw.text, "hello");

        // 5. SamplerConfig::eog_tokens merges engine EOG tokens without duplicates
        let sampler = embedded.extract_sampler_for_engine(&json!({
            "eog_tokens": [1, 42]
        }));
        assert!(sampler.eog_tokens.contains(&1));
        assert!(sampler.eog_tokens.contains(&42));
        for &eog in embedded.engine.eog_tokens() {
            assert!(sampler.eog_tokens.contains(&eog));
        }
        assert_eq!(
            sampler.eog_tokens.iter().filter(|&&t| t == 1).count(),
            1,
            "engine EOG token merge must deduplicate"
        );
    }
}
