//! Pure `/v1/*` zero-DOM wire-frame encoding helpers for `jstack-router` (`:11434`).
//! Zero `oflo-engine`, zero `oflo-gguf`, and zero Ollama NDJSON dependencies.

use bytes::{BufMut, Bytes, BytesMut};
use serde_json::Value;

const STREAM_SLAB_BYTES: usize = 8192;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StreamWireKind {
    OpenAiChat,
    OpenAiCompletions,
}

impl StreamWireKind {
    #[inline]
    pub(crate) fn stream_content_type(self) -> &'static str {
        let _ = self;
        "text/event-stream; charset=utf-8"
    }
}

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
        }
        self.slab.split().freeze()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_done(
        &mut self,
        finish_reason: &str,
        prompt_tokens: u64,
        completion_tokens: u64,
        prompt_ms: f64,
        predicted_ms: f64,
        _total_ns: u64,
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
        }
        self.slab.split().freeze()
    }
}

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
    _total_ns: u64,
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
    }
    dst.freeze()
}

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

pub(crate) fn extract_prompt_field(body: &Value) -> &str {
    match body.get("prompt") {
        Some(Value::String(s)) => s.as_str(),
        Some(Value::Array(arr)) => arr.first().and_then(Value::as_str).unwrap_or(""),
        _ => "",
    }
}

#[allow(dead_code)]
pub(crate) fn extract_tok_per_sec_from_json(j: &Value) -> f64 {
    if let Some(tps) = j
        .get("timings")
        .and_then(|t| t.get("predicted_per_second"))
        .and_then(Value::as_f64)
    {
        if tps.is_finite() && tps > 0.0 {
            return tps;
        }
    }
    if let Some(t) = j.get("timings") {
        let n = t.get("predicted_n").and_then(Value::as_f64).unwrap_or(0.0);
        let ms = t.get("predicted_ms").and_then(Value::as_f64).unwrap_or(0.0);
        if n > 0.0 && ms > 0.0 {
            return n / (ms / 1000.0);
        }
    }
    0.0
}
