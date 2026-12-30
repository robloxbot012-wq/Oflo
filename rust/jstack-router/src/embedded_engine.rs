//! In-process embedded `oflo_engine::OfloEngine` runtime (`engineMode: "in-process-v8"`)
//! and zero-downtime [`InProcessVerifyBackend`] for `jstack-router`.
//!
//! Eliminates localhost HTTP hops for local prompts AND eliminates 32 GB kill+reload cycles
//! when attaching/detaching Elastic Helpers by sharing one `Arc<OfloEngine>` across both
//! zero-hop OpenAI/Ollama dispatch and `oflo-core::cluster::netcode::VerifyBackend`.

use axum::{
    body::Body,
    http::{header, StatusCode},
    response::Response,
};
use bytes::Bytes;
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
use oflo_engine::{
    DraftTokenDist as EngineDraftTokenDist, EngineVerifyTarget, HardwareBudgetSpec,
    InProcessSpecVerifyRequest, InProcessVerifyAdapter, OfloEngine,
    SamplerConfig as EngineSamplerConfig, VerifyTokenizerFingerprint,
};
use oflo_gguf::{format_chat_prompt, ChatMessage as GgufChatMessage};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// Bridges `Arc<OfloEngine>` directly into `oflo_engine::EngineVerifyTarget`.
struct OfloEngineVerifyTarget {
    engine: Arc<OfloEngine>,
}

impl EngineVerifyTarget for OfloEngineVerifyTarget {
    fn vocab_size(&self) -> usize {
        self.engine.plan.hyper.vocab_size
    }

    fn eog_tokens(&self) -> Vec<u32> {
        vec![self.engine.eos_token_id]
    }

    fn tokenizer_fingerprint(&self) -> VerifyTokenizerFingerprint {
        VerifyTokenizerFingerprint {
            tokenizer_sha256: self.engine.tokenizer_sha256.clone(),
            vocab_size: self.engine.plan.hyper.vocab_size,
        }
    }

    fn tokenize(&self, text: &str) -> Result<Vec<u32>, String> {
        Ok(self.engine.tokenize_text(text, false))
    }

    fn detokenize(&self, tokens: &[u32]) -> Result<String, String> {
        Ok(self.engine.detokenize_ids(tokens))
    }

    fn eval_batch_logits(
        &self,
        seq_id: u32,
        start_pos: usize,
        tokens: &[u32],
    ) -> Result<Vec<f32>, String> {
        self.engine.forward_tokens_local(seq_id, start_pos, tokens)
    }

    fn checkpoint_state(&self, seq_id: u32) -> Result<u16, String> {
        self.engine.backend.checkpoint_seq(seq_id)
    }

    fn rollback_state(
        &self,
        seq_id: u32,
        new_kv_len: usize,
        checkpoint_slot: Option<u16>,
    ) -> Result<(), String> {
        self.engine
            .rollback_sequence(seq_id, new_kv_len, checkpoint_slot)
    }
}

fn convert_sampler_cfg(cfg: &NetcodeSamplerConfig) -> EngineSamplerConfig {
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

fn convert_draft_dist(dist: &NetcodeDraftTokenDist) -> EngineDraftTokenDist {
    match dist {
        NetcodeDraftTokenDist::Full { probs } => EngineDraftTokenDist::Full {
            probs: probs.clone(),
        },
        NetcodeDraftTokenDist::SparseTopM { entries, tail_mass } => {
            EngineDraftTokenDist::SparseTopM {
                entries: entries.clone(),
                tail_mass: *tail_mass,
            }
        }
        NetcodeDraftTokenDist::GreedyOneHot { token } => {
            EngineDraftTokenDist::GreedyOneHot { token: *token }
        }
    }
}

/// Zero-hop in-process implementation of `oflo_core::cluster::netcode::transport::VerifyBackend`
/// backed directly by `Arc<InProcessVerifyAdapter>`.
pub struct InProcessVerifyBackend {
    adapter: Arc<InProcessVerifyAdapter>,
}

impl InProcessVerifyBackend {
    pub fn new(adapter: Arc<InProcessVerifyAdapter>) -> Self {
        Self { adapter }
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
        let sid = session_id.to_string();
        let toks = prompt_tokens.to_vec();
        let cfg = convert_sampler_cfg(sampler_cfg);
        Box::pin(async move {
            let out = tokio::task::spawn_blocking(move || adapter.prefill(&sid, &toks, &cfg))
                .await
                .map_err(|e| NetcodeError::Transport(format!("in-process prefill join: {e}")))?
                .map_err(NetcodeError::Transport)?;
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
        let engine_req = InProcessSpecVerifyRequest {
            session_id: req.session_id,
            kv_pos: req.kv_pos,
            anchor_token: req.anchor_token,
            draft_tokens: req.draft_tokens,
            draft_dists: req.draft_dists.iter().map(convert_draft_dist).collect(),
            sampler_cfg: convert_sampler_cfg(&req.sampler_cfg),
            sampler_state_tokens: req.sampler_state_tokens,
            seed: req.seed,
        };
        Box::pin(async move {
            let v = tokio::task::spawn_blocking(move || adapter.spec_verify(&engine_req))
                .await
                .map_err(|e| NetcodeError::Transport(format!("in-process verify join: {e}")))?
                .map_err(NetcodeError::Transport)?;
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

/// Embedded in-process Oflo v8 engine hosted directly inside `jstack-router`.
pub struct EmbeddedOfloEngine {
    engine: Arc<OfloEngine>,
    model_tag: String,
    verify_adapter: Arc<InProcessVerifyAdapter>,
    next_seq_id: AtomicU64,
}

impl EmbeddedOfloEngine {
    /// Loads a real single-file or multi-shard GGUF model in-process inside `jstack-router`.
    pub fn load_from_gguf(model_path: &Path, model_tag: String) -> Result<Arc<Self>, String> {
        let budget = HardwareBudgetSpec::detect_local();
        let engine = OfloEngine::load_from_gguf(model_path, &budget, &[])?;
        Ok(Self::from_engine(Arc::new(engine), model_tag))
    }

    /// Wraps an existing `Arc<OfloEngine>` for zero-hop serving and live speculative verification.
    pub fn from_engine(engine: Arc<OfloEngine>, model_tag: String) -> Arc<Self> {
        let target: Arc<dyn EngineVerifyTarget> = Arc::new(OfloEngineVerifyTarget {
            engine: Arc::clone(&engine),
        });
        let verify_adapter = Arc::new(InProcessVerifyAdapter::new(target));
        Arc::new(Self {
            engine,
            model_tag,
            verify_adapter,
            next_seq_id: AtomicU64::new(1),
        })
    }

    pub fn engine(&self) -> &Arc<OfloEngine> {
        &self.engine
    }

    pub fn model_tag(&self) -> &str {
        &self.model_tag
    }

    /// Creates a zero-hop `InProcessVerifyBackend` sharing this engine's KV/SSM/weights.
    pub fn verify_backend(&self) -> Arc<dyn VerifyBackend> {
        Arc::new(InProcessVerifyBackend::new(Arc::clone(&self.verify_adapter)))
    }

    /// Creates a direct in-process token decoder closure for `ClusterRouterBridge`.
    pub fn token_decoder(&self) -> crate::cluster_proxy::TokenDecoderFn {
        let eng = Arc::clone(&self.engine);
        Arc::new(move |tok: u32| eng.detokenize_ids(&[tok]))
    }

    /// Renders dual Prometheus metrics (`oflo:*` + `llamacpp:moe_cache_*` + `llamacpp:spec_decode_*`).
    pub fn render_prometheus_metrics(&self) -> String {
        self.engine.telemetry.render_prometheus()
    }

    fn alloc_seq_id(&self) -> u32 {
        let id = self.next_seq_id.fetch_add(1, Ordering::Relaxed);
        ((id % 900) + 1) as u32
    }

    fn extract_sampler(body: &Value) -> EngineSamplerConfig {
        let opts = body.get("options");
        let temperature = body
            .get("temperature")
            .or_else(|| opts.and_then(|o| o.get("temperature")))
            .and_then(Value::as_f64)
            .unwrap_or(0.0) as f32;
        let top_p = body
            .get("top_p")
            .or_else(|| opts.and_then(|o| o.get("top_p")))
            .and_then(Value::as_f64)
            .unwrap_or(1.0) as f32;
        let top_k = body
            .get("top_k")
            .or_else(|| opts.and_then(|o| o.get("top_k")))
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let seed = body
            .get("seed")
            .or_else(|| opts.and_then(|o| o.get("seed")))
            .and_then(Value::as_u64)
            .unwrap_or(42);
        EngineSamplerConfig {
            temperature,
            top_k,
            top_p,
            seed,
            ..EngineSamplerConfig::default()
        }
    }

    fn format_prompt_from_body(&self, body: &Value, is_chat: bool) -> String {
        if is_chat {
            if let Some(arr) = body.get("messages").and_then(Value::as_array) {
                let msgs: Vec<GgufChatMessage> = arr
                    .iter()
                    .map(|m| GgufChatMessage {
                        role: m
                            .get("role")
                            .and_then(Value::as_str)
                            .unwrap_or("user")
                            .to_string(),
                        content: m
                            .get("content")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                    })
                    .collect();
                return format_chat_prompt(self.engine.chat_template, &msgs, true);
            }
        }
        body.get("prompt")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()
    }

    async fn run_generation(
        &self,
        prompt: String,
        max_tokens: usize,
        sampler: EngineSamplerConfig,
    ) -> Result<(Vec<u32>, usize, f64, f64), String> {
        let eng = Arc::clone(&self.engine);
        let seq_id = self.alloc_seq_id();
        let cap = max_tokens.clamp(1, 4096);
        tokio::task::spawn_blocking(move || {
            let mut prompt_tokens = eng.tokenize_text(&prompt, true);
            if prompt_tokens.is_empty() {
                prompt_tokens.push(eng.bos_token_id);
            }
            let prompt_len = prompt_tokens.len();
            let (gen, _logits, prefill_ms, decode_ms) =
                eng.generate_tokens_sync(seq_id, &prompt_tokens, cap, &sampler)?;
            Ok::<_, String>((gen, prompt_len, prefill_ms, decode_ms))
        })
        .await
        .map_err(|e| format!("embedded generation join error: {e}"))?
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
        let prompt = self.format_prompt_from_body(body, is_chat);
        let sampler = Self::extract_sampler(body);
        let cap = if max_tokens == 0 { 256 } else { max_tokens };
        let (tokens, prompt_len, prefill_ms, decode_ms) =
            match self.run_generation(prompt, cap, sampler).await {
                Ok(v) => v,
                Err(e) => {
                    return Response::builder()
                        .status(StatusCode::INTERNAL_SERVER_ERROR)
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(
                            json!({ "error": { "message": e, "type": "oflo_v8_error" } })
                                .to_string(),
                        ))
                        .unwrap();
                }
            };

        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let req_id = format!("chatcmpl-oflo-v8-{created}");

        if want_stream {
            let mut chunks: Vec<Result<Bytes, std::io::Error>> = Vec::with_capacity(tokens.len() + 2);
            for &tok in &tokens {
                let piece = self.engine.detokenize_ids(&[tok]);
                let evt = if is_chat {
                    json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req_model,
                        "choices": [{
                            "index": 0,
                            "delta": { "content": piece },
                            "finish_reason": Value::Null
                        }]
                    })
                } else {
                    json!({
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": req_model,
                        "choices": [{
                            "index": 0,
                            "text": piece,
                            "finish_reason": Value::Null
                        }]
                    })
                };
                chunks.push(Ok(Bytes::from(format!("data: {evt}\n\n"))));
            }
            let done_evt = if is_chat {
                json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req_model,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": "stop"
                    }]
                })
            } else {
                json!({
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": req_model,
                    "choices": [{
                        "index": 0,
                        "text": "",
                        "finish_reason": "stop"
                    }]
                })
            };
            chunks.push(Ok(Bytes::from(format!("data: {done_evt}\n\ndata: [DONE]\n\n"))));
            let stream = futures_util::stream::iter(chunks);
            return Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/event-stream")
                .header(header::CACHE_CONTROL, "no-cache")
                .header("x-oflo-engine-mode", "in-process-v8")
                .body(Body::from_stream(stream))
                .unwrap();
        }

        let content = self.engine.detokenize_ids(&tokens);
        let payload = if is_chat {
            json!({
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": req_model,
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": content },
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": prompt_len,
                    "completion_tokens": tokens.len(),
                    "total_tokens": prompt_len + tokens.len()
                },
                "timings": {
                    "prompt_n": prompt_len,
                    "prompt_ms": prefill_ms,
                    "predicted_n": tokens.len(),
                    "predicted_ms": decode_ms
                }
            })
        } else {
            json!({
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": req_model,
                "choices": [{
                    "index": 0,
                    "text": content,
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": prompt_len,
                    "completion_tokens": tokens.len(),
                    "total_tokens": prompt_len + tokens.len()
                }
            })
        };
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/json")
            .header("x-oflo-engine-mode", "in-process-v8")
            .body(Body::from(payload.to_string()))
            .unwrap()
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
        let prompt = self.format_prompt_from_body(body, !is_generate || body.get("messages").is_some());
        let sampler = Self::extract_sampler(body);
        let cap = if max_tokens == 0 { 256 } else { max_tokens };
        let (tokens, prompt_len, prefill_ms, decode_ms) =
            match self.run_generation(prompt, cap, sampler).await {
                Ok(v) => v,
                Err(e) => {
                    return Response::builder()
                        .status(StatusCode::INTERNAL_SERVER_ERROR)
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(json!({ "error": e }).to_string()))
                        .unwrap();
                }
            };

        let now = Utc::now().to_rfc3339();
        if want_stream {
            let mut lines: Vec<Result<Bytes, std::io::Error>> = Vec::with_capacity(tokens.len() + 1);
            for &tok in &tokens {
                let piece = self.engine.detokenize_ids(&[tok]);
                let obj = if is_generate {
                    json!({
                        "model": req_model,
                        "created_at": now,
                        "response": piece,
                        "done": false
                    })
                } else {
                    json!({
                        "model": req_model,
                        "created_at": now,
                        "message": { "role": "assistant", "content": piece },
                        "done": false
                    })
                };
                lines.push(Ok(Bytes::from(format!("{obj}\n"))));
            }
            let final_obj = if is_generate {
                json!({
                    "model": req_model,
                    "created_at": now,
                    "response": "",
                    "done": true,
                    "done_reason": "stop",
                    "prompt_eval_count": prompt_len,
                    "prompt_eval_duration": (prefill_ms * 1e6) as u64,
                    "eval_count": tokens.len(),
                    "eval_duration": (decode_ms * 1e6) as u64
                })
            } else {
                json!({
                    "model": req_model,
                    "created_at": now,
                    "message": { "role": "assistant", "content": "" },
                    "done": true,
                    "done_reason": "stop",
                    "prompt_eval_count": prompt_len,
                    "prompt_eval_duration": (prefill_ms * 1e6) as u64,
                    "eval_count": tokens.len(),
                    "eval_duration": (decode_ms * 1e6) as u64
                })
            };
            lines.push(Ok(Bytes::from(format!("{final_obj}\n"))));
            return Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "application/x-ndjson")
                .header("x-oflo-engine-mode", "in-process-v8")
                .body(Body::from_stream(futures_util::stream::iter(lines)))
                .unwrap();
        }

        let content = self.engine.detokenize_ids(&tokens);
        let payload = if is_generate {
            json!({
                "model": req_model,
                "created_at": now,
                "response": content,
                "done": true,
                "done_reason": "stop",
                "prompt_eval_count": prompt_len,
                "eval_count": tokens.len()
            })
        } else {
            json!({
                "model": req_model,
                "created_at": now,
                "message": { "role": "assistant", "content": content },
                "done": true,
                "done_reason": "stop",
                "prompt_eval_count": prompt_len,
                "eval_count": tokens.len()
            })
        };
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/json")
            .header("x-oflo-engine-mode", "in-process-v8")
            .body(Body::from(payload.to_string()))
            .unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster_proxy::ClusterRouterBridge;
    use oflo_engine::{
        arch::{ModelArchKind, ModelHyperParams},
        compile_execution_plan, HardwareBudgetSpec, LoadPhase, ReferenceCpuBackend, StartupProgress,
    };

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

        // 1. Zero-hop OpenAI SSE streaming
        let req_body = json!({
            "model": "qwen4-test-v8",
            "messages": [{"role": "user", "content": "hello world"}],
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
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let sse = String::from_utf8_lossy(&bytes);
        assert!(sse.contains("data: [DONE]"));

        // 2. Dual Prometheus metrics (oflo:* + llamacpp:moe_cache_* aliases)
        let metrics = embedded.render_prometheus_metrics();
        assert!(metrics.contains("oflo:moe_cache_hits_total"));
        assert!(metrics.contains("llamacpp:moe_cache_hits_total"));
        assert!(metrics.contains("oflo:tokens_predicted_total"));
        assert!(metrics.contains("llamacpp:tokens_predicted_total"));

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
}
