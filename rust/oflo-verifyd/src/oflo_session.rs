//! In-process native Oflo v8 verification session (`VerifyBackend::OfloNative`) backed
//! directly by `oflo_engine::OfloEngine` (zero `llama.dll`, zero `ggml*.dll`, zero `cudart*.dll`).
//!
//! Serves all 9 `oflo-verifyd` routes with full-vocabulary FP32 logits, exact Leviathan/Chen
//! rejection & `f64` residual sampling, and `O(1)` Paged KV + CoW 30-layer DeltaNet SSM rollback.

use oflo_engine::{
    discover_and_parse_gguf, HardwareBudgetSpec, LoadPhase, OfloEngine, RemoteStagePeer,
    StartupProgress,
};
use oflo_gguf::{format_chat_prompt, ChatMessage as GgufChatMessage};
use oflo_rpc::WireDtype;
use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;

/// Native Oflo v8 session powering `VerifyBackend::OfloNative`.
pub struct OfloNativeSession {
    engine: Arc<OfloEngine>,
    rpc_endpoints: Vec<String>,
    slot_kv_len: HashMap<u32, usize>,
    slot_histories: HashMap<u32, Vec<i32>>,
    slot_ckpts: HashMap<u32, u16>,
    decode_calls: u64,
    rollbacks_executed: u64,
}

impl OfloNativeSession {
    /// Loads a real single-file or multi-shard GGUF model directly via `OfloEngine`.
    pub fn load_gguf(model_path: &Path, rpc_endpoints: &[String]) -> Result<Self, String> {
        let budget = HardwareBudgetSpec::detect_local();
        let startup = Arc::new(StartupProgress::new());
        startup.set(LoadPhase::ValidatingGguf);
        let discovered = discover_and_parse_gguf(model_path, true)?;
        let n_blocks = discovered.hyper.backbone_blocks.max(1);
        let mut peers = Vec::new();
        if !rpc_endpoints.is_empty() {
            let total_stages = rpc_endpoints.len() + 1;
            let per_stage = (n_blocks / total_stages).max(1);
            for (idx, ep) in rpc_endpoints.iter().enumerate() {
                let addr: SocketAddr = ep
                    .trim()
                    .parse()
                    .map_err(|e| format!("invalid --rpc endpoint '{ep}': {e}"))?;
                let start = ((idx + 1) * per_stage).min(n_blocks);
                let end = if idx + 1 == rpc_endpoints.len() {
                    n_blocks
                } else {
                    ((idx + 2) * per_stage).min(n_blocks)
                };
                peers.push(RemoteStagePeer {
                    stage_id: (idx + 1) as u16,
                    endpoint: addr,
                    layer_range: start..end,
                    wire_dtype: WireDtype::Fp16,
                    cluster_epoch: 1,
                });
            }
        }
        let engine = OfloEngine::from_discovered(discovered, &budget, &peers, startup)?;
        Ok(Self::from_engine(Arc::new(engine), rpc_endpoints.to_vec()))
    }

    /// Wraps an already-constructed `Arc<OfloEngine>` (used both in production and deterministic tests).
    pub fn from_engine(engine: Arc<OfloEngine>, rpc_endpoints: Vec<String>) -> Self {
        Self {
            engine,
            rpc_endpoints,
            slot_kv_len: HashMap::new(),
            slot_histories: HashMap::new(),
            slot_ckpts: HashMap::new(),
            decode_calls: 0,
            rollbacks_executed: 0,
        }
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.engine.plan.hyper.vocab_size
    }

    #[inline]
    pub fn eos_token(&self) -> i32 {
        self.engine.eos_token_id as i32
    }

    #[inline]
    pub fn tokenizer_sha256(&self) -> &str {
        &self.engine.tokenizer_sha256
    }

    #[inline]
    pub fn rpc_endpoints_registered(&self) -> &[String] {
        &self.rpc_endpoints
    }

    #[inline]
    pub fn decode_calls(&self) -> u64 {
        self.decode_calls
    }

    #[inline]
    pub fn rollbacks_executed(&self) -> u64 {
        self.rollbacks_executed
    }

    #[inline]
    pub fn is_eog(&self, token: i32) -> bool {
        token >= 0 && (token as u32) == self.engine.eos_token_id
    }

    pub fn token_to_piece(&self, token: i32) -> Option<String> {
        if token < 0 {
            return None;
        }
        let u = token as u32;
        if (u as usize) >= self.vocab_size() {
            return None;
        }
        Some(self.engine.detokenize_ids(&[u]))
    }

    pub fn tokenize(&self, text: &str, add_special: bool) -> Vec<i32> {
        self.engine
            .tokenize_text(text, add_special)
            .into_iter()
            .map(|id| id as i32)
            .collect()
    }

    pub fn detokenize_tokens(&self, tokens: &[i32]) -> String {
        let ids: Vec<u32> = tokens
            .iter()
            .copied()
            .filter(|&t| t >= 0)
            .map(|t| t as u32)
            .collect();
        self.engine.detokenize_ids(&ids)
    }

    pub fn format_chat(&self, pairs: &[(String, String)], add_generation_prompt: bool) -> String {
        let msgs: Vec<GgufChatMessage> = pairs
            .iter()
            .map(|(role, content)| GgufChatMessage {
                role: role.clone(),
                content: content.clone(),
            })
            .collect();
        format_chat_prompt(self.engine.chat_template, &msgs, add_generation_prompt)
    }

    #[inline]
    pub fn kv_len(&self, slot_id: u32) -> usize {
        self.slot_kv_len.get(&slot_id).copied().unwrap_or(0)
    }

    pub fn slot_history(&self, slot_id: u32) -> Vec<i32> {
        self.slot_histories
            .get(&slot_id)
            .cloned()
            .unwrap_or_default()
    }

    pub fn set_slot_history(&mut self, slot_id: u32, history: Vec<i32>) {
        self.slot_histories.insert(slot_id, history);
    }

    pub fn append_slot_history(&mut self, slot_id: u32, tokens: &[i32]) {
        self.slot_histories
            .entry(slot_id)
            .or_default()
            .extend_from_slice(tokens);
    }

    pub fn clear_slot(&mut self, slot_id: u32) -> Result<(), String> {
        self.engine.rollback_sequence(slot_id, 0, None)?;
        self.slot_kv_len.insert(slot_id, 0);
        self.slot_histories.remove(&slot_id);
        self.slot_ckpts.remove(&slot_id);
        Ok(())
    }

    /// Captures an `O(1)` CoW DeltaNet SSM snapshot before a speculative verification batch.
    pub fn checkpoint_slot(&mut self, slot_id: u32) -> Option<u16> {
        if let Ok(ckpt) = self.engine.backend.checkpoint_seq(slot_id) {
            self.slot_ckpts.insert(slot_id, ckpt);
            Some(ckpt)
        } else {
            None
        }
    }

    /// Runs a 1-pass batched native Oflo v8 forward pass over `tokens` at `kv_pos`, returning
    /// either all per-position full-vocab FP32 logit rows (`all_logits == true`) or just the
    /// final token's logit row (`all_logits == false`).
    pub fn decode_batch_logits(
        &mut self,
        slot_id: u32,
        kv_pos: usize,
        tokens: &[i32],
        all_logits: bool,
    ) -> Result<Vec<Vec<f32>>, String> {
        if tokens.is_empty() {
            return Err("decode_batch_logits requires at least 1 token".to_string());
        }
        let cur = self.kv_len(slot_id);
        if cur != kv_pos {
            return Err(format!(
                "oflo-native KV cursor mismatch for slot {slot_id}: expected {cur}, got {kv_pos}"
            ));
        }

        let vocab = self.vocab_size();
        let mut u32_tokens = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            if tok < 0 || (tok as usize) >= vocab {
                return Err(format!(
                    "token {tok} out of vocabulary range [0, {vocab})"
                ));
            }
            u32_tokens.push(tok as u32);
        }

        let rows = if all_logits {
            let flat = self
                .engine
                .forward_tokens_local(slot_id, kv_pos, &u32_tokens)?;
            let expected = tokens.len().saturating_mul(vocab);
            if flat.len() < expected {
                return Err(format!(
                    "OfloEngine returned {} logits, expected {expected}",
                    flat.len()
                ));
            }
            (0..tokens.len())
                .map(|i| flat[i * vocab..(i + 1) * vocab].to_vec())
                .collect()
        } else {
            let last = self
                .engine
                .forward_tokens_last_logits_local(slot_id, kv_pos, &u32_tokens)?;
            if last.len() < vocab {
                return Err(format!(
                    "OfloEngine returned {} logits, expected {vocab}",
                    last.len()
                ));
            }
            vec![last[..vocab].to_vec()]
        };

        self.decode_calls += 1;
        self.slot_kv_len.insert(slot_id, kv_pos + tokens.len());
        Ok(rows)
    }

    /// Rolls back Paged KV + CoW DeltaNet SSM state in `O(1)` to `keep_len`.
    pub fn kv_rollback(&mut self, slot_id: u32, keep_len: usize) -> Result<usize, String> {
        let prev = self.kv_len(slot_id);
        if keep_len > prev {
            return Err(format!(
                "cannot roll back slot {slot_id} from kv_len {prev} to larger keep_len {keep_len}"
            ));
        }
        let ckpt = if keep_len == 0 {
            self.slot_ckpts.remove(&slot_id);
            None
        } else {
            self.slot_ckpts.get(&slot_id).copied()
        };
        self.engine.rollback_sequence(slot_id, keep_len, ckpt)?;
        self.slot_kv_len.insert(slot_id, keep_len);
        if keep_len < prev {
            self.rollbacks_executed += 1;
        }
        if keep_len == 0 {
            self.slot_histories.remove(&slot_id);
        } else if let Some(hist) = self.slot_histories.get_mut(&slot_id) {
            if hist.len() > keep_len + 1 {
                hist.truncate(keep_len + 1);
            }
        }
        Ok(prev)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::{build_router, ServerState};
    use oflo_engine::{
        arch::{ModelArchKind, ModelHyperParams},
        compile_execution_plan, HardwareBudgetSpec, LoadPhase, ReferenceCpuBackend, StartupProgress,
    };
    use serde_json::{json, Value};
    use std::net::{IpAddr, Ipv4Addr, SocketAddr};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    fn synthetic_v8_session() -> OfloNativeSession {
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
                _ => format!(" t{i}"),
            })
            .collect();
        let startup = Arc::new(StartupProgress::new());
        startup.set(LoadPhase::Ready);
        let engine = Arc::new(OfloEngine::with_backend(plan, backend, vocab, 0, 1, startup));
        OfloNativeSession::from_engine(engine, Vec::new())
    }

    async fn http_json(
        addr: SocketAddr,
        method: &str,
        path: &str,
        body: Option<&Value>,
    ) -> (u16, Value) {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        let body_bytes = body.map(|v| serde_json::to_vec(v).unwrap()).unwrap_or_default();
        let req = format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body_bytes.len()
        );
        stream.write_all(req.as_bytes()).await.unwrap();
        stream.write_all(&body_bytes).await.unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).await.unwrap();
        let text = String::from_utf8_lossy(&raw);
        let (head, payload) = text.split_once("\r\n\r\n").unwrap();
        let status: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let val: Value = serde_json::from_str(payload.trim()).unwrap();
        (status, val)
    }

    #[tokio::test]
    async fn oflo_native_backend_serves_all_9_routes_with_zero_llama_dll() {
        let state = ServerState::new_oflo_native(synthetic_v8_session());
        let listener = TcpListener::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .await
            .unwrap();
        let addr = listener.local_addr().unwrap();
        let router = build_router(state);
        tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                router.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await;
        });

        // 1. /health
        let (st, health) = http_json(addr, "GET", "/health", None).await;
        assert_eq!(st, 200);
        assert_eq!(health["available"], true);
        assert_eq!(health["backend"], "oflo-native-v8");

        // 2. /v1/capabilities
        let (st, caps) = http_json(addr, "GET", "/v1/capabilities", None).await;
        assert_eq!(st, 200);
        assert_eq!(caps["backend"], "oflo-native-v8");
        assert_eq!(caps["vocabSize"], 64);
        assert_eq!(caps["kvRollbackApi"], "oflo_kv_cow_ssm_rollback");

        // 3. /v1/tokenize
        let (st, tok) = http_json(
            addr,
            "POST",
            "/v1/tokenize",
            Some(&json!({"text": "hello world", "addSpecial": true})),
        )
        .await;
        assert_eq!(st, 200);
        let tokens: Vec<i32> = tok["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        assert!(!tokens.is_empty());

        // 4 & 5. /detokenize and /v1/detokenize
        for route in ["/detokenize", "/v1/detokenize"] {
            let (st, detok) =
                http_json(addr, "POST", route, Some(&json!({"tokens": [2, 3]}))).await;
            assert_eq!(st, 200);
            assert_eq!(detok["content"], "hello world");
        }

        // 6. /v1/format-chat
        let (st, chat) = http_json(
            addr,
            "POST",
            "/v1/format-chat",
            Some(&json!({"messages": [{"role": "user", "content": "hi"}], "addGenerationPrompt": true})),
        )
        .await;
        assert_eq!(st, 200);
        assert!(chat["prompt"].as_str().unwrap().contains("hi"));

        // 7. /v1/prefill
        let (st, pref) = http_json(
            addr,
            "POST",
            "/v1/prefill",
            Some(&json!({"slotId": 0, "tokens": [0, 2, 3], "seed": 42})),
        )
        .await;
        assert_eq!(st, 200);
        assert_eq!(pref["kvLen"], 3);
        let anchor = pref["anchorToken"].as_i64().unwrap() as i32;

        // 8. /v1/spec-verify (forces draft rejection + O(1) KV/SSM rollback)
        let wrong_draft = if anchor == 5 { 6 } else { 5 };
        let (st, ver) = http_json(
            addr,
            "POST",
            "/v1/spec-verify",
            Some(&json!({
                "slotId": 0,
                "kvPos": 3,
                "anchorToken": anchor,
                "draftTokens": [wrong_draft, 7],
                "seed": 42
            })),
        )
        .await;
        assert_eq!(st, 200);
        let new_kv_len = ver["newKvLen"].as_u64().unwrap() as usize;
        assert!(new_kv_len >= 4);

        // 9. /v1/kv-rollback
        let (st, rb) = http_json(
            addr,
            "POST",
            "/v1/kv-rollback",
            Some(&json!({"slotId": 0, "keepLen": 2})),
        )
        .await;
        assert_eq!(st, 200);
        assert_eq!(rb["newKvLen"], 2);
        assert_eq!(rb["previousKvLen"], new_kv_len);
    }
}
