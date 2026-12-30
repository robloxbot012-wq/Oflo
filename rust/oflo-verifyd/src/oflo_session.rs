//! Zero-copy in-process native Oflo v8 verification session (`VerifyBackend::OfloNative`) backed
//! directly by `oflo_engine::OfloEngine` (zero `llama.dll`, zero `ggml*.dll`, zero `cudart*.dll`).
//!
//! Serves all 9 `oflo-verifyd` routes with full-vocabulary FP32 logits, zero per-row logit copies
//! (`ZeroCopyLogitsBatch` + recycled row descriptor pool + reusable `u32` token scratch + reusable
//! 64-byte/page-aligned `AlignedVerifyScratch`), exact `f64` Leviathan/Chen rejection & residual
//! sampling, and `O(1)` Paged KV + CoW 30-layer DeltaNet SSM rollback preserving
//! `committed_tokens.len() == backbone_kv_len + 1`.

use oflo_engine::verify_adapter::{
    verify_slices_zero_copy, AlignedLogitsBuffer, AlignedLogitsPool, AlignedVerifyScratch,
    InProcessVerifyVerdict, VerifyScratchStats, ZeroCopyLogitsBatch,
};
use oflo_engine::{
    discover_and_parse_gguf, DraftTokenDist, HardwareBudgetSpec, LoadPhase, OfloEngine,
    RemoteStagePeer, SamplerConfig as EngineSamplerConfig, StartupProgress,
};
use oflo_gguf::{format_chat_prompt, ChatMessage as GgufChatMessage};
use oflo_rpc::WireDtype;
use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const MAX_INLINE_LOGIT_ROWS: usize = 32;

/// Native Oflo v8 session powering `VerifyBackend::OfloNative`.
pub struct OfloNativeSession {
    engine: Arc<OfloEngine>,
    rpc_endpoints: Vec<String>,
    slot_kv_len: HashMap<u32, usize>,
    slot_histories: HashMap<u32, Vec<i32>>,
    slot_ckpts: HashMap<u32, u16>,
    /// Reusable token conversion scratch (eliminates per-step `Vec<u32>` heap allocations).
    u32_tokens_scratch: Vec<u32>,
    /// Reusable history conversion scratch for in-process `f64` verification.
    history_u32_scratch: Vec<u32>,
    /// Thread-safe slab & row-descriptor pool recycled automatically when `ZeroCopyLogitsBatch` drops.
    logits_pool: Arc<AlignedLogitsPool>,
    /// Reusable 64-byte/page-aligned exact `f64` Leviathan/Chen verifier scratch.
    verify_scratch: AlignedVerifyScratch,
    vocab_size: usize,
    eos_token_id: u32,
    decode_calls: u64,
    rollbacks_executed: u64,
    zero_copy_handoffs: u64,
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
        let vocab_size = engine.plan.hyper.vocab_size;
        let eos_token_id = engine.eos_token_id;
        Self {
            engine,
            rpc_endpoints,
            slot_kv_len: HashMap::new(),
            slot_histories: HashMap::new(),
            slot_ckpts: HashMap::new(),
            u32_tokens_scratch: Vec::with_capacity(MAX_INLINE_LOGIT_ROWS),
            history_u32_scratch: Vec::with_capacity(128),
            logits_pool: AlignedLogitsPool::new(vocab_size, 0),
            verify_scratch: AlignedVerifyScratch::with_vocab_and_rows(vocab_size, 1),
            vocab_size,
            eos_token_id,
            decode_calls: 0,
            rollbacks_executed: 0,
            zero_copy_handoffs: 0,
        }
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[inline]
    pub fn eos_token(&self) -> i32 {
        self.eos_token_id as i32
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
    #[allow(dead_code)]
    pub fn zero_copy_handoffs(&self) -> u64 {
        self.zero_copy_handoffs
    }

    #[inline]
    #[allow(dead_code)]
    pub fn scratch_stats(&self) -> VerifyScratchStats {
        self.verify_scratch.stats()
    }

    #[inline]
    #[allow(dead_code)]
    pub fn recycled_row_vecs(&self) -> u64 {
        self.logits_pool.recycled_row_vecs()
    }

    #[inline]
    pub fn is_eog(&self, token: i32) -> bool {
        token >= 0 && (token as u32) == self.eos_token_id
    }

    pub fn token_to_piece(&self, token: i32) -> Option<String> {
        if token < 0 {
            return None;
        }
        let u = token as u32;
        if (u as usize) >= self.vocab_size {
            return None;
        }
        // Fast direct lookup avoiding temporary Vec allocation when using flat GGUF vocab pieces.
        if self.engine.gguf_tokenizer.is_none() {
            if let Some(piece) = self.engine.vocab_tokens.get(u as usize) {
                return if piece.contains('\u{2581}') || piece.contains('\u{0120}') {
                    Some(piece.replace(['\u{2581}', '\u{0120}'], " "))
                } else {
                    Some(piece.clone())
                };
            }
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

    #[inline]
    #[allow(dead_code)]
    pub fn slot_history_len(&self, slot_id: u32) -> usize {
        self.slot_histories.get(&slot_id).map_or(0, Vec::len)
    }

    #[inline]
    #[allow(dead_code)]
    pub fn slot_history_slice(&self, slot_id: u32) -> &[i32] {
        self.slot_histories.get(&slot_id).map_or(&[], Vec::as_slice)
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

    fn validate_and_stage_tokens(
        &mut self,
        slot_id: u32,
        kv_pos: usize,
        tokens: &[i32],
    ) -> Result<(), String> {
        if tokens.is_empty() {
            return Err("decode_batch_logits requires at least 1 token".to_string());
        }
        let cur = self.kv_len(slot_id);
        if cur != kv_pos {
            return Err(format!(
                "oflo-native KV cursor mismatch for slot {slot_id}: expected {cur}, got {kv_pos}"
            ));
        }

        let vocab = self.vocab_size;
        self.u32_tokens_scratch.clear();
        self.u32_tokens_scratch.reserve(tokens.len());
        for &tok in tokens {
            if tok < 0 || (tok as usize) >= vocab {
                return Err(format!(
                    "token {tok} out of vocabulary range [0, {vocab})"
                ));
            }
            self.u32_tokens_scratch.push(tok as u32);
        }
        Ok(())
    }

    /// Runs a 1-pass batched native Oflo v8 forward pass over `tokens` at `kv_pos`, returning a
    /// zero-copy [`ZeroCopyLogitsBatch`] referencing either all per-position full-vocab FP32 logit
    /// rows (`all_logits == true`) or just the final token's logit row (`all_logits == false`).
    ///
    /// Eliminates the multi-MB per-row `slice.to_vec()` copies and heap allocations while remaining
    /// 100% drop-in compatible with `oflo-verifyd`'s Axum handlers (`&batch[0]` and `batch.as_slice()`).
    pub fn decode_batch_logits(
        &mut self,
        slot_id: u32,
        kv_pos: usize,
        tokens: &[i32],
        all_logits: bool,
    ) -> Result<ZeroCopyLogitsBatch, String> {
        self.validate_and_stage_tokens(slot_id, kv_pos, tokens)?;
        let vocab = self.vocab_size;

        let batch = if all_logits {
            let flat = self
                .engine
                .forward_tokens_local(slot_id, kv_pos, &self.u32_tokens_scratch)?;
            let expected = tokens.len().saturating_mul(vocab);
            if flat.len() < expected {
                return Err(format!(
                    "OfloEngine returned {} logits, expected {expected}",
                    flat.len()
                ));
            }
            ZeroCopyLogitsBatch::from_flat_vec(
                flat,
                tokens.len(),
                vocab,
                Some(Arc::clone(&self.logits_pool)),
            )?
        } else {
            let last = self
                .engine
                .forward_tokens_last_logits_local(slot_id, kv_pos, &self.u32_tokens_scratch)?;
            if last.len() < vocab {
                return Err(format!(
                    "OfloEngine returned {} logits, expected {vocab}",
                    last.len()
                ));
            }
            ZeroCopyLogitsBatch::from_flat_vec(
                last,
                1,
                vocab,
                Some(Arc::clone(&self.logits_pool)),
            )?
        };

        self.decode_calls += 1;
        self.zero_copy_handoffs += 1;
        self.slot_kv_len.insert(slot_id, kv_pos + tokens.len());
        Ok(batch)
    }

    /// Callback-based zero-copy batched decode mirroring `LlamaSession::decode_batch_with_logits`.
    ///
    /// Hands `&[&[f32]]` logit slices directly to `f` via a stack-allocated slice table (zero `Arc`,
    /// zero per-row `Vec<f32>` copies, zero row-descriptor heap allocations for `tokens.len() <= 32`).
    #[allow(dead_code)]
    pub fn decode_batch_with_logits<R, F>(
        &mut self,
        slot_id: u32,
        kv_pos: usize,
        tokens: &[i32],
        all_logits: bool,
        f: F,
    ) -> Result<R, String>
    where
        F: FnOnce(&Self, &[&[f32]]) -> R,
    {
        self.validate_and_stage_tokens(slot_id, kv_pos, tokens)?;
        let vocab = self.vocab_size;

        let flat = if all_logits {
            let flat = self
                .engine
                .forward_tokens_local(slot_id, kv_pos, &self.u32_tokens_scratch)?;
            let expected = tokens.len().saturating_mul(vocab);
            if flat.len() < expected {
                return Err(format!(
                    "OfloEngine returned {} logits, expected {expected}",
                    flat.len()
                ));
            }
            flat
        } else {
            let last = self
                .engine
                .forward_tokens_last_logits_local(slot_id, kv_pos, &self.u32_tokens_scratch)?;
            if last.len() < vocab {
                return Err(format!(
                    "OfloEngine returned {} logits, expected {vocab}",
                    last.len()
                ));
            }
            last
        };

        self.decode_calls += 1;
        self.zero_copy_handoffs += 1;
        self.slot_kv_len.insert(slot_id, kv_pos + tokens.len());

        let row_count = if all_logits { tokens.len() } else { 1 };
        if row_count <= MAX_INLINE_LOGIT_ROWS {
            let mut inline_rows: [&[f32]; MAX_INLINE_LOGIT_ROWS] = [&[]; MAX_INLINE_LOGIT_ROWS];
            for (i, slot) in inline_rows.iter_mut().enumerate().take(row_count) {
                *slot = &flat[i * vocab..(i + 1) * vocab];
            }
            Ok(f(&*self, &inline_rows[..row_count]))
        } else {
            let rows: Vec<&[f32]> = (0..row_count)
                .map(|i| &flat[i * vocab..(i + 1) * vocab])
                .collect();
            Ok(f(&*self, &rows))
        }
    }

    /// Direct zero-copy in-process speculative verification bridging `OfloEngine` directly into
    /// `verify_adapter::verify_slices_zero_copy` using reusable 64-byte/page-aligned `f64` scratch
    /// buffers, `O(1)` CoW DeltaNet SSM rollback, and strict `slot_history.len() == kv_len + 1`.
    #[allow(clippy::too_many_arguments, dead_code)]
    pub fn verify_speculative_zero_copy(
        &mut self,
        slot_id: u32,
        kv_pos: usize,
        anchor_token: u32,
        draft_tokens: &[u32],
        draft_dists: &[DraftTokenDist],
        sampler_cfg: &EngineSamplerConfig,
        seed: u64,
    ) -> Result<InProcessVerifyVerdict, String> {
        let t0 = Instant::now();
        let cur = self.kv_len(slot_id);
        if cur != kv_pos {
            return Err(format!(
                "oflo-native KV cursor mismatch for slot {slot_id}: expected {cur}, got {kv_pos}"
            ));
        }

        let vocab = self.vocab_size;
        let batch_len = 1 + draft_tokens.len();
        self.u32_tokens_scratch.clear();
        self.u32_tokens_scratch.reserve(batch_len);
        if (anchor_token as usize) >= vocab {
            return Err(format!(
                "anchor token {anchor_token} out of vocabulary range [0, {vocab})"
            ));
        }
        self.u32_tokens_scratch.push(anchor_token);
        for &tok in draft_tokens {
            if (tok as usize) >= vocab {
                return Err(format!(
                    "draft token {tok} out of vocabulary range [0, {vocab})"
                ));
            }
            self.u32_tokens_scratch.push(tok);
        }

        let _ckpt = self.checkpoint_slot(slot_id);
        let flat = self
            .engine
            .forward_tokens_local(slot_id, kv_pos, &self.u32_tokens_scratch)?;
        let expected = batch_len.saturating_mul(vocab);
        if flat.len() < expected {
            return Err(format!(
                "OfloEngine returned {} logits, expected {expected}",
                flat.len()
            ));
        }
        self.decode_calls += 1;
        self.zero_copy_handoffs += 1;
        self.slot_kv_len.insert(slot_id, kv_pos + batch_len);

        // Stage recent history into reusable u32 scratch without allocating.
        self.history_u32_scratch.clear();
        if let Some(hist) = self.slot_histories.get(&slot_id) {
            let need = sampler_cfg
                .repeat_last_n
                .max(sampler_cfg.stop_sequences.iter().map(Vec::len).max().unwrap_or(0));
            if need > 0 {
                let start = hist.len().saturating_sub(need);
                self.history_u32_scratch
                    .extend(hist[start..].iter().filter(|&&t| t >= 0).map(|&t| t as u32));
            }
        }

        let default_eog = [self.eos_token_id];
        let effective_eog: &[u32] = if sampler_cfg.eog_tokens.is_empty() {
            &default_eog
        } else {
            &sampler_cfg.eog_tokens
        };

        let outcome = if batch_len <= MAX_INLINE_LOGIT_ROWS {
            let mut inline_rows: [&[f32]; MAX_INLINE_LOGIT_ROWS] = [&[]; MAX_INLINE_LOGIT_ROWS];
            for (i, slot) in inline_rows.iter_mut().enumerate().take(batch_len) {
                *slot = &flat[i * vocab..(i + 1) * vocab];
            }
            verify_slices_zero_copy(
                &inline_rows[..batch_len],
                draft_tokens,
                draft_dists,
                &self.history_u32_scratch,
                sampler_cfg,
                effective_eog,
                seed,
                &mut self.verify_scratch,
            )
        } else {
            let rows: Vec<&[f32]> = (0..batch_len)
                .map(|i| &flat[i * vocab..(i + 1) * vocab])
                .collect();
            verify_slices_zero_copy(
                &rows,
                draft_tokens,
                draft_dists,
                &self.history_u32_scratch,
                sampler_cfg,
                effective_eog,
                seed,
                &mut self.verify_scratch,
            )
        };

        let new_kv_len = if outcome.bonus_token.is_some() {
            kv_pos + 1 + outcome.accepted_len
        } else {
            kv_pos + outcome.accepted_len
        };
        let eval_end_kv = kv_pos + batch_len;
        let needs_rollback = outcome.rolled_back || new_kv_len < eval_end_kv;

        if needs_rollback {
            self.kv_rollback(slot_id, new_kv_len)?;
        }

        if let Some(hist) = self.slot_histories.get_mut(&slot_id) {
            let expected_prefix = kv_pos + 1;
            if hist.len() > expected_prefix {
                hist.truncate(expected_prefix);
            }
            hist.extend(outcome.committed_delta.iter().map(|&t| t as i32));
            debug_assert!(
                hist.is_empty() || hist.len() == new_kv_len + 1,
                "slot_history.len()={} != new_kv_len+1 ({})",
                hist.len(),
                new_kv_len + 1
            );
        }

        Ok(InProcessVerifyVerdict {
            accepted_len: outcome.accepted_len,
            bonus_token: outcome.bonus_token,
            committed_delta: outcome.committed_delta,
            new_kv_len,
            rolled_back: needs_rollback,
            eog_hit: outcome.eog_hit,
            verify_latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            next_top_candidates: outcome.next_top_candidates,
        })
    }

    /// Zero-copy verification directly from a reusable 64-byte/page-aligned [`AlignedLogitsBuffer`]
    /// (zero logit copies, zero per-step heap allocations).
    #[allow(clippy::too_many_arguments, dead_code)]
    pub fn verify_from_aligned_logits(
        &mut self,
        aligned_logits: &AlignedLogitsBuffer,
        draft_tokens: &[u32],
        draft_dists: &[DraftTokenDist],
        history: &[u32],
        sampler_cfg: &EngineSamplerConfig,
        seed: u64,
    ) -> Result<InProcessVerifyVerdict, String> {
        let t0 = Instant::now();
        let batch_len = 1 + draft_tokens.len();
        if aligned_logits.rows() < batch_len {
            return Err(format!(
                "AlignedLogitsBuffer has {} rows, need at least {batch_len}",
                aligned_logits.rows()
            ));
        }
        let default_eog = [self.eos_token_id];
        let effective_eog: &[u32] = if sampler_cfg.eog_tokens.is_empty() {
            &default_eog
        } else {
            &sampler_cfg.eog_tokens
        };

        let outcome = if batch_len <= MAX_INLINE_LOGIT_ROWS {
            let mut inline_rows: [&[f32]; MAX_INLINE_LOGIT_ROWS] = [&[]; MAX_INLINE_LOGIT_ROWS];
            for (i, slot) in inline_rows.iter_mut().enumerate().take(batch_len) {
                *slot = aligned_logits.row(i);
            }
            verify_slices_zero_copy(
                &inline_rows[..batch_len],
                draft_tokens,
                draft_dists,
                history,
                sampler_cfg,
                effective_eog,
                seed,
                &mut self.verify_scratch,
            )
        } else {
            let rows: Vec<&[f32]> = (0..batch_len).map(|i| aligned_logits.row(i)).collect();
            verify_slices_zero_copy(
                &rows,
                draft_tokens,
                draft_dists,
                history,
                sampler_cfg,
                effective_eog,
                seed,
                &mut self.verify_scratch,
            )
        };
        self.zero_copy_handoffs += 1;

        let new_kv_len = if outcome.bonus_token.is_some() {
            1 + outcome.accepted_len
        } else {
            outcome.accepted_len
        };
        Ok(InProcessVerifyVerdict {
            accepted_len: outcome.accepted_len,
            bonus_token: outcome.bonus_token,
            committed_delta: outcome.committed_delta,
            new_kv_len,
            rolled_back: outcome.rolled_back,
            eog_hit: outcome.eog_hit,
            verify_latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            next_top_candidates: outcome.next_top_candidates,
        })
    }

    /// Rolls back Paged KV + CoW DeltaNet SSM state in `O(1)` to `keep_len`, strictly preserving
    /// `slot_history.len() == keep_len + 1` (or removed when `keep_len == 0`).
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
    use oflo_engine::verify_adapter::simd_argmax_f32;
    use oflo_engine::{
        arch::{ModelArchKind, ModelHyperParams},
        compile_execution_plan, HardwareBudgetSpec, LoadPhase, ReferenceCpuBackend, StartupProgress,
    };
    use serde_json::{json, Value};
    use std::net::{IpAddr, Ipv4Addr, SocketAddr};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    fn synthetic_v8_session() -> OfloNativeSession {
        synthetic_v8_session_with_vocab(64)
    }

    fn synthetic_v8_session_with_vocab(vocab_size: usize) -> OfloNativeSession {
        let hyper = ModelHyperParams {
            arch: ModelArchKind::Qwen4Exp,
            raw_arch_name: "qwen4exp".to_string(),
            model_name: "qwen4-test".to_string(),
            vocab_size,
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
        let vocab: Vec<String> = (0..vocab_size.min(128))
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
        let body_bytes = body
            .map(|v| serde_json::to_vec(v).unwrap())
            .unwrap_or_default();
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

    #[test]
    fn zero_copy_handoff_preserves_committed_len_invariant_and_ssm_rollback() {
        let mut session = synthetic_v8_session();
        let prompt = [0i32, 2, 3];

        // 1. Prefill via zero-copy callback handoff establishes committed.len() == kv_len + 1.
        let anchor = session
            .decode_batch_with_logits(0, 0, &prompt, false, |_sess, slices| {
                assert_eq!(slices.len(), 1);
                assert_eq!(slices[0].len(), 64);
                simd_argmax_f32(slices[0])
            })
            .expect("prefill callback");
        let mut init_hist = prompt.to_vec();
        init_hist.push(anchor as i32);
        session.set_slot_history(0, init_hist);
        assert_eq!(session.kv_len(0), 3);
        assert_eq!(session.slot_history_len(0), session.kv_len(0) + 1);

        // 2. Verify ZeroCopyLogitsBatch row pool recycling across repeated decode_batch_logits calls.
        {
            let batch = session
                .decode_batch_logits(1, 0, &[0, 2, 3], true)
                .expect("zero-copy batch decode");
            assert_eq!(batch.len(), 3);
            assert_eq!(batch.as_slice().len(), 3);
            assert_eq!(batch[0].len(), 64);
        }
        assert!(
            session.recycled_row_vecs() >= 1,
            "ZeroCopyLogitsBatch drop must recycle row descriptor Vec into AlignedLogitsPool"
        );

        // 3. Direct zero-copy speculative verification with rejection + O(1) CoW SSM rollback.
        let wrong_draft = if anchor == 5 { 6 } else { 5 };
        let cfg = EngineSamplerConfig::greedy();
        let v1 = session
            .verify_speculative_zero_copy(0, 3, anchor, &[wrong_draft, 7, 8], &[], &cfg, 42)
            .expect("verify_speculative_zero_copy");
        assert!(v1.rolled_back);
        assert_eq!(session.kv_len(0), v1.new_kv_len);
        assert_eq!(
            session.slot_history_len(0),
            session.kv_len(0) + 1,
            "committed_tokens.len() == backbone_kv_len + 1 invariant broken after verify"
        );

        // 4. Roll back to kv_len=3 and verify exact bit-identical continuation after CoW SSM restore!
        session.kv_rollback(0, 3).expect("rollback to 3");
        assert_eq!(session.kv_len(0), 3);
        assert_eq!(session.slot_history_len(0), 4);
        let v2 = session
            .verify_speculative_zero_copy(0, 3, anchor, &[wrong_draft, 7, 8], &[], &cfg, 42)
            .expect("replay after rollback");
        assert_eq!(v2.committed_delta, v1.committed_delta);
        assert_eq!(v2.new_kv_len, v1.new_kv_len);
        assert_eq!(session.slot_history_len(0), session.kv_len(0) + 1);
    }

    #[test]
    fn oflo_native_248k_vocab_zero_copy_verify_overhead_and_reuse() {
        const VOCAB: usize = 248_320;
        const K: usize = 4;

        let mut session = synthetic_v8_session_with_vocab(VOCAB);
        let mut slab = AlignedLogitsBuffer::new(K + 1, VOCAB);
        slab.ensure_capacity(K + 1, VOCAB).unwrap();
        assert!(slab.is_aligned_64());
        assert!(slab.is_page_aligned());

        let peaks = [2048u32, 8192, 32768, 98304, 200000];
        for r in 0..=K {
            let row = slab.row_mut(r);
            for (i, slot) in row.iter_mut().enumerate() {
                *slot = -6.0 + (((i.wrapping_mul(13) ^ r.wrapping_mul(29)) & 0xFF) as f32) * 0.02;
            }
            row[peaks[r] as usize] = 16.0;
            row[(peaks[r] as usize) + 1] = 14.8;
        }

        let greedy_cfg = EngineSamplerConfig::greedy();
        let stoch_minp_cfg = EngineSamplerConfig {
            temperature: 0.7,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.05,
            ..EngineSamplerConfig::default()
        };
        let drafts = [peaks[0], peaks[1], peaks[2], peaks[3]];
        let dists: Vec<DraftTokenDist> = drafts
            .iter()
            .map(|&t| DraftTokenDist::SparseTopM {
                entries: vec![(t, 0.85), (t + 1, 0.15)],
                tail_mass: 0.0,
            })
            .collect();

        // Warmup.
        for s in 0..4u64 {
            let _ = session
                .verify_from_aligned_logits(&slab, &drafts, &[], &[0, 2, 3], &greedy_cfg, s)
                .unwrap();
            let _ = session
                .verify_from_aligned_logits(&slab, &drafts, &dists, &[0, 2, 3], &stoch_minp_cfg, s)
                .unwrap();
        }
        let stats_before = session.scratch_stats();
        let iters = if cfg!(debug_assertions) { 10 } else { 100 };

        let t0 = Instant::now();
        for s in 0..iters {
            let v = session
                .verify_from_aligned_logits(&slab, &drafts, &[], &[0, 2, 3], &greedy_cfg, s)
                .unwrap();
            assert_eq!(v.accepted_len, K);
            assert_eq!(v.bonus_token, Some(peaks[K]));
        }
        let greedy_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let t1 = Instant::now();
        for s in 0..iters {
            let _ = session
                .verify_from_aligned_logits(&slab, &drafts, &dists, &[0, 2, 3], &stoch_minp_cfg, s)
                .unwrap();
        }
        let stoch_us = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let stats_after = session.scratch_stats();
        assert_eq!(
            stats_before.weights_alloc_count, stats_after.weights_alloc_count,
            "zero scratch reallocations across 248K verify loop"
        );
        assert_eq!(slab.alloc_count(), 1);
        println!(
            "[W4-S01 oflo_session 248320-vocab] greedy_k4={greedy_us:.1} us | stoch_minp_k4={stoch_us:.1} us | zero_copy_handoffs={}",
            session.zero_copy_handoffs()
        );

        #[cfg(not(debug_assertions))]
        {
            assert!(
                greedy_us < 150.0,
                "oflo_session 248K greedy verify {greedy_us:.1} us >= 150 us"
            );
            assert!(
                stoch_us < 150.0,
                "oflo_session 248K stoch verify {stoch_us:.1} us >= 150 us"
            );
        }
    }
}
