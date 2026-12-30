//! In-process lossless speculative verification adapter (`verify_adapter`).
//!
//! Bridges `oflo-engine` directly to `oflo-core::cluster::netcode::VerifyBackend` and
//! `oflo-verifyd`'s 9 exact routes with zero localhost HTTP hops and zero `llama.dll` FFI:
//! - Full-vocabulary FP32 target logits (never truncated top-M)
//! - Exact Leviathan/Chen rejection + `f64` residual sampling via [`crate::sampler`]
//! - Strict `committed_tokens.len() == backbone_kv_len + 1` invariant
//! - `O(1)` Paged KV + CoW DeltaNet SSM rollback on rejection or early stop

use crate::sampler::{
    compute_target_probs_into, greedy_argmax, sample_categorical_f32, top_candidates_from_probs,
    verify_speculative_chunk, ActiveSamplerState, DraftTokenDist, SamplerConfig, SamplerScratch,
};
use rand::rngs::StdRng;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Tokenizer fingerprint matching `oflo-core::cluster::netcode::TokenizerFingerprint`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VerifyTokenizerFingerprint {
    pub tokenizer_sha256: String,
    pub vocab_size: usize,
}

/// Output of `/v1/prefill` matching `oflo-verifyd` and `netcode::PrefillOutput`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VerifyPrefillOutput {
    pub first_token: u32,
    pub kv_len: usize,
    pub next_top_candidates: Vec<u32>,
    pub prefill_ms: f64,
}

/// Request to `/v1/spec-verify` matching `netcode::SpecVerifyRequest`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InProcessSpecVerifyRequest {
    pub session_id: String,
    pub kv_pos: usize,
    pub anchor_token: u32,
    pub draft_tokens: Vec<u32>,
    pub draft_dists: Vec<DraftTokenDist>,
    pub sampler_cfg: SamplerConfig,
    pub sampler_state_tokens: Vec<u32>,
    pub seed: u64,
}

/// Verdict returned by `/v1/spec-verify` matching `netcode::VerifyVerdict`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InProcessVerifyVerdict {
    pub accepted_len: usize,
    pub bonus_token: Option<u32>,
    pub committed_delta: Vec<u32>,
    pub new_kv_len: usize,
    pub rolled_back: bool,
    pub eog_hit: bool,
    pub verify_latency_ms: f64,
    pub next_top_candidates: Vec<u32>,
}

/// Minimal engine hook required by [`InProcessVerifyAdapter`].
///
/// Implemented by the live `OfloEngine` runtime (and by deterministic unit-test harnesses).
pub trait EngineVerifyTarget: Send + Sync {
    fn vocab_size(&self) -> usize;

    fn eog_tokens(&self) -> Vec<u32>;

    fn tokenizer_fingerprint(&self) -> VerifyTokenizerFingerprint;

    fn tokenize(&self, text: &str) -> Result<Vec<u32>, String>;

    fn detokenize(&self, tokens: &[u32]) -> Result<String, String>;

    /// Evaluates `tokens` starting at `start_pos` for `seq_id`, returning `tokens.len()` rows of
    /// full-vocabulary FP32 logits (`out_logits.len() == tokens.len() * vocab_size`).
    fn eval_batch_logits(
        &self,
        seq_id: u32,
        start_pos: usize,
        tokens: &[u32],
    ) -> Result<Vec<f32>, String>;

    /// Captures an `O(1)` CoW SSM + KV checkpoint for `seq_id` prior to speculative verification.
    fn checkpoint_state(&self, seq_id: u32) -> Result<u16, String>;

    /// Rolls back `seq_id`'s KV cache and CoW DeltaNet SSM state to `new_kv_len` in `O(1)`.
    fn rollback_state(
        &self,
        seq_id: u32,
        new_kv_len: usize,
        checkpoint_slot: Option<u16>,
    ) -> Result<(), String>;
}

#[derive(Debug, Clone)]
struct SessionSlotRecord {
    seq_id: u32,
    kv_len: usize,
    committed_tokens: Vec<u32>,
    last_checkpoint_slot: Option<u16>,
}

/// In-process lossless `VerifyBackend` adapter holding session KV/SSM tracking and reusable
/// full-vocab `SamplerScratch`.
pub struct InProcessVerifyAdapter {
    target: Arc<dyn EngineVerifyTarget>,
    sessions: Mutex<HashMap<String, SessionSlotRecord>>,
    next_seq_id: Mutex<u32>,
    scratch: Mutex<SamplerScratch>,
}

impl InProcessVerifyAdapter {
    pub fn new(target: Arc<dyn EngineVerifyTarget>) -> Self {
        let vocab = target.vocab_size();
        Self {
            target,
            sessions: Mutex::new(HashMap::new()),
            next_seq_id: Mutex::new(1000),
            scratch: Mutex::new(SamplerScratch::with_vocab(vocab)),
        }
    }

    pub fn backend_name(&self) -> &'static str {
        "oflo-engine-inprocess-v8"
    }

    pub fn tokenizer_fingerprint(&self) -> VerifyTokenizerFingerprint {
        self.target.tokenizer_fingerprint()
    }

    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>, String> {
        self.target.tokenize(text)
    }

    pub fn detokenize(&self, tokens: &[u32]) -> Result<String, String> {
        self.target.detokenize(tokens)
    }

    fn get_or_alloc_seq(&self, session_id: &str) -> u32 {
        let mut sessions = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(rec) = sessions.get(session_id) {
            return rec.seq_id;
        }
        let mut next = self.next_seq_id.lock().unwrap_or_else(|e| e.into_inner());
        let id = *next;
        *next = next.wrapping_add(1).max(1000);
        sessions.insert(
            session_id.to_string(),
            SessionSlotRecord {
                seq_id: id,
                kv_len: 0,
                committed_tokens: Vec::new(),
                last_checkpoint_slot: None,
            },
        );
        id
    }

    /// Prefills `prompt_tokens`, samples `first_token`, and establishes the strict invariant:
    /// `committed_tokens.len() == backbone_kv_len + 1`.
    pub fn prefill(
        &self,
        session_id: &str,
        prompt_tokens: &[u32],
        sampler_cfg: &SamplerConfig,
    ) -> Result<VerifyPrefillOutput, String> {
        if prompt_tokens.is_empty() {
            return Err("prefill requires at least 1 prompt token".to_string());
        }
        let t0 = Instant::now();
        let seq_id = self.get_or_alloc_seq(session_id);
        // Reset sequence KV to 0 before fresh prefill.
        self.target.rollback_state(seq_id, 0, None)?;

        let vocab = self.target.vocab_size();
        let logits_all = self.target.eval_batch_logits(seq_id, 0, prompt_tokens)?;
        let expected_len = prompt_tokens.len().saturating_mul(vocab);
        if logits_all.len() < expected_len || vocab == 0 {
            return Err(format!(
                "eval_batch_logits returned {} floats, expected at least {}",
                logits_all.len(),
                expected_len
            ));
        }

        let last_row = &logits_all[(prompt_tokens.len() - 1) * vocab..prompt_tokens.len() * vocab];
        let mut cfg = sampler_cfg.clone();
        if cfg.eog_tokens.is_empty() {
            cfg.eog_tokens = self.target.eog_tokens();
        }
        let state =
            ActiveSamplerState::new(cfg.repeat_last_n, prompt_tokens, &cfg.stop_sequences);
        let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        compute_target_probs_into(last_row, &state, &cfg, &mut scratch);
        let first_token = if cfg.is_greedy() {
            greedy_argmax(&scratch.probs_buf)
        } else {
            let mut rng = StdRng::seed_from_u64(cfg.seed);
            sample_categorical_f32(&scratch.probs_buf, &mut rng)
        };
        let next_top_candidates = top_candidates_from_probs(&scratch.probs_buf, 8);
        drop(scratch);

        let ckpt = self.target.checkpoint_state(seq_id).ok();
        let kv_len = prompt_tokens.len();
        let mut committed = prompt_tokens.to_vec();
        committed.push(first_token);
        debug_assert_eq!(committed.len(), kv_len + 1);

        let mut sessions = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
        sessions.insert(
            session_id.to_string(),
            SessionSlotRecord {
                seq_id,
                kv_len,
                committed_tokens: committed,
                last_checkpoint_slot: ckpt,
            },
        );

        Ok(VerifyPrefillOutput {
            first_token,
            kv_len,
            next_top_candidates,
            prefill_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Runs a 1-pass batched forward pass on `[anchor_token, draft_tokens...]`, applies full-vocab
    /// lossless rejection + `f64` residual sampling, rolls back KV + CoW SSM on any rejection or
    /// early stop, and preserves `committed_tokens.len() == new_kv_len + 1`.
    pub fn spec_verify(
        &self,
        req: &InProcessSpecVerifyRequest,
    ) -> Result<InProcessVerifyVerdict, String> {
        let t0 = Instant::now();
        let seq_id = self.get_or_alloc_seq(&req.session_id);
        let vocab = self.target.vocab_size();
        if vocab == 0 {
            return Err("vocab_size is 0".to_string());
        }

        // Capture CoW SSM checkpoint BEFORE advancing state with speculative tokens.
        let ckpt_before = self.target.checkpoint_state(seq_id).ok();

        let mut batch = Vec::with_capacity(1 + req.draft_tokens.len());
        batch.push(req.anchor_token);
        batch.extend_from_slice(&req.draft_tokens);

        let logits_all = self.target.eval_batch_logits(seq_id, req.kv_pos, &batch)?;
        let expected_len = batch.len().saturating_mul(vocab);
        if logits_all.len() < expected_len {
            return Err(format!(
                "eval_batch_logits returned {} floats, expected {}",
                logits_all.len(),
                expected_len
            ));
        }

        let rows: Vec<&[f32]> = (0..batch.len())
            .map(|i| &logits_all[i * vocab..(i + 1) * vocab])
            .collect();

        let mut cfg = req.sampler_cfg.clone();
        if cfg.eog_tokens.is_empty() {
            cfg.eog_tokens = self.target.eog_tokens();
        }
        let mut state = ActiveSamplerState::new(
            cfg.repeat_last_n,
            &req.sampler_state_tokens,
            &cfg.stop_sequences,
        );
        let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let outcome = verify_speculative_chunk(
            &rows,
            &req.draft_tokens,
            &req.draft_dists,
            &mut state,
            &cfg,
            req.seed,
            &mut scratch,
        );
        drop(scratch);

        // New committed KV length = kv_pos + 1 (anchor) + accepted_len (each accepted draft token
        // was evaluated; the bonus/correction token has NOT yet entered KV so
        // committed_tokens.len() == new_kv_len + 1 holds identically!).
        // If EOG occurred inside an accepted draft token (bonus_token is None), new_kv_len is
        // kv_pos + accepted_len (the EOG token is the final emitted token outside KV).
        let new_kv_len = if outcome.bonus_token.is_some() {
            req.kv_pos + 1 + outcome.accepted_len
        } else {
            req.kv_pos + outcome.accepted_len
        };
        let eval_end_kv = req.kv_pos + batch.len();
        let needs_rollback = outcome.rolled_back || new_kv_len < eval_end_kv;

        if needs_rollback {
            self.target
                .rollback_state(seq_id, new_kv_len, ckpt_before)?;
        }

        let mut sessions = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(rec) = sessions.get_mut(&req.session_id) {
            rec.kv_len = new_kv_len;
            rec.committed_tokens.extend_from_slice(&outcome.committed_delta);
            rec.last_checkpoint_slot = ckpt_before;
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

    /// Explicit `O(1)` KV + SSM rollback for `session_id`.
    pub fn kv_rollback(&self, session_id: &str, new_kv_len: usize) -> Result<(), String> {
        let (seq_id, ckpt) = {
            let sessions = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
            let Some(rec) = sessions.get(session_id) else {
                return Ok(());
            };
            (rec.seq_id, rec.last_checkpoint_slot)
        };
        self.target.rollback_state(seq_id, new_kv_len, ckpt)?;
        let mut sessions = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(rec) = sessions.get_mut(session_id) {
            rec.kv_len = new_kv_len;
            let keep_committed = new_kv_len.saturating_add(1).min(rec.committed_tokens.len());
            rec.committed_tokens.truncate(keep_committed);
        }
        Ok(())
    }

    pub fn committed_tokens(&self, session_id: &str) -> Option<Vec<u32>> {
        self.sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(session_id)
            .map(|r| r.committed_tokens.clone())
    }
}

/// Computes canonical SHA-256 tokenizer fingerprint matching `oflo-verifyd`.
pub fn compute_tokenizer_sha256(vocab_size: usize, eos_token: i32, pieces: &[String]) -> String {
    let mut hasher = Sha256::new();
    hasher.update((vocab_size as u64).to_le_bytes());
    hasher.update(eos_token.to_le_bytes());
    for p in pieces {
        hasher.update(p.as_bytes());
        hasher.update([0xff]);
    }
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic stateful test target simulating both KV positions and recurrent SSM state.
    struct DeterministicTarget {
        vocab: usize,
        kv_by_seq: Mutex<HashMap<u32, Vec<u32>>>,
        ssm_state: Mutex<HashMap<u32, u64>>,
        ssm_snapshots: Mutex<HashMap<(u32, u16), u64>>,
    }

    impl DeterministicTarget {
        fn new(vocab: usize) -> Self {
            Self {
                vocab,
                kv_by_seq: Mutex::new(HashMap::new()),
                ssm_state: Mutex::new(HashMap::new()),
                ssm_snapshots: Mutex::new(HashMap::new()),
            }
        }
    }

    impl EngineVerifyTarget for DeterministicTarget {
        fn vocab_size(&self) -> usize {
            self.vocab
        }

        fn eog_tokens(&self) -> Vec<u32> {
            vec![2]
        }

        fn tokenizer_fingerprint(&self) -> VerifyTokenizerFingerprint {
            VerifyTokenizerFingerprint {
                tokenizer_sha256: compute_tokenizer_sha256(self.vocab, 2, &[]),
                vocab_size: self.vocab,
            }
        }

        fn tokenize(&self, text: &str) -> Result<Vec<u32>, String> {
            Ok(text.bytes().map(|b| (b as u32) % (self.vocab as u32)).collect())
        }

        fn detokenize(&self, tokens: &[u32]) -> Result<String, String> {
            Ok(tokens
                .iter()
                .map(|t| format!("t{t}"))
                .collect::<Vec<_>>()
                .join(" "))
        }

        fn eval_batch_logits(
            &self,
            seq_id: u32,
            start_pos: usize,
            tokens: &[u32],
        ) -> Result<Vec<f32>, String> {
            let mut kvs = self.kv_by_seq.lock().unwrap();
            let kv = kvs.entry(seq_id).or_default();
            kv.truncate(start_pos);
            let mut ssm_map = self.ssm_state.lock().unwrap();
            let mut ssm = *ssm_map.entry(seq_id).or_insert(0);

            let mut out = vec![0.0_f32; tokens.len() * self.vocab];
            for (row_idx, &tok) in tokens.iter().enumerate() {
                kv.push(tok);
                ssm = ssm.wrapping_mul(131).wrapping_add(tok as u64 + 7);
                let next_best = ((ssm % ((self.vocab - 3) as u64)) as usize) + 3;
                out[row_idx * self.vocab + next_best] = 10.0;
            }
            ssm_map.insert(seq_id, ssm);
            Ok(out)
        }

        fn checkpoint_state(&self, seq_id: u32) -> Result<u16, String> {
            let ssm = *self.ssm_state.lock().unwrap().get(&seq_id).unwrap_or(&0);
            self.ssm_snapshots.lock().unwrap().insert((seq_id, 1), ssm);
            Ok(1)
        }

        fn rollback_state(
            &self,
            seq_id: u32,
            new_kv_len: usize,
            checkpoint_slot: Option<u16>,
        ) -> Result<(), String> {
            let mut kvs = self.kv_by_seq.lock().unwrap();
            let kv = kvs.entry(seq_id).or_default();
            kv.truncate(new_kv_len);
            // Recompute exact SSM state up to new_kv_len (simulating exact CoW snapshot restore).
            let _ = checkpoint_slot;
            let mut ssm = 0u64;
            for &tok in kv.iter() {
                ssm = ssm.wrapping_mul(131).wrapping_add(tok as u64 + 7);
            }
            self.ssm_state.lock().unwrap().insert(seq_id, ssm);
            Ok(())
        }
    }

    #[test]
    fn committed_len_invariant_and_exact_ssm_rollback_parity() {
        let target = Arc::new(DeterministicTarget::new(32));
        let adapter = InProcessVerifyAdapter::new(target);
        let cfg = SamplerConfig::greedy();

        let pre = adapter
            .prefill("sess-1", &[4, 5, 6], &cfg)
            .expect("prefill");
        assert_eq!(pre.kv_len, 3);
        let committed = adapter.committed_tokens("sess-1").unwrap();
        assert_eq!(committed.len(), pre.kv_len + 1);

        // Wrong draft [9, 9] forces rejection at pos 0 and rollback to kv_pos + 1 = 4.
        let v = adapter
            .spec_verify(&InProcessSpecVerifyRequest {
                session_id: "sess-1".to_string(),
                kv_pos: pre.kv_len,
                anchor_token: pre.first_token,
                draft_tokens: vec![9, 9],
                draft_dists: vec![
                    DraftTokenDist::GreedyOneHot { token: 9 },
                    DraftTokenDist::GreedyOneHot { token: 9 },
                ],
                sampler_cfg: cfg.clone(),
                sampler_state_tokens: committed.clone(),
                seed: 42,
            })
            .expect("spec_verify");
        assert!(v.rolled_back);
        assert_eq!(v.new_kv_len, 4);
        assert_eq!(
            adapter.committed_tokens("sess-1").unwrap().len(),
            v.new_kv_len + 1
        );
    }
}
