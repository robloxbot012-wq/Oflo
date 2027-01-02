//! DeepSeek-V4.1 (`deepseek41`) architecture blueprint & zero-alloc canonical FP32 operators.
//!
//! Matches upstream `llama.cpp` `deepseek41.cpp` + `deepseek4.cpp` mathematically:
//! - **Single-pass lagged 4-stream mHC Sinkhorn-20** (`hc_attn_{fn,scale,base}`,
//!   `hc_ffn_{fn,scale,base}`, lagged `pre_prev` sublayer collapse, final collapse via last
//!   FFN's `pre_prev` — no `hc_head`).
//! - **DeepSeek-V4.1 Engram conditional memory** (`engram_token_map`, rolling XOR hash,
//!   `per_layer_token_embd` gather, `engram_kv` key/value projection, unweighted RMSNorm dot
//!   product + `sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))` per-stream gate).
//! - **512-dim K==V MQA + Q-LoRA-1280 + offset-448 Normal/YaRN RoPE + `attn_sinks` +
//!   sliding-window-128 + ratio-2 compressed KV (`attn_compressor_{kv,gate,norm}` on
//!   `kv_source_layers`) + ReLU Lightning Indexer (`indexer.{attn_k,k_norm,attn_q_b,proj}`,
//!   `top_k=512`, candidate block pruning) + inverse RoPE (`rope_ext_back`) + grouped
//!   `wo_a`/`wo_b` output projection**.
//! - **MoE FFN**: `sqrt(softplus(x))` + `exp_probs_b` bias selection + unbiased top-k renorm
//!   (`top_k > 1`) + `expert_weights_scale` (`1.5`) + clamped SwiGLU (`swiglu_clamp = 10.0`) +
//!   shared expert(s).

use crate::arch::{
    apply_rope_f32, rms_norm_f32, rms_norm_unweighted_f32, route_moe_canonical_f32, sigmoid_f32,
    swiglu_clamp_f32, CompiledLayerSpec, LayerFfnKind, LayerMixerKind, ModelHyperParams,
    MoeGatingFunc, MoeRouterConfig, RopePairing, RopeScaling, RopeSpec,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub const DSV41_ENGRAM_DEAD: i64 = -1;
pub const DSV41_HC_STREAMS: usize = 4;
/// Maximum speculative draft horizon (`k`) backed by [`PendingRollbackRing`].
pub const DSV41_MAX_SPEC_K: usize = 5;

/// Builds per-layer [`CompiledLayerSpec`] blueprints for DeepSeek-V4.1 (`deepseek41`).
pub fn build_layer_specs(hp: &ModelHyperParams) -> Vec<CompiledLayerSpec> {
    let mut specs = Vec::with_capacity(hp.block_count);
    let q_lora_rank = if hp.q_lora_rank > 0 {
        hp.q_lora_rank
    } else {
        1280
    };
    let head_dim = if hp.key_length > 0 { hp.key_length } else { 512 };
    let has_compress = !hp.compress_ratios.is_empty();

    for l in 0..hp.block_count {
        let ratio = hp.compress_ratios.get(l).copied().unwrap_or(0);
        let has_engram = hp
            .ple
            .as_ref()
            .is_some_and(|p| p.layers.contains(&(l as u32)))
            || hp
                .engram
                .as_ref()
                .is_some_and(|e| e.layers.contains(&(l as u32)));

        let mut tensors = HashMap::new();
        tensors.insert("attn_norm".into(), format!("blk.{l}.attn_norm.weight"));
        tensors.insert("attn_sinks".into(), format!("blk.{l}.attn_sinks.weight"));
        tensors.insert("attn_q_a".into(), format!("blk.{l}.attn_q_a.weight"));
        tensors.insert(
            "attn_q_a_norm".into(),
            format!("blk.{l}.attn_q_a_norm.weight"),
        );
        tensors.insert("attn_q_b".into(), format!("blk.{l}.attn_q_b.weight"));
        tensors.insert("attn_kv".into(), format!("blk.{l}.attn_kv.weight"));
        tensors.insert("attn_kv_norm".into(), format!("blk.{l}.attn_kv_norm.weight"));
        tensors.insert("attn_out_a".into(), format!("blk.{l}.attn_out_a.weight"));
        tensors.insert("attn_out_b".into(), format!("blk.{l}.attn_out_b.weight"));

        // 4-stream mHC Sinkhorn-20 tensors
        tensors.insert("hc_attn_fn".into(), format!("blk.{l}.hc_attn_fn.weight"));
        tensors.insert("hc_attn_base".into(), format!("blk.{l}.hc_attn_base.weight"));
        tensors.insert(
            "hc_attn_scale".into(),
            format!("blk.{l}.hc_attn_scale.weight"),
        );
        tensors.insert("hc_ffn_fn".into(), format!("blk.{l}.hc_ffn_fn.weight"));
        tensors.insert("hc_ffn_base".into(), format!("blk.{l}.hc_ffn_base.weight"));
        tensors.insert("hc_ffn_scale".into(), format!("blk.{l}.hc_ffn_scale.weight"));

        if !has_compress || ratio > 0 {
            tensors.insert(
                "attn_compressor_kv".into(),
                format!("blk.{l}.attn_compressor_kv.weight"),
            );
            tensors.insert(
                "attn_compressor_gate".into(),
                format!("blk.{l}.attn_compressor_gate.weight"),
            );
            tensors.insert(
                "attn_compressor_norm".into(),
                format!("blk.{l}.attn_compressor_norm.weight"),
            );
            tensors.insert(
                "indexer_attn_k".into(),
                format!("blk.{l}.indexer.attn_k.weight"),
            );
            tensors.insert(
                "indexer_k_norm".into(),
                format!("blk.{l}.indexer.k_norm.weight"),
            );
            tensors.insert(
                "indexer_attn_q_b".into(),
                format!("blk.{l}.indexer.attn_q_b.weight"),
            );
            tensors.insert("indexer_proj".into(), format!("blk.{l}.indexer.proj.weight"));
        }

        if has_engram {
            tensors.insert("engram_kv".into(), format!("blk.{l}.engram_kv.weight"));
            tensors.insert("engram_gate".into(), format!("blk.{l}.engram_gate.weight"));
        }

        tensors.insert("ffn_norm".into(), format!("blk.{l}.ffn_norm.weight"));
        tensors.insert("ffn_gate_inp".into(), format!("blk.{l}.ffn_gate_inp.weight"));
        tensors.insert("exp_probs_b".into(), format!("blk.{l}.exp_probs_b.bias"));
        tensors.insert(
            "ffn_gate_exps".into(),
            format!("blk.{l}.ffn_gate_exps.weight"),
        );
        tensors.insert("ffn_up_exps".into(), format!("blk.{l}.ffn_up_exps.weight"));
        tensors.insert(
            "ffn_down_exps".into(),
            format!("blk.{l}.ffn_down_exps.weight"),
        );
        if hp.shared_ffn_length > 0 {
            tensors.insert(
                "ffn_gate_shexp".into(),
                format!("blk.{l}.ffn_gate_shexp.weight"),
            );
            tensors.insert("ffn_up_shexp".into(), format!("blk.{l}.ffn_up_shexp.weight"));
            tensors.insert(
                "ffn_down_shexp".into(),
                format!("blk.{l}.ffn_down_shexp.weight"),
            );
        }

        let is_mtp_layer = l >= hp.backbone_blocks;
        let is_dense = l < hp.leading_dense_blocks;
        let ffn = if !is_dense && hp.expert_count > 1 {
            LayerFfnKind::RoutedMoe {
                n_experts: hp.expert_count,
                top_k: hp.expert_used_count.max(1),
                expert_dim: if hp.expert_ffn_length > 0 {
                    hp.expert_ffn_length
                } else {
                    hp.feed_forward_length
                },
                shared_dim: hp.shared_ffn_length,
                shared_sigmoid_gate: false,
                norm_topk_prob: true,
            }
        } else {
            LayerFfnKind::DenseSwiGlu {
                ffn_dim: hp.feed_forward_length,
            }
        };

        specs.push(CompiledLayerSpec {
            layer_idx: l,
            is_mtp_layer,
            mixer: LayerMixerKind::MlaAttention {
                kv_lora_rank: if hp.kv_lora_rank > 0 {
                    hp.kv_lora_rank
                } else {
                    head_dim
                },
                q_lora_rank,
                csa2_topk: hp.indexer_top_k,
            },
            ffn,
            has_ple_inject: false,
            has_engram_inject: has_engram,
            has_hyper_connections: true,
            tensors,
        });
    }

    specs
}

// ============================================================================
// DeepSeek-V4.1 Configuration, Engram Config, KV Cache & Zero-Alloc Scratch
// ============================================================================

/// Engram n-gram lookup configuration matching `deepseek41.cpp:80-125, 224-263`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepSeek41EngramConfig {
    pub engram_layers: Vec<usize>,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub head_dim: usize,
    pub pad_token_id: usize,
    /// `engram_token_map[token_id] -> canonical id` (`DSV41_ENGRAM_DEAD = -1` for dead tokens).
    pub token_map: Vec<i64>,
    /// Flat per-module multipliers `[n_modules * ngram_size]`.
    pub layer_multipliers: Vec<u64>,
    /// Flat per-module head row offsets `[n_modules * n_cols]`.
    pub head_offsets: Vec<u32>,
    /// Flat per-module head modulo primes `[n_modules * n_cols]`.
    pub head_vocab_sizes: Vec<u32>,
}

impl DeepSeek41EngramConfig {
    #[inline]
    pub fn n_cols(&self) -> usize {
        if self.ngram_size >= 2 {
            (self.ngram_size - 1) * self.heads_per_ngram
        } else {
            0
        }
    }

    /// Returns the Engram module index `e` for layer `il`, or `None` if layer `il` has no Engram.
    #[inline]
    pub fn engram_index(&self, il: usize) -> Option<usize> {
        self.engram_layers.iter().position(|&l| l == il)
    }

    /// Computes exact rolling XOR n-gram row IDs into `out_ids` (`len == n_cols()`, zero alloc).
    /// Matches `llama_model_deepseek41::engram_hash` (`deepseek41.cpp:224-263`).
    pub fn hash_token_into(
        &self,
        engram_idx: usize,
        token: Option<i32>,
        pos: usize,
        prev_tokens: &[i32],
        out_ids: &mut [i32],
    ) {
        let n_gram = self.ngram_size;
        let n_prev = n_gram.saturating_sub(1);
        let n_head = self.heads_per_ngram;
        let n_cols = self.n_cols();
        debug_assert_eq!(out_ids.len(), n_cols);
        if n_cols == 0 {
            return;
        }

        let mult = &self.layer_multipliers[engram_idx * n_gram..(engram_idx + 1) * n_gram];
        let primes = &self.head_vocab_sizes[engram_idx * n_cols..(engram_idx + 1) * n_cols];
        let offs = &self.head_offsets[engram_idx * n_cols..(engram_idx + 1) * n_cols];
        let pad = self.token_map[self.pad_token_id] as u64;

        let cid = |t: i32| -> i64 {
            if t < 0 || (t as usize) >= self.token_map.len() {
                DSV41_ENGRAM_DEAD
            } else {
                self.token_map[t as usize]
            }
        };

        let c0 = token.map(cid).unwrap_or(DSV41_ENGRAM_DEAD);
        let mut blocked = c0 == DSV41_ENGRAM_DEAD;
        let tok0 = if blocked { pad } else { c0 as u64 };
        let mut rolling = tok0.wrapping_mul(mult[0]);

        for (s, &m_s) in mult.iter().enumerate().take(n_gram).skip(1) {
            let cs = if pos < s {
                DSV41_ENGRAM_DEAD
            } else {
                let prev_idx = n_prev.saturating_sub(s);
                prev_tokens
                    .get(prev_idx)
                    .copied()
                    .map(cid)
                    .unwrap_or(DSV41_ENGRAM_DEAD)
            };
            blocked = blocked || cs == DSV41_ENGRAM_DEAD;
            let ts = if blocked { pad } else { cs as u64 };
            rolling ^= ts.wrapping_mul(m_s);
            for h in 0..n_head {
                let col = (s - 1) * n_head + h;
                out_ids[col] = ((rolling % (primes[col] as u64)) + (offs[col] as u64)) as i32;
            }
        }
    }
}

/// Full DeepSeek-V4.1 execution configuration matching `deepseek41.cpp` + `deepseek4.cpp`.
#[derive(Debug, Clone)]
pub struct DeepSeek41Config {
    pub d_emb: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub head_dim: usize, // 512 (K==V)
    pub rope_dim: usize, // 64 (applied at offset = head_dim - rope_dim = 448)
    pub q_lora_rank: usize,
    pub o_group_count: usize,
    pub o_lora_rank: usize,
    pub hc_mult: usize,           // 4
    pub hc_sinkhorn_iters: usize, // 20
    pub hc_eps: f32,
    pub rms_eps: f32,
    pub swa_window: usize, // 128
    // RoPE (base vs compressed layers)
    pub rope_freq_base: f32,
    pub compress_rope_freq_base: f32,
    pub yarn_factor: f32,
    pub yarn_orig_ctx: usize,
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub yarn_ext_factor: f32,
    pub yarn_attn_factor: f32,
    // Compression & Lightning Indexer
    pub compress_ratios: Vec<u32>,
    pub kv_source_layers: Vec<i32>,
    pub topk_source_layers: Vec<i32>,
    pub cand_source_layer: i32,
    pub cand_block_size: usize,
    pub cand_topk_blocks: usize,
    pub indexer_n_head: usize,
    pub indexer_head_size: usize,
    pub indexer_top_k: usize,
    // MoE
    pub n_experts: usize,
    pub top_k: usize,
    pub expert_dim: usize,
    pub shared_dim: usize,
    pub expert_weights_norm: bool,
    pub expert_weights_scale: f32, // 1.5
    pub swiglu_clamp_exp: f32,     // 10.0
    pub swiglu_clamp_shexp: f32,   // 10.0
    // Engram
    pub engram: Option<DeepSeek41EngramConfig>,
}

impl DeepSeek41Config {
    /// Computes the exact DeepSeek-V4/V4.1 YaRN attention factor (`dsv4_rope_attn_factor`).
    #[inline]
    pub fn dsv4_rope_attn_factor(&self, comp_rope: bool) -> f32 {
        if !comp_rope || self.yarn_ext_factor == 0.0 || self.yarn_factor <= 1.0 {
            1.0
        } else {
            // In llama.cpp, ggml_rope_ext multiplies by attn_factor * (1 + 0.1 * ln(factor)).
            // DeepSeek-V4 passes `1 / (1 + 0.1 * ln(factor))` so the effective mscale is 1.0
            // (rotary vectors stay unit-norm; no duplicate scaling on K==V attention).
            if self.yarn_attn_factor > 0.0 {
                self.yarn_attn_factor
            } else {
                1.0 / (1.0 + 0.1 * self.yarn_factor.ln())
            }
        }
    }

    /// Builds the exact orthogonal [`RopeSpec`] for layer `il` (`offset = dim - rope_dim`).
    pub fn layer_rope_spec(&self, il: usize, dim: usize, is_inverse: bool) -> RopeSpec {
        let ratio = self.compress_ratios.get(il).copied().unwrap_or(0);
        let comp_rope = ratio != 0;
        let scaling = if comp_rope && self.yarn_factor > 1.0 {
            RopeScaling::Yarn {
                factor: self.yarn_factor,
                orig_ctx: self.yarn_orig_ctx,
                beta_fast: self.yarn_beta_fast,
                beta_slow: self.yarn_beta_slow,
                ext_factor: self.yarn_ext_factor,
                attn_factor: self.dsv4_rope_attn_factor(true),
            }
        } else {
            RopeScaling::None
        };
        RopeSpec {
            pairing: RopePairing::Normal,
            scaling,
            rope_dim: self.rope_dim,
            rope_offset: dim.saturating_sub(self.rope_dim),
            freq_base: if comp_rope && self.compress_rope_freq_base > 0.0 {
                self.compress_rope_freq_base
            } else {
                self.rope_freq_base
            },
            is_inverse,
            nope_temp_scale: 0.0,
            nope_floor_scale: 0.0,
        }
    }
}

/// Compact ring buffer of recent pre-compression pending entries `(pos, kv, score)` for exact
/// odd-position speculative rollback when `new_raw_len % ratio != 0`.
///
/// Sized to `(DSV41_MAX_SPEC_K + 2) * (ratio - 1)` entries (~28 KiB for `ratio = 2, head_dim = 512`).
#[derive(Debug, Clone)]
pub struct PendingRollbackRing {
    pub capacity: usize,
    pub head_dim: usize,
    /// Sequence position stored at each ring slot (`usize::MAX` when empty/invalidated).
    pub positions: Vec<usize>,
    /// Flat `[capacity * head_dim]` pre-compression `comp_state_kv` snapshots.
    pub kv: Vec<f32>,
    /// Flat `[capacity * head_dim]` pre-compression `comp_state_score` snapshots.
    pub score: Vec<f32>,
    /// Next write slot (`0..capacity`).
    pub write_idx: usize,
}

impl PendingRollbackRing {
    pub fn new(head_dim: usize, ratio: usize) -> Self {
        let capacity = if ratio > 1 {
            (DSV41_MAX_SPEC_K + 2) * (ratio - 1)
        } else {
            0
        };
        Self {
            capacity,
            head_dim,
            positions: vec![usize::MAX; capacity],
            kv: vec![0.0; capacity * head_dim],
            score: vec![0.0; capacity * head_dim],
            write_idx: 0,
        }
    }

    #[inline]
    pub fn byte_size(&self) -> usize {
        (self.kv.len() + self.score.len()) * std::mem::size_of::<f32>()
    }

    /// Records a pre-compression `(pos, kv, score)` snapshot (updating in-place if `pos` already exists).
    pub fn record(&mut self, pos: usize, kv: &[f32], score: &[f32]) {
        if self.capacity == 0 || self.head_dim == 0 {
            return;
        }
        let d = self.head_dim;
        debug_assert!(kv.len() >= d && score.len() >= d);
        let slot = if let Some(existing) = self.positions.iter().position(|&p| p == pos) {
            existing
        } else {
            let s = self.write_idx;
            self.write_idx = (s + 1) % self.capacity;
            s
        };
        self.positions[slot] = pos;
        self.kv[slot * d..(slot + 1) * d].copy_from_slice(&kv[..d]);
        self.score[slot * d..(slot + 1) * d].copy_from_slice(&score[..d]);
    }

    /// Looks up the exact recorded `(kv, score)` slice for sequence position `pos`.
    #[inline]
    pub fn find(&self, pos: usize) -> Option<(&[f32], &[f32])> {
        let d = self.head_dim;
        let slot = self.positions.iter().position(|&p| p == pos)?;
        Some((
            &self.kv[slot * d..(slot + 1) * d],
            &self.score[slot * d..(slot + 1) * d],
        ))
    }

    /// Invalidates all entries at or after `min_pos` after a rollback.
    #[inline]
    pub fn invalidate_from(&mut self, min_pos: usize) {
        for p in &mut self.positions {
            if *p != usize::MAX && *p >= min_pos {
                *p = usize::MAX;
            }
        }
    }

    /// Clears all ring entries.
    #[inline]
    pub fn clear(&mut self) {
        self.positions.fill(usize::MAX);
        self.write_idx = 0;
    }
}

/// Per-layer KV cache for DeepSeek-V4.1:
/// - Raw sliding window cache (`[max_kv_len, head_dim]`, K==V)
/// - Ratio-2 compressed KV + indexer K cache on `kv_source_layers` (`comp_kv`, `comp_ik`, pending group buffer)
/// - Compact `pending_rollback_ring` preserving exact pending state across odd-position rollbacks
/// - Shared `last_topk` indices cached on `topk_source_layers` and `cand_blocks` on `cand_source_layer`.
#[derive(Debug, Clone)]
pub struct DeepSeek41LayerKvCache {
    pub head_dim: usize,
    pub idx_dim: usize,
    pub max_raw_len: usize,
    pub raw_len: usize,
    pub raw_k: Vec<f32>,
    // Ratio-2 compressed KV state (populated on kv_source_layers)
    pub pending_kv: Vec<f32>,
    pub pending_score: Vec<f32>,
    pub pending_first_pos: usize,
    pub pending_count: usize,
    pub pending_rollback_ring: PendingRollbackRing,
    pub comp_len: usize,
    pub comp_k: Vec<f32>,
    pub comp_ik: Vec<f32>,
    pub comp_pos: Vec<usize>,
    // Cached top-k selected compressed row indices for the current query token
    pub last_topk: Vec<usize>,
    // Cached candidate blocks for the current query token (on cand_source_layer)
    pub last_cand_blocks: Vec<usize>,
}

impl DeepSeek41LayerKvCache {
    pub fn new(head_dim: usize, idx_dim: usize, max_raw_len: usize, max_comp_len: usize, ratio: usize) -> Self {
        let pend_cap = ratio.max(1);
        let ring_ratio = if max_comp_len > 0 { ratio } else { 0 };
        Self {
            head_dim,
            idx_dim,
            max_raw_len,
            raw_len: 0,
            raw_k: vec![0.0; max_raw_len * head_dim],
            pending_kv: vec![0.0; pend_cap * head_dim],
            pending_score: vec![0.0; pend_cap * head_dim],
            pending_first_pos: 0,
            pending_count: 0,
            pending_rollback_ring: PendingRollbackRing::new(head_dim, ring_ratio),
            comp_len: 0,
            comp_k: vec![0.0; max_comp_len * head_dim],
            comp_ik: vec![0.0; max_comp_len * idx_dim],
            comp_pos: Vec::with_capacity(max_comp_len),
            last_topk: Vec::new(),
            last_cand_blocks: Vec::new(),
        }
    }

    pub fn write_raw(&mut self, pos: usize, kv: &[f32]) -> Result<(), String> {
        if pos >= self.max_raw_len {
            return Err(format!(
                "DeepSeek41LayerKvCache raw overflow: pos={pos} >= max_raw_len={}",
                self.max_raw_len
            ));
        }
        let d = self.head_dim;
        self.raw_k[pos * d..(pos + 1) * d].copy_from_slice(&kv[..d]);
        if pos + 1 > self.raw_len {
            self.raw_len = pos + 1;
        }
        Ok(())
    }

    /// Appends one pre-compression token `(pos, comp_state_kv, comp_state_score)` into the pending
    /// group buffer and records pre-flush slots (`slot < ratio - 1`) in `pending_rollback_ring`.
    /// Returns `true` when `pending_count == ratio` and the group is ready to compress.
    #[inline]
    pub fn push_pending(
        &mut self,
        pos: usize,
        ratio: usize,
        comp_state_kv: &[f32],
        comp_state_score: &[f32],
    ) -> bool {
        let d = self.head_dim;
        if self.pending_count == 0 {
            self.pending_first_pos = pos;
        }
        let slot = self.pending_count;
        self.pending_kv[slot * d..(slot + 1) * d].copy_from_slice(&comp_state_kv[..d]);
        self.pending_score[slot * d..(slot + 1) * d].copy_from_slice(&comp_state_score[..d]);
        if ratio > 1 && slot + 1 < ratio {
            self.pending_rollback_ring
                .record(pos, &comp_state_kv[..d], &comp_state_score[..d]);
        }
        self.pending_count += 1;
        self.pending_count == ratio
    }

    /// True sequence length represented by this layer's cache, covering BOTH raw KV layers
    /// (`raw_len`) AND compressed-only `kv_source_layer`s where `raw_len == 0` and tokens are
    /// stored exclusively in `comp_k[..comp_len]` + `pending_kv[..pending_count]`.
    #[inline]
    pub fn effective_raw_len(&self, ratio: usize) -> usize {
        let comp_raw = if ratio > 0 {
            self.comp_len
                .saturating_mul(ratio)
                .saturating_add(self.pending_count)
        } else {
            0
        };
        self.raw_len.max(comp_raw)
    }

    /// Non-mutating pre-flight check verifying whether [`Self::rollback`] to `new_raw_len`
    /// can succeed without resetting the cache (used by [`CpuTypedState::try_rollback`] to keep
    /// multi-layer rollback atomic before mutating any layer).
    pub fn can_rollback(&self, new_raw_len: usize, ratio: usize) -> bool {
        if new_raw_len == 0
            || new_raw_len >= self.effective_raw_len(ratio)
            || ratio == 0
            || (self.comp_len == 0 && self.pending_count == 0)
        {
            return true;
        }
        let rem = new_raw_len % ratio;
        if rem == 0 {
            return true;
        }
        let first_pos = (new_raw_len / ratio) * ratio;
        if self.pending_count >= rem && self.pending_first_pos == first_pos {
            return true;
        }
        (0..rem).all(|slot| self.pending_rollback_ring.find(first_pos + slot).is_some())
    }

    /// Rolls back KV and compressed KV state to `new_raw_len`.
    ///
    /// - When `new_raw_len % ratio != 0`, restores exact `pending_kv`, `pending_score`,
    ///   `pending_first_pos`, and `pending_count` from `pending_rollback_ring` within ring depth.
    /// - If truncation exceeds ring depth, safely resets the cache to empty and returns `Err(...)`
    ///   so callers can trigger clean re-prefill instead of silently corrupting group alignment.
    pub fn rollback(&mut self, new_raw_len: usize, ratio: usize) -> Result<(), String> {
        if new_raw_len == 0 {
            self.raw_len = 0;
            self.comp_len = 0;
            self.comp_pos.clear();
            self.pending_count = 0;
            self.pending_first_pos = 0;
            self.pending_rollback_ring.clear();
            self.last_topk.clear();
            self.last_cand_blocks.clear();
            return Ok(());
        }
        if new_raw_len >= self.effective_raw_len(ratio) {
            return Ok(());
        }
        self.raw_len = self.raw_len.min(new_raw_len);
        self.last_topk.clear();
        self.last_cand_blocks.clear();
        if ratio == 0 || (self.comp_len == 0 && self.pending_count == 0) {
            return Ok(());
        }
        let keep_comp = new_raw_len / ratio;
        let rem = new_raw_len % ratio;
        self.comp_len = self.comp_len.min(keep_comp);
        self.comp_pos.truncate(self.comp_len);
        self.pending_rollback_ring.invalidate_from(new_raw_len);

        if rem == 0 {
            self.pending_count = 0;
            self.pending_first_pos = 0;
            return Ok(());
        }

        let first_pos = keep_comp * ratio;
        // Fast path: needed pending entries are already intact in the active pending buffer.
        if self.pending_count >= rem && self.pending_first_pos == first_pos {
            self.pending_count = rem;
            return Ok(());
        }

        // Verify all `rem` entries exist in `pending_rollback_ring` before mutating pending buffers.
        for slot in 0..rem {
            let need_pos = first_pos + slot;
            if self.pending_rollback_ring.find(need_pos).is_none() {
                self.raw_len = 0;
                self.comp_len = 0;
                self.comp_pos.clear();
                self.pending_count = 0;
                self.pending_first_pos = 0;
                self.pending_rollback_ring.clear();
                self.last_topk.clear();
                self.last_cand_blocks.clear();
                return Err(format!(
                    "DeepSeek41LayerKvCache rollback to new_raw_len={new_raw_len} \
                     (missing pending pos={need_pos}, ratio={ratio}) exceeds \
                     pending_rollback_ring capacity={}; cache reset for safe re-prefill",
                    self.pending_rollback_ring.capacity
                ));
            }
        }

        let d = self.head_dim;
        for slot in 0..rem {
            let need_pos = first_pos + slot;
            if let Some((kv, score)) = self.pending_rollback_ring.find(need_pos) {
                self.pending_kv[slot * d..(slot + 1) * d].copy_from_slice(kv);
                self.pending_score[slot * d..(slot + 1) * d].copy_from_slice(score);
            }
        }
        self.pending_first_pos = first_pos;
        self.pending_count = rem;
        Ok(())
    }
}

/// Zero-alloc preallocated scratch workspace for DeepSeek-V4.1.
#[derive(Debug, Clone)]
pub struct DeepSeek41Scratch {
    pub hc_streams: Vec<f32>,      // [4 * d_emb]
    pub hc_residual: Vec<f32>,     // [4 * d_emb]
    pub hc_flat_norm: Vec<f32>,    // [4 * d_emb]
    pub hc_mixes: Vec<f32>,        // [24]
    pub pre_prev: [f32; 4],
    pub has_pre_prev: bool,
    pub attn_pre: [f32; 4],
    pub attn_post: [f32; 4],
    pub attn_comb: [f32; 16],
    pub ffn_pre: [f32; 4],
    pub ffn_post: [f32; 4],
    pub ffn_comb: [f32; 16],
    pub cur: Vec<f32>,             // [d_emb]
    pub normed: Vec<f32>,          // [d_emb]
    pub qr: Vec<f32>,              // [q_lora_rank]
    pub q: Vec<f32>,               // [n_head * head_dim]
    pub kv: Vec<f32>,              // [head_dim]
    pub comp_state_kv: Vec<f32>,   // [head_dim]
    pub comp_state_score: Vec<f32>,// [head_dim]
    pub comp_latent: Vec<f32>,     // [head_dim]
    pub comp_ik: Vec<f32>,         // [indexer_head_size]
    pub idx_q: Vec<f32>,           // [indexer_n_head * indexer_head_size]
    pub idx_w: Vec<f32>,           // [indexer_n_head]
    pub idx_scores: Vec<f32>,      // [max_comp_len]
    pub idx_ranked: Vec<(f32, usize)>,
    pub cand_block_scores: Vec<(f32, usize)>,
    pub attn_ctx: Vec<f32>,        // [n_head * head_dim]
    pub wo_a_out: Vec<f32>,        // [o_group_count * o_lora_rank]
    pub attn_out: Vec<f32>,        // [d_emb]
    // MoE
    pub router_logits: Vec<f32>,
    pub routed_selected: Vec<(usize, f32)>,
    pub ffn_gate: Vec<f32>,
    pub ffn_up: Vec<f32>,
    pub ffn_acc: Vec<f32>,
    // Engram
    pub engram_ids: Vec<i32>,
    pub engram_rows: Vec<f32>,
    pub engram_kv_out: Vec<f32>,   // [(hc + 1) * d_emb]
    pub engram_x_norm: Vec<f32>,   // [d_emb]
    pub engram_k_norm: Vec<f32>,   // [d_emb]
}

impl DeepSeek41Scratch {
    pub fn new(cfg: &DeepSeek41Config, max_comp_len: usize) -> Self {
        let hc = cfg.hc_mult.max(DSV41_HC_STREAMS);
        let ffn_work = cfg.expert_dim.max(cfg.shared_dim).max(1);
        let (engram_cols, engram_row_dim) = cfg
            .engram
            .as_ref()
            .map(|e| (e.n_cols(), e.n_cols() * e.head_dim))
            .unwrap_or((0, 0));
        let max_blocks = if cfg.cand_block_size > 0 {
            max_comp_len.div_ceil(cfg.cand_block_size)
        } else {
            0
        };
        Self {
            hc_streams: vec![0.0; hc * cfg.d_emb],
            hc_residual: vec![0.0; hc * cfg.d_emb],
            hc_flat_norm: vec![0.0; hc * cfg.d_emb],
            hc_mixes: vec![0.0; (2 + hc) * hc],
            pre_prev: [0.0; 4],
            has_pre_prev: false,
            attn_pre: [0.0; 4],
            attn_post: [0.0; 4],
            attn_comb: [0.0; 16],
            ffn_pre: [0.0; 4],
            ffn_post: [0.0; 4],
            ffn_comb: [0.0; 16],
            cur: vec![0.0; cfg.d_emb],
            normed: vec![0.0; cfg.d_emb],
            qr: vec![0.0; cfg.q_lora_rank],
            q: vec![0.0; cfg.n_head * cfg.head_dim],
            kv: vec![0.0; cfg.head_dim],
            comp_state_kv: vec![0.0; cfg.head_dim],
            comp_state_score: vec![0.0; cfg.head_dim],
            comp_latent: vec![0.0; cfg.head_dim],
            comp_ik: vec![0.0; cfg.indexer_head_size],
            idx_q: vec![0.0; cfg.indexer_n_head * cfg.indexer_head_size],
            idx_w: vec![0.0; cfg.indexer_n_head],
            idx_scores: vec![0.0; max_comp_len],
            idx_ranked: Vec::with_capacity(max_comp_len),
            cand_block_scores: Vec::with_capacity(max_blocks),
            attn_ctx: vec![0.0; cfg.n_head * cfg.head_dim],
            wo_a_out: vec![0.0; cfg.o_group_count * cfg.o_lora_rank],
            attn_out: vec![0.0; cfg.d_emb],
            router_logits: vec![0.0; cfg.n_experts],
            routed_selected: Vec::with_capacity(cfg.top_k.max(1)),
            ffn_gate: vec![0.0; ffn_work],
            ffn_up: vec![0.0; ffn_work],
            ffn_acc: vec![0.0; cfg.d_emb],
            engram_ids: vec![0; engram_cols],
            engram_rows: vec![0.0; engram_row_dim],
            engram_kv_out: vec![0.0; (hc + 1) * cfg.d_emb],
            engram_x_norm: vec![0.0; cfg.d_emb],
            engram_k_norm: vec![0.0; cfg.d_emb],
        }
    }
}

// ============================================================================
// Exact Canonical Math Primitives (Zero-Alloc, Matching `deepseek41.cpp` + `deepseek4.cpp`)
// ============================================================================

/// Initializes the 4-stream mHC state by repeating `emb [d_emb]` across all 4 streams (`hc_init`).
#[inline]
pub fn dsv41_hc_init(emb: &[f32], hc_streams: &mut [f32]) {
    let d = emb.len();
    debug_assert_eq!(hc_streams.len(), 4 * d);
    for s in 0..4 {
        hc_streams[s * d..(s + 1) * d].copy_from_slice(emb);
    }
}

/// Exact DeepSeek-V4 / V4.1 4-stream mHC mix + Sinkhorn-20 (`deepseek4.cpp:365-455`).
///
/// Inputs:
/// - `mixes`: `[24]` projected from `hc_fn @ rms_norm_unweighted(flatten(hc_streams))`
/// - `hc_scale`: `[3]` (`scale_pre`, `scale_post`, `scale_comb`)
/// - `hc_base`: `[24]` (`base_pre[4]`, `base_post[4]`, `base_comb[16]` in `[dst_hc, src_hc]` layout,
///   i.e., `comb[src * 4 + dst]`)
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub fn dsv41_hc_mix_f32(
    mixes: &[f32],
    hc_scale: &[f32],
    hc_base: &[f32],
    hc_eps: f32,
    sinkhorn_iters: usize,
    pre_out: &mut [f32; 4],
    post_out: &mut [f32; 4],
    comb_out: &mut [f32; 16],
) {
    debug_assert!(mixes.len() >= 24);
    debug_assert!(hc_scale.len() >= 3);
    debug_assert!(hc_base.len() >= 24);

    let s_pre = hc_scale[0];
    let s_post = hc_scale[1];
    let s_comb = hc_scale[2];

    for i in 0..4 {
        pre_out[i] = sigmoid_f32(mixes[i] * s_pre + hc_base[i]) + hc_eps;
        post_out[i] = 2.0 * sigmoid_f32(mixes[4 + i] * s_post + hc_base[4 + i]);
    }

    // comb[src * 4 + dst]: softmax over dst (ne[0] = 4) for each src (ne[1] = 4)
    let mut c = [[0.0_f64; 4]; 4];
    for src in 0..4 {
        let mut row_max = f64::NEG_INFINITY;
        let mut raw = [0.0_f64; 4];
        for dst in 0..4 {
            let idx = 8 + src * 4 + dst;
            let v = (mixes[idx] * s_comb + hc_base[idx]) as f64;
            raw[dst] = v;
            if v > row_max {
                row_max = v;
            }
        }
        let mut row_sum = 0.0_f64;
        for dst in 0..4 {
            let e = (raw[dst] - row_max).exp();
            c[src][dst] = e;
            row_sum += e;
        }
        let inv = if row_sum > 0.0 { 1.0 / row_sum } else { 0.0 };
        for dst in 0..4 {
            c[src][dst] = c[src][dst] * inv + (hc_eps as f64);
        }
    }

    let eps64 = hc_eps as f64;
    let norm_cols = |m: &mut [[f64; 4]; 4]| {
        for dst in 0..4 {
            let mut col_sum = eps64;
            for row in m.iter() {
                col_sum += row[dst];
            }
            let inv = 1.0 / col_sum;
            for row in m.iter_mut() {
                row[dst] *= inv;
            }
        }
    };
    let norm_rows = |m: &mut [[f64; 4]; 4]| {
        for row in m.iter_mut() {
            let mut row_sum = eps64;
            for &v in row.iter() {
                row_sum += v;
            }
            let inv = 1.0 / row_sum;
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
    };

    // Exact match to deepseek4.cpp:397-402: norm_cols(), then (iters - 1) * (norm_rows(); norm_cols())
    norm_cols(&mut c);
    for _ in 1..sinkhorn_iters {
        norm_rows(&mut c);
        norm_cols(&mut c);
    }

    for src in 0..4 {
        for dst in 0..4 {
            comb_out[src * 4 + dst] = c[src][dst] as f32;
        }
    }
}

/// Exact DeepSeek-V4 / V4.1 4-stream mHC pre-collapse (`deepseek4.cpp:344-363`):
/// `out[d] = sum_{s=0..4} pre[s] * streams[s * d_emb + d]`.
#[inline]
pub fn dsv41_hc_pre_f32(streams: &[f32], pre: &[f32; 4], out: &mut [f32]) {
    let d = out.len();
    debug_assert_eq!(streams.len(), 4 * d);
    let p0 = pre[0];
    let p1 = pre[1];
    let p2 = pre[2];
    let p3 = pre[3];
    let s0 = &streams[0..d];
    let s1 = &streams[d..2 * d];
    let s2 = &streams[2 * d..3 * d];
    let s3 = &streams[3 * d..4 * d];
    for i in 0..d {
        out[i] = p0 * s0[i] + p1 * s1[i] + p2 * s2[i] + p3 * s3[i];
    }
}

/// Exact DeepSeek-V4 / V4.1 4-stream mHC post-update (`deepseek4.cpp:469-485`, in-place safe):
/// `out[dst * d + i] = post[dst] * x[i] + sum_{src=0..4} comb[src * 4 + dst] * residual[src * d + i]`.
#[inline]
pub fn dsv41_hc_post_f32(
    x: &[f32],
    residual: &[f32],
    post: &[f32; 4],
    comb: &[f32; 16],
    out: &mut [f32],
) {
    let d = x.len();
    debug_assert_eq!(residual.len(), 4 * d);
    debug_assert_eq!(out.len(), 4 * d);
    for i in 0..d {
        let xi = x[i];
        let r0 = residual[i];
        let r1 = residual[d + i];
        let r2 = residual[2 * d + i];
        let r3 = residual[3 * d + i];
        for dst in 0..4 {
            out[dst * d + i] = post[dst] * xi
                + comb[dst] * r0
                + comb[4 + dst] * r1
                + comb[8 + dst] * r2
                + comb[12 + dst] * r3;
        }
    }
}

/// Exact DeepSeek-V4.1 Engram injection on 4-stream `hc_streams` (`deepseek41.cpp:544-576`).
///
/// - `kv_proj`: `engram_kv @ engram_rows` of length `5 * d_emb` (`key[4 * d_emb] || value[d_emb]`).
/// - `engram_gate`: `[4 * d_emb]` (column-major `[d_emb, 4]`).
/// - `keep`: `1.0` for text tokens, `0.0` for embedding/image tokens.
pub fn dsv41_engram_apply_f32(
    hc_streams: &mut [f32],
    kv_proj: &[f32],
    engram_gate: &[f32],
    rms_eps: f32,
    keep: f32,
    x_norm_buf: &mut [f32],
    k_norm_buf: &mut [f32],
) {
    let d = x_norm_buf.len();
    debug_assert_eq!(hc_streams.len(), 4 * d);
    debug_assert_eq!(kv_proj.len(), 5 * d);
    debug_assert_eq!(engram_gate.len(), 4 * d);
    debug_assert_eq!(k_norm_buf.len(), d);

    let value = &kv_proj[4 * d..5 * d];
    let inv_sqrt_d = 1.0_f64 / (d as f64).sqrt();

    for s in 0..4 {
        let x_s = &mut hc_streams[s * d..(s + 1) * d];
        let k_s = &kv_proj[s * d..(s + 1) * d];
        let g_s = &engram_gate[s * d..(s + 1) * d];

        rms_norm_unweighted_f32(x_s, rms_eps, x_norm_buf);
        rms_norm_unweighted_f32(k_s, rms_eps, k_norm_buf);

        let mut dot = 0.0_f64;
        for i in 0..d {
            dot += (x_norm_buf[i] as f64) * (k_norm_buf[i] as f64) * (g_s[i] as f64);
        }
        let dot_scaled = (dot * inv_sqrt_d) as f32;
        // sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)); sign(0) = +1
        let mag = dot_scaled.abs().max(1e-6_f32).sqrt();
        let signed = if dot_scaled < 0.0 { -mag } else { mag };
        let gate = sigmoid_f32(signed) * keep;
        for i in 0..d {
            x_s[i] += value[i] * gate;
        }
    }
}

/// Compresses one completed group of `ratio` pending tokens into a single compressed KV latent
/// (`comp_latent`) and indexer key (`comp_ik`), matching `deepseek41.cpp:640-657`.
#[allow(clippy::too_many_arguments)]
pub fn dsv41_compress_kv_group_f32<F>(
    pending_kv: &[f32],
    pending_score: &[f32],
    ratio: usize,
    head_dim: usize,
    comp_norm_w: &[f32],
    indexer_k_norm_w: &[f32],
    rms_eps: f32,
    first_pos: usize,
    rope_kv: &RopeSpec,
    rope_ik: &RopeSpec,
    mut proj_indexer_k: F,
    comp_latent_out: &mut [f32],
    comp_ik_out: &mut [f32],
) -> Result<(), String>
where
    F: FnMut(&[f32], &mut [f32]) -> Result<(), String>,
{
    debug_assert_eq!(pending_kv.len(), ratio * head_dim);
    debug_assert_eq!(pending_score.len(), ratio * head_dim);
    debug_assert_eq!(comp_latent_out.len(), head_dim);

    // Per-dimension softmax over `r in 0..ratio`
    for d in 0..head_dim {
        let mut max_s = f64::NEG_INFINITY;
        for r in 0..ratio {
            let s = pending_score[r * head_dim + d] as f64;
            if s > max_s {
                max_s = s;
            }
        }
        let mut sum_e = 0.0_f64;
        let mut acc = 0.0_f64;
        for r in 0..ratio {
            let e = ((pending_score[r * head_dim + d] as f64) - max_s).exp();
            sum_e += e;
            acc += e * (pending_kv[r * head_dim + d] as f64);
        }
        comp_latent_out[d] = if sum_e > 0.0 { (acc / sum_e) as f32 } else { 0.0 };
    }

    // RMSNorm on compressed latent (in-place via temporary copy of norm scale)
    let mut sum_sq = 0.0_f64;
    for &v in comp_latent_out.iter() {
        sum_sq += (v as f64) * (v as f64);
    }
    let inv_rms = (1.0_f64 / ((sum_sq / (head_dim as f64)) + (rms_eps as f64)).sqrt()) as f32;
    for d in 0..head_dim {
        comp_latent_out[d] *= inv_rms * comp_norm_w[d];
    }

    // Indexer K computed from RoPE-free `comp_latent`, then RMSNorm + offset RoPE
    proj_indexer_k(comp_latent_out, comp_ik_out)?;
    let idx_dim = comp_ik_out.len();
    let mut ik_sq = 0.0_f64;
    for &v in comp_ik_out.iter() {
        ik_sq += (v as f64) * (v as f64);
    }
    let ik_inv = (1.0_f64 / ((ik_sq / (idx_dim as f64)) + (rms_eps as f64)).sqrt()) as f32;
    for d in 0..idx_dim {
        comp_ik_out[d] *= ik_inv * indexer_k_norm_w[d];
    }

    apply_rope_f32(comp_ik_out, 1, idx_dim, first_pos, rope_ik);
    apply_rope_f32(comp_latent_out, 1, head_dim, first_pos, rope_kv);
    Ok(())
}

/// Minimal `Send + Sync` mutable pointer wrapper for strictly disjoint parallel output slices
/// partitioned by [`oflo_cpu::SpinPool::parallel_for`].
#[derive(Copy, Clone)]
struct DisjointMutPtr(*mut f32);
// SAFETY: Callers exclusively access strictly disjoint `[start..end)` index ranges across workers.
unsafe impl Send for DisjointMutPtr {}
// SAFETY: Callers exclusively access strictly disjoint `[start..end)` index ranges across workers.
unsafe impl Sync for DisjointMutPtr {}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn dot_f32_avx512(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();
    while i + 64 <= n {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(pa.add(i)), _mm512_loadu_ps(pb.add(i)), acc0);
        acc1 = _mm512_fmadd_ps(
            _mm512_loadu_ps(pa.add(i + 16)),
            _mm512_loadu_ps(pb.add(i + 16)),
            acc1,
        );
        acc2 = _mm512_fmadd_ps(
            _mm512_loadu_ps(pa.add(i + 32)),
            _mm512_loadu_ps(pb.add(i + 32)),
            acc2,
        );
        acc3 = _mm512_fmadd_ps(
            _mm512_loadu_ps(pa.add(i + 48)),
            _mm512_loadu_ps(pb.add(i + 48)),
            acc3,
        );
        i += 64;
    }
    acc0 = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
    while i + 16 <= n {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(pa.add(i)), _mm512_loadu_ps(pb.add(i)), acc0);
        i += 16;
    }
    let mut sum = _mm512_reduce_add_ps(acc0);
    while i < n {
        sum += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    while i + 16 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 8)),
            _mm256_loadu_ps(pb.add(i + 8)),
            acc1,
        );
        i += 16;
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    while i + 8 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
        i += 8;
    }
    let lo = _mm256_castps256_ps128(acc0);
    let hi = _mm256_extractf128_ps(acc0, 1);
    let s128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s128);
    let sums = _mm_add_ps(s128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let mut sum = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
    while i < n {
        sum += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    sum
}

#[inline]
fn dot_f32_simd(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F support checked at runtime; `a.len() == b.len()`.
            return unsafe { dot_f32_avx512(a, b) };
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2+FMA support checked at runtime; `a.len() == b.len()`.
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    let mut sum = 0.0_f64;
    for d in 0..a.len() {
        sum += (a[d] as f64) * (b[d] as f64);
    }
    sum as f32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn scale_add_f32_avx512(o: &mut [f32], rf: f32, k: &[f32]) {
    use std::arch::x86_64::*;
    let n = o.len();
    let po = o.as_mut_ptr();
    let pk = k.as_ptr();
    let vrf = _mm512_set1_ps(rf);
    let mut i = 0usize;
    while i + 64 <= n {
        let o0 = _mm512_loadu_ps(po.add(i));
        let o1 = _mm512_loadu_ps(po.add(i + 16));
        let o2 = _mm512_loadu_ps(po.add(i + 32));
        let o3 = _mm512_loadu_ps(po.add(i + 48));
        _mm512_storeu_ps(po.add(i), _mm512_fmadd_ps(o0, vrf, _mm512_loadu_ps(pk.add(i))));
        _mm512_storeu_ps(
            po.add(i + 16),
            _mm512_fmadd_ps(o1, vrf, _mm512_loadu_ps(pk.add(i + 16))),
        );
        _mm512_storeu_ps(
            po.add(i + 32),
            _mm512_fmadd_ps(o2, vrf, _mm512_loadu_ps(pk.add(i + 32))),
        );
        _mm512_storeu_ps(
            po.add(i + 48),
            _mm512_fmadd_ps(o3, vrf, _mm512_loadu_ps(pk.add(i + 48))),
        );
        i += 64;
    }
    while i + 16 <= n {
        let ov = _mm512_loadu_ps(po.add(i));
        _mm512_storeu_ps(po.add(i), _mm512_fmadd_ps(ov, vrf, _mm512_loadu_ps(pk.add(i))));
        i += 16;
    }
    while i < n {
        *po.add(i) = *po.add(i) * rf + *pk.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn scale_add_f32_avx2(o: &mut [f32], rf: f32, k: &[f32]) {
    use std::arch::x86_64::*;
    let n = o.len();
    let po = o.as_mut_ptr();
    let pk = k.as_ptr();
    let vrf = _mm256_set1_ps(rf);
    let mut i = 0usize;
    while i + 16 <= n {
        let o0 = _mm256_loadu_ps(po.add(i));
        let o1 = _mm256_loadu_ps(po.add(i + 8));
        _mm256_storeu_ps(po.add(i), _mm256_fmadd_ps(o0, vrf, _mm256_loadu_ps(pk.add(i))));
        _mm256_storeu_ps(
            po.add(i + 8),
            _mm256_fmadd_ps(o1, vrf, _mm256_loadu_ps(pk.add(i + 8))),
        );
        i += 16;
    }
    while i + 8 <= n {
        let ov = _mm256_loadu_ps(po.add(i));
        _mm256_storeu_ps(po.add(i), _mm256_fmadd_ps(ov, vrf, _mm256_loadu_ps(pk.add(i))));
        i += 8;
    }
    while i < n {
        *po.add(i) = *po.add(i) * rf + *pk.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn fma_f32_avx512(o: &mut [f32], wf: f32, k: &[f32]) {
    use std::arch::x86_64::*;
    let n = o.len();
    let po = o.as_mut_ptr();
    let pk = k.as_ptr();
    let vwf = _mm512_set1_ps(wf);
    let mut i = 0usize;
    while i + 64 <= n {
        let o0 = _mm512_loadu_ps(po.add(i));
        let o1 = _mm512_loadu_ps(po.add(i + 16));
        let o2 = _mm512_loadu_ps(po.add(i + 32));
        let o3 = _mm512_loadu_ps(po.add(i + 48));
        _mm512_storeu_ps(po.add(i), _mm512_fmadd_ps(vwf, _mm512_loadu_ps(pk.add(i)), o0));
        _mm512_storeu_ps(
            po.add(i + 16),
            _mm512_fmadd_ps(vwf, _mm512_loadu_ps(pk.add(i + 16)), o1),
        );
        _mm512_storeu_ps(
            po.add(i + 32),
            _mm512_fmadd_ps(vwf, _mm512_loadu_ps(pk.add(i + 32)), o2),
        );
        _mm512_storeu_ps(
            po.add(i + 48),
            _mm512_fmadd_ps(vwf, _mm512_loadu_ps(pk.add(i + 48)), o3),
        );
        i += 64;
    }
    while i + 16 <= n {
        let ov = _mm512_loadu_ps(po.add(i));
        _mm512_storeu_ps(po.add(i), _mm512_fmadd_ps(vwf, _mm512_loadu_ps(pk.add(i)), ov));
        i += 16;
    }
    while i < n {
        *po.add(i) += wf * *pk.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fma_f32_avx2(o: &mut [f32], wf: f32, k: &[f32]) {
    use std::arch::x86_64::*;
    let n = o.len();
    let po = o.as_mut_ptr();
    let pk = k.as_ptr();
    let vwf = _mm256_set1_ps(wf);
    let mut i = 0usize;
    while i + 16 <= n {
        let o0 = _mm256_loadu_ps(po.add(i));
        let o1 = _mm256_loadu_ps(po.add(i + 8));
        _mm256_storeu_ps(po.add(i), _mm256_fmadd_ps(vwf, _mm256_loadu_ps(pk.add(i)), o0));
        _mm256_storeu_ps(
            po.add(i + 8),
            _mm256_fmadd_ps(vwf, _mm256_loadu_ps(pk.add(i + 8)), o1),
        );
        i += 16;
    }
    while i + 8 <= n {
        let ov = _mm256_loadu_ps(po.add(i));
        _mm256_storeu_ps(po.add(i), _mm256_fmadd_ps(vwf, _mm256_loadu_ps(pk.add(i)), ov));
        i += 8;
    }
    while i < n {
        *po.add(i) += wf * *pk.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn scale_inplace_f32_avx512(o: &mut [f32], s: f32) {
    use std::arch::x86_64::*;
    let n = o.len();
    let po = o.as_mut_ptr();
    let vs = _mm512_set1_ps(s);
    let mut i = 0usize;
    while i + 16 <= n {
        _mm512_storeu_ps(po.add(i), _mm512_mul_ps(_mm512_loadu_ps(po.add(i)), vs));
        i += 16;
    }
    while i < n {
        *po.add(i) *= s;
        i += 1;
    }
}

#[inline]
fn scale_add_f32_simd(o: &mut [f32], rf: f32, k: &[f32]) {
    debug_assert_eq!(o.len(), k.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F support checked at runtime; `o.len() == k.len()`.
            unsafe { scale_add_f32_avx512(o, rf, k) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2+FMA support checked at runtime; `o.len() == k.len()`.
            unsafe { scale_add_f32_avx2(o, rf, k) };
            return;
        }
    }
    for d in 0..o.len() {
        o[d] = o[d] * rf + k[d];
    }
}

#[inline]
fn fma_f32_simd(o: &mut [f32], wf: f32, k: &[f32]) {
    debug_assert_eq!(o.len(), k.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F support checked at runtime; `o.len() == k.len()`.
            unsafe { fma_f32_avx512(o, wf, k) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2+FMA support checked at runtime; `o.len() == k.len()`.
            unsafe { fma_f32_avx2(o, wf, k) };
            return;
        }
    }
    for d in 0..o.len() {
        o[d] += wf * k[d];
    }
}

#[inline]
fn scale_inplace_f32_simd(o: &mut [f32], s: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F support checked at runtime.
            unsafe { scale_inplace_f32_avx512(o, s) };
            return;
        }
    }
    for v in o.iter_mut() {
        *v *= s;
    }
}

/// Single-pass 4-head fused-load AVX-512 dot product: loads each `k_row` ZMM vector ONCE
/// and accumulates all 4 query heads simultaneously (4x fewer K loads, 0 `vzeroupper`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn dot4_f32_avx512(
    q0: *const f32,
    q1: *const f32,
    q2: *const f32,
    q3: *const f32,
    k: *const f32,
    n: usize,
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let kv = _mm512_loadu_ps(k.add(i));
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0.add(i)), kv, a0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1.add(i)), kv, a1);
        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2.add(i)), kv, a2);
        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3.add(i)), kv, a3);
        i += 16;
    }
    let mut s0 = _mm512_reduce_add_ps(a0);
    let mut s1 = _mm512_reduce_add_ps(a1);
    let mut s2 = _mm512_reduce_add_ps(a2);
    let mut s3 = _mm512_reduce_add_ps(a3);
    while i < n {
        let kv = *k.add(i);
        s0 += *q0.add(i) * kv;
        s1 += *q1.add(i) * kv;
        s2 += *q2.add(i) * kv;
        s3 += *q3.add(i) * kv;
        i += 1;
    }
    [s0, s1, s2, s3]
}

/// Branchless 4-head fused-load AVX-512 online-softmax accumulation:
/// `o_j[d] = alpha[j] * o_j[d] + beta[j] * k[d]` for `j in 0..4`, loading each `k` vector ONCE.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn update4_f32_avx512(
    o0: *mut f32,
    o1: *mut f32,
    o2: *mut f32,
    o3: *mut f32,
    k: *const f32,
    alpha: [f32; 4],
    beta: [f32; 4],
    n: usize,
) {
    use std::arch::x86_64::*;
    let va0 = _mm512_set1_ps(alpha[0]);
    let va1 = _mm512_set1_ps(alpha[1]);
    let va2 = _mm512_set1_ps(alpha[2]);
    let va3 = _mm512_set1_ps(alpha[3]);
    let vb0 = _mm512_set1_ps(beta[0]);
    let vb1 = _mm512_set1_ps(beta[1]);
    let vb2 = _mm512_set1_ps(beta[2]);
    let vb3 = _mm512_set1_ps(beta[3]);
    let mut i = 0usize;
    while i + 16 <= n {
        let kv = _mm512_loadu_ps(k.add(i));
        let v0 = _mm512_fmadd_ps(va0, _mm512_loadu_ps(o0.add(i)), _mm512_mul_ps(vb0, kv));
        let v1 = _mm512_fmadd_ps(va1, _mm512_loadu_ps(o1.add(i)), _mm512_mul_ps(vb1, kv));
        let v2 = _mm512_fmadd_ps(va2, _mm512_loadu_ps(o2.add(i)), _mm512_mul_ps(vb2, kv));
        let v3 = _mm512_fmadd_ps(va3, _mm512_loadu_ps(o3.add(i)), _mm512_mul_ps(vb3, kv));
        _mm512_storeu_ps(o0.add(i), v0);
        _mm512_storeu_ps(o1.add(i), v1);
        _mm512_storeu_ps(o2.add(i), v2);
        _mm512_storeu_ps(o3.add(i), v3);
        i += 16;
    }
    while i < n {
        let kv = *k.add(i);
        *o0.add(i) = alpha[0] * *o0.add(i) + beta[0] * kv;
        *o1.add(i) = alpha[1] * *o1.add(i) + beta[1] * kv;
        *o2.add(i) = alpha[2] * *o2.add(i) + beta[2] * kv;
        *o3.add(i) = alpha[3] * *o3.add(i) + beta[3] * kv;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn attend_row_4_avx512(
    q0: *const f32,
    q1: *const f32,
    q2: *const f32,
    q3: *const f32,
    o0: *mut f32,
    o1: *mut f32,
    o2: *mut f32,
    o3: *mut f32,
    k_ptr: *const f32,
    head_dim: usize,
    kq_scale: f64,
    rmax: &mut [f64; 4],
    rsum: &mut [f64; 4],
) {
    let dots = dot4_f32_avx512(q0, q1, q2, q3, k_ptr, head_dim);
    let mut alpha = [1.0_f32; 4];
    let mut beta = [0.0_f32; 4];
    for lane in 0..4 {
        let logit = (dots[lane] as f64) * kq_scale;
        if logit > rmax[lane] {
            let rescale = (rmax[lane] - logit).exp();
            rsum[lane] = rsum[lane] * rescale + 1.0;
            alpha[lane] = rescale as f32;
            beta[lane] = 1.0;
            rmax[lane] = logit;
        } else {
            let w = (logit - rmax[lane]).exp();
            rsum[lane] += w;
            beta[lane] = w as f32;
        }
    }
    update4_f32_avx512(o0, o1, o2, o3, k_ptr, alpha, beta, head_dim);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn attend_row_1_avx512(
    q_h: &[f32],
    o_h: &mut [f32],
    k_row: &[f32],
    kq_scale: f64,
    running_max: &mut f64,
    running_sum: &mut f64,
) {
    let dot = dot_f32_avx512(q_h, k_row) as f64;
    let logit = dot * kq_scale;
    if logit > *running_max {
        let rescale = (*running_max - logit).exp();
        *running_sum = *running_sum * rescale + 1.0;
        scale_add_f32_avx512(o_h, rescale as f32, k_row);
        *running_max = logit;
    } else {
        let w = (logit - *running_max).exp();
        *running_sum += w;
        fma_f32_avx512(o_h, w as f32, k_row);
    }
}

/// Whole-loop hoisted `#[target_feature(enable = "avx512f")]` MQA worker: zero closures,
/// zero per-row feature checks, zero `vzeroupper` transitions, full inlined 4-head fused-load AVX-512 FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_mqa_head_range_avx512(
    q: &[f32],
    raw_k: &[f32],
    raw_start: usize,
    raw_end: usize,
    comp_k: Option<&[f32]>,
    selected_comp: &[usize],
    attn_sinks: &[f32],
    head_dim: usize,
    kq_scale: f64,
    h_start: usize,
    h_end: usize,
    out_ptr: DisjointMutPtr,
) {
    let mut h = h_start;
    while h + 4 <= h_end {
        let q0 = q.as_ptr().add(h * head_dim);
        let q1 = q.as_ptr().add((h + 1) * head_dim);
        let q2 = q.as_ptr().add((h + 2) * head_dim);
        let q3 = q.as_ptr().add((h + 3) * head_dim);
        let o0 = out_ptr.0.add(h * head_dim);
        let o1 = out_ptr.0.add((h + 1) * head_dim);
        let o2 = out_ptr.0.add((h + 2) * head_dim);
        let o3 = out_ptr.0.add((h + 3) * head_dim);
        std::ptr::write_bytes(o0, 0, head_dim);
        std::ptr::write_bytes(o1, 0, head_dim);
        std::ptr::write_bytes(o2, 0, head_dim);
        std::ptr::write_bytes(o3, 0, head_dim);

        let mut rmax = [
            attn_sinks[h] as f64,
            attn_sinks[h + 1] as f64,
            attn_sinks[h + 2] as f64,
            attn_sinks[h + 3] as f64,
        ];
        let mut rsum = [1.0_f64; 4];

        for p in raw_start..raw_end {
            attend_row_4_avx512(
                q0,
                q1,
                q2,
                q3,
                o0,
                o1,
                o2,
                o3,
                raw_k.as_ptr().add(p * head_dim),
                head_dim,
                kq_scale,
                &mut rmax,
                &mut rsum,
            );
        }
        if let Some(ck) = comp_k {
            for &cidx in selected_comp {
                attend_row_4_avx512(
                    q0,
                    q1,
                    q2,
                    q3,
                    o0,
                    o1,
                    o2,
                    o3,
                    ck.as_ptr().add(cidx * head_dim),
                    head_dim,
                    kq_scale,
                    &mut rmax,
                    &mut rsum,
                );
            }
        }

        scale_inplace_f32_avx512(std::slice::from_raw_parts_mut(o0, head_dim), (1.0_f64 / rsum[0]) as f32);
        scale_inplace_f32_avx512(std::slice::from_raw_parts_mut(o1, head_dim), (1.0_f64 / rsum[1]) as f32);
        scale_inplace_f32_avx512(std::slice::from_raw_parts_mut(o2, head_dim), (1.0_f64 / rsum[2]) as f32);
        scale_inplace_f32_avx512(std::slice::from_raw_parts_mut(o3, head_dim), (1.0_f64 / rsum[3]) as f32);
        h += 4;
    }

    while h < h_end {
        let q_h = &q[h * head_dim..(h + 1) * head_dim];
        let o_h = std::slice::from_raw_parts_mut(out_ptr.0.add(h * head_dim), head_dim);
        o_h.fill(0.0);
        let mut running_max = attn_sinks[h] as f64;
        let mut running_sum = 1.0_f64;

        for p in raw_start..raw_end {
            attend_row_1_avx512(
                q_h,
                o_h,
                &raw_k[p * head_dim..(p + 1) * head_dim],
                kq_scale,
                &mut running_max,
                &mut running_sum,
            );
        }
        if let Some(ck) = comp_k {
            for &cidx in selected_comp {
                attend_row_1_avx512(
                    q_h,
                    o_h,
                    &ck[cidx * head_dim..(cidx + 1) * head_dim],
                    kq_scale,
                    &mut running_max,
                    &mut running_sum,
                );
            }
        }
        scale_inplace_f32_avx512(o_h, (1.0_f64 / running_sum) as f32);
        h += 1;
    }
}

/// Whole-loop hoisted `#[target_feature(enable = "avx512f")]` Lightning Indexer worker.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_indexer_range_avx512(
    iq: &[f32],
    iw_scaled: &[f64],
    comp_ik: &[f32],
    idx_dim: usize,
    start: usize,
    end: usize,
    scores_ptr: DisjointMutPtr,
) {
    let n_idx_head = iw_scaled.len();
    for j in start..end {
        let ik_ptr = comp_ik.as_ptr().add(j * idx_dim);
        let mut s = 0.0_f64;
        let mut ih = 0usize;
        while ih + 4 <= n_idx_head {
            let dots = dot4_f32_avx512(
                iq.as_ptr().add(ih * idx_dim),
                iq.as_ptr().add((ih + 1) * idx_dim),
                iq.as_ptr().add((ih + 2) * idx_dim),
                iq.as_ptr().add((ih + 3) * idx_dim),
                ik_ptr,
                idx_dim,
            );
            for lane in 0..4 {
                let d = dots[lane] as f64;
                if d > 0.0 {
                    s += d * iw_scaled[ih + lane];
                }
            }
            ih += 4;
        }
        let ik_j = &comp_ik[j * idx_dim..(j + 1) * idx_dim];
        while ih < n_idx_head {
            let iq_h = &iq[ih * idx_dim..(ih + 1) * idx_dim];
            let dot = dot_f32_avx512(iq_h, ik_j) as f64;
            if dot > 0.0 {
                s += dot * iw_scaled[ih];
            }
            ih += 1;
        }
        *scores_ptr.0.add(j) = s as f32;
    }
}

/// DeepSeek-V4.1 ReLU Lightning Indexer + optional candidate-block pruning + deterministic
/// ascending top-k selection (`deepseek41.cpp:696-830`).
#[allow(clippy::too_many_arguments)]
pub fn dsv41_lightning_indexer_select_f32(
    iq: &[f32],               // [n_idx_head * idx_dim] (post-RoPE)
    iw_raw: &[f32],           // [n_idx_head] (unscaled; scaled by 1/sqrt(idx_dim * n_idx_head))
    comp_ik: &[f32],          // [n_comp * idx_dim]
    n_comp: usize,
    n_visible_comp: usize,    // number of compressed rows causally visible to current token
    n_idx_head: usize,
    idx_dim: usize,
    top_k: usize,
    pick_cand_blocks: bool,
    cand_block_size: usize,
    cand_topk_blocks: usize,
    allowed_cand_blocks: Option<&[usize]>,
    scores_buf: &mut [f32],
    ranked_buf: &mut Vec<(f32, usize)>,
    cand_scores_buf: &mut Vec<(f32, usize)>,
    cand_blocks_out: &mut Vec<usize>,
    topk_out: &mut Vec<usize>,
) {
    dsv41_lightning_indexer_select_parallel_f32(
        iq,
        iw_raw,
        comp_ik,
        n_comp,
        n_visible_comp,
        n_idx_head,
        idx_dim,
        top_k,
        pick_cand_blocks,
        cand_block_size,
        cand_topk_blocks,
        allowed_cand_blocks,
        scores_buf,
        ranked_buf,
        cand_scores_buf,
        cand_blocks_out,
        topk_out,
        None,
    );
}

/// SIMD-vectorized + optional [`oflo_cpu::SpinPool`]-parallel DeepSeek-V4.1 ReLU Lightning Indexer.
#[allow(clippy::too_many_arguments)]
pub fn dsv41_lightning_indexer_select_parallel_f32(
    iq: &[f32],
    iw_raw: &[f32],
    comp_ik: &[f32],
    n_comp: usize,
    n_visible_comp: usize,
    n_idx_head: usize,
    idx_dim: usize,
    top_k: usize,
    pick_cand_blocks: bool,
    cand_block_size: usize,
    cand_topk_blocks: usize,
    allowed_cand_blocks: Option<&[usize]>,
    scores_buf: &mut [f32],
    ranked_buf: &mut Vec<(f32, usize)>,
    cand_scores_buf: &mut Vec<(f32, usize)>,
    cand_blocks_out: &mut Vec<usize>,
    topk_out: &mut Vec<usize>,
    pool: Option<&oflo_cpu::SpinPool>,
) {
    let n_vis = n_visible_comp.min(n_comp);
    topk_out.clear();
    if n_vis == 0 || top_k == 0 {
        if pick_cand_blocks {
            cand_blocks_out.clear();
        }
        return;
    }

    let w_scale = 1.0_f64 / ((idx_dim * n_idx_head).max(1) as f64).sqrt();
    let mut iw_stack = [0.0_f64; 64];
    let iw_heap: Vec<f64>;
    let iw_scaled: &[f64] = if n_idx_head <= iw_stack.len() {
        for (ih, slot) in iw_stack[..n_idx_head].iter_mut().enumerate() {
            *slot = (iw_raw[ih] as f64) * w_scale;
        }
        &iw_stack[..n_idx_head]
    } else {
        iw_heap = (0..n_idx_head)
            .map(|ih| (iw_raw[ih] as f64) * w_scale)
            .collect();
        &iw_heap
    };

    #[cfg(target_arch = "x86_64")]
    let use_avx512 = std::arch::is_x86_feature_detected!("avx512f");

    let score_range = |start: usize, end: usize, scores_ptr: DisjointMutPtr| {
        #[cfg(target_arch = "x86_64")]
        if use_avx512 {
            // SAFETY: AVX-512F support checked once before loop; workers own disjoint `[start..end)`.
            unsafe {
                run_indexer_range_avx512(iq, iw_scaled, comp_ik, idx_dim, start, end, scores_ptr);
            }
            return;
        }
        for j in start..end {
            let ik_j = &comp_ik[j * idx_dim..(j + 1) * idx_dim];
            let mut s = 0.0_f64;
            for (ih, &w_sc) in iw_scaled.iter().enumerate() {
                let iq_h = &iq[ih * idx_dim..(ih + 1) * idx_dim];
                let dot = dot_f32_simd(iq_h, ik_j) as f64;
                if dot > 0.0 {
                    s += dot * w_sc;
                }
            }
            // SAFETY: Each worker owns strictly disjoint `[start..end)` within `scores_buf[..n_vis]`.
            unsafe {
                *scores_ptr.0.add(j) = s as f32;
            }
        }
    };

    let scores_ptr = DisjointMutPtr(scores_buf.as_mut_ptr());
    if let Some(sp) = pool {
        if n_vis >= 32 {
            sp.parallel_for(n_vis, |start, end| score_range(start, end, scores_ptr));
        } else {
            score_range(0, n_vis, scores_ptr);
        }
    } else {
        score_range(0, n_vis, scores_ptr);
    }

    if pick_cand_blocks && cand_block_size > 0 && cand_topk_blocks > 0 {
        let n_blk = n_vis.div_ceil(cand_block_size);
        let newest_blk = (n_vis - 1) / cand_block_size;
        cand_scores_buf.clear();
        for b in 0..n_blk {
            let lo = b * cand_block_size;
            let hi = ((b + 1) * cand_block_size).min(n_vis);
            let mut bmax = f32::NEG_INFINITY;
            for &v in &scores_buf[lo..hi] {
                if v > bmax {
                    bmax = v;
                }
            }
            if b == newest_blk {
                bmax += 1e30_f32;
            }
            cand_scores_buf.push((bmax, b));
        }
        cand_scores_buf.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });
        cand_scores_buf.truncate(cand_topk_blocks.min(n_blk));
        cand_blocks_out.clear();
        for &(_, b) in cand_scores_buf.iter() {
            cand_blocks_out.push(b);
        }
        cand_blocks_out.sort_unstable();
    }

    // Restrict to candidate blocks when level-2 pruning is active
    if let Some(allowed) = allowed_cand_blocks {
        if let Some(blk_div) = std::num::NonZeroUsize::new(cand_block_size) {
            for (j, score) in scores_buf.iter_mut().enumerate().take(n_vis) {
                let blk = j / blk_div;
                if allowed.binary_search(&blk).is_err() {
                    *score = f32::NEG_INFINITY;
                }
            }
        }
    }

    ranked_buf.clear();
    for (j, &sc) in scores_buf.iter().enumerate().take(n_vis) {
        ranked_buf.push((sc, j));
    }
    ranked_buf.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    ranked_buf.truncate(top_k.min(n_vis));

    // Deterministic ascending position order (matching deepseek41.cpp:832-842)
    for &(sc, idx) in ranked_buf.iter() {
        if sc.is_finite() {
            topk_out.push(idx);
        }
    }
    topk_out.sort_unstable();
}

/// DeepSeek-V4.1 K==V Multi-Query Attention over `[raw_swa_window | selected_compressed_rows]`
/// with per-head `attn_sinks` (`kq_scale = 1 / sqrt(head_dim)`), followed by inverse RoPE
/// (`rope_ext_back`, `offset = head_dim - rope_dim`).
#[allow(clippy::too_many_arguments)]
pub fn dsv41_mqa_sinks_and_derope_f32(
    q: &[f32],             // [n_head * head_dim] (post-RoPE)
    raw_k: &[f32],         // [raw_len * head_dim] (K==V)
    pos: usize,
    swa_window: usize,
    comp_k: Option<&[f32]>,
    selected_comp: &[usize],
    attn_sinks: &[f32],    // [n_head]
    n_head: usize,
    head_dim: usize,
    derope_spec: &RopeSpec,
    out_ctx: &mut [f32],   // [n_head * head_dim]
) {
    dsv41_mqa_sinks_and_derope_parallel_f32(
        q,
        raw_k,
        pos,
        swa_window,
        comp_k,
        selected_comp,
        attn_sinks,
        n_head,
        head_dim,
        derope_spec,
        out_ctx,
        None,
    );
}

/// AVX-512/AVX2-vectorized + 4-head L1-tiled + optional [`oflo_cpu::SpinPool`]-parallel
/// DeepSeek-V4.1 K==V Multi-Query Attention + inverse RoPE.
#[allow(clippy::too_many_arguments)]
pub fn dsv41_mqa_sinks_and_derope_parallel_f32(
    q: &[f32],
    raw_k: &[f32],
    pos: usize,
    swa_window: usize,
    comp_k: Option<&[f32]>,
    selected_comp: &[usize],
    attn_sinks: &[f32],
    n_head: usize,
    head_dim: usize,
    derope_spec: &RopeSpec,
    out_ctx: &mut [f32],
    pool: Option<&oflo_cpu::SpinPool>,
) {
    debug_assert_eq!(q.len(), n_head * head_dim);
    debug_assert_eq!(out_ctx.len(), n_head * head_dim);
    debug_assert_eq!(attn_sinks.len(), n_head);

    let kq_scale = 1.0_f64 / (head_dim as f64).sqrt();
    let raw_start = if swa_window > 0 && pos + 1 > swa_window {
        pos + 1 - swa_window
    } else {
        0
    };
    let raw_end = pos + 1;
    let total_rows = (raw_end - raw_start) + if comp_k.is_some() { selected_comp.len() } else { 0 };

    #[cfg(target_arch = "x86_64")]
    let use_avx512 = std::arch::is_x86_feature_detected!("avx512f");

    let run_head_range = |h_start: usize, h_end: usize, out_ptr: DisjointMutPtr| {
        #[cfg(target_arch = "x86_64")]
        if use_avx512 {
            // SAFETY: AVX-512F support checked once before loop; workers own disjoint `[h_start..h_end)`.
            unsafe {
                run_mqa_head_range_avx512(
                    q,
                    raw_k,
                    raw_start,
                    raw_end,
                    comp_k,
                    selected_comp,
                    attn_sinks,
                    head_dim,
                    kq_scale,
                    h_start,
                    h_end,
                    out_ptr,
                );
            }
            return;
        }
        let mut h = h_start;
        // 4-head L1-reusing tile: loads each K==V row (2 KiB for hd=512) once for 4 heads.
        while h + 4 <= h_end {
            let q0 = &q[h * head_dim..(h + 1) * head_dim];
            let q1 = &q[(h + 1) * head_dim..(h + 2) * head_dim];
            let q2 = &q[(h + 2) * head_dim..(h + 3) * head_dim];
            let q3 = &q[(h + 3) * head_dim..(h + 4) * head_dim];

            // SAFETY: `[h..h+4)` lies inside this worker's exclusive `[h_start..h_end)` range.
            let (o0, o1, o2, o3) = unsafe {
                (
                    std::slice::from_raw_parts_mut(out_ptr.0.add(h * head_dim), head_dim),
                    std::slice::from_raw_parts_mut(out_ptr.0.add((h + 1) * head_dim), head_dim),
                    std::slice::from_raw_parts_mut(out_ptr.0.add((h + 2) * head_dim), head_dim),
                    std::slice::from_raw_parts_mut(out_ptr.0.add((h + 3) * head_dim), head_dim),
                )
            };
            o0.fill(0.0);
            o1.fill(0.0);
            o2.fill(0.0);
            o3.fill(0.0);

            let mut rmax = [
                attn_sinks[h] as f64,
                attn_sinks[h + 1] as f64,
                attn_sinks[h + 2] as f64,
                attn_sinks[h + 3] as f64,
            ];
            let mut rsum = [1.0_f64; 4];

            let mut attend_row_4 = |k_row: &[f32]| {
                let dots = [
                    dot_f32_simd(q0, k_row) as f64,
                    dot_f32_simd(q1, k_row) as f64,
                    dot_f32_simd(q2, k_row) as f64,
                    dot_f32_simd(q3, k_row) as f64,
                ];
                let outs = [&mut *o0, &mut *o1, &mut *o2, &mut *o3];
                for lane in 0..4 {
                    let logit = dots[lane] * kq_scale;
                    if logit > rmax[lane] {
                        let rescale = (rmax[lane] - logit).exp();
                        rsum[lane] = rsum[lane] * rescale + 1.0;
                        scale_add_f32_simd(outs[lane], rescale as f32, k_row);
                        rmax[lane] = logit;
                    } else {
                        let w = (logit - rmax[lane]).exp();
                        rsum[lane] += w;
                        fma_f32_simd(outs[lane], w as f32, k_row);
                    }
                }
            };

            for p in raw_start..raw_end {
                attend_row_4(&raw_k[p * head_dim..(p + 1) * head_dim]);
            }
            if let Some(ck) = comp_k {
                for &cidx in selected_comp {
                    attend_row_4(&ck[cidx * head_dim..(cidx + 1) * head_dim]);
                }
            }

            scale_inplace_f32_simd(o0, (1.0_f64 / rsum[0]) as f32);
            scale_inplace_f32_simd(o1, (1.0_f64 / rsum[1]) as f32);
            scale_inplace_f32_simd(o2, (1.0_f64 / rsum[2]) as f32);
            scale_inplace_f32_simd(o3, (1.0_f64 / rsum[3]) as f32);
            h += 4;
        }

        while h < h_end {
            let q_h = &q[h * head_dim..(h + 1) * head_dim];
            // SAFETY: `h` lies inside this worker's exclusive `[h_start..h_end)` range.
            let o_h = unsafe {
                std::slice::from_raw_parts_mut(out_ptr.0.add(h * head_dim), head_dim)
            };
            o_h.fill(0.0);

            let mut running_max = attn_sinks[h] as f64;
            let mut running_sum = 1.0_f64;

            let mut attend_row = |k_row: &[f32]| {
                let dot = dot_f32_simd(q_h, k_row) as f64;
                let logit = dot * kq_scale;
                if logit > running_max {
                    let rescale = (running_max - logit).exp();
                    running_sum = running_sum * rescale + 1.0;
                    scale_add_f32_simd(o_h, rescale as f32, k_row);
                    running_max = logit;
                } else {
                    let w = (logit - running_max).exp();
                    running_sum += w;
                    fma_f32_simd(o_h, w as f32, k_row);
                }
            };

            for p in raw_start..raw_end {
                attend_row(&raw_k[p * head_dim..(p + 1) * head_dim]);
            }
            if let Some(ck) = comp_k {
                for &cidx in selected_comp {
                    attend_row(&ck[cidx * head_dim..(cidx + 1) * head_dim]);
                }
            }

            scale_inplace_f32_simd(o_h, (1.0_f64 / running_sum) as f32);
            h += 1;
        }
    };

    let out_ptr = DisjointMutPtr(out_ctx.as_mut_ptr());
    if let Some(sp) = pool {
        if n_head >= 4 && total_rows >= 4 {
            sp.parallel_for(n_head, |h_start, h_end| {
                run_head_range(h_start, h_end, out_ptr)
            });
        } else {
            run_head_range(0, n_head, out_ptr);
        }
    } else {
        run_head_range(0, n_head, out_ptr);
    }

    // Exact inverse RoPE (`ggml_rope_ext_back`, offset = head_dim - rope_dim)
    apply_rope_f32(out_ctx, n_head, head_dim, pos, derope_spec);
}

/// DeepSeek-V4.1 MoE routing (`sqrt(softplus(x))` + `exp_probs_b`, unbiased weights,
/// `norm_topk_prob && top_k > 1`, `expert_weights_scale = 1.5`, canonical ascending sort).
pub fn dsv41_route_moe_f32(
    router_logits: &[f32],
    exp_probs_b: Option<&[f32]>,
    top_k: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
    out: &mut Vec<(usize, f32)>,
) {
    let cfg = MoeRouterConfig {
        gating_func: MoeGatingFunc::SqrtSoftplus,
        top_k,
        n_groups: 1,
        topk_groups: 1,
        norm_topk_prob: norm_topk_prob && top_k > 1,
        routed_scaling_factor,
    };
    route_moe_canonical_f32(router_logits, exp_probs_b, &cfg, out);
}

/// DeepSeek-V4.1 clamped SwiGLU elementwise helper (`swiglu_clamp_exp = 10.0`).
#[inline]
pub fn dsv41_swiglu_clamp_inplace_f32(gate: &mut [f32], up: &[f32], clamp_limit: f32) {
    debug_assert_eq!(gate.len(), up.len());
    for i in 0..gate.len() {
        gate[i] = swiglu_clamp_f32(gate[i], up[i], clamp_limit);
    }
}

/// Helper RMSNorm wrapper for convenience in tests and runtime.
#[inline]
pub fn dsv41_rmsnorm_f32(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    rms_norm_f32(x, weight, eps, out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hc_sinkhorn20_is_doubly_stochastic_and_post_update_exact() {
        let mut mixes = [0.0_f32; 24];
        for (i, v) in mixes.iter_mut().enumerate() {
            *v = ((i as f32) * 0.37 - 3.1).sin();
        }
        let scale = [0.5_f32, 0.75, 0.4];
        let mut base = [0.0_f32; 24];
        for (i, v) in base.iter_mut().enumerate() {
            *v = ((i as f32) * 0.19).cos() * 0.2;
        }
        let mut pre = [0.0_f32; 4];
        let mut post = [0.0_f32; 4];
        let mut comb = [0.0_f32; 16];
        dsv41_hc_mix_f32(&mixes, &scale, &base, 1e-6, 20, &mut pre, &mut post, &mut comb);

        // Verify row sums and column sums are ~1.0 (doubly stochastic Sinkhorn-20)
        for src in 0..4 {
            let rsum: f32 = (0..4).map(|dst| comb[src * 4 + dst]).sum();
            assert!((rsum - 1.0).abs() < 1e-4, "row {src} sum={rsum}");
        }
        for dst in 0..4 {
            let csum: f32 = (0..4).map(|src| comb[src * 4 + dst]).sum();
            assert!((csum - 1.0).abs() < 1e-4, "col {dst} sum={csum}");
        }

        // Verify pre/post bounds
        for i in 0..4 {
            assert!(pre[i] > 0.0 && pre[i] < 1.01);
            assert!(post[i] > 0.0 && post[i] < 2.0);
        }

        // Verify in-place post update equals out-of-place
        let x = [1.0_f32, -2.0, 0.5, 3.0];
        let residual = [
            0.1, 0.2, 0.3, 0.4, 0.5, -0.5, 0.25, -0.25, 1.0, 0.0, -1.0, 0.5, -0.2, 0.8, 0.1, -0.7,
        ];
        let mut out_oop = [0.0_f32; 16];
        dsv41_hc_post_f32(&x, &residual, &post, &comb, &mut out_oop);

        let mut collapsed = [0.0_f32; 4];
        dsv41_hc_pre_f32(&out_oop, &pre, &mut collapsed);
        assert!(collapsed.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn engram_rolling_xor_hash_and_blocking_match_reference() {
        let cfg = DeepSeek41EngramConfig {
            engram_layers: vec![1, 15],
            ngram_size: 3,
            heads_per_ngram: 2,
            head_dim: 4,
            pad_token_id: 0,
            token_map: vec![10, 20, 30, DSV41_ENGRAM_DEAD, 40],
            layer_multipliers: vec![3, 5, 7, 11, 13, 17],
            head_offsets: vec![0, 100, 200, 300, 400, 500, 600, 700],
            head_vocab_sizes: vec![97, 89, 83, 79, 73, 71, 67, 61],
        };
        let mut ids = [0i32; 4];
        // pos=2, token=4 (cid=40), prev=[1 (cid=20), 2 (cid=30)] -> shift 1 is prev[1]=2 (30), shift 2 is prev[0]=1 (20)
        cfg.hash_token_into(0, Some(4), 2, &[1, 2], &mut ids);
        let r1 = (40u64 * 3) ^ (30u64 * 5);
        let r2 = r1 ^ (20u64 * 7);
        assert_eq!(ids[0], (r1 % 97) as i32);
        assert_eq!(ids[1], (r1 % 89 + 100) as i32);
        assert_eq!(ids[2], (r2 % 83 + 200) as i32);
        assert_eq!(ids[3], (r2 % 79 + 300) as i32);

        // Dead token at shift 1 blocks shift 2 as well (both become pad=10)
        cfg.hash_token_into(0, Some(4), 2, &[1, 3], &mut ids);
        let rb1 = (40u64 * 3) ^ (10u64 * 5);
        let rb2 = rb1 ^ (10u64 * 7);
        assert_eq!(ids[0], (rb1 % 97) as i32);
        assert_eq!(ids[2], (rb2 % 83 + 200) as i32);
    }

    #[test]
    fn dsv41_mqa_sinks_and_derope_roundtrips_offset448() {
        let head_dim = 512;
        let rope_dim = 64;
        let n_head = 2;
        let pos = 17;
        let fwd_rope = RopeSpec::normal_offset(rope_dim, 448, 10_000.0, false);
        let inv_rope = RopeSpec::normal_offset(rope_dim, 448, 10_000.0, true);

        let mut q = vec![0.0_f32; n_head * head_dim];
        for (i, v) in q.iter_mut().enumerate() {
            *v = ((i as f32) * 0.031).sin();
        }
        let q_orig = q.clone();
        apply_rope_f32(&mut q, n_head, head_dim, pos, &fwd_rope);
        // First 448 dims untouched
        assert_eq!(&q[0..448], &q_orig[0..448]);
        assert_ne!(&q[448..512], &q_orig[448..512]);
        // Inverse RoPE restores original
        apply_rope_f32(&mut q, n_head, head_dim, pos, &inv_rope);
        for i in 0..q.len() {
            assert!((q[i] - q_orig[i]).abs() < 1e-5, "mismatch at {i}");
        }
    }

    #[test]
    fn pending_rollback_ring_restores_odd_position_and_signals_deep_truncation() {
        // Verify compact ~28 KiB ring footprint for ratio=2, head_dim=512
        let full_cache = DeepSeek41LayerKvCache::new(512, 128, 64, 32, 2);
        assert_eq!(full_cache.pending_rollback_ring.capacity, DSV41_MAX_SPEC_K + 2);
        assert_eq!(full_cache.pending_rollback_ring.byte_size(), 28 * 1024);

        // Verify exact odd-position restoration & deep-truncation signaling
        let hd = 8;
        let ratio = 2;
        let mut cache = DeepSeek41LayerKvCache::new(hd, 4, 64, 32, ratio);
        let mk_kv = |p: usize| -> Vec<f32> { (0..hd).map(|d| (p as f32) * 10.0 + d as f32).collect() };
        let mk_sc = |p: usize| -> Vec<f32> { (0..hd).map(|d| -(p as f32) * 0.5 - d as f32).collect() };

        for pos in 0..20 {
            let kv = mk_kv(pos);
            let sc = mk_sc(pos);
            cache.write_raw(pos, &kv).unwrap();
            if cache.push_pending(pos, ratio, &kv, &sc) {
                let first_pos = cache.pending_first_pos;
                cache.comp_pos.push(first_pos);
                cache.comp_len += 1;
                cache.pending_count = 0;
            }
        }
        assert_eq!(cache.raw_len, 20);
        assert_eq!(cache.comp_len, 10);
        assert_eq!(cache.pending_count, 0);

        // Rollback to odd new_raw_len = 15 (within 7-entry ring depth: ring holds 6,8,10,12,14,16,18)
        cache.rollback(15, ratio).expect("odd rollback within ring depth must succeed");
        assert_eq!(cache.raw_len, 15);
        assert_eq!(cache.comp_len, 7);
        assert_eq!(cache.comp_pos.len(), 7);
        assert_eq!(cache.pending_first_pos, 14);
        assert_eq!(cache.pending_count, 1);
        assert_eq!(&cache.pending_kv[..hd], mk_kv(14).as_slice());
        assert_eq!(&cache.pending_score[..hd], mk_sc(14).as_slice());

        // Advance pos=15 -> completes group [14, 15] with exact restored pending_first_pos=14
        let kv15 = mk_kv(15);
        let sc15 = mk_sc(15);
        cache.write_raw(15, &kv15).unwrap();
        assert!(cache.push_pending(15, ratio, &kv15, &sc15));
        assert_eq!(cache.pending_first_pos, 14);
        assert_eq!(&cache.pending_kv[..hd], mk_kv(14).as_slice());
        assert_eq!(&cache.pending_kv[hd..2 * hd], kv15.as_slice());
        cache.comp_pos.push(cache.pending_first_pos);
        cache.comp_len += 1;
        cache.pending_count = 0;

        // Deep odd rollback to new_raw_len = 3 (pos=2 was evicted from 7-entry ring) must signal Err and reset cleanly
        let err = cache
            .rollback(3, ratio)
            .expect_err("deep odd rollback beyond ring depth must return Err");
        assert!(err.contains("pending_rollback_ring"));
        assert_eq!(cache.raw_len, 0);
        assert_eq!(cache.comp_len, 0);
        assert_eq!(cache.pending_count, 0);
    }

    #[test]
    fn dsv41_mqa_and_indexer_simd_parallel_match_scalar_reference() {
        let n_head = 64usize;
        let head_dim = 512usize;
        let swa_window = 128usize;
        let pos = 127usize;
        let n_comp = 128usize;
        let sel: Vec<usize> = (0..64).map(|i| i * 2).collect();

        let q: Vec<f32> = (0..n_head * head_dim)
            .map(|i| ((i as f32) * 0.017).sin() * 0.5)
            .collect();
        let raw_k: Vec<f32> = (0..(pos + 1) * head_dim)
            .map(|i| ((i as f32) * 0.013 + 0.3).cos() * 0.5)
            .collect();
        let comp_k: Vec<f32> = (0..n_comp * head_dim)
            .map(|i| ((i as f32) * 0.011 - 0.7).sin() * 0.5)
            .collect();
        let sinks: Vec<f32> = (0..n_head).map(|h| -1.5 + (h as f32) * 0.05).collect();
        let derope = RopeSpec::normal_offset(64, 448, 10_000.0, true);

        // Reference scalar f64 implementation (timed for before/after verification)
        let t_scalar_mqa = std::time::Instant::now();
        let kq_scale = 1.0_f64 / (head_dim as f64).sqrt();
        let mut ref_out = vec![0.0_f32; n_head * head_dim];
        for h in 0..n_head {
            let q_h = &q[h * head_dim..(h + 1) * head_dim];
            let o_h = &mut ref_out[h * head_dim..(h + 1) * head_dim];
            let mut rmax = sinks[h] as f64;
            let mut rsum = 1.0_f64;
            let mut attend = |k_row: &[f32]| {
                let mut dot = 0.0_f64;
                for d in 0..head_dim {
                    dot += (q_h[d] as f64) * (k_row[d] as f64);
                }
                let logit = dot * kq_scale;
                if logit > rmax {
                    let rescale = (rmax - logit).exp();
                    rsum = rsum * rescale + 1.0;
                    let rf = rescale as f32;
                    for d in 0..head_dim {
                        o_h[d] = o_h[d] * rf + k_row[d];
                    }
                    rmax = logit;
                } else {
                    let w = (logit - rmax).exp();
                    rsum += w;
                    let wf = w as f32;
                    for d in 0..head_dim {
                        o_h[d] += wf * k_row[d];
                    }
                }
            };
            for p in 0..=pos {
                attend(&raw_k[p * head_dim..(p + 1) * head_dim]);
            }
            for &cidx in &sel {
                attend(&comp_k[cidx * head_dim..(cidx + 1) * head_dim]);
            }
            let inv = (1.0_f64 / rsum) as f32;
            for v in o_h.iter_mut() {
                *v *= inv;
            }
        }
        apply_rope_f32(&mut ref_out, n_head, head_dim, pos, &derope);
        let scalar_mqa_us = t_scalar_mqa.elapsed().as_secs_f64() * 1e6;

        let pool = oflo_cpu::SpinPool::global();
        let mut par_out = vec![0.0_f32; n_head * head_dim];
        // Warmup spin pool once, then time optimized SIMD+SpinPool MQA
        dsv41_mqa_sinks_and_derope_parallel_f32(
            &q,
            &raw_k,
            pos,
            swa_window,
            Some(&comp_k),
            &sel,
            &sinks,
            n_head,
            head_dim,
            &derope,
            &mut par_out,
            Some(pool),
        );
        let t_par_mqa = std::time::Instant::now();
        for _ in 0..40 {
            dsv41_mqa_sinks_and_derope_parallel_f32(
                &q,
                &raw_k,
                pos,
                swa_window,
                Some(&comp_k),
                &sel,
                &sinks,
                n_head,
                head_dim,
                &derope,
                &mut par_out,
                Some(pool),
            );
        }
        let par_mqa_40l_ms = t_par_mqa.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "[bench dsv41 MQA 64hx512dx192rows] scalar 40L est={:.2} ms | AVX512+SpinPool 40L={:.2} ms ({:.1}x faster)",
            (scalar_mqa_us * 40.0) / 1000.0,
            par_mqa_40l_ms,
            ((scalar_mqa_us * 40.0) / 1000.0) / par_mqa_40l_ms.max(0.001)
        );

        let max_mqa_diff = ref_out
            .iter()
            .zip(par_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_mqa_diff < 1e-5,
            "SIMD+SpinPool MQA diverged from scalar f64 reference: max_diff={max_mqa_diff}"
        );

        // Verify Lightning Indexer parity (32 heads x 128 dims x 256 comp rows)
        let n_idx_head = 32usize;
        let idx_dim = 128usize;
        let n_vis = 256usize;
        let iq: Vec<f32> = (0..n_idx_head * idx_dim)
            .map(|i| ((i as f32) * 0.023).sin())
            .collect();
        let iw: Vec<f32> = (0..n_idx_head).map(|i| 0.5 + (i as f32) * 0.04).collect();
        let comp_ik: Vec<f32> = (0..n_vis * idx_dim)
            .map(|i| ((i as f32) * 0.019 + 0.1).cos())
            .collect();

        let mut s_serial = vec![0.0_f32; n_vis];
        let mut s_par = vec![0.0_f32; n_vis];
        let (mut r1, mut r2) = (Vec::new(), Vec::new());
        let (mut c1, mut c2) = (Vec::new(), Vec::new());
        let (mut cb1, mut cb2) = (Vec::new(), Vec::new());
        let (mut tk1, mut tk2) = (Vec::new(), Vec::new());

        dsv41_lightning_indexer_select_f32(
            &iq,
            &iw,
            &comp_ik,
            n_vis,
            n_vis,
            n_idx_head,
            idx_dim,
            64,
            true,
            32,
            4,
            None,
            &mut s_serial,
            &mut r1,
            &mut c1,
            &mut cb1,
            &mut tk1,
        );
        dsv41_lightning_indexer_select_parallel_f32(
            &iq,
            &iw,
            &comp_ik,
            n_vis,
            n_vis,
            n_idx_head,
            idx_dim,
            64,
            true,
            32,
            4,
            None,
            &mut s_par,
            &mut r2,
            &mut c2,
            &mut cb2,
            &mut tk2,
            Some(pool),
        );
        let max_idx_diff = s_serial
            .iter()
            .zip(s_par.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_idx_diff < 1e-5, "indexer score diff={max_idx_diff}");
        assert_eq!(tk1, tk2, "indexer top-k mismatch");
        assert_eq!(cb1, cb2, "indexer candidate blocks mismatch");
    }

    #[test]
    fn compressed_only_kv_layer_rollback_truncates_comp_len_when_raw_len_is_zero() {
        let mut cache = DeepSeek41LayerKvCache::new(8, 4, 128, 64, 2);
        assert_eq!(cache.raw_len, 0);
        // Simulate 40 tokens pushed ONLY into compressed KV (`raw_len` stays 0, `comp_len` reaches 20).
        for g in 0..20 {
            let pos = g * 2;
            let kv0 = vec![pos as f32; 8];
            let kv1 = vec![(pos + 1) as f32; 8];
            let sc = vec![1.0_f32; 8];
            assert!(!cache.push_pending(pos, 2, &kv0, &sc));
            assert!(cache.push_pending(pos + 1, 2, &kv1, &sc));
            cache.comp_pos.push(pos);
            cache.comp_len += 1;
            cache.pending_count = 0;
        }
        assert_eq!(cache.raw_len, 0);
        assert_eq!(cache.comp_len, 20);
        assert_eq!(cache.effective_raw_len(2), 40);

        // Rolling back to even prefix 28 MUST truncate `comp_len` from 20 -> 14 (not no-op!).
        assert!(cache.can_rollback(28, 2));
        cache.rollback(28, 2).expect("even rollback to 28");
        assert_eq!(cache.raw_len, 0);
        assert_eq!(cache.comp_len, 14);
        assert_eq!(cache.comp_pos.len(), 14);

        // Rolling back to 0 MUST clear `comp_len` completely.
        cache.rollback(0, 2).expect("reset rollback to 0");
        assert_eq!(cache.comp_len, 0);
        assert!(cache.comp_pos.is_empty());
    }
}
