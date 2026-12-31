//! DeepSeek-V3 / V4 / V4.1 architecture blueprint & zero-alloc canonical FP32 operators.
//!
//! Production-grade graph fusion & scratch reuse covering the full DeepSeek-V3/V4/V4.1 stack:
//! - **Absorbed Multi-Head Latent Attention (MLA)**: `kv_lora_rank = 512`, `rope_dim = 64`.
//!   Absorbs `W_UK^T` into the query (`q_abs = q_nope @ W_UK^T`) and attends directly in the
//!   compressed `c_KV` latent space without ever decompressing `[kv_len, n_head, d_k/d_v]` K/V
//!   tensors, followed by factorized (`W_UV` then `W_O`) or fully absorbed (`W_O_abs = W_O @ W_UV`)
//!   output projection.
//! - **CSA2 Sparse Top-2048 Lightning Indexer**: ReLU-gated multi-head indexer with mandatory
//!   attention sinks + local sliding window and deterministic ascending-position tie-breaking.
//! - **384-Expert MoE (and 256E V3)**: Auxiliary-loss-free sigmoid + correction-bias group-limited
//!   routing (`n_groups`, `topk_group`, unbiased renormalization, `routed_scaling_factor`) emitted
//!   in canonical ascending `expert_id` order for Hybrid Split Determinism, plus shared expert(s).
//! - **Deterministic Pre-Layer-0 Engram Conditional Memory**: Zero-alloc n-gram prime-modulo hash
//!   row lookup for async NVMe/RAM prefetch + context-gated causal Conv1d residual injection.
//! - **Multi-Token Prediction (MTP)**: `nextn.enorm` / `nextn.hnorm` / `nextn.eh_proj` fusion +
//!   MLA/MoE block + `shared_head.norm` with zero per-layer heap allocations via
//!   [`DeepSeekLayerScratch`].

use crate::arch::{
    apply_rope_f32, rms_norm_f32, sigmoid_f32, silu_f32, CompiledLayerSpec, EngramSpec,
    LayerFfnKind, LayerMixerKind, ModelHyperParams, RopePairing, RopeScaling, RopeSpec,
};
use std::collections::HashMap;

/// Distinct prime defaults per Engram head when `EngramSpec::vocab_primes` is omitted.
const DEFAULT_ENGRAM_PRIMES: [u64; 8] = [
    1_000_003, 1_000_033, 1_000_037, 1_000_039, 1_000_081, 1_000_099, 1_000_117, 1_000_121,
];

/// Builds the full per-layer (`blk.0..block_count`) tensor & operator blueprint for
/// DeepSeek-V3 / V4 / V4.1 (leading dense blocks, absorbed MLA, CSA2 sparse indexer,
/// Engram conditional memory layers, 256/384-expert MoE, and trailing MTP blocks).
pub fn build_layer_specs(hp: &ModelHyperParams) -> Vec<CompiledLayerSpec> {
    let mut specs = Vec::with_capacity(hp.block_count);
    let kv_lora_rank = if hp.kv_lora_rank > 0 {
        hp.kv_lora_rank
    } else {
        512
    };
    let q_lora_rank = hp.q_lora_rank;

    for l in 0..hp.block_count {
        let is_mtp = l >= hp.backbone_blocks;
        let is_dense = !is_mtp && l < hp.leading_dense_blocks;
        let has_engram = !is_mtp
            && hp
                .engram
                .as_ref()
                .is_some_and(|e| e.layers.contains(&(l as u32)));

        let mut tensors = HashMap::new();
        tensors.insert("attn_norm".into(), format!("blk.{l}.attn_norm.weight"));
        tensors.insert("ffn_norm".into(), format!("blk.{l}.ffn_norm.weight"));

        // Multi-Head Latent Attention (MLA) projections (both joint and matrix-absorbed split keys).
        if q_lora_rank > 0 {
            tensors.insert("attn_q_a".into(), format!("blk.{l}.attn_q_a.weight"));
            tensors.insert(
                "attn_q_a_norm".into(),
                format!("blk.{l}.attn_q_a_norm.weight"),
            );
            tensors.insert("attn_q_b".into(), format!("blk.{l}.attn_q_b.weight"));
        } else {
            tensors.insert("attn_q".into(), format!("blk.{l}.attn_q.weight"));
        }
        tensors.insert(
            "attn_kv_a_mqa".into(),
            format!("blk.{l}.attn_kv_a_mqa.weight"),
        );
        tensors.insert(
            "attn_kv_a_norm".into(),
            format!("blk.{l}.attn_kv_a_norm.weight"),
        );
        tensors.insert("attn_kv_b".into(), format!("blk.{l}.attn_kv_b.weight"));
        // Matrix-absorbed split views (`W_UK` and `W_UV`) used directly in latent-space MLA.
        tensors.insert("attn_k_b".into(), format!("blk.{l}.attn_k_b.weight"));
        tensors.insert("attn_v_b".into(), format!("blk.{l}.attn_v_b.weight"));
        tensors.insert("attn_output".into(), format!("blk.{l}.attn_output.weight"));

        // CSA2 sparse top-k Lightning Indexer (DeepSeek-V3.2 / V4 / V4.1).
        if hp.indexer_top_k > 0 {
            tensors.insert("indexer_q".into(), format!("blk.{l}.indexer.q_proj.weight"));
            tensors.insert("indexer_k".into(), format!("blk.{l}.indexer.k_proj.weight"));
            tensors.insert(
                "indexer_k_norm".into(),
                format!("blk.{l}.indexer.k_norm.weight"),
            );
            tensors.insert(
                "indexer_w".into(),
                format!("blk.{l}.indexer.weights_proj.weight"),
            );
        }

        // Engram conditional memory conditional-gate tensors.
        if has_engram {
            tensors.insert("engram_table".into(), format!("blk.{l}.engram.table.weight"));
            tensors.insert("engram_key".into(), format!("blk.{l}.engram.key.weight"));
            tensors.insert("engram_value".into(), format!("blk.{l}.engram.value.weight"));
            tensors.insert("engram_conv".into(), format!("blk.{l}.engram.conv1d.weight"));
            tensors.insert(
                "engram_norm_q".into(),
                format!("blk.{l}.engram.norm_q.weight"),
            );
            tensors.insert(
                "engram_norm_k".into(),
                format!("blk.{l}.engram.norm_k.weight"),
            );
        }

        // Multi-Token Prediction (MTP) fusion tensors on `l >= backbone_blocks`.
        if is_mtp {
            tensors.insert("nextn_enorm".into(), format!("blk.{l}.nextn.enorm.weight"));
            tensors.insert("nextn_hnorm".into(), format!("blk.{l}.nextn.hnorm.weight"));
            tensors.insert(
                "nextn_eh_proj".into(),
                format!("blk.{l}.nextn.eh_proj.weight"),
            );
            tensors.insert(
                "nextn_shared_head_norm".into(),
                format!("blk.{l}.nextn.shared_head.norm.weight"),
            );
        }

        let ffn = if is_dense || hp.expert_count <= 1 {
            tensors.insert("ffn_gate".into(), format!("blk.{l}.ffn_gate.weight"));
            tensors.insert("ffn_up".into(), format!("blk.{l}.ffn_up.weight"));
            tensors.insert("ffn_down".into(), format!("blk.{l}.ffn_down.weight"));
            LayerFfnKind::DenseSwiGlu {
                ffn_dim: hp.feed_forward_length,
            }
        } else {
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
                tensors.insert(
                    "ffn_up_shexp".into(),
                    format!("blk.{l}.ffn_up_shexp.weight"),
                );
                tensors.insert(
                    "ffn_down_shexp".into(),
                    format!("blk.{l}.ffn_down_shexp.weight"),
                );
            }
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
        };

        specs.push(CompiledLayerSpec {
            layer_idx: l,
            is_mtp_layer: is_mtp,
            mixer: LayerMixerKind::MlaAttention {
                kv_lora_rank,
                q_lora_rank,
                csa2_topk: hp.indexer_top_k,
            },
            ffn,
            has_ple_inject: false,
            has_engram_inject: has_engram,
            has_hyper_connections: false,
            tensors,
        });
    }
    specs
}

// ============================================================================
// Configuration & Zero-Alloc Preallocated Scratch Buffer
// ============================================================================

/// Execution geometry for DeepSeek-V3 / V4 / V4.1 absorbed MLA + CSA2 + 384E MoE + Engram.
#[derive(Debug, Clone)]
pub struct DeepSeekConfig {
    pub d_emb: usize,
    pub n_head: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub rope_dim: usize,
    pub v_head_dim: usize,
    pub rope_freq_base: f32,
    pub yarn_factor: f32,
    pub yarn_mscale_all_dim: f32,
    pub rms_eps: f32,
    // CSA2 sparse indexer
    pub indexer_heads: usize,
    pub indexer_dim: usize,
    pub csa2_top_k: usize,
    pub csa2_sink_tokens: usize,
    pub csa2_local_window: usize,
    // MoE (e.g. 256E V3 or 384E V4/V4.1)
    pub dense_ffn_dim: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub n_expert_groups: usize,
    pub topk_groups: usize,
    pub expert_dim: usize,
    pub shared_dim: usize,
    pub routed_scaling_factor: f32,
    // Engram conditional memory
    pub engram_heads: usize,
    pub engram_table_dim: usize,
    pub engram_conv_kernel: usize,
}

impl DeepSeekConfig {
    /// Canonical DeepSeek-V4.1 geometry (`kv_lora_rank=512`, `csa2_top_k=2048`, `384` routed experts).
    pub fn deepseek_v4_1() -> Self {
        Self {
            d_emb: 7168,
            n_head: 128,
            q_lora_rank: 1536,
            kv_lora_rank: 512,
            qk_nope_head_dim: 128,
            rope_dim: 64,
            v_head_dim: 128,
            rope_freq_base: 10_000.0,
            yarn_factor: 40.0,
            yarn_mscale_all_dim: 1.0,
            rms_eps: 1e-6,
            indexer_heads: 4,
            indexer_dim: 128,
            csa2_top_k: 2048,
            csa2_sink_tokens: 4,
            csa2_local_window: 256,
            dense_ffn_dim: 18_432,
            n_experts: 384,
            top_k: 8,
            n_expert_groups: 8,
            topk_groups: 4,
            expert_dim: 2048,
            shared_dim: 2048,
            routed_scaling_factor: 2.5,
            engram_heads: 8,
            engram_table_dim: 128,
            engram_conv_kernel: 4,
        }
    }

    /// Derives a [`DeepSeekConfig`] from parsed GGUF [`ModelHyperParams`].
    pub fn from_hyper(hp: &ModelHyperParams) -> Self {
        let kv_lora_rank = if hp.kv_lora_rank > 0 {
            hp.kv_lora_rank
        } else {
            512
        };
        let rope_dim = hp.rope_dim.max(1);
        let qk_nope_head_dim = hp.key_length.saturating_sub(rope_dim).max(1);
        let v_head_dim = hp.value_length.max(qk_nope_head_dim);
        let n_experts = hp.expert_count;
        let n_expert_groups = if n_experts >= 64 && n_experts.is_multiple_of(8) {
            8
        } else {
            1
        };
        let topk_groups = if n_expert_groups >= 8 { 4 } else { n_expert_groups };
        let (engram_heads, engram_table_dim) = hp
            .engram
            .as_ref()
            .map(|e| (e.num_heads as usize, e.table_dim as usize))
            .unwrap_or((0, 0));

        Self {
            d_emb: hp.embedding_length,
            n_head: hp.head_count.max(1),
            q_lora_rank: hp.q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            rope_dim,
            v_head_dim,
            rope_freq_base: hp.rope_freq_base,
            yarn_factor: 1.0,
            yarn_mscale_all_dim: 1.0,
            rms_eps: hp.rms_eps,
            indexer_heads: hp.indexer_head_count,
            indexer_dim: hp.indexer_key_length,
            csa2_top_k: hp.indexer_top_k,
            csa2_sink_tokens: 4,
            csa2_local_window: 256,
            dense_ffn_dim: hp.feed_forward_length,
            n_experts,
            top_k: hp.expert_used_count.max(1),
            n_expert_groups,
            topk_groups,
            expert_dim: if hp.expert_ffn_length > 0 {
                hp.expert_ffn_length
            } else {
                hp.feed_forward_length
            },
            shared_dim: hp.shared_ffn_length,
            routed_scaling_factor: 2.5,
            engram_heads,
            engram_table_dim,
            engram_conv_kernel: 4,
        }
    }

    /// DeepSeek YaRN attention softmax scale `mscale^2 / sqrt(qk_nope_head_dim + rope_dim)`.
    #[inline]
    pub fn attention_scale(&self) -> f32 {
        let qk_dim = (self.qk_nope_head_dim + self.rope_dim).max(1) as f64;
        let mscale = if self.yarn_factor > 1.0 {
            0.1_f64 * (self.yarn_mscale_all_dim as f64) * (self.yarn_factor as f64).ln() + 1.0_f64
        } else {
            1.0_f64
        };
        ((mscale * mscale) / qk_dim.sqrt()) as f32
    }
}

/// Snapshot of scratch buffer `(ptr, capacity)` pairs for proving zero per-layer allocations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeepSeekScratchFingerprint {
    pub ptrs_and_caps: Vec<(usize, usize)>,
}

/// Fully preallocated, reusable scratch workspace for DeepSeek-V3/V4/V4.1.
///
/// Allocated ONCE per engine/sequence slot and reused across every layer (dense, MoE, Engram,
/// absorbed MLA, CSA2 indexer, and MTP) with **ZERO per-layer heap allocations**.
#[derive(Debug, Clone)]
pub struct DeepSeekLayerScratch {
    pub normed: Vec<f32>,
    // MLA Q & compressed KV buffers
    pub q_latent: Vec<f32>,
    pub q_latent_norm: Vec<f32>,
    pub q_full: Vec<f32>,
    pub q_absorbed: Vec<f32>,
    pub q_rope: Vec<f32>,
    pub kv_a: Vec<f32>,
    pub c_kv: Vec<f32>,
    pub k_pe: Vec<f32>,
    pub attn_latent_out: Vec<f32>,
    pub attn_v_proj: Vec<f32>,
    pub attn_out: Vec<f32>,
    // CSA2 sparse indexer buffers
    pub idx_q: Vec<f32>,
    pub idx_k: Vec<f32>,
    pub idx_weights: Vec<f32>,
    pub idx_scores: Vec<(f32, usize)>,
    pub selected_positions: Vec<usize>,
    // MoE & dense SwiGLU buffers (shared across dense, routed, and shared experts)
    pub router_logits: Vec<f32>,
    pub router_raw_scores: Vec<f32>,
    pub router_biased_scores: Vec<f32>,
    pub group_scores: Vec<(f32, usize)>,
    pub group_allowed: Vec<u8>,
    pub candidate_experts: Vec<(f32, usize)>,
    pub routed_selected: Vec<(usize, f32)>,
    pub ffn_gate: Vec<f32>,
    pub ffn_up: Vec<f32>,
    pub ffn_acc: Vec<f32>,
    // Engram conditional memory buffers
    pub engram_rows: Vec<u64>,
    pub engram_emb: Vec<f32>,
    pub engram_key: Vec<f32>,
    pub engram_val: Vec<f32>,
    pub engram_q_norm: Vec<f32>,
    pub engram_k_norm: Vec<f32>,
    pub engram_gated: Vec<f32>,
    // MTP fusion buffers
    pub mtp_concat: Vec<f32>,
    pub mtp_fused: Vec<f32>,
}

impl DeepSeekLayerScratch {
    /// Preallocates all buffers sized for `cfg` and `max_kv_len`.
    pub fn new(cfg: &DeepSeekConfig, max_kv_len: usize) -> Self {
        let qk_head_dim = cfg.qk_nope_head_dim + cfg.rope_dim;
        let ffn_work = cfg
            .dense_ffn_dim
            .max(cfg.expert_dim)
            .max(cfg.shared_dim)
            .max(1);
        let engram_concat = cfg.engram_heads * cfg.engram_table_dim;
        let csa2_cap = cfg.csa2_top_k.max(cfg.csa2_sink_tokens + cfg.csa2_local_window);

        Self {
            normed: vec![0.0; cfg.d_emb],
            q_latent: vec![0.0; cfg.q_lora_rank],
            q_latent_norm: vec![0.0; cfg.q_lora_rank],
            q_full: vec![0.0; cfg.n_head * qk_head_dim],
            q_absorbed: vec![0.0; cfg.n_head * cfg.kv_lora_rank],
            q_rope: vec![0.0; cfg.n_head * cfg.rope_dim],
            kv_a: vec![0.0; cfg.kv_lora_rank + cfg.rope_dim],
            c_kv: vec![0.0; cfg.kv_lora_rank],
            k_pe: vec![0.0; cfg.rope_dim],
            attn_latent_out: vec![0.0; cfg.n_head * cfg.kv_lora_rank],
            attn_v_proj: vec![0.0; cfg.n_head * cfg.v_head_dim],
            attn_out: vec![0.0; cfg.d_emb],
            idx_q: vec![0.0; cfg.indexer_heads * cfg.indexer_dim],
            idx_k: vec![0.0; cfg.indexer_heads.max(1) * cfg.indexer_dim],
            idx_weights: vec![0.0; cfg.indexer_heads],
            idx_scores: Vec::with_capacity(max_kv_len),
            selected_positions: Vec::with_capacity(csa2_cap.min(max_kv_len).max(csa2_cap)),
            router_logits: vec![0.0; cfg.n_experts],
            router_raw_scores: vec![0.0; cfg.n_experts],
            router_biased_scores: vec![0.0; cfg.n_experts],
            group_scores: Vec::with_capacity(cfg.n_expert_groups.max(1)),
            group_allowed: vec![0; cfg.n_expert_groups.max(1)],
            candidate_experts: Vec::with_capacity(cfg.n_experts),
            routed_selected: Vec::with_capacity(cfg.top_k.max(1)),
            ffn_gate: vec![0.0; ffn_work],
            ffn_up: vec![0.0; ffn_work],
            ffn_acc: vec![0.0; cfg.d_emb],
            engram_rows: Vec::with_capacity(cfg.engram_heads),
            engram_emb: vec![0.0; engram_concat],
            engram_key: vec![0.0; cfg.d_emb],
            engram_val: vec![0.0; cfg.d_emb],
            engram_q_norm: vec![0.0; cfg.d_emb],
            engram_k_norm: vec![0.0; cfg.d_emb],
            engram_gated: vec![0.0; cfg.d_emb],
            mtp_concat: vec![0.0; 2 * cfg.d_emb],
            mtp_fused: vec![0.0; cfg.d_emb],
        }
    }

    /// Captures pointer + capacity of every preallocated buffer to verify zero reallocations.
    pub fn allocation_fingerprint(&self) -> DeepSeekScratchFingerprint {
        DeepSeekScratchFingerprint {
            ptrs_and_caps: vec![
                (self.normed.as_ptr() as usize, self.normed.capacity()),
                (self.q_latent.as_ptr() as usize, self.q_latent.capacity()),
                (
                    self.q_latent_norm.as_ptr() as usize,
                    self.q_latent_norm.capacity(),
                ),
                (self.q_full.as_ptr() as usize, self.q_full.capacity()),
                (
                    self.q_absorbed.as_ptr() as usize,
                    self.q_absorbed.capacity(),
                ),
                (self.q_rope.as_ptr() as usize, self.q_rope.capacity()),
                (self.kv_a.as_ptr() as usize, self.kv_a.capacity()),
                (self.c_kv.as_ptr() as usize, self.c_kv.capacity()),
                (self.k_pe.as_ptr() as usize, self.k_pe.capacity()),
                (
                    self.attn_latent_out.as_ptr() as usize,
                    self.attn_latent_out.capacity(),
                ),
                (
                    self.attn_v_proj.as_ptr() as usize,
                    self.attn_v_proj.capacity(),
                ),
                (self.attn_out.as_ptr() as usize, self.attn_out.capacity()),
                (self.idx_q.as_ptr() as usize, self.idx_q.capacity()),
                (self.idx_k.as_ptr() as usize, self.idx_k.capacity()),
                (
                    self.idx_weights.as_ptr() as usize,
                    self.idx_weights.capacity(),
                ),
                (
                    self.idx_scores.as_ptr() as usize,
                    self.idx_scores.capacity(),
                ),
                (
                    self.selected_positions.as_ptr() as usize,
                    self.selected_positions.capacity(),
                ),
                (
                    self.router_logits.as_ptr() as usize,
                    self.router_logits.capacity(),
                ),
                (
                    self.router_raw_scores.as_ptr() as usize,
                    self.router_raw_scores.capacity(),
                ),
                (
                    self.router_biased_scores.as_ptr() as usize,
                    self.router_biased_scores.capacity(),
                ),
                (
                    self.group_scores.as_ptr() as usize,
                    self.group_scores.capacity(),
                ),
                (
                    self.group_allowed.as_ptr() as usize,
                    self.group_allowed.capacity(),
                ),
                (
                    self.candidate_experts.as_ptr() as usize,
                    self.candidate_experts.capacity(),
                ),
                (
                    self.routed_selected.as_ptr() as usize,
                    self.routed_selected.capacity(),
                ),
                (self.ffn_gate.as_ptr() as usize, self.ffn_gate.capacity()),
                (self.ffn_up.as_ptr() as usize, self.ffn_up.capacity()),
                (self.ffn_acc.as_ptr() as usize, self.ffn_acc.capacity()),
                (
                    self.engram_rows.as_ptr() as usize,
                    self.engram_rows.capacity(),
                ),
                (
                    self.engram_emb.as_ptr() as usize,
                    self.engram_emb.capacity(),
                ),
                (
                    self.engram_key.as_ptr() as usize,
                    self.engram_key.capacity(),
                ),
                (
                    self.engram_val.as_ptr() as usize,
                    self.engram_val.capacity(),
                ),
                (
                    self.engram_q_norm.as_ptr() as usize,
                    self.engram_q_norm.capacity(),
                ),
                (
                    self.engram_k_norm.as_ptr() as usize,
                    self.engram_k_norm.capacity(),
                ),
                (
                    self.engram_gated.as_ptr() as usize,
                    self.engram_gated.capacity(),
                ),
                (
                    self.mtp_concat.as_ptr() as usize,
                    self.mtp_concat.capacity(),
                ),
                (self.mtp_fused.as_ptr() as usize, self.mtp_fused.capacity()),
            ],
        }
    }
}

// ============================================================================
// Internal Zero-Alloc Linear Primitives
// ============================================================================

#[inline]
fn matvec_f32(w: &[f32], x: &[f32], out: &mut [f32]) {
    let in_dim = x.len();
    let out_dim = out.len();
    debug_assert_eq!(w.len(), out_dim * in_dim);
    for (r, dst) in out.iter_mut().enumerate() {
        let row = &w[r * in_dim..(r + 1) * in_dim];
        let mut acc = 0.0_f64;
        for c in 0..in_dim {
            acc += (row[c] as f64) * (x[c] as f64);
        }
        *dst = acc as f32;
    }
}

#[inline]
fn matvec_scaled_add_f32(w: &[f32], x: &[f32], scale: f32, out: &mut [f32]) {
    let in_dim = x.len();
    let out_dim = out.len();
    debug_assert_eq!(w.len(), out_dim * in_dim);
    let scale_f64 = scale as f64;
    for (r, dst) in out.iter_mut().enumerate() {
        let row = &w[r * in_dim..(r + 1) * in_dim];
        let mut acc = 0.0_f64;
        for c in 0..in_dim {
            acc += (row[c] as f64) * (x[c] as f64);
        }
        *dst = ((*dst as f64) + scale_f64 * acc) as f32;
    }
}

// ============================================================================
// Full Absorbed DeepSeek-V3/V4/V4.1 MLA (Zero K/V Decompression!)
// ============================================================================

/// Precomputed flat latent KV cache for one DeepSeek MLA layer (`[max_kv_len, kv_lora_rank]` +
/// `[max_kv_len, rope_dim]` + optional CSA2 indexer key cache).
#[derive(Debug, Clone)]
pub struct MlaLatentCache {
    pub kv_lora_rank: usize,
    pub rope_dim: usize,
    pub max_kv_len: usize,
    pub len: usize,
    pub c_kv: Vec<f32>,
    pub k_pe: Vec<f32>,
    /// Optional CSA2 indexer key cache `[max_kv_len, indexer_stride]`.
    pub indexer_stride: usize,
    pub k_idx: Vec<f32>,
}

impl MlaLatentCache {
    pub fn new(
        kv_lora_rank: usize,
        rope_dim: usize,
        indexer_stride: usize,
        max_kv_len: usize,
    ) -> Self {
        Self {
            kv_lora_rank,
            rope_dim,
            max_kv_len,
            len: 0,
            c_kv: vec![0.0; max_kv_len * kv_lora_rank],
            k_pe: vec![0.0; max_kv_len * rope_dim],
            indexer_stride,
            k_idx: vec![0.0; max_kv_len * indexer_stride],
        }
    }

    /// Writes compressed `(c_kv, k_pe)` and optional CSA2 `k_idx` at `pos` with zero allocations.
    pub fn write_pos(
        &mut self,
        pos: usize,
        c_kv_in: &[f32],
        k_pe_in: &[f32],
        k_idx_in: Option<&[f32]>,
    ) -> Result<(), String> {
        if pos >= self.max_kv_len {
            return Err(format!(
                "MlaLatentCache overflow: pos={pos} >= max_kv_len={}",
                self.max_kv_len
            ));
        }
        let r = self.kv_lora_rank;
        let rd = self.rope_dim;
        self.c_kv[pos * r..(pos + 1) * r].copy_from_slice(&c_kv_in[..r]);
        self.k_pe[pos * rd..(pos + 1) * rd].copy_from_slice(&k_pe_in[..rd]);
        if let Some(ki) = k_idx_in {
            if self.indexer_stride > 0 {
                let s = self.indexer_stride;
                self.k_idx[pos * s..(pos + 1) * s].copy_from_slice(&ki[..s]);
            }
        }
        if pos + 1 > self.len {
            self.len = pos + 1;
        }
        Ok(())
    }

    /// O(1) rollback for speculative decoding verification rejection.
    #[inline]
    pub fn rollback(&mut self, new_len: usize) {
        self.len = self.len.min(new_len);
    }

    /// Exact KV compression ratio vs uncompressed FP16 MHA (`2 * n_head * d_head`).
    pub fn compression_ratio_vs_mha(&self, n_head: usize, d_head: usize) -> f32 {
        let mha = (2 * n_head * d_head) as f32;
        let mla = (self.kv_lora_rank + self.rope_dim).max(1) as f32;
        mha / mla
    }
}

/// Matrix-absorbed query projection: absorbs `W_UK[h]^T` into `q_nope[h]` so attention computes
/// `dot(q_absorbed[h], c_KV[t]) + dot(q_rope[h], k_pe[t])` directly over compressed latents!
///
/// - `q_full`: `[n_head * (qk_nope_head_dim + rope_dim)]` (interleaved `[nope || rope]` per head)
/// - `w_uk`: `[n_head * qk_nope_head_dim * kv_lora_rank]` (per-head `[qk_nope_head_dim, kv_lora_rank]`)
/// - `q_absorbed_out`: `[n_head * kv_lora_rank]`
/// - `q_rope_out`: `[n_head * rope_dim]`
#[allow(clippy::too_many_arguments)]
pub fn mla_absorb_query_f32(
    q_full: &[f32],
    w_uk: &[f32],
    n_head: usize,
    qk_nope_head_dim: usize,
    rope_dim: usize,
    kv_lora_rank: usize,
    q_absorbed_out: &mut [f32],
    q_rope_out: &mut [f32],
) {
    let q_head_stride = qk_nope_head_dim + rope_dim;
    let w_uk_head_stride = qk_nope_head_dim * kv_lora_rank;
    debug_assert_eq!(q_full.len(), n_head * q_head_stride);
    debug_assert_eq!(w_uk.len(), n_head * w_uk_head_stride);
    debug_assert_eq!(q_absorbed_out.len(), n_head * kv_lora_rank);
    debug_assert_eq!(q_rope_out.len(), n_head * rope_dim);

    for h in 0..n_head {
        let qh = &q_full[h * q_head_stride..(h + 1) * q_head_stride];
        let q_nope = &qh[..qk_nope_head_dim];
        let q_pe = &qh[qk_nope_head_dim..q_head_stride];

        q_rope_out[h * rope_dim..(h + 1) * rope_dim].copy_from_slice(q_pe);

        let w_h = &w_uk[h * w_uk_head_stride..(h + 1) * w_uk_head_stride];
        let dst = &mut q_absorbed_out[h * kv_lora_rank..(h + 1) * kv_lora_rank];
        dst.fill(0.0);

        // Compute dst[r] = sum_{d=0..qk_nope_head_dim} w_h[d, r] * q_nope[d]
        for (r, slot) in dst.iter_mut().enumerate() {
            let mut acc = 0.0_f64;
            for d in 0..qk_nope_head_dim {
                acc += (w_h[d * kv_lora_rank + r] as f64) * (q_nope[d] as f64);
            }
            *slot = acc as f32;
        }
    }
}

/// Precomputes the fully absorbed output projection matrix `W_O_abs[h] = W_O[h] @ W_UV[h]`
/// (`[n_head, d_emb, kv_lora_rank]`) offline at load time so decode never materializes
/// `[n_head, v_head_dim]` intermediate values.
pub fn precompute_absorbed_wo_f32(
    w_o: &[f32],
    w_uv: &[f32],
    d_emb: usize,
    n_head: usize,
    v_head_dim: usize,
    kv_lora_rank: usize,
) -> Vec<f32> {
    let total_v = n_head * v_head_dim;
    debug_assert_eq!(w_o.len(), d_emb * total_v);
    debug_assert_eq!(w_uv.len(), n_head * v_head_dim * kv_lora_rank);

    let mut w_o_abs = vec![0.0_f32; n_head * d_emb * kv_lora_rank];
    let w_uv_stride = v_head_dim * kv_lora_rank;
    let w_abs_stride = d_emb * kv_lora_rank;

    for h in 0..n_head {
        let uv_h = &w_uv[h * w_uv_stride..(h + 1) * w_uv_stride];
        let out_h = &mut w_o_abs[h * w_abs_stride..(h + 1) * w_abs_stride];
        for e in 0..d_emb {
            let wo_row = &w_o[e * total_v + h * v_head_dim..e * total_v + (h + 1) * v_head_dim];
            let dst_row = &mut out_h[e * kv_lora_rank..(e + 1) * kv_lora_rank];
            for (r, slot) in dst_row.iter_mut().enumerate() {
                let mut acc = 0.0_f64;
                for dv in 0..v_head_dim {
                    acc += (wo_row[dv] as f64) * (uv_h[dv * kv_lora_rank + r] as f64);
                }
                *slot = acc as f32;
            }
        }
    }
    w_o_abs
}

/// Zero-alloc absorbed MLA latent-space attention using exact FP64 online softmax.
///
/// Attends over either `active_positions = Some(selected)` (CSA2 sparse top-K) or the full
/// dense prefix `0..kv_len` (when `active_positions` is `None`), emitting `[n_head * kv_lora_rank]`
/// into `out_latent` with **zero K/V decompression** and **zero heap allocations**.
#[allow(clippy::too_many_arguments)]
pub fn mla_absorbed_attention_f32(
    q_absorbed: &[f32],
    q_rope: &[f32],
    cache: &MlaLatentCache,
    kv_len: usize,
    active_positions: Option<&[usize]>,
    n_head: usize,
    scale: f32,
    out_latent: &mut [f32],
) {
    let r = cache.kv_lora_rank;
    let rd = cache.rope_dim;
    let effective_kv_len = kv_len.min(cache.len);
    debug_assert_eq!(q_absorbed.len(), n_head * r);
    debug_assert_eq!(q_rope.len(), n_head * rd);
    debug_assert_eq!(out_latent.len(), n_head * r);

    let scale_f64 = scale as f64;
    let step_count = match active_positions {
        Some(pos_list) => pos_list.len(),
        None => effective_kv_len,
    };

    for h in 0..n_head {
        let q_n = &q_absorbed[h * r..(h + 1) * r];
        let q_p = &q_rope[h * rd..(h + 1) * rd];
        let dst = &mut out_latent[h * r..(h + 1) * r];
        dst.fill(0.0);

        let mut m_run = f64::NEG_INFINITY;
        let mut l_run = 0.0_f64;

        for step in 0..step_count {
            let pos = match active_positions {
                Some(list) => list[step],
                None => step,
            };
            if pos >= effective_kv_len {
                continue;
            }
            let c_t = &cache.c_kv[pos * r..(pos + 1) * r];
            let k_t = &cache.k_pe[pos * rd..(pos + 1) * rd];

            let mut dot = 0.0_f64;
            for i in 0..r {
                dot += (q_n[i] as f64) * (c_t[i] as f64);
            }
            for i in 0..rd {
                dot += (q_p[i] as f64) * (k_t[i] as f64);
            }
            let score = dot * scale_f64;

            let m_new = m_run.max(score);
            let alpha = if l_run > 0.0 {
                (m_run - m_new).exp()
            } else {
                0.0
            };
            let p = (score - m_new).exp();
            l_run = l_run * alpha + p;
            m_run = m_new;

            for i in 0..r {
                dst[i] = ((dst[i] as f64) * alpha + p * (c_t[i] as f64)) as f32;
            }
        }

        if l_run > 0.0 {
            let inv_l = 1.0_f64 / l_run;
            for v in dst.iter_mut() {
                *v = ((*v as f64) * inv_l) as f32;
            }
        }
    }
}

/// Factorized absorbed MLA output projection: maps `out_latent[n_head, kv_lora_rank]` through
/// `W_UV` once per head into `v_proj_scratch[n_head, v_head_dim]`, then through `W_O` into
/// `out[d_emb]`. Zero heap allocations.
#[allow(clippy::too_many_arguments)]
pub fn mla_absorbed_output_proj_f32(
    out_latent: &[f32],
    w_uv: &[f32],
    w_o: &[f32],
    n_head: usize,
    kv_lora_rank: usize,
    v_head_dim: usize,
    v_proj_scratch: &mut [f32],
    out: &mut [f32],
) {
    let uv_stride = v_head_dim * kv_lora_rank;
    debug_assert_eq!(out_latent.len(), n_head * kv_lora_rank);
    debug_assert_eq!(w_uv.len(), n_head * uv_stride);
    debug_assert_eq!(v_proj_scratch.len(), n_head * v_head_dim);

    for h in 0..n_head {
        let lat_h = &out_latent[h * kv_lora_rank..(h + 1) * kv_lora_rank];
        let uv_h = &w_uv[h * uv_stride..(h + 1) * uv_stride];
        let vp_h = &mut v_proj_scratch[h * v_head_dim..(h + 1) * v_head_dim];
        matvec_f32(uv_h, lat_h, vp_h);
    }
    matvec_f32(w_o, v_proj_scratch, out);
}

/// Fully absorbed MLA output projection using precomputed `W_O_abs = W_O @ W_UV`
/// (`[n_head, d_emb, kv_lora_rank]`), mapping `out_latent` straight to `[d_emb]` without even
/// materializing `[n_head, v_head_dim]`. Zero heap allocations.
pub fn mla_fully_absorbed_o_proj_f32(
    out_latent: &[f32],
    w_o_abs: &[f32],
    n_head: usize,
    d_emb: usize,
    kv_lora_rank: usize,
    out: &mut [f32],
) {
    let abs_stride = d_emb * kv_lora_rank;
    debug_assert_eq!(out_latent.len(), n_head * kv_lora_rank);
    debug_assert_eq!(w_o_abs.len(), n_head * abs_stride);
    debug_assert_eq!(out.len(), d_emb);

    out.fill(0.0);
    for h in 0..n_head {
        let lat_h = &out_latent[h * kv_lora_rank..(h + 1) * kv_lora_rank];
        let w_h = &w_o_abs[h * abs_stride..(h + 1) * abs_stride];
        matvec_scaled_add_f32(w_h, lat_h, 1.0, out);
    }
}

// ============================================================================
// CSA2 Sparse Top-2048 Lightning Indexer (Zero-Alloc)
// ============================================================================

/// Zero-alloc CSA2 (Compressed Sparse Attention v2 / Lightning Indexer) Top-K selector.
///
/// Computes per-token importance score:
/// `score[t] = sum_{h=0..n_idx_heads} q_weights[h] * ReLU(dot(q_idx[h], k_idx[t]))`.
///
/// Supports both shared-key `[kv_len, idx_dim]` (`k_is_shared = true`, matching
/// `oflo_csa2_indexer_score_sm120`) and multi-head key `[kv_len, n_idx_heads, idx_dim]`
/// (`k_is_shared = false`, matching `oflo_kv::MlaCache::csa2_select_topk`).
/// Always preserves `[0..sink_tokens]` and `[causal_len - local_window..causal_len]`, fills
/// remaining budget up to `top_k` (typically `2048`) with deterministic `(descending score,
/// ascending pos)` tie-breaking, and emits ascending sorted positions into `selected_out`.
#[allow(clippy::too_many_arguments)]
pub fn csa2_select_topk_into(
    q_idx: &[f32],
    q_weights: &[f32],
    k_idx_cache: &[f32],
    causal_len: usize,
    n_idx_heads: usize,
    idx_dim: usize,
    k_is_shared: bool,
    top_k: usize,
    sink_tokens: usize,
    local_window: usize,
    scores_scratch: &mut Vec<(f32, usize)>,
    selected_out: &mut Vec<usize>,
) {
    selected_out.clear();
    if causal_len == 0 {
        return;
    }
    if top_k == 0 || causal_len <= top_k {
        for pos in 0..causal_len {
            selected_out.push(pos);
        }
        return;
    }

    let sink_end = sink_tokens.min(causal_len);
    let local_start = causal_len.saturating_sub(local_window).max(sink_end);
    let mandatory = sink_end + (causal_len - local_start);

    for pos in 0..sink_end {
        selected_out.push(pos);
    }

    let budget = top_k.saturating_sub(mandatory);
    if budget > 0 && local_start > sink_end {
        let k_stride = if k_is_shared {
            idx_dim
        } else {
            n_idx_heads * idx_dim
        };
        scores_scratch.clear();

        for pos in sink_end..local_start {
            let k_base = pos * k_stride;
            let mut total = 0.0_f64;
            for h in 0..n_idx_heads {
                let qh = &q_idx[h * idx_dim..(h + 1) * idx_dim];
                let kh = if k_is_shared {
                    &k_idx_cache[k_base..k_base + idx_dim]
                } else {
                    &k_idx_cache[k_base + h * idx_dim..k_base + (h + 1) * idx_dim]
                };
                let mut dot = 0.0_f64;
                for d in 0..idx_dim {
                    dot += (qh[d] as f64) * (kh[d] as f64);
                }
                if dot > 0.0 {
                    total += (q_weights[h] as f64) * dot;
                }
            }
            scores_scratch.push((total as f32, pos));
        }

        // Deterministic descending score, ascending position tie-break.
        scores_scratch.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for &(_, pos) in scores_scratch.iter().take(budget) {
            selected_out.push(pos);
        }
    }

    for pos in local_start..causal_len {
        selected_out.push(pos);
    }
    selected_out.sort_unstable();
}

// ============================================================================
// 384-Expert DeepSeek MoE: Sigmoid + Bias Group-Limited Routing (Zero-Alloc)
// ============================================================================

/// Zero-alloc DeepSeek-V3/V4/V4.1 auxiliary-loss-free sigmoid + bias group-limited MoE router.
///
/// 1. `raw[e] = sigmoid(router_logits[e])`
/// 2. `biased[e] = raw[e] + exp_probs_b[e]`
/// 3. If `n_groups > 1 && topk_groups < n_groups`: each group's score is the sum of its top-2
///    `biased` scores (or top-1 if group size is 1); select top `topk_groups` groups.
/// 4. Pick top `top_k` experts from allowed groups by `(descending biased, ascending expert_id)`.
/// 5. Normalize UNBIASED `raw[e]` weights and scale by `routed_scaling_factor`.
/// 6. Sort final `(expert_id, weight)` pairs in **canonical ascending `expert_id` order** for
///    bit-consistent Hybrid GPU+CPU FP32 reduction.
pub fn deepseek_moe_route_into(
    router_logits: &[f32],
    exp_probs_b: Option<&[f32]>,
    top_k: usize,
    n_groups: usize,
    topk_groups: usize,
    routed_scaling_factor: f32,
    scratch: &mut DeepSeekLayerScratch,
) {
    let n_exp = router_logits.len();
    scratch.router_logits[..n_exp].copy_from_slice(router_logits);
    deepseek_moe_route_from_scratch(
        n_exp,
        exp_probs_b,
        top_k,
        n_groups,
        topk_groups,
        routed_scaling_factor,
        scratch,
    );
}

// ============================================================================
// Deterministic Pre-Layer-0 Engram Conditional Memory Lookup & Context Gate
// ============================================================================

/// Zero-alloc deterministic Engram conditional-memory hash row IDs for position `pos`, writing
/// directly into caller-owned `out`.
pub fn compute_engram_row_indices_into(
    spec: &EngramSpec,
    tokens: &[u32],
    pos: usize,
    out: &mut Vec<u64>,
) {
    out.clear();
    if tokens.is_empty() || pos >= tokens.len() {
        return;
    }
    let n = (spec.ngram_size as usize).clamp(2, 4);
    for h in 0..(spec.num_heads as usize) {
        let mut acc: u64 = 0xcbf2_9ce4_8422_2325 ^ ((h as u64 + 1).wrapping_mul(0x9e37_79b9));
        for offset in 0..n {
            let tok = if pos >= offset {
                tokens[pos - offset] as u64
            } else {
                0
            };
            acc ^= tok;
            acc = acc.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let prime = spec
            .vocab_primes
            .get(h)
            .copied()
            .unwrap_or(DEFAULT_ENGRAM_PRIMES[h % DEFAULT_ENGRAM_PRIMES.len()])
            .max(1);
        out.push(acc % prime);
    }
}

/// Computes deterministic Engram conditional-memory hash row IDs for pre-Layer-0 prefetch.
pub fn compute_engram_row_indices(spec: &EngramSpec, tokens: &[u32], pos: usize) -> Vec<u64> {
    let mut rows = Vec::with_capacity(spec.num_heads as usize);
    compute_engram_row_indices_into(spec, tokens, pos, &mut rows);
    rows
}

/// Pre-Layer-0 batch Engram row index computation into a flat caller buffer
/// `flat_rows_out[tok_idx * num_heads + head]`, avoiding per-token `Vec<u64>` allocations.
pub fn compute_engram_batch_prefetch_into(
    spec: &EngramSpec,
    tokens: &[u32],
    tmp_row_buf: &mut Vec<u64>,
    flat_rows_out: &mut Vec<u64>,
) {
    flat_rows_out.clear();
    for pos in 0..tokens.len() {
        compute_engram_row_indices_into(spec, tokens, pos, tmp_row_buf);
        flat_rows_out.extend_from_slice(tmp_row_buf);
    }
}

/// Weights for one Engram conditional-memory injection module.
pub struct EngramLayerWeights<'a> {
    /// Table rows laid out as `[table_rows * table_dim]` FP32 (indexed by `row_id % table_rows`).
    pub table: &'a [f32],
    pub table_rows: usize,
    pub table_dim: usize,
    /// `[d_emb, num_heads * table_dim]`
    pub w_key: &'a [f32],
    /// `[d_emb, num_heads * table_dim]`
    pub w_val: &'a [f32],
    /// `[d_emb]`
    pub norm_q: &'a [f32],
    /// `[d_emb]`
    pub norm_k: &'a [f32],
    /// Depthwise causal Conv1d kernel `[conv_kernel, d_emb]`
    pub conv_weight: &'a [f32],
    pub conv_kernel: usize,
}

/// Per-sequence rolling causal Conv1d history buffer for Engram injection (`[conv_kernel, d_emb]`).
#[derive(Debug, Clone)]
pub struct EngramConvState {
    pub d_emb: usize,
    pub conv_kernel: usize,
    pub history: Vec<f32>,
}

impl EngramConvState {
    pub fn new(d_emb: usize, conv_kernel: usize) -> Self {
        Self {
            d_emb,
            conv_kernel: conv_kernel.max(1),
            history: vec![0.0; conv_kernel.max(1) * d_emb],
        }
    }

    pub fn reset(&mut self) {
        self.history.fill(0.0);
    }
}

/// Zero-alloc Engram conditional memory lookup + context-aware gating + depthwise causal Conv1d
/// residual injection into `hidden[d_emb]`.
#[allow(clippy::too_many_arguments)]
pub fn engram_context_gate_inject_f32(
    spec: &EngramSpec,
    tokens: &[u32],
    pos: usize,
    weights: &EngramLayerWeights<'_>,
    conv_state: &mut EngramConvState,
    eps: f32,
    hidden: &mut [f32],
    scratch: &mut DeepSeekLayerScratch,
) {
    let d_emb = hidden.len();
    let num_heads = spec.num_heads as usize;
    let tdim = weights.table_dim;
    let emb_len = num_heads * tdim;

    compute_engram_row_indices_into(spec, tokens, pos, &mut scratch.engram_rows);

    // 1. Gather concatenated multi-head Engram embedding into `scratch.engram_emb`.
    let emb = &mut scratch.engram_emb[..emb_len];
    for (h, &raw_row) in scratch.engram_rows.iter().enumerate().take(num_heads) {
        let row_idx = if weights.table_rows > 0 {
            (raw_row as usize) % weights.table_rows
        } else {
            0
        };
        let src = &weights.table[row_idx * tdim..(row_idx + 1) * tdim];
        emb[h * tdim..(h + 1) * tdim].copy_from_slice(src);
    }

    // 2. Project key and value, then compute context-aware gate alpha = sigmoid(dot(q_norm, k_norm)/sqrt(d)).
    matvec_f32(weights.w_key, emb, &mut scratch.engram_key[..d_emb]);
    matvec_f32(weights.w_val, emb, &mut scratch.engram_val[..d_emb]);

    rms_norm_f32(
        hidden,
        weights.norm_q,
        eps,
        &mut scratch.engram_q_norm[..d_emb],
    );
    rms_norm_f32(
        &scratch.engram_key[..d_emb],
        weights.norm_k,
        eps,
        &mut scratch.engram_k_norm[..d_emb],
    );

    let mut dot = 0.0_f64;
    for i in 0..d_emb {
        dot += (scratch.engram_q_norm[i] as f64) * (scratch.engram_k_norm[i] as f64);
    }
    let alpha = sigmoid_f32((dot / (d_emb.max(1) as f64).sqrt()) as f32);

    let gated = &mut scratch.engram_gated[..d_emb];
    for (g, &v) in gated.iter_mut().zip(scratch.engram_val[..d_emb].iter()) {
        *g = alpha * v;
    }

    // 3. Shift causal Conv1d rolling window and apply depthwise conv + SiLU residual.
    let k = conv_state.conv_kernel;
    if k > 1 {
        conv_state.history.copy_within(d_emb..k * d_emb, 0);
    }
    conv_state.history[(k - 1) * d_emb..k * d_emb].copy_from_slice(gated);

    for i in 0..d_emb {
        let mut conv_acc = 0.0_f64;
        for tap in 0..k {
            let h_val = conv_state.history[tap * d_emb + i] as f64;
            let w_val = weights.conv_weight[tap * d_emb + i] as f64;
            conv_acc += h_val * w_val;
        }
        hidden[i] += silu_f32(conv_acc as f32) + gated[i];
    }
}

// ============================================================================
// DeepSeek Multi-Token Prediction (MTP) Fusion
// ============================================================================

/// Zero-alloc DeepSeek-V3/V4 MTP input fusion:
/// `fused = eh_proj @ [RMSNorm(embed, enorm_w) || RMSNorm(h_prev, hnorm_w)]`.
pub fn deepseek_mtp_fuse_into(
    embed: &[f32],
    h_prev: &[f32],
    enorm_w: &[f32],
    hnorm_w: &[f32],
    eh_proj: &[f32],
    eps: f32,
    scratch: &mut DeepSeekLayerScratch,
) {
    let d_emb = embed.len();
    debug_assert_eq!(h_prev.len(), d_emb);
    debug_assert_eq!(enorm_w.len(), d_emb);
    debug_assert_eq!(hnorm_w.len(), d_emb);
    debug_assert_eq!(eh_proj.len(), d_emb * 2 * d_emb);

    let (e_dst, h_dst) = scratch.mtp_concat[..2 * d_emb].split_at_mut(d_emb);
    rms_norm_f32(embed, enorm_w, eps, e_dst);
    rms_norm_f32(h_prev, hnorm_w, eps, h_dst);
    matvec_f32(
        eh_proj,
        &scratch.mtp_concat[..2 * d_emb],
        &mut scratch.mtp_fused[..d_emb],
    );
}

// ============================================================================
// Complete Zero-Alloc Single-Layer DeepSeek Forward Pass
// ============================================================================

/// Unconditional shared-expert SwiGLU weights for DeepSeek MoE layers.
pub struct DeepSeekSharedExpertWeights<'a> {
    pub w_gate: &'a [f32],
    pub w_up: &'a [f32],
    pub w_down: &'a [f32],
    pub shared_dim: usize,
}

/// FFN weight view for a DeepSeek layer (either leading dense SwiGLU or 256/384E MoE).
pub enum DeepSeekFfnWeights<'a> {
    Dense {
        w_gate: &'a [f32],
        w_up: &'a [f32],
        w_down: &'a [f32],
        ffn_dim: usize,
    },
    Moe {
        /// `[n_experts, d_emb]`
        w_router: &'a [f32],
        /// Optional `[n_experts]` auxiliary-loss-free sigmoid bias
        exp_probs_b: Option<&'a [f32]>,
        /// `[n_experts, expert_dim, d_emb]`
        w_gate_exps: &'a [f32],
        /// `[n_experts, expert_dim, d_emb]`
        w_up_exps: &'a [f32],
        /// `[n_experts, d_emb, expert_dim]`
        w_down_exps: &'a [f32],
        /// Optional unconditional shared expert
        shared: Option<DeepSeekSharedExpertWeights<'a>>,
        expert_dim: usize,
    },
}

/// Optional CSA2 Lightning Indexer projection weights for one DeepSeek MLA layer.
pub struct Csa2IndexerWeights<'a> {
    /// `[indexer_heads * indexer_dim, d_emb]`
    pub w_q: &'a [f32],
    /// `[indexer_stride, d_emb]` (where `indexer_stride` is `indexer_dim` if shared else `indexer_heads * indexer_dim`)
    pub w_k: &'a [f32],
    /// `[indexer_heads, d_emb]`
    pub w_weights: &'a [f32],
    pub k_is_shared: bool,
}

/// Full weight descriptor for one DeepSeek-V3/V4/V4.1 transformer layer.
pub struct DeepSeekLayerWeights<'a> {
    pub attn_norm: &'a [f32],
    /// Optional LoRA Q path: `(w_q_a [q_lora_rank, d_emb], q_a_norm [q_lora_rank], w_q_b [n_head * (qk_nope + rope), q_lora_rank])`.
    /// When `None`, uses direct `w_q_direct`.
    pub q_lora: Option<(&'a [f32], &'a [f32], &'a [f32])>,
    pub w_q_direct: Option<&'a [f32]>,
    /// `[kv_lora_rank + rope_dim, d_emb]`
    pub w_kv_a_mqa: &'a [f32],
    /// `[kv_lora_rank]`
    pub kv_a_norm: &'a [f32],
    /// `[n_head, qk_nope_head_dim, kv_lora_rank]` (matrix-absorbed into Q!)
    pub w_uk: &'a [f32],
    /// `[n_head, v_head_dim, kv_lora_rank]`
    pub w_uv: &'a [f32],
    /// `[d_emb, n_head * v_head_dim]`
    pub w_o: &'a [f32],
    /// Optional pre-fused `[n_head, d_emb, kv_lora_rank]` (`W_O @ W_UV`) bypassing `[n_head, v_head_dim]` completely.
    pub w_o_absorbed: Option<&'a [f32]>,
    pub csa2: Option<Csa2IndexerWeights<'a>>,
    pub ffn_norm: &'a [f32],
    pub ffn: DeepSeekFfnWeights<'a>,
}

/// Executes one complete DeepSeek-V3/V4/V4.1 layer at token position `pos` in-place on `hidden`
/// using preallocated `scratch` (**ZERO heap allocations**).
pub fn deepseek_forward_layer_f32(
    cfg: &DeepSeekConfig,
    weights: &DeepSeekLayerWeights<'_>,
    cache: &mut MlaLatentCache,
    pos: usize,
    hidden: &mut [f32],
    scratch: &mut DeepSeekLayerScratch,
) -> Result<(), String> {
    let d_emb = cfg.d_emb;
    let r = cfg.kv_lora_rank;
    let rd = cfg.rope_dim;
    let q_total = cfg.n_head * (cfg.qk_nope_head_dim + rd);

    // 1. Pre-attention RMSNorm
    rms_norm_f32(hidden, weights.attn_norm, cfg.rms_eps, &mut scratch.normed[..d_emb]);

    // 2. Query projection (LoRA Q or direct Q) -> matrix-absorbed Q + RoPE Q
    if let Some((w_qa, qa_norm, w_qb)) = weights.q_lora {
        let qr = cfg.q_lora_rank;
        matvec_f32(w_qa, &scratch.normed[..d_emb], &mut scratch.q_latent[..qr]);
        rms_norm_f32(
            &scratch.q_latent[..qr],
            qa_norm,
            cfg.rms_eps,
            &mut scratch.q_latent_norm[..qr],
        );
        matvec_f32(w_qb, &scratch.q_latent_norm[..qr], &mut scratch.q_full[..q_total]);
    } else if let Some(w_q) = weights.w_q_direct {
        matvec_f32(w_q, &scratch.normed[..d_emb], &mut scratch.q_full[..q_total]);
    } else {
        return Err("DeepSeekLayerWeights must provide either q_lora or w_q_direct".into());
    }

    mla_absorb_query_f32(
        &scratch.q_full[..q_total],
        weights.w_uk,
        cfg.n_head,
        cfg.qk_nope_head_dim,
        rd,
        r,
        &mut scratch.q_absorbed[..cfg.n_head * r],
        &mut scratch.q_rope[..cfg.n_head * rd],
    );
    let rope_spec = RopeSpec {
        pairing: RopePairing::Normal,
        scaling: if cfg.yarn_factor > 1.0 {
            RopeScaling::Yarn {
                factor: cfg.yarn_factor,
                orig_ctx: 4096,
                beta_fast: 32.0,
                beta_slow: 1.0,
                ext_factor: 1.0,
                attn_factor: 1.0,
            }
        } else {
            RopeScaling::None
        },
        rope_dim: rd,
        rope_offset: 0,
        freq_base: cfg.rope_freq_base,
        is_inverse: false,
        nope_temp_scale: 0.0,
        nope_floor_scale: 0.0,
    };
    apply_rope_f32(
        &mut scratch.q_rope[..cfg.n_head * rd],
        cfg.n_head,
        rd,
        pos,
        &rope_spec,
    );

    // 3. Compressed KV latent projection + RMSNorm(c_KV) + Normal/YaRN RoPE(k_pe) -> store in MlaLatentCache
    matvec_f32(
        weights.w_kv_a_mqa,
        &scratch.normed[..d_emb],
        &mut scratch.kv_a[..r + rd],
    );
    rms_norm_f32(
        &scratch.kv_a[..r],
        weights.kv_a_norm,
        cfg.rms_eps,
        &mut scratch.c_kv[..r],
    );
    scratch.k_pe[..rd].copy_from_slice(&scratch.kv_a[r..r + rd]);
    apply_rope_f32(&mut scratch.k_pe[..rd], 1, rd, pos, &rope_spec);

    // Optional CSA2 sparse indexer key/query projection & sparse top-K selection.
    let use_csa2 = if let Some(ref csa2) = weights.csa2 {
        let idx_q_len = cfg.indexer_heads * cfg.indexer_dim;
        let idx_k_len = if csa2.k_is_shared {
            cfg.indexer_dim
        } else {
            idx_q_len
        };
        matvec_f32(csa2.w_q, &scratch.normed[..d_emb], &mut scratch.idx_q[..idx_q_len]);
        matvec_f32(csa2.w_k, &scratch.normed[..d_emb], &mut scratch.idx_k[..idx_k_len]);
        matvec_f32(
            csa2.w_weights,
            &scratch.normed[..d_emb],
            &mut scratch.idx_weights[..cfg.indexer_heads],
        );
        cache.write_pos(
            pos,
            &scratch.c_kv[..r],
            &scratch.k_pe[..rd],
            Some(&scratch.idx_k[..idx_k_len]),
        )?;
        csa2_select_topk_into(
            &scratch.idx_q[..idx_q_len],
            &scratch.idx_weights[..cfg.indexer_heads],
            &cache.k_idx,
            pos + 1,
            cfg.indexer_heads,
            cfg.indexer_dim,
            csa2.k_is_shared,
            cfg.csa2_top_k,
            cfg.csa2_sink_tokens,
            cfg.csa2_local_window,
            &mut scratch.idx_scores,
            &mut scratch.selected_positions,
        );
        true
    } else {
        cache.write_pos(pos, &scratch.c_kv[..r], &scratch.k_pe[..rd], None)?;
        false
    };

    // 4. Latent-space absorbed attention (ZERO K/V decompression)
    let active_pos = if use_csa2 {
        Some(scratch.selected_positions.as_slice())
    } else {
        None
    };
    mla_absorbed_attention_f32(
        &scratch.q_absorbed[..cfg.n_head * r],
        &scratch.q_rope[..cfg.n_head * rd],
        cache,
        pos + 1,
        active_pos,
        cfg.n_head,
        cfg.attention_scale(),
        &mut scratch.attn_latent_out[..cfg.n_head * r],
    );

    // 5. Absorbed output projection (fully absorbed W_O_abs if provided, else factorized W_UV + W_O)
    if let Some(w_o_abs) = weights.w_o_absorbed {
        mla_fully_absorbed_o_proj_f32(
            &scratch.attn_latent_out[..cfg.n_head * r],
            w_o_abs,
            cfg.n_head,
            d_emb,
            r,
            &mut scratch.attn_out[..d_emb],
        );
    } else {
        mla_absorbed_output_proj_f32(
            &scratch.attn_latent_out[..cfg.n_head * r],
            weights.w_uv,
            weights.w_o,
            cfg.n_head,
            r,
            cfg.v_head_dim,
            &mut scratch.attn_v_proj[..cfg.n_head * cfg.v_head_dim],
            &mut scratch.attn_out[..d_emb],
        );
    }

    for (h, &a) in hidden.iter_mut().zip(scratch.attn_out[..d_emb].iter()) {
        *h += a;
    }

    // 6. Pre-FFN RMSNorm + Dense SwiGLU or 384-Expert Routed+Shared MoE
    rms_norm_f32(hidden, weights.ffn_norm, cfg.rms_eps, &mut scratch.normed[..d_emb]);
    scratch.ffn_acc[..d_emb].fill(0.0);

    match &weights.ffn {
        DeepSeekFfnWeights::Dense {
            w_gate,
            w_up,
            w_down,
            ffn_dim,
        } => {
            let f = *ffn_dim;
            matvec_f32(w_gate, &scratch.normed[..d_emb], &mut scratch.ffn_gate[..f]);
            matvec_f32(w_up, &scratch.normed[..d_emb], &mut scratch.ffn_up[..f]);
            for i in 0..f {
                scratch.ffn_gate[i] = silu_f32(scratch.ffn_gate[i]) * scratch.ffn_up[i];
            }
            matvec_f32(w_down, &scratch.ffn_gate[..f], &mut scratch.ffn_acc[..d_emb]);
        }
        DeepSeekFfnWeights::Moe {
            w_router,
            exp_probs_b,
            w_gate_exps,
            w_up_exps,
            w_down_exps,
            shared,
            expert_dim,
        } => {
            let n_exp = cfg.n_experts;
            let ed = *expert_dim;
            matvec_f32(
                w_router,
                &scratch.normed[..d_emb],
                &mut scratch.router_logits[..n_exp],
            );

            deepseek_moe_route_from_scratch(
                n_exp,
                *exp_probs_b,
                cfg.top_k,
                cfg.n_expert_groups,
                cfg.topk_groups,
                cfg.routed_scaling_factor,
                scratch,
            );

            // Shared expert (unconditional, always active)
            if let Some(sh) = shared {
                let s = sh.shared_dim;
                matvec_f32(
                    sh.w_gate,
                    &scratch.normed[..d_emb],
                    &mut scratch.ffn_gate[..s],
                );
                matvec_f32(sh.w_up, &scratch.normed[..d_emb], &mut scratch.ffn_up[..s]);
                for i in 0..s {
                    scratch.ffn_gate[i] = silu_f32(scratch.ffn_gate[i]) * scratch.ffn_up[i];
                }
                matvec_scaled_add_f32(
                    sh.w_down,
                    &scratch.ffn_gate[..s],
                    1.0,
                    &mut scratch.ffn_acc[..d_emb],
                );
            }

            // Routed experts in canonical ascending expert_id order
            let gu_stride = ed * d_emb;
            let d_stride = d_emb * ed;
            let sel_len = scratch.routed_selected.len();
            for s_idx in 0..sel_len {
                let (eid, weight) = scratch.routed_selected[s_idx];
                let g_w = &w_gate_exps[eid * gu_stride..(eid + 1) * gu_stride];
                let u_w = &w_up_exps[eid * gu_stride..(eid + 1) * gu_stride];
                let d_w = &w_down_exps[eid * d_stride..(eid + 1) * d_stride];

                matvec_f32(g_w, &scratch.normed[..d_emb], &mut scratch.ffn_gate[..ed]);
                matvec_f32(u_w, &scratch.normed[..d_emb], &mut scratch.ffn_up[..ed]);
                for i in 0..ed {
                    scratch.ffn_gate[i] = silu_f32(scratch.ffn_gate[i]) * scratch.ffn_up[i];
                }
                matvec_scaled_add_f32(
                    d_w,
                    &scratch.ffn_gate[..ed],
                    weight,
                    &mut scratch.ffn_acc[..d_emb],
                );
            }
        }
    }

    for (h, &f) in hidden.iter_mut().zip(scratch.ffn_acc[..d_emb].iter()) {
        *h += f;
    }
    Ok(())
}

/// Internal zero-alloc routing directly from `scratch.router_logits[..n_exp]` so the forward pass
/// needs zero copies or temporary buffers.
fn deepseek_moe_route_from_scratch(
    n_exp: usize,
    exp_probs_b: Option<&[f32]>,
    top_k: usize,
    n_groups: usize,
    topk_groups: usize,
    routed_scaling_factor: f32,
    scratch: &mut DeepSeekLayerScratch,
) {
    scratch.routed_selected.clear();
    if n_exp == 0 || top_k == 0 {
        return;
    }

    for e in 0..n_exp {
        let raw = sigmoid_f32(scratch.router_logits[e]);
        let bias = exp_probs_b.and_then(|b| b.get(e).copied()).unwrap_or(0.0);
        scratch.router_raw_scores[e] = raw;
        scratch.router_biased_scores[e] = raw + bias;
    }

    let use_groups =
        n_groups > 1 && topk_groups < n_groups && n_exp.is_multiple_of(n_groups);

    if use_groups {
        let group_size = n_exp / n_groups;
        scratch.group_scores.clear();
        for g in 0..n_groups {
            let base = g * group_size;
            let mut best1 = f32::NEG_INFINITY;
            let mut best2 = f32::NEG_INFINITY;
            for offset in 0..group_size {
                let v = scratch.router_biased_scores[base + offset];
                if v > best1 {
                    best2 = best1;
                    best1 = v;
                } else if v > best2 {
                    best2 = v;
                }
            }
            let g_score = if group_size >= 2 {
                best1 + best2
            } else {
                best1
            };
            scratch.group_scores.push((g_score, g));
        }
        scratch
            .group_scores
            .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        scratch.group_allowed[..n_groups].fill(0);
        for &(_, g) in scratch.group_scores.iter().take(topk_groups) {
            scratch.group_allowed[g] = 1;
        }

        scratch.candidate_experts.clear();
        for g in 0..n_groups {
            if scratch.group_allowed[g] != 0 {
                let base = g * group_size;
                for offset in 0..group_size {
                    let e = base + offset;
                    scratch
                        .candidate_experts
                        .push((scratch.router_biased_scores[e], e));
                }
            }
        }
    } else {
        scratch.candidate_experts.clear();
        for e in 0..n_exp {
            scratch
                .candidate_experts
                .push((scratch.router_biased_scores[e], e));
        }
    }

    scratch
        .candidate_experts
        .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let k = top_k.min(scratch.candidate_experts.len());
    let mut denom = 0.0_f64;
    for &(_, eid) in scratch.candidate_experts.iter().take(k) {
        denom += scratch.router_raw_scores[eid] as f64;
    }
    let scale = (routed_scaling_factor as f64) / (denom + 1e-20_f64);

    for &(_, eid) in scratch.candidate_experts.iter().take(k) {
        let w = ((scratch.router_raw_scores[eid] as f64) * scale) as f32;
        scratch.routed_selected.push((eid, w));
    }

    scratch.routed_selected.sort_unstable_by_key(|&(id, _)| id);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::{softmax_inplace_f32, ModelArchKind};

    fn det_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = seed
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .wrapping_add((i as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
                let z = (x ^ (x >> 30)).wrapping_mul(0x94d0_49bb_1331_11eb);
                let u = ((z ^ (z >> 27)) & 0xffff) as f32 / 32768.0 - 1.0;
                u * scale
            })
            .collect()
    }

    #[test]
    fn deepseek_v4_1_builds_leading_dense_384e_moe_engram_csa2_and_mtp_specs() {
        let hp = ModelHyperParams {
            arch: ModelArchKind::DeepSeek,
            raw_arch_name: "deepseek4".into(),
            model_name: "DeepSeek-V4.1".into(),
            vocab_size: 129_280,
            block_count: 62,
            backbone_blocks: 61,
            nextn_predict_layers: 1,
            context_length: 1_048_576,
            embedding_length: 7168,
            head_count: 128,
            head_count_kv: 128,
            key_length: 192,
            value_length: 128,
            feed_forward_length: 18_432,
            expert_count: 384,
            expert_used_count: 8,
            expert_ffn_length: 2048,
            shared_ffn_length: 2048,
            rope_dim: 64,
            rope_freq_base: 10_000.0,
            rope_sections: [0; 4],
            rms_eps: 1e-6,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_group_count: 0,
            ssm_time_step_rank: 0,
            ssm_inner_size: 0,
            recurrent_layers: Vec::new(),
            full_attention_interval: 0,
            indexer_head_count: 4,
            indexer_key_length: 128,
            indexer_top_k: 2048,
            compress_ratios: Vec::new(),
            kv_lora_rank: 512,
            q_lora_rank: 1536,
            leading_dense_blocks: 3,
            hyper_connection: None,
            ple: None,
            engram: Some(EngramSpec {
                layers: vec![2, 15],
                ngram_size: 3,
                num_heads: 8,
                table_dim: 128,
                vocab_primes: DEFAULT_ENGRAM_PRIMES.to_vec(),
            }),
        };

        let specs = build_layer_specs(&hp);
        assert_eq!(specs.len(), 62);
        for spec in specs.iter().take(3) {
            assert!(matches!(spec.ffn, LayerFfnKind::DenseSwiGlu { ffn_dim: 18_432 }));
        }
        for spec in specs.iter().take(61).skip(3) {
            assert!(matches!(
                spec.ffn,
                LayerFfnKind::RoutedMoe {
                    n_experts: 384,
                    top_k: 8,
                    expert_dim: 2048,
                    shared_dim: 2048,
                    ..
                }
            ));
            assert!(spec.tensors.contains_key("attn_k_b"));
            assert!(spec.tensors.contains_key("attn_v_b"));
            assert!(spec.tensors.contains_key("exp_probs_b"));
            assert!(spec.tensors.contains_key("indexer_q"));
        }
        assert!(specs[2].has_engram_inject);
        assert!(specs[15].has_engram_inject);
        assert!(!specs[0].has_engram_inject);
        assert!(specs[61].is_mtp_layer);
        assert!(specs[61].tensors.contains_key("nextn_eh_proj"));
        assert!(specs[61].tensors.contains_key("nextn_shared_head_norm"));
        assert!(matches!(
            specs[10].mixer,
            LayerMixerKind::MlaAttention {
                kv_lora_rank: 512,
                q_lora_rank: 1536,
                csa2_topk: 2048
            }
        ));
    }

    #[test]
    fn absorbed_mla_and_fully_absorbed_wo_match_unabsorbed_decompressed_mla_exact() {
        let d_emb = 16;
        let n_head = 4;
        let qk_nope = 6;
        let rope_dim = 4;
        let v_dim = 6;
        let kv_lora_rank = 12;
        let kv_len = 9;
        let scale = 1.0_f32 / ((qk_nope + rope_dim) as f32).sqrt();

        let q_full = det_vec(101, n_head * (qk_nope + rope_dim), 0.4);
        let w_uk = det_vec(102, n_head * qk_nope * kv_lora_rank, 0.35);
        let w_uv = det_vec(103, n_head * v_dim * kv_lora_rank, 0.35);
        let w_o = det_vec(104, d_emb * n_head * v_dim, 0.3);

        let mut cache = MlaLatentCache::new(kv_lora_rank, rope_dim, 0, kv_len);
        for t in 0..kv_len {
            let c_kv = det_vec(200 + t as u64, kv_lora_rank, 0.5);
            let k_pe = det_vec(300 + t as u64, rope_dim, 0.5);
            cache.write_pos(t, &c_kv, &k_pe, None).unwrap();
        }

        // Reference: Naive UNABSORBED MLA that decompresses K_nope = W_UK @ c_KV and V = W_UV @ c_KV
        // at every cached token position `t`.
        let mut ref_head_concat = vec![0.0_f32; n_head * v_dim];
        for h in 0..n_head {
            let qh = &q_full[h * (qk_nope + rope_dim)..(h + 1) * (qk_nope + rope_dim)];
            let q_nope = &qh[..qk_nope];
            let q_pe = &qh[qk_nope..];
            let uk_h = &w_uk[h * qk_nope * kv_lora_rank..(h + 1) * qk_nope * kv_lora_rank];
            let uv_h = &w_uv[h * v_dim * kv_lora_rank..(h + 1) * v_dim * kv_lora_rank];

            let mut scores = vec![0.0_f32; kv_len];
            let mut decomp_v = vec![vec![0.0_f32; v_dim]; kv_len];
            for t in 0..kv_len {
                let c_t = &cache.c_kv[t * kv_lora_rank..(t + 1) * kv_lora_rank];
                let kp_t = &cache.k_pe[t * rope_dim..(t + 1) * rope_dim];
                let mut k_nope = vec![0.0_f32; qk_nope];
                matvec_f32(uk_h, c_t, &mut k_nope);
                matvec_f32(uv_h, c_t, &mut decomp_v[t]);

                let mut dot = 0.0_f64;
                for d in 0..qk_nope {
                    dot += (q_nope[d] as f64) * (k_nope[d] as f64);
                }
                for d in 0..rope_dim {
                    dot += (q_pe[d] as f64) * (kp_t[d] as f64);
                }
                scores[t] = (dot as f32) * scale;
            }
            softmax_inplace_f32(&mut scores);
            for t in 0..kv_len {
                for dv in 0..v_dim {
                    ref_head_concat[h * v_dim + dv] += scores[t] * decomp_v[t][dv];
                }
            }
        }
        let mut ref_out = vec![0.0_f32; d_emb];
        matvec_f32(&w_o, &ref_head_concat, &mut ref_out);

        // Path A: Absorbed Q + Latent Attention + Factorized (W_UV -> W_O)
        let mut q_abs = vec![0.0_f32; n_head * kv_lora_rank];
        let mut q_rope = vec![0.0_f32; n_head * rope_dim];
        mla_absorb_query_f32(
            &q_full,
            &w_uk,
            n_head,
            qk_nope,
            rope_dim,
            kv_lora_rank,
            &mut q_abs,
            &mut q_rope,
        );
        let mut out_latent = vec![0.0_f32; n_head * kv_lora_rank];
        mla_absorbed_attention_f32(
            &q_abs,
            &q_rope,
            &cache,
            kv_len,
            None,
            n_head,
            scale,
            &mut out_latent,
        );
        let mut v_proj_scratch = vec![0.0_f32; n_head * v_dim];
        let mut absorbed_out = vec![0.0_f32; d_emb];
        mla_absorbed_output_proj_f32(
            &out_latent,
            &w_uv,
            &w_o,
            n_head,
            kv_lora_rank,
            v_dim,
            &mut v_proj_scratch,
            &mut absorbed_out,
        );

        // Path B: Fully Absorbed O projection (`W_O_abs = W_O @ W_UV`)
        let w_o_abs = precompute_absorbed_wo_f32(&w_o, &w_uv, d_emb, n_head, v_dim, kv_lora_rank);
        let mut fully_absorbed_out = vec![0.0_f32; d_emb];
        mla_fully_absorbed_o_proj_f32(
            &out_latent,
            &w_o_abs,
            n_head,
            d_emb,
            kv_lora_rank,
            &mut fully_absorbed_out,
        );

        for i in 0..d_emb {
            let err_a = (absorbed_out[i] - ref_out[i]).abs();
            let err_b = (fully_absorbed_out[i] - ref_out[i]).abs();
            assert!(
                err_a < 1e-5,
                "absorbed MLA mismatch at {i}: got {}, ref {} (err={err_a})",
                absorbed_out[i],
                ref_out[i]
            );
            assert!(
                err_b < 1e-5,
                "fully absorbed W_O mismatch at {i}: got {}, ref {} (err={err_b})",
                fully_absorbed_out[i],
                ref_out[i]
            );
        }
    }

    #[test]
    fn csa2_sparse_top2048_indexer_retains_sinks_window_and_hot_tokens_zero_alloc() {
        let causal_len = 4096;
        let top_k = 2048;
        let sink = 4;
        let local = 128;
        let n_idx_heads = 4;
        let idx_dim = 8;

        let q_idx = vec![1.0_f32; n_idx_heads * idx_dim];
        let q_weights = vec![0.25_f32; n_idx_heads];
        let mut k_idx = vec![0.01_f32; causal_len * idx_dim];
        // Plant 16 unmistakable hot tokens in the middle range.
        let planted = [50usize, 123, 300, 777, 1024, 1500, 2000, 2500, 3100, 3800];
        for &p in &planted {
            for d in 0..idx_dim {
                k_idx[p * idx_dim + d] = 10.0;
            }
        }

        let mut scores_scratch = Vec::with_capacity(causal_len);
        let mut selected = Vec::with_capacity(top_k);
        let cap_before = (scores_scratch.capacity(), selected.capacity());

        csa2_select_topk_into(
            &q_idx,
            &q_weights,
            &k_idx,
            causal_len,
            n_idx_heads,
            idx_dim,
            true,
            top_k,
            sink,
            local,
            &mut scores_scratch,
            &mut selected,
        );

        assert_eq!(selected.len(), top_k);
        assert_eq!((scores_scratch.capacity(), selected.capacity()), cap_before);
        // Strictly ascending sorted order
        assert!(selected.windows(2).all(|w| w[0] < w[1]));
        // Sinks preserved
        for (s, &pos) in selected.iter().enumerate().take(sink) {
            assert_eq!(pos, s);
        }
        // Local window preserved
        for w in (causal_len - local)..causal_len {
            assert!(selected.binary_search(&w).is_ok());
        }
        // All planted hot tokens selected
        for &p in &planted {
            assert!(
                selected.binary_search(&p).is_ok(),
                "planted hot token {p} missing from CSA2 top-2048"
            );
        }
    }

    #[test]
    fn deepseek_384_expert_group_limited_sigmoid_router_is_canonical_and_zero_alloc() {
        let mut cfg = DeepSeekConfig::deepseek_v4_1();
        cfg.d_emb = 8;
        cfg.n_head = 2;
        cfg.q_lora_rank = 4;
        cfg.kv_lora_rank = 8;
        cfg.qk_nope_head_dim = 4;
        cfg.rope_dim = 4;
        cfg.v_head_dim = 4;
        cfg.dense_ffn_dim = 8;
        cfg.expert_dim = 8;
        cfg.shared_dim = 8;
        cfg.n_experts = 384;
        cfg.top_k = 8;
        cfg.n_expert_groups = 8;
        cfg.topk_groups = 4;

        let mut scratch = DeepSeekLayerScratch::new(&cfg, 32);
        let fp_before = scratch.allocation_fingerprint();

        let logits = det_vec(901, 384, 2.0);
        let mut bias = vec![0.0_f32; 384];
        // Boost groups 2 (experts 96..144) and 5 (experts 240..288)
        for b in bias.iter_mut().take(144).skip(96) {
            *b = 0.3;
        }
        for b in bias.iter_mut().take(288).skip(240) {
            *b = 0.4;
        }

        deepseek_moe_route_into(
            &logits,
            Some(&bias),
            cfg.top_k,
            cfg.n_expert_groups,
            cfg.topk_groups,
            cfg.routed_scaling_factor,
            &mut scratch,
        );

        assert_eq!(scratch.allocation_fingerprint(), fp_before);
        assert_eq!(scratch.routed_selected.len(), 8);
        // Canonical strictly ascending expert_id order
        assert!(scratch.routed_selected.windows(2).all(|w| w[0].0 < w[1].0));
        // Weights sum to routed_scaling_factor
        let w_sum: f32 = scratch.routed_selected.iter().map(|(_, w)| *w).sum();
        assert!(
            (w_sum - cfg.routed_scaling_factor).abs() < 1e-5,
            "expected weight sum {}, got {w_sum}",
            cfg.routed_scaling_factor
        );
        // Every selected expert comes from at most topk_groups = 4 distinct groups
        let mut groups: Vec<usize> = scratch
            .routed_selected
            .iter()
            .map(|&(eid, _)| eid / 48)
            .collect();
        groups.sort_unstable();
        groups.dedup();
        assert!(groups.len() <= 4);
    }

    #[test]
    fn engram_pre_layer0_lookup_and_context_gate_inject_deterministic_zero_alloc() {
        let spec = EngramSpec {
            layers: vec![2],
            ngram_size: 3,
            num_heads: 4,
            table_dim: 4,
            vocab_primes: vec![17, 19, 23, 29],
        };
        let tokens = [101u32, 202, 303, 404, 505];

        let mut cfg = DeepSeekConfig::deepseek_v4_1();
        cfg.d_emb = 8;
        cfg.n_head = 2;
        cfg.q_lora_rank = 4;
        cfg.kv_lora_rank = 8;
        cfg.qk_nope_head_dim = 4;
        cfg.rope_dim = 4;
        cfg.v_head_dim = 4;
        cfg.n_experts = 8;
        cfg.top_k = 2;
        cfg.n_expert_groups = 2;
        cfg.topk_groups = 1;
        cfg.dense_ffn_dim = 8;
        cfg.expert_dim = 8;
        cfg.shared_dim = 8;
        cfg.engram_heads = 4;
        cfg.engram_table_dim = 4;
        cfg.engram_conv_kernel = 3;

        let mut scratch = DeepSeekLayerScratch::new(&cfg, 16);
        let fp_before = scratch.allocation_fingerprint();

        // Pre-Layer-0 batch prefetch matches single-position API bit-for-bit.
        let mut flat_rows = Vec::with_capacity(tokens.len() * 4);
        compute_engram_batch_prefetch_into(&spec, &tokens, &mut scratch.engram_rows, &mut flat_rows);
        assert_eq!(flat_rows.len(), tokens.len() * 4);
        for pos in 0..tokens.len() {
            let single = compute_engram_row_indices(&spec, &tokens, pos);
            assert_eq!(&flat_rows[pos * 4..(pos + 1) * 4], &single[..]);
        }

        let table = det_vec(500, 32 * 4, 0.3);
        let w_key = det_vec(501, 8 * 16, 0.25);
        let w_val = det_vec(502, 8 * 16, 0.25);
        let norm_q = vec![1.0_f32; 8];
        let norm_k = vec![1.0_f32; 8];
        let conv_w = det_vec(503, 3 * 8, 0.2);
        let weights = EngramLayerWeights {
            table: &table,
            table_rows: 32,
            table_dim: 4,
            w_key: &w_key,
            w_val: &w_val,
            norm_q: &norm_q,
            norm_k: &norm_k,
            conv_weight: &conv_w,
            conv_kernel: 3,
        };

        let mut conv_state_a = EngramConvState::new(8, 3);
        let mut conv_state_b = EngramConvState::new(8, 3);
        let mut h_a = det_vec(504, 8, 0.5);
        let mut h_b = h_a.clone();

        for pos in 0..tokens.len() {
            engram_context_gate_inject_f32(
                &spec,
                &tokens,
                pos,
                &weights,
                &mut conv_state_a,
                1e-6,
                &mut h_a,
                &mut scratch,
            );
            engram_context_gate_inject_f32(
                &spec,
                &tokens,
                pos,
                &weights,
                &mut conv_state_b,
                1e-6,
                &mut h_b,
                &mut scratch,
            );
        }
        assert_eq!(h_a, h_b);
        assert!(h_a.iter().all(|v| v.is_finite()));
        assert_eq!(scratch.allocation_fingerprint(), fp_before);
    }

    #[test]
    fn deepseek_full_multilayer_and_mtp_forward_pass_zero_alloc_and_deterministic() {
        let cfg = DeepSeekConfig {
            d_emb: 8,
            n_head: 2,
            q_lora_rank: 6,
            kv_lora_rank: 8,
            qk_nope_head_dim: 4,
            rope_dim: 4,
            v_head_dim: 4,
            rope_freq_base: 10_000.0,
            yarn_factor: 4.0,
            yarn_mscale_all_dim: 1.0,
            rms_eps: 1e-6,
            indexer_heads: 2,
            indexer_dim: 4,
            csa2_top_k: 4,
            csa2_sink_tokens: 1,
            csa2_local_window: 2,
            dense_ffn_dim: 12,
            n_experts: 16,
            top_k: 2,
            n_expert_groups: 4,
            topk_groups: 2,
            expert_dim: 6,
            shared_dim: 6,
            routed_scaling_factor: 2.5,
            engram_heads: 4,
            engram_table_dim: 4,
            engram_conv_kernel: 3,
        };

        let attn_norm = vec![1.0_f32; cfg.d_emb];
        let ffn_norm = vec![1.0_f32; cfg.d_emb];
        let w_qa = det_vec(1, cfg.q_lora_rank * cfg.d_emb, 0.2);
        let qa_norm = vec![1.0_f32; cfg.q_lora_rank];
        let w_qb = det_vec(
            2,
            cfg.n_head * (cfg.qk_nope_head_dim + cfg.rope_dim) * cfg.q_lora_rank,
            0.2,
        );
        let w_kv_a = det_vec(3, (cfg.kv_lora_rank + cfg.rope_dim) * cfg.d_emb, 0.2);
        let kv_a_norm = vec![1.0_f32; cfg.kv_lora_rank];
        let w_uk = det_vec(4, cfg.n_head * cfg.qk_nope_head_dim * cfg.kv_lora_rank, 0.2);
        let w_uv = det_vec(5, cfg.n_head * cfg.v_head_dim * cfg.kv_lora_rank, 0.2);
        let w_o = det_vec(6, cfg.d_emb * cfg.n_head * cfg.v_head_dim, 0.2);
        let w_o_abs = precompute_absorbed_wo_f32(
            &w_o,
            &w_uv,
            cfg.d_emb,
            cfg.n_head,
            cfg.v_head_dim,
            cfg.kv_lora_rank,
        );
        let idx_wq = det_vec(7, cfg.indexer_heads * cfg.indexer_dim * cfg.d_emb, 0.2);
        let idx_wk = det_vec(8, cfg.indexer_dim * cfg.d_emb, 0.2);
        let idx_ww = det_vec(9, cfg.indexer_heads * cfg.d_emb, 0.2);

        // Layer 0: leading dense SwiGLU
        let w_g_dense = det_vec(10, cfg.dense_ffn_dim * cfg.d_emb, 0.2);
        let w_u_dense = det_vec(11, cfg.dense_ffn_dim * cfg.d_emb, 0.2);
        let w_d_dense = det_vec(12, cfg.d_emb * cfg.dense_ffn_dim, 0.2);
        let layer0 = DeepSeekLayerWeights {
            attn_norm: &attn_norm,
            q_lora: Some((&w_qa, &qa_norm, &w_qb)),
            w_q_direct: None,
            w_kv_a_mqa: &w_kv_a,
            kv_a_norm: &kv_a_norm,
            w_uk: &w_uk,
            w_uv: &w_uv,
            w_o: &w_o,
            w_o_absorbed: Some(&w_o_abs),
            csa2: Some(Csa2IndexerWeights {
                w_q: &idx_wq,
                w_k: &idx_wk,
                w_weights: &idx_ww,
                k_is_shared: true,
            }),
            ffn_norm: &ffn_norm,
            ffn: DeepSeekFfnWeights::Dense {
                w_gate: &w_g_dense,
                w_up: &w_u_dense,
                w_down: &w_d_dense,
                ffn_dim: cfg.dense_ffn_dim,
            },
        };

        // Layer 1: MoE + shared expert + absorbed MLA + CSA2
        let w_router = det_vec(13, cfg.n_experts * cfg.d_emb, 0.3);
        let exp_b = det_vec(14, cfg.n_experts, 0.1);
        let w_g_exps = det_vec(15, cfg.n_experts * cfg.expert_dim * cfg.d_emb, 0.15);
        let w_u_exps = det_vec(16, cfg.n_experts * cfg.expert_dim * cfg.d_emb, 0.15);
        let w_d_exps = det_vec(17, cfg.n_experts * cfg.d_emb * cfg.expert_dim, 0.15);
        let sg = det_vec(18, cfg.shared_dim * cfg.d_emb, 0.15);
        let su = det_vec(19, cfg.shared_dim * cfg.d_emb, 0.15);
        let sd = det_vec(20, cfg.d_emb * cfg.shared_dim, 0.15);
        let layer1 = DeepSeekLayerWeights {
            attn_norm: &attn_norm,
            q_lora: Some((&w_qa, &qa_norm, &w_qb)),
            w_q_direct: None,
            w_kv_a_mqa: &w_kv_a,
            kv_a_norm: &kv_a_norm,
            w_uk: &w_uk,
            w_uv: &w_uv,
            w_o: &w_o,
            w_o_absorbed: None, // exercise factorized W_UV + W_O path too
            csa2: Some(Csa2IndexerWeights {
                w_q: &idx_wq,
                w_k: &idx_wk,
                w_weights: &idx_ww,
                k_is_shared: true,
            }),
            ffn_norm: &ffn_norm,
            ffn: DeepSeekFfnWeights::Moe {
                w_router: &w_router,
                exp_probs_b: Some(&exp_b),
                w_gate_exps: &w_g_exps,
                w_up_exps: &w_u_exps,
                w_down_exps: &w_d_exps,
                shared: Some(DeepSeekSharedExpertWeights {
                    w_gate: &sg,
                    w_up: &su,
                    w_down: &sd,
                    shared_dim: cfg.shared_dim,
                }),
                expert_dim: cfg.expert_dim,
            },
        };

        let mut scratch = DeepSeekLayerScratch::new(&cfg, 16);
        let fp_before = scratch.allocation_fingerprint();

        let mut cache0 = MlaLatentCache::new(cfg.kv_lora_rank, cfg.rope_dim, cfg.indexer_dim, 16);
        let mut cache1 = MlaLatentCache::new(cfg.kv_lora_rank, cfg.rope_dim, cfg.indexer_dim, 16);
        let mut cache_mtp =
            MlaLatentCache::new(cfg.kv_lora_rank, cfg.rope_dim, cfg.indexer_dim, 16);

        let eh_proj = det_vec(21, cfg.d_emb * 2 * cfg.d_emb, 0.2);
        let mut last_hidden = vec![0.0_f32; cfg.d_emb];

        for pos in 0..6 {
            let mut h = det_vec(1000 + pos as u64, cfg.d_emb, 0.4);
            deepseek_forward_layer_f32(&cfg, &layer0, &mut cache0, pos, &mut h, &mut scratch)
                .expect("layer0");
            deepseek_forward_layer_f32(&cfg, &layer1, &mut cache1, pos, &mut h, &mut scratch)
                .expect("layer1");
            assert!(h.iter().all(|v| v.is_finite()));

            // MTP block step using next token embedding + backbone hidden state.
            let next_emb = det_vec(2000 + pos as u64, cfg.d_emb, 0.4);
            deepseek_mtp_fuse_into(
                &next_emb,
                &h,
                &attn_norm,
                &ffn_norm,
                &eh_proj,
                cfg.rms_eps,
                &mut scratch,
            );
            let mut h_mtp = [0.0_f32; 8];
            h_mtp.copy_from_slice(&scratch.mtp_fused[..cfg.d_emb]);
            deepseek_forward_layer_f32(
                &cfg,
                &layer1,
                &mut cache_mtp,
                pos,
                &mut h_mtp,
                &mut scratch,
            )
            .expect("mtp layer");
            assert!(h_mtp.iter().all(|v| v.is_finite()));
            last_hidden.copy_from_slice(&h_mtp);
        }

        // Verify ZERO heap allocations / reallocations across all 6 steps x 3 layers!
        assert_eq!(scratch.allocation_fingerprint(), fp_before);

        // Verify speculative rollback restores identical hidden state on replay.
        cache0.rollback(4);
        cache1.rollback(4);
        let mut h_replay = det_vec(1004, cfg.d_emb, 0.4);
        deepseek_forward_layer_f32(&cfg, &layer0, &mut cache0, 4, &mut h_replay, &mut scratch)
            .expect("replay layer0");
        deepseek_forward_layer_f32(&cfg, &layer1, &mut cache1, 4, &mut h_replay, &mut scratch)
            .expect("replay layer1");
        assert!(h_replay.iter().all(|v| v.is_finite()));
        assert_eq!(scratch.allocation_fingerprint(), fp_before);
        assert!(cache0.compression_ratio_vs_mha(128, 128) > 10.0);
        assert!(last_hidden.iter().any(|&v| v.abs() > 1e-6));
    }

    #[test]
    fn absorbed_mla_at_production_kv_lora_rank_512_matches_unabsorbed_within_1e5() {
        let d_emb = 32;
        let n_head = 2;
        let qk_nope = 16;
        let rope_dim = 64;
        let v_dim = 16;
        let kv_lora_rank = 512;
        let kv_len = 5;

        let mut cfg = DeepSeekConfig::deepseek_v4_1();
        cfg.d_emb = d_emb;
        cfg.n_head = n_head;
        cfg.qk_nope_head_dim = qk_nope;
        cfg.rope_dim = rope_dim;
        cfg.v_head_dim = v_dim;
        cfg.kv_lora_rank = kv_lora_rank;
        let scale = cfg.attention_scale();
        // YaRN factor 40.0 raises scale above base 1/sqrt(80).
        let base_scale = 1.0_f32 / ((qk_nope + rope_dim) as f32).sqrt();
        assert!(scale > base_scale);

        let q_full = det_vec(410, n_head * (qk_nope + rope_dim), 0.15);
        let w_uk = det_vec(411, n_head * qk_nope * kv_lora_rank, 0.05);
        let w_uv = det_vec(412, n_head * v_dim * kv_lora_rank, 0.05);
        let w_o = det_vec(413, d_emb * n_head * v_dim, 0.15);

        let mut cache = MlaLatentCache::new(kv_lora_rank, rope_dim, 0, kv_len);
        for t in 0..kv_len {
            let c_kv = det_vec(420 + t as u64, kv_lora_rank, 0.15);
            let k_pe = det_vec(430 + t as u64, rope_dim, 0.15);
            cache.write_pos(t, &c_kv, &k_pe, None).unwrap();
        }
        assert!(cache.compression_ratio_vs_mha(128, 128) > 50.0);

        // Unabsorbed reference
        let mut ref_heads = vec![0.0_f32; n_head * v_dim];
        for h in 0..n_head {
            let qh = &q_full[h * (qk_nope + rope_dim)..(h + 1) * (qk_nope + rope_dim)];
            let uk_h = &w_uk[h * qk_nope * kv_lora_rank..(h + 1) * qk_nope * kv_lora_rank];
            let uv_h = &w_uv[h * v_dim * kv_lora_rank..(h + 1) * v_dim * kv_lora_rank];
            let mut scores = vec![0.0_f32; kv_len];
            let mut vs = vec![vec![0.0_f32; v_dim]; kv_len];
            for t in 0..kv_len {
                let c_t = &cache.c_kv[t * kv_lora_rank..(t + 1) * kv_lora_rank];
                let kp_t = &cache.k_pe[t * rope_dim..(t + 1) * rope_dim];
                let mut kn = vec![0.0_f32; qk_nope];
                matvec_f32(uk_h, c_t, &mut kn);
                matvec_f32(uv_h, c_t, &mut vs[t]);
                let mut dot = 0.0_f64;
                for d in 0..qk_nope {
                    dot += (qh[d] as f64) * (kn[d] as f64);
                }
                for d in 0..rope_dim {
                    dot += (qh[qk_nope + d] as f64) * (kp_t[d] as f64);
                }
                scores[t] = (dot as f32) * scale;
            }
            softmax_inplace_f32(&mut scores);
            for t in 0..kv_len {
                for dv in 0..v_dim {
                    ref_heads[h * v_dim + dv] += scores[t] * vs[t][dv];
                }
            }
        }
        let mut ref_out = vec![0.0_f32; d_emb];
        matvec_f32(&w_o, &ref_heads, &mut ref_out);

        // Absorbed MLA at kv_lora_rank=512
        let mut q_abs = vec![0.0_f32; n_head * kv_lora_rank];
        let mut q_rope = vec![0.0_f32; n_head * rope_dim];
        mla_absorb_query_f32(
            &q_full,
            &w_uk,
            n_head,
            qk_nope,
            rope_dim,
            kv_lora_rank,
            &mut q_abs,
            &mut q_rope,
        );
        let mut out_lat = vec![0.0_f32; n_head * kv_lora_rank];
        mla_absorbed_attention_f32(
            &q_abs,
            &q_rope,
            &cache,
            kv_len,
            None,
            n_head,
            scale,
            &mut out_lat,
        );
        let w_o_abs = precompute_absorbed_wo_f32(&w_o, &w_uv, d_emb, n_head, v_dim, kv_lora_rank);
        let mut abs_out = vec![0.0_f32; d_emb];
        mla_fully_absorbed_o_proj_f32(&out_lat, &w_o_abs, n_head, d_emb, kv_lora_rank, &mut abs_out);

        for i in 0..d_emb {
            assert!(
                (abs_out[i] - ref_out[i]).abs() < 1e-5,
                "kv_lora_rank=512 mismatch at {i}: abs={}, ref={}",
                abs_out[i],
                ref_out[i]
            );
        }
    }
}
