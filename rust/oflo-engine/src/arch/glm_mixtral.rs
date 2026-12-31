//! GLM-4 / GLM-4.5-Air and Mixtral 8x7B / 8x22B architecture blueprints & zero-alloc FP32 operators.
//!
//! Production-grade coverage with zero per-layer heap allocations via [`GlmMixtralLayerScratch`]:
//! - **GLM-4.5-Air (`Glm4Moe`, 106B/12B active)** & **GLM-4 Dense (`Glm4`)**:
//!   - **Partial NeoX RoPE** (`rope_dim = 64 < head_dim = 128`, `partial_rotary_factor = 0.5`):
//!     rotates strictly `[0..rope_dim]` while preserving `[rope_dim..head_dim]` bit-for-bit.
//!   - **Per-head QK-RMSNorm** (`attn_q_norm`, `attn_k_norm`) + optional QKV biases + optional
//!     sandwich post-attention / post-FFN RMSNorm (`post_attention_norm`, `post_ffw_norm`).
//!   - Leading dense SwiGLU block(s) (`blk.0`) + **128-expert sigmoid+bias MoE** (`exp_probs_b`,
//!     `top_k = 8`, unbiased top-K renormalization, canonical ascending `expert_id` sort) +
//!     unconditional shared expert + optional MTP layer.
//! - **Mixtral 8x7B & Mixtral 8x22B (`Mixtral`)**:
//!   - Full NeoX RoPE GQA with optional sliding-window causal attention (`4096` for 8x7B, full
//!     context for 8x22B) + **8-expert Top-2 normalized softmax MoE** in canonical ascending
//!     `expert_id` order with zero per-layer heap allocations.

use crate::arch::{
    apply_rope_f32, rms_norm_f32, sigmoid_f32, silu_f32, CompiledLayerSpec, LayerFfnKind,
    LayerMixerKind, ModelArchKind, ModelHyperParams, RopePairing, RopeScaling, RopeSpec,
};
use std::collections::HashMap;

/// Builds exact per-layer (`blk.0..block_count`) blueprints for GLM-4, GLM-4.5-Air, and Mixtral
/// 8x7B / 8x22B.
pub fn build_layer_specs(hp: &ModelHyperParams) -> Vec<CompiledLayerSpec> {
    let mut specs = Vec::with_capacity(hp.block_count);
    let is_glm = matches!(hp.arch, ModelArchKind::Glm4 | ModelArchKind::Glm4Moe);
    let is_moe = matches!(hp.arch, ModelArchKind::Mixtral | ModelArchKind::Glm4Moe)
        && hp.expert_count > 1;

    for l in 0..hp.block_count {
        let is_mtp = l >= hp.backbone_blocks;
        let is_dense = (!is_mtp && l < hp.leading_dense_blocks) || !is_moe;
        let mut tensors = HashMap::new();
        tensors.insert("attn_norm".into(), format!("blk.{l}.attn_norm.weight"));
        tensors.insert("ffn_norm".into(), format!("blk.{l}.ffn_norm.weight"));
        tensors.insert("attn_q".into(), format!("blk.{l}.attn_q.weight"));
        tensors.insert("attn_k".into(), format!("blk.{l}.attn_k.weight"));
        tensors.insert("attn_v".into(), format!("blk.{l}.attn_v.weight"));
        tensors.insert("attn_output".into(), format!("blk.{l}.attn_output.weight"));
        if is_glm {
            tensors.insert("attn_q_norm".into(), format!("blk.{l}.attn_q_norm.weight"));
            tensors.insert("attn_k_norm".into(), format!("blk.{l}.attn_k_norm.weight"));
            tensors.insert("attn_q_bias".into(), format!("blk.{l}.attn_q.bias"));
            tensors.insert("attn_k_bias".into(), format!("blk.{l}.attn_k.bias"));
            tensors.insert("attn_v_bias".into(), format!("blk.{l}.attn_v.bias"));
            tensors.insert(
                "post_attention_norm".into(),
                format!("blk.{l}.post_attention_norm.weight"),
            );
            tensors.insert("post_ffw_norm".into(), format!("blk.{l}.post_ffw_norm.weight"));
        }

        if is_mtp {
            tensors.insert("nextn_enorm".into(), format!("blk.{l}.nextn.enorm.weight"));
            tensors.insert("nextn_hnorm".into(), format!("blk.{l}.nextn.hnorm.weight"));
            tensors.insert(
                "nextn_eh_proj".into(),
                format!("blk.{l}.nextn.eh_proj.weight"),
            );
        }

        let ffn = if is_dense {
            tensors.insert("ffn_gate".into(), format!("blk.{l}.ffn_gate.weight"));
            tensors.insert("ffn_up".into(), format!("blk.{l}.ffn_up.weight"));
            tensors.insert("ffn_down".into(), format!("blk.{l}.ffn_down.weight"));
            LayerFfnKind::DenseSwiGlu {
                ffn_dim: hp.feed_forward_length,
            }
        } else {
            tensors.insert("ffn_gate_inp".into(), format!("blk.{l}.ffn_gate_inp.weight"));
            if hp.arch == ModelArchKind::Glm4Moe {
                tensors.insert("exp_probs_b".into(), format!("blk.{l}.exp_probs_b.bias"));
            }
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
            mixer: LayerMixerKind::GqaAttention {
                gated_q: false,
                qk_norm: is_glm,
                sparse_indexer_topk: 0,
            },
            ffn,
            has_ple_inject: false,
            has_engram_inject: false,
            has_hyper_connections: false,
            tensors,
        });
    }
    specs
}

// ============================================================================
// Configuration & Zero-Alloc Shared Scratch Workspace
// ============================================================================

/// Router scoring policy distinguishing GLM-4.5-Air sigmoid+bias MoE from Mixtral softmax MoE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlmMixtralRouterKind {
    /// GLM-4.5-Air: `sigmoid(logit) + exp_probs_b` for selection, unbiased sigmoid top-K renorm.
    SigmoidBiasNormalized,
    /// Mixtral 8x7B / 8x22B: `softmax(logits)` top-K selection + top-K probability renorm.
    SoftmaxTopKNormalized,
}

/// Unified execution configuration for GLM-4, GLM-4.5-Air, Mixtral 8x7B, and Mixtral 8x22B.
#[derive(Debug, Clone)]
pub struct GlmMixtralConfig {
    pub arch: ModelArchKind,
    pub d_emb: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    /// Partial RoPE dimension (`64` for GLM-4.5-Air `head_dim=128`; `128` for Mixtral).
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub rms_eps: f32,
    pub use_qk_norm: bool,
    /// Optional causal sliding window (`Some(4096)` for Mixtral 8x7B, `None` for 8x22B / GLM).
    pub sliding_window: Option<usize>,
    pub dense_ffn_dim: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub expert_dim: usize,
    pub shared_dim: usize,
    pub routed_scaling_factor: f32,
    pub router_kind: GlmMixtralRouterKind,
}

impl GlmMixtralConfig {
    /// Canonical GLM-4.5-Air geometry (`46L`, partial RoPE `64/128`, `128E top_k=8 + shared`).
    pub fn glm4_5_air() -> Self {
        Self {
            arch: ModelArchKind::Glm4Moe,
            d_emb: 4096,
            n_head: 96,
            n_kv_head: 8,
            head_dim: 128,
            rope_dim: 64,
            rope_freq_base: 1_000_000.0,
            rms_eps: 1e-5,
            use_qk_norm: true,
            sliding_window: None,
            dense_ffn_dim: 10_944,
            n_experts: 128,
            top_k: 8,
            expert_dim: 1408,
            shared_dim: 1408,
            routed_scaling_factor: 1.0,
            router_kind: GlmMixtralRouterKind::SigmoidBiasNormalized,
        }
    }

    /// Canonical Mixtral 8x7B geometry (`32L`, sliding window `4096`, `8E top_k=2`).
    pub fn mixtral_8x7b() -> Self {
        Self {
            arch: ModelArchKind::Mixtral,
            d_emb: 4096,
            n_head: 32,
            n_kv_head: 8,
            head_dim: 128,
            rope_dim: 128,
            rope_freq_base: 1_000_000.0,
            rms_eps: 1e-5,
            use_qk_norm: false,
            sliding_window: Some(4096),
            dense_ffn_dim: 14_336,
            n_experts: 8,
            top_k: 2,
            expert_dim: 14_336,
            shared_dim: 0,
            routed_scaling_factor: 1.0,
            router_kind: GlmMixtralRouterKind::SoftmaxTopKNormalized,
        }
    }

    /// Canonical Mixtral 8x22B geometry (`56L`, full context, `8E top_k=2`).
    pub fn mixtral_8x22b() -> Self {
        Self {
            arch: ModelArchKind::Mixtral,
            d_emb: 6144,
            n_head: 48,
            n_kv_head: 8,
            head_dim: 128,
            rope_dim: 128,
            rope_freq_base: 1_000_000.0,
            rms_eps: 1e-5,
            use_qk_norm: false,
            sliding_window: None,
            dense_ffn_dim: 16_384,
            n_experts: 8,
            top_k: 2,
            expert_dim: 16_384,
            shared_dim: 0,
            routed_scaling_factor: 1.0,
            router_kind: GlmMixtralRouterKind::SoftmaxTopKNormalized,
        }
    }

    /// Derives a [`GlmMixtralConfig`] from parsed GGUF [`ModelHyperParams`].
    pub fn from_hyper(hp: &ModelHyperParams) -> Self {
        let is_glm = matches!(hp.arch, ModelArchKind::Glm4 | ModelArchKind::Glm4Moe);
        let head_dim = hp.key_length.max(1);
        let rope_dim = if hp.rope_dim > 0 {
            hp.rope_dim.min(head_dim)
        } else if is_glm {
            head_dim / 2
        } else {
            head_dim
        };
        Self {
            arch: hp.arch,
            d_emb: hp.embedding_length,
            n_head: hp.head_count.max(1),
            n_kv_head: hp.head_count_kv.max(1),
            head_dim,
            rope_dim,
            rope_freq_base: hp.rope_freq_base,
            rms_eps: hp.rms_eps,
            use_qk_norm: is_glm,
            sliding_window: None,
            dense_ffn_dim: hp.feed_forward_length,
            n_experts: hp.expert_count,
            top_k: hp.expert_used_count.max(1),
            expert_dim: if hp.expert_ffn_length > 0 {
                hp.expert_ffn_length
            } else {
                hp.feed_forward_length
            },
            shared_dim: hp.shared_ffn_length,
            routed_scaling_factor: 1.0,
            router_kind: if hp.arch == ModelArchKind::Glm4Moe {
                GlmMixtralRouterKind::SigmoidBiasNormalized
            } else {
                GlmMixtralRouterKind::SoftmaxTopKNormalized
            },
        }
    }
}

/// Snapshot of scratch buffer `(ptr, capacity)` pairs for proving zero per-layer allocations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlmMixtralScratchFingerprint {
    pub ptrs_and_caps: Vec<(usize, usize)>,
}

/// Reusable zero-alloc scratch workspace shared across all GLM-4 / GLM-4.5-Air and Mixtral layers.
#[derive(Debug, Clone)]
pub struct GlmMixtralLayerScratch {
    pub normed: Vec<f32>,
    pub q_buf: Vec<f32>,
    pub k_buf: Vec<f32>,
    pub v_buf: Vec<f32>,
    pub attn_ctx: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub post_norm_buf: Vec<f32>,
    pub router_logits: Vec<f32>,
    pub router_raw_scores: Vec<f32>,
    pub router_ranked: Vec<(f32, usize)>,
    pub routed_selected: Vec<(usize, f32)>,
    pub ffn_gate: Vec<f32>,
    pub ffn_up: Vec<f32>,
    pub ffn_acc: Vec<f32>,
}

impl GlmMixtralLayerScratch {
    /// Preallocates all buffers once for `cfg`.
    pub fn new(cfg: &GlmMixtralConfig) -> Self {
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_kv_head * cfg.head_dim;
        let ffn_work = cfg
            .dense_ffn_dim
            .max(cfg.expert_dim)
            .max(cfg.shared_dim)
            .max(1);
        Self {
            normed: vec![0.0; cfg.d_emb],
            q_buf: vec![0.0; q_dim],
            k_buf: vec![0.0; kv_dim],
            v_buf: vec![0.0; kv_dim],
            attn_ctx: vec![0.0; q_dim],
            attn_out: vec![0.0; cfg.d_emb],
            post_norm_buf: vec![0.0; cfg.d_emb],
            router_logits: vec![0.0; cfg.n_experts],
            router_raw_scores: vec![0.0; cfg.n_experts],
            router_ranked: Vec::with_capacity(cfg.n_experts),
            routed_selected: Vec::with_capacity(cfg.top_k.max(1)),
            ffn_gate: vec![0.0; ffn_work],
            ffn_up: vec![0.0; ffn_work],
            ffn_acc: vec![0.0; cfg.d_emb],
        }
    }

    /// Captures `(ptr, capacity)` of every buffer to verify zero per-layer allocations.
    pub fn allocation_fingerprint(&self) -> GlmMixtralScratchFingerprint {
        GlmMixtralScratchFingerprint {
            ptrs_and_caps: vec![
                (self.normed.as_ptr() as usize, self.normed.capacity()),
                (self.q_buf.as_ptr() as usize, self.q_buf.capacity()),
                (self.k_buf.as_ptr() as usize, self.k_buf.capacity()),
                (self.v_buf.as_ptr() as usize, self.v_buf.capacity()),
                (self.attn_ctx.as_ptr() as usize, self.attn_ctx.capacity()),
                (self.attn_out.as_ptr() as usize, self.attn_out.capacity()),
                (
                    self.post_norm_buf.as_ptr() as usize,
                    self.post_norm_buf.capacity(),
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
                    self.router_ranked.as_ptr() as usize,
                    self.router_ranked.capacity(),
                ),
                (
                    self.routed_selected.as_ptr() as usize,
                    self.routed_selected.capacity(),
                ),
                (self.ffn_gate.as_ptr() as usize, self.ffn_gate.capacity()),
                (self.ffn_up.as_ptr() as usize, self.ffn_up.capacity()),
                (self.ffn_acc.as_ptr() as usize, self.ffn_acc.capacity()),
            ],
        }
    }
}

/// Flat preallocated per-layer KV cache (`[max_kv_len, n_kv_head * head_dim]`).
#[derive(Debug, Clone)]
pub struct GlmMixtralKvCache {
    pub kv_dim: usize,
    pub max_kv_len: usize,
    pub len: usize,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

impl GlmMixtralKvCache {
    pub fn new(n_kv_head: usize, head_dim: usize, max_kv_len: usize) -> Self {
        let kv_dim = n_kv_head * head_dim;
        Self {
            kv_dim,
            max_kv_len,
            len: 0,
            k: vec![0.0; max_kv_len * kv_dim],
            v: vec![0.0; max_kv_len * kv_dim],
        }
    }

    pub fn write_pos(&mut self, pos: usize, k_in: &[f32], v_in: &[f32]) -> Result<(), String> {
        if pos >= self.max_kv_len {
            return Err(format!(
                "GlmMixtralKvCache overflow: pos={pos} >= max_kv_len={}",
                self.max_kv_len
            ));
        }
        let s = self.kv_dim;
        self.k[pos * s..(pos + 1) * s].copy_from_slice(&k_in[..s]);
        self.v[pos * s..(pos + 1) * s].copy_from_slice(&v_in[..s]);
        if pos + 1 > self.len {
            self.len = pos + 1;
        }
        Ok(())
    }

    #[inline]
    pub fn rollback(&mut self, new_len: usize) {
        self.len = self.len.min(new_len);
    }
}

// ============================================================================
// Internal Zero-Alloc Linear & Norm Primitives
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

#[inline]
fn per_head_rms_norm_inplace_f32(
    buf: &mut [f32],
    weight: &[f32],
    num_heads: usize,
    head_dim: usize,
    eps: f32,
) {
    debug_assert_eq!(buf.len(), num_heads * head_dim);
    debug_assert_eq!(weight.len(), head_dim);
    for h in 0..num_heads {
        let head = &mut buf[h * head_dim..(h + 1) * head_dim];
        let mut sum_sq = 0.0_f64;
        for &v in head.iter() {
            sum_sq += (v as f64) * (v as f64);
        }
        let inv_rms = (1.0_f64 / ((sum_sq / (head_dim as f64)) + (eps as f64)).sqrt()) as f32;
        for i in 0..head_dim {
            head[i] = head[i] * inv_rms * weight[i];
        }
    }
}

// ============================================================================
// Zero-Alloc Partial-RoPE QK-Norm, Sliding-Window GQA, and GLM/Mixtral Routing
// ============================================================================

/// Fused per-head QK-RMSNorm + orthogonal partial RoPE (`Normal` for GLM-4 / Mixtral, `NeoX` for
/// GLM-4.5-Air), leaving dimensions `[rope_dim..head_dim]` bit-for-bit untouched.
#[allow(clippy::too_many_arguments)]
pub fn glm_qk_norm_and_partial_rope_with_pairing_f32(
    q: &mut [f32],
    k: &mut [f32],
    q_norm_w: Option<&[f32]>,
    k_norm_w: Option<&[f32]>,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    rope_freq_base: f32,
    eps: f32,
    pairing: RopePairing,
) {
    if let Some(qw) = q_norm_w {
        per_head_rms_norm_inplace_f32(q, qw, n_head, head_dim, eps);
    }
    if let Some(kw) = k_norm_w {
        per_head_rms_norm_inplace_f32(k, kw, n_kv_head, head_dim, eps);
    }
    let eff_rope = rope_dim.min(head_dim);
    let spec = RopeSpec {
        pairing,
        scaling: RopeScaling::None,
        rope_dim: eff_rope,
        rope_offset: 0,
        freq_base: rope_freq_base,
        is_inverse: false,
        nope_temp_scale: 0.0,
        nope_floor_scale: 0.0,
    };
    apply_rope_f32(q, n_head, head_dim, pos, &spec);
    apply_rope_f32(k, n_kv_head, head_dim, pos, &spec);
}

/// Fused GLM-4.5-Air per-head QK-RMSNorm + partial NeoX RoPE (`rope_dim <= head_dim`),
/// leaving dimensions `[rope_dim..head_dim]` bit-for-bit untouched.
#[allow(clippy::too_many_arguments)]
pub fn glm_qk_norm_and_partial_rope_f32(
    q: &mut [f32],
    k: &mut [f32],
    q_norm_w: Option<&[f32]>,
    k_norm_w: Option<&[f32]>,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    rope_freq_base: f32,
    eps: f32,
) {
    glm_qk_norm_and_partial_rope_with_pairing_f32(
        q,
        k,
        q_norm_w,
        k_norm_w,
        n_head,
        n_kv_head,
        head_dim,
        rope_dim,
        pos,
        rope_freq_base,
        eps,
        RopePairing::NeoX,
    );
}

/// Zero-alloc causal GQA supporting optional sliding window (`Mixtral 8x7B: 4096`, `8x22B / GLM: None`)
/// via exact FP64 online softmax.
#[allow(clippy::too_many_arguments)]
pub fn glm_mixtral_gqa_step_f32(
    q: &[f32],
    cache: &GlmMixtralKvCache,
    pos: usize,
    sliding_window: Option<usize>,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    ctx_out: &mut [f32],
) {
    let kv_stride = cache.kv_dim;
    let group = (n_head / n_kv_head.max(1)).max(1);
    let scale = 1.0_f64 / (head_dim as f64).sqrt();
    let end = pos.min(cache.len.saturating_sub(1));
    let start = match sliding_window {
        Some(win) if win > 0 => (end + 1).saturating_sub(win),
        _ => 0,
    };

    for h in 0..n_head {
        let kv_h = (h / group).min(n_kv_head - 1);
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        let dst = &mut ctx_out[h * head_dim..(h + 1) * head_dim];
        dst.fill(0.0);
        if cache.len == 0 || start > end {
            continue;
        }

        let mut m_run = f64::NEG_INFINITY;
        let mut l_run = 0.0_f64;

        for t in start..=end {
            let off = t * kv_stride + kv_h * head_dim;
            let kh = &cache.k[off..off + head_dim];
            let vh = &cache.v[off..off + head_dim];

            let mut dot = 0.0_f64;
            for d in 0..head_dim {
                dot += (qh[d] as f64) * (kh[d] as f64);
            }
            let score = dot * scale;
            let m_new = m_run.max(score);
            let alpha = if l_run > 0.0 {
                (m_run - m_new).exp()
            } else {
                0.0
            };
            let p = (score - m_new).exp();
            l_run = l_run * alpha + p;
            m_run = m_new;

            for d in 0..head_dim {
                dst[d] = ((dst[d] as f64) * alpha + p * (vh[d] as f64)) as f32;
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

/// Zero-alloc canonical router for both GLM-4.5-Air (sigmoid + correction bias) and Mixtral
/// 8x7B/8x22B (normalized top-K softmax), emitting ascending `expert_id` pairs in
/// `scratch.routed_selected`.
pub fn glm_mixtral_route_from_scratch(
    n_experts: usize,
    top_k: usize,
    router_kind: GlmMixtralRouterKind,
    exp_probs_b: Option<&[f32]>,
    routed_scaling_factor: f32,
    scratch: &mut GlmMixtralLayerScratch,
) {
    scratch.routed_selected.clear();
    if n_experts == 0 || top_k == 0 {
        return;
    }

    scratch.router_ranked.clear();
    match router_kind {
        GlmMixtralRouterKind::SigmoidBiasNormalized => {
            for e in 0..n_experts {
                let raw = sigmoid_f32(scratch.router_logits[e]);
                let bias = exp_probs_b.and_then(|b| b.get(e).copied()).unwrap_or(0.0);
                scratch.router_raw_scores[e] = raw;
                scratch.router_ranked.push((raw + bias, e));
            }
        }
        GlmMixtralRouterKind::SoftmaxTopKNormalized => {
            let max_v = scratch.router_logits[..n_experts]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0_f64;
            for e in 0..n_experts {
                let p = ((scratch.router_logits[e] - max_v) as f64).exp();
                scratch.router_raw_scores[e] = p as f32;
                sum += p;
            }
            if sum > 0.0 {
                let inv = 1.0_f64 / sum;
                for e in 0..n_experts {
                    let prob = ((scratch.router_raw_scores[e] as f64) * inv) as f32;
                    scratch.router_raw_scores[e] = prob;
                    scratch.router_ranked.push((prob, e));
                }
            }
        }
    }

    scratch
        .router_ranked
        .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let k = top_k.min(scratch.router_ranked.len());
    let mut denom = 0.0_f64;
    for &(_, eid) in scratch.router_ranked.iter().take(k) {
        denom += scratch.router_raw_scores[eid] as f64;
    }
    let scale = (routed_scaling_factor as f64) / (denom + 1e-20_f64);
    for &(_, eid) in scratch.router_ranked.iter().take(k) {
        let w = ((scratch.router_raw_scores[eid] as f64) * scale) as f32;
        scratch.routed_selected.push((eid, w));
    }

    // Canonical ascending expert_id order for Hybrid Split Determinism.
    scratch.routed_selected.sort_unstable_by_key(|&(id, _)| id);
}

// ============================================================================
// Complete Zero-Alloc Forward Pass (GLM-4 / GLM-4.5-Air / Mixtral 8x7B & 8x22B)
// ============================================================================

/// Unconditional shared-expert SwiGLU weights for GLM-4.5-Air MoE layers.
pub struct GlmSharedExpertWeights<'a> {
    pub w_gate: &'a [f32],
    pub w_up: &'a [f32],
    pub w_down: &'a [f32],
    pub shared_dim: usize,
}

/// FFN weights for GLM-4 dense, GLM-4.5-Air MoE, or Mixtral 8x7B/8x22B MoE.
pub enum GlmMixtralFfnWeights<'a> {
    Dense {
        w_gate: &'a [f32],
        w_up: &'a [f32],
        w_down: &'a [f32],
        ffn_dim: usize,
    },
    Moe {
        w_router: &'a [f32],
        exp_probs_b: Option<&'a [f32]>,
        w_gate_exps: &'a [f32],
        w_up_exps: &'a [f32],
        w_down_exps: &'a [f32],
        shared: Option<GlmSharedExpertWeights<'a>>,
        expert_dim: usize,
    },
}

/// Full weights for one GLM-4 / GLM-4.5-Air or Mixtral layer.
pub struct GlmMixtralLayerWeights<'a> {
    pub attn_norm: &'a [f32],
    pub w_q: &'a [f32],
    pub w_k: &'a [f32],
    pub w_v: &'a [f32],
    pub q_bias: Option<&'a [f32]>,
    pub k_bias: Option<&'a [f32]>,
    pub v_bias: Option<&'a [f32]>,
    pub q_norm: Option<&'a [f32]>,
    pub k_norm: Option<&'a [f32]>,
    pub w_o: &'a [f32],
    /// Optional GLM-4 sandwich post-attention RMSNorm weight `[d_emb]`.
    pub post_attn_norm: Option<&'a [f32]>,
    pub ffn_norm: &'a [f32],
    pub ffn: GlmMixtralFfnWeights<'a>,
    /// Optional GLM-4 sandwich post-FFN RMSNorm weight `[d_emb]`.
    pub post_ffn_norm: Option<&'a [f32]>,
}

/// Executes one complete GLM-4 / GLM-4.5-Air or Mixtral 8x7B/8x22B layer at `pos` in-place on
/// `hidden` reusing `scratch` with **ZERO per-layer heap allocations**.
pub fn glm_mixtral_forward_layer_f32(
    cfg: &GlmMixtralConfig,
    weights: &GlmMixtralLayerWeights<'_>,
    cache: &mut GlmMixtralKvCache,
    pos: usize,
    hidden: &mut [f32],
    scratch: &mut GlmMixtralLayerScratch,
) -> Result<(), String> {
    let d_emb = cfg.d_emb;
    let q_dim = cfg.n_head * cfg.head_dim;
    let kv_dim = cfg.n_kv_head * cfg.head_dim;

    // 1. Pre-attention RMSNorm
    rms_norm_f32(hidden, weights.attn_norm, cfg.rms_eps, &mut scratch.normed[..d_emb]);

    // 2. Q / K / V projections + optional GLM QKV biases
    matvec_f32(weights.w_q, &scratch.normed[..d_emb], &mut scratch.q_buf[..q_dim]);
    matvec_f32(weights.w_k, &scratch.normed[..d_emb], &mut scratch.k_buf[..kv_dim]);
    matvec_f32(weights.w_v, &scratch.normed[..d_emb], &mut scratch.v_buf[..kv_dim]);
    if let Some(qb) = weights.q_bias {
        for (dst, &b) in scratch.q_buf[..q_dim].iter_mut().zip(qb[..q_dim].iter()) {
            *dst += b;
        }
    }
    if let Some(kb) = weights.k_bias {
        for (dst, &b) in scratch.k_buf[..kv_dim].iter_mut().zip(kb[..kv_dim].iter()) {
            *dst += b;
        }
    }
    if let Some(vb) = weights.v_bias {
        for (dst, &b) in scratch.v_buf[..kv_dim].iter_mut().zip(vb[..kv_dim].iter()) {
            *dst += b;
        }
    }

    // 3. Optional per-head QK-RMSNorm + Architecture-Correct RoPE (`Normal` for GLM-4 / Mixtral, `NeoX` for GLM-4.5-Air)
    let (qn, kn) = if cfg.use_qk_norm {
        (weights.q_norm, weights.k_norm)
    } else {
        (None, None)
    };
    glm_qk_norm_and_partial_rope_with_pairing_f32(
        &mut scratch.q_buf[..q_dim],
        &mut scratch.k_buf[..kv_dim],
        qn,
        kn,
        cfg.n_head,
        cfg.n_kv_head,
        cfg.head_dim,
        cfg.rope_dim,
        pos,
        cfg.rope_freq_base,
        cfg.rms_eps,
        cfg.arch.default_rope_pairing(),
    );

    cache.write_pos(pos, &scratch.k_buf[..kv_dim], &scratch.v_buf[..kv_dim])?;

    // 4. Causal GQA (full context for GLM / Mixtral 8x22B, sliding window for Mixtral 8x7B)
    glm_mixtral_gqa_step_f32(
        &scratch.q_buf[..q_dim],
        cache,
        pos,
        cfg.sliding_window,
        cfg.n_head,
        cfg.n_kv_head,
        cfg.head_dim,
        &mut scratch.attn_ctx[..q_dim],
    );

    matvec_f32(
        weights.w_o,
        &scratch.attn_ctx[..q_dim],
        &mut scratch.attn_out[..d_emb],
    );

    // Optional GLM-4 post-attention sandwich RMSNorm
    if let Some(pan) = weights.post_attn_norm {
        rms_norm_f32(
            &scratch.attn_out[..d_emb],
            pan,
            cfg.rms_eps,
            &mut scratch.post_norm_buf[..d_emb],
        );
        for (h, &p) in hidden.iter_mut().zip(scratch.post_norm_buf[..d_emb].iter()) {
            *h += p;
        }
    } else {
        for (h, &a) in hidden.iter_mut().zip(scratch.attn_out[..d_emb].iter()) {
            *h += a;
        }
    }

    // 5. Pre-FFN RMSNorm + Dense SwiGLU / GLM-4.5-Air MoE / Mixtral 8E MoE
    rms_norm_f32(hidden, weights.ffn_norm, cfg.rms_eps, &mut scratch.normed[..d_emb]);
    scratch.ffn_acc[..d_emb].fill(0.0);

    match &weights.ffn {
        GlmMixtralFfnWeights::Dense {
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
        GlmMixtralFfnWeights::Moe {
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
            glm_mixtral_route_from_scratch(
                n_exp,
                cfg.top_k,
                cfg.router_kind,
                *exp_probs_b,
                cfg.routed_scaling_factor,
                scratch,
            );

            // Optional unconditional shared expert (GLM-4.5-Air)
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
                let gw = &w_gate_exps[eid * gu_stride..(eid + 1) * gu_stride];
                let uw = &w_up_exps[eid * gu_stride..(eid + 1) * gu_stride];
                let dw = &w_down_exps[eid * d_stride..(eid + 1) * d_stride];
                matvec_f32(gw, &scratch.normed[..d_emb], &mut scratch.ffn_gate[..ed]);
                matvec_f32(uw, &scratch.normed[..d_emb], &mut scratch.ffn_up[..ed]);
                for i in 0..ed {
                    scratch.ffn_gate[i] = silu_f32(scratch.ffn_gate[i]) * scratch.ffn_up[i];
                }
                matvec_scaled_add_f32(
                    dw,
                    &scratch.ffn_gate[..ed],
                    weight,
                    &mut scratch.ffn_acc[..d_emb],
                );
            }
        }
    }

    // Optional GLM-4 post-FFN sandwich RMSNorm
    if let Some(pfn) = weights.post_ffn_norm {
        rms_norm_f32(
            &scratch.ffn_acc[..d_emb],
            pfn,
            cfg.rms_eps,
            &mut scratch.post_norm_buf[..d_emb],
        );
        for (h, &p) in hidden.iter_mut().zip(scratch.post_norm_buf[..d_emb].iter()) {
            *h += p;
        }
    } else {
        for (h, &f) in hidden.iter_mut().zip(scratch.ffn_acc[..d_emb].iter()) {
            *h += f;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::topk_router_canonical_f32;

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
    fn glm4_5_air_and_mixtral_8x7b_8x22b_layer_specs_accurate() {
        // GLM-4.5-Air: 46 backbone + 1 MTP, blk.0 dense, blk.1..45 128E top-8 MoE + shared + QK-norm
        let hp_glm = ModelHyperParams {
            arch: ModelArchKind::Glm4Moe,
            raw_arch_name: "glm4moe".into(),
            model_name: "GLM-4.5-Air".into(),
            vocab_size: 151_552,
            block_count: 47,
            backbone_blocks: 46,
            nextn_predict_layers: 1,
            context_length: 131_072,
            embedding_length: 4096,
            head_count: 96,
            head_count_kv: 8,
            key_length: 128,
            value_length: 128,
            feed_forward_length: 10_944,
            expert_count: 128,
            expert_used_count: 8,
            expert_ffn_length: 1408,
            shared_ffn_length: 1408,
            rope_dim: 64,
            rope_freq_base: 1_000_000.0,
            rope_sections: [0; 4],
            rms_eps: 1e-5,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_group_count: 0,
            ssm_time_step_rank: 0,
            ssm_inner_size: 0,
            recurrent_layers: Vec::new(),
            full_attention_interval: 0,
            indexer_head_count: 0,
            indexer_key_length: 0,
            indexer_top_k: 0,
            compress_ratios: Vec::new(),
            kv_lora_rank: 0,
            q_lora_rank: 0,
            leading_dense_blocks: 1,
            hyper_connection: None,
            ple: None,
            engram: None,
        };
        let specs_glm = build_layer_specs(&hp_glm);
        assert_eq!(specs_glm.len(), 47);
        assert!(matches!(
            specs_glm[0].ffn,
            LayerFfnKind::DenseSwiGlu { ffn_dim: 10_944 }
        ));
        assert!(specs_glm[0].tensors.contains_key("attn_q_norm"));
        assert!(specs_glm[0].tensors.contains_key("attn_k_norm"));
        assert!(specs_glm[0].tensors.contains_key("post_attention_norm"));
        assert!(matches!(
            specs_glm[1].ffn,
            LayerFfnKind::RoutedMoe {
                n_experts: 128,
                top_k: 8,
                expert_dim: 1408,
                shared_dim: 1408,
                ..
            }
        ));
        assert!(specs_glm[1].tensors.contains_key("exp_probs_b"));
        assert!(specs_glm[46].is_mtp_layer);
        assert!(specs_glm[46].tensors.contains_key("nextn_eh_proj"));

        // Mixtral 8x22B: 56 layers, 8E top-2, no QK-norm, no shared expert
        let mut hp_mix = hp_glm;
        hp_mix.arch = ModelArchKind::Mixtral;
        hp_mix.raw_arch_name = "mixtral".into();
        hp_mix.model_name = "Mixtral-8x22B".into();
        hp_mix.block_count = 56;
        hp_mix.backbone_blocks = 56;
        hp_mix.nextn_predict_layers = 0;
        hp_mix.embedding_length = 6144;
        hp_mix.head_count = 48;
        hp_mix.head_count_kv = 8;
        hp_mix.expert_count = 8;
        hp_mix.expert_used_count = 2;
        hp_mix.expert_ffn_length = 16_384;
        hp_mix.shared_ffn_length = 0;
        hp_mix.rope_dim = 128;
        hp_mix.leading_dense_blocks = 0;

        let specs_mix = build_layer_specs(&hp_mix);
        assert_eq!(specs_mix.len(), 56);
        assert!(specs_mix.iter().all(|s| matches!(
            s.mixer,
            LayerMixerKind::GqaAttention {
                qk_norm: false,
                ..
            }
        )));
        assert!(specs_mix.iter().all(|s| matches!(
            s.ffn,
            LayerFfnKind::RoutedMoe {
                n_experts: 8,
                top_k: 2,
                expert_dim: 16_384,
                shared_dim: 0,
                norm_topk_prob: true,
                ..
            }
        )));
    }

    #[test]
    fn glm4_5_air_partial_rope_rotates_first_half_and_preserves_trailing_dims_bit_exact() {
        let n_head = 2;
        let n_kv = 1;
        let head_dim = 8;
        let rope_dim = 4; // partial_rotary_factor = 0.5
        let pos = 17;

        let mut q = det_vec(701, n_head * head_dim, 0.8);
        let mut k = det_vec(702, n_kv * head_dim, 0.8);
        let q_orig = q.clone();
        let k_orig = k.clone();

        // Without QK-norm, trailing dims [rope_dim..head_dim] MUST be bit-for-bit identical!
        glm_qk_norm_and_partial_rope_f32(
            &mut q, &mut k, None, None, n_head, n_kv, head_dim, rope_dim, pos, 1e6, 1e-5,
        );
        for h in 0..n_head {
            let base = h * head_dim;
            assert_ne!(&q[base..base + rope_dim], &q_orig[base..base + rope_dim]);
            assert_eq!(
                &q[base + rope_dim..base + head_dim],
                &q_orig[base + rope_dim..base + head_dim]
            );
        }
        assert_ne!(&k[0..rope_dim], &k_orig[0..rope_dim]);
        assert_eq!(&k[rope_dim..head_dim], &k_orig[rope_dim..head_dim]);
    }

    #[test]
    fn mixtral_sliding_window_and_top2_router_exact_zero_alloc() {
        let mut cfg = GlmMixtralConfig::mixtral_8x7b();
        cfg.d_emb = 8;
        cfg.n_head = 2;
        cfg.n_kv_head = 1;
        cfg.head_dim = 4;
        cfg.rope_dim = 4;
        cfg.sliding_window = Some(3);
        cfg.dense_ffn_dim = 8;
        cfg.expert_dim = 8;

        let mut scratch = GlmMixtralLayerScratch::new(&cfg);
        let fp_before = scratch.allocation_fingerprint();

        // Verify Mixtral Top-2 normalized softmax router matches arch::topk_router_canonical_f32.
        let logits = det_vec(801, 8, 2.0);
        scratch.router_logits.copy_from_slice(&logits);
        glm_mixtral_route_from_scratch(
            8,
            2,
            GlmMixtralRouterKind::SoftmaxTopKNormalized,
            None,
            1.0,
            &mut scratch,
        );
        let ref_routes = topk_router_canonical_f32(&logits, 2, true);
        assert_eq!(scratch.routed_selected.len(), 2);
        for (a, b) in scratch.routed_selected.iter().zip(ref_routes.iter()) {
            assert_eq!(a.0, b.0);
            assert!((a.1 - b.1).abs() < 1e-6);
        }
        // Verify equivalence to direct softmax(top2_logits)
        let w_sum: f32 = scratch.routed_selected.iter().map(|(_, w)| *w).sum();
        assert!((w_sum - 1.0).abs() < 1e-6);

        // Verify sliding window = 3 excludes spike at pos = 0 when attending at pos = 4 (window 2..=4).
        let mut cache = GlmMixtralKvCache::new(1, 4, 8);
        for t in 0..5 {
            let k = if t == 0 { [10.0; 4] } else { [0.1; 4] };
            let v = if t == 0 { [88.0; 4] } else { [2.0; 4] };
            cache.write_pos(t, &k, &v).unwrap();
        }
        let q = [1.0_f32; 8];
        let mut out_sw = [0.0_f32; 8];
        let mut out_full = [0.0_f32; 8];
        glm_mixtral_gqa_step_f32(&q, &cache, 4, Some(3), 2, 1, 4, &mut out_sw);
        glm_mixtral_gqa_step_f32(&q, &cache, 4, None, 2, 1, 4, &mut out_full);
        assert!((out_sw[0] - 2.0).abs() < 1e-5);
        assert!(out_full[0] > 75.0);
        assert_eq!(scratch.allocation_fingerprint(), fp_before);
    }

    #[test]
    fn glm4_5_air_and_mixtral_multilayer_forward_passes_zero_per_layer_alloc() {
        // 1) GLM-4.5-Air: Layer 0 dense + Layer 1 16E sigmoid+bias MoE + shared + QK-norm + partial RoPE + post-norms
        let cfg_glm = GlmMixtralConfig {
            arch: ModelArchKind::Glm4Moe,
            d_emb: 8,
            n_head: 2,
            n_kv_head: 1,
            head_dim: 4,
            rope_dim: 2, // 50% partial RoPE
            rope_freq_base: 1_000_000.0,
            rms_eps: 1e-5,
            use_qk_norm: true,
            sliding_window: None,
            dense_ffn_dim: 12,
            n_experts: 16,
            top_k: 4,
            expert_dim: 6,
            shared_dim: 6,
            routed_scaling_factor: 1.0,
            router_kind: GlmMixtralRouterKind::SigmoidBiasNormalized,
        };

        let norm = vec![1.0_f32; cfg_glm.d_emb];
        let qk_norm = vec![1.0_f32; cfg_glm.head_dim];
        let w_q = det_vec(901, cfg_glm.n_head * cfg_glm.head_dim * cfg_glm.d_emb, 0.25);
        let w_k = det_vec(
            902,
            cfg_glm.n_kv_head * cfg_glm.head_dim * cfg_glm.d_emb,
            0.25,
        );
        let w_v = det_vec(
            903,
            cfg_glm.n_kv_head * cfg_glm.head_dim * cfg_glm.d_emb,
            0.25,
        );
        let q_bias = det_vec(904, cfg_glm.n_head * cfg_glm.head_dim, 0.05);
        let k_bias = det_vec(905, cfg_glm.n_kv_head * cfg_glm.head_dim, 0.05);
        let v_bias = det_vec(906, cfg_glm.n_kv_head * cfg_glm.head_dim, 0.05);
        let w_o = det_vec(907, cfg_glm.d_emb * cfg_glm.n_head * cfg_glm.head_dim, 0.25);

        let w_gd = det_vec(908, cfg_glm.dense_ffn_dim * cfg_glm.d_emb, 0.2);
        let w_ud = det_vec(909, cfg_glm.dense_ffn_dim * cfg_glm.d_emb, 0.2);
        let w_dd = det_vec(910, cfg_glm.d_emb * cfg_glm.dense_ffn_dim, 0.2);

        let w_router = det_vec(911, cfg_glm.n_experts * cfg_glm.d_emb, 0.3);
        let exp_b = det_vec(912, cfg_glm.n_experts, 0.1);
        let w_ge = det_vec(
            913,
            cfg_glm.n_experts * cfg_glm.expert_dim * cfg_glm.d_emb,
            0.2,
        );
        let w_ue = det_vec(
            914,
            cfg_glm.n_experts * cfg_glm.expert_dim * cfg_glm.d_emb,
            0.2,
        );
        let w_de = det_vec(
            915,
            cfg_glm.n_experts * cfg_glm.d_emb * cfg_glm.expert_dim,
            0.2,
        );
        let sg = det_vec(916, cfg_glm.shared_dim * cfg_glm.d_emb, 0.2);
        let su = det_vec(917, cfg_glm.shared_dim * cfg_glm.d_emb, 0.2);
        let sd = det_vec(918, cfg_glm.d_emb * cfg_glm.shared_dim, 0.2);

        let glm_l0 = GlmMixtralLayerWeights {
            attn_norm: &norm,
            w_q: &w_q,
            w_k: &w_k,
            w_v: &w_v,
            q_bias: Some(&q_bias),
            k_bias: Some(&k_bias),
            v_bias: Some(&v_bias),
            q_norm: Some(&qk_norm),
            k_norm: Some(&qk_norm),
            w_o: &w_o,
            post_attn_norm: Some(&norm),
            ffn_norm: &norm,
            ffn: GlmMixtralFfnWeights::Dense {
                w_gate: &w_gd,
                w_up: &w_ud,
                w_down: &w_dd,
                ffn_dim: cfg_glm.dense_ffn_dim,
            },
            post_ffn_norm: Some(&norm),
        };
        let glm_l1 = GlmMixtralLayerWeights {
            attn_norm: &norm,
            w_q: &w_q,
            w_k: &w_k,
            w_v: &w_v,
            q_bias: Some(&q_bias),
            k_bias: Some(&k_bias),
            v_bias: Some(&v_bias),
            q_norm: Some(&qk_norm),
            k_norm: Some(&qk_norm),
            w_o: &w_o,
            post_attn_norm: None,
            ffn_norm: &norm,
            ffn: GlmMixtralFfnWeights::Moe {
                w_router: &w_router,
                exp_probs_b: Some(&exp_b),
                w_gate_exps: &w_ge,
                w_up_exps: &w_ue,
                w_down_exps: &w_de,
                shared: Some(GlmSharedExpertWeights {
                    w_gate: &sg,
                    w_up: &su,
                    w_down: &sd,
                    shared_dim: cfg_glm.shared_dim,
                }),
                expert_dim: cfg_glm.expert_dim,
            },
            post_ffn_norm: None,
        };

        let mut scratch_glm = GlmMixtralLayerScratch::new(&cfg_glm);
        let fp_glm = scratch_glm.allocation_fingerprint();
        let mut c0 = GlmMixtralKvCache::new(cfg_glm.n_kv_head, cfg_glm.head_dim, 16);
        let mut c1 = GlmMixtralKvCache::new(cfg_glm.n_kv_head, cfg_glm.head_dim, 16);

        let mut h_glm_last = Vec::new();
        for pos in 0..5 {
            let mut h = det_vec(1100 + pos as u64, cfg_glm.d_emb, 0.5);
            glm_mixtral_forward_layer_f32(&cfg_glm, &glm_l0, &mut c0, pos, &mut h, &mut scratch_glm)
                .expect("glm l0");
            glm_mixtral_forward_layer_f32(&cfg_glm, &glm_l1, &mut c1, pos, &mut h, &mut scratch_glm)
                .expect("glm l1");
            assert!(h.iter().all(|v| v.is_finite()));
            h_glm_last = h;
        }
        assert_eq!(scratch_glm.allocation_fingerprint(), fp_glm);
        assert!(h_glm_last.iter().any(|&v| v.abs() > 1e-6));

        // 2) Mixtral 8x7B / 8x22B: 2 MoE layers, 8E top-2 softmax, sliding window 4 vs full
        for sliding_window in [Some(4usize), None] {
            let cfg_mix = GlmMixtralConfig {
                arch: ModelArchKind::Mixtral,
                d_emb: 8,
                n_head: 2,
                n_kv_head: 1,
                head_dim: 4,
                rope_dim: 4,
                rope_freq_base: 1_000_000.0,
                rms_eps: 1e-5,
                use_qk_norm: false,
                sliding_window,
                dense_ffn_dim: 6,
                n_experts: 8,
                top_k: 2,
                expert_dim: 6,
                shared_dim: 0,
                routed_scaling_factor: 1.0,
                router_kind: GlmMixtralRouterKind::SoftmaxTopKNormalized,
            };
            let w_r8 = &w_router[..8 * cfg_mix.d_emb];
            let w_g8 = &w_ge[..8 * cfg_mix.expert_dim * cfg_mix.d_emb];
            let w_u8 = &w_ue[..8 * cfg_mix.expert_dim * cfg_mix.d_emb];
            let w_d8 = &w_de[..8 * cfg_mix.d_emb * cfg_mix.expert_dim];
            let mix_layer = GlmMixtralLayerWeights {
                attn_norm: &norm,
                w_q: &w_q,
                w_k: &w_k,
                w_v: &w_v,
                q_bias: None,
                k_bias: None,
                v_bias: None,
                q_norm: None,
                k_norm: None,
                w_o: &w_o,
                post_attn_norm: None,
                ffn_norm: &norm,
                ffn: GlmMixtralFfnWeights::Moe {
                    w_router: w_r8,
                    exp_probs_b: None,
                    w_gate_exps: w_g8,
                    w_up_exps: w_u8,
                    w_down_exps: w_d8,
                    shared: None,
                    expert_dim: cfg_mix.expert_dim,
                },
                post_ffn_norm: None,
            };

            let mut scratch_mix = GlmMixtralLayerScratch::new(&cfg_mix);
            let fp_mix = scratch_mix.allocation_fingerprint();
            let mut mc0 = GlmMixtralKvCache::new(cfg_mix.n_kv_head, cfg_mix.head_dim, 16);
            let mut mc1 = GlmMixtralKvCache::new(cfg_mix.n_kv_head, cfg_mix.head_dim, 16);

            for pos in 0..6 {
                let mut h = det_vec(1200 + pos as u64, cfg_mix.d_emb, 0.5);
                glm_mixtral_forward_layer_f32(
                    &cfg_mix,
                    &mix_layer,
                    &mut mc0,
                    pos,
                    &mut h,
                    &mut scratch_mix,
                )
                .expect("mix l0");
                glm_mixtral_forward_layer_f32(
                    &cfg_mix,
                    &mix_layer,
                    &mut mc1,
                    pos,
                    &mut h,
                    &mut scratch_mix,
                )
                .expect("mix l1");
                assert!(h.iter().all(|v| v.is_finite()));
            }
            assert_eq!(scratch_mix.allocation_fingerprint(), fp_mix);
        }
    }

    #[test]
    fn glm4_dense_sandwich_norm_and_kv_rollback_determinism_zero_alloc() {
        let cfg = GlmMixtralConfig {
            arch: ModelArchKind::Glm4,
            d_emb: 8,
            n_head: 2,
            n_kv_head: 1,
            head_dim: 4,
            rope_dim: 2,
            rope_freq_base: 1_000_000.0,
            rms_eps: 1e-5,
            use_qk_norm: true,
            sliding_window: None,
            dense_ffn_dim: 12,
            n_experts: 0,
            top_k: 1,
            expert_dim: 0,
            shared_dim: 0,
            routed_scaling_factor: 1.0,
            router_kind: GlmMixtralRouterKind::SoftmaxTopKNormalized,
        };
        let norm = vec![1.0_f32; cfg.d_emb];
        let qk_norm = vec![1.0_f32; cfg.head_dim];
        let w_q = det_vec(1301, cfg.n_head * cfg.head_dim * cfg.d_emb, 0.25);
        let w_k = det_vec(1302, cfg.n_kv_head * cfg.head_dim * cfg.d_emb, 0.25);
        let w_v = det_vec(1303, cfg.n_kv_head * cfg.head_dim * cfg.d_emb, 0.25);
        let w_o = det_vec(1304, cfg.d_emb * cfg.n_head * cfg.head_dim, 0.25);
        let w_g = det_vec(1305, cfg.dense_ffn_dim * cfg.d_emb, 0.2);
        let w_u = det_vec(1306, cfg.dense_ffn_dim * cfg.d_emb, 0.2);
        let w_d = det_vec(1307, cfg.d_emb * cfg.dense_ffn_dim, 0.2);

        let layer = GlmMixtralLayerWeights {
            attn_norm: &norm,
            w_q: &w_q,
            w_k: &w_k,
            w_v: &w_v,
            q_bias: None,
            k_bias: None,
            v_bias: None,
            q_norm: Some(&qk_norm),
            k_norm: Some(&qk_norm),
            w_o: &w_o,
            post_attn_norm: Some(&norm),
            ffn_norm: &norm,
            ffn: GlmMixtralFfnWeights::Dense {
                w_gate: &w_g,
                w_up: &w_u,
                w_down: &w_d,
                ffn_dim: cfg.dense_ffn_dim,
            },
            post_ffn_norm: Some(&norm),
        };

        let mut scratch = GlmMixtralLayerScratch::new(&cfg);
        let fp_before = scratch.allocation_fingerprint();
        let mut cache = GlmMixtralKvCache::new(cfg.n_kv_head, cfg.head_dim, 16);

        let mut saved_pos2 = Vec::new();
        for pos in 0..4 {
            let mut h = det_vec(1400 + pos as u64, cfg.d_emb, 0.5);
            glm_mixtral_forward_layer_f32(&cfg, &layer, &mut cache, pos, &mut h, &mut scratch)
                .unwrap();
            if pos == 2 {
                saved_pos2 = h;
            }
        }
        cache.rollback(2);
        let mut h_replay = det_vec(1402, cfg.d_emb, 0.5);
        glm_mixtral_forward_layer_f32(&cfg, &layer, &mut cache, 2, &mut h_replay, &mut scratch)
            .unwrap();
        assert_eq!(h_replay, saved_pos2);
        assert_eq!(scratch.allocation_fingerprint(), fp_before);
    }
}
