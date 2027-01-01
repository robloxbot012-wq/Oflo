//! Qwen3 Dense, Qwen3-MoE, and Qwen3.5 Hybrid architecture blueprint & zero-alloc FP32 operators.
//!
//! Covers all three Qwen3-generation families with fused scratch reuse (zero per-layer heap
//! allocations):
//! - **Qwen3 Dense**: Pre-norm RMSNorm, GQA with per-head QK-RMSNorm (`attn_q_norm`, `attn_k_norm`)
//!   before NeoX RoPE, and fused SwiGLU FFN.
//! - **Qwen3-MoE** (e.g. `Qwen3-30B-A3B`, `Qwen3-235B-A22B`): GQA + QK-RMSNorm + 128E routed MoE
//!   (normalized softmax top-K emitted in canonical ascending `expert_id` order) + optional
//!   sigmoid-gated shared expert.
//! - **Qwen3.5 Hybrid**: Interleaved 3:1 Gated DeltaNet SSM + Gated-Q GQA Attention (`attn_q`
//!   projects `[q || q_gate]` modulated by `sigmoid(q_gate)` before `attn_output`), partial NeoX
//!   RoPE, per-head QK-RMSNorm, and dense or MoE FFN with optional MTP block.

use crate::arch::{
    apply_rope_neox_f32, rms_norm_f32, sigmoid_f32, silu_f32, softplus_f32, CompiledLayerSpec,
    LayerFfnKind, LayerMixerKind, ModelArchKind, ModelHyperParams,
};
use std::collections::HashMap;

/// Builds the exact per-layer (`blk.0..block_count`) tensor & operator table for Qwen2 Dense,
/// Qwen3 Dense, Qwen3-MoE, and Qwen3.5 Hybrid.
pub fn build_layer_specs(hp: &ModelHyperParams) -> Vec<CompiledLayerSpec> {
    let mut specs = Vec::with_capacity(hp.block_count);
    let is_moe = hp.arch.is_moe(hp.expert_count as u32);
    let is_qwen35 = hp.arch == ModelArchKind::Qwen35;
    let is_qwen2 = hp.arch == ModelArchKind::Qwen2;

    for l in 0..hp.block_count {
        let is_mtp = l >= hp.backbone_blocks;
        let mut tensors = HashMap::new();
        tensors.insert("attn_norm".into(), format!("blk.{l}.attn_norm.weight"));
        tensors.insert("ffn_norm".into(), format!("blk.{l}.ffn_norm.weight"));

        let is_recurrent = !is_mtp && is_qwen35 && hp.is_recurrent_layer(l);
        let mixer = if is_recurrent {
            tensors.insert("attn_qkv".into(), format!("blk.{l}.attn_qkv.weight"));
            tensors.insert("attn_gate".into(), format!("blk.{l}.attn_gate.weight"));
            tensors.insert("ssm_conv1d".into(), format!("blk.{l}.ssm_conv1d.weight"));
            tensors.insert("ssm_alpha".into(), format!("blk.{l}.ssm_alpha.weight"));
            tensors.insert("ssm_beta".into(), format!("blk.{l}.ssm_beta.weight"));
            tensors.insert("ssm_a".into(), format!("blk.{l}.ssm_a"));
            tensors.insert("ssm_dt_bias".into(), format!("blk.{l}.ssm_dt.bias"));
            tensors.insert("ssm_norm".into(), format!("blk.{l}.ssm_norm.weight"));
            tensors.insert("ssm_out".into(), format!("blk.{l}.ssm_out.weight"));
            LayerMixerKind::GatedDeltaNetSsm {
                inner_size: hp.ssm_inner_size.max(hp.embedding_length),
                state_size: hp.ssm_state_size.max(128),
                group_count: hp.ssm_group_count.max(16),
                time_step_rank: hp.ssm_time_step_rank.max(16),
                conv_kernel: hp.ssm_conv_kernel.max(4),
            }
        } else {
            tensors.insert("attn_q".into(), format!("blk.{l}.attn_q.weight"));
            tensors.insert("attn_k".into(), format!("blk.{l}.attn_k.weight"));
            tensors.insert("attn_v".into(), format!("blk.{l}.attn_v.weight"));
            tensors.insert("attn_output".into(), format!("blk.{l}.attn_output.weight"));
            if is_qwen2 {
                tensors.insert("attn_q_bias".into(), format!("blk.{l}.attn_q.bias"));
                tensors.insert("attn_k_bias".into(), format!("blk.{l}.attn_k.bias"));
                tensors.insert("attn_v_bias".into(), format!("blk.{l}.attn_v.bias"));
            } else {
                tensors.insert("attn_q_norm".into(), format!("blk.{l}.attn_q_norm.weight"));
                tensors.insert("attn_k_norm".into(), format!("blk.{l}.attn_k_norm.weight"));
            }
            LayerMixerKind::GqaAttention {
                gated_q: is_qwen35,
                qk_norm: !is_qwen2,
                sparse_indexer_topk: 0,
            }
        };

        let ffn = if is_moe && hp.expert_count > 1 {
            tensors.insert("ffn_gate_inp".into(), format!("blk.{l}.ffn_gate_inp.weight"));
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
                    "ffn_gate_inp_shexp".into(),
                    format!("blk.{l}.ffn_gate_inp_shexp.weight"),
                );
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
                shared_sigmoid_gate: hp.shared_ffn_length > 0,
                norm_topk_prob: true,
            }
        } else {
            tensors.insert("ffn_gate".into(), format!("blk.{l}.ffn_gate.weight"));
            tensors.insert("ffn_up".into(), format!("blk.{l}.ffn_up.weight"));
            tensors.insert("ffn_down".into(), format!("blk.{l}.ffn_down.weight"));
            LayerFfnKind::DenseSwiGlu {
                ffn_dim: hp.feed_forward_length,
            }
        };

        if is_mtp {
            tensors.insert("nextn_enorm".into(), format!("blk.{l}.nextn.enorm.weight"));
            tensors.insert("nextn_hnorm".into(), format!("blk.{l}.nextn.hnorm.weight"));
            tensors.insert(
                "nextn_eh_proj".into(),
                format!("blk.{l}.nextn.eh_proj.weight"),
            );
        }

        specs.push(CompiledLayerSpec {
            layer_idx: l,
            is_mtp_layer: is_mtp,
            mixer,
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
// Configuration & Fused Zero-Alloc Scratch Workspace
// ============================================================================

/// Execution configuration covering Qwen3 Dense, Qwen3-MoE, and Qwen3.5 Hybrid.
#[derive(Debug, Clone)]
pub struct Qwen3Config {
    pub arch: ModelArchKind,
    pub d_emb: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub rms_eps: f32,
    pub gated_q: bool,
    pub ffn_dim: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub expert_dim: usize,
    pub shared_dim: usize,
    pub norm_topk_prob: bool,
    // Qwen3.5 Gated DeltaNet SSM geometry
    pub ssm_group_count: usize,
    pub ssm_time_step_rank: usize,
    pub ssm_state_size: usize,
    pub ssm_conv_kernel: usize,
}

impl Qwen3Config {
    /// Derives a [`Qwen3Config`] from parsed GGUF [`ModelHyperParams`].
    pub fn from_hyper(hp: &ModelHyperParams) -> Self {
        let head_dim = hp.key_length.max(1);
        let rope_dim = hp.rope_dim.min(head_dim);
        let is_qwen35 = hp.arch == ModelArchKind::Qwen35;
        Self {
            arch: hp.arch,
            d_emb: hp.embedding_length,
            n_head: hp.head_count.max(1),
            n_kv_head: hp.head_count_kv.max(1),
            head_dim,
            rope_dim,
            rope_freq_base: hp.rope_freq_base,
            rms_eps: hp.rms_eps,
            gated_q: is_qwen35,
            ffn_dim: hp.feed_forward_length,
            n_experts: hp.expert_count,
            top_k: hp.expert_used_count.max(1),
            expert_dim: if hp.expert_ffn_length > 0 {
                hp.expert_ffn_length
            } else {
                hp.feed_forward_length
            },
            shared_dim: hp.shared_ffn_length,
            norm_topk_prob: true,
            ssm_group_count: if is_qwen35 {
                hp.ssm_group_count.max(1)
            } else {
                0
            },
            ssm_time_step_rank: if is_qwen35 {
                hp.ssm_time_step_rank.max(1)
            } else {
                0
            },
            ssm_state_size: if is_qwen35 {
                hp.ssm_state_size.max(1)
            } else {
                0
            },
            ssm_conv_kernel: if is_qwen35 {
                hp.ssm_conv_kernel.max(1)
            } else {
                0
            },
        }
    }
}

/// Snapshot of scratch buffer `(ptr, capacity)` pairs for proving zero per-layer allocations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen3ScratchFingerprint {
    pub ptrs_and_caps: Vec<(usize, usize)>,
}

/// Fused reusable scratch workspace for Qwen3 Dense, Qwen3-MoE, and Qwen3.5 Hybrid.
///
/// Reuses `ffn_gate` and `ffn_up` seamlessly across Dense SwiGLU, Routed MoE experts, and Shared
/// experts, and uses online FP64 softmax so attention needs ZERO dynamic score allocation.
#[derive(Debug, Clone)]
pub struct Qwen3LayerScratch {
    pub normed: Vec<f32>,
    pub q_raw: Vec<f32>,
    pub q_buf: Vec<f32>,
    pub q_gate_buf: Vec<f32>,
    pub k_buf: Vec<f32>,
    pub v_buf: Vec<f32>,
    pub attn_ctx: Vec<f32>,
    pub proj_out: Vec<f32>,
    // Fused FFN/MoE scratch
    pub ffn_gate: Vec<f32>,
    pub ffn_up: Vec<f32>,
    pub ffn_acc: Vec<f32>,
    pub router_logits: Vec<f32>,
    pub router_probs: Vec<f32>,
    pub router_ranked: Vec<(usize, f32)>,
    pub routed_selected: Vec<(usize, f32)>,
    // Optional Qwen3.5 DeltaNet SSM zero-alloc buffers
    pub ssm_qkv: Vec<f32>,
    pub ssm_gate: Vec<f32>,
    pub ssm_alpha: Vec<f32>,
    pub ssm_beta: Vec<f32>,
    pub ssm_pred: Vec<f32>,
    pub ssm_raw_out: Vec<f32>,
    pub ssm_normed: Vec<f32>,
    pub ssm_concat_out: Vec<f32>,
}

impl Qwen3LayerScratch {
    /// Preallocates all scratch buffers once for the full model.
    pub fn new(cfg: &Qwen3Config) -> Self {
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_kv_head * cfg.head_dim;
        let q_raw_len = if cfg.gated_q { 2 * q_dim } else { q_dim };
        let ffn_work = cfg
            .ffn_dim
            .max(cfg.expert_dim)
            .max(cfg.shared_dim)
            .max(1);
        let ssm_d = cfg.ssm_state_size;
        let ssm_g = cfg.ssm_group_count;
        let ssm_r = cfg.ssm_time_step_rank;
        let ssm_v_total = ssm_r * ssm_d;
        let ssm_qkv_total = (2 * ssm_g + ssm_r) * ssm_d;

        Self {
            normed: vec![0.0; cfg.d_emb],
            q_raw: vec![0.0; q_raw_len],
            q_buf: vec![0.0; q_dim],
            q_gate_buf: vec![0.0; if cfg.gated_q { q_dim } else { 0 }],
            k_buf: vec![0.0; kv_dim],
            v_buf: vec![0.0; kv_dim],
            attn_ctx: vec![0.0; q_dim],
            proj_out: vec![0.0; cfg.d_emb],
            ffn_gate: vec![0.0; ffn_work],
            ffn_up: vec![0.0; ffn_work],
            ffn_acc: vec![0.0; cfg.d_emb],
            router_logits: vec![0.0; cfg.n_experts],
            router_probs: vec![0.0; cfg.n_experts],
            router_ranked: Vec::with_capacity(cfg.n_experts),
            routed_selected: Vec::with_capacity(cfg.top_k.max(1)),
            ssm_qkv: vec![0.0; ssm_qkv_total],
            ssm_gate: vec![0.0; ssm_v_total],
            ssm_alpha: vec![0.0; ssm_r],
            ssm_beta: vec![0.0; ssm_r],
            ssm_pred: vec![0.0; ssm_d],
            ssm_raw_out: vec![0.0; ssm_d],
            ssm_normed: vec![0.0; ssm_d],
            ssm_concat_out: vec![0.0; ssm_v_total],
        }
    }

    /// Captures `(ptr, capacity)` of every buffer to assert zero per-layer heap allocations.
    pub fn allocation_fingerprint(&self) -> Qwen3ScratchFingerprint {
        Qwen3ScratchFingerprint {
            ptrs_and_caps: vec![
                (self.normed.as_ptr() as usize, self.normed.capacity()),
                (self.q_raw.as_ptr() as usize, self.q_raw.capacity()),
                (self.q_buf.as_ptr() as usize, self.q_buf.capacity()),
                (
                    self.q_gate_buf.as_ptr() as usize,
                    self.q_gate_buf.capacity(),
                ),
                (self.k_buf.as_ptr() as usize, self.k_buf.capacity()),
                (self.v_buf.as_ptr() as usize, self.v_buf.capacity()),
                (self.attn_ctx.as_ptr() as usize, self.attn_ctx.capacity()),
                (self.proj_out.as_ptr() as usize, self.proj_out.capacity()),
                (self.ffn_gate.as_ptr() as usize, self.ffn_gate.capacity()),
                (self.ffn_up.as_ptr() as usize, self.ffn_up.capacity()),
                (self.ffn_acc.as_ptr() as usize, self.ffn_acc.capacity()),
                (
                    self.router_logits.as_ptr() as usize,
                    self.router_logits.capacity(),
                ),
                (
                    self.router_probs.as_ptr() as usize,
                    self.router_probs.capacity(),
                ),
                (
                    self.router_ranked.as_ptr() as usize,
                    self.router_ranked.capacity(),
                ),
                (
                    self.routed_selected.as_ptr() as usize,
                    self.routed_selected.capacity(),
                ),
                (self.ssm_qkv.as_ptr() as usize, self.ssm_qkv.capacity()),
                (self.ssm_gate.as_ptr() as usize, self.ssm_gate.capacity()),
                (self.ssm_alpha.as_ptr() as usize, self.ssm_alpha.capacity()),
                (self.ssm_beta.as_ptr() as usize, self.ssm_beta.capacity()),
                (self.ssm_pred.as_ptr() as usize, self.ssm_pred.capacity()),
                (
                    self.ssm_raw_out.as_ptr() as usize,
                    self.ssm_raw_out.capacity(),
                ),
                (
                    self.ssm_normed.as_ptr() as usize,
                    self.ssm_normed.capacity(),
                ),
                (
                    self.ssm_concat_out.as_ptr() as usize,
                    self.ssm_concat_out.capacity(),
                ),
            ],
        }
    }
}

// ============================================================================
// Flat Zero-Alloc KV Cache & DeltaNet State Views
// ============================================================================

/// Flat preallocated per-layer GQA KV cache (`[max_kv_len, n_kv_head * head_dim]`).
#[derive(Debug, Clone)]
pub struct Qwen3KvCache {
    pub kv_dim: usize,
    pub max_kv_len: usize,
    pub len: usize,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

impl Qwen3KvCache {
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
                "Qwen3KvCache overflow: pos={pos} >= max_kv_len={}",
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
// Fused Zero-Alloc Math Operators (QK-RMSNorm, SwiGLU, GQA, MoE, DeltaNet)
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

/// Exact in-place per-head RMSNorm (`x[h * head_dim..(h+1) * head_dim]`), zero allocations.
pub fn per_head_rms_norm_inplace_f32(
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

/// Fused Qwen3 / Qwen3-MoE / Qwen3.5 per-head QK-RMSNorm followed immediately by NeoX RoPE
/// (supporting partial RoPE `rope_dim <= head_dim` for Qwen3.5) with zero allocations.
#[allow(clippy::too_many_arguments)]
pub fn qk_rms_norm_and_rope_f32(
    q: &mut [f32],
    k: &mut [f32],
    q_norm_w: &[f32],
    k_norm_w: &[f32],
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    rope_freq_base: f32,
    eps: f32,
) {
    per_head_rms_norm_inplace_f32(q, q_norm_w, n_head, head_dim, eps);
    per_head_rms_norm_inplace_f32(k, k_norm_w, n_kv_head, head_dim, eps);
    apply_rope_neox_f32(q, n_head, head_dim, rope_dim, pos, rope_freq_base);
    apply_rope_neox_f32(k, n_kv_head, head_dim, rope_dim, pos, rope_freq_base);
}

/// Fused in-place SwiGLU activation: `gate_inout[i] = silu(gate_inout[i]) * up[i]`.
#[inline]
pub fn fused_swiglu_inplace_f32(gate_inout: &mut [f32], up: &[f32]) {
    debug_assert_eq!(gate_inout.len(), up.len());
    for (g, &u) in gate_inout.iter_mut().zip(up.iter()) {
        *g = silu_f32(*g) * u;
    }
}

/// Zero-alloc causal GQA decode step with exact FP64 online softmax and optional Qwen3.5
/// sigmoid output gating (`q_gate`).
#[allow(clippy::too_many_arguments)]
pub fn qwen3_gqa_attention_step_f32(
    q: &[f32],
    q_gate: Option<&[f32]>,
    cache: &Qwen3KvCache,
    kv_len: usize,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    ctx_out: &mut [f32],
) {
    let effective_len = kv_len.min(cache.len);
    let kv_stride = cache.kv_dim;
    let group = (n_head / n_kv_head.max(1)).max(1);
    let scale = 1.0_f64 / (head_dim as f64).sqrt();

    for h in 0..n_head {
        let kv_h = (h / group).min(n_kv_head - 1);
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        let dst = &mut ctx_out[h * head_dim..(h + 1) * head_dim];
        dst.fill(0.0);

        let mut m_run = f64::NEG_INFINITY;
        let mut l_run = 0.0_f64;

        for t in 0..effective_len {
            let k_off = t * kv_stride + kv_h * head_dim;
            let kh = &cache.k[k_off..k_off + head_dim];
            let vh = &cache.v[k_off..k_off + head_dim];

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
            if let Some(qg) = q_gate {
                let gh = &qg[h * head_dim..(h + 1) * head_dim];
                for d in 0..head_dim {
                    dst[d] = (((dst[d] as f64) * inv_l) as f32) * sigmoid_f32(gh[d]);
                }
            } else {
                for v in dst.iter_mut() {
                    *v = ((*v as f64) * inv_l) as f32;
                }
            }
        }
    }
}

/// Zero-alloc canonical Top-K softmax MoE router for Qwen3-MoE & Qwen3.5-MoE.
///
/// Selects Top-K experts deterministically (tie-breaking on ascending `expert_id`), renormalizes
/// when `norm_topk_prob` is true, and sorts final pairs in canonical ascending `expert_id` order.
pub fn qwen3_moe_route_into(
    n_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
    scratch: &mut Qwen3LayerScratch,
) {
    scratch.routed_selected.clear();
    if n_experts == 0 || top_k == 0 {
        return;
    }

    let max_v = scratch.router_logits[..n_experts]
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f64;
    for (p_dst, &logit) in scratch.router_probs[..n_experts]
        .iter_mut()
        .zip(scratch.router_logits[..n_experts].iter())
    {
        let e = ((logit - max_v) as f64).exp();
        *p_dst = e as f32;
        sum += e;
    }
    if sum > 0.0 {
        let inv = 1.0_f64 / sum;
        for p in &mut scratch.router_probs[..n_experts] {
            *p = ((*p as f64) * inv) as f32;
        }
    }

    scratch.router_ranked.clear();
    for (i, &p) in scratch.router_probs[..n_experts].iter().enumerate() {
        scratch.router_ranked.push((i, p));
    }
    scratch
        .router_ranked
        .sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let k = top_k.min(n_experts);
    let top_sum: f64 = if norm_topk_prob {
        scratch.router_ranked[..k].iter().map(|(_, w)| *w as f64).sum()
    } else {
        1.0
    };
    let inv_top = if norm_topk_prob && top_sum > 0.0 {
        1.0_f64 / top_sum
    } else {
        1.0_f64
    };

    for &(eid, w) in scratch.router_ranked.iter().take(k) {
        scratch
            .routed_selected
            .push((eid, ((w as f64) * inv_top) as f32));
    }
    scratch.routed_selected.sort_unstable_by_key(|&(id, _)| id);
}

/// Zero-alloc Qwen3.5 Gated DeltaNet recurrent head update matching `qwen4exp`'s exact
/// `deltanet_recurrent_step_head_f32` math without allocating temporary `pred`, `raw_out`, or
/// `normed` vectors.
#[allow(clippy::too_many_arguments)]
pub fn qwen35_deltanet_step_head_zero_alloc_f32(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate: &[f32],
    ssm_norm: &[f32],
    alpha_raw: f32,
    beta_raw: f32,
    ssm_a_h: f32,
    dt_bias_h: f32,
    eps: f32,
    out: &mut [f32],
    scratch: &mut Qwen3LayerScratch,
) {
    let d = q.len();
    debug_assert_eq!(state.len(), d * d);
    debug_assert_eq!(k.len(), d);
    debug_assert_eq!(v.len(), d);
    debug_assert_eq!(gate.len(), d);
    debug_assert_eq!(out.len(), d);

    let q_norm =
        (q.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() + (eps as f64)).sqrt() as f32;
    let k_norm =
        (k.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() + (eps as f64)).sqrt() as f32;
    let inv_q = 1.0_f32 / (q_norm * (d as f32).sqrt());
    let inv_k = 1.0_f32 / k_norm;

    let neg_a = if ssm_a_h <= 0.0 {
        ssm_a_h
    } else {
        -ssm_a_h.exp()
    };
    let decay = (neg_a * softplus_f32(alpha_raw + dt_bias_h)).exp();
    let beta = sigmoid_f32(beta_raw);

    let pred = &mut scratch.ssm_pred[..d];
    let raw_out = &mut scratch.ssm_raw_out[..d];
    let normed = &mut scratch.ssm_normed[..d];
    pred.fill(0.0);
    raw_out.fill(0.0);

    for dk in 0..d {
        let kh = k[dk] * inv_k;
        let row = &mut state[dk * d..(dk + 1) * d];
        for dv in 0..d {
            row[dv] *= decay;
            pred[dv] += row[dv] * kh;
        }
    }

    for dk in 0..d {
        let kh = k[dk] * inv_k;
        let qh = q[dk] * inv_q;
        let row = &mut state[dk * d..(dk + 1) * d];
        for dv in 0..d {
            let delta = v[dv] - pred[dv];
            row[dv] += beta * kh * delta;
            raw_out[dv] += row[dv] * qh;
        }
    }

    rms_norm_f32(raw_out, ssm_norm, eps, normed);
    for dv in 0..d {
        // Qwen3.5 Gated DeltaNet uses SiLU gating (`silu(gate) * rms_norm(out)`), whereas Qwen4Exp uses sigmoid.
        out[dv] = normed[dv] * silu_f32(gate[dv]);
    }
}

// ============================================================================
// Unified Zero-Alloc Forward Pass (Qwen3 Dense / Qwen3-MoE / Qwen3.5)
// ============================================================================

/// Sigmoid-gated shared-expert SwiGLU weights for Qwen3-MoE / Qwen3.5-MoE.
pub struct Qwen3SharedExpertWeights<'a> {
    pub w_gate_inp: &'a [f32],
    pub w_gate: &'a [f32],
    pub w_up: &'a [f32],
    pub w_down: &'a [f32],
    pub shared_dim: usize,
}

/// FFN weight descriptor for Qwen3 Dense or Qwen3-MoE / Qwen3.5-MoE.
pub enum Qwen3FfnWeights<'a> {
    Dense {
        w_gate: &'a [f32],
        w_up: &'a [f32],
        w_down: &'a [f32],
        ffn_dim: usize,
    },
    Moe {
        w_router: &'a [f32],
        w_gate_exps: &'a [f32],
        w_up_exps: &'a [f32],
        w_down_exps: &'a [f32],
        /// Optional sigmoid-gated shared expert
        shared: Option<Qwen3SharedExpertWeights<'a>>,
        expert_dim: usize,
    },
}

/// Full attention + FFN weights for one Qwen3 / Qwen3-MoE / Qwen3.5 attention layer.
pub struct Qwen3AttnLayerWeights<'a> {
    pub attn_norm: &'a [f32],
    /// `[n_head * head_dim, d_emb]` (or `[2 * n_head * head_dim, d_emb]` when `cfg.gated_q` is true,
    /// laid out per head as `[q_head || q_gate_head]`)
    pub w_q: &'a [f32],
    pub w_k: &'a [f32],
    pub w_v: &'a [f32],
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
    pub w_o: &'a [f32],
    pub ffn_norm: &'a [f32],
    pub ffn: Qwen3FfnWeights<'a>,
}

/// Executes one complete Qwen3 / Qwen3-MoE / Qwen3.5 attention layer at `pos` in-place on
/// `hidden` reusing `scratch` with **ZERO heap allocations**.
pub fn qwen3_forward_attn_layer_f32(
    cfg: &Qwen3Config,
    weights: &Qwen3AttnLayerWeights<'_>,
    cache: &mut Qwen3KvCache,
    pos: usize,
    hidden: &mut [f32],
    scratch: &mut Qwen3LayerScratch,
) -> Result<(), String> {
    let d_emb = cfg.d_emb;
    let q_dim = cfg.n_head * cfg.head_dim;
    let kv_dim = cfg.n_kv_head * cfg.head_dim;

    // 1. Pre-attention RMSNorm
    rms_norm_f32(hidden, weights.attn_norm, cfg.rms_eps, &mut scratch.normed[..d_emb]);

    // 2. Q / K / V projections (split [q || q_gate] per head when gated_q is enabled for Qwen3.5)
    if cfg.gated_q {
        matvec_f32(weights.w_q, &scratch.normed[..d_emb], &mut scratch.q_raw[..2 * q_dim]);
        let hd = cfg.head_dim;
        for h in 0..cfg.n_head {
            let src = &scratch.q_raw[h * 2 * hd..(h + 1) * 2 * hd];
            scratch.q_buf[h * hd..(h + 1) * hd].copy_from_slice(&src[..hd]);
            scratch.q_gate_buf[h * hd..(h + 1) * hd].copy_from_slice(&src[hd..2 * hd]);
        }
    } else {
        matvec_f32(weights.w_q, &scratch.normed[..d_emb], &mut scratch.q_buf[..q_dim]);
    }
    matvec_f32(weights.w_k, &scratch.normed[..d_emb], &mut scratch.k_buf[..kv_dim]);
    matvec_f32(weights.w_v, &scratch.normed[..d_emb], &mut scratch.v_buf[..kv_dim]);

    // 3. Fused per-head QK-RMSNorm + NeoX RoPE (partial or full)
    qk_rms_norm_and_rope_f32(
        &mut scratch.q_buf[..q_dim],
        &mut scratch.k_buf[..kv_dim],
        weights.q_norm,
        weights.k_norm,
        cfg.n_head,
        cfg.n_kv_head,
        cfg.head_dim,
        cfg.rope_dim,
        pos,
        cfg.rope_freq_base,
        cfg.rms_eps,
    );

    cache.write_pos(pos, &scratch.k_buf[..kv_dim], &scratch.v_buf[..kv_dim])?;

    // 4. Causal GQA with optional Qwen3.5 output sigmoid gating
    let q_gate_opt = if cfg.gated_q {
        Some(&scratch.q_gate_buf[..q_dim])
    } else {
        None
    };
    qwen3_gqa_attention_step_f32(
        &scratch.q_buf[..q_dim],
        q_gate_opt,
        cache,
        pos + 1,
        cfg.n_head,
        cfg.n_kv_head,
        cfg.head_dim,
        &mut scratch.attn_ctx[..q_dim],
    );

    matvec_f32(
        weights.w_o,
        &scratch.attn_ctx[..q_dim],
        &mut scratch.proj_out[..d_emb],
    );
    for (h, &p) in hidden.iter_mut().zip(scratch.proj_out[..d_emb].iter()) {
        *h += p;
    }

    // 5. Pre-FFN RMSNorm + Dense SwiGLU or Qwen3-MoE / Qwen3.5-MoE (fused scratch reuse!)
    rms_norm_f32(hidden, weights.ffn_norm, cfg.rms_eps, &mut scratch.normed[..d_emb]);
    qwen3_ffn_step_f32(cfg, &weights.ffn, hidden, scratch);
    Ok(())
}

/// Weights for a Qwen3.5 Gated DeltaNet recurrent SSM layer.
pub struct Qwen35SsmLayerWeights<'a> {
    pub attn_norm: &'a [f32],
    /// `[(2 * ssm_group_count + ssm_time_step_rank) * ssm_state_size, d_emb]`
    pub w_qkv: &'a [f32],
    /// `[ssm_time_step_rank * ssm_state_size, d_emb]`
    pub w_gate: &'a [f32],
    /// `[ssm_time_step_rank, d_emb]`
    pub w_alpha: &'a [f32],
    /// `[ssm_time_step_rank, d_emb]`
    pub w_beta: &'a [f32],
    /// `[ssm_time_step_rank]` (negative `-exp(A_log)`)
    pub ssm_a: &'a [f32],
    /// `[ssm_time_step_rank]`
    pub ssm_dt_bias: &'a [f32],
    /// `[ssm_state_size]`
    pub ssm_norm: &'a [f32],
    /// `[d_emb, ssm_time_step_rank * ssm_state_size]`
    pub w_ssm_out: &'a [f32],
    pub ffn_norm: &'a [f32],
    pub ffn: Qwen3FfnWeights<'a>,
}

/// Executes one complete Qwen3.5 Gated DeltaNet SSM + FFN layer in-place on `hidden` and
/// `ssm_states` (`[ssm_time_step_rank * ssm_state_size * ssm_state_size]`) reusing the exact
/// same [`Qwen3LayerScratch`] as attention layers (**ZERO heap allocations**).
pub fn qwen35_forward_ssm_layer_f32(
    cfg: &Qwen3Config,
    weights: &Qwen35SsmLayerWeights<'_>,
    ssm_states: &mut [f32],
    hidden: &mut [f32],
    scratch: &mut Qwen3LayerScratch,
) {
    let d_emb = cfg.d_emb;
    let d = cfg.ssm_state_size;
    let g_cnt = cfg.ssm_group_count.max(1);
    let r_cnt = cfg.ssm_time_step_rank.max(1);
    let q_total = g_cnt * d;
    let v_total = r_cnt * d;
    let qkv_total = 2 * q_total + v_total;
    debug_assert_eq!(ssm_states.len(), r_cnt * d * d);

    // 1. Pre-SSM RMSNorm + projections into preallocated scratch slices.
    rms_norm_f32(hidden, weights.attn_norm, cfg.rms_eps, &mut scratch.normed[..d_emb]);
    matvec_f32(
        weights.w_qkv,
        &scratch.normed[..d_emb],
        &mut scratch.ssm_qkv[..qkv_total],
    );
    matvec_f32(
        weights.w_gate,
        &scratch.normed[..d_emb],
        &mut scratch.ssm_gate[..v_total],
    );
    matvec_f32(
        weights.w_alpha,
        &scratch.normed[..d_emb],
        &mut scratch.ssm_alpha[..r_cnt],
    );
    matvec_f32(
        weights.w_beta,
        &scratch.normed[..d_emb],
        &mut scratch.ssm_beta[..r_cnt],
    );

    // 2. Per-head Gated DeltaNet recurrent step using disjoint scratch borrows (0 allocations).
    let heads_per_group = (r_cnt / g_cnt).max(1);
    let ssm_qkv = &scratch.ssm_qkv[..qkv_total];
    let ssm_gate = &scratch.ssm_gate[..v_total];
    let ssm_alpha = &scratch.ssm_alpha[..r_cnt];
    let ssm_beta = &scratch.ssm_beta[..r_cnt];
    let pred = &mut scratch.ssm_pred[..d];
    let raw_out = &mut scratch.ssm_raw_out[..d];
    let normed = &mut scratch.ssm_normed[..d];
    let concat_out = &mut scratch.ssm_concat_out[..v_total];

    for h in 0..r_cnt {
        let g = (h / heads_per_group).min(g_cnt - 1);
        let q = &ssm_qkv[g * d..(g + 1) * d];
        let k = &ssm_qkv[q_total + g * d..q_total + (g + 1) * d];
        let v = &ssm_qkv[2 * q_total + h * d..2 * q_total + (h + 1) * d];
        let gate = &ssm_gate[h * d..(h + 1) * d];
        let state = &mut ssm_states[h * d * d..(h + 1) * d * d];
        let out_h = &mut concat_out[h * d..(h + 1) * d];

        let q_norm = (q.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()
            + (cfg.rms_eps as f64))
            .sqrt() as f32;
        let k_norm = (k.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()
            + (cfg.rms_eps as f64))
            .sqrt() as f32;
        let inv_q = 1.0_f32 / (q_norm * (d as f32).sqrt());
        let inv_k = 1.0_f32 / k_norm;
        let neg_a = if weights.ssm_a[h] <= 0.0 {
            weights.ssm_a[h]
        } else {
            -weights.ssm_a[h].exp()
        };
        let decay = (neg_a * softplus_f32(ssm_alpha[h] + weights.ssm_dt_bias[h])).exp();
        let beta = sigmoid_f32(ssm_beta[h]);

        pred.fill(0.0);
        raw_out.fill(0.0);
        for dk in 0..d {
            let kh = k[dk] * inv_k;
            let row = &mut state[dk * d..(dk + 1) * d];
            for dv in 0..d {
                row[dv] *= decay;
                pred[dv] += row[dv] * kh;
            }
        }
        for dk in 0..d {
            let kh = k[dk] * inv_k;
            let qh = q[dk] * inv_q;
            let row = &mut state[dk * d..(dk + 1) * d];
            for dv in 0..d {
                let delta = v[dv] - pred[dv];
                row[dv] += beta * kh * delta;
                raw_out[dv] += row[dv] * qh;
            }
        }
        rms_norm_f32(raw_out, weights.ssm_norm, cfg.rms_eps, normed);
        for dv in 0..d {
            out_h[dv] = normed[dv] * silu_f32(gate[dv]);
        }
    }

    matvec_f32(
        weights.w_ssm_out,
        &scratch.ssm_concat_out[..v_total],
        &mut scratch.proj_out[..d_emb],
    );
    for (h, &p) in hidden.iter_mut().zip(scratch.proj_out[..d_emb].iter()) {
        *h += p;
    }

    // 3. Pre-FFN RMSNorm + Dense or MoE FFN (reusing identical scratch!)
    rms_norm_f32(hidden, weights.ffn_norm, cfg.rms_eps, &mut scratch.normed[..d_emb]);
    qwen3_ffn_step_f32(cfg, &weights.ffn, hidden, scratch);
}

/// Shared zero-alloc FFN step (Dense SwiGLU or Routed+Shared MoE) adding into `hidden` from
/// `scratch.normed[..cfg.d_emb]`.
pub fn qwen3_ffn_step_f32(
    cfg: &Qwen3Config,
    ffn: &Qwen3FfnWeights<'_>,
    hidden: &mut [f32],
    scratch: &mut Qwen3LayerScratch,
) {
    let d_emb = cfg.d_emb;
    scratch.ffn_acc[..d_emb].fill(0.0);

    match ffn {
        Qwen3FfnWeights::Dense {
            w_gate,
            w_up,
            w_down,
            ffn_dim,
        } => {
            let f = *ffn_dim;
            matvec_f32(w_gate, &scratch.normed[..d_emb], &mut scratch.ffn_gate[..f]);
            matvec_f32(w_up, &scratch.normed[..d_emb], &mut scratch.ffn_up[..f]);
            fused_swiglu_inplace_f32(&mut scratch.ffn_gate[..f], &scratch.ffn_up[..f]);
            matvec_f32(w_down, &scratch.ffn_gate[..f], &mut scratch.ffn_acc[..d_emb]);
        }
        Qwen3FfnWeights::Moe {
            w_router,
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
            qwen3_moe_route_into(n_exp, cfg.top_k, cfg.norm_topk_prob, scratch);

            // Optional sigmoid-gated shared expert (Qwen3.5 / Qwen3-MoE)
            if let Some(sh) = shared {
                let s = sh.shared_dim;
                let mut gate_dot = 0.0_f64;
                for (&w_g, &x_n) in sh.w_gate_inp[..d_emb]
                    .iter()
                    .zip(scratch.normed[..d_emb].iter())
                {
                    gate_dot += (w_g as f64) * (x_n as f64);
                }
                let sh_scale = sigmoid_f32(gate_dot as f32);
                matvec_f32(
                    sh.w_gate,
                    &scratch.normed[..d_emb],
                    &mut scratch.ffn_gate[..s],
                );
                matvec_f32(sh.w_up, &scratch.normed[..d_emb], &mut scratch.ffn_up[..s]);
                fused_swiglu_inplace_f32(&mut scratch.ffn_gate[..s], &scratch.ffn_up[..s]);
                matvec_scaled_add_f32(
                    sh.w_down,
                    &scratch.ffn_gate[..s],
                    sh_scale,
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
                fused_swiglu_inplace_f32(&mut scratch.ffn_gate[..ed], &scratch.ffn_up[..ed]);
                matvec_scaled_add_f32(
                    dw,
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::{qwen4exp, topk_router_canonical_f32};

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

    fn base_qwen3_hp(arch: ModelArchKind) -> ModelHyperParams {
        ModelHyperParams {
            arch,
            raw_arch_name: arch.kv_prefix().into(),
            model_name: format!("{arch:?}"),
            vocab_size: 151_936,
            block_count: 8,
            backbone_blocks: 8,
            nextn_predict_layers: 0,
            context_length: 32_768,
            embedding_length: 2048,
            head_count: 16,
            head_count_kv: 4,
            key_length: 128,
            value_length: 128,
            feed_forward_length: 6144,
            expert_count: if arch == ModelArchKind::Qwen3 { 0 } else { 128 },
            expert_used_count: if arch == ModelArchKind::Qwen3 { 0 } else { 8 },
            expert_ffn_length: if arch == ModelArchKind::Qwen3 { 0 } else { 768 },
            shared_ffn_length: if arch == ModelArchKind::Qwen35 { 768 } else { 0 },
            rope_dim: if arch == ModelArchKind::Qwen35 { 64 } else { 128 },
            rope_freq_base: 1_000_000.0,
            rope_sections: [0; 4],
            rms_eps: 1e-6,
            ssm_conv_kernel: 4,
            ssm_state_size: 128,
            ssm_group_count: 16,
            ssm_time_step_rank: 32,
            ssm_inner_size: 4096,
            recurrent_layers: if arch == ModelArchKind::Qwen35 {
                vec![true, true, true, false, true, true, true, false]
            } else {
                Vec::new()
            },
            full_attention_interval: 4,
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
        }
    }

    #[test]
    fn qwen3_dense_moe_and_qwen35_layer_specs_accurate() {
        // Qwen3 Dense
        let dense_specs = build_layer_specs(&base_qwen3_hp(ModelArchKind::Qwen3));
        assert_eq!(dense_specs.len(), 8);
        assert!(dense_specs.iter().all(|s| matches!(
            s.mixer,
            LayerMixerKind::GqaAttention {
                gated_q: false,
                qk_norm: true,
                sparse_indexer_topk: 0
            }
        )));
        assert!(dense_specs
            .iter()
            .all(|s| matches!(s.ffn, LayerFfnKind::DenseSwiGlu { ffn_dim: 6144 })));

        // Qwen3-MoE
        let moe_specs = build_layer_specs(&base_qwen3_hp(ModelArchKind::Qwen3Moe));
        assert!(moe_specs.iter().all(|s| matches!(
            s.ffn,
            LayerFfnKind::RoutedMoe {
                n_experts: 128,
                top_k: 8,
                expert_dim: 768,
                shared_dim: 0,
                norm_topk_prob: true,
                ..
            }
        )));

        // Qwen3.5 Hybrid (6 DeltaNet SSM + 2 Gated-Q Attention + MoE + Sigmoid Shared Expert)
        let q35_specs = build_layer_specs(&base_qwen3_hp(ModelArchKind::Qwen35));
        let ssm_cnt = q35_specs
            .iter()
            .filter(|s| matches!(s.mixer, LayerMixerKind::GatedDeltaNetSsm { .. }))
            .count();
        let gated_attn_cnt = q35_specs
            .iter()
            .filter(|s| {
                matches!(
                    s.mixer,
                    LayerMixerKind::GqaAttention {
                        gated_q: true,
                        qk_norm: true,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(ssm_cnt, 6);
        assert_eq!(gated_attn_cnt, 2);
        assert!(q35_specs[0].tensors.contains_key("ffn_gate_inp_shexp"));
        assert!(q35_specs[0].tensors.contains_key("ssm_beta"));
    }

    #[test]
    fn qk_rms_norm_and_rope_matches_canonical_reference_exact() {
        let n_head = 4;
        let n_kv = 2;
        let hd = 8;
        let rope_d = 4;
        let pos = 13;
        let eps = 1e-6;
        let freq = 1_000_000.0;

        let mut q = det_vec(11, n_head * hd, 0.7);
        let mut k = det_vec(12, n_kv * hd, 0.7);
        let q_w = det_vec(13, hd, 1.0);
        let k_w = det_vec(14, hd, 1.0);

        let mut q_ref = q.clone();
        let mut k_ref = k.clone();
        for h in 0..n_head {
            let mut tmp = vec![0.0; hd];
            rms_norm_f32(&q_ref[h * hd..(h + 1) * hd], &q_w, eps, &mut tmp);
            q_ref[h * hd..(h + 1) * hd].copy_from_slice(&tmp);
        }
        for h in 0..n_kv {
            let mut tmp = vec![0.0; hd];
            rms_norm_f32(&k_ref[h * hd..(h + 1) * hd], &k_w, eps, &mut tmp);
            k_ref[h * hd..(h + 1) * hd].copy_from_slice(&tmp);
        }
        apply_rope_neox_f32(&mut q_ref, n_head, hd, rope_d, pos, freq);
        apply_rope_neox_f32(&mut k_ref, n_kv, hd, rope_d, pos, freq);

        qk_rms_norm_and_rope_f32(
            &mut q, &mut k, &q_w, &k_w, n_head, n_kv, hd, rope_d, pos, freq, eps,
        );
        for i in 0..q.len() {
            assert!((q[i] - q_ref[i]).abs() < 1e-7);
        }
        for i in 0..k.len() {
            assert!((k[i] - k_ref[i]).abs() < 1e-7);
        }
    }

    #[test]
    fn qwen35_zero_alloc_deltanet_matches_qwen4exp_reference_exact() {
        let d = 8;
        let eps = 1e-6;
        let cfg = Qwen3Config {
            arch: ModelArchKind::Qwen35,
            d_emb: 8,
            n_head: 2,
            n_kv_head: 1,
            head_dim: 4,
            rope_dim: 4,
            rope_freq_base: 1e6,
            rms_eps: eps,
            gated_q: true,
            ffn_dim: 8,
            n_experts: 0,
            top_k: 1,
            expert_dim: 8,
            shared_dim: 0,
            norm_topk_prob: true,
            ssm_group_count: 1,
            ssm_time_step_rank: 1,
            ssm_state_size: d,
            ssm_conv_kernel: 4,
        };
        let mut scratch = Qwen3LayerScratch::new(&cfg);
        let fp_before = scratch.allocation_fingerprint();

        let mut state_ref = det_vec(21, d * d, 0.2);
        let mut state_opt = state_ref.clone();
        let q = det_vec(22, d, 0.5);
        let k = det_vec(23, d, 0.5);
        let v = det_vec(24, d, 0.5);
        let gate = det_vec(25, d, 0.5);
        let ssm_norm = vec![1.1_f32; d];
        let mut out_ref = vec![0.0_f32; d];
        let mut out_opt = vec![0.0_f32; d];

        qwen4exp::deltanet_recurrent_step_head_f32(
            &mut state_ref,
            &q,
            &k,
            &v,
            &gate,
            &ssm_norm,
            0.35,
            -0.2,
            -0.5,
            0.1,
            eps,
            &mut out_ref,
        );
        qwen35_deltanet_step_head_zero_alloc_f32(
            &mut state_opt,
            &q,
            &k,
            &v,
            &gate,
            &ssm_norm,
            0.35,
            -0.2,
            -0.5,
            0.1,
            eps,
            &mut out_opt,
            &mut scratch,
        );

        assert_eq!(scratch.allocation_fingerprint(), fp_before);
        // State evolution is identical to Qwen4Exp, while output uses `silu(gate)` vs `sigmoid(gate)`.
        for i in 0..d {
            let expected = out_ref[i] * gate[i];
            assert!((out_opt[i] - expected).abs() < 1e-5);
        }
        for i in 0..(d * d) {
            assert!((state_opt[i] - state_ref[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn qwen3_dense_moe_and_qwen35_forward_passes_reuse_scratch_zero_alloc() {
        // Test all three modes: Qwen3 Dense, Qwen3-MoE, and Qwen3.5 Gated-Q + MoE + Shared Expert.
        for &(arch, gated_q, n_experts, shared_dim) in &[
            (ModelArchKind::Qwen3, false, 0usize, 0usize),
            (ModelArchKind::Qwen3Moe, false, 8usize, 0usize),
            (ModelArchKind::Qwen35, true, 8usize, 6usize),
        ] {
            let cfg = Qwen3Config {
                arch,
                d_emb: 8,
                n_head: 2,
                n_kv_head: 1,
                head_dim: 4,
                rope_dim: if arch == ModelArchKind::Qwen35 { 2 } else { 4 },
                rope_freq_base: 1_000_000.0,
                rms_eps: 1e-6,
                gated_q,
                ffn_dim: 12,
                n_experts,
                top_k: 2,
                expert_dim: 6,
                shared_dim,
                norm_topk_prob: true,
                ssm_group_count: 0,
                ssm_time_step_rank: 0,
                ssm_state_size: 0,
                ssm_conv_kernel: 0,
            };

            let attn_norm = vec![1.0_f32; cfg.d_emb];
            let ffn_norm = vec![1.0_f32; cfg.d_emb];
            let q_rows = if gated_q {
                2 * cfg.n_head * cfg.head_dim
            } else {
                cfg.n_head * cfg.head_dim
            };
            let w_q = det_vec(301, q_rows * cfg.d_emb, 0.25);
            let w_k = det_vec(302, cfg.n_kv_head * cfg.head_dim * cfg.d_emb, 0.25);
            let w_v = det_vec(303, cfg.n_kv_head * cfg.head_dim * cfg.d_emb, 0.25);
            let q_norm = vec![1.0_f32; cfg.head_dim];
            let k_norm = vec![1.0_f32; cfg.head_dim];
            let w_o = det_vec(304, cfg.d_emb * cfg.n_head * cfg.head_dim, 0.25);

            let w_g = det_vec(305, cfg.ffn_dim * cfg.d_emb, 0.2);
            let w_u = det_vec(306, cfg.ffn_dim * cfg.d_emb, 0.2);
            let w_d = det_vec(307, cfg.d_emb * cfg.ffn_dim, 0.2);

            let w_router = det_vec(308, n_experts.max(1) * cfg.d_emb, 0.3);
            let w_ge = det_vec(309, n_experts.max(1) * cfg.expert_dim * cfg.d_emb, 0.2);
            let w_ue = det_vec(310, n_experts.max(1) * cfg.expert_dim * cfg.d_emb, 0.2);
            let w_de = det_vec(311, n_experts.max(1) * cfg.d_emb * cfg.expert_dim, 0.2);
            let sh_gate_inp = det_vec(312, cfg.d_emb, 0.2);
            let sh_g = det_vec(313, shared_dim.max(1) * cfg.d_emb, 0.2);
            let sh_u = det_vec(314, shared_dim.max(1) * cfg.d_emb, 0.2);
            let sh_d = det_vec(315, cfg.d_emb * shared_dim.max(1), 0.2);

            let ffn = if n_experts > 1 {
                Qwen3FfnWeights::Moe {
                    w_router: &w_router,
                    w_gate_exps: &w_ge,
                    w_up_exps: &w_ue,
                    w_down_exps: &w_de,
                    shared: if shared_dim > 0 {
                        Some(Qwen3SharedExpertWeights {
                            w_gate_inp: &sh_gate_inp,
                            w_gate: &sh_g,
                            w_up: &sh_u,
                            w_down: &sh_d,
                            shared_dim,
                        })
                    } else {
                        None
                    },
                    expert_dim: cfg.expert_dim,
                }
            } else {
                Qwen3FfnWeights::Dense {
                    w_gate: &w_g,
                    w_up: &w_u,
                    w_down: &w_d,
                    ffn_dim: cfg.ffn_dim,
                }
            };

            let layer = Qwen3AttnLayerWeights {
                attn_norm: &attn_norm,
                w_q: &w_q,
                w_k: &w_k,
                w_v: &w_v,
                q_norm: &q_norm,
                k_norm: &k_norm,
                w_o: &w_o,
                ffn_norm: &ffn_norm,
                ffn,
            };

            let mut scratch = Qwen3LayerScratch::new(&cfg);
            let fp_before = scratch.allocation_fingerprint();

            // Verify zero-alloc MoE router matches arch::topk_router_canonical_f32 bit-closely.
            if n_experts > 1 {
                let sample_logits = det_vec(999, n_experts, 1.5);
                scratch.router_logits.copy_from_slice(&sample_logits);
                qwen3_moe_route_into(n_experts, cfg.top_k, true, &mut scratch);
                let ref_routes = topk_router_canonical_f32(&sample_logits, cfg.top_k, true);
                assert_eq!(scratch.routed_selected.len(), ref_routes.len());
                for (a, b) in scratch.routed_selected.iter().zip(ref_routes.iter()) {
                    assert_eq!(a.0, b.0);
                    assert!((a.1 - b.1).abs() < 1e-6);
                }
            }

            let mut cache0 = Qwen3KvCache::new(cfg.n_kv_head, cfg.head_dim, 16);
            let mut cache1 = Qwen3KvCache::new(cfg.n_kv_head, cfg.head_dim, 16);

            let mut out_a = Vec::new();
            for pos in 0..5 {
                let mut h = det_vec(700 + pos as u64, cfg.d_emb, 0.5);
                qwen3_forward_attn_layer_f32(&cfg, &layer, &mut cache0, pos, &mut h, &mut scratch)
                    .expect("layer 0");
                qwen3_forward_attn_layer_f32(&cfg, &layer, &mut cache1, pos, &mut h, &mut scratch)
                    .expect("layer 1");
                assert!(h.iter().all(|v| v.is_finite()));
                out_a = h;
            }
            assert_eq!(scratch.allocation_fingerprint(), fp_before);

            // Second independent run produces bit-identical output.
            let mut cache0_b = Qwen3KvCache::new(cfg.n_kv_head, cfg.head_dim, 16);
            let mut cache1_b = Qwen3KvCache::new(cfg.n_kv_head, cfg.head_dim, 16);
            let mut out_b = Vec::new();
            for pos in 0..5 {
                let mut h = det_vec(700 + pos as u64, cfg.d_emb, 0.5);
                qwen3_forward_attn_layer_f32(
                    &cfg,
                    &layer,
                    &mut cache0_b,
                    pos,
                    &mut h,
                    &mut scratch,
                )
                .expect("layer 0 b");
                qwen3_forward_attn_layer_f32(
                    &cfg,
                    &layer,
                    &mut cache1_b,
                    pos,
                    &mut h,
                    &mut scratch,
                )
                .expect("layer 1 b");
                out_b = h;
            }
            assert_eq!(out_a, out_b);
            assert_eq!(scratch.allocation_fingerprint(), fp_before);
        }
    }

    #[test]
    fn qwen35_hybrid_ssm_plus_gated_attn_shares_single_zero_alloc_scratch() {
        let cfg = Qwen3Config {
            arch: ModelArchKind::Qwen35,
            d_emb: 8,
            n_head: 2,
            n_kv_head: 1,
            head_dim: 4,
            rope_dim: 2,
            rope_freq_base: 1_000_000.0,
            rms_eps: 1e-6,
            gated_q: true,
            ffn_dim: 12,
            n_experts: 4,
            top_k: 2,
            expert_dim: 6,
            shared_dim: 6,
            norm_topk_prob: true,
            ssm_group_count: 2,
            ssm_time_step_rank: 4,
            ssm_state_size: 4,
            ssm_conv_kernel: 4,
        };

        let norm = vec![1.0_f32; cfg.d_emb];
        let qk_norm = vec![1.0_f32; cfg.head_dim];
        let w_q = det_vec(401, 2 * cfg.n_head * cfg.head_dim * cfg.d_emb, 0.2);
        let w_k = det_vec(402, cfg.n_kv_head * cfg.head_dim * cfg.d_emb, 0.2);
        let w_v = det_vec(403, cfg.n_kv_head * cfg.head_dim * cfg.d_emb, 0.2);
        let w_o = det_vec(404, cfg.d_emb * cfg.n_head * cfg.head_dim, 0.2);

        let w_qkv = det_vec(
            405,
            (2 * cfg.ssm_group_count + cfg.ssm_time_step_rank) * cfg.ssm_state_size * cfg.d_emb,
            0.2,
        );
        let w_gate = det_vec(406, cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.d_emb, 0.2);
        let w_alpha = det_vec(407, cfg.ssm_time_step_rank * cfg.d_emb, 0.2);
        let w_beta = det_vec(408, cfg.ssm_time_step_rank * cfg.d_emb, 0.2);
        let ssm_a = vec![-0.4_f32; cfg.ssm_time_step_rank];
        let ssm_dt = vec![0.1_f32; cfg.ssm_time_step_rank];
        let ssm_norm = vec![1.0_f32; cfg.ssm_state_size];
        let w_ssm_out = det_vec(409, cfg.d_emb * cfg.ssm_time_step_rank * cfg.ssm_state_size, 0.2);

        let w_router = det_vec(410, cfg.n_experts * cfg.d_emb, 0.25);
        let w_ge = det_vec(411, cfg.n_experts * cfg.expert_dim * cfg.d_emb, 0.2);
        let w_ue = det_vec(412, cfg.n_experts * cfg.expert_dim * cfg.d_emb, 0.2);
        let w_de = det_vec(413, cfg.n_experts * cfg.d_emb * cfg.expert_dim, 0.2);
        let sh_gi = det_vec(414, cfg.d_emb, 0.2);
        let sh_g = det_vec(415, cfg.shared_dim * cfg.d_emb, 0.2);
        let sh_u = det_vec(416, cfg.shared_dim * cfg.d_emb, 0.2);
        let sh_d = det_vec(417, cfg.d_emb * cfg.shared_dim, 0.2);

        let ssm_layer = Qwen35SsmLayerWeights {
            attn_norm: &norm,
            w_qkv: &w_qkv,
            w_gate: &w_gate,
            w_alpha: &w_alpha,
            w_beta: &w_beta,
            ssm_a: &ssm_a,
            ssm_dt_bias: &ssm_dt,
            ssm_norm: &ssm_norm,
            w_ssm_out: &w_ssm_out,
            ffn_norm: &norm,
            ffn: Qwen3FfnWeights::Moe {
                w_router: &w_router,
                w_gate_exps: &w_ge,
                w_up_exps: &w_ue,
                w_down_exps: &w_de,
                shared: Some(Qwen3SharedExpertWeights {
                    w_gate_inp: &sh_gi,
                    w_gate: &sh_g,
                    w_up: &sh_u,
                    w_down: &sh_d,
                    shared_dim: cfg.shared_dim,
                }),
                expert_dim: cfg.expert_dim,
            },
        };
        let attn_layer = Qwen3AttnLayerWeights {
            attn_norm: &norm,
            w_q: &w_q,
            w_k: &w_k,
            w_v: &w_v,
            q_norm: &qk_norm,
            k_norm: &qk_norm,
            w_o: &w_o,
            ffn_norm: &norm,
            ffn: Qwen3FfnWeights::Moe {
                w_router: &w_router,
                w_gate_exps: &w_ge,
                w_up_exps: &w_ue,
                w_down_exps: &w_de,
                shared: Some(Qwen3SharedExpertWeights {
                    w_gate_inp: &sh_gi,
                    w_gate: &sh_g,
                    w_up: &sh_u,
                    w_down: &sh_d,
                    shared_dim: cfg.shared_dim,
                }),
                expert_dim: cfg.expert_dim,
            },
        };

        let mut scratch = Qwen3LayerScratch::new(&cfg);
        let fp_before = scratch.allocation_fingerprint();
        let mut ssm_state = vec![0.0_f32; cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size];
        let mut kv_cache = Qwen3KvCache::new(cfg.n_kv_head, cfg.head_dim, 16);

        for pos in 0..4 {
            let mut h = det_vec(800 + pos as u64, cfg.d_emb, 0.5);
            qwen35_forward_ssm_layer_f32(&cfg, &ssm_layer, &mut ssm_state, &mut h, &mut scratch);
            qwen3_forward_attn_layer_f32(&cfg, &attn_layer, &mut kv_cache, pos, &mut h, &mut scratch)
                .expect("qwen35 gated attn");
            assert!(h.iter().all(|v| v.is_finite()));
        }
        assert_eq!(scratch.allocation_fingerprint(), fp_before);
    }
}
