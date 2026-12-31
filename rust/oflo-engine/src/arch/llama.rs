//! Llama 3 Dense & Llama 4 MoE (`iRoPE` chunked-RoPE / global-NoPE + shared/routed MoE overlap)
//! architecture blueprint & zero-alloc canonical FP32 operators.
//!
//! Production-grade coverage for both Llama generations:
//! - **Llama 3 Dense (3.0 / 3.1 / 3.2 / 3.3)**: Standard pre-norm GQA + smooth NTK-by-parts
//!   Llama 3 RoPE scaling (`low_freq_factor=1.0`, `high_freq_factor=4.0`, `old_ctx=8192`) +
//!   fused SwiGLU FFN with zero per-layer allocations.
//! - **Llama 4 MoE (Scout 16E / Maverick 128E)**:
//!   - **iRoPE (Interleaved Chunked-RoPE + Global NoPE)**:
//!     - Local Chunked-RoPE layers (`(l + 1) % nope_interval != 0`): chunked causal attention
//!       over `[chunk_start..=pos]` (`chunk_size = 8192`), parameter-free per-head L2 QK-norm,
//!       and RoPE.
//!     - Global NoPE layers (`(l + 1) % nope_interval == 0`): no positional rotation (`rope_dim=0`),
//!       full global context `[0..=pos]`, and inference-time log-floor attention temperature
//!       tuning `q_scale(pos) = ln(floor(pos / floor_scale) + 1) * attn_scale + 1`.
//!   - **Shared/Routed MoE Overlap**: Non-aliasing dual scratch tracks (`shared_*` and `routed_*`)
//!     so the unconditional shared expert executes concurrently with router dispatch + routed
//!     expert compute and merges deterministically (`0.0` L_inf vs sequential) with **ZERO
//!     per-layer heap allocations**.

use crate::arch::{
    apply_rope_f32, rms_norm_f32, sigmoid_f32, silu_f32, CompiledLayerSpec, LayerFfnKind,
    LayerMixerKind, ModelArchKind, ModelHyperParams, RopePairing, RopeScaling, RopeSpec,
};
use std::collections::HashMap;
use std::ops::RangeInclusive;

/// Gemma embedding multiplier `sqrt(embedding_length)`.
#[inline]
pub fn gemma_embd_scale(d_emb: usize) -> f32 {
    (d_emb as f32).sqrt()
}

/// Builds per-layer (`blk.0..block_count`) blueprints for Llama 3 Dense, Llama 4 MoE, and Gemma.
pub fn build_layer_specs(hp: &ModelHyperParams) -> Vec<CompiledLayerSpec> {
    let mut specs = Vec::with_capacity(hp.block_count);
    let is_llama4 = hp.arch == ModelArchKind::Llama4;
    let is_gemma = hp.arch == ModelArchKind::Gemma;
    let is_moe = hp.expert_count > 1;
    let is_llama4_moe = is_llama4 && is_moe;
    let nope_interval = if is_llama4 {
        if hp.full_attention_interval > 0 {
            hp.full_attention_interval
        } else {
            4
        }
    } else {
        0
    };

    for l in 0..hp.block_count {
        let is_nope = nope_interval > 0 && (l + 1).is_multiple_of(nope_interval);
        let is_dense = !is_moe || l < hp.leading_dense_blocks;

        let mut tensors = HashMap::new();
        tensors.insert("attn_norm".into(), format!("blk.{l}.attn_norm.weight"));
        tensors.insert("ffn_norm".into(), format!("blk.{l}.ffn_norm.weight"));
        tensors.insert("attn_q".into(), format!("blk.{l}.attn_q.weight"));
        tensors.insert("attn_k".into(), format!("blk.{l}.attn_k.weight"));
        tensors.insert("attn_v".into(), format!("blk.{l}.attn_v.weight"));
        tensors.insert("attn_output".into(), format!("blk.{l}.attn_output.weight"));
        if is_gemma {
            tensors.insert("attn_q_norm".into(), format!("blk.{l}.attn_q_norm.weight"));
            tensors.insert("attn_k_norm".into(), format!("blk.{l}.attn_k_norm.weight"));
            tensors.insert(
                "post_attention_norm".into(),
                format!("blk.{l}.post_attention_norm.weight"),
            );
            tensors.insert("post_ffw_norm".into(), format!("blk.{l}.post_ffw_norm.weight"));
        }

        // Llama 4 applies parameter-free L2 QK-norm on Chunked-RoPE layers and skips it on NoPE layers.
        let mixer = LayerMixerKind::GqaAttention {
            gated_q: false,
            qk_norm: (is_llama4_moe && !is_nope) || is_gemma,
            sparse_indexer_topk: 0,
        };

        let ffn = if !is_dense {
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
                norm_topk_prob: false,
            }
        } else {
            tensors.insert("ffn_gate".into(), format!("blk.{l}.ffn_gate.weight"));
            tensors.insert("ffn_up".into(), format!("blk.{l}.ffn_up.weight"));
            tensors.insert("ffn_down".into(), format!("blk.{l}.ffn_down.weight"));
            LayerFfnKind::DenseSwiGlu {
                ffn_dim: hp.feed_forward_length,
            }
        };

        specs.push(CompiledLayerSpec {
            layer_idx: l,
            is_mtp_layer: false,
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
// Llama 3 Smooth NTK-by-Parts RoPE Scaling & Llama 4 iRoPE Specifications
// ============================================================================

/// Llama 3.1 / 3.2 / 3.3 NTK-by-parts frequency scaling parameters.
#[derive(Debug, Clone, Copy)]
pub struct Llama3RopeScaling {
    pub scale_factor: f32,
    pub low_freq_factor: f32,
    pub high_freq_factor: f32,
    pub original_max_pos: usize,
}

impl Llama3RopeScaling {
    /// Unscaled standard RoPE (Llama 3.0 8K).
    pub const fn unscaled() -> Self {
        Self {
            scale_factor: 1.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            original_max_pos: 8192,
        }
    }

    /// Canonical Llama 3.1 128K RoPE scaling (`scale_factor=8.0`).
    pub const fn llama3_1_128k() -> Self {
        Self {
            scale_factor: 8.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            original_max_pos: 8192,
        }
    }

    /// Computes exact scaled inverse frequency for rotary pair index `pair_idx in 0..rope_dim/2`.
    #[inline]
    pub fn scaled_inv_freq(&self, pair_idx: usize, rope_dim: usize, freq_base: f32) -> f64 {
        let base_inv = 1.0_f64 / (freq_base as f64).powf((2 * pair_idx) as f64 / (rope_dim as f64));
        if self.scale_factor <= 1.0 || self.original_max_pos == 0 {
            return base_inv;
        }
        let old_ctx = self.original_max_pos as f64;
        let low_f = self.low_freq_factor as f64;
        let high_f = self.high_freq_factor as f64;
        let scale = self.scale_factor as f64;

        let wavelen = (2.0_f64 * std::f64::consts::PI) / base_inv;
        let low_wavelen = old_ctx / low_f;
        let high_wavelen = old_ctx / high_f;

        if wavelen < high_wavelen {
            base_inv
        } else if wavelen > low_wavelen {
            base_inv / scale
        } else {
            let smooth = (old_ctx / wavelen - low_f) / (high_f - low_f);
            (1.0_f64 - smooth) * (base_inv / scale) + smooth * base_inv
        }
    }
}

/// Applies Llama 3 NTK-by-parts scaled **Normal** (`LLAMA_ROPE_TYPE_NORM`, interleaved pairs
/// `(2i, 2i+1)`) RoPE in-place with zero heap allocations.
pub fn apply_llama3_scaled_rope_f32(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    freq_base: f32,
    scaling: &Llama3RopeScaling,
) {
    let spec = RopeSpec {
        pairing: RopePairing::Normal,
        scaling: if scaling.scale_factor > 1.0 && scaling.original_max_pos > 0 {
            RopeScaling::Llama3SmoothNtk {
                factor: scaling.scale_factor,
                orig_ctx: scaling.original_max_pos,
                low_freq_factor: scaling.low_freq_factor,
                high_freq_factor: scaling.high_freq_factor,
            }
        } else {
            RopeScaling::None
        },
        rope_dim,
        rope_offset: 0,
        freq_base,
        is_inverse: false,
        nope_temp_scale: 0.0,
        nope_floor_scale: 0.0,
    };
    apply_rope_f32(vec, num_heads, head_dim, pos, &spec);
}

/// Llama 4 iRoPE (Interleaved Chunked-RoPE + Global NoPE + Temperature Tuning) descriptor.
#[derive(Debug, Clone, Copy)]
pub struct Llama4IRoPeSpec {
    /// Local attention chunk size on RoPE layers (8192 in Llama 4 Scout/Maverick).
    pub chunk_size: usize,
    /// Every `nope_layer_interval`-th layer (`(layer_idx + 1) % interval == 0`) is a global NoPE layer.
    /// `0` disables iRoPE (pure Llama 3 full-context RoPE).
    pub nope_layer_interval: usize,
    /// Parameter-free L2/RMS QK-norm enabled on Llama 4 RoPE layers.
    pub use_qk_l2_norm: bool,
    /// Inference-time query temperature scaling enabled on global NoPE layers.
    pub attn_temperature_tuning: bool,
    /// Floor scale denominator (`8192.0` in Llama 4).
    pub floor_scale: f32,
    /// Temperature slope (`0.1` in Llama 4).
    pub attn_scale: f32,
}

impl Llama4IRoPeSpec {
    /// Disabled iRoPE (standard Llama 3 full-context RoPE).
    pub const fn disabled() -> Self {
        Self {
            chunk_size: 0,
            nope_layer_interval: 0,
            use_qk_l2_norm: false,
            attn_temperature_tuning: false,
            floor_scale: 8192.0,
            attn_scale: 0.1,
        }
    }

    /// Canonical Llama 4 Scout / Maverick iRoPE specification (`chunk=8192`, 3:1 RoPE:NoPE).
    pub const fn llama4_default() -> Self {
        Self {
            chunk_size: 8192,
            nope_layer_interval: 4,
            use_qk_l2_norm: true,
            attn_temperature_tuning: true,
            floor_scale: 8192.0,
            attn_scale: 0.1,
        }
    }

    /// True if `layer_idx` is a global NoPE layer (no RoPE, full causal context, temperature-tuned).
    #[inline]
    pub fn is_nope_layer(&self, layer_idx: usize) -> bool {
        self.nope_layer_interval > 0 && (layer_idx + 1).is_multiple_of(self.nope_layer_interval)
    }

    /// Exact inclusive causal attention range `[start..=pos]` for `layer_idx` at position `pos`.
    /// - Global NoPE layers attend over `0..=pos`.
    /// - Chunked RoPE layers attend strictly within their local chunk `[chunk_start..=pos]`.
    #[inline]
    pub fn attention_window(&self, layer_idx: usize, pos: usize) -> RangeInclusive<usize> {
        if self.is_nope_layer(layer_idx) || self.chunk_size == 0 {
            0..=pos
        } else {
            let chunk_start = (pos / self.chunk_size) * self.chunk_size;
            chunk_start..=pos
        }
    }

    /// Llama 4 inference-time query temperature multiplier on global NoPE layers:
    /// `ln(floor(pos / floor_scale) + 1.0) * attn_scale + 1.0`.
    #[inline]
    pub fn nope_query_temp_scale(&self, pos: usize) -> f32 {
        if !self.attn_temperature_tuning || self.floor_scale <= 0.0 {
            return 1.0;
        }
        let bucket = ((pos as f64) / (self.floor_scale as f64)).floor();
        ((bucket + 1.0_f64).ln() * (self.attn_scale as f64) + 1.0_f64) as f32
    }
}

/// Exact Llama 4 parameter-free per-head L2/RMS QK-norm (`x / sqrt(mean(x^2) + eps)`), in-place.
pub fn llama4_qk_l2_norm_inplace_f32(
    buf: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    eps: f32,
) {
    debug_assert_eq!(buf.len(), num_heads * head_dim);
    for h in 0..num_heads {
        let head = &mut buf[h * head_dim..(h + 1) * head_dim];
        let mut sum_sq = 0.0_f64;
        for &v in head.iter() {
            sum_sq += (v as f64) * (v as f64);
        }
        let inv_rms = (1.0_f64 / ((sum_sq / (head_dim as f64)) + (eps as f64)).sqrt()) as f32;
        for v in head.iter_mut() {
            *v *= inv_rms;
        }
    }
}

// ============================================================================
// Configuration, Router Mode & Shared/Routed MoE Overlap Planner
// ============================================================================

/// MoE router gating mode for Llama 4 (`SigmoidTopK` is canonical Llama 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Llama4RouterMode {
    /// Llama 4 exact: select Top-K directly from logits, scale expert output by `sigmoid(logit)`.
    SigmoidTopK,
    /// Softmax over all router logits followed by Top-K selection.
    SoftmaxTopK,
}

/// Execution configuration for Llama 3 Dense & Llama 4 MoE.
#[derive(Debug, Clone)]
pub struct LlamaConfig {
    pub arch: ModelArchKind,
    pub d_emb: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub rope_scaling: Llama3RopeScaling,
    pub irope: Llama4IRoPeSpec,
    pub rms_eps: f32,
    pub ffn_dim: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub expert_dim: usize,
    pub shared_dim: usize,
    pub router_mode: Llama4RouterMode,
}

impl LlamaConfig {
    /// Derives a [`LlamaConfig`] from parsed GGUF [`ModelHyperParams`].
    pub fn from_hyper(hp: &ModelHyperParams) -> Self {
        let is_llama4 = hp.arch == ModelArchKind::Llama4;
        let head_dim = hp.key_length.max(1);
        Self {
            arch: hp.arch,
            d_emb: hp.embedding_length,
            n_head: hp.head_count.max(1),
            n_kv_head: hp.head_count_kv.max(1),
            head_dim,
            rope_dim: hp.rope_dim.min(head_dim),
            rope_freq_base: hp.rope_freq_base,
            rope_scaling: if is_llama4 {
                Llama3RopeScaling::unscaled()
            } else {
                Llama3RopeScaling::llama3_1_128k()
            },
            irope: if is_llama4 {
                let mut spec = Llama4IRoPeSpec::llama4_default();
                if hp.full_attention_interval > 0 {
                    spec.nope_layer_interval = hp.full_attention_interval;
                }
                spec
            } else {
                Llama4IRoPeSpec::disabled()
            },
            rms_eps: hp.rms_eps,
            ffn_dim: hp.feed_forward_length,
            n_experts: hp.expert_count,
            top_k: hp.expert_used_count.max(1),
            expert_dim: if hp.expert_ffn_length > 0 {
                hp.expert_ffn_length
            } else {
                hp.feed_forward_length
            },
            shared_dim: hp.shared_ffn_length,
            router_mode: Llama4RouterMode::SigmoidTopK,
        }
    }
}

/// Analytical overlap schedule for Llama 4 unconditional shared expert vs router + routed experts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SharedRoutedOverlapSchedule {
    pub shared_macs: u64,
    pub router_plus_routed_macs: u64,
    pub serialized_macs: u64,
    pub overlapped_critical_macs: u64,
    /// Fraction of total MoE FFN compute hidden via concurrent shared/routed execution (`0.0..0.5`).
    pub overlap_ratio: f32,
}

impl SharedRoutedOverlapSchedule {
    pub fn analyze(cfg: &LlamaConfig) -> Self {
        let d = cfg.d_emb as u64;
        let shared_macs = 3u64 * d * (cfg.shared_dim as u64);
        let router_macs = d * (cfg.n_experts as u64);
        let routed_macs = 3u64 * d * (cfg.expert_dim as u64) * (cfg.top_k as u64);
        let router_plus_routed_macs = router_macs + routed_macs;
        let serialized_macs = shared_macs + router_plus_routed_macs;
        let overlapped_critical_macs = shared_macs.max(router_plus_routed_macs);
        let hidden = serialized_macs.saturating_sub(overlapped_critical_macs);
        let overlap_ratio = if serialized_macs > 0 {
            (hidden as f64 / serialized_macs as f64) as f32
        } else {
            0.0
        };
        Self {
            shared_macs,
            router_plus_routed_macs,
            serialized_macs,
            overlapped_critical_macs,
            overlap_ratio,
        }
    }
}

// ============================================================================
// Dual-Track Zero-Alloc Scratch Workspace & Flat KV Cache
// ============================================================================

/// Snapshot of scratch buffer `(ptr, capacity)` pairs for proving zero per-layer allocations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlamaScratchFingerprint {
    pub ptrs_and_caps: Vec<(usize, usize)>,
}

/// Reusable zero-alloc scratch workspace for Llama 3 Dense and Llama 4 MoE.
///
/// Crucially keeps **disjoint** `shared_*` and `routed_*` scratch tracks so Llama 4's
/// unconditional shared expert can overlap directly with router + routed expert execution
/// without locks, temporary allocations, or buffer aliasing.
#[derive(Debug, Clone)]
pub struct LlamaLayerScratch {
    pub normed: Vec<f32>,
    pub q_buf: Vec<f32>,
    pub k_buf: Vec<f32>,
    pub v_buf: Vec<f32>,
    pub attn_ctx: Vec<f32>,
    pub attn_out: Vec<f32>,
    // Track A: unconditional shared expert (or dense FFN)
    pub shared_gate: Vec<f32>,
    pub shared_up: Vec<f32>,
    pub shared_acc: Vec<f32>,
    // Track B: router + routed MoE experts (disjoint from Track A for overlap!)
    pub router_logits: Vec<f32>,
    pub router_ranked: Vec<(usize, f32)>,
    pub routed_selected: Vec<(usize, f32)>,
    pub routed_gate: Vec<f32>,
    pub routed_up: Vec<f32>,
    pub routed_acc: Vec<f32>,
}

impl LlamaLayerScratch {
    /// Preallocates all scratch buffers once for `cfg`.
    pub fn new(cfg: &LlamaConfig) -> Self {
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_kv_head * cfg.head_dim;
        let shared_work = cfg.ffn_dim.max(cfg.shared_dim).max(1);
        let routed_work = cfg.expert_dim.max(1);
        Self {
            normed: vec![0.0; cfg.d_emb],
            q_buf: vec![0.0; q_dim],
            k_buf: vec![0.0; kv_dim],
            v_buf: vec![0.0; kv_dim],
            attn_ctx: vec![0.0; q_dim],
            attn_out: vec![0.0; cfg.d_emb],
            shared_gate: vec![0.0; shared_work],
            shared_up: vec![0.0; shared_work],
            shared_acc: vec![0.0; cfg.d_emb],
            router_logits: vec![0.0; cfg.n_experts],
            router_ranked: Vec::with_capacity(cfg.n_experts),
            routed_selected: Vec::with_capacity(cfg.top_k.max(1)),
            routed_gate: vec![0.0; routed_work],
            routed_up: vec![0.0; routed_work],
            routed_acc: vec![0.0; cfg.d_emb],
        }
    }

    /// Captures `(ptr, capacity)` of every buffer to verify zero per-layer allocations.
    pub fn allocation_fingerprint(&self) -> LlamaScratchFingerprint {
        LlamaScratchFingerprint {
            ptrs_and_caps: vec![
                (self.normed.as_ptr() as usize, self.normed.capacity()),
                (self.q_buf.as_ptr() as usize, self.q_buf.capacity()),
                (self.k_buf.as_ptr() as usize, self.k_buf.capacity()),
                (self.v_buf.as_ptr() as usize, self.v_buf.capacity()),
                (self.attn_ctx.as_ptr() as usize, self.attn_ctx.capacity()),
                (self.attn_out.as_ptr() as usize, self.attn_out.capacity()),
                (
                    self.shared_gate.as_ptr() as usize,
                    self.shared_gate.capacity(),
                ),
                (self.shared_up.as_ptr() as usize, self.shared_up.capacity()),
                (
                    self.shared_acc.as_ptr() as usize,
                    self.shared_acc.capacity(),
                ),
                (
                    self.router_logits.as_ptr() as usize,
                    self.router_logits.capacity(),
                ),
                (
                    self.router_ranked.as_ptr() as usize,
                    self.router_ranked.capacity(),
                ),
                (
                    self.routed_selected.as_ptr() as usize,
                    self.routed_selected.capacity(),
                ),
                (
                    self.routed_gate.as_ptr() as usize,
                    self.routed_gate.capacity(),
                ),
                (self.routed_up.as_ptr() as usize, self.routed_up.capacity()),
                (
                    self.routed_acc.as_ptr() as usize,
                    self.routed_acc.capacity(),
                ),
            ],
        }
    }
}

/// Flat preallocated per-layer KV cache for Llama 3 / Llama 4 (`[max_kv_len, n_kv_head * head_dim]`).
#[derive(Debug, Clone)]
pub struct LlamaKvCache {
    pub kv_dim: usize,
    pub max_kv_len: usize,
    pub len: usize,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

impl LlamaKvCache {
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
                "LlamaKvCache overflow: pos={pos} >= max_kv_len={}",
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
// Zero-Alloc Llama 4 iRoPE Attention & Shared/Routed MoE Overlap Operators
// ============================================================================

/// Zero-alloc causal GQA over `window` (`[chunk_start..=pos]` for Chunked-RoPE layers or
/// `[0..=pos]` for Global NoPE / Llama 3 layers) using exact FP64 online softmax.
#[allow(clippy::too_many_arguments)]
pub fn llama_windowed_gqa_f32(
    q: &[f32],
    cache: &LlamaKvCache,
    window: RangeInclusive<usize>,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    ctx_out: &mut [f32],
) {
    let kv_stride = cache.kv_dim;
    let group = (n_head / n_kv_head.max(1)).max(1);
    let scale = 1.0_f64 / (head_dim as f64).sqrt();
    let w_start = *window.start();
    let w_end = (*window.end()).min(cache.len.saturating_sub(1));

    for h in 0..n_head {
        let kv_h = (h / group).min(n_kv_head - 1);
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        let dst = &mut ctx_out[h * head_dim..(h + 1) * head_dim];
        dst.fill(0.0);
        if cache.len == 0 || w_start > w_end {
            continue;
        }

        let mut m_run = f64::NEG_INFINITY;
        let mut l_run = 0.0_f64;

        for t in w_start..=w_end {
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

/// Zero-alloc Llama 4 MoE router emitting canonical ascending `expert_id` pairs into `routed_out`.
pub fn llama4_moe_route_into(
    router_logits: &[f32],
    top_k: usize,
    mode: Llama4RouterMode,
    ranked_scratch: &mut Vec<(usize, f32)>,
    routed_out: &mut Vec<(usize, f32)>,
) {
    let n_exp = router_logits.len();
    routed_out.clear();
    if n_exp == 0 || top_k == 0 {
        return;
    }

    ranked_scratch.clear();
    match mode {
        Llama4RouterMode::SigmoidTopK => {
            for (e, &l) in router_logits.iter().enumerate() {
                ranked_scratch.push((e, l));
            }
            ranked_scratch
                .sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let k = top_k.min(n_exp);
            for &(eid, logit) in ranked_scratch.iter().take(k) {
                routed_out.push((eid, sigmoid_f32(logit)));
            }
        }
        Llama4RouterMode::SoftmaxTopK => {
            let max_v = router_logits
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0_f64;
            for (e, &l) in router_logits.iter().enumerate() {
                let p = ((l - max_v) as f64).exp();
                sum += p;
                ranked_scratch.push((e, p as f32));
            }
            if sum > 0.0 {
                let inv = 1.0_f64 / sum;
                for (_, p) in ranked_scratch.iter_mut() {
                    *p = ((*p as f64) * inv) as f32;
                }
            }
            ranked_scratch
                .sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let k = top_k.min(n_exp);
            for &(eid, prob) in ranked_scratch.iter().take(k) {
                routed_out.push((eid, prob));
            }
        }
    }

    // Canonical ascending expert_id order for bit-consistent FP32 accumulation.
    routed_out.sort_unstable_by_key(|&(id, _)| id);
}

/// Unconditional shared-expert SwiGLU weights for Llama 4 MoE layers.
#[derive(Clone, Copy)]
pub struct LlamaSharedExpertWeights<'a> {
    pub w_gate: &'a [f32],
    pub w_up: &'a [f32],
    pub w_down: &'a [f32],
    pub shared_dim: usize,
}

/// FFN weights for Llama 3 Dense or Llama 4 MoE (shared + routed).
pub enum LlamaFfnWeights<'a> {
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
        shared: Option<LlamaSharedExpertWeights<'a>>,
        expert_dim: usize,
    },
}

/// Full weights for one Llama 3 or Llama 4 transformer layer.
pub struct LlamaLayerWeights<'a> {
    pub attn_norm: &'a [f32],
    pub w_q: &'a [f32],
    pub w_k: &'a [f32],
    pub w_v: &'a [f32],
    pub w_o: &'a [f32],
    pub ffn_norm: &'a [f32],
    pub ffn: LlamaFfnWeights<'a>,
}

/// Executes Llama 4's unconditional shared expert and routed MoE experts over disjoint scratch
/// tracks (`shared_*` vs `routed_*`) — enabling concurrent CPU/GPU or scoped-thread overlap —
/// and merges deterministically into `hidden` (`hidden[d] += shared_acc[d] + routed_acc[d]`).
///
/// When `overlap_threads` is `true` and a shared expert is present, Track A (shared expert) and
/// Track B (router + routed experts) execute concurrently inside `std::thread::scope` over
/// disjoint preallocated slices in `scratch` with **ZERO heap allocations** inside the tracks
/// and **0.0 L_inf bit-exact equivalence** to sequential execution!
pub fn llama4_moe_overlap_ffn_f32(
    cfg: &LlamaConfig,
    ffn: &LlamaFfnWeights<'_>,
    overlap_threads: bool,
    hidden: &mut [f32],
    scratch: &mut LlamaLayerScratch,
) {
    let d_emb = cfg.d_emb;
    match ffn {
        LlamaFfnWeights::Dense {
            w_gate,
            w_up,
            w_down,
            ffn_dim,
        } => {
            let f = *ffn_dim;
            matvec_f32(w_gate, &scratch.normed[..d_emb], &mut scratch.shared_gate[..f]);
            matvec_f32(w_up, &scratch.normed[..d_emb], &mut scratch.shared_up[..f]);
            for i in 0..f {
                scratch.shared_gate[i] = silu_f32(scratch.shared_gate[i]) * scratch.shared_up[i];
            }
            matvec_f32(
                w_down,
                &scratch.shared_gate[..f],
                &mut scratch.shared_acc[..d_emb],
            );
            for (h, &s) in hidden.iter_mut().zip(scratch.shared_acc[..d_emb].iter()) {
                *h += s;
            }
        }
        LlamaFfnWeights::Moe {
            w_router,
            w_gate_exps,
            w_up_exps,
            w_down_exps,
            shared,
            expert_dim,
        } => {
            let normed_ref: &[f32] = &scratch.normed[..d_emb];
            let shared_gate = &mut scratch.shared_gate;
            let shared_up = &mut scratch.shared_up;
            let shared_acc = &mut scratch.shared_acc[..d_emb];
            let router_logits = &mut scratch.router_logits[..cfg.n_experts];
            let router_ranked = &mut scratch.router_ranked;
            let routed_selected = &mut scratch.routed_selected;
            let routed_gate = &mut scratch.routed_gate[..*expert_dim];
            let routed_up = &mut scratch.routed_up[..*expert_dim];
            let routed_acc = &mut scratch.routed_acc[..d_emb];

            let run_shared = |sg_buf: &mut [f32], su_buf: &mut [f32], s_acc: &mut [f32]| {
                s_acc.fill(0.0);
                if let Some(sh) = *shared {
                    let sdim = sh.shared_dim;
                    matvec_f32(sh.w_gate, normed_ref, &mut sg_buf[..sdim]);
                    matvec_f32(sh.w_up, normed_ref, &mut su_buf[..sdim]);
                    for i in 0..sdim {
                        sg_buf[i] = silu_f32(sg_buf[i]) * su_buf[i];
                    }
                    matvec_f32(sh.w_down, &sg_buf[..sdim], s_acc);
                }
            };

            let run_routed = |r_logits: &mut [f32],
                              r_ranked: &mut Vec<(usize, f32)>,
                              r_sel: &mut Vec<(usize, f32)>,
                              r_gate: &mut [f32],
                              r_up: &mut [f32],
                              r_acc: &mut [f32]| {
                r_acc.fill(0.0);
                matvec_f32(w_router, normed_ref, r_logits);
                llama4_moe_route_into(r_logits, cfg.top_k, cfg.router_mode, r_ranked, r_sel);
                let ed = *expert_dim;
                let gu_stride = ed * d_emb;
                let d_stride = d_emb * ed;
                for &(eid, weight) in r_sel.iter() {
                    let gw = &w_gate_exps[eid * gu_stride..(eid + 1) * gu_stride];
                    let uw = &w_up_exps[eid * gu_stride..(eid + 1) * gu_stride];
                    let dw = &w_down_exps[eid * d_stride..(eid + 1) * d_stride];
                    matvec_f32(gw, normed_ref, r_gate);
                    matvec_f32(uw, normed_ref, r_up);
                    if cfg.router_mode == Llama4RouterMode::SigmoidTopK {
                        // Exact Llama 4 nonlinear input pre-scale: expert(x * w) = W_down(SiLU(w * W_gate(x)) * (w * W_up(x)))
                        for i in 0..ed {
                            r_gate[i] = silu_f32(r_gate[i] * weight) * (r_up[i] * weight);
                        }
                        matvec_scaled_add_f32(dw, r_gate, 1.0, r_acc);
                    } else {
                        for i in 0..ed {
                            r_gate[i] = silu_f32(r_gate[i]) * r_up[i];
                        }
                        matvec_scaled_add_f32(dw, r_gate, weight, r_acc);
                    }
                }
            };

            if overlap_threads && shared.is_some() {
                std::thread::scope(|s| {
                    s.spawn(|| run_shared(shared_gate, shared_up, shared_acc));
                    run_routed(
                        router_logits,
                        router_ranked,
                        routed_selected,
                        routed_gate,
                        routed_up,
                        routed_acc,
                    );
                });
            } else {
                run_shared(shared_gate, shared_up, shared_acc);
                run_routed(
                    router_logits,
                    router_ranked,
                    routed_selected,
                    routed_gate,
                    routed_up,
                    routed_acc,
                );
            }

            // Deterministic fixed-order FP32 merge independent of thread completion order!
            for i in 0..d_emb {
                hidden[i] += shared_acc[i] + routed_acc[i];
            }
        }
    }
}

/// Executes one complete Llama 3 Dense or Llama 4 MoE (`iRoPE` Chunked-RoPE / Global-NoPE)
/// transformer layer at `(layer_idx, pos)` in-place on `hidden` using preallocated `scratch`
/// (**ZERO per-layer heap allocations**).
#[allow(clippy::too_many_arguments)]
pub fn llama_forward_layer_f32(
    cfg: &LlamaConfig,
    layer_idx: usize,
    weights: &LlamaLayerWeights<'_>,
    cache: &mut LlamaKvCache,
    pos: usize,
    overlap_moe: bool,
    hidden: &mut [f32],
    scratch: &mut LlamaLayerScratch,
) -> Result<(), String> {
    let d_emb = cfg.d_emb;
    let q_dim = cfg.n_head * cfg.head_dim;
    let kv_dim = cfg.n_kv_head * cfg.head_dim;
    let is_nope = cfg.irope.is_nope_layer(layer_idx);

    // 1. Pre-attention RMSNorm
    rms_norm_f32(hidden, weights.attn_norm, cfg.rms_eps, &mut scratch.normed[..d_emb]);

    // 2. Q / K / V projections
    matvec_f32(weights.w_q, &scratch.normed[..d_emb], &mut scratch.q_buf[..q_dim]);
    matvec_f32(weights.w_k, &scratch.normed[..d_emb], &mut scratch.k_buf[..kv_dim]);
    matvec_f32(weights.w_v, &scratch.normed[..d_emb], &mut scratch.v_buf[..kv_dim]);

    // 3. Llama 4 iRoPE branching vs Llama 3 NTK-scaled RoPE:
    if is_nope {
        // Global NoPE layer: skip RoPE, apply inference-time log-floor query temperature scaling.
        let temp = cfg.irope.nope_query_temp_scale(pos);
        if (temp - 1.0).abs() > 1e-7 {
            for v in &mut scratch.q_buf[..q_dim] {
                *v *= temp;
            }
        }
    } else {
        // RoPE layer (Llama 3 full-context or Llama 4 Chunked-RoPE):
        apply_llama3_scaled_rope_f32(
            &mut scratch.q_buf[..q_dim],
            cfg.n_head,
            cfg.head_dim,
            cfg.rope_dim,
            pos,
            cfg.rope_freq_base,
            &cfg.rope_scaling,
        );
        apply_llama3_scaled_rope_f32(
            &mut scratch.k_buf[..kv_dim],
            cfg.n_kv_head,
            cfg.head_dim,
            cfg.rope_dim,
            pos,
            cfg.rope_freq_base,
            &cfg.rope_scaling,
        );
        if cfg.irope.use_qk_l2_norm {
            llama4_qk_l2_norm_inplace_f32(
                &mut scratch.q_buf[..q_dim],
                cfg.n_head,
                cfg.head_dim,
                cfg.rms_eps,
            );
            llama4_qk_l2_norm_inplace_f32(
                &mut scratch.k_buf[..kv_dim],
                cfg.n_kv_head,
                cfg.head_dim,
                cfg.rms_eps,
            );
        }
    }

    cache.write_pos(pos, &scratch.k_buf[..kv_dim], &scratch.v_buf[..kv_dim])?;

    // 4. Chunked (Llama 4 RoPE) or Global (Llama 4 NoPE / Llama 3) causal GQA
    let window = cfg.irope.attention_window(layer_idx, pos);
    llama_windowed_gqa_f32(
        &scratch.q_buf[..q_dim],
        cache,
        window,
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
    for (h, &a) in hidden.iter_mut().zip(scratch.attn_out[..d_emb].iter()) {
        *h += a;
    }

    // 5. Pre-FFN RMSNorm + Dense SwiGLU or Shared/Routed Overlapped MoE
    rms_norm_f32(hidden, weights.ffn_norm, cfg.rms_eps, &mut scratch.normed[..d_emb]);
    llama4_moe_overlap_ffn_f32(cfg, &weights.ffn, overlap_moe, hidden, scratch);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::{apply_rope_f32, RopeSpec};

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
    fn llama3_and_llama4_scout_layer_specs_capture_irope_qk_norm_and_moe() {
        let hp_l3 = ModelHyperParams {
            arch: ModelArchKind::Llama,
            raw_arch_name: "llama".into(),
            model_name: "Llama-3.1-8B".into(),
            vocab_size: 128_256,
            block_count: 32,
            backbone_blocks: 32,
            nextn_predict_layers: 0,
            context_length: 131_072,
            embedding_length: 4096,
            head_count: 32,
            head_count_kv: 8,
            key_length: 128,
            value_length: 128,
            feed_forward_length: 14_336,
            expert_count: 0,
            expert_used_count: 0,
            expert_ffn_length: 0,
            shared_ffn_length: 0,
            rope_dim: 128,
            rope_freq_base: 500_000.0,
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
            leading_dense_blocks: 0,
            hyper_connection: None,
            ple: None,
            engram: None,
        };
        let specs3 = build_layer_specs(&hp_l3);
        assert_eq!(specs3.len(), 32);
        assert!(specs3.iter().all(|s| matches!(
            s.mixer,
            LayerMixerKind::GqaAttention {
                qk_norm: false,
                ..
            }
        )));
        assert!(specs3
            .iter()
            .all(|s| matches!(s.ffn, LayerFfnKind::DenseSwiGlu { ffn_dim: 14_336 })));

        // Llama 4 Scout (48 layers, 16E top-1 + 1 shared expert, 3:1 Chunked-RoPE : Global-NoPE)
        let mut hp_l4 = hp_l3;
        hp_l4.arch = ModelArchKind::Llama4;
        hp_l4.raw_arch_name = "llama4".into();
        hp_l4.model_name = "Llama-4-Scout-17B-16E".into();
        hp_l4.block_count = 48;
        hp_l4.backbone_blocks = 48;
        hp_l4.expert_count = 16;
        hp_l4.expert_used_count = 1;
        hp_l4.expert_ffn_length = 8192;
        hp_l4.shared_ffn_length = 8192;
        hp_l4.full_attention_interval = 4;

        let specs4 = build_layer_specs(&hp_l4);
        assert_eq!(specs4.len(), 48);
        let qk_norm_layers = specs4
            .iter()
            .filter(|s| {
                matches!(
                    s.mixer,
                    LayerMixerKind::GqaAttention { qk_norm: true, .. }
                )
            })
            .count();
        let nope_layers = specs4
            .iter()
            .filter(|s| {
                matches!(
                    s.mixer,
                    LayerMixerKind::GqaAttention { qk_norm: false, .. }
                )
            })
            .count();
        assert_eq!(qk_norm_layers, 36);
        assert_eq!(nope_layers, 12);
        assert!(specs4.iter().all(|s| matches!(
            s.ffn,
            LayerFfnKind::RoutedMoe {
                n_experts: 16,
                top_k: 1,
                shared_dim: 8192,
                ..
            }
        )));
    }

    #[test]
    fn llama3_rope_scaling_matches_neox_when_unscaled_and_smoothly_scales_low_freqs() {
        let mut v_unscaled = det_vec(401, 2 * 16, 0.8);
        let mut v_ref = v_unscaled.clone();
        apply_llama3_scaled_rope_f32(
            &mut v_unscaled,
            2,
            16,
            16,
            42,
            500_000.0,
            &Llama3RopeScaling::unscaled(),
        );
        apply_rope_f32(&mut v_ref, 2, 16, 42, &RopeSpec::normal(16, 500_000.0));
        for i in 0..v_unscaled.len() {
            assert!((v_unscaled[i] - v_ref[i]).abs() < 1e-6);
        }

        // Llama 3.1 128K scaling leaves highest frequency (pair 0) untouched and scales lowest freq by 1/8.
        let s = Llama3RopeScaling::llama3_1_128k();
        let u = Llama3RopeScaling::unscaled();
        let hi_scaled = s.scaled_inv_freq(0, 128, 500_000.0);
        let hi_base = u.scaled_inv_freq(0, 128, 500_000.0);
        assert!((hi_scaled - hi_base).abs() < 1e-12);

        let lo_scaled = s.scaled_inv_freq(63, 128, 500_000.0);
        let lo_base = u.scaled_inv_freq(63, 128, 500_000.0);
        assert!((lo_scaled - lo_base / 8.0).abs() < 1e-12);
    }

    #[test]
    fn llama4_irope_chunked_attention_isolates_chunks_while_nope_attends_globally() {
        let irope = Llama4IRoPeSpec {
            chunk_size: 4,
            nope_layer_interval: 4,
            use_qk_l2_norm: true,
            attn_temperature_tuning: true,
            floor_scale: 8192.0,
            attn_scale: 0.1,
        };
        // Layers 0, 1, 2 are chunked RoPE; layer 3 is global NoPE.
        assert!(!irope.is_nope_layer(0));
        assert!(!irope.is_nope_layer(2));
        assert!(irope.is_nope_layer(3));
        assert_eq!(irope.attention_window(0, 5), 4..=5);
        assert_eq!(irope.attention_window(3, 5), 0..=5);

        // Temperature scale monotonically increases across 8192-token buckets.
        let t0 = irope.nope_query_temp_scale(0);
        let t8k = irope.nope_query_temp_scale(8192);
        let t1m = irope.nope_query_temp_scale(1_048_576);
        assert!((t0 - 1.0).abs() < 1e-7);
        assert!(t8k > t0);
        assert!(t1m > t8k);

        // Verify chunked attention at pos=5 ignores an extreme spike planted in chunk 0 (pos=1),
        // while global NoPE layer 3 DOES attend to pos=1!
        let mut cache = LlamaKvCache::new(1, 4, 8);
        for t in 0..6 {
            let k = if t == 1 {
                [10.0, 10.0, 10.0, 10.0]
            } else {
                [0.1, 0.1, 0.1, 0.1]
            };
            let v = if t == 1 {
                [99.0, 99.0, 99.0, 99.0]
            } else {
                [1.0, 2.0, 3.0, 4.0]
            };
            cache.write_pos(t, &k, &v).unwrap();
        }
        let q = [1.0_f32; 4];
        let mut out_chunked = [0.0_f32; 4];
        let mut out_global = [0.0_f32; 4];
        llama_windowed_gqa_f32(&q, &cache, irope.attention_window(0, 5), 1, 1, 4, &mut out_chunked);
        llama_windowed_gqa_f32(&q, &cache, irope.attention_window(3, 5), 1, 1, 4, &mut out_global);

        // Chunked layer 0 sees only pos=4..=5 whose values are [1, 2, 3, 4]!
        assert!((out_chunked[0] - 1.0).abs() < 1e-5);
        assert!((out_chunked[3] - 4.0).abs() < 1e-5);
        // Global NoPE layer 3 locks onto pos=1 spike [99, 99, 99, 99]!
        assert!(out_global[0] > 90.0);
    }

    #[test]
    fn llama4_shared_routed_moe_overlap_is_bit_exact_and_zero_alloc() {
        let cfg = LlamaConfig {
            arch: ModelArchKind::Llama4,
            d_emb: 16,
            n_head: 4,
            n_kv_head: 2,
            head_dim: 4,
            rope_dim: 4,
            rope_freq_base: 500_000.0,
            rope_scaling: Llama3RopeScaling::unscaled(),
            irope: Llama4IRoPeSpec {
                chunk_size: 4,
                nope_layer_interval: 4,
                use_qk_l2_norm: true,
                attn_temperature_tuning: true,
                floor_scale: 8192.0,
                attn_scale: 0.1,
            },
            rms_eps: 1e-5,
            ffn_dim: 16,
            n_experts: 16,
            top_k: 2,
            expert_dim: 8,
            shared_dim: 8,
            router_mode: Llama4RouterMode::SigmoidTopK,
        };

        let sched = SharedRoutedOverlapSchedule::analyze(&cfg);
        assert!(sched.overlap_ratio > 0.25);
        assert!(sched.overlapped_critical_macs < sched.serialized_macs);

        let attn_norm = vec![1.0_f32; cfg.d_emb];
        let ffn_norm = vec![1.0_f32; cfg.d_emb];
        let w_q = det_vec(501, cfg.n_head * cfg.head_dim * cfg.d_emb, 0.2);
        let w_k = det_vec(502, cfg.n_kv_head * cfg.head_dim * cfg.d_emb, 0.2);
        let w_v = det_vec(503, cfg.n_kv_head * cfg.head_dim * cfg.d_emb, 0.2);
        let w_o = det_vec(504, cfg.d_emb * cfg.n_head * cfg.head_dim, 0.2);

        let w_router = det_vec(505, cfg.n_experts * cfg.d_emb, 0.3);
        let w_ge = det_vec(506, cfg.n_experts * cfg.expert_dim * cfg.d_emb, 0.2);
        let w_ue = det_vec(507, cfg.n_experts * cfg.expert_dim * cfg.d_emb, 0.2);
        let w_de = det_vec(508, cfg.n_experts * cfg.d_emb * cfg.expert_dim, 0.2);
        let sg = det_vec(509, cfg.shared_dim * cfg.d_emb, 0.2);
        let su = det_vec(510, cfg.shared_dim * cfg.d_emb, 0.2);
        let sd = det_vec(511, cfg.d_emb * cfg.shared_dim, 0.2);

        let layer = LlamaLayerWeights {
            attn_norm: &attn_norm,
            w_q: &w_q,
            w_k: &w_k,
            w_v: &w_v,
            w_o: &w_o,
            ffn_norm: &ffn_norm,
            ffn: LlamaFfnWeights::Moe {
                w_router: &w_router,
                w_gate_exps: &w_ge,
                w_up_exps: &w_ue,
                w_down_exps: &w_de,
                shared: Some(LlamaSharedExpertWeights {
                    w_gate: &sg,
                    w_up: &su,
                    w_down: &sd,
                    shared_dim: cfg.shared_dim,
                }),
                expert_dim: cfg.expert_dim,
            },
        };

        let mut scratch_seq = LlamaLayerScratch::new(&cfg);
        let mut scratch_ovl = LlamaLayerScratch::new(&cfg);
        let fp_seq = scratch_seq.allocation_fingerprint();
        let fp_ovl = scratch_ovl.allocation_fingerprint();

        let mut caches_seq: Vec<LlamaKvCache> = (0..4)
            .map(|_| LlamaKvCache::new(cfg.n_kv_head, cfg.head_dim, 16))
            .collect();
        let mut caches_ovl: Vec<LlamaKvCache> = (0..4)
            .map(|_| LlamaKvCache::new(cfg.n_kv_head, cfg.head_dim, 16))
            .collect();

        for pos in 0..6 {
            let mut h_seq = det_vec(600 + pos as u64, cfg.d_emb, 0.5);
            let mut h_ovl = h_seq.clone();
            for l in 0..4 {
                llama_forward_layer_f32(
                    &cfg,
                    l,
                    &layer,
                    &mut caches_seq[l],
                    pos,
                    false,
                    &mut h_seq,
                    &mut scratch_seq,
                )
                .expect("seq layer");
                llama_forward_layer_f32(
                    &cfg,
                    l,
                    &layer,
                    &mut caches_ovl[l],
                    pos,
                    true,
                    &mut h_ovl,
                    &mut scratch_ovl,
                )
                .expect("overlapped layer");
            }
            // Bit-exact 0.0 L_inf equivalence between overlapped and sequential execution!
            assert_eq!(h_seq, h_ovl);
            assert!(h_ovl.iter().all(|v| v.is_finite()));
        }

        // Zero per-layer heap allocations on both scratch workspaces!
        assert_eq!(scratch_seq.allocation_fingerprint(), fp_seq);
        assert_eq!(scratch_ovl.allocation_fingerprint(), fp_ovl);
    }

    #[test]
    fn llama3_dense_multilayer_forward_and_kv_rollback_zero_alloc_deterministic() {
        let cfg = LlamaConfig {
            arch: ModelArchKind::Llama,
            d_emb: 8,
            n_head: 2,
            n_kv_head: 1,
            head_dim: 4,
            rope_dim: 4,
            rope_freq_base: 500_000.0,
            rope_scaling: Llama3RopeScaling::llama3_1_128k(),
            irope: Llama4IRoPeSpec::disabled(),
            rms_eps: 1e-5,
            ffn_dim: 12,
            n_experts: 0,
            top_k: 1,
            expert_dim: 0,
            shared_dim: 0,
            router_mode: Llama4RouterMode::SoftmaxTopK,
        };

        let norm = vec![1.0_f32; cfg.d_emb];
        let w_q = det_vec(701, cfg.n_head * cfg.head_dim * cfg.d_emb, 0.25);
        let w_k = det_vec(702, cfg.n_kv_head * cfg.head_dim * cfg.d_emb, 0.25);
        let w_v = det_vec(703, cfg.n_kv_head * cfg.head_dim * cfg.d_emb, 0.25);
        let w_o = det_vec(704, cfg.d_emb * cfg.n_head * cfg.head_dim, 0.25);
        let w_g = det_vec(705, cfg.ffn_dim * cfg.d_emb, 0.2);
        let w_u = det_vec(706, cfg.ffn_dim * cfg.d_emb, 0.2);
        let w_d = det_vec(707, cfg.d_emb * cfg.ffn_dim, 0.2);

        let layer = LlamaLayerWeights {
            attn_norm: &norm,
            w_q: &w_q,
            w_k: &w_k,
            w_v: &w_v,
            w_o: &w_o,
            ffn_norm: &norm,
            ffn: LlamaFfnWeights::Dense {
                w_gate: &w_g,
                w_up: &w_u,
                w_down: &w_d,
                ffn_dim: cfg.ffn_dim,
            },
        };

        let mut scratch = LlamaLayerScratch::new(&cfg);
        let fp_before = scratch.allocation_fingerprint();
        let mut cache0 = LlamaKvCache::new(cfg.n_kv_head, cfg.head_dim, 16);
        let mut cache1 = LlamaKvCache::new(cfg.n_kv_head, cfg.head_dim, 16);

        let mut saved_pos3 = Vec::new();
        for pos in 0..5 {
            let mut h = det_vec(800 + pos as u64, cfg.d_emb, 0.5);
            llama_forward_layer_f32(&cfg, 0, &layer, &mut cache0, pos, false, &mut h, &mut scratch)
                .unwrap();
            llama_forward_layer_f32(&cfg, 1, &layer, &mut cache1, pos, false, &mut h, &mut scratch)
                .unwrap();
            if pos == 3 {
                saved_pos3 = h;
            }
        }
        // Rollback KV cache to length 3 and replay pos=3: bit-exact!
        cache0.rollback(3);
        cache1.rollback(3);
        let mut h_replay = det_vec(803, cfg.d_emb, 0.5);
        llama_forward_layer_f32(
            &cfg,
            0,
            &layer,
            &mut cache0,
            3,
            false,
            &mut h_replay,
            &mut scratch,
        )
        .unwrap();
        llama_forward_layer_f32(
            &cfg,
            1,
            &layer,
            &mut cache1,
            3,
            false,
            &mut h_replay,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(h_replay, saved_pos3);
        assert_eq!(scratch.allocation_fingerprint(), fp_before);
    }
}
