//! Muse-Glimmer (`muse-glimmer` / `muse_glimmer`) architecture blueprint & zero-alloc FP32 operators.
//!
//! Matches upstream `llama.cpp` `muse-glimmer.cpp` mathematically:
//! 1. **Unweighted embedding RMSNorm** before layer 0 (`inpL = rms_norm(tok_embd, weight=None, eps)`).
//! 2. **4-layer SWA / RoPE pattern `[T, T, T, F]`**:
//!    - Layers `0, 1, 2 (mod 4)`: Sliding-window attention (`n_swa`) with Normal RoPE (`rope_freq_base_swa`).
//!    - Layer `3 (mod 4)`: Global full-context attention with NoPE (`RopePairing::None`).
//! 3. **Per-head QK-RMSNorm** (`attn_q_norm`, `attn_k_norm`).
//! 4. **Separate Attention Output Gate** (`attn_gate` / `wqkv_gate`):
//!    `gate = sigmoid(wqkv_gate @ attn_inp)` projected from the pre-attention normed hidden state,
//!    multiplied elementwise onto `attn_out` BEFORE `attn_output` (`wo`) projection.
//! 5. **Sandwich Post-Norms with explicit `post_norm_eps = 1e-8`**:
//!    `ffn_inp = rms_norm(attn_o_proj, attn_post_norm, 1e-8) + inpSA`,
//!    `l_out = rms_norm(ffn_out, ffn_post_norm, 1e-8) + ffn_inp`.
//! 6. **Final Logit Scaling + Softcap**:
//!    `logits = (output @ rms_norm(h, output_norm, eps)) * logit_scale`,
//!    if `final_logit_softcapping > 0`: `logits = softcap * tanh(logits / softcap)`.

use crate::arch::{
    apply_rope_f32, logit_scale_softcap_f32, rms_norm_f32, rms_norm_unweighted_f32, sigmoid_f32,
    silu_f32, CompiledLayerSpec, LayerFfnKind, LayerMixerKind, ModelHyperParams, RopePairing,
    RopeScaling, RopeSpec,
};
use std::collections::HashMap;

/// Hardcoded Muse-Glimmer post-attention / post-FFN RMSNorm epsilon (`muse-glimmer.cpp:62`).
pub const MUSE_GLIMMER_POST_NORM_EPS: f32 = 1e-8;

/// Default Muse-Glimmer sliding-window / RoPE pattern period (`[T, T, T, F]`).
pub const MUSE_GLIMMER_SWA_PERIOD: usize = 4;

/// Builds exact per-layer [`CompiledLayerSpec`] blueprints for Muse-Glimmer.
pub fn build_layer_specs(hp: &ModelHyperParams) -> Vec<CompiledLayerSpec> {
    let mut specs = Vec::with_capacity(hp.block_count);

    for l in 0..hp.block_count {
        let mut tensors = HashMap::new();
        tensors.insert("attn_norm".into(), format!("blk.{l}.attn_norm.weight"));
        tensors.insert(
            "attn_post_norm".into(),
            format!("blk.{l}.post_attention_norm.weight"),
        );
        tensors.insert("attn_q".into(), format!("blk.{l}.attn_q.weight"));
        tensors.insert("attn_k".into(), format!("blk.{l}.attn_k.weight"));
        tensors.insert("attn_v".into(), format!("blk.{l}.attn_v.weight"));
        tensors.insert("attn_q_norm".into(), format!("blk.{l}.attn_q_norm.weight"));
        tensors.insert("attn_k_norm".into(), format!("blk.{l}.attn_k_norm.weight"));
        tensors.insert("attn_gate".into(), format!("blk.{l}.attn_gate.weight"));
        tensors.insert("attn_output".into(), format!("blk.{l}.attn_output.weight"));
        tensors.insert("ffn_norm".into(), format!("blk.{l}.ffn_norm.weight"));
        tensors.insert(
            "ffn_post_norm".into(),
            format!("blk.{l}.post_ffw_norm.weight"),
        );
        tensors.insert("ffn_gate".into(), format!("blk.{l}.ffn_gate.weight"));
        tensors.insert("ffn_up".into(), format!("blk.{l}.ffn_up.weight"));
        tensors.insert("ffn_down".into(), format!("blk.{l}.ffn_down.weight"));

        specs.push(CompiledLayerSpec {
            layer_idx: l,
            is_mtp_layer: false,
            mixer: LayerMixerKind::GqaAttention {
                gated_q: false,
                qk_norm: true,
                sparse_indexer_topk: 0,
            },
            ffn: LayerFfnKind::DenseSwiGlu {
                ffn_dim: hp.feed_forward_length,
            },
            has_ple_inject: false,
            has_engram_inject: false,
            has_hyper_connections: false,
            tensors,
        });
    }

    specs
}

/// Execution configuration for Muse-Glimmer.
#[derive(Debug, Clone)]
pub struct MuseGlimmerConfig {
    pub d_emb: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_freq_base_swa: f32,
    pub rms_eps: f32,
    pub post_norm_eps: f32,
    pub swa_window: usize,
    /// Per-layer SWA / RoPE flag (`true` = SWA + Normal RoPE, `false` = Global NoPE).
    /// Defaults to `[T, T, T, F]` repeating when empty.
    pub swa_pattern: Vec<bool>,
    pub ffn_dim: usize,
    pub logit_scale: f32,
    pub final_logit_softcapping: f32,
}

impl MuseGlimmerConfig {
    /// Returns `true` when layer `il` is a sliding-window Normal-RoPE layer (`false` = Global NoPE).
    #[inline]
    pub fn is_swa_rope_layer(&self, il: usize) -> bool {
        if let Some(&b) = self.swa_pattern.get(il) {
            return b;
        }
        !(il + 1).is_multiple_of(MUSE_GLIMMER_SWA_PERIOD)
    }

    /// Returns the causal attention window `[start..=pos]` for layer `il` at `pos`.
    #[inline]
    pub fn attention_start_pos(&self, il: usize, pos: usize) -> usize {
        if self.is_swa_rope_layer(il) && self.swa_window > 0 && pos + 1 > self.swa_window {
            pos + 1 - self.swa_window
        } else {
            0
        }
    }

    /// Returns the orthogonal [`RopeSpec`] for layer `il` (Normal RoPE on SWA layers, NoPE on global layers).
    #[inline]
    pub fn layer_rope_spec(&self, il: usize) -> RopeSpec {
        if self.is_swa_rope_layer(il) {
            RopeSpec {
                pairing: RopePairing::Normal,
                scaling: RopeScaling::None,
                rope_dim: self.rope_dim.min(self.head_dim),
                rope_offset: 0,
                freq_base: self.rope_freq_base_swa,
                is_inverse: false,
                nope_temp_scale: 0.0,
                nope_floor_scale: 0.0,
            }
        } else {
            RopeSpec::nope()
        }
    }
}

/// Zero-alloc preallocated scratch workspace for Muse-Glimmer.
#[derive(Debug, Clone)]
pub struct MuseGlimmerScratch {
    pub inp_sa: Vec<f32>,
    pub attn_inp: Vec<f32>,
    pub q_buf: Vec<f32>,
    pub k_buf: Vec<f32>,
    pub v_buf: Vec<f32>,
    pub attn_ctx: Vec<f32>,
    pub attn_gate: Vec<f32>,
    pub proj_out: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub ffn_normed: Vec<f32>,
    pub ffn_gate: Vec<f32>,
    pub ffn_up: Vec<f32>,
}

impl MuseGlimmerScratch {
    pub fn new(cfg: &MuseGlimmerConfig) -> Self {
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_kv_head * cfg.head_dim;
        Self {
            inp_sa: vec![0.0; cfg.d_emb],
            attn_inp: vec![0.0; cfg.d_emb],
            q_buf: vec![0.0; q_dim],
            k_buf: vec![0.0; kv_dim],
            v_buf: vec![0.0; kv_dim],
            attn_ctx: vec![0.0; q_dim],
            attn_gate: vec![0.0; q_dim],
            proj_out: vec![0.0; cfg.d_emb],
            post_norm: vec![0.0; cfg.d_emb],
            ffn_normed: vec![0.0; cfg.d_emb],
            ffn_gate: vec![0.0; cfg.ffn_dim.max(1)],
            ffn_up: vec![0.0; cfg.ffn_dim.max(1)],
        }
    }
}

/// Unweighted embedding RMSNorm before layer 0 (`muse-glimmer.cpp:68-69`).
#[inline]
pub fn muse_glimmer_embd_norm_inplace_f32(hidden: &mut [f32], eps: f32) {
    let n = hidden.len();
    if n == 0 {
        return;
    }
    let mut sum_sq = 0.0_f64;
    for &v in hidden.iter() {
        sum_sq += (v as f64) * (v as f64);
    }
    let inv_rms = (1.0_f64 / ((sum_sq / (n as f64)) + (eps as f64)).sqrt()) as f32;
    for v in hidden.iter_mut() {
        *v *= inv_rms;
    }
}

/// Exact Muse-Glimmer attention output gate: `attn_ctx[i] *= sigmoid(attn_gate[i])`.
#[inline]
pub fn muse_glimmer_apply_attn_gate_inplace_f32(attn_ctx: &mut [f32], attn_gate: &[f32]) {
    debug_assert_eq!(attn_ctx.len(), attn_gate.len());
    for i in 0..attn_ctx.len() {
        attn_ctx[i] *= sigmoid_f32(attn_gate[i]);
    }
}

/// Exact Muse-Glimmer post-norm + residual add with `post_norm_eps = 1e-8` (`muse-glimmer.cpp:133-137, 151-155`).
#[inline]
pub fn muse_glimmer_post_norm_residual_f32(
    x: &[f32],
    residual: &[f32],
    post_norm_w: &[f32],
    post_norm_eps: f32,
    tmp_norm: &mut [f32],
    out: &mut [f32],
) {
    rms_norm_f32(x, post_norm_w, post_norm_eps, tmp_norm);
    for i in 0..out.len() {
        out[i] = tmp_norm[i] + residual[i];
    }
}

/// Exact Muse-Glimmer final logit scaling + tanh softcap (`muse-glimmer.cpp:173-181`).
#[inline]
pub fn muse_glimmer_finalize_logits_inplace_f32(
    logits: &mut [f32],
    logit_scale: f32,
    final_logit_softcapping: f32,
) {
    let scale = if logit_scale != 0.0 { logit_scale } else { 1.0 };
    logit_scale_softcap_f32(logits, scale, final_logit_softcapping);
}

/// Reference single-layer Muse-Glimmer forward pass with injected matvec closures (zero heap alloc).
#[allow(clippy::too_many_arguments)]
pub fn muse_glimmer_forward_layer_f32<FQ, FK, FV, FG, FO, FFg, FFu, FFd>(
    cfg: &MuseGlimmerConfig,
    layer_idx: usize,
    pos: usize,
    hidden: &mut [f32],
    attn_norm_w: &[f32],
    attn_q_norm_w: &[f32],
    attn_k_norm_w: &[f32],
    attn_post_norm_w: &[f32],
    ffn_norm_w: &[f32],
    ffn_post_norm_w: &[f32],
    k_cache: &mut [f32],
    v_cache: &mut [f32],
    scratch: &mut MuseGlimmerScratch,
    mut proj_q: FQ,
    mut proj_k: FK,
    mut proj_v: FV,
    mut proj_gate: FG,
    mut proj_o: FO,
    mut proj_ffn_gate: FFg,
    mut proj_ffn_up: FFu,
    mut proj_ffn_down: FFd,
) -> Result<(), String>
where
    FQ: FnMut(&[f32], &mut [f32]) -> Result<(), String>,
    FK: FnMut(&[f32], &mut [f32]) -> Result<(), String>,
    FV: FnMut(&[f32], &mut [f32]) -> Result<(), String>,
    FG: FnMut(&[f32], &mut [f32]) -> Result<(), String>,
    FO: FnMut(&[f32], &mut [f32]) -> Result<(), String>,
    FFg: FnMut(&[f32], &mut [f32]) -> Result<(), String>,
    FFu: FnMut(&[f32], &mut [f32]) -> Result<(), String>,
    FFd: FnMut(&[f32], &mut [f32]) -> Result<(), String>,
{
    let d_emb = cfg.d_emb;
    let hd = cfg.head_dim;
    let kv_dim = cfg.n_kv_head * hd;
    scratch.inp_sa.copy_from_slice(&hidden[..d_emb]);

    // 1. Pre-attention RMSNorm
    rms_norm_f32(&scratch.inp_sa, attn_norm_w, cfg.rms_eps, &mut scratch.attn_inp);

    // 2. Q/K/V projections + per-head QK-RMSNorm + SWA Normal RoPE (or NoPE on global layer)
    proj_q(&scratch.attn_inp, &mut scratch.q_buf)?;
    proj_k(&scratch.attn_inp, &mut scratch.k_buf)?;
    proj_v(&scratch.attn_inp, &mut scratch.v_buf)?;

    for h in 0..cfg.n_head {
        let qh = &mut scratch.q_buf[h * hd..(h + 1) * hd];
        let mut ssq = 0.0_f64;
        for &v in qh.iter() {
            ssq += (v as f64) * (v as f64);
        }
        let inv = (1.0_f64 / ((ssq / (hd as f64)) + (cfg.rms_eps as f64)).sqrt()) as f32;
        for d in 0..hd {
            qh[d] *= inv * attn_q_norm_w[d];
        }
    }
    for h in 0..cfg.n_kv_head {
        let kh = &mut scratch.k_buf[h * hd..(h + 1) * hd];
        let mut ssq = 0.0_f64;
        for &v in kh.iter() {
            ssq += (v as f64) * (v as f64);
        }
        let inv = (1.0_f64 / ((ssq / (hd as f64)) + (cfg.rms_eps as f64)).sqrt()) as f32;
        for d in 0..hd {
            kh[d] *= inv * attn_k_norm_w[d];
        }
    }

    let rope = cfg.layer_rope_spec(layer_idx);
    apply_rope_f32(&mut scratch.q_buf, cfg.n_head, hd, pos, &rope);
    apply_rope_f32(&mut scratch.k_buf, cfg.n_kv_head, hd, pos, &rope);

    // 3. Write K/V cache & run online-softmax SWA/Global GQA
    k_cache[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&scratch.k_buf);
    v_cache[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&scratch.v_buf);

    let start_pos = cfg.attention_start_pos(layer_idx, pos);
    let kq_scale = 1.0_f64 / (hd as f64).sqrt();
    let gqa_ratio = (cfg.n_head / cfg.n_kv_head.max(1)).max(1);

    for h in 0..cfg.n_head {
        let kvh = h / gqa_ratio;
        let q_h = &scratch.q_buf[h * hd..(h + 1) * hd];
        let o_h = &mut scratch.attn_ctx[h * hd..(h + 1) * hd];
        o_h.fill(0.0);
        let mut r_max = f64::NEG_INFINITY;
        let mut r_sum = 0.0_f64;
        for p in start_pos..=pos {
            let k_p = &k_cache[p * kv_dim + kvh * hd..p * kv_dim + (kvh + 1) * hd];
            let v_p = &v_cache[p * kv_dim + kvh * hd..p * kv_dim + (kvh + 1) * hd];
            let mut dot = 0.0_f64;
            for d in 0..hd {
                dot += (q_h[d] as f64) * (k_p[d] as f64);
            }
            let logit = dot * kq_scale;
            if logit > r_max {
                let sc = if r_sum > 0.0 { (r_max - logit).exp() } else { 0.0 };
                r_sum = r_sum * sc + 1.0;
                let scf = sc as f32;
                for d in 0..hd {
                    o_h[d] = o_h[d] * scf + v_p[d];
                }
                r_max = logit;
            } else {
                let w = (logit - r_max).exp();
                r_sum += w;
                let wf = w as f32;
                for d in 0..hd {
                    o_h[d] += wf * v_p[d];
                }
            }
        }
        let inv = if r_sum > 0.0 { (1.0 / r_sum) as f32 } else { 0.0 };
        for v in o_h.iter_mut() {
            *v *= inv;
        }
    }

    // 4. Separate attn_gate from `attn_inp` -> sigmoid -> multiply before wo
    proj_gate(&scratch.attn_inp, &mut scratch.attn_gate)?;
    muse_glimmer_apply_attn_gate_inplace_f32(&mut scratch.attn_ctx, &scratch.attn_gate);
    proj_o(&scratch.attn_ctx, &mut scratch.proj_out)?;

    // 5. Post-attention RMSNorm (eps = 1e-8) + residual add
    muse_glimmer_post_norm_residual_f32(
        &scratch.proj_out,
        &scratch.inp_sa,
        attn_post_norm_w,
        cfg.post_norm_eps,
        &mut scratch.post_norm,
        hidden,
    );

    // 6. Pre-FFN RMSNorm + Dense SwiGLU + Post-FFN RMSNorm (eps = 1e-8) + residual add
    scratch.inp_sa.copy_from_slice(&hidden[..d_emb]);
    rms_norm_f32(&scratch.inp_sa, ffn_norm_w, cfg.rms_eps, &mut scratch.ffn_normed);
    proj_ffn_gate(&scratch.ffn_normed, &mut scratch.ffn_gate)?;
    proj_ffn_up(&scratch.ffn_normed, &mut scratch.ffn_up)?;
    for i in 0..cfg.ffn_dim {
        scratch.ffn_gate[i] = silu_f32(scratch.ffn_gate[i]) * scratch.ffn_up[i];
    }
    proj_ffn_down(&scratch.ffn_gate[..cfg.ffn_dim], &mut scratch.proj_out)?;

    muse_glimmer_post_norm_residual_f32(
        &scratch.proj_out,
        &scratch.inp_sa,
        ffn_post_norm_w,
        cfg.post_norm_eps,
        &mut scratch.post_norm,
        hidden,
    );
    Ok(())
}

/// Unweighted RMSNorm helper re-export for parity checks.
#[inline]
pub fn muse_glimmer_unweighted_norm_f32(x: &[f32], eps: f32, out: &mut [f32]) {
    rms_norm_unweighted_f32(x, eps, out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swa_pattern_and_logit_softcap_match_muse_glimmer() {
        let cfg = MuseGlimmerConfig {
            d_emb: 8,
            n_layer: 8,
            n_head: 2,
            n_kv_head: 1,
            head_dim: 4,
            rope_dim: 4,
            rope_freq_base_swa: 10_000.0,
            rms_eps: 1e-6,
            post_norm_eps: MUSE_GLIMMER_POST_NORM_EPS,
            swa_window: 128,
            swa_pattern: Vec::new(),
            ffn_dim: 16,
            logit_scale: 0.5,
            final_logit_softcapping: 30.0,
        };
        // [T, T, T, F] repeating
        assert!(cfg.is_swa_rope_layer(0));
        assert!(cfg.is_swa_rope_layer(1));
        assert!(cfg.is_swa_rope_layer(2));
        assert!(!cfg.is_swa_rope_layer(3));
        assert!(cfg.is_swa_rope_layer(4));
        assert!(!cfg.is_swa_rope_layer(7));
        assert_eq!(cfg.layer_rope_spec(0).pairing, RopePairing::Normal);
        assert_eq!(cfg.layer_rope_spec(3).pairing, RopePairing::None);
        assert_eq!(cfg.attention_start_pos(0, 200), 73);
        assert_eq!(cfg.attention_start_pos(3, 200), 0);

        let mut logits = [10.0_f32, -100.0, 0.0, 60.0];
        muse_glimmer_finalize_logits_inplace_f32(&mut logits, 0.5, 30.0);
        for (x, &y) in [10.0_f32, -100.0, 0.0, 60.0].iter().zip(&logits) {
            let expected = 30.0 * ((x * 0.5) / 30.0).tanh();
            assert!((y - expected).abs() < 1e-5);
        }
    }
}
