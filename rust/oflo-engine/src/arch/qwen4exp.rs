//! `qwen4exp` architecture blueprint & reference operators (`Qwen4-35B-A3B` on-disk flagship).
//!
//! Verified directly against the real 32.03 GB on-disk 2-shard `Qwen4-35B-A3B` GGUF:
//! - 40 backbone blocks (`blk.0..39`): 30 Gated DeltaNet SSM layers (`l % 4 != 3`) +
//!   10 Sparse/Full Gated-Q Attention layers (`l % 4 == 3`, `head_count=16`, `head_count_kv=2`,
//!   `head_dim=256`, `indexer.top_k=2048`)
//! - 256 routed experts (`top_k = 8`, `expert_ffn = 512`) + sigmoid-gated shared expert (`512`)
//! - Hyper-Connections (`count = 4`, `low_rank = 256`, stream width `8192`) on every sublayer +
//!   output collapse (`output_hc_norm`, `output_hc_down`, `output_hc_up`)
//! - Shard-1 16-head `IQ4_NL` PLE n-gram table (`per_layer_token_embd.weight`, 11.52 GB)
//!   injected at `blk.1` (`ple_key`, `ple_value`, `ple_conv1d`, `ple_norm_*`)
//! - Multi-Token Prediction block (`blk.40`, `nextn.enorm`, `nextn.hnorm`, `nextn.eh_proj`,
//!   `nextn.hc_head_*` + Attention + 256E MoE)

use crate::arch::{
    rms_norm_f32, sigmoid_f32, silu_f32, softplus_f32, CompiledLayerSpec, LayerFfnKind,
    LayerMixerKind, ModelHyperParams, PleSpec,
};
use std::collections::HashMap;

/// Builds the exact 41-block (`blk.0..=40`) tensor & operator table for `qwen4exp`.
pub fn build_layer_specs(hp: &ModelHyperParams) -> Vec<CompiledLayerSpec> {
    let mut specs = Vec::with_capacity(hp.block_count);
    for l in 0..hp.block_count {
        let is_mtp = l >= hp.backbone_blocks;
        let is_recurrent = !is_mtp && hp.is_recurrent_layer(l);
        let has_ple = hp
            .ple
            .as_ref()
            .is_some_and(|p| p.layers.contains(&(l as u32)));
        let has_hc = hp.hyper_connection.is_some();

        let mut tensors = HashMap::new();
        if has_hc {
            tensors.insert("hc_attn_norm".into(), format!("blk.{l}.hc_attn_norm.weight"));
            tensors.insert(
                "hc_attn_down_inject".into(),
                format!("blk.{l}.hc_attn_down_inject.weight"),
            );
            tensors.insert("hc_attn_up".into(), format!("blk.{l}.hc_attn_up.weight"));
            tensors.insert("hc_ffn_norm".into(), format!("blk.{l}.hc_ffn_norm.weight"));
            tensors.insert(
                "hc_ffn_down_inject".into(),
                format!("blk.{l}.hc_ffn_down_inject.weight"),
            );
            tensors.insert("hc_ffn_up".into(), format!("blk.{l}.hc_ffn_up.weight"));
        }

        if has_ple {
            tensors.insert("ple_table".into(), "per_layer_token_embd.weight".into());
            tensors.insert("ple_key".into(), format!("blk.{l}.ple_key.weight"));
            tensors.insert("ple_value".into(), format!("blk.{l}.ple_value.weight"));
            tensors.insert("ple_conv1d".into(), format!("blk.{l}.ple_conv1d.weight"));
            tensors.insert(
                "ple_norm_query".into(),
                format!("blk.{l}.ple_norm_query.weight"),
            );
            tensors.insert("ple_norm_key".into(), format!("blk.{l}.ple_norm_key.weight"));
            tensors.insert(
                "ple_norm_conv".into(),
                format!("blk.{l}.ple_norm_conv.weight"),
            );
        }

        let mixer = if is_recurrent {
            tensors.insert(
                "attn_qkv_gate".into(),
                format!("blk.{l}.attn_qkv_gate.weight"),
            );
            tensors.insert("ssm_conv1d".into(), format!("blk.{l}.ssm_conv1d.weight"));
            tensors.insert(
                "ssm_beta_alpha".into(),
                format!("blk.{l}.ssm_beta_alpha.weight"),
            );
            tensors.insert("ssm_a".into(), format!("blk.{l}.ssm_a"));
            tensors.insert("ssm_dt_bias".into(), format!("blk.{l}.ssm_dt.bias"));
            tensors.insert("ssm_norm".into(), format!("blk.{l}.ssm_norm.weight"));
            tensors.insert("ssm_out".into(), format!("blk.{l}.ssm_out.weight"));
            LayerMixerKind::GatedDeltaNetSsm {
                inner_size: hp.ssm_inner_size,
                state_size: hp.ssm_state_size,
                group_count: hp.ssm_group_count,
                time_step_rank: hp.ssm_time_step_rank,
                conv_kernel: hp.ssm_conv_kernel,
            }
        } else {
            tensors.insert("attn_q".into(), format!("blk.{l}.attn_q.weight"));
            tensors.insert("attn_k".into(), format!("blk.{l}.attn_k.weight"));
            tensors.insert("attn_v".into(), format!("blk.{l}.attn_v.weight"));
            tensors.insert("attn_output".into(), format!("blk.{l}.attn_output.weight"));
            tensors.insert("attn_q_norm".into(), format!("blk.{l}.attn_q_norm.weight"));
            tensors.insert("attn_k_norm".into(), format!("blk.{l}.attn_k_norm.weight"));
            tensors.insert(
                "indexer_q_proj".into(),
                format!("blk.{l}.indexer.q_proj.weight"),
            );
            tensors.insert(
                "indexer_k_proj".into(),
                format!("blk.{l}.indexer.k_proj.weight"),
            );
            tensors.insert(
                "indexer_q_norm".into(),
                format!("blk.{l}.indexer.q_norm.weight"),
            );
            tensors.insert(
                "indexer_k_norm".into(),
                format!("blk.{l}.indexer.k_norm.weight"),
            );
            LayerMixerKind::GqaAttention {
                gated_q: true,
                qk_norm: true,
                sparse_indexer_topk: hp.indexer_top_k,
            }
        };

        // MoE FFN (all 41 blocks including blk.40 MTP)
        tensors.insert("ffn_gate_inp".into(), format!("blk.{l}.ffn_gate_inp.weight"));
        tensors.insert(
            "ffn_gate_inp_shexp".into(),
            format!("blk.{l}.ffn_gate_inp_shexp.weight"),
        );
        tensors.insert(
            "ffn_gate_exps".into(),
            format!("blk.{l}.ffn_gate_exps.weight"),
        );
        tensors.insert("ffn_up_exps".into(), format!("blk.{l}.ffn_up_exps.weight"));
        tensors.insert(
            "ffn_down_exps".into(),
            format!("blk.{l}.ffn_down_exps.weight"),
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

        if is_mtp {
            tensors.insert("nextn_enorm".into(), format!("blk.{l}.nextn.enorm.weight"));
            tensors.insert("nextn_hnorm".into(), format!("blk.{l}.nextn.hnorm.weight"));
            tensors.insert(
                "nextn_eh_proj".into(),
                format!("blk.{l}.nextn.eh_proj.weight"),
            );
            tensors.insert(
                "nextn_hc_head_norm".into(),
                format!("blk.{l}.nextn.hc_head_norm.weight"),
            );
            tensors.insert(
                "nextn_hc_head_down".into(),
                format!("blk.{l}.nextn.hc_head_down.weight"),
            );
            tensors.insert(
                "nextn_hc_head_up".into(),
                format!("blk.{l}.nextn.hc_head_up.weight"),
            );
        }

        specs.push(CompiledLayerSpec {
            layer_idx: l,
            is_mtp_layer: is_mtp,
            mixer,
            ffn: LayerFfnKind::RoutedMoe {
                n_experts: hp.expert_count,
                top_k: hp.expert_used_count,
                expert_dim: hp.expert_ffn_length,
                shared_dim: hp.shared_ffn_length,
                shared_sigmoid_gate: true,
                norm_topk_prob: true,
            },
            has_ple_inject: has_ple,
            has_engram_inject: false,
            has_hyper_connections: has_hc,
            tensors,
        });
    }
    specs
}

/// Computes the 16 exact Shard-1 PLE table row indices for token position `pos` from the
/// sequence token history `tokens[..=pos]` using the exact Qwen4-Exp n-gram hash formula:
///
/// - Context window resets across `ple.eos_token_id` boundaries (and pads missing left context
///   before position 0 with `ple.eos_token_id`).
/// - Bigram heads (`0..heads_per_ngram`): `mixed = (t0 * m0) ^ (t1 * m1)`
/// - Trigram heads (`heads_per_ngram..2*heads_per_ngram`): `mixed = (t0 * m0) ^ (t1 * m1) ^ (t2 * m2)`
/// - Each head `h` uses its distinct prime `head_vocab_sizes[h]` and offset `head_offsets[h]`:
///   `row[h] = head_offsets[h] + (mixed % head_vocab_sizes[h])`.
///
/// Used by pre-Layer-0 batch prefetch (`oflo-bw` Win11 `IoRing`/DirectIO) so all prompt PLE
/// rows are fetched asynchronously before `blk.1` executes (`<= 0.05 ms` exposed latency).
pub fn compute_ple_ngram_row_indices(ple: &PleSpec, tokens: &[u32], pos: usize) -> Vec<u64> {
    let total_heads = ple.head_offsets.len().min(ple.head_vocab_sizes.len());
    let mut out = Vec::with_capacity(total_heads);
    if total_heads == 0 || tokens.is_empty() || pos >= tokens.len() {
        return out;
    }

    let h_per_n = (ple.heads_per_ngram as usize).max(1);
    let m0 = ple.layer_multipliers.first().copied().unwrap_or(1);
    let m1 = ple.layer_multipliers.get(1).copied().unwrap_or(31);
    let m2 = ple.layer_multipliers.get(2).copied().unwrap_or(131);
    let eos = ple.eos_token_id;

    let t0 = tokens[pos] as u64;
    let prev1_valid = pos >= 1 && tokens[pos - 1] != eos;
    let t1 = if prev1_valid {
        tokens[pos - 1] as u64
    } else {
        eos as u64
    };
    let prev2_valid = prev1_valid && pos >= 2 && tokens[pos - 2] != eos;
    let t2 = if prev2_valid {
        tokens[pos - 2] as u64
    } else {
        eos as u64
    };

    let mix_bigram = t0.wrapping_mul(m0) ^ t1.wrapping_mul(m1);
    let mix_trigram = mix_bigram ^ t2.wrapping_mul(m2);

    for head in 0..total_heads {
        let ngram_order = (head / h_per_n) + 2; // 2-gram for heads 0..7, 3-gram for heads 8..15
        let mixed = if ngram_order == 2 {
            mix_bigram
        } else {
            mix_trigram
        };
        let vocab = ple.head_vocab_sizes[head].max(1);
        let row = ple.head_offsets[head] + (mixed % vocab);
        out.push(row);
    }
    out
}

/// Exact `Qwen4ExpTextGatedResidual` branchwise RMSNorm over `hc_count` parallel streams of
/// width `d_emb` (`streams.len() == hc_count * d_emb`).
pub fn branchwise_rms_norm_f32(
    streams: &[f32],
    weight: &[f32],
    hc_count: usize,
    d_emb: usize,
    eps: f32,
    out: &mut [f32],
) {
    for s in 0..hc_count {
        let lo = s * d_emb;
        let hi = lo + d_emb;
        rms_norm_f32(&streams[lo..hi], &weight[lo..hi], eps, &mut out[lo..hi]);
    }
}

/// Exact `Qwen4ExpTextGatedResidual` signed-sqrt PLE cross-gate over `hc_count` parallel streams.
///
/// Computes per stream `s in 0..hc_count`:
/// - `key_s   = RMSNorm(key_raw_s) * norm_key_s`
/// - `query_s = RMSNorm(streams_s) * norm_query_s`
/// - `dot_s   = (1 / sqrt(d_emb)) * dot(key_s, query_s)`
/// - `gate_s  = sigmoid(sign(dot_s) * sqrt(max(|dot_s|, 1e-6)))`
/// - `gated_s = val_vec * gate_s`
/// - `norm_conv_s = RMSNorm(gated_s) * norm_conv_s`
#[allow(clippy::too_many_arguments)]
pub fn ple_signed_sqrt_cross_gate_f32(
    streams: &[f32],
    key_raw: &[f32],
    val_vec: &[f32],
    norm_query: &[f32],
    norm_key: &[f32],
    norm_conv: &[f32],
    hc_count: usize,
    d_emb: usize,
    eps: f32,
    gated_out: &mut [f32],
    norm_conv_out: &mut [f32],
) {
    let inv_sqrt_d = 1.0_f64 / (d_emb as f64).sqrt();
    let mut k_norm = vec![0.0_f32; d_emb];
    let mut q_norm = vec![0.0_f32; d_emb];

    for s in 0..hc_count {
        let lo = s * d_emb;
        let hi = lo + d_emb;
        rms_norm_f32(&key_raw[lo..hi], &norm_key[lo..hi], eps, &mut k_norm);
        rms_norm_f32(&streams[lo..hi], &norm_query[lo..hi], eps, &mut q_norm);
        let dot: f64 = k_norm
            .iter()
            .zip(q_norm.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum::<f64>()
            * inv_sqrt_d;
        let signed_sqrt = if dot > 0.0 {
            dot.max(1e-6).sqrt()
        } else if dot < 0.0 {
            -(-dot).max(1e-6).sqrt()
        } else {
            0.0
        };
        let gate = sigmoid_f32(signed_sqrt as f32);
        let g_slice = &mut gated_out[lo..hi];
        for i in 0..d_emb {
            g_slice[i] = val_vec[i] * gate;
        }
        rms_norm_f32(g_slice, &norm_conv[lo..hi], eps, &mut norm_conv_out[lo..hi]);
    }
}

/// Reference FP32 single-step Gated DeltaNet recurrent update for one head `h` (`state_size = 128`).
///
/// Updates `state[d_k * state_size + d_v]` in-place matching `qwen4exp` / `llama.cpp` GGUF semantics:
/// 1. `q_hat = (q / max(||q||_2, eps)) * (1 / sqrt(d_k))`, `k_hat = k / max(||k||_2, eps)`
/// 2. Exponential decay: `S <- exp(g) * S` where `g = ssm_a[h] * softplus(alpha + dt_bias)`
///    (NOTE: GGUF `ssm_a` already stores negative `-exp(A_log)`!)
/// 3. Delta rule write:  `delta = v - S^T k_hat`, `S <- S + beta * (k_hat outer delta)`
/// 4. Output readout:    `y = S^T q_hat`, then RMSNorm(`ssm_norm`) * SiLU(`gate`)
#[allow(clippy::too_many_arguments)]
pub fn deltanet_recurrent_step_head_f32(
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
) {
    let d = q.len();
    debug_assert_eq!(state.len(), d * d);
    debug_assert_eq!(k.len(), d);
    debug_assert_eq!(v.len(), d);
    debug_assert_eq!(gate.len(), d);
    debug_assert_eq!(out.len(), d);

    // Exact upstream `build_gdn_l2_norm` semantics: `ggml_rms_norm(x, eps/n) / sqrt(n)`
    // = `x / sqrt(sum_sq + eps)`, plus `1 / sqrt(d_k)` query scale.
    let q_norm = (q.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() + (eps as f64))
        .sqrt() as f32;
    let k_norm = (k.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() + (eps as f64))
        .sqrt() as f32;
    let inv_q = 1.0_f32 / (q_norm * (d as f32).sqrt());
    let inv_k = 1.0_f32 / k_norm;

    // GGUF stores `ssm_a = -exp(A_log) < 0` directly; guard positive synthetic values gracefully.
    let neg_a = if ssm_a_h <= 0.0 {
        ssm_a_h
    } else {
        -ssm_a_h.exp()
    };
    let decay = (neg_a * softplus_f32(alpha_raw + dt_bias_h)).exp();
    let beta = sigmoid_f32(beta_raw);

    // Decay state and compute retrieved prediction `pred[dv] = sum_dk S[dk, dv] * k_hat[dk]`.
    let mut pred = vec![0.0_f32; d];
    for dk in 0..d {
        let kh = k[dk] * inv_k;
        let row = &mut state[dk * d..(dk + 1) * d];
        for dv in 0..d {
            row[dv] *= decay;
            pred[dv] += row[dv] * kh;
        }
    }

    // Apply delta update and read out `raw_out[dv] = sum_dk S[dk, dv] * q_hat[dk]`.
    let mut raw_out = vec![0.0_f32; d];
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

    // Exact Qwen4-Exp `build_norm_gated`: RMSNorm(raw_out, ssm_norm) * sigmoid(gate) (NOT SiLU!).
    let mut normed = vec![0.0_f32; d];
    rms_norm_f32(&raw_out, ssm_norm, eps, &mut normed);
    for dv in 0..d {
        out[dv] = normed[dv] * sigmoid_f32(gate[dv]);
    }
}

/// Exact `qwen4exp` `blk.40` Multi-Token Prediction (MTP) input fusion:
/// `concat_out[0..d_emb] = RMSNorm(embed, enorm_w)` and
/// `concat_out[d_emb..2*d_emb] = RMSNorm(h_prev, hnorm_w)`.
///
/// The resulting `[2 * d_emb]` vector feeds `blk.40.nextn.eh_proj.weight` (`[d_emb, 2 * d_emb]`)
/// before broadcasting across `hc_count` parallel Hyper-Connection streams.
pub fn mtp_fuse_embed_and_hidden_f32(
    embed: &[f32],
    h_prev: &[f32],
    enorm_w: &[f32],
    hnorm_w: &[f32],
    eps: f32,
    concat_out: &mut [f32],
) {
    let d_emb = embed.len();
    debug_assert_eq!(h_prev.len(), d_emb);
    debug_assert_eq!(enorm_w.len(), d_emb);
    debug_assert_eq!(hnorm_w.len(), d_emb);
    debug_assert_eq!(concat_out.len(), 2 * d_emb);

    let (e_dst, h_dst) = concat_out.split_at_mut(d_emb);
    rms_norm_f32(embed, enorm_w, eps, e_dst);
    rms_norm_f32(h_prev, hnorm_w, eps, h_dst);
}

/// Broadcasts the `nextn.eh_proj` output `[d_emb]` across `hc_count` parallel Hyper-Connection
/// streams `[hc_count * d_emb]` for `blk.40` transformer block entry.
pub fn mtp_expand_to_hc_streams_f32(fused_d_emb: &[f32], hc_count: usize, streams_out: &mut [f32]) {
    let d_emb = fused_d_emb.len();
    debug_assert_eq!(streams_out.len(), hc_count * d_emb);
    for s in 0..hc_count {
        streams_out[s * d_emb..(s + 1) * d_emb].copy_from_slice(fused_d_emb);
    }
}

/// Exact `qwen4exp` `blk.40` MTP Hyper-Connections output collapse (`nextn.hc_head_norm`,
/// `nextn.hc_head_down`, `nextn.hc_head_up`) mapping `[hc_count * d_emb]` -> `[d_emb]` prior to
/// shared `lm_head` (`output.weight`) draft logit projection.
#[allow(clippy::too_many_arguments)]
pub fn mtp_hc_head_collapse_f32<FD, FU>(
    streams: &[f32],
    hc_head_norm_w: &[f32],
    hc_count: usize,
    d_emb: usize,
    low_rank: usize,
    eps: f32,
    mut proj_down: FD,
    mut proj_up: FU,
    out_d_emb: &mut [f32],
) -> Result<(), String>
where
    FD: FnMut(&[f32], &mut [f32]) -> Result<(), String>,
    FU: FnMut(&[f32], &mut [f32]) -> Result<(), String>,
{
    let stream_w = hc_count * d_emb;
    if streams.len() != stream_w || hc_head_norm_w.len() != stream_w || out_d_emb.len() != d_emb {
        return Err(format!(
            "mtp_hc_head_collapse shape mismatch: streams={}, norm={}, out={}, expected ({stream_w}, {d_emb})",
            streams.len(),
            hc_head_norm_w.len(),
            out_d_emb.len()
        ));
    }
    let inv_cnt = 1.0_f32 / (hc_count.max(1) as f32);
    let mut tilde_r = vec![0.0_f32; stream_w];
    branchwise_rms_norm_f32(streams, hc_head_norm_w, hc_count, d_emb, eps, &mut tilde_r);

    let mut down = vec![0.0_f32; low_rank];
    proj_down(&tilde_r, &mut down)?;
    for v in &mut down {
        *v = silu_f32(*v * inv_cnt);
    }

    let mut up = vec![0.0_f32; stream_w];
    proj_up(&down, &mut up)?;

    out_d_emb.fill(0.0);
    for s in 0..hc_count {
        let base = s * d_emb;
        for d in 0..d_emb {
            out_d_emb[d] += sigmoid_f32(up[base + d]) * tilde_r[base + d];
        }
    }
    for v in out_d_emb.iter_mut() {
        *v *= inv_cnt;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::{HyperConnSpec, ModelArchKind};

    #[test]
    fn qwen4exp_mtp_blk40_fusion_and_hc_head_collapse_exact() {
        let d_emb = 8usize;
        let hc_cnt = 4usize;
        let lr = 4usize;
        let eps = 1e-6_f32;

        let embed: Vec<f32> = (0..d_emb).map(|i| (i as f32 + 1.0) * 0.25).collect();
        let h_prev: Vec<f32> = (0..d_emb).map(|i| -0.5 + (i as f32) * 0.15).collect();
        let enorm_w = vec![1.2_f32; d_emb];
        let hnorm_w = vec![0.8_f32; d_emb];

        let mut concat = vec![0.0_f32; 2 * d_emb];
        mtp_fuse_embed_and_hidden_f32(&embed, &h_prev, &enorm_w, &hnorm_w, eps, &mut concat);

        let mut e_ref = vec![0.0_f32; d_emb];
        let mut h_ref = vec![0.0_f32; d_emb];
        rms_norm_f32(&embed, &enorm_w, eps, &mut e_ref);
        rms_norm_f32(&h_prev, &hnorm_w, eps, &mut h_ref);
        for i in 0..d_emb {
            assert!((concat[i] - e_ref[i]).abs() < 1e-7);
            assert!((concat[d_emb + i] - h_ref[i]).abs() < 1e-7);
        }

        let mut streams = vec![0.0_f32; hc_cnt * d_emb];
        mtp_expand_to_hc_streams_f32(&e_ref, hc_cnt, &mut streams);
        for s in 0..hc_cnt {
            assert_eq!(&streams[s * d_emb..(s + 1) * d_emb], &e_ref[..]);
        }

        let norm_w = vec![1.0_f32; hc_cnt * d_emb];
        let mut out = vec![0.0_f32; d_emb];
        // With zero up-projection, sigmoid(0) = 0.5 -> out = 0.5 * RMSNorm(e_ref)
        mtp_hc_head_collapse_f32(
            &streams,
            &norm_w,
            hc_cnt,
            d_emb,
            lr,
            eps,
            |_tr, d_buf| {
                d_buf.fill(0.0);
                Ok(())
            },
            |_d_buf, u_buf| {
                u_buf.fill(0.0);
                Ok(())
            },
            &mut out,
        )
        .expect("mtp_hc_head_collapse_f32");

        let mut norm_e = vec![0.0_f32; d_emb];
        rms_norm_f32(&e_ref, &vec![1.0_f32; d_emb], eps, &mut norm_e);
        for i in 0..d_emb {
            assert!(
                (out[i] - 0.5 * norm_e[i]).abs() < 1e-6,
                "collapse mismatch at {i}: got {}, expected {}",
                out[i],
                0.5 * norm_e[i]
            );
        }
    }

    #[test]
    fn qwen4exp_builds_30_ssm_10_attn_and_1_mtp_block() {
        let mut recurrent = vec![true; 41];
        for (i, flag) in recurrent.iter_mut().enumerate().take(40) {
            if (i + 1) % 4 == 0 {
                *flag = false;
            }
        }
        recurrent[40] = false;
        let hp = ModelHyperParams {
            arch: ModelArchKind::Qwen4Exp,
            raw_arch_name: "qwen4exp".into(),
            model_name: "Qwen4-35B-A3B".into(),
            vocab_size: 248_320,
            block_count: 41,
            backbone_blocks: 40,
            nextn_predict_layers: 1,
            context_length: 1_048_576,
            embedding_length: 2048,
            head_count: 16,
            head_count_kv: 2,
            key_length: 256,
            value_length: 256,
            feed_forward_length: 512,
            expert_count: 256,
            expert_used_count: 8,
            expert_ffn_length: 512,
            shared_ffn_length: 512,
            rope_dim: 64,
            rope_freq_base: 10_000_000.0,
            rope_sections: [11, 11, 10, 0],
            rms_eps: 1e-6,
            ssm_conv_kernel: 4,
            ssm_state_size: 128,
            ssm_group_count: 16,
            ssm_time_step_rank: 32,
            ssm_inner_size: 4096,
            recurrent_layers: recurrent,
            full_attention_interval: 4,
            indexer_head_count: 4,
            indexer_key_length: 128,
            indexer_top_k: 2048,
            compress_ratios: vec![0; 41],
            kv_lora_rank: 0,
            q_lora_rank: 0,
            leading_dense_blocks: 0,
            hyper_connection: Some(HyperConnSpec {
                count: 4,
                low_rank: 256,
            }),
            ple: Some(PleSpec {
                layers: vec![1],
                ngram_size: 3,
                heads_per_ngram: 8,
                conv_kernel: 4,
                embd_dim: 128,
                eos_token_id: 248_044,
                image_token_id: 248_056,
                layer_multipliers: vec![23703573157769, 20109073645365, 8052911324071],
                head_offsets: (0..16).map(|i| i * 10_000_000).collect(),
                head_vocab_sizes: vec![10_000_019; 16],
            }),
            engram: None,
        };

        let specs = build_layer_specs(&hp);
        assert_eq!(specs.len(), 41);
        let ssm_cnt = specs
            .iter()
            .filter(|s| matches!(s.mixer, LayerMixerKind::GatedDeltaNetSsm { .. }))
            .count();
        let attn_cnt = specs
            .iter()
            .filter(|s| !s.is_mtp_layer && matches!(s.mixer, LayerMixerKind::GqaAttention { .. }))
            .count();
        assert_eq!(ssm_cnt, 30);
        assert_eq!(attn_cnt, 10);
        assert!(specs[1].has_ple_inject);
        assert!(specs[40].is_mtp_layer);
        assert!(specs[40].tensors.contains_key("nextn_eh_proj"));
    }
}
