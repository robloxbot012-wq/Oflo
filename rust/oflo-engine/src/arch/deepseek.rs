//! DeepSeek-V3 / V4 / V4.1 architecture blueprint (MLA + CSA2 sparse top-2048 indexer +
//! Engram conditional memory + 256/384-expert MoE + MTP).

use crate::arch::{CompiledLayerSpec, EngramSpec, LayerFfnKind, LayerMixerKind, ModelHyperParams};
use std::collections::HashMap;

pub fn build_layer_specs(hp: &ModelHyperParams) -> Vec<CompiledLayerSpec> {
    let mut specs = Vec::with_capacity(hp.block_count);
    let kv_lora_rank = hp.kv_lora_rank.max(512);
    let q_lora_rank = hp.q_lora_rank;

    for l in 0..hp.block_count {
        let is_mtp = l >= hp.backbone_blocks;
        let is_dense = l < hp.leading_dense_blocks;
        let has_engram = hp
            .engram
            .as_ref()
            .is_some_and(|e| e.layers.contains(&(l as u32)));

        let mut tensors = HashMap::new();
        tensors.insert("attn_norm".into(), format!("blk.{l}.attn_norm.weight"));
        tensors.insert("ffn_norm".into(), format!("blk.{l}.ffn_norm.weight"));

        // Multi-Head Latent Attention (MLA) projections
        if q_lora_rank > 0 {
            tensors.insert("attn_q_a".into(), format!("blk.{l}.attn_q_a.weight"));
            tensors.insert("attn_q_a_norm".into(), format!("blk.{l}.attn_q_a_norm.weight"));
            tensors.insert("attn_q_b".into(), format!("blk.{l}.attn_q_b.weight"));
        } else {
            tensors.insert("attn_q".into(), format!("blk.{l}.attn_q.weight"));
        }
        tensors.insert("attn_kv_a_mqa".into(), format!("blk.{l}.attn_kv_a_mqa.weight"));
        tensors.insert("attn_kv_a_norm".into(), format!("blk.{l}.attn_kv_a_norm.weight"));
        tensors.insert("attn_kv_b".into(), format!("blk.{l}.attn_kv_b.weight"));
        tensors.insert("attn_output".into(), format!("blk.{l}.attn_output.weight"));

        // CSA2 sparse top-k indexer (DeepSeek-V3.2 / V4 / V4.1)
        if hp.indexer_top_k > 0 {
            tensors.insert("indexer_q".into(), format!("blk.{l}.indexer.q_proj.weight"));
            tensors.insert("indexer_k".into(), format!("blk.{l}.indexer.k_proj.weight"));
            tensors.insert("indexer_w".into(), format!("blk.{l}.indexer.weights_proj.weight"));
        }

        if has_engram {
            tensors.insert("engram_table".into(), format!("blk.{l}.engram.table.weight"));
            tensors.insert("engram_key".into(), format!("blk.{l}.engram.key.weight"));
            tensors.insert("engram_value".into(), format!("blk.{l}.engram.value.weight"));
            tensors.insert("engram_conv".into(), format!("blk.{l}.engram.conv1d.weight"));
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
            tensors.insert("ffn_gate_exps".into(), format!("blk.{l}.ffn_gate_exps.weight"));
            tensors.insert("ffn_up_exps".into(), format!("blk.{l}.ffn_up_exps.weight"));
            tensors.insert("ffn_down_exps".into(), format!("blk.{l}.ffn_down_exps.weight"));
            if hp.shared_ffn_length > 0 {
                tensors.insert("ffn_gate_shexp".into(), format!("blk.{l}.ffn_gate_shexp.weight"));
                tensors.insert("ffn_up_shexp".into(), format!("blk.{l}.ffn_up_shexp.weight"));
                tensors.insert("ffn_down_shexp".into(), format!("blk.{l}.ffn_down_shexp.weight"));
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

/// Computes deterministic Engram conditional-memory hash row IDs for pre-Layer-0 prefetch.
pub fn compute_engram_row_indices(spec: &EngramSpec, tokens: &[u32], pos: usize) -> Vec<u64> {
    let mut rows = Vec::with_capacity(spec.num_heads as usize);
    if tokens.is_empty() || pos >= tokens.len() {
        return rows;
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
        let prime = spec.vocab_primes.get(h).copied().unwrap_or(1_000_003).max(1);
        rows.push(acc % prime);
    }
    rows
}
