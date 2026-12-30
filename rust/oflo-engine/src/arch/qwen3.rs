//! Qwen3 / Qwen3-MoE / Qwen3.5 architecture blueprint (`GQA + QK-Norm + Dense/MoE`).

use crate::arch::{CompiledLayerSpec, LayerFfnKind, LayerMixerKind, ModelArchKind, ModelHyperParams};
use std::collections::HashMap;

pub fn build_layer_specs(hp: &ModelHyperParams) -> Vec<CompiledLayerSpec> {
    let mut specs = Vec::with_capacity(hp.block_count);
    let is_moe = hp.arch.is_moe(hp.expert_count as u32);
    let is_qwen35 = hp.arch == ModelArchKind::Qwen35;

    for l in 0..hp.block_count {
        let mut tensors = HashMap::new();
        tensors.insert("attn_norm".into(), format!("blk.{l}.attn_norm.weight"));
        tensors.insert("ffn_norm".into(), format!("blk.{l}.ffn_norm.weight"));

        let is_recurrent = is_qwen35 && hp.is_recurrent_layer(l);
        let mixer = if is_recurrent {
            tensors.insert("attn_qkv".into(), format!("blk.{l}.attn_qkv.weight"));
            tensors.insert("ssm_conv1d".into(), format!("blk.{l}.ssm_conv1d.weight"));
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
            tensors.insert("attn_q_norm".into(), format!("blk.{l}.attn_q_norm.weight"));
            tensors.insert("attn_k_norm".into(), format!("blk.{l}.attn_k_norm.weight"));
            LayerMixerKind::GqaAttention {
                gated_q: is_qwen35,
                qk_norm: true,
                sparse_indexer_topk: 0,
            }
        };

        let ffn = if is_moe && hp.expert_count > 1 {
            tensors.insert("ffn_gate_inp".into(), format!("blk.{l}.ffn_gate_inp.weight"));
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
