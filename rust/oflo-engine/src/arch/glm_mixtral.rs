//! GLM-4 / GLM-4.5-Air and Mixtral MoE architecture blueprints.

use crate::arch::{CompiledLayerSpec, LayerFfnKind, LayerMixerKind, ModelArchKind, ModelHyperParams};
use std::collections::HashMap;

pub fn build_layer_specs(hp: &ModelHyperParams) -> Vec<CompiledLayerSpec> {
    let mut specs = Vec::with_capacity(hp.block_count);
    let is_glm = matches!(hp.arch, ModelArchKind::Glm4 | ModelArchKind::Glm4Moe);
    let is_moe = hp.arch == ModelArchKind::Mixtral
        || (hp.arch == ModelArchKind::Glm4Moe && hp.expert_count > 1);

    for l in 0..hp.block_count {
        let is_dense = l < hp.leading_dense_blocks || !is_moe;
        let mut tensors = HashMap::new();
        tensors.insert("attn_norm".into(), format!("blk.{l}.attn_norm.weight"));
        tensors.insert("ffn_norm".into(), format!("blk.{l}.ffn_norm.weight"));
        tensors.insert("attn_q".into(), format!("blk.{l}.attn_q.weight"));
        tensors.insert("attn_k".into(), format!("blk.{l}.attn_k.weight"));
        tensors.insert("attn_v".into(), format!("blk.{l}.attn_v.weight"));
        tensors.insert("attn_output".into(), format!("blk.{l}.attn_output.weight"));
        if is_glm {
            tensors.insert(
                "post_attention_norm".into(),
                format!("blk.{l}.post_attention_norm.weight"),
            );
            tensors.insert("post_ffw_norm".into(), format!("blk.{l}.post_ffw_norm.weight"));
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
            is_mtp_layer: false,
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
