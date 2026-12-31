//! Unified model architecture blueprints and pure-FP32 canonical math primitives.
//!
//! Covers all Oflo v8.0 target families:
//! - [`qwen4exp`]: Qwen4 (`qwen4exp`: 30 Gated DeltaNet SSM + 10 Sparse/Full Attention + 256E MoE
//!   + Hyper-Connections `count=4` + Shard-1 16-head PLE + `blk.40` MTP)
//! - [`qwen3`]: Qwen3 / Qwen3-MoE / Qwen3.5 (GQA + QK-Norm + dense/MoE)
//! - [`llama`]: Llama 3 / Llama 4 MoE (GQA / iRoPE + dense/MoE)
//! - [`deepseek`]: DeepSeek-V3 / V4 / V4.1 (MLA + CSA2 top-2048 indexer + Engram + 256/384E MoE)
//! - [`glm_mixtral`]: GLM-4 / GLM-4.5-Air + Mixtral MoE

pub mod deepseek;
pub mod glm_mixtral;
pub mod llama;
pub mod qwen3;
pub mod qwen4exp;

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Supported v8.0 GGUF `general.architecture` families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelArchKind {
    Qwen4Exp,
    Qwen3,
    Qwen3Moe,
    Qwen35,
    Llama,
    Llama4,
    DeepSeek,
    Glm4,
    Glm4Moe,
    Mixtral,
}

impl ModelArchKind {
    pub fn from_gguf_arch(arch: &str) -> Result<Self, String> {
        match arch.to_ascii_lowercase().as_str() {
            "qwen4exp" | "qwen4" => Ok(Self::Qwen4Exp),
            "qwen3" | "muse-glimmer" | "muse_glimmer" | "museglimmer" | "gemma" | "gemma2"
            | "gemma3" => Ok(Self::Qwen3),
            "qwen3moe" => Ok(Self::Qwen3Moe),
            "qwen35" | "qwen3_5" | "qwen35moe" => Ok(Self::Qwen35),
            "llama" | "qwen2" | "qwen2moe" | "mistral" => Ok(Self::Llama),
            "llama4" => Ok(Self::Llama4),
            "deepseek2" | "deepseek3" | "deepseek4" | "deepseek" => Ok(Self::DeepSeek),
            "glm4" | "chatglm" => Ok(Self::Glm4),
            "glm4moe" | "glm4_moe" => Ok(Self::Glm4Moe),
            "mixtral" => Ok(Self::Mixtral),
            other => Err(format!("unsupported GGUF architecture '{other}'")),
        }
    }

    pub fn kv_prefix(self) -> &'static str {
        match self {
            Self::Qwen4Exp => "qwen4exp",
            Self::Qwen3 => "qwen3",
            Self::Qwen3Moe => "qwen3moe",
            Self::Qwen35 => "qwen35",
            Self::Llama => "llama",
            Self::Llama4 => "llama4",
            Self::DeepSeek => "deepseek2",
            Self::Glm4 => "glm4",
            Self::Glm4Moe => "glm4moe",
            Self::Mixtral => "llama",
        }
    }

    pub fn is_moe(self, expert_count: u32) -> bool {
        expert_count > 1
            || matches!(
                self,
                Self::Qwen4Exp
                    | Self::Qwen3Moe
                    | Self::Llama4
                    | Self::DeepSeek
                    | Self::Glm4Moe
                    | Self::Mixtral
            )
    }
}

/// Hyper-Connections stream geometry (e.g., Qwen4 `count = 4`, `low_rank = 256`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HyperConnSpec {
    pub count: u32,
    pub low_rank: u32,
}

/// Per-Layer Embedding (PLE) n-gram lookup geometry (Qwen4 Shard-1 `per_layer_token_embd.weight`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PleSpec {
    pub layers: Vec<u32>,
    pub ngram_size: u32,
    pub heads_per_ngram: u32,
    pub conv_kernel: u32,
    pub embd_dim: u32,
    pub eos_token_id: u32,
    pub image_token_id: u32,
    pub layer_multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
}

/// DeepSeek Engram conditional memory geometry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngramSpec {
    pub layers: Vec<u32>,
    pub ngram_size: u32,
    pub num_heads: u32,
    pub table_dim: u32,
    pub vocab_primes: Vec<u64>,
}

/// Architecture-agnostic model hyperparameters parsed from GGUF KV metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelHyperParams {
    pub arch: ModelArchKind,
    pub raw_arch_name: String,
    pub model_name: String,
    pub vocab_size: usize,
    pub block_count: usize,
    pub backbone_blocks: usize,
    pub nextn_predict_layers: usize,
    pub context_length: usize,
    pub embedding_length: usize,
    pub head_count: usize,
    pub head_count_kv: usize,
    pub key_length: usize,
    pub value_length: usize,
    pub feed_forward_length: usize,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub expert_ffn_length: usize,
    pub shared_ffn_length: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub rope_sections: [u32; 4],
    pub rms_eps: f32,
    // SSM / Gated DeltaNet
    pub ssm_conv_kernel: usize,
    pub ssm_state_size: usize,
    pub ssm_group_count: usize,
    pub ssm_time_step_rank: usize,
    pub ssm_inner_size: usize,
    pub recurrent_layers: Vec<bool>,
    pub full_attention_interval: usize,
    // Sparse Indexer / CSA2
    pub indexer_head_count: usize,
    pub indexer_key_length: usize,
    pub indexer_top_k: usize,
    pub compress_ratios: Vec<u32>,
    // MLA (DeepSeek)
    pub kv_lora_rank: usize,
    pub q_lora_rank: usize,
    pub leading_dense_blocks: usize,
    // Hyper-Connections / PLE / Engram
    pub hyper_connection: Option<HyperConnSpec>,
    pub ple: Option<PleSpec>,
    pub engram: Option<EngramSpec>,
}

impl ModelHyperParams {
    /// Residual stream width (`count * embedding_length` when Hyper-Connections are active).
    pub fn stream_width(&self) -> usize {
        match self.hyper_connection {
            Some(hc) => self.embedding_length * (hc.count as usize),
            None => self.embedding_length,
        }
    }

    pub fn is_recurrent_layer(&self, layer_idx: usize) -> bool {
        if let Some(&b) = self.recurrent_layers.get(layer_idx) {
            return b;
        }
        if self.arch == ModelArchKind::Qwen4Exp && self.full_attention_interval > 0 {
            layer_idx < self.backbone_blocks
                && !(layer_idx + 1).is_multiple_of(self.full_attention_interval)
        } else {
            false
        }
    }

    pub fn num_recurrent_layers(&self) -> usize {
        (0..self.backbone_blocks)
            .filter(|&l| self.is_recurrent_layer(l))
            .count()
    }

    pub fn num_attention_layers(&self) -> usize {
        self.backbone_blocks.saturating_sub(self.num_recurrent_layers())
    }
}

/// Attention or recurrent mixer type for a compiled layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayerMixerKind {
    GqaAttention {
        gated_q: bool,
        qk_norm: bool,
        sparse_indexer_topk: usize,
    },
    MlaAttention {
        kv_lora_rank: usize,
        q_lora_rank: usize,
        csa2_topk: usize,
    },
    GatedDeltaNetSsm {
        inner_size: usize,
        state_size: usize,
        group_count: usize,
        time_step_rank: usize,
        conv_kernel: usize,
    },
}

/// Feed-forward / MoE kind for a compiled layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayerFfnKind {
    DenseSwiGlu { ffn_dim: usize },
    RoutedMoe {
        n_experts: usize,
        top_k: usize,
        expert_dim: usize,
        shared_dim: usize,
        shared_sigmoid_gate: bool,
        norm_topk_prob: bool,
    },
}

/// Compiled execution descriptor for a single transformer block (`blk.{layer_idx}`).
#[derive(Debug, Clone)]
pub struct CompiledLayerSpec {
    pub layer_idx: usize,
    pub is_mtp_layer: bool,
    pub mixer: LayerMixerKind,
    pub ffn: LayerFfnKind,
    pub has_ple_inject: bool,
    pub has_engram_inject: bool,
    pub has_hyper_connections: bool,
    pub tensors: HashMap<String, String>,
}

/// Builds per-layer [`CompiledLayerSpec`] blueprints for any supported v8.0 model family.
pub fn build_layer_specs(hp: &ModelHyperParams) -> Vec<CompiledLayerSpec> {
    match hp.arch {
        ModelArchKind::Qwen4Exp => qwen4exp::build_layer_specs(hp),
        ModelArchKind::Qwen3 | ModelArchKind::Qwen3Moe | ModelArchKind::Qwen35 => {
            qwen3::build_layer_specs(hp)
        }
        ModelArchKind::Llama | ModelArchKind::Llama4 => llama::build_layer_specs(hp),
        ModelArchKind::DeepSeek => deepseek::build_layer_specs(hp),
        ModelArchKind::Glm4 | ModelArchKind::Glm4Moe | ModelArchKind::Mixtral => {
            glm_mixtral::build_layer_specs(hp)
        }
    }
}

// ============================================================================
// Canonical Pure-FP32 Math Primitives (Reference & CPU Fallback Parity)
// ============================================================================

/// Exact FP32 RMSNorm: `out[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]`.
pub fn rms_norm_f32(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    debug_assert_eq!(weight.len(), n);
    debug_assert_eq!(out.len(), n);
    let mut sum_sq = 0.0_f64;
    for &v in x {
        sum_sq += (v as f64) * (v as f64);
    }
    let inv_rms = (1.0_f64 / ((sum_sq / (n as f64)) + (eps as f64)).sqrt()) as f32;
    for i in 0..n {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

/// Exact FP32 SiLU activation `x / (1 + exp(-x))`.
#[inline]
pub fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Exact FP32 sigmoid `1 / (1 + exp(-x))`.
#[inline]
pub fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Exact FP32 softplus `ln(1 + exp(x))` with overflow protection.
#[inline]
pub fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Applies NeoX / Half-split Rotary Position Embedding (partial RoPE over `rope_dim <= head_dim`)
/// in-place to all heads of `vec` (`num_heads * head_dim`).
pub fn apply_rope_neox_f32(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    freq_base: f32,
) {
    let half = rope_dim / 2;
    if half == 0 {
        return;
    }
    let pos_f = pos as f64;
    let base = freq_base as f64;
    for h in 0..num_heads {
        let head = &mut vec[h * head_dim..(h + 1) * head_dim];
        for i in 0..half {
            let theta = pos_f / base.powf((2 * i) as f64 / (rope_dim as f64));
            let (sin_t, cos_t) = theta.sin_cos();
            let x0 = head[i] as f64;
            let x1 = head[i + half] as f64;
            head[i] = (x0 * cos_t - x1 * sin_t) as f32;
            head[i + half] = (x0 * sin_t + x1 * cos_t) as f32;
        }
    }
}

/// Exact FP32 softmax in-place over `logits`.
pub fn softmax_inplace_f32(logits: &mut [f32]) {
    if logits.is_empty() {
        return;
    }
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f64;
    for v in logits.iter_mut() {
        let e = ((*v - max_v) as f64).exp();
        *v = e as f32;
        sum += e;
    }
    if sum > 0.0 {
        let inv = 1.0_f64 / sum;
        for v in logits.iter_mut() {
            *v = ((*v as f64) * inv) as f32;
        }
    }
}

/// Selects deterministic Top-K `(expert_id, weight)` sorted in canonical ascending `expert_id`
/// order for reproducible hybrid GPU+CPU FP32 accumulation.
pub fn topk_router_canonical_f32(
    router_logits: &[f32],
    top_k: usize,
    norm_topk_prob: bool,
) -> Vec<(usize, f32)> {
    let mut probs = router_logits.to_vec();
    softmax_inplace_f32(&mut probs);

    let mut ranked: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
    ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    ranked.truncate(top_k);

    if norm_topk_prob {
        let sum: f64 = ranked.iter().map(|(_, w)| *w as f64).sum();
        if sum > 0.0 {
            let inv = 1.0_f64 / sum;
            for (_, w) in &mut ranked {
                *w = ((*w as f64) * inv) as f32;
            }
        }
    }

    // Canonical ascending expert_id order guarantees bit-consistent FP32 reduction across
    // 100%/60%/20% VRAM cache splits (Hybrid Split Determinism Invariant).
    ranked.sort_by_key(|&(id, _)| id);
    ranked
}
