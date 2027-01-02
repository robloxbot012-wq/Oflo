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
pub mod deepseek41;
pub mod glm_mixtral;
pub mod llama;
pub mod muse_glimmer;
pub mod qwen3;
pub mod qwen4exp;

pub use oflo_tensor::{RopePairing, RopeScalingKind};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Supported v8.2 GGUF `general.architecture` families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelArchKind {
    Qwen4Exp,
    Qwen3,
    Qwen3Moe,
    Qwen35,
    Qwen2,
    Llama,
    Llama4,
    DeepSeek,
    DeepSeek41,
    MuseGlimmer,
    Glm4,
    Glm4Moe,
    Mixtral,
    Gemma,
}

/// Minimal GGUF metadata hints used to classify unrecognized or hybrid Hugging Face / Ollama
/// architectures without rejecting valid GGUF models.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GgufArchHints {
    pub block_count: usize,
    pub embedding_length: usize,
    pub head_count: usize,
    pub expert_count: usize,
    pub kv_lora_rank: usize,
    pub has_recurrent_layers: bool,
    pub has_qk_norm_tensors: bool,
}

impl GgufArchHints {
    /// Returns `true` when the GGUF header provides standard transformer geometry keys
    /// (`{arch}.block_count`, `{arch}.embedding_length`, `{arch}.attention.head_count`).
    pub const fn has_standard_gguf_keys(self) -> bool {
        self.block_count > 0 && self.embedding_length > 0 && self.head_count > 0
    }
}

impl ModelArchKind {
    /// Classifies a GGUF `general.architecture` string across all known Hugging Face and Ollama
    /// model families (`qwen*`, `llama*`, `deepseek*`, `muse*`, `glm*`, `gemma*`, `mistral*`,
    /// `mixtral*`, `phi*`, `command*`, `granite*`, `internlm*`, `yi*`, `olmo*`, `falcon*`,
    /// `starcoder*`, `baichuan*`, `nemotron*`, `gpt_oss*`, `minimax*`, `kimi*`, and aliases).
    ///
    /// For arbitrary unrecognized architecture names carrying standard GGUF metadata keys, prefer
    /// [`Self::from_gguf_arch_with_hints`].
    pub fn from_gguf_arch(arch: &str) -> Result<Self, String> {
        let lower = arch.trim().to_ascii_lowercase();
        let s = lower.as_str();
        if s.is_empty() {
            return Err("unsupported GGUF architecture ''".to_string());
        }

        // DeepSeek family: deepseek4/deepseek41 (mHC + 512-dim K==V) vs deepseek/deepseek2/deepseek3 (MLA)
        if s.starts_with("deepseek41")
            || s.starts_with("deepseek4")
            || s.starts_with("deepseek_v4")
            || s.starts_with("deepseek-v4")
        {
            return Ok(Self::DeepSeek41);
        }
        if s.starts_with("deepseek") {
            return Ok(Self::DeepSeek);
        }

        // Qwen family: qwen4*, qwen35*/qwen3.5*/qwen3_5*/qwen3next*, qwen3*moe, qwen3*, qwen2*moe, qwen2*, qwen*
        if s.starts_with("qwen4") {
            return Ok(Self::Qwen4Exp);
        }
        if s.starts_with("qwen35")
            || s.starts_with("qwen3_5")
            || s.starts_with("qwen3.5")
            || s.starts_with("qwen3-5")
            || s.starts_with("qwen3next")
            || s.starts_with("qwen3_next")
            || s.starts_with("qwen3-next")
        {
            return Ok(Self::Qwen35);
        }
        if s.starts_with("qwen3") {
            return Ok(if s.contains("moe") {
                Self::Qwen3Moe
            } else {
                Self::Qwen3
            });
        }
        if s.starts_with("qwen2") {
            return Ok(if s.contains("moe") {
                Self::Qwen3Moe
            } else {
                Self::Qwen2
            });
        }
        if s.starts_with("qwen") {
            return Ok(if s.contains("moe") {
                Self::Qwen3Moe
            } else {
                Self::Qwen2
            });
        }

        // Llama family: llama4*, llama*
        if s.starts_with("llama4") || s.starts_with("llama-4") || s.starts_with("llama_4") {
            return Ok(Self::Llama4);
        }
        if s.starts_with("llama") {
            return Ok(if s.contains("moe") {
                Self::Mixtral
            } else {
                Self::Llama
            });
        }

        // Muse family: muse-glimmer, muse_glimmer, museglimmer, muse*
        if s.starts_with("muse") {
            return Ok(Self::MuseGlimmer);
        }

        // GLM / ChatGLM family: glm5, glm-5, glm_5, glm_dsa, glm4_moe_lite, glm4moe, glm45/4.5/4.6/4.7, glm4, chatglm*
        if s.starts_with("glm5")
            || s.starts_with("glm-5")
            || s.starts_with("glm_5")
            || s.starts_with("glm_dsa")
            || s.starts_with("glm-dsa")
            || s.starts_with("glm4_moe_lite")
            || s.starts_with("glm4-moe-lite")
        {
            return Ok(Self::Glm4Moe);
        }
        if s.starts_with("glm") || s.starts_with("chatglm") {
            return Ok(if s.contains("moe")
                || s.contains("45")
                || s.contains("4_5")
                || s.contains("4.5")
                || s.contains("4-5")
                || s.contains("46")
                || s.contains("4_6")
                || s.contains("4.6")
                || s.contains("4-6")
                || s.contains("47")
                || s.contains("4_7")
                || s.contains("4.7")
                || s.contains("4-7")
            {
                Self::Glm4Moe
            } else {
                Self::Glm4
            });
        }

        // Gemma family: gemma, gemma2, gemma3, gemma3n, gemma4, ...
        if s.starts_with("gemma") {
            return Ok(Self::Gemma);
        }

        // Mixtral / Mistral family (including mistral3, mistral4, mistral_large_3, magistral)
        if s.starts_with("mixtral") {
            return Ok(Self::Mixtral);
        }
        if s.starts_with("mistral")
            || s.starts_with("magistral")
            || s.starts_with("pixtral")
            || s.starts_with("ministral")
            || s.starts_with("codestral")
            || s.starts_with("devstral")
        {
            return Ok(if s.contains("moe") {
                Self::Mixtral
            } else {
                Self::Llama
            });
        }

        // Phi family: phi, phi2, phi3, phi4, phimoe, phixtral
        if s.starts_with("phi") {
            return Ok(if s.contains("moe") || s.contains("xtral") {
                Self::Mixtral
            } else {
                Self::Llama
            });
        }

        // Command-R / Cohere family
        if s.starts_with("command") || s.starts_with("cohere") {
            return Ok(if s.contains("moe") {
                Self::Mixtral
            } else {
                Self::Llama
            });
        }

        // Granite family
        if s.starts_with("granite") {
            return Ok(if s.contains("moe") {
                Self::Mixtral
            } else {
                Self::Llama
            });
        }

        // InternLM family
        if s.starts_with("internlm") {
            return Ok(if s.contains("moe") {
                Self::Mixtral
            } else {
                Self::Llama
            });
        }

        // Yi family (match `yi`, `yi-*`, `yi_*`, `yi1*`, `yi2*`, `yi34*` without false-matching words like `yield`)
        if s == "yi"
            || s.starts_with("yi-")
            || s.starts_with("yi_")
            || (s.starts_with("yi") && s.as_bytes().get(2).is_some_and(u8::is_ascii_digit))
        {
            return Ok(if s.contains("moe") {
                Self::Mixtral
            } else {
                Self::Llama
            });
        }

        // OLMo / OLMoE family
        if s.starts_with("olmo") {
            return Ok(if s.contains("moe") {
                Self::Mixtral
            } else {
                Self::Qwen3
            });
        }

        // Falcon, StarCoder, Baichuan, Nemotron
        if s.starts_with("falcon")
            || s.starts_with("starcoder")
            || s.starts_with("baichuan")
            || s.starts_with("nemotron")
        {
            return Ok(if s.contains("moe") {
                Self::Mixtral
            } else {
                Self::Llama
            });
        }

        // GPT-OSS (OpenAI MoE), MiniMax (M1/M2 MoE)
        if s.starts_with("gpt_oss")
            || s.starts_with("gpt-oss")
            || s.starts_with("gptoss")
            || s.starts_with("minimax")
        {
            return Ok(Self::Mixtral);
        }

        // Kimi family (Kimi-K2 uses DeepSeek-V3 MLA+MoE; Kimi-Linear uses linear/MoE)
        if s.starts_with("kimi") {
            return Ok(if s.contains("linear") {
                Self::Qwen3Moe
            } else {
                Self::DeepSeek
            });
        }

        // Additional common Hugging Face / Ollama GGUF families
        if s.starts_with("dbrx") || s.starts_with("arctic") || s.starts_with("grok") {
            return Ok(Self::Mixtral);
        }
        if s.starts_with("jamba")
            || s.starts_with("bamba")
            || s.starts_with("mamba")
            || s.starts_with("hunyuan")
            || s.starts_with("smollm")
            || s.starts_with("exaone")
            || s.starts_with("solar")
            || s.starts_with("ernie")
            || s.starts_with("arcee")
            || s.starts_with("seed_oss")
            || s.starts_with("seed-oss")
            || s.starts_with("lfm")
            || s.starts_with("orion")
            || s.starts_with("aya")
            || s.starts_with("mpt")
            || s.starts_with("bloom")
            || s.starts_with("gpt2")
            || s.starts_with("gptj")
            || s.starts_with("gptneox")
            || s.starts_with("opt")
        {
            return Ok(if s.contains("moe") {
                Self::Mixtral
            } else {
                Self::Llama
            });
        }

        Err(format!("unsupported GGUF architecture '{lower}'"))
    }

    /// Resolves `general.architecture` using known-family matching PLUS a generalized
    /// metadata-driven fallback so ANY unrecognized Hugging Face or Ollama GGUF carrying standard
    /// transformer keys (`{arch}.block_count`, `{arch}.embedding_length`,
    /// `{arch}.attention.head_count`) loads cleanly as:
    /// - [`Self::DeepSeek`] when `{arch}.attention.kv_lora_rank > 0` (MLA)
    /// - [`Self::Qwen3Moe`] / [`Self::Mixtral`] when `{arch}.expert_count > 0` (MoE)
    /// - [`Self::Llama`] otherwise (dense GQA/MHA)
    pub fn from_gguf_arch_with_hints(arch: &str, hints: GgufArchHints) -> Result<Self, String> {
        let lower = arch.trim().to_ascii_lowercase();
        match Self::from_gguf_arch(arch) {
            Ok(kind) => {
                // Refine known-family dense/MoE/MLA distinctions when explicit GGUF metadata says so
                // (never downgrading explicit `deepseek*`, `llama4`, `qwen4*`, or `qwen35`).
                let refined = match kind {
                    Self::DeepSeek => {
                        if lower.starts_with("kimi")
                            && hints.kv_lora_rank == 0
                            && hints.block_count > 0
                        {
                            if hints.expert_count > 1 {
                                Self::Mixtral
                            } else {
                                Self::Llama
                            }
                        } else {
                            Self::DeepSeek
                        }
                    }
                    Self::Qwen2 => {
                        if hints.kv_lora_rank > 0 {
                            Self::DeepSeek
                        } else if hints.expert_count > 1 {
                            Self::Qwen3Moe
                        } else {
                            Self::Qwen2
                        }
                    }
                    Self::Qwen3 => {
                        if hints.kv_lora_rank > 0 {
                            Self::DeepSeek
                        } else if hints.expert_count > 1 {
                            Self::Qwen3Moe
                        } else {
                            Self::Qwen3
                        }
                    }
                    Self::Glm4Moe => {
                        if hints.kv_lora_rank > 0 {
                            Self::DeepSeek
                        } else {
                            Self::Glm4Moe
                        }
                    }
                    Self::Glm4 => {
                        if hints.kv_lora_rank > 0 {
                            Self::DeepSeek
                        } else if hints.expert_count > 0 {
                            Self::Glm4Moe
                        } else {
                            Self::Glm4
                        }
                    }
                    Self::Llama => {
                        let is_mistral_family = lower.starts_with("mistral")
                            || lower.starts_with("magistral")
                            || lower.starts_with("pixtral")
                            || lower.starts_with("ministral")
                            || lower.starts_with("codestral")
                            || lower.starts_with("devstral");
                        if hints.kv_lora_rank > 0 {
                            Self::DeepSeek
                        } else if is_mistral_family && hints.expert_count > 0 {
                            Self::Mixtral
                        } else if hints.expert_count > 1 {
                            if hints.has_qk_norm_tensors {
                                Self::Qwen3Moe
                            } else {
                                Self::Mixtral
                            }
                        } else {
                            Self::Llama
                        }
                    }
                    Self::Mixtral => {
                        if hints.kv_lora_rank > 0 {
                            Self::DeepSeek
                        } else if hints.block_count > 0
                            && hints.expert_count <= 1
                            && !lower.starts_with("mixtral")
                        {
                            Self::Llama
                        } else {
                            Self::Mixtral
                        }
                    }
                    other => other,
                };
                Ok(refined)
            }
            Err(err) => {
                if hints.has_standard_gguf_keys() {
                    if hints.kv_lora_rank > 0 {
                        Ok(Self::DeepSeek)
                    } else if hints.expert_count > 0 {
                        if hints.has_qk_norm_tensors {
                            Ok(Self::Qwen3Moe)
                        } else {
                            Ok(Self::Mixtral)
                        }
                    } else {
                        Ok(Self::Llama)
                    }
                } else {
                    Err(err)
                }
            }
        }
    }

    pub fn kv_prefix(self) -> &'static str {
        match self {
            Self::Qwen4Exp => "qwen4exp",
            Self::Qwen3 => "qwen3",
            Self::Qwen3Moe => "qwen3moe",
            Self::Qwen35 => "qwen35",
            Self::Qwen2 => "qwen2",
            Self::Llama => "llama",
            Self::Llama4 => "llama4",
            Self::DeepSeek => "deepseek2",
            Self::DeepSeek41 => "deepseek41",
            Self::MuseGlimmer => "muse-glimmer",
            Self::Glm4 => "glm4",
            Self::Glm4Moe => "glm4moe",
            Self::Mixtral => "llama",
            Self::Gemma => "gemma",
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
                    | Self::DeepSeek41
                    | Self::Glm4Moe
                    | Self::Mixtral
            )
    }

    /// Canonical RoPE coordinate pairing matching `llama.cpp` `llama_model_rope_type`.
    pub const fn default_rope_pairing(self) -> RopePairing {
        match self {
            Self::Qwen4Exp | Self::Qwen35 => RopePairing::IMRoPe,
            Self::Qwen2 | Self::Qwen3 | Self::Qwen3Moe | Self::Glm4Moe | Self::Gemma => {
                RopePairing::NeoX
            }
            Self::DeepSeek
            | Self::DeepSeek41
            | Self::MuseGlimmer
            | Self::Llama
            | Self::Llama4
            | Self::Glm4
            | Self::Mixtral => RopePairing::Normal,
        }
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

/// Builds per-layer [`CompiledLayerSpec`] blueprints for any supported v8.2 model family.
pub fn build_layer_specs(hp: &ModelHyperParams) -> Vec<CompiledLayerSpec> {
    match hp.arch {
        ModelArchKind::Qwen4Exp => qwen4exp::build_layer_specs(hp),
        ModelArchKind::Qwen2
        | ModelArchKind::Qwen3
        | ModelArchKind::Qwen3Moe
        | ModelArchKind::Qwen35 => qwen3::build_layer_specs(hp),
        ModelArchKind::Llama | ModelArchKind::Llama4 | ModelArchKind::Gemma => {
            llama::build_layer_specs(hp)
        }
        ModelArchKind::DeepSeek => deepseek::build_layer_specs(hp),
        ModelArchKind::DeepSeek41 => deepseek41::build_layer_specs(hp),
        ModelArchKind::MuseGlimmer => muse_glimmer::build_layer_specs(hp),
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
    rms_norm_offset_f32(x, weight, eps, 0.0, out);
}

/// Exact FP32 RMSNorm with additive weight offset (`+1.0` for Gemma):
/// `out[i] = x[i] / sqrt(mean(x^2) + eps) * (weight[i] + weight_offset)`.
pub fn rms_norm_offset_f32(
    x: &[f32],
    weight: &[f32],
    eps: f32,
    weight_offset: f32,
    out: &mut [f32],
) {
    let n = x.len();
    debug_assert_eq!(weight.len(), n);
    debug_assert_eq!(out.len(), n);
    let mut sum_sq = 0.0_f64;
    for &v in x {
        sum_sq += (v as f64) * (v as f64);
    }
    let inv_rms = (1.0_f64 / ((sum_sq / (n as f64)) + (eps as f64)).sqrt()) as f32;
    if weight_offset == 0.0 {
        for i in 0..n {
            out[i] = x[i] * inv_rms * weight[i];
        }
    } else {
        for i in 0..n {
            out[i] = x[i] * inv_rms * (weight[i] + weight_offset);
        }
    }
}

/// Exact FP32 unweighted RMSNorm: `out[i] = x[i] / sqrt(mean(x^2) + eps)`
/// (Muse-Glimmer embedding norm, DeepSeek-V4.1 mHC & Engram, Llama-4 L2 QK-norm).
pub fn rms_norm_unweighted_f32(x: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    debug_assert_eq!(out.len(), n);
    let mut sum_sq = 0.0_f64;
    for &v in x {
        sum_sq += (v as f64) * (v as f64);
    }
    let inv_rms = (1.0_f64 / ((sum_sq / (n as f64)) + (eps as f64)).sqrt()) as f32;
    for i in 0..n {
        out[i] = x[i] * inv_rms;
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

/// Exact DeepSeek-V4 / V4.1 clamped SwiGLU (`ggml_swiglu_clamp`):
/// `min(gate, limit) * sigmoid(min(gate, limit)) * clamp(up, -limit, limit)` when `limit > 0`,
/// or standard `silu(gate) * up` when `limit <= 0`.
#[inline]
pub fn swiglu_clamp_f32(gate: f32, up: f32, clamp_limit: f32) -> f32 {
    if clamp_limit > 0.0 {
        let g = gate.min(clamp_limit);
        let u = up.clamp(-clamp_limit, clamp_limit);
        silu_f32(g) * u
    } else {
        silu_f32(gate) * up
    }
}

/// Applies `logits[i] = softcap * tanh((logits[i] * logit_scale) / softcap)` in-place
/// (or just `logits[i] *= logit_scale` when `softcap <= 0.0`).
#[inline]
pub fn logit_scale_softcap_f32(logits: &mut [f32], logit_scale: f32, softcap: f32) {
    let scale = if logit_scale != 0.0 { logit_scale } else { 1.0 };
    if softcap > 0.0 {
        let inv_cap = 1.0 / softcap;
        for v in logits.iter_mut() {
            *v = softcap * ((*v * scale) * inv_cap).tanh();
        }
    } else if (scale - 1.0).abs() > 0.0 {
        for v in logits.iter_mut() {
            *v *= scale;
        }
    }
}

// ============================================================================
// Orthogonal RoPE Specification & Canonical FP32 Implementation
// ============================================================================

/// Orthogonal RoPE frequency scaling specification matching `cuda/kernels/common/norms_rope_hc.cu`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum RopeScaling {
    None,
    Linear {
        factor: f32,
    },
    Llama3SmoothNtk {
        factor: f32,
        orig_ctx: usize,
        low_freq_factor: f32,
        high_freq_factor: f32,
    },
    Yarn {
        factor: f32,
        orig_ctx: usize,
        beta_fast: f32,
        beta_slow: f32,
        ext_factor: f32,
        attn_factor: f32,
    },
}

/// Complete orthogonal RoPE specification separating coordinate pairing (`Normal`/`NeoX`/`IMRoPe`/`None`),
/// frequency scaling (`None`/`Linear`/`Llama3SmoothNtk`/`Yarn`), slice offset (`rope_offset`),
/// direction (`is_inverse` for `ggml_rope_ext_back`), and Llama-4 NoPE query temperature tuning.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RopeSpec {
    pub pairing: RopePairing,
    pub scaling: RopeScaling,
    pub rope_dim: usize,
    pub rope_offset: usize,
    pub freq_base: f32,
    pub is_inverse: bool,
    pub nope_temp_scale: f32,
    pub nope_floor_scale: f32,
}

impl RopeSpec {
    pub const fn nope() -> Self {
        Self {
            pairing: RopePairing::None,
            scaling: RopeScaling::None,
            rope_dim: 0,
            rope_offset: 0,
            freq_base: 10_000.0,
            is_inverse: false,
            nope_temp_scale: 0.0,
            nope_floor_scale: 0.0,
        }
    }

    pub const fn normal(rope_dim: usize, freq_base: f32) -> Self {
        Self {
            pairing: RopePairing::Normal,
            scaling: RopeScaling::None,
            rope_dim,
            rope_offset: 0,
            freq_base,
            is_inverse: false,
            nope_temp_scale: 0.0,
            nope_floor_scale: 0.0,
        }
    }

    pub const fn neox(rope_dim: usize, freq_base: f32) -> Self {
        Self {
            pairing: RopePairing::NeoX,
            scaling: RopeScaling::None,
            rope_dim,
            rope_offset: 0,
            freq_base,
            is_inverse: false,
            nope_temp_scale: 0.0,
            nope_floor_scale: 0.0,
        }
    }

    pub const fn normal_offset(
        rope_dim: usize,
        rope_offset: usize,
        freq_base: f32,
        is_inverse: bool,
    ) -> Self {
        Self {
            pairing: RopePairing::Normal,
            scaling: RopeScaling::None,
            rope_dim,
            rope_offset,
            freq_base,
            is_inverse,
            nope_temp_scale: 0.0,
            nope_floor_scale: 0.0,
        }
    }

    /// Computes exact `(sin_t * mscale, cos_t * mscale)` matching `rope_v2_sincos_exact` in
    /// `norms_rope_hc.cu` and `llama.cpp` `ggml_rope_ext`.
    #[inline]
    pub fn pair_sincos(&self, pos: usize, pair_idx: usize) -> (f64, f64) {
        let base = if self.freq_base > 0.0 {
            self.freq_base as f64
        } else {
            10_000.0_f64
        };
        let rope_dim_f = self.rope_dim.max(2) as f64;
        let base_inv = if pair_idx == 0 {
            1.0_f64
        } else {
            base.powf(-((2 * pair_idx) as f64) / rope_dim_f)
        };

        let mut inv_freq = base_inv;
        let mut mscale = 1.0_f64;

        match self.scaling {
            RopeScaling::None => {}
            RopeScaling::Linear { factor } => {
                let sc = if factor > 0.0 { factor as f64 } else { 1.0 };
                inv_freq = base_inv / sc;
            }
            RopeScaling::Llama3SmoothNtk {
                factor,
                orig_ctx,
                low_freq_factor,
                high_freq_factor,
            } => {
                if factor > 1.0 && orig_ctx > 0 {
                    let old_ctx = orig_ctx as f64;
                    let low_f = low_freq_factor as f64;
                    let high_f = high_freq_factor as f64;
                    let scale = factor as f64;
                    let wavelen = (2.0_f64 * std::f64::consts::PI) / base_inv;
                    let low_wl = old_ctx / low_f;
                    let high_wl = old_ctx / high_f;
                    if wavelen > low_wl {
                        inv_freq = base_inv / scale;
                    } else if wavelen >= high_wl && high_f > low_f {
                        let smooth = (old_ctx / wavelen - low_f) / (high_f - low_f);
                        inv_freq = (1.0 - smooth) * (base_inv / scale) + smooth * base_inv;
                    }
                }
            }
            RopeScaling::Yarn {
                factor,
                orig_ctx,
                beta_fast,
                beta_slow,
                ext_factor,
                attn_factor,
            } => {
                let scale = if factor > 0.0 { factor as f64 } else { 1.0 };
                let freq_scale = 1.0 / scale;
                let theta_inter = base_inv * freq_scale;
                inv_freq = theta_inter;
                let base_af = if attn_factor > 0.0 {
                    attn_factor as f64
                } else {
                    1.0
                };
                mscale = base_af;
                if ext_factor != 0.0
                    && orig_ctx > 0
                    && beta_fast > 0.0
                    && beta_slow > 0.0
                    && base > 1.0
                {
                    let ln_base = base.ln();
                    let n_ctx_orig = orig_ctx as f64;
                    let two_pi = 2.0_f64 * std::f64::consts::PI;
                    let cd_fast =
                        rope_dim_f * (n_ctx_orig / ((beta_fast as f64) * two_pi)).ln() / (2.0 * ln_base);
                    let cd_slow =
                        rope_dim_f * (n_ctx_orig / ((beta_slow as f64) * two_pi)).ln() / (2.0 * ln_base);
                    let low = cd_fast.floor().max(0.0);
                    let high = cd_slow.ceil().min((self.rope_dim - 1) as f64);
                    let denom = if (high - low).abs() < 1e-12 {
                        0.001
                    } else {
                        high - low
                    };
                    let y = ((pair_idx as f64) - low) / denom;
                    let ramp = 1.0 - y.clamp(0.0, 1.0);
                    let rmix = ramp * (ext_factor as f64);
                    inv_freq = theta_inter * (1.0 - rmix) + base_inv * rmix;
                    if scale > 1.0 {
                        mscale = base_af * (1.0 + 0.1 * scale.ln());
                    }
                }
            }
        }

        let mut angle = (pos as f64) * inv_freq;
        if self.is_inverse {
            angle = -angle;
        }
        let (s, c) = angle.sin_cos();
        (s * mscale, c * mscale)
    }

    /// Converts this [`RopeSpec`] to the exact CUDA ABI [`oflo_cuda::OfloRopeV2Params`].
    pub fn to_cuda_params(&self) -> oflo_cuda::OfloRopeV2Params {
        let mut p = oflo_cuda::OfloRopeV2Params {
            rope_dim: self.rope_dim as u32,
            rope_offset: self.rope_offset as u32,
            pairing: match self.pairing {
                RopePairing::None => 0,
                RopePairing::Normal => 1,
                RopePairing::NeoX | RopePairing::IMRoPe => 2,
            },
            is_inverse: u32::from(self.is_inverse),
            scaling_kind: 0,
            orig_ctx: 0,
            freq_base: self.freq_base,
            factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            nope_temp_scale: self.nope_temp_scale,
            nope_floor_scale: self.nope_floor_scale,
        };
        match self.scaling {
            RopeScaling::None => {}
            RopeScaling::Linear { factor } => {
                p.scaling_kind = 1;
                p.factor = factor;
            }
            RopeScaling::Llama3SmoothNtk {
                factor,
                orig_ctx,
                low_freq_factor,
                high_freq_factor,
            } => {
                p.scaling_kind = 2;
                p.factor = factor;
                p.orig_ctx = orig_ctx as u32;
                p.low_freq_factor = low_freq_factor;
                p.high_freq_factor = high_freq_factor;
            }
            RopeScaling::Yarn {
                factor,
                orig_ctx,
                beta_fast,
                beta_slow,
                ext_factor,
                attn_factor,
            } => {
                p.scaling_kind = 3;
                p.factor = factor;
                p.orig_ctx = orig_ctx as u32;
                p.beta_fast = beta_fast;
                p.beta_slow = beta_slow;
                p.ext_factor = ext_factor;
                p.attn_factor = attn_factor;
            }
        }
        p
    }
}

/// Canonical orthogonal RoPE application in-place across all `num_heads` of `vec` (`num_heads * head_dim`).
///
/// Supports `RopePairing::{None, Normal, NeoX, IMRoPe}`, `rope_offset`, `is_inverse`,
/// `RopeScaling::{None, Linear, Llama3SmoothNtk, Yarn}`, and Llama-4 NoPE query temperature scaling.
pub fn apply_rope_f32(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    pos: usize,
    spec: &RopeSpec,
) {
    if spec.pairing == RopePairing::None {
        if spec.nope_temp_scale > 0.0 && spec.nope_floor_scale > 0.0 {
            let bucket = ((pos as f64) / (spec.nope_floor_scale as f64)).floor();
            let scale = ((bucket + 1.0_f64).ln() * (spec.nope_temp_scale as f64) + 1.0_f64) as f32;
            for v in vec.iter_mut().take(num_heads * head_dim) {
                *v *= scale;
            }
        }
        return;
    }

    let half = spec.rope_dim / 2;
    if half == 0 || spec.rope_offset + spec.rope_dim > head_dim {
        return;
    }

    // Hoist trig / YaRN frequency evaluation out of `for h in 0..num_heads` (64x fewer trig
    // calls on 64-head architectures like DeepSeek-V4.1 while preserving bit-exact f64 angles).
    let mut sincos_stack = [(0.0_f64, 0.0_f64); 128];
    let sincos_heap: Vec<(f64, f64)>;
    let sincos: &[(f64, f64)] = if half <= sincos_stack.len() {
        for (i, slot) in sincos_stack[..half].iter_mut().enumerate() {
            *slot = spec.pair_sincos(pos, i);
        }
        &sincos_stack[..half]
    } else {
        sincos_heap = (0..half).map(|i| spec.pair_sincos(pos, i)).collect();
        &sincos_heap
    };

    for h in 0..num_heads {
        let head = &mut vec[h * head_dim..(h + 1) * head_dim];
        match spec.pairing {
            RopePairing::Normal => {
                for (i, &(sin_t, cos_t)) in sincos.iter().enumerate() {
                    let i0 = spec.rope_offset + 2 * i;
                    let i1 = i0 + 1;
                    let x0 = head[i0] as f64;
                    let x1 = head[i1] as f64;
                    head[i0] = (x0 * cos_t - x1 * sin_t) as f32;
                    head[i1] = (x0 * sin_t + x1 * cos_t) as f32;
                }
            }
            RopePairing::NeoX | RopePairing::IMRoPe => {
                for (i, &(sin_t, cos_t)) in sincos.iter().enumerate() {
                    let i0 = spec.rope_offset + i;
                    let i1 = i0 + half;
                    let x0 = head[i0] as f64;
                    let x1 = head[i1] as f64;
                    head[i0] = (x0 * cos_t - x1 * sin_t) as f32;
                    head[i1] = (x0 * sin_t + x1 * cos_t) as f32;
                }
            }
            RopePairing::None => unreachable!(),
        }
    }
}

/// Applies NeoX / Half-split Rotary Position Embedding (partial RoPE over `rope_dim <= head_dim`)
/// in-place to all heads of `vec` (`num_heads * head_dim`). Kept for backward compatibility;
/// delegates to [`apply_rope_f32`].
pub fn apply_rope_neox_f32(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    freq_base: f32,
) {
    let spec = RopeSpec::neox(rope_dim, freq_base);
    apply_rope_f32(vec, num_heads, head_dim, pos, &spec);
}

// ============================================================================
// Canonical Multi-Architecture MoE Router
// ============================================================================

/// MoE expert gating function matching `llama.cpp` `llama_expert_gating_func_type`
/// and `oflo_moe_router_mailbox_v2_f32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum MoeGatingFunc {
    Softmax = 1,
    Sigmoid = 2,
    SqrtSoftplus = 4,
    /// Llama 4: Top-K directly on raw logits, `weight = sigmoid(logit)` applied to expert input `x * w`.
    Llama4InputScale = 5,
}

impl MoeGatingFunc {
    pub const fn from_gguf_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::Softmax),
            2 => Some(Self::Sigmoid),
            4 => Some(Self::SqrtSoftplus),
            _ => None,
        }
    }
}

/// Complete MoE routing configuration for canonical CPU & GPU execution.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MoeRouterConfig {
    pub gating_func: MoeGatingFunc,
    pub top_k: usize,
    pub n_groups: usize,
    pub topk_groups: usize,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
}

impl Default for MoeRouterConfig {
    fn default() -> Self {
        Self {
            gating_func: MoeGatingFunc::Softmax,
            top_k: 8,
            n_groups: 1,
            topk_groups: 1,
            norm_topk_prob: true,
            routed_scaling_factor: 1.0,
        }
    }
}

/// Reusable scratch buffers for zero-alloc [`route_moe_canonical_with_scratch_f32`].
#[derive(Debug, Default, Clone)]
pub struct MoeRouterScratch {
    pub raw_weights: Vec<f32>,
    pub biased_scores: Vec<f32>,
    pub group_scores: Vec<(f32, usize)>,
    pub group_allowed: Vec<u8>,
    pub ranked: Vec<(f32, usize)>,
}

impl MoeRouterScratch {
    pub fn with_capacity(n_experts: usize, n_groups: usize) -> Self {
        Self {
            raw_weights: vec![0.0; n_experts],
            biased_scores: vec![0.0; n_experts],
            group_scores: Vec::with_capacity(n_groups.max(1)),
            group_allowed: vec![0u8; n_groups.max(1)],
            ranked: Vec::with_capacity(n_experts),
        }
    }
}

/// Zero-alloc canonical MoE router supporting `Softmax`, `Sigmoid`, `SqrtSoftplus`, and
/// `Llama4InputScale`, optional `router_bias` (`exp_probs_b`, selection-only), group-limited
/// top-2 routing (`n_groups`, `topk_groups`), unbiased top-K renormalization, and
/// `routed_scaling_factor`.
///
/// Emits `(expert_id, weight)` sorted in strictly ascending `expert_id` order for bit-consistent
/// hybrid GPU+CPU FP32 accumulation.
pub fn route_moe_canonical_with_scratch_f32(
    router_logits: &[f32],
    router_bias: Option<&[f32]>,
    cfg: &MoeRouterConfig,
    scratch: &mut MoeRouterScratch,
    out: &mut Vec<(usize, f32)>,
) {
    let n = router_logits.len();
    out.clear();
    if n == 0 || cfg.top_k == 0 {
        return;
    }
    let k = cfg.top_k.min(n);

    if scratch.raw_weights.len() < n {
        scratch.raw_weights.resize(n, 0.0);
    }
    if scratch.biased_scores.len() < n {
        scratch.biased_scores.resize(n, 0.0);
    }

    match cfg.gating_func {
        MoeGatingFunc::Softmax => {
            scratch.raw_weights[..n].copy_from_slice(router_logits);
            softmax_inplace_f32(&mut scratch.raw_weights[..n]);
            for i in 0..n {
                let b = router_bias.map_or(0.0, |bs| bs[i]);
                scratch.biased_scores[i] = scratch.raw_weights[i] + b;
            }
        }
        MoeGatingFunc::Sigmoid => {
            for i in 0..n {
                let w = sigmoid_f32(router_logits[i]);
                let b = router_bias.map_or(0.0, |bs| bs[i]);
                scratch.raw_weights[i] = w;
                scratch.biased_scores[i] = w + b;
            }
        }
        MoeGatingFunc::SqrtSoftplus => {
            for i in 0..n {
                let w = softplus_f32(router_logits[i]).sqrt();
                let b = router_bias.map_or(0.0, |bs| bs[i]);
                scratch.raw_weights[i] = w;
                scratch.biased_scores[i] = w + b;
            }
        }
        MoeGatingFunc::Llama4InputScale => {
            for (i, &rl) in router_logits.iter().enumerate().take(n) {
                scratch.raw_weights[i] = sigmoid_f32(rl);
                scratch.biased_scores[i] = rl;
            }
        }
    }

    // Optional group-limited routing (sum of top-2 biased scores per group)
    let use_groups = cfg.n_groups > 1
        && cfg.topk_groups > 0
        && cfg.topk_groups < cfg.n_groups
        && n.is_multiple_of(cfg.n_groups);

    if use_groups {
        let gsize = n / cfg.n_groups;
        scratch.group_scores.clear();
        if scratch.group_allowed.len() < cfg.n_groups {
            scratch.group_allowed.resize(cfg.n_groups, 0);
        }
        scratch.group_allowed[..cfg.n_groups].fill(0);
        for g in 0..cfg.n_groups {
            let mut m1 = f32::NEG_INFINITY;
            let mut m2 = f32::NEG_INFINITY;
            for j in 0..gsize {
                let s = scratch.biased_scores[g * gsize + j];
                if s > m1 {
                    m2 = m1;
                    m1 = s;
                } else if s > m2 {
                    m2 = s;
                }
            }
            let gs = if gsize >= 2 { m1 + m2 } else { m1 };
            scratch.group_scores.push((gs, g));
        }
        scratch.group_scores.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });
        for &(_, g) in scratch.group_scores.iter().take(cfg.topk_groups) {
            scratch.group_allowed[g] = 1;
        }
    }

    scratch.ranked.clear();
    let gsize = if use_groups { n / cfg.n_groups } else { n };
    for i in 0..n {
        if use_groups && scratch.group_allowed[i / gsize] == 0 {
            continue;
        }
        scratch.ranked.push((scratch.biased_scores[i], i));
    }

    scratch.ranked.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    scratch.ranked.truncate(k);

    let mut sum = 0.0_f64;
    for &(_, eid) in &scratch.ranked {
        let w = scratch.raw_weights[eid];
        sum += w as f64;
        out.push((eid, w));
    }

    let scale = if cfg.routed_scaling_factor != 0.0 {
        cfg.routed_scaling_factor as f64
    } else {
        1.0_f64
    };
    if cfg.norm_topk_prob && cfg.gating_func != MoeGatingFunc::Llama4InputScale {
        let denom = sum + 1e-20_f64;
        let mult = scale / denom;
        for (_, w) in out.iter_mut() {
            *w = ((*w as f64) * mult) as f32;
        }
    } else if (scale - 1.0).abs() > 0.0 {
        for (_, w) in out.iter_mut() {
            *w = ((*w as f64) * scale) as f32;
        }
    }

    out.sort_by_key(|&(eid, _)| eid);
}

/// Convenience wrapper around [`route_moe_canonical_with_scratch_f32`] when scratch is not supplied.
pub fn route_moe_canonical_f32(
    router_logits: &[f32],
    router_bias: Option<&[f32]>,
    cfg: &MoeRouterConfig,
    out: &mut Vec<(usize, f32)>,
) {
    let mut scratch = MoeRouterScratch::with_capacity(router_logits.len(), cfg.n_groups);
    route_moe_canonical_with_scratch_f32(router_logits, router_bias, cfg, &mut scratch, out);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_deepseek41_and_all_common_hf_ollama_families() {
        // DeepSeek V2/V3 vs DeepSeek V4/V4.1
        for ds in ["deepseek", "deepseek2", "deepseek3", "deepseek_v32"] {
            assert_eq!(
                ModelArchKind::from_gguf_arch(ds).unwrap(),
                ModelArchKind::DeepSeek,
                "expected DeepSeek for '{ds}'"
            );
        }
        for ds4 in ["deepseek4", "deepseek41", "DeepSeek41", "deepseek_v4", "deepseek-v4.1"] {
            assert_eq!(
                ModelArchKind::from_gguf_arch(ds4).unwrap(),
                ModelArchKind::DeepSeek41,
                "expected DeepSeek41 for '{ds4}'"
            );
        }

        // All common HF / Ollama families
        assert_eq!(ModelArchKind::from_gguf_arch("qwen4exp").unwrap(), ModelArchKind::Qwen4Exp);
        assert_eq!(ModelArchKind::from_gguf_arch("qwen35moe").unwrap(), ModelArchKind::Qwen35);
        assert_eq!(ModelArchKind::from_gguf_arch("qwen3_5").unwrap(), ModelArchKind::Qwen35);
        assert_eq!(ModelArchKind::from_gguf_arch("qwen3moe").unwrap(), ModelArchKind::Qwen3Moe);
        assert_eq!(ModelArchKind::from_gguf_arch("qwen2moe").unwrap(), ModelArchKind::Qwen3Moe);
        assert_eq!(ModelArchKind::from_gguf_arch("qwen3").unwrap(), ModelArchKind::Qwen3);
        assert_eq!(ModelArchKind::from_gguf_arch("qwen2").unwrap(), ModelArchKind::Qwen2);
        assert_eq!(ModelArchKind::from_gguf_arch("llama").unwrap(), ModelArchKind::Llama);
        assert_eq!(ModelArchKind::from_gguf_arch("llama4").unwrap(), ModelArchKind::Llama4);
        assert_eq!(ModelArchKind::from_gguf_arch("muse-glimmer").unwrap(), ModelArchKind::MuseGlimmer);
        assert_eq!(ModelArchKind::from_gguf_arch("glm4").unwrap(), ModelArchKind::Glm4);
        assert_eq!(ModelArchKind::from_gguf_arch("glm4moe").unwrap(), ModelArchKind::Glm4Moe);
        assert_eq!(ModelArchKind::from_gguf_arch("glm45").unwrap(), ModelArchKind::Glm4Moe);
        assert_eq!(ModelArchKind::from_gguf_arch("gemma3").unwrap(), ModelArchKind::Gemma);
        assert_eq!(ModelArchKind::from_gguf_arch("gemma4").unwrap(), ModelArchKind::Gemma);
        assert_eq!(ModelArchKind::from_gguf_arch("mistral3").unwrap(), ModelArchKind::Llama);
        assert_eq!(ModelArchKind::from_gguf_arch("mixtral").unwrap(), ModelArchKind::Mixtral);
        assert_eq!(ModelArchKind::from_gguf_arch("phi4").unwrap(), ModelArchKind::Llama);
        assert_eq!(ModelArchKind::from_gguf_arch("phimoe").unwrap(), ModelArchKind::Mixtral);
        assert_eq!(ModelArchKind::from_gguf_arch("command-r").unwrap(), ModelArchKind::Llama);
        assert_eq!(ModelArchKind::from_gguf_arch("granite").unwrap(), ModelArchKind::Llama);
        assert_eq!(ModelArchKind::from_gguf_arch("granitemoe").unwrap(), ModelArchKind::Mixtral);
        assert_eq!(ModelArchKind::from_gguf_arch("internlm2").unwrap(), ModelArchKind::Llama);
        assert_eq!(ModelArchKind::from_gguf_arch("yi").unwrap(), ModelArchKind::Llama);
        assert_eq!(ModelArchKind::from_gguf_arch("yi-1.5").unwrap(), ModelArchKind::Llama);
        assert_eq!(ModelArchKind::from_gguf_arch("olmo2").unwrap(), ModelArchKind::Qwen3);
        assert_eq!(ModelArchKind::from_gguf_arch("olmoe").unwrap(), ModelArchKind::Mixtral);
        assert_eq!(ModelArchKind::from_gguf_arch("falcon3").unwrap(), ModelArchKind::Llama);
        assert_eq!(ModelArchKind::from_gguf_arch("starcoder2").unwrap(), ModelArchKind::Llama);
        assert_eq!(ModelArchKind::from_gguf_arch("baichuan2").unwrap(), ModelArchKind::Llama);
        assert_eq!(ModelArchKind::from_gguf_arch("nemotron").unwrap(), ModelArchKind::Llama);
        assert_eq!(
            ModelArchKind::from_gguf_arch("nemotron_h_moe").unwrap(),
            ModelArchKind::Mixtral
        );
        assert_eq!(ModelArchKind::from_gguf_arch("gpt_oss").unwrap(), ModelArchKind::Mixtral);
        assert_eq!(ModelArchKind::from_gguf_arch("gpt-oss").unwrap(), ModelArchKind::Mixtral);
        assert_eq!(ModelArchKind::from_gguf_arch("minimax-m2").unwrap(), ModelArchKind::Mixtral);
        assert_eq!(ModelArchKind::from_gguf_arch("kimi-k2").unwrap(), ModelArchKind::DeepSeek);
        assert_eq!(ModelArchKind::from_gguf_arch("kimi-linear").unwrap(), ModelArchKind::Qwen3Moe);

        // Unrecognized name without hints still fails cleanly
        assert!(ModelArchKind::from_gguf_arch("totally_unknown_arch_xyz").is_err());
        assert!(ModelArchKind::from_gguf_arch("yield_not_yi").is_err());
    }

    #[test]
    fn generalized_fallback_classifies_unknown_dense_moe_and_mla_architectures() {
        // Dense unknown architecture
        let dense_hints = GgufArchHints {
            block_count: 24,
            embedding_length: 2048,
            head_count: 16,
            ..GgufArchHints::default()
        };
        assert_eq!(
            ModelArchKind::from_gguf_arch_with_hints("novel_dense_2027", dense_hints).unwrap(),
            ModelArchKind::Llama
        );

        // MoE unknown architecture (without QK-norm -> Mixtral; with QK-norm -> Qwen3Moe)
        let moe_hints = GgufArchHints {
            block_count: 32,
            embedding_length: 4096,
            head_count: 32,
            expert_count: 64,
            ..GgufArchHints::default()
        };
        assert_eq!(
            ModelArchKind::from_gguf_arch_with_hints("novel_moe_2027", moe_hints).unwrap(),
            ModelArchKind::Mixtral
        );
        let moe_qknorm_hints = GgufArchHints {
            has_qk_norm_tensors: true,
            ..moe_hints
        };
        assert_eq!(
            ModelArchKind::from_gguf_arch_with_hints("novel_moe_qk_2027", moe_qknorm_hints)
                .unwrap(),
            ModelArchKind::Qwen3Moe
        );

        // MLA unknown architecture -> DeepSeek
        let mla_hints = GgufArchHints {
            block_count: 40,
            embedding_length: 5120,
            head_count: 64,
            expert_count: 128,
            kv_lora_rank: 512,
            ..GgufArchHints::default()
        };
        assert_eq!(
            ModelArchKind::from_gguf_arch_with_hints("novel_mla_2027", mla_hints).unwrap(),
            ModelArchKind::DeepSeek
        );

        // Unknown architecture missing standard GGUF keys -> rejected cleanly
        let bad_hints = GgufArchHints {
            block_count: 4,
            embedding_length: 0,
            head_count: 0,
            ..GgufArchHints::default()
        };
        assert!(ModelArchKind::from_gguf_arch_with_hints("incomplete_unknown", bad_hints).is_err());
    }

    #[test]
    fn classifies_glm5_and_newest_mistral_with_mla_moe_dense_hints() {
        let base_hints = GgufArchHints {
            block_count: 40,
            embedding_length: 4096,
            head_count: 32,
            ..GgufArchHints::default()
        };
        let mla_hints = GgufArchHints {
            kv_lora_rank: 512,
            expert_count: 256,
            ..base_hints
        };
        let moe_hints = GgufArchHints {
            expert_count: 128,
            ..base_hints
        };

        // Newest GLM-5 family: MLA -> DeepSeek, MoE or default -> Glm4Moe
        for arch in ["glm5", "glm-5", "glm_5", "glm_dsa", "glm4_moe_lite"] {
            assert_eq!(
                ModelArchKind::from_gguf_arch(arch).unwrap(),
                ModelArchKind::Glm4Moe,
                "default classification failed for '{arch}'"
            );
            assert_eq!(
                ModelArchKind::from_gguf_arch_with_hints(arch, mla_hints).unwrap(),
                ModelArchKind::DeepSeek,
                "MLA classification failed for '{arch}'"
            );
            assert_eq!(
                ModelArchKind::from_gguf_arch_with_hints(arch, moe_hints).unwrap(),
                ModelArchKind::Glm4Moe,
                "MoE classification failed for '{arch}'"
            );
            assert_eq!(
                ModelArchKind::from_gguf_arch_with_hints(arch, base_hints).unwrap(),
                ModelArchKind::Glm4Moe,
                "default-with-hints classification failed for '{arch}'"
            );
        }

        // Newest Mistral family: MLA -> DeepSeek, MoE -> Mixtral, dense -> Llama
        for arch in ["mistral3", "mistral4", "mistral_large_3", "magistral"] {
            assert_eq!(
                ModelArchKind::from_gguf_arch(arch).unwrap(),
                ModelArchKind::Llama,
                "default classification failed for '{arch}'"
            );
            assert_eq!(
                ModelArchKind::from_gguf_arch_with_hints(arch, mla_hints).unwrap(),
                ModelArchKind::DeepSeek,
                "MLA classification failed for '{arch}'"
            );
            assert_eq!(
                ModelArchKind::from_gguf_arch_with_hints(arch, moe_hints).unwrap(),
                ModelArchKind::Mixtral,
                "MoE classification failed for '{arch}'"
            );
            assert_eq!(
                ModelArchKind::from_gguf_arch_with_hints(arch, base_hints).unwrap(),
                ModelArchKind::Llama,
                "dense classification failed for '{arch}'"
            );
        }
    }
}
