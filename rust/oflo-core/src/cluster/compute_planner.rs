use crate::cluster::models::{
    ClusterConfig, ClusterMachineRole, ClusterNodeCapability, ClusterPeerOverride,
    ClusterTrainParticipant, ClusterTrainSyncStrategy, ClusterTrainingPlan, DraftHelperAssignment,
    DraftModelDescriptor, InferencePoolMode, InferenceRole, LinkClass, MoEModelProfile,
    NodeActivitySummary, NodeHardwareProfile, ParallelismMode, PipelineInferenceStage,
    PipelineStagePlan, RoundTrainingRecipe, RouterBackendEntry, RouterBackendsPushPayload,
    SyncCoupling, TrainMethod, TrainingTier, WireLinkClass, WorkUnitSpec, WorkerPhase,
    DEFAULT_HELPER_DRAFT_PORT, DEFAULT_MAX_ASYNC_STALENESS, DEFAULT_RPC_BACKEND_PORT,
    DEFAULT_RPC_GUARD_PORT, DEFAULT_SLOT_GUARD_PORT, DEFAULT_VERIFYD_PORT,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use uuid::Uuid;

/// Default EMA smoothing factor for Round-1+ measured `samples/s` / `steps/s` shard re-weighting.
pub const DEFAULT_THROUGHPUT_EMA_ALPHA: f64 = 0.35;

/// Strict clamp bounds for measured `samples/sec` EMA (eliminates the old `0.01` floor bug).
pub const MIN_EMA_SAMPLES_PER_SEC: f64 = 1e-5;
pub const MAX_EMA_SAMPLES_PER_SEC: f64 = 1e6;

/// Cold-join cohort share cap (preventing uncalibrated fast priors from starving measured peers).
pub const COLD_JOIN_MAX_SHARE: f64 = 0.35;

/// Slow Tier-2 auto-demotion ratio threshold relative to fastest active trainer over 2 rounds.
pub const SLOW_TIER2_DEMOTION_RATIO: f64 = 0.12;

/// Key for model- and tier-scoped throughput EMAs so measurements never leak across models/tiers.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ThroughputMetricKey {
    pub node_id: String,
    pub model_digest: String,
    pub tier: String,
}

impl ThroughputMetricKey {
    pub fn new(node_id: &str, model_digest: &str, tier: TrainingTier) -> Self {
        let tier_str = match tier {
            TrainingTier::FullGpu => "full_gpu",
            TrainingTier::CpuOffload => "cpu_offload",
            TrainingTier::EvalOffload => "eval_offload",
            TrainingTier::SoloExcluded => "solo_excluded",
        };
        Self {
            node_id: node_id.trim().to_string(),
            model_digest: model_digest.trim().to_string(),
            tier: tier_str.to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodeThroughputEma {
    pub ema_samples_per_sec: f64,
    #[serde(default)]
    pub ema_steps_per_sec: f64,
    #[serde(default)]
    pub ema_tokens_per_sec: f64,
    #[serde(default)]
    pub sample_count: u64,
    #[serde(default)]
    pub last_round: u32,
}

/// Model-scoped demotion ladder for automatic OOM & slow-node step-down.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DemotionStage {
    #[default]
    Normal,
    ReducedSeqLen,
    AggressiveOffload,
    EvalOffload,
}

impl DemotionStage {
    pub fn next_stage(self) -> Self {
        match self {
            DemotionStage::Normal => DemotionStage::ReducedSeqLen,
            DemotionStage::ReducedSeqLen => DemotionStage::AggressiveOffload,
            DemotionStage::AggressiveOffload | DemotionStage::EvalOffload => {
                DemotionStage::EvalOffload
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodeDemotionRecord {
    pub node_id: String,
    pub model_digest: String,
    pub stage: DemotionStage,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_seq_len_cap: Option<u32>,
    #[serde(default)]
    pub consecutive_slow_rounds: u32,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub last_round: u32,
}

/// Default pipeline rendezvous port (TCP).
pub const DEFAULT_PIPELINE_MASTER_PORT: u16 = 29_500;

/// Default unified LoRA target modules shared across every training participant in a round.
pub fn default_lora_target_modules() -> Vec<String> {
    vec![
        "q_proj".to_string(),
        "k_proj".to_string(),
        "v_proj".to_string(),
        "o_proj".to_string(),
        "gate_proj".to_string(),
        "up_proj".to_string(),
        "down_proj".to_string(),
    ]
}

/// Hardware-agnostic model architecture descriptor used for calibrated VRAM/RAM planning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelArchitectureSpec {
    pub model_tag: String,
    #[serde(default)]
    pub model_digest: String,
    pub param_count_b: f64,
    #[serde(default)]
    pub active_param_count_b: f64,
    pub num_layers: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    #[serde(default = "default_one")]
    pub num_experts: u32,
    #[serde(default = "default_one")]
    pub active_experts: u32,
    pub vocab_size: u32,
    #[serde(default = "default_quant_bits")]
    pub quant_bits: f64,
    #[serde(default)]
    pub gguf_size_mb: u64,
}

fn default_one() -> u32 {
    1
}

fn default_quant_bits() -> f64 {
    4.0
}

impl ModelArchitectureSpec {
    pub fn from_moe_profile(profile: &MoEModelProfile) -> Self {
        let param_count_b = if profile.total_params_b > 0.0 {
            profile.total_params_b
        } else {
            (profile.total_model_bytes as f64 / (1024.0 * 1024.0 * 1024.0) * 2.0).max(0.5)
        };
        let active_param_count_b = if profile.active_params_b > 0.0 {
            profile.active_params_b
        } else if profile.expert_count > 1 {
            let ratio =
                (profile.expert_used_count.max(1) as f64 / profile.expert_count as f64).clamp(0.05, 1.0);
            (param_count_b * ratio).max(0.5)
        } else {
            param_count_b
        };
        let gguf_size_mb = (profile.total_model_bytes / (1024 * 1024)).max(256);
        let hidden_size = if profile.embedding_length > 0 {
            profile.embedding_length
        } else if param_count_b >= 60.0 {
            8192
        } else if param_count_b >= 25.0 {
            4096
        } else if param_count_b >= 12.0 {
            5120
        } else if param_count_b >= 6.0 {
            3584
        } else {
            1536
        };
        let intermediate_size = if profile.expert_count > 1 {
            (hidden_size / 2).max(1024)
        } else {
            hidden_size * 3
        };
        Self {
            model_tag: profile.model_id.clone(),
            model_digest: String::new(),
            param_count_b,
            active_param_count_b,
            num_layers: profile.total_layers.max(1),
            hidden_size,
            intermediate_size,
            num_experts: profile.expert_count.max(1),
            active_experts: profile.expert_used_count.max(1),
            vocab_size: 151_936,
            quant_bits: 4.0,
            gguf_size_mb,
        }
    }

    pub fn effective_active_params_b(&self) -> f64 {
        if self.active_param_count_b > 0.0 {
            self.active_param_count_b
        } else {
            self.param_count_b
        }
    }

    pub fn effective_gguf_size_mb(&self) -> u64 {
        if self.gguf_size_mb > 0 {
            self.gguf_size_mb
        } else {
            (self.param_count_b * 1024.0 * (self.quant_bits / 8.0) * 1.08).round() as u64
        }
    }

    pub fn is_moe(&self) -> bool {
        self.num_experts > 1
    }

    /// Infers a reasonable hardware-agnostic architecture spec from model tag + optional byte size
    /// when a caller omits the full `model` object (e.g. Python `begin_round` with `baseModelTag`).
    /// Supports all MoE naming conventions (`<Total>b-a<Active>b` like Qwen3/Qwen4/DeepSeek/GLM/GPT-OSS
    /// and `<E>x<P>b` like Mixtral-8x7B / Llama-4-Scout 16x17B).
    /// Caps inflated multi-blob Ollama manifest sizes against realistic quantization weight footprints
    /// so auxiliary blobs (unused MTP heads / mmproj) do not falsely force RPC on solo-fit GPUs.
    pub fn infer_from_tag_and_bytes(tag: &str, digest: &str, size_bytes: u64) -> Self {
        let low = tag.to_ascii_lowercase();
        let mut param_count_b: f64 = 0.0;
        let mut active_param_count_b: f64 = 0.0;
        let mut num_experts: u32 = 1;
        let mut active_experts: u32 = 1;

        for tok in low.split(|c: char| !c.is_ascii_alphanumeric() && c != '.') {
            // Mixtral / Llama-4 style MoE: e.g. "8x7b", "8x22b", "16x17b", "128x17b"
            if let Some((e_str, rest_b)) = tok.split_once('x') {
                if let Some(p_str) = rest_b.strip_suffix('b') {
                    if let (Ok(e_cnt), Ok(p_b)) = (e_str.parse::<u32>(), p_str.parse::<f64>()) {
                        if (2..=512).contains(&e_cnt) && (0.2..=200.0).contains(&p_b) {
                            num_experts = e_cnt;
                            active_experts = if e_cnt <= 16 { 2 } else { 4 };
                            // Shared attention/embeddings reduce raw E*P by ~16% (e.g. 8x7B ~= 47B, 8x22B ~= 141B).
                            param_count_b = (e_cnt as f64 * p_b * 0.84).clamp(1.0, 1000.0);
                            active_param_count_b =
                                (active_experts as f64 * p_b * 0.92).min(param_count_b);
                            continue;
                        }
                    }
                }
            }
            if let Some(rest) = tok.strip_prefix('a').and_then(|s| s.strip_suffix('b')) {
                if let Ok(v) = rest.parse::<f64>() {
                    if v > 0.0 && v <= 200.0 {
                        active_param_count_b = v;
                        if num_experts <= 1 {
                            num_experts = 128;
                            active_experts = 8;
                        }
                    }
                }
            } else if let Some(num_s) = tok.strip_suffix('b') {
                if let Ok(v) = num_s.parse::<f64>() {
                    if (0.1..=1000.0).contains(&v) && param_count_b <= 0.0 {
                        param_count_b = v;
                    }
                }
            }
        }
        // Recognize well-known MoE families even when the tag omits "a<N>b" or "<E>x<P>b".
        if num_experts <= 1
            && (low.contains("moe")
                || low.contains("mixtral")
                || low.contains("deepseek-v2")
                || low.contains("deepseek-v3")
                || low.contains("deepseek-v4")
                || (low.contains("deepseek-r1")
                    && !low.contains("distill")
                    && (param_count_b <= 0.0 || param_count_b >= 200.0))
                || low.contains("gpt-oss")
                || low.contains("llama4")
                || low.contains("llama-4"))
        {
            if low.contains("deepseek-v4") {
                num_experts = 384;
                active_experts = 6;
            } else {
                num_experts = 64;
                active_experts = 8;
            }
        }

        let (quant_bits, quant_explicit): (f64, bool) = if low.contains("iq4_xs") || low.contains("iq4xs") {
            (4.05, true)
        } else if low.contains("iq4_nl") || low.contains("iq4nl") || low.contains("mxfp4") {
            (4.25, true)
        } else if low.contains("q4_0") || low.contains("q40") {
            (4.15, true)
        } else if low.contains("q4_k") || low.contains("q4km") || low.contains("q4ks") || low.contains("q4_") {
            (4.5, true)
        } else if low.contains("iq3_xxs") {
            (3.1, true)
        } else if low.contains("iq3_xs") {
            (3.3, true)
        } else if low.contains("q3_k") || low.contains("q3km") || low.contains("iq3") {
            (3.5, true)
        } else if low.contains("iq2_xxs") {
            (2.1, true)
        } else if low.contains("q2_k") || low.contains("iq2") {
            (2.6, true)
        } else if low.contains("iq1_s") || low.contains("iq1s") {
            (1.56, true)
        } else if low.contains("iq1_m") || low.contains("iq1m") || low.contains("iq1") {
            (1.75, true)
        } else if low.contains("q5_k") || low.contains("q5km") || low.contains("q5_0") {
            (5.5, true)
        } else if low.contains("q6_k") || low.contains("q6k") {
            (6.5, true)
        } else if low.contains("q8_0") || low.contains("q8") || low.contains("fp8") || low.contains("f8") {
            (8.0, true)
        } else if low.contains("bf16") || low.contains("fp16") || low.contains("f16") {
            (16.0, true)
        } else if low.contains("fp32") || low.contains("f32") {
            (32.0, true)
        } else {
            (4.0, false)
        };

        let parsed_params_from_tag = param_count_b > 0.0;
        if !parsed_params_from_tag {
            if size_bytes > 0 {
                let bytes_per_param = ((quant_bits / 8.0) * 1.08).max(0.20);
                param_count_b = ((size_bytes as f64) / (1024.0 * 1024.0 * 1024.0) / bytes_per_param)
                    .clamp(0.5, 800.0);
            } else {
                param_count_b = 7.0;
            }
        }
        if active_param_count_b <= 0.0 {
            if num_experts > 1 {
                let active_frac = ((active_experts.max(1) as f64 / num_experts.max(2) as f64) + 0.04)
                    .clamp(0.03, 0.35);
                active_param_count_b = (param_count_b * active_frac).clamp(1.0, param_count_b);
            } else {
                active_param_count_b = param_count_b;
            }
        }
        if num_experts > 1 && param_count_b < 20.0 {
            num_experts = 64;
        }
        let num_layers = if param_count_b >= 60.0 { 80 }
            else if param_count_b >= 12.0 { 40 }
            else if param_count_b >= 6.0 { 32 }
            else { 24 };
        let hidden_size = if num_experts > 1 && param_count_b >= 20.0 && active_param_count_b <= 6.0 {
            2048
        } else if param_count_b >= 60.0 { 8192 }
            else if param_count_b >= 25.0 { 4096 }
            else if param_count_b >= 12.0 { 5120 }
            else if param_count_b >= 6.0 { 3584 }
            else { 1536 };
        let intermediate_size = if num_experts > 1 { (hidden_size / 2).max(1024) } else { hidden_size * 3 };

        // Realistic quantized weight footprint (e.g., 35B + iq4xs -> ~0.56 B/param ~= 19,596 MiB).
        // When both param count AND quant are explicitly parsed from the tag, cap inflated multi-blob
        // Ollama manifest sizes (>115% of expected weights) so auxiliary blobs do not falsely force RPC.
        let expected_weights_mb = (param_count_b * 1024.0 * (quant_bits / 8.0) * 1.08)
            .round()
            .max(256.0) as u64;
        let gguf_size_mb = if size_bytes > 0 {
            let raw_mb = (size_bytes / (1024 * 1024)).max(256);
            if parsed_params_from_tag && quant_explicit && raw_mb > (expected_weights_mb.saturating_mul(115) / 100) {
                expected_weights_mb
            } else {
                raw_mb
            }
        } else {
            expected_weights_mb
        };
        Self {
            model_tag: if tag.trim().is_empty() { "unknown-local-model".to_string() } else { tag.trim().to_string() },
            model_digest: digest.trim().to_string(),
            param_count_b,
            active_param_count_b,
            num_layers,
            hidden_size,
            intermediate_size,
            num_experts,
            active_experts,
            vocab_size: 151_936,
            quant_bits,
            gguf_size_mb,
        }
    }
}

/// Calibrated memory breakdown for a `(ModelArchitectureSpec, batch_size, seq_len, lora_r)` tuple.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingMemoryBudget {
    pub base_weights_mb: f64,
    pub embedding_mb: f64,
    pub per_layer_weights_mb: f64,
    pub vocab_logits_mb: f64,
    pub moe_mlp_activation_mb: f64,
    pub lora_optimizer_mb: f64,
    pub cuda_overhead_mb: f64,
    pub total_full_gpu_mb: f64,
}

/// Computes calibrated VRAM demand including large-vocab cross-entropy logits and MoE active-expert MLP width.
pub fn estimate_training_memory_mb(
    model: &ModelArchitectureSpec,
    batch_size: u32,
    max_seq_len: u32,
    lora_r: u32,
    unsloth_available: bool,
) -> TrainingMemoryBudget {
    let b = batch_size.max(1) as f64;
    let seq = max_seq_len.max(128) as f64;
    let layers = model.num_layers.max(1) as f64;
    let hidden = model.hidden_size.max(256) as f64;
    let inter = model.intermediate_size.max(512) as f64;
    let active_exp = model.active_experts.max(1) as f64;
    let vocab = model.vocab_size.max(1024) as f64;
    let r = lora_r.max(4) as f64;

    // Quantized base weights (with 8% quantization scale/metadata overhead)
    let base_weights_mb = model.param_count_b * 1024.0 * (model.quant_bits / 8.0) * 1.08;

    // Input embedding + lm_head (1.5x bf16 footprint = 3 bytes per vocab*hidden)
    let raw_embed_mb = (vocab * hidden * 3.0) / (1024.0 * 1024.0);
    let embedding_mb = raw_embed_mb.min(base_weights_mb * 0.25);

    let per_layer_weights_mb = ((base_weights_mb - embedding_mb).max(64.0)) / layers;

    // Large-vocab fp32 cross-entropy logits workspace (Unsloth uses chunked/tiled 512-token CE)
    let eff_logits_seq = if unsloth_available {
        seq.min(512.0)
    } else {
        seq
    };
    let vocab_logits_mb = (b * eff_logits_seq * vocab * 4.0) / (1024.0 * 1024.0);

    // MoE active-expert MLP width + attention projections + gradient-checkpointed layer residuals
    let active_mlp_width = active_exp * inter;
    let per_layer_act_mb =
        (b * seq * (4.0 * hidden + 3.0 * active_mlp_width) * 2.0) / (1024.0 * 1024.0);
    let checkpointed_residuals_mb = (layers * b * seq * hidden * 2.0) / (1024.0 * 1024.0);
    let moe_mlp_activation_mb = (per_layer_act_mb * 1.5) + checkpointed_residuals_mb;

    // LoRA A/B weights + gradients + 8-bit AdamW states (~12 bytes per trainable parameter)
    let lora_params = layers * r * (8.0 * hidden + 3.0 * (hidden + inter));
    let lora_optimizer_mb = (lora_params * 12.0) / (1024.0 * 1024.0);

    let cuda_overhead_mb = 1200.0;
    let total_full_gpu_mb =
        base_weights_mb + vocab_logits_mb + moe_mlp_activation_mb + lora_optimizer_mb + cuda_overhead_mb;

    TrainingMemoryBudget {
        base_weights_mb,
        embedding_mb,
        per_layer_weights_mb,
        vocab_logits_mb,
        moe_mlp_activation_mb,
        lora_optimizer_mb,
        cuda_overhead_mb,
        total_full_gpu_mb,
    }
}

/// Hardware-adapted training fit result for a single GPU node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodeTrainingFit {
    pub node_id: String,
    pub tier: TrainingTier,
    pub batch_size: u32,
    pub grad_accum_steps: u32,
    pub max_seq_len: u32,
    pub offload_layers: u32,
    pub offload_embedding: bool,
    pub use_unsloth_native_offload: bool,
    pub unsloth_tiled_mlp: bool,
    pub estimated_vram_mb: f64,
    pub estimated_ram_offload_mb: f64,
    pub initial_throughput_weight: f64,
    #[serde(default)]
    pub max_safe_lora_r: u32,
    #[serde(default)]
    pub allow_disk_offload: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_device_index: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_seq_len_cap: Option<u32>,
    pub reason: String,
}

/// SKU-free initial throughput estimate based purely on measured GPU bandwidth or VRAM capacity
/// (zero GPU model name string matching). Round-1+ replaces this with EMA of observed `steps/s`.
pub fn estimate_sku_free_throughput_weight(
    node: &ClusterNodeCapability,
    tier: TrainingTier,
    gpu_resident_layer_ratio: f64,
) -> f64 {
    let bw = node
        .gpu_bw_gbps
        .filter(|&v| v > 20.0)
        .unwrap_or_else(|| {
            // Monotonic VRAM-scaled fallback proxy when microbench has not yet reported
            let vram_gb = (node.vram_total_mb as f64 / 1024.0).clamp(4.0, 96.0);
            (240.0 + vram_gb * 24.0).clamp(240.0, 2400.0)
        });
    let base = (bw / 500.0).clamp(0.25, 6.0);
    match tier {
        TrainingTier::FullGpu => base,
        TrainingTier::CpuOffload => {
            // High-bandwidth PCIe + async layer prefetch overlaps most H2D transfer when >=50%
            // of layers remain GPU-resident, giving Tier-2 ~35-45% Round-1 share before EMA takes over.
            let ratio = gpu_resident_layer_ratio.clamp(0.15, 0.95);
            (base * (0.38 + 0.55 * ratio)).max(0.20)
        }
        TrainingTier::EvalOffload | TrainingTier::SoloExcluded => 0.0,
    }
}

/// Updates Round-1+ exponential moving average of measured `steps/s`.
pub fn update_ema_steps_per_sec(prev: Option<f64>, observed: f64, alpha: f64) -> f64 {
    let obs = observed.clamp(MIN_EMA_SAMPLES_PER_SEC, MAX_EMA_SAMPLES_PER_SEC);
    let a = alpha.clamp(0.05, 0.95);
    match prev {
        Some(p) if p > 0.0 => a * obs + (1.0 - a) * p,
        _ => obs,
    }
}

/// Updates Round-1+ exponential moving average of measured `samples/s`, clamped to `[1e-5, 1e6]`.
pub fn update_ema_samples_per_sec(prev: Option<f64>, observed: f64, alpha: f64) -> f64 {
    if !observed.is_finite() || observed <= 0.0 {
        return prev
            .filter(|p| p.is_finite() && *p > 0.0)
            .unwrap_or(MIN_EMA_SAMPLES_PER_SEC)
            .clamp(MIN_EMA_SAMPLES_PER_SEC, MAX_EMA_SAMPLES_PER_SEC);
    }
    let obs = observed.clamp(MIN_EMA_SAMPLES_PER_SEC, MAX_EMA_SAMPLES_PER_SEC);
    let a = alpha.clamp(0.05, 0.95);
    match prev {
        Some(p) if p.is_finite() && p > 0.0 => (a * obs + (1.0 - a) * p)
            .clamp(MIN_EMA_SAMPLES_PER_SEC, MAX_EMA_SAMPLES_PER_SEC),
        _ => obs,
    }
}

/// Expands multi-PCIe hosts into one discrete `ClusterNodeCapability` slot per GPU when
/// `node.gpus.len() > 1` and `node.gpu_device_index.is_none()`.
pub fn expand_discrete_compute_devices(
    nodes: &[ClusterNodeCapability],
) -> Vec<ClusterNodeCapability> {
    let mut out = Vec::with_capacity(nodes.len());
    for node in nodes {
        if node.gpu_device_index.is_none() && node.gpus.len() > 1 {
            for gpu in &node.gpus {
                let mut slot = node.clone();
                slot.node_id = format!("{}:gpu{}", node.node_id, gpu.index);
                slot.device_slot_id = slot.node_id.clone();
                slot.gpu_device_index = Some(gpu.index);
                slot.gpu_name = gpu.name.clone();
                slot.vram_total_mb = gpu.vram_total_mb;
                slot.vram_free_mb = gpu.vram_free_mb;
                slot.gpu_bw_gbps = if gpu.mem_bw_gbps > 20.0 {
                    Some(gpu.mem_bw_gbps)
                } else {
                    node.gpu_bw_gbps
                };
                slot.gpus = vec![gpu.clone()];
                out.push(slot);
            }
        } else {
            out.push(node.clone());
        }
    }
    out
}

fn is_warm_training_node(node_id: &str, warm_nodes: &BTreeSet<String>) -> bool {
    warm_nodes.contains(node_id)
        || warm_nodes
            .iter()
            .any(|w| node_id.starts_with(&format!("{w}:gpu")))
}

fn effective_usable_vram_mb(node: &ClusterNodeCapability, is_warm_training: bool) -> f64 {
    if is_warm_training {
        // Oflo's own warm model already occupies VRAM; `vram_free_mb` is post-load
        // leftover headroom, not total usable training capacity.
        (node.vram_total_mb as f64) * 0.90
    } else if node.vram_free_mb > 0 {
        (node.vram_free_mb as f64 * 0.92).min((node.vram_total_mb as f64) * 0.90)
    } else {
        (node.vram_total_mb as f64) * 0.90
    }
}

/// Computes the maximum safe LoRA rank `r` that fits a node's memory envelope (two-pass planner).
pub fn compute_max_safe_lora_r(
    node: &ClusterNodeCapability,
    model: &ModelArchitectureSpec,
    requested_r: u32,
    max_seq_len: u32,
) -> u32 {
    compute_max_safe_lora_r_inner(node, model, requested_r, max_seq_len, false)
}

fn compute_max_safe_lora_r_inner(
    node: &ClusterNodeCapability,
    model: &ModelArchitectureSpec,
    requested_r: u32,
    max_seq_len: u32,
    is_warm: bool,
) -> u32 {
    let req = requested_r.max(4);
    let usable_vram_mb = effective_usable_vram_mb(node, is_warm);
    let usable_ram_mb = if node.ram_free_mb > 0 {
        (node.ram_free_mb as f64 * 0.85).max(node.ram_total_mb as f64 * 0.65)
    } else {
        node.ram_total_mb as f64 * 0.70
    };
    let is_moe = model.num_experts > 1;
    let resident_frac = if is_moe {
        ((model.active_param_count_b / model.param_count_b.max(0.1)) * 0.5).clamp(0.015, 0.30)
    } else {
        1.0
    };
    for cand in [req, 64, 32, 24, 16, 12, 8, 4] {
        if cand > req {
            continue;
        }
        let b = estimate_training_memory_mb(model, 1, max_seq_len.max(512), cand, node.unsloth_available);
        let min_gpu_layers = (model.num_layers / 4).max(4).min(model.num_layers);
        let max_offload = model.num_layers.saturating_sub(min_gpu_layers) as f64;
        let max_total_pool = usable_vram_mb + (max_offload * b.per_layer_weights_mb) + b.embedding_mb;
        let strata_resident_ok = is_moe
            && ((b.base_weights_mb * resident_frac) + b.lora_optimizer_mb + b.cuda_overhead_mb + 256.0)
                <= usable_vram_mb
            && usable_ram_mb >= 4096.0;
        if (b.total_full_gpu_mb <= max_total_pool || strata_resident_ok)
            && (b.lora_optimizer_mb + 256.0) <= usable_vram_mb
            && usable_ram_mb >= 4096.0
        {
            return cand;
        }
    }
    4
}

fn median_f64(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = values.len();
    if n % 2 == 1 {
        Some(values[n / 2])
    } else {
        Some(0.5 * (values[n / 2 - 1] + values[n / 2]))
    }
}

/// Hamilton largest-remainder apportionment guaranteeing every trainer receives `H_i >= 1`
/// integer steps and `sum(H_i) == target_steps` (with `target_steps = max(target_steps, n)`).
pub fn hamilton_apportion_steps(weights: &[f64], target_steps: u32) -> Vec<u32> {
    let n = weights.len();
    if n == 0 {
        return Vec::new();
    }
    let total_steps = target_steps.max(n as u32);
    let safe_weights: Vec<f64> = weights
        .iter()
        .map(|&w| if w.is_finite() && w > 0.0 { w } else { 1e-6 })
        .collect();
    let sum_w: f64 = safe_weights.iter().sum();
    let mut alloc = vec![1u32; n];
    let remaining_pool = total_steps.saturating_sub(n as u32);
    if remaining_pool == 0 || sum_w <= 0.0 {
        return alloc;
    }
    let quotas: Vec<f64> = safe_weights
        .iter()
        .map(|&w| (w / sum_w) * (remaining_pool as f64))
        .collect();
    let mut assigned = 0u32;
    let mut remainders: Vec<(usize, f64)> = Vec::with_capacity(n);
    for (i, &q) in quotas.iter().enumerate() {
        let floor_q = q.floor() as u32;
        alloc[i] = alloc[i].saturating_add(floor_q);
        assigned = assigned.saturating_add(floor_q);
        remainders.push((i, q - q.floor()));
    }
    let mut leftover = remaining_pool.saturating_sub(assigned);
    remainders.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    for (idx, _) in remainders {
        if leftover == 0 {
            break;
        }
        alloc[idx] = alloc[idx].saturating_add(1);
        leftover -= 1;
    }
    alloc
}

/// Classifies a single node into Tier 1 (`FullGpu`), Tier 2 (`CpuOffload`), Tier 3 (`EvalOffload`),
/// or `SoloExcluded` with zero hardcoded machine/GPU names or static magic VRAM buckets.
pub fn classify_node_training_fit(
    node: &ClusterNodeCapability,
    model: &ModelArchitectureSpec,
    lora_r: u32,
    requested_max_seq_len: u32,
    target_effective_batch: u32,
) -> NodeTrainingFit {
    classify_node_training_fit_with_demotion(
        node,
        model,
        lora_r,
        requested_max_seq_len,
        target_effective_batch,
        None,
    )
}

pub fn classify_node_training_fit_with_demotion(
    node: &ClusterNodeCapability,
    model: &ModelArchitectureSpec,
    lora_r: u32,
    requested_max_seq_len: u32,
    target_effective_batch: u32,
    demotion: Option<&NodeDemotionRecord>,
) -> NodeTrainingFit {
    classify_node_training_fit_inner(
        node,
        model,
        lora_r,
        requested_max_seq_len,
        target_effective_batch,
        demotion,
        false,
    )
}

fn classify_node_training_fit_inner(
    node: &ClusterNodeCapability,
    model: &ModelArchitectureSpec,
    lora_r: u32,
    requested_max_seq_len: u32,
    target_effective_batch: u32,
    demotion: Option<&NodeDemotionRecord>,
    is_warm: bool,
) -> NodeTrainingFit {
    let target_eff = target_effective_batch.max(1);
    let dem_stage = demotion
        .filter(|d| d.model_digest.is_empty() || d.model_digest == model.model_digest)
        .map(|d| d.stage)
        .unwrap_or(DemotionStage::Normal);
    let dem_seq_cap = demotion
        .filter(|d| d.model_digest.is_empty() || d.model_digest == model.model_digest)
        .and_then(|d| d.max_seq_len_cap);
    let mut req_seq = requested_max_seq_len.clamp(512, 8192);
    if let Some(cap) = dem_seq_cap {
        req_seq = req_seq.min(cap.clamp(512, 8192));
    } else if dem_stage == DemotionStage::ReducedSeqLen {
        req_seq = req_seq.min(1024);
    } else if dem_stage == DemotionStage::AggressiveOffload {
        req_seq = req_seq.min(768);
    }
    let allow_disk_offload = node.disk_offload_allowed || node.free_disk_gb >= 20.0;

    if !node.contribute_hardware || !node.online {
        return NodeTrainingFit {
            node_id: node.node_id.clone(),
            tier: TrainingTier::SoloExcluded,
            batch_size: 0,
            grad_accum_steps: 0,
            max_seq_len: 0,
            offload_layers: 0,
            offload_embedding: false,
            use_unsloth_native_offload: false,
            unsloth_tiled_mlp: false,
            estimated_vram_mb: 0.0,
            estimated_ram_offload_mb: 0.0,
            initial_throughput_weight: 0.0,
            max_safe_lora_r: 0,
            allow_disk_offload: false,
            gpu_device_index: node.gpu_device_index,
            max_seq_len_cap: dem_seq_cap,
            reason: if !node.contribute_hardware {
                "contribute_hardware_disabled".to_string()
            } else {
                "node_offline".to_string()
            },
        };
    }

    // CPU+RAM-only helpers (`vram_total_mb < 3500`, `ram_total_mb >= 8192`) can run Tier-3
    // `dataset_scoring` / CPU-assisted verification work units!
    if node.vram_total_mb < 3500 {
        let cpu_helper_ok = node.ram_total_mb >= 8_192;
        return NodeTrainingFit {
            node_id: node.node_id.clone(),
            tier: if cpu_helper_ok {
                TrainingTier::EvalOffload
            } else {
                TrainingTier::SoloExcluded
            },
            batch_size: 0,
            grad_accum_steps: 0,
            max_seq_len: 0,
            offload_layers: 0,
            offload_embedding: false,
            use_unsloth_native_offload: false,
            unsloth_tiled_mlp: false,
            estimated_vram_mb: 0.0,
            estimated_ram_offload_mb: 0.0,
            initial_throughput_weight: 0.0,
            max_safe_lora_r: 0,
            allow_disk_offload: false,
            gpu_device_index: node.gpu_device_index,
            max_seq_len_cap: None,
            reason: if cpu_helper_ok {
                "cpu_ram_helper_tier3_eval_offload".to_string()
            } else {
                "insufficient_vram_and_ram".to_string()
            },
        };
    }

    // Graceful .venv degradation: if Python training venv is still installing or lacks CUDA,
    // immediately serve Tier-3 EvalOffload (via llama.cpp GGUF) instead of failing in Error.
    if !node.training_venv_ready {
        return NodeTrainingFit {
            node_id: node.node_id.clone(),
            tier: if node.llama_cpp_ready {
                TrainingTier::EvalOffload
            } else {
                TrainingTier::SoloExcluded
            },
            batch_size: 0,
            grad_accum_steps: 0,
            max_seq_len: 0,
            offload_layers: 0,
            offload_embedding: false,
            use_unsloth_native_offload: false,
            unsloth_tiled_mlp: false,
            estimated_vram_mb: 0.0,
            estimated_ram_offload_mb: 0.0,
            initial_throughput_weight: 0.0,
            max_safe_lora_r: 0,
            allow_disk_offload: false,
            gpu_device_index: node.gpu_device_index,
            max_seq_len_cap: None,
            reason: if node.llama_cpp_ready {
                "training_venv_provisioning_fallback_eval_offload".to_string()
            } else {
                "training_venv_and_llama_unavailable".to_string()
            },
        };
    }

    if dem_stage == DemotionStage::EvalOffload {
        return NodeTrainingFit {
            node_id: node.node_id.clone(),
            tier: TrainingTier::EvalOffload,
            batch_size: 0,
            grad_accum_steps: 0,
            max_seq_len: 0,
            offload_layers: 0,
            offload_embedding: false,
            use_unsloth_native_offload: false,
            unsloth_tiled_mlp: false,
            estimated_vram_mb: 0.0,
            estimated_ram_offload_mb: 0.0,
            initial_throughput_weight: 0.0,
            max_safe_lora_r: 0,
            allow_disk_offload,
            gpu_device_index: node.gpu_device_index,
            max_seq_len_cap: dem_seq_cap,
            reason: format!(
                "demoted_to_eval_offload ({})",
                demotion.map(|d| d.reason.as_str()).unwrap_or("repeated_oom_or_slow")
            ),
        };
    }

    // Respect measured `vram_free_mb` when cold (so co-resident desktop/display VRAM is honored),
    // and use total VRAM * 0.90 when Oflo's own warm training model is already resident.
    let usable_vram_mb = effective_usable_vram_mb(node, is_warm);
    let usable_ram_mb = if node.ram_free_mb > 0 {
        (node.ram_free_mb as f64 * 0.85).max((node.ram_total_mb as f64) * 0.65)
    } else {
        (node.ram_total_mb as f64) * 0.70
    };
    let max_safe_lora_r = compute_max_safe_lora_r_inner(node, model, lora_r, req_seq, is_warm);

    // --- Tier 1: FullGpu ---
    // Try fitting at batch_size = 1 first, then scale batch_size up to saturate GPU compute.
    if dem_stage == DemotionStage::Normal {
        let budget_b1 =
            estimate_training_memory_mb(model, 1, req_seq, lora_r, node.unsloth_available);
        if budget_b1.total_full_gpu_mb <= usable_vram_mb {
            let mut best_batch = 1u32;
            let mut best_vram = budget_b1.total_full_gpu_mb;
            for cand_b in [2u32, 4, 8] {
                if cand_b > target_eff {
                    break;
                }
                let bud = estimate_training_memory_mb(
                    model,
                    cand_b,
                    req_seq,
                    lora_r,
                    node.unsloth_available,
                );
                if bud.total_full_gpu_mb <= usable_vram_mb {
                    best_batch = cand_b;
                    best_vram = bud.total_full_gpu_mb;
                }
            }
            let grad_accum = target_eff.div_ceil(best_batch).max(1);
            let weight = estimate_sku_free_throughput_weight(node, TrainingTier::FullGpu, 1.0);
            return NodeTrainingFit {
                node_id: node.node_id.clone(),
                tier: TrainingTier::FullGpu,
                batch_size: best_batch,
                grad_accum_steps: grad_accum,
                max_seq_len: req_seq,
                offload_layers: 0,
                offload_embedding: false,
                use_unsloth_native_offload: false,
                unsloth_tiled_mlp: false,
                estimated_vram_mb: best_vram.round(),
                estimated_ram_offload_mb: 0.0,
                initial_throughput_weight: weight,
                max_safe_lora_r,
                allow_disk_offload,
                gpu_device_index: node.gpu_device_index,
                max_seq_len_cap: dem_seq_cap,
                reason: format!(
                    "tier1_full_gpu_fit ({:.0} MiB <= {:.0} MiB usable VRAM)",
                    best_vram, usable_vram_mb
                ),
            };
        }
    }

    // --- Tier 2: CpuOffload (continuous VRAM/RAM fit, zero magic VRAM thresholds) ---
    let offload_staging_mb = 1280.0;
    let ram_headroom_mb = 3072.0;
    let min_gpu_layers = (model.num_layers / 4).max(4).min(model.num_layers);
    let max_offload_layers = model.num_layers.saturating_sub(min_gpu_layers);

    // Search largest seq_len that leaves at least `min_gpu_layers` resident on GPU & fits host RAM.
    let mut chosen: Option<(u32, TrainingMemoryBudget, u32, bool, f64, f64)> = None;
    let candidate_seqs = [req_seq, 1536, 1024, 768, 512];
    for cand_seq in candidate_seqs {
        if cand_seq > req_seq {
            continue;
        }
        let budget_off = estimate_training_memory_mb(
            model,
            1,
            cand_seq,
            lora_r,
            node.unsloth_available,
        );
        let deficit_mb =
            (budget_off.total_full_gpu_mb + offload_staging_mb - usable_vram_mb).max(0.0);
        let offload_embedding = budget_off.embedding_mb >= 512.0 && deficit_mb > 0.0;
        let remaining_deficit = if offload_embedding {
            (deficit_mb - budget_off.embedding_mb).max(0.0)
        } else {
            deficit_mb
        };
        let extra_aggressive = if dem_stage == DemotionStage::AggressiveOffload {
            2u32
        } else {
            0u32
        };
        let offload_layers = if budget_off.per_layer_weights_mb > 0.0 {
            ((remaining_deficit / budget_off.per_layer_weights_mb).ceil() as u32)
                .saturating_add(extra_aggressive)
        } else {
            model.num_layers
        };
        let offloaded_bytes_mb = (offload_layers as f64) * budget_off.per_layer_weights_mb
            + if offload_embedding {
                budget_off.embedding_mb
            } else {
                0.0
            };
        let est_vram = (budget_off.total_full_gpu_mb - offloaded_bytes_mb).max(0.0);
        let gpu_layers_resident = model.num_layers.saturating_sub(offload_layers);
        let min_resident_vram = (gpu_layers_resident as f64) * budget_off.per_layer_weights_mb
            + offload_staging_mb * 0.5;
        let ram_ok = (offloaded_bytes_mb + ram_headroom_mb) <= usable_ram_mb
            || (allow_disk_offload && usable_ram_mb >= 8192.0);
        // Prefer <= 1536 when GPU can't hold >= 60% of layers at requested seq_len.
        let ratio_ok = cand_seq <= 1536 || (gpu_layers_resident as f64 / model.num_layers.max(1) as f64) >= 0.60;
        if ratio_ok
            && offload_layers <= max_offload_layers
            && ram_ok
            && usable_vram_mb >= min_resident_vram.min(usable_vram_mb + 1.0)
            && est_vram <= usable_vram_mb
        {
            chosen = Some((
                cand_seq,
                budget_off,
                offload_layers,
                offload_embedding,
                offloaded_bytes_mb,
                est_vram,
            ));
            break;
        }
    }

    if let Some((offload_seq, _budget_off, offload_layers, offload_embedding, offloaded_bytes_mb, est_vram)) = chosen {
        let gpu_ratio =
            (model.num_layers.saturating_sub(offload_layers) as f64) / (model.num_layers.max(1) as f64);
        let weight =
            estimate_sku_free_throughput_weight(node, TrainingTier::CpuOffload, gpu_ratio);
        return NodeTrainingFit {
            node_id: node.node_id.clone(),
            tier: TrainingTier::CpuOffload,
            batch_size: 1,
            grad_accum_steps: target_eff,
            max_seq_len: offload_seq,
            offload_layers,
            offload_embedding,
            use_unsloth_native_offload: node.unsloth_available,
            unsloth_tiled_mlp: node.unsloth_available,
            estimated_vram_mb: est_vram.round(),
            estimated_ram_offload_mb: offloaded_bytes_mb.round(),
            initial_throughput_weight: weight,
            max_safe_lora_r,
            allow_disk_offload,
            gpu_device_index: node.gpu_device_index,
            max_seq_len_cap: dem_seq_cap,
            reason: format!(
                "tier2_cpu_offload ({offload_layers}/{} layers + embed={offload_embedding} -> {:.0} MiB RAM, {:.0} MiB VRAM, diskOffload={allow_disk_offload})",
                model.num_layers, offloaded_bytes_mb, est_vram
            ),
        };
    }

    // --- Tier 2B: Strata 3-Tier MoE Offload (VRAM hot cache + Pinned RAM + NVMe streaming) ---
    // Keeps frontier MoEs (e.g. DeepSeek-V4.1-Flash, Qwen3-235B) trainable on 16-24 GB GPUs
    // instead of rejecting them to Tier-3 EvalOffload pre-launch.
    if model.num_experts > 1 && allow_disk_offload && usable_ram_mb >= 4096.0 {
        let resident_frac =
            ((model.active_param_count_b / model.param_count_b.max(0.1)) * 0.5).clamp(0.015, 0.30);
        let b_strata = estimate_training_memory_mb(
            model,
            1,
            req_seq.min(2048),
            max_safe_lora_r,
            node.unsloth_available,
        );
        let resident_vram_mb = (b_strata.base_weights_mb * resident_frac)
            + b_strata.embedding_mb
            + b_strata.lora_optimizer_mb
            + b_strata.vocab_logits_mb.min(512.0)
            + b_strata.moe_mlp_activation_mb
            + b_strata.cuda_overhead_mb
            + 180.0; // double-buffered Flat-NF4 tile staging + BF16 workspace
        if resident_vram_mb <= usable_vram_mb {
            let vram_cache_mb = (usable_vram_mb - resident_vram_mb).max(0.0);
            let ram_offload_mb = (b_strata.base_weights_mb * (1.0 - resident_frac))
                .min(usable_ram_mb.min(12_288.0));
            let weight = estimate_sku_free_throughput_weight(node, TrainingTier::CpuOffload, 0.55);
            return NodeTrainingFit {
                node_id: node.node_id.clone(),
                tier: TrainingTier::CpuOffload,
                batch_size: 1,
                grad_accum_steps: target_eff,
                max_seq_len: req_seq.min(2048),
                offload_layers: model.num_layers,
                offload_embedding: false,
                use_unsloth_native_offload: false,
                unsloth_tiled_mlp: false,
                estimated_vram_mb: (resident_vram_mb + vram_cache_mb).round(),
                estimated_ram_offload_mb: ram_offload_mb.round(),
                initial_throughput_weight: weight,
                max_safe_lora_r,
                allow_disk_offload,
                gpu_device_index: node.gpu_device_index,
                max_seq_len_cap: dem_seq_cap,
                reason: format!(
                    "tier2_strata_3tier_moe_offload (resident={resident_vram_mb:.0} MiB + tier1Cache={vram_cache_mb:.0} MiB VRAM, tier2Ram={ram_offload_mb:.0} MiB, nvmeStream=true)"
                ),
            };
        }
    }

    // --- Tier 3: EvalOffload (GRPO rollouts, blind-audit eval, dataset scoring) ---
    NodeTrainingFit {
        node_id: node.node_id.clone(),
        tier: TrainingTier::EvalOffload,
        batch_size: 0,
        grad_accum_steps: 0,
        max_seq_len: 0,
        offload_layers: 0,
        offload_embedding: false,
        use_unsloth_native_offload: false,
        unsloth_tiled_mlp: false,
        estimated_vram_mb: (usable_vram_mb * 0.70).round(),
        estimated_ram_offload_mb: 0.0,
        initial_throughput_weight: 0.0,
        max_safe_lora_r,
        allow_disk_offload,
        gpu_device_index: node.gpu_device_index,
        max_seq_len_cap: dem_seq_cap,
        reason: format!(
            "tier3_eval_offload (continuous fit exceeded {:.0} MiB usable VRAM / {:.0} MiB usable RAM)",
            usable_vram_mb, usable_ram_mb
        ),
    }
}

/// Planned shard assignment for a single participant in a training round.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlannedRoundParticipant {
    pub node_id: String,
    pub fit: NodeTrainingFit,
    pub throughput_weight: f64,
    pub shard_ratio: f64,
    pub sample_start: u64,
    pub sample_count: u64,
    #[serde(default)]
    pub assigned_steps: u32,
    #[serde(default)]
    pub max_safe_lora_r: u32,
    #[serde(default)]
    pub allow_disk_offload: bool,
    #[serde(default)]
    pub effective_samples_per_sec: f64,
    #[serde(default)]
    pub weight_source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_device_index: Option<u32>,
    #[serde(default)]
    pub sync_coupling: SyncCoupling,
    #[serde(default)]
    pub is_async_replica: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_rerouted_reason: Option<String>,
    pub work_unit: WorkUnitSpec,
}

/// Complete multi-node round plan enforcing Invariant 2 (Unified LoRA Shape Compatibility)
/// and supporting Data Parallelism (DiLoCo), Pipeline Model Parallelism (1F1B), and Hybrid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingRoundPlan {
    pub session_id: String,
    pub round: u32,
    pub solo_mode: bool,
    pub lora_r: u32,
    pub lora_alpha: u32,
    pub target_modules: Vec<String>,
    pub sync_every_steps: u32,
    pub total_samples: u64,
    #[serde(default)]
    pub parallelism_mode: ParallelismMode,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pipeline_stages: Vec<PipelineStagePlan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<RoundTrainingRecipe>,
    pub participants: Vec<PlannedRoundParticipant>,
}

/// Returns true iff `n` is the local coordinator machine (`role == "server"` or loopback IP).
/// Replaces the v2.7 `gpu_device_index.is_some()` check that misclassified remote multi-GPU Wi-Fi nodes.
pub fn is_local_coordinator_node(n: &ClusterNodeCapability) -> bool {
    n.role.eq_ignore_ascii_case("server")
        || matches!(n.preferred_ip.trim(), "127.0.0.1" | "::1" | "localhost")
}

/// Returns true iff `n` is eligible for tightly coupled wired synchronous compute (1F1B / Sync DiLoCo).
/// Remote Wi-Fi nodes (even multi-GPU hosts with `gpu_device_index = Some(_)`) ALWAYS return `false`.
pub fn is_wired_core_eligible(n: &ClusterNodeCapability) -> bool {
    n.link_class.is_wired() || is_local_coordinator_node(n)
}

/// Returns true iff `n` is actively syncing/provisioning artifacts and must not join any active barrier/1F1B.
pub fn is_artifact_syncing_node(n: &ClusterNodeCapability) -> bool {
    !is_local_coordinator_node(n)
        && matches!(
            n.worker_phase,
            WorkerPhase::Probing
                | WorkerPhase::SyncingScripts
                | WorkerPhase::ProvisioningVenv
                | WorkerPhase::SyncingModel
        )
}

/// Returns true iff `n` is cold-loading or not yet `warm_ready` (Invariant #0 Rule 1).
pub fn is_cold_loading_node(n: &ClusterNodeCapability) -> bool {
    is_artifact_syncing_node(n)
        || (!is_local_coordinator_node(n) && n.warm_ready == Some(false))
}

/// Type-safe smart constructor guaranteeing Wi-Fi peers and cold-loading peers can NEVER enter
/// the `1F1B` activation pipeline ring.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WiredPipeline1F1B {
    pub replica_group: usize,
    pub master_addr: String,
    pub master_port: u16,
    pub stages: Vec<PipelineStagePlan>,
}

impl WiredPipeline1F1B {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        candidates: &[&ClusterNodeCapability],
        model: &ModelArchitectureSpec,
        master_addr: &str,
        master_port: u16,
        replica_group: usize,
        warm_training_nodes: &BTreeSet<String>,
        scoped_ema: &BTreeMap<ThroughputMetricKey, NodeThroughputEma>,
        ema_steps_per_sec: &BTreeMap<String, f64>,
    ) -> Result<Self, String> {
        if candidates.len() < 2 {
            return Err("WiredPipeline1F1B requires at least 2 wired GPU candidates".to_string());
        }
        for c in candidates {
            if !is_wired_core_eligible(c) {
                return Err(format!(
                    "Wi-Fi peer '{}' ({:?}) is statically forbidden from entering 1F1B pipeline ring",
                    c.node_id, c.link_class
                ));
            }
            if is_cold_loading_node(c) {
                return Err(format!(
                    "Cold-loading peer '{}' ({:?}, warm_ready={:?}) is forbidden from entering 1F1B pipeline ring",
                    c.node_id, c.worker_phase, c.warm_ready
                ));
            }
        }
        let stages = plan_pipeline_stages_with_warm_and_compute(
            candidates,
            model,
            master_addr,
            master_port,
            replica_group,
            warm_training_nodes,
            scoped_ema,
            ema_steps_per_sec,
        );
        Ok(Self {
            replica_group,
            master_addr: master_addr.to_string(),
            master_port,
            stages,
        })
    }
}

fn estimate_node_compute_speed(
    node: &ClusterNodeCapability,
    model: &ModelArchitectureSpec,
    scoped_ema: &BTreeMap<ThroughputMetricKey, NodeThroughputEma>,
    ema_steps_per_sec: &BTreeMap<String, f64>,
) -> f64 {
    for tier in [TrainingTier::FullGpu, TrainingTier::CpuOffload] {
        let key = ThroughputMetricKey::new(&node.node_id, &model.model_digest, tier);
        if let Some(ema) = scoped_ema.get(&key) {
            if ema.ema_samples_per_sec.is_finite() && ema.ema_samples_per_sec > 0.0 {
                return ema.ema_samples_per_sec;
            }
        }
    }
    if let Some(&s) = ema_steps_per_sec.get(&node.node_id) {
        if s.is_finite() && s > 0.0 {
            return s;
        }
    }
    if let Some(obs) = node.observed_steps_per_sec.filter(|v| v.is_finite() && *v > 0.0) {
        return obs;
    }
    if let Some(bw) = node.gpu_bw_gbps.filter(|v| v.is_finite() && *v > 20.0) {
        return (bw / 500.0).clamp(0.15, 10.0);
    }
    if let Some(first_gpu) = node.gpus.first() {
        if first_gpu.mem_bw_gbps.is_finite() && first_gpu.mem_bw_gbps > 20.0 {
            return (first_gpu.mem_bw_gbps / 500.0).clamp(0.15, 10.0);
        }
    }
    estimate_sku_free_throughput_weight(node, TrainingTier::FullGpu, 1.0).max(0.15)
}

/// Computes compute × VRAM balanced `layers_per_stage` pipeline splits, accounting for
/// `embed_tokens` on Stage 0 and `lm_head` on Stage `P-1` so faster GPUs take proportionally
/// more layers up to their safe VRAM ceiling instead of being bottlenecked by slower cards.
pub fn plan_pipeline_stages(
    candidates: &[&ClusterNodeCapability],
    model: &ModelArchitectureSpec,
    master_addr: &str,
    master_port: u16,
    replica_group: usize,
) -> Vec<PipelineStagePlan> {
    plan_pipeline_stages_with_warm(
        candidates,
        model,
        master_addr,
        master_port,
        replica_group,
        &BTreeSet::new(),
    )
}

fn plan_pipeline_stages_with_warm(
    candidates: &[&ClusterNodeCapability],
    model: &ModelArchitectureSpec,
    master_addr: &str,
    master_port: u16,
    replica_group: usize,
    warm_training_nodes: &BTreeSet<String>,
) -> Vec<PipelineStagePlan> {
    plan_pipeline_stages_with_warm_and_compute(
        candidates,
        model,
        master_addr,
        master_port,
        replica_group,
        warm_training_nodes,
        &BTreeMap::new(),
        &BTreeMap::new(),
    )
}

#[allow(clippy::too_many_arguments)]
fn plan_pipeline_stages_with_warm_and_compute(
    candidates: &[&ClusterNodeCapability],
    model: &ModelArchitectureSpec,
    master_addr: &str,
    master_port: u16,
    replica_group: usize,
    warm_training_nodes: &BTreeSet<String>,
    scoped_ema: &BTreeMap<ThroughputMetricKey, NodeThroughputEma>,
    ema_steps_per_sec: &BTreeMap<String, f64>,
) -> Vec<PipelineStagePlan> {
    let p = candidates.len();
    let total_layers = model.num_layers.max(1);
    if p == 0 {
        return Vec::new();
    }
    let usable_vram: Vec<f64> = candidates
        .iter()
        .map(|n| {
            effective_usable_vram_mb(n, is_warm_training_node(&n.node_id, warm_training_nodes))
                .max(1024.0)
        })
        .collect();
    let est = estimate_training_memory_mb(model, 1, 1024, 16, true);
    let embed_mb = (est.embedding_mb * 0.5).max(256.0);
    let lm_head_mb = (est.embedding_mb * 0.5).max(256.0);
    let per_layer_mb = (est.per_layer_weights_mb
        + (est.lora_optimizer_mb + est.moe_mlp_activation_mb * 0.4) / (total_layers as f64))
        .max(32.0);

    let net_vram: Vec<f64> = usable_vram
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let mut net = v - 1200.0; // CUDA/activation headroom
            if i == 0 {
                net -= embed_mb;
            }
            if i + 1 == p {
                net -= lm_head_mb;
            }
            net.max(512.0)
        })
        .collect();

    // Compute per-stage VRAM upper bound in layers.
    let mut vram_caps: Vec<u32> = net_vram
        .iter()
        .map(|&net| ((net / per_layer_mb).floor() as u32).max(1))
        .collect();
    let cap_sum: u32 = vram_caps.iter().copied().sum();
    if cap_sum < total_layers {
        // Fallback when total VRAM is tight: apportion strictly by net VRAM.
        vram_caps = hamilton_apportion_steps(&net_vram, total_layers);
    }

    // Compute speed weights (measured EMA -> GPU bandwidth -> SKU-free fallback).
    let speeds: Vec<f64> = candidates
        .iter()
        .map(|n| estimate_node_compute_speed(n, model, scoped_ema, ema_steps_per_sec).max(0.05))
        .collect();

    // Water-filling compute x VRAM allocation: minimize max_i (layers_i / speed_i) subject to
    // 1 <= layers_i <= vram_caps[i] and sum(layers_i) == total_layers.
    let mut counts = vec![1u32; p];
    let mut remaining = total_layers.saturating_sub(p as u32);
    if total_layers < p as u32 {
        counts = hamilton_apportion_steps(&net_vram, total_layers);
        remaining = 0;
    }
    while remaining > 0 {
        // Pick the stage with capacity left that will have the smallest post-increment stage time
        // (layers + 1) / speed, tie-breaking by larger net VRAM headroom.
        let mut best_idx: Option<usize> = None;
        let mut best_score = f64::INFINITY;
        for i in 0..p {
            if counts[i] >= vram_caps[i] {
                continue;
            }
            let next_time = ((counts[i] + 1) as f64) / speeds[i];
            if next_time < best_score - 1e-9
                || ((next_time - best_score).abs() <= 1e-9
                    && best_idx.is_none_or(|b| net_vram[i] > net_vram[b]))
            {
                best_score = next_time;
                best_idx = Some(i);
            }
        }
        match best_idx {
            Some(idx) => {
                counts[idx] += 1;
                remaining -= 1;
            }
            None => {
                // Should not occur because cap_sum >= total_layers, but guard defensively.
                counts[0] += remaining;
                break;
            }
        }
    }

    let mut cursor = 0u32;
    let mut stages = Vec::with_capacity(p);
    for (i, (&node, &layer_count)) in candidates.iter().zip(counts.iter()).enumerate() {
        let end = if i + 1 == p {
            total_layers
        } else {
            (cursor + layer_count).min(total_layers)
        };
        stages.push(PipelineStagePlan {
            node_id: node.node_id.clone(),
            stage_index: i,
            total_stages: p,
            layer_start: cursor,
            layer_end: end,
            master_addr: master_addr.to_string(),
            master_port,
            peer_rank: i,
            world_size: p,
            schedule: "1f1b".to_string(),
            transport: "gloo".to_string(),
            gpu_device_index: node.gpu_device_index,
            has_embed: i == 0,
            has_lm_head: i + 1 == p,
            vram_budget_mb: usable_vram[i].round() as u64,
            replica_group,
        });
        cursor = end;
    }
    stages
}

fn predicted_pipeline_bottleneck_time(
    stages: &[PipelineStagePlan],
    candidates: &[&ClusterNodeCapability],
    model: &ModelArchitectureSpec,
    scoped_ema: &BTreeMap<ThroughputMetricKey, NodeThroughputEma>,
    ema_steps_per_sec: &BTreeMap<String, f64>,
) -> f64 {
    let mut max_stage_time = 0.0_f64;
    for sp in stages {
        let layers = sp.layer_end.saturating_sub(sp.layer_start).max(1) as f64;
        let speed = candidates
            .iter()
            .find(|c| c.node_id == sp.node_id)
            .map(|c| estimate_node_compute_speed(c, model, scoped_ema, ema_steps_per_sec))
            .unwrap_or(1.0)
            .max(0.05);
        max_stage_time = max_stage_time.max(layers / speed);
    }
    // 1F1B pipeline bubble `(P-1)/M` (~12% at M=8 micro-batches) + inter-stage TCP activation overhead.
    let comm_factor = 1.0 + 0.14 * (stages.len().saturating_sub(1) as f64);
    max_stage_time * comm_factor
}

fn is_non_loopback_ip_str(ip: &str) -> bool {
    let t = ip.trim();
    if t.is_empty()
        || t.eq_ignore_ascii_case("localhost")
        || t == "0.0.0.0"
        || t == "::"
        || t == "::1"
    {
        return false;
    }
    match t.parse::<std::net::IpAddr>() {
        Ok(addr) => !addr.is_loopback() && !addr.is_unspecified(),
        Err(_) => true,
    }
}

fn is_direct_ethernet_ip_str(ip: &str) -> bool {
    ip.trim()
        .parse::<std::net::IpAddr>()
        .ok()
        .is_some_and(|addr| {
            crate::lan_policy::is_ics_direct_ethernet(addr)
                || crate::lan_policy::is_rfc3927_link_local(addr)
        })
}

fn extract_host_from_url(url: &str) -> Option<String> {
    let trimmed = url.trim();
    let without_scheme = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .unwrap_or(trimmed);
    let authority = without_scheme.split('/').next()?;
    let host = if authority.starts_with('[') {
        authority.split(']').next()?.trim_start_matches('[')
    } else {
        authority.split(':').next()?
    };
    let host = host.trim();
    if host.is_empty() {
        None
    } else {
        Some(host.to_string())
    }
}

fn resolve_pipeline_master_addr(
    opts_master_addr: Option<&str>,
    gpu_candidates: &[(&ClusterNodeCapability, &NodeTrainingFit)],
    coordinator_base_url: &str,
) -> String {
    if let Some(explicit) = opts_master_addr.map(str::trim).filter(|s| !s.is_empty()) {
        if is_non_loopback_ip_str(explicit) {
            return explicit.to_string();
        }
    }

    let mut stage0_and_coord: Vec<&ClusterNodeCapability> = Vec::new();
    if let Some((first, _)) = gpu_candidates.first() {
        stage0_and_coord.push(*first);
    }
    for (n, _) in gpu_candidates {
        if n.role.eq_ignore_ascii_case("server")
            && !stage0_and_coord.iter().any(|x| x.node_id == n.node_id)
        {
            stage0_and_coord.push(*n);
        }
    }

    // Prefer Direct Ethernet link class or Direct Ethernet IP on Stage 0 / coordinator
    for n in &stage0_and_coord {
        if matches!(n.link_class, WireLinkClass::EthernetDirect)
            && is_non_loopback_ip_str(&n.preferred_ip)
        {
            return n.preferred_ip.trim().to_string();
        }
    }
    for n in &stage0_and_coord {
        if is_direct_ethernet_ip_str(&n.preferred_ip) && is_non_loopback_ip_str(&n.preferred_ip) {
            return n.preferred_ip.trim().to_string();
        }
        if let Some(direct_ip) = n
            .all_cluster_ips
            .iter()
            .find(|ip| is_direct_ethernet_ip_str(ip) && is_non_loopback_ip_str(ip))
        {
            return direct_ip.trim().to_string();
        }
    }

    // Fallback to any non-loopback preferred_ip / cluster IP on Stage 0 / coordinator
    for n in &stage0_and_coord {
        if is_non_loopback_ip_str(&n.preferred_ip) {
            return n.preferred_ip.trim().to_string();
        }
        if let Some(ip) = n.all_cluster_ips.iter().find(|ip| is_non_loopback_ip_str(ip)) {
            return ip.trim().to_string();
        }
    }

    if let Some(host) = extract_host_from_url(coordinator_base_url) {
        if is_non_loopback_ip_str(&host) {
            return host;
        }
    }

    opts_master_addr
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("127.0.0.1")
        .to_string()
}

/// Optional extended inputs for `plan_training_round_with_options`.
#[derive(Debug, Clone, Default)]
pub struct RoundPlanOptions {
    pub parallelism_mode: ParallelismMode,
    pub recipe: Option<RoundTrainingRecipe>,
    pub base_checkpoint_round: Option<u32>,
    pub base_checkpoint_sha256: Option<String>,
    pub master_addr: Option<String>,
    pub master_port: Option<u16>,
    pub scoped_ema: BTreeMap<ThroughputMetricKey, NodeThroughputEma>,
    pub demotions: BTreeMap<String, NodeDemotionRecord>,
    pub warm_training_nodes: BTreeSet<String>,
    pub pipeline_stage0_supported: bool,
    /// Per-peer reachable Coordinator base URLs (`node_id -> "http://<matched-nic>:<port>"`).
    pub peer_base_urls: BTreeMap<String, String>,
    /// Optional MonotonicSpeedupGuard step-down coupling overrides (`node_id -> (coupling, reason)`).
    pub guard_coupling_overrides: BTreeMap<String, (SyncCoupling, String)>,
    /// Optional MonotonicSpeedupGuard standby exclusions (`node_id -> reason`).
    pub guard_standby_nodes: BTreeMap<String, String>,
}

impl RoundPlanOptions {
    pub fn coordinator_url_for(&self, node_id: &str, fallback: &str) -> String {
        if let Some(url) = self.peer_base_urls.get(node_id).filter(|s| !s.trim().is_empty()) {
            return url.trim_end_matches('/').to_string();
        }
        if let Some((base_id, _)) = node_id.rsplit_once(":gpu") {
            if let Some(url) = self.peer_base_urls.get(base_id).filter(|s| !s.trim().is_empty()) {
                return url.trim_end_matches('/').to_string();
            }
        }
        fallback.trim_end_matches('/').to_string()
    }
}

fn default_eval_offload_task_kinds() -> Vec<String> {
    vec![
        "anchor_eval".to_string(),
        "fresh_eval".to_string(),
        "blind_audit_eval".to_string(),
        "grpo_rollout".to_string(),
        "dpo_scoring".to_string(),
        "dataset_scoring".to_string(),
    ]
}

fn preferred_delta_format_for_node(node: &ClusterNodeCapability, async_replica: bool) -> String {
    if !async_replica && node.link_class.is_wired() {
        return "safetensors".to_string();
    }
    if node.supported_delta_formats.is_empty()
        || node
            .supported_delta_formats
            .iter()
            .any(|f| f.eq_ignore_ascii_case("safetensors+zstd"))
    {
        "safetensors+zstd".to_string()
    } else {
        "safetensors".to_string()
    }
}

/// Backward-compatible wrapper around `plan_training_round_with_options`.
#[allow(clippy::too_many_arguments)]
pub fn plan_training_round(
    session_id: &str,
    round: u32,
    coordinator_base_url: &str,
    nodes: &[ClusterNodeCapability],
    model: &ModelArchitectureSpec,
    lora_r: u32,
    lora_alpha: u32,
    target_modules: Vec<String>,
    max_seq_len: u32,
    target_effective_batch: u32,
    sync_every_steps: u32,
    total_samples: u64,
    ema_steps_per_sec: &BTreeMap<String, f64>,
) -> TrainingRoundPlan {
    plan_training_round_with_options(
        session_id,
        round,
        coordinator_base_url,
        nodes,
        model,
        lora_r,
        lora_alpha,
        target_modules,
        max_seq_len,
        target_effective_batch,
        sync_every_steps,
        total_samples,
        ema_steps_per_sec,
        &RoundPlanOptions::default(),
    )
}

/// Generalized multi-PC + multi-PCIe + CPU/RAM training round planner:
/// - Enumerates every discrete GPU slot and CPU+RAM-only Tier-3 helper.
/// - Two-pass `effective_lora_r = min(requested_r, min_i max_safe_lora_r_i)`.
/// - Cohort-calibrated prior `kappa = median(s_m / w_m)` with 35% cold-join share cap.
/// - Hamilton `H_i >= 1` (`S_target = max(S_target, |T|)`) aligned to `H_i * B_eff`.
/// - Supports `PipelineModelParallel` (1F1B asymmetric `layers_per_stage`) for `Sft` when
///   explicitly requested or automatically when pooling VRAM eliminates CPU/SSD offload.
#[allow(clippy::too_many_arguments)]
pub fn plan_training_round_with_options(
    session_id: &str,
    round: u32,
    coordinator_base_url: &str,
    nodes: &[ClusterNodeCapability],
    model: &ModelArchitectureSpec,
    lora_r: u32,
    lora_alpha: u32,
    target_modules: Vec<String>,
    max_seq_len: u32,
    target_effective_batch: u32,
    sync_every_steps: u32,
    total_samples: u64,
    ema_steps_per_sec: &BTreeMap<String, f64>,
    opts: &RoundPlanOptions,
) -> TrainingRoundPlan {
    let expanded_nodes = expand_discrete_compute_devices(nodes);
    let shared_modules = if target_modules.is_empty() {
        if model.num_experts > 1 {
            vec![r".*\.(self_attn\.(q|k|v|o)_proj|linear_attn\.out_proj|mlp\.shared_expert\.(gate|up|down)_proj)$".to_string()]
        } else {
            default_lora_target_modules()
        }
    } else {
        target_modules
    };
    let req_r = lora_r.max(4);
    let req_seq = max_seq_len.clamp(512, 8192);
    let eff_batch = target_effective_batch.max(1);

    // Pass 1: classify each device to compute `max_safe_lora_r_i`.
    let pass1_fits: Vec<NodeTrainingFit> = expanded_nodes
        .iter()
        .map(|n| {
            classify_node_training_fit_inner(
                n,
                model,
                req_r,
                req_seq,
                eff_batch,
                opts.demotions.get(&n.node_id),
                is_warm_training_node(&n.node_id, &opts.warm_training_nodes),
            )
        })
        .collect();

    // Existing-Core Rank Protection (Invariant #0 Rule 3):
    // Compute wired core's minimum safe LoRA rank first so a tiny Wi-Fi/secondary GPU with
    // `max_safe_lora_r < (wired_min_r / 2).max(4)` is demoted to Tier-3 EvalOffload instead
    // of collapsing the existing wired core's `lora_r`.
    let wired_min_r = expanded_nodes
        .iter()
        .zip(pass1_fits.iter())
        .filter(|(n, f)| {
            is_wired_core_eligible(n)
                && !is_cold_loading_node(n)
                && !opts.guard_standby_nodes.contains_key(&n.node_id)
                && matches!(f.tier, TrainingTier::FullGpu | TrainingTier::CpuOffload)
        })
        .map(|(_, f)| f.max_safe_lora_r.max(4))
        .min();
    let rank_protect_floor = wired_min_r.map(|r| (r / 2).max(4));
    let mut rank_demoted_nodes: BTreeSet<String> = BTreeSet::new();
    let mut auto_rerouted_reasons: BTreeMap<String, String> = BTreeMap::new();

    for (n, f) in expanded_nodes.iter().zip(pass1_fits.iter()) {
        if !is_local_coordinator_node(n) {
            if let Some(reason) = opts.guard_standby_nodes.get(&n.node_id) {
                auto_rerouted_reasons.insert(n.node_id.clone(), reason.clone());
                continue;
            }
            if let Some((_, reason)) = opts.guard_coupling_overrides.get(&n.node_id) {
                auto_rerouted_reasons.insert(n.node_id.clone(), reason.clone());
            }
        }
        if let Some(floor_r) = rank_protect_floor {
            if !is_local_coordinator_node(n)
                && n.vram_total_mb >= 3500
                && matches!(
                    f.tier,
                    TrainingTier::FullGpu | TrainingTier::CpuOffload | TrainingTier::EvalOffload
                )
                && f.max_safe_lora_r > 0
                && f.max_safe_lora_r < floor_r
            {
                rank_demoted_nodes.insert(n.node_id.clone());
                auto_rerouted_reasons.insert(
                    n.node_id.clone(),
                    format!(
                        "rank_protection_demoted_to_eval_offload (max_safe_lora_r={} < floor={})",
                        f.max_safe_lora_r, floor_r
                    ),
                );
            }
        }
    }

    let shared_r = if let Some(w_min_r) = wired_min_r {
        // Protect wired core rank: adding a weaker extra GPU never lowers wired core lora_r.
        req_r.min(w_min_r).max(4)
    } else {
        let min_safe_r = pass1_fits
            .iter()
            .filter(|f| matches!(f.tier, TrainingTier::FullGpu | TrainingTier::CpuOffload))
            .map(|f| f.max_safe_lora_r.max(4))
            .min()
            .unwrap_or(req_r);
        req_r.min(min_safe_r).max(4)
    };
    let shared_alpha = if lora_alpha == 0 {
        shared_r.saturating_mul(2)
    } else if shared_r < req_r {
        ((lora_alpha as f64) * (shared_r as f64 / req_r as f64))
            .round()
            .max(1.0) as u32
    } else {
        lora_alpha
    };

    // Pass 2: re-plan fits with the unified safe LoRA rank, applying rank-protection and guard demotions.
    let mut fits: Vec<NodeTrainingFit> = expanded_nodes
        .iter()
        .map(|n| {
            let mut fit = classify_node_training_fit_inner(
                n,
                model,
                shared_r,
                req_seq,
                eff_batch,
                opts.demotions.get(&n.node_id),
                is_warm_training_node(&n.node_id, &opts.warm_training_nodes),
            );
            if !is_local_coordinator_node(n) && opts.guard_standby_nodes.contains_key(&n.node_id) {
                fit.tier = TrainingTier::SoloExcluded;
                fit.initial_throughput_weight = 0.0;
                fit.reason = opts.guard_standby_nodes[&n.node_id].clone();
            } else if !is_local_coordinator_node(n) && is_artifact_syncing_node(n) {
                fit.tier = TrainingTier::SoloExcluded;
                fit.initial_throughput_weight = 0.0;
                fit.reason = format!("cold_sync_excluded_from_sync_barrier ({:?})", n.worker_phase);
                auto_rerouted_reasons
                    .entry(n.node_id.clone())
                    .or_insert_with(|| fit.reason.clone());
            } else if !is_local_coordinator_node(n)
                && (rank_demoted_nodes.contains(&n.node_id)
                    || opts
                        .guard_coupling_overrides
                        .get(&n.node_id)
                        .is_some_and(|(c, _)| *c == SyncCoupling::Tier3Offload))
            {
                fit.tier = TrainingTier::EvalOffload;
                fit.batch_size = 0;
                fit.grad_accum_steps = 0;
                fit.max_seq_len = 0;
                fit.offload_layers = 0;
                fit.offload_embedding = false;
                fit.initial_throughput_weight = 0.0;
                if let Some(r) = auto_rerouted_reasons.get(&n.node_id) {
                    fit.reason = r.clone();
                }
            }
            fit
        })
        .collect();

    // Partition active GPU candidates strictly into wired vs Wi-Fi cohorts (removing the L1407 bug).
    let train_method = opts
        .recipe
        .as_ref()
        .map(|r| r.train_method)
        .unwrap_or(TrainMethod::Sft);
    let gpu_candidates: Vec<(&ClusterNodeCapability, &NodeTrainingFit)> = expanded_nodes
        .iter()
        .zip(fits.iter())
        .filter(|(n, f)| {
            n.contribute_hardware
                && n.online
                && n.training_venv_ready
                && n.vram_total_mb >= 3500
                && !matches!(f.tier, TrainingTier::SoloExcluded | TrainingTier::EvalOffload)
                && (is_local_coordinator_node(n) || !is_artifact_syncing_node(n))
                && (is_local_coordinator_node(n) || !opts.guard_standby_nodes.contains_key(&n.node_id))
                && opts
                    .demotions
                    .get(&n.node_id)
                    .is_none_or(|d| d.stage != DemotionStage::EvalOffload)
        })
        .collect();

    let (wired_gpu_candidates, wifi_gpu_candidates): (Vec<_>, Vec<_>) = gpu_candidates
        .iter()
        .copied()
        .partition(|(n, _)| {
            is_local_coordinator_node(n)
                || (is_wired_core_eligible(n)
                    && !is_cold_loading_node(n)
                    && !opts
                        .guard_coupling_overrides
                        .get(&n.node_id)
                        .is_some_and(|(c, _)| *c != SyncCoupling::SynchronousWired))
        });

    let wired_any_offload_needed = wired_gpu_candidates
        .iter()
        .any(|(_, f)| !matches!(f.tier, TrainingTier::FullGpu));
    let est_full_b1 = estimate_training_memory_mb(model, 1, req_seq.min(1536), shared_r, true);
    let wired_pooled_vram_mb: f64 = wired_gpu_candidates
        .iter()
        .map(|(n, _)| {
            effective_usable_vram_mb(n, is_warm_training_node(&n.node_id, &opts.warm_training_nodes))
        })
        .sum();
    let wired_pipeline_eliminates_offload = wired_gpu_candidates.len() >= 2
        && wired_any_offload_needed
        && wired_pooled_vram_mb >= est_full_b1.total_full_gpu_mb * 0.95;

    // Decide whether the wired core uses 1F1B Pipeline Model Parallelism (NEVER admitting Wi-Fi!).
    let want_wired_pipeline = if train_method != TrainMethod::Sft || wired_gpu_candidates.len() < 2 {
        false
    } else {
        match opts.parallelism_mode {
            ParallelismMode::PipelineModelParallel => true,
            ParallelismMode::Hybrid => opts.pipeline_stage0_supported || wired_pipeline_eliminates_offload || wired_gpu_candidates.len() >= 2,
            ParallelismMode::DataParallel => false,
            ParallelismMode::Auto => {
                opts.pipeline_stage0_supported && wired_pipeline_eliminates_offload
            }
        }
    };

    // Monotonic 1F1B Admission Shield (Invariant #0):
    // Select the optimal wired 1F1B ring subset so adding a slow/tiny wired GPU never reduces
    // pipeline throughput below S(H). Any excluded slow wired GPU routes to non-blocking BoundedAsync!
    let mut wired_1f1b_ring: Vec<(&ClusterNodeCapability, &NodeTrainingFit)> = Vec::new();
    let mut decoupled_from_1f1b: BTreeSet<String> = BTreeSet::new();
    let mut pipeline_plan: Option<WiredPipeline1F1B> = None;

    if want_wired_pipeline {
        let mut ordered_wired = wired_gpu_candidates.clone();
        ordered_wired.sort_by(|(a, _), (b, _)| {
            is_local_coordinator_node(b)
                .cmp(&is_local_coordinator_node(a))
                .then_with(|| {
                    let sa = estimate_node_compute_speed(a, model, &opts.scoped_ema, ema_steps_per_sec);
                    let sb = estimate_node_compute_speed(b, model, &opts.scoped_ema, ema_steps_per_sec);
                    sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
                })
        });

        let coord_solo_fits = ordered_wired
            .first()
            .is_some_and(|(_, f)| f.tier == TrainingTier::FullGpu);
        let master_addr = resolve_pipeline_master_addr(
            opts.master_addr.as_deref(),
            &ordered_wired,
            coordinator_base_url,
        );
        let master_port = opts.master_port.unwrap_or(DEFAULT_PIPELINE_MASTER_PORT);

        if ordered_wired.len() == 2 && coord_solo_fits {
            // Check if splitting into 2-stage 1F1B would actually slow down the solo-capable coordinator.
            let c0 = ordered_wired[0].0;
            let c1 = ordered_wired[1].0;
            let s0 = estimate_node_compute_speed(c0, model, &opts.scoped_ema, ema_steps_per_sec).max(0.05);
            let solo_time = (model.num_layers.max(1) as f64) / s0;
            let cand_caps = [c0, c1];
            if let Ok(cand_pp) = WiredPipeline1F1B::try_new(
                &cand_caps,
                model,
                &master_addr,
                master_port,
                0,
                &opts.warm_training_nodes,
                &opts.scoped_ema,
                ema_steps_per_sec,
            ) {
                let pp_time = predicted_pipeline_bottleneck_time(
                    &cand_pp.stages,
                    &cand_caps,
                    model,
                    &opts.scoped_ema,
                    ema_steps_per_sec,
                );
                if pp_time >= solo_time {
                    // Adding slow wired peer c1 into 1F1B would slow training below solo!
                    // Keep c0 at 100% speed and decouple c1 to non-blocking BoundedAsync!
                    decoupled_from_1f1b.insert(c1.node_id.clone());
                    auto_rerouted_reasons.insert(
                        c1.node_id.clone(),
                        "monotonic_1f1b_slow_peer_decoupled_async (2-stage 1F1B slower than solo core)".to_string(),
                    );
                } else {
                    wired_1f1b_ring = ordered_wired;
                    pipeline_plan = Some(cand_pp);
                }
            }
        } else if ordered_wired.len() >= 2 {
            // Build minimal VRAM-sufficient fast wired ring, then only admit extra wired peers
            // if they strictly reduce pipeline bottleneck time.
            let mut ring: Vec<(&ClusterNodeCapability, &NodeTrainingFit)> = Vec::new();
            let mut ring_vram = 0.0_f64;
            let mut current_time = f64::INFINITY;
            for (cand_n, cand_f) in ordered_wired {
                let cand_vram = effective_usable_vram_mb(
                    cand_n,
                    is_warm_training_node(&cand_n.node_id, &opts.warm_training_nodes),
                );
                if ring.len() < 2 || ring_vram < est_full_b1.total_full_gpu_mb * 0.95 {
                    ring.push((cand_n, cand_f));
                    ring_vram += cand_vram;
                    if ring.len() >= 2 {
                        let caps: Vec<&ClusterNodeCapability> = ring.iter().map(|(n, _)| *n).collect();
                        if let Ok(pp) = WiredPipeline1F1B::try_new(
                            &caps,
                            model,
                            &master_addr,
                            master_port,
                            0,
                            &opts.warm_training_nodes,
                            &opts.scoped_ema,
                            ema_steps_per_sec,
                        ) {
                            current_time = predicted_pipeline_bottleneck_time(
                                &pp.stages,
                                &caps,
                                model,
                                &opts.scoped_ema,
                                ema_steps_per_sec,
                            );
                        }
                    }
                } else {
                    let mut trial = ring.clone();
                    trial.push((cand_n, cand_f));
                    let caps: Vec<&ClusterNodeCapability> = trial.iter().map(|(n, _)| *n).collect();
                    let trial_time = WiredPipeline1F1B::try_new(
                        &caps,
                        model,
                        &master_addr,
                        master_port,
                        0,
                        &opts.warm_training_nodes,
                        &opts.scoped_ema,
                        ema_steps_per_sec,
                    )
                    .map(|pp| {
                        predicted_pipeline_bottleneck_time(
                            &pp.stages,
                            &caps,
                            model,
                            &opts.scoped_ema,
                            ema_steps_per_sec,
                        )
                    })
                    .unwrap_or(f64::INFINITY);
                    if trial_time < current_time {
                        ring = trial;
                        ring_vram += cand_vram;
                        current_time = trial_time;
                    } else {
                        decoupled_from_1f1b.insert(cand_n.node_id.clone());
                        auto_rerouted_reasons.insert(
                            cand_n.node_id.clone(),
                            "monotonic_1f1b_bottleneck_decoupled_async (would bottleneck wired 1F1B ring)".to_string(),
                        );
                    }
                }
            }
            let ring_caps: Vec<&ClusterNodeCapability> = ring.iter().map(|(n, _)| *n).collect();
            if let Ok(pp) = WiredPipeline1F1B::try_new(
                &ring_caps,
                model,
                &master_addr,
                master_port,
                0,
                &opts.warm_training_nodes,
                &opts.scoped_ema,
                ema_steps_per_sec,
            ) {
                wired_1f1b_ring = ring;
                pipeline_plan = Some(pp);
            }
        }
    }

    // --- Branch 1: Wired 1F1B Pipeline Core (optionally Hybrid with Wi-Fi / decoupled Async Replicas) ---
    if let Some(wired_pp) = pipeline_plan {
        let stages = wired_pp.stages;
        let stage_node_ids: BTreeSet<String> = stages.iter().map(|s| s.node_id.clone()).collect();
        let stage0_node_id = stages
            .first()
            .map(|s| s.node_id.clone())
            .unwrap_or_default();

        // Extract immutable metrics from wired/wifi candidate slices before mutating `fits`.
        let had_wifi_gpu_candidates = !wifi_gpu_candidates.is_empty();
        let mut wired_island_weight: f64 = wired_1f1b_ring
            .iter()
            .map(|(n, f)| {
                let key = ThroughputMetricKey::new(&n.node_id, &model.model_digest, f.tier);
                opts.scoped_ema
                    .get(&key)
                    .map(|e| e.ema_samples_per_sec)
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .or_else(|| ema_steps_per_sec.get(&n.node_id).copied().filter(|v| v.is_finite() && *v > 0.0))
                    .unwrap_or_else(|| f.initial_throughput_weight.max(0.25))
            })
            .sum();
        if wired_island_weight <= 0.0 {
            wired_island_weight = 1.0;
        }
        let wired_measured = wired_1f1b_ring.first().is_some_and(|(s0_node, s0_fit)| {
            let k0 = ThroughputMetricKey::new(&s0_node.node_id, &model.model_digest, s0_fit.tier);
            opts.scoped_ema.contains_key(&k0) || ema_steps_per_sec.contains_key(&s0_node.node_id)
        });

        // Collect eligible async replicas alongside the wired 1F1B ring (Wi-Fi GPUs + decoupled wired GPUs).
        let mut async_replica_indices: Vec<usize> = Vec::new();
        for (idx, (node, fit)) in expanded_nodes.iter().zip(fits.iter_mut()).enumerate() {
            if stage_node_ids.contains(&node.node_id) {
                continue;
            }
            if !matches!(fit.tier, TrainingTier::FullGpu | TrainingTier::CpuOffload) {
                continue;
            }
            let eff_bw = node
                .measured_goodput_mbps
                .unwrap_or(node.estimated_bandwidth_mbps);
            let wifi_link_too_slow = !is_wired_core_eligible(node) && eff_bw > 0.0 && eff_bw < 15.0;
            if wifi_link_too_slow {
                fit.tier = TrainingTier::EvalOffload;
                fit.batch_size = 0;
                fit.grad_accum_steps = 0;
                fit.max_seq_len = 0;
                fit.offload_layers = 0;
                fit.offload_embedding = false;
                fit.initial_throughput_weight = 0.0;
                let reason = format!(
                    "wifi_goodput_under_15mbps_tier3_offload ({eff_bw:.1} Mbps)"
                );
                fit.reason = reason.clone();
                auto_rerouted_reasons.insert(node.node_id.clone(), reason);
            } else {
                async_replica_indices.push(idx);
                if is_cold_loading_node(node) {
                    auto_rerouted_reasons.entry(node.node_id.clone()).or_insert_with(|| {
                        "cold_warmup_non_blocking_async_until_warm_ready".to_string()
                    });
                }
            }
        }

        let has_async_replicas = !async_replica_indices.is_empty();
        let has_eval_offload = fits.iter().any(|f| f.tier == TrainingTier::EvalOffload);
        let effective_mode = if has_async_replicas
            || (opts.parallelism_mode == ParallelismMode::Hybrid && (has_eval_offload || had_wifi_gpu_candidates))
        {
            ParallelismMode::Hybrid
        } else {
            ParallelismMode::PipelineModelParallel
        };

        // Compute disjoint sample budgets across Stage-0 (wired 1F1B island) + all async replicas.
        let mut data_consumer_weights: Vec<f64> = vec![wired_island_weight];
        let mut async_weight_sources: Vec<&'static str> = Vec::with_capacity(async_replica_indices.len());
        for &a_idx in &async_replica_indices {
            let a_node = &expanded_nodes[a_idx];
            let a_fit = &fits[a_idx];
            let key = ThroughputMetricKey::new(&a_node.node_id, &model.model_digest, a_fit.tier);
            if let Some(e) = opts.scoped_ema.get(&key).filter(|e| e.ema_samples_per_sec > 0.0) {
                data_consumer_weights.push(e.ema_samples_per_sec);
                async_weight_sources.push("ema");
            } else if let Some(&s) = ema_steps_per_sec.get(&a_node.node_id).filter(|&&v| v > 0.0) {
                data_consumer_weights.push(s);
                async_weight_sources.push("ema");
            } else {
                let mut w = a_fit.initial_throughput_weight.max(0.15);
                if wired_measured {
                    // Apply 35% cold-join share cap for uncalibrated async peers
                    let cap_w = wired_island_weight * (COLD_JOIN_MAX_SHARE / (1.0 - COLD_JOIN_MAX_SHARE));
                    w = w.min(cap_w);
                    async_weight_sources.push("cold_cap");
                } else {
                    async_weight_sources.push("prior");
                }
                data_consumer_weights.push(w);
            }
        }

        let consumer_count = data_consumer_weights.len();
        let total_consumer_weight: f64 = data_consumer_weights.iter().sum::<f64>().max(1e-6);
        let raw_target_steps = ((total_samples as f64) / (eff_batch as f64)).round() as u32;
        let target_steps = raw_target_steps.max(consumer_count as u32);
        let consumer_steps = if has_async_replicas {
            hamilton_apportion_steps(&data_consumer_weights, target_steps)
        } else {
            vec![(total_samples.div_ceil(eff_batch as u64)).max(1) as u32]
        };

        let mut sample_cursor: u64 = 0;
        let stage0_steps = consumer_steps[0];
        let stage0_samples = if has_async_replicas {
            (stage0_steps as u64).saturating_mul(eff_batch as u64)
        } else {
            total_samples
        };
        let stage0_ratio = if has_async_replicas {
            data_consumer_weights[0] / total_consumer_weight
        } else {
            1.0
        };
        sample_cursor = sample_cursor.saturating_add(stage0_samples);

        let mut async_alloc_by_idx: BTreeMap<usize, (u64, u64, u32, f64, f64, &'static str)> = BTreeMap::new();
        for (pos, &a_idx) in async_replica_indices.iter().enumerate() {
            let steps = consumer_steps[pos + 1].max(1);
            let count = (steps as u64).saturating_mul(eff_batch as u64);
            let start = sample_cursor;
            sample_cursor = sample_cursor.saturating_add(count);
            let w = data_consumer_weights[pos + 1];
            let ratio = w / total_consumer_weight;
            async_alloc_by_idx.insert(a_idx, (start, count, steps, w, ratio, async_weight_sources[pos]));
        }

        let mut participants = Vec::with_capacity(expanded_nodes.len());
        for (idx, (node, fit)) in expanded_nodes.iter().zip(fits).enumerate() {
            let peer_coord_url = opts.coordinator_url_for(&node.node_id, coordinator_base_url);
            let reroute_reason = auto_rerouted_reasons.get(&node.node_id).cloned();
            if let Some(sp) = stages.iter().find(|s| s.node_id == node.node_id).cloned() {
                let is_stage0 = node.node_id == stage0_node_id;
                let shard_url = format!(
                    "{}/oflo/cluster/train/rounds/{}/shard/{}",
                    peer_coord_url, round, node.node_id
                );
                let work_unit = WorkUnitSpec::TrainPipelineStage {
                    session_id: session_id.to_string(),
                    round,
                    base_model_tag: model.model_tag.clone(),
                    base_model_digest: model.model_digest.clone(),
                    lora_r: shared_r,
                    lora_alpha: shared_alpha,
                    target_modules: shared_modules.clone(),
                    batch_size: 1,
                    grad_accum_steps: eff_batch,
                    max_seq_len: fit.max_seq_len.max(1024),
                    stage_plan: sp,
                    recipe: opts.recipe.clone(),
                    base_checkpoint_round: opts.base_checkpoint_round,
                    base_checkpoint_sha256: opts.base_checkpoint_sha256.clone(),
                    shard_url: Some(shard_url),
                    coordinator_base_url: Some(peer_coord_url),
                };
                participants.push(PlannedRoundParticipant {
                    node_id: node.node_id.clone(),
                    fit: NodeTrainingFit {
                        max_safe_lora_r: shared_r,
                        ..fit
                    },
                    throughput_weight: if is_stage0 { wired_island_weight } else { 1.0 },
                    shard_ratio: if is_stage0 { stage0_ratio } else { 0.0 },
                    sample_start: 0,
                    sample_count: if is_stage0 { stage0_samples } else { 0 },
                    assigned_steps: stage0_steps,
                    max_safe_lora_r: shared_r,
                    allow_disk_offload: node.disk_offload_allowed || node.free_disk_gb >= 20.0,
                    effective_samples_per_sec: if is_stage0 { wired_island_weight } else { 1.0 },
                    weight_source: "pipeline_stage".to_string(),
                    gpu_device_index: node.gpu_device_index,
                    sync_coupling: SyncCoupling::SynchronousWired,
                    is_async_replica: false,
                    auto_rerouted_reason: None,
                    work_unit,
                });
            } else if let Some(&(start, count, steps, w, ratio, src)) = async_alloc_by_idx.get(&idx) {
                let shard_url = format!(
                    "{}/oflo/cluster/train/rounds/{}/shard/{}",
                    peer_coord_url, round, node.node_id
                );
                let delta_fmt = preferred_delta_format_for_node(node, true);
                let work_unit = WorkUnitSpec::TrainShard {
                    session_id: session_id.to_string(),
                    round,
                    tier: fit.tier,
                    base_model_tag: model.model_tag.clone(),
                    base_model_digest: model.model_digest.clone(),
                    lora_r: shared_r,
                    lora_alpha: shared_alpha,
                    target_modules: shared_modules.clone(),
                    batch_size: fit.batch_size.max(1),
                    grad_accum_steps: fit.grad_accum_steps.max(1),
                    max_seq_len: fit.max_seq_len.max(512),
                    offload_layers: fit.offload_layers,
                    offload_embedding: fit.offload_embedding,
                    sync_every_steps: sync_every_steps.max(1),
                    shard_url,
                    recipe: opts.recipe.clone(),
                    base_checkpoint_round: opts.base_checkpoint_round,
                    base_checkpoint_sha256: opts.base_checkpoint_sha256.clone(),
                    assigned_steps: Some(steps),
                    allow_disk_offload: fit.allow_disk_offload,
                    gpu_device_index: fit.gpu_device_index,
                    max_seq_len_cap: fit.max_seq_len_cap,
                    weight_source: Some(src.to_string()),
                    sync_coupling: SyncCoupling::BoundedAsyncWifi,
                    async_replica: true,
                    max_staleness: Some(DEFAULT_MAX_ASYNC_STALENESS),
                    preferred_delta_format: Some(delta_fmt),
                    overlap_upload: true,
                    coordinator_base_url: Some(peer_coord_url),
                };
                participants.push(PlannedRoundParticipant {
                    node_id: node.node_id.clone(),
                    fit: NodeTrainingFit {
                        max_safe_lora_r: shared_r,
                        ..fit
                    },
                    throughput_weight: w,
                    shard_ratio: ratio,
                    sample_start: start,
                    sample_count: count,
                    assigned_steps: steps,
                    max_safe_lora_r: shared_r,
                    allow_disk_offload: node.disk_offload_allowed || node.free_disk_gb >= 20.0,
                    effective_samples_per_sec: w,
                    weight_source: src.to_string(),
                    gpu_device_index: node.gpu_device_index,
                    sync_coupling: SyncCoupling::BoundedAsyncWifi,
                    is_async_replica: true,
                    auto_rerouted_reason: reroute_reason,
                    work_unit,
                });
            } else if fit.tier == TrainingTier::EvalOffload {
                let work_unit = WorkUnitSpec::TrainEvalOffload {
                    session_id: session_id.to_string(),
                    round,
                    base_model_tag: model.model_tag.clone(),
                    base_model_digest: model.model_digest.clone(),
                    task_kinds: default_eval_offload_task_kinds(),
                    checkpoint_round: opts.base_checkpoint_round,
                    checkpoint_sha256: opts.base_checkpoint_sha256.clone(),
                    gpu_device_index: node.gpu_device_index,
                    coordinator_base_url: Some(peer_coord_url),
                };
                participants.push(PlannedRoundParticipant {
                    node_id: node.node_id.clone(),
                    fit,
                    throughput_weight: 0.0,
                    shard_ratio: 0.0,
                    sample_start: 0,
                    sample_count: 0,
                    assigned_steps: 0,
                    max_safe_lora_r: 0,
                    allow_disk_offload: false,
                    effective_samples_per_sec: 0.0,
                    weight_source: "eval_offload".to_string(),
                    gpu_device_index: node.gpu_device_index,
                    sync_coupling: SyncCoupling::Tier3Offload,
                    is_async_replica: false,
                    auto_rerouted_reason: reroute_reason,
                    work_unit,
                });
            } else {
                participants.push(PlannedRoundParticipant {
                    node_id: node.node_id.clone(),
                    fit,
                    throughput_weight: 0.0,
                    shard_ratio: 0.0,
                    sample_start: 0,
                    sample_count: 0,
                    assigned_steps: 0,
                    max_safe_lora_r: 0,
                    allow_disk_offload: false,
                    effective_samples_per_sec: 0.0,
                    weight_source: "excluded".to_string(),
                    gpu_device_index: node.gpu_device_index,
                    sync_coupling: SyncCoupling::Tier3Offload,
                    is_async_replica: false,
                    auto_rerouted_reason: reroute_reason,
                    work_unit: WorkUnitSpec::Standby,
                });
            }
        }
        return TrainingRoundPlan {
            session_id: session_id.to_string(),
            round,
            solo_mode: false,
            lora_r: shared_r,
            lora_alpha: shared_alpha,
            target_modules: shared_modules,
            sync_every_steps: sync_every_steps.max(1),
            total_samples: sample_cursor.max(total_samples),
            parallelism_mode: effective_mode,
            pipeline_stages: stages,
            recipe: opts.recipe.clone(),
            participants,
        };
    }

    // --- Branch 2: Data Parallelism (DiLoCo) / Hybrid DiLoCo + Monotonic Straggler Shield ---
    let mut ratios_for_kappa: Vec<f64> = Vec::new();
    let mut measured_per_idx: Vec<Option<f64>> = Vec::with_capacity(fits.len());
    let any_scoped_ema = fits.iter().any(|fit| {
        if !matches!(fit.tier, TrainingTier::FullGpu | TrainingTier::CpuOffload) {
            return false;
        }
        let key = ThroughputMetricKey::new(&fit.node_id, &model.model_digest, fit.tier);
        opts.scoped_ema
            .get(&key)
            .map(|e| e.ema_samples_per_sec)
            .is_some_and(|v| v.is_finite() && v > 0.0)
    });
    for fit in &fits {
        if !matches!(fit.tier, TrainingTier::FullGpu | TrainingTier::CpuOffload) {
            measured_per_idx.push(None);
            continue;
        }
        let key = ThroughputMetricKey::new(&fit.node_id, &model.model_digest, fit.tier);
        let scoped = opts
            .scoped_ema
            .get(&key)
            .map(|e| e.ema_samples_per_sec)
            .filter(|&v| v.is_finite() && v > 0.0);
        // Never mix legacy `ema_steps_per_sec` (steps/s) with `scoped_ema` (samples/s).
        let legacy = if any_scoped_ema {
            None
        } else {
            ema_steps_per_sec
                .get(&fit.node_id)
                .copied()
                .filter(|&v| v.is_finite() && v > 0.0)
        };
        let meas = scoped
            .or(legacy)
            .map(|v| v.clamp(MIN_EMA_SAMPLES_PER_SEC, MAX_EMA_SAMPLES_PER_SEC));
        if let Some(s_m) = meas {
            let w_m = fit.initial_throughput_weight.max(0.05);
            ratios_for_kappa.push(s_m / w_m);
        }
        measured_per_idx.push(meas);
    }
    let kappa = median_f64(&mut ratios_for_kappa);

    let mut weights: Vec<f64> = Vec::with_capacity(fits.len());
    let mut weight_sources: Vec<&'static str> = Vec::with_capacity(fits.len());
    let mut active_indices: Vec<usize> = Vec::new();
    let mut measured_sum = 0.0f64;
    let mut cold_indices: Vec<usize> = Vec::new();

    for (idx, fit) in fits.iter().enumerate() {
        match fit.tier {
            TrainingTier::FullGpu | TrainingTier::CpuOffload => {
                active_indices.push(idx);
                if let Some(s_m) = measured_per_idx[idx] {
                    weights.push(s_m);
                    weight_sources.push("ema");
                    measured_sum += s_m;
                } else if let Some(k) = kappa {
                    let est = (k * fit.initial_throughput_weight.max(0.1))
                        .clamp(MIN_EMA_SAMPLES_PER_SEC, MAX_EMA_SAMPLES_PER_SEC);
                    weights.push(est);
                    weight_sources.push("cohort_prior");
                    let is_server = expanded_nodes
                        .get(idx)
                        .is_some_and(|n| n.role.eq_ignore_ascii_case("server"));
                    if !is_server {
                        cold_indices.push(idx);
                    }
                } else {
                    weights.push(fit.initial_throughput_weight.max(0.1));
                    weight_sources.push("prior");
                }
            }
            TrainingTier::EvalOffload => {
                weights.push(0.0);
                weight_sources.push("eval_offload");
            }
            TrainingTier::SoloExcluded => {
                weights.push(0.0);
                weight_sources.push("excluded");
            }
        }
    }

    // Apply 35% cold-join share cap when calibrated peers exist.
    if measured_sum > 0.0 && !cold_indices.is_empty() {
        let cold_cap_total = (measured_sum * (COLD_JOIN_MAX_SHARE / (1.0 - COLD_JOIN_MAX_SHARE)))
            .max(MIN_EMA_SAMPLES_PER_SEC);
        let cold_sum: f64 = cold_indices.iter().map(|&i| weights[i]).sum();
        if cold_sum > cold_cap_total {
            let scale = cold_cap_total / cold_sum;
            for &i in &cold_indices {
                weights[i] *= scale;
                weight_sources[i] = "cold_cap";
            }
        }
    }

    // Determine initial SyncCoupling per active node & apply Mode-Agnostic Monotonic Straggler Shield:
    // Any Wi-Fi peer, cold-warmup peer, guard-stepped-down peer, OR slower wired peer whose minimum
    // viable step time exceeds 1.05 * T_core is automatically decoupled to non-blocking BoundedAsync
    // (or Tier3Offload if it cannot finish even 1 step within tau <= 2).
    let mut node_couplings: Vec<SyncCoupling> = vec![SyncCoupling::Tier3Offload; fits.len()];
    let mut core_speed_sum = 0.0_f64;
    let mut fastest_core_speed = 0.0_f64;
    for &idx in &active_indices {
        let n = &expanded_nodes[idx];
        if is_local_coordinator_node(n)
            || (is_wired_core_eligible(n)
                && !is_cold_loading_node(n)
                && !decoupled_from_1f1b.contains(&n.node_id)
                && !opts
                    .guard_coupling_overrides
                    .get(&n.node_id)
                    .is_some_and(|(c, _)| *c != SyncCoupling::SynchronousWired))
        {
            node_couplings[idx] = SyncCoupling::SynchronousWired;
            if is_local_coordinator_node(n) || weights[idx] >= fastest_core_speed * 0.25 {
                core_speed_sum += weights[idx];
                fastest_core_speed = fastest_core_speed.max(weights[idx]);
            }
        } else {
            node_couplings[idx] = SyncCoupling::BoundedAsyncWifi;
            if is_cold_loading_node(n) {
                auto_rerouted_reasons.entry(n.node_id.clone()).or_insert_with(|| {
                    "cold_warmup_non_blocking_async_until_warm_ready".to_string()
                });
            }
        }
    }

    // Evaluate T_peer_min vs T_core_round for straggler decoupling.
    let target_round_steps_est = ((total_samples as f64) / (eff_batch as f64)).max(1.0);
    let est_core_round_time = if core_speed_sum > 0.0 {
        (target_round_steps_est * (eff_batch as f64)) / core_speed_sum
    } else {
        0.0
    };
    let mut tier3_promoted_indices: BTreeSet<usize> = BTreeSet::new();
    if est_core_round_time > 0.0 && active_indices.len() >= 2 {
        for &idx in &active_indices {
            let n = &expanded_nodes[idx];
            if is_local_coordinator_node(n) {
                continue;
            }
            let s_peer = weights[idx].max(MIN_EMA_SAMPLES_PER_SEC);
            let t_peer_min = (eff_batch as f64) / s_peer;
            // Core time excluding this peer's 1 step
            let core_samples_without = total_samples.saturating_sub(eff_batch as u64).max(eff_batch as u64) as f64;
            let other_core_speed = (core_speed_sum - if node_couplings[idx] == SyncCoupling::SynchronousWired { s_peer } else { 0.0 })
                .max(fastest_core_speed)
                .max(MIN_EMA_SAMPLES_PER_SEC);
            let t_core_without = core_samples_without / other_core_speed;

            let eff_bw = n.measured_goodput_mbps.unwrap_or(n.estimated_bandwidth_mbps);
            let wifi_bw_too_low = !is_wired_core_eligible(n) && eff_bw > 0.0 && eff_bw < 15.0;

            if wifi_bw_too_low || t_peer_min > ((DEFAULT_MAX_ASYNC_STALENESS + 1) as f64) * t_core_without * 1.05 {
                // Too slow to finish even 1 step within tau <= 2 (or Wi-Fi < 15 Mbps) -> Tier3Offload!
                tier3_promoted_indices.insert(idx);
                node_couplings[idx] = SyncCoupling::Tier3Offload;
                auto_rerouted_reasons.insert(
                    n.node_id.clone(),
                    if wifi_bw_too_low {
                        format!("wifi_goodput_under_15mbps_tier3_offload ({eff_bw:.1} Mbps)")
                    } else {
                        format!(
                            "monotonic_straggler_shield_tier3_offload (min_step_time={t_peer_min:.2}s > tau<=2 budget)"
                        )
                    },
                );
            } else if node_couplings[idx] == SyncCoupling::SynchronousWired
                && t_peer_min > 1.05 * t_core_without
            {
                // Slower wired peer would make sync barrier wait -> decouple to non-blocking BoundedAsync!
                node_couplings[idx] = SyncCoupling::BoundedAsyncWifi;
                auto_rerouted_reasons.insert(
                    n.node_id.clone(),
                    format!(
                        "monotonic_straggler_shield_decoupled_async (min_step_time={t_peer_min:.2}s > 1.05 * core={t_core_without:.2}s)"
                    ),
                );
            }
        }
    }

    if !tier3_promoted_indices.is_empty() {
        for &idx in &tier3_promoted_indices {
            fits[idx].tier = TrainingTier::EvalOffload;
            fits[idx].batch_size = 0;
            fits[idx].grad_accum_steps = 0;
            fits[idx].max_seq_len = 0;
            fits[idx].offload_layers = 0;
            fits[idx].offload_embedding = false;
            fits[idx].initial_throughput_weight = 0.0;
            if let Some(r) = auto_rerouted_reasons.get(&fits[idx].node_id) {
                fits[idx].reason = r.clone();
            }
            weights[idx] = 0.0;
            weight_sources[idx] = "eval_offload";
        }
        active_indices.retain(|idx| !tier3_promoted_indices.contains(idx));
    }

    let active_trainers = active_indices.len();
    let total_weight: f64 = weights.iter().sum();
    let raw_target_steps = ((total_samples as f64) / (eff_batch as f64)).round() as u32;
    let target_steps = raw_target_steps.max(active_trainers as u32);
    let active_weights: Vec<f64> = active_indices.iter().map(|&i| weights[i]).collect();
    let active_steps = hamilton_apportion_steps(&active_weights, target_steps);
    let mut steps_per_idx = vec![0u32; fits.len()];
    for (&idx, &h_i) in active_indices.iter().zip(active_steps.iter()) {
        steps_per_idx[idx] = h_i;
    }

    let any_async_dp = active_indices
        .iter()
        .any(|&idx| node_couplings[idx] == SyncCoupling::BoundedAsyncWifi);
    let dp_parallelism_mode = if opts.parallelism_mode == ParallelismMode::Hybrid
        || (any_async_dp && opts.parallelism_mode == ParallelismMode::Auto && !decoupled_from_1f1b.is_empty())
    {
        ParallelismMode::Hybrid
    } else {
        ParallelismMode::DataParallel
    };

    let mut participants = Vec::with_capacity(fits.len());
    let mut cursor = 0u64;

    for (idx, fit) in fits.into_iter().enumerate() {
        let node = &expanded_nodes[idx];
        let peer_coord_url = opts.coordinator_url_for(&fit.node_id, coordinator_base_url);
        let reroute_reason = auto_rerouted_reasons.get(&fit.node_id).cloned();
        let w = weights[idx];
        let src = weight_sources[idx].to_string();
        let node_disk_ok = fit.allow_disk_offload;
        let gpu_idx = fit.gpu_device_index;
        let seq_cap = fit.max_seq_len_cap;
        let coupling = node_couplings[idx];
        match fit.tier {
            TrainingTier::FullGpu | TrainingTier::CpuOffload => {
                let h_i = steps_per_idx[idx].max(1);
                let ratio = if total_weight > 0.0 {
                    w / total_weight
                } else {
                    1.0 / (active_trainers.max(1) as f64)
                };
                let count = (h_i as u64).saturating_mul(eff_batch as u64);
                let start = cursor;
                cursor = cursor.saturating_add(count);
                let is_async = coupling == SyncCoupling::BoundedAsyncWifi;
                let shard_url = format!(
                    "{}/oflo/cluster/train/rounds/{}/shard/{}",
                    peer_coord_url, round, fit.node_id
                );
                let delta_fmt = preferred_delta_format_for_node(node, is_async);
                let work_unit = WorkUnitSpec::TrainShard {
                    session_id: session_id.to_string(),
                    round,
                    tier: fit.tier,
                    base_model_tag: model.model_tag.clone(),
                    base_model_digest: model.model_digest.clone(),
                    lora_r: shared_r,
                    lora_alpha: shared_alpha,
                    target_modules: shared_modules.clone(),
                    batch_size: fit.batch_size,
                    grad_accum_steps: fit.grad_accum_steps,
                    max_seq_len: fit.max_seq_len,
                    offload_layers: fit.offload_layers,
                    offload_embedding: fit.offload_embedding,
                    sync_every_steps: sync_every_steps.max(1),
                    shard_url,
                    recipe: opts.recipe.clone(),
                    base_checkpoint_round: opts.base_checkpoint_round,
                    base_checkpoint_sha256: opts.base_checkpoint_sha256.clone(),
                    assigned_steps: Some(h_i),
                    allow_disk_offload: node_disk_ok,
                    gpu_device_index: gpu_idx,
                    max_seq_len_cap: seq_cap,
                    weight_source: Some(src.clone()),
                    sync_coupling: coupling,
                    async_replica: is_async,
                    max_staleness: is_async.then_some(DEFAULT_MAX_ASYNC_STALENESS),
                    preferred_delta_format: Some(delta_fmt),
                    overlap_upload: is_async,
                    coordinator_base_url: Some(peer_coord_url),
                };
                participants.push(PlannedRoundParticipant {
                    node_id: fit.node_id.clone(),
                    fit,
                    throughput_weight: w,
                    shard_ratio: ratio,
                    sample_start: start,
                    sample_count: count,
                    assigned_steps: h_i,
                    max_safe_lora_r: shared_r,
                    allow_disk_offload: node_disk_ok,
                    effective_samples_per_sec: w,
                    weight_source: src,
                    gpu_device_index: gpu_idx,
                    sync_coupling: coupling,
                    is_async_replica: is_async,
                    auto_rerouted_reason: reroute_reason,
                    work_unit,
                });
            }
            TrainingTier::EvalOffload => {
                let work_unit = WorkUnitSpec::TrainEvalOffload {
                    session_id: session_id.to_string(),
                    round,
                    base_model_tag: model.model_tag.clone(),
                    base_model_digest: model.model_digest.clone(),
                    task_kinds: default_eval_offload_task_kinds(),
                    checkpoint_round: opts.base_checkpoint_round,
                    checkpoint_sha256: opts.base_checkpoint_sha256.clone(),
                    gpu_device_index: gpu_idx,
                    coordinator_base_url: Some(peer_coord_url),
                };
                participants.push(PlannedRoundParticipant {
                    node_id: fit.node_id.clone(),
                    fit,
                    throughput_weight: 0.0,
                    shard_ratio: 0.0,
                    sample_start: 0,
                    sample_count: 0,
                    assigned_steps: 0,
                    max_safe_lora_r: 0,
                    allow_disk_offload: node_disk_ok,
                    effective_samples_per_sec: 0.0,
                    weight_source: src,
                    gpu_device_index: gpu_idx,
                    sync_coupling: SyncCoupling::Tier3Offload,
                    is_async_replica: false,
                    auto_rerouted_reason: reroute_reason,
                    work_unit,
                });
            }
            TrainingTier::SoloExcluded => {
                participants.push(PlannedRoundParticipant {
                    node_id: fit.node_id.clone(),
                    fit,
                    throughput_weight: 0.0,
                    shard_ratio: 0.0,
                    sample_start: 0,
                    sample_count: 0,
                    assigned_steps: 0,
                    max_safe_lora_r: 0,
                    allow_disk_offload: false,
                    effective_samples_per_sec: 0.0,
                    weight_source: src,
                    gpu_device_index: gpu_idx,
                    sync_coupling: SyncCoupling::Tier3Offload,
                    is_async_replica: false,
                    auto_rerouted_reason: reroute_reason,
                    work_unit: WorkUnitSpec::Standby,
                });
            }
        }
    }

    TrainingRoundPlan {
        session_id: session_id.to_string(),
        round,
        solo_mode: active_trainers <= 1
            && !participants
                .iter()
                .any(|p| p.fit.tier == TrainingTier::EvalOffload),
        lora_r: shared_r,
        lora_alpha: shared_alpha,
        target_modules: shared_modules,
        sync_every_steps: sync_every_steps.max(1),
        total_samples: cursor.max(total_samples),
        parallelism_mode: dp_parallelism_mode,
        pipeline_stages: Vec::new(),
        recipe: opts.recipe.clone(),
        participants,
    }
}

/// Inference role & work unit assignment for a node in an inference pool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlannedInferenceNode {
    pub node_id: String,
    pub role: InferenceRole,
    pub max_slots: u32,
    pub weight: f64,
    pub gpu_layers: i32,
    pub work_unit: WorkUnitSpec,
}

/// Safe usable VRAM (MiB) reserving OS/CUDA/WDDM display headroom:
/// - Server/headless nodes reserve `max(1024 MiB, 8% of total VRAM)`.
/// - Host/display-attached nodes reserve `max(1536 MiB, 14% of total VRAM)` to prevent Windows TDR freezes.
pub fn safe_usable_vram_mb(node: &ClusterNodeCapability) -> u64 {
    if node.vram_total_mb == 0 {
        return 0;
    }
    let is_server = node.role.eq_ignore_ascii_case("server")
        || node.role.eq_ignore_ascii_case("coordinator");
    let reserve = if is_server {
        ((node.vram_total_mb as f64) * 0.08).floor().max(1024.0) as u64
    } else {
        ((node.vram_total_mb as f64) * 0.14).floor().max(1536.0) as u64
    };
    node.vram_total_mb.saturating_sub(reserve)
}

/// Optional tuning knobs for `plan_inference_pool_with_options`.
#[derive(Debug, Clone, Default)]
pub struct InferencePoolOptions {
    /// Forces cross-PC pipeline parallelism (`--rpc --split-mode layer --tensor-split`) even
    /// when the model fits solo on the primary GPU, provided at least one RPC worker is ready.
    pub force_pipeline_pool: bool,
    /// Optional explicit draft model tag or file path hint configured by the user.
    pub draft_model_hint: Option<String>,
    /// True when closed-loop telemetry demoted speculative drafting due to low acceptance (< 0.25).
    pub draft_demoted: bool,
    /// Total transformer decoder layers for contiguous pipeline stage display (defaults to 48).
    pub model_layers: Option<u32>,
    /// True when the active model is a Mixture-of-Experts architecture (detected from GGUF
    /// `expert_count > 1` or tag heuristics), enabling MoE-aware partial expert offload on SlotWorkers.
    pub is_moe: bool,
    /// Concrete KV cache type (`"f16"`, `"q8_0"`, or `"q4_0"`) propagated to cluster workers and topology hash.
    pub kv_cache_type: Option<String>,
    /// Optional parsed GGUF header driving zero-allowlist Strata placement and recurrent-SSM guards.
    pub gguf_header: Option<crate::models::GgufHeaderInfo>,
    /// Optional local GGUF shard paths so `plan_inference_pool_with_options` can read exact cached
    /// multi-shard tensor byte geometry (Engram/PLE/MoE/non-expert breakdown) instead of a minimal header.
    pub model_gguf_paths: Vec<String>,
    /// User slot allocation mode (Auto vs Manual) propagated to `StrataSolvePolicy`.
    pub slot_mode: crate::models::SlotAllocationMode,
    /// User context window mode (Auto vs Manual) propagated to `StrataSolvePolicy`.
    pub context_mode: crate::models::ContextWindowMode,
    /// Explicit manual context tokens when `context_mode == Manual`.
    pub manual_context_tokens: Option<i32>,
    /// Strata 3-tier execution policy (`Auto` vs `Off`).
    pub strata_mode: crate::strata::StrataMode,
    /// Active cluster transport mode governing peer filtering in `solve_topology_plan`.
    pub transport_mode: crate::cluster::models::ClusterTransportMode,
    /// Optional local engine directory so `solve_topology_plan` probes the actual staged `oflo-engine`.
    pub engine_dir: Option<std::path::PathBuf>,
    /// Optional local state directory so `solve_topology_plan` loads persisted `strata-calibration.json`.
    pub state_dir: Option<std::path::PathBuf>,
}

/// Result of `plan_inference_pool` driving `WorkUnitSpec` dispatch, `llama-server` RPC flags,
/// `jstack-router` backend/bridge pushes, and Workflow GPU activity cards.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InferencePoolPlan {
    pub pool_mode: InferencePoolMode,
    pub rpc_endpoints: Vec<String>,
    /// Explicit `llama-server --device` ordering (`["CUDA0", "RPC0", ...]`) so index 0 is ALWAYS
    /// local primary CUDA0 and indices 1..N match `rpc_endpoints` in exact CLI order.
    #[serde(default)]
    pub device_order: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_mode: Option<String>,
    /// Normalized `--tensor-split` proportions aligned 1-to-1 with `device_order`.
    #[serde(default)]
    pub tensor_split: Vec<f64>,
    #[serde(default)]
    pub per_node_layers: Vec<PipelineInferenceStage>,
    #[serde(default)]
    pub node_activities: Vec<NodeActivitySummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_assignment: Option<DraftHelperAssignment>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fastest_primary_node_id: Option<String>,
    #[serde(default)]
    pub remote_rpc_bytes_estimate: u64,
    #[serde(default)]
    pub slowest_rpc_link_class: WireLinkClass,
    #[serde(default)]
    pub desired_topology_fingerprint: String,
    pub assignments: Vec<PlannedInferenceNode>,
    pub router_payload: RouterBackendsPushPayload,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strata_plan: Option<crate::strata::StrataTopologyPlan>,
    pub reason: String,
}

/// Geometry-driven Roofline guard preventing automatic `SpeculativeDraft` selection when batch-of-`k`
/// verification degrades decode speed (recurrent SSM / DeltaNet replay or sparse MoE expert fanout).
pub fn speculative_draft_beats_solo(model_tag: &str, opts: &InferencePoolOptions) -> bool {
    if opts
        .draft_model_hint
        .as_deref()
        .is_some_and(|h| !h.trim().is_empty())
    {
        return true;
    }
    if let Some(ref hdr) = opts.gguf_header {
        let geom = crate::strata::from_gguf_header_and_bytes(model_tag, "", hdr, None);
        if geom.has_recurrent_ssm {
            return false;
        }
        if geom.is_moe() {
            let active_ratio = if geom.total_params_b > 0.0 {
                geom.active_params_b / geom.total_params_b
            } else {
                1.0
            };
            if geom.expert_count >= 16 || active_ratio <= 0.35 {
                return false;
            }
        }
        return true;
    }
    let arch = ModelArchitectureSpec::infer_from_tag_and_bytes(model_tag, "", 0);
    let lower = model_tag.to_ascii_lowercase();
    if lower.contains("qwen4")
        || lower.contains("qwen3.5")
        || lower.contains("qwen35")
        || lower.contains("mamba")
        || lower.contains("jamba")
        || lower.contains("rwkv")
        || lower.contains("bamba")
        || lower.contains("hybrid")
    {
        return false;
    }
    if opts.is_moe || arch.is_moe() {
        let active_ratio = if arch.param_count_b > 0.0 {
            arch.active_param_count_b / arch.param_count_b
        } else {
            1.0
        };
        if arch.num_experts >= 16 || active_ratio <= 0.35 {
            return false;
        }
    }
    true
}

fn find_compatible_draft_model<'a>(
    worker: &'a ClusterNodeCapability,
    target_model_tag: &str,
    hint: Option<&str>,
) -> Option<&'a DraftModelDescriptor> {
    if worker.available_draft_models.is_empty() {
        return None;
    }
    if let Some(h) = hint.map(str::trim).filter(|s| !s.is_empty()) {
        let hl = h.to_ascii_lowercase();
        if let Some(m) = worker.available_draft_models.iter().find(|d| {
            d.tag.eq_ignore_ascii_case(h)
                || d.path.eq_ignore_ascii_case(h)
                || d.tag.to_ascii_lowercase().contains(&hl)
                || d.path.to_ascii_lowercase().contains(&hl)
        }) {
            return Some(m);
        }
    }
    let target_lower = target_model_tag.to_ascii_lowercase();
    let target_family = target_lower
        .split([':', '-', '_', '/'])
        .next()
        .unwrap_or("")
        .to_string();
    let normalize_family = |s: &str| -> &'static str {
        if s.contains("qwen4") || s.contains("qwen3.5") || s.contains("qwen35") {
            "qwen4"
        } else if s.contains("qwen3") {
            "qwen3"
        } else if s.contains("qwen2") {
            "qwen2"
        } else if s.contains("deepseek") {
            "deepseek"
        } else if s.contains("mixtral") || s.contains("mistral") {
            "mistral"
        } else if s.contains("llama4") || s.contains("llama-4") {
            "llama4"
        } else if s.contains("llama") {
            "llama"
        } else if s.contains("glm") {
            "glm"
        } else if s.contains("gemma") {
            "gemma"
        } else if s.contains("gpt-oss") || s.contains("gptoss") {
            "gptoss"
        } else {
            ""
        }
    };
    let target_norm = normalize_family(&target_lower);
    worker
        .available_draft_models
        .iter()
        .find(|d| {
            let fam = d.family.to_ascii_lowercase();
            let tag = d.tag.to_ascii_lowercase();
            let draft_norm = normalize_family(&format!("{fam} {tag}"));
            (!target_norm.is_empty() && draft_norm == target_norm)
                || (!target_family.is_empty()
                    && (fam == target_family
                        || tag.contains(&target_family)
                        || (target_lower.contains("glimmer") && tag.contains("dflash"))))
                || (fam == "universal_draft" && !d.path.is_empty())
        })
}

#[allow(clippy::too_many_arguments)]
fn compute_topology_fingerprint(
    pool_mode: InferencePoolMode,
    model_digest: &str,
    ctx_size: u32,
    kv_cache_type: &str,
    device_order: &[String],
    rpc_endpoints: &[String],
    tensor_split: &[f64],
    draft_assignment: Option<&DraftHelperAssignment>,
    router_workers: &[RouterBackendEntry],
) -> String {
    let mut h = Sha256::new();
    h.update(format!("{pool_mode:?}|{model_digest}|{ctx_size}|{kv_cache_type}|"));
    h.update(device_order.join(","));
    h.update("|");
    h.update(rpc_endpoints.join(","));
    h.update("|");
    for w in tensor_split {
        h.update(format!("{w:.2},"));
    }
    h.update("|");
    if let Some(d) = draft_assignment {
        h.update(format!("draft:{}:{}:{}", d.node_id, d.draft_model_tag, d.helper_url));
    }
    h.update("|");
    for rw in router_workers {
        h.update(format!("{}:{}:{}:{:.2};", rw.node_id, rw.base_url, rw.max_slots, rw.weight));
    }
    let digest = h.finalize();
    digest.iter().take(12).map(|b| format!("{b:02x}")).collect()
}

fn format_gb(mb: u64) -> String {
    format!("{:.1} GB", (mb as f64) / 1024.0)
}

/// Hardware- and network-agnostic Cluster Inference planner supporting all 5 modes:
/// - `Solo`: Single GPU runs the model.
/// - `WiredRpc` (Pipeline Parallelism): Model + KV exceeds primary solo VRAM (or `force_pipeline_pool` is ON)
///   and contributing RPC workers (Ethernet, Wi-Fi, or any mix; wired prioritized first) pool VRAM via
///   `--rpc --device CUDA0,RPC0,... --split-mode layer --tensor-split`.
/// - `SpeculativeDraft`: Model fits solo AND a contributing helper GPU has a compatible draft GGUF.
/// - `ParallelSlots`: Model fits solo AND contributing workers serve local `slot_guard :11442` copies
///   with bandwidth-weighted Fastest-GPU single-stream routing + concurrent fan-out.
/// - `Hybrid`: Pipeline RPC backbone plus additional slot or draft helper workers.
#[allow(clippy::too_many_arguments)]
pub fn plan_inference_pool(
    cluster_epoch: u64,
    coordinator_ip: &str,
    auth_token: &str,
    primary_node: &ClusterNodeCapability,
    remote_workers: &[ClusterNodeCapability],
    model_tag: &str,
    model_digest: &str,
    model_gguf_mb: u64,
    kv_cache_mb: u64,
    primary_max_slots: u32,
    ctx_size: u32,
) -> InferencePoolPlan {
    plan_inference_pool_with_options(
        cluster_epoch,
        coordinator_ip,
        auth_token,
        primary_node,
        remote_workers,
        model_tag,
        model_digest,
        model_gguf_mb,
        kv_cache_mb,
        primary_max_slots,
        ctx_size,
        &InferencePoolOptions::default(),
    )
}

/// First-principles physics gate ensuring a remote `RpcBackbone` stage strictly improves
/// throughput without introducing net per-token latency regression across arbitrary link ratios
/// (EthernetDirect, EthernetSwitch, LanWifi, dual-LAN, and asymmetric 1-big + N-small clusters).
pub fn rpc_worker_beats_local_latency(
    primary: &ClusterNodeCapability,
    worker: &ClusterNodeCapability,
    remaining_spill_mb: f64,
    opts: &InferencePoolOptions,
) -> bool {
    if opts.force_pipeline_pool {
        return true;
    }
    let w_usable_mb = safe_usable_vram_mb(worker);
    if w_usable_mb < 2048 || remaining_spill_mb <= 0.0 {
        return false;
    }
    let offloaded_mb = remaining_spill_mb.min(w_usable_mb as f64);
    let est_rtt_ms = match worker.link_class {
        WireLinkClass::EthernetDirect => 0.35,
        WireLinkClass::EthernetSwitch => 0.75,
        WireLinkClass::LanWifi => {
            if worker.estimated_bandwidth_mbps >= 1000.0 {
                3.0
            } else if worker.estimated_bandwidth_mbps >= 600.0 {
                8.0
            } else {
                14.0
            }
        }
    };
    // Round-trip activation transfer penalty across one serial pipeline boundary (2 * RTT + ~0.2ms framing).
    let hop_latency_ms = 2.0 * est_rtt_ms + 0.25;

    // Estimate primary local spill penalty per token that moving `offloaded_mb` to worker VRAM saves:
    // - Dense models stream 100% of spilled bytes every token; MoE streams ~12% active routed bytes.
    // - Primary RAM overflow (NVMe swap) costs ~5 GB/s; DDR5 RAM spill costs ~50 GB/s.
    let active_spill_fraction = if opts.is_moe { 0.12 } else { 1.0 };
    let primary_ram_usable_mb = (primary.ram_total_mb as f64) * 0.70;
    let spills_to_nvme = primary_ram_usable_mb > 0.0 && remaining_spill_mb > primary_ram_usable_mb;
    let local_spill_bw_mb_per_ms = if spills_to_nvme { 5.0 } else { 50.0 };
    let spill_saved_ms = (offloaded_mb * active_spill_fraction) / local_spill_bw_mb_per_ms;

    if (worker.link_class.is_wired() && est_rtt_ms <= 4.0)
        || (spills_to_nvme && est_rtt_ms <= 4.0 && w_usable_mb >= 4096)
    {
        // Low-RTT wired Ethernet (or sub-4ms link relieving severe NVMe spill): allow whenever
        // saved spill exceeds the hop cost.
        spill_saved_ms > hop_latency_ms
    } else {
        // High-RTT Wi-Fi / Unknown link: only allow on serial RpcBackbone when primary would suffer
        // severe spill (e.g. oversized dense model or NVMe thrash) that clearly outweighs Wi-Fi RTT.
        w_usable_mb >= 4096 && spill_saved_ms > (hop_latency_ms * 1.25)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn plan_inference_pool_with_options(
    cluster_epoch: u64,
    coordinator_ip: &str,
    auth_token: &str,
    primary_node: &ClusterNodeCapability,
    remote_workers: &[ClusterNodeCapability],
    model_tag: &str,
    model_digest: &str,
    model_gguf_mb: u64,
    kv_cache_mb: u64,
    primary_max_slots: u32,
    ctx_size: u32,
    opts: &InferencePoolOptions,
) -> InferencePoolPlan {
    let primary_usable_mb = safe_usable_vram_mb(primary_node);
    let primary_usable = primary_usable_mb as f64;
    let needed_mb_u64 = model_gguf_mb.saturating_add(kv_cache_mb).saturating_add(512);
    let needed_mb = needed_mb_u64 as f64;
    let fits_primary_solo = primary_usable >= needed_mb;
    let total_layers = opts.model_layers.unwrap_or(48).max(1);
    let effective_kv =
        crate::strata::resolve_concrete_kv_fallback(opts.kv_cache_type.as_deref(), None);

    let strata_plan = {
        let bytes_u64 = model_gguf_mb.saturating_mul(1024 * 1024);
        let geom = if !opts.model_gguf_paths.is_empty() {
            crate::strata::from_gguf_paths(model_tag, model_digest, &opts.model_gguf_paths)
        } else {
            None
        }
        .unwrap_or_else(|| {
            if let Some(ref hdr) = opts.gguf_header {
                crate::strata::from_gguf_header_and_bytes(
                    model_tag,
                    model_digest,
                    hdr,
                    Some(bytes_u64),
                )
            } else {
                let total_bytes = bytes_u64.max(1024 * 1024 * 1024);
                let (moe_layers, exp_cnt, exp_used, routed_b, dense_layers, dense_ffn_b, attn_b) =
                    if opts.is_moe {
                        let r = (total_bytes * 85) / 100;
                        (total_layers, 128, 8, r, 0, 0, total_bytes.saturating_sub(r))
                    } else {
                        let f = (total_bytes * 66) / 100;
                        (0, 0, 0, 0, total_layers, f, total_bytes.saturating_sub(f))
                    };
                crate::strata::StrataModelGeometry {
                    model_id: model_tag.to_string(),
                    model_digest: model_digest.to_string(),
                    total_layers,
                    kv_layer_count: total_layers,
                    native_context_length: ctx_size.max(4096),
                    total_model_bytes: total_bytes,
                    moe_layer_count: moe_layers,
                    dense_ffn_layer_count: dense_layers,
                    expert_count: exp_cnt,
                    expert_used_count: exp_used,
                    routed_expert_bytes: routed_b,
                    dense_ffn_bytes: dense_ffn_b,
                    dense_attn_shared_bytes: attn_b,
                    head_count: 32,
                    head_count_kv: 8,
                    head_dim_k: 128,
                    head_dim_v: 128,
                    embedding_length: 4096,
                    ..Default::default()
                }
            }
        });
        let mut tnodes = Vec::with_capacity(1 + remote_workers.len());
        tnodes.push(crate::strata::TopologyNode::from_capability(
            primary_node,
            true,
            auth_token,
        ));
        for w in remote_workers {
            tnodes.push(crate::strata::TopologyNode::from_capability(
                w,
                false,
                auth_token,
            ));
        }
        let topo = crate::strata::ClusterTopology {
            cluster_epoch,
            transport_mode: opts.transport_mode,
            nodes: tnodes,
            ..Default::default()
        };
        let sp = crate::strata::StrataSolvePolicy {
            strata_mode: opts.strata_mode,
            slot_mode: opts.slot_mode,
            manual_slots: primary_max_slots.clamp(1, 8) as i32,
            kv_cache_type: effective_kv.to_string(),
            context_mode: opts.context_mode,
            manual_context_tokens: opts.manual_context_tokens,
            os_is_windows: cfg!(windows),
            ..Default::default()
        };
        let caps = opts
            .engine_dir
            .as_deref()
            .map(|ed| {
                let exe = crate::strata::resolve_strata_or_standard_exe(ed);
                crate::strata::probe_binary_caps(&exe)
            })
            .unwrap_or_default();
        let cal_state_dir = opts
            .state_dir
            .clone()
            .or_else(|| {
                opts.engine_dir
                    .as_deref()
                    .and_then(|ed| ed.parent().map(|p| p.join("state")))
            })
            .unwrap_or_else(crate::config::OfloConfigStore::default_state_dir);
        let cal_store = crate::strata::StrataCalibrationStore::load(&cal_state_dir);
        let model_key = if !model_digest.trim().is_empty() {
            model_digest.trim()
        } else {
            model_tag.trim()
        };
        let model_hash = crate::strata::calibration::fnv1a_hash_str(model_key);
        let model_prefix = format!("{model_hash:016x}:");
        // Prefer the most recently updated calibration entry (including OOM backoff & Zipf s) for this model.
        let cal_entry = cal_store
            .entries
            .values()
            .filter(|e| e.key.starts_with(&model_prefix))
            .max_by_key(|e| (e.oom_backoff_step > 0, e.last_updated_unix_sec, e.sample_count));
        Some(crate::strata::solve_topology_plan(
            &geom,
            &topo,
            &sp,
            &caps,
            cal_entry,
        ))
    };

    let effective_primary_slots = strata_plan
        .as_ref()
        .map(|sp| sp.slot_plan.resolved_count.max(1) as u32)
        .unwrap_or_else(|| primary_max_slots.max(1));

    // Accept ANY contributing online PC regardless of how small it is (`>= 2 GB` VRAM or
    // `>= 8 GB` RAM CPU/draft helper) so small client/helper PCs can accelerate a bigger server.
    let eligible_workers: Vec<&ClusterNodeCapability> = remote_workers
        .iter()
        .filter(|w| {
            w.contribute_hardware && w.online && (w.vram_total_mb >= 2048 || w.ram_total_mb >= 8192)
        })
        .collect();

    let primary_weight =
        estimate_sku_free_throughput_weight(primary_node, TrainingTier::FullGpu, 1.0);
    let primary_entry = RouterBackendEntry {
        node_id: primary_node.node_id.clone(),
        base_url: "http://127.0.0.1:11436".to_string(),
        max_slots: effective_primary_slots,
        weight: primary_weight,
        auth_token: String::new(),
        link_class: primary_node.link_class,
    };

    let build_standby_activity = |w: &ClusterNodeCapability, reason_text: String| -> NodeActivitySummary {
        NodeActivitySummary {
            node_id: w.node_id.clone(),
            host_name: if w.host_name.is_empty() { w.node_id.clone() } else { w.host_name.clone() },
            gpu_name: if w.gpu_name.is_empty() { "GPU".to_string() } else { w.gpu_name.clone() },
            vram_total_mb: w.vram_total_mb,
            link_class: w.link_class,
            precise_activity: reason_text,
            expected_vram_load_pct: 0.0,
            expected_compute_load_pct: 0.0,
            allocated_vram_mb: 0,
            stage_index: None,
            total_stages: None,
        }
    };

    if eligible_workers.is_empty() {
        let primary_vram_alloc = needed_mb_u64.min(primary_node.vram_total_mb);
        let primary_vram_pct = if primary_node.vram_total_mb > 0 {
            ((primary_vram_alloc as f64 / primary_node.vram_total_mb as f64) * 100.0).clamp(0.0, 100.0)
        } else {
            0.0
        };
        let mut node_activities = vec![NodeActivitySummary {
            node_id: primary_node.node_id.clone(),
            host_name: if primary_node.host_name.is_empty() {
                primary_node.node_id.clone()
            } else {
                primary_node.host_name.clone()
            },
            gpu_name: if primary_node.gpu_name.is_empty() {
                "Primary GPU".to_string()
            } else {
                primary_node.gpu_name.clone()
            },
            vram_total_mb: primary_node.vram_total_mb,
            link_class: primary_node.link_class,
            precise_activity: format!(
                "{} · {} ({} allocated, up to {} slots)",
                if opts.force_pipeline_pool || !remote_workers.is_empty() {
                    "Cluster Server"
                } else {
                    "Solo Host"
                },
                model_tag,
                format_gb(primary_vram_alloc),
                primary_max_slots.max(1)
            ),
            expected_vram_load_pct: (primary_vram_pct * 10.0).round() / 10.0,
            expected_compute_load_pct: if fits_primary_solo { 85.0 } else { 45.0 },
            allocated_vram_mb: primary_vram_alloc,
            stage_index: None,
            total_stages: None,
        }];
        for w in remote_workers {
            let reason = if !w.online {
                "Offline".to_string()
            } else if !w.contribute_hardware {
                "Standby · Contribute OFF".to_string()
            } else {
                "Standby · Below 2 GB VRAM / 8 GB RAM minimum".to_string()
            };
            node_activities.push(build_standby_activity(w, reason));
        }
        let fp = compute_topology_fingerprint(
            InferencePoolMode::Solo,
            model_digest,
            ctx_size,
            effective_kv,
            &[],
            &[],
            &[],
            None,
            &[],
        );
        return InferencePoolPlan {
            pool_mode: InferencePoolMode::Solo,
            rpc_endpoints: Vec::new(),
            device_order: Vec::new(),
            split_mode: None,
            tensor_split: Vec::new(),
            per_node_layers: Vec::new(),
            node_activities,
            draft_assignment: None,
            fastest_primary_node_id: Some(primary_node.node_id.clone()),
            remote_rpc_bytes_estimate: 0,
            slowest_rpc_link_class: primary_node.link_class,
            desired_topology_fingerprint: fp,
            assignments: vec![PlannedInferenceNode {
                node_id: primary_node.node_id.clone(),
                role: InferenceRole::Primary,
                max_slots: effective_primary_slots,
                weight: primary_weight,
                gpu_layers: 99,
                work_unit: WorkUnitSpec::Standby,
            }],
            router_payload: RouterBackendsPushPayload {
                cluster_epoch,
                pool_mode: InferencePoolMode::Solo,
                rpc_reconfiguring: false,
                primary: primary_entry,
                workers: Vec::new(),
            },
            strata_plan,
            reason: "solo_no_eligible_remote_workers".to_string(),
        };
    }

    let mut assignments = vec![PlannedInferenceNode {
        node_id: primary_node.node_id.clone(),
        role: InferenceRole::Primary,
        max_slots: effective_primary_slots,
        weight: primary_weight,
        gpu_layers: 99,
        work_unit: WorkUnitSpec::Standby,
    }];
    let mut rpc_endpoints = Vec::new();
    let mut rpc_workers: Vec<&ClusterNodeCapability> = Vec::new();
    let mut router_workers = Vec::new();
    let mut draft_assignment: Option<DraftHelperAssignment> = None;
    let mut worker_activities: BTreeMap<String, NodeActivitySummary> = BTreeMap::new();

    let model_lower = model_tag.to_ascii_lowercase();
    let is_dsv41_cross_layer_kv = model_lower.contains("deepseek-v4.1")
        || model_lower.contains("deepseek_v4.1")
        || model_lower.contains("deepseek41")
        || model_lower.contains("dsv41")
        || opts.gguf_header.as_ref().is_some_and(|h| {
            let a = h.architecture.to_ascii_lowercase();
            a == "deepseek41" || a.contains("deepseek41")
        });
    let strata_chose_solo_offload = strata_plan.as_ref().is_some_and(|sp| {
        !matches!(sp.offload, crate::strata::StrataOffloadDirective::FullGpu)
            && sp.rpc_endpoints.is_empty()
            && sp.remote_layers == 0
    });
    let primary_ram_usable_mb = (primary_node.ram_total_mb as f64) * 0.70;
    let initial_spill_mb = (needed_mb - primary_usable).max(0.0);
    let primary_spills_to_nvme =
        primary_ram_usable_mb > 0.0 && initial_spill_mb > primary_ram_usable_mb;
    let any_worker_relieves_nvme = primary_spills_to_nvme
        && eligible_workers.iter().any(|w| {
            w.rpc_server_ready
                && rpc_worker_beats_local_latency(primary_node, w, initial_spill_mb, opts)
        });
    // DeepSeek-V4.1 uses cross-layer KV sharing + lagged 4-stream mHC + Engram + fused GDDR7
    // `dsv41_gpu_trunk`, so serial RPC stage-splitting is skipped. Instead, when the model spills
    // beyond primary VRAM (`!fits_primary_solo`), ANY RPC-ready worker GPU (>= 2 GB usable VRAM,
    // regardless of card speed or link mix) joins as a zero-disk-copy **Remote GDDR7 MoE Expert
    // Tier (`VramRemote`)** over `oflo-rpc`, guarded at runtime by the closed-loop Latency Floor
    // Gate so even a slow 8 GB card or congested Wi-Fi can never slow down solo execution!
    let want_remote_moe_vram_tier = is_dsv41_cross_layer_kv && !fits_primary_solo;
    let want_pipeline_rpc = want_remote_moe_vram_tier
        || (!is_dsv41_cross_layer_kv
            && (opts.force_pipeline_pool
                || (!fits_primary_solo && (!strata_chose_solo_offload || any_worker_relieves_nvme))));

    if want_pipeline_rpc {
        // Pool ALL contributing RPC-ready workers (Ethernet, Wi-Fi, or any mix; wired prioritized first).
        let mut pooled_vram = primary_usable;
        let mut sorted = eligible_workers.clone();
        sorted.sort_by(|a, b| {
            b.link_class
                .priority_rank()
                .cmp(&a.link_class.priority_rank())
                .then_with(|| safe_usable_vram_mb(b).cmp(&safe_usable_vram_mb(a)))
                .then_with(|| a.node_id.cmp(&b.node_id))
        });

        for w in sorted {
            let w_usable_mb = safe_usable_vram_mb(w);
            let w_usable = w_usable_mb as f64;
            let w_ram_usable = (w.ram_total_mb as f64) * 0.65;
            let remaining_spill_mb = (needed_mb - pooled_vram).max(0.0);
            let need_more_rpc = opts.force_pipeline_pool || remaining_spill_mb > 0.0;
            let rpc_latency_ok = want_remote_moe_vram_tier
                || rpc_worker_beats_local_latency(primary_node, w, remaining_spill_mb, opts);
            let can_full_gpu = w_usable >= (model_gguf_mb as f64 + 1024.0);
            let can_partial_offload = w_usable >= 4096.0
                && (w_usable + w_ram_usable) >= (model_gguf_mb as f64 + 2048.0);
            let can_slot_replica = can_full_gpu
                || can_partial_offload
                || w_usable >= (model_gguf_mb as f64 * if opts.is_moe { 0.50 } else { 0.65 });

            if w.rpc_server_ready && need_more_rpc && rpc_latency_ok && w_usable_mb >= 2048 {
                let rpc_port = if w.rpc_server_port > 0 {
                    w.rpc_server_port
                } else {
                    DEFAULT_RPC_GUARD_PORT
                };
                pooled_vram += w_usable;
                rpc_endpoints.push(format!("{}:{rpc_port}", w.preferred_ip));
                rpc_workers.push(w);
                assignments.push(PlannedInferenceNode {
                    node_id: w.node_id.clone(),
                    role: InferenceRole::RpcBackend,
                    max_slots: 0,
                    weight: 0.0,
                    gpu_layers: 99,
                    work_unit: WorkUnitSpec::RpcBackbone {
                        model_digest: model_digest.to_string(),
                        rpc_guard_port: rpc_port,
                        rpc_backend_port: DEFAULT_RPC_BACKEND_PORT,
                        coordinator_ip: coordinator_ip.to_string(),
                    },
                });
            } else if draft_assignment.is_none()
                && !opts.draft_demoted
                && (!fits_primary_solo || speculative_draft_beats_solo(model_tag, opts))
                && w.llama_cpp_ready
                && find_compatible_draft_model(w, model_tag, opts.draft_model_hint.as_deref())
                    .is_some()
            {
                let draft = find_compatible_draft_model(
                    w,
                    model_tag,
                    opts.draft_model_hint.as_deref(),
                )
                .unwrap();
                let draft_port = DEFAULT_HELPER_DRAFT_PORT;
                let helper_url = format!("http://{}:{draft_port}", w.preferred_ip);
                draft_assignment = Some(DraftHelperAssignment {
                    node_id: w.node_id.clone(),
                    draft_model_tag: draft.tag.clone(),
                    draft_model_path: draft.path.clone(),
                    helper_url,
                    link_class: w.link_class,
                });
                assignments.push(PlannedInferenceNode {
                    node_id: w.node_id.clone(),
                    role: InferenceRole::DraftHelper,
                    max_slots: 1,
                    weight: 0.0,
                    gpu_layers: 99,
                    work_unit: WorkUnitSpec::DraftHelper {
                        target_model_digest: model_digest.to_string(),
                        draft_model_tag: draft.tag.clone(),
                        draft_model_path: draft.path.clone(),
                        draft_port,
                        verifyd_port: DEFAULT_VERIFYD_PORT,
                        coordinator_ip: coordinator_ip.to_string(),
                        kv_cache_type: effective_kv.to_string(),
                        ctx_size: Some(ctx_size),
                    },
                });
                let alloc = draft.size_mb.max(1024).min(w.vram_total_mb);
                let vram_pct = if w.vram_total_mb > 0 {
                    ((alloc as f64 / w.vram_total_mb as f64) * 100.0).clamp(0.0, 100.0)
                } else {
                    0.0
                };
                worker_activities.insert(
                    w.node_id.clone(),
                    NodeActivitySummary {
                        node_id: w.node_id.clone(),
                        host_name: if w.host_name.is_empty() { w.node_id.clone() } else { w.host_name.clone() },
                        gpu_name: if w.gpu_name.is_empty() { "GPU".to_string() } else { w.gpu_name.clone() },
                        vram_total_mb: w.vram_total_mb,
                        link_class: w.link_class,
                        precise_activity: format!(
                            "Speculative Drafter · {} (:{draft_port})",
                            draft.tag
                        ),
                        expected_vram_load_pct: (vram_pct * 10.0).round() / 10.0,
                        expected_compute_load_pct: 55.0,
                        allocated_vram_mb: alloc,
                        stage_index: None,
                        total_stages: None,
                    },
                );
            } else if w.llama_cpp_ready && can_slot_replica {
                let slot_port = if w.local_inference_port > 0 {
                    w.local_inference_port
                } else {
                    DEFAULT_SLOT_GUARD_PORT
                };
                let slots = if can_full_gpu {
                    ((w_usable / 4096.0).floor() as u32).clamp(1, primary_max_slots.max(4))
                } else {
                    1
                };
                let link_mult = if w.link_class.is_wired() { 1.0 } else { 0.85 };
                let raw_weight = if can_full_gpu {
                    estimate_sku_free_throughput_weight(w, TrainingTier::FullGpu, 1.0) * link_mult
                } else {
                    (0.12 * link_mult).min(0.14)
                };
                // Single-request latency protection: Wi-Fi / partial-offload workers never outrank
                // an idle local primary on tie-break, so request #1 stays at 0 ms network overhead
                // while concurrent requests 2..N scale linearly across all 5+ PCs.
                let weight = if !w.link_class.is_wired() || !can_full_gpu {
                    raw_weight.min((primary_weight * 0.90).max(0.10))
                } else {
                    raw_weight
                };
                let gpu_layers = if can_full_gpu { 99 } else { 32 };
                router_workers.push(RouterBackendEntry {
                    node_id: w.node_id.clone(),
                    base_url: format!("http://{}:{slot_port}", w.preferred_ip),
                    max_slots: slots,
                    weight,
                    auth_token: auth_token.to_string(),
                    link_class: w.link_class,
                });
                assignments.push(PlannedInferenceNode {
                    node_id: w.node_id.clone(),
                    role: InferenceRole::SlotWorker,
                    max_slots: slots,
                    weight,
                    gpu_layers,
                    work_unit: WorkUnitSpec::SlotWorker {
                        model_tag: model_tag.to_string(),
                        model_digest: model_digest.to_string(),
                        slot_guard_port: slot_port,
                        local_llama_port: 11436,
                        parallel_slots: slots,
                        ctx_size,
                        gpu_layers,
                        coordinator_ip: coordinator_ip.to_string(),
                        kv_cache_type: effective_kv.to_string(),
                    },
                });
                let alloc = needed_mb_u64.min(w.vram_total_mb);
                let vram_pct = if w.vram_total_mb > 0 {
                    ((alloc as f64 / w.vram_total_mb as f64) * 100.0).clamp(0.0, 100.0)
                } else {
                    0.0
                };
                worker_activities.insert(
                    w.node_id.clone(),
                    NodeActivitySummary {
                        node_id: w.node_id.clone(),
                        host_name: if w.host_name.is_empty() { w.node_id.clone() } else { w.host_name.clone() },
                        gpu_name: if w.gpu_name.is_empty() { "GPU".to_string() } else { w.gpu_name.clone() },
                        vram_total_mb: w.vram_total_mb,
                        link_class: w.link_class,
                        precise_activity: format!(
                            "Slot Worker · Full-VRAM replica ({slots} slots, :{slot_port})"
                        ),
                        expected_vram_load_pct: (vram_pct * 10.0).round() / 10.0,
                        expected_compute_load_pct: 75.0,
                        allocated_vram_mb: alloc,
                        stage_index: None,
                        total_stages: None,
                    },
                );
            } else {
                assignments.push(PlannedInferenceNode {
                    node_id: w.node_id.clone(),
                    role: InferenceRole::Offline,
                    max_slots: 0,
                    weight: 0.0,
                    gpu_layers: 0,
                    work_unit: WorkUnitSpec::Standby,
                });
                let standby_reason = if !w.rpc_server_ready && !w.llama_cpp_ready {
                    "Standby · Syncing native oflo-rpc runtime...".to_string()
                } else if remaining_spill_mb <= 0.0 {
                    "Standby · Pooled VRAM sufficient for active model".to_string()
                } else {
                    "Standby · Link guarded for zero single-chat latency overhead".to_string()
                };
                worker_activities.insert(
                    w.node_id.clone(),
                    build_standby_activity(w, standby_reason),
                );
            }
        }
    } else {
        // Solo-fit acceleration:
        // 1) Prefer Automatic Lossless Speculative Drafting when a contributing peer has a compatible draft GGUF.
        // 2) Otherwise (and for remaining peers), assign bandwidth-weighted Parallel Replica Slots
        //    with strict Full-GPU gating so CPU-spilling workers NEVER outrank a 100%-VRAM GPU.
        let mut sorted = eligible_workers.clone();
        sorted.sort_by(|a, b| {
            let bw_a = a.gpu_bw_gbps.unwrap_or(0.0);
            let bw_b = b.gpu_bw_gbps.unwrap_or(0.0);
            bw_b.partial_cmp(&bw_a)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.link_class.priority_rank().cmp(&a.link_class.priority_rank()))
                .then_with(|| a.node_id.cmp(&b.node_id))
        });

        for w in sorted {
            let w_usable_mb = safe_usable_vram_mb(w);
            let w_usable = w_usable_mb as f64;
            let w_ram_usable = (w.ram_total_mb as f64) * 0.65;
            let can_full_gpu = w_usable >= (model_gguf_mb as f64 + 1024.0);
            let can_partial_offload = w_usable >= 4096.0
                && (w_usable + w_ram_usable) >= (model_gguf_mb as f64 + 2048.0);
            let has_cached_model = !model_digest.is_empty()
                && w.cached_model_digests.iter().any(|d| d == model_digest);
            let has_disk_for_replica = w.free_disk_gb > 0.0
                && (w.free_disk_gb * 1024.0) >= (model_gguf_mb as f64 + 16384.0);
            let can_dsv41_nvme_replica = is_dsv41_cross_layer_kv
                && w_usable >= 8192.0
                && (has_cached_model || has_disk_for_replica);

            if draft_assignment.is_none()
                && !opts.draft_demoted
                && speculative_draft_beats_solo(model_tag, opts)
                && w.llama_cpp_ready
                && find_compatible_draft_model(w, model_tag, opts.draft_model_hint.as_deref())
                    .is_some()
            {
                let draft = find_compatible_draft_model(
                    w,
                    model_tag,
                    opts.draft_model_hint.as_deref(),
                )
                .unwrap();
                let draft_port = DEFAULT_HELPER_DRAFT_PORT;
                let helper_url = format!("http://{}:{draft_port}", w.preferred_ip);
                draft_assignment = Some(DraftHelperAssignment {
                    node_id: w.node_id.clone(),
                    draft_model_tag: draft.tag.clone(),
                    draft_model_path: draft.path.clone(),
                    helper_url,
                    link_class: w.link_class,
                });
                assignments.push(PlannedInferenceNode {
                    node_id: w.node_id.clone(),
                    role: InferenceRole::DraftHelper,
                    max_slots: 1,
                    weight: 0.0,
                    gpu_layers: 99,
                    work_unit: WorkUnitSpec::DraftHelper {
                        target_model_digest: model_digest.to_string(),
                        draft_model_tag: draft.tag.clone(),
                        draft_model_path: draft.path.clone(),
                        draft_port,
                        verifyd_port: DEFAULT_VERIFYD_PORT,
                        coordinator_ip: coordinator_ip.to_string(),
                        kv_cache_type: effective_kv.to_string(),
                        ctx_size: Some(ctx_size),
                    },
                });
                let alloc = draft.size_mb.max(1024).min(w.vram_total_mb);
                let vram_pct = if w.vram_total_mb > 0 {
                    ((alloc as f64 / w.vram_total_mb as f64) * 100.0).clamp(0.0, 100.0)
                } else {
                    0.0
                };
                worker_activities.insert(
                    w.node_id.clone(),
                    NodeActivitySummary {
                        node_id: w.node_id.clone(),
                        host_name: if w.host_name.is_empty() { w.node_id.clone() } else { w.host_name.clone() },
                        gpu_name: if w.gpu_name.is_empty() { "GPU".to_string() } else { w.gpu_name.clone() },
                        vram_total_mb: w.vram_total_mb,
                        link_class: w.link_class,
                        precise_activity: format!(
                            "Speculative Drafter · {} (:{draft_port})",
                            draft.tag
                        ),
                        expected_vram_load_pct: (vram_pct * 10.0).round() / 10.0,
                        expected_compute_load_pct: 60.0,
                        allocated_vram_mb: alloc,
                        stage_index: None,
                        total_stages: None,
                    },
                );
            } else if w.llama_cpp_ready
                && (can_full_gpu || can_partial_offload || can_dsv41_nvme_replica)
            {
                let slot_port = if w.local_inference_port > 0 {
                    w.local_inference_port
                } else {
                    DEFAULT_SLOT_GUARD_PORT
                };
                let slots = if can_full_gpu {
                    ((w_usable / 4096.0).floor() as u32).clamp(1, primary_max_slots.max(4))
                } else {
                    1
                };
                let gpu_layers = if can_full_gpu || can_dsv41_nvme_replica {
                    99
                } else {
                    (((w_usable - 2048.0).max(2048.0) / (model_gguf_mb.max(1) as f64)) * 40.0)
                        .round()
                        .clamp(8.0, 99.0) as i32
                };
                let link_mult = if w.link_class.is_wired() { 1.0 } else { 0.85 };
                let full_speed_replica = can_full_gpu || (can_dsv41_nvme_replica && w.link_class.is_wired());
                // Strict Full-GPU & Wi-Fi latency gating: Wi-Fi and partial-offload workers never
                // outrank an idle local primary on single-stream tie-break, only absorbing overflow
                // or scaling concurrent requests linearly with 0 ms single-request latency overhead.
                let raw_weight = if full_speed_replica {
                    estimate_sku_free_throughput_weight(w, TrainingTier::FullGpu, 1.0) * link_mult
                } else {
                    (0.12 * link_mult).min(0.14)
                };
                let weight = if !w.link_class.is_wired() || !full_speed_replica {
                    raw_weight.min((primary_weight * 0.90).max(0.10))
                } else {
                    raw_weight
                };
                router_workers.push(RouterBackendEntry {
                    node_id: w.node_id.clone(),
                    base_url: format!("http://{}:{slot_port}", w.preferred_ip),
                    max_slots: slots,
                    weight,
                    auth_token: auth_token.to_string(),
                    link_class: w.link_class,
                });
                assignments.push(PlannedInferenceNode {
                    node_id: w.node_id.clone(),
                    role: InferenceRole::SlotWorker,
                    max_slots: slots,
                    weight,
                    gpu_layers,
                    work_unit: WorkUnitSpec::SlotWorker {
                        model_tag: model_tag.to_string(),
                        model_digest: model_digest.to_string(),
                        slot_guard_port: slot_port,
                        local_llama_port: 11436,
                        parallel_slots: slots,
                        ctx_size,
                        gpu_layers,
                        coordinator_ip: coordinator_ip.to_string(),
                        kv_cache_type: effective_kv.to_string(),
                    },
                });
                let alloc = if can_full_gpu {
                    needed_mb_u64.min(w.vram_total_mb)
                } else {
                    w_usable_mb
                };
                let vram_pct = if w.vram_total_mb > 0 {
                    ((alloc as f64 / w.vram_total_mb as f64) * 100.0).clamp(0.0, 100.0)
                } else {
                    0.0
                };
                let desc = if can_full_gpu {
                    if weight > primary_weight {
                        format!("Slot Worker · Fastest-GPU primary ({slots} slots, :{slot_port})")
                    } else {
                        format!("Slot Worker · Full-VRAM replica ({slots} slots, :{slot_port})")
                    }
                } else {
                    format!("Slot Worker · Overflow partial offload ({gpu_layers}L GPU, :{slot_port})")
                };
                worker_activities.insert(
                    w.node_id.clone(),
                    NodeActivitySummary {
                        node_id: w.node_id.clone(),
                        host_name: if w.host_name.is_empty() { w.node_id.clone() } else { w.host_name.clone() },
                        gpu_name: if w.gpu_name.is_empty() { "GPU".to_string() } else { w.gpu_name.clone() },
                        vram_total_mb: w.vram_total_mb,
                        link_class: w.link_class,
                        precise_activity: desc,
                        expected_vram_load_pct: (vram_pct * 10.0).round() / 10.0,
                        expected_compute_load_pct: if can_full_gpu { 80.0 } else { 35.0 },
                        allocated_vram_mb: alloc,
                        stage_index: None,
                        total_stages: None,
                    },
                );
            } else {
                assignments.push(PlannedInferenceNode {
                    node_id: w.node_id.clone(),
                    role: InferenceRole::Offline,
                    max_slots: 0,
                    weight: 0.0,
                    gpu_layers: 0,
                    work_unit: WorkUnitSpec::Standby,
                });
                worker_activities.insert(
                    w.node_id.clone(),
                    build_standby_activity(w, "Standby · Insufficient VRAM/RAM for replica".to_string()),
                );
            }
        }
    }

    let pool_mode = match (!rpc_endpoints.is_empty(), !router_workers.is_empty(), draft_assignment.is_some()) {
        (false, false, false) => InferencePoolMode::Solo,
        (true, false, false) => InferencePoolMode::WiredRpc,
        (false, false, true) => InferencePoolMode::SpeculativeDraft,
        (false, true, false) => InferencePoolMode::ParallelSlots,
        (true, true, _) | (true, _, true) | (false, true, true) => InferencePoolMode::Hybrid,
    };

    // Build exact device_order, tensor_split, per_node_layers, and remote byte estimates when RPC is active.
    let mut device_order = Vec::new();
    let mut split_mode = None;
    let mut tensor_split = Vec::new();
    let mut per_node_layers = Vec::new();
    let mut remote_rpc_bytes_estimate = 0u64;
    let mut slowest_rpc_link_class = primary_node.link_class;

    if !rpc_endpoints.is_empty() {
        split_mode = Some("layer".to_string());
        device_order.push("CUDA0".to_string());
        for idx in 0..rpc_endpoints.len() {
            device_order.push(format!("RPC{idx}"));
        }

        // Reserve fixed CUDA0 primary overhead (token embeddings, output head, cuBLAS workspace,
        // and compute scratch buffers) before computing layer-split ratios so CUDA0 never OOMs
        // while remote RPC GPUs sit with spare VRAM.
        const PRIMARY_CUDA0_FIXED_OVERHEAD_MB: u64 = 3_584;
        let primary_layer_budget = primary_usable_mb
            .saturating_sub(PRIMARY_CUDA0_FIXED_OVERHEAD_MB)
            .max(primary_usable_mb / 2)
            .max(1024);
        let mut usable_list: Vec<u64> = Vec::with_capacity(1 + rpc_workers.len());
        usable_list.push(primary_layer_budget);
        for w in &rpc_workers {
            usable_list.push(safe_usable_vram_mb(w).max(1024));
            if w.link_class.priority_rank() < slowest_rpc_link_class.priority_rank() {
                slowest_rpc_link_class = w.link_class;
            }
        }
        let strata_split_override: Option<&[f64]> = strata_plan.as_ref().and_then(|sp| {
            if !sp.tensor_split.is_empty()
                && sp.tensor_split.len() == 1 + rpc_workers.len()
                && !matches!(sp.offload, crate::strata::StrataOffloadDirective::FullGpu)
            {
                Some(sp.tensor_split.as_slice())
            } else {
                None
            }
        });
        if let Some(sp_ts) = strata_split_override {
            for &frac in sp_ts {
                tensor_split.push(((frac * 10_000.0).round() / 10_000.0).max(0.01));
            }
        } else {
            let total_usable: f64 = usable_list.iter().sum::<u64>().max(1) as f64;
            for &u in &usable_list {
                let frac = ((u as f64 / total_usable) * 100.0).round() / 100.0;
                tensor_split.push(frac.max(0.05));
            }
        }

        // Map contiguous layer ranges [layer_start..layer_end) across primary + RPC stages
        let total_usable: f64 = usable_list.iter().sum::<u64>().max(1) as f64;
        let total_stages = (1 + rpc_workers.len()) as u32;
        let mut cursor = 0u32;
        for stage_idx in 0..total_stages {
            let is_rpc = stage_idx > 0;
            let frac = strata_split_override
                .and_then(|ts| ts.get(stage_idx as usize).copied())
                .unwrap_or_else(|| usable_list[stage_idx as usize] as f64 / total_usable);
            let layer_count = if stage_idx + 1 == total_stages {
                total_layers.saturating_sub(cursor)
            } else {
                ((total_layers as f64) * frac).round().max(1.0) as u32
            };
            let layer_start = cursor;
            let layer_end = (cursor + layer_count).min(total_layers);
            cursor = layer_end;

            let allocated_mb = ((needed_mb * frac).round() as u64).min(if is_rpc {
                rpc_workers[(stage_idx - 1) as usize].vram_total_mb
            } else {
                primary_node.vram_total_mb
            });
            if is_rpc {
                remote_rpc_bytes_estimate = remote_rpc_bytes_estimate
                    .saturating_add(((model_gguf_mb as f64 * frac).round() as u64) * 1024 * 1024);
            }

            let node_ref = if is_rpc {
                rpc_workers[(stage_idx - 1) as usize]
            } else {
                primary_node
            };
            let dev_label = device_order[stage_idx as usize].clone();
            let ep = if is_rpc {
                Some(rpc_endpoints[(stage_idx - 1) as usize].clone())
            } else {
                None
            };
            let weight_val = tensor_split[stage_idx as usize];
            per_node_layers.push(PipelineInferenceStage {
                stage_index: stage_idx,
                node_id: node_ref.node_id.clone(),
                device_label: dev_label.clone(),
                layer_start,
                layer_end,
                allocated_vram_mb: allocated_mb,
                tensor_split_weight: weight_val,
                is_rpc,
                rpc_endpoint: ep,
            });

            if is_rpc {
                let effective_alloc_mb = if want_remote_moe_vram_tier {
                    safe_usable_vram_mb(node_ref).min(node_ref.vram_total_mb)
                } else {
                    allocated_mb
                };
                let vram_pct = if node_ref.vram_total_mb > 0 {
                    ((effective_alloc_mb as f64 / node_ref.vram_total_mb as f64) * 100.0)
                        .clamp(0.0, 100.0)
                } else {
                    0.0
                };
                let pct_split = (weight_val * 100.0).round();
                let rpc_port = if node_ref.rpc_server_port > 0 {
                    node_ref.rpc_server_port
                } else {
                    DEFAULT_RPC_GUARD_PORT
                };
                let activity_desc = if want_remote_moe_vram_tier {
                    format!(
                        "Remote MoE VRAM Tier · {} GDDR ({vram_pct:.0}% pool, :{rpc_port})",
                        format_gb(effective_alloc_mb),
                    )
                } else {
                    format!(
                        "Pipeline Stage {}/{total_stages} · Layers {layer_start}-{} ({pct_split:.0}% split, {}) · RPC Worker ({dev_label})",
                        stage_idx + 1,
                        layer_end.saturating_sub(1),
                        format_gb(allocated_mb),
                    )
                };
                worker_activities.insert(
                    node_ref.node_id.clone(),
                    NodeActivitySummary {
                        node_id: node_ref.node_id.clone(),
                        host_name: if node_ref.host_name.is_empty() {
                            node_ref.node_id.clone()
                        } else {
                            node_ref.host_name.clone()
                        },
                        gpu_name: if node_ref.gpu_name.is_empty() {
                            "GPU".to_string()
                        } else {
                            node_ref.gpu_name.clone()
                        },
                        vram_total_mb: node_ref.vram_total_mb,
                        link_class: node_ref.link_class,
                        precise_activity: activity_desc,
                        expected_vram_load_pct: (vram_pct * 10.0).round() / 10.0,
                        expected_compute_load_pct: if want_remote_moe_vram_tier { 75.0 } else { 70.0 },
                        allocated_vram_mb: effective_alloc_mb,
                        stage_index: Some(stage_idx),
                        total_stages: Some(total_stages),
                    },
                );
            }
        }
    }

    // Determine fastest GPU backend for single-stream routing
    let mut fastest_node = (primary_node.node_id.clone(), primary_weight);
    for rw in &router_workers {
        if rw.weight > fastest_node.1 {
            fastest_node = (rw.node_id.clone(), rw.weight);
        }
    }
    let fastest_primary_node_id = Some(fastest_node.0.clone());

    // Build complete ordered node_activities (primary first, then all remote workers)
    let mut node_activities = Vec::with_capacity(1 + remote_workers.len());
    let primary_activity = if let Some(stage0) = per_node_layers.first() {
        let total_stages = per_node_layers.len() as u32;
        let vram_pct = if primary_node.vram_total_mb > 0 {
            ((stage0.allocated_vram_mb as f64 / primary_node.vram_total_mb as f64) * 100.0)
                .clamp(0.0, 100.0)
        } else {
            0.0
        };
        let pct_split = (stage0.tensor_split_weight * 100.0).round();
        NodeActivitySummary {
            node_id: primary_node.node_id.clone(),
            host_name: if primary_node.host_name.is_empty() {
                primary_node.node_id.clone()
            } else {
                primary_node.host_name.clone()
            },
            gpu_name: if primary_node.gpu_name.is_empty() {
                "Primary GPU".to_string()
            } else {
                primary_node.gpu_name.clone()
            },
            vram_total_mb: primary_node.vram_total_mb,
            link_class: primary_node.link_class,
            precise_activity: if want_remote_moe_vram_tier {
                format!(
                    "Cluster Server · Local Trunk + {} Remote MoE GPU{} ({} local)",
                    rpc_workers.len(),
                    if rpc_workers.len() == 1 { "" } else { "s" },
                    format_gb(primary_usable_mb),
                )
            } else {
                format!(
                    "Pipeline Stage 1/{total_stages} · Layers {}-{} ({pct_split:.0}% split, {}) · Primary RPC Host (CUDA0)",
                    stage0.layer_start,
                    stage0.layer_end.saturating_sub(1),
                    format_gb(stage0.allocated_vram_mb),
                )
            },
            expected_vram_load_pct: (vram_pct * 10.0).round() / 10.0,
            expected_compute_load_pct: 85.0,
            allocated_vram_mb: stage0.allocated_vram_mb,
            stage_index: Some(0),
            total_stages: Some(total_stages),
        }
    } else {
        let alloc = needed_mb_u64.min(primary_node.vram_total_mb);
        let vram_pct = if primary_node.vram_total_mb > 0 {
            ((alloc as f64 / primary_node.vram_total_mb as f64) * 100.0).clamp(0.0, 100.0)
        } else {
            0.0
        };
        let desc = if let Some(ref d) = draft_assignment {
            format!(
                "Speculative Target · Verifying {} drafts from {}",
                d.draft_model_tag, d.node_id
            )
        } else if !router_workers.is_empty() {
            if fastest_node.0 == primary_node.node_id {
                format!(
                    "Slot Host · Fastest-GPU primary (up to {} slots)",
                    primary_max_slots.max(1)
                )
            } else {
                format!(
                    "Slot Host · Secondary parallel slots (up to {} slots)",
                    primary_max_slots.max(1)
                )
            }
        } else {
            format!(
                "{} · {} ({} allocated)",
                if opts.force_pipeline_pool || !remote_workers.is_empty() {
                    "Cluster Server"
                } else {
                    "Solo Host"
                },
                model_tag,
                format_gb(alloc)
            )
        };
        NodeActivitySummary {
            node_id: primary_node.node_id.clone(),
            host_name: if primary_node.host_name.is_empty() {
                primary_node.node_id.clone()
            } else {
                primary_node.host_name.clone()
            },
            gpu_name: if primary_node.gpu_name.is_empty() {
                "Primary GPU".to_string()
            } else {
                primary_node.gpu_name.clone()
            },
            vram_total_mb: primary_node.vram_total_mb,
            link_class: primary_node.link_class,
            precise_activity: desc,
            expected_vram_load_pct: (vram_pct * 10.0).round() / 10.0,
            expected_compute_load_pct: 85.0,
            allocated_vram_mb: alloc,
            stage_index: None,
            total_stages: None,
        }
    };
    node_activities.push(primary_activity);
    for w in remote_workers {
        if let Some(act) = worker_activities.remove(&w.node_id) {
            node_activities.push(act);
        } else {
            let reason = if !w.online {
                "Offline".to_string()
            } else if !w.contribute_hardware {
                "Standby · Contribute OFF".to_string()
            } else {
                "Standby".to_string()
            };
            node_activities.push(build_standby_activity(w, reason));
        }
    }

    let reason = match pool_mode {
        InferencePoolMode::Solo => "solo_workers_insufficient_for_model".to_string(),
        InferencePoolMode::WiredRpc => format!(
            "pipeline_rpc_pool ({} RPC endpoints, device_order={}, split={:?}, needed={:.0} MiB)",
            rpc_endpoints.len(),
            device_order.join(","),
            tensor_split,
            needed_mb
        ),
        InferencePoolMode::SpeculativeDraft => format!(
            "speculative_draft_pool (draft helper {} serving {})",
            draft_assignment
                .as_ref()
                .map(|d| d.node_id.as_str())
                .unwrap_or("unknown"),
            draft_assignment
                .as_ref()
                .map(|d| d.draft_model_tag.as_str())
                .unwrap_or("draft"),
        ),
        InferencePoolMode::ParallelSlots => format!(
            "parallel_slot_pool (primary + {} worker slot backends, fastest={})",
            router_workers.len(),
            fastest_node.0
        ),
        InferencePoolMode::Hybrid => format!(
            "hybrid_pool ({} RPC endpoints + {} slot workers + draft={})",
            rpc_endpoints.len(),
            router_workers.len(),
            draft_assignment.is_some()
        ),
    };

    let desired_topology_fingerprint = compute_topology_fingerprint(
        pool_mode,
        model_digest,
        ctx_size,
        effective_kv,
        &device_order,
        &rpc_endpoints,
        &tensor_split,
        draft_assignment.as_ref(),
        &router_workers,
    );

    InferencePoolPlan {
        pool_mode,
        rpc_endpoints,
        device_order,
        split_mode,
        tensor_split,
        per_node_layers,
        node_activities,
        draft_assignment,
        fastest_primary_node_id,
        remote_rpc_bytes_estimate,
        slowest_rpc_link_class,
        desired_topology_fingerprint,
        assignments,
        router_payload: RouterBackendsPushPayload {
            cluster_epoch,
            pool_mode,
            rpc_reconfiguring: false,
            primary: primary_entry,
            workers: router_workers,
        },
        strata_plan,
        reason,
    }
}

fn find_peer_override<'a>(
    config: &'a ClusterConfig,
    node: &NodeHardwareProfile,
) -> Option<&'a ClusterPeerOverride> {
    config.peer_overrides.iter().find(|ov| {
        (!ov.node_id.is_empty() && ov.node_id.eq_ignore_ascii_case(&node.node_id))
            || (!ov.lan_ip.is_empty() && ov.lan_ip == node.lan_ip)
    })
}

fn is_host_hardware_excluded(node: &NodeHardwareProfile, config: &ClusterConfig) -> bool {
    if node.effective_node_mode().is_server() {
        return false;
    }
    if let Some(ov) = find_peer_override(config, node) {
        if let Some(contrib) = ov.contribute_host_hardware {
            return !contrib;
        }
    }
    !node.contribute_host_hardware
}

/// Plans heterogeneous multi-PC training shards across online eligible GPUs (migrated from deleted `halda.rs`).
#[allow(clippy::too_many_arguments)]
pub fn plan_cluster_training_shards(
    base_model: &str,
    method: &str,
    nodes: &[NodeHardwareProfile],
    config: &ClusterConfig,
    req_strategy: Option<ClusterTrainSyncStrategy>,
    req_sync_every_steps: Option<u32>,
    req_total_rounds: Option<u32>,
    req_include_contributing_host: Option<bool>,
) -> ClusterTrainingPlan {
    let sync_strategy = req_strategy.unwrap_or(config.training.sync_strategy);
    let sync_every_steps = req_sync_every_steps
        .unwrap_or(config.training.sync_every_steps)
        .clamp(1, 512);
    let total_rounds = req_total_rounds.unwrap_or(10).clamp(1, 10_000);
    let include_contributing_host =
        req_include_contributing_host.unwrap_or(config.training.include_contributing_host);
    let mut advisories = Vec::new();

    let mut scored_included: Vec<(f64, ClusterTrainParticipant)> = Vec::new();
    let mut excluded_nodes: Vec<ClusterTrainParticipant> = Vec::new();

    for node in nodes {
        let eff_mode = node.effective_node_mode();
        let is_dedicated_node = !node.is_coordinator
            && (node.node_id.to_ascii_lowercase().contains("node")
                || node.host_name.to_ascii_lowercase().contains("node")
                || node.node_id.to_ascii_lowercase().starts_with("backbone"));
        let gpu_count = node.gpus.len() as u32;
        let vram_total_mb = node.total_vram_mb();
        let gpu_name = node
            .gpus
            .first()
            .map(|g| g.name.clone())
            .unwrap_or_default();
        let est_fp16_tflops: f64 = node
            .gpus
            .iter()
            .map(|g| {
                if g.compute_tflops_fp16 > 0.0 {
                    g.compute_tflops_fp16
                } else {
                    (g.vram_total_mb as f64 / 1024.0) * 3.5
                }
            })
            .sum();

        let device_backend = crate::cluster::container_train::classify_gpu_vendor_name(&gpu_name)
            .as_str()
            .to_string();
        let make_participant = |included: bool, reason: Option<String>, status: &str| {
            ClusterTrainParticipant {
                node_id: node.node_id.clone(),
                host_name: node.host_name.clone(),
                lan_ip: node.lan_ip.clone(),
                node_mode: eff_mode,
                contribute_host_hardware: node.contribute_host_hardware,
                is_dedicated_node,
                link_class: node.link_class,
                gpu_name: gpu_name.clone(),
                gpu_count,
                vram_total_mb,
                est_fp16_tflops: (est_fp16_tflops * 10.0).round() / 10.0,
                shard_percent: 0.0,
                shard_index: 0,
                included,
                excluded_reason: reason,
                last_completed_round: 0,
                status: status.to_string(),
                device_backend: Some(device_backend.clone()),
                ..ClusterTrainParticipant::default()
            }
        };

        if !node.online {
            excluded_nodes.push(make_participant(
                false,
                Some("Node offline".to_string()),
                "offline",
            ));
            continue;
        }
        if is_host_hardware_excluded(node, config) {
            excluded_nodes.push(make_participant(
                false,
                Some("Host hardware contribution disabled".to_string()),
                "excluded",
            ));
            continue;
        }
        if eff_mode == ClusterMachineRole::Host
            && !is_dedicated_node
            && !include_contributing_host
        {
            excluded_nodes.push(make_participant(
                false,
                Some("Excluded by cluster training includeContributingHost=false".to_string()),
                "excluded",
            ));
            continue;
        }
        if let Some(ov) = find_peer_override(config, node) {
            if ov
                .preferred_role
                .as_deref()
                .is_some_and(|r| r.eq_ignore_ascii_case("disabled") || r.eq_ignore_ascii_case("offline"))
            {
                excluded_nodes.push(make_participant(
                    false,
                    Some("Disabled by peer override".to_string()),
                    "excluded",
                ));
                continue;
            }
        }
        if gpu_count == 0 || vram_total_mb == 0 {
            excluded_nodes.push(make_participant(
                false,
                Some("No training-capable GPU detected".to_string()),
                "excluded",
            ));
            continue;
        }

        if sync_strategy == ClusterTrainSyncStrategy::SyncDdpGloo
            && node.link_class == LinkClass::Wifi
            && !node.is_coordinator
        {
            advisories.push(format!(
                "Node '{}' ({}) is on Wi-Fi while SyncDdpGloo is selected; DiLoCo is recommended to avoid Wi-Fi step stalls.",
                node.host_name, node.lan_ip
            ));
        }

        let vram_gb = (vram_total_mb as f64) / 1024.0;
        let bw_gbps = node.raw_gpu_bw_gbps().max(100.0);
        let score = (est_fp16_tflops.max(1.0) * 0.6) + (vram_gb.max(1.0) * 2.5) + (bw_gbps * 0.05);
        scored_included.push((score, make_participant(true, None, "ready")));
    }

    scored_included.sort_by(|(sa, pa), (sb, pb)| {
        pb.node_mode
            .is_server()
            .cmp(&pa.node_mode.is_server())
            .then_with(|| sb.partial_cmp(sa).unwrap_or(Ordering::Equal))
            .then_with(|| pa.node_id.cmp(&pb.node_id))
    });

    let total_score: f64 = scored_included.iter().map(|(s, _)| *s).sum();
    let mut participants: Vec<ClusterTrainParticipant> = Vec::with_capacity(scored_included.len());
    let mut assigned_pct_sum = 0.0_f64;
    let count = scored_included.len();

    for (idx, (score, mut p)) in scored_included.into_iter().enumerate() {
        p.shard_index = idx;
        let pct = if idx + 1 == count {
            ((100.0 - assigned_pct_sum) * 100.0).round() / 100.0
        } else if total_score > 0.0 {
            (((score / total_score) * 100.0) * 100.0).round() / 100.0
        } else {
            ((100.0 / (count as f64)) * 100.0).round() / 100.0
        };
        assigned_pct_sum += pct;
        p.shard_percent = pct.max(0.0);
        participants.push(p);
    }

    if participants.is_empty() {
        advisories.push(
            "No eligible GPU participants available for cluster training (verify Server/Host contribution toggle and GPU availability)."
                .to_string(),
        );
    }

    let active_gpu_count: u32 = participants.iter().map(|p| p.gpu_count).sum();
    let combined_vram_mb: u64 = participants.iter().map(|p| p.vram_total_mb).sum();

    let primary_hw_backend = participants
        .first()
        .and_then(|p| p.device_backend.clone())
        .unwrap_or_else(|| "cpu".to_string());
    ClusterTrainingPlan {
        plan_id: Uuid::new_v4().to_string(),
        base_model: base_model.trim().to_string(),
        method: method.trim().to_ascii_lowercase(),
        sync_strategy,
        sync_every_steps,
        total_rounds,
        outer_lr: config.training.outer_lr,
        outer_momentum: config.training.outer_momentum,
        network_link_mode: config.network_link_mode,
        active_gpu_count,
        combined_vram_mb,
        participants,
        excluded_nodes,
        advisories,
        container_engine: config.training.container_engine,
        trainer_backend: crate::cluster::container_train::normalize_trainer_backend(
            &config.training.trainer_backend,
        ),
        parallelism_mode: crate::cluster::container_train::parallelism_mode_to_container_arg(
            config.training.parallelism_mode,
        )
        .to_string(),
        hardware_backend: primary_hw_backend,
        require_cluster: config.training.require_cluster,
        ..ClusterTrainingPlan::default()
    }
}

#[cfg(test)]
#[path = "compute_planner_tests.rs"]
mod tests;
