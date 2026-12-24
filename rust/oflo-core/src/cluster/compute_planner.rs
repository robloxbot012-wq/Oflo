use crate::cluster::models::{
    ClusterNodeCapability, InferencePoolMode, InferenceRole, MoEModelProfile, ParallelismMode,
    PipelineStagePlan, RoundTrainingRecipe, RouterBackendEntry, RouterBackendsPushPayload,
    TrainMethod, TrainingTier, WireLinkClass, WorkUnitSpec,
    DEFAULT_RPC_BACKEND_PORT, DEFAULT_RPC_GUARD_PORT, DEFAULT_SLOT_GUARD_PORT,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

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

    /// Infers a reasonable hardware-agnostic architecture spec from model tag + optional byte size
    /// when a caller omits the full `model` object (e.g. Python `begin_round` with `baseModelTag`).
    /// Caps inflated multi-blob Ollama manifest sizes against realistic quantization weight footprints
    /// so auxiliary blobs do not falsely bloat `base_weights_mb` or `gguf_size_mb`.
    pub fn infer_from_tag_and_bytes(tag: &str, digest: &str, size_bytes: u64) -> Self {
        let low = tag.to_ascii_lowercase();
        let mut param_count_b: f64 = 0.0;
        let mut active_param_count_b: f64 = 0.0;
        let mut num_experts: u32 = 1;
        let mut active_experts: u32 = 1;

        for tok in low.split(|c: char| !c.is_ascii_alphanumeric() && c != '.') {
            if let Some(rest) = tok.strip_prefix('a').and_then(|s| s.strip_suffix('b')) {
                if let Ok(v) = rest.parse::<f64>() {
                    if v > 0.0 && v <= 200.0 {
                        active_param_count_b = v;
                        num_experts = 128;
                        active_experts = 8;
                    }
                }
            } else if let Some(num_s) = tok.strip_suffix('b') {
                if let Ok(v) = num_s.parse::<f64>() {
                    if v >= 0.1 && v <= 1000.0 && param_count_b <= 0.0 {
                        param_count_b = v;
                    }
                }
            }
        }

        let quant_bits: f64 = if low.contains("iq4_xs") || low.contains("iq4xs") {
            4.05
        } else if low.contains("q4_0") || low.contains("q40") {
            4.15
        } else if low.contains("q4_k") || low.contains("q4km") || low.contains("q4ks") || low.contains("q4_") {
            4.5
        } else if low.contains("q3_k") || low.contains("q3km") || low.contains("iq3") {
            3.5
        } else if low.contains("q2_k") || low.contains("iq2") {
            2.6
        } else if low.contains("q5_k") || low.contains("q5km") || low.contains("q5_0") {
            5.5
        } else if low.contains("q6_k") || low.contains("q6k") {
            6.5
        } else if low.contains("q8_0") || low.contains("q8") {
            8.0
        } else if low.contains("bf16") || low.contains("fp16") || low.contains("f16") {
            16.0
        } else {
            4.0
        };

        let parsed_params_from_tag = param_count_b > 0.0;
        if !parsed_params_from_tag {
            if size_bytes > 0 {
                let bytes_per_param = ((quant_bits / 8.0) * 1.08).max(0.35);
                param_count_b = ((size_bytes as f64) / (1024.0 * 1024.0 * 1024.0) / bytes_per_param)
                    .clamp(0.5, 400.0);
            } else {
                param_count_b = 7.0;
            }
        }
        if active_param_count_b <= 0.0 {
            active_param_count_b = param_count_b;
        }
        if num_experts > 1 && param_count_b < 20.0 {
            num_experts = 64;
        }
        let num_layers = if param_count_b >= 60.0 { 80 }
            else if param_count_b >= 25.0 { 40 }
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
        // When param count is known from the model tag, cap inflated multi-blob Ollama manifest sizes
        // (>115% of expected weights) so secondary blobs do not falsely exclude Tier-2 CpuOffload nodes.
        let expected_weights_mb = (param_count_b * 1024.0 * (quant_bits / 8.0) * 1.08)
            .round()
            .max(256.0) as u64;
        let gguf_size_mb = if size_bytes > 0 {
            let raw_mb = (size_bytes / (1024 * 1024)).max(256);
            if parsed_params_from_tag && raw_mb > (expected_weights_mb.saturating_mul(115) / 100) {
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
    for cand in [req, 64, 32, 24, 16, 12, 8, 4] {
        if cand > req {
            continue;
        }
        let b = estimate_training_memory_mb(model, 1, max_seq_len.max(512), cand, node.unsloth_available);
        let min_gpu_layers = (model.num_layers / 4).max(4).min(model.num_layers);
        let max_offload = model.num_layers.saturating_sub(min_gpu_layers) as f64;
        let max_total_pool = usable_vram_mb + (max_offload * b.per_layer_weights_mb) + b.embedding_mb;
        if b.total_full_gpu_mb <= max_total_pool && (b.lora_optimizer_mb + 256.0) <= usable_vram_mb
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

/// Computes asymmetric VRAM-proportional `layers_per_stage` pipeline splits, accounting for
/// `embed_tokens` on Stage 0 and `lm_head` on Stage `P-1`.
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
    let eff_weights: Vec<f64> = usable_vram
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
    let counts = hamilton_apportion_steps(&eff_weights, total_layers);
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
    let t = ip.trim();
    t.starts_with("192.168.137.") || t.starts_with("169.254.")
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

    // Pass 1: classify each device to compute `min_i max_safe_lora_r_i`.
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
    let min_safe_r = pass1_fits
        .iter()
        .filter(|f| matches!(f.tier, TrainingTier::FullGpu | TrainingTier::CpuOffload))
        .map(|f| f.max_safe_lora_r.max(4))
        .min()
        .unwrap_or(req_r);
    let shared_r = req_r.min(min_safe_r).max(4);
    let shared_alpha = if lora_alpha == 0 {
        shared_r.saturating_mul(2)
    } else if shared_r < req_r {
        ((lora_alpha as f64) * (shared_r as f64 / req_r as f64))
            .round()
            .max(1.0) as u32
    } else {
        lora_alpha
    };

    // Pass 2: re-plan fits with the unified safe LoRA rank.
    let fits: Vec<NodeTrainingFit> = expanded_nodes
        .iter()
        .map(|n| {
            classify_node_training_fit_inner(
                n,
                model,
                shared_r,
                req_seq,
                eff_batch,
                opts.demotions.get(&n.node_id),
                is_warm_training_node(&n.node_id, &opts.warm_training_nodes),
            )
        })
        .collect();

    // Decide Data Parallel vs Pipeline Model Parallel (1F1B) for SFT.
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
                && !matches!(f.tier, TrainingTier::SoloExcluded)
                && opts
                    .demotions
                    .get(&n.node_id)
                    .is_none_or(|d| d.stage != DemotionStage::EvalOffload)
        })
        .collect();
    let any_offload_needed = gpu_candidates
        .iter()
        .any(|(_, f)| !matches!(f.tier, TrainingTier::FullGpu));
    let all_wired_or_local = gpu_candidates.iter().all(|(n, _)| {
        matches!(
            n.link_class,
            WireLinkClass::EthernetDirect | WireLinkClass::EthernetSwitch
        ) || n.gpu_device_index.is_some()
            || n.role.eq_ignore_ascii_case("server")
    });
    let est_full_b1 = estimate_training_memory_mb(model, 1, req_seq.min(1536), shared_r, true);
    let pooled_vram_mb: f64 = gpu_candidates
        .iter()
        .map(|(n, _)| {
            effective_usable_vram_mb(n, is_warm_training_node(&n.node_id, &opts.warm_training_nodes))
        })
        .sum();
    let pipeline_eliminates_offload =
        gpu_candidates.len() >= 2 && any_offload_needed && pooled_vram_mb >= est_full_b1.total_full_gpu_mb * 0.95;

    let selected_parallelism = if train_method != TrainMethod::Sft || gpu_candidates.len() < 2 {
        ParallelismMode::DataParallel
    } else {
        match opts.parallelism_mode {
            ParallelismMode::PipelineModelParallel => ParallelismMode::PipelineModelParallel,
            ParallelismMode::Hybrid => {
                if gpu_candidates.len() >= 4 {
                    ParallelismMode::Hybrid
                } else {
                    ParallelismMode::PipelineModelParallel
                }
            }
            ParallelismMode::DataParallel => ParallelismMode::DataParallel,
            ParallelismMode::Auto => {
                if opts.pipeline_stage0_supported && pipeline_eliminates_offload && all_wired_or_local {
                    ParallelismMode::PipelineModelParallel
                } else {
                    ParallelismMode::DataParallel
                }
            }
        }
    };

    if matches!(
        selected_parallelism,
        ParallelismMode::PipelineModelParallel | ParallelismMode::Hybrid
    ) {
        let master_addr = resolve_pipeline_master_addr(
            opts.master_addr.as_deref(),
            &gpu_candidates,
            coordinator_base_url,
        );
        let master_port = opts.master_port.unwrap_or(DEFAULT_PIPELINE_MASTER_PORT);
        let stage_caps: Vec<&ClusterNodeCapability> = gpu_candidates.iter().map(|(n, _)| *n).collect();
        let stages = plan_pipeline_stages_with_warm(
            &stage_caps,
            model,
            &master_addr,
            master_port,
            0,
            &opts.warm_training_nodes,
        );
        let mut participants = Vec::with_capacity(expanded_nodes.len());
        for (i, (node, fit)) in expanded_nodes.iter().zip(fits.into_iter()).enumerate() {
            if let Some(sp) = stages.iter().find(|s| s.node_id == node.node_id).cloned() {
                let shard_url = format!(
                    "{}/oflo/cluster/train/rounds/{}/shard/{}",
                    coordinator_base_url.trim_end_matches('/'),
                    round,
                    node.node_id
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
                };
                participants.push(PlannedRoundParticipant {
                    node_id: node.node_id.clone(),
                    fit: NodeTrainingFit {
                        max_safe_lora_r: shared_r,
                        ..fit
                    },
                    throughput_weight: 1.0,
                    shard_ratio: if i == 0 { 1.0 } else { 0.0 },
                    sample_start: 0,
                    sample_count: if i == 0 { total_samples } else { 0 },
                    assigned_steps: (total_samples.div_ceil(eff_batch as u64)).max(1) as u32,
                    max_safe_lora_r: shared_r,
                    allow_disk_offload: node.disk_offload_allowed || node.free_disk_gb >= 20.0,
                    effective_samples_per_sec: 1.0,
                    weight_source: "pipeline_stage".to_string(),
                    gpu_device_index: node.gpu_device_index,
                    work_unit,
                });
            } else if fit.tier == TrainingTier::EvalOffload {
                let work_unit = WorkUnitSpec::TrainEvalOffload {
                    session_id: session_id.to_string(),
                    round,
                    base_model_tag: model.model_tag.clone(),
                    base_model_digest: model.model_digest.clone(),
                    task_kinds: vec![
                        "anchor_eval".to_string(),
                        "fresh_eval".to_string(),
                        "blind_audit_eval".to_string(),
                        "dataset_scoring".to_string(),
                    ],
                    checkpoint_round: opts.base_checkpoint_round,
                    checkpoint_sha256: opts.base_checkpoint_sha256.clone(),
                    gpu_device_index: node.gpu_device_index,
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
            total_samples,
            parallelism_mode: selected_parallelism,
            pipeline_stages: stages,
            recipe: opts.recipe.clone(),
            participants,
        };
    }

    // --- Data Parallelism (DiLoCo) with Cohort-Calibrated Prior & Hamilton Alignment ---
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

    let mut participants = Vec::with_capacity(fits.len());
    let mut cursor = 0u64;

    for (idx, fit) in fits.into_iter().enumerate() {
        let w = weights[idx];
        let src = weight_sources[idx].to_string();
        let node_disk_ok = fit.allow_disk_offload;
        let gpu_idx = fit.gpu_device_index;
        let seq_cap = fit.max_seq_len_cap;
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
                let shard_url = format!(
                    "{}/oflo/cluster/train/rounds/{}/shard/{}",
                    coordinator_base_url.trim_end_matches('/'),
                    round,
                    fit.node_id
                );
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
                    work_unit,
                });
            }
            TrainingTier::EvalOffload => {
                let work_unit = WorkUnitSpec::TrainEvalOffload {
                    session_id: session_id.to_string(),
                    round,
                    base_model_tag: model.model_tag.clone(),
                    base_model_digest: model.model_digest.clone(),
                    task_kinds: vec![
                        "anchor_eval".to_string(),
                        "fresh_eval".to_string(),
                        "blind_audit_eval".to_string(),
                        "grpo_rollout".to_string(),
                        "dataset_scoring".to_string(),
                    ],
                    checkpoint_round: opts.base_checkpoint_round,
                    checkpoint_sha256: opts.base_checkpoint_sha256.clone(),
                    gpu_device_index: gpu_idx,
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
        parallelism_mode: ParallelismMode::DataParallel,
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

/// Result of `plan_inference_pool` driving both `WorkUnitSpec` dispatch and `jstack-router` backend pushes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InferencePoolPlan {
    pub pool_mode: InferencePoolMode,
    pub rpc_endpoints: Vec<String>,
    pub assignments: Vec<PlannedInferenceNode>,
    pub router_payload: RouterBackendsPushPayload,
    pub reason: String,
}

/// Dual-mode Cluster Inference planner:
/// - `Solo`: No eligible remote workers.
/// - `WiredRpc`: Model + KV exceeds primary solo VRAM and wired Ethernet workers unlock pooling.
/// - `ParallelSlots`: Model fits primary solo AND remote workers can serve local `slot_guard :11442` copies
///   with zero per-token network RTT, saturating ALL GPUs under concurrent load.
/// - `Hybrid`: Wired RPC backbone for oversized model + additional worker(s) serving parallel slots.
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
    let primary_usable = (primary_node.vram_total_mb as f64) * 0.90;
    let needed_mb = (model_gguf_mb + kv_cache_mb + 1024) as f64;
    let fits_primary_solo = primary_usable >= needed_mb;

    let eligible_workers: Vec<&ClusterNodeCapability> = remote_workers
        .iter()
        .filter(|w| w.contribute_hardware && w.online && w.vram_total_mb >= 4096)
        .collect();

    let primary_weight =
        estimate_sku_free_throughput_weight(primary_node, TrainingTier::FullGpu, 1.0);
    let primary_entry = RouterBackendEntry {
        node_id: primary_node.node_id.clone(),
        base_url: "http://127.0.0.1:11436".to_string(),
        max_slots: primary_max_slots.max(1),
        weight: primary_weight,
        auth_token: String::new(),
        link_class: primary_node.link_class,
    };

    if eligible_workers.is_empty() {
        return InferencePoolPlan {
            pool_mode: InferencePoolMode::Solo,
            rpc_endpoints: Vec::new(),
            assignments: vec![PlannedInferenceNode {
                node_id: primary_node.node_id.clone(),
                role: InferenceRole::Primary,
                max_slots: primary_max_slots.max(1),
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
            reason: "solo_no_eligible_remote_workers".to_string(),
        };
    }

    let mut assignments = vec![PlannedInferenceNode {
        node_id: primary_node.node_id.clone(),
        role: InferenceRole::Primary,
        max_slots: primary_max_slots.max(1),
        weight: primary_weight,
        gpu_layers: 99,
        work_unit: WorkUnitSpec::Standby,
    }];
    let mut rpc_endpoints = Vec::new();
    let mut router_workers = Vec::new();

    if !fits_primary_solo {
        // Model exceeds ServerPC solo VRAM -> assign wired Ethernet workers as RPC backbone until VRAM covers model,
        // and any leftover workers that can fit the model (or partial offload) become parallel slot workers -> Hybrid!
        let mut pooled_vram = primary_usable;
        let mut sorted = eligible_workers.clone();
        sorted.sort_by(|a, b| {
            b.link_class
                .priority_rank()
                .cmp(&a.link_class.priority_rank())
                .then_with(|| b.vram_total_mb.cmp(&a.vram_total_mb))
        });

        for w in sorted {
            let w_usable = (w.vram_total_mb as f64) * 0.90;
            if w.link_class.is_wired() && w.rpc_server_ready && pooled_vram < needed_mb {
                let rpc_port = if w.rpc_server_port > 0 {
                    w.rpc_server_port
                } else {
                    DEFAULT_RPC_GUARD_PORT
                };
                pooled_vram += w_usable;
                rpc_endpoints.push(format!("{}:{rpc_port}", w.preferred_ip));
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
            } else if w.llama_cpp_ready && w_usable >= (model_gguf_mb as f64 * 0.65) {
                let slot_port = if w.local_inference_port > 0 {
                    w.local_inference_port
                } else {
                    DEFAULT_SLOT_GUARD_PORT
                };
                let slots = ((w_usable / 4096.0).floor() as u32).clamp(1, primary_max_slots.max(2));
                let weight = estimate_sku_free_throughput_weight(w, TrainingTier::FullGpu, 1.0);
                let gpu_layers = if w_usable >= needed_mb { 99 } else { 32 };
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
                    },
                });
            } else {
                assignments.push(PlannedInferenceNode {
                    node_id: w.node_id.clone(),
                    role: InferenceRole::Offline,
                    max_slots: 0,
                    weight: 0.0,
                    gpu_layers: 0,
                    work_unit: WorkUnitSpec::Standby,
                });
            }
        }
    } else {
        // Model fits solo on primary -> ParallelSlots across all workers able to run local llama-server
        // (full GPU or partial CPU offload when host RAM covers spillover) so zero per-token RPC RTT is added!
        for w in eligible_workers {
            let w_usable = (w.vram_total_mb as f64) * 0.90;
            let w_ram_usable = (w.ram_total_mb as f64) * 0.65;
            let can_full_gpu = w_usable >= (model_gguf_mb as f64 + 1024.0);
            let can_partial_offload =
                w_usable >= 6144.0 && (w_usable + w_ram_usable) >= (model_gguf_mb as f64 + 4096.0);
            if w.llama_cpp_ready && (can_full_gpu || can_partial_offload) {
                let slot_port = if w.local_inference_port > 0 {
                    w.local_inference_port
                } else {
                    DEFAULT_SLOT_GUARD_PORT
                };
                let slots = if can_full_gpu {
                    ((w_usable / 4096.0).floor() as u32).clamp(1, primary_max_slots.max(4))
                } else {
                    ((w_usable / 8192.0).floor() as u32).clamp(1, 2)
                };
                let gpu_layers = if can_full_gpu {
                    99
                } else {
                    (((w_usable - 2048.0).max(2048.0) / (model_gguf_mb.max(1) as f64)) * 40.0)
                        .round()
                        .clamp(8.0, 99.0) as i32
                };
                let tier_proxy = if can_full_gpu {
                    TrainingTier::FullGpu
                } else {
                    TrainingTier::CpuOffload
                };
                let ratio = if can_full_gpu { 1.0 } else { (gpu_layers as f64 / 40.0).min(0.9) };
                let weight = estimate_sku_free_throughput_weight(w, tier_proxy, ratio);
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
                    },
                });
            } else {
                assignments.push(PlannedInferenceNode {
                    node_id: w.node_id.clone(),
                    role: InferenceRole::Offline,
                    max_slots: 0,
                    weight: 0.0,
                    gpu_layers: 0,
                    work_unit: WorkUnitSpec::Standby,
                });
            }
        }
    }

    let pool_mode = match (!rpc_endpoints.is_empty(), !router_workers.is_empty()) {
        (false, false) => InferencePoolMode::Solo,
        (true, false) => InferencePoolMode::WiredRpc,
        (false, true) => InferencePoolMode::ParallelSlots,
        (true, true) => InferencePoolMode::Hybrid,
    };

    let reason = match pool_mode {
        InferencePoolMode::Solo => "solo_workers_insufficient_for_model".to_string(),
        InferencePoolMode::WiredRpc => format!(
            "wired_rpc_pool ({} RPC endpoints unlocked oversized model {:.0} MiB)",
            rpc_endpoints.len(),
            needed_mb
        ),
        InferencePoolMode::ParallelSlots => format!(
            "parallel_slot_pool (primary + {} worker slot backends)",
            router_workers.len()
        ),
        InferencePoolMode::Hybrid => format!(
            "hybrid_pool ({} RPC endpoints + {} parallel slot workers)",
            rpc_endpoints.len(),
            router_workers.len()
        ),
    };

    InferencePoolPlan {
        pool_mode,
        rpc_endpoints,
        assignments,
        router_payload: RouterBackendsPushPayload {
            cluster_epoch,
            pool_mode,
            rpc_reconfiguring: false,
            primary: primary_entry,
            workers: router_workers,
        },
        reason,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[derive(Debug, Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct GoldenFixture {
        training_fit_cases: Vec<GoldenFitCase>,
        inference_pool_cases: Vec<GoldenInferenceCase>,
    }

    #[derive(Debug, Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct GoldenFitCase {
        name: String,
        node: ClusterNodeCapability,
        model: ModelArchitectureSpec,
        lora_r: u32,
        max_seq_len: u32,
        target_effective_batch: u32,
        expected_tier: TrainingTier,
        expect_offload_layers_gt_zero: bool,
        expect_unsloth_native_offload: bool,
    }

    #[derive(Debug, Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct GoldenInferenceCase {
        name: String,
        primary: ClusterNodeCapability,
        workers: Vec<ClusterNodeCapability>,
        model_gguf_mb: u64,
        kv_cache_mb: u64,
        expected_pool_mode: InferencePoolMode,
    }

    fn golden_fixture_path() -> PathBuf {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        manifest_dir
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("tests")
            .join("fixtures")
            .join("cluster_fit_golden.json")
    }

    #[test]
    fn golden_fit_matrix_matches_rust_planner_100_percent() {
        let path = golden_fixture_path();
        let raw = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("Failed reading golden fixture {}: {e}", path.display()));
        let fixture: GoldenFixture = serde_json::from_str(&raw).expect("valid golden json");
        assert!(fixture.training_fit_cases.len() >= 8);
        assert!(fixture.inference_pool_cases.len() >= 4);

        for tc in &fixture.training_fit_cases {
            let fit = classify_node_training_fit(
                &tc.node,
                &tc.model,
                tc.lora_r,
                tc.max_seq_len,
                tc.target_effective_batch,
            );
            assert_eq!(
                fit.tier, tc.expected_tier,
                "Case '{}' expected {:?}, got {:?} (reason: {})",
                tc.name, tc.expected_tier, fit.tier, fit.reason
            );
            assert_eq!(
                fit.offload_layers > 0,
                tc.expect_offload_layers_gt_zero,
                "Case '{}' offload_layers={} mismatch",
                tc.name,
                fit.offload_layers
            );
            assert_eq!(
                fit.use_unsloth_native_offload, tc.expect_unsloth_native_offload,
                "Case '{}' unsloth native offload mismatch",
                tc.name
            );
        }

        for ic in &fixture.inference_pool_cases {
            let ready_workers: Vec<ClusterNodeCapability> = ic
                .workers
                .iter()
                .cloned()
                .map(|mut w| {
                    w.llama_cpp_ready = true;
                    if w.link_class.is_wired() {
                        w.rpc_server_ready = true;
                    }
                    w
                })
                .collect();
            let plan = plan_inference_pool(
                1,
                "192.168.137.1",
                "secret-token-12345678901234567890",
                &ic.primary,
                &ready_workers,
                "test-model",
                "digest-abc",
                ic.model_gguf_mb,
                ic.kv_cache_mb,
                4,
                16384,
            );
            assert_eq!(
                plan.pool_mode, ic.expected_pool_mode,
                "Inference case '{}' expected {:?}, got {:?} ({})",
                ic.name, ic.expected_pool_mode, plan.pool_mode, plan.reason
            );
        }
    }

    #[test]
    fn training_round_enforces_unified_lora_shape_and_ema_reweighting() {
        let model = ModelArchitectureSpec {
            model_tag: "qwen4-35b-a3b:iq4xs".into(),
            model_digest: "sha256-35b".into(),
            param_count_b: 35.0,
            active_param_count_b: 3.0,
            num_layers: 40,
            hidden_size: 2048,
            intermediate_size: 1024,
            num_experts: 128,
            active_experts: 8,
            vocab_size: 151_936,
            quant_bits: 4.0,
            gguf_size_mb: 19_400,
        };
        let n1 = ClusterNodeCapability {
            node_id: "server".into(),
            role: "server".into(),
            contribute_hardware: true,
            online: true,
            vram_total_mb: 24_467,
            ram_total_mb: 65_536,
            ram_free_mb: 50_000,
            training_venv_ready: true,
            unsloth_available: true,
            llama_cpp_ready: true,
            ..ClusterNodeCapability::default()
        };
        let n2 = ClusterNodeCapability {
            node_id: "host".into(),
            role: "host".into(),
            contribute_hardware: true,
            online: true,
            vram_total_mb: 16_303,
            ram_total_mb: 65_536,
            ram_free_mb: 48_000,
            training_venv_ready: true,
            unsloth_available: true,
            llama_cpp_ready: true,
            ..ClusterNodeCapability::default()
        };
        let n3 = ClusterNodeCapability {
            node_id: "small-eval".into(),
            role: "node".into(),
            contribute_hardware: true,
            online: true,
            vram_total_mb: 8_192,
            ram_total_mb: 16_384,
            ram_free_mb: 10_000,
            training_venv_ready: true,
            unsloth_available: true,
            llama_cpp_ready: true,
            ..ClusterNodeCapability::default()
        };

        let mut ema = BTreeMap::new();
        ema.insert("server".to_string(), 3.0);
        ema.insert("host".to_string(), 1.0);

        let plan = plan_training_round(
            "sess-ema",
            2,
            "http://192.168.137.1:11438",
            &[n1, n2, n3],
            &model,
            16,
            32,
            vec!["q_proj".into(), "v_proj".into()],
            2048,
            8,
            20,
            1000,
            &ema,
        );

        assert!(!plan.solo_mode);
        let p_srv = plan.participants.iter().find(|p| p.node_id == "server").unwrap();
        let p_host = plan.participants.iter().find(|p| p.node_id == "host").unwrap();
        let p_eval = plan.participants.iter().find(|p| p.node_id == "small-eval").unwrap();

        assert_eq!(p_srv.fit.tier, TrainingTier::FullGpu);
        assert_eq!(p_host.fit.tier, TrainingTier::CpuOffload);
        assert_eq!(p_eval.fit.tier, TrainingTier::EvalOffload);

        // EMA 3:1 split aligned to H_i * B_eff (B_eff=8, S_target=125, reserve 1 base step each -> 123 remaining:
        // 1 + floor(123*0.75)=93 -> 93*8=744, 1 + ceil(123*0.25)=32 -> 32*8=256; sum=1000)
        assert_eq!(p_srv.sample_count, 744);
        assert_eq!(p_host.sample_count, 256);
        assert_eq!(p_srv.sample_count % 8, 0);
        assert_eq!(p_host.sample_count % 8, 0);
        assert_eq!(p_srv.sample_count + p_host.sample_count, 1000);
        assert_eq!(p_srv.assigned_steps + p_host.assigned_steps, 125);

        // Invariant 2: identical LoRA shape across Tier 1 and Tier 2 even though offload_layers differ
        match (&p_srv.work_unit, &p_host.work_unit) {
            (
                WorkUnitSpec::TrainShard {
                    lora_r: r1,
                    lora_alpha: a1,
                    target_modules: m1,
                    offload_layers: o1,
                    ..
                },
                WorkUnitSpec::TrainShard {
                    lora_r: r2,
                    lora_alpha: a2,
                    target_modules: m2,
                    offload_layers: o2,
                    ..
                },
            ) => {
                assert_eq!(r1, r2);
                assert_eq!(a1, a2);
                assert_eq!(m1, m2);
                assert_eq!(*o1, 0);
                assert!(*o2 > 0);
            }
            _ => panic!("Expected TrainShard for both server and host"),
        }
        assert!(matches!(p_eval.work_unit, WorkUnitSpec::TrainEvalOffload { .. }));

        // Verify EMA smoothing math
        let updated = update_ema_steps_per_sec(Some(2.0), 4.0, DEFAULT_THROUGHPUT_EMA_ALPHA);
        assert!((updated - 2.7).abs() < 1e-6);
    }

    #[test]
    fn server_24gb_plus_rtx5080_16gb_32gb_ram_on_35b_inflated_manifest_both_get_train_shard() {
        // Inflated multi-blob Ollama manifest (20.51 GB main GGUF + 11.52 GB secondary blob = 32.03 GB)
        let model = ModelArchitectureSpec::infer_from_tag_and_bytes(
            "qwen4-35b-a3b:iq4xs",
            "sha256:7ba9983ad09ee581bd1bd2722d915570b0b1639bf0034cfdbcae944c17f04265",
            32_034_705_728,
        );
        // Must cap inflated 30,550 MiB manifest size down to realistic ~19,600 MiB iq4xs weights
        assert!(
            model.gguf_size_mb <= 21_000 && model.gguf_size_mb >= 18_500,
            "Expected realistic capped gguf_size_mb around 19,600 MiB, got {}",
            model.gguf_size_mb
        );
        assert_eq!(model.num_layers, 40);

        let server = ClusterNodeCapability {
            node_id: "node-serverpc".into(),
            host_name: "ServerPC".into(),
            role: "server".into(),
            contribute_hardware: true,
            online: true,
            vram_total_mb: 24_576,
            vram_free_mb: 23_800,
            ram_total_mb: 65_536,
            ram_free_mb: 50_000,
            gpu_bw_gbps: Some(1008.0),
            training_venv_ready: true,
            unsloth_available: true,
            llama_cpp_ready: true,
            ..ClusterNodeCapability::default()
        };
        let host = ClusterNodeCapability {
            node_id: "node-desktop-ug77e1i".into(),
            host_name: "DESKTOP-UG77E1I".into(),
            role: "host".into(),
            contribute_hardware: true,
            online: true,
            vram_total_mb: 16_303,
            vram_free_mb: 15_600,
            ram_total_mb: 31_860,
            ram_free_mb: 17_200,
            gpu_bw_gbps: Some(960.0),
            training_venv_ready: true,
            unsloth_available: true,
            llama_cpp_ready: true,
            ..ClusterNodeCapability::default()
        };

        let plan = plan_training_round(
            "sess-live-dual",
            1,
            "http://192.168.137.1:11438",
            &[server, host.clone()],
            &model,
            16,
            32,
            Vec::new(),
            2048,
            8,
            20,
            1000,
            &BTreeMap::new(),
        );

        assert!(!plan.solo_mode, "Dual-GPU cluster must not fall back to solo_mode");
        let p_srv = plan.participants.iter().find(|p| p.node_id == "node-serverpc").unwrap();
        let p_host = plan.participants.iter().find(|p| p.node_id == "node-desktop-ug77e1i").unwrap();

        assert!(
            matches!(p_srv.fit.tier, TrainingTier::FullGpu | TrainingTier::CpuOffload),
            "ServerPC must be FullGpu or CpuOffload, got {:?}",
            p_srv.fit.tier
        );
        assert_eq!(
            p_host.fit.tier,
            TrainingTier::CpuOffload,
            "RTX 5080 must be Tier-2 CpuOffload (NEVER SoloExcluded), reason: {}",
            p_host.fit.reason
        );
        assert!(
            (16..=20).contains(&p_host.fit.offload_layers),
            "Expected 16..=20 offloaded layers out of 40, got {}",
            p_host.fit.offload_layers
        );
        assert!(p_host.fit.offload_embedding);
        assert!(p_host.fit.unsloth_tiled_mlp);
        assert_eq!(p_host.fit.max_seq_len, 1536);
        assert!(
            (0.35..=0.45).contains(&p_host.shard_ratio),
            "Expected RTX 5080 Round-1 shard ratio in 35-45%, got {:.3}",
            p_host.shard_ratio
        );
        assert!(matches!(p_srv.work_unit, WorkUnitSpec::TrainShard { .. }));
        assert!(matches!(p_host.work_unit, WorkUnitSpec::TrainShard { .. }));

        // Also confirm 14 GB free RAM edge case still qualifies as Tier-2 CpuOffload
        let mut host_low_free = host;
        host_low_free.ram_free_mb = 14_000;
        let fit_low = classify_node_training_fit(&host_low_free, &model, 16, 1536, 8);
        assert_eq!(fit_low.tier, TrainingTier::CpuOffload);
    }

    #[test]
    fn wired_worker_without_rpc_or_llama_ready_gets_standby_and_solo_pool() {
        let primary = ClusterNodeCapability {
            node_id: "srv".into(),
            role: "server".into(),
            contribute_hardware: true,
            online: true,
            vram_total_mb: 24_467,
            ram_total_mb: 65_536,
            link_class: crate::cluster::models::WireLinkClass::EthernetDirect,
            preferred_ip: "192.168.137.1".into(),
            llama_cpp_ready: true,
            rpc_server_ready: true,
            ..ClusterNodeCapability::default()
        };
        let unready_worker = ClusterNodeCapability {
            node_id: "host-16gb".into(),
            role: "host".into(),
            contribute_hardware: true,
            online: true,
            vram_total_mb: 16_303,
            ram_total_mb: 65_536,
            link_class: crate::cluster::models::WireLinkClass::EthernetDirect,
            preferred_ip: "192.168.137.2".into(),
            llama_cpp_ready: false,
            rpc_server_ready: false,
            ..ClusterNodeCapability::default()
        };

        // Case 1: Oversized model (!fits_primary_solo) + unready wired worker -> Solo + Standby (never RpcBackbone)
        let oversized_plan = plan_inference_pool(
            1,
            "192.168.137.1",
            "secret-token-12345678901234567890",
            &primary,
            &[unready_worker.clone()],
            "big-model",
            "digest-big",
            32_000,
            2_048,
            4,
            16_384,
        );
        assert_eq!(oversized_plan.pool_mode, InferencePoolMode::Solo);
        assert!(oversized_plan.rpc_endpoints.is_empty());
        assert!(oversized_plan.router_payload.workers.is_empty());
        let host_assignment = oversized_plan
            .assignments
            .iter()
            .find(|a| a.node_id == "host-16gb")
            .expect("unready worker must receive explicit Standby assignment");
        assert_eq!(host_assignment.role, InferenceRole::Offline);
        assert_eq!(host_assignment.work_unit, WorkUnitSpec::Standby);

        // Case 2: Model fits primary solo + unready wired worker -> Solo + Standby (never SlotWorker)
        let fits_plan = plan_inference_pool(
            2,
            "192.168.137.1",
            "secret-token-12345678901234567890",
            &primary,
            &[unready_worker.clone()],
            "small-model",
            "digest-small",
            19_400,
            1_500,
            4,
            16_384,
        );
        assert_eq!(fits_plan.pool_mode, InferencePoolMode::Solo);
        assert!(fits_plan.router_payload.workers.is_empty());
        let host_fits_assignment = fits_plan
            .assignments
            .iter()
            .find(|a| a.node_id == "host-16gb")
            .expect("unready worker must receive explicit Standby assignment");
        assert_eq!(host_fits_assignment.role, InferenceRole::Offline);
        assert_eq!(host_fits_assignment.work_unit, WorkUnitSpec::Standby);

        // Case 3: Once rpc_server_ready is true on wired worker, oversized model assigns RpcBackbone
        let mut rpc_ready_worker = unready_worker.clone();
        rpc_ready_worker.rpc_server_ready = true;
        let rpc_plan = plan_inference_pool(
            3,
            "192.168.137.1",
            "secret-token-12345678901234567890",
            &primary,
            &[rpc_ready_worker],
            "big-model",
            "digest-big",
            32_000,
            2_048,
            4,
            16_384,
        );
        assert_eq!(rpc_plan.pool_mode, InferencePoolMode::WiredRpc);
        assert_eq!(rpc_plan.rpc_endpoints.len(), 1);
        let rpc_assignment = rpc_plan
            .assignments
            .iter()
            .find(|a| a.node_id == "host-16gb")
            .unwrap();
        assert_eq!(rpc_assignment.role, InferenceRole::RpcBackend);
        assert!(matches!(rpc_assignment.work_unit, WorkUnitSpec::RpcBackbone { .. }));

        // Case 4: Wired worker with llama_cpp_ready=true, rpc_server_ready=false, and >=65% VRAM gets SlotWorker
        let mut slot_only_worker = unready_worker;
        slot_only_worker.vram_total_mb = 32_768;
        slot_only_worker.llama_cpp_ready = true;
        slot_only_worker.rpc_server_ready = false;
        let slot_plan = plan_inference_pool(
            4,
            "192.168.137.1",
            "secret-token-12345678901234567890",
            &primary,
            &[slot_only_worker],
            "big-model",
            "digest-big",
            32_000,
            2_048,
            4,
            16_384,
        );
        assert_eq!(slot_plan.pool_mode, InferencePoolMode::ParallelSlots);
        assert!(slot_plan.rpc_endpoints.is_empty());
        let slot_assignment = slot_plan
            .assignments
            .iter()
            .find(|a| a.node_id == "host-16gb")
            .unwrap();
        assert_eq!(slot_assignment.role, InferenceRole::SlotWorker);
        assert!(matches!(slot_assignment.work_unit, WorkUnitSpec::SlotWorker { .. }));
    }

    #[test]
    fn multi_pcie_expansion_cpu_helper_pipeline_stages_and_cohort_cap() {
        let model = ModelArchitectureSpec {
            model_tag: "qwen4-35b-a3b:iq4xs".into(),
            model_digest: "d35b".into(),
            param_count_b: 35.0,
            active_param_count_b: 3.0,
            num_layers: 40,
            hidden_size: 2048,
            intermediate_size: 1024,
            num_experts: 128,
            active_experts: 8,
            vocab_size: 151_936,
            quant_bits: 4.0,
            gguf_size_mb: 19_400,
        };
        let dual_gpu_host = ClusterNodeCapability {
            node_id: "rig".into(),
            role: "server".into(),
            contribute_hardware: true,
            online: true,
            vram_total_mb: 40_960,
            vram_free_mb: 39_000,
            ram_total_mb: 65_536,
            ram_free_mb: 50_000,
            training_venv_ready: true,
            unsloth_available: true,
            gpus: vec![
                crate::cluster::models::GpuDeviceSpec {
                    index: 0,
                    name: "GPU0".into(),
                    vram_total_mb: 24_576,
                    vram_free_mb: 23_500,
                    mem_bw_gbps: 900.0,
                    ..Default::default()
                },
                crate::cluster::models::GpuDeviceSpec {
                    index: 1,
                    name: "GPU1".into(),
                    vram_total_mb: 16_384,
                    vram_free_mb: 15_500,
                    mem_bw_gbps: 700.0,
                    ..Default::default()
                },
            ],
            ..ClusterNodeCapability::default()
        };
        let cpu_helper = ClusterNodeCapability {
            node_id: "cpu-box".into(),
            role: "node".into(),
            contribute_hardware: true,
            online: true,
            vram_total_mb: 0,
            ram_total_mb: 32_768,
            ram_free_mb: 24_000,
            ..ClusterNodeCapability::default()
        };
        let expanded = expand_discrete_compute_devices(&[dual_gpu_host.clone(), cpu_helper.clone()]);
        assert_eq!(expanded.len(), 3);
        assert_eq!(expanded[0].gpu_device_index, Some(0));
        assert_eq!(expanded[1].gpu_device_index, Some(1));

        let cpu_fit = classify_node_training_fit(&cpu_helper, &model, 16, 1024, 8);
        assert_eq!(cpu_fit.tier, TrainingTier::EvalOffload);

        // Asymmetric pipeline stages sum cleanly to total layers with embed on 0 and lm_head on last.
        let s0 = &expanded[0];
        let s1 = &expanded[1];
        let stages = plan_pipeline_stages(&[s0, s1], &model, "192.168.137.1", 29500, 0);
        assert_eq!(stages.len(), 2);
        assert_eq!(stages[0].layer_start, 0);
        assert_eq!(stages[1].layer_end, 40);
        assert_eq!(stages[0].layer_end, stages[1].layer_start);
        assert!(stages[0].has_embed && !stages[0].has_lm_head);
        assert!(!stages[1].has_embed && stages[1].has_lm_head);
        assert!(stages[0].layer_end > 20, "24GB GPU must receive more layers than 16GB GPU");

        // EMA 1e-5 floor (no longer clamped to 0.01)
        let slow = update_ema_samples_per_sec(None, 0.0005, 0.35);
        assert!((slow - 0.0005).abs() < 1e-9);
        assert_eq!(update_ema_samples_per_sec(None, 1e-9, 0.35), MIN_EMA_SAMPLES_PER_SEC);
    }

    #[test]
    fn warm_training_nodes_keep_tiers_and_hamilton_steps_without_self_demotion() {
        let model = ModelArchitectureSpec {
            model_tag: "qwen4-35b-a3b:iq4xs".into(),
            model_digest: "d35b".into(),
            param_count_b: 35.0,
            active_param_count_b: 3.0,
            num_layers: 40,
            hidden_size: 2048,
            intermediate_size: 1024,
            num_experts: 128,
            active_experts: 8,
            vocab_size: 151_936,
            quant_bits: 4.0,
            gguf_size_mb: 19_400,
        };
        let server = ClusterNodeCapability {
            node_id: "node-serverpc".into(),
            host_name: "ServerPC".into(),
            role: "server".into(),
            contribute_hardware: true,
            online: true,
            vram_total_mb: 24_576,
            vram_free_mb: 2_200,
            ram_total_mb: 65_536,
            ram_free_mb: 50_000,
            gpu_bw_gbps: Some(1008.0),
            training_venv_ready: true,
            unsloth_available: true,
            llama_cpp_ready: true,
            link_class: WireLinkClass::EthernetDirect,
            ..ClusterNodeCapability::default()
        };
        let host = ClusterNodeCapability {
            node_id: "node-desktop-ug77e1i".into(),
            host_name: "DESKTOP-UG77E1I".into(),
            role: "host".into(),
            contribute_hardware: true,
            online: true,
            vram_total_mb: 16_303,
            vram_free_mb: 2_400,
            ram_total_mb: 31_860,
            ram_free_mb: 17_200,
            gpu_bw_gbps: Some(960.0),
            training_venv_ready: true,
            unsloth_available: true,
            llama_cpp_ready: true,
            link_class: WireLinkClass::EthernetDirect,
            ..ClusterNodeCapability::default()
        };
        let mut warm = BTreeSet::new();
        warm.insert("node-serverpc".to_string());
        warm.insert("node-desktop-ug77e1i".to_string());
        let opts = RoundPlanOptions {
            parallelism_mode: ParallelismMode::DataParallel,
            warm_training_nodes: warm,
            pipeline_stage0_supported: false,
            ..RoundPlanOptions::default()
        };
        let plan = plan_training_round_with_options(
            "sess-warm",
            2,
            "http://192.168.137.1:11438",
            &[server, host],
            &model,
            16,
            32,
            Vec::new(),
            2048,
            8,
            20,
            1000,
            &BTreeMap::new(),
            &opts,
        );
        assert!(!plan.solo_mode);
        let p_srv = plan
            .participants
            .iter()
            .find(|p| p.node_id == "node-serverpc")
            .unwrap();
        let p_host = plan
            .participants
            .iter()
            .find(|p| p.node_id == "node-desktop-ug77e1i")
            .unwrap();
        assert_eq!(
            p_srv.fit.tier,
            TrainingTier::FullGpu,
            "warm ServerPC must stay FullGpu, got {:?} ({})",
            p_srv.fit.tier,
            p_srv.fit.reason
        );
        assert_eq!(
            p_host.fit.tier,
            TrainingTier::CpuOffload,
            "warm Host PC must stay CpuOffload (never EvalOffload), got {:?} ({})",
            p_host.fit.tier,
            p_host.fit.reason
        );
        assert!(p_srv.assigned_steps >= 1 && p_host.assigned_steps >= 1);
        let target_steps = 1000u32 / 8u32;
        assert_eq!(p_srv.assigned_steps + p_host.assigned_steps, target_steps);
        assert!(
            p_srv.shard_ratio > 0.2 && p_srv.shard_ratio < 0.8,
            "server shard_ratio out of range: {}",
            p_srv.shard_ratio
        );
        assert!(
            p_host.shard_ratio > 0.2 && p_host.shard_ratio < 0.8,
            "host shard_ratio out of range: {}",
            p_host.shard_ratio
        );
    }

    #[test]
    fn auto_parallelism_gates_pipeline_on_stage0_support() {
        let model = ModelArchitectureSpec {
            model_tag: "qwen4-35b-a3b:iq4xs".into(),
            model_digest: "d35b".into(),
            param_count_b: 35.0,
            active_param_count_b: 3.0,
            num_layers: 40,
            hidden_size: 2048,
            intermediate_size: 1024,
            num_experts: 128,
            active_experts: 8,
            vocab_size: 151_936,
            quant_bits: 4.0,
            gguf_size_mb: 19_400,
        };
        let server = ClusterNodeCapability {
            node_id: "node-serverpc".into(),
            role: "server".into(),
            contribute_hardware: true,
            online: true,
            vram_total_mb: 24_576,
            vram_free_mb: 23_800,
            ram_total_mb: 65_536,
            ram_free_mb: 50_000,
            link_class: WireLinkClass::EthernetDirect,
            training_venv_ready: true,
            unsloth_available: true,
            ..ClusterNodeCapability::default()
        };
        let host = ClusterNodeCapability {
            node_id: "node-desktop-ug77e1i".into(),
            role: "host".into(),
            contribute_hardware: true,
            online: true,
            vram_total_mb: 16_303,
            vram_free_mb: 15_600,
            ram_total_mb: 31_860,
            ram_free_mb: 17_200,
            link_class: WireLinkClass::EthernetDirect,
            training_venv_ready: true,
            unsloth_available: true,
            ..ClusterNodeCapability::default()
        };
        let nodes = [server, host];

        let dp_plan = plan_training_round_with_options(
            "sess-auto-off",
            1,
            "http://192.168.137.1:11438",
            &nodes,
            &model,
            16,
            32,
            Vec::new(),
            2048,
            8,
            20,
            1000,
            &BTreeMap::new(),
            &RoundPlanOptions {
                parallelism_mode: ParallelismMode::Auto,
                pipeline_stage0_supported: false,
                ..RoundPlanOptions::default()
            },
        );
        assert_eq!(dp_plan.parallelism_mode, ParallelismMode::DataParallel);
        assert!(dp_plan.pipeline_stages.is_empty());

        let pp_plan = plan_training_round_with_options(
            "sess-auto-on",
            1,
            "http://192.168.137.1:11438",
            &nodes,
            &model,
            16,
            32,
            Vec::new(),
            2048,
            8,
            20,
            1000,
            &BTreeMap::new(),
            &RoundPlanOptions {
                parallelism_mode: ParallelismMode::Auto,
                pipeline_stage0_supported: true,
                ..RoundPlanOptions::default()
            },
        );
        assert_eq!(
            pp_plan.parallelism_mode,
            ParallelismMode::PipelineModelParallel
        );
        assert_eq!(pp_plan.pipeline_stages.len(), 2);
    }

    #[test]
    fn mixed_legacy_steps_and_scoped_samples_never_skew_shard_ratio() {
        let model = ModelArchitectureSpec::infer_from_tag_and_bytes("qwen4-35b-a3b:iq4xs", "sha256:mix", 0);
        let nodes = vec![
            ClusterNodeCapability {
                node_id: "node-serverpc".to_string(),
                host_name: "ServerPC".to_string(),
                role: "server".to_string(),
                online: true,
                contribute_hardware: true,
                training_venv_ready: true,
                unsloth_available: true,
                vram_total_mb: 24467,
                vram_free_mb: 2200,
                ram_total_mb: 32768,
                ram_free_mb: 16000,
                ..ClusterNodeCapability::default()
            },
            ClusterNodeCapability {
                node_id: "node-desktop-ug77e1i".to_string(),
                host_name: "DESKTOP-UG77E1I".to_string(),
                role: "host".to_string(),
                online: true,
                contribute_hardware: true,
                training_venv_ready: true,
                unsloth_available: true,
                vram_total_mb: 16303,
                vram_free_mb: 2400,
                ram_total_mb: 32768,
                ram_free_mb: 16000,
                ..ClusterNodeCapability::default()
            },
        ];
        // Reproduces live Run 1 Round 2: ServerPC only had legacy steps/s=0.070, Host had scoped samples/s=0.371.
        let mut legacy_ema = BTreeMap::new();
        legacy_ema.insert("node-serverpc".to_string(), 0.070);
        let mut scoped_ema = BTreeMap::new();
        let host_key = ThroughputMetricKey::new("node-desktop-ug77e1i", &model.model_digest, TrainingTier::CpuOffload);
        scoped_ema.insert(
            host_key,
            NodeThroughputEma {
                ema_samples_per_sec: 0.371,
                ema_steps_per_sec: 0.046,
                ema_tokens_per_sec: 322.9,
                sample_count: 48,
                last_round: 1,
            },
        );
        let mut warm = BTreeSet::new();
        warm.insert("node-serverpc".to_string());
        warm.insert("node-desktop-ug77e1i".to_string());
        let plan = plan_training_round_with_options(
            "sess-mixed-ema",
            2,
            "http://192.168.137.1:11438",
            &nodes,
            &model,
            32,
            16,
            Vec::new(),
            1536,
            8,
            20,
            144,
            &legacy_ema,
            &RoundPlanOptions {
                scoped_ema,
                warm_training_nodes: warm,
                ..RoundPlanOptions::default()
            },
        );
        let srv = plan.participants.iter().find(|p| p.node_id == "node-serverpc").unwrap();
        let host = plan.participants.iter().find(|p| p.node_id == "node-desktop-ug77e1i").unwrap();
        assert_eq!(srv.weight_source, "cohort_prior");
        assert!(
            srv.shard_ratio > host.shard_ratio && host.shard_ratio < 0.50,
            "ServerPC must not be starved by mixed steps/s vs samples/s: srv={} host={}",
            srv.shard_ratio,
            host.shard_ratio
        );
    }

    #[test]
    fn pipeline_master_addr_prefers_explicit_then_direct_ethernet_then_lan_before_loopback() {
        let model = ModelArchitectureSpec::infer_from_tag_and_bytes(
            "qwen4-35b-a3b:iq4xs",
            "sha256:ppmaster",
            19_400 * 1024 * 1024,
        );
        let server_direct = ClusterNodeCapability {
            node_id: "node-serverpc".into(),
            role: "server".into(),
            online: true,
            contribute_hardware: true,
            training_venv_ready: true,
            unsloth_available: true,
            vram_total_mb: 24_467,
            vram_free_mb: 23_500,
            ram_total_mb: 65_536,
            ram_free_mb: 50_000,
            link_class: WireLinkClass::EthernetDirect,
            preferred_ip: "192.168.137.1".into(),
            all_cluster_ips: vec!["192.168.1.50".into(), "192.168.137.1".into()],
            ..ClusterNodeCapability::default()
        };
        let host_direct = ClusterNodeCapability {
            node_id: "node-desktop-ug77e1i".into(),
            role: "host".into(),
            online: true,
            contribute_hardware: true,
            training_venv_ready: true,
            unsloth_available: true,
            vram_total_mb: 16_303,
            vram_free_mb: 15_600,
            ram_total_mb: 31_860,
            ram_free_mb: 17_200,
            link_class: WireLinkClass::EthernetDirect,
            preferred_ip: "192.168.137.2".into(),
            ..ClusterNodeCapability::default()
        };

        // 1. Explicit opts.master_addr wins first
        let plan_explicit = plan_training_round_with_options(
            "sess-pp-1",
            1,
            "http://127.0.0.1:11438",
            &[server_direct.clone(), host_direct.clone()],
            &model,
            32,
            64,
            Vec::new(),
            2048,
            8,
            20,
            100,
            &BTreeMap::new(),
            &RoundPlanOptions {
                parallelism_mode: ParallelismMode::Auto,
                pipeline_stage0_supported: true,
                master_addr: Some("10.0.0.9".into()),
                master_port: Some(29555),
                ..RoundPlanOptions::default()
            },
        );
        assert_eq!(plan_explicit.parallelism_mode, ParallelismMode::PipelineModelParallel);
        assert_eq!(plan_explicit.pipeline_stages.len(), 2);
        assert_eq!(plan_explicit.pipeline_stages[0].master_addr, "10.0.0.9");
        assert_eq!(plan_explicit.pipeline_stages[1].master_addr, "10.0.0.9");
        assert_eq!(plan_explicit.pipeline_stages[0].master_port, 29555);

        // 2. Without opts.master_addr, prefers Stage-0 Direct Ethernet IP over loopback/LAN
        let mut server_switch_with_direct = server_direct.clone();
        server_switch_with_direct.link_class = WireLinkClass::EthernetSwitch;
        server_switch_with_direct.preferred_ip = "192.168.1.50".into();
        let plan_direct = plan_training_round_with_options(
            "sess-pp-2",
            1,
            "http://127.0.0.1:11438",
            &[server_switch_with_direct, host_direct.clone()],
            &model,
            32,
            64,
            Vec::new(),
            2048,
            8,
            20,
            100,
            &BTreeMap::new(),
            &RoundPlanOptions {
                parallelism_mode: ParallelismMode::Auto,
                pipeline_stage0_supported: true,
                ..RoundPlanOptions::default()
            },
        );
        assert_eq!(plan_direct.parallelism_mode, ParallelismMode::PipelineModelParallel);
        assert_eq!(plan_direct.pipeline_stages[0].master_addr, "192.168.137.1");

        // 3. Only falls back to 127.0.0.1 when no LAN IP exists anywhere
        let mut server_no_ip = server_direct;
        server_no_ip.preferred_ip = "127.0.0.1".into();
        server_no_ip.all_cluster_ips.clear();
        let plan_loopback = plan_training_round_with_options(
            "sess-pp-3",
            1,
            "http://127.0.0.1:11438",
            &[server_no_ip, host_direct],
            &model,
            32,
            64,
            Vec::new(),
            2048,
            8,
            20,
            100,
            &BTreeMap::new(),
            &RoundPlanOptions {
                parallelism_mode: ParallelismMode::Auto,
                pipeline_stage0_supported: true,
                ..RoundPlanOptions::default()
            },
        );
        assert_eq!(plan_loopback.parallelism_mode, ParallelismMode::PipelineModelParallel);
        assert_eq!(plan_loopback.pipeline_stages[0].master_addr, "127.0.0.1");
    }
}
