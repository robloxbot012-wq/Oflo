use crate::cluster::models::{
    ClusterNodeCapability, InferencePoolMode, InferenceRole, MoEModelProfile, RouterBackendEntry,
    RouterBackendsPushPayload, TrainingTier, WorkUnitSpec,
    DEFAULT_RPC_BACKEND_PORT, DEFAULT_RPC_GUARD_PORT, DEFAULT_SLOT_GUARD_PORT,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Default EMA smoothing factor for Round-1+ measured `steps/s` shard re-weighting.
pub const DEFAULT_THROUGHPUT_EMA_ALPHA: f64 = 0.35;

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
                        num_experts = 64;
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
        if param_count_b <= 0.0 {
            if size_bytes > 0 {
                param_count_b = ((size_bytes as f64) / (1024.0 * 1024.0 * 1024.0) * 1.8).clamp(0.5, 400.0);
            } else {
                param_count_b = 7.0;
            }
        }
        if active_param_count_b <= 0.0 {
            active_param_count_b = param_count_b;
        }
        let num_layers = if param_count_b >= 60.0 { 80 }
            else if param_count_b >= 25.0 { 40 }
            else if param_count_b >= 12.0 { 40 }
            else if param_count_b >= 6.0 { 32 }
            else { 24 };
        let hidden_size = if param_count_b >= 60.0 { 8192 }
            else if param_count_b >= 25.0 { 4096 }
            else if param_count_b >= 12.0 { 5120 }
            else if param_count_b >= 6.0 { 3584 }
            else { 1536 };
        let intermediate_size = if num_experts > 1 { (hidden_size / 2).max(1024) } else { hidden_size * 3 };
        let gguf_size_mb = if size_bytes > 0 {
            (size_bytes / (1024 * 1024)).max(256)
        } else {
            (param_count_b * 560.0).round() as u64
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
            quant_bits: 4.0,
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
            (180.0 + vram_gb * 26.0).clamp(200.0, 2400.0)
        });
    let base = (bw / 500.0).clamp(0.25, 6.0);
    match tier {
        TrainingTier::FullGpu => base,
        TrainingTier::CpuOffload => {
            let ratio = gpu_resident_layer_ratio.clamp(0.15, 0.95);
            (base * (0.25 + 0.55 * ratio)).max(0.15)
        }
        TrainingTier::EvalOffload | TrainingTier::SoloExcluded => 0.0,
    }
}

/// Updates Round-1+ exponential moving average of measured `steps/s`.
pub fn update_ema_steps_per_sec(prev: Option<f64>, observed: f64, alpha: f64) -> f64 {
    let obs = observed.clamp(0.01, 10_000.0);
    let a = alpha.clamp(0.05, 0.95);
    match prev {
        Some(p) if p > 0.0 => a * obs + (1.0 - a) * p,
        _ => obs,
    }
}

/// Classifies a single node into Tier 1 (`FullGpu`), Tier 2 (`CpuOffload`), Tier 3 (`EvalOffload`),
/// or `SoloExcluded` with zero hardcoded machine/GPU names.
pub fn classify_node_training_fit(
    node: &ClusterNodeCapability,
    model: &ModelArchitectureSpec,
    lora_r: u32,
    requested_max_seq_len: u32,
    target_effective_batch: u32,
) -> NodeTrainingFit {
    let target_eff = target_effective_batch.max(1);
    let req_seq = requested_max_seq_len.clamp(512, 8192);

    if !node.contribute_hardware || !node.online || node.vram_total_mb < 3500 {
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
            reason: if !node.contribute_hardware {
                "contribute_hardware_disabled".to_string()
            } else if !node.online {
                "node_offline".to_string()
            } else {
                "insufficient_vram_under_3500mb".to_string()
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
            reason: if node.llama_cpp_ready {
                "training_venv_provisioning_fallback_eval_offload".to_string()
            } else {
                "training_venv_and_llama_unavailable".to_string()
            },
        };
    }

    let usable_vram_mb = (node.vram_total_mb as f64) * 0.90;
    let usable_ram_mb = if node.ram_free_mb > 0 {
        (node.ram_free_mb as f64 * 0.85).max((node.ram_total_mb as f64) * 0.65)
    } else {
        (node.ram_total_mb as f64) * 0.70
    };

    // --- Tier 1: FullGpu ---
    // Try fitting at batch_size = 1 first, then scale batch_size up to maximize GPU compute.
    let budget_b1 = estimate_training_memory_mb(model, 1, req_seq, lora_r, node.unsloth_available);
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
            reason: format!(
                "tier1_full_gpu_fit ({:.0} MiB <= {:.0} MiB usable VRAM)",
                best_vram, usable_vram_mb
            ),
        };
    }

    // --- Tier 2: CpuOffload (native Unsloth offload_layers/offload_embedding/tiled_mlp when available) ---
    let offload_seq = req_seq.min(2048);
    let budget_off = estimate_training_memory_mb(
        model,
        1,
        offload_seq,
        lora_r,
        node.unsloth_available,
    );
    let deficit_mb = (budget_off.total_full_gpu_mb - usable_vram_mb).max(0.0);
    let offload_embedding = budget_off.embedding_mb >= 512.0 && deficit_mb > 0.0;
    let remaining_deficit = if offload_embedding {
        (deficit_mb - budget_off.embedding_mb).max(0.0)
    } else {
        deficit_mb
    };
    let offload_layers = if budget_off.per_layer_weights_mb > 0.0 {
        (remaining_deficit / budget_off.per_layer_weights_mb).ceil() as u32
    } else {
        model.num_layers
    };

    // Must keep at least 25% (minimum 4 layers) resident on GPU for high utilization,
    // and host RAM must comfortably hold offloaded layers + 3072 MiB OS/Python headroom.
    let min_gpu_layers = (model.num_layers / 4).max(4).min(model.num_layers);
    let max_offload_layers = model.num_layers.saturating_sub(min_gpu_layers);
    let offloaded_bytes_mb = (offload_layers as f64) * budget_off.per_layer_weights_mb
        + if offload_embedding {
            budget_off.embedding_mb
        } else {
            0.0
        };
    let ram_headroom_mb = 3072.0;

    if offload_layers <= max_offload_layers
        && (offloaded_bytes_mb + ram_headroom_mb) <= usable_ram_mb
        && usable_vram_mb >= 6144.0
    {
        let est_vram = (budget_off.total_full_gpu_mb - offloaded_bytes_mb).max(1500.0);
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
            reason: format!(
                "tier2_cpu_offload ({offload_layers}/{} layers + embed={offload_embedding} -> {:.0} MiB RAM, {:.0} MiB VRAM)",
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
        reason: format!(
            "tier3_eval_offload (offload needs {offload_layers}/{} layers & {:.0} MiB RAM vs {:.0} MiB usable RAM)",
            model.num_layers,
            offloaded_bytes_mb + ram_headroom_mb,
            usable_ram_mb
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
    pub work_unit: WorkUnitSpec,
}

/// Complete multi-node round plan enforcing Invariant 2 (Unified LoRA Shape Compatibility).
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
    pub participants: Vec<PlannedRoundParticipant>,
}

/// Plans a heterogeneous training round across all live nodes:
/// - Enforces Invariant 2: identical `(lora_r, lora_alpha, target_modules)` for all Tier 1 & 2 nodes.
/// - Weights shard splits using Round-1+ EMA `steps/s` when available, else SKU-free initial weight.
/// - Assigns `TrainEvalOffload` to Tier 3 nodes so their GPUs still contribute real compute.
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
    let shared_modules = if target_modules.is_empty() {
        default_lora_target_modules()
    } else {
        target_modules
    };
    let shared_r = lora_r.max(4);
    let shared_alpha = lora_alpha.max(shared_r);

    let fits: Vec<NodeTrainingFit> = nodes
        .iter()
        .map(|n| classify_node_training_fit(n, model, shared_r, max_seq_len, target_effective_batch))
        .collect();

    // Determine effective throughput weights for Tier 1 & Tier 2 training participants
    let mut weights: Vec<f64> = Vec::with_capacity(fits.len());
    let mut total_weight = 0.0f64;
    let mut active_trainers = 0usize;
    for fit in &fits {
        let w = match fit.tier {
            TrainingTier::FullGpu | TrainingTier::CpuOffload => {
                active_trainers += 1;
                ema_steps_per_sec
                    .get(&fit.node_id)
                    .copied()
                    .filter(|&v| v > 0.01)
                    .unwrap_or(fit.initial_throughput_weight.max(0.1))
            }
            TrainingTier::EvalOffload | TrainingTier::SoloExcluded => 0.0,
        };
        total_weight += w;
        weights.push(w);
    }

    let mut participants = Vec::with_capacity(fits.len());
    let mut cursor = 0u64;
    let mut trainer_idx = 0usize;

    for (idx, fit) in fits.into_iter().enumerate() {
        let w = weights[idx];
        match fit.tier {
            TrainingTier::FullGpu | TrainingTier::CpuOffload => {
                trainer_idx += 1;
                let ratio = if total_weight > 0.0 {
                    w / total_weight
                } else {
                    1.0 / (active_trainers.max(1) as f64)
                };
                let count = if trainer_idx == active_trainers {
                    total_samples.saturating_sub(cursor)
                } else {
                    ((total_samples as f64 * ratio).round() as u64)
                        .min(total_samples.saturating_sub(cursor))
                };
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
                };
                participants.push(PlannedRoundParticipant {
                    node_id: fit.node_id.clone(),
                    fit,
                    throughput_weight: w,
                    shard_ratio: ratio,
                    sample_start: start,
                    sample_count: count,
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
                        "grpo_rollout".to_string(),
                        "blind_audit".to_string(),
                        "dataset_scoring".to_string(),
                    ],
                };
                participants.push(PlannedRoundParticipant {
                    node_id: fit.node_id.clone(),
                    fit,
                    throughput_weight: 0.0,
                    shard_ratio: 0.0,
                    sample_start: 0,
                    sample_count: 0,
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
        total_samples,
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
            if w.link_class.is_wired() && pooled_vram < needed_mb {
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
            } else if w_usable >= (model_gguf_mb as f64 * 0.65) {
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
            if can_full_gpu || can_partial_offload {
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
            let plan = plan_inference_pool(
                1,
                "192.168.137.1",
                "secret-token-12345678901234567890",
                &ic.primary,
                &ic.workers,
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

        // EMA 3:1 split -> 750 vs 250 samples
        assert_eq!(p_srv.sample_count, 750);
        assert_eq!(p_host.sample_count, 250);
        assert_eq!(p_srv.sample_count + p_host.sample_count, 1000);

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
}
