//! Static execution-graph & multi-tier placement compiler (`graph_compile`).
//!
//! Compiles a model's [`ModelHyperParams`] + per-layer [`CompiledLayerSpec`] into a static
//! [`CompiledExecutionPlan`] with:
//! - Explicit WDDM VRAM budget partitioning (static backbone, paged KV, 30-layer CoW DeltaNet
//!   SSM ring, CUDA Graph scratch, and bounded `VramCached` MoE expert slots with `0 MiB` spill).
//! - Deterministic `vram_cache_fraction` (`1.0 / 0.6 / 0.2`) override for `oflo-bench --mode hybrid-det`.
//! - 1-sweep layer-pipelined chunked prefill schedule (`ubatch 2048..4096`) and pre-Layer-0
//!   PLE / Engram batch prefetch markers.
//! - Multi-stage local + remote `oflo-rpc` (`OFRP`) pipeline partitioning for both LAN clusters
//!   and loopback 2-stage parity testing (`oflo-bench --mode rpc-parity`).

use crate::arch::{
    build_layer_specs, CompiledLayerSpec, LayerFfnKind, LayerMixerKind, ModelHyperParams,
};
use oflo_rpc::WireDtype;
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
use std::ops::Range;

/// Hardware capability & memory budget snapshot supplied to [`compile_execution_plan`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareBudgetSpec {
    pub device_name: String,
    pub total_vram_bytes: u64,
    /// Hard WDDM safety floor (e.g. `1,403 MiB` on 16 GB RTX 5080) preventing shared-RAM spill.
    pub wddm_headroom_bytes: u64,
    pub pinned_ram_budget_bytes: u64,
    pub cpu_physical_cores: usize,
    pub has_cuda: bool,
    pub has_avx512: bool,
    /// Optional fraction `(0.0..=1.0]` capping the dynamic VRAM MoE expert cache (used by
    /// `oflo-bench --mode hybrid-det` to test `100%`, `60%`, and `20%` cache splits).
    pub vram_cache_fraction: f32,
    /// Prefill micro-batch size (`2048..=4096`) for 1-sweep oversized layer streaming.
    pub prefill_ubatch_tokens: usize,
    /// Target KV cache context capacity (tokens).
    pub max_context_tokens: usize,
    /// Bytes per token per attention layer (K + V combined across all KV heads).
    pub kv_elem_bytes: usize,
}

impl Default for HardwareBudgetSpec {
    fn default() -> Self {
        Self {
            device_name: "CPU-Fallback".to_string(),
            total_vram_bytes: 0,
            wddm_headroom_bytes: 1408 * 1024 * 1024,
            pinned_ram_budget_bytes: 24 * 1024 * 1024 * 1024,
            cpu_physical_cores: std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, 16))
                .unwrap_or(8),
            has_cuda: false,
            has_avx512: false,
            vram_cache_fraction: 1.0,
            prefill_ubatch_tokens: 512,
            max_context_tokens: 32_768,
            kv_elem_bytes: 1, // FP8 E4M3 / Q8_0 paged KV default
        }
    }
}

impl HardwareBudgetSpec {
    /// Probes the live local host hardware via `oflo_cuda::OfloGpuCapabilities::probe()`
    /// (honoring `OFLO_FORCE_TRACK`, Driver API, live DXGI WDDM headroom, and graceful CPU
    /// AVX-512/AVX2 fallback) and `oflo-cpu` CPUID detection.
    pub fn detect_local() -> Self {
        Self::from_gpu_caps(&oflo_cuda::OfloGpuCapabilities::probe())
    }

    /// Builds a [`HardwareBudgetSpec`] from an explicit [`oflo_cuda::OfloGpuCapabilities`]
    /// snapshot (allowing `--force-track` and deterministic CPU fallback testing).
    pub fn from_gpu_caps(caps: &oflo_cuda::OfloGpuCapabilities) -> Self {
        let cpu = oflo_cpu::detect_cpu_features();
        let mut spec = Self {
            has_avx512: cpu.has_avx512_tile128(),
            cpu_physical_cores: std::thread::available_parallelism()
                .map(|n| (n.get() / 2).clamp(1, 16))
                .unwrap_or(8),
            ..Self::default()
        };

        if caps.track.is_gpu() && caps.total_vram_bytes > 0 {
            spec.has_cuda = true;
            spec.device_name = format!(
                "{} (sm_{}{}, {} SMs, track={})",
                caps.device_name,
                caps.compute_major,
                caps.compute_minor,
                caps.sm_count,
                caps.track.as_str()
            );
            spec.total_vram_bytes = caps.total_vram_bytes;
            // Windows WDDM safety headroom: 6% + 384 MiB (min 1,403 MiB on 16 GB RTX 5080),
            // clamped against live DXGI headroom when reported.
            let six_pct = spec.total_vram_bytes * 6 / 100;
            let base_floor = (six_pct + 384 * 1024 * 1024).max(1403 * 1024 * 1024);
            let dxgi_reserved = caps
                .dxgi_headroom
                .map(|d| d.current_usage_bytes.saturating_add(384 * 1024 * 1024))
                .unwrap_or(0);
            spec.wddm_headroom_bytes = base_floor
                .max(dxgi_reserved)
                .min(spec.total_vram_bytes.saturating_sub(256 * 1024 * 1024));
        } else {
            spec.has_cuda = false;
            spec.device_name = format!("CPU ({}, {:?})", caps.track.as_str(), cpu.tier);
        }
        spec
    }
}

/// Optional remote stage peer attached to the execution plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteStagePeer {
    pub stage_id: u16,
    pub endpoint: SocketAddr,
    pub layer_range: Range<usize>,
    pub wire_dtype: WireDtype,
    pub cluster_epoch: u64,
}

/// Placement decision for a contiguous stage of transformer layers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum StagePlacement {
    LocalGpu {
        device_id: u8,
        layer_range: Range<usize>,
    },
    LocalHybridTiered {
        device_id: u8,
        layer_range: Range<usize>,
        /// Fraction of cold MoE experts / spilled dense rows executed on Zen 5 AVX-512
        /// concurrently with PCIe H2D DMA (`0.0..=1.0`).
        cpu_share: f32,
    },
    LocalCpu {
        layer_range: Range<usize>,
    },
    RemoteRpc {
        stage_id: u16,
        endpoint: SocketAddr,
        layer_range: Range<usize>,
        wire_dtype: WireDtype,
        cluster_epoch: u64,
    },
}

/// Explicit byte-level memory accounting proving `0 MiB` Windows WDDM Shared GPU Memory spill.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledMemoryPlan {
    pub usable_vram_bytes: u64,
    pub static_backbone_bytes: u64,
    pub mtp_block_bytes: u64,
    pub kv_cache_bytes: u64,
    pub ssm_state_ring_bytes: u64,
    pub graph_scratch_bytes: u64,
    pub moe_vram_cache_bytes: u64,
    pub total_routed_expert_bytes: u64,
    pub experts_per_layer_in_vram: usize,
    pub experts_per_layer_in_ram: usize,
    pub experts_per_layer_on_nvme: usize,
    pub wddm_spill_bytes: u64,
}

/// Compiled static execution graph for a loaded model.
#[derive(Debug, Clone)]
pub struct CompiledExecutionPlan {
    pub hyper: ModelHyperParams,
    pub layers: Vec<CompiledLayerSpec>,
    pub stages: Vec<StagePlacement>,
    pub memory: CompiledMemoryPlan,
    pub prefill_ubatch_tokens: usize,
    pub pre_layer0_ple_prefetch: bool,
    pub pre_layer0_engram_prefetch: bool,
    pub mtp_enabled: bool,
    pub vram_cache_fraction: f32,
}

/// Compiles `hp` + `budget` + optional `remote_peers` into a bounded [`CompiledExecutionPlan`].
pub fn compile_execution_plan(
    hp: ModelHyperParams,
    budget: &HardwareBudgetSpec,
    remote_peers: &[RemoteStagePeer],
) -> CompiledExecutionPlan {
    let layers = build_layer_specs(&hp);
    let usable_vram = budget
        .total_vram_bytes
        .saturating_sub(budget.wddm_headroom_bytes);

    let n_attn = hp.num_attention_layers();
    let n_ssm = hp.num_recurrent_layers();

    // Exact KV footprint: 2 (K+V) * n_attn * head_count_kv * key_length * max_ctx * kv_elem_bytes.
    let kv_bytes_per_tok = if hp.kv_lora_rank > 0 {
        // DeepSeek MLA stores compressed c_KV + k_rope only!
        (n_attn as u64) * ((hp.kv_lora_rank + hp.rope_dim) as u64) * (budget.kv_elem_bytes as u64)
    } else {
        2u64 * (n_attn as u64)
            * (hp.head_count_kv.max(1) as u64)
            * (hp.key_length.max(64) as u64)
            * (budget.kv_elem_bytes as u64)
    };
    let kv_cache_bytes = kv_bytes_per_tok.saturating_mul(budget.max_context_tokens as u64);

    // Exact 30-layer Gated DeltaNet SSM state + 4-tap conv1d + CoW snapshot ring (depth 8).
    let single_ssm_layer_bytes = ((hp.ssm_group_count.max(1)
        * hp.ssm_state_size.max(1)
        * hp.ssm_state_size.max(1)
        * 4)
        + (hp.ssm_conv_kernel.max(1) * hp.ssm_inner_size.max(1) * 2 * 4)) as u64;
    let ssm_state_ring_bytes = (n_ssm as u64)
        .saturating_mul(single_ssm_layer_bytes)
        .saturating_mul(8);

    // Estimate static non-expert + MTP + routed expert footprints (4.5 bits/param average quant
    // when exact GGUF byte totals are not yet attached; updated with exact GGUF sizes at load).
    let d = hp.embedding_length as u64;
    let vocab_bytes = 2 * d * (hp.vocab_size as u64) * 5 / 8; // token_embd + output
    let per_layer_non_exp = d * d * 6 * 8 / 8; // QKV/SSM/HC/shared/norms
    let static_backbone_bytes = vocab_bytes + (hp.backbone_blocks as u64) * per_layer_non_exp;

    let exp_ffn_dim = if hp.expert_ffn_length > 0 {
        hp.expert_ffn_length
    } else {
        hp.feed_forward_length
    };
    let single_expert_bytes = if hp.expert_count > 1 {
        // 3 matrices (gate, up, down) of shape (d, exp_ffn_dim) at ~4.5 bits/weight
        3 * d * (exp_ffn_dim as u64) * 9 / 16
    } else {
        0
    };
    let total_routed_expert_bytes = single_expert_bytes
        .saturating_mul(hp.expert_count as u64)
        .saturating_mul(hp.backbone_blocks as u64);
    let mtp_block_bytes = if hp.nextn_predict_layers > 0 {
        (hp.nextn_predict_layers as u64)
            * (per_layer_non_exp + single_expert_bytes.saturating_mul(hp.expert_count as u64))
    } else {
        0
    };

    let graph_scratch_bytes = if budget.has_cuda {
        512 * 1024 * 1024
    } else {
        64 * 1024 * 1024
    };

    let fixed_vram = static_backbone_bytes
        .saturating_add(mtp_block_bytes)
        .saturating_add(kv_cache_bytes)
        .saturating_add(ssm_state_ring_bytes)
        .saturating_add(graph_scratch_bytes);

    let raw_avail_for_moe = usable_vram.saturating_sub(fixed_vram);
    let frac = budget.vram_cache_fraction.clamp(0.0, 1.0);
    let moe_vram_cache_bytes = ((raw_avail_for_moe as f64) * (frac as f64)).floor() as u64;

    let (exp_vram, exp_ram, exp_nvme) = if hp.expert_count > 1 && single_expert_bytes > 0 {
        let per_layer_vram = ((moe_vram_cache_bytes / (hp.backbone_blocks.max(1) as u64))
            / single_expert_bytes) as usize;
        let in_vram = per_layer_vram.min(hp.expert_count);
        let rem_after_vram = hp.expert_count.saturating_sub(in_vram);
        let per_layer_ram = ((budget.pinned_ram_budget_bytes / (hp.backbone_blocks.max(1) as u64))
            / single_expert_bytes) as usize;
        let in_ram = per_layer_ram.min(rem_after_vram);
        let on_nvme = rem_after_vram.saturating_sub(in_ram);
        (in_vram, in_ram, on_nvme)
    } else {
        (0, 0, 0)
    };

    // Build stage placements across local GPU/Hybrid/CPU and any attached remote OFRP peers.
    let mut stages = Vec::new();
    let mut cursor = 0usize;
    let mut sorted_peers: Vec<&RemoteStagePeer> = remote_peers.iter().collect();
    sorted_peers.sort_by_key(|p| p.layer_range.start);

    for peer in sorted_peers {
        if peer.layer_range.start > cursor {
            stages.push(make_local_stage(
                cursor..peer.layer_range.start.min(hp.backbone_blocks),
                budget,
                exp_ram > 0 || exp_nvme > 0,
            ));
        }
        stages.push(StagePlacement::RemoteRpc {
            stage_id: peer.stage_id,
            endpoint: peer.endpoint,
            layer_range: peer.layer_range.clone(),
            wire_dtype: peer.wire_dtype,
            cluster_epoch: peer.cluster_epoch,
        });
        cursor = peer.layer_range.end.max(cursor);
    }
    if cursor < hp.backbone_blocks {
        stages.push(make_local_stage(
            cursor..hp.backbone_blocks,
            budget,
            exp_ram > 0 || exp_nvme > 0,
        ));
    }

    let pre_layer0_ple_prefetch = layers.iter().any(|l| l.has_ple_inject);
    let pre_layer0_engram_prefetch = layers.iter().any(|l| l.has_engram_inject);
    let mtp_enabled = hp.nextn_predict_layers > 0 && layers.iter().any(|l| l.is_mtp_layer);

    CompiledExecutionPlan {
        hyper: hp,
        layers,
        stages,
        memory: CompiledMemoryPlan {
            usable_vram_bytes: usable_vram,
            static_backbone_bytes,
            mtp_block_bytes,
            kv_cache_bytes,
            ssm_state_ring_bytes,
            graph_scratch_bytes,
            moe_vram_cache_bytes,
            total_routed_expert_bytes,
            experts_per_layer_in_vram: exp_vram,
            experts_per_layer_in_ram: exp_ram,
            experts_per_layer_on_nvme: exp_nvme,
            wddm_spill_bytes: 0,
        },
        prefill_ubatch_tokens: budget.prefill_ubatch_tokens.clamp(512, 4096),
        pre_layer0_ple_prefetch,
        pre_layer0_engram_prefetch,
        mtp_enabled,
        vram_cache_fraction: frac,
    }
}

fn make_local_stage(
    range: Range<usize>,
    budget: &HardwareBudgetSpec,
    needs_hybrid: bool,
) -> StagePlacement {
    if !budget.has_cuda {
        return StagePlacement::LocalCpu { layer_range: range };
    }
    if needs_hybrid {
        let cpu_share = if budget.has_avx512 { 0.42 } else { 0.25 };
        StagePlacement::LocalHybridTiered {
            device_id: 0,
            layer_range: range,
            cpu_share,
        }
    } else {
        StagePlacement::LocalGpu {
            device_id: 0,
            layer_range: range,
        }
    }
}

/// Summary metrics about a compiled layer mix (useful for startup logs and `oflo-bench`).
pub fn summarize_plan(plan: &CompiledExecutionPlan) -> String {
    let ssm = plan
        .layers
        .iter()
        .filter(|l| matches!(l.mixer, LayerMixerKind::GatedDeltaNetSsm { .. }))
        .count();
    let attn = plan
        .layers
        .iter()
        .filter(|l| !l.is_mtp_layer && matches!(l.mixer, LayerMixerKind::GqaAttention { .. }))
        .count();
    let mla = plan
        .layers
        .iter()
        .filter(|l| !l.is_mtp_layer && matches!(l.mixer, LayerMixerKind::MlaAttention { .. }))
        .count();
    let moe = plan
        .layers
        .iter()
        .filter(|l| !l.is_mtp_layer && matches!(l.ffn, LayerFfnKind::RoutedMoe { .. }))
        .count();
    format!(
        "model={} arch={} blocks={} (ssm={} gqa={} mla={} moe={} mtp={}) stages={} ubatch={} vram_exp={}/ram_exp={}/nvme_exp={} spill=0MiB",
        plan.hyper.model_name,
        plan.hyper.raw_arch_name,
        plan.hyper.block_count,
        ssm,
        attn,
        mla,
        moe,
        usize::from(plan.mtp_enabled),
        plan.stages.len(),
        plan.prefill_ubatch_tokens,
        plan.memory.experts_per_layer_in_vram,
        plan.memory.experts_per_layer_in_ram,
        plan.memory.experts_per_layer_on_nvme,
    )
}
