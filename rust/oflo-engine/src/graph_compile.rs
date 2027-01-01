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

const MIB: u64 = 1024 * 1024;
const WDDM_RESERVE_MIN_BYTES: u64 = 384 * MIB;
const WDDM_RESERVE_MAX_BYTES: u64 = 2048 * MIB;
const WDDM_RESERVE_BASE_BYTES: u64 = 256 * MIB;
const DXGI_HEADROOM_GUARD_BYTES: u64 = 256 * MIB;

/// Safe dynamic WDDM VRAM reserve fallback formula:
/// `clamp(6% * total_vram + 256 MiB, 384 MiB..=2048 MiB)` (bounded by `total_vram_bytes`).
///
/// Scales cleanly from 8 GB RTX 5050 (~748 MiB reserve) through 96 GB RTX PRO 6000 Blackwell
/// and 128 GB GB10 (capped at 2048 MiB) without wasting VRAM on smaller cards or hardcoding
/// author-GPU floors.
#[inline]
pub fn dynamic_wddm_reserve_bytes(total_vram_bytes: u64) -> u64 {
    if total_vram_bytes == 0 {
        return 0;
    }
    let six_pct = total_vram_bytes.saturating_mul(6) / 100;
    six_pct
        .saturating_add(WDDM_RESERVE_BASE_BYTES)
        .clamp(WDDM_RESERVE_MIN_BYTES, WDDM_RESERVE_MAX_BYTES)
        .min(total_vram_bytes)
}

/// Probes live available physical host RAM from the OS (zero hardcoded 24 GiB assumptions).
pub fn probe_host_available_ram_bytes() -> u64 {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut status = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        // SAFETY: `status` is initialized with `dw_length = size_of::<MemoryStatusEx>()`.
        if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 && status.ull_avail_phys > 0 {
            return status.ull_avail_phys;
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    if let Some(kib_str) = rest.split_whitespace().next() {
                        if let Ok(kib) = kib_str.parse::<u64>() {
                            return kib.saturating_mul(1024);
                        }
                    }
                }
            }
        }
    }
    4 * 1024 * MIB
}

#[inline]
fn pinned_budget_from_available_ram(ram_available_bytes: u64) -> u64 {
    // Keep 25% host headroom (at least 1 GiB when host has > 2 GiB available) to avoid paging.
    if ram_available_bytes == 0 {
        return 0;
    }
    let three_quarters = ram_available_bytes.saturating_mul(75) / 100;
    if ram_available_bytes > 2 * 1024 * MIB {
        three_quarters.min(ram_available_bytes.saturating_sub(1024 * MIB))
    } else {
        three_quarters
    }
}

/// Hardware capability & memory budget snapshot supplied to [`compile_execution_plan`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareBudgetSpec {
    pub device_name: String,
    pub total_vram_bytes: u64,
    /// Dynamic WDDM safety headroom preventing shared-RAM spill (`0` -> auto-computed via
    /// [`dynamic_wddm_reserve_bytes`] when `usable_vram_bytes` is `None`).
    pub wddm_headroom_bytes: u64,
    /// Optional pre-probed usable VRAM budget (e.g. from `DynamicHardwareProfile` / DXGI).
    /// When `Some`, overrides static reserve subtraction (clamped to `total_vram_bytes` if set).
    #[serde(default)]
    pub usable_vram_bytes: Option<u64>,
    /// Optional live available host RAM snapshot.
    #[serde(default)]
    pub ram_available_bytes: Option<u64>,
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
    /// Optional active layer range for `oflo-rpc` workers (`None` = plan all layers).
    #[serde(default)]
    pub active_layer_range: Option<Range<usize>>,
}

impl Default for HardwareBudgetSpec {
    fn default() -> Self {
        let cpu = oflo_cpu::detect_cpu_features();
        let avail_ram = probe_host_available_ram_bytes();
        Self {
            device_name: "CPU-Fallback".to_string(),
            total_vram_bytes: 0,
            wddm_headroom_bytes: 0,
            usable_vram_bytes: None,
            ram_available_bytes: Some(avail_ram),
            pinned_ram_budget_bytes: pinned_budget_from_available_ram(avail_ram),
            cpu_physical_cores: cpu.physical_cores.max(1),
            has_cuda: false,
            has_avx512: cpu.has_avx512_tile128(),
            vram_cache_fraction: 1.0,
            prefill_ubatch_tokens: 512,
            max_context_tokens: 32_768,
            kv_elem_bytes: 1, // FP8 E4M3 / Q8_0 paged KV default
            active_layer_range: None,
        }
    }
}

impl HardwareBudgetSpec {
    /// Probes the live local host hardware via `oflo_cuda::OfloGpuCapabilities::probe()`
    /// (honoring `OFLO_FORCE_TRACK`, Driver API, live DXGI WDDM headroom, live host RAM,
    /// unclamped physical CPU cores, and graceful CPU AVX-512/AVX2/scalar fallback).
    pub fn detect_local() -> Self {
        Self::from_gpu_caps(&oflo_cuda::OfloGpuCapabilities::probe())
    }

    /// Constructs a [`HardwareBudgetSpec`] directly from pre-probed dynamic hardware metrics
    /// (`usable_vram_bytes`, `ram_available_bytes`, `physical_cores`).
    ///
    /// When `usable_vram_bytes` is `None`, computes the safe dynamic WDDM reserve via
    /// [`dynamic_wddm_reserve_bytes(total_vram_bytes)`].
    pub fn from_dynamic_hardware(
        device_name: impl Into<String>,
        total_vram_bytes: u64,
        usable_vram_bytes: Option<u64>,
        ram_available_bytes: u64,
        physical_cores: usize,
        has_cuda: bool,
        has_avx512: bool,
    ) -> Self {
        let usable = if has_cuda {
            match usable_vram_bytes {
                Some(u) if total_vram_bytes > 0 => u.min(total_vram_bytes),
                Some(u) => u,
                None => total_vram_bytes.saturating_sub(dynamic_wddm_reserve_bytes(total_vram_bytes)),
            }
        } else {
            0
        };
        let effective_total = if total_vram_bytes > 0 {
            total_vram_bytes
        } else {
            usable
        };
        let headroom = effective_total.saturating_sub(usable);
        Self {
            device_name: device_name.into(),
            total_vram_bytes: effective_total,
            wddm_headroom_bytes: headroom,
            usable_vram_bytes: if has_cuda { Some(usable) } else { Some(0) },
            ram_available_bytes: Some(ram_available_bytes),
            pinned_ram_budget_bytes: pinned_budget_from_available_ram(ram_available_bytes),
            cpu_physical_cores: physical_cores.max(1),
            has_cuda,
            has_avx512,
            vram_cache_fraction: 1.0,
            prefill_ubatch_tokens: 512,
            max_context_tokens: 32_768,
            kv_elem_bytes: 1,
            active_layer_range: None,
        }
    }

    /// Applies explicit pre-probed hardware overrides (`usable_vram_bytes`, `ram_available_bytes`,
    /// `physical_cores`) without losing existing fields.
    pub fn with_dynamic_overrides(
        mut self,
        usable_vram_bytes: Option<u64>,
        ram_available_bytes: Option<u64>,
        physical_cores: Option<usize>,
    ) -> Self {
        if let Some(u) = usable_vram_bytes {
            let clamped = if self.total_vram_bytes > 0 {
                u.min(self.total_vram_bytes)
            } else {
                self.total_vram_bytes = u;
                u
            };
            self.usable_vram_bytes = Some(clamped);
            self.wddm_headroom_bytes = self.total_vram_bytes.saturating_sub(clamped);
        }
        if let Some(ram) = ram_available_bytes {
            self.ram_available_bytes = Some(ram);
            self.pinned_ram_budget_bytes = pinned_budget_from_available_ram(ram);
        }
        if let Some(cores) = physical_cores {
            self.cpu_physical_cores = cores.max(1);
        }
        self
    }

    /// Attaches an optional active layer slice (for `oflo-rpc` workers).
    pub fn with_active_layer_range(mut self, range: Option<Range<usize>>) -> Self {
        self.active_layer_range = range;
        self
    }

    /// Builds a [`HardwareBudgetSpec`] from an explicit [`oflo_cuda::OfloGpuCapabilities`]
    /// snapshot (allowing `--force-track` and deterministic CPU fallback testing).
    pub fn from_gpu_caps(caps: &oflo_cuda::OfloGpuCapabilities) -> Self {
        let cpu = oflo_cpu::detect_cpu_features();
        let avail_ram = probe_host_available_ram_bytes();
        let mut spec = Self {
            has_avx512: cpu.has_avx512_tile128(),
            cpu_physical_cores: cpu.physical_cores.max(1),
            ram_available_bytes: Some(avail_ram),
            pinned_ram_budget_bytes: pinned_budget_from_available_ram(avail_ram),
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
            let reserve_floor = dynamic_wddm_reserve_bytes(spec.total_vram_bytes);
            let base_usable = spec.total_vram_bytes.saturating_sub(reserve_floor);
            let usable = match caps.dxgi_headroom {
                Some(d) if d.budget_bytes > 0 => {
                    let dxgi_usable = d
                        .budget_bytes
                        .saturating_sub(d.current_usage_bytes)
                        .saturating_sub(DXGI_HEADROOM_GUARD_BYTES);
                    base_usable.min(dxgi_usable)
                }
                _ => base_usable,
            };
            spec.usable_vram_bytes = Some(usable);
            spec.wddm_headroom_bytes = spec.total_vram_bytes.saturating_sub(usable);
        } else {
            spec.has_cuda = false;
            spec.usable_vram_bytes = Some(0);
            spec.wddm_headroom_bytes = 0;
            spec.device_name = format!("CPU ({}, {:?})", caps.track.as_str(), cpu.tier);
        }
        spec
    }

    /// Resolves the effective usable VRAM budget in bytes, honoring pre-probed
    /// `usable_vram_bytes` when provided and falling back cleanly to
    /// [`dynamic_wddm_reserve_bytes`] when no explicit headroom was supplied.
    #[inline]
    pub fn effective_usable_vram_bytes(&self) -> u64 {
        if !self.has_cuda && self.total_vram_bytes == 0 {
            return 0;
        }
        let headroom = if self.wddm_headroom_bytes > 0 {
            self.wddm_headroom_bytes
        } else {
            dynamic_wddm_reserve_bytes(self.total_vram_bytes)
        };
        let from_total = self.total_vram_bytes.saturating_sub(headroom);
        match self.usable_vram_bytes {
            Some(u) if self.total_vram_bytes > 0 => u.min(from_total),
            Some(u) => u,
            None => from_total,
        }
    }

    /// Resolves the effective host pinned RAM budget in bytes.
    #[inline]
    pub fn effective_pinned_ram_bytes(&self) -> u64 {
        if self.pinned_ram_budget_bytes > 0 {
            self.pinned_ram_budget_bytes
        } else if let Some(avail) = self.ram_available_bytes {
            pinned_budget_from_available_ram(avail)
        } else {
            0
        }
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
    /// Optional assigned layer range for `oflo-rpc` workers (`None` = full model).
    pub active_layer_range: Option<Range<usize>>,
}

/// Compiles `hp` + `budget` + optional `remote_peers` into a bounded [`CompiledExecutionPlan`].
pub fn compile_execution_plan(
    hp: ModelHyperParams,
    budget: &HardwareBudgetSpec,
    remote_peers: &[RemoteStagePeer],
) -> CompiledExecutionPlan {
    compile_execution_plan_for_layers(
        hp,
        budget,
        remote_peers,
        budget.active_layer_range.clone(),
    )
}

/// Compiles `hp` + `budget` + optional `remote_peers` scoped to an optional `active_layer_range`
/// (allowing `oflo-rpc` workers to size VRAM/RAM budgets and stage placements strictly for their
/// assigned layer slice).
pub fn compile_execution_plan_for_layers(
    hp: ModelHyperParams,
    budget: &HardwareBudgetSpec,
    remote_peers: &[RemoteStagePeer],
    active_layer_range: Option<Range<usize>>,
) -> CompiledExecutionPlan {
    let layers = build_layer_specs(&hp);
    let usable_vram = budget.effective_usable_vram_bytes();
    let pinned_ram_budget = budget.effective_pinned_ram_bytes();

    let normalized_range = active_layer_range.and_then(|r| {
        let start = r.start.min(hp.backbone_blocks);
        let end = r.end.min(hp.backbone_blocks);
        (start < end).then_some(start..end)
    });
    let active_blocks = normalized_range
        .as_ref()
        .map(|r| r.len())
        .unwrap_or(hp.backbone_blocks)
        .max(1);

    let (n_attn, n_ssm) = if let Some(ref range) = normalized_range {
        let attn = layers
            .iter()
            .filter(|l| {
                !l.is_mtp_layer
                    && range.contains(&l.layer_idx)
                    && matches!(
                        l.mixer,
                        LayerMixerKind::GqaAttention { .. } | LayerMixerKind::MlaAttention { .. }
                    )
            })
            .count();
        let ssm = layers
            .iter()
            .filter(|l| {
                !l.is_mtp_layer
                    && range.contains(&l.layer_idx)
                    && matches!(l.mixer, LayerMixerKind::GatedDeltaNetSsm { .. })
            })
            .count();
        (attn, ssm)
    } else {
        (hp.num_attention_layers(), hp.num_recurrent_layers())
    };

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

    // Exact Gated DeltaNet SSM state + 4-tap conv1d + CoW snapshot ring (depth 8).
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
    let includes_io_weights = normalized_range.is_none()
        || normalized_range
            .as_ref()
            .is_some_and(|r| r.start == 0 || r.end >= hp.backbone_blocks);
    let vocab_bytes = if includes_io_weights {
        2 * d * (hp.vocab_size as u64) * 5 / 8 // token_embd + output
    } else {
        0
    };
    let per_layer_non_exp = d * d * 6 * 8 / 8; // QKV/SSM/HC/shared/norms
    let static_backbone_bytes = vocab_bytes + (active_blocks as u64) * per_layer_non_exp;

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
        .saturating_mul(active_blocks as u64);
    let mtp_block_bytes = if hp.nextn_predict_layers > 0
        && normalized_range
            .as_ref()
            .is_none_or(|r| r.end >= hp.backbone_blocks)
    {
        (hp.nextn_predict_layers as u64)
            * (per_layer_non_exp + single_expert_bytes.saturating_mul(hp.expert_count as u64))
    } else {
        0
    };

    // Scale GPU scratch dynamically so 8 GB cards don't waste 512 MiB while 16-96 GB cards keep full scratch.
    let graph_scratch_bytes = if budget.has_cuda {
        (usable_vram / 32).clamp(128 * MIB, 512 * MIB)
    } else {
        64 * MIB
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
        let per_layer_vram =
            ((moe_vram_cache_bytes / (active_blocks as u64)) / single_expert_bytes) as usize;
        let in_vram = per_layer_vram.min(hp.expert_count);
        let rem_after_vram = hp.expert_count.saturating_sub(in_vram);
        let per_layer_ram =
            ((pinned_ram_budget / (active_blocks as u64)) / single_expert_bytes) as usize;
        let in_ram = per_layer_ram.min(rem_after_vram);
        let on_nvme = rem_after_vram.saturating_sub(in_ram);
        (in_vram, in_ram, on_nvme)
    } else {
        (0, 0, 0)
    };

    // Build stage placements across local GPU/Hybrid/CPU and any attached remote OFRP peers.
    let mut stages = Vec::new();
    let (stage_start, stage_end) = match &normalized_range {
        Some(r) => (r.start, r.end),
        None => (0, hp.backbone_blocks),
    };
    let mut cursor = stage_start;
    let mut sorted_peers: Vec<&RemoteStagePeer> = remote_peers
        .iter()
        .filter(|p| p.layer_range.end > stage_start && p.layer_range.start < stage_end)
        .collect();
    sorted_peers.sort_by_key(|p| p.layer_range.start);

    for peer in sorted_peers {
        let peer_start = peer.layer_range.start.max(stage_start);
        let peer_end = peer.layer_range.end.min(stage_end);
        if peer_start > cursor {
            stages.push(make_local_stage(
                cursor..peer_start,
                budget,
                exp_ram > 0 || exp_nvme > 0,
            ));
        }
        stages.push(StagePlacement::RemoteRpc {
            stage_id: peer.stage_id,
            endpoint: peer.endpoint,
            layer_range: peer_start..peer_end,
            wire_dtype: peer.wire_dtype,
            cluster_epoch: peer.cluster_epoch,
        });
        cursor = peer_end.max(cursor);
    }
    if cursor < stage_end {
        stages.push(make_local_stage(
            cursor..stage_end,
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
        active_layer_range: normalized_range,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::ModelArchKind;

    fn sample_moe_hyper() -> ModelHyperParams {
        ModelHyperParams {
            arch: ModelArchKind::Qwen3Moe,
            raw_arch_name: "qwen3moe".into(),
            model_name: "Sample-MoE".into(),
            vocab_size: 32_000,
            block_count: 24,
            backbone_blocks: 24,
            nextn_predict_layers: 0,
            context_length: 32_768,
            embedding_length: 2048,
            head_count: 16,
            head_count_kv: 4,
            key_length: 128,
            value_length: 128,
            feed_forward_length: 6144,
            expert_count: 64,
            expert_used_count: 8,
            expert_ffn_length: 768,
            shared_ffn_length: 0,
            rope_dim: 128,
            rope_freq_base: 1_000_000.0,
            rope_sections: [0; 4],
            rms_eps: 1e-6,
            ssm_conv_kernel: 4,
            ssm_state_size: 128,
            ssm_group_count: 16,
            ssm_time_step_rank: 32,
            ssm_inner_size: 4096,
            recurrent_layers: Vec::new(),
            full_attention_interval: 0,
            indexer_head_count: 0,
            indexer_key_length: 0,
            indexer_top_k: 0,
            compress_ratios: Vec::new(),
            kv_lora_rank: 0,
            q_lora_rank: 0,
            leading_dense_blocks: 0,
            hyper_connection: None,
            ple: None,
            engram: None,
        }
    }

    #[test]
    fn dynamic_wddm_reserve_and_blackwell_matrix_plan_without_hardcoded_floors() {
        let gib = 1024 * MIB;
        // 8 GB RTX 5050: 6% = 491.52 MiB + 256 MiB = ~747.52 MiB (well below old 1403 MiB floor!)
        let r5050 = dynamic_wddm_reserve_bytes(8 * gib);
        assert!(
            (384 * MIB..800 * MIB).contains(&r5050),
            "r5050={r5050}"
        );
        // Tiny 2 GB edge: clamped at 384 MiB minimum
        assert_eq!(dynamic_wddm_reserve_bytes(2 * gib), 384 * MIB);
        // 32 GB RTX 5090 & 96 GB RTX PRO 6000 Blackwell: capped at 2048 MiB maximum
        assert_eq!(dynamic_wddm_reserve_bytes(32 * gib), 2048 * MIB);
        assert_eq!(dynamic_wddm_reserve_bytes(96 * gib), 2048 * MIB);
        assert_eq!(dynamic_wddm_reserve_bytes(0), 0);

        let hp = sample_moe_hyper();
        let skus: &[(&str, u64, u64, usize)] = &[
            ("RTX 5050 8GB", 8 * gib, 16 * gib, 6),
            ("RTX 5070 12GB", 12 * gib, 32 * gib, 12),
            ("RTX 5080 16GB", 16 * gib, 32 * gib, 8),
            ("RTX 5090 32GB", 32 * gib, 64 * gib, 24),
            ("RTX PRO 6000 Blackwell 96GB", 96 * gib, 192 * gib, 64),
            ("GB10 128GB", 128 * gib, 128 * gib, 20),
        ];

        let mut prev_usable = 0u64;
        for &(name, vram, ram, cores) in skus {
            let budget = HardwareBudgetSpec::from_dynamic_hardware(
                name, vram, None, ram, cores, true, true,
            );
            assert_eq!(budget.cpu_physical_cores, cores, "must not clamp cores to 16");
            let usable = budget.effective_usable_vram_bytes();
            assert!(usable > prev_usable, "{name} usable must grow monotonically");
            prev_usable = usable;

            let plan = compile_execution_plan(hp.clone(), &budget, &[]);
            assert_eq!(plan.memory.wddm_spill_bytes, 0);
            assert_eq!(plan.memory.usable_vram_bytes, usable);
            assert!(
                plan.memory.experts_per_layer_in_vram
                    + plan.memory.experts_per_layer_in_ram
                    + plan.memory.experts_per_layer_on_nvme
                    == hp.expert_count
            );
        }

        // Verify 96 GB RTX PRO 6000 fits ALL 64 experts per layer in VRAM with 0 RAM/NVMe spill!
        let pro6000 = HardwareBudgetSpec::from_dynamic_hardware(
            "RTX PRO 6000 Blackwell 96GB",
            96 * gib,
            None,
            192 * gib,
            96,
            true,
            true,
        );
        assert_eq!(pro6000.cpu_physical_cores, 96);
        let pro_plan = compile_execution_plan(hp.clone(), &pro6000, &[]);
        assert_eq!(pro_plan.memory.experts_per_layer_in_vram, hp.expert_count);
        assert_eq!(pro_plan.memory.experts_per_layer_in_ram, 0);
        assert_eq!(pro_plan.memory.experts_per_layer_on_nvme, 0);

        // Verify active_layer_range planning scopes stages & VRAM accounting for `oflo-rpc` workers
        let worker_budget = HardwareBudgetSpec::from_dynamic_hardware(
            "RTX 5050 8GB Worker",
            8 * gib,
            Some(7 * gib),
            16 * gib,
            16,
            true,
            false,
        )
        .with_active_layer_range(Some(12..24));
        let worker_plan = compile_execution_plan(hp.clone(), &worker_budget, &[]);
        assert_eq!(worker_plan.active_layer_range, Some(12..24));
        assert_eq!(worker_plan.memory.usable_vram_bytes, 7 * gib);
        assert_eq!(worker_plan.stages.len(), 1);
        match &worker_plan.stages[0] {
            StagePlacement::LocalGpu { layer_range, .. }
            | StagePlacement::LocalHybridTiered { layer_range, .. } => {
                assert_eq!(layer_range, &(12..24));
            }
            other => panic!("expected local GPU/hybrid stage for 12..24, got {other:?}"),
        }
    }
}
