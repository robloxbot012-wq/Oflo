//! Generalized `N >= 1` Strata topology solver unifying Standalone, LAN Server/Client,
//! all 5 `ClusterTransportMode`s, Server-PC-First coordinator selection, Halda+Strata
//! cluster placement, dense `-ncffn` fallback, and peer-drop rebalancing.

use crate::cluster::models::{
    ClusterConfig, ClusterMachineRole, ClusterNodeRole, GpuDeviceSpec,
    InferencePoolMode, LinkClass, MoEModelProfile, NodeActivitySummary, NodeHardwareProfile,
    NodePlacementAssignment, PipelineInferenceStage, PlacementPlan, RooflineEstimate,
    RouterBackendEntry, RouterBackendsPushPayload, TensorOverrideRule, WireLinkClass,
    DEFAULT_HELPER_DRAFT_PORT,
};
use crate::models::{
    ContextWindowMode, GgufHeaderInfo, SlotAllocationMode, SlotConfig, VramFitStatus,
};
use crate::strata::args::emit_llama_server_args;
use crate::strata::binary_probe::{MoeCacheSplitBehavior, StrataBinaryCaps};
use crate::strata::calibration::StrataCalibrationEntry;
use crate::strata::envelope::{
    select_coordinator_drive, select_primary_coordinator_index, ClusterTopology, NvmeGen,
    TopologyNode,
};
use crate::strata::geometry::{
    clamp_manual_context, from_gguf_header_and_bytes, normalize_kv_cache_mode,
    resolve_concrete_kv_fallback, StrataModelGeometry,
};
use crate::strata::roofline::{
    engram_exposed_latency_ms, estimate_prespec_hit_rate, expected_tokens_per_step,
    forecast_oflo_v8_plan, forecast_strata_plan, optimal_cpu_share, saguaro_fanout_budget,
    u_eff_ratio, v8_nvme_ioring_gbps, v8_optimal_cpu_share, RooflineParams,
};
use crate::strata::{
    StrataFitTier, StrataForecast, StrataLazyMode, StrataLoadMode, StrataMode,
    StrataOffloadDirective, StrataSolvePolicy, StrataTopologyPlan,
};
use std::cmp::Ordering;
use std::time::Instant;

const MIB_U64: u64 = 1024 * 1024;
const MIB_F64: f64 = 1_048_576.0;
const EXTRA_UB2048_SCRATCH_MB: u64 = 256;
const LARGE_MOE_UB2048_SCRATCH_MB: u64 = 4096;
const RPC_TRAILING_COMPUTE_RESERVE_MB: u64 = 768;
const RPC_TRAILING_COMPUTE_TIGHT_RESERVE_MB: u64 = 512;
const RPC_TRAILING_OUTPUT_RESERVE_MAX_MB: u64 = 512;
const ENGRAM_HOT_RAM_RESERVE_MB: u64 = 1536;

fn bytes_to_mib_ceil(bytes: u64) -> u64 {
    bytes.saturating_add(MIB_U64 - 1) / MIB_U64
}

fn kv_budget_mb_for(geom: &StrataModelGeometry, kv_type: &str, total_tokens: i32) -> u64 {
    let bytes = geom.kv_bytes_per_token(kv_type) * (total_tokens.max(4096) as f64);
    (bytes / MIB_F64).ceil().max(64.0) as u64
}

fn compute_coord_scratch_mb(geom: &StrataModelGeometry, ubatch_size: u32, oom_backoff_step: u32) -> u64 {
    let is_large_moe = geom.is_moe()
        && (geom.total_model_bytes >= 64 * 1024 * MIB_U64 || geom.embedding_length >= 4096);
    if is_large_moe && ubatch_size >= 2048 {
        match oom_backoff_step {
            0 => LARGE_MOE_UB2048_SCRATCH_MB,
            1 => 4608,
            _ => 5120,
        }
    } else if is_large_moe {
        768
    } else {
        EXTRA_UB2048_SCRATCH_MB
    }
}

fn trailing_rpc_reserve_mb(geom: &StrataModelGeometry, oom_backoff_step: u32) -> u64 {
    let output_est = (bytes_to_mib_ceil(geom.embd_and_output_bytes) / 2)
        .min(RPC_TRAILING_OUTPUT_RESERVE_MAX_MB);
    let compute_res = match oom_backoff_step {
        0 => RPC_TRAILING_COMPUTE_TIGHT_RESERVE_MB,
        1 => 640,
        _ => RPC_TRAILING_COMPUTE_RESERVE_MB,
    };
    compute_res.saturating_add(output_est)
}

fn calibrated_device_vram_mb(
    node: &TopologyNode,
    dev_index: usize,
    calibration: Option<&StrataCalibrationEntry>,
) -> u64 {
    let step = calibration.map(|c| c.oom_backoff_step).unwrap_or(0);
    let emp = calibration
        .and_then(|c| c.safe_vram_reserve_mb_per_dev.get(dev_index).copied())
        .filter(|&v| v > 0);
    node.calibrated_usable_vram_mb(step, emp)
}

fn resolve_threads_for_tier(primary: &TopologyNode, fit_tier: StrataFitTier) -> (u32, u32) {
    let phys = if primary.physical_cores > 0 {
        primary.physical_cores
    } else {
        (primary.logical_cores / 2).max(4)
    };
    match fit_tier {
        StrataFitTier::VramOnly | StrataFitTier::ClusterPooledVram => {
            let decode = phys.clamp(2, 4);
            let batch = phys.clamp(4, 6);
            (decode, batch)
        }
        _ => {
            let reserve = if !primary.is_headless_server && phys >= 6 {
                1
            } else {
                0
            };
            let decode = phys.saturating_sub(reserve).clamp(4, 16);
            let batch = phys.clamp(decode, 16);
            (decode, batch)
        }
    }
}

fn filter_rpc_peers<'a>(
    topology: &'a ClusterTopology,
    primary_idx: usize,
    _policy: &StrataSolvePolicy,
    advisories: &mut Vec<String>,
) -> Vec<&'a TopologyNode> {
    let filter = crate::lan_policy::TransportFilter::new(topology.transport_mode);
    let mut eligible = Vec::new();
    let mut skipped_mode = 0usize;

    for (idx, node) in topology.nodes.iter().enumerate() {
        if idx == primary_idx {
            continue;
        }
        if !node.is_eligible_for_cluster_pool()
            || node.usable_vram_mb() == 0
            || node.rpc_endpoint().is_none()
        {
            continue;
        }
        if filter.accepts_wire_link_class(node.link_class) {
            if node.link_class == WireLinkClass::LanWifi {
                advisories.push(format!(
                    "Wi-Fi RPC peer '{}' ({}) included under {:?}; wired Ethernet is preferred for lowest tail latency.",
                    node.host_name, node.lan_ip, topology.transport_mode
                ));
            }
            eligible.push(node);
        } else {
            skipped_mode += 1;
        }
    }

    if skipped_mode > 0 {
        advisories.push(format!(
            "Transport mode {:?} filtered {skipped_mode} peer(s) outside active link policy.",
            topology.transport_mode
        ));
    }

    eligible.sort_by(|a, b| {
        b.link_class
            .priority_rank()
            .cmp(&a.link_class.priority_rank())
            .then_with(|| b.usable_vram_mb().cmp(&a.usable_vram_mb()))
            .then_with(|| {
                b.gpu_eff_bw_gbps()
                    .partial_cmp(&a.gpu_eff_bw_gbps())
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| a.node_id.cmp(&b.node_id))
    });
    eligible
}

fn compute_slot_plan(
    geom: &StrataModelGeometry,
    kv_headroom_mb: u64,
    policy: &StrataSolvePolicy,
    fit_tier: StrataFitTier,
    primary: &TopologyNode,
    off_over_vram: bool,
) -> (SlotConfig, u64) {
    let native_ctx = (geom.native_context_length as i32).clamp(4096, 131_072);
    let requested_kv = normalize_kv_cache_mode(&policy.kv_cache_type);
    let logical_cores = primary.logical_cores.max(2) as usize;
    let core_cap = (logical_cores / 2).clamp(1, 8) as i32;
    let ram_cap = (primary.usable_ram_mb() / 4096).clamp(1, 8) as i32;
    let host_cap = core_cap.min(ram_cap);

    let is_tiered_offload = matches!(
        fit_tier,
        StrataFitTier::VramRamHybrid
            | StrataFitTier::VramRamNvmeStream
            | StrataFitTier::ClusterHaldaStrata
    );
    let target_ctx = match (policy.context_mode, policy.manual_context_tokens) {
        (ContextWindowMode::Manual, Some(req)) => clamp_manual_context(req, native_ctx),
        _ => native_ctx.min(32_768),
    };

    let desired_total_tokens = if policy.slot_mode == SlotAllocationMode::Manual {
        target_ctx.saturating_mul(policy.manual_slots.clamp(1, 8))
    } else {
        target_ctx
    };
    let resolved_kv = if requested_kv != "auto" {
        resolve_concrete_kv_fallback(Some(requested_kv), None)
    } else if is_tiered_offload {
        if kv_budget_mb_for(geom, "q8_0", desired_total_tokens.min(32_768)) <= kv_headroom_mb
            || (geom.is_mla() && kv_budget_mb_for(geom, "q8_0", 8_192) <= kv_headroom_mb)
        {
            "q8_0"
        } else {
            "q4_0"
        }
    } else {
        let comfort = if policy.slot_mode == SlotAllocationMode::Manual {
            policy.manual_slots.clamp(1, 8)
        } else {
            host_cap.clamp(1, 4)
        };
        let min_par = if policy.slot_mode == SlotAllocationMode::Manual {
            policy.manual_slots.clamp(1, 8)
        } else {
            host_cap.clamp(1, 2)
        };
        let f16_mb = kv_budget_mb_for(geom, "f16", target_ctx) as f64;
        let q8_mb = kv_budget_mb_for(geom, "q8_0", target_ctx) as f64;
        if f16_mb * (comfort as f64) <= (kv_headroom_mb as f64) * 0.70 {
            "f16"
        } else if q8_mb * (min_par as f64) <= kv_headroom_mb as f64 {
            "q8_0"
        } else {
            "q4_0"
        }
    };

    let candidates = [target_ctx, 24_576, 16_384, 8_192, 4_096];
    let (resolved_count, kv_per_slot_tokens) = match policy.slot_mode {
        SlotAllocationMode::Manual => {
            let slots = policy.manual_slots.clamp(1, 8);
            let ctx = if policy.context_mode == ContextWindowMode::Manual {
                target_ctx
            } else {
                candidates
                    .iter()
                    .copied()
                    .filter(|&c| c <= native_ctx)
                    .find(|&c| kv_budget_mb_for(geom, resolved_kv, c * slots) <= kv_headroom_mb)
                    .unwrap_or(4096)
            };
            (slots, ctx)
        }
        SlotAllocationMode::Auto => {
            if is_tiered_offload {
                let ctx = if policy.context_mode == ContextWindowMode::Manual {
                    target_ctx
                } else {
                    candidates
                        .iter()
                        .copied()
                        .filter(|&c| c <= native_ctx)
                        .find(|&c| kv_budget_mb_for(geom, resolved_kv, c) <= kv_headroom_mb)
                        .unwrap_or(4096)
                };
                (1, ctx)
            } else {
                let max_slots = host_cap.clamp(1, 4);
                let mut best_slots = 0;
                for s in (1..=max_slots).rev() {
                    if kv_budget_mb_for(geom, resolved_kv, target_ctx * s) <= kv_headroom_mb {
                        best_slots = s;
                        break;
                    }
                }
                if best_slots > 0 {
                    (best_slots, target_ctx)
                } else if policy.context_mode == ContextWindowMode::Manual {
                    (1, target_ctx)
                } else {
                    let ctx = candidates
                        .iter()
                        .copied()
                        .filter(|&c| c <= native_ctx)
                        .find(|&c| kv_budget_mb_for(geom, resolved_kv, c) <= kv_headroom_mb)
                        .unwrap_or(4096);
                    (1, ctx)
                }
            }
        }
    };

    let raw_ctx_total = resolved_count.saturating_mul(kv_per_slot_tokens);
    let ctx_total_tokens = if is_tiered_offload
        && policy.slot_mode == SlotAllocationMode::Manual
        && resolved_count > 1
        && policy.context_mode != ContextWindowMode::Manual
        && kv_budget_mb_for(geom, resolved_kv, raw_ctx_total) > kv_headroom_mb
    {
        let max_pool = [65_536, 49_152, 32_768, 24_576, 16_384, 8_192, 4_096]
            .into_iter()
            .find(|&c| c <= raw_ctx_total && kv_budget_mb_for(geom, resolved_kv, c) <= kv_headroom_mb)
            .unwrap_or(kv_per_slot_tokens);
        max_pool.max(kv_per_slot_tokens)
    } else {
        raw_ctx_total
    };
    let actual_kv_mb = kv_budget_mb_for(geom, resolved_kv, ctx_total_tokens);
    let kv_overflows_headroom =
        is_tiered_offload && actual_kv_mb > kv_headroom_mb.saturating_add(512);

    let fit_status = if primary.total_vram_mb() == 0 {
        VramFitStatus::UnknownHardware
    } else if off_over_vram || kv_overflows_headroom {
        VramFitStatus::CpuOffloadRisk
    } else if fit_tier == StrataFitTier::VramOnly && kv_per_slot_tokens < target_ctx {
        VramFitStatus::TightReducedCtx
    } else {
        fit_tier.to_vram_fit_status()
    };

    let rationale = format!(
        "{}: {} slot(s) x {}K {} KV ({} MiB, {} headroom {} MiB)",
        fit_tier.badge_label(),
        resolved_count,
        kv_per_slot_tokens / 1024,
        resolved_kv,
        actual_kv_mb,
        if geom.is_mla() { "MLA" } else { "GQA" },
        kv_headroom_mb
    );

    let slot_cfg = SlotConfig {
        mode: policy.slot_mode,
        manual_count: policy.manual_slots,
        resolved_count,
        kv_per_slot_tokens,
        ctx_total_tokens,
        kv_cache_type: policy.kv_cache_type.clone(),
        resolved_kv_cache_type: resolved_kv.to_string(),
        context_mode: policy.context_mode,
        manual_context_tokens: policy.manual_context_tokens,
        fit_status,
        rationale,
        strata_summary: None,
    };

    (slot_cfg, actual_kv_mb)
}

fn layer_slice_vram_mb(
    geom: &StrataModelGeometry,
    start: u32,
    end: u32,
    total_kv_mb: u64,
) -> u64 {
    if start >= end {
        return 0;
    }
    let (attn, routed, ffn) = geom.layer_range_bytes(start, end);
    let weight_mb = bytes_to_mib_ceil(attn.saturating_add(routed).saturating_add(ffn));
    let total_l = geom.total_layers.max(1) as u64;
    let count = (end - start) as u64;
    let kv_mb = (total_kv_mb.saturating_mul(count).saturating_add(total_l - 1)) / total_l;
    weight_mb.saturating_add(kv_mb)
}

fn max_trailing_layers_for_budget(
    geom: &StrataModelGeometry,
    end_layer: u32,
    vram_budget_mb: u64,
    total_kv_mb: u64,
    min_coord_layers: u32,
) -> (u32, u64) {
    if end_layer <= min_coord_layers || vram_budget_mb == 0 {
        return (0, 0);
    }
    let max_possible = end_layer.saturating_sub(min_coord_layers);
    let mut best_count = 0u32;
    let mut best_mb = 0u64;
    for count in 1..=max_possible {
        let start = end_layer - count;
        let needed = layer_slice_vram_mb(geom, start, end_layer, total_kv_mb);
        if needed <= vram_budget_mb {
            best_count = count;
            best_mb = needed;
        } else {
            break;
        }
    }
    (best_count, best_mb)
}

#[allow(clippy::too_many_arguments)]
fn forecast_plan_for_caps(
    geom: &StrataModelGeometry,
    primary: &TopologyNode,
    remote_peers: &[(&TopologyNode, u32)],
    offload: &StrataOffloadDirective,
    coord_layers: u32,
    embd_offloaded_to_rpc0: bool,
    caps: &StrataBinaryCaps,
    calibration: Option<&StrataCalibrationEntry>,
) -> StrataForecast {
    if caps.is_oflo_v8 {
        forecast_oflo_v8_plan(
            geom,
            primary,
            remote_peers,
            offload,
            coord_layers,
            embd_offloaded_to_rpc0,
            calibration,
        )
    } else {
        forecast_strata_plan(
            geom,
            primary,
            remote_peers,
            offload,
            coord_layers,
            embd_offloaded_to_rpc0,
            calibration,
        )
    }
}

struct MoeCandidate {
    remote_counts: Vec<u32>,
    remote_vram_used_mb: Vec<u64>,
    coord_layers: u32,
    embd_to_rpc0: bool,
    offload: StrataOffloadDirective,
    forecast: StrataForecast,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_moe_candidate(
    geom: &StrataModelGeometry,
    primary: &TopologyNode,
    rpc_peers: &[&TopologyNode],
    remote_counts: Vec<u32>,
    embd_to_rpc0: bool,
    total_kv_mb: u64,
    cpu_share: f32,
    caps: &StrataBinaryCaps,
    calibration: Option<&StrataCalibrationEntry>,
) -> MoeCandidate {
    let total_layers = geom.total_layers.max(1);
    let remote_total: u32 = remote_counts.iter().sum();
    let coord_layers = total_layers.saturating_sub(remote_total).max(1);

    let embd_mb = bytes_to_mib_ceil(geom.embd_and_output_bytes);
    let (coord_attn_b, coord_routed_b, coord_ffn_b) = geom.layer_range_bytes(0, coord_layers);
    let coord_embd_mb = if embd_to_rpc0 && remote_total > 0 {
        0
    } else {
        embd_mb
    };
    let coord_non_exp_mb = coord_embd_mb
        .saturating_add(bytes_to_mib_ceil(coord_attn_b.saturating_add(coord_ffn_b)));
    let coord_routed_mb = bytes_to_mib_ceil(coord_routed_b);
    let coord_kv_mb = (total_kv_mb
        .saturating_mul(coord_layers as u64)
        .saturating_add(total_layers as u64 - 1))
        / (total_layers as u64);

    let oom_backoff_step = calibration.map(|c| c.oom_backoff_step).unwrap_or(0);
    let coord_vram_mb = calibrated_device_vram_mb(primary, 0, calibration);
    let scratch_req = compute_coord_scratch_mb(geom, 2048, oom_backoff_step);
    let extra_scratch =
        if coord_vram_mb > coord_non_exp_mb.saturating_add(coord_kv_mb).saturating_add(scratch_req) {
            scratch_req
        } else {
            EXTRA_UB2048_SCRATCH_MB.min(
                coord_vram_mb.saturating_sub(coord_non_exp_mb.saturating_add(coord_kv_mb)),
            )
        };
    let c0_avail = coord_vram_mb
        .saturating_sub(coord_non_exp_mb)
        .saturating_sub(coord_kv_mb)
        .saturating_sub(extra_scratch)
        .min(coord_routed_mb);

    // Compute exact VRAM used on each active remote peer (reserving compute + output.weight on trailing peer).
    let mut cursor = coord_layers;
    let mut active_peers: Vec<(&TopologyNode, u32)> = Vec::new();
    let mut peer_used_mb: Vec<u64> = Vec::new();
    let mut peer_slacks_and_weights: Vec<(u64, f64)> = Vec::new();
    let last_active_peer_idx = remote_counts.iter().rposition(|&c| c > 0);

    for (idx, (&peer, &count)) in rpc_peers.iter().zip(remote_counts.iter()).enumerate() {
        if count == 0 {
            continue;
        }
        let end = (cursor + count).min(total_layers);
        let mut used = layer_slice_vram_mb(geom, cursor, end, total_kv_mb);
        if idx == 0 && embd_to_rpc0 {
            used = used.saturating_add(embd_mb);
        }
        if Some(idx) == last_active_peer_idx {
            used = used.saturating_add(trailing_rpc_reserve_mb(geom, oom_backoff_step));
        }
        cursor = end;
        let peer_vram = calibrated_device_vram_mb(peer, 1 + idx, calibration);
        let slack = peer_vram.saturating_sub(used);
        let w_i = (count as f64) / (total_layers as f64);
        peer_slacks_and_weights.push((slack, w_i));
        active_peers.push((peer, count));
        peer_used_mb.push(used);
    }

    let (moe_cache_mib, per_device_cache_mib, effective_coord_cache_mib) = if !caps.supports_moe_cache
    {
        (0, None, 0)
    } else if active_peers.is_empty() {
        (c0_avail, None, c0_avail)
    } else {
        let w_0 = (coord_layers as f64) / (total_layers as f64);
        let min_peer_cap = peer_slacks_and_weights
            .iter()
            .map(|(s, w)| (*s as f64) / w.max(1e-6))
            .fold(f64::INFINITY, f64::min);

        match caps.moe_cache_split_behavior {
            MoeCacheSplitBehavior::PerDeviceList => {
                let mut list = vec![c0_avail];
                list.resize(1 + active_peers.len(), 0);
                (c0_avail, Some(list), c0_avail)
            }
            MoeCacheSplitBehavior::CpuMoeDevicesOnly => (c0_avail, None, c0_avail),
            MoeCacheSplitBehavior::ProportionalAllGpus => {
                let m_cli = ((c0_avail as f64 / w_0.max(1e-6)).min(min_peer_cap))
                    .floor()
                    .max(0.0) as u64;
                let eff = ((m_cli as f64 * w_0).floor() as u64).min(c0_avail);
                (m_cli, None, eff)
            }
            MoeCacheSplitBehavior::UnprobedConservative => {
                let m_cli = (c0_avail as f64).min(min_peer_cap).floor().max(0.0) as u64;
                let eff = m_cli.min(c0_avail);
                (m_cli, None, eff)
            }
        }
    };

    let all_cpu_moe = active_peers.is_empty();
    let use_cuda_mailbox =
        caps.supports_cuda_mailbox && caps.is_strata_accelerated && coord_layers > 0;

    // On NVMe-spilling MoE models (`spill > host RAM`), legacy llama.cpp computes CPU-share misses
    // directly over unpinned mmap'd weights via synchronous 4 KB page faults (~0.3 GB/s), whereas
    // GPU-fill misses stream via overlapped DirectIO (6–14 GB/s) and stay cached in VRAM. Force
    // cpu_share=0.0 on legacy NVMe-spilling tiers while keeping parallel Zen 5 AVX-512 + PCIe Gen 5
    // H2D active on RAM-resident MoE tiers AND on Oflo v8's explicit PinnedRam + IoRing tiers.
    let coord_ram_avail_mb = primary.usable_ram_mb().saturating_sub(
        if geom.has_external_lookup_tables() {
            ENGRAM_HOT_RAM_RESERVE_MB
        } else {
            0
        },
    );
    let nvme_spilling_cand =
        coord_routed_mb.saturating_sub(effective_coord_cache_mib) > coord_ram_avail_mb;
    let effective_cpu_share = if nvme_spilling_cand && !caps.is_oflo_v8 {
        0.0
    } else {
        cpu_share
    };

    let offload = StrataOffloadDirective::MoeTiered {
        all_cpu_moe,
        n_cpu_moe_layers: if all_cpu_moe {
            total_layers
        } else {
            coord_layers
        },
        moe_cache_mib,
        per_device_cache_mib,
        effective_coord_cache_mib,
        moe_cache_cpu_share: effective_cpu_share,
        use_cuda_mailbox,
    };

    let forecast = forecast_plan_for_caps(
        geom,
        primary,
        &active_peers,
        &offload,
        coord_layers,
        embd_to_rpc0 && !active_peers.is_empty(),
        caps,
        calibration,
    );

    MoeCandidate {
        remote_counts,
        remote_vram_used_mb: peer_used_mb,
        coord_layers,
        embd_to_rpc0: embd_to_rpc0 && !active_peers.is_empty(),
        offload,
        forecast,
    }
}

fn select_io_modes(
    geom: &StrataModelGeometry,
    fit_tier: StrataFitTier,
    coord_vram_mb: u64,
    coord_ram_mb: u64,
    remote_vram_mb: u64,
    nvme_spilling: bool,
    caps: &StrataBinaryCaps,
) -> (StrataLoadMode, StrataLazyMode) {
    let has_lookup = geom.has_external_lookup_tables();
    let lazy_on = if caps.supports_lazy_mode {
        StrataLazyMode::On
    } else {
        StrataLazyMode::Auto
    };
    let lazy_off = if caps.supports_lazy_mode {
        StrataLazyMode::Off
    } else {
        StrataLazyMode::Auto
    };

    match fit_tier {
        StrataFitTier::VramOnly | StrataFitTier::ClusterPooledVram => {
            if has_lookup {
                (StrataLoadMode::Mmap, lazy_on)
            } else {
                (StrataLoadMode::Auto, StrataLazyMode::Auto)
            }
        }
        StrataFitTier::VramRamHybrid => {
            let backbone_fits_vram_ram = geom.backbone_bytes()
                <= coord_vram_mb
                    .saturating_add(coord_ram_mb)
                    .saturating_mul(MIB_U64);
            if backbone_fits_vram_ram && !has_lookup {
                (StrataLoadMode::None, lazy_off)
            } else if has_lookup {
                (StrataLoadMode::Mmap, lazy_on)
            } else {
                (StrataLoadMode::Mmap, StrataLazyMode::Auto)
            }
        }
        StrataFitTier::VramRamNvmeStream => {
            if has_lookup {
                (StrataLoadMode::Mmap, lazy_on)
            } else if caps.supports_dio {
                (StrataLoadMode::Dio, lazy_off)
            } else {
                (StrataLoadMode::Mmap, lazy_off)
            }
        }
        StrataFitTier::ClusterHaldaStrata => {
            if nvme_spilling {
                if has_lookup {
                    (StrataLoadMode::Mmap, lazy_on)
                } else if caps.supports_dio {
                    (StrataLoadMode::Dio, lazy_off)
                } else {
                    (StrataLoadMode::Mmap, lazy_off)
                }
            } else {
                let backbone_fits_pool = geom.backbone_bytes()
                    <= coord_vram_mb
                        .saturating_add(remote_vram_mb)
                        .saturating_add(coord_ram_mb)
                        .saturating_mul(MIB_U64);
                if backbone_fits_pool && !has_lookup {
                    (StrataLoadMode::None, lazy_off)
                } else if has_lookup {
                    (StrataLoadMode::Mmap, lazy_on)
                } else {
                    (StrataLoadMode::Mmap, StrataLazyMode::Auto)
                }
            }
        }
    }
}

fn fnv1a_update(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    *hash ^= 0xff;
    *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
}

#[allow(clippy::too_many_arguments)]
fn compute_topology_fingerprint(
    geom: &StrataModelGeometry,
    fit_tier: StrataFitTier,
    primary_node_id: &str,
    device_order: &[String],
    rpc_endpoints: &[String],
    coord_layers: u32,
    remote_layers: u32,
    offload: &StrataOffloadDirective,
    load_mode: StrataLoadMode,
    lazy_mode: StrataLazyMode,
    slot_plan: &SlotConfig,
    overrides: &[TensorOverrideRule],
    is_strata_accelerated: bool,
    is_oflo_v8: bool,
) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    fnv1a_update(&mut h, geom.model_id.as_bytes());
    fnv1a_update(&mut h, geom.model_digest.as_bytes());
    fnv1a_update(&mut h, fit_tier.badge_label().as_bytes());
    fnv1a_update(&mut h, primary_node_id.as_bytes());
    for d in device_order {
        fnv1a_update(&mut h, d.as_bytes());
    }
    for ep in rpc_endpoints {
        fnv1a_update(&mut h, ep.as_bytes());
    }
    fnv1a_update(&mut h, &coord_layers.to_le_bytes());
    fnv1a_update(&mut h, &remote_layers.to_le_bytes());
    if let Ok(off_json) = serde_json::to_vec(offload) {
        fnv1a_update(&mut h, &off_json);
    }
    fnv1a_update(&mut h, load_mode.as_cli_value().as_bytes());
    fnv1a_update(&mut h, lazy_mode.as_cli_value().as_bytes());
    fnv1a_update(&mut h, &slot_plan.resolved_count.to_le_bytes());
    fnv1a_update(&mut h, &slot_plan.ctx_total_tokens.to_le_bytes());
    fnv1a_update(&mut h, slot_plan.effective_kv_cache_type().as_bytes());
    for ov in overrides {
        fnv1a_update(&mut h, ov.to_cli_value().as_bytes());
    }
    fnv1a_update(&mut h, &[u8::from(is_strata_accelerated)]);
    if is_oflo_v8 {
        fnv1a_update(&mut h, b"oflo-v8");
    }
    format!("{h:016x}")
}

/// Solves the complete authoritative [`StrataTopologyPlan`] for any GGUF geometry and `N >= 1`
/// hardware topology, enforcing Server-PC-First execution, transport guards, empirically verified
/// `b13642+` I/O modes, and non-OOM VRAM bounds on every device.
pub fn solve_topology_plan(
    geom: &StrataModelGeometry,
    topology: &ClusterTopology,
    policy: &StrataSolvePolicy,
    caps: &StrataBinaryCaps,
    calibration: Option<&StrataCalibrationEntry>,
) -> StrataTopologyPlan {
    let started = Instant::now();
    let mut advisories = Vec::new();

    let fallback_node = TopologyNode {
        node_id: "unknown-local".to_string(),
        host_name: "LOCALHOST".to_string(),
        is_online: true,
        ..TopologyNode::default()
    };
    let (primary_idx, primary): (usize, &TopologyNode) =
        match select_primary_coordinator_index(topology) {
            Some(idx) => (idx, &topology.nodes[idx]),
            None => {
                advisories.push("Topology contained zero nodes; using fallback envelope.".into());
                (0, &fallback_node)
            }
        };

    let is_server_primary = primary.role.is_server();
    if !is_server_primary && topology.nodes.iter().any(|n| n.role.is_server()) {
        advisories.push(format!(
            "Configured Server PC is offline; fell back cleanly to local Host '{}' solo Strata.",
            primary.host_name
        ));
    }

    let selected_drive = select_coordinator_drive(
        &primary.drives,
        geom.total_model_bytes,
        &topology.drive_policy,
    );
    if let Some(ref adv) = selected_drive.low_space_advisory {
        advisories.push(adv.clone());
    }

    let rpc_peers = if topology.nodes.is_empty() {
        Vec::new()
    } else {
        filter_rpc_peers(topology, primary_idx, policy, &mut advisories)
    };

    let total_layers = geom.total_layers.max(1);
    let oom_backoff_step = calibration.map(|c| c.oom_backoff_step).unwrap_or(0);
    let coord_vram_mb = calibrated_device_vram_mb(primary, 0, calibration);
    let coord_ram_mb = primary.usable_ram_mb();
    let total_rpc_vram_mb: u64 = rpc_peers
        .iter()
        .enumerate()
        .map(|(idx, p)| calibrated_device_vram_mb(p, 1 + idx, calibration))
        .sum();
    let backbone_mb = bytes_to_mib_ceil(geom.backbone_bytes());
    let native_ctx = (geom.native_context_length as i32).clamp(4096, 131_072);
    let probe_ctx = match (policy.context_mode, policy.manual_context_tokens) {
        (ContextWindowMode::Manual, Some(req)) => clamp_manual_context(req, native_ctx),
        _ => native_ctx.min(32_768),
    };
    let min_kv_mb = kv_budget_mb_for(
        geom,
        resolve_concrete_kv_fallback(None, Some(&policy.kv_cache_type)),
        probe_ctx.clamp(4096, 8192),
    );

    let mut active_remote: Vec<(&TopologyNode, u32, u64)> = Vec::new();
    let fit_tier: StrataFitTier;
    let pool_mode: InferencePoolMode;
    let offload: StrataOffloadDirective;
    let coord_layers: u32;
    let embd_offloaded_to_rpc0: bool;
    let load_mode: StrataLoadMode;
    let lazy_mode: StrataLazyMode;
    let mut slot_plan: SlotConfig;
    let vram_kv_budget_mb: u64;
    let n_gpu_layers: i32;
    let forecast: StrataForecast;

    if policy.strata_mode == StrataMode::Off {
        // Legacy VRAM/RPC mode: strictly no Strata MoE cache / -cmoe / -ncmoe / -ncffn flags.
        offload = StrataOffloadDirective::FullGpu;
        load_mode = StrataLoadMode::Auto;
        lazy_mode = StrataLazyMode::Auto;
        embd_offloaded_to_rpc0 = false;

        if coord_vram_mb > 0 && backbone_mb.saturating_add(min_kv_mb) <= coord_vram_mb {
            fit_tier = StrataFitTier::VramOnly;
            pool_mode = InferencePoolMode::Solo;
            coord_layers = total_layers;
            n_gpu_layers = 999;
            let kv_headroom = coord_vram_mb.saturating_sub(backbone_mb);
            let (sp, kv_mb) =
                compute_slot_plan(geom, kv_headroom, policy, fit_tier, primary, false);
            slot_plan = sp;
            vram_kv_budget_mb = kv_mb;
        } else if !rpc_peers.is_empty()
            && backbone_mb.saturating_add(min_kv_mb) <= coord_vram_mb.saturating_add(total_rpc_vram_mb)
        {
            fit_tier = StrataFitTier::ClusterPooledVram;
            pool_mode = InferencePoolMode::WiredRpc;
            n_gpu_layers = 999;
            let total_pool = coord_vram_mb.saturating_add(total_rpc_vram_mb).max(1);
            let kv_headroom = total_pool.saturating_sub(backbone_mb);
            let (sp, kv_mb) =
                compute_slot_plan(geom, kv_headroom, policy, fit_tier, primary, false);
            slot_plan = sp;
            vram_kv_budget_mb = kv_mb;

            let mut assigned_remote = 0u32;
            let mut end_cursor = total_layers;
            let mut rev_peers = Vec::new();
            for peer in rpc_peers.iter().rev() {
                let share_layers = (((peer.usable_vram_mb() as f64 / total_pool as f64)
                    * total_layers as f64)
                    .floor() as u32)
                    .min(end_cursor.saturating_sub(1));
                let (cnt, _) = max_trailing_layers_for_budget(
                    geom,
                    end_cursor,
                    peer.usable_vram_mb(),
                    vram_kv_budget_mb,
                    1,
                );
                let chosen = share_layers.min(cnt);
                if chosen > 0 {
                    let actual_used = layer_slice_vram_mb(
                        geom,
                        end_cursor - chosen,
                        end_cursor,
                        vram_kv_budget_mb,
                    );
                    end_cursor -= chosen;
                    assigned_remote += chosen;
                    rev_peers.push((*peer, chosen, actual_used));
                }
            }
            rev_peers.reverse();
            active_remote = rev_peers;
            coord_layers = total_layers.saturating_sub(assigned_remote).max(1);
        } else {
            fit_tier = StrataFitTier::VramOnly;
            pool_mode = InferencePoolMode::Solo;
            coord_layers = total_layers;
            n_gpu_layers = if coord_vram_mb > 0 && backbone_mb > 0 {
                let per_layer = (backbone_mb / total_layers as u64).max(1);
                (coord_vram_mb.saturating_sub(min_kv_mb) / per_layer).min(total_layers as u64) as i32
            } else {
                0
            };
            let (sp, kv_mb) = compute_slot_plan(geom, min_kv_mb, policy, fit_tier, primary, true);
            slot_plan = sp;
            vram_kv_budget_mb = kv_mb;
            advisories.push(
                "StrataMode::Off cannot fit model backbone in GPU VRAM; enable StrataMode::Auto for tiered VRAM/RAM/NVMe execution."
                    .to_string(),
            );
        }

        let peer_slice: Vec<(&TopologyNode, u32)> =
            active_remote.iter().map(|(p, l, _)| (*p, *l)).collect();
        forecast = forecast_plan_for_caps(
            geom,
            primary,
            &peer_slice,
            &offload,
            coord_layers,
            false,
            caps,
            calibration,
        );
    } else if coord_vram_mb > 0 && backbone_mb.saturating_add(min_kv_mb) <= coord_vram_mb {
        // Tier 1: Entire backbone + KV fits comfortably on Coordinator GPU VRAM.
        fit_tier = StrataFitTier::VramOnly;
        pool_mode = InferencePoolMode::Solo;
        offload = StrataOffloadDirective::FullGpu;
        coord_layers = total_layers;
        embd_offloaded_to_rpc0 = false;
        n_gpu_layers = 999;
        let kv_headroom = coord_vram_mb.saturating_sub(backbone_mb);
        let (sp, kv_mb) = compute_slot_plan(geom, kv_headroom, policy, fit_tier, primary, false);
        slot_plan = sp;
        vram_kv_budget_mb = kv_mb;
        let (lm, lzm) = select_io_modes(geom, fit_tier, coord_vram_mb, coord_ram_mb, 0, false, caps);
        load_mode = lm;
        lazy_mode = lzm;
        forecast = forecast_plan_for_caps(
            geom,
            primary,
            &[],
            &offload,
            coord_layers,
            false,
            caps,
            calibration,
        );
    } else if !rpc_peers.is_empty()
        && backbone_mb.saturating_add(min_kv_mb) <= coord_vram_mb.saturating_add(total_rpc_vram_mb)
    {
        // Tier 2: Entire backbone + KV fits 100% in pooled wired GPU VRAM (`ClusterPooledVram`).
        fit_tier = StrataFitTier::ClusterPooledVram;
        pool_mode = InferencePoolMode::WiredRpc;
        offload = StrataOffloadDirective::FullGpu;
        embd_offloaded_to_rpc0 = false;
        n_gpu_layers = 999;
        let total_pool = coord_vram_mb.saturating_add(total_rpc_vram_mb);
        let kv_headroom = total_pool.saturating_sub(backbone_mb);
        let (sp, kv_mb) = compute_slot_plan(geom, kv_headroom, policy, fit_tier, primary, false);
        slot_plan = sp;
        vram_kv_budget_mb = kv_mb;

        let mut end_cursor = total_layers;
        let mut rev_peers = Vec::new();
        for peer in rpc_peers.iter().rev() {
            let (max_cnt, _) = max_trailing_layers_for_budget(
                geom,
                end_cursor,
                peer.usable_vram_mb(),
                vram_kv_budget_mb,
                1,
            );
            let target_cnt = (((peer.usable_vram_mb() as f64 / total_pool.max(1) as f64)
                * total_layers as f64)
                .ceil() as u32)
                .min(max_cnt);
            if target_cnt > 0 {
                let used = layer_slice_vram_mb(
                    geom,
                    end_cursor - target_cnt,
                    end_cursor,
                    vram_kv_budget_mb,
                );
                end_cursor -= target_cnt;
                rev_peers.push((*peer, target_cnt, used));
            }
        }
        rev_peers.reverse();
        active_remote = rev_peers;
        let remote_sum: u32 = active_remote.iter().map(|(_, l, _)| *l).sum();
        coord_layers = total_layers.saturating_sub(remote_sum).max(1);
        let (lm, lzm) = select_io_modes(
            geom,
            fit_tier,
            coord_vram_mb,
            coord_ram_mb,
            total_rpc_vram_mb,
            false,
            caps,
        );
        load_mode = lm;
        lazy_mode = lzm;
        let peer_slice: Vec<(&TopologyNode, u32)> =
            active_remote.iter().map(|(p, l, _)| (*p, *l)).collect();
        forecast = forecast_plan_for_caps(
            geom,
            primary,
            &peer_slice,
            &offload,
            coord_layers,
            false,
            caps,
            calibration,
        );
    } else if geom.is_dense_only() {
        // Tier 3: Oversized dense model fallback via `-ncffn` (and optional wired RPC tail layers).
        embd_offloaded_to_rpc0 = false;
        n_gpu_layers = 999;

        let prelim_kv_mb = kv_budget_mb_for(geom, "q8_0", probe_ctx);
        let mut end_cursor = total_layers;
        let mut rev_peers = Vec::new();
        for peer in rpc_peers.iter().rev() {
            let (cnt, used) = max_trailing_layers_for_budget(
                geom,
                end_cursor,
                peer.usable_vram_mb(),
                prelim_kv_mb,
                1,
            );
            if cnt > 0 {
                end_cursor -= cnt;
                rev_peers.push((*peer, cnt, used));
            }
        }
        rev_peers.reverse();
        active_remote = rev_peers;
        let remote_sum: u32 = active_remote.iter().map(|(_, l, _)| *l).sum();
        coord_layers = total_layers.saturating_sub(remote_sum).max(1);

        let (coord_attn_b, _, coord_ffn_b) = geom.layer_range_bytes(0, coord_layers);
        let coord_fixed_mb = bytes_to_mib_ceil(
            geom.embd_and_output_bytes.saturating_add(coord_attn_b),
        );
        let engram_ram_mb = if geom.has_external_lookup_tables() {
            ENGRAM_HOT_RAM_RESERVE_MB
        } else {
            0
        };
        let ram_for_ffn_mb = coord_ram_mb.saturating_sub(engram_ram_mb);
        let min_ffn_vram_mb = bytes_to_mib_ceil(coord_ffn_b).saturating_sub(ram_for_ffn_mb);
        let kv_headroom = coord_vram_mb
            .saturating_sub(coord_fixed_mb)
            .saturating_sub(min_ffn_vram_mb)
            .max(min_kv_mb);

        let prelim_tier = if remote_sum > 0 {
            StrataFitTier::ClusterHaldaStrata
        } else if backbone_mb <= coord_vram_mb.saturating_add(coord_ram_mb) {
            StrataFitTier::VramRamHybrid
        } else {
            StrataFitTier::VramRamNvmeStream
        };
        let (sp, kv_mb) =
            compute_slot_plan(geom, kv_headroom, policy, prelim_tier, primary, false);
        slot_plan = sp;
        vram_kv_budget_mb = kv_mb;

        let coord_kv_mb = (vram_kv_budget_mb
            .saturating_mul(coord_layers as u64)
            .saturating_add(total_layers as u64 - 1))
            / (total_layers as u64);
        let vram_for_ffn = coord_vram_mb
            .saturating_sub(coord_fixed_mb)
            .saturating_sub(coord_kv_mb);

        let mut n_cpu_ffn_layers = coord_layers;
        for cpu_ffn in 0..=coord_layers {
            let (_, _, offloaded_b) = geom.layer_range_bytes(0, cpu_ffn);
            let remaining_ffn_mb = bytes_to_mib_ceil(coord_ffn_b.saturating_sub(offloaded_b));
            if remaining_ffn_mb <= vram_for_ffn {
                n_cpu_ffn_layers = cpu_ffn;
                break;
            }
        }
        if !caps.supports_ncffn && n_cpu_ffn_layers > 0 {
            advisories.push(
                "Active llama-server binary did not advertise -ncffn; dense FFN offload requires b13642+."
                    .to_string(),
            );
        }

        let (_, _, offloaded_ffn_b) = geom.layer_range_bytes(0, n_cpu_ffn_layers);
        let nvme_spilling = bytes_to_mib_ceil(offloaded_ffn_b)
            > coord_ram_mb.saturating_sub(if geom.has_external_lookup_tables() {
                ENGRAM_HOT_RAM_RESERVE_MB
            } else {
                0
            });
        fit_tier = if remote_sum > 0 {
            StrataFitTier::ClusterHaldaStrata
        } else if nvme_spilling {
            StrataFitTier::VramRamNvmeStream
        } else {
            StrataFitTier::VramRamHybrid
        };
        pool_mode = if remote_sum > 0 {
            InferencePoolMode::WiredRpc
        } else {
            InferencePoolMode::Solo
        };
        offload = StrataOffloadDirective::DenseFfnTiered { n_cpu_ffn_layers };
        let active_remote_vram_mb: u64 = active_remote
            .iter()
            .map(|(p, _, _)| p.usable_vram_mb())
            .sum();
        let (lm, lzm) = select_io_modes(
            geom,
            fit_tier,
            coord_vram_mb,
            coord_ram_mb,
            active_remote_vram_mb,
            nvme_spilling,
            caps,
        );
        load_mode = lm;
        lazy_mode = lzm;
        let peer_slice: Vec<(&TopologyNode, u32)> =
            active_remote.iter().map(|(p, l, _)| (*p, *l)).collect();
        forecast = forecast_plan_for_caps(
            geom,
            primary,
            &peer_slice,
            &offload,
            coord_layers,
            false,
            caps,
            calibration,
        );
    } else {
        // Tier 4 & 5: Generalized MoE 3-Tier Strata (`VramRamHybrid` / `VramRamNvmeStream` / `ClusterHaldaStrata`).
        n_gpu_layers = 999;
        let raw_cpu_share = calibration
            .filter(|c| c.sample_count > 0 && c.next_cpu_share.is_finite())
            .map(|c| c.next_cpu_share.clamp(0.15, 0.85))
            .unwrap_or_else(|| {
                if caps.is_oflo_v8 {
                    v8_optimal_cpu_share(geom, primary)
                } else {
                    optimal_cpu_share(primary.ram_gemv_gbps, primary.pcie_eff_gbps)
                }
            });
        let base_cpu_share = if !caps.is_oflo_v8
            && primary.total_ram_mb <= 34_000
            && geom.total_model_bytes >= 100 * 1024 * MIB_U64
        {
            raw_cpu_share.min(0.35)
        } else {
            raw_cpu_share
        };

        let non_exp_mb = bytes_to_mib_ceil(geom.non_expert_bytes());
        let post_non_exp = coord_vram_mb.saturating_sub(non_exp_mb);
        let prelim_kv_headroom = ((post_non_exp * 25) / 100).clamp(min_kv_mb, 4096.max(min_kv_mb));
        let prelim_tier = if !rpc_peers.is_empty() {
            StrataFitTier::ClusterHaldaStrata
        } else if backbone_mb <= coord_vram_mb.saturating_add(coord_ram_mb) {
            StrataFitTier::VramRamHybrid
        } else {
            StrataFitTier::VramRamNvmeStream
        };
        let (sp, kv_mb) =
            compute_slot_plan(geom, prelim_kv_headroom, policy, prelim_tier, primary, false);
        slot_plan = sp;
        vram_kv_budget_mb = kv_mb;

        // Candidate 0: Coordinator Solo MoE Strata.
        let mut best = evaluate_moe_candidate(
            geom,
            primary,
            &rpc_peers,
            vec![0; rpc_peers.len()],
            false,
            vram_kv_budget_mb,
            base_cpu_share,
            caps,
            calibration,
        );

        // Evaluate wired RPC Halda+Strata candidates (100% VRAM-resident remote tail layers).
        if !rpc_peers.is_empty() {
            let embd_mb = bytes_to_mib_ceil(geom.embd_and_output_bytes);
            let rpc0_vram_mb = calibrated_device_vram_mb(rpc_peers[0], 1, calibration);
            // Always evaluate token_embd offload onto RPC0 when it fits, letting Roofline pick
            // whichever placement delivers strictly higher decode throughput.
            let consider_embd_relief =
                geom.embd_and_output_bytes > 0 && embd_mb < rpc0_vram_mb;

            let mut embd_modes = vec![false];
            if consider_embd_relief {
                embd_modes.push(true);
            }

            let needs_slack_search = caps.is_oflo_v8
                || matches!(
                    caps.moe_cache_split_behavior,
                    MoeCacheSplitBehavior::ProportionalAllGpus
                        | MoeCacheSplitBehavior::UnprobedConservative
                );

            for embd_to_rpc0 in embd_modes {
                let mut end_cursor = total_layers;
                let mut max_counts = vec![0u32; rpc_peers.len()];
                let trailing_res = trailing_rpc_reserve_mb(geom, oom_backoff_step);
                for idx in (0..rpc_peers.len()).rev() {
                    let embd_res = if idx == 0 && embd_to_rpc0 { embd_mb } else { 0 };
                    let trail_res = if idx + 1 == rpc_peers.len() { trailing_res } else { 0 };
                    let reserve = embd_res.saturating_add(trail_res);
                    let peer_vram = calibrated_device_vram_mb(rpc_peers[idx], 1 + idx, calibration);
                    let budget = peer_vram.saturating_sub(reserve);
                    let (cnt, _) = max_trailing_layers_for_budget(
                        geom,
                        end_cursor,
                        budget,
                        vram_kv_budget_mb,
                        1,
                    );
                    max_counts[idx] = cnt;
                    end_cursor = end_cursor.saturating_sub(cnt);
                }
                if max_counts.iter().all(|&c| c == 0) {
                    continue;
                }

                let max_trim = if needs_slack_search {
                    max_counts[0].min(2)
                } else {
                    0
                };
                for trim in 0..=max_trim {
                    let mut counts = max_counts.clone();
                    counts[0] = counts[0].saturating_sub(trim);
                    if counts.iter().all(|&c| c == 0) {
                        continue;
                    }
                    let cand = evaluate_moe_candidate(
                        geom,
                        primary,
                        &rpc_peers,
                        counts,
                        embd_to_rpc0,
                        vram_kv_budget_mb,
                        base_cpu_share,
                        caps,
                        calibration,
                    );
                    if cand.forecast.decode_tok_per_sec > best.forecast.decode_tok_per_sec + 1e-4 {
                        best = cand;
                    }
                }
            }
        }

        let mut used_idx = 0usize;
        for (&peer, &cnt) in rpc_peers.iter().zip(best.remote_counts.iter()) {
            if cnt > 0 {
                let used = best
                    .remote_vram_used_mb
                    .get(used_idx)
                    .copied()
                    .unwrap_or(0);
                used_idx += 1;
                active_remote.push((peer, cnt, used));
            }
        }
        coord_layers = best.coord_layers;
        embd_offloaded_to_rpc0 = best.embd_to_rpc0;
        offload = best.offload;
        forecast = best.forecast;

        let remote_sum: u32 = active_remote.iter().map(|(_, l, _)| *l).sum();
        let (_, coord_routed_b, _) = geom.layer_range_bytes(0, coord_layers);
        let eff_cache_mb = match &offload {
            StrataOffloadDirective::MoeTiered {
                effective_coord_cache_mib,
                ..
            } => *effective_coord_cache_mib,
            _ => 0,
        };
        let spill_beyond_vram_mb = bytes_to_mib_ceil(coord_routed_b).saturating_sub(eff_cache_mb);
        let ram_avail_for_experts_mb = coord_ram_mb.saturating_sub(if geom.has_external_lookup_tables() {
            ENGRAM_HOT_RAM_RESERVE_MB
        } else {
            0
        });
        let nvme_spilling = spill_beyond_vram_mb > ram_avail_for_experts_mb;

        fit_tier = if remote_sum > 0 {
            StrataFitTier::ClusterHaldaStrata
        } else if nvme_spilling {
            StrataFitTier::VramRamNvmeStream
        } else {
            StrataFitTier::VramRamHybrid
        };
        pool_mode = if remote_sum > 0 {
            InferencePoolMode::WiredRpc
        } else {
            InferencePoolMode::Solo
        };
        if slot_plan.fit_status != VramFitStatus::CpuOffloadRisk {
            slot_plan.fit_status = if primary.total_vram_mb() == 0 {
                VramFitStatus::UnknownHardware
            } else {
                fit_tier.to_vram_fit_status()
            };
        }

        let active_remote_vram_mb: u64 = active_remote
            .iter()
            .map(|(p, _, _)| p.usable_vram_mb())
            .sum();
        let (lm, lzm) = select_io_modes(
            geom,
            fit_tier,
            coord_vram_mb,
            coord_ram_mb,
            active_remote_vram_mb,
            nvme_spilling,
            caps,
        );
        load_mode = lm;
        lazy_mode = lzm;
    }

    let (decode_threads, batch_threads) = resolve_threads_for_tier(primary, fit_tier);
    let remote_layers: u32 = active_remote.iter().map(|(_, l, _)| *l).sum();
    let (batch_size, ubatch_size) = match fit_tier {
        StrataFitTier::VramRamNvmeStream | StrataFitTier::ClusterHaldaStrata => (2048u32, 2048u32),
        StrataFitTier::VramRamHybrid => {
            if caps.is_oflo_v8 {
                (2048u32, 512u32)
            } else {
                (4096u32, 2048u32)
            }
        }
        StrataFitTier::ClusterPooledVram => (4096u32, 2048u32),
        StrataFitTier::VramOnly => {
            if slot_plan.resolved_count <= 1 {
                (4096u32, 2048u32)
            } else {
                (4096u32, 1024u32)
            }
        }
    };

    // Never enable `--kv-offload-dir` on Windows (and keep opt-in disabled unless configured).
    let _kv_offload_supported = !policy.os_is_windows && caps.supports_kv_offload_dir;
    let kv_offload_dir = None;

    // Device order (`CUDA0` always first), RPC endpoints, split mode, and exact layer tensor split.
    let mut device_order = Vec::new();
    if primary.total_vram_mb() > 0 {
        device_order.push("CUDA0".to_string());
    }
    let mut rpc_endpoints = Vec::new();
    for (idx, (peer, _, _)) in active_remote.iter().enumerate() {
        if let Some(ep) = peer.rpc_endpoint() {
            rpc_endpoints.push(ep);
            device_order.push(format!("RPC{idx}"));
        }
    }

    let (split_mode, tensor_split) = if !rpc_endpoints.is_empty() {
        let mut weights = Vec::with_capacity(1 + active_remote.len());
        let denom = total_layers as f64;
        weights.push((coord_layers as f64) / denom);
        for (_, l, _) in &active_remote {
            weights.push((*l as f64) / denom);
        }
        (Some("layer".to_string()), weights)
    } else {
        (None, Vec::new())
    };

    // Canonical tensor override rules (`-ot`).
    let mut tensor_overrides = Vec::new();
    if geom.has_engram || geom.engram_bytes > 0 {
        tensor_overrides.push(TensorOverrideRule {
            pattern: ".*engram.*".to_string(),
            device: "CPU".to_string(),
            reason: "Keep O(1) Engram lookup tables off GPU VRAM".to_string(),
        });
    }
    if geom.has_ple || geom.ple_bytes > 0 {
        tensor_overrides.push(TensorOverrideRule {
            pattern: "per_layer_token_embd.*".to_string(),
            device: "CPU".to_string(),
            reason: "Keep per-layer token embeddings (PLE) off GPU VRAM".to_string(),
        });
    }
    if embd_offloaded_to_rpc0 && !rpc_endpoints.is_empty() {
        tensor_overrides.push(TensorOverrideRule {
            pattern: "token_embd\\.weight".to_string(),
            device: format!("RPC0[{}]", rpc_endpoints[0]),
            reason: "Offload heavy token embedding table to RPC0 to expand Coordinator MoE cache"
                .to_string(),
        });
    }

    let is_nvme_moe_tier = matches!(
        fit_tier,
        StrataFitTier::VramRamNvmeStream | StrataFitTier::ClusterHaldaStrata
    );
    let (spec_type, spec_draft_n_max) = if geom.has_mtp_tensors && caps.supports_spec_type("draft-mtp") {
        ("draft-mtp".to_string(), Some(3))
    } else if caps.supports_spec_type("ngram-mod") && caps.supports_spec_type("ngram-simple") {
        (
            "ngram-mod,ngram-simple".to_string(),
            if is_nvme_moe_tier { Some(8) } else { None },
        )
    } else if caps.supports_spec_type("ngram-map-k4v") {
        (
            "ngram-map-k4v".to_string(),
            if is_nvme_moe_tier { Some(8) } else { None },
        )
    } else if caps.supports_spec_type("ngram-simple") {
        (
            "ngram-simple".to_string(),
            if is_nvme_moe_tier { Some(8) } else { None },
        )
    } else {
        ("none".to_string(), None)
    };

    let cal_nvme_dio = calibration
        .and_then(|c| c.measured_nvme_dio_gbps.or(c.measured_nvme_qd16_gbps))
        .filter(|v| v.is_finite() && *v > 0.1);
    let effective_nvme_dio_gbps = if caps.is_oflo_v8 {
        v8_nvme_ioring_gbps(primary, cal_nvme_dio)
    } else {
        cal_nvme_dio.unwrap_or_else(|| primary.effective_nvme_dio_gbps())
    };
    let dio_queue_depth = if policy.strata_mode == StrataMode::Auto
        && caps.supports_async_dio_qd
        && is_nvme_moe_tier
    {
        let desired = if caps.is_oflo_v8 {
            if effective_nvme_dio_gbps >= 9.0 {
                64u32
            } else {
                32u32
            }
        } else if effective_nvme_dio_gbps >= 9.0 {
            32u32
        } else {
            16u32
        };
        Some(desired.min(caps.dio_max_qd.max(8)))
    } else {
        None
    };

    // Build pipeline stages.
    let coord_alloc_vram_mb = match &offload {
        StrataOffloadDirective::FullGpu => {
            layer_slice_vram_mb(geom, 0, coord_layers, vram_kv_budget_mb)
                .saturating_add(bytes_to_mib_ceil(geom.embd_and_output_bytes))
                .min(coord_vram_mb)
        }
        StrataOffloadDirective::MoeTiered {
            effective_coord_cache_mib,
            ..
        } => {
            let (attn, _, ffn) = geom.layer_range_bytes(0, coord_layers);
            let embd = if embd_offloaded_to_rpc0 {
                0
            } else {
                geom.embd_and_output_bytes
            };
            let coord_kv = (vram_kv_budget_mb
                .saturating_mul(coord_layers as u64)
                .saturating_add(total_layers as u64 - 1))
                / (total_layers as u64);
            bytes_to_mib_ceil(embd.saturating_add(attn).saturating_add(ffn))
                .saturating_add(coord_kv)
                .saturating_add(*effective_coord_cache_mib)
                .min(coord_vram_mb)
        }
        StrataOffloadDirective::DenseFfnTiered { n_cpu_ffn_layers } => {
            let (attn, _, ffn) = geom.layer_range_bytes(0, coord_layers);
            let (_, _, off_ffn) = geom.layer_range_bytes(0, *n_cpu_ffn_layers);
            let coord_kv = (vram_kv_budget_mb
                .saturating_mul(coord_layers as u64)
                .saturating_add(total_layers as u64 - 1))
                / (total_layers as u64);
            bytes_to_mib_ceil(
                geom.embd_and_output_bytes
                    .saturating_add(attn)
                    .saturating_add(ffn.saturating_sub(off_ffn)),
            )
            .saturating_add(coord_kv)
            .min(coord_vram_mb)
        }
    };

    let mut pipeline_stages = vec![PipelineInferenceStage {
        stage_index: 0,
        node_id: primary.node_id.clone(),
        device_label: if primary.total_vram_mb() > 0 {
            "CUDA0".to_string()
        } else {
            "CPU".to_string()
        },
        layer_start: 0,
        layer_end: coord_layers,
        allocated_vram_mb: coord_alloc_vram_mb,
        tensor_split_weight: tensor_split.first().copied().unwrap_or(1.0),
        is_rpc: false,
        rpc_endpoint: None,
    }];
    let mut stage_cursor = coord_layers;
    for (idx, (peer, cnt, used_mb)) in active_remote.iter().enumerate() {
        let l_start = stage_cursor;
        let l_end = (stage_cursor + *cnt).min(total_layers);
        stage_cursor = l_end;
        pipeline_stages.push(PipelineInferenceStage {
            stage_index: (idx + 1) as u32,
            node_id: peer.node_id.clone(),
            device_label: format!("RPC{idx}"),
            layer_start: l_start,
            layer_end: l_end,
            allocated_vram_mb: *used_mb,
            tensor_split_weight: tensor_split.get(idx + 1).copied().unwrap_or(0.0),
            is_rpc: true,
            rpc_endpoint: peer.rpc_endpoint(),
        });
    }

    let total_stages = pipeline_stages.len() as u32;
    let node_activities: Vec<NodeActivitySummary> = topology
        .nodes
        .iter()
        .map(|node| {
            let gpu_name = node
                .primary_gpu()
                .map(|g| g.name.clone())
                .unwrap_or_else(|| "CPU-only".to_string());
            let vram_total = node.total_vram_mb();
            if let Some(stage) = pipeline_stages.iter().find(|s| s.node_id == node.node_id) {
                let vram_pct = if vram_total > 0 {
                    ((stage.allocated_vram_mb as f64 / vram_total as f64) * 100.0).clamp(0.0, 100.0)
                } else {
                    0.0
                };
                let activity = if stage.stage_index == 0 {
                    format!(
                        "{} Coordinator (L{}..L{}, {})",
                        fit_tier.badge_label(),
                        stage.layer_start,
                        stage.layer_end,
                        if is_server_primary {
                            "Server-PC Primary"
                        } else {
                            "Local Solo"
                        }
                    )
                } else {
                    format!(
                        "{} Accelerator (L{}..L{}, 100% VRAM)",
                        stage.device_label, stage.layer_start, stage.layer_end
                    )
                };
                NodeActivitySummary {
                    node_id: node.node_id.clone(),
                    host_name: node.host_name.clone(),
                    gpu_name,
                    vram_total_mb: vram_total,
                    link_class: node.link_class,
                    precise_activity: activity,
                    expected_vram_load_pct: vram_pct,
                    expected_compute_load_pct: (stage.tensor_split_weight * 100.0).clamp(5.0, 100.0),
                    allocated_vram_mb: stage.allocated_vram_mb,
                    stage_index: Some(stage.stage_index),
                    total_stages: Some(total_stages),
                }
            } else {
                let activity = if !node.is_online {
                    "Offline".to_string()
                } else if !node.contribute_hardware && !node.role.is_server() {
                    "Client Only (Hardware Contribution Disabled)".to_string()
                } else if !node.link_class.is_wired() {
                    "Standby (Wi-Fi Guarded from RPC Backbone)".to_string()
                } else {
                    "Standby".to_string()
                };
                NodeActivitySummary {
                    node_id: node.node_id.clone(),
                    host_name: node.host_name.clone(),
                    gpu_name,
                    vram_total_mb: vram_total,
                    link_class: node.link_class,
                    precise_activity: activity,
                    expected_vram_load_pct: 0.0,
                    expected_compute_load_pct: 0.0,
                    allocated_vram_mb: 0,
                    stage_index: None,
                    total_stages: Some(total_stages),
                }
            }
        })
        .collect();

    let primary_host_for_url = if primary.is_local || primary.lan_ip.trim().is_empty() {
        "127.0.0.1"
    } else {
        primary.lan_ip.trim()
    };
    let router_payload = RouterBackendsPushPayload {
        cluster_epoch: topology.cluster_epoch,
        pool_mode,
        rpc_reconfiguring: false,
        primary: RouterBackendEntry {
            node_id: primary.node_id.clone(),
            base_url: format!("http://{primary_host_for_url}:{}", primary.engine_port),
            max_slots: slot_plan.resolved_count.max(1) as u32,
            weight: 1.0,
            auth_token: primary.auth_token.clone(),
            link_class: primary.link_class,
        },
        workers: Vec::new(),
    };

    let topology_fingerprint = compute_topology_fingerprint(
        geom,
        fit_tier,
        &primary.node_id,
        &device_order,
        &rpc_endpoints,
        coord_layers,
        remote_layers,
        &offload,
        load_mode,
        lazy_mode,
        &slot_plan,
        &tensor_overrides,
        caps.is_strata_accelerated,
        caps.is_oflo_v8,
    );

    let mut plan = StrataTopologyPlan {
        strata_mode: policy.strata_mode,
        fit_tier,
        pool_mode,
        primary_node_id: primary.node_id.clone(),
        primary_host_name: primary.host_name.clone(),
        is_server_primary,
        offload,
        n_gpu_layers,
        load_mode,
        lazy_mode,
        kv_offload_dir,
        batch_size,
        ubatch_size,
        decode_threads,
        batch_threads,
        spec_type,
        spec_draft_n_max,
        slot_plan,
        vram_kv_budget_mb,
        coord_layers,
        remote_layers,
        embd_offloaded_to_rpc0,
        device_order,
        rpc_endpoints,
        split_mode,
        tensor_split,
        tensor_overrides,
        pipeline_stages,
        node_activities,
        router_payload,
        selected_drive,
        backend_binary: caps.binary_path.clone(),
        is_strata_accelerated_binary: caps.is_strata_accelerated,
        dio_queue_depth,
        oom_backoff_step,
        effective_nvme_dio_gbps: Some(effective_nvme_dio_gbps),
        topology_fingerprint,
        forecast,
        advisories,
        solve_time_us: started.elapsed().as_micros() as u64,
    };
    plan.slot_plan.strata_summary = Some(plan.summary());
    plan
}

/// Rebalances an active topology cleanly after `dead_node_id` disconnects or times out.
/// Automatically degrades `ClusterHaldaStrata -> Solo VramRamNvmeStream` (or remaining wired peers)
/// without leaving stale RPC endpoints or stale device names behind.
pub fn rebalance_topology_after_node_drop(
    geom: &StrataModelGeometry,
    topology: &ClusterTopology,
    dead_node_id: &str,
    policy: &StrataSolvePolicy,
    caps: &StrataBinaryCaps,
    calibration: Option<&StrataCalibrationEntry>,
) -> StrataTopologyPlan {
    let next_topo = topology.without_node(dead_node_id);
    let mut plan = solve_topology_plan(geom, &next_topo, policy, caps, calibration);
    plan.advisories.push(format!(
        "Rebalanced topology after node '{dead_node_id}' dropped (cluster epoch {}).",
        next_topo.cluster_epoch
    ));
    plan
}

/// Unified single-PC slot calculation backed by the canonical Strata solver (replaces legacy `slots.rs`).
#[allow(clippy::too_many_arguments)]
pub fn calculate_slots(
    model_size_bytes: i64,
    gguf: Option<&GgufHeaderInfo>,
    gpu_total_vram_mb: i64,
    logical_cores: i32,
    system_ram_free_mb: i64,
    mode: SlotAllocationMode,
    manual_count: i32,
    kv_cache_type: &str,
) -> SlotConfig {
    calculate_slots_with_context(
        model_size_bytes,
        gguf,
        gpu_total_vram_mb,
        logical_cores,
        system_ram_free_mb,
        mode,
        manual_count,
        kv_cache_type,
        ContextWindowMode::Auto,
        None,
    )
}

/// Unified single-PC slot + context calculation backed by the canonical Strata solver.
#[allow(clippy::too_many_arguments)]
pub fn calculate_slots_with_context(
    model_size_bytes: i64,
    gguf: Option<&GgufHeaderInfo>,
    gpu_total_vram_mb: i64,
    logical_cores: i32,
    system_ram_free_mb: i64,
    mode: SlotAllocationMode,
    manual_count: i32,
    kv_cache_type: &str,
    context_mode: ContextWindowMode,
    manual_context_tokens: Option<i32>,
) -> SlotConfig {
    let bytes_u64 = model_size_bytes.max(0) as u64;
    let geom = if let Some(h) = gguf {
        from_gguf_header_and_bytes(
            "local-model",
            "",
            h,
            if bytes_u64 > 0 { Some(bytes_u64) } else { None },
        )
    } else {
        let gib = 1024 * 1024 * 1024u64;
        let tot = bytes_u64.max(gib);
        StrataModelGeometry {
            model_id: "local-model".to_string(),
            architecture: "llama".to_string(),
            quantization: "Q4_K_M".to_string(),
            total_params_b: (tot as f64 / gib as f64) * 1.6,
            active_params_b: (tot as f64 / gib as f64) * 1.6,
            total_layers: 32,
            dense_ffn_layer_count: 32,
            kv_layer_count: 32,
            native_context_length: 32_768,
            embedding_length: 4096,
            head_count: 32,
            head_count_kv: 8,
            head_dim_k: 128,
            head_dim_v: 128,
            total_model_bytes: tot,
            embd_and_output_bytes: tot / 10,
            dense_attn_shared_bytes: (tot * 2) / 10,
            dense_ffn_bytes: (tot * 7) / 10,
            ..Default::default()
        }
    };

    let vram_mb = gpu_total_vram_mb.max(0) as u64;
    let cores = if logical_cores > 0 {
        logical_cores as u32
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(16)
    };
    let free_ram = if system_ram_free_mb > 0 {
        system_ram_free_mb as u64
    } else {
        24_576
    };
    let total_ram = free_ram.saturating_add(6144).max(32_768);
    let node = TopologyNode {
        node_id: "local-solo".to_string(),
        host_name: "LOCAL".to_string(),
        lan_ip: "127.0.0.1".to_string(),
        role: ClusterMachineRole::Server,
        is_local: true,
        is_online: true,
        is_headless_server: false,
        contribute_hardware: true,
        link_class: WireLinkClass::EthernetDirect,
        gpus: if vram_mb > 0 {
            vec![GpuDeviceSpec {
                index: 0,
                name: "Local GPU".to_string(),
                vram_total_mb: vram_mb,
                vram_free_mb: vram_mb,
                mem_bw_gbps: 672.0,
                compute_tflops_fp16: 90.0,
                pcie_gen: 4,
                pcie_lanes: 16,
                bw_provenance: "estimated".to_string(),
            }]
        } else {
            Vec::new()
        },
        total_ram_mb: total_ram,
        free_ram_mb: free_ram,
        physical_cores: (cores / 2).max(4),
        logical_cores: cores,
        drives: vec![NvmeGen::Gen4.to_drive_profile("C:\\", 2 * 1024 * 1024 * 1024 * 1024)],
        ..Default::default()
    };
    let policy = StrataSolvePolicy {
        strata_mode: StrataMode::Auto,
        slot_mode: mode,
        manual_slots: manual_count.clamp(1, 8),
        kv_cache_type: kv_cache_type.to_string(),
        context_mode,
        manual_context_tokens,
        os_is_windows: cfg!(windows),
        ..StrataSolvePolicy::default()
    };
    let plan = solve_topology_plan(
        &geom,
        &ClusterTopology::solo(node),
        &policy,
        &StrataBinaryCaps::default(),
        None,
    );
    plan.slot_plan
}

/// Canonical Halda+Strata placement solver returning the [`PlacementPlan`] DTO directly
/// from `solve_topology_plan` (replaces deleted `cluster/halda.rs` & `cluster/roofline.rs`).
pub fn solve_placement(
    model: &MoEModelProfile,
    nodes: &[NodeHardwareProfile],
    config: &ClusterConfig,
    params: RooflineParams,
) -> PlacementPlan {
    let geom = StrataModelGeometry::from_moe_model_profile(model);
    let mut topo_nodes: Vec<TopologyNode> = Vec::with_capacity(nodes.len());
    let mut has_wifi_backbone_override = false;

    for (idx, n) in nodes.iter().enumerate() {
        let mut tn = TopologyNode::from_hardware_profile(n, idx == 0 || n.is_coordinator);
        let override_match = config.peer_overrides.iter().find(|ov| {
            (!ov.node_id.is_empty() && ov.node_id.eq_ignore_ascii_case(&n.node_id))
                || (!ov.lan_ip.is_empty() && ov.lan_ip == n.lan_ip)
        });
        if let Some(ov) = override_match {
            if ov
                .preferred_role
                .as_deref()
                .is_some_and(|r| r.eq_ignore_ascii_case("disabled") || r.eq_ignore_ascii_case("offline"))
            {
                tn.is_online = false;
            }
            if let Some(c) = ov.contribute_host_hardware {
                tn.contribute_hardware = c;
            }
            if ov.manual_wifi_override && n.link_class == LinkClass::Wifi {
                has_wifi_backbone_override = true;
            }
        }
        if config.allow_wifi_backbone_override && n.link_class == LinkClass::Wifi && !tn.is_local {
            has_wifi_backbone_override = true;
        }
        topo_nodes.push(tn);
    }

    let topo = ClusterTopology {
        cluster_epoch: 1,
        transport_mode: config.transport_mode,
        drive_policy: config.fastest_drive_policy.clone(),
        nodes: topo_nodes,
    };
    let policy = StrataSolvePolicy {
        strata_mode: StrataMode::Auto,
        allow_wifi_backbone_override: config.allow_wifi_backbone_override
            || has_wifi_backbone_override,
        os_is_windows: cfg!(windows),
        ..StrataSolvePolicy::default()
    };
    let plan = solve_topology_plan(&geom, &topo, &policy, &StrataBinaryCaps::default(), None);

    let assignments: Vec<NodePlacementAssignment> = nodes
        .iter()
        .map(|n| {
            let is_primary = n.node_id == plan.primary_node_id;
            let stage_opt = plan
                .pipeline_stages
                .iter()
                .find(|s| s.node_id == n.node_id);
            let rpc_ep = stage_opt.and_then(|s| s.rpc_endpoint.clone());
            let role = if is_primary {
                ClusterNodeRole::Coordinator {
                    stage_index: 0,
                    layer_start: 0,
                    layer_end: plan.coord_layers,
                    vram_budget_mb: n.total_vram_mb(),
                    ram_budget_mb: n.ram_free_mb,
                    model_drive_root: plan.selected_drive.selected_drive_root.clone(),
                }
            } else if let Some(st) = stage_opt {
                if rpc_ep.is_some() {
                    ClusterNodeRole::Backbone {
                        stage_index: st.stage_index as usize,
                        layer_start: st.layer_start,
                        layer_end: st.layer_end,
                        vram_budget_mb: n.total_vram_mb(),
                        ram_budget_mb: n.ram_free_mb,
                        rpc_port: 50052,
                        manual_wifi_override: has_wifi_backbone_override
                            && n.link_class == LinkClass::Wifi,
                    }
                } else {
                    ClusterNodeRole::Offline {
                        reason: "Standby".to_string(),
                    }
                }
            } else if !n.online
                || (!n.effective_node_mode().is_server() && !n.contribute_host_hardware)
            {
                ClusterNodeRole::Offline {
                    reason: if !n.online {
                        "Node offline".to_string()
                    } else {
                        "Host contribution disabled".to_string()
                    },
                }
            } else if n.link_class == LinkClass::Wifi {
                ClusterNodeRole::ElasticHelper {
                    capabilities: Vec::new(),
                    draft_port: DEFAULT_HELPER_DRAFT_PORT,
                    draft_model_tag: String::new(),
                }
            } else {
                ClusterNodeRole::Offline {
                    reason: "Idle".to_string(),
                }
            };
            NodePlacementAssignment {
                node_id: n.node_id.clone(),
                host_name: n.host_name.clone(),
                lan_ip: n.lan_ip.clone(),
                link_class: n.link_class,
                role,
                vram_assigned_bytes: if is_primary || rpc_ep.is_some() {
                    n.total_vram_mb().saturating_mul(MIB_U64)
                } else {
                    0
                },
                ram_assigned_bytes: if is_primary {
                    n.ram_free_mb.saturating_mul(MIB_U64)
                } else {
                    0
                },
                rpc_endpoint: rpc_ep,
            }
        })
        .collect();

    let k = params.manual_k.unwrap_or(3).min(8);
    let e_tok = expected_tokens_per_step(k, params.acceptance_alpha);
    let u_ratio = u_eff_ratio(&geom, k, params.locality_eta);
    let verify_ms = if plan.forecast.decode_tok_per_sec > 0.0 {
        1000.0 / plan.forecast.decode_tok_per_sec
    } else {
        40.0
    };
    let fanout = saguaro_fanout_budget(verify_ms, 3.0, k, params.draft_ms_per_tok, 1);
    let prespec_hit = estimate_prespec_hit_rate(fanout, params.acceptance_alpha, k);
    let engram_ms = if geom.has_engram {
        engram_exposed_latency_ms(&geom, k + 1, 12.6, verify_ms, params.has_engram_prefetch)
    } else {
        0.0
    };

    let roofline = RooflineEstimate {
        model_id: geom.model_id.clone(),
        optimal_k: k,
        acceptance_alpha: params.acceptance_alpha,
        expected_tokens_per_step: e_tok,
        u_eff_ratio: u_ratio,
        naive_weight_stream_tps: plan.forecast.decode_tok_per_sec_uniform_floor,
        sync_1tok_rpc_tps: plan.forecast.decode_tok_per_sec,
        sync_spec_tps: plan.forecast.decode_tok_per_sec_mtp,
        netcode_async_tps: plan.forecast.decode_tok_per_sec_mtp,
        verify_step_ms: if plan.forecast.decode_tok_per_sec > 0.0 {
            1000.0 / plan.forecast.decode_tok_per_sec
        } else {
            0.0
        },
        comm_ms_per_step: if plan.remote_layers > 0 { 0.75 } else { 0.0 },
        engram_exposed_ms: engram_ms,
        saguaro_fanout_budget: fanout,
        prespec_hit_rate_est: prespec_hit,
        vram_coverage_ratio: plan.forecast.expected_vram_hit_rate,
        ram_coverage_ratio: plan.forecast.expected_ram_hit_rate,
        ssd_spill_ratio: plan.forecast.expected_nvme_miss_rate,
        primary_bottleneck: plan.forecast.bottleneck_tier.clone(),
        warnings: plan.advisories.clone(),
        provenance: plan.forecast.provenance.clone(),
    };

    let cli_args = emit_llama_server_args(&plan, "127.0.0.1", 11436, "model.gguf", None);

    PlacementPlan {
        plan_id: uuid::Uuid::new_v4().to_string(),
        model_id: geom.model_id,
        assignments,
        rpc_endpoints: plan.rpc_endpoints,
        tensor_split: plan.tensor_split,
        tensor_overrides: plan.tensor_overrides,
        cli_args,
        drive_selection: plan.selected_drive,
        roofline,
        advisories: plan.advisories,
        has_wifi_backbone_override,
        solve_time_us: plan.solve_time_us,
    }
}

/// Rebalances an active [`PlacementPlan`] cleanly after `dead_node_id` drops.
pub fn rebalance_after_node_drop(
    model: &MoEModelProfile,
    nodes: &[NodeHardwareProfile],
    dead_node_id: &str,
    config: &ClusterConfig,
    params: RooflineParams,
) -> PlacementPlan {
    let filtered: Vec<NodeHardwareProfile> = nodes
        .iter()
        .filter(|n| n.node_id != dead_node_id)
        .cloned()
        .collect();
    let mut plan = solve_placement(model, &filtered, config, params);
    plan.advisories.push(format!(
        "Rebalanced placement after node '{dead_node_id}' dropped."
    ));
    plan
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::models::ClusterTransportMode;
    use crate::cluster::models::{ClusterMachineRole, GpuDeviceSpec};
    use crate::strata::args::{
        apply_plan_to_engine_config, emit_llama_server_args, emit_llama_server_env,
        emit_verifyd_args,
    };
    use crate::strata::envelope::{
        hardware_preset_cluster_server24_host16, hardware_preset_host_5080_solo,
        hardware_preset_server_blackwell_solo, NvmeGen,
    };
    use crate::strata::geometry::{preset_by_name, LayerTensorBytes};
    use std::path::PathBuf;

    fn win_policy() -> StrataSolvePolicy {
        StrataSolvePolicy {
            os_is_windows: true,
            ..StrataSolvePolicy::default()
        }
    }

    fn stock_caps() -> StrataBinaryCaps {
        StrataBinaryCaps::stock_b13642(PathBuf::from("llama-server.exe"))
    }

    fn strata_caps() -> StrataBinaryCaps {
        StrataBinaryCaps::strata_accelerated(PathBuf::from("strata/llama-server.exe"))
    }

    #[test]
    fn deepseek_v4_1_flash_quants_show_positive_cluster_speedup_and_non_oom_bounds() {
        let solo_topo = hardware_preset_server_blackwell_solo();
        let cluster_topo = hardware_preset_cluster_server24_host16();
        let policy = win_policy();
        let stock = stock_caps();
        let accel = strata_caps();

        for preset in [
            "deepseek-v4.1-flash-1214:ud-iq1_s",
            "deepseek-v4.1-flash-1214:ud-iq2_xxs",
            "deepseek-v4.1-flash-1214:q4_k_xl",
        ] {
            let geom = preset_by_name(preset).expect("preset must exist");
            let solo_plan = solve_topology_plan(&geom, &solo_topo, &policy, &stock, None);
            let cluster_stock = solve_topology_plan(&geom, &cluster_topo, &policy, &stock, None);
            let cluster_accel = solve_topology_plan(&geom, &cluster_topo, &policy, &accel, None);

            assert_eq!(solo_plan.fit_tier, StrataFitTier::VramRamNvmeStream);
            assert!(solo_plan.is_server_primary);
            assert_eq!(solo_plan.load_mode, StrataLoadMode::Mmap);
            assert_eq!(solo_plan.lazy_mode, StrataLazyMode::On);
            assert_eq!(solo_plan.ubatch_size, 2048);
            assert!(solo_plan.kv_offload_dir.is_none());
            assert_ne!(solo_plan.slot_plan.fit_status, VramFitStatus::CpuOffloadRisk);

            assert_eq!(cluster_stock.fit_tier, StrataFitTier::ClusterHaldaStrata);
            assert!(cluster_stock.remote_layers >= 1);
            assert!(
                cluster_stock.forecast.decode_tok_per_sec > solo_plan.forecast.decode_tok_per_sec,
                "{preset}: cluster stock ({:.2}) must beat server solo ({:.2})",
                cluster_stock.forecast.decode_tok_per_sec,
                solo_plan.forecast.decode_tok_per_sec
            );
            assert!(
                cluster_accel.forecast.decode_tok_per_sec
                    >= cluster_stock.forecast.decode_tok_per_sec,
                "{preset}: Strata accelerated ({:.2}) must meet or beat stock ({:.2})",
                cluster_accel.forecast.decode_tok_per_sec,
                cluster_stock.forecast.decode_tok_per_sec
            );

            // Non-OOM bounds verified on EVERY GPU stage.
            for stage in &cluster_accel.pipeline_stages {
                let node = cluster_topo
                    .nodes
                    .iter()
                    .find(|n| n.node_id == stage.node_id)
                    .unwrap();
                assert!(
                    stage.allocated_vram_mb <= node.usable_vram_mb(),
                    "{preset}: stage {} exceeded usable VRAM ({} > {})",
                    stage.device_label,
                    stage.allocated_vram_mb,
                    node.usable_vram_mb()
                );
            }

            // Verify CLI ordering (--rpc before --device) and Phase 1D flags.
            let stock_args = emit_llama_server_args(
                &cluster_stock,
                "127.0.0.1",
                11435,
                "model.gguf",
                None,
            );
            let rpc_pos = stock_args.iter().position(|a| a == "--rpc").unwrap();
            let dev_pos = stock_args.iter().position(|a| a == "--device").unwrap();
            assert!(rpc_pos < dev_pos, "--rpc must precede --device");
            assert!(stock_args.windows(2).any(|w| w == ["--fit", "off"]));
            assert!(stock_args.iter().any(|a| a == "-ncmoe"));
            assert!(!stock_args.iter().any(|a| a == "--strata-mailbox"));
            assert!(!stock_args.iter().any(|a| a == "--kv-offload-dir"));

            let accel_args = emit_llama_server_args(
                &cluster_accel,
                "127.0.0.1",
                11435,
                "model.gguf",
                None,
            );
            assert!(accel_args.iter().any(|a| a == "--strata-mailbox"));
            let cache_pos = accel_args
                .iter()
                .position(|a| a == "--moe-cache-mib")
                .unwrap();
            assert!(
                accel_args[cache_pos + 1].ends_with(",0"),
                "PerDeviceList must assign 0 MiB cache to RPC0"
            );

            if preset.ends_with("q4_k_xl") {
                assert!(
                    cluster_stock.embd_offloaded_to_rpc0,
                    "Q4_K_XL must trigger heavy-head token_embd.weight=RPC0[<ep>] relief"
                );
                assert!(stock_args.windows(2).any(|w| {
                    w[0] == "-ot"
                        && w[1].starts_with("token_embd\\.weight=RPC0[")
                        && w[1].ends_with(']')
                }));
            }
        }

        // Verify env and verifyd args + engine-config projection.
        let geom = preset_by_name("deepseek-v4.1-flash-1214:ud-iq1_s").unwrap();
        let plan = solve_topology_plan(&geom, &cluster_topo, &policy, &accel, None);
        let env = emit_llama_server_env(&plan);
        assert!(env.contains(&("GGML_CUDA_ENABLE_UNIFIED_MEMORY", "0")));
        let v_args = emit_verifyd_args(&plan, "model.gguf", std::path::Path::new("C:\\engine"), 50099);
        assert!(
            v_args.iter().position(|a| a == "--rpc").unwrap()
                < v_args.iter().position(|a| a == "--device").unwrap()
        );
        let mut cfg = serde_json::json!({});
        apply_plan_to_engine_config(&plan, "model.gguf", &mut cfg);
        assert!(cfg.get("resolvedLlamaServerArgs").unwrap().is_array());
        assert!(cfg.get("strataSummary").unwrap().is_object());
        assert_eq!(cfg.get("ubatchSize").and_then(|v| v.as_u64()), Some(2048));
    }

    #[test]
    fn server_pc_first_invariant_holds_even_when_host_appears_first_and_falls_back_when_offline() {
        let mut topo = hardware_preset_cluster_server24_host16();
        topo.nodes.reverse(); // Host PC is now at index 0, Server PC at index 1!
        assert_eq!(topo.nodes[0].role, ClusterMachineRole::Host);
        assert_eq!(topo.nodes[1].role, ClusterMachineRole::Server);

        assert_eq!(select_primary_coordinator_index(&topo), Some(1));
        let geom = preset_by_name("deepseek-v4.1-flash-1214:ud-iq1_s").unwrap();
        let plan = solve_topology_plan(&geom, &topo, &win_policy(), &stock_caps(), None);
        assert!(plan.is_server_primary);
        assert_eq!(plan.primary_node_id, "primary-gpu-node");

        // Take Server PC offline -> clean fallback to peer solo Strata.
        let fallback_plan = rebalance_topology_after_node_drop(
            &geom,
            &topo,
            "primary-gpu-node",
            &win_policy(),
            &stock_caps(),
            None,
        );
        assert!(!fallback_plan.is_server_primary);
        assert_eq!(fallback_plan.primary_node_id, "peer-gpu-node");
        assert_eq!(fallback_plan.fit_tier, StrataFitTier::VramRamNvmeStream);
        assert!(fallback_plan.rpc_endpoints.is_empty());
    }

    #[test]
    fn all_five_transport_modes_enforce_strict_per_mode_connectivity() {
        let geom = preset_by_name("deepseek-v4.1-flash-1214:ud-iq1_s").unwrap();
        let base_cluster = hardware_preset_cluster_server24_host16();

        // 1. Auto with wired peer -> WiredRpc
        let mut t_auto = base_cluster.clone();
        t_auto.transport_mode = ClusterTransportMode::Auto;
        let p_auto = solve_topology_plan(&geom, &t_auto, &win_policy(), &stock_caps(), None);
        assert_eq!(p_auto.rpc_endpoints.len(), 1);

        // 2. EthernetDirect allows BOTH direct-cable and switched physical wired Ethernet, blocks Wi-Fi
        let mut t_direct = base_cluster.clone();
        t_direct.transport_mode = ClusterTransportMode::EthernetDirect;
        let p_direct_ok = solve_topology_plan(&geom, &t_direct, &win_policy(), &stock_caps(), None);
        assert_eq!(p_direct_ok.rpc_endpoints.len(), 1);
        t_direct.nodes[1].link_class = WireLinkClass::EthernetSwitch;
        let p_direct_switch =
            solve_topology_plan(&geom, &t_direct, &win_policy(), &stock_caps(), None);
        assert_eq!(p_direct_switch.rpc_endpoints.len(), 1);
        t_direct.nodes[1].link_class = WireLinkClass::LanWifi;
        let p_direct_wifi_blocked =
            solve_topology_plan(&geom, &t_direct, &win_policy(), &stock_caps(), None);
        assert!(p_direct_wifi_blocked.rpc_endpoints.is_empty());

        // 3. EthernetSwitch allows wired peers (direct + switch), blocks Wi-Fi
        let mut t_sw = base_cluster.clone();
        t_sw.transport_mode = ClusterTransportMode::EthernetSwitch;
        t_sw.nodes[1].link_class = WireLinkClass::EthernetSwitch;
        let p_sw = solve_topology_plan(&geom, &t_sw, &win_policy(), &stock_caps(), None);
        assert_eq!(p_sw.rpc_endpoints.len(), 1);

        // 4. MixedLan includes BOTH wired (ranked first) and Wi-Fi peers simultaneously
        let mut t_mixed = base_cluster.clone();
        t_mixed.transport_mode = ClusterTransportMode::MixedLan;
        let mut wifi_node = hardware_preset_host_5080_solo().nodes.pop().unwrap();
        wifi_node.node_id = "wifi-laptop".to_string();
        wifi_node.lan_ip = "192.168.50.20".to_string();
        wifi_node.link_class = WireLinkClass::LanWifi;
        wifi_node.rtt_ms = 4.5;
        t_mixed.nodes.push(wifi_node);
        let p_mixed = solve_topology_plan(&geom, &t_mixed, &win_policy(), &stock_caps(), None);
        assert_eq!(p_mixed.rpc_endpoints.len(), 2);
        assert!(p_mixed.advisories.iter().any(|a| a.contains("Wi-Fi")));

        // 5. WifiLan strictly allows Wi-Fi RPC peers and blocks wired Ethernet peers
        let mut t_wifi = base_cluster.clone();
        t_wifi.transport_mode = ClusterTransportMode::WifiLan;
        let p_wifi_blocks_wired =
            solve_topology_plan(&geom, &t_wifi, &win_policy(), &stock_caps(), None);
        assert!(p_wifi_blocks_wired.rpc_endpoints.is_empty());

        t_wifi.nodes[1].link_class = WireLinkClass::LanWifi;
        t_wifi.nodes[1].rtt_ms = 2.0;
        let p_wifi_allows_wifi =
            solve_topology_plan(&geom, &t_wifi, &win_policy(), &stock_caps(), None);
        assert_eq!(p_wifi_allows_wifi.rpc_endpoints.len(), 1);
        assert!(p_wifi_allows_wifi
            .advisories
            .iter()
            .any(|a| a.contains("Wi-Fi")));
    }

    #[test]
    fn peer_drop_rebalance_degrades_cluster_halda_strata_to_solo_nvme_stream() {
        let geom = preset_by_name("deepseek-v4.1-flash-1214:ud-iq1_s").unwrap();
        let cluster = hardware_preset_cluster_server24_host16();
        let before = solve_topology_plan(&geom, &cluster, &win_policy(), &stock_caps(), None);
        assert_eq!(before.fit_tier, StrataFitTier::ClusterHaldaStrata);
        assert_eq!(before.rpc_endpoints.len(), 1);

        let after = rebalance_topology_after_node_drop(
            &geom,
            &cluster,
            "peer-gpu-node",
            &win_policy(),
            &stock_caps(),
            None,
        );
        assert_eq!(after.fit_tier, StrataFitTier::VramRamNvmeStream);
        assert_eq!(after.pool_mode, InferencePoolMode::Solo);
        assert!(after.rpc_endpoints.is_empty());
        assert_eq!(after.remote_layers, 0);
        assert_eq!(after.router_payload.cluster_epoch, 2);
        assert!(after.advisories.iter().any(|a| a.contains("Rebalanced")));
    }

    #[test]
    fn dense_ncffn_fallback_and_unseen_future_moe_architecture_require_zero_allowlist() {
        let gib = 1024 * 1024 * 1024u64;
        // 40-layer 42 GiB dense model on 24 GB Server PC solo -> DenseFfnTiered (-ncffn) + VramRamHybrid
        let dense_layers: Vec<LayerTensorBytes> = (0..40)
            .map(|i| LayerTensorBytes {
                layer_index: i,
                attention_and_shared_bytes: 200 * MIB_U64,
                routed_expert_bytes: 0,
                dense_ffn_bytes: 824 * MIB_U64,
                is_linear_or_ssm: false,
            })
            .collect();
        let dense_geom = StrataModelGeometry {
            model_id: "unseen-dense-70b:q4".to_string(),
            architecture: "future_dense_z".to_string(),
            quantization: "Q4_K_M".to_string(),
            total_params_b: 70.0,
            active_params_b: 70.0,
            total_layers: 40,
            dense_ffn_layer_count: 40,
            kv_layer_count: 40,
            native_context_length: 32_768,
            embedding_length: 8192,
            head_count: 64,
            head_count_kv: 8,
            head_dim_k: 128,
            head_dim_v: 128,
            total_model_bytes: 42 * gib,
            embd_and_output_bytes: 2 * gib,
            dense_attn_shared_bytes: 40 * 200 * MIB_U64,
            dense_ffn_bytes: 40 * 824 * MIB_U64,
            per_layer: dense_layers,
            ..Default::default()
        };
        let solo = hardware_preset_server_blackwell_solo();
        let dense_plan = solve_topology_plan(&dense_geom, &solo, &win_policy(), &stock_caps(), None);
        assert_eq!(dense_plan.fit_tier, StrataFitTier::VramRamHybrid);
        assert_eq!(dense_plan.load_mode, StrataLoadMode::None);
        match dense_plan.offload {
            StrataOffloadDirective::DenseFfnTiered { n_cpu_ffn_layers } => {
                assert!(n_cpu_ffn_layers > 0 && n_cpu_ffn_layers <= 40);
            }
            other => panic!("expected DenseFfnTiered, got {other:?}"),
        }
        let dense_args =
            emit_llama_server_args(&dense_plan, "127.0.0.1", 11435, "dense.gguf", None);
        assert!(dense_args.iter().any(|a| a == "-ncffn"));

        // Unseen "future_moe_x" (no Engram/PLE) spilling to NVMe -> DIO + LazyMode::Off
        let future_moe = StrataModelGeometry {
            model_id: "future-moe-x-200b:iq2".to_string(),
            architecture: "future_moe_x".to_string(),
            quantization: "IQ2_XXS".to_string(),
            total_params_b: 200.0,
            active_params_b: 12.0,
            total_layers: 32,
            moe_layer_count: 32,
            kv_layer_count: 32,
            native_context_length: 65_536,
            embedding_length: 4096,
            head_count: 32,
            head_count_kv: 8,
            head_dim_k: 128,
            head_dim_v: 128,
            expert_count: 128,
            expert_used_count: 4,
            expert_shared_count: 1,
            has_engram: false,
            has_ple: false,
            total_model_bytes: 84 * gib,
            embd_and_output_bytes: 2 * gib,
            dense_attn_shared_bytes: 2 * gib,
            routed_expert_bytes: 80 * gib,
            ..Default::default()
        };
        let moe_plan = solve_topology_plan(&future_moe, &solo, &win_policy(), &stock_caps(), None);
        assert_eq!(moe_plan.fit_tier, StrataFitTier::VramRamNvmeStream);
        assert_eq!(moe_plan.load_mode, StrataLoadMode::Dio);
        assert_eq!(moe_plan.lazy_mode, StrataLazyMode::Off);
        assert!(matches!(
            moe_plan.offload,
            StrataOffloadDirective::MoeTiered {
                all_cpu_moe: true,
                ..
            }
        ));
    }

    #[test]
    fn strata_off_suppresses_strata_flags_and_proportional_split_guards_rpc_slack() {
        let geom = preset_by_name("deepseek-v4.1-flash-1214:ud-iq1_s").unwrap();
        let cluster = hardware_preset_cluster_server24_host16().with_nvme_override(NvmeGen::Gen5);

        // StrataMode::Off emits zero Strata flags and uses --load-mode auto.
        let mut off_policy = win_policy();
        off_policy.strata_mode = StrataMode::Off;
        let off_plan = solve_topology_plan(&geom, &cluster, &off_policy, &stock_caps(), None);
        assert_eq!(off_plan.load_mode, StrataLoadMode::Auto);
        assert_eq!(off_plan.offload, StrataOffloadDirective::FullGpu);
        let off_args = emit_llama_server_args(&off_plan, "127.0.0.1", 11435, "m.gguf", None);
        assert!(!off_args.iter().any(|a| a == "-cmoe" || a == "-ncmoe" || a == "-ncffn"));
        assert!(!off_args.iter().any(|a| a.starts_with("--moe-cache")));

        // ProportionalAllGpus & UnprobedConservative enforce non-OOM cache cap on RPC0.
        for behavior in [
            MoeCacheSplitBehavior::ProportionalAllGpus,
            MoeCacheSplitBehavior::UnprobedConservative,
        ] {
            let mut guarded_caps = stock_caps();
            guarded_caps.moe_cache_split_behavior = behavior;
            let guarded_plan =
                solve_topology_plan(&geom, &cluster, &win_policy(), &guarded_caps, None);
            assert_eq!(guarded_plan.fit_tier, StrataFitTier::ClusterHaldaStrata);
            let rpc_stage = guarded_plan
                .pipeline_stages
                .iter()
                .find(|s| s.is_rpc)
                .unwrap();
            let peer_usable = cluster.nodes[1].usable_vram_mb();
            let peer_slack = peer_usable.saturating_sub(rpc_stage.allocated_vram_mb);
            if let StrataOffloadDirective::MoeTiered { moe_cache_mib, .. } = guarded_plan.offload {
                let peer_share = (moe_cache_mib as f64 * rpc_stage.tensor_split_weight).floor() as u64;
                assert!(
                    peer_share <= peer_slack,
                    "{behavior:?}: RPC0 cache share ({peer_share} MiB) exceeded slack ({peer_slack} MiB)"
                );
            } else {
                panic!("expected MoeTiered");
            }
        }

        // Verify lazy_mode == On ALWAYS implies load_mode == Mmap even with PLE-only model.
        let mut ple_only = geom;
        ple_only.has_engram = false;
        ple_only.engram_bytes = 0;
        ple_only.has_ple = true;
        ple_only.ple_bytes = 1024 * 1024 * 1024;
        let ple_plan = solve_topology_plan(&ple_only, &cluster, &win_policy(), &stock_caps(), None);
        assert_eq!(ple_plan.lazy_mode, StrataLazyMode::On);
        assert_eq!(ple_plan.load_mode, StrataLoadMode::Mmap);
        assert!(ple_plan
            .tensor_overrides
            .iter()
            .any(|r| r.pattern == "per_layer_token_embd.*" && r.device == "CPU"));

        // Verify tiny 4 GiB model on 24 GB GPU fits purely in VRAM (VramOnly) without false CpuOffloadRisk.
        let tiny_geom = StrataModelGeometry {
            model_id: "tiny-7b:q4".to_string(),
            architecture: "llama".to_string(),
            total_layers: 32,
            kv_layer_count: 32,
            native_context_length: 32_768,
            head_count: 32,
            head_count_kv: 8,
            head_dim_k: 128,
            head_dim_v: 128,
            total_model_bytes: 4 * 1024 * 1024 * 1024,
            dense_attn_shared_bytes: 2 * 1024 * 1024 * 1024,
            dense_ffn_bytes: 2 * 1024 * 1024 * 1024,
            ..Default::default()
        };
        let mut small_topo = hardware_preset_server_blackwell_solo();
        small_topo.nodes[0].gpus = vec![GpuDeviceSpec {
            index: 0,
            name: "RTX PRO 4000 Blackwell".to_string(),
            vram_total_mb: 24_576,
            vram_free_mb: 23_800,
            mem_bw_gbps: 672.0,
            ..Default::default()
        }];
        let tiny_plan =
            solve_topology_plan(&tiny_geom, &small_topo, &win_policy(), &stock_caps(), None);
        assert_eq!(tiny_plan.fit_tier, StrataFitTier::VramOnly);
        assert_eq!(tiny_plan.slot_plan.fit_status, VramFitStatus::FitsVram);
    }

    #[test]
    fn nvme_moe_unlocks_lossless_spec_and_gen5_dio_qd32_and_oom_backoff_reduces_vram() {
        let geom = preset_by_name("deepseek-v4.1-flash-1214:ud-iq1_s").unwrap();
        let gen4_cluster =
            hardware_preset_cluster_server24_host16().with_nvme_override(NvmeGen::Gen4);
        let gen5_cluster =
            hardware_preset_cluster_server24_host16().with_nvme_override(NvmeGen::Gen5);

        let plan_gen4 =
            solve_topology_plan(&geom, &gen4_cluster, &win_policy(), &strata_caps(), None);
        let plan_gen5 =
            solve_topology_plan(&geom, &gen5_cluster, &win_policy(), &strata_caps(), None);

        // Lossless speculative decoding must be active even on NVMe-spilling MoE tiers.
        assert_ne!(plan_gen4.spec_type, "none");
        assert_eq!(plan_gen4.dio_queue_depth, Some(16));
        assert_eq!(plan_gen5.dio_queue_depth, Some(32));
        assert!(
            plan_gen5.forecast.decode_tok_per_sec > plan_gen4.forecast.decode_tok_per_sec,
            "Gen5 NVMe ({:.2}) must forecast strictly faster than Gen4 ({:.2})",
            plan_gen5.forecast.decode_tok_per_sec,
            plan_gen4.forecast.decode_tok_per_sec
        );

        let gen5_args = emit_llama_server_args(&plan_gen5, "127.0.0.1", 11436, "m.gguf", None);
        assert!(gen5_args.windows(2).any(|w| w == ["--strata-dio-qd", "32"]));
        assert!(gen5_args.iter().any(|a| a == "--spec-type"));
        let gen5_env = emit_llama_server_env(&plan_gen5);
        assert!(gen5_env.contains(&("LLAMA_STRATA_DIO_QD", "32")));

        // OOM backoff step 3 must strictly reduce Coordinator MoE cache vs tight step 0.
        let mut backed_off = crate::strata::StrataCalibrationEntry {
            key: "k".to_string(),
            sample_count: 1,
            ewma_decode_tps: 0.0,
            ewma_prompt_tps: 0.0,
            ewma_vram_hit_rate: None,
            calibrated_zipf_s: None,
            last_cpu_share: 0.35,
            best_cpu_share: 0.35,
            best_decode_tps: 0.0,
            next_cpu_share: 0.35,
            hill_climb_direction: 1,
            last_updated_unix_sec: 1,
            safe_vram_reserve_mb_per_dev: Vec::new(),
            oom_backoff_step: 3,
            measured_nvme_dio_gbps: None,
            measured_nvme_qd16_gbps: None,
            measured_spec_accept_rate: None,
        };
        let plan_safe = solve_topology_plan(
            &geom,
            &gen4_cluster,
            &win_policy(),
            &strata_caps(),
            Some(&backed_off),
        );
        let cache_tight = match plan_gen4.offload {
            StrataOffloadDirective::MoeTiered {
                effective_coord_cache_mib,
                ..
            } => effective_coord_cache_mib,
            _ => 0,
        };
        let cache_safe = match plan_safe.offload {
            StrataOffloadDirective::MoeTiered {
                effective_coord_cache_mib,
                ..
            } => effective_coord_cache_mib,
            _ => 0,
        };
        assert!(
            cache_tight > cache_safe,
            "tight step 0 cache ({cache_tight} MiB) must exceed OOM-backoff step 3 ({cache_safe} MiB)"
        );

        // Empirical per-device reserve floor must be respected as well.
        backed_off.oom_backoff_step = 1;
        backed_off.safe_vram_reserve_mb_per_dev = vec![4096, 3072];
        let plan_emp = solve_topology_plan(
            &geom,
            &gen4_cluster,
            &win_policy(),
            &strata_caps(),
            Some(&backed_off),
        );
        assert_eq!(plan_emp.oom_backoff_step, 1);
        assert!(plan_emp.pipeline_stages[0].allocated_vram_mb <= 24_576 - 4096);
    }

    fn qwen4_35b_a3b_test_geometry() -> StrataModelGeometry {
        StrataModelGeometry {
            model_id: "qwen4-35b-a3b:iq4xs".to_string(),
            architecture: "qwen4exp".to_string(),
            quantization: "IQ4_XS".to_string(),
            total_params_b: 35.0,
            active_params_b: 3.3,
            total_layers: 40,
            moe_layer_count: 40,
            kv_layer_count: 10,
            native_context_length: 1_048_576,
            embedding_length: 2048,
            head_count: 16,
            head_count_kv: 2,
            head_dim_k: 256,
            head_dim_v: 256,
            expert_count: 256,
            expert_used_count: 8,
            expert_shared_count: 1,
            has_recurrent_ssm: true,
            has_sparse_attn: true,
            has_mtp_tensors: true,
            has_engram: false,
            has_ple: true,
            has_chat_template: true,
            total_model_bytes: 32_034_705_728,
            embd_and_output_bytes: 767_000_000,
            dense_attn_shared_bytes: 1_970_000_000,
            dense_ffn_bytes: 0,
            routed_expert_bytes: 18_203_000_000,
            engram_bytes: 0,
            ple_bytes: 11_520_258_240,
            engram_lookup_bytes_per_token: 65_536,
            ..Default::default()
        }
    }

    #[test]
    fn oflo_v8_solve_topology_plan_qwen4_rtx5080_matches_wave4_within_12pct_mae() {
        use crate::strata::roofline::estimate_oflo_v8_warm_ttft_ms;

        const MEASURED_TG128_TPS: f64 = 73.2;
        const MEASURED_PP2048_TPS: f64 = 2_074.0;
        const MEASURED_WARM_PP2048_MS: f64 = 31.5;

        let geom = qwen4_35b_a3b_test_geometry();
        let topo = hardware_preset_host_5080_solo().with_nvme_override(NvmeGen::Gen4);
        let v8_caps = StrataBinaryCaps::oflo_engine_native(PathBuf::from("oflo-engine.exe"));
        let v7_caps = strata_caps();

        let plan = solve_topology_plan(&geom, &topo, &win_policy(), &v8_caps, None);
        let v7_plan = solve_topology_plan(&geom, &topo, &win_policy(), &v7_caps, None);

        assert_eq!(plan.fit_tier, StrataFitTier::VramRamHybrid);
        assert_eq!(plan.forecast.provenance, "modeled-oflo-v8");
        assert_eq!(plan.ubatch_size, 512);
        assert!((plan.effective_nvme_dio_gbps.unwrap_or(0.0) - 7.35).abs() < 1e-6);
        assert_ne!(
            plan.topology_fingerprint, v7_plan.topology_fingerprint,
            "Oflo v8 calibration fingerprint must stay isolated from legacy v7 strata"
        );

        let decode_err =
            (plan.forecast.decode_tok_per_sec - MEASURED_TG128_TPS).abs() / MEASURED_TG128_TPS;
        let prefill_err = (plan.forecast.prefill_tok_per_sec_2k - MEASURED_PP2048_TPS).abs()
            / MEASURED_PP2048_TPS;
        let warm_ms = estimate_oflo_v8_warm_ttft_ms(&plan.forecast);
        let warm_err = (warm_ms - MEASURED_WARM_PP2048_MS).abs() / MEASURED_WARM_PP2048_MS;

        assert!(
            decode_err <= 0.12,
            "v8 solver Qwen4 decode {:.2} tok/s vs measured {MEASURED_TG128_TPS:.1} tok/s exceeded 12% MAE ({:.2}%)",
            plan.forecast.decode_tok_per_sec,
            decode_err * 100.0
        );
        assert!(
            prefill_err <= 0.12,
            "v8 solver Qwen4 pp2048 {:.1} tok/s vs measured {MEASURED_PP2048_TPS:.0} tok/s exceeded 12% MAE ({:.2}%)",
            plan.forecast.prefill_tok_per_sec_2k,
            prefill_err * 100.0
        );
        assert!(
            warm_err <= 0.12,
            "v8 solver Qwen4 warm_pp2048 {:.2} ms vs measured {MEASURED_WARM_PP2048_MS:.1} ms exceeded 12% MAE ({:.2}%)",
            warm_ms,
            warm_err * 100.0
        );
        assert!(
            plan.pipeline_stages[0].allocated_vram_mb <= topo.nodes[0].usable_vram_mb(),
            "Coordinator VRAM allocation must stay within WDDM usable budget"
        );
    }

    #[test]
    fn oflo_v8_cluster_halda_strata_1hop_ofrp_and_ioring_qd64_beats_solo_and_legacy() {
        let geom = preset_by_name("deepseek-v4.1-flash-1214:ud-iq2_xxs").unwrap();
        let solo_gen5 = hardware_preset_server_blackwell_solo().with_nvme_override(NvmeGen::Gen5);
        let cluster_gen5 =
            hardware_preset_cluster_server24_host16().with_nvme_override(NvmeGen::Gen5);
        let cluster_gen4 =
            hardware_preset_cluster_server24_host16().with_nvme_override(NvmeGen::Gen4);
        let v8_caps = StrataBinaryCaps::oflo_engine_native(PathBuf::from("oflo-engine.exe"));
        let v7_caps = strata_caps();

        let v8_solo = solve_topology_plan(&geom, &solo_gen5, &win_policy(), &v8_caps, None);
        let v8_clust_gen5 = solve_topology_plan(&geom, &cluster_gen5, &win_policy(), &v8_caps, None);
        let v8_clust_gen4 = solve_topology_plan(&geom, &cluster_gen4, &win_policy(), &v8_caps, None);
        let v7_clust_gen5 = solve_topology_plan(&geom, &cluster_gen5, &win_policy(), &v7_caps, None);

        assert_eq!(v8_clust_gen5.fit_tier, StrataFitTier::ClusterHaldaStrata);
        assert_eq!(v8_clust_gen5.forecast.provenance, "modeled-oflo-v8");
        assert_eq!(v8_clust_gen5.dio_queue_depth, Some(64));
        assert_eq!(v8_clust_gen4.dio_queue_depth, Some(32));
        assert!((v8_clust_gen4.effective_nvme_dio_gbps.unwrap_or(0.0) - 7.35).abs() < 1e-6);

        // Oflo v8 keeps Tier-2 PinnedRam CPU share active even on NVMe-spilling MoE models.
        match v8_clust_gen5.offload {
            StrataOffloadDirective::MoeTiered {
                moe_cache_cpu_share,
                ..
            } => assert!(
                moe_cache_cpu_share >= 0.45,
                "v8 Tier-2 PinnedRam c* should stay active, got {moe_cache_cpu_share}"
            ),
            ref other => panic!("expected MoeTiered, got {other:?}"),
        }

        assert!(
            v8_clust_gen5.forecast.decode_tok_per_sec > v8_solo.forecast.decode_tok_per_sec,
            "v8 cluster ({:.2}) must beat v8 solo ({:.2})",
            v8_clust_gen5.forecast.decode_tok_per_sec,
            v8_solo.forecast.decode_tok_per_sec
        );
        assert!(
            v8_clust_gen5.forecast.decode_tok_per_sec > v8_clust_gen4.forecast.decode_tok_per_sec,
            "v8 Gen5 IoRing ({:.2}) must beat v8 Gen4 IoRing ({:.2})",
            v8_clust_gen5.forecast.decode_tok_per_sec,
            v8_clust_gen4.forecast.decode_tok_per_sec
        );
        assert!(
            v8_clust_gen5.forecast.decode_tok_per_sec > v7_clust_gen5.forecast.decode_tok_per_sec,
            "v8 cluster ({:.2}) must beat legacy v7 strata ({:.2})",
            v8_clust_gen5.forecast.decode_tok_per_sec,
            v7_clust_gen5.forecast.decode_tok_per_sec
        );

        // Non-OOM bounds on every GPU stage
        for stage in &v8_clust_gen5.pipeline_stages {
            let node = cluster_gen5
                .nodes
                .iter()
                .find(|n| n.node_id == stage.node_id)
                .unwrap();
            assert!(
                stage.allocated_vram_mb <= node.usable_vram_mb(),
                "stage {} exceeded usable VRAM ({} > {})",
                stage.device_label,
                stage.allocated_vram_mb,
                node.usable_vram_mb()
            );
        }
    }
}
