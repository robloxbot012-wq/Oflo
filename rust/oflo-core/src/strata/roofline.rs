//! Closed-form Strata 3-tier Roofline predictor (`VRAM + DDR5 RAM/PCIe + NVMe + LAN RPC`).
//!
//! Models Zipf expert hotness, shared-DDR5 peak bandwidth saturation, `-ub 2048` 1-sweep NVMe
//! prefill, MTP multi-token verification (`U_eff`), Engram prefetch overlap, and Phase 1D
//! CUDA Mailbox CPU/GPU sync elimination (`-0.115 ms/coord_layer`).

use crate::strata::calibration::StrataCalibrationEntry;
use crate::strata::envelope::TopologyNode;
use crate::strata::geometry::StrataModelGeometry;
use crate::strata::{StrataForecast, StrataOffloadDirective};

/// Routing locality factor (`eta_loc`): real-world token batches exhibit ~55% expert reuse.
pub const DEFAULT_LOCALITY_ETA: f64 = 0.55;
/// Default Zipf skew exponent `s` for MoE expert access frequency before online calibration.
pub const DEFAULT_ZIPF_SKEW: f64 = 0.78;
/// Default speculative acceptance rate alpha when not measured online.
pub const DEFAULT_ACCEPTANCE_ALPHA: f64 = 0.78;
/// Default draft token generation latency on an Elastic Helper (ms/tok).
pub const DEFAULT_DRAFT_MS_PER_TOK: f64 = 3.0;
/// Adaptive Helper deadline bounds matching netcode controller.
pub const HELPER_TIMEOUT_MIN_MS: f64 = 25.0;
pub const HELPER_TIMEOUT_MAX_MS: f64 = 120.0;
pub const HELPER_TIMEOUT_VERIFY_FRACTION: f64 = 0.85;

/// Optional Roofline parameter overrides for offline simulation and cluster planning.
#[derive(Debug, Clone, Copy)]
pub struct RooflineParams {
    pub acceptance_alpha: f64,
    pub locality_eta: f64,
    pub draft_ms_per_tok: f64,
    pub manual_k: Option<usize>,
    pub has_engram_prefetch: bool,
    pub engram_hit_rate: f64,
}

impl Default for RooflineParams {
    fn default() -> Self {
        Self {
            acceptance_alpha: DEFAULT_ACCEPTANCE_ALPHA,
            locality_eta: DEFAULT_LOCALITY_ETA,
            draft_ms_per_tok: DEFAULT_DRAFT_MS_PER_TOK,
            manual_k: None,
            has_engram_prefetch: true,
            engram_hit_rate: 0.72,
        }
    }
}

const MTP_DEFAULT_K: usize = 3;
const MTP_DEFAULT_ALPHA: f64 = 0.75;
const HOT_ENGRAM_RAM_WINDOW_BYTES: f64 = 1.5 * 1024.0 * 1024.0 * 1024.0;
const BASE_KERNEL_MS_PER_LAYER: f64 = 0.105;
/// Per-Coordinator-layer CPU/GPU synchronization overhead eliminated by `--strata-mailbox`.
const CUDA_MAILBOX_SAVING_MS_PER_LAYER: f64 = 0.115;
const MTP_DRAFT_HEAD_OVERHEAD_MS: f64 = 3.0;
const PREFILL_BENCH_TOKENS: f64 = 2048.0;

/// Uniform independent-routing expected unique experts touched in a batch of `m` tokens:
/// `U_unif(m) = E * (1 - (1 - e_act / E)^m)`.
pub fn u_uniform(expert_count: u32, expert_used_count: u32, batch_m: usize) -> f64 {
    if expert_count <= 1 || expert_used_count == 0 {
        return 1.0;
    }
    let e_total = expert_count as f64;
    let e_act = expert_used_count.min(expert_count) as f64;
    if batch_m <= 1 || expert_used_count >= expert_count {
        return e_act;
    }
    let p = (e_act / e_total).clamp(0.0, 1.0);
    e_total * (1.0 - (1.0 - p).powi(batch_m as i32))
}

/// Effective unique experts touched per layer in a verification batch of `m = k + 1` tokens,
/// accounting for routing locality `eta_loc` (default `0.55`):
/// `U_eff(m) = e_act + (U_unif(m) - e_act) * (1 - eta_loc)`.
pub fn u_eff(expert_count: u32, expert_used_count: u32, batch_m: usize, eta_loc: f64) -> f64 {
    if expert_count <= 1 || expert_used_count == 0 {
        return 1.0;
    }
    let e_act = expert_used_count.min(expert_count) as f64;
    if batch_m <= 1 || expert_used_count >= expert_count {
        return e_act;
    }
    let eta = eta_loc.clamp(0.0, 1.0);
    let u_u = u_uniform(expert_count, expert_used_count, batch_m);
    let upper = (batch_m as f64 * e_act).min(expert_count as f64);
    (e_act + (u_u - e_act) * (1.0 - eta)).clamp(e_act, upper)
}

/// Ratio `U_eff(k + 1) / e_act` (returns `1.0` for dense models or `k == 0`).
pub fn u_eff_ratio(geom: &StrataModelGeometry, k: usize, eta_loc: f64) -> f64 {
    if !geom.is_moe() || k == 0 {
        return 1.0;
    }
    let e_act = geom.expert_used_count.min(geom.expert_count).max(1) as f64;
    u_eff(geom.expert_count, geom.expert_used_count, k + 1, eta_loc) / e_act
}

/// Expected tokens committed per verification step at draft depth `k` and acceptance `alpha`:
/// `E[tok](k, alpha) = (1 - alpha^(k + 1)) / (1 - alpha)`.
pub fn expected_tokens_per_step(k: usize, alpha: f64) -> f64 {
    if k == 0 {
        return 1.0;
    }
    let a = alpha.clamp(0.0, 0.999_999);
    if (1.0 - a).abs() < 1e-9 {
        (k + 1) as f64
    } else {
        (1.0 - a.powi((k + 1) as i32)) / (1.0 - a)
    }
}

/// Saguaro geometric fan-out continuation budget `B_fan` available during one verification step
/// across `active_helpers` Elastic Helper nodes.
pub fn saguaro_fanout_budget(
    verify_ms: f64,
    helper_rtt_ms: f64,
    k: usize,
    draft_ms_per_tok: f64,
    active_helpers: usize,
) -> usize {
    if k == 0 || active_helpers == 0 {
        return 0;
    }
    let draft_chain_ms = (k as f64 * draft_ms_per_tok.max(0.25)).max(0.5);
    let overlap_window_ms = (verify_ms - helper_rtt_ms).max(0.0);
    let per_helper = (overlap_window_ms / draft_chain_ms).floor() as usize;
    (per_helper.max(1).saturating_mul(active_helpers)).min(64)
}

/// Estimates Saguaro `PreSpecCache` hit probability given parallel continuation fan-out,
/// acceptance rate `alpha`, and draft depth `k`.
pub fn estimate_prespec_hit_rate(fanout_budget: usize, alpha: f64, k: usize) -> f64 {
    if fanout_budget == 0 || k == 0 {
        return 0.0;
    }
    let base_top1 = (0.38 + 0.44 * alpha.clamp(0.0, 0.99)).clamp(0.35, 0.85);
    let miss_decay =
        (1.0 - base_top1).powf(1.0 + (fanout_budget.saturating_sub(1) as f64) * 0.55);
    (1.0 - miss_decay).clamp(0.0, 0.97)
}

/// Computes exposed Engram / PLE NVMe/RAM lookup latency (ms) for a batch of `batch_m` tokens.
/// With `prefetch_enabled == true`, token-ID prefetching overlaps reads behind layer compute,
/// keeping exposed latency below `0.2 ms`.
pub fn engram_exposed_latency_ms(
    geom: &StrataModelGeometry,
    batch_m: usize,
    storage_gbps: f64,
    verify_compute_ms: f64,
    prefetch_enabled: bool,
) -> f64 {
    if !geom.has_external_lookup_tables() {
        return 0.0;
    }
    let lookup_bytes = if geom.engram_lookup_bytes_per_token > 0 {
        geom.engram_lookup_bytes_per_token as f64
    } else {
        65_536.0
    };
    let bw_bytes_per_ms = storage_gbps.max(0.2) * 1e6;
    let raw_ms = (batch_m.max(1) as f64) * (0.08 + lookup_bytes / bw_bytes_per_ms);
    if !prefetch_enabled {
        return raw_ms;
    }
    let overlap_budget = verify_compute_ms * 0.85;
    let residual = (raw_ms - overlap_budget).max(0.0);
    (residual + 0.06).min(0.19)
}

/// Continuous generalized Zipf harmonic sum `H(n, s) = sum_{i=1..floor(n)} i^{-s} + frac * (floor(n)+1)^{-s}`.
/// When `s == 0.0`, equals `n` exactly (uniform distribution).
pub fn zipf_harmonic(n_continuous: f64, s: f64) -> f64 {
    if n_continuous <= 0.0 || !n_continuous.is_finite() {
        return 0.0;
    }
    if s.abs() < 1e-12 {
        return n_continuous;
    }
    let k = n_continuous.floor() as u64;
    let frac = (n_continuous - (k as f64)).clamp(0.0, 1.0);
    let direct_limit = k.min(4096);
    let mut sum = 0.0;
    for i in 1..=direct_limit {
        sum += (i as f64).powf(-s);
    }
    if k > direct_limit {
        let a = (direct_limit as f64) + 0.5;
        let b = (k as f64) + 0.5;
        if (1.0 - s).abs() < 1e-6 {
            sum += (b / a).ln();
        } else {
            sum += (b.powf(1.0 - s) - a.powf(1.0 - s)) / (1.0 - s);
        }
    }
    if frac > 0.0 {
        sum += frac * ((k + 1) as f64).powf(-s);
    }
    sum
}

/// Roofline-optimal fraction `c*` of RAM-resident MoE cache misses computed on host CPU in parallel
/// with PCIe H2D transfer: `c* = B_ram_gemv / (B_ram_gemv + B_pcie_eff)`, clamped to `[0.15, 0.85]`.
pub fn optimal_cpu_share(ram_gemv_gbps: f64, pcie_eff_gbps: f64) -> f32 {
    let ram = ram_gemv_gbps.max(1.0);
    let pcie = pcie_eff_gbps.max(1.0);
    let raw = (ram / (ram + pcie)) as f32;
    ((raw * 100.0).round() / 100.0).clamp(0.15, 0.85)
}

/// Shared-DDR5 peak-capped RAM miss time (ms):
/// `max(c* * B_ram / B_ram_gemv, (1 - c*) * B_ram / B_pcie_eff, B_ram / B_ram_peak)`.
fn ram_tier_time_ms(
    b_ram_gb: f64,
    c_star: f64,
    ram_gemv_gbps: f64,
    pcie_eff_gbps: f64,
    ram_peak_gbps: f64,
) -> f64 {
    if b_ram_gb <= 0.0 {
        return 0.0;
    }
    let c = c_star.clamp(0.0, 1.0);
    let t_cpu = (c * b_ram_gb) / ram_gemv_gbps.max(1.0);
    let t_pcie = ((1.0 - c) * b_ram_gb) / pcie_eff_gbps.max(1.0);
    let t_peak = b_ram_gb / ram_peak_gbps.max(1.0);
    t_cpu.max(t_pcie).max(t_peak) * 1000.0
}

struct StepEval {
    decode_tps: f64,
    decode_mtp_tps: f64,
    vram_hit: f64,
    ram_hit: f64,
    nvme_miss: f64,
    nvme_mb_per_tok: f64,
    ram_mb_per_tok: f64,
    pcie_mb_per_tok: f64,
    bottleneck: &'static str,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_decode_at_skew(
    geom: &StrataModelGeometry,
    primary: &TopologyNode,
    remote_peers: &[(&TopologyNode, u32)],
    offload: &StrataOffloadDirective,
    coord_layers: u32,
    embd_offloaded_to_rpc0: bool,
    zipf_s: f64,
    calibrated_nvme_dio_gbps: Option<f64>,
    calibrated_spec_alpha: Option<f64>,
) -> StepEval {
    let total_layers = geom.total_layers.max(1);
    let coord_l = coord_layers.min(total_layers);
    let (coord_attn_b, coord_routed_b, coord_ffn_b) = geom.layer_range_bytes(0, coord_l);
    let coord_embd_b = if embd_offloaded_to_rpc0 && !remote_peers.is_empty() {
        0
    } else {
        geom.embd_and_output_bytes
    };
    let remote_embd_b = if embd_offloaded_to_rpc0 && !remote_peers.is_empty() {
        geom.embd_and_output_bytes
    } else {
        0
    };

    let coord_gpu_bw = primary.gpu_eff_bw_gbps().max(1.0);
    let nvme_dio_gbps = calibrated_nvme_dio_gbps
        .filter(|v| v.is_finite() && *v > 0.1)
        .unwrap_or_else(|| primary.effective_nvme_dio_gbps())
        .max(0.1);
    let usable_ram_bytes = (primary.usable_ram_mb() as f64) * 1024.0 * 1024.0;
    let engram_ram_reserve = if geom.has_external_lookup_tables() {
        HOT_ENGRAM_RAM_WINDOW_BYTES.min(usable_ram_bytes * 0.25)
    } else {
        0.0
    };
    let ram_weight_budget_bytes = (usable_ram_bytes - engram_ram_reserve).max(0.0);

    // Evaluate remote 100%-VRAM-resident RPC stages.
    let expert_active_frac = if geom.is_moe() {
        (geom.expert_used_count.min(geom.expert_count) as f64) / (geom.expert_count.max(1) as f64)
    } else {
        1.0
    };
    let mut cursor = coord_l;
    let mut t_remote_non_exp_ms = 0.0;
    let mut t_remote_exp_ms = 0.0;
    let mut t_comm_ms = 0.0;
    let act_bytes = geom.activation_bytes_per_token() as f64;
    for (idx, (peer, peer_layers)) in remote_peers.iter().enumerate() {
        let l_start = cursor;
        let l_end = (cursor + *peer_layers).min(total_layers);
        cursor = l_end;
        let (p_attn, p_routed, p_ffn) = geom.layer_range_bytes(l_start, l_end);
        let p_embd = if idx == 0 { remote_embd_b } else { 0 };
        let peer_bw = peer.gpu_eff_bw_gbps().max(1.0);
        let non_exp_gb = (p_embd + p_attn + p_ffn) as f64 / 1e9;
        let active_routed_gb = (p_routed as f64 * expert_active_frac) / 1e9;
        t_remote_non_exp_ms += (non_exp_gb / peer_bw) * 1000.0 + (*peer_layers as f64) * 0.03;
        t_remote_exp_ms += (active_routed_gb / peer_bw) * 1000.0;

        let link_bytes_per_ms = (peer.goodput_mbps.max(10.0) * 1e6 / 8.0) / 1000.0;
        let wire_ms = (2.0 * act_bytes) / link_bytes_per_ms;
        t_comm_ms += (2.0 * peer.rtt_ms.max(0.05)) + wire_ms;
    }

    match offload {
        StrataOffloadDirective::FullGpu => {
            let coord_non_exp_gb = (coord_embd_b + coord_attn_b + coord_ffn_b) as f64 / 1e9;
            let coord_exp_gb = (coord_routed_b as f64 * expert_active_frac) / 1e9;
            let t_vram_non_exp_ms = (coord_non_exp_gb / coord_gpu_bw) * 1000.0;
            let t_vram_exp_ms = (coord_exp_gb / coord_gpu_bw) * 1000.0;
            let t_kernel_ms = (coord_l as f64) * 0.03;
            let t_engram_ms = engram_exposed_latency_ms(
                geom,
                1,
                nvme_dio_gbps,
                t_vram_non_exp_ms + t_vram_exp_ms + t_remote_non_exp_ms + t_remote_exp_ms,
                true,
            );
            let t_1tok = (t_vram_non_exp_ms
                + t_vram_exp_ms
                + t_kernel_ms
                + t_remote_non_exp_ms
                + t_remote_exp_ms
                + t_comm_ms
                + t_engram_ms)
                .max(0.1);
            let decode_tps = 1000.0 / t_1tok;
            let decode_mtp_tps = if geom.has_mtp_tensors {
                let u_ratio = u_eff_ratio(geom, MTP_DEFAULT_K, DEFAULT_LOCALITY_ETA);
                let e_tok = expected_tokens_per_step(MTP_DEFAULT_K, MTP_DEFAULT_ALPHA);
                let t_mtp = (t_vram_non_exp_ms
                    + t_vram_exp_ms * u_ratio
                    + t_kernel_ms
                    + t_remote_non_exp_ms
                    + t_remote_exp_ms * u_ratio
                    + t_comm_ms
                    + t_engram_ms
                    + MTP_DRAFT_HEAD_OVERHEAD_MS)
                    .max(0.1);
                (e_tok * 1000.0) / t_mtp
            } else {
                decode_tps
            };
            let bottleneck = if t_comm_ms > (t_vram_non_exp_ms + t_vram_exp_ms) {
                "rpc-network"
            } else {
                "vram-bandwidth"
            };
            StepEval {
                decode_tps,
                decode_mtp_tps,
                vram_hit: 1.0,
                ram_hit: 0.0,
                nvme_miss: 0.0,
                nvme_mb_per_tok: 0.0,
                ram_mb_per_tok: 0.0,
                pcie_mb_per_tok: 0.0,
                bottleneck,
            }
        }
        StrataOffloadDirective::MoeTiered {
            effective_coord_cache_mib,
            moe_cache_cpu_share,
            use_cuda_mailbox,
            ..
        } => {
            let coord_cache_bytes = (*effective_coord_cache_mib as f64) * 1024.0 * 1024.0;
            let frac_vram_coord = if coord_routed_b > 0 {
                (coord_cache_bytes / (coord_routed_b as f64)).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let frac_vram_ram_coord = if coord_routed_b > 0 {
                ((coord_cache_bytes + ram_weight_budget_bytes) / (coord_routed_b as f64))
                    .clamp(0.0, 1.0)
            } else {
                1.0
            };

            let e_total = geom.expert_count.max(1) as f64;
            let h_total = zipf_harmonic(e_total, zipf_s).max(1e-9);
            let p_vram_coord = (zipf_harmonic(frac_vram_coord * e_total, zipf_s) / h_total).clamp(0.0, 1.0);
            let p_cum_ram_coord = (zipf_harmonic(frac_vram_ram_coord * e_total, zipf_s) / h_total)
                .clamp(p_vram_coord, 1.0);
            let p_ram_coord = (p_cum_ram_coord - p_vram_coord).max(0.0);
            let p_nvme_coord = (1.0 - p_cum_ram_coord).max(0.0);

            let coord_weight = if geom.routed_expert_bytes > 0 {
                (coord_routed_b as f64 / geom.routed_expert_bytes as f64).clamp(0.0, 1.0)
            } else {
                coord_l as f64 / total_layers as f64
            };
            let remote_weight = (1.0 - coord_weight).max(0.0);
            let eff_vram_hit = (remote_weight + coord_weight * p_vram_coord).clamp(0.0, 1.0);
            let eff_ram_hit = (coord_weight * p_ram_coord).clamp(0.0, 1.0);
            let eff_nvme_miss = (coord_weight * p_nvme_coord).clamp(0.0, 1.0);

            let coord_active_routed_gb = (coord_routed_b as f64 * expert_active_frac) / 1e9;
            let b_vram_non_exp_gb = (coord_embd_b + coord_attn_b + coord_ffn_b) as f64 / 1e9;
            let b_vram_exp_gb = p_vram_coord * coord_active_routed_gb;
            let b_ram_gb = p_ram_coord * coord_active_routed_gb;
            let b_nvme_gb = p_nvme_coord * coord_active_routed_gb;

            let c_star = (*moe_cache_cpu_share as f64).clamp(0.0, 0.85);
            let t_vram_non_exp_ms = (b_vram_non_exp_gb / coord_gpu_bw) * 1000.0;
            let t_vram_exp_ms = (b_vram_exp_gb / coord_gpu_bw) * 1000.0;
            let t_ram_ms = ram_tier_time_ms(
                b_ram_gb,
                c_star,
                primary.ram_gemv_gbps,
                primary.pcie_eff_gbps,
                primary.ram_peak_gbps,
            );
            // Patch 0003 pooled high-QD overlapped DirectIO avoids per-read Win32 CreateEventW/CloseHandle
            // overhead and 8-thread head-of-line blocking present in stock b13642 (~15% better effective DIO BW).
            let effective_dio = if *use_cuda_mailbox {
                nvme_dio_gbps
            } else {
                nvme_dio_gbps * 0.87
            };
            let t_nvme_ms = if b_nvme_gb > 0.0 {
                (b_nvme_gb / effective_dio.max(0.1)) * 1000.0
            } else {
                0.0
            };

            let has_cpu_misses = (p_ram_coord + p_nvme_coord) > 1e-6;
            let sync_ms_per_layer = if *use_cuda_mailbox || !has_cpu_misses {
                0.0
            } else {
                CUDA_MAILBOX_SAVING_MS_PER_LAYER
            };
            let t_overhead_ms = (coord_l as f64) * (BASE_KERNEL_MS_PER_LAYER + sync_ms_per_layer);
            let t_engram_ms = engram_exposed_latency_ms(
                geom,
                1,
                nvme_dio_gbps,
                t_vram_non_exp_ms + t_vram_exp_ms + t_ram_ms + t_nvme_ms,
                true,
            );

            let t_1tok = (t_vram_non_exp_ms
                + t_vram_exp_ms
                + t_ram_ms
                + t_nvme_ms
                + t_overhead_ms
                + t_remote_non_exp_ms
                + t_remote_exp_ms
                + t_comm_ms
                + t_engram_ms)
                .max(0.1);
            let decode_tps = 1000.0 / t_1tok;

            let decode_mtp_tps = if geom.has_mtp_tensors {
                let alpha = calibrated_spec_alpha
                    .filter(|a| a.is_finite() && (0.10..=0.95).contains(a))
                    .unwrap_or(MTP_DEFAULT_ALPHA);
                let u_ratio = u_eff_ratio(geom, MTP_DEFAULT_K, DEFAULT_LOCALITY_ETA);
                let e_tok = expected_tokens_per_step(MTP_DEFAULT_K, alpha);
                let t_mtp = (t_vram_non_exp_ms
                    + t_vram_exp_ms * u_ratio
                    + t_ram_ms * u_ratio
                    + t_nvme_ms * u_ratio
                    + t_overhead_ms
                    + t_remote_non_exp_ms
                    + t_remote_exp_ms * u_ratio
                    + t_comm_ms
                    + t_engram_ms
                    + MTP_DRAFT_HEAD_OVERHEAD_MS)
                    .max(0.1);
                (e_tok * 1000.0) / t_mtp
            } else {
                // Zero-VRAM lossless ngram-mod/ngram-simple speculative amortization on MoE tiers.
                let alpha = calibrated_spec_alpha
                    .filter(|a| a.is_finite() && (0.05..=0.90).contains(a))
                    .unwrap_or(0.42);
                let ngram_k = 4usize;
                let u_ratio = u_eff_ratio(geom, ngram_k, DEFAULT_LOCALITY_ETA);
                let e_tok = expected_tokens_per_step(ngram_k, alpha);
                let t_spec = (t_vram_non_exp_ms
                    + t_vram_exp_ms * u_ratio
                    + t_ram_ms * u_ratio
                    + t_nvme_ms * u_ratio
                    + t_overhead_ms
                    + t_remote_non_exp_ms
                    + t_remote_exp_ms * u_ratio
                    + t_comm_ms
                    + t_engram_ms)
                    .max(0.1);
                ((e_tok * 1000.0) / t_spec).max(decode_tps)
            };

            let t_vram_total = t_vram_non_exp_ms + t_vram_exp_ms;
            let t_rpc_total = t_remote_non_exp_ms + t_remote_exp_ms + t_comm_ms;
            let bottleneck = if t_nvme_ms >= t_ram_ms
                && t_nvme_ms >= t_vram_total
                && t_nvme_ms >= t_overhead_ms
                && t_nvme_ms >= t_rpc_total
                && t_nvme_ms > 0.0
            {
                "nvme-dio"
            } else if t_ram_ms >= t_vram_total
                && t_ram_ms >= t_overhead_ms
                && t_ram_ms >= t_rpc_total
                && t_ram_ms > 0.0
            {
                "ddr5-ram-pcie"
            } else if t_overhead_ms >= t_vram_total && t_overhead_ms >= t_rpc_total {
                "cpu-gpu-sync"
            } else if t_rpc_total > t_vram_total {
                "rpc-network"
            } else {
                "vram-bandwidth"
            };

            let nvme_mb = b_nvme_gb * 1000.0;
            let ram_mb = b_ram_gb * 1000.0;
            let pcie_mb = ((1.0 - c_star) * b_ram_gb + b_nvme_gb) * 1000.0;

            StepEval {
                decode_tps,
                decode_mtp_tps,
                vram_hit: eff_vram_hit,
                ram_hit: eff_ram_hit,
                nvme_miss: eff_nvme_miss,
                nvme_mb_per_tok: nvme_mb,
                ram_mb_per_tok: ram_mb,
                pcie_mb_per_tok: pcie_mb,
                bottleneck,
            }
        }
        StrataOffloadDirective::DenseFfnTiered { n_cpu_ffn_layers } => {
            let cpu_ffn_l = (*n_cpu_ffn_layers).min(coord_l);
            let (_, _, offloaded_ffn_b) = geom.layer_range_bytes(0, cpu_ffn_l);
            let vram_ffn_b = coord_ffn_b.saturating_sub(offloaded_ffn_b);
            let b_vram_gb = (coord_embd_b + coord_attn_b + vram_ffn_b) as f64 / 1e9;
            let off_bytes = offloaded_ffn_b as f64;
            let ram_bytes = off_bytes.min(ram_weight_budget_bytes);
            let nvme_bytes = (off_bytes - ram_bytes).max(0.0);
            let b_ram_gb = ram_bytes / 1e9;
            let b_nvme_gb = nvme_bytes / 1e9;

            let total_dense_b = geom.backbone_bytes().max(1) as f64;
            let eff_nvme_miss = (nvme_bytes / total_dense_b).clamp(0.0, 1.0);
            let eff_ram_hit = (ram_bytes / total_dense_b).clamp(0.0, 1.0);
            let eff_vram_hit = (1.0 - eff_ram_hit - eff_nvme_miss).clamp(0.0, 1.0);

            let t_vram_ms = (b_vram_gb / coord_gpu_bw) * 1000.0;
            let t_ram_ms = (b_ram_gb / primary.ram_gemv_gbps.max(1.0)) * 1000.0;
            let t_nvme_ms = if b_nvme_gb > 0.0 {
                (b_nvme_gb / nvme_dio_gbps) * 1000.0
            } else {
                0.0
            };
            let t_overhead_ms = (cpu_ffn_l as f64) * (BASE_KERNEL_MS_PER_LAYER + 0.05);
            let t_engram_ms = engram_exposed_latency_ms(
                geom,
                1,
                nvme_dio_gbps,
                t_vram_ms + t_ram_ms + t_nvme_ms,
                true,
            );
            let t_1tok = (t_vram_ms
                + t_ram_ms
                + t_nvme_ms
                + t_overhead_ms
                + t_remote_non_exp_ms
                + t_remote_exp_ms
                + t_comm_ms
                + t_engram_ms)
                .max(0.1);
            let decode_tps = 1000.0 / t_1tok;
            let bottleneck = if t_nvme_ms >= t_ram_ms && t_nvme_ms > 0.0 {
                "nvme-dio"
            } else if t_ram_ms >= t_vram_ms && t_ram_ms > 0.0 {
                "ddr5-ram-pcie"
            } else {
                "vram-bandwidth"
            };
            StepEval {
                decode_tps,
                decode_mtp_tps: decode_tps,
                vram_hit: eff_vram_hit,
                ram_hit: eff_ram_hit,
                nvme_miss: eff_nvme_miss,
                nvme_mb_per_tok: b_nvme_gb * 1000.0,
                ram_mb_per_tok: b_ram_gb * 1000.0,
                pcie_mb_per_tok: b_nvme_gb * 1000.0,
                bottleneck,
            }
        }
    }
}

/// Computes the complete closed-form [`StrataForecast`] (1-tok decode, MTP decode, uniform floor,
/// 2K prefill & TTFT, hit rates, NVMe/RAM/PCIe MB/tok, bottleneck tier, and provenance).
pub fn forecast_strata_plan(
    geom: &StrataModelGeometry,
    primary: &TopologyNode,
    remote_peers: &[(&TopologyNode, u32)],
    offload: &StrataOffloadDirective,
    coord_layers: u32,
    embd_offloaded_to_rpc0: bool,
    calibration: Option<&StrataCalibrationEntry>,
) -> StrataForecast {
    let zipf_s = calibration
        .and_then(|c| c.calibrated_zipf_s)
        .filter(|s| s.is_finite() && (0.0..=1.8).contains(s))
        .unwrap_or(DEFAULT_ZIPF_SKEW);
    let cal_nvme_dio = calibration
        .and_then(|c| c.measured_nvme_dio_gbps.or(c.measured_nvme_qd16_gbps))
        .filter(|v| v.is_finite() && *v > 0.1);
    let cal_spec_alpha = calibration
        .and_then(|c| c.measured_spec_accept_rate)
        .filter(|v| v.is_finite() && (0.05..=0.95).contains(v));

    let main_eval = evaluate_decode_at_skew(
        geom,
        primary,
        remote_peers,
        offload,
        coord_layers,
        embd_offloaded_to_rpc0,
        zipf_s,
        cal_nvme_dio,
        cal_spec_alpha,
    );
    let floor_eval = evaluate_decode_at_skew(
        geom,
        primary,
        remote_peers,
        offload,
        coord_layers,
        embd_offloaded_to_rpc0,
        0.0,
        cal_nvme_dio,
        cal_spec_alpha,
    );

    // 2K prefill (-ub 2048 1-sweep NVMe + RAM + VRAM/compute)
    let total_layers = geom.total_layers.max(1);
    let coord_l = coord_layers.min(total_layers);
    let (coord_attn_b, coord_routed_b, coord_ffn_b) = geom.layer_range_bytes(0, coord_l);
    let coord_embd_b = if embd_offloaded_to_rpc0 && !remote_peers.is_empty() {
        0
    } else {
        geom.embd_and_output_bytes
    };
    let coord_non_exp_b = coord_embd_b + coord_attn_b + coord_ffn_b;

    let usable_ram_bytes = (primary.usable_ram_mb() as f64) * 1024.0 * 1024.0;
    let engram_reserve = if geom.has_external_lookup_tables() {
        HOT_ENGRAM_RAM_WINDOW_BYTES.min(usable_ram_bytes * 0.25)
    } else {
        0.0
    };
    let ram_budget_bytes = (usable_ram_bytes - engram_reserve).max(0.0);
    let nvme_prefill_gbps = primary.effective_nvme_prefill_gbps().max(0.1);
    let coord_gpu_bw = primary.gpu_eff_bw_gbps().max(1.0);
    let primary_tflops = primary
        .primary_gpu()
        .map(|g| g.compute_tflops_fp16)
        .filter(|&t| t > 0.0)
        .unwrap_or(80.0);

    let (vram_sweep_b, ram_sweep_b, nvme_sweep_b) = match offload {
        StrataOffloadDirective::FullGpu => ((coord_non_exp_b + coord_routed_b) as f64, 0.0, 0.0),
        StrataOffloadDirective::MoeTiered {
            effective_coord_cache_mib,
            ..
        } => {
            let cache_b = ((*effective_coord_cache_mib as f64) * 1024.0 * 1024.0)
                .min(coord_routed_b as f64);
            let spill_b = ((coord_routed_b as f64) - cache_b).max(0.0);
            let ram_b = spill_b.min(ram_budget_bytes);
            let nvme_b = (spill_b - ram_b).max(0.0);
            ((coord_non_exp_b as f64) + cache_b, ram_b, nvme_b)
        }
        StrataOffloadDirective::DenseFfnTiered { n_cpu_ffn_layers } => {
            let cpu_ffn_l = (*n_cpu_ffn_layers).min(coord_l);
            let (_, _, off_ffn_b) = geom.layer_range_bytes(0, cpu_ffn_l);
            let vram_b = (coord_non_exp_b.saturating_sub(off_ffn_b)) as f64;
            let ram_b = (off_ffn_b as f64).min(ram_budget_bytes);
            let nvme_b = ((off_ffn_b as f64) - ram_b).max(0.0);
            (vram_b, ram_b, nvme_b)
        }
    };

    let t_prefill_nvme_ms = (nvme_sweep_b / 1e9 / nvme_prefill_gbps) * 1000.0;
    let t_prefill_ram_ms = (ram_sweep_b / 1e9 / primary.ram_peak_gbps.max(1.0)) * 1000.0;
    let t_prefill_vram_read_ms = (vram_sweep_b / 1e9 / coord_gpu_bw) * 1000.0;
    // Tensor-core prefill compute across 2,048 tokens for active parameters.
    let active_b = geom.active_params_b.max(1.0);
    let coord_frac = coord_l as f64 / total_layers as f64;
    let t_prefill_compute_ms =
        ((2.0 * active_b * (PREFILL_BENCH_TOKENS / 1000.0) * coord_frac) / (primary_tflops * 3.0))
            * 1000.0;

    let mut t_remote_prefill_ms = 0.0;
    let mut cursor = coord_l;
    for (peer, peer_l) in remote_peers {
        let l_end = (cursor + *peer_l).min(total_layers);
        let (p_attn, p_routed, p_ffn) = geom.layer_range_bytes(cursor, l_end);
        cursor = l_end;
        let peer_bw = peer.gpu_eff_bw_gbps().max(1.0);
        let peer_tflops = peer
            .primary_gpu()
            .map(|g| g.compute_tflops_fp16)
            .filter(|&t| t > 0.0)
            .unwrap_or(80.0);
        let peer_frac = *peer_l as f64 / total_layers as f64;
        let peer_read_ms = ((p_attn + p_routed + p_ffn) as f64 / 1e9 / peer_bw) * 1000.0;
        let peer_comp_ms =
            ((2.0 * active_b * (PREFILL_BENCH_TOKENS / 1000.0) * peer_frac) / (peer_tflops * 3.0))
                * 1000.0;
        let act_batch_bytes = (geom.activation_bytes_per_token() as f64) * PREFILL_BENCH_TOKENS;
        let link_bytes_per_ms = (peer.goodput_mbps.max(10.0) * 1e6 / 8.0) / 1000.0;
        let comm_ms = 2.0 * peer.rtt_ms.max(0.05) + (2.0 * act_batch_bytes) / link_bytes_per_ms;
        t_remote_prefill_ms += peer_read_ms.max(peer_comp_ms) + comm_ms;
    }

    let ttft_2k_ms = (t_prefill_nvme_ms
        + t_prefill_ram_ms
        + t_prefill_vram_read_ms
        + t_prefill_compute_ms
        + t_remote_prefill_ms)
        .max(1.0);
    let prefill_tok_per_sec_2k = (PREFILL_BENCH_TOKENS * 1000.0) / ttft_2k_ms;

    let (decode_tok_per_sec, provenance) = match calibration {
        Some(cal) if cal.sample_count >= 3 && cal.ewma_decode_tps > 0.0 => {
            (cal.ewma_decode_tps, "calibrated".to_string())
        }
        _ => (main_eval.decode_tps, "modeled".to_string()),
    };

    StrataForecast {
        decode_tok_per_sec,
        decode_tok_per_sec_mtp: main_eval.decode_mtp_tps,
        decode_tok_per_sec_uniform_floor: floor_eval.decode_tps,
        prefill_tok_per_sec_2k,
        ttft_2k_ms,
        expected_vram_hit_rate: main_eval.vram_hit,
        expected_ram_hit_rate: main_eval.ram_hit,
        expected_nvme_miss_rate: main_eval.nvme_miss,
        nvme_mb_per_tok: main_eval.nvme_mb_per_tok,
        ram_mb_per_tok: main_eval.ram_mb_per_tok,
        pcie_mb_per_tok: main_eval.pcie_mb_per_tok,
        bottleneck_tier: main_eval.bottleneck.to_string(),
        zipf_exponent_used: zipf_s,
        provenance,
    }
}

/// Roofline execution model selector distinguishing legacy additive `llama.cpp` execution from
/// Oflo v8's 3-tier overlap (`max(t_gpu, t_ram_cpu, t_nvme)`) + 1-hop `oflo-rpc` framing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RooflineEngineMode {
    #[default]
    LegacyLlamaCpp,
    OfloV8Blackwell,
}

const OFLO_V8_GRAPH_LAUNCH_MS_PER_LAYER: f64 = 0.015;
const OFLO_V8_MAILBOX_WAKE_MS_PER_LAYER: f64 = 0.004;

#[allow(clippy::too_many_arguments)]
fn evaluate_oflo_v8_decode_at_skew(
    geom: &StrataModelGeometry,
    primary: &TopologyNode,
    remote_peers: &[(&TopologyNode, u32)],
    offload: &StrataOffloadDirective,
    coord_layers: u32,
    embd_offloaded_to_rpc0: bool,
    zipf_s: f64,
    calibrated_nvme_dio_gbps: Option<f64>,
    calibrated_spec_alpha: Option<f64>,
) -> StepEval {
    let total_layers = geom.total_layers.max(1);
    let coord_l = coord_layers.min(total_layers);
    let (coord_attn_b, coord_routed_b, coord_ffn_b) = geom.layer_range_bytes(0, coord_l);
    let coord_embd_b = if embd_offloaded_to_rpc0 && !remote_peers.is_empty() {
        0
    } else {
        geom.embd_and_output_bytes
    };
    let remote_embd_b = if embd_offloaded_to_rpc0 && !remote_peers.is_empty() {
        geom.embd_and_output_bytes
    } else {
        0
    };

    let coord_gpu_bw = primary.gpu_eff_bw_gbps().max(1.0);
    let nvme_dio_gbps = calibrated_nvme_dio_gbps
        .filter(|v| v.is_finite() && *v > 0.1)
        .unwrap_or_else(|| primary.effective_nvme_dio_gbps())
        .max(0.1);
    let usable_ram_bytes = (primary.usable_ram_mb() as f64) * 1024.0 * 1024.0;
    let engram_ram_reserve = if geom.has_external_lookup_tables() {
        HOT_ENGRAM_RAM_WINDOW_BYTES.min(usable_ram_bytes * 0.25)
    } else {
        0.0
    };
    let ram_weight_budget_bytes = (usable_ram_bytes - engram_ram_reserve).max(0.0);

    let expert_active_frac = if geom.is_moe() {
        (geom.expert_used_count.min(geom.expert_count) as f64) / (geom.expert_count.max(1) as f64)
    } else {
        1.0
    };

    // 1-hop OFRP framing: single round-trip stage hop (`1.0 * rtt_ms`) + zero-copy FP16 payload
    // instead of legacy ggml-rpc chatty multi-RPC round-trips (`2.0 * rtt_ms`).
    let mut cursor = coord_l;
    let mut t_remote_non_exp_ms = 0.0;
    let mut t_remote_exp_ms = 0.0;
    let mut t_comm_ms = 0.0;
    let act_bytes = geom.activation_bytes_per_token() as f64;
    for (idx, (peer, peer_layers)) in remote_peers.iter().enumerate() {
        let l_start = cursor;
        let l_end = (cursor + *peer_layers).min(total_layers);
        cursor = l_end;
        let (p_attn, p_routed, p_ffn) = geom.layer_range_bytes(l_start, l_end);
        let p_embd = if idx == 0 { remote_embd_b } else { 0 };
        let peer_bw = peer.gpu_eff_bw_gbps().max(1.0);
        let non_exp_gb = (p_embd + p_attn + p_ffn) as f64 / 1e9;
        let active_routed_gb = (p_routed as f64 * expert_active_frac) / 1e9;
        t_remote_non_exp_ms += (non_exp_gb / peer_bw) * 1000.0
            + (*peer_layers as f64) * OFLO_V8_GRAPH_LAUNCH_MS_PER_LAYER;
        t_remote_exp_ms += (active_routed_gb / peer_bw) * 1000.0;

        let link_bytes_per_ms = (peer.goodput_mbps.max(10.0) * 1e6 / 8.0) / 1000.0;
        let wire_ms = (2.0 * act_bytes) / link_bytes_per_ms;
        t_comm_ms += peer.rtt_ms.max(0.05) + wire_ms;
    }

    match offload {
        StrataOffloadDirective::FullGpu => {
            let coord_non_exp_gb = (coord_embd_b + coord_attn_b + coord_ffn_b) as f64 / 1e9;
            let coord_exp_gb = (coord_routed_b as f64 * expert_active_frac) / 1e9;
            let t_vram_non_exp_ms = (coord_non_exp_gb / coord_gpu_bw) * 1000.0;
            let t_vram_exp_ms = (coord_exp_gb / coord_gpu_bw) * 1000.0;
            let t_kernel_ms = (coord_l as f64) * OFLO_V8_GRAPH_LAUNCH_MS_PER_LAYER;
            let t_engram_ms = engram_exposed_latency_ms(
                geom,
                1,
                nvme_dio_gbps,
                t_vram_non_exp_ms + t_vram_exp_ms + t_remote_non_exp_ms + t_remote_exp_ms,
                true,
            );
            let t_1tok = (t_vram_non_exp_ms
                + t_vram_exp_ms
                + t_kernel_ms
                + t_remote_non_exp_ms
                + t_remote_exp_ms
                + t_comm_ms
                + t_engram_ms)
                .max(0.1);
            let decode_tps = 1000.0 / t_1tok;
            let decode_mtp_tps = if geom.has_mtp_tensors {
                let u_ratio = u_eff_ratio(geom, MTP_DEFAULT_K, DEFAULT_LOCALITY_ETA);
                let e_tok = expected_tokens_per_step(MTP_DEFAULT_K, MTP_DEFAULT_ALPHA);
                let t_mtp = (t_vram_non_exp_ms
                    + t_vram_exp_ms * u_ratio
                    + t_kernel_ms
                    + t_remote_non_exp_ms
                    + t_remote_exp_ms * u_ratio
                    + t_comm_ms
                    + t_engram_ms
                    + MTP_DRAFT_HEAD_OVERHEAD_MS)
                    .max(0.1);
                (e_tok * 1000.0) / t_mtp
            } else {
                decode_tps
            };
            StepEval {
                decode_tps,
                decode_mtp_tps,
                vram_hit: 1.0,
                ram_hit: 0.0,
                nvme_miss: 0.0,
                nvme_mb_per_tok: 0.0,
                ram_mb_per_tok: 0.0,
                pcie_mb_per_tok: 0.0,
                bottleneck: if t_comm_ms > (t_vram_non_exp_ms + t_vram_exp_ms) {
                    "oflo-rpc-1hop"
                } else {
                    "vram-bandwidth"
                },
            }
        }
        StrataOffloadDirective::MoeTiered {
            effective_coord_cache_mib,
            moe_cache_cpu_share,
            ..
        } => {
            let coord_cache_bytes = (*effective_coord_cache_mib as f64) * 1024.0 * 1024.0;
            let frac_vram_coord = if coord_routed_b > 0 {
                (coord_cache_bytes / (coord_routed_b as f64)).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let frac_vram_ram_coord = if coord_routed_b > 0 {
                ((coord_cache_bytes + ram_weight_budget_bytes) / (coord_routed_b as f64))
                    .clamp(0.0, 1.0)
            } else {
                1.0
            };

            let e_total = geom.expert_count.max(1) as f64;
            let h_total = zipf_harmonic(e_total, zipf_s).max(1e-9);
            let p_vram_coord =
                (zipf_harmonic(frac_vram_coord * e_total, zipf_s) / h_total).clamp(0.0, 1.0);
            let p_cum_ram_coord = (zipf_harmonic(frac_vram_ram_coord * e_total, zipf_s) / h_total)
                .clamp(p_vram_coord, 1.0);
            let p_ram_coord = (p_cum_ram_coord - p_vram_coord).max(0.0);
            let p_nvme_coord = (1.0 - p_cum_ram_coord).max(0.0);

            let coord_weight = if geom.routed_expert_bytes > 0 {
                (coord_routed_b as f64 / geom.routed_expert_bytes as f64).clamp(0.0, 1.0)
            } else {
                coord_l as f64 / total_layers as f64
            };
            let remote_weight = (1.0 - coord_weight).max(0.0);
            let eff_vram_hit = (remote_weight + coord_weight * p_vram_coord).clamp(0.0, 1.0);
            let eff_ram_hit = (coord_weight * p_ram_coord).clamp(0.0, 1.0);
            let eff_nvme_miss = (coord_weight * p_nvme_coord).clamp(0.0, 1.0);

            let coord_active_routed_gb = (coord_routed_b as f64 * expert_active_frac) / 1e9;
            let b_vram_non_exp_gb = (coord_embd_b + coord_attn_b + coord_ffn_b) as f64 / 1e9;
            let b_vram_exp_gb = p_vram_coord * coord_active_routed_gb;
            let b_ram_gb = p_ram_coord * coord_active_routed_gb;
            let b_nvme_gb = p_nvme_coord * coord_active_routed_gb;

            let c_star = (*moe_cache_cpu_share as f64).clamp(0.0, 0.85);
            let t_vram_non_exp_ms = (b_vram_non_exp_gb / coord_gpu_bw) * 1000.0;
            let t_gpu_ms = (b_vram_exp_gb / coord_gpu_bw) * 1000.0;
            let t_ram_cpu_ms = ram_tier_time_ms(
                b_ram_gb,
                c_star,
                primary.ram_gemv_gbps,
                primary.pcie_eff_gbps,
                primary.ram_peak_gbps,
            );
            let t_nvme_ms = if b_nvme_gb > 0.0 {
                (b_nvme_gb / nvme_dio_gbps) * 1000.0
            } else {
                0.0
            };

            // Oflo v8 true 3-tier overlap: GPU hot experts, Zero-PCIe-Bounce Zen 5 DDR5 compute,
            // and async Win11 IoRing NVMe lookahead execute concurrently (`max(t_gpu, t_ram_cpu, t_nvme)`).
            let t_overlapped_moe_ms = t_gpu_ms.max(t_ram_cpu_ms).max(t_nvme_ms);
            let has_cpu_misses = (p_ram_coord + p_nvme_coord) > 1e-6;
            let t_overhead_ms = (coord_l as f64)
                * (OFLO_V8_GRAPH_LAUNCH_MS_PER_LAYER
                    + if has_cpu_misses {
                        OFLO_V8_MAILBOX_WAKE_MS_PER_LAYER
                    } else {
                        0.0
                    });
            let t_engram_ms = engram_exposed_latency_ms(
                geom,
                1,
                nvme_dio_gbps,
                t_vram_non_exp_ms + t_overlapped_moe_ms,
                true,
            );

            let t_1tok = (t_vram_non_exp_ms
                + t_overlapped_moe_ms
                + t_overhead_ms
                + t_remote_non_exp_ms
                + t_remote_exp_ms
                + t_comm_ms
                + t_engram_ms)
                .max(0.1);
            let decode_tps = 1000.0 / t_1tok;

            let decode_mtp_tps = if geom.has_mtp_tensors {
                let alpha = calibrated_spec_alpha
                    .filter(|a| a.is_finite() && (0.10..=0.95).contains(a))
                    .unwrap_or(MTP_DEFAULT_ALPHA);
                let u_ratio = u_eff_ratio(geom, MTP_DEFAULT_K, DEFAULT_LOCALITY_ETA);
                let e_tok = expected_tokens_per_step(MTP_DEFAULT_K, alpha);
                let t_mtp = (t_vram_non_exp_ms
                    + t_overlapped_moe_ms * u_ratio
                    + t_overhead_ms
                    + t_remote_non_exp_ms
                    + t_remote_exp_ms * u_ratio
                    + t_comm_ms
                    + t_engram_ms
                    + MTP_DRAFT_HEAD_OVERHEAD_MS)
                    .max(0.1);
                (e_tok * 1000.0) / t_mtp
            } else {
                let alpha = calibrated_spec_alpha
                    .filter(|a| a.is_finite() && (0.05..=0.90).contains(a))
                    .unwrap_or(0.42);
                let ngram_k = 4usize;
                let u_ratio = u_eff_ratio(geom, ngram_k, DEFAULT_LOCALITY_ETA);
                let e_tok = expected_tokens_per_step(ngram_k, alpha);
                let t_spec = (t_vram_non_exp_ms
                    + t_overlapped_moe_ms * u_ratio
                    + t_overhead_ms
                    + t_remote_non_exp_ms
                    + t_remote_exp_ms * u_ratio
                    + t_comm_ms
                    + t_engram_ms)
                    .max(0.1);
                ((e_tok * 1000.0) / t_spec).max(decode_tps)
            };

            let bottleneck = if t_nvme_ms >= t_ram_cpu_ms
                && t_nvme_ms >= t_gpu_ms
                && t_nvme_ms > 0.0
            {
                "nvme-ioring"
            } else if t_ram_cpu_ms >= t_gpu_ms && t_ram_cpu_ms > 0.0 {
                "ddr5-avx512-pcie"
            } else if t_comm_ms > (t_vram_non_exp_ms + t_gpu_ms) {
                "oflo-rpc-1hop"
            } else {
                "vram-bandwidth"
            };

            StepEval {
                decode_tps,
                decode_mtp_tps,
                vram_hit: eff_vram_hit,
                ram_hit: eff_ram_hit,
                nvme_miss: eff_nvme_miss,
                nvme_mb_per_tok: b_nvme_gb * 1000.0,
                ram_mb_per_tok: b_ram_gb * 1000.0,
                pcie_mb_per_tok: ((1.0 - c_star) * b_ram_gb + b_nvme_gb) * 1000.0,
                bottleneck,
            }
        }
        StrataOffloadDirective::DenseFfnTiered { .. } => evaluate_decode_at_skew(
            geom,
            primary,
            remote_peers,
            offload,
            coord_layers,
            embd_offloaded_to_rpc0,
            zipf_s,
            calibrated_nvme_dio_gbps,
            calibrated_spec_alpha,
        ),
    }
}

/// Closed-form Oflo v8 Roofline predictor featuring 3-tier concurrent overlap
/// (`max(t_gpu, t_ram_cpu, t_nvme)`), 4 us cached GPU<->CPU mailbox wake, and 1-hop `oflo-rpc`
/// (`OFRP`) framing. Preserves [`forecast_strata_plan`] untouched for legacy `b13642` parity.
pub fn forecast_oflo_v8_plan(
    geom: &StrataModelGeometry,
    primary: &TopologyNode,
    remote_peers: &[(&TopologyNode, u32)],
    offload: &StrataOffloadDirective,
    coord_layers: u32,
    embd_offloaded_to_rpc0: bool,
    calibration: Option<&StrataCalibrationEntry>,
) -> StrataForecast {
    let legacy = forecast_strata_plan(
        geom,
        primary,
        remote_peers,
        offload,
        coord_layers,
        embd_offloaded_to_rpc0,
        calibration,
    );
    let zipf_s = legacy.zipf_exponent_used;
    let cal_nvme_dio = calibration
        .and_then(|c| c.measured_nvme_dio_gbps.or(c.measured_nvme_qd16_gbps))
        .filter(|v| v.is_finite() && *v > 0.1);
    let cal_spec_alpha = calibration
        .and_then(|c| c.measured_spec_accept_rate)
        .filter(|v| v.is_finite() && (0.05..=0.95).contains(v));

    let main_eval = evaluate_oflo_v8_decode_at_skew(
        geom,
        primary,
        remote_peers,
        offload,
        coord_layers,
        embd_offloaded_to_rpc0,
        zipf_s,
        cal_nvme_dio,
        cal_spec_alpha,
    );
    let floor_eval = evaluate_oflo_v8_decode_at_skew(
        geom,
        primary,
        remote_peers,
        offload,
        coord_layers,
        embd_offloaded_to_rpc0,
        0.0,
        cal_nvme_dio,
        cal_spec_alpha,
    );

    let (decode_tok_per_sec, provenance) = match calibration {
        Some(cal) if cal.sample_count >= 3 && cal.ewma_decode_tps > 0.0 => {
            (cal.ewma_decode_tps, "calibrated".to_string())
        }
        _ => (main_eval.decode_tps, "modeled-oflo-v8".to_string()),
    };

    StrataForecast {
        decode_tok_per_sec,
        decode_tok_per_sec_mtp: main_eval.decode_mtp_tps,
        decode_tok_per_sec_uniform_floor: floor_eval.decode_tps,
        prefill_tok_per_sec_2k: legacy.prefill_tok_per_sec_2k,
        ttft_2k_ms: legacy.ttft_2k_ms,
        expected_vram_hit_rate: main_eval.vram_hit,
        expected_ram_hit_rate: main_eval.ram_hit,
        expected_nvme_miss_rate: main_eval.nvme_miss,
        nvme_mb_per_tok: main_eval.nvme_mb_per_tok,
        ram_mb_per_tok: main_eval.ram_mb_per_tok,
        pcie_mb_per_tok: main_eval.pcie_mb_per_tok,
        bottleneck_tier: main_eval.bottleneck.to_string(),
        zipf_exponent_used: zipf_s,
        provenance,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strata::envelope::hardware_preset_cluster_server24_host16;
    use crate::strata::geometry::preset_deepseek_v4_1_flash_ud_iq2_xxs;

    #[test]
    fn oflo_v8_roofline_3tier_overlap_and_1hop_rpc_beats_legacy_additive() {
        let geom = StrataModelGeometry::from_moe_model_profile(
            &preset_deepseek_v4_1_flash_ud_iq2_xxs(),
        );
        let topo = hardware_preset_cluster_server24_host16();
        let primary = &topo.nodes[0];
        let peer = &topo.nodes[1];
        let offload = StrataOffloadDirective::MoeTiered {
            all_cpu_moe: false,
            n_cpu_moe_layers: 32,
            moe_cache_mib: 12_288,
            per_device_cache_mib: Some(vec![12_288, 0]),
            effective_coord_cache_mib: 12_288,
            moe_cache_cpu_share: 0.54,
            use_cuda_mailbox: true,
        };
        let coord_layers = geom.total_layers.saturating_sub(8);
        let remote = [(peer, 8u32)];

        let legacy = forecast_strata_plan(&geom, primary, &remote, &offload, coord_layers, false, None);
        let v8 = forecast_oflo_v8_plan(&geom, primary, &remote, &offload, coord_layers, false, None);

        assert_eq!(v8.provenance, "modeled-oflo-v8");
        assert!(
            v8.decode_tok_per_sec > legacy.decode_tok_per_sec,
            "v8 3-tier overlap ({:.2}) should exceed legacy additive ({:.2})",
            v8.decode_tok_per_sec,
            legacy.decode_tok_per_sec
        );
        assert!(v8.decode_tok_per_sec_uniform_floor > legacy.decode_tok_per_sec_uniform_floor);
    }
}
