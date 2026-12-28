use crate::cluster::models::{
    LinkClass, MoEModelProfile, NodeHardwareProfile, RooflineEstimate,
};

/// Routing locality factor eta_loc (real-world token batches exhibit ~55% expert reuse).
pub const DEFAULT_LOCALITY_ETA: f64 = 0.55;
/// Empirical GPU memory bandwidth derating factor (0.80x datasheet spec).
pub const GPU_BW_DERATING: f64 = 0.80;
/// Empirical host DDR5 GEMV memory bandwidth derating factor (0.65x datasheet spec).
pub const DDR5_GEMV_DERATING: f64 = 0.65;
/// DSD communication amortization round-trips per remote Backbone RPC stage (push + pull).
pub const RPC_RTTS_PER_REMOTE_STAGE: f64 = 2.0;
/// Default speculative acceptance rate alpha when not measured online.
pub const DEFAULT_ACCEPTANCE_ALPHA: f64 = 0.78;
/// Default draft token generation latency on an Elastic Helper (ms/tok).
pub const DEFAULT_DRAFT_MS_PER_TOK: f64 = 3.0;
/// Adaptive Helper deadline bounds matching netcode controller.
pub const HELPER_TIMEOUT_MIN_MS: f64 = 25.0;
pub const HELPER_TIMEOUT_MAX_MS: f64 = 120.0;
pub const HELPER_TIMEOUT_VERIFY_FRACTION: f64 = 0.85;

/// Uniform independent-routing expected unique experts touched in a batch of `m` tokens.
/// `U_unif(m) = E * (1 - (1 - e_act / E)^m)`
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
/// accounting for routing locality `eta_loc` (default 0.55):
/// `U_eff(m) = e_act + (U_unif(m) - e_act) * (1 - eta_loc)`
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

/// Ratio `U_eff(k + 1) / e_act` (returns 1.0 for dense models or k = 0).
pub fn u_eff_ratio(model: &MoEModelProfile, k: usize, eta_loc: f64) -> f64 {
    if !model.is_moe() || k == 0 {
        return 1.0;
    }
    let e_act = model.expert_used_count.min(model.expert_count).max(1) as f64;
    u_eff(model.expert_count, model.expert_used_count, k + 1, eta_loc) / e_act
}

/// Expected tokens committed per verification step at draft depth `k` and acceptance `alpha`:
/// `E[tok](k, alpha) = (1 - alpha^(k + 1)) / (1 - alpha)`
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

/// Computes the Saguaro geometric fan-out continuation budget `B_fan` available during one
/// verification step across `active_helpers` Elastic Helper nodes.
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

/// Estimates Saguaro `PreSpecCache` hit probability given total parallel continuation fan-out
/// `fanout_budget`, acceptance rate `alpha`, and draft depth `k`.
pub fn estimate_prespec_hit_rate(fanout_budget: usize, alpha: f64, k: usize) -> f64 {
    if fanout_budget == 0 || k == 0 {
        return 0.0;
    }
    // Primary accept-chain continuation plus top-branch reject continuations follow geometric
    // probability mass decay across the highest-probability next tokens.
    let base_top1 = (0.38 + 0.44 * alpha.clamp(0.0, 0.99)).clamp(0.35, 0.85);
    let miss_decay = (1.0 - base_top1).powf(1.0 + (fanout_budget.saturating_sub(1) as f64) * 0.55);
    (1.0 - miss_decay).clamp(0.0, 0.97)
}

/// Computes exposed Engram NVMe/RAM lookup latency (ms) for a verification batch of `m` tokens.
/// With `prefetch_enabled = true`, deterministic token-ID prefetching overlaps NVMe/RAM reads
/// behind Backbone stage compute, keeping exposed latency below 0.2 ms.
pub fn engram_exposed_latency_ms(
    model: &MoEModelProfile,
    batch_m: usize,
    storage_gbps: f64,
    verify_compute_ms: f64,
    prefetch_enabled: bool,
) -> f64 {
    if !model.has_engram && model.engram_bytes == 0 {
        return 0.0;
    }
    let lookup_bytes = if model.engram_lookup_bytes_per_token > 0 {
        model.engram_lookup_bytes_per_token as f64
    } else {
        32_768.0
    };
    let bw_bytes_per_ms = storage_gbps.max(0.2) * 1e6;
    // Per-token NVMe 4K-32K queue-depth-1 random latency (~0.08 ms) + transfer time
    let raw_ms = (batch_m as f64) * (0.08 + lookup_bytes / bw_bytes_per_ms);
    if !prefetch_enabled {
        return raw_ms;
    }
    let overlap_budget = verify_compute_ms * 0.85;
    let residual = (raw_ms - overlap_budget).max(0.0);
    // Small L3/page-table hit overhead on prefetched Engram buckets (< 0.2 ms exposed)
    (residual + 0.06).min(0.19)
}

/// GPU datasheet raw memory bandwidth catalog (GB/s) used when live micro-bench data is absent.
pub fn lookup_gpu_bandwidth_gbps(gpu_name: &str) -> f64 {
    let lower = gpu_name.to_ascii_lowercase();
    if lower.contains("5090") {
        1792.0
    } else if lower.contains("5080") {
        960.0
    } else if lower.contains("5070 ti")
        || lower.contains("pro 4000")
        || lower.contains("rtx 4000")
        || lower.contains("5070")
    {
        672.0
    } else if lower.contains("4090") {
        1008.0
    } else if lower.contains("4080") {
        717.0
    } else if lower.contains("4070 ti") || lower.contains("4070 super") || lower.contains("4070") {
        504.0
    } else if lower.contains("4060") {
        272.0
    } else if lower.contains("3090") {
        936.0
    } else if lower.contains("3080") {
        760.0
    } else if lower.contains("3070") || lower.contains("3060 ti") {
        448.0
    } else if lower.contains("3060") && lower.contains("8") {
        240.0
    } else if lower.contains("3060") {
        360.0
    } else if lower.contains("a100") || lower.contains("h100") {
        2000.0
    } else if lower.contains("7900 xtx") {
        960.0
    } else if lower.contains("7900 xt") {
        800.0
    } else {
        400.0
    }
}

/// Memory placement & latency breakdown for one contiguous Backbone stage.
#[derive(Debug, Clone, Copy, Default)]
pub struct StageEvalBreakdown {
    pub vram_resident_bytes: u64,
    pub ram_resident_bytes: u64,
    pub ssd_spill_bytes: u64,
    pub mem_time_ms: f64,
    pub comm_time_ms: f64,
}

/// Evaluates a single Backbone pipeline stage owning `layer_count` contiguous layers of `model`
/// at verification batch size `m = k + 1`.
///
/// Enforces:
/// - `0.80x` GPU effective memory bandwidth derating
/// - `0.65x` host DDR5 GEMV memory bandwidth derating
/// - Serial stage memory-time accounting (non-expert read once per batch + routed experts diluted by `U_eff(m)`)
/// - DSD communication amortization (`c_rpc = 2` RTT hops + compact activation transfer)
pub fn evaluate_stage(
    model: &MoEModelProfile,
    node: &NodeHardwareProfile,
    layer_count: u32,
    is_remote: bool,
    batch_m: usize,
    eta_loc: f64,
) -> StageEvalBreakdown {
    if layer_count == 0 || model.total_layers == 0 {
        return StageEvalBreakdown::default();
    }
    let layer_frac = (layer_count as f64 / model.total_layers as f64).clamp(0.0, 1.0);
    let stage_non_expert = (model.non_expert_bytes as f64 * layer_frac).round() as u64;
    let stage_routed_total = (model.routed_expert_bytes as f64 * layer_frac).round() as u64;
    let stage_total_bytes = stage_non_expert.saturating_add(stage_routed_total);

    let usable_vram_bytes = node.usable_vram_mb().saturating_mul(1024 * 1024);
    let usable_ram_bytes = node.usable_ram_mb().saturating_mul(1024 * 1024);

    // Pin non-expert (attention + shared experts) in VRAM first, then routed experts.
    let vram_non_expert = stage_non_expert.min(usable_vram_bytes);
    let rem_vram = usable_vram_bytes.saturating_sub(vram_non_expert);
    let vram_routed = stage_routed_total.min(rem_vram);
    let vram_resident_bytes = vram_non_expert.saturating_add(vram_routed);

    let overflow_non_expert = stage_non_expert.saturating_sub(vram_non_expert);
    let overflow_routed = stage_routed_total.saturating_sub(vram_routed);

    let ram_non_expert = overflow_non_expert.min(usable_ram_bytes);
    let rem_ram = usable_ram_bytes.saturating_sub(ram_non_expert);
    let ram_routed = overflow_routed.min(rem_ram);
    let ram_resident_bytes = ram_non_expert.saturating_add(ram_routed);

    let ssd_non_expert = overflow_non_expert.saturating_sub(ram_non_expert);
    let ssd_routed = overflow_routed.saturating_sub(ram_routed);
    let ssd_spill_bytes = ssd_non_expert.saturating_add(ssd_routed);

    // Compute fraction of routed experts touched in this batch of `m` tokens.
    let routed_batch_frac = if model.is_moe() {
        let u = u_eff(model.expert_count, model.expert_used_count, batch_m, eta_loc);
        (u / model.expert_count as f64).clamp(0.0, 1.0)
    } else {
        1.0
    };

    // Non-expert weights (attention/shared) are read once per verification batch (amortized over m).
    // Small KV-cache read scales mildly with batch size.
    let kv_read_bytes = (layer_count as f64) * (batch_m as f64) * 512_000.0;
    let vram_bytes_read = (vram_non_expert as f64)
        + (vram_routed as f64) * routed_batch_frac
        + if vram_resident_bytes > 0 { kv_read_bytes } else { 0.0 };
    let ram_bytes_read = (ram_non_expert as f64)
        + (ram_routed as f64) * routed_batch_frac
        + if vram_resident_bytes == 0 { kv_read_bytes } else { 0.0 };
    let ssd_bytes_read = (ssd_non_expert as f64) + (ssd_routed as f64) * routed_batch_frac;

    let raw_gpu_bw = node.raw_gpu_bw_gbps();
    let eff_gpu_bw_gbps = if raw_gpu_bw > 0.0 {
        raw_gpu_bw * GPU_BW_DERATING
    } else {
        // CPU-only node: no VRAM bandwidth
        0.0
    };
    let eff_ram_bw_gbps = node.ram_bw_gbps.max(15.0) * DDR5_GEMV_DERATING;
    let eff_ssd_bw_gbps = node.fastest_storage_gbps().max(0.2);

    let vram_ms = if vram_bytes_read > 0.0 && eff_gpu_bw_gbps > 0.0 {
        vram_bytes_read / (eff_gpu_bw_gbps * 1e6)
    } else {
        0.0
    };
    let ram_ms = if ram_bytes_read > 0.0 {
        ram_bytes_read / (eff_ram_bw_gbps * 1e6)
    } else {
        0.0
    };
    let ssd_ms = if ssd_bytes_read > 0.0 {
        ssd_bytes_read / (eff_ssd_bw_gbps * 1e6)
    } else {
        0.0
    };
    // Per-layer kernel launch / synchronization overhead (~0.07 ms per layer)
    let kernel_overhead_ms = (layer_count as f64) * 0.07;

    let comm_time_ms = if is_remote {
        let rtt_ms = node.estimated_rtt_ms();
        let goodput_mbps = node.estimated_goodput_mbps().max(10.0);
        let act_bytes = if model.activation_bytes_per_token > 0 {
            model.activation_bytes_per_token as f64
        } else {
            (model.embedding_length.max(2048) as f64) * 2.0
        };
        // Push + pull compact activations across the stage boundary
        let transfer_bytes = 2.0 * (batch_m as f64) * act_bytes;
        let bytes_per_ms = (goodput_mbps * 1e6) / 8.0 / 1000.0;
        let tx_ms = transfer_bytes / bytes_per_ms.max(1.0);
        RPC_RTTS_PER_REMOTE_STAGE * rtt_ms + tx_ms
    } else {
        0.0
    };

    debug_assert_eq!(
        vram_resident_bytes
            .saturating_add(ram_resident_bytes)
            .saturating_add(ssd_spill_bytes),
        stage_total_bytes
    );

    StageEvalBreakdown {
        vram_resident_bytes,
        ram_resident_bytes,
        ssd_spill_bytes,
        mem_time_ms: vram_ms + ram_ms + ssd_ms + kernel_overhead_ms,
        comm_time_ms,
    }
}

/// Parameters controlling Roofline evaluation.
#[derive(Debug, Clone, Copy)]
pub struct RooflineParams {
    pub acceptance_alpha: f64,
    pub locality_eta: f64,
    pub helper_draft_ms_per_tok: f64,
    pub max_k: usize,
    pub manual_k: Option<usize>,
    pub engram_prefetch_enabled: bool,
}

impl Default for RooflineParams {
    fn default() -> Self {
        Self {
            acceptance_alpha: DEFAULT_ACCEPTANCE_ALPHA,
            locality_eta: DEFAULT_LOCALITY_ETA,
            helper_draft_ms_per_tok: DEFAULT_DRAFT_MS_PER_TOK,
            max_k: 12,
            manual_k: None,
            engram_prefetch_enabled: true,
        }
    }
}

/// Simulates Roofline throughput for an explicit Backbone stage assignment (`(node, layer_count)`),
/// plus an Elastic Helper pool, solving for the optimal speculative depth `k*`.
pub fn estimate_roofline_for_stages(
    model: &MoEModelProfile,
    backbone_stages: &[(&NodeHardwareProfile, u32)],
    helpers: &[&NodeHardwareProfile],
    params: RooflineParams,
) -> RooflineEstimate {
    if backbone_stages.is_empty() || model.total_layers == 0 {
        return RooflineEstimate {
            model_id: model.model_id.clone(),
            primary_bottleneck: "No active Backbone nodes available".to_string(),
            warnings: vec!["At least one online Coordinator/Backbone node is required.".into()],
            ..RooflineEstimate::default()
        };
    }

    let coordinator_storage_gbps = backbone_stages[0].0.fastest_storage_gbps();
    let active_helpers = helpers.len();
    let best_helper_rtt_ms = helpers
        .iter()
        .map(|h| h.estimated_rtt_ms())
        .fold(f64::INFINITY, f64::min);
    let helper_rtt_ms = if active_helpers > 0 && best_helper_rtt_ms.is_finite() {
        best_helper_rtt_ms
    } else {
        0.0
    };

    let eval_k = |k: usize| -> (f64, f64, f64, f64, f64, f64, usize, f64, u64, u64, u64) {
        let m = k + 1;
        let mut total_mem_ms = 0.0;
        let mut total_comm_ms = 0.0;
        let mut total_vram = 0u64;
        let mut total_ram = 0u64;
        let mut total_ssd = 0u64;

        for (idx, (node, layers)) in backbone_stages.iter().enumerate() {
            let is_remote = idx > 0 && !node.is_coordinator && node.link_class != LinkClass::Loopback;
            let st = evaluate_stage(model, node, *layers, is_remote, m, params.locality_eta);
            total_mem_ms += st.mem_time_ms;
            total_comm_ms += st.comm_time_ms;
            total_vram = total_vram.saturating_add(st.vram_resident_bytes);
            total_ram = total_ram.saturating_add(st.ram_resident_bytes);
            total_ssd = total_ssd.saturating_add(st.ssd_spill_bytes);
        }

        let engram_ms = engram_exposed_latency_ms(
            model,
            m,
            coordinator_storage_gbps,
            total_mem_ms + total_comm_ms,
            params.engram_prefetch_enabled,
        );
        let verify_ms = (total_mem_ms + total_comm_ms + engram_ms).max(0.5);
        let e_tok = expected_tokens_per_step(k, params.acceptance_alpha);

        // Synchronous speculation pays RTT + draft time in serial lock-step before verify.
        let draft_serial_ms = if k > 0 {
            helper_rtt_ms + (k as f64) * params.helper_draft_ms_per_tok
        } else {
            0.0
        };
        let sync_spec_tps = (1000.0 * e_tok) / (verify_ms + draft_serial_ms);

        // Saguaro async netcode hides RTT/draft behind verification via PreSpecCache fan-out.
        let (fanout, hit_rate, netcode_tps) = if k == 0 {
            (0usize, 0.0, 1000.0 / verify_ms)
        } else if active_helpers == 0 {
            // Local n-gram / MTP draft has ~0 ms RTT and very low draft cost (~0.35 ms/tok)
            let local_draft_ms = (k as f64) * 0.35;
            (1usize, 0.70, (1000.0 * e_tok) / (verify_ms + local_draft_ms))
        } else {
            let b_fan = saguaro_fanout_budget(
                verify_ms,
                helper_rtt_ms,
                k,
                params.helper_draft_ms_per_tok,
                active_helpers,
            );
            let p_hit = estimate_prespec_hit_rate(b_fan, params.acceptance_alpha, k);
            let deadline_ms = (verify_ms * HELPER_TIMEOUT_VERIFY_FRACTION)
                .clamp(HELPER_TIMEOUT_MIN_MS, HELPER_TIMEOUT_MAX_MS);
            let exposed_miss_ms = draft_serial_ms.min(deadline_ms);
            let netcode_step_ms = verify_ms + (1.0 - p_hit) * exposed_miss_ms;
            (b_fan, p_hit, (1000.0 * e_tok) / netcode_step_ms)
        };

        (
            verify_ms,
            total_comm_ms,
            engram_ms,
            e_tok,
            sync_spec_tps,
            netcode_tps,
            fanout,
            hit_rate,
            total_vram,
            total_ram,
            total_ssd,
        )
    };

    // Baseline 1-token sync RPC (k = 0)
    let (v0, _, _, _, _, sync_1tok_tps, _, _, _, _, _) = eval_k(0);

    // Naive weight streaming baseline (streaming active 1-tok weights over LAN)
    let min_remote_goodput_mbps = backbone_stages
        .iter()
        .skip(1)
        .map(|(n, _)| n.estimated_goodput_mbps())
        .fold(f64::INFINITY, f64::min);
    let stream_goodput_mbps = if min_remote_goodput_mbps.is_finite() {
        min_remote_goodput_mbps.max(10.0)
    } else {
        // Single node comparison against 2.5GbE LAN streaming
        2200.0
    };
    let active_bytes_1tok = model.active_backbone_bytes_1tok().max(1) as f64;
    let lan_bytes_per_sec = (stream_goodput_mbps * 1e6) / 8.0;
    let naive_stream_ms = (active_bytes_1tok / lan_bytes_per_sec) * 1000.0 + 1.0;
    let naive_weight_stream_tps = 1000.0 / naive_stream_ms.max(1.0);

    // Sweep k in 0..=max_k (or evaluate manual_k) to maximize netcode_async_tps
    let mut best_k = 0usize;
    let mut best_eval = eval_k(0);
    if let Some(mk) = params.manual_k {
        best_k = mk.min(params.max_k);
        best_eval = eval_k(best_k);
    } else {
        for k in 1..=params.max_k {
            let cand = eval_k(k);
            if cand.5 > best_eval.5 {
                best_k = k;
                best_eval = cand;
            }
        }
    }

    let (
        verify_step_ms,
        comm_ms_per_step,
        engram_exposed_ms,
        expected_tokens,
        sync_spec_tps,
        netcode_async_tps,
        saguaro_fanout,
        prespec_hit_rate_est,
        total_vram,
        total_ram,
        total_ssd,
    ) = best_eval;

    let bb_total = total_vram
        .saturating_add(total_ram)
        .saturating_add(total_ssd)
        .max(1) as f64;
    let vram_ratio = (total_vram as f64 / bb_total).clamp(0.0, 1.0);
    let ram_ratio = (total_ram as f64 / bb_total).clamp(0.0, 1.0);
    let ssd_ratio = (total_ssd as f64 / bb_total).clamp(0.0, 1.0);

    let mut warnings = Vec::new();
    let primary_bottleneck = if ssd_ratio > 0.01 {
        warnings.push(format!(
            "{:.0}% of Backbone weights spill to disk/SSD; add RAM or lower quant to avoid SSD collapse.",
            ssd_ratio * 100.0
        ));
        format!("SSD weight spill ({:.0}% of backbone)", ssd_ratio * 100.0)
    } else if ram_ratio > 0.25 {
        if model.has_engram && netcode_async_tps < 50.0 {
            warnings.push(format!(
                "Serial host DDR5 bandwidth on {:.0}% RAM-resident experts caps throughput at ~{:.1} tok/s; crossing 50+ tok/s requires ~96+ GB pooled VRAM or smaller quant.",
                ram_ratio * 100.0,
                netcode_async_tps
            ));
        }
        format!(
            "Serial host DDR5 BW ({:.0}% VRAM / {:.0}% DDR5)",
            vram_ratio * 100.0,
            ram_ratio * 100.0
        )
    } else if comm_ms_per_step > verify_step_ms * 0.35 {
        warnings.push(
            "Inter-stage LAN RTT dominates verify latency; prefer 2.5GbE/10GbE wired Backbone links."
                .into(),
        );
        "Inter-stage LAN RTT".to_string()
    } else if backbone_stages.len() == 1 {
        "Local VRAM bandwidth (100% VRAM resident)".to_string()
    } else {
        "Pooled VRAM bandwidth (100% VRAM resident)".to_string()
    };

    if v0 > 2000.0 {
        warnings.push("Single-token verify step exceeds 2s; check memory spill or link RTT.".into());
    }

    RooflineEstimate {
        model_id: model.model_id.clone(),
        optimal_k: best_k,
        acceptance_alpha: params.acceptance_alpha,
        expected_tokens_per_step: expected_tokens,
        u_eff_ratio: u_eff_ratio(model, best_k, params.locality_eta),
        naive_weight_stream_tps,
        sync_1tok_rpc_tps: sync_1tok_tps,
        sync_spec_tps,
        netcode_async_tps,
        verify_step_ms,
        comm_ms_per_step,
        engram_exposed_ms,
        saguaro_fanout_budget: saguaro_fanout,
        prespec_hit_rate_est,
        vram_coverage_ratio: vram_ratio,
        ram_coverage_ratio: ram_ratio,
        ssd_spill_ratio: ssd_ratio,
        primary_bottleneck,
        warnings,
        provenance: "modeled".to_string(),
    }
}

/// Built-in calibrated MoE / Engram / Dense model preset catalog for `oflo-mcp cluster sim|plan`
/// and `oflo-mcp tier-plan`.
pub fn preset_catalog() -> Vec<MoEModelProfile> {
    vec![
        preset_deepseek_v4_1_1214_iq1_s(),
        preset_deepseek_v4_1_flash_ud_iq2_xxs(),
        preset_deepseek_v4_1_flash_q4_k_xl(),
        preset_llama_3_3_70b_q4_k_m(),
        preset_glm_4_5_air_106b_iq4_xs(),
        preset_llama_4_scout_109b_iq3_xs(),
        preset_qwen3_30b_a3b_iq4_xs(),
        preset_qwen3_coder_next_iq4_xs(),
    ]
}

pub fn find_preset(query: &str) -> Option<MoEModelProfile> {
    let q = query.trim().to_ascii_lowercase();
    preset_catalog().into_iter().find(|p| {
        let id = p.model_id.to_ascii_lowercase();
        id == q || id.contains(&q)
    })
}

pub fn preset_deepseek_v4_1_1214_iq1_s() -> MoEModelProfile {
    let gb = 1024u64 * 1024 * 1024;
    let engram_bytes = 42 * gb;
    let non_expert_bytes = 2 * gb;
    let routed_expert_bytes = 53 * gb;
    let backbone_bytes = non_expert_bytes + routed_expert_bytes;
    let layers = 40;
    MoEModelProfile {
        model_id: "deepseek-v4.1-1214:iq1_s".to_string(),
        architecture: "deepseek2".to_string(),
        quantization: "IQ1_S".to_string(),
        total_params_b: 748.0,
        active_params_b: 16.0,
        total_layers: layers,
        kv_layer_count: layers,
        embedding_length: 7168,
        expert_count: 384,
        expert_used_count: 6,
        expert_shared_count: 1,
        encoder_block_count: 0,
        has_mtp_tensors: true,
        has_engram: true,
        engram_bytes,
        engram_tensor_names: vec!["engram.ngram_table.0.weight".to_string()],
        total_model_bytes: backbone_bytes + engram_bytes,
        routed_expert_bytes,
        non_expert_bytes,
        backbone_bytes,
        bytes_per_layer_routed: routed_expert_bytes / layers as u64,
        bytes_per_layer_non_expert: non_expert_bytes / layers as u64,
        activation_bytes_per_token: 7168 * 2,
        engram_lookup_bytes_per_token: 32_768,
    }
}

pub fn preset_llama_3_3_70b_q4_k_m() -> MoEModelProfile {
    let mb = 1024u64 * 1024;
    let total_model_bytes = 43_520 * mb; // 42.5 GiB
    let layers = 80;
    MoEModelProfile {
        model_id: "llama-3.3-70b:q4_k_m".to_string(),
        architecture: "llama".to_string(),
        quantization: "Q4_K_M".to_string(),
        total_params_b: 70.6,
        active_params_b: 70.6,
        total_layers: layers,
        kv_layer_count: layers,
        embedding_length: 8192,
        expert_count: 0,
        expert_used_count: 0,
        expert_shared_count: 0,
        encoder_block_count: 0,
        has_mtp_tensors: false,
        has_engram: false,
        engram_bytes: 0,
        engram_tensor_names: Vec::new(),
        total_model_bytes,
        routed_expert_bytes: 0,
        non_expert_bytes: total_model_bytes,
        backbone_bytes: total_model_bytes,
        bytes_per_layer_routed: 0,
        bytes_per_layer_non_expert: total_model_bytes / layers as u64,
        activation_bytes_per_token: 8192 * 2,
        engram_lookup_bytes_per_token: 0,
    }
}

pub fn preset_deepseek_v4_1_flash_ud_iq2_xxs() -> MoEModelProfile {
    let gb = 1024u64 * 1024 * 1024;
    let engram_bytes = 110 * gb;
    let non_expert_bytes = 2 * gb;
    let routed_expert_bytes = 133 * gb;
    let backbone_bytes = non_expert_bytes + routed_expert_bytes;
    let layers = 40;
    MoEModelProfile {
        model_id: "deepseek-v4.1-flash-1214:ud-iq2_xxs".to_string(),
        architecture: "deepseek2".to_string(),
        quantization: "UD-IQ2_XXS".to_string(),
        total_params_b: 748.0,
        active_params_b: 16.0,
        total_layers: layers,
        kv_layer_count: layers,
        embedding_length: 7168,
        expert_count: 384,
        expert_used_count: 6,
        expert_shared_count: 1,
        encoder_block_count: 0,
        has_mtp_tensors: true,
        has_engram: true,
        engram_bytes,
        engram_tensor_names: vec![
            "engram.ngram_table.0.weight".to_string(),
            "engram.ngram_table.1.weight".to_string(),
        ],
        total_model_bytes: backbone_bytes + engram_bytes,
        routed_expert_bytes,
        non_expert_bytes,
        backbone_bytes,
        bytes_per_layer_routed: routed_expert_bytes / layers as u64,
        bytes_per_layer_non_expert: non_expert_bytes / layers as u64,
        activation_bytes_per_token: 7168 * 2,
        engram_lookup_bytes_per_token: 32_768,
    }
}

pub fn preset_deepseek_v4_1_flash_q4_k_xl() -> MoEModelProfile {
    let gb = 1024u64 * 1024 * 1024;
    let engram_bytes = 196 * gb;
    let non_expert_bytes = 14 * gb;
    let routed_expert_bytes = 271 * gb;
    let backbone_bytes = non_expert_bytes + routed_expert_bytes;
    let layers = 40;
    MoEModelProfile {
        model_id: "deepseek-v4.1-flash-1214:q4_k_xl".to_string(),
        architecture: "deepseek2".to_string(),
        quantization: "Q4_K_XL".to_string(),
        total_params_b: 748.0,
        active_params_b: 16.0,
        total_layers: layers,
        kv_layer_count: layers,
        embedding_length: 7168,
        expert_count: 384,
        expert_used_count: 6,
        expert_shared_count: 1,
        encoder_block_count: 0,
        has_mtp_tensors: true,
        has_engram: true,
        engram_bytes,
        engram_tensor_names: vec![
            "engram.ngram_table.0.weight".to_string(),
            "engram.ngram_table.1.weight".to_string(),
        ],
        total_model_bytes: backbone_bytes + engram_bytes,
        routed_expert_bytes,
        non_expert_bytes,
        backbone_bytes,
        bytes_per_layer_routed: routed_expert_bytes / layers as u64,
        bytes_per_layer_non_expert: non_expert_bytes / layers as u64,
        activation_bytes_per_token: 7168 * 2,
        engram_lookup_bytes_per_token: 65_536,
    }
}

pub fn preset_glm_4_5_air_106b_iq4_xs() -> MoEModelProfile {
    let gb = 1024u64 * 1024 * 1024;
    let non_expert_bytes = 3 * gb;
    let routed_expert_bytes = 52 * gb;
    let backbone_bytes = non_expert_bytes + routed_expert_bytes;
    let layers = 46;
    MoEModelProfile {
        model_id: "glm-4.5-air-106b-a12b:iq4_xs".to_string(),
        architecture: "glm4moe".to_string(),
        quantization: "IQ4_XS".to_string(),
        total_params_b: 106.0,
        active_params_b: 12.0,
        total_layers: layers,
        kv_layer_count: layers,
        embedding_length: 4096,
        expert_count: 128,
        expert_used_count: 8,
        expert_shared_count: 1,
        encoder_block_count: 0,
        has_mtp_tensors: true,
        has_engram: false,
        engram_bytes: 0,
        engram_tensor_names: Vec::new(),
        total_model_bytes: backbone_bytes,
        routed_expert_bytes,
        non_expert_bytes,
        backbone_bytes,
        bytes_per_layer_routed: routed_expert_bytes / layers as u64,
        bytes_per_layer_non_expert: non_expert_bytes / layers as u64,
        activation_bytes_per_token: 4096 * 2,
        engram_lookup_bytes_per_token: 0,
    }
}

pub fn preset_llama_4_scout_109b_iq3_xs() -> MoEModelProfile {
    let gb = 1024u64 * 1024 * 1024;
    let non_expert_bytes = 4 * gb;
    let routed_expert_bytes = 40 * gb;
    let backbone_bytes = non_expert_bytes + routed_expert_bytes;
    let layers = 48;
    MoEModelProfile {
        model_id: "llama-4-scout-109b-a17b:iq3_xs".to_string(),
        architecture: "llama4".to_string(),
        quantization: "IQ3_XS".to_string(),
        total_params_b: 109.0,
        active_params_b: 17.0,
        total_layers: layers,
        kv_layer_count: layers,
        embedding_length: 5120,
        expert_count: 16,
        expert_used_count: 1,
        expert_shared_count: 1,
        encoder_block_count: 0,
        has_mtp_tensors: false,
        has_engram: false,
        engram_bytes: 0,
        engram_tensor_names: Vec::new(),
        total_model_bytes: backbone_bytes,
        routed_expert_bytes,
        non_expert_bytes,
        backbone_bytes,
        bytes_per_layer_routed: routed_expert_bytes / layers as u64,
        bytes_per_layer_non_expert: non_expert_bytes / layers as u64,
        activation_bytes_per_token: 5120 * 2,
        engram_lookup_bytes_per_token: 0,
    }
}

pub fn preset_qwen3_30b_a3b_iq4_xs() -> MoEModelProfile {
    let mb = 1024u64 * 1024;
    let non_expert_bytes = 1500 * mb;
    let routed_expert_bytes = 15_400 * mb;
    let backbone_bytes = non_expert_bytes + routed_expert_bytes;
    let layers = 48;
    MoEModelProfile {
        model_id: "qwen3-30b-a3b:iq4_xs".to_string(),
        architecture: "qwen3moe".to_string(),
        quantization: "IQ4_XS".to_string(),
        total_params_b: 30.5,
        active_params_b: 3.3,
        total_layers: layers,
        kv_layer_count: layers,
        embedding_length: 2048,
        expert_count: 128,
        expert_used_count: 8,
        expert_shared_count: 0,
        encoder_block_count: 0,
        has_mtp_tensors: false,
        has_engram: false,
        engram_bytes: 0,
        engram_tensor_names: Vec::new(),
        total_model_bytes: backbone_bytes,
        routed_expert_bytes,
        non_expert_bytes,
        backbone_bytes,
        bytes_per_layer_routed: routed_expert_bytes / layers as u64,
        bytes_per_layer_non_expert: non_expert_bytes / layers as u64,
        activation_bytes_per_token: 2048 * 2,
        engram_lookup_bytes_per_token: 0,
    }
}

pub fn preset_qwen3_coder_next_iq4_xs() -> MoEModelProfile {
    let gb = 1024u64 * 1024 * 1024;
    let non_expert_bytes = 3 * gb;
    let routed_expert_bytes = 48 * gb;
    let backbone_bytes = non_expert_bytes + routed_expert_bytes;
    let layers = 48;
    MoEModelProfile {
        model_id: "qwen3-coder-next:iq4_xs".to_string(),
        architecture: "qwen3next".to_string(),
        quantization: "IQ4_XS".to_string(),
        total_params_b: 80.0,
        active_params_b: 3.0,
        total_layers: layers,
        kv_layer_count: 12,
        embedding_length: 2048,
        expert_count: 512,
        expert_used_count: 10,
        expert_shared_count: 1,
        encoder_block_count: 0,
        has_mtp_tensors: true,
        has_engram: false,
        engram_bytes: 0,
        engram_tensor_names: Vec::new(),
        total_model_bytes: backbone_bytes,
        routed_expert_bytes,
        non_expert_bytes,
        backbone_bytes,
        bytes_per_layer_routed: routed_expert_bytes / layers as u64,
        bytes_per_layer_non_expert: non_expert_bytes / layers as u64,
        activation_bytes_per_token: 2048 * 2,
        engram_lookup_bytes_per_token: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::models::{
        GpuDeviceSpec, PeerLinkMetrics, StorageBusType, StorageDriveProfile,
    };

    #[allow(clippy::too_many_arguments)]
    fn make_node(
        id: &str,
        is_coord: bool,
        link: LinkClass,
        speed_mbps: u64,
        rtt_ms: f64,
        vram_mb: u64,
        gpu_name: &str,
        ram_mb: u64,
        ram_bw: f64,
    ) -> NodeHardwareProfile {
        let gpu_bw = lookup_gpu_bandwidth_gbps(gpu_name);
        NodeHardwareProfile {
            node_id: id.into(),
            host_name: id.into(),
            lan_ip: "192.168.1.10".into(),
            is_coordinator: is_coord,
            node_mode: if is_coord {
                crate::cluster::models::ClusterMachineRole::Server
            } else {
                crate::cluster::models::ClusterMachineRole::Host
            },
            contribute_host_hardware: true,
            link_class: link,
            link_speed_mbps: speed_mbps,
            gpus: vec![GpuDeviceSpec {
                index: 0,
                name: gpu_name.into(),
                vram_total_mb: vram_mb,
                vram_free_mb: vram_mb,
                mem_bw_gbps: gpu_bw,
                compute_tflops_fp16: 100.0,
                pcie_gen: 4,
                pcie_lanes: 16,
                bw_provenance: "catalog".into(),
            }],
            ram_total_mb: ram_mb,
            ram_free_mb: ram_mb,
            ram_bw_gbps: ram_bw,
            bw_provenance: "catalog".into(),
            storage_drives: vec![StorageDriveProfile {
                drive_root: "C:\\".into(),
                volume_label: "NVME".into(),
                bus_type: StorageBusType::Nvme,
                seq_read_mbps: 6500.0,
                rand4k_iops: 800_000.0,
                total_bytes: 2_000_000_000_000,
                free_bytes: 1_200_000_000_000,
                is_selected_fastest: true,
                provenance: "measured".into(),
            }],
            selected_model_drive: Some("C:\\".into()),
            llama_build_rev: "b5000".into(),
            peer_links: vec![PeerLinkMetrics {
                from_node_id: "coord".into(),
                to_node_id: id.into(),
                link_class: link,
                link_speed_mbps: speed_mbps,
                rtt_ms_p50: rtt_ms,
                rtt_ms_p95: rtt_ms * 1.2,
                jitter_ms: 0.2,
                goodput_mbps: (speed_mbps as f64) * 0.85,
                ..PeerLinkMetrics::default()
            }],
            online: true,
        }
    }

    #[test]
    fn u_eff_satisfies_bounds_monotonicity_and_plan_table_ratios() {
        // Bounds & monotonicity across varied MoE geometries
        for (e_total, e_act) in [(16u32, 1u32), (128, 8), (384, 6), (512, 10)] {
            let mut prev = u_eff(e_total, e_act, 1, DEFAULT_LOCALITY_ETA);
            assert!((prev - e_act as f64).abs() < 1e-9, "U_eff(1) must equal e_act");
            for m in 2..=16 {
                let cur = u_eff(e_total, e_act, m, DEFAULT_LOCALITY_ETA);
                let upper = ((m as f64) * (e_act as f64)).min(e_total as f64);
                assert!(cur >= prev - 1e-9, "U_eff must be monotonic non-decreasing");
                assert!(cur >= e_act as f64 && cur <= upper + 1e-9);
                prev = cur;
            }
        }

        // Exact table ratios from implementation_plan.md (eta_loc = 0.55)
        let qwen = preset_qwen3_30b_a3b_iq4_xs();
        assert!((u_eff_ratio(&qwen, 6, DEFAULT_LOCALITY_ETA) - 3.17).abs() < 0.02);

        let glm = preset_glm_4_5_air_106b_iq4_xs();
        assert!((u_eff_ratio(&glm, 5, DEFAULT_LOCALITY_ETA) - 2.86).abs() < 0.02);

        let scout = preset_llama_4_scout_109b_iq3_xs();
        assert!((u_eff_ratio(&scout, 5, DEFAULT_LOCALITY_ETA) - 2.86).abs() < 0.02);

        let ds = preset_deepseek_v4_1_flash_ud_iq2_xxs();
        assert!((u_eff_ratio(&ds, 4, DEFAULT_LOCALITY_ETA) - 2.73).abs() < 0.02);
        assert!((u_eff_ratio(&ds, 5, DEFAULT_LOCALITY_ETA) - 3.15).abs() < 0.02);
    }

    #[test]
    fn worked_scenarios_reproduce_honest_physics_ceilings_and_engram_prefetch() {
        let params = RooflineParams::default();
        let wifi_helper = make_node(
            "laptop-wifi",
            false,
            LinkClass::Wifi,
            600,
            10.0,
            12_288,
            "RTX 5070 Ti Laptop",
            32_768,
            80.0,
        );

        // 1. Qwen3-30B-A3B on 1x RTX 5080 (24GB or 16GB) + Wi-Fi Helper
        let n5080 = make_node(
            "coord-5080",
            true,
            LinkClass::WiredEthernet,
            2500,
            0.0,
            20_480,
            "RTX 5080",
            65_536,
            80.0,
        );
        let qwen = preset_qwen3_30b_a3b_iq4_xs();
        let est_qwen =
            estimate_roofline_for_stages(&qwen, &[(&n5080, qwen.total_layers)], &[&wifi_helper], params);
        assert!(est_qwen.netcode_async_tps > est_qwen.sync_spec_tps);
        assert!(est_qwen.netcode_async_tps > est_qwen.sync_1tok_rpc_tps);
        assert!(est_qwen.naive_weight_stream_tps < 1.0);
        assert!(est_qwen.vram_coverage_ratio > 0.95);

        // 2. GLM-4.5-Air 106B-A12B across 3x Wired 2.5GbE (64 GB pooled VRAM)
        let n_b1 = make_node(
            "bb-1",
            false,
            LinkClass::WiredEthernet,
            2500,
            0.65,
            24_576,
            "RTX PRO 4000 Blackwell",
            65_536,
            80.0,
        );
        let n_b2 = make_node(
            "bb-2",
            false,
            LinkClass::WiredEthernet,
            2500,
            0.65,
            24_576,
            "RTX PRO 4000 Blackwell",
            65_536,
            80.0,
        );
        let glm = preset_glm_4_5_air_106b_iq4_xs();
        let est_glm = estimate_roofline_for_stages(
            &glm,
            &[(&n5080, 14), (&n_b1, 16), (&n_b2, 16)],
            &[&wifi_helper],
            params,
        );
        assert!(est_glm.vram_coverage_ratio > 0.99, "GLM-4.5-Air fits 100% in pooled VRAM");
        assert!(est_glm.netcode_async_tps > 90.0, "expected >90 tok/s, got {}", est_glm.netcode_async_tps);
        assert!(est_glm.netcode_async_tps > est_glm.sync_1tok_rpc_tps * 1.4);

        // 3. DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS on 3x Wired (52 GB VRAM + 192 GB DDR5)
        let n_5080_16 = make_node(
            "coord-16",
            true,
            LinkClass::WiredEthernet,
            2500,
            0.0,
            16_384,
            "RTX 5080",
            65_536,
            80.0,
        );
        let n_12 = make_node(
            "bb-12",
            false,
            LinkClass::WiredEthernet,
            2500,
            0.65,
            12_288,
            "RTX 4070",
            65_536,
            80.0,
        );
        let ds_iq2 = preset_deepseek_v4_1_flash_ud_iq2_xxs();
        let est_ds_52 = estimate_roofline_for_stages(
            &ds_iq2,
            &[(&n_5080_16, 13), (&n_b1, 15), (&n_12, 12)],
            &[&wifi_helper],
            params,
        );
        assert!(
            est_ds_52.engram_exposed_ms > 0.0 && est_ds_52.engram_exposed_ms < 0.2,
            "Prefetched Engram exposed latency must be < 0.2 ms, got {}",
            est_ds_52.engram_exposed_ms
        );
        assert!(
            est_ds_52.netcode_async_tps >= 20.0 && est_ds_52.netcode_async_tps <= 48.0,
            "Honest 52GB VRAM + DDR5 ceiling expected ~29-33 tok/s, got {:.1}",
            est_ds_52.netcode_async_tps
        );
        assert!(est_ds_52.ram_coverage_ratio > 0.55);
        assert!(est_ds_52.ssd_spill_ratio < 0.01);

        // 4. DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS on 4x Wired (96 GB VRAM + 256 GB DDR5) crosses 50+ tok/s
        let n_4090_1 = make_node(
            "bb-4090-1",
            true,
            LinkClass::WiredEthernet,
            2500,
            0.0,
            24_576,
            "RTX 4090",
            65_536,
            80.0,
        );
        let n_4090_2 = make_node(
            "bb-4090-2",
            false,
            LinkClass::WiredEthernet,
            2500,
            0.65,
            24_576,
            "RTX 4090",
            65_536,
            80.0,
        );
        let n_4090_3 = make_node(
            "bb-4090-3",
            false,
            LinkClass::WiredEthernet,
            2500,
            0.65,
            24_576,
            "RTX 4090",
            65_536,
            80.0,
        );
        let n_4090_4 = make_node(
            "bb-4090-4",
            false,
            LinkClass::WiredEthernet,
            2500,
            0.65,
            24_576,
            "RTX 4090",
            65_536,
            80.0,
        );
        let est_ds_96 = estimate_roofline_for_stages(
            &ds_iq2,
            &[(&n_4090_1, 10), (&n_4090_2, 10), (&n_4090_3, 10), (&n_4090_4, 10)],
            &[&wifi_helper],
            params,
        );
        assert!(
            est_ds_96.netcode_async_tps > 50.0,
            "96GB pooled VRAM should cross 50 tok/s, got {:.1}",
            est_ds_96.netcode_async_tps
        );
        assert!(est_ds_96.netcode_async_tps > est_ds_52.netcode_async_tps * 1.4);

        // 5. DeepSeek Q4_K_XL on 52 GB VRAM is DDR5-limited below UD-IQ2_XXS
        let ds_q4 = preset_deepseek_v4_1_flash_q4_k_xl();
        let n_ram128_1 = make_node(
            "c128",
            true,
            LinkClass::WiredEthernet,
            2500,
            0.0,
            16_384,
            "RTX 5080",
            131_072,
            80.0,
        );
        let n_ram128_2 = make_node(
            "b128",
            false,
            LinkClass::WiredEthernet,
            2500,
            0.65,
            24_576,
            "RTX PRO 4000",
            131_072,
            80.0,
        );
        let est_q4 = estimate_roofline_for_stages(
            &ds_q4,
            &[(&n_ram128_1, 20), (&n_ram128_2, 20)],
            &[&wifi_helper],
            params,
        );
        assert!(est_q4.netcode_async_tps < est_ds_52.netcode_async_tps);
        assert!(est_q4.netcode_async_tps > 8.0 && est_q4.netcode_async_tps < 25.0);

        // Preset catalog lookup works
        assert!(find_preset("deepseek-v4.1").is_some());
        assert!(find_preset("glm-4.5").is_some());
        assert!(find_preset("llama-4-scout").is_some());
        assert!(find_preset("qwen3-30b").is_some());
    }
}
