use crate::cluster::models::{
    ClusterConfig, ClusterMachineRole, ClusterNodeRole, ClusterPeerOverride,
    ClusterTrainParticipant, ClusterTrainSyncStrategy, ClusterTrainingPlan, DriveSelectionResult,
    ElasticCapability, FastestDrivePolicy, LinkClass, MoEModelProfile, NodeHardwareProfile,
    NodePlacementAssignment, PlacementPlan, StorageDriveProfile, TensorOverrideRule,
};
use crate::cluster::roofline::{
    estimate_roofline_for_stages, evaluate_stage, RooflineParams, DEFAULT_LOCALITY_ETA,
};
use std::cmp::Ordering;
use std::time::Instant;
use uuid::Uuid;

/// Ranks storage drives on the main Server (Coordinator) PC fastest-first:
/// Bus type (`Nvme > SataSsd > Unknown > Hdd`), then sequential read MB/s, then random 4K IOPS.
pub fn rank_drives_fastest_first(drives: &[StorageDriveProfile]) -> Vec<StorageDriveProfile> {
    let mut ranked = drives.to_vec();
    ranked.sort_by(|a, b| {
        b.bus_type
            .rank()
            .cmp(&a.bus_type.rank())
            .then_with(|| {
                b.seq_read_mbps
                    .partial_cmp(&a.seq_read_mbps)
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| {
                b.rand4k_iops
                    .partial_cmp(&a.rand4k_iops)
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| b.free_bytes.cmp(&a.free_bytes))
            .then_with(|| a.drive_root.cmp(&b.drive_root))
    });
    for (idx, d) in ranked.iter_mut().enumerate() {
        d.is_selected_fastest = idx == 0;
    }
    ranked
}

/// Selects the active model & Engram storage drive on the main Server (Coordinator) PC.
///
/// Invariant #3: Under `FastestDrivePolicy::Auto`, Oflo always selects the fastest eligible drive
/// when it has enough free space. If the fastest drive lacks capacity, Oflo NEVER silently routes
/// from a slow drive — it emits an explicit `low_space_advisory` warning with concrete GB figures.
pub fn select_coordinator_drive(
    drives: &[StorageDriveProfile],
    required_bytes: u64,
    policy: &FastestDrivePolicy,
) -> DriveSelectionResult {
    let ranked = rank_drives_fastest_first(drives);
    if ranked.is_empty() {
        return DriveSelectionResult {
            selected_drive_root: None,
            policy_used: policy.clone(),
            required_bytes,
            available_bytes: 0,
            is_fastest_drive: false,
            low_space_advisory: Some(
                "No fixed local drives profiled on Main Server PC; run storage probe before staging."
                    .to_string(),
            ),
        };
    }

    let fastest = &ranked[0];
    let req_gb = required_bytes as f64 / (1024.0 * 1024.0 * 1024.0);

    match policy {
        FastestDrivePolicy::Auto => {
            if fastest.free_bytes >= required_bytes {
                DriveSelectionResult {
                    selected_drive_root: Some(fastest.drive_root.clone()),
                    policy_used: FastestDrivePolicy::Auto,
                    required_bytes,
                    available_bytes: fastest.free_bytes,
                    is_fastest_drive: true,
                    low_space_advisory: None,
                }
            } else {
                let fastest_free_gb = fastest.free_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                if let Some(fallback) = ranked.iter().skip(1).find(|d| d.free_bytes >= required_bytes)
                {
                    let fb_free_gb = fallback.free_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                    DriveSelectionResult {
                        selected_drive_root: Some(fallback.drive_root.clone()),
                        policy_used: FastestDrivePolicy::Auto,
                        required_bytes,
                        available_bytes: fallback.free_bytes,
                        is_fastest_drive: false,
                        low_space_advisory: Some(format!(
                            "Fastest drive {} ({:?}, {:.0} MB/s) has only {:.1} GB free for {:.1} GB model; staging requires confirmation or fallback to {} ({:?}, {:.0} MB/s, {:.1} GB free).",
                            fastest.drive_root,
                            fastest.bus_type,
                            fastest.seq_read_mbps,
                            fastest_free_gb,
                            req_gb,
                            fallback.drive_root,
                            fallback.bus_type,
                            fallback.seq_read_mbps,
                            fb_free_gb
                        )),
                    }
                } else {
                    DriveSelectionResult {
                        selected_drive_root: None,
                        policy_used: FastestDrivePolicy::Auto,
                        required_bytes,
                        available_bytes: fastest.free_bytes,
                        is_fastest_drive: false,
                        low_space_advisory: Some(format!(
                            "Insufficient free space on all Main Server PC drives for {:.1} GB model (fastest drive {} has {:.1} GB free).",
                            req_gb, fastest.drive_root, fastest_free_gb
                        )),
                    }
                }
            }
        }
        FastestDrivePolicy::Manual { drive_root } => {
            let norm_req = drive_root.trim().trim_end_matches(['\\', '/']).to_ascii_lowercase();
            if let Some(chosen) = ranked.iter().find(|d| {
                d.drive_root
                    .trim()
                    .trim_end_matches(['\\', '/'])
                    .to_ascii_lowercase()
                    == norm_req
            }) {
                let is_fastest = chosen.drive_root == fastest.drive_root;
                let free_gb = chosen.free_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                let advisory = if chosen.free_bytes < required_bytes {
                    Some(format!(
                        "Manually selected drive {} has only {:.1} GB free for {:.1} GB model.",
                        chosen.drive_root, free_gb, req_gb
                    ))
                } else if !is_fastest {
                    Some(format!(
                        "Manual drive override {} ({:?}, {:.0} MB/s) is slower than fastest drive {} ({:?}, {:.0} MB/s).",
                        chosen.drive_root,
                        chosen.bus_type,
                        chosen.seq_read_mbps,
                        fastest.drive_root,
                        fastest.bus_type,
                        fastest.seq_read_mbps
                    ))
                } else {
                    None
                };
                DriveSelectionResult {
                    selected_drive_root: Some(chosen.drive_root.clone()),
                    policy_used: policy.clone(),
                    required_bytes,
                    available_bytes: chosen.free_bytes,
                    is_fastest_drive: is_fastest,
                    low_space_advisory: advisory,
                }
            } else {
                DriveSelectionResult {
                    selected_drive_root: None,
                    policy_used: policy.clone(),
                    required_bytes,
                    available_bytes: 0,
                    is_fastest_drive: false,
                    low_space_advisory: Some(format!(
                        "Manually requested drive '{}' was not found on Main Server PC.",
                        drive_root
                    )),
                }
            }
        }
    }
}

fn find_peer_override<'a>(
    config: &'a ClusterConfig,
    node: &NodeHardwareProfile,
) -> Option<&'a ClusterPeerOverride> {
    config.peer_overrides.iter().find(|ov| {
        (!ov.node_id.is_empty() && ov.node_id == node.node_id)
            || (!ov.lan_ip.is_empty() && ov.lan_ip == node.lan_ip)
    })
}

/// Exact-DP Halda contiguous-layer partitioner for an ordered slice of Backbone nodes.
///
/// Minimizes cumulative serial stage latency (memory + remote RPC hop) across `L = model.total_layers`
/// layers with strict contiguous non-empty slices (`layer_start < layer_end`, zero intra-layer LAN split).
/// Complexity: O(N * L^2), solving N <= 16, L <= 128 in < 1 ms.
fn solve_exact_dp_layer_split(
    model: &MoEModelProfile,
    backbone: &[&NodeHardwareProfile],
    batch_m: usize,
) -> Vec<(u32, u32)> {
    let n = backbone.len();
    let total_layers = model.total_layers as usize;
    if n == 0 || total_layers == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![(0, model.total_layers)];
    }

    // Never allocate more stages than layers.
    let active_n = n.min(total_layers);

    // Precompute stage_cost[i][count] for i in 0..active_n, count in 1..=total_layers
    let mut stage_cost = vec![vec![f64::INFINITY; total_layers + 1]; active_n];
    for (i, node) in backbone.iter().take(active_n).enumerate() {
        let is_remote = i > 0 && !node.is_coordinator && node.link_class != LinkClass::Loopback;
        for (count, cost_slot) in stage_cost[i].iter_mut().enumerate().take(total_layers + 1).skip(1) {
            let st = evaluate_stage(
                model,
                node,
                count as u32,
                is_remote,
                batch_m,
                DEFAULT_LOCALITY_ETA,
            );
            *cost_slot = st.mem_time_ms + st.comm_time_ms;
        }
    }

    // dp[i][l] = min latency placing layers 0..l on stages 0..=i (each stage gets >= 1 layer)
    let mut dp = vec![vec![f64::INFINITY; total_layers + 1]; active_n];
    let mut parent = vec![vec![0usize; total_layers + 1]; active_n];

    for l in 1..=(total_layers - (active_n - 1)) {
        dp[0][l] = stage_cost[0][l];
        parent[0][l] = 0;
    }

    for i in 1..active_n {
        let min_l = i + 1;
        let max_l = total_layers - (active_n - 1 - i);
        for l in min_l..=max_l {
            let mut best_val = f64::INFINITY;
            let mut best_prev = i;
            for prev_l in i..l {
                let prev_cost = dp[i - 1][prev_l];
                if !prev_cost.is_finite() {
                    continue;
                }
                let cand = prev_cost + stage_cost[i][l - prev_l];
                if cand < best_val {
                    best_val = cand;
                    best_prev = prev_l;
                }
            }
            dp[i][l] = best_val;
            parent[i][l] = best_prev;
        }
    }

    // Backtrack contiguous layer ranges [start, end)
    let mut ranges = vec![(0u32, 0u32); active_n];
    let mut cur_end = total_layers;
    for i in (0..active_n).rev() {
        let start = parent[i][cur_end];
        ranges[i] = (start as u32, cur_end as u32);
        cur_end = start;
    }
    ranges
}

fn is_host_hardware_excluded(node: &NodeHardwareProfile, config: &ClusterConfig) -> bool {
    if !node.contributes_hardware() {
        return true;
    }
    if let Some(ov) = find_peer_override(config, node) {
        if ov.contribute_host_hardware == Some(false) {
            return true;
        }
    }
    false
}

/// Pure-Rust exact-DP Halda heterogeneous placement solver.
///
/// Enforces:
/// 1. Hard Wi-Fi Backbone guard: `LinkClass::Wifi` NEVER enters `Backbone` unless
///    `manual_wifi_override == true` (emitting mandatory advisory).
/// 2. Zero intra-layer LAN split: contiguous disjoint layer ranges spanning `0..total_layers`.
/// 3. Fastest-drive selection on Main Server (Coordinator) PC with low-space advisory.
/// 4. Straggler pruning maximizing predicted `netcode_async_tps`.
/// 5. Host hardware opt-out guard: any node marked `ClusterMachineRole::Host` with
///    `contribute_host_hardware == false` is strictly excluded from Coordinator, Backbone,
///    and ElasticHelper GPU/RAM pools (never assigned layers or draft work).
/// 6. Ready-to-run `--rpc`, `--split-mode layer`, `--tensor-split`, and `-ot` CLI flags
///    including `-ot ".*engram.*=CPU"` for Engram models.
pub fn solve_placement(
    model: &MoEModelProfile,
    nodes: &[NodeHardwareProfile],
    config: &ClusterConfig,
    params: RooflineParams,
) -> PlacementPlan {
    let t0 = Instant::now();
    let mut advisories = Vec::new();

    // 1. Identify Coordinator (stage 0) among online, hardware-contributing nodes
    let mut coordinator_opt: Option<&NodeHardwareProfile> = nodes
        .iter()
        .find(|n| n.online && n.is_coordinator && !is_host_hardware_excluded(n, config));
    if coordinator_opt.is_none() {
        coordinator_opt = nodes
            .iter()
            .find(|n| n.online && !is_host_hardware_excluded(n, config));
    }

    let Some(coordinator) = coordinator_opt else {
        let mut offline_assignments = Vec::new();
        for n in nodes {
            let reason = if !n.online {
                "Node offline".to_string()
            } else if is_host_hardware_excluded(n, config) {
                "Host hardware contribution disabled".to_string()
            } else {
                "Unavailable".to_string()
            };
            offline_assignments.push(NodePlacementAssignment {
                node_id: n.node_id.clone(),
                host_name: n.host_name.clone(),
                lan_ip: n.lan_ip.clone(),
                link_class: n.link_class,
                role: ClusterNodeRole::Offline { reason },
                vram_assigned_bytes: 0,
                ram_assigned_bytes: 0,
                rpc_endpoint: None,
            });
        }
        return PlacementPlan {
            plan_id: Uuid::new_v4().to_string(),
            model_id: model.model_id.clone(),
            assignments: offline_assignments,
            advisories: vec![
                "No online hardware-contributing nodes available for cluster placement.".to_string(),
            ],
            solve_time_us: t0.elapsed().as_micros() as u64,
            ..PlacementPlan::default()
        };
    };

    // Select Main Server PC fastest drive
    let drive_selection = select_coordinator_drive(
        &coordinator.storage_drives,
        model.total_model_bytes,
        &config.fastest_drive_policy,
    );
    if let Some(ref adv) = drive_selection.low_space_advisory {
        advisories.push(adv.clone());
    }

    let mut eligible_backbone: Vec<(&NodeHardwareProfile, bool /*wifi_override*/)> = Vec::new();
    let mut helper_pool: Vec<&NodeHardwareProfile> = Vec::new();
    let mut offline_nodes: Vec<(&NodeHardwareProfile, String)> = Vec::new();

    for node in nodes {
        if node.node_id == coordinator.node_id {
            continue;
        }
        if !node.online {
            offline_nodes.push((node, "Node offline".to_string()));
            continue;
        }
        if is_host_hardware_excluded(node, config) {
            offline_nodes.push((
                node,
                "Host hardware contribution disabled (consume-only mode)".to_string(),
            ));
            continue;
        }
        let ov = find_peer_override(config, node);
        let pref = ov
            .and_then(|o| o.preferred_role.as_deref())
            .unwrap_or("auto")
            .to_ascii_lowercase();

        if pref == "disabled" || pref == "offline" {
            offline_nodes.push((node, "Disabled by peer override".to_string()));
            continue;
        }
        if pref == "helper" {
            helper_pool.push(node);
            continue;
        }

        let peer_wifi_override = ov.is_some_and(|o| o.manual_wifi_override)
            || (config.allow_wifi_backbone_override && pref == "backbone");

        // Invariant #1: Hard Wi-Fi Backbone Guard
        if node.link_class == LinkClass::Wifi {
            if peer_wifi_override {
                eligible_backbone.push((node, true));
            } else {
                helper_pool.push(node);
            }
        } else if node.link_class.is_wired_or_loopback() {
            // Weak GPU (<= 8 GB VRAM with slow BW) can still be tested by straggler pruning
            if node.total_vram_mb() == 0 && node.ram_total_mb < 16_384 {
                helper_pool.push(node);
            } else {
                eligible_backbone.push((node, false));
            }
        } else {
            // Unknown link class defaults safely to Elastic Helper unless explicitly wired
            helper_pool.push(node);
        }
    }

    // Sort wired Backbone candidates by usable VRAM & effective GPU bandwidth descending
    eligible_backbone.sort_by(|(a, a_wifi), (b, b_wifi)| {
        a_wifi
            .cmp(b_wifi) // prefer wired over manually-overridden Wi-Fi
            .then_with(|| b.usable_vram_mb().cmp(&a.usable_vram_mb()))
            .then_with(|| {
                b.raw_gpu_bw_gbps()
                    .partial_cmp(&a.raw_gpu_bw_gbps())
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| {
                a.estimated_rtt_ms()
                    .partial_cmp(&b.estimated_rtt_ms())
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| a.node_id.cmp(&b.node_id))
    });

    // 2. Straggler pruning + Exact DP across candidate Backbone sizes 1..=1+eligible_backbone.len()
    let max_stages = (1 + eligible_backbone.len()).min(16).min(model.total_layers.max(1) as usize);
    let dp_batch_m = params.manual_k.unwrap_or(4) + 1;

    let mut best_stage_count = 1usize;
    let mut best_ranges = vec![(0u32, model.total_layers)];
    let mut best_roofline = {
        let mut all_helpers = helper_pool.clone();
        for (n, _) in &eligible_backbone {
            all_helpers.push(*n);
        }
        estimate_roofline_for_stages(
            model,
            &[(coordinator, model.total_layers)],
            &all_helpers,
            params,
        )
    };

    for s in 2..=max_stages {
        let mut bb_nodes: Vec<&NodeHardwareProfile> = Vec::with_capacity(s);
        bb_nodes.push(coordinator);
        for (n, _) in eligible_backbone.iter().take(s - 1) {
            bb_nodes.push(*n);
        }
        let ranges = solve_exact_dp_layer_split(model, &bb_nodes, dp_batch_m);
        if ranges.len() != bb_nodes.len() {
            continue;
        }
        let stages_with_counts: Vec<(&NodeHardwareProfile, u32)> = bb_nodes
            .iter()
            .zip(ranges.iter())
            .map(|(n, (st, en))| (*n, en - st))
            .collect();

        // Any pruned wired candidates join the Elastic Helper pool!
        let mut active_helpers = helper_pool.clone();
        for (n, _) in eligible_backbone.iter().skip(s - 1) {
            active_helpers.push(*n);
        }

        let est = estimate_roofline_for_stages(model, &stages_with_counts, &active_helpers, params);
        // Prefer higher netcode_async_tps (or strictly lower SSD spill if previous spilled to SSD)
        let strictly_better_fit = best_roofline.ssd_spill_ratio > 0.01 && est.ssd_spill_ratio < best_roofline.ssd_spill_ratio;
        if strictly_better_fit || est.netcode_async_tps > best_roofline.netcode_async_tps * 1.01 {
            best_stage_count = s;
            best_ranges = ranges;
            best_roofline = est;
        }
    }

    // Re-run exact DP once more at the solved optimal_k + 1 for sharpest split boundaries
    let mut final_bb_nodes: Vec<(&NodeHardwareProfile, bool)> = Vec::with_capacity(best_stage_count);
    final_bb_nodes.push((coordinator, false));
    for (n, is_wifi_ov) in eligible_backbone.iter().take(best_stage_count - 1) {
        final_bb_nodes.push((*n, *is_wifi_ov));
    }
    let final_bb_refs: Vec<&NodeHardwareProfile> = final_bb_nodes.iter().map(|(n, _)| *n).collect();
    if best_stage_count > 1 {
        let refined = solve_exact_dp_layer_split(model, &final_bb_refs, best_roofline.optimal_k + 1);
        if refined.len() == final_bb_refs.len() {
            best_ranges = refined;
        }
    }

    let mut final_helpers = helper_pool;
    for (n, _) in eligible_backbone.iter().skip(best_stage_count - 1) {
        final_helpers.push(*n);
    }

    let final_stages_with_counts: Vec<(&NodeHardwareProfile, u32)> = final_bb_refs
        .iter()
        .zip(best_ranges.iter())
        .map(|(n, (st, en))| (*n, en - st))
        .collect();
    let final_roofline =
        estimate_roofline_for_stages(model, &final_stages_with_counts, &final_helpers, params);

    // Emit Wi-Fi Backbone override flag & advisory ONLY if a Wi-Fi node survived into final Backbone
    let mut has_wifi_backbone_override = false;
    for (node, wifi_ov) in &final_bb_nodes {
        if *wifi_ov {
            has_wifi_backbone_override = true;
            advisories.push(format!(
                "WARNING: Wi-Fi node '{}' ({}) manually overridden into Backbone; expect elevated inter-stage RTT and wider stage grain.",
                node.host_name, node.lan_ip
            ));
        }
    }

    // 3. Emit NodePlacementAssignments, --rpc, --tensor-split, and -ot rules
    let mut assignments = Vec::new();
    let mut rpc_endpoints = Vec::new();
    let mut tensor_split = Vec::new();
    let mut tensor_overrides = Vec::new();

    if model.has_engram || model.engram_bytes > 0 {
        tensor_overrides.push(TensorOverrideRule {
            pattern: ".*engram.*".to_string(),
            device: "CPU".to_string(),
            reason: "Pin O(1) Engram conditional lookup table to Coordinator RAM/NVMe".to_string(),
        });
    }

    for (stage_idx, ((node, wifi_ov), (layer_start, layer_end))) in
        final_bb_nodes.iter().zip(best_ranges.iter()).enumerate()
    {
        let layer_count = layer_end.saturating_sub(*layer_start);
        let is_remote = stage_idx > 0;
        let st_eval = evaluate_stage(
            model,
            node,
            layer_count,
            is_remote,
            final_roofline.optimal_k + 1,
            params.locality_eta,
        );

        let split_weight = (layer_count as f64) / (model.total_layers.max(1) as f64);
        tensor_split.push((split_weight * 100.0).round() / 100.0);

        // If routed experts overflow this stage's VRAM into RAM, emit contiguous layer CPU offload -ot
        if st_eval.ram_resident_bytes > 0 && model.is_moe() && layer_count > 0 {
            let vram_layers = if st_eval.vram_resident_bytes + st_eval.ram_resident_bytes > 0 {
                let vfrac = st_eval.vram_resident_bytes as f64
                    / (st_eval.vram_resident_bytes + st_eval.ram_resident_bytes) as f64;
                ((layer_count as f64) * vfrac).floor() as u32
            } else {
                0
            };
            let cpu_start = layer_start.saturating_add(vram_layers);
            if cpu_start < *layer_end {
                let layer_alt: Vec<String> = (cpu_start..*layer_end).map(|l| l.to_string()).collect();
                tensor_overrides.push(TensorOverrideRule {
                    pattern: format!(r"blk\.({})\.ffn_.*_exps\.weight", layer_alt.join("|")),
                    device: "CPU".to_string(),
                    reason: format!(
                        "Offload routed experts for layers {}..{} to host DDR5 on stage {} ({})",
                        cpu_start,
                        layer_end,
                        stage_idx,
                        node.host_name
                    ),
                });
            }
        }

        if stage_idx == 0 {
            assignments.push(NodePlacementAssignment {
                node_id: node.node_id.clone(),
                host_name: node.host_name.clone(),
                lan_ip: node.lan_ip.clone(),
                link_class: node.link_class,
                role: ClusterNodeRole::Coordinator {
                    stage_index: 0,
                    layer_start: *layer_start,
                    layer_end: *layer_end,
                    vram_budget_mb: st_eval.vram_resident_bytes / (1024 * 1024),
                    ram_budget_mb: st_eval.ram_resident_bytes / (1024 * 1024),
                    model_drive_root: drive_selection.selected_drive_root.clone(),
                },
                vram_assigned_bytes: st_eval.vram_resident_bytes,
                ram_assigned_bytes: st_eval.ram_resident_bytes,
                rpc_endpoint: None,
            });
        } else {
            let endpoint = format!("{}:{}", node.lan_ip, config.rpc_guard_port);
            rpc_endpoints.push(endpoint.clone());
            assignments.push(NodePlacementAssignment {
                node_id: node.node_id.clone(),
                host_name: node.host_name.clone(),
                lan_ip: node.lan_ip.clone(),
                link_class: node.link_class,
                role: ClusterNodeRole::Backbone {
                    stage_index: stage_idx,
                    layer_start: *layer_start,
                    layer_end: *layer_end,
                    vram_budget_mb: st_eval.vram_resident_bytes / (1024 * 1024),
                    ram_budget_mb: st_eval.ram_resident_bytes / (1024 * 1024),
                    rpc_port: config.rpc_guard_port,
                    manual_wifi_override: *wifi_ov,
                },
                vram_assigned_bytes: st_eval.vram_resident_bytes,
                ram_assigned_bytes: st_eval.ram_resident_bytes,
                rpc_endpoint: Some(endpoint),
            });
        }
    }

    for helper in &final_helpers {
        let mut caps = vec![ElasticCapability::DraftSpeculator];
        if helper.usable_vram_mb() >= 10_000 {
            caps.push(ElasticCapability::PrefillAssist);
        }
        assignments.push(NodePlacementAssignment {
            node_id: helper.node_id.clone(),
            host_name: helper.host_name.clone(),
            lan_ip: helper.lan_ip.clone(),
            link_class: helper.link_class,
            role: ClusterNodeRole::ElasticHelper {
                capabilities: caps,
                draft_port: config.helper_draft_port,
                draft_model_tag: format!("{}:draft", model.architecture),
            },
            vram_assigned_bytes: 0,
            ram_assigned_bytes: 0,
            rpc_endpoint: None,
        });
    }

    for (off, reason) in offline_nodes {
        assignments.push(NodePlacementAssignment {
            node_id: off.node_id.clone(),
            host_name: off.host_name.clone(),
            lan_ip: off.lan_ip.clone(),
            link_class: off.link_class,
            role: ClusterNodeRole::Offline { reason },
            vram_assigned_bytes: 0,
            ram_assigned_bytes: 0,
            rpc_endpoint: None,
        });
    }

    // Build ready-to-pass llama-server / oflo-verifyd CLI arguments
    let mut cli_args = Vec::new();
    cli_args.push("--split-mode".to_string());
    cli_args.push("layer".to_string());
    if !rpc_endpoints.is_empty() {
        cli_args.push("--rpc".to_string());
        cli_args.push(rpc_endpoints.join(","));
    }
    if !tensor_split.is_empty() {
        cli_args.push("--tensor-split".to_string());
        cli_args.push(
            tensor_split
                .iter()
                .map(|w| format!("{w:.2}"))
                .collect::<Vec<_>>()
                .join(","),
        );
    }
    for rule in &tensor_overrides {
        cli_args.push("-ot".to_string());
        cli_args.push(rule.to_cli_value());
    }

    advisories.extend(final_roofline.warnings.iter().cloned());

    PlacementPlan {
        plan_id: Uuid::new_v4().to_string(),
        model_id: model.model_id.clone(),
        assignments,
        rpc_endpoints,
        tensor_split,
        tensor_overrides,
        cli_args,
        drive_selection,
        roofline: final_roofline,
        advisories,
        has_wifi_backbone_override,
        solve_time_us: t0.elapsed().as_micros() as u64,
    }
}

/// 1-click Rebalance planner after a node drops or disconnects.
pub fn rebalance_after_node_drop(
    model: &MoEModelProfile,
    nodes: &[NodeHardwareProfile],
    dropped_node_id: &str,
    config: &ClusterConfig,
    params: RooflineParams,
) -> PlacementPlan {
    let updated: Vec<NodeHardwareProfile> = nodes
        .iter()
        .cloned()
        .map(|mut n| {
            if n.node_id == dropped_node_id {
                n.online = false;
            }
            n
        })
        .collect();
    let mut plan = solve_placement(model, &updated, config, params);
    plan.advisories.insert(
        0,
        format!("Rebalanced placement excluding dropped node '{dropped_node_id}'."),
    );
    plan
}

/// Computes weighted dataset shard percentages across Server GPU + contributing Host GPU(s)
/// + active dedicated `OfloNode` GPUs to train ONE selected model together.
///
/// Strictly enforces:
/// - Any `Host` node with `contribute_host_hardware == false` is excluded (0% shard).
/// - When `include_contributing_host == false`, non-dedicated `Host` nodes are excluded.
/// - Weighted shard percentages across all included GPU participants sum to exactly `100.0`.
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

    // Deterministic ordering: Coordinator/Server first, then highest compute weight, then node_id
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
mod tests {
    use super::*;
    use crate::cluster::models::{
        GpuDeviceSpec, PeerLinkMetrics, StorageBusType, StorageDriveProfile,
    };
    use crate::cluster::roofline::{
        preset_deepseek_v4_1_flash_ud_iq2_xxs, preset_glm_4_5_air_106b_iq4_xs,
    };
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    #[allow(clippy::too_many_arguments)]
    fn make_test_node(
        id: &str,
        ip: &str,
        is_coord: bool,
        link: LinkClass,
        vram_mb: u64,
        ram_mb: u64,
        gpu_bw: f64,
        rtt_ms: f64,
        online: bool,
    ) -> NodeHardwareProfile {
        NodeHardwareProfile {
            node_id: id.into(),
            host_name: id.into(),
            lan_ip: ip.into(),
            is_coordinator: is_coord,
            node_mode: if is_coord {
                ClusterMachineRole::Server
            } else {
                ClusterMachineRole::Host
            },
            contribute_host_hardware: true,
            link_class: link,
            link_speed_mbps: if link == LinkClass::WiredEthernet {
                2500
            } else {
                600
            },
            gpus: if vram_mb > 0 {
                vec![GpuDeviceSpec {
                    index: 0,
                    name: "TestGPU".into(),
                    vram_total_mb: vram_mb,
                    vram_free_mb: vram_mb,
                    mem_bw_gbps: gpu_bw,
                    compute_tflops_fp16: 80.0,
                    pcie_gen: 4,
                    pcie_lanes: 16,
                    bw_provenance: "measured".into(),
                }]
            } else {
                Vec::new()
            },
            ram_total_mb: ram_mb,
            ram_free_mb: ram_mb,
            ram_bw_gbps: 80.0,
            bw_provenance: "measured".into(),
            storage_drives: if is_coord {
                vec![
                    StorageDriveProfile {
                        drive_root: "D:\\".into(),
                        volume_label: "SATA".into(),
                        bus_type: StorageBusType::SataSsd,
                        seq_read_mbps: 550.0,
                        rand4k_iops: 90_000.0,
                        total_bytes: 2_000_000_000_000,
                        free_bytes: 1_500_000_000_000,
                        is_selected_fastest: false,
                        provenance: "measured".into(),
                    },
                    StorageDriveProfile {
                        drive_root: "C:\\".into(),
                        volume_label: "NVME-GEN4".into(),
                        bus_type: StorageBusType::Nvme,
                        seq_read_mbps: 7100.0,
                        rand4k_iops: 1_000_000.0,
                        total_bytes: 2_000_000_000_000,
                        free_bytes: 800_000_000_000,
                        is_selected_fastest: false,
                        provenance: "measured".into(),
                    },
                ]
            } else {
                Vec::new()
            },
            selected_model_drive: None,
            llama_build_rev: "b5000".into(),
            peer_links: vec![PeerLinkMetrics {
                from_node_id: "coord".into(),
                to_node_id: id.into(),
                link_class: link,
                link_speed_mbps: if link == LinkClass::WiredEthernet {
                    2500
                } else {
                    600
                },
                rtt_ms_p50: rtt_ms,
                rtt_ms_p95: rtt_ms * 1.2,
                jitter_ms: 0.3,
                goodput_mbps: if link == LinkClass::WiredEthernet {
                    2200.0
                } else {
                    250.0
                },
                ..PeerLinkMetrics::default()
            }],
            online,
        }
    }

    #[test]
    fn halda_500_randomized_topologies_enforce_wifi_guard_and_contiguous_layer_split() {
        let mut rng = StdRng::seed_from_u64(0x4A1D_A500);
        let models = [
            preset_deepseek_v4_1_flash_ud_iq2_xxs(),
            preset_glm_4_5_air_106b_iq4_xs(),
        ];
        let cfg = ClusterConfig::default(); // allow_wifi_backbone_override == false!

        for trial in 0..500usize {
            let model = &models[trial % models.len()];
            let n_peers = rng.gen_range(1..=10usize);
            let mut nodes = Vec::with_capacity(1 + n_peers);
            nodes.push(make_test_node(
                "coord",
                "192.168.1.10",
                true,
                LinkClass::WiredEthernet,
                rng.gen_range(12_288..=24_576),
                rng.gen_range(32_768..=131_072),
                rng.gen_range(400.0..=1008.0),
                0.0,
                true,
            ));

            for p in 0..n_peers {
                let link_pick = rng.gen_range(0..10);
                let link = if link_pick < 4 {
                    LinkClass::WiredEthernet
                } else if link_pick < 8 {
                    LinkClass::Wifi
                } else {
                    LinkClass::Unknown
                };
                let online = rng.gen_bool(0.88);
                let vram = if rng.gen_bool(0.9) {
                    rng.gen_range(8_192..=24_576)
                } else {
                    0
                };
                let rtt = if link == LinkClass::WiredEthernet {
                    rng.gen_range(0.3..=2.0)
                } else {
                    rng.gen_range(5.0..=25.0)
                };
                nodes.push(make_test_node(
                    &format!("peer-{p}"),
                    &format!("192.168.1.{}", 20 + p),
                    false,
                    link,
                    vram,
                    rng.gen_range(16_384..=131_072),
                    rng.gen_range(192.0..=1008.0),
                    rtt,
                    online,
                ));
            }

            let plan = solve_placement(model, &nodes, &cfg, RooflineParams::default());
            assert!(!plan.has_wifi_backbone_override);

            // Collect all Backbone stages (Coordinator + Backbone) and verify invariants
            let mut stages: Vec<(usize, u32, u32)> = Vec::new();
            for a in &plan.assignments {
                match &a.role {
                    ClusterNodeRole::Coordinator {
                        stage_index,
                        layer_start,
                        layer_end,
                        ..
                    } => {
                        assert_eq!(*stage_index, 0);
                        assert!(layer_start < layer_end);
                        stages.push((*stage_index, *layer_start, *layer_end));
                    }
                    ClusterNodeRole::Backbone {
                        stage_index,
                        layer_start,
                        layer_end,
                        manual_wifi_override,
                        ..
                    } => {
                        // Invariant #1: Hard Wi-Fi Backbone Guard
                        assert_ne!(
                            a.link_class,
                            LinkClass::Wifi,
                            "Trial {trial}: Wi-Fi node '{}' leaked into Backbone!",
                            a.node_id
                        );
                        assert!(!*manual_wifi_override);
                        assert!(layer_start < layer_end);
                        stages.push((*stage_index, *layer_start, *layer_end));
                    }
                    ClusterNodeRole::ElasticHelper { .. } | ClusterNodeRole::Offline { .. } => {}
                }
            }

            // Invariant #2: Contiguous disjoint layer coverage 0..total_layers
            stages.sort_by_key(|s| s.0);
            assert!(!stages.is_empty());
            assert_eq!(stages[0].1, 0, "Trial {trial}: stage 0 must start at layer 0");
            for win in stages.windows(2) {
                assert_eq!(
                    win[0].2, win[1].1,
                    "Trial {trial}: non-contiguous gap/overlap between stages: {stages:?}"
                );
            }
            assert_eq!(
                stages.last().unwrap().2,
                model.total_layers,
                "Trial {trial}: final stage must end at total_layers"
            );
        }
    }

    #[test]
    fn halda_manual_wifi_override_emits_advisory_and_engram_cli_flags() {
        let model = preset_deepseek_v4_1_flash_ud_iq2_xxs();
        let coord = make_test_node(
            "coord",
            "192.168.1.10",
            true,
            LinkClass::WiredEthernet,
            16_384,
            65_536,
            960.0,
            0.0,
            true,
        );
        let wifi_gpu = make_test_node(
            "wifi-24g",
            "192.168.1.33",
            false,
            LinkClass::Wifi,
            24_576,
            131_072,
            672.0,
            12.0,
            true,
        );
        let mut cfg = ClusterConfig::default();
        cfg.peer_overrides.push(ClusterPeerOverride {
            node_id: "wifi-24g".into(),
            lan_ip: "192.168.1.33".into(),
            preferred_role: Some("backbone".into()),
            manual_wifi_override: true,
            contribute_host_hardware: None,
        });

        let plan = solve_placement(&model, &[coord, wifi_gpu], &cfg, RooflineParams::default());
        assert!(plan.has_wifi_backbone_override);
        assert!(plan
            .advisories
            .iter()
            .any(|a| a.contains("manually overridden into Backbone")));
        assert!(plan
            .tensor_overrides
            .iter()
            .any(|r| r.pattern == ".*engram.*" && r.device == "CPU"));
        assert!(plan.cli_args.windows(2).any(|w| w[0] == "-ot" && w[1] == ".*engram.*=CPU"));
        assert!(plan.cli_args.windows(2).any(|w| w[0] == "--split-mode" && w[1] == "layer"));
        assert!(plan.cli_args.iter().any(|a| a == "--tensor-split"));
    }

    #[test]
    fn halda_fastest_drive_auto_selection_and_low_space_advisory() {
        let hdd = StorageDriveProfile {
            drive_root: "E:\\".into(),
            volume_label: "HDD".into(),
            bus_type: StorageBusType::Hdd,
            seq_read_mbps: 180.0,
            rand4k_iops: 200.0,
            total_bytes: 4_000_000_000_000,
            free_bytes: 3_000_000_000_000,
            is_selected_fastest: false,
            provenance: "measured".into(),
        };
        let sata = StorageDriveProfile {
            drive_root: "D:\\".into(),
            volume_label: "SATA-SSD".into(),
            bus_type: StorageBusType::SataSsd,
            seq_read_mbps: 540.0,
            rand4k_iops: 85_000.0,
            total_bytes: 2_000_000_000_000,
            free_bytes: 1_000_000_000_000,
            is_selected_fastest: false,
            provenance: "measured".into(),
        };
        let nvme = StorageDriveProfile {
            drive_root: "C:\\".into(),
            volume_label: "NVME-GEN4".into(),
            bus_type: StorageBusType::Nvme,
            seq_read_mbps: 7200.0,
            rand4k_iops: 1_100_000.0,
            total_bytes: 1_000_000_000_000,
            free_bytes: 120_000_000_000, // 120 GB free
            is_selected_fastest: false,
            provenance: "measured".into(),
        };

        // 1. Model fits on NVMe (55 GB) -> Auto selects NVMe with zero advisory
        let ok = select_coordinator_drive(
            &[hdd.clone(), sata.clone(), nvme.clone()],
            55_000_000_000,
            &FastestDrivePolicy::Auto,
        );
        assert_eq!(ok.selected_drive_root.as_deref(), Some("C:\\"));
        assert!(ok.is_fastest_drive);
        assert!(ok.low_space_advisory.is_none());

        // 2. Large model (250 GB) exceeds NVMe free space -> explicit low-space advisory emitted!
        let low = select_coordinator_drive(
            &[hdd.clone(), sata.clone(), nvme.clone()],
            250_000_000_000,
            &FastestDrivePolicy::Auto,
        );
        assert_eq!(low.selected_drive_root.as_deref(), Some("D:\\"));
        assert!(!low.is_fastest_drive);
        let adv = low.low_space_advisory.expect("must emit low-space advisory");
        assert!(adv.contains("C:\\") && adv.contains("D:\\"));

        // 3. Manual override to slower drive emits explicit slower-drive advisory
        let manual = select_coordinator_drive(
            &[hdd, sata, nvme],
            55_000_000_000,
            &FastestDrivePolicy::Manual {
                drive_root: "D:\\".into(),
            },
        );
        assert_eq!(manual.selected_drive_root.as_deref(), Some("D:\\"));
        assert!(!manual.is_fastest_drive);
        assert!(manual.low_space_advisory.is_some());
    }

    #[test]
    fn halda_rebalance_after_node_drop_excludes_dead_node_cleanly() {
        let model = preset_glm_4_5_air_106b_iq4_xs();
        let nodes = vec![
            make_test_node("coord", "192.168.1.10", true, LinkClass::WiredEthernet, 16_384, 65_536, 960.0, 0.0, true),
            make_test_node("bb-1", "192.168.1.20", false, LinkClass::WiredEthernet, 24_576, 65_536, 672.0, 0.65, true),
            make_test_node("bb-2", "192.168.1.21", false, LinkClass::WiredEthernet, 24_576, 65_536, 672.0, 0.65, true),
        ];
        let rebalanced = rebalance_after_node_drop(
            &model,
            &nodes,
            "bb-1",
            &ClusterConfig::default(),
            RooflineParams::default(),
        );
        assert!(!rebalanced.rpc_endpoints.iter().any(|e| e.starts_with("192.168.1.20")));
        assert!(rebalanced.assignments.iter().any(|a| {
            a.node_id == "bb-1" && matches!(a.role, ClusterNodeRole::Offline { .. })
        }));
    }

    #[test]
    fn halda_excludes_non_contributing_host_from_backbone_helper_and_training_shards() {
        let model = preset_glm_4_5_air_106b_iq4_xs();
        let server = make_test_node(
            "server-main",
            "192.168.1.10",
            true,
            LinkClass::WiredEthernet,
            24_576,
            65_536,
            1008.0,
            0.0,
            true,
        );
        let mut host_pc = make_test_node(
            "workstation-host",
            "192.168.1.20",
            false,
            LinkClass::WiredEthernet,
            16_384,
            65_536,
            736.0,
            0.5,
            true,
        );
        host_pc.node_mode = ClusterMachineRole::Host;
        host_pc.contribute_host_hardware = false;

        let oflo_node = make_test_node(
            "oflo-node-1",
            "192.168.1.30",
            false,
            LinkClass::WiredEthernet,
            12_288,
            32_768,
            504.0,
            0.6,
            true,
        );

        let cfg = ClusterConfig::default();

        // 1. Halda inference placement: non-contributing Host MUST NOT get Backbone or ElasticHelper!
        let plan_excluded = solve_placement(
            &model,
            &[server.clone(), host_pc.clone(), oflo_node.clone()],
            &cfg,
            RooflineParams::default(),
        );
        let host_assign = plan_excluded
            .assignments
            .iter()
            .find(|a| a.node_id == "workstation-host")
            .expect("host assignment present");
        assert!(
            matches!(host_assign.role, ClusterNodeRole::Offline { .. }),
            "Non-contributing Host must be Offline, got {:?}",
            host_assign.role
        );
        assert_eq!(host_assign.vram_assigned_bytes, 0);
        assert_eq!(host_assign.ram_assigned_bytes, 0);
        assert!(host_assign.rpc_endpoint.is_none());
        assert!(!plan_excluded
            .rpc_endpoints
            .iter()
            .any(|ep| ep.starts_with("192.168.1.20")));

        // 2. Training shard plan: non-contributing Host MUST be excluded!
        let train_excl = plan_cluster_training_shards(
            "qwen3-coder:30b",
            "sft",
            &[server.clone(), host_pc.clone(), oflo_node.clone()],
            &cfg,
            Some(ClusterTrainSyncStrategy::DiLoCo),
            Some(8),
            Some(5),
            None,
        );
        assert_eq!(train_excl.participants.len(), 2);
        assert!(train_excl
            .participants
            .iter()
            .all(|p| p.node_id != "workstation-host"));
        assert!(train_excl
            .excluded_nodes
            .iter()
            .any(|p| p.node_id == "workstation-host" && !p.included));
        assert_eq!(train_excl.active_gpu_count, 2);
        assert_eq!(train_excl.combined_vram_mb, 24_576 + 12_288);
        let excl_sum: f64 = train_excl.participants.iter().map(|p| p.shard_percent).sum();
        assert!((excl_sum - 100.0).abs() < 0.05);

        // 3. Flip contribute_host_hardware = true -> Host INCLUDED in BOTH inference & training!
        let mut host_contrib = host_pc;
        host_contrib.contribute_host_hardware = true;

        let plan_included = solve_placement(
            &model,
            &[server.clone(), host_contrib.clone(), oflo_node.clone()],
            &cfg,
            RooflineParams::default(),
        );
        let host_assign_inc = plan_included
            .assignments
            .iter()
            .find(|a| a.node_id == "workstation-host")
            .expect("host assignment present");
        assert!(
            !matches!(host_assign_inc.role, ClusterNodeRole::Offline { .. }),
            "Contributing Host must enter Backbone or ElasticHelper, got {:?}",
            host_assign_inc.role
        );

        let train_inc = plan_cluster_training_shards(
            "qwen3-coder:30b",
            "sft",
            &[server, host_contrib, oflo_node],
            &cfg,
            Some(ClusterTrainSyncStrategy::DiLoCo),
            Some(8),
            Some(5),
            None,
        );
        assert_eq!(train_inc.participants.len(), 3);
        assert!(train_inc
            .participants
            .iter()
            .any(|p| p.node_id == "workstation-host" && p.included && p.shard_percent > 0.0));
        assert_eq!(train_inc.active_gpu_count, 3);
        assert_eq!(train_inc.combined_vram_mb, 24_576 + 16_384 + 12_288);
        let inc_sum: f64 = train_inc.participants.iter().map(|p| p.shard_percent).sum();
        assert!((inc_sum - 100.0).abs() < 0.05);
    }
}
