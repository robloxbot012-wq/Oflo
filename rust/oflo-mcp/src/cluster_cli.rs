use oflo_core::cluster::compute_planner::plan_cluster_training_shards;
use oflo_core::strata::{
    find_moe_preset as find_preset, preset_deepseek_v4_1_flash_ud_iq2_xxs, solve_placement,
    RooflineParams,
};
use oflo_core::cluster::lease::resolve_lease_ttl_for_link;
use oflo_core::cluster::models::{
    ClusterConfig, ClusterMachineRole, ClusterTrainSyncStrategy, ClusterTrainingPlanRequest,
    GpuDeviceSpec, LinkClass, MoEModelProfile, NodeHardwareProfile, PeerLinkMetrics,
    StorageBusType, StorageDriveProfile, WireLinkClass, DEFAULT_CLUSTER_DAEMON_PORT,
    DEFAULT_LEASE_TTL_SEC,
};
use oflo_core::cluster::netcode::engram_prefetch::NoopEngramPrefetcher;
use oflo_core::cluster::netcode::state::SamplerConfig;
use oflo_core::cluster::netcode::transport::{
    DraftBackend, LocalNgramDraftBackend, SimRttDraftBackend, SimRttProfile, SimRttVerifyBackend,
    SimTargetModel, VerifyBackend,
};
use oflo_core::cluster::netcode::{NetcodeCoordinator, NetcodeCoordinatorConfig};
use oflo_core::cluster::profiler::probe_local_node_hardware;
use oflo_core::cluster::staging::PINNED_LLAMA_BUILD_REV;
use oflo_core::cluster::supervisor::{
    start_cluster_daemon, start_control_plane_daemon, ClusterPlanRequest, ClusterRebalanceRequest,
    ClusterSupervisorState,
};
use oflo_core::cluster::worker_agent::{
    parse_endpoint_ip, spawn_worker_agent, WorkerAgentConfig,
};
use oflo_core::lan_discovery::{LanDiscoveryService, BEACON_PROTOCOL, DISCOVERY_PORT};
use oflo_core::models::{ConnectivityRole, LanBeaconPacket};
use oflo_core::{
    gguf, lan_policy, LanPairingManager, OfloConfigStore, OfloControlClient, ServerModeController,
};
use serde::{Deserialize, Serialize};
use std::net::IpAddr;
#[cfg(test)]
use std::net::Ipv4Addr;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BenchRttResult {
    pub rtt_ms: f64,
    pub tokens: usize,
    pub naive_1tok_tps: f64,
    pub sync_spec_tps: f64,
    pub netcode_async_tps: f64,
    pub speedup_vs_sync: f64,
    pub speedup_vs_naive: f64,
    pub prespec_hit_rate: f64,
    pub lossless_exact_match: bool,
    pub kv_exact_match: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClusterBenchReport {
    pub ok: bool,
    pub rtt_results: Vec<BenchRttResult>,
    pub helper_kill_tested: bool,
    pub helper_kill_zero_error: bool,
    pub helper_kill_exact_match: bool,
}

fn flag_value(args: &[String], flag: &str) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == flag {
            return args.get(i + 1).cloned();
        }
        if let Some(rest) = args[i].strip_prefix(&format!("{flag}=")) {
            return Some(rest.to_string());
        }
        i += 1;
    }
    None
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn parse_optional_usize_flag(args: &[String], flag: &str, default: usize) -> Result<usize, String> {
    match flag_value(args, flag) {
        None => Ok(default),
        Some(raw) => raw
            .trim()
            .parse::<usize>()
            .map_err(|_| format!("Invalid {flag} '{raw}'. Expected a non-negative integer.")),
    }
}

fn parse_optional_u64_flag(args: &[String], flag: &str, default: u64) -> Result<u64, String> {
    match flag_value(args, flag) {
        None => Ok(default),
        Some(raw) => raw
            .trim()
            .parse::<u64>()
            .map_err(|_| format!("Invalid {flag} '{raw}'. Expected a non-negative integer.")),
    }
}

fn resolve_model_arg(model_arg: Option<&str>) -> MoEModelProfile {
    if let Some(raw) = model_arg.map(str::trim).filter(|s| !s.is_empty()) {
        let p = Path::new(raw);
        if p.is_file() {
            if let Some(prof) = gguf::build_moe_model_profile_from_paths(raw, &[p]) {
                return prof;
            }
        }
        if let Some(preset) = find_preset(raw) {
            return preset;
        }
    }
    preset_deepseek_v4_1_flash_ud_iq2_xxs()
}

fn build_synthetic_topology(
    wired_nodes: usize,
    vram_per_node_gb: u64,
    ram_per_node_gb: u64,
    wifi_helpers: usize,
) -> Vec<NodeHardwareProfile> {
    let n_wired = wired_nodes.clamp(1, 16);
    let mut nodes = Vec::with_capacity(n_wired + wifi_helpers);
    let gpu_name = format!("Discrete GPU ({vram_per_node_gb}GB)");
    let gpu_bw = if vram_per_node_gb >= 24 {
        672.0
    } else if vram_per_node_gb >= 16 {
        960.0
    } else {
        504.0
    };

    for i in 0..n_wired {
        let is_coord = i == 0;
        let id = if is_coord {
            "coord-0".to_string()
        } else {
            format!("backbone-{i}")
        };
        nodes.push(NodeHardwareProfile {
            node_id: id.clone(),
            host_name: id.clone(),
            lan_ip: format!("192.168.1.{}", 10 + i),
            is_coordinator: is_coord,
            node_mode: if is_coord {
                ClusterMachineRole::Server
            } else {
                ClusterMachineRole::Host
            },
            contribute_host_hardware: true,
            link_class: LinkClass::WiredEthernet,
            link_speed_mbps: 2500,
            gpus: vec![GpuDeviceSpec {
                index: 0,
                name: gpu_name.to_string(),
                vram_total_mb: vram_per_node_gb * 1024,
                vram_free_mb: vram_per_node_gb * 1024,
                mem_bw_gbps: gpu_bw,
                compute_tflops_fp16: 110.0,
                pcie_gen: 4,
                pcie_lanes: 16,
                bw_provenance: "catalog".to_string(),
            }],
            ram_total_mb: ram_per_node_gb * 1024,
            ram_free_mb: ram_per_node_gb * 1024,
            ram_bw_gbps: 80.0,
            bw_provenance: "catalog".to_string(),
            storage_drives: if is_coord {
                vec![StorageDriveProfile {
                    drive_root: "C:\\".to_string(),
                    volume_label: "NVME-PRIMARY".to_string(),
                    bus_type: StorageBusType::Nvme,
                    seq_read_mbps: 6800.0,
                    rand4k_iops: 900_000.0,
                    total_bytes: 2_000_000_000_000,
                    free_bytes: 1_200_000_000_000,
                    is_selected_fastest: true,
                    provenance: "catalog".to_string(),
                }]
            } else {
                Vec::new()
            },
            selected_model_drive: is_coord.then(|| "C:\\".to_string()),
            llama_build_rev: PINNED_LLAMA_BUILD_REV.to_string(),
            peer_links: vec![PeerLinkMetrics {
                from_node_id: "coord-0".to_string(),
                to_node_id: id,
                link_class: LinkClass::WiredEthernet,
                link_speed_mbps: 2500,
                rtt_ms_p50: if is_coord { 0.0 } else { 0.65 },
                rtt_ms_p95: if is_coord { 0.0 } else { 0.9 },
                jitter_ms: 0.15,
                goodput_mbps: 2200.0,
                ..PeerLinkMetrics::default()
            }],
            online: true,
        });
    }

    for h in 0..wifi_helpers {
        let id = format!("wifi-helper-{}", h + 1);
        nodes.push(NodeHardwareProfile {
            node_id: id.clone(),
            host_name: id.clone(),
            lan_ip: format!("192.168.1.{}", 50 + h),
            is_coordinator: false,
            node_mode: ClusterMachineRole::Host,
            contribute_host_hardware: true,
            link_class: LinkClass::Wifi,
            link_speed_mbps: 600,
            gpus: vec![GpuDeviceSpec {
                index: 0,
                name: "Mobile Discrete GPU (12GB)".to_string(),
                vram_total_mb: 12 * 1024,
                vram_free_mb: 12 * 1024,
                mem_bw_gbps: 672.0,
                compute_tflops_fp16: 80.0,
                pcie_gen: 4,
                pcie_lanes: 8,
                bw_provenance: "catalog".to_string(),
            }],
            ram_total_mb: 32 * 1024,
            ram_free_mb: 24 * 1024,
            ram_bw_gbps: 80.0,
            bw_provenance: "catalog".to_string(),
            storage_drives: Vec::new(),
            selected_model_drive: None,
            llama_build_rev: PINNED_LLAMA_BUILD_REV.to_string(),
            peer_links: vec![PeerLinkMetrics {
                from_node_id: "coord-0".to_string(),
                to_node_id: id,
                link_class: LinkClass::Wifi,
                link_speed_mbps: 600,
                rtt_ms_p50: 10.0,
                rtt_ms_p95: 14.0,
                jitter_ms: 2.0,
                goodput_mbps: 250.0,
                ..PeerLinkMetrics::default()
            }],
            online: true,
        });
    }
    nodes
}

/// Runs the real `NetcodeCoordinator` over `SimRttTransport` across injected RTT profiles
/// (`--sim-rtt 0.5,1.2,12.0`), verifying lossless greedy bit-identity, KV cursor equality,
/// Saguaro async speedup, and optional mid-stream dual-helper kill survival.
pub async fn execute_sim_rtt_benchmark(
    rtts_ms: &[f64],
    tokens: usize,
    run_helper_kill: bool,
) -> Result<ClusterBenchReport, String> {
    let prompt = vec![3u32, 8, 14, 21, 27, 5];
    let model = SimTargetModel::new(64, 0xBEEF_0F10_2026);
    let sampler_cfg = SamplerConfig::greedy();
    let max_tokens = tokens.clamp(16, 256);
    let (ref_tokens, ref_kv) = model.generate_reference_greedy(&prompt, max_tokens, &sampler_cfg);

    let mut rtt_results = Vec::with_capacity(rtts_ms.len());
    for &rtt_ms in rtts_ms {
        let helper_rtt = rtt_ms.max(0.2);
        // Wired Backbone verify latency scales realistically so helper RTT + draft overlaps inside verify window.
        let verify_base = (24.0 + helper_rtt * 1.1).clamp(24.0, 48.0);
        let verify_profile = SimRttProfile {
            rtt_ms: helper_rtt.min(1.5),
            jitter_ms: 0.15,
            compute_base_ms: verify_base,
            compute_per_tok_ms: 1.5,
        };
        let helper_profile = SimRttProfile {
            rtt_ms: helper_rtt,
            jitter_ms: (helper_rtt * 0.1).min(1.5),
            compute_base_ms: 1.0,
            compute_per_tok_ms: 3.0,
        };

        let v_naive = Arc::new(SimRttVerifyBackend::new(model.clone(), verify_profile));
        let naive = NetcodeCoordinator::new(NetcodeCoordinatorConfig {
            max_new_tokens: max_tokens,
            enable_speculation: false,
            enable_saguaro_prespec: false,
            ..NetcodeCoordinatorConfig::default()
        })
        .generate(
            "cli-naive",
            &prompt,
            &sampler_cfg,
            v_naive,
            Vec::new(),
            Arc::new(LocalNgramDraftBackend::new(64, "sim-tok-v1")),
            Arc::new(NoopEngramPrefetcher),
        )
        .await
        .map_err(|e| e.to_string())?;

        let v_sync = Arc::new(SimRttVerifyBackend::new(model.clone(), verify_profile));
        let h_sync = Arc::new(SimRttDraftBackend::new(
            "helper-sync",
            model.clone(),
            helper_profile,
            0.90,
        ));
        let sync_spec = NetcodeCoordinator::new(NetcodeCoordinatorConfig {
            max_new_tokens: max_tokens,
            initial_k: 5,
            manual_k_override: Some(5),
            enable_speculation: true,
            enable_saguaro_prespec: false,
            ..NetcodeCoordinatorConfig::default()
        })
        .generate(
            "cli-sync",
            &prompt,
            &sampler_cfg,
            v_sync,
            vec![h_sync as Arc<dyn DraftBackend>],
            Arc::new(LocalNgramDraftBackend::new(64, "sim-tok-v1")),
            Arc::new(NoopEngramPrefetcher),
        )
        .await
        .map_err(|e| e.to_string())?;

        let v_net = Arc::new(SimRttVerifyBackend::new(model.clone(), verify_profile));
        let h1 = Arc::new(SimRttDraftBackend::new(
            "helper-1",
            model.clone(),
            helper_profile,
            0.90,
        ));
        let h2 = Arc::new(SimRttDraftBackend::new(
            "helper-2",
            model.clone(),
            helper_profile,
            0.90,
        ));
        let netcode = NetcodeCoordinator::new(NetcodeCoordinatorConfig {
            max_new_tokens: max_tokens,
            initial_k: 5,
            manual_k_override: Some(5),
            enable_speculation: true,
            enable_saguaro_prespec: true,
            ..NetcodeCoordinatorConfig::default()
        })
        .generate(
            "cli-netcode",
            &prompt,
            &sampler_cfg,
            Arc::clone(&v_net) as Arc<dyn VerifyBackend>,
            vec![h1 as Arc<dyn DraftBackend>, h2 as Arc<dyn DraftBackend>],
            Arc::new(LocalNgramDraftBackend::new(64, "sim-tok-v1")),
            Arc::new(NoopEngramPrefetcher),
        )
        .await
        .map_err(|e| e.to_string())?;

        let lossless_exact =
            netcode.generated_tokens == ref_tokens && sync_spec.generated_tokens == ref_tokens;
        let kv_exact = v_net.kv_snapshot("cli-netcode") == Some(ref_kv.clone());
        let speedup_vs_sync = netcode.tokens_per_sec / sync_spec.tokens_per_sec.max(1e-6);
        let speedup_vs_naive = netcode.tokens_per_sec / naive.tokens_per_sec.max(1e-6);

        rtt_results.push(BenchRttResult {
            rtt_ms,
            tokens: netcode.generated_tokens.len(),
            naive_1tok_tps: (naive.tokens_per_sec * 10.0).round() / 10.0,
            sync_spec_tps: (sync_spec.tokens_per_sec * 10.0).round() / 10.0,
            netcode_async_tps: (netcode.tokens_per_sec * 10.0).round() / 10.0,
            speedup_vs_sync: (speedup_vs_sync * 100.0).round() / 100.0,
            speedup_vs_naive: (speedup_vs_naive * 100.0).round() / 100.0,
            prespec_hit_rate: (netcode.telemetry.prespec_hit_rate * 1000.0).round() / 1000.0,
            lossless_exact_match: lossless_exact,
            kv_exact_match: kv_exact,
        });
    }

    let mut kill_zero_err = true;
    let mut kill_exact = true;
    if run_helper_kill {
        let v_kill = Arc::new(SimRttVerifyBackend::new(
            model.clone(),
            SimRttProfile {
                rtt_ms: 0.5,
                jitter_ms: 0.0,
                compute_base_ms: 10.0,
                compute_per_tok_ms: 0.8,
            },
        ));
        let hk1 = Arc::new(SimRttDraftBackend::new(
            "kill-h1",
            model.clone(),
            SimRttProfile {
                rtt_ms: 5.0,
                jitter_ms: 0.5,
                compute_base_ms: 1.0,
                compute_per_tok_ms: 0.8,
            },
            0.85,
        ));
        let hk2 = Arc::new(SimRttDraftBackend::new(
            "kill-h2",
            model.clone(),
            SimRttProfile {
                rtt_ms: 5.0,
                jitter_ms: 0.5,
                compute_base_ms: 1.0,
                compute_per_tok_ms: 0.8,
            },
            0.85,
        ));
        let sw1 = hk1.kill_switch();
        let sw2 = hk2.kill_switch();
        let killer = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(35)).await;
            sw1.store(true, Ordering::SeqCst);
            sw2.store(true, Ordering::SeqCst);
        });

        let res = NetcodeCoordinator::new(NetcodeCoordinatorConfig {
            max_new_tokens: max_tokens,
            initial_k: 4,
            helper_circuit_threshold: 1,
            ..NetcodeCoordinatorConfig::default()
        })
        .generate(
            "cli-kill",
            &prompt,
            &sampler_cfg,
            Arc::clone(&v_kill) as Arc<dyn VerifyBackend>,
            vec![hk1 as Arc<dyn DraftBackend>, hk2 as Arc<dyn DraftBackend>],
            Arc::new(LocalNgramDraftBackend::new(64, "sim-tok-v1")),
            Arc::new(NoopEngramPrefetcher),
        )
        .await;
        let _ = killer.await;
        match res {
            Ok(out) => {
                kill_zero_err = true;
                kill_exact = out.generated_tokens == ref_tokens
                    && v_kill.kv_snapshot("cli-kill") == Some(ref_kv);
            }
            Err(_) => {
                kill_zero_err = false;
                kill_exact = false;
            }
        }
    }

    let all_exact = rtt_results
        .iter()
        .all(|r| r.lossless_exact_match && r.kv_exact_match);
    Ok(ClusterBenchReport {
        ok: all_exact && kill_zero_err && kill_exact,
        rtt_results,
        helper_kill_tested: run_helper_kill,
        helper_kill_zero_error: kill_zero_err,
        helper_kill_exact_match: kill_exact,
    })
}

pub async fn run_cluster_cli(args: &[String]) -> i32 {
    let sub = args.first().map(String::as_str).unwrap_or("help");
    let rest = if args.len() > 1 { &args[1..] } else { &[] };
    let as_json = has_flag(rest, "--json");

    match sub {
        "sim" | "plan" => {
            let model_arg = flag_value(rest, "--model");
            let nodes_count = match parse_optional_usize_flag(rest, "--nodes", 3) {
                Ok(v) => v,
                Err(msg) => {
                    eprintln!("{msg}");
                    return 2;
                }
            };
            let vram_gb = match parse_optional_u64_flag(rest, "--vram", 24) {
                Ok(v) => v,
                Err(msg) => {
                    eprintln!("{msg}");
                    return 2;
                }
            };
            let ram_gb = match parse_optional_u64_flag(rest, "--ram", 64) {
                Ok(v) => v,
                Err(msg) => {
                    eprintln!("{msg}");
                    return 2;
                }
            };
            let wifi_helpers = match parse_optional_usize_flag(rest, "--wifi-helpers", 1) {
                Ok(v) => v,
                Err(msg) => {
                    eprintln!("{msg}");
                    return 2;
                }
            };
            let alpha = match flag_value(rest, "--alpha") {
                None => 0.78,
                Some(raw) => match raw.trim().parse::<f64>() {
                    Ok(v) if v.is_finite() => v,
                    _ => {
                        eprintln!("Invalid --alpha '{raw}'. Expected a finite number.");
                        return 2;
                    }
                },
            };

            let model = resolve_model_arg(model_arg.as_deref());
            let nodes = build_synthetic_topology(nodes_count, vram_gb, ram_gb, wifi_helpers);
            let cfg = ClusterConfig {
                allow_wifi_backbone_override: has_flag(rest, "--allow-wifi-backbone"),
                ..ClusterConfig::default()
            };

            let params = RooflineParams {
                acceptance_alpha: alpha.clamp(0.1, 0.99),
                ..RooflineParams::default()
            };
            let plan = solve_placement(&model, &nodes, &cfg, params);

            if as_json {
                let val = if sub == "sim" {
                    serde_json::to_string_pretty(&plan.roofline).unwrap_or_default()
                } else {
                    serde_json::to_string_pretty(&plan).unwrap_or_default()
                };
                println!("{val}");
            } else if sub == "sim" {
                let r = &plan.roofline;
                println!("Oflo Roofline Simulation [{}] ({})", r.model_id, r.provenance);
                println!(
                    "  Topology: {} wired Backbone candidate(s) ({} GB VRAM / {} GB RAM each) + {} Wi-Fi Helper(s)",
                    nodes_count, vram_gb, ram_gb, wifi_helpers
                );
                println!(
                    "  Optimal k*: {} | U_eff/e_act: {:.2}x | E[tok]: {:.2}",
                    r.optimal_k, r.u_eff_ratio, r.expected_tokens_per_step
                );
                println!(
                    "  Throughput: naive_stream={:.2} tok/s | 1tok_rpc={:.1} tok/s | sync_spec={:.1} tok/s | netcode_async={:.1} tok/s",
                    r.naive_weight_stream_tps, r.sync_1tok_rpc_tps, r.sync_spec_tps, r.netcode_async_tps
                );
                println!(
                    "  Memory: VRAM {:.0}% / DDR5 {:.0}% / SSD {:.0}% | Engram exposed: {:.2} ms | Bottleneck: {}",
                    r.vram_coverage_ratio * 100.0,
                    r.ram_coverage_ratio * 100.0,
                    r.ssd_spill_ratio * 100.0,
                    r.engram_exposed_ms,
                    r.primary_bottleneck
                );
            } else {
                println!(
                    "Oflo Halda Placement Plan [{}] (solved in {} us)",
                    plan.model_id, plan.solve_time_us
                );
                println!(
                    "  Fastest Drive: {:?} (is_fastest={})",
                    plan.drive_selection.selected_drive_root,
                    plan.drive_selection.is_fastest_drive
                );
                println!("  CLI Args: {}", plan.cli_args.join(" "));
                println!(
                    "  Modeled Netcode TPS: {:.1} tok/s (k*={}, bottleneck={})",
                    plan.roofline.netcode_async_tps,
                    plan.roofline.optimal_k,
                    plan.roofline.primary_bottleneck
                );
                for adv in &plan.advisories {
                    println!("  Advisory: {adv}");
                }
            }
            0
        }
        "probe" => {
            let bench_io = has_flag(rest, "--bench-io");
            let store = OfloConfigStore::new(OfloConfigStore::default_state_dir(), None);
            let cfg = store.load();
            let prof = probe_local_node_hardware(
                "local",
                cfg.machine_name,
                cfg.cluster.is_coordinator,
                cfg.cluster.transport_mode,
                cfg.cluster.preferred_nic_name.as_deref(),
                PINNED_LLAMA_BUILD_REV,
                bench_io,
            );
            if as_json {
                println!("{}", serde_json::to_string_pretty(&prof).unwrap_or_default());
            } else {
                println!("Node: {} ({}, {:?} {} Mbps)", prof.host_name, prof.lan_ip, prof.link_class, prof.link_speed_mbps);
                println!("  GPUs: {} | RAM: {} / {} MB ({:.1} GB/s {})", prof.gpus.len(), prof.ram_free_mb, prof.ram_total_mb, prof.ram_bw_gbps, prof.bw_provenance);
                for d in &prof.storage_drives {
                    println!(
                        "  Drive: {} [{:?}] {:.0} MB/s, {:.1} GB free{}",
                        d.drive_root,
                        d.bus_type,
                        d.seq_read_mbps,
                        d.free_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                        if d.is_selected_fastest { " [FASTEST]" } else { "" }
                    );
                }
            }
            0
        }
        "bench" => {
            let rtt_str = flag_value(rest, "--sim-rtt").unwrap_or_else(|| "0.5,1.2,12.0".into());
            let rtts: Vec<f64> = rtt_str
                .split(',')
                .filter_map(|s| s.trim().parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
                .collect();
            let rtts = if rtts.is_empty() {
                vec![0.5, 1.2, 12.0]
            } else {
                rtts
            };
            let tokens = flag_value(rest, "--tokens")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(64);
            let run_kill = has_flag(rest, "--kill-helper-midstream");

            match execute_sim_rtt_benchmark(&rtts, tokens, run_kill).await {
                Ok(report) => {
                    if as_json {
                        println!("{}", serde_json::to_string_pretty(&report).unwrap_or_default());
                    } else {
                        println!("Oflo LAN Cluster SimRttTransport Benchmark (ok={}):", report.ok);
                        for r in &report.rtt_results {
                            println!(
                                "  RTT {:5.1} ms | naive={:5.1} | sync_spec={:5.1} | netcode={:5.1} tok/s | vs_sync={:.2}x | vs_naive={:.2}x | prespec_hit={:.1}% | exact={} kv={}",
                                r.rtt_ms,
                                r.naive_1tok_tps,
                                r.sync_spec_tps,
                                r.netcode_async_tps,
                                r.speedup_vs_sync,
                                r.speedup_vs_naive,
                                r.prespec_hit_rate * 100.0,
                                r.lossless_exact_match,
                                r.kv_exact_match
                            );
                        }
                        if report.helper_kill_tested {
                            println!(
                                "  Mid-Stream Dual-Helper Kill: zero_error={} exact_match={}",
                                report.helper_kill_zero_error, report.helper_kill_exact_match
                            );
                        }
                    }
                    if report.ok { 0 } else { 1 }
                }
                Err(e) => {
                    eprintln!("cluster bench failed: {e}");
                    1
                }
            }
        }
        "status" | "start" | "stop" | "rebalance" => {
            let host = flag_value(rest, "--host").unwrap_or_else(|| "127.0.0.1".into());
            let port = match flag_value(rest, "--port") {
                None => DEFAULT_CLUSTER_DAEMON_PORT,
                Some(raw) => match raw.trim().parse::<u16>().ok().filter(|&p| p > 0) {
                    Some(p) => p,
                    None => {
                        eprintln!("Invalid --port '{raw}'. Expected 1..65535.");
                        return 2;
                    }
                },
            };
            let store = Arc::new(OfloConfigStore::new(OfloConfigStore::default_state_dir(), None));
            let client = OfloControlClient::new(Some(Arc::clone(&store)));
            let cfg_now = store.load();
            let allow_ll = oflo_core::allows_wired_link_local(&cfg_now)
                || cfg_now.cluster.transport_mode.allows_wired_link_local();

            match sub {
                "status" => {
                    let res = client.get_cluster_status(&host, Some(port), None, allow_ll).await;
                    if res.ok {
                        if let Some(st) = res.data {
                            if as_json {
                                println!("{}", serde_json::to_string_pretty(&st).unwrap_or_default());
                            } else {
                                println!(
                                    "Oflo Cluster Status [epoch #{}, phase={}, mode={:?}, forcePipelinePool={}]",
                                    st.cluster_epoch,
                                    if st.orchestrator_phase.is_empty() { "solo" } else { &st.orchestrator_phase },
                                    st.inference_pool_mode,
                                    st.force_pipeline_pool
                                );
                                if !st.device_order.is_empty() {
                                    println!(
                                        "  Pipeline Devices: {} | Tensor Split: {:?}",
                                        st.device_order.join(","),
                                        st.tensor_split
                                    );
                                }
                                if let Some(tps) = st.measured_tok_per_sec {
                                    println!("  Measured Throughput: {tps:.1} tok/s");
                                }
                                for stage in &st.pipeline_stages {
                                    println!(
                                        "  Stage {}: {} [{}] Layers {}..{} ({:.0}%, {:.1} GB)",
                                        stage.stage_index + 1,
                                        stage.node_id,
                                        stage.device_label,
                                        stage.layer_start,
                                        stage.layer_end,
                                        stage.tensor_split_weight * 100.0,
                                        (stage.allocated_vram_mb as f64) / 1024.0
                                    );
                                }
                                for act in &st.node_activities {
                                    println!(
                                        "  Node {} ({}, {:.1} GB, {:?}): {} | Exp Load: {:.0}% VRAM, {:.0}% GPU",
                                        act.host_name,
                                        act.gpu_name,
                                        (act.vram_total_mb as f64) / 1024.0,
                                        act.link_class,
                                        act.precise_activity,
                                        act.expected_vram_load_pct,
                                        act.expected_compute_load_pct
                                    );
                                }
                            }
                            return 0;
                        }
                    }
                    eprintln!("cluster status failed (HTTP {}): {}", res.status_code, res.error);
                    1
                }
                "start" => {
                    let req = ClusterPlanRequest {
                        model_id: flag_value(rest, "--model"),
                        model_path: None,
                        alpha: None,
                    };
                    let res = client
                        .post_cluster_start(&req, &host, Some(port), None, allow_ll)
                        .await;
                    if res.ok {
                        if let Some(data) = res.data {
                            println!("{}", serde_json::to_string_pretty(&data).unwrap_or_default());
                            return 0;
                        }
                    }
                    eprintln!("cluster start failed (HTTP {}): {}", res.status_code, res.error);
                    1
                }
                "stop" => {
                    let res = client.post_cluster_stop(&host, Some(port), None, allow_ll).await;
                    if res.ok {
                        if let Some(data) = res.data {
                            println!("{}", serde_json::to_string_pretty(&data).unwrap_or_default());
                            return 0;
                        }
                    }
                    eprintln!("cluster stop failed (HTTP {}): {}", res.status_code, res.error);
                    1
                }
                "rebalance" => {
                    let req = ClusterRebalanceRequest {
                        dropped_node_id: flag_value(rest, "--drop"),
                        model_id: flag_value(rest, "--model"),
                    };
                    let res = client
                        .post_cluster_rebalance(&req, &host, Some(port), None, allow_ll)
                        .await;
                    if res.ok {
                        if let Some(data) = res.data {
                            println!("{}", serde_json::to_string_pretty(&data).unwrap_or_default());
                            return 0;
                        }
                    }
                    eprintln!("cluster rebalance failed (HTTP {}): {}", res.status_code, res.error);
                    1
                }
                _ => 2,
            }
        }
        "train" => run_cluster_train_cli(rest).await,
        _ => {
            eprintln!(
                "Usage: oflo-mcp cluster <sim|plan|probe|status|start|stop|rebalance|bench|train> [flags]"
            );
            2
        }
    }
}

async fn run_cluster_train_cli(args: &[String]) -> i32 {
    let sub = args.first().map(String::as_str).unwrap_or("help");
    let rest = if args.len() > 1 { &args[1..] } else { &[] };
    let as_json = has_flag(rest, "--json");
    let host_override = flag_value(rest, "--host");
    let port_flag = flag_value(rest, "--port");
    let port = match port_flag.as_ref() {
        None => DEFAULT_CLUSTER_DAEMON_PORT,
        Some(raw) => match raw.trim().parse::<u16>().ok().filter(|&p| p > 0) {
            Some(p) => p,
            None => {
                eprintln!("Invalid --port '{raw}'. Expected 1..65535.");
                return 2;
            }
        },
    };
    let host = host_override
        .clone()
        .unwrap_or_else(|| "127.0.0.1".to_string());

    let strategy = match flag_value(rest, "--strategy") {
        Some(raw) => match ClusterTrainSyncStrategy::parse_loose(&raw) {
            Some(s) => Some(s),
            None => {
                eprintln!(
                    "Invalid --strategy '{raw}'. Expected 'diloco' or 'ddp' (syncDdpGloo)."
                );
                return 2;
            }
        },
        None => None,
    };

    let store = Arc::new(OfloConfigStore::new(
        OfloConfigStore::default_state_dir(),
        None,
    ));
    let client = OfloControlClient::new(Some(Arc::clone(&store)));
    let cfg_now = store.load();
    let allow_ll = oflo_core::allows_wired_link_local(&cfg_now)
        || cfg_now.cluster.transport_mode.allows_wired_link_local();

    match sub {
        "status" => {
            let res = client
                .get_cluster_train_status(&host, Some(port), None, allow_ll)
                .await;
            if res.ok {
                if let Some(st) = res.data {
                    if as_json {
                        println!("{}", serde_json::to_string_pretty(&st).unwrap_or_default());
                    } else {
                        println!(
                            "Cluster Training: {} | model={} | method={} | strategy={:?} | round={}/{} (done={}) | health={} | sync_every={} | participants={} ({} MB VRAM)",
                            if st.active { "ACTIVE" } else { "IDLE" },
                            if st.base_model.is_empty() { "-" } else { &st.base_model },
                            st.method,
                            st.sync_strategy,
                            st.current_round,
                            st.total_rounds,
                            st.completed_rounds.unwrap_or(0),
                            st.loop_health.as_deref().unwrap_or("-"),
                            st.sync_every_steps,
                            st.participants.len(),
                            st.combined_vram_mb
                        );
                    }
                    return 0;
                }
            }
            eprintln!(
                "cluster train status failed (HTTP {}): {}",
                res.status_code, res.error
            );
            1
        }
        "plan" => {
            let model_tag = flag_value(rest, "--model");
            let method = flag_value(rest, "--method");
            let sync_steps = flag_value(rest, "--sync-steps").and_then(|s| s.parse::<u32>().ok());
            let rounds = flag_value(rest, "--rounds").and_then(|s| s.parse::<u32>().ok());
            let offline = has_flag(rest, "--offline")
                || flag_value(rest, "--nodes").is_some()
                || flag_value(rest, "--host-contribute").is_some();

            let print_plan = |plan: &oflo_core::cluster::models::ClusterTrainingPlan| {
                if as_json {
                    println!("{}", serde_json::to_string_pretty(plan).unwrap_or_default());
                } else {
                    println!(
                        "Oflo Cluster Training Plan [{}] (method={}, strategy={:?}, sync_every={}, rounds={})",
                        plan.base_model,
                        plan.method,
                        plan.sync_strategy,
                        plan.sync_every_steps,
                        plan.total_rounds
                    );
                    println!(
                        "  Pooled GPUs: {} | Combined VRAM: {} MB | Network: {:?}",
                        plan.active_gpu_count, plan.combined_vram_mb, plan.network_link_mode
                    );
                    for p in &plan.participants {
                        println!(
                            "  Shard #{}: {} ({:?}, {}) -> {:.2}% ({} MB VRAM)",
                            p.shard_index, p.node_id, p.node_mode, p.gpu_name, p.shard_percent, p.vram_total_mb
                        );
                    }
                    for ex in &plan.excluded_nodes {
                        println!(
                            "  Excluded: {} ({:?}) -> {}",
                            ex.node_id,
                            ex.node_mode,
                            ex.excluded_reason.as_deref().unwrap_or("excluded")
                        );
                    }
                }
            };

            if !offline && (host_override.is_some() || port_flag.is_some()) {
                let req = ClusterTrainingPlanRequest {
                    base_model: model_tag,
                    method,
                    sync_strategy: strategy,
                    sync_every_steps: sync_steps,
                    total_rounds: rounds,
                    include_contributing_host: None,
                    nodes: None,
                    ..ClusterTrainingPlanRequest::default()
                };
                let res = client
                    .post_cluster_train_plan(&req, &host, Some(port), None, allow_ll)
                    .await;
                if res.ok {
                    if let Some(plan) = res.data {
                        print_plan(&plan);
                        return 0;
                    }
                }
                eprintln!(
                    "cluster train plan failed (HTTP {}): {}",
                    res.status_code, res.error
                );
                return 1;
            }

            if !offline {
                let req = ClusterTrainingPlanRequest {
                    base_model: model_tag.clone(),
                    method: method.clone(),
                    sync_strategy: strategy,
                    sync_every_steps: sync_steps,
                    total_rounds: rounds,
                    include_contributing_host: None,
                    nodes: None,
                    ..ClusterTrainingPlanRequest::default()
                };
                let res = client
                    .post_cluster_train_plan(&req, &host, Some(port), None, allow_ll)
                    .await;
                if res.ok {
                    if let Some(plan) = res.data {
                        print_plan(&plan);
                        return 0;
                    }
                }
            }

            // Local/offline deterministic shard planning fallback
            let cfg = store.load();
            let nodes_count = flag_value(rest, "--nodes")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(2);
            let vram_gb = flag_value(rest, "--vram")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(24);
            let host_contribute = flag_value(rest, "--host-contribute")
                .map(|s| !matches!(s.trim().to_ascii_lowercase().as_str(), "false" | "0" | "no" | "off"))
                .unwrap_or(cfg.cluster.contribute_host_hardware);
            let mut nodes = build_synthetic_topology(nodes_count, vram_gb, 64, 0);
            if let Some(second) = nodes.get_mut(1) {
                second.node_mode = ClusterMachineRole::Host;
                second.contribute_host_hardware = host_contribute;
            }
            let effective_model = model_tag
                .filter(|s| !s.trim().is_empty())
                .or_else(|| {
                    (!cfg.training.base_model_tag.trim().is_empty())
                        .then(|| cfg.training.base_model_tag.clone())
                })
                .or_else(|| {
                    (!cfg.active_model.tag.trim().is_empty()).then(|| cfg.active_model.tag.clone())
                })
                .unwrap_or_else(|| "qwen3-coder:30b".to_string());
            let effective_method = method.as_deref().unwrap_or_else(|| cfg.training.method.as_key());
            let plan = plan_cluster_training_shards(
                &effective_model,
                effective_method,
                &nodes,
                &cfg.cluster,
                strategy,
                sync_steps,
                rounds,
                None,
            );
            print_plan(&plan);
            0
        }
        "start" => {
            let explicit_continuous = if has_flag(rest, "--no-continuous") {
                Some(false)
            } else if has_flag(rest, "--continuous") {
                Some(true)
            } else {
                None
            };
            let req = ClusterTrainingPlanRequest {
                base_model: flag_value(rest, "--model"),
                method: flag_value(rest, "--method"),
                sync_strategy: strategy,
                sync_every_steps: flag_value(rest, "--sync-steps")
                    .and_then(|s| s.parse::<u32>().ok()),
                total_rounds: flag_value(rest, "--rounds").and_then(|s| s.parse::<u32>().ok()),
                include_contributing_host: None,
                nodes: None,
                continuous: explicit_continuous,
                steps_per_round: flag_value(rest, "--steps-per-round")
                    .and_then(|s| s.parse::<u32>().ok()),
                max_rounds: flag_value(rest, "--max-rounds").and_then(|s| s.parse::<u32>().ok()),
                max_consecutive_restarts: flag_value(rest, "--max-restarts")
                    .and_then(|s| s.parse::<u32>().ok()),
                rollback_eval_tolerance: flag_value(rest, "--rollback-eval-tolerance")
                    .and_then(|s| s.parse::<f64>().ok())
                    .filter(|v| v.is_finite() && *v >= 0.0),
                ..ClusterTrainingPlanRequest::default()
            };
            let res = client
                .post_cluster_train_start(&req, &host, Some(port), None, allow_ll)
                .await;
            if res.ok {
                if let Some(data) = res.data {
                    if as_json {
                        println!("{}", serde_json::to_string_pretty(&data).unwrap_or_default());
                    } else {
                        println!("{}", data.message);
                    }
                    return 0;
                }
            }
            eprintln!(
                "cluster train start failed (HTTP {}): {}",
                res.status_code, res.error
            );
            1
        }
        "stop" => {
            let res = client
                .post_cluster_train_stop(&host, Some(port), None, allow_ll)
                .await;
            if res.ok {
                if let Some(data) = res.data {
                    if as_json {
                        println!("{}", serde_json::to_string_pretty(&data).unwrap_or_default());
                    } else {
                        println!("{}", data.message);
                    }
                    return 0;
                }
            }
            eprintln!(
                "cluster train stop failed (HTTP {}): {}",
                res.status_code, res.error
            );
            1
        }
        _ => {
            eprintln!(
                "Usage: oflo-mcp cluster train <status|plan|start|stop> [--model <tag>] [--strategy diloco|ddp] [--host <ip>] [--port <u16>] [--json]"
            );
            2
        }
    }
}

/// Authoritative single control plane daemon (`oflo-mcp daemon [--port 11438]`).
/// Runs in ALL local roles (`Standalone`, `LanHost`, `ClusterServer`, `ClusterWorker`),
/// enforcing `0.0.0.0` + per-connection `LanAddressPolicy` on LAN/Cluster roles (loopback-only
/// on Standalone), supervising `oflo-engine :11436`, `jstack-router :11434`, and `oflo-rpc :50053`
/// inside Win32 Job Objects (`ZeroZombieChildGuard`) so daemon exit guarantees zero zombie engines.
pub async fn run_daemon_cli(args: &[String]) -> i32 {
    let state_dir = flag_value(args, "--state-dir")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(OfloConfigStore::default_state_dir);
    let store = OfloConfigStore::new(&state_dir, None);
    let role = store.load().effective_connectivity_role();
    let is_worker = matches!(role, ConnectivityRole::ClusterWorker) || has_flag(args, "--worker");
    run_cluster_daemon_cli(args, is_worker).await
}

/// Runs `oflo-mcp daemon`, `oflo-mcp cluster-daemon`, or headless `oflo-mcp worker` hosting
/// the authoritative `:11438` control plane with live GGUF catalog watcher and Win32 Job Object
/// child process supervision.
pub async fn run_cluster_daemon_cli(args: &[String], is_worker: bool) -> i32 {
    let port = match flag_value(args, "--port") {
        None => DEFAULT_CLUSTER_DAEMON_PORT,
        Some(raw) => match raw.trim().parse::<u16>().ok().filter(|&p| p > 0) {
            Some(p) => p,
            None => {
                eprintln!("Invalid --port '{raw}'. Expected 1..65535.");
                return 2;
            }
        },
    };
    let explicit_bind: Option<IpAddr> = match flag_value(args, "--bind") {
        None => None,
        Some(raw) => match raw.trim().parse::<IpAddr>() {
            Ok(ip) => Some(ip),
            Err(_) => {
                eprintln!("Invalid --bind '{raw}'. Expected an IP address.");
                return 2;
            }
        },
    };
    let state_dir = flag_value(args, "--state-dir")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(OfloConfigStore::default_state_dir);

    let store = Arc::new(OfloConfigStore::new(state_dir.clone(), None));
    if let Some(tok) = flag_value(args, "--token").filter(|s| !s.trim().is_empty()) {
        let mut sec = store.load_secrets();
        if is_worker {
            // Never clobber local host_auth_token when launched as a paired worker!
            sec.paired_host_token = tok;
        } else {
            sec.host_auth_token = tok;
        }
        let _ = store.save_secrets(&sec);
    }
    let _ = store.ensure_host_auth_token();

    if let Some(raw) = flag_value(args, "--cache-cap-gb") {
        match raw.trim().parse::<u64>() {
            Ok(cap_gb) => {
                let mut cfg = store.load();
                cfg.cluster.model_cache_cap_gb = cap_gb.max(1);
                let _ = store.save(cfg, false);
            }
            Err(_) => {
                eprintln!("Invalid --cache-cap-gb '{raw}'. Expected a positive integer.");
                return 2;
            }
        }
    }

    if is_worker {
        if let Some(join_ip) = flag_value(args, "--join") {
            let cfg_now = store.load();
            let allow_ll = oflo_core::allows_wired_link_local(&cfg_now)
                || cfg_now.cluster.transport_mode.allows_wired_link_local();
            if let Err(err) = lan_policy::validate_cluster_peer_ip(&join_ip, allow_ll) {
                eprintln!("Invalid --join Coordinator IP '{join_ip}': {err}");
                return 2;
            }
            let mut cfg = store.load();
            cfg.set_connectivity_role(ConnectivityRole::ClusterWorker);
            cfg.cluster.manual_peer_ips.retain(|ip| ip != &join_ip);
            cfg.cluster.manual_peer_ips.insert(0, join_ip);
            let _ = store.save(cfg, false);
        }
    }

    let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
    let sm = Arc::new(ServerModeController::new(None, None).with_repo_root(store.resolve_repo_root()));
    let sup = Arc::new(ClusterSupervisorState::new(Arc::clone(&store), Arc::clone(&pairing), sm));
    sup.enable_live_container_training(true);

    // Start live 500ms debounced GGUF directory watcher (`notify`) and perform initial scan.
    let _ = sup.catalog.rescan(None, None);
    let _ = sup.catalog.start_watcher();

    // Register training-staging bundle and active base model on coordinator when available
    let bundle_dir = flag_value(args, "--bundle-source")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| store.resolve_repo_root().join("local-aide").join("training-staging"));
    if bundle_dir.is_dir() {
        let _ = sup.register_training_bundle_dir(&bundle_dir);
    }
    if !is_worker {
        sup.register_active_model_for_relay();
    }

    // Bind `0.0.0.0` + per-connection `LanAddressPolicy` on LAN/Cluster roles (or `127.0.0.1`
    // in Standalone), unless caller provided an explicit `--bind <ip>`.
    let (bound_label, tx, handle) = if let Some(bind_ip) = explicit_bind {
        match start_cluster_daemon(Arc::clone(&sup), bind_ip, port).await {
            Ok((addr, tx, handle)) => (format!("http://{addr}"), tx, handle),
            Err(e) => {
                eprintln!("Failed starting control plane daemon on {bind_ip}:{port}: {e}");
                return 1;
            }
        }
    } else {
        match start_control_plane_daemon(Arc::clone(&sup), port).await {
            Ok((addr, tx, handle)) => (format!("http://{addr}"), tx, handle),
            Err(e) => {
                eprintln!("Failed starting control plane daemon on :{port}: {e}");
                return 1;
            }
        }
    };

    // If this node owns local inference (`Standalone | LanHost | ClusterServer`) and has a
    // complete active GGUF model, ensure the supervised Job-Object stack (`oflo-engine` +
    // `jstack-router`) is warm in the background unless `--no-autostart-engine` is set.
    let active_role = store.load().effective_connectivity_role();
    if active_role.owns_local_inference() && !has_flag(args, "--no-autostart-engine") {
        let sup_bg = Arc::clone(&sup);
        tokio::spawn(async move {
            let cfg_now = sup_bg.config_store.load();
            if !cfg_now.active_model.tag.trim().is_empty() {
                let _ = oflo_core::control_plane::ensure_engine_with_self_heal(
                    &sup_bg,
                    oflo_core::models::EngineEnsureRequest {
                        run_micro_probe: false,
                        force_restart: false,
                        force_cpu: false,
                        model_id: None,
                        timeout_secs: None,
                    },
                )
                .await;
            }
        });
    }

    // Advertise over multi-NIC UDP :11437 beacons only in LAN-hosting roles (never Standalone).
    let discovery_opt = if !is_worker && active_role.binds_lan() {
        let discovery = LanDiscoveryService::new(DISCOVERY_PORT);
        let beacon_profile = sup
            .local_profile
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let beacon_gpu_name = beacon_profile
            .gpus
            .first()
            .map(|g| g.name.clone())
            .unwrap_or_default();
        let beacon_vram_mb = beacon_profile.total_vram_mb().min(i32::MAX as u64) as i32;
        let store_for_mode = Arc::clone(&store);
        let store_for_pkt = Arc::clone(&store);
        discovery.start_cluster_beacon_with_mode_provider(
            move || {
                let c = store_for_mode.load();
                (c.cluster.transport_mode, c.cluster.preferred_nic_name.clone())
            },
            port,
            move |ip_str| {
                let c = store_for_pkt.load();
                let model = if !c.active_model.tag.trim().is_empty() {
                    c.active_model.tag.clone()
                } else {
                    "oflo-coordinator".to_string()
                };
                let slots = c.slots.resolved_count.clamp(1, 8);
                LanBeaconPacket {
                    proto: BEACON_PROTOCOL.to_string(),
                    host_name: c.machine_name.clone(),
                    lan_ip: ip_str.to_string(),
                    router_port: 11434,
                    monitor_port: 11435,
                    gpu_name: beacon_gpu_name.clone(),
                    vram_total_mb: beacon_vram_mb,
                    active_model: model,
                    slots,
                    pairing_open: false,
                }
            },
        );
        Some(discovery)
    } else {
        None
    };

    // Register live supervised WorkerAgent spawn factory so `oflo-mcp worker` can lazily spawn
    // or retarget its WorkerAgent whenever `/oflo/cluster/config` or `/oflo/node/join` delivers
    // Coordinator endpoints (eliminating split-brain where UI paired but daemon had no worker).
    type CliWorkerSlot = (
        tokio::sync::oneshot::Sender<()>,
        tokio::task::JoinHandle<()>,
    );
    let worker_slot: Arc<std::sync::Mutex<Option<CliWorkerSlot>>> =
        Arc::new(std::sync::Mutex::new(None));
    if is_worker {
        let sup_spawn = Arc::clone(&sup);
        let store_spawn = Arc::clone(&store);
        let slot_spawn = Arc::clone(&worker_slot);
        let state_dir_spawn = state_dir.clone();
        let bundle_dir_spawn = bundle_dir.clone();
        let spawn_fn = move |url: String, token: String| {
            let prev = slot_spawn.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some((old_tx, _old_h)) = prev {
                let _ = old_tx.send(());
            }
            let cfg = store_spawn.load();
            let route_wlc = lan_policy::select_matching_local_cluster_iface(
                parse_endpoint_ip(&url),
                cfg.cluster.transport_mode,
                cfg.cluster.preferred_nic_name.as_deref(),
            )
            .map(|c| {
                lan_policy::classify_wire_link_class(
                    IpAddr::V4(c.iface.address),
                    c.iface.link_class,
                )
            })
            .unwrap_or(WireLinkClass::LanWifi);
            let mut wcfg = WorkerAgentConfig::default_for_node(
                url.clone(),
                token,
                sup_spawn.node_id.clone(),
                cfg.machine_name.clone(),
                "host".to_string(),
                state_dir_spawn.clone(),
                store_spawn.resolve_engine_dir(),
            );
            for extra_ip in &cfg.cluster.manual_peer_ips {
                let trimmed = extra_ip.trim();
                if !trimmed.is_empty() && !sup_spawn.is_self_endpoint(trimmed, port) {
                    let cand = format!("http://{trimmed}:{DEFAULT_CLUSTER_DAEMON_PORT}");
                    if !cand.eq_ignore_ascii_case(&url)
                        && !wcfg
                            .backup_coordinator_urls
                            .iter()
                            .any(|b| b.eq_ignore_ascii_case(&cand))
                    {
                        wcfg.backup_coordinator_urls.push(cand);
                    }
                }
            }
            for h in [&cfg.lan_host, &cfg.last_known_lan_host].into_iter().flatten() {
                let trimmed = h.ip.trim();
                if !trimmed.is_empty() && !sup_spawn.is_self_endpoint(trimmed, port) {
                    let cand = format!("http://{trimmed}:{DEFAULT_CLUSTER_DAEMON_PORT}");
                    if !cand.eq_ignore_ascii_case(&url)
                        && !wcfg
                            .backup_coordinator_urls
                            .iter()
                            .any(|b| b.eq_ignore_ascii_case(&cand))
                    {
                        wcfg.backup_coordinator_urls.push(cand);
                    }
                }
            }
            wcfg.bundle_source_dir = Some(bundle_dir_spawn.clone());
            wcfg.transport_mode = cfg.cluster.transport_mode;
            wcfg.preferred_nic_name = cfg.cluster.preferred_nic_name.clone();
            wcfg.contribute_hardware = cfg.cluster.contribute_host_hardware;
            wcfg.lease_ttl_sec = resolve_lease_ttl_for_link(
                route_wlc,
                Some(cfg.cluster.lease_ttl_sec),
                DEFAULT_LEASE_TTL_SEC,
            );
            wcfg.model_cache_cap_gb = cfg.cluster.model_cache_cap_gb;
            wcfg.local_daemon_port = port;
            let (agent, wtx, wh) =
                spawn_worker_agent(wcfg, Arc::clone(&sup_spawn.worker_wake_notify));
            let wc = agent.control_handle();
            let sup_cb = Arc::clone(&sup_spawn);
            agent.set_snapshot_callback(Arc::new(move |snap| {
                let throughput = if matches!(
                    snap.phase,
                    oflo_core::cluster::models::WorkerPhase::Training
                        | oflo_core::cluster::models::WorkerPhase::PullingShard
                        | oflo_core::cluster::models::WorkerPhase::UploadingDelta
                        | oflo_core::cluster::models::WorkerPhase::EvalOffload
                ) {
                    *sup_cb
                        .local_worker_throughput
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                } else {
                    None
                };
                sup_cb.set_local_worker_snapshot(
                    snap.phase,
                    snap.worker_error,
                    snap.sync_progress_pct,
                    throughput,
                    Some(snap.active_work_unit),
                );
            }));
            *slot_spawn.lock().unwrap_or_else(|e| e.into_inner()) = Some((wtx, wh));
            Some(wc)
        };
        let spawn_arc: oflo_core::cluster::supervisor::WorkerSpawnFactory = Arc::new(spawn_fn);
        sup.set_worker_spawn_factory(Arc::clone(&spawn_arc));

        let cfg = store.load();
        let coord_url = flag_value(args, "--coordinator-url")
            .or_else(|| {
                flag_value(args, "--join")
                    .map(|ip| format!("http://{ip}:{DEFAULT_CLUSTER_DAEMON_PORT}"))
            })
            .or_else(|| {
                cfg.lan_host
                    .as_ref()
                    .filter(|h| !h.ip.trim().is_empty() && !sup.is_self_endpoint(h.ip.trim(), port))
                    .map(|h| format!("http://{}:{DEFAULT_CLUSTER_DAEMON_PORT}", h.ip.trim()))
            })
            .or_else(|| {
                cfg.cluster
                    .manual_peer_ips
                    .iter()
                    .find(|ip| !ip.trim().is_empty() && !sup.is_self_endpoint(ip.trim(), port))
                    .map(|ip| format!("http://{}:{DEFAULT_CLUSTER_DAEMON_PORT}", ip.trim()))
            });
        if let Some(url) = coord_url {
            let token = pairing
                .get_paired_host_token()
                .or_else(|| pairing.get_expected_host_token())
                .unwrap_or_default();
            if let Some(wc) = spawn_arc(url, token) {
                sup.attach_worker_control(wc);
            }
        }
    }

    eprintln!(
        "oflo-mcp {} listening on {} (role={:?})",
        if is_worker { "worker" } else { "daemon" },
        bound_label,
        active_role
    );
    let _ = tokio::signal::ctrl_c().await;
    sup.process_supervisor.stop_all();
    let _ = sup.stop_container_training("daemon_shutdown", None).await;
    if let Some(discovery) = discovery_opt {
        discovery.stop_host_beacon();
    }
    let active_worker = worker_slot.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some((wtx, wh)) = active_worker {
        let _ = wtx.send(());
        let _ = wh.await;
    }
    let _ = tx.send(());
    let _ = handle.await;
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn cluster_cli_sim_plan_and_bench_succeed_with_lossless_parity() {
        let code_sim = run_cluster_cli(&[
            "sim".into(),
            "--model".into(),
            "deepseek-v4.1".into(),
            "--json".into(),
        ])
        .await;
        assert_eq!(code_sim, 0);

        let code_plan = run_cluster_cli(&[
            "plan".into(),
            "--model".into(),
            "glm-4.5-air".into(),
            "--json".into(),
        ])
        .await;
        assert_eq!(code_plan, 0);

        let report = execute_sim_rtt_benchmark(&[0.5, 12.0], 40, true)
            .await
            .expect("sim bench report");
        assert!(report.ok);
        assert_eq!(report.rtt_results.len(), 2);
        for r in &report.rtt_results {
            assert!(r.lossless_exact_match);
            assert!(r.kv_exact_match);
            assert!(r.speedup_vs_naive > 2.0);
        }
        assert!(report.helper_kill_tested);
        assert!(report.helper_kill_zero_error);
        assert!(report.helper_kill_exact_match);
    }

    #[tokio::test]
    async fn cluster_train_cli_supports_plan_start_status_stop_against_live_daemon() {
        use tempfile::TempDir;

        // 1. Offline plan command works with both strategies & rejects invalid strategy
        assert_eq!(
            run_cluster_cli(&[
                "train".into(),
                "plan".into(),
                "--offline".into(),
                "--model".into(),
                "qwen3-coder:30b".into(),
                "--strategy".into(),
                "diloco".into(),
                "--json".into(),
            ])
            .await,
            0
        );
        assert_eq!(
            run_cluster_cli(&[
                "train".into(),
                "plan".into(),
                "--offline".into(),
                "--strategy".into(),
                "ddp".into(),
                "--host-contribute".into(),
                "false".into(),
                "--json".into(),
            ])
            .await,
            0
        );
        assert_eq!(
            run_cluster_cli(&[
                "train".into(),
                "plan".into(),
                "--strategy".into(),
                "invalid-strat".into(),
            ])
            .await,
            2
        );

        // 2. Live daemon round-trip: plan -> start -> status -> stop via CLI flags
        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        std::fs::create_dir_all(&state_dir).unwrap();
        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let _ = store.ensure_host_auth_token();
        let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
        let sm = Arc::new(ServerModeController::new(None, Some(state_dir)));
        let sup = Arc::new(ClusterSupervisorState::new(store, pairing, sm));
        {
            let mut local = sup.local_profile.lock().unwrap();
            local.gpus = vec![GpuDeviceSpec {
                index: 0,
                name: "RTX 4090".into(),
                vram_total_mb: 24_576,
                vram_free_mb: 22_000,
                mem_bw_gbps: 1008.0,
                compute_tflops_fp16: 165.0,
                pcie_gen: 4,
                pcie_lanes: 16,
                bw_provenance: "measured".into(),
            }];
        }

        let (addr, tx, handle) = start_cluster_daemon(sup, IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
            .await
            .unwrap();
        let port_str = addr.port().to_string();

        assert_eq!(
            run_cluster_cli(&[
                "train".into(),
                "plan".into(),
                "--host".into(),
                "127.0.0.1".into(),
                "--port".into(),
                port_str.clone(),
                "--model".into(),
                "qwen3-coder:30b".into(),
                "--strategy".into(),
                "diloco".into(),
                "--json".into(),
            ])
            .await,
            0
        );
        assert_eq!(
            run_cluster_cli(&[
                "train".into(),
                "start".into(),
                "--host".into(),
                "127.0.0.1".into(),
                "--port".into(),
                port_str.clone(),
                "--model".into(),
                "qwen3-coder:30b".into(),
                "--strategy".into(),
                "diloco".into(),
                "--json".into(),
            ])
            .await,
            0
        );
        assert_eq!(
            run_cluster_cli(&[
                "train".into(),
                "status".into(),
                "--host".into(),
                "127.0.0.1".into(),
                "--port".into(),
                port_str.clone(),
                "--json".into(),
            ])
            .await,
            0
        );
        assert_eq!(
            run_cluster_cli(&[
                "train".into(),
                "stop".into(),
                "--host".into(),
                "127.0.0.1".into(),
                "--port".into(),
                port_str,
                "--json".into(),
            ])
            .await,
            0
        );

        let _ = tx.send(());
        let _ = handle.await;
    }
}
