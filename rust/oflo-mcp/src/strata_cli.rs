//! `oflo-mcp strata <plan|bench|status>` CLI.
//!
//! Computes zero-allowlist 3-tier Strata placement plans, Server-PC-first Roofline forecasts
//! (including DeepSeek-V4.1-Flash-1214 on Samsung 9100 Pro Gen 5 NVMe), and active binary/calibration
//! diagnostics.

use oflo_core::strata::{
    emit_llama_server_args, from_gguf_paths, hardware_preset_cluster_server24_host16,
    hardware_preset_host_5080_solo, hardware_preset_server_blackwell_solo, preset_by_name,
    probe_binary_caps, resolve_strata_or_standard_exe, solve_topology_plan, ClusterTopology,
    NvmeGen, StrataBinaryCaps, StrataCalibrationStore, StrataMode, StrataModelGeometry,
    StrataOffloadDirective, StrataSolvePolicy, StrataTopologyPlan,
};
use oflo_core::OfloConfigStore;
use serde_json::json;
use std::path::{Path, PathBuf};

fn flag_value(args: &[String], flag: &str) -> Option<String> {
    let prefix = format!("{flag}=");
    for i in 0..args.len() {
        if args[i] == flag {
            return args.get(i + 1).cloned();
        }
        if let Some(rest) = args[i].strip_prefix(&prefix) {
            return Some(rest.to_string());
        }
    }
    None
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn resolve_geometry(model_arg: Option<&str>) -> Result<StrataModelGeometry, String> {
    let raw = model_arg.unwrap_or("deepseek-v4.1-flash-1214:ud-iq2_xxs").trim();
    if let Some(preset) = preset_by_name(raw) {
        return Ok(preset);
    }
    let p = Path::new(raw);
    if p.is_file() {
        let mut shards = vec![p.to_path_buf()];
        if let Some(parent) = p.parent() {
            if let Some(stem) = p.file_name().and_then(|s| s.to_str()) {
                if stem.contains("-00001-of-") {
                    if let Ok(rd) = std::fs::read_dir(parent) {
                        let prefix = stem.split("-00001-of-").next().unwrap_or("");
                        let mut found: Vec<PathBuf> = rd
                            .flatten()
                            .map(|e| e.path())
                            .filter(|pp| {
                                pp.file_name()
                                    .and_then(|s| s.to_str())
                                    .is_some_and(|n| n.starts_with(prefix) && n.ends_with(".gguf"))
                            })
                            .collect();
                        found.sort();
                        if !found.is_empty() {
                            shards = found;
                        }
                    }
                }
            }
        }
        let id = p.file_stem().and_then(|s| s.to_str()).unwrap_or("local-gguf");
        return from_gguf_paths(id, "", &shards)
            .ok_or_else(|| format!("Failed to parse GGUF header from '{}'", p.display()));
    }
    Err(format!(
        "Unknown model preset or missing GGUF path '{raw}'. Supported presets: deepseek-v4.1-flash-1214:ud-iq1_s, deepseek-v4.1-flash-1214:ud-iq2_xxs, deepseek-v4.1-flash-1214:q4_k_xl, glm-4.5-air:iq4_xs, llama-4-scout:q4_k_m"
    ))
}

fn resolve_topology(topo_arg: Option<&str>, nvme_arg: Option<&str>) -> ClusterTopology {
    let mut topo = match topo_arg.unwrap_or("cluster-server24+host16").trim().to_ascii_lowercase().as_str() {
        "server-solo" | "server-blackwell-solo" | "server" | "blackwell" | "24g" => {
            hardware_preset_server_blackwell_solo()
        }
        "host-solo" | "host-5080-solo" | "host" | "5080" | "16g" | "solo" => {
            hardware_preset_host_5080_solo()
        }
        _ => hardware_preset_cluster_server24_host16(),
    };
    if let Some(raw_nvme) = nvme_arg {
        topo = topo.with_nvme_override(NvmeGen::parse_loose(raw_nvme));
    }
    topo
}

fn print_plan_human(geom: &StrataModelGeometry, plan: &StrataTopologyPlan) {
    let (cache_mib, cpu_share, mailbox) = match &plan.offload {
        StrataOffloadDirective::MoeTiered {
            effective_coord_cache_mib,
            moe_cache_cpu_share,
            use_cuda_mailbox,
            ..
        } => (*effective_coord_cache_mib, *moe_cache_cpu_share, *use_cuda_mailbox),
        _ => (0, 0.0, false),
    };
    println!(
        "Strata Plan: {} [{}] ({})",
        geom.model_id,
        plan.fit_tier.badge_label(),
        plan.forecast.provenance
    );
    println!(
        "  Coordinator : {} (server_primary={}, layers={}, remote_layers={}, rpc={:?})",
        plan.primary_host_name,
        plan.is_server_primary,
        plan.coord_layers,
        plan.remote_layers,
        plan.rpc_endpoints
    );
    println!(
        "  Memory/IO   : cache={} MiB, cpu_share={:.2}, load={}, lazy={}, -ub={}, mailbox={}",
        cache_mib,
        cpu_share,
        plan.load_mode.as_cli_value(),
        plan.lazy_mode.as_cli_value(),
        plan.ubatch_size,
        mailbox
    );
    println!(
        "  Forecast    : 1-tok {:.1} t/s | MTP {:.1} t/s | floor {:.1} t/s | 2K prefill {:.0} t/s ({:.2}s TTFT)",
        plan.forecast.decode_tok_per_sec,
        plan.forecast.decode_tok_per_sec_mtp,
        plan.forecast.decode_tok_per_sec_uniform_floor,
        plan.forecast.prefill_tok_per_sec_2k,
        plan.forecast.ttft_2k_ms / 1000.0
    );
    println!(
        "  Hit Split   : VRAM {:.1}% / RAM {:.1}% / NVMe {:.1}% ({:.0} MB/tok NVMe, bottleneck={})",
        plan.forecast.expected_vram_hit_rate * 100.0,
        plan.forecast.expected_ram_hit_rate * 100.0,
        plan.forecast.expected_nvme_miss_rate * 100.0,
        plan.forecast.nvme_mb_per_tok,
        plan.forecast.bottleneck_tier
    );
    for adv in &plan.advisories {
        println!("  Advisory    : {adv}");
    }
}

pub async fn run_strata_cli(args: &[String]) -> i32 {
    if args.iter().any(|a| matches!(a.as_str(), "--help" | "-h" | "help")) {
        eprintln!("Usage: oflo-mcp strata <plan|bench|status> [--model <path|preset>] [--topology <server-solo|cluster-server24+host16|host-solo>] [--nvme <gen5|gen4|sata>] [--json]");
        return 0;
    }
    let sub = args.first().map(String::as_str).unwrap_or("plan");
    let rest = if args.is_empty() { args } else { &args[1..] };
    let as_json = has_flag(rest, "--json");

    match sub {
        "plan" => {
            let geom = match resolve_geometry(flag_value(rest, "--model").as_deref()) {
                Ok(g) => g,
                Err(e) => {
                    eprintln!("strata plan error: {e}");
                    return 2;
                }
            };
            let topo = resolve_topology(
                flag_value(rest, "--topology").as_deref(),
                flag_value(rest, "--nvme").as_deref(),
            );
            let mode = flag_value(rest, "--strata")
                .map(|s| StrataMode::parse_loose(&s))
                .unwrap_or(StrataMode::Auto);
            let policy = StrataSolvePolicy {
                strata_mode: mode,
                ..Default::default()
            };
            let caps = if has_flag(rest, "--accelerated") {
                StrataBinaryCaps::strata_accelerated(PathBuf::from("engine/oflo-engine.exe"))
            } else {
                StrataBinaryCaps::stock_b13642(PathBuf::from("engine/oflo-engine.exe"))
            };
            let plan = solve_topology_plan(&geom, &topo, &policy, &caps, None);
            let cli_args = emit_llama_server_args(&plan, "127.0.0.1", 11436, "<model.gguf>", None);
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "geometry": geom,
                        "plan": plan,
                        "llamaServerArgs": cli_args
                    }))
                    .unwrap_or_default()
                );
            } else {
                print_plan_human(&geom, &plan);
            }
            0
        }
        "bench" => {
            let quants = [
                "deepseek-v4.1-flash-1214:ud-iq1_s",
                "deepseek-v4.1-flash-1214:ud-iq2_xxs",
                "deepseek-v4.1-flash-1214:q4_k_xl",
            ];
            let scenarios: [(&str, ClusterTopology, bool); 4] = [
                ("Primary Workstation Solo (24G/32G)", hardware_preset_server_blackwell_solo(), false),
                ("2-Node Cluster Baseline (24G+16G)", hardware_preset_cluster_server24_host16(), false),
                ("2-Node Cluster Strata Native (24G+16G)", hardware_preset_cluster_server24_host16(), true),
                ("Peer Workstation Solo (16G/32G)", hardware_preset_host_5080_solo(), false),
            ];
            let policy = StrataSolvePolicy::default();
            let mut rows = Vec::new();
            for (label, topo, accel) in &scenarios {
                let caps = if *accel {
                    StrataBinaryCaps::oflo_engine_native(PathBuf::from("engine/oflo-engine.exe"))
                } else {
                    StrataBinaryCaps::stock_b13642(PathBuf::from("engine/oflo-engine.exe"))
                };
                for q in &quants {
                    if let Some(geom) = preset_by_name(q) {
                        let plan = solve_topology_plan(&geom, topo, &policy, &caps, None);
                        rows.push(json!({
                            "scenario": label,
                            "quant": geom.quantization,
                            "remoteLayers": plan.remote_layers,
                            "coordCacheMiB": plan.summary().coord_moe_cache_mib,
                            "decodeTps": (plan.forecast.decode_tok_per_sec * 10.0).round() / 10.0,
                            "mtpTps": (plan.forecast.decode_tok_per_sec_mtp * 10.0).round() / 10.0,
                            "floorTps": (plan.forecast.decode_tok_per_sec_uniform_floor * 10.0).round() / 10.0,
                            "ttft2kSec": (plan.forecast.ttft_2k_ms / 10.0).round() / 100.0,
                            "nvmeMbPerTok": plan.forecast.nvme_mb_per_tok.round(),
                            "provenance": plan.forecast.provenance,
                        }));
                    }
                }
            }
            if as_json {
                println!("{}", serde_json::to_string_pretty(&rows).unwrap_or_default());
            } else {
                println!("DeepSeek-V4.1-Flash-1214 Forecast (Samsung 9100 Pro Gen 5 NVMe, modeled):");
                for r in &rows {
                    println!(
                        "  {:40} | {:10} | remL={:1} | cache={:5} MiB | 1t={:4.1} | mtp={:4.1} | floor={:4.1} | 2K TTFT={:5.2}s",
                        r["scenario"].as_str().unwrap_or(""),
                        r["quant"].as_str().unwrap_or(""),
                        r["remoteLayers"].as_u64().unwrap_or(0),
                        r["coordCacheMiB"].as_u64().unwrap_or(0),
                        r["decodeTps"].as_f64().unwrap_or(0.0),
                        r["mtpTps"].as_f64().unwrap_or(0.0),
                        r["floorTps"].as_f64().unwrap_or(0.0),
                        r["ttft2kSec"].as_f64().unwrap_or(0.0),
                    );
                }
            }
            0
        }
        "status" => {
            let store = OfloConfigStore::new(OfloConfigStore::default_state_dir(), None);
            let cfg = store.load();
            let engine_dir = store.resolve_engine_dir();
            let exe = resolve_strata_or_standard_exe(&engine_dir);
            let caps = probe_binary_caps(&exe);
            let cal = StrataCalibrationStore::load(store.state_dir());
            let payload = json!({
                "strataMode": cfg.strata_mode,
                "activeEngineExe": exe,
                "binaryCaps": caps,
                "calibrationEntries": cal.entries.len(),
            });
            if as_json {
                println!("{}", serde_json::to_string_pretty(&payload).unwrap_or_default());
            } else {
                println!(
                    "Strata Status: mode={} binary={} accelerated={} split={:?} calibrated_models={}",
                    cfg.strata_mode.as_str(),
                    exe.display(),
                    caps.is_strata_accelerated,
                    caps.moe_cache_split_behavior,
                    cal.entries.len()
                );
            }
            0
        }
        other => {
            eprintln!("Unknown strata subcommand '{other}'. Use: plan | bench | status");
            2
        }
    }
}
