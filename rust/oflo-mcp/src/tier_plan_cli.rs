//! `oflo-mcp tier-plan` CLI subcommand: probes real local CUDA GPUs, host RAM, and storage
//! drives (with optional override flags) and emits a self-verified 4-tier offload plan for any
//! local GGUF file, Ollama model tag, or calibrated preset.

use oflo_core::cluster::models::GpuDeviceSpec;
use oflo_core::cluster::profiler::probe_fixed_storage_drives;
use oflo_core::cluster::roofline::find_preset;
use oflo_core::{
    build_llama_server_args, ContextWindowMode, ExpertProfileStore, HotLayerPriority,
    OfloConfigStore, OllamaCatalogService, SlotAllocationMode, TieredOffloadInput,
    TieredOffloadPlanner, TieredOffloadPolicy,
};
use serde_json::json;
use std::path::Path;
use std::sync::Arc;

pub fn run_cli(args: &[String]) -> i32 {
    let mut model_arg = String::new();
    let mut policy_override: Option<TieredOffloadPolicy> = None;
    let mut priority_override: Option<HotLayerPriority> = None;
    let mut vram_mb_override: Option<u64> = None;
    let mut ram_mb_override: Option<u64> = None;
    let mut gpu_count_override: Option<usize> = None;
    let mut want_json = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => {
                i += 1;
                if i < args.len() {
                    model_arg = args[i].trim().to_string();
                }
            }
            "--policy" => {
                i += 1;
                if i < args.len() {
                    policy_override = Some(TieredOffloadPolicy::parse_loose(&args[i]));
                }
            }
            "--priority" => {
                i += 1;
                if i < args.len() {
                    priority_override = Some(HotLayerPriority::parse_loose(&args[i]));
                }
            }
            "--vram-mb" => {
                i += 1;
                if i < args.len() {
                    vram_mb_override = args[i].trim().parse::<u64>().ok();
                }
            }
            "--ram-mb" => {
                i += 1;
                if i < args.len() {
                    ram_mb_override = args[i].trim().parse::<u64>().ok();
                }
            }
            "--gpu-count" => {
                i += 1;
                if i < args.len() {
                    gpu_count_override = args[i].trim().parse::<usize>().ok();
                }
            }
            "--json" => want_json = true,
            other if other.starts_with("--model=") => {
                model_arg = other["--model=".len()..].trim().to_string();
            }
            other if other.starts_with("--policy=") => {
                policy_override = Some(TieredOffloadPolicy::parse_loose(&other["--policy=".len()..]));
            }
            other if other.starts_with("--priority=") => {
                priority_override =
                    Some(HotLayerPriority::parse_loose(&other["--priority=".len()..]));
            }
            other if !other.starts_with('-') && model_arg.is_empty() => {
                model_arg = other.trim().to_string();
            }
            _ => {}
        }
        i += 1;
    }

    if model_arg.is_empty() {
        eprintln!(
            "Usage: oflo-mcp tier-plan --model <tag|gguf|preset> [--policy auto|vram-only|vram-ram|vram-ram-nvme] [--priority edge-first|sequential] [--vram-mb N] [--ram-mb N] [--gpu-count N] [--json]"
        );
        return 2;
    }

    let store = Arc::new(OfloConfigStore::new(OfloConfigStore::default_state_dir(), None));
    let cfg = store.load();
    let mut tier_cfg = cfg.tiered_offload.sanitized();
    if let Some(p) = policy_override {
        tier_cfg.policy = p;
    }
    if let Some(pr) = priority_override {
        tier_cfg.hot_layer_priority = pr;
    }

    let mut local_gpus = oflo_core::slots::query_all_nvidia_gpus();
    if let Some(ov_mb) = vram_mb_override {
        let count = gpu_count_override.unwrap_or(1).max(1);
        local_gpus = (0..count)
            .map(|idx| GpuDeviceSpec {
                index: idx as u32,
                name: format!("CUDA{idx}"),
                vram_total_mb: ov_mb,
                vram_free_mb: ov_mb,
                mem_bw_gbps: 960.0,
                compute_tflops_fp16: 112.0,
                pcie_gen: 5,
                pcie_lanes: 16,
                bw_provenance: "override".to_string(),
            })
            .collect();
    } else if let Some(cnt) = gpu_count_override {
        if cnt > local_gpus.len() && !local_gpus.is_empty() {
            let template = local_gpus[0].clone();
            for idx in local_gpus.len()..cnt {
                let mut g = template.clone();
                g.index = idx as u32;
                local_gpus.push(g);
            }
        } else if cnt < local_gpus.len() {
            local_gpus.truncate(cnt);
        }
    }

    let (ram_total_mb, ram_free_mb) = if let Some(ov_ram) = ram_mb_override {
        (ov_ram, ov_ram)
    } else {
        oflo_core::slots::probe_total_and_free_ram_mb()
    };
    let drives = probe_fixed_storage_drives(false);

    let catalog = OllamaCatalogService::new(Arc::clone(&store));
    let models_dir = store.resolve_default_ollama_models_dir(Some(&cfg));
    let vram_probe_i64 = local_gpus.first().map(|g| g.vram_total_mb as i64).unwrap_or(0);

    let (model_profile, gguf_header) = if Path::new(&model_arg).is_file() {
        let p = Path::new(&model_arg);
        let hdr = oflo_core::gguf::read_gguf_header_from_path(p);
        let prof = oflo_core::gguf::build_moe_model_profile_from_paths(&model_arg, &[model_arg.clone()])
            .ok_or_else(|| format!("Failed parsing GGUF file '{}'", p.display()));
        match prof {
            Ok(pr) => (pr, hdr),
            Err(e) => {
                eprintln!("{e}");
                return 1;
            }
        }
    } else if let Some(desc) = catalog.find_by_tag(&model_arg, vram_probe_i64, Some(&models_dir)) {
        let hdr = desc
            .shard_paths
            .first()
            .and_then(|s| oflo_core::gguf::read_gguf_header_from_path(Path::new(s)))
            .or(desc.gguf);
        let prof = oflo_core::gguf::build_moe_model_profile_from_paths(&desc.tag, &desc.shard_paths)
            .ok_or_else(|| format!("Failed building model profile for '{}'", desc.tag));
        match prof {
            Ok(pr) => (pr, hdr),
            Err(e) => {
                eprintln!("{e}");
                return 1;
            }
        }
    } else if let Some(preset) = find_preset(&model_arg) {
        (preset, None)
    } else {
        let msg = format!(
            "Model '{}' not found as GGUF path, Ollama tag, or built-in preset (try: deepseek-v4.1-1214:iq1_s, llama-3.3-70b:q4_k_m, qwen3-30b-a3b:iq4_xs).",
            model_arg
        );
        if want_json {
            println!("{}", serde_json::to_string_pretty(&json!({ "ok": false, "error": msg })).unwrap_or_default());
        } else {
            eprintln!("{msg}");
        }
        return 1;
    };

    let profile_override = ExpertProfileStore::load_for_model(
        store.state_dir(),
        tier_cfg.expert_profile_dir.as_deref(),
        &model_profile.model_id,
    );
    let logical_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);

    let input = TieredOffloadInput {
        model: &model_profile,
        gguf: gguf_header.as_ref(),
        local_gpus: &local_gpus,
        ram_total_mb,
        ram_free_mb,
        ram_bw_gbps: 80.0,
        drives: &drives,
        cluster_nodes: &[],
        cluster_config: Some(&cfg.cluster),
        logical_cores,
        slot_mode: SlotAllocationMode::Auto,
        manual_slots: None,
        requested_kv: Some("auto"),
        context_mode: ContextWindowMode::Auto,
        manual_context_tokens: None,
        config: &tier_cfg,
        profile_override: profile_override.as_ref(),
        tier_override: None,
    };

    let plan = match TieredOffloadPlanner::solve(&input) {
        Ok(p) => p,
        Err(e) => {
            if want_json {
                println!("{}", serde_json::to_string_pretty(&json!({ "ok": false, "error": e })).unwrap_or_default());
            } else {
                eprintln!("tier-plan error: {e}");
            }
            return 1;
        }
    };

    let synth_cfg = json!({
        "nGpuLayers": plan.n_gpu_layers,
        "loadMode": plan.load_mode.as_cli_str(),
        "fitOff": plan.disable_llama_fit,
        "nParallel": plan.recommended_slots,
        "ctxTotal": plan.recommended_ctx_total,
        "kvUnified": true,
        "kvUnifiedPerSlot": plan.recommended_ctx_per_slot,
        "kvType": plan.recommended_kv_type,
        "specType": plan.recommended_spec_type,
        "specDraftNMax": plan.spec_draft_n_max,
        "threads": plan.decode_threads,
        "threadsBatch": plan.batch_threads,
        "tensorOverrides": plan.tensor_overrides,
        "deviceOrder": plan.device_order,
        "splitMode": plan.split_mode,
        "tensorSplit": plan.tensor_split,
        "rpcEndpoints": plan.rpc_endpoints,
    });
    let llama_args = build_llama_server_args(&synth_cfg, "127.0.0.1", 11436, &plan.model_tag);

    if want_json {
        let out = json!({
            "ok": true,
            "localGpuCount": local_gpus.len(),
            "localGpus": local_gpus,
            "ramTotalMb": ram_total_mb,
            "ramFreeMb": ram_free_mb,
            "plan": plan,
            "llamaServerArgs": llama_args,
        });
        println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
    } else {
        println!(
            "Model: {} ({}, {}L, moe={})",
            plan.model_tag, plan.architecture, plan.block_count, plan.is_moe
        );
        println!(
            "Resolved Tier: {} | Load Mode: {} | Slots: {} | KV: {} | Spec: {}",
            plan.resolved_tier.as_str(),
            plan.load_mode.as_cli_str(),
            plan.recommended_slots,
            plan.recommended_kv_type,
            plan.recommended_spec_type
        );
        println!(
            "Memory Split: VRAM {}/{} MiB | RAM {}/{} MiB | NVMe {} MiB ({})",
            plan.vram_used_mb,
            plan.vram_budget_mb,
            plan.ram_used_mb,
            plan.ram_budget_mb,
            plan.nvme_spill_mb,
            plan.nvme_drive_path.as_deref().unwrap_or("none")
        );
        if !plan.device_order.is_empty() {
            println!(
                "CUDA Devices: {} | Split: {}",
                plan.device_order.join(","),
                plan.tensor_split.as_deref().unwrap_or("default")
            );
        }
        println!(
            "Roofline Forecast: {:.2} tok/s decode | {:.2} tok/s prefill | Bottleneck: {}",
            plan.estimated_decode_tok_s, plan.estimated_prefill_tok_s, plan.limiting_bottleneck
        );
    }
    0
}
