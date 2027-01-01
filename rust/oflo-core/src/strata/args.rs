//! Canonical `llama-server` and `oflo-verifyd` CLI argument, environment, and `engine-config.json`
//! emitters driven strictly from [`StrataTopologyPlan`].

use crate::strata::{StrataLazyMode, StrataMode, StrataOffloadDirective, StrataTopologyPlan};
use serde_json::{json, Map, Value};
use std::path::Path;

/// Normalizes a `-ot` / `--override-tensor` rule for `llama.cpp` b13642+.
///
/// In `ggml-rpc`, `--device` accepts `RPC0`, but `-ot` resolves **buffer type** names which
/// include the bracketed endpoint: `RPC0[192.168.0.49:50052]`. Bare `=RPC0` fails CLI parsing
/// with `error while handling argument "-ot": unknown buffer type`.
///
/// - Rewrites bare `pattern=RPC<idx>` to `pattern=RPC<idx>[<rpc_endpoints[idx]>]`.
/// - Drops `RPC<idx>` rules when no matching RPC endpoint is active (e.g. Solo fallback).
pub fn normalize_tensor_override_for_rpc(
    raw_rule: &str,
    rpc_endpoints: &[String],
) -> Option<String> {
    let trimmed = raw_rule.trim();
    if trimmed.is_empty() {
        return None;
    }
    let Some((pattern, raw_dev)) = trimmed.rsplit_once('=') else {
        return Some(trimmed.to_string());
    };
    let pat = pattern.trim();
    let dev = raw_dev.trim();
    if pat.is_empty() || dev.is_empty() {
        return None;
    }
    if let Some(rest) = dev.strip_prefix("RPC") {
        if let Some((idx_str, bracket_rest)) = rest.split_once('[') {
            if !idx_str.is_empty() && idx_str.chars().all(|c| c.is_ascii_digit()) {
                let idx: usize = idx_str.parse().ok()?;
                if idx >= rpc_endpoints.len() {
                    return None;
                }
                let ep = bracket_rest.trim_end_matches(']').trim();
                if ep.is_empty() {
                    return Some(format!("{pat}=RPC{idx}[{}]", rpc_endpoints[idx].trim()));
                }
                return Some(format!("{pat}=RPC{idx}[{ep}]"));
            }
        } else if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
            let idx: usize = rest.parse().ok()?;
            let ep = rpc_endpoints.get(idx)?.trim();
            if ep.is_empty() {
                return None;
            }
            return Some(format!("{pat}=RPC{idx}[{ep}]"));
        }
    }
    Some(format!("{pat}={dev}"))
}

/// Emits canonical `llama-server` command-line arguments from a solved [`StrataTopologyPlan`].
///
/// Enforces all empirical `b13642+` invariants:
/// - `--rpc` is ALWAYS emitted BEFORE `--device` so `llama.cpp` registers `RPC0..N` first.
/// - `--fit off` is emitted whenever Strata offload or RPC pooling is active.
/// - `-cram 0` and `--no-cache-idle-slots` prevent host RAM bloat behind Strata's cache tiers.
/// - `--kv-offload-dir` is never emitted on Windows.
pub fn emit_llama_server_args(
    plan: &StrataTopologyPlan,
    host: &str,
    port: u16,
    model_path: &str,
    base_cfg: Option<&Value>,
) -> Vec<String> {
    let is_full_gpu = matches!(plan.offload, StrataOffloadDirective::FullGpu);
    let log_verbosity = base_cfg
        .and_then(|c| c.get("logVerbosity"))
        .and_then(Value::as_i64)
        .unwrap_or(1);
    let flash_attn = base_cfg
        .and_then(|c| c.get("flashAttn"))
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let slot_sim = base_cfg
        .and_then(|c| c.get("slotPromptSimilarity"))
        .and_then(Value::as_f64)
        .unwrap_or(0.10);
    let cont_batching = base_cfg
        .and_then(|c| c.get("contBatching"))
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let kv_unified = base_cfg
        .and_then(|c| c.get("kvUnified"))
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let default_prio = if is_full_gpu { 0 } else { 1 };
    let prio = base_cfg
        .and_then(|c| c.get("prio"))
        .and_then(Value::as_i64)
        .unwrap_or(default_prio);
    let prio_batch = base_cfg
        .and_then(|c| c.get("prioBatch"))
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let default_poll = if is_full_gpu { 0 } else { 50 };
    let poll = base_cfg
        .and_then(|c| c.get("poll"))
        .and_then(Value::as_i64)
        .unwrap_or(default_poll);
    let cache_reuse = base_cfg
        .and_then(|c| c.get("cacheReuse"))
        .and_then(Value::as_i64)
        .unwrap_or(256);
    let keep_tokens = base_cfg
        .and_then(|c| c.get("keepTokens"))
        .and_then(Value::as_i64)
        .unwrap_or(512);

    let kv_type = plan.slot_plan.effective_kv_cache_type();
    let n_parallel = plan.slot_plan.resolved_count.max(1);
    let ctx_total = plan.slot_plan.ctx_total_tokens.max(4096);
    let kv_per_slot = plan.slot_plan.kv_per_slot_tokens.max(4096);

    let mut args = vec![
        "--host".to_string(),
        host.to_string(),
        "--port".to_string(),
        port.to_string(),
        "--model".to_string(),
        model_path.to_string(),
        "--no-webui".to_string(),
        "--offline".to_string(),
        "--load-mode".to_string(),
        plan.load_mode.as_cli_value().to_string(),
    ];

    if plan.strata_mode == StrataMode::Auto
        && plan.lazy_mode != StrataLazyMode::Auto
        && !(plan.lazy_mode == StrataLazyMode::On
            && !matches!(
                plan.load_mode,
                crate::strata::StrataLoadMode::Mmap | crate::strata::StrataLoadMode::Auto
            ))
    {
        args.push("--lazy-mode".to_string());
        args.push(plan.lazy_mode.as_cli_value().to_string());
    }

    args.extend([
        "--log-verbosity".to_string(),
        log_verbosity.to_string(),
        "-ngl".to_string(),
        plan.n_gpu_layers.to_string(),
        "-np".to_string(),
        n_parallel.to_string(),
        "-c".to_string(),
        ctx_total.to_string(),
        "-b".to_string(),
        plan.batch_size.max(512).to_string(),
        "-ub".to_string(),
        plan.ubatch_size.max(256).to_string(),
        "--flash-attn".to_string(),
        if flash_attn {
            "on".to_string()
        } else {
            "off".to_string()
        },
        "--cache-type-k".to_string(),
        kv_type.to_string(),
        "--cache-type-v".to_string(),
        if flash_attn {
            kv_type.to_string()
        } else {
            "f16".to_string()
        },
        "--context-shift".to_string(),
        "--keep".to_string(),
        keep_tokens.to_string(),
        "--slot-prompt-similarity".to_string(),
        slot_sim.to_string(),
        "--slots".to_string(),
        "--metrics".to_string(),
    ]);

    if cont_batching {
        args.push("-cb".to_string());
    }
    if kv_unified {
        args.push("-kvu".to_string());
        args.push("--kv-unified-per-slot".to_string());
        args.push(kv_per_slot.to_string());
    }
    if plan.decode_threads > 0 {
        args.push("-t".to_string());
        args.push(plan.decode_threads.to_string());
    }
    if plan.batch_threads > 0 {
        args.push("-tb".to_string());
        args.push(plan.batch_threads.to_string());
    }
    args.push("--prio".to_string());
    args.push(prio.to_string());
    args.push("--prio-batch".to_string());
    args.push(prio_batch.to_string());
    if poll >= 0 {
        args.push("--poll".to_string());
        args.push(poll.to_string());
    }
    args.push("--poll-batch".to_string());
    args.push("0".to_string());
    if cache_reuse > 0 {
        args.push("--cache-reuse".to_string());
        args.push(cache_reuse.to_string());
    }

    let has_rpc = !plan.rpc_endpoints.is_empty();
    let has_strata_offload = plan.strata_mode == StrataMode::Auto
        && !matches!(plan.offload, StrataOffloadDirective::FullGpu);

    // Keep `-cram 256` (small 256 MiB prompt-cache cap) with idle-slot KV retention on 1-2 slot
    // Strata/RPC tiers so multi-turn chats reuse prefix KV (`cache_n > 0`) without host RAM bloat.
    let (cache_ram, cache_idle) = if has_strata_offload || has_rpc {
        (256i64, n_parallel <= 2)
    } else {
        let cr = base_cfg
            .and_then(|c| c.get("cacheRamMiB"))
            .and_then(Value::as_i64)
            .unwrap_or(2048)
            .max(0);
        let ci = base_cfg
            .and_then(|c| c.get("cacheIdleSlots"))
            .and_then(Value::as_bool)
            .unwrap_or(n_parallel <= 2);
        (cr, ci)
    };
    args.push("-cram".to_string());
    args.push(cache_ram.to_string());
    if !(cache_idle && cache_ram > 0) {
        args.push("--no-cache-idle-slots".to_string());
    }

    // RPC registration MUST precede `--device`.

    if has_rpc {
        args.push("--rpc".to_string());
        args.push(plan.rpc_endpoints.join(","));
    }
    if has_rpc || has_strata_offload {
        args.push("--fit".to_string());
        args.push("off".to_string());
    }
    if !plan.device_order.is_empty() && (has_rpc || plan.device_order.len() > 1) {
        args.push("--device".to_string());
        args.push(plan.device_order.join(","));
    }
    if let Some(ref split_mode) = plan.split_mode {
        if !split_mode.trim().is_empty() {
            args.push("--split-mode".to_string());
            args.push(split_mode.clone());
        }
    }
    if !plan.tensor_split.is_empty() {
        let joined = plan
            .tensor_split
            .iter()
            .map(|w| format!("{w:.4}"))
            .collect::<Vec<_>>()
            .join(",");
        args.push("--tensor-split".to_string());
        args.push(joined);
    }

    // Strata MoE / dense-FFN offload flags (suppressed completely when StrataMode::Off).
    if plan.strata_mode == StrataMode::Auto {
        match &plan.offload {
            StrataOffloadDirective::FullGpu => {}
            StrataOffloadDirective::MoeTiered {
                all_cpu_moe,
                n_cpu_moe_layers,
                moe_cache_mib,
                per_device_cache_mib,
                moe_cache_cpu_share,
                use_cuda_mailbox,
                ..
            } => {
                if *all_cpu_moe {
                    args.push("-cmoe".to_string());
                } else if *n_cpu_moe_layers > 0 {
                    args.push("-ncmoe".to_string());
                    args.push(n_cpu_moe_layers.to_string());
                }
                if let Some(per_dev) = per_device_cache_mib.as_ref().filter(|v| !v.is_empty()) {
                    let joined = per_dev
                        .iter()
                        .map(|m| m.to_string())
                        .collect::<Vec<_>>()
                        .join(",");
                    args.push("--moe-cache-mib".to_string());
                    args.push(joined);
                } else if *moe_cache_mib > 0 {
                    args.push("--moe-cache-mib".to_string());
                    args.push(moe_cache_mib.to_string());
                }
                let has_moe_cache = per_device_cache_mib
                    .as_ref()
                    .is_some_and(|v| !v.is_empty() && v.iter().any(|&m| m > 0))
                    || *moe_cache_mib > 0;
                if has_moe_cache && *moe_cache_cpu_share > 0.0 {
                    args.push("--moe-cache-cpu-share".to_string());
                    args.push(format!("{moe_cache_cpu_share:.2}"));
                }
                if *use_cuda_mailbox {
                    args.push("--strata-mailbox".to_string());
                }
            }
            StrataOffloadDirective::DenseFfnTiered { n_cpu_ffn_layers } => {
                if *n_cpu_ffn_layers > 0 {
                    args.push("-ncffn".to_string());
                    args.push(n_cpu_ffn_layers.to_string());
                }
            }
        }
        if let Some(qd) = plan.dio_queue_depth.filter(|&q| q >= 4) {
            args.push("--strata-dio-qd".to_string());
            args.push(qd.min(32).to_string());
        }
    }

    // Never emit `--kv-offload-dir` on Windows (Linux/macOS-only in llama.cpp b13642).
    #[cfg(not(windows))]
    if let Some(ref kv_dir) = plan.kv_offload_dir {
        args.push("--kv-offload-dir".to_string());
        args.push(kv_dir.to_string_lossy().into_owned());
    }

    for rule in &plan.tensor_overrides {
        let raw_cli = rule.to_cli_value();
        if let Some(cli) = normalize_tensor_override_for_rpc(&raw_cli, &plan.rpc_endpoints) {
            args.push("-ot".to_string());
            args.push(cli);
        }
    }

    if !plan.spec_type.is_empty() && plan.spec_type != "none" {
        args.push("--spec-type".to_string());
        args.push(plan.spec_type.clone());
        if let Some(n_max) = plan.spec_draft_n_max.filter(|&n| n > 0) {
            args.push("--spec-draft-n-max".to_string());
            args.push(n_max.to_string());
        }
        // Bound zero-VRAM ngram draft bursts on NVMe-spilling MoE tiers so a single miss never
        // triggers a 48..64-token expert read wave while still matching 4-token code/JSON spans.
        let is_nvme_moe_tier = matches!(
            plan.fit_tier,
            crate::strata::StrataFitTier::VramRamNvmeStream
                | crate::strata::StrataFitTier::ClusterHaldaStrata
        );
        if is_nvme_moe_tier {
            if plan.spec_type.contains("ngram-mod") {
                args.push("--spec-ngram-mod-n-min".to_string());
                args.push("4".to_string());
                args.push("--spec-ngram-mod-n-max".to_string());
                args.push("8".to_string());
                args.push("--spec-ngram-mod-n-match".to_string());
                args.push("8".to_string());
            }
            if plan.spec_type.contains("ngram-simple") {
                args.push("--spec-ngram-simple-size-n".to_string());
                args.push("3".to_string());
                args.push("--spec-ngram-simple-size-m".to_string());
                args.push("8".to_string());
            }
        }
    }

    if let Some(lora) = base_cfg
        .and_then(|c| c.get("loraPath"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty() && Path::new(s).is_file())
    {
        let scale = base_cfg
            .and_then(|c| c.get("loraScale"))
            .and_then(Value::as_f64)
            .unwrap_or(1.0);
        if (scale - 1.0).abs() < 1e-6 {
            args.push("--lora".to_string());
            args.push(lora.to_string());
        } else {
            args.push("--lora-scaled".to_string());
            args.push(format!("{lora}:{scale}"));
        }
    }

    args
}

/// Emits required process environment variables for `llama-server` under Strata.
/// Disables CUDA UVM (`cudaMallocManaged`) and enables DirectIO for MoE expert cache reads
/// when NVMe-spilling models must run with `--load-mode mmap` for lazy Engram/PLE lookup tables.
pub fn emit_llama_server_env(plan: &StrataTopologyPlan) -> Vec<(&'static str, &'static str)> {
    let mut env = vec![("GGML_CUDA_ENABLE_UNIFIED_MEMORY", "0")];
    if matches!(
        plan.fit_tier,
        crate::strata::StrataFitTier::VramRamNvmeStream
            | crate::strata::StrataFitTier::ClusterHaldaStrata
    ) && plan.load_mode == crate::strata::StrataLoadMode::Mmap
    {
        env.push(("LLAMA_MOE_CACHE_DIRECT_IO", "1"));
    }
    if plan.strata_mode == StrataMode::Auto {
        if let Some(qd) = plan.dio_queue_depth {
            let qd_str = match qd {
                0..=8 => "8",
                9..=16 => "16",
                17..=24 => "24",
                _ => "32",
            };
            env.push(("LLAMA_STRATA_DIO_QD", qd_str));
        }
    }
    env
}

/// Emits ABI-safe `oflo-verifyd` CLI arguments preserving `[CUDA0, RPC0..N]` device ordering,
/// `--rpc` before `--device`, split mode, tensor split, tensor overrides, and load mode.
pub fn emit_verifyd_args(
    plan: &StrataTopologyPlan,
    model_path: &str,
    llama_dir: &Path,
    port: u16,
) -> Vec<String> {
    let mut args = vec![
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        port.to_string(),
        "--llama-lib-dir".to_string(),
        llama_dir.to_string_lossy().into_owned(),
        "--model".to_string(),
        model_path.to_string(),
        "--n-gpu-layers".to_string(),
        plan.n_gpu_layers.to_string(),
        "--n-ctx".to_string(),
        plan.slot_plan.ctx_total_tokens.max(4096).to_string(),
        "--n-batch".to_string(),
        plan.batch_size.max(512).to_string(),
        "--n-ubatch".to_string(),
        plan.ubatch_size.clamp(256, 2048).min(plan.batch_size.max(512)).to_string(),
        "--threads".to_string(),
        plan.decode_threads.max(4).to_string(),
        "--threads-batch".to_string(),
        plan.batch_threads.max(4).to_string(),
        "--load-mode".to_string(),
        plan.load_mode.as_cli_value().to_string(),
    ];

    if !plan.rpc_endpoints.is_empty() {
        args.push("--rpc".to_string());
        args.push(plan.rpc_endpoints.join(","));
    }
    if !plan.device_order.is_empty() && !plan.rpc_endpoints.is_empty() {
        args.push("--device".to_string());
        args.push(plan.device_order.join(","));
    }
    if let Some(ref split_mode) = plan.split_mode {
        if !split_mode.trim().is_empty() {
            args.push("--split-mode".to_string());
            args.push(split_mode.clone());
        }
    }
    if !plan.tensor_split.is_empty() {
        let joined = plan
            .tensor_split
            .iter()
            .map(|w| format!("{w:.4}"))
            .collect::<Vec<_>>()
            .join(",");
        args.push("--tensor-split".to_string());
        args.push(joined);
    }
    for rule in &plan.tensor_overrides {
        let raw_cli = rule.to_cli_value();
        if let Some(cli) = normalize_tensor_override_for_rpc(&raw_cli, &plan.rpc_endpoints) {
            args.push("-ot".to_string());
            args.push(cli);
        }
    }
    args
}

/// Applies a solved [`StrataTopologyPlan`] onto `engine-config.json` so `engine.rs`,
/// `jstack-router`, `switch-engine.mjs`, and desktop/node UIs all consume one canonical plan.
pub fn apply_plan_to_engine_config(
    plan: &StrataTopologyPlan,
    model_path: &str,
    cfg: &mut Value,
) {
    if !cfg.is_object() {
        *cfg = Value::Object(Map::new());
    }
    let host = cfg
        .get("engineHost")
        .or_else(|| cfg.get("host"))
        .and_then(Value::as_str)
        .unwrap_or("127.0.0.1")
        .to_string();
    let port = cfg
        .get("enginePort")
        .or_else(|| cfg.get("port"))
        .and_then(Value::as_u64)
        .and_then(|p| u16::try_from(p).ok())
        .unwrap_or(11436);

    let resolved_args = emit_llama_server_args(plan, &host, port, model_path, Some(cfg));

    let (moe_cache_mib, per_device_cache, moe_cpu_share, n_cpu_moe, all_cpu_moe, n_cpu_ffn, mailbox) =
        match &plan.offload {
            StrataOffloadDirective::FullGpu => (0u64, None, 0.0f32, 0u32, false, 0u32, false),
            StrataOffloadDirective::MoeTiered {
                all_cpu_moe,
                n_cpu_moe_layers,
                moe_cache_mib,
                per_device_cache_mib,
                moe_cache_cpu_share,
                use_cuda_mailbox,
                ..
            } => (
                *moe_cache_mib,
                per_device_cache_mib.clone(),
                *moe_cache_cpu_share,
                if *all_cpu_moe { 0 } else { *n_cpu_moe_layers },
                *all_cpu_moe,
                0u32,
                *use_cuda_mailbox,
            ),
            StrataOffloadDirective::DenseFfnTiered { n_cpu_ffn_layers } => {
                (0u64, None, 0.0f32, 0u32, false, *n_cpu_ffn_layers, false)
            }
        };

    let obj = cfg.as_object_mut().expect("ensured object above");
    obj.insert("resolvedLlamaServerArgs".to_string(), json!(resolved_args));
    obj.insert(
        "strataSummary".to_string(),
        serde_json::to_value(plan.summary()).unwrap_or(Value::Null),
    );
    obj.insert(
        "topologyFingerprint".to_string(),
        json!(plan.topology_fingerprint),
    );
    obj.insert(
        "isStrataAcceleratedBinary".to_string(),
        json!(plan.is_strata_accelerated_binary),
    );
    obj.insert("oomBackoffStep".to_string(), json!(plan.oom_backoff_step));
    if let Some(qd) = plan.dio_queue_depth {
        obj.insert("dioQueueDepth".to_string(), json!(qd));
    } else {
        obj.remove("dioQueueDepth");
    }
    if plan.backend_binary.is_file() {
        obj.insert(
            "engineExe".to_string(),
            json!(plan.backend_binary.to_string_lossy()),
        );
    }
    obj.insert(
        "loadMode".to_string(),
        json!(plan.load_mode.as_cli_value()),
    );
    obj.insert(
        "lazyMode".to_string(),
        json!(plan.lazy_mode.as_cli_value()),
    );
    obj.insert("nGpuLayers".to_string(), json!(plan.n_gpu_layers));
    obj.insert(
        "fitEnabled".to_string(),
        json!(matches!(plan.offload, StrataOffloadDirective::FullGpu) && plan.rpc_endpoints.is_empty()),
    );
    obj.insert("moeCacheMiB".to_string(), json!(moe_cache_mib));
    if let Some(per_dev) = per_device_cache {
        obj.insert("perDeviceMoeCacheMiB".to_string(), json!(per_dev));
    } else {
        obj.remove("perDeviceMoeCacheMiB");
    }
    obj.insert("moeCacheCpuShare".to_string(), json!(moe_cpu_share));
    obj.insert("nCpuMoe".to_string(), json!(n_cpu_moe));
    obj.insert("allCpuMoe".to_string(), json!(all_cpu_moe));
    obj.insert("nCpuFfn".to_string(), json!(n_cpu_ffn));
    obj.insert("useCudaMailbox".to_string(), json!(mailbox));
    obj.insert("rpcEndpoints".to_string(), json!(plan.rpc_endpoints));
    obj.insert("deviceOrder".to_string(), json!(plan.device_order));
    match &plan.split_mode {
        Some(sm) => {
            obj.insert("splitMode".to_string(), json!(sm));
        }
        None => {
            obj.remove("splitMode");
        }
    }
    obj.insert("tensorSplit".to_string(), json!(plan.tensor_split));
    let overrides: Vec<String> = plan
        .tensor_overrides
        .iter()
        .filter_map(|r| normalize_tensor_override_for_rpc(&r.to_cli_value(), &plan.rpc_endpoints))
        .collect();
    obj.insert("tensorOverrides".to_string(), json!(overrides));
    obj.insert("nParallel".to_string(), json!(plan.slot_plan.resolved_count));
    obj.insert(
        "ctxTotal".to_string(),
        json!(plan.slot_plan.ctx_total_tokens),
    );
    obj.insert(
        "kvUnifiedPerSlot".to_string(),
        json!(plan.slot_plan.kv_per_slot_tokens),
    );
    obj.insert(
        "kvType".to_string(),
        json!(plan.slot_plan.effective_kv_cache_type()),
    );
    obj.insert("batchSize".to_string(), json!(plan.batch_size));
    obj.insert("ubatchSize".to_string(), json!(plan.ubatch_size));
    obj.insert("threads".to_string(), json!(plan.decode_threads));
    obj.insert("threadsBatch".to_string(), json!(plan.batch_threads));
    obj.insert("specType".to_string(), json!(plan.spec_type));
    match plan.spec_draft_n_max {
        Some(n) => {
            obj.insert("specDraftNMax".to_string(), json!(n));
        }
        None => {
            obj.remove("specDraftNMax");
        }
    }
    let has_strata_or_rpc = !plan.rpc_endpoints.is_empty()
        || (plan.strata_mode == StrataMode::Auto
            && !matches!(plan.offload, StrataOffloadDirective::FullGpu));
    let n_par = plan.slot_plan.resolved_count.max(1);
    obj.insert(
        "cacheRamMiB".to_string(),
        json!(if has_strata_or_rpc { 256 } else { 2048 }),
    );
    obj.insert("cacheIdleSlots".to_string(), json!(n_par <= 2));
    obj.insert(
        "topologyFingerprint".to_string(),
        json!(plan.topology_fingerprint),
    );
}

/// Emits native clean-slate Oflo v8 `oflo-engine` CLI arguments from a solved
/// [`StrataTopologyPlan`], preserving full coexistence with [`emit_llama_server_args`].
pub fn emit_oflo_v8_engine_args(
    plan: &StrataTopologyPlan,
    host: &str,
    port: u16,
    model_path: &str,
) -> Vec<String> {
    let ctx_total = plan.slot_plan.ctx_total_tokens.max(4096);
    let ubatch = plan.ubatch_size.max(256);
    let threads = plan.decode_threads.max(1);

    let vram_cache_frac = match &plan.offload {
        StrataOffloadDirective::FullGpu => 1.0f32,
        StrataOffloadDirective::MoeTiered {
            effective_coord_cache_mib,
            ..
        } => {
            if *effective_coord_cache_mib == 0 {
                0.0
            } else {
                1.0
            }
        }
        StrataOffloadDirective::DenseFfnTiered { .. } => 0.60,
    };

    let mut args = vec![
        "--host".to_string(),
        host.to_string(),
        "--port".to_string(),
        port.to_string(),
        "-m".to_string(),
        model_path.to_string(),
        "-c".to_string(),
        ctx_total.to_string(),
        "-ub".to_string(),
        ubatch.to_string(),
        "-t".to_string(),
        threads.to_string(),
        "--vram-cache-frac".to_string(),
        format!("{vram_cache_frac:.2}"),
        "--wire-dtype".to_string(),
        "fp16".to_string(),
    ];

    if !plan.rpc_endpoints.is_empty() {
        args.push("--rpc".to_string());
        args.push(plan.rpc_endpoints.join(","));
    }

    args
}

/// Emits native clean-slate Oflo v8 `oflo-rpc` worker CLI arguments.
pub fn emit_oflo_v8_rpc_args(host: &str, port: u16, device_id: u32) -> Vec<String> {
    vec![
        "--host".to_string(),
        host.to_string(),
        "--port".to_string(),
        port.to_string(),
        "--device".to_string(),
        device_id.to_string(),
    ]
}

/// Emits required process environment variables for native Oflo v8 `oflo-engine`.
pub fn emit_oflo_v8_engine_env(plan: &StrataTopologyPlan) -> Vec<(&'static str, &'static str)> {
    let mut env = vec![("OFLO_WDDM_ZERO_SPILL", "1")];
    if matches!(
        plan.fit_tier,
        crate::strata::StrataFitTier::VramRamNvmeStream
            | crate::strata::StrataFitTier::ClusterHaldaStrata
    ) {
        let qd = plan.dio_queue_depth.unwrap_or(32);
        let qd_str = if qd >= 48 { "64" } else { "32" };
        env.push(("OFLO_DIO_QD", qd_str));
    }
    env
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strata::binary_probe::StrataBinaryCaps;
    use crate::strata::envelope::hardware_preset_cluster_server24_host16;
    use crate::strata::geometry::preset_qwen3_30b_a3b_iq4_xs;
    use crate::strata::solver::solve_topology_plan;
    use crate::strata::StrataSolvePolicy;
    use std::path::PathBuf;

    #[test]
    fn emits_native_oflo_v8_engine_and_rpc_args_cleanly() {
        let geom = crate::strata::geometry::StrataModelGeometry::from_moe_model_profile(
            &preset_qwen3_30b_a3b_iq4_xs(),
        );
        let topo = hardware_preset_cluster_server24_host16();
        let caps = StrataBinaryCaps::oflo_engine_native(PathBuf::from("oflo-engine.exe"));
        let plan = solve_topology_plan(&geom, &topo, &StrataSolvePolicy::default(), &caps, None);

        let args = emit_oflo_v8_engine_args(&plan, "127.0.0.1", 11436, "model.gguf");
        assert!(args.windows(2).any(|w| w == ["--host", "127.0.0.1"]));
        assert!(args.windows(2).any(|w| w == ["--port", "11436"]));
        assert!(args.windows(2).any(|w| w == ["-m", "model.gguf"]));
        assert!(args.windows(2).any(|w| w == ["--wire-dtype", "fp16"]));

        let rpc_args = emit_oflo_v8_rpc_args("0.0.0.0", 50052, 0);
        assert_eq!(
            rpc_args,
            vec!["--host", "0.0.0.0", "--port", "50052", "--device", "0"]
        );

        let env = emit_oflo_v8_engine_env(&plan);
        assert!(env.contains(&("OFLO_WDDM_ZERO_SPILL", "1")));
    }
}
